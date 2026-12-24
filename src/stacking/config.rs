//! Stacking configuration: the measurement and drizzle sections, the pure items a caller's whole stacking
//! configuration tree is built from, and the resolution of its algorithm sections ([`resolve_algorithm`]); the caller
//! owns the tree itself and its hashing.

use serde::{Deserialize, Serialize};
use tracing::warn;

use crate::calibration_library::options::CalibratedLightOptions;
use crate::calibration_library::LIGHT_CAL_VERSION;
use crate::integration::stats::RejectionNormalization;
use crate::resample::Interpolation;
use crate::stacking::fits_artifact::FITS_ARTIFACT_VERSION;
use crate::stacking::integrate::{IntegrationConfig, NormalizationConfig, RejectionChoice};
use crate::stacking::measure::{MeasureOptions, MEASURE_STAGE_VERSION};
use crate::stacking::register::align::ALIGN_VERSION;
use crate::stacking::register::{DistortionChoice, RegistrationConfig};
use crate::stacking::weights::{FormulaWeights, SelectionConfig, WeightMode};
use crate::star_measure::MEASURE_VERSION;

/// The detector sensitivity stored with [`MeasureOptions::min_snr`]; the one path reads none (Task 11a ruling b).
const MIN_SNR_SHAPE: f32 = 5.0;

/// The measurement settings of a stacking run, chosen once per run: how frames are weighted, the star limit and the
/// detection threshold (spec §9.2 `measurement:`). A stored document may still carry the keys the one yardstick
/// removed (`psfModel`, `seedSource`, `seedDetector`, `seedPrefilter`, `fitStars`, and the old peak detector's level
/// `detectionSigma`): they are read and dropped, so such a config decodes (and hashes) as if they had never been
/// written. The one old key that still means something is `seedThreshold`, the threshold that really ran: a document
/// without `detectionThreshold` takes it as its detection threshold ([`MeasurementConfig::detection_threshold`]).
#[derive(Debug, Clone, PartialEq, Serialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[serde(rename_all = "camelCase")]
pub struct MeasurementConfig {
    /// How a frame's measurement becomes its stacking weight.
    pub weight_mode: WeightMode,
    /// The stacking star limit N, counted in voters (spec §4.6 rule D; `maxStars`, default 9000): the most stars the
    /// frame's list carries at weight, the rest of the voters standing in by a weighted sample. A value outside
    /// [`MIN_STAR_LIMIT`]..=[`MAX_STAR_LIMIT`] is refused when a user gives it ([`check_star_limit`]: `--set`, the
    /// Settings field); a STORED document's value is clamped into the range with a warning ([`clamp_star_limit`]).
    /// Register's `maxStars` is a floor too: the brightest stars are measured on until that many pass Register's own
    /// shape checks (Athenaeum #37), so a frame can carry more measured stars than this limit.
    pub max_stars: usize,
    /// The coefficients of the user formula weight; read only by `WeightMode::Formula`.
    pub formula: FormulaWeights,
    /// FITS keyword `WeightMode::Keyword` reads its value from.
    pub keyword: String,
    /// The detection threshold of the star measurement: the matched filter's, in σ of the filtered plane's noise
    /// (`detectionThreshold`, default [`crate::star_measure::DEFAULT_THRESHOLD`] = 6, the one yardstick's). It is handed
    /// to the module's detection as is; [`resolve_algorithm`] clamps it to
    /// [`MIN_DETECTION_THRESHOLD`]..=[`MAX_DETECTION_THRESHOLD`]. A document written before the one yardstick has no such
    /// key: its `seedThreshold` (the threshold that ran) maps in, and its `detectionSigma` (the old peak detector's
    /// level, never read by the matched filter) is dropped.
    pub detection_threshold: f64,
}

/// The smallest star limit a config may carry (spec §4.9: 10 voters).
pub const MIN_STAR_LIMIT: usize = 10;
/// The largest star limit a config may carry (spec §4.9: 1 000 000 voters).
pub const MAX_STAR_LIMIT: usize = 1_000_000;

/// A star limit outside [`MIN_STAR_LIMIT`]..=[`MAX_STAR_LIMIT`]: the config that carries it is refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StarLimitError {
    /// The refused limit.
    pub value: usize,
    /// The smallest limit allowed.
    pub min: usize,
    /// The largest limit allowed.
    pub max: usize,
}

impl std::fmt::Display for StarLimitError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "maxStars {} is outside the star limit's range {} to {} stars",
            self.value, self.min, self.max
        )
    }
}

impl std::error::Error for StarLimitError {}

/// Checks the stacking star limit against [`MIN_STAR_LIMIT`]..=[`MAX_STAR_LIMIT`]: a value inside is returned, one
/// outside is logged at `error` and refused with its error (never clamped: a limit the owner did not ask for would move
/// every weight of the run).
pub fn check_star_limit(value: usize) -> Result<usize, StarLimitError> {
    if (MIN_STAR_LIMIT..=MAX_STAR_LIMIT).contains(&value) {
        return Ok(value);
    }
    let err = StarLimitError { value, min: MIN_STAR_LIMIT, max: MAX_STAR_LIMIT };
    tracing::error!(
        max_stars = value,
        min = MIN_STAR_LIMIT,
        max = MAX_STAR_LIMIT,
        "stacking config: star limit out of range; refused"
    );
    Err(err)
}

/// A STORED star limit into [`MIN_STAR_LIMIT`]..=[`MAX_STAR_LIMIT`], warning when it moves. The old stacking field allowed
/// 1 and up with no maximum, and what it capped was fits, not voters, so a stored config never fails to decode whole for
/// its limit; a value a user types goes through [`check_star_limit`] and is refused instead.
pub fn clamp_star_limit(value: u64) -> usize {
    let clamped = value.clamp(MIN_STAR_LIMIT as u64, MAX_STAR_LIMIT as u64);
    if clamped != value {
        warn!(
            max_stars = value,
            clamped,
            min = MIN_STAR_LIMIT,
            max = MAX_STAR_LIMIT,
            "stacking config: stored star limit out of range; clamped"
        );
    }
    clamped as usize
}

/// The wire shape of [`MeasurementConfig`]: every field optional so an absent key reads as the default. A key the struct
/// does not name (`detectionSigma` and the five others the one yardstick removed) is ignored by serde and so dropped.
/// `maxStars` and `seedThreshold` are read as bare values: the first is judged in [`Deserialize`] (an integer is clamped,
/// anything else logged and refused), the second is the old key that maps into `detectionThreshold` when that is absent.
#[derive(Deserialize, Default)]
#[serde(rename_all = "camelCase", default)]
struct MeasurementConfigWire {
    weight_mode: Option<WeightMode>,
    max_stars: Option<serde_json::Value>,
    formula: Option<FormulaWeights>,
    keyword: Option<String>,
    detection_threshold: Option<f64>,
    seed_threshold: Option<serde_json::Value>,
}

impl<'de> Deserialize<'de> for MeasurementConfig {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let w = MeasurementConfigWire::deserialize(d)?;
        let base = MeasurementConfig::default();
        let max_stars = match w.max_stars {
            None | Some(serde_json::Value::Null) => base.max_stars,
            Some(v) => match v.as_u64() {
                Some(n) => clamp_star_limit(n),
                None => {
                    tracing::error!(max_stars = %v, "stacking config: maxStars is not a whole non-negative number; refused");
                    return Err(serde::de::Error::custom(format!(
                        "maxStars {v} is not a whole non-negative number of stars"
                    )));
                }
            },
        };
        // The key the config reads now; else the threshold that ran before the one yardstick (`seedThreshold`, only a
        // number); else the default. `detectionSigma` was the old peak detector's level and is never the threshold.
        let detection_threshold =
            match (w.detection_threshold, w.seed_threshold.as_ref().and_then(serde_json::Value::as_f64)) {
                (Some(t), _) | (None, Some(t)) => clamp_detection_threshold(t),
                (None, None) => base.detection_threshold,
            };
        Ok(MeasurementConfig {
            weight_mode: w.weight_mode.unwrap_or(base.weight_mode),
            max_stars,
            formula: w.formula.unwrap_or(base.formula),
            keyword: w.keyword.unwrap_or(base.keyword),
            detection_threshold,
        })
    }
}

impl Default for MeasurementConfig {
    fn default() -> Self {
        MeasurementConfig {
            weight_mode: WeightMode::PsfSignalWeight,
            max_stars: 9_000,
            formula: FormulaWeights::default(),
            keyword: "SSWEIGHT".to_string(),
            detection_threshold: crate::stacking::measure::DEFAULT_DETECTION_THRESHOLD,
        }
    }
}

/// The drizzle settings of a stacking run (spec §9.2 `drizzle:`): whether it runs, the output scale, the drop size,
/// the kernel and which maps feed it. Off by default.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[serde(rename_all = "camelCase", default)]
pub struct DrizzleConfig {
    /// Whether the run also produces a drizzled master (default off).
    pub enabled: bool,
    /// Output pixels per input pixel along each axis: 2 gives an image twice as wide and as tall (default 2).
    pub scale: u32,
    /// The drop's side as a fraction of an input pixel, the drizzle `pixfrac`: 1 deposits the whole pixel, smaller
    /// values a smaller drop (default 0.9; dimensionless).
    pub drop_shrink: f64,
    /// The shape each drop deposits its flux with.
    pub kernel: DrizzleKernel,
    /// Leave out the pixels the rejection stage flagged in each frame's rejection bitmap (default on).
    pub use_rejection: bool,
    /// Weight each frame's deposit by its stacking weight (default on).
    pub use_weights: bool,
    /// Whether the drizzle follows local output normalization (default on).
    ///
    /// B8 (M3 final fix wave, M5 ruling): the drizzle follows the plain
    /// master's OUTPUT normalization, so this toggle only has an effect when
    /// local normalization drives output normalization
    /// (`normalization.local.enabled == true`). With it off, the drizzle
    /// falls back to each included frame's own global output-normalization
    /// pair, exactly as [`super::integrate`]'s own engine does for the plain
    /// master - including when LN was computed for rejection alone
    /// (`normalization.rejection == "local"`, the default): those grids never
    /// drive the drizzle's output (pcores review r1, I1).
    pub use_local_normalization: bool,
    /// Also keep the drizzle's weight map, the accumulated deposit weight per output pixel divided by its maximum, so
    /// it lies in [0, 1] (default off).
    pub write_weight_map: bool,
    /// Bayer drizzle: whether each colour is deposited from its own samples of the calibrated mosaic instead of the
    /// debayered planes (default off).
    ///
    /// M4d Task 1 (ruling R-M4d-2): deposit each colour's OWN samples from
    /// the calibrated CFA mosaic instead of the debayered planes'
    /// interpolated ones. Ignored for a mono group (silently — there is no
    /// mosaic to deposit), and it makes stage 1 keep one extra artifact per
    /// OSC frame.
    ///
    /// `#[serde(default)]` rides the struct-level `default`, so every stored
    /// config written before M4d decodes as `false` and no
    /// `STACKING_CONFIG_VERSION` bump is needed. It deliberately does NOT
    /// enter `calibration_subtree`: the debayered artifact is
    /// byte-identical either way, so flipping this must not invalidate a
    /// set's whole calibrated cache — the missing `calibrated_mosaic`
    /// artifact is what makes the run regenerate the pair (`stacking::run`).
    pub bayer: bool,
}

impl Default for DrizzleConfig {
    fn default() -> Self {
        DrizzleConfig {
            enabled: false,
            scale: 2,
            drop_shrink: 0.9,
            kernel: DrizzleKernel::Square,
            use_rejection: true,
            use_weights: true,
            use_local_normalization: true,
            write_weight_map: false,
            bayer: false,
        }
    }
}

/// The shape of the drop a drizzle deposits: how an input pixel's flux is spread over the output pixels it covers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[serde(rename_all = "camelCase")]
pub enum DrizzleKernel {
    /// A uniform square drop, clipped exactly against each output pixel (the default).
    #[default]
    Square,
    /// A uniform disc inscribed in the drop's square.
    Circle,
    /// A Gaussian falling off from the drop's centre, truncated at the drop's edge.
    Gaussian,
}

/// [`crate::stacking::integrate::LargeScaleRejection::protected_layers`]
/// bounds (M4c Task 3): 1 (the cascade's first median, window 3) to 6
/// (window 65, effective support ≈ 127 px) — the range the Integrate
/// panel's field offers.
pub const MIN_PROTECTED_LAYERS: u8 = 1;
/// The largest `protected_layers` the Integrate panel offers (window 65 pixels, support about 127 pixels).
pub const MAX_PROTECTED_LAYERS: u8 = 6;
/// [`crate::stacking::integrate::LargeScaleRejection::growth`]'s maximum
/// (0 — no dilation — is legitimate).
pub const MAX_GROWTH: u8 = 4;

/// The drizzle deposit kernel's own generation (Tier C item C2, spec
/// `2026-09-20-stacking-compute-tierC-design.md` §3, ruling C-3).
///
/// * `1` — M3..M4d: the exact Sutherland-Hodgman clip of every source
///   pixel's mapped drop against every output pixel it touches.
/// * `2` — Tier C: the same clip, tabulated over a `PHASES x PHASES` grid
///   of sub-pixel phases (per frame for a linear map, per 256-px source
///   tile under distortion). Level-preserving by construction; the drop's
///   mass is split among its neighbours as if the drop sat up to
///   `1 / (2 · PHASES)` = 1/128 of an output pixel from where it really
///   is. `2` names the phase table AS SHIPPED, i.e. at
///   `drizzle::phase_table::PHASES = 64` (ruling C-21). The 32-phase
///   variant of the same kernel never left this branch, so it gets no
///   generation of its own — a generation marks a change in what a
///   RELEASED run produces.
///
/// **Why it rides `config_hash` and no `stage_hash`.** The drizzle
/// stage has no cache: it re-runs from the calibrated frames on every run,
/// so there is no stored artifact for a version bump to invalidate and no
/// per-stage subtree that folds in `drizzle` at all (the four are
/// calibration/measurement/registration/normalization). What the constant
/// DOES have to move is the run-level fingerprint — two runs of the same
/// `StackingConfig` across this change produce different drizzled pixels,
/// and the fingerprint is what a provenance row, a results card and a
/// re-run comparison read to tell one run's settings from another's.
///
/// **One thing does go stale, and it is not an artifact.** The plan gate's
/// memory of which frames a run EXCLUDED for local normalization
/// (`plan::build_plan`'s `ln_runtime_excluded_by_frame`) is gated on
/// `last_run.config_hash == hash`, deliberately — an exclusion is only
/// trusted as "will fail again for the same reason" when it came from a run
/// of this exact config. Moving the fingerprint therefore empties that set
/// once, so on the FIRST plan after a bump an LN-excluded frame reverts to
/// ordinary "no fresh `ln` artifact" staleness and is re-owed one Normalize
/// pass. That costs those frames one pass on one plan and then settles;
/// every stored `stacking_artifacts` row is untouched.
pub const DRIZZLE_KERNEL_VERSION: u32 = 2;

/// spec §9.2: built-in config transforms. Editing any field afterward makes
/// the effective config "Custom" — that bookkeeping belongs to the caller
/// (the Stacking tab / run orchestration), not here.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[serde(rename_all = "camelCase")]
pub enum StackingPreset {
    /// The shipped default.
    Default,
    /// A fast preview: bilinear interpolation, sigma clipping and no local normalization.
    FastPreview,
    /// The most the algorithms offer: polynomial distortion, rejection maps, local normalization and 2x drizzle.
    MaximumQuality,
}

/// The seven algorithm sections of a stacking configuration: what the stages compute with, and nothing of how a caller
/// groups frames, where it keeps files or what it does with the intermediates. A whole Athenaeum `StackingConfig`
/// document parses into it (it reads these seven keys and ignores the others), and a stage hash is built from its
/// subtrees ([`calibration_subtree`], [`measurement_subtree`], [`registration_subtree`], [`normalization_subtree`]).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct AlgorithmConfig {
    /// How lights are calibrated.
    pub calibration: CalibratedLightOptions,
    /// How stars are measured and frames weighted.
    pub measurement: MeasurementConfig,
    /// Which frames are kept.
    pub selection: SelectionConfig,
    /// How frames are registered.
    pub registration: RegistrationConfig,
    /// How frames and rejection are normalized.
    pub normalization: NormalizationConfig,
    /// How frames are rejected and combined.
    pub integration: IntegrationConfig,
    /// The drizzle stage.
    pub drizzle: DrizzleConfig,
}

impl Default for AlgorithmConfig {
    fn default() -> Self {
        AlgorithmConfig {
            calibration: CalibratedLightOptions::default(),
            measurement: MeasurementConfig::default(),
            selection: SelectionConfig::default(),
            registration: RegistrationConfig::default(),
            normalization: NormalizationConfig::default(),
            integration: IntegrationConfig::default(),
            drizzle: DrizzleConfig::default(),
        }
    }
}

impl AlgorithmConfig {
    /// The star limit's block floor (Athenaeum #37): what registration keeps, its budget `registration.maxStars` and its
    /// two cuts `registration.detection.maxEccentricity` and `minSnr` (the `1 / residual` of a fit). Registration reads
    /// the block of a list the limit cut, and a limit under twice its budget would starve it (production's
    /// `resolve_fit_stars` clamped the fit count up to the same budget, FM-3); `register::detect::passes_register_cuts`
    /// asks the same predicate (`BlockFloor::keeps`), so the floor counts what registration keeps.
    pub fn block_floor(&self) -> crate::star_measure::BlockFloor {
        crate::star_measure::BlockFloor {
            stars: self.registration.max_stars,
            max_eccentricity: f64::from(self.registration.detection.max_eccentricity),
            min_fit_snr: f64::from(self.registration.detection.min_snr),
        }
    }

    /// [`MeasureOptions`] for `measure_frame`/`measure_plane`, the one constructor from a config: the star limit and the
    /// detection threshold reach the measurement as they are, the scale estimator is `normalization.scaleEstimator` (the
    /// two are stored separately because normalization's estimator also drives stage 5, which never measures a frame),
    /// and the star limit's block floor is [`Self::block_floor`]. Every measurement of a stacking run takes these
    /// options: the frames, the masters, the SNR gain's crops and LN's integrated reference plane. `min_snr` is not a
    /// `StackingConfig` field, so this takes the detector's own default sensitivity (`MIN_SNR_SHAPE`, 5.0).
    pub fn measure_options(&self) -> MeasureOptions {
        MeasureOptions {
            max_stars: self.measurement.max_stars,
            block_floor: self.block_floor(),
            scale_estimator: self.normalization.scale_estimator,
            min_snr: MIN_SNR_SHAPE,
            detection_threshold: self.measurement.detection_threshold,
        }
    }
}

/// Resolves a [`StackingPreset`] to its algorithm sections.
///
/// `MaximumQuality` (M3 Task 5, spec §9.2): turns on everything the spec text always described: `distortion`,
/// `writeRejectionMaps`, LOCAL NORMALIZATION and 2x DRIZZLE.
///
/// `FastPreview` (M4a Task 4, ruling R-M4a-18) pins the rejection normalization to `ScaleZeroOffset` (owner ruling
/// 2026-11-01, OD-3): the shipped default is `Local`, whose Normalize stage costs about as much as the integration
/// itself, and a preview has no use for it. `Default` and `MaximumQuality` inherit `Local`. A caller's own sections
/// (Athenaeum's `FastPreview` also turns off the two-pass reference pick and deletes intermediates) are the caller's.
pub fn algorithm_preset(p: StackingPreset) -> AlgorithmConfig {
    match p {
        StackingPreset::Default => AlgorithmConfig::default(),
        StackingPreset::FastPreview => {
            let mut c = AlgorithmConfig::default();
            c.registration.interpolation = Interpolation::Bilinear;
            c.integration.rejection = RejectionChoice::SigmaClip {
                sigma_low: 4.0,
                sigma_high: 3.0,
            };
            // OD-3: a preview's promise is speed - no Normalize stage.
            c.normalization.rejection = RejectionNormalization::ScaleZeroOffset;
            c
        }
        StackingPreset::MaximumQuality => {
            let mut c = AlgorithmConfig::default();
            c.registration.distortion = DistortionChoice::Polynomial3;
            c.integration.write_rejection_maps = true;
            c.normalization.local.enabled = true;
            c.drizzle.enabled = true;
            c.drizzle.scale = 2;
            c
        }
    }
}

/// The `grouping.exposureToleranceSec` value [`calibration_subtree`] writes, whatever the config says (spec
/// 2026-11-08 §5.2). It holds the hash shape — a set at the shipped default tolerance keeps a byte-identical hash —
/// and says nothing about the run: the tolerance decides which frames share a group, never what a calibrated frame
/// contains.
pub const CALIBRATION_HASH_GROUPING_TOLERANCE_SEC: f64 = 2.0;

/// Stage 1 (calibration) config subtree (spec §9.3): the frame's
/// calibration options plus the grouping key's shape, written as the
/// constant [`CALIBRATION_HASH_GROUPING_TOLERANCE_SEC`] (not the config's
/// tolerance).
pub fn calibration_subtree(cfg: &AlgorithmConfig) -> serde_json::Value {
    // `calibration.format` (the XISF plan, 2026-09-18, ruling R6) is the
    // container an EXPORT or a SEND writes; the run forces FITS for its own
    // calibrated frames before the spec is resolved (`stacking::run`), so
    // the field can never change a cached calibrated artifact and must not
    // move this hash — otherwise every set would recalibrate once for a
    // field it ignores. Pinned by `format_moves_the_run_fingerprint_but_no_stage_hash`.
    let mut calibration =
        serde_json::to_value(&cfg.calibration).expect("CalibratedLightOptions serializes");
    if let Some(obj) = calibration.as_object_mut() {
        obj.remove("format");
    }
    // Spec 2026-10-02 §8 (fable C1): the grouping half is written out field
    // by field, in exactly today's shape. A new `GroupingConfig` field
    // regroups frames (its group keys change, so group-keyed artifacts are
    // recomputed under the new keys) but must never move this hash, which
    // would make every frame set recompute once. Pinned by
    // `stage_hashes_are_pinned_to_golden_literals`.
    let mut subtree = serde_json::json!({
        "calibration": calibration,
        "grouping": { "exposureToleranceSec": CALIBRATION_HASH_GROUPING_TOLERANCE_SEC },
    });
    // The math and the cards of a calibrated light (the light-cal version) enter only past 1, as the measure stage
    // version does: a calibrated file made before them is made again.
    if LIGHT_CAL_VERSION != 1 {
        subtree["lightCalVersion"] = LIGHT_CAL_VERSION.into();
    }
    subtree
}

/// Stage 3 (measurement) config subtree: the measurement settings, the
/// scale estimator normalization keeps in lockstep with it (see
/// [`AlgorithmConfig::measure_options`]), and
/// [`crate::star_measure::MEASURE_VERSION`] — the config alone
/// cannot express "the fitter itself now accepts different stars", which is
/// what M4a Task 2 did to every stored measurement (ruling R-M4a-15).
pub fn measurement_subtree(cfg: &AlgorithmConfig) -> serde_json::Value {
    measurement_subtree_with_fits_artifact_version(cfg, FITS_ARTIFACT_VERSION)
}

/// [`measurement_subtree`] with the `.athf` format version supplied (Plan D D2c r1): the version the Measure stage's
/// `fits.<plane>` files are written at is folded beside [`MEASURE_VERSION`] (`fitsArtifactVersion`), so a row measured at
/// another format version is keyed on another hash and misses by key. The plan gate then needs no read of the file: a
/// fresh row is its hash and its stat (`plan::is_fresh`). Nothing else should call this with anything but
/// [`FITS_ARTIFACT_VERSION`]; the pins of earlier versions go through
/// [`measurement_subtree_with_measure_version`], which keeps the shape from before the fold.
// doc(hidden): public only for Athenaeum core's pinned hash tests; a stage hash built at another version
// is not API, so the CLI never calls it.
#[doc(hidden)]
pub fn measurement_subtree_with_fits_artifact_version(
    cfg: &AlgorithmConfig,
    fits_artifact_version: u16,
) -> serde_json::Value {
    let mut subtree = measurement_subtree_with_measure_version(cfg, MEASURE_VERSION);
    subtree["fitsArtifactVersion"] = serde_json::json!(fits_artifact_version);
    fold_measure_stage_version(&mut subtree, MEASURE_STAGE_VERSION);
    subtree
}

/// Folds starloom's [`MEASURE_STAGE_VERSION`] into a subtree that reads the measure stage's numbers, as
/// `measureStageVersion`, only when it is not 1: at 1 the key is absent, so every hash keeps the bytes it had before
/// the version existed (starloom phase 1, P1-R1). A bump recomputes the measurement, registration and normalization
/// artifacts.
// doc(hidden): public only for Athenaeum core's pinned hash tests; a stage hash built at another version
// is not API, so the CLI never calls it.
#[doc(hidden)]
pub fn fold_measure_stage_version(subtree: &mut serde_json::Value, version: u32) {
    if version != 1 {
        subtree["measureStageVersion"] = serde_json::json!(version);
    }
}

/// [`measurement_subtree`] with the measure version supplied, so a test can
/// prove the hash actually follows it (nothing else should call this with
/// anything but [`MEASURE_VERSION`]).
// doc(hidden): public only for Athenaeum core's pinned hash tests; a stage hash built at another version
// is not API, so the CLI never calls it.
#[doc(hidden)]
pub fn measurement_subtree_with_measure_version(
    cfg: &AlgorithmConfig,
    measure_version: u32,
) -> serde_json::Value {
    // Spec 2026-11-08 §5.4: the weights are computed in every run from the stored measurements (`run/`
    // `stage_measure_with`, `compute_weights`) and no fit reads `weightMode`, `formula` or `keyword`, so they are
    // written as the shipped defaults: changing the weighting must not re-measure. A set with default weights keeps
    // its hash byte for byte.
    let defaults = MeasurementConfig::default();
    let mut measurement = cfg.measurement.clone();
    measurement.weight_mode = defaults.weight_mode;
    measurement.formula = defaults.formula;
    measurement.keyword = defaults.keyword;
    let mut subtree = serde_json::json!({
        "measurement": measurement,
        "normalization": { "scaleEstimator": cfg.normalization.scale_estimator },
        "measureVersion": measure_version,
    });
    fold_registration_block(&mut subtree, cfg);
    subtree
}

/// Folds the block's floor into a subtree that reads a list the star limit cut: `registrationBlock` is
/// `{stars, maxEccentricity, minFitSnr}` ([`AlgorithmConfig::block_floor`]: registration's budget B and its two cuts),
/// whenever B is above 0, at every limit N (`measurement.maxStars`): the floor makes rule D's block run on until it holds
/// B fits registration keeps as well as ⌈N / 2⌉ voters (Athenaeum #37), and a voter need not pass registration's cuts, so
/// it can bind whatever B is against ⌈N / 2⌉ (on a frame whose first ⌈N / 2⌉ voters already hold B kept fits the list is
/// the limit alone's, but the hash cannot know that). The key is absent only at B 0, which asks nothing. A config the
/// floor changes is keyed on another hash, so a measurement made without the floor is never read as one made with it,
/// and the cuts are in the key because they decide which fits count.
// doc(hidden): public only for Athenaeum core's pinned hash tests; it is not API.
#[doc(hidden)]
pub fn fold_registration_block(subtree: &mut serde_json::Value, cfg: &AlgorithmConfig) {
    let floor = cfg.block_floor();
    if floor.stars > 0 {
        subtree["registrationBlock"] = serde_json::json!({
            "stars": floor.stars,
            "maxEccentricity": floor.max_eccentricity,
            "minFitSnr": floor.min_fit_snr,
        });
    }
}

/// Stage 5 (registration) config subtree, plus
/// [`crate::star_measure::MEASURE_VERSION`] (Tier C Task 3, ruling
/// C-6): a mono frame's registration star list can now come straight from
/// Measure's own accepted PSF fits (`stacking::register::detect::
/// stars_from_fits`) instead of a fresh detection, so a fitter change —
/// which changes what those fits SAY — has to re-register every mono set
/// exactly the way it already re-measures and re-normalizes them (the same
/// reasoning [`measurement_subtree`]/[`normalization_subtree`] already
/// follow). The first run after this fold-in re-registers every set once
/// on purpose, rewriting every `registered` artifact
/// (perf tier A Task 6a) and re-running every downstream stage that reads
/// it (Normalize, Integrate).
///
/// It also carries [`crate::stacking::register::align::ALIGN_VERSION`]
/// (`alignVersion`, robust quad seed RQ-5): what `align` returns for an
/// unchanged star list (the seed, the coverage gate) is no config field
/// either, so a change in it moves this hash the way a fitter change does —
/// every set re-registers once, and Calibrate and Measure stay cached.
pub fn registration_subtree(cfg: &AlgorithmConfig) -> serde_json::Value {
    let mut subtree = registration_subtree_with_versions(cfg, MEASURE_VERSION, ALIGN_VERSION);
    fold_measure_stage_version(&mut subtree, MEASURE_STAGE_VERSION);
    subtree
}

/// [`registration_subtree`] with both versions supplied, so a test can prove
/// the hash follows each (nothing else should call this with anything but
/// [`MEASURE_VERSION`] and [`ALIGN_VERSION`]). The measure-version pin
/// goes through [`registration_subtree_with_measure_version`], which
/// keeps the shape from before the fold.
// doc(hidden): public only for Athenaeum core's pinned hash tests; a stage hash built at another version
// is not API, so the CLI never calls it.
#[doc(hidden)]
pub fn registration_subtree_with_versions(
    cfg: &AlgorithmConfig,
    measure_version: u32,
    align_version: u32,
) -> serde_json::Value {
    let mut subtree = registration_subtree_with_measure_version(cfg, measure_version);
    subtree["alignVersion"] = serde_json::json!(align_version);
    subtree
}

/// [`registration_subtree`] with the measure version supplied and no
/// `alignVersion` — see [`measurement_subtree_with_measure_version`].
// doc(hidden): public only for Athenaeum core's pinned hash tests; a stage hash built at another version
// is not API, so the CLI never calls it.
#[doc(hidden)]
pub fn registration_subtree_with_measure_version(
    cfg: &AlgorithmConfig,
    measure_version: u32,
) -> serde_json::Value {
    serde_json::json!({
        "registration": cfg.registration,
        "measureVersion": measure_version,
    })
}

/// Stage 6 (local normalization, M2) config subtree: the whole
/// `normalization` block (global output/rejection choice AND the `local`
/// block — a change to either invalidates a stored `.athln`/reference; this
/// already covers the PSF model [`crate::stacking::ln::normalize_frame`]
/// actually hands [`crate::stacking::ln::scale::relative_scale`], which is
/// `normalization.local.psfModel`) plus `measurement.maxStars` — the ONE
/// genuinely extra fold-in, since it is the star limit `relative_scale` uses
/// for both planes but lives under `measurement`, not `normalization`. Also
/// [`crate::star_measure::MEASURE_VERSION`]: a change to what the star fit
/// accepts silently changes every `.athln`, and no config field moves when it
/// does (ruling R-M4a-15). It also carries
/// [`crate::stacking::ln::LN_MODEL_VERSION`] (`lnModelVersion`): a change in
/// what an existing config's LN model produces moves the hashes the same way.
/// `integration.rangeLow` / `rangeHigh` are in it when set: the LN reference is
/// integrated within them ([`crate::stacking::ln::reference::build_reference`]).
pub fn normalization_subtree(cfg: &AlgorithmConfig) -> serde_json::Value {
    let mut subtree = normalization_subtree_with_measure_version(cfg, MEASURE_VERSION);
    fold_measure_stage_version(&mut subtree, MEASURE_STAGE_VERSION);
    subtree
}

/// [`normalization_subtree`] with the measure version supplied — see
/// [`measurement_subtree_with_measure_version`].
// doc(hidden): public only for Athenaeum core's pinned hash tests; a stage hash built at another version
// is not API, so the CLI never calls it.
#[doc(hidden)]
pub fn normalization_subtree_with_measure_version(
    cfg: &AlgorithmConfig,
    measure_version: u32,
) -> serde_json::Value {
    // LN measures its integrated reference plane with the stack's options, the block's floor among them
    let mut subtree = serde_json::json!({
        "normalization": canonical_normalization(cfg),
        "measurement": {
            "maxStars": cfg.measurement.max_stars,
        },
        "measureVersion": measure_version,
        "lnModelVersion": crate::stacking::ln::LN_MODEL_VERSION,
    });
    fold_registration_block(&mut subtree, cfg);
    // the reference is integrated within the group's own range; a bound that is off adds nothing
    for (key, bound) in [("rangeLow", cfg.integration.range_low), ("rangeHigh", cfg.integration.range_high)] {
        if let Some(bound) = bound {
            subtree[key] = serde_json::json!(bound);
        }
    }
    subtree
}

/// The normalization block as the LN hashes see it (L-19): `scale`,
/// `scaleMode` and `gridSize` leave it - their effect reaches the hashes as
/// the resolved-scale token - so auto <-> fixed at the same resolved value
/// invalidates nothing.
fn canonical_normalization(cfg: &AlgorithmConfig) -> serde_json::Value {
    let mut v = serde_json::to_value(&cfg.normalization).expect("NormalizationConfig serializes");
    if let Some(local) = v.get_mut("local").and_then(|l| l.as_object_mut()) {
        for key in ["scale", "scaleMode", "gridSize"] {
            local.remove(key);
        }
        // The aperture only matters under the common aperture (spec §7).
        if cfg.normalization.local.flux_estimator
            != crate::stacking::integrate::LnFluxEstimator::CommonAperture
        {
            local.remove("aperture");
        }
    }
    v
}

/// The range [`resolve_algorithm`] clamps [`MeasurementConfig::detection_threshold`]
/// to: the matched filter's own (`seeds::MIN_THRESHOLD`..=`MAX_THRESHOLD`, 2 to 20 σ; Analysis offers the same),
/// enforced on the backend too because a stored or hand-edited document never went through the field that offers it.
pub const MIN_DETECTION_THRESHOLD: f64 = crate::star_measure::seeds::MIN_THRESHOLD;
/// The largest [`MeasurementConfig::detection_threshold`] [`resolve_algorithm`] keeps.
pub const MAX_DETECTION_THRESHOLD: f64 = crate::star_measure::seeds::MAX_THRESHOLD;

/// The range [`resolve_algorithm`] clamps
/// [`crate::stacking::register::RegistrationConfig::tps_smoothing`] to —
/// the same 0–10 Athenaeum's Register panel field offers (M4c Task 4 fix round 1,
/// minor 5). Enforced on the backend for the same reason as
/// `detectionThreshold`: a stored or hand-edited document never went through
/// that field, and a negative or non-finite λ would otherwise make
/// `ThinPlateSpline::fit` refuse EVERY frame's spline one at a time, with
/// a per-frame note instead of one honest warning about the config.
pub const MIN_TPS_SMOOTHING: f64 = 0.0;
/// The largest `tps_smoothing` [`resolve_algorithm`] keeps.
pub const MAX_TPS_SMOOTHING: f64 = 10.0;

/// The algorithm half of Athenaeum's config resolution (its `resolve_config` runs the app half, the grouping clamps
/// and the version, then this): the `tpsSmoothing` clamp, the large-scale filter's two integer clamps, then
/// [`resolve_ln_fields`] (the selection's ranges, the LN fields and the detection-threshold clamp). A value out of range is clamped with one
/// `warn!` each. Idempotent. A config resolved here runs and hashes as Athenaeum would run and hash it.
pub fn resolve_algorithm(config: &mut AlgorithmConfig) {
    config.registration.tps_smoothing = clamp_tps_smoothing(config.registration.tps_smoothing);
    // M4c Task 3: the same backend guard for the large-scale filter's two
    // integers. Out of range these are not preferences but a broken filter
    // — the window doubles with every layer, so a hand-edited
    // `protectedLayers: 40` would ask for a 2^41-wide window (and shift a
    // `usize` past its width), and a large `growth` grows every structure
    // by a disc of that radius. The UI's own fields already offer exactly
    // these ranges.
    if !(MIN_PROTECTED_LAYERS..=MAX_PROTECTED_LAYERS)
        .contains(&config.integration.large_scale.protected_layers)
    {
        let clamped = config
            .integration
            .large_scale
            .protected_layers
            .clamp(MIN_PROTECTED_LAYERS, MAX_PROTECTED_LAYERS);
        warn!(
            value = config.integration.large_scale.protected_layers,
            clamped, "stacking config: protectedLayers out of range; clamped"
        );
        config.integration.large_scale.protected_layers = clamped;
    }
    if config.integration.large_scale.growth > MAX_GROWTH {
        warn!(
            value = config.integration.large_scale.growth,
            clamped = MAX_GROWTH,
            "stacking config: growth above the maximum; clamped"
        );
        config.integration.large_scale.growth = MAX_GROWTH;
    }
    resolve_ln_fields(config);
}

/// The smallest and largest [`SelectionConfig::max_streak_share`] [`resolve_algorithm`] keeps.
pub const STREAK_SHARE_RANGE: (f64, f64) = (0.25, 0.75);
/// The smallest and largest [`SelectionConfig::streak_cover`] [`resolve_algorithm`] keeps.
pub const STREAK_COVER_RANGE: (f64, f64) = (0.25, 0.8);
/// The smallest and largest [`SelectionConfig::max_ring_share`] [`resolve_algorithm`] keeps.
pub const RING_SHARE_RANGE: (f64, f64) = (0.3, 0.9);
/// The smallest and largest [`SelectionConfig::max_elongation_px`], in pixels, [`resolve_algorithm`] keeps.
pub const ELONGATION_PX_RANGE: (f64, f64) = (0.1, 20.0);

/// `value` into `range`, a NaN to its minimum (`!(x >= MIN)`, as the other clamps), with one `warn!` when it moves.
fn clamp_bar(name: &'static str, value: f64, range: (f64, f64)) -> f64 {
    let clamped = if !(value >= range.0) {
        range.0
    } else if value > range.1 {
        range.1
    } else {
        value
    };
    if clamped.to_bits() != value.to_bits() {
        warn!(value, clamped, "stacking config: {name} out of range; clamped");
    }
    clamped
}

/// The documented ranges of the selection's gross bars and its elongation cap (Athenaeum #29): the user's strictness is
/// bounded, a hand-edited or stored value outside it is clamped. A bar that is off (`None`) stays off. Idempotent.
fn resolve_selection_bars(sel: &mut SelectionConfig) {
    if let Some(v) = sel.max_streak_share {
        sel.max_streak_share = Some(clamp_bar("selection.maxStreakShare", v, STREAK_SHARE_RANGE));
    }
    sel.streak_cover = clamp_bar("selection.streakCover", sel.streak_cover, STREAK_COVER_RANGE);
    if let Some(v) = sel.max_ring_share {
        sel.max_ring_share = Some(clamp_bar("selection.maxRingShare", v, RING_SHARE_RANGE));
    }
    if let Some(v) = sel.max_elongation_px {
        sel.max_elongation_px = Some(clamp_bar("selection.maxElongationPx", v, ELONGATION_PX_RANGE));
    }
}

/// L-9 and the spec §6 clamps for the LN fields (and the `detectionThreshold` clamp), and the selection's ranges (the
/// gross bars and the elongation cap, Athenaeum #29 part 2 review r1), on any config that came from storage or from a
/// caller (a stored config, a plan override, a decoded user preset, the CLI's `--set`): every entry point resolves the
/// selection alike. Idempotent.
pub fn resolve_ln_fields(config: &mut AlgorithmConfig) {
    resolve_selection_bars(&mut config.selection);
    // The threshold clamp rides the same shared resolver, so a plan override or
    // a decoded preset cannot carry an out-of-range value past resolve_config.
    config.measurement.detection_threshold = clamp_detection_threshold(config.measurement.detection_threshold);
    use crate::stacking::integrate::LnScaleMode;
    use crate::stacking::ln::{effective_scale_mode, snap_ln_scale, MAX_GRID_SIZE, MIN_GRID_SIZE};
    let local = &mut config.normalization.local;
    if local.scale_mode.is_none() {
        let mode = effective_scale_mode(local);
        tracing::debug!(
            scale = local.scale,
            ln_scale_mode = mode.as_str(),
            "stacking config: legacy LN scale resolved"
        );
        local.scale_mode = Some(mode);
    }
    if local.scale_mode == Some(LnScaleMode::Fixed) {
        let snapped = snap_ln_scale(local.scale as f64);
        if snapped != local.scale {
            warn!(
                value = local.scale,
                clamped = snapped,
                "stacking config: LN scale is not a supported size; snapped"
            );
            local.scale = snapped;
        }
    }
    if !(MIN_GRID_SIZE..=MAX_GRID_SIZE).contains(&local.grid_size) {
        let clamped = local.grid_size.clamp(MIN_GRID_SIZE, MAX_GRID_SIZE);
        warn!(
            value = local.grid_size,
            clamped, "stacking config: LN gridSize out of range; clamped"
        );
        local.grid_size = clamped;
    }
    let sel = &mut local.star_selection;
    // `!(x >= MIN)` so a NaN clamps to the minimum too.
    if !(sel.min_peak_snr >= 5.0) || sel.min_peak_snr > 200.0 {
        let clamped = if sel.min_peak_snr > 200.0 { 200.0 } else { 5.0 };
        warn!(
            value = sel.min_peak_snr,
            clamped, "stacking config: LN starSelection.minPeakSnr out of range; clamped"
        );
        sel.min_peak_snr = clamped;
    }
    if !(20..=5000).contains(&sel.max_stars) {
        let clamped = sel.max_stars.clamp(20, 5000);
        warn!(
            value = sel.max_stars,
            clamped, "stacking config: LN starSelection.maxStars out of range; clamped"
        );
        sel.max_stars = clamped;
    }
    if !(sel.saturation >= 0.5) || sel.saturation > 1.0 {
        let clamped = if sel.saturation > 1.0 { 1.0 } else { 0.5 };
        warn!(
            value = sel.saturation,
            clamped, "stacking config: LN starSelection.saturation out of range; clamped"
        );
        sel.saturation = clamped;
    }
}

/// [`MeasurementConfig::detection_threshold`] into
/// `[MIN_DETECTION_THRESHOLD, MAX_DETECTION_THRESHOLD]`, warning when it moves.
///
/// The UI's own field already offers exactly that range; this is the
/// backend's guard for a value that never went through it — a stored
/// document, a hand-edited one, or a caller building the struct directly.
/// Out of range it is not a preference but a broken detector: at `0` or
/// below, every pixel clears the level, and at an infinity none does.
///
/// `!(x >= MIN)` rather than `x < MIN` so a NaN clamps too (every
/// comparison against NaN is false) — the same shape the exposure-tolerance
/// floor uses. JSON cannot express NaN or an infinity (`serde_json` rejects
/// both the literals and out-of-range magnitudes such as `1e309`), so that
/// arm only ever fires for a programmatic caller; it is cheap and it means
/// the value handed to the detector is finite by construction.
pub fn clamp_detection_threshold(value: f64) -> f64 {
    if !(value >= MIN_DETECTION_THRESHOLD) {
        warn!(
            detection_threshold = value,
            min = MIN_DETECTION_THRESHOLD,
            "stacking config: detectionThreshold below the minimum; clamped"
        );
        return MIN_DETECTION_THRESHOLD;
    }
    if value > MAX_DETECTION_THRESHOLD {
        warn!(
            detection_threshold = value,
            max = MAX_DETECTION_THRESHOLD,
            "stacking config: detectionThreshold above the maximum; clamped"
        );
        return MAX_DETECTION_THRESHOLD;
    }
    value
}

/// [`MIN_TPS_SMOOTHING`]..=[`MAX_TPS_SMOOTHING`], with the one-time
/// `warn!` the other clamps use. `!(value >= MIN)` rather than
/// `value < MIN` so a NaN clamps too — every comparison against NaN is
/// false, and a NaN λ would sink every spline in the run.
pub fn clamp_tps_smoothing(value: f64) -> f64 {
    if !(value >= MIN_TPS_SMOOTHING) {
        warn!(
            value,
            min = MIN_TPS_SMOOTHING,
            "stacking config: tpsSmoothing below the minimum; clamped"
        );
        return MIN_TPS_SMOOTHING;
    }
    if value > MAX_TPS_SMOOTHING {
        warn!(
            value,
            max = MAX_TPS_SMOOTHING,
            "stacking config: tpsSmoothing above the maximum; clamped"
        );
        return MAX_TPS_SMOOTHING;
    }
    value
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::capture_logs;
    use crate::integration::stats::ScaleEstimator;

    /// The LN reference is integrated within the group's range, so a bound set after a first run (Range low 0 for
    /// frames with black borders) must not read the reference made without it.
    #[test]
    fn the_range_bounds_are_on_the_normalization_hash_only_when_set() {
        let off = AlgorithmConfig::default();
        let (mut low, mut high) = (off.clone(), off.clone());
        low.integration.range_low = Some(0.0);
        high.integration.range_high = Some(0.9);
        let base = normalization_subtree(&off);
        assert!(base.get("rangeLow").is_none() && base.get("rangeHigh").is_none());
        assert_eq!(normalization_subtree(&low)["rangeLow"], 0.0);
        assert_eq!(normalization_subtree(&high)["rangeHigh"], 0.9);
        assert_eq!(measurement_subtree(&low), measurement_subtree(&off));
        assert_eq!(registration_subtree(&low), registration_subtree(&off));
    }

    /// Task 14: `normalization.local.psfModel` (the one fit has no model choice) is accepted on decode and dropped,
    /// whatever its shape; the config reads as if it had never been there and does not write it back.
    #[test]
    fn a_config_with_local_psf_model_decodes() {
        let with: AlgorithmConfig = serde_json::from_value(serde_json::json!({
            "normalization": { "local": { "enabled": true, "scale": 512, "psfModel": { "moffat4": null } } }
        }))
        .expect("a config with a local psfModel decodes");
        let without: AlgorithmConfig = serde_json::from_value(serde_json::json!({
            "normalization": { "local": { "enabled": true, "scale": 512 } }
        }))
        .unwrap();
        assert_eq!(with, without);
        let plain: AlgorithmConfig =
            serde_json::from_value(serde_json::json!({ "normalization": { "local": {} } })).unwrap();
        assert!(with.normalization.local.enabled);
        assert_eq!(with.normalization.local.scale, 512);
        for shape in [serde_json::json!("moffat4"), serde_json::json!(3), serde_json::Value::Null] {
            let odd: AlgorithmConfig = serde_json::from_value(serde_json::json!({
                "normalization": { "local": { "psfModel": shape } }
            }))
            .expect("a psfModel of any shape decodes");
            assert_eq!(odd, plain);
        }
        let written = serde_json::to_string(&with).unwrap();
        assert!(!written.contains("psfModel"), "{written}");
    }

    /// Task 14: the LN hashes fold no β and no PSF model: a config that still carries `psfModel` hashes as one that
    /// never did, and nothing in the folded subtree names a model or a β.
    #[test]
    fn the_ln_hash_folds_no_beta() {
        let with: AlgorithmConfig = serde_json::from_value(serde_json::json!({
            "normalization": { "local": { "enabled": true, "psfModel": { "moffat": 3.0 }, "referenceBeta": 3.0 } }
        }))
        .unwrap();
        let without: AlgorithmConfig = serde_json::from_value(serde_json::json!({
            "normalization": { "local": { "enabled": true } }
        }))
        .unwrap();
        let (a, b) = (normalization_subtree(&with), normalization_subtree(&without));
        assert_eq!(a, b);
        let text = a.to_string().to_lowercase();
        for word in ["beta", "psfmodel", "moffat"] {
            assert!(!text.contains(word), "the subtree names {word}: {text}");
        }
    }

    /// A whole Athenaeum stacking configuration document parses into the algorithm sections: the other sections
    /// (grouping, reference, output, paths and the version) are ignored, and the seven it reads come out as the defaults.
    #[test]
    fn a_whole_default_stacking_document_parses_into_the_default_algorithm_config() {
        let text = include_str!("../../tests/fixtures/stacking-config-default.json");
        let parsed: AlgorithmConfig = serde_json::from_str(text).expect("the fixture parses");
        assert_eq!(parsed, AlgorithmConfig::default());
        assert_eq!(algorithm_preset(StackingPreset::Default), AlgorithmConfig::default());
    }

    #[test]
    fn the_presets_differ_from_the_default_where_they_say_they_do() {
        let fast = algorithm_preset(StackingPreset::FastPreview);
        assert_eq!(fast.registration.interpolation, Interpolation::Bilinear);
        assert_eq!(fast.normalization.rejection, RejectionNormalization::ScaleZeroOffset);
        let max = algorithm_preset(StackingPreset::MaximumQuality);
        assert!(max.drizzle.enabled && max.drizzle.scale == 2);
        assert!(max.normalization.local.enabled && max.integration.write_rejection_maps);
        assert_eq!(max.registration.distortion, DistortionChoice::Polynomial3);
    }

    #[test]
    fn the_calibration_subtree_drops_the_output_format_and_pins_the_grouping_tolerance() {
        let mut cfg = AlgorithmConfig::default();
        let subtree = calibration_subtree(&cfg);
        assert!(subtree["calibration"].get("format").is_none());
        assert_eq!(
            subtree["grouping"]["exposureToleranceSec"],
            serde_json::json!(CALIBRATION_HASH_GROUPING_TOLERANCE_SEC)
        );
        cfg.calibration.format = crate::fits_writer::OutputFormat::Xisf;
        assert_eq!(calibration_subtree(&cfg), subtree, "the container moves no stage hash");
    }

    /// The algorithm half of Athenaeum's `resolve_config` (pinned there before it moved): every preset is already
    /// resolved, an out-of-range value is brought into range, and a second pass changes nothing.
    #[test]
    fn resolve_algorithm_keeps_every_preset_clamps_out_of_range_values_and_is_idempotent() {
        for p in [StackingPreset::Default, StackingPreset::FastPreview, StackingPreset::MaximumQuality] {
            let mut cfg = algorithm_preset(p);
            resolve_algorithm(&mut cfg);
            assert_eq!(cfg, algorithm_preset(p), "{p:?}");
        }
        let mut cfg = AlgorithmConfig::default();
        cfg.registration.tps_smoothing = f64::NAN;
        cfg.integration.large_scale.protected_layers = 40;
        cfg.integration.large_scale.growth = 9;
        cfg.measurement.detection_threshold = 500.0;
        cfg.normalization.local.scale_mode = None;
        cfg.normalization.local.scale = 700;
        cfg.normalization.local.grid_size = 0;
        cfg.normalization.local.star_selection.saturation = 2.0;
        resolve_algorithm(&mut cfg);
        assert_eq!(cfg.registration.tps_smoothing, MIN_TPS_SMOOTHING);
        assert_eq!(cfg.integration.large_scale.protected_layers, MAX_PROTECTED_LAYERS);
        assert_eq!(cfg.integration.large_scale.growth, MAX_GROWTH);
        assert_eq!(cfg.measurement.detection_threshold, MAX_DETECTION_THRESHOLD);
        assert_eq!(cfg.normalization.local.scale_mode, Some(crate::stacking::integrate::LnScaleMode::Fixed));
        assert_eq!(cfg.normalization.local.scale, 768, "700 px snaps to the nearest supported size");
        assert_eq!(cfg.normalization.local.grid_size, crate::stacking::ln::MIN_GRID_SIZE);
        assert_eq!(cfg.normalization.local.star_selection.saturation, 1.0);
        let once = cfg.clone();
        resolve_algorithm(&mut cfg);
        assert_eq!(cfg, once);
    }

    /// Athenaeum #29 part 2: the selection's gross bars and its elongation cap are clamped into their documented ranges,
    /// a bar that is off stays off, a NaN reads the minimum, and the defaults are inside the ranges.
    #[test]
    fn resolve_algorithm_clamps_the_selection_bars_into_their_ranges() {
        let mut cfg = AlgorithmConfig::default();
        let before = cfg.selection;
        resolve_algorithm(&mut cfg);
        assert_eq!(cfg.selection, before, "the defaults are in range");
        cfg.selection.max_streak_share = Some(0.9);
        cfg.selection.streak_cover = 0.1;
        cfg.selection.max_ring_share = Some(0.1);
        cfg.selection.max_elongation_px = Some(50.0);
        resolve_algorithm(&mut cfg);
        let s = cfg.selection;
        assert_eq!((s.max_streak_share, s.streak_cover, s.max_ring_share, s.max_elongation_px), (Some(0.75), 0.25, Some(0.3), Some(20.0)));
        cfg.selection.max_elongation_px = Some(0.0);
        cfg.selection.max_streak_share = None;
        cfg.selection.streak_cover = f64::NAN;
        cfg.selection.max_ring_share = Some(f64::NAN);
        resolve_algorithm(&mut cfg);
        let s = cfg.selection;
        assert_eq!((s.max_streak_share, s.streak_cover, s.max_ring_share, s.max_elongation_px), (None, 0.25, Some(0.3), Some(0.1)));
        let once = cfg.clone();
        resolve_algorithm(&mut cfg);
        assert_eq!(cfg, once);
        // Review r1: the shared path (a plan override, a decoded preset) clamps the selection too.
        let mut shared = AlgorithmConfig::default();
        shared.selection.max_elongation_px = Some(0.0);
        shared.selection.max_streak_share = Some(0.9);
        resolve_ln_fields(&mut shared);
        assert_eq!((shared.selection.max_elongation_px, shared.selection.max_streak_share), (Some(0.1), Some(0.75)));
    }

    /// The six keys the measurement section lost (the one yardstick, #5): a stored config that carries them still
    /// decodes, the values are dropped whatever their shape, and the section reads as if they had never been there.
    #[test]
    fn a_stored_config_with_removed_fields_decodes() {
        let old = serde_json::json!({
            "weightMode": "psfSnr",
            "maxStars": 5000,
            "detectionSigma": 20.0,
            "psfModel": { "moffat4": null },
            "seedSource": "peak",
            "seedDetector": "matchedFilter",
            "seedThreshold": 5.0,
            "seedPrefilter": true,
            "fitStars": 4000,
        });
        let decoded: MeasurementConfig = serde_json::from_value(old).expect("a stored config with removed fields decodes");
        let plain: MeasurementConfig = serde_json::from_value(serde_json::json!({
            "weightMode": "psfSnr", "maxStars": 5000, "detectionThreshold": 5.0,
        }))
        .unwrap();
        assert_eq!(decoded, plain);
        assert_eq!(decoded.max_stars, 5000);
        assert_eq!(decoded.detection_threshold, 5.0, "the seed threshold maps in; the peak level is dropped");
        // A null, an absent key and a wrong-typed value of a removed key all drop the same.
        let odd: MeasurementConfig =
            serde_json::from_value(serde_json::json!({ "fitStars": null, "seedThreshold": "x", "psfModel": 3 })).unwrap();
        assert_eq!(odd, MeasurementConfig::default());
        // They are gone from what is serialized, so the measurement hash moves once and then stays.
        let written = serde_json::to_value(&decoded).unwrap();
        let keys: Vec<&str> = written.as_object().unwrap().keys().map(String::as_str).collect();
        for gone in ["psfModel", "seedSource", "seedDetector", "seedThreshold", "seedPrefilter", "fitStars", "detectionSigma"] {
            assert!(!keys.contains(&gone), "{gone} is still written: {keys:?}");
        }
        let mut with = AlgorithmConfig::default();
        with.measurement = decoded;
        let mut without = AlgorithmConfig::default();
        without.measurement = plain;
        assert_eq!(measurement_subtree(&with), measurement_subtree(&without));
        let whole: AlgorithmConfig = serde_json::from_value(serde_json::json!({
            "measurement": { "seedSource": "structure", "fitStars": 2000 }
        }))
        .unwrap();
        assert_eq!(whole, AlgorithmConfig::default());
    }

    /// Spec 7: the star limit enters the Measure stage hash (it changes which stars carry weight), and so does the
    /// stage version; a limit alone moves the measurement hash and nothing else about the document.
    #[test]
    fn the_star_limit_folds_into_the_measure_stage_hash() {
        let base = AlgorithmConfig::default();
        let mut other = base.clone();
        other.measurement.max_stars = 1000;
        let (a, b) = (measurement_subtree(&base), measurement_subtree(&other));
        assert_eq!(a["measurement"]["maxStars"], serde_json::json!(9000));
        assert_eq!(b["measurement"]["maxStars"], serde_json::json!(1000));
        assert_ne!(a, b);
        let mut c = a.clone();
        c["measurement"]["maxStars"] = serde_json::json!(1000);
        // the registration budget (2000) rides both hashes (#37): the limit alone is the difference
        assert_eq!(a["registrationBlock"], b["registrationBlock"]);
        assert_eq!(b["registrationBlock"]["stars"], serde_json::json!(2000));
        assert_eq!(c, b, "the limit is the only difference");
        assert_eq!(a["measureStageVersion"], serde_json::json!(MEASURE_STAGE_VERSION));
        assert_eq!(a["fitsArtifactVersion"], serde_json::json!(4));
        // The weighting is not folded: it never re-measures.
        let mut weighted = base.clone();
        weighted.measurement.weight_mode = WeightMode::PsfSnr;
        assert_eq!(measurement_subtree(&weighted), a);
        let mut formula = base.clone();
        formula.measurement.formula.fwhm += 1.0;
        assert_eq!(measurement_subtree(&formula), a, "a changed formula");
        let mut keyword = base.clone();
        keyword.measurement.keyword.push('X');
        assert_eq!(measurement_subtree(&keyword), a, "a changed weight keyword");
        // The detection threshold is folded: it changes the list.
        let mut sharper = base.clone();
        sharper.measurement.detection_threshold = 4.0;
        assert_ne!(measurement_subtree(&sharper), a);
    }

    /// Spec 4.9 and 6: the star limit is 10 to 1 000 000 voters. A value typed by the user (`check_star_limit`, which
    /// `--set` and the Settings field call) outside is refused with its error, never clamped.
    #[test]
    fn a_star_limit_of_9_is_refused() {
        assert_eq!(check_star_limit(10).unwrap(), 10);
        assert_eq!(check_star_limit(1_000_000).unwrap(), 1_000_000);
        for bad in [0usize, 9, 1_000_001] {
            let e = check_star_limit(bad).expect_err("a star limit outside 10..=1000000 is refused");
            assert_eq!((e.value, e.min, e.max), (bad, 10, 1_000_000));
            let text = e.to_string();
            assert!(text.contains("maxStars") && text.contains(&bad.to_string()) && text.contains("10") && text.contains("1000000"), "{text}");
        }
    }

    /// Ruling (2) of the Task 11b review: a STORED document never fails to decode for its star limit (the old stacking
    /// field allowed 1 and up, with no maximum, and a fit cap meant fits, not voters): it is clamped with a warning.
    #[test]
    fn a_stored_star_limit_outside_the_range_is_clamped_with_a_warning() {
        for (stored, kept) in [(5u64, 10usize), (0, 10), (9, 10), (2_000_000, 1_000_000), (1_000_001, 1_000_000), (10, 10), (1_000_000, 1_000_000)] {
            let (c, logs) = capture_logs(|| {
                serde_json::from_value::<MeasurementConfig>(serde_json::json!({ "maxStars": stored }))
                    .expect("a stored star limit never fails the decode")
            });
            assert_eq!(c.max_stars, kept, "stored {stored}");
            let clamped = kept as u64 != stored;
            assert_eq!(logs.contains("star limit") && logs.contains("clamped"), clamped, "stored {stored}: {logs}");
            let (whole, _) = capture_logs(|| {
                serde_json::from_value::<AlgorithmConfig>(serde_json::json!({ "measurement": { "maxStars": stored } }))
                    .expect("and not inside a whole config")
            });
            assert_eq!(whole.measurement.max_stars, kept);
        }
    }

    /// Nit of the review: a `maxStars` that is not a whole non-negative number (9000.5, -5, "9000") cannot be clamped;
    /// the decode refuses it AND logs it at error where the config is decoded.
    #[test]
    fn a_stored_star_limit_that_is_not_an_integer_is_logged_and_refused() {
        for bad in [serde_json::json!(9000.5), serde_json::json!(-5), serde_json::json!("9000"), serde_json::json!(true)] {
            let (res, logs) = capture_logs(|| serde_json::from_value::<MeasurementConfig>(serde_json::json!({ "maxStars": bad })));
            let err = res.expect_err("not a whole non-negative number").to_string();
            assert!(err.contains("maxStars"), "{err}");
            assert!(logs.contains("maxStars") && logs.contains("not a whole"), "{bad}: {logs}");
        }
    }

    /// Ruling (1) of the Task 11b review: the threshold that ran before the one yardstick was `seedThreshold` (default
    /// 6); `detectionSigma` was the old peak detector's level (default 20) and never reached the matched filter. A
    /// document written before carries `seedThreshold` and `detectionSigma`; the key the config reads now is
    /// `detectionThreshold`.
    #[test]
    fn a_stored_document_maps_its_seed_threshold_to_the_detection_threshold_and_drops_detection_sigma() {
        let decode = |v: serde_json::Value| serde_json::from_value::<MeasurementConfig>(v).unwrap().detection_threshold;
        // Athenaeum's stored default.
        assert_eq!(decode(serde_json::json!({ "detectionSigma": 20.0, "seedSource": "matchedFilter", "seedThreshold": 6.0 })), 6.0);
        // The peak level alone is never the threshold.
        assert_eq!(decode(serde_json::json!({ "detectionSigma": 20.0 })), 6.0);
        assert_eq!(decode(serde_json::json!({ "detectionSigma": 7.5 })), 6.0);
        // A user's seed threshold is kept.
        assert_eq!(decode(serde_json::json!({ "detectionSigma": 20.0, "seedThreshold": 4.5 })), 4.5);
        // The new key wins over both old ones.
        assert_eq!(decode(serde_json::json!({ "detectionThreshold": 8.0 })), 8.0);
        assert_eq!(decode(serde_json::json!({ "detectionThreshold": 8.0, "detectionSigma": 20.0, "seedThreshold": 3.0 })), 8.0);
        assert_eq!(decode(serde_json::json!({})), 6.0);
        // A mapped seed threshold is clamped to 2..=20 with a warning; a wrong-typed one reads as absent.
        let (kept, logs) = capture_logs(|| decode(serde_json::json!({ "seedThreshold": 50.0 })));
        assert_eq!(kept, MAX_DETECTION_THRESHOLD);
        assert!(logs.contains("detectionThreshold") && logs.contains("clamped"), "{logs}");
        assert_eq!(decode(serde_json::json!({ "seedThreshold": 0.5 })), MIN_DETECTION_THRESHOLD);
        assert_eq!(decode(serde_json::json!({ "seedThreshold": "x" })), 6.0);
        // What is written is the new key only.
        let written = serde_json::to_value(MeasurementConfig::default()).unwrap();
        assert_eq!(written["detectionThreshold"], serde_json::json!(6.0));
        for gone in ["detectionSigma", "seedThreshold"] {
            assert!(written.get(gone).is_none(), "{gone} is still written");
        }
        // The default fixture (Athenaeum's shape) decodes to the default.
        let fixture: AlgorithmConfig =
            serde_json::from_str(include_str!("../../tests/fixtures/stacking-config-default.json")).unwrap();
        assert_eq!(fixture.measurement.detection_threshold, 6.0);
    }

    #[test]
    fn the_stacking_star_limit_defaults_to_9000() {
        assert_eq!(MeasurementConfig::default().max_stars, 9_000);
        let absent: MeasurementConfig = serde_json::from_value(serde_json::json!({})).unwrap();
        assert_eq!(absent.max_stars, 9_000);
        let opts = AlgorithmConfig::default().measure_options();
        assert_eq!((opts.max_stars, opts.scale_estimator), (9_000, ScaleEstimator::Bwmv));
        // the block's floor is registration's budget and its cuts
        let d = AlgorithmConfig::default().registration.detection;
        assert_eq!(opts.block_floor.stars, 2_000);
        assert_eq!(opts.block_floor.max_eccentricity, f64::from(d.max_eccentricity));
        assert_eq!(opts.block_floor.min_fit_snr, f64::from(d.min_snr));
    }

    /// Athenaeum #37 (Codex r2 P1-1): the block's floor is on the hash at every limit and every positive budget, because
    /// a voter need not pass registration's cuts, so the floor can bind whatever B is against ⌈N / 2⌉. It holds B and
    /// registration's two cuts (at the shipped N 9000 and B 2000 as well); only B 0 leaves the key out.
    #[test]
    fn the_registration_block_floor_is_on_the_measure_and_normalization_hashes_at_every_positive_budget() {
        let key = "registrationBlock";
        let at = |n: usize, b: usize| {
            let mut c = AlgorithmConfig::default();
            c.measurement.max_stars = n;
            c.registration.max_stars = b;
            c
        };
        for subtree in [measurement_subtree, normalization_subtree] {
            // the default: N 9000, B 2000, registration's own cuts
            let default = AlgorithmConfig::default();
            let d = default.registration.detection;
            assert_eq!(
                subtree(&default)[key],
                serde_json::json!({
                    "stars": 2_000,
                    "maxEccentricity": f64::from(d.max_eccentricity),
                    "minFitSnr": f64::from(d.min_snr),
                })
            );
            // B moves the hash, at a limit under twice it and at one far over it ...
            let bound = at(1_000, 2_000);
            assert_ne!(subtree(&bound), subtree(&at(1_000, 3_000)));
            assert_ne!(subtree(&default), subtree(&at(9_000, 3_000)));
            // ... and so does a cut of registration's (it decides which fits count), at either
            for cfg in [&bound, &default] {
                let mut rounder = cfg.clone();
                rounder.registration.detection.max_eccentricity = 0.5;
                assert_ne!(subtree(cfg), subtree(&rounder));
                let mut cleaner = cfg.clone();
                cleaner.registration.detection.min_snr = 20.0;
                assert_ne!(subtree(cfg), subtree(&cleaner));
            }
            // a budget at or under ceil(N / 2) is keyed too: the voters need not pass the cuts
            for (n, b) in [(1_000, 500), (1_000, 400), (1_001, 501), (9_000, 4_500), (9_000, 1)] {
                assert_eq!(subtree(&at(n, b))[key]["stars"], serde_json::json!(b), "N {n} B {b}");
            }
            // B 0 asks nothing: no key, and a cut moves neither hash
            assert!(subtree(&at(1_000, 0)).get(key).is_none());
            let mut rounder = at(1_000, 0);
            rounder.registration.detection.max_eccentricity = 0.5;
            assert_eq!(subtree(&rounder), subtree(&at(1_000, 0)));
        }
        // the registration hash reads B itself (it is a field of `registration`) and gets no key
        assert!(registration_subtree(&at(1_000, 2_000)).get(key).is_none());
    }

    /// One yardstick: the default detection threshold is rustafits' own (6), and the config's value is what the
    /// measurement options carry.
    #[test]
    fn the_detection_threshold_defaults_to_the_one_yardsticks_and_reaches_the_options() {
        assert_eq!(MeasurementConfig::default().detection_threshold, crate::star_measure::DEFAULT_THRESHOLD);
        assert_eq!(MeasurementConfig::default().detection_threshold, 6.0);
        let mut c = AlgorithmConfig::default();
        c.measurement.detection_threshold = 4.5;
        assert_eq!(c.measure_options().detection_threshold, 4.5);
    }

    #[test]
    fn a_measure_stage_version_other_than_one_is_folded_into_a_subtree() {
        let mut subtree = serde_json::json!({});
        fold_measure_stage_version(&mut subtree, 1);
        assert!(subtree.get("measureStageVersion").is_none());
        fold_measure_stage_version(&mut subtree, 2);
        assert_eq!(subtree["measureStageVersion"], serde_json::json!(2));
    }
}
