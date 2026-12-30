//! Group integration driver: the `integration:`/ `normalization:` configuration, the Auto rejection rule resolved per
//! group size, and `integrate_group` — which turns the per-frame measurements and weights into the rejection/output
//! normalization pairs the weighted engine (`integration::engine::integrate_stack`) needs, opens each plane through a
//! `RegisteredSource` (transforms persist, pixels do not), and folds the per-plane `StackOutput`s into one
//! `GroupOutput`.

use std::borrow::Cow;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

use serde::{Deserialize, Serialize};
use tracing::{debug, info, warn};

use crate::geometry::{Linear, PixelMap};
use crate::integration::combine::{Combination, IntegrationRecipe, Rejection};
use crate::integration::engine::{
    integrate_stack, EngineProgress, LocalNormRow, LocalNormRowFactory, StackOutput, StackParams,
};
use crate::integration::expected_noise::{ExpectedNoise, FrameNoise};
use crate::integration::io_policy::IoPolicy;
use crate::integration::registered_source::{MaterializedFrame, RegisteredFrame, RegisteredSource};
use crate::integration::source::{RejectionBitSink, RejectionBitSource};
use crate::integration::stats::{
    output_pair, rejection_pair, NormalizationPair, OutputNormalization, RejectionNormalization,
    ScaleEstimator,
};
use crate::integration::IntegrationError;
use crate::resample::Interpolation;
use crate::stacking::common_area::{common_areas, CommonAreas};
use crate::stacking::common_set;
use crate::stacking::ln::grid::LnScratch;
use crate::stacking::ln::{LnFrameGrids, LnGrid};
use crate::stacking::measure::{
    measure_planes_covered, ChannelMeasurement, FrameMeasurement, MeasureOptions, PlaneMeasurement,
};
use crate::stacking::psf_signal;
use crate::star_measure::domain::ADU_SCALE;
use crate::star_measure::StarFit;
use crate::stacking::rej::{process_large_scale, RejBitmap, RejBitmapSet, RejForcedSource};
use crate::stacking::weights::{best_by_weight, pick_eligible, star_count_ranks, FrameWeight};

/// The integration settings of a stacking run: how samples are combined and rejected, the weight floor and the range
/// limits.
///
/// The `integration` section; every field defaulted, camelCase on the wire.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[serde(rename_all = "camelCase", default)]
pub struct IntegrationConfig {
    /// The master builder's `Combination` — one enum, one spelling
    /// (`"average"`/`"median"`, snake_case per `combine.rs`'s own attribute).
    pub combination: Combination,
    /// Which pixel-rejection method the master uses; `Auto` picks one by the group's frame count.
    pub rejection: RejectionChoice,
    /// The weight floor: a frame whose lowest per-channel normalized weight falls below this is dropped from the
    /// group.
    pub min_weight: f64,
    /// Range rejection on the raw pixel value: reject `raw <= range_low`; `None` (the default) rejects nothing for
    /// being low. A calibrated sample below zero is noise around a dark sky, and a pixel a registered frame does not
    /// cover is NaN, so no floor is needed; nor for the empty border of a frame aligned in another program, which is
    /// found and left out by itself. `Some(0.0)` leaves out every sample at or below 0.
    pub range_low: Option<f64>,
    /// Reject `raw >= range_high`; `None` until the user turns it on.
    pub range_high: Option<f64>,
    /// Also return per-pixel rejection maps (counts of rejected samples) with the master (default off).
    pub write_rejection_maps: bool,
    /// Large-scale (structure-aware) pixel rejection.
    #[serde(default)]
    pub large_scale: LargeScaleRejection,
}

impl Default for IntegrationConfig {
    fn default() -> Self {
        IntegrationConfig {
            combination: Combination::Average,
            rejection: RejectionChoice::Auto,
            min_weight: 0.005,
            range_low: None,
            range_high: None,
            write_rejection_maps: false,
            large_scale: LargeScaleRejection::default(),
        }
    }
}

/// Large-scale (structure-aware) pixel rejection: removes a satellite trail or similar structure as a whole instead of
/// leaving per-pixel speckle.
///
/// The `integration.largeScale` section. When `enabled`, integration runs TWICE: the first pass writes every included
/// frame's per-pixel rejection bitmap, those bitmaps are filtered to the structures big enough to be real (a
/// satellite trail, an aircraft) and grown by `growth` px, and the second pass forces exactly those samples out
/// before any per-pixel algorithm runs — so a trail is removed as the one object it is, not as the speckle the
/// per-pixel tests leave of it.
///
/// **One bit, no side split.** There is one `enabled` and no `low`/`high` pair: the per-frame bitmap format is one
/// bit per pixel — rejected or not — so it does not carry which SIDE a rejection fell on, and processing the two
/// sides separately is not a distinction this data can express.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[serde(rename_all = "camelCase", default)]
pub struct LargeScaleRejection {
    /// Whether large-scale rejection runs (default off); integration then runs twice.
    pub enabled: bool,
    /// The scale selector: structures thinner than roughly `2^layers / 2`
    /// pixels are erased (see [`process_large_scale`]'s own doc for the
    /// exact thresholds — 3 px at `2`, 5 px at `3`, 9 px at `4`). 1–6.
    pub protected_layers: u8,
    /// Radius in pixels of the disc every surviving structure is grown by,
    /// so the structure's own faint edges — which the per-pixel test never
    /// reached — are covered too. 0–4.
    pub growth: u8,
}

impl Default for LargeScaleRejection {
    fn default() -> Self {
        LargeScaleRejection {
            enabled: false,
            protected_layers: 2,
            growth: 2,
        }
    }
}

/// The normalization settings of a stacking run: how frames are matched to the reference for the final combine and for
/// the rejection tests, plus the local-normalization block.
///
/// The `normalization` section. `rejection == `[`RejectionNormalization::Local`]` means `integrate_group` applies the
/// per-frame LN grids (`GroupInput.ln`) as the rejection-normalization pair instead of a global one; a frame with no
/// grid falls back to its own global pair (see [`integrate_planes`]'s own doc). Note the asymmetry between the two
/// normalization axes: local *output* normalization is `local.enabled`, a boolean sibling of `output` — when it
/// doesn't apply, `output` is still there to fall back to. Local *rejection* normalization is instead a **variant
/// of** `RejectionNormalization` itself (`Local`), so there is no separate field left to fall back to —
/// `stats::rejection_pair` resolves `Local` to the same pair `ScaleZeroOffset` would give it, by construction rather
/// than by a fallback field.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[serde(rename_all = "camelCase", default)]
pub struct NormalizationConfig {
    /// How each frame is matched to the reference for the final combine.
    pub output: OutputNormalization,
    /// How each frame is matched to the reference for the rejection tests (default `local`).
    pub rejection: RejectionNormalization,
    /// Informational at this layer: the estimator that produced the stage-3 location/scale is
    /// `MeasureOptions::scale_estimator` — the orchestrator keeps the two equal.
    #[cfg_attr(feature = "ts", ts(as = "crate::integration::stats::ScaleEstimatorTs"))]
    pub scale_estimator: ScaleEstimator,
    /// Local (small-scale) normalization settings.
    #[serde(default)]
    pub local: LocalNormalizationConfig,
}

/// How the LN scale is chosen: derived from the LN geometry (`auto`, the default) or the stored `scale` (`fixed`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[serde(rename_all = "camelCase")]
pub enum LnScaleMode {
    /// The scale is derived from the normalization geometry.
    Auto,
    /// The scale is the stored `scale` value.
    Fixed,
}

impl LnScaleMode {
    /// The serde name, for logs: `"auto"` or `"fixed"`.
    pub fn as_str(self) -> &'static str {
        match self {
            LnScaleMode::Auto => "auto",
            LnScaleMode::Fixed => "fixed",
        }
    }
}

/// The star selection for the LN scale (L-11).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[serde(rename_all = "camelCase", default)]
pub struct LnStarSelection {
    /// The least (peak − background) / σ_local a star must reach in both frames to be used (dimensionless, 5–200).
    pub min_peak_snr: f64,
    /// The most matched star pairs used, brightest first (a count of pairs, 20–5000).
    pub max_stars: u32,
}

impl Default for LnStarSelection {
    fn default() -> Self {
        LnStarSelection {
            min_peak_snr: 40.0,
            max_stars: 500,
        }
    }
}

impl LnStarSelection {
    /// No selection at all: every matched pair, in rank order. Tests only; never stored — it is not valid JSON.
    pub const OFF: LnStarSelection = LnStarSelection {
        min_peak_snr: f64::NEG_INFINITY,
        max_stars: u32::MAX,
    };
}

/// The LN scale's flux definition: the PSF fit's own signal, or a common circular aperture (F1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[serde(rename_all = "camelCase")]
pub enum LnFluxEstimator {
    /// The PSF fit's own model flux.
    PsfSignal,
    // 2026-10-06: F1 growth curve is the default (L-24).
    /// The flux inside one common circular aperture (the default).
    #[default]
    CommonAperture,
}

impl LnFluxEstimator {
    /// The serde name, for logs: `"psfSignal"` or `"commonAperture"`.
    pub fn as_str(self) -> &'static str {
        match self {
            LnFluxEstimator::PsfSignal => "psfSignal",
            LnFluxEstimator::CommonAperture => "commonAperture",
        }
    }
}

/// F1's circle: 2 or 3 x FWHM, or 2 x FWHM with the growth-curve correction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[serde(rename_all = "camelCase")]
pub enum LnAperture {
    /// An aperture of radius 2 x FWHM.
    Fwhm2,
    /// An aperture of radius 3 x FWHM.
    Fwhm3,
    // 2026-10-06: F1 growth curve is the default (L-24).
    /// An aperture of radius 2 x FWHM with the growth-curve correction (the default).
    #[default]
    GrowthCurve,
}

impl LnAperture {
    /// The serde name, for logs: `"fwhm2"`, `"fwhm3"` or `"growthCurve"`.
    pub fn as_str(self) -> &'static str {
        match self {
            LnAperture::Fwhm2 => "fwhm2",
            LnAperture::Fwhm3 => "fwhm3",
            LnAperture::GrowthCurve => "growthCurve",
        }
    }
}

/// The local-normalization settings: whether each frame is matched to the reference region by region (not only by one
/// global level and scale), and how that scale and its stars are chosen.
///
/// The `normalization.local` section. `enabled` turns LN into the OUTPUT normalization for a group; `local_scale` (a
/// scale SPLINE over the stride grid, not just the frame-global `A`, `ln::scale::fit_local_scale` + `ln::a_grid`)
/// stays `false` by default — it only means anything while `enabled` is on; every other field is carried so the block
/// round-trips through a stored config unchanged.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[serde(rename_all = "camelCase", default)]
pub struct LocalNormalizationConfig {
    /// Whether local normalization is the OUTPUT normalization of the group (default off).
    pub enabled: bool,
    /// The local-normalization scale, in pixels, used when `scaleMode` is `fixed`; snapped to the supported list by
    /// `resolve_config`. Read only by `ln::resolve_scale`.
    pub scale: u32,
    /// How the scale is chosen: derived from the geometry or taken from `scale`. `None` only on a document of an old
    /// version (field-level default, so the struct's own default cannot fill it): `resolve_config` turns it into
    /// `Some` by the rule for old documents ([`scale_rule`](crate::stacking::ln::scale_rule)).
    #[serde(default)]
    pub scale_mode: Option<LnScaleMode>,
    /// The automatic scale is the short side of the normalization geometry divided by this (2-8), snapped to the
    /// supported list.
    pub grid_size: u32,
    /// How many of the group's best frames build the local-normalization reference (a count of frames).
    pub reference_frames: u32,
    /// Whether the scale is a spline over the stride grid instead of one frame-global value (default off; only read
    /// while `enabled`).
    pub local_scale: bool,
    /// Which matched stars set the scale.
    pub star_selection: LnStarSelection,
    /// Which flux the scale ratios use.
    pub flux_estimator: LnFluxEstimator,
    /// The common aperture's circle; read only under `commonAperture`.
    pub aperture: LnAperture,
}

impl Default for LocalNormalizationConfig {
    fn default() -> Self {
        LocalNormalizationConfig {
            enabled: false,
            scale: 1024,
            scale_mode: Some(LnScaleMode::Auto),
            grid_size: 4,
            reference_frames: 20,
            local_scale: false,
            star_selection: LnStarSelection::default(),
            // 2026-10-06: F1 growth curve is the default (L-24).
            flux_estimator: LnFluxEstimator::CommonAperture,
            aperture: LnAperture::GrowthCurve,
        }
    }
}

/// The user's pixel-rejection choice: `auto` or one method with its thresholds.
///
/// The user's rejection choice, resolved to a concrete [`Rejection`] once the group size is known. camelCase on the
/// wire; the resolved `Rejection` persisted in master recipes stays snake_case — the two JSON shapes are not
/// interchangeable.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, Default)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[serde(
    rename_all = "camelCase",
    rename_all_fields = "camelCase",
    tag = "method"
)]
pub enum RejectionChoice {
    /// Pick the method from the group size (see [`RejectionChoice::resolve`]).
    #[default]
    Auto,
    /// Keep every sample.
    None,
    /// Percentile clipping around the median. Its limits are shares of the pixel's brightness, not of its noise: where the
    /// sky is dim they cut sound samples.
    PercentileClip {
        /// Reject a sample this fraction of the median's magnitude below the median (dimensionless, e.g. 0.2 = 20 %).
        low: f64,
        /// Reject a sample this fraction of the median's magnitude above the median (dimensionless).
        high: f64,
    },
    /// Plain sigma clipping, repeated until stable.
    SigmaClip {
        /// Standard deviations below the centre at which a sample is rejected.
        sigma_low: f64,
        /// Standard deviations above the centre at which a sample is rejected.
        sigma_high: f64,
    },
    /// Winsorized sigma clipping, repeated until stable.
    WinsorizedSigma {
        /// Winsorized standard deviations below the centre at which a sample is rejected.
        sigma_low: f64,
        /// Winsorized standard deviations above the centre at which a sample is rejected.
        sigma_high: f64,
    },
    /// Linear-fit clipping against a line fitted over the sample ranks, repeated until stable.
    LinearFitClip {
        /// Deviation units below the fitted line at which a sample is rejected.
        sigma_low: f64,
        /// Deviation units above the fitted line at which a sample is rejected.
        sigma_high: f64,
    },
    /// Min/max clipping. Defaults when chosen: `low = 1`, `high = 1`.
    MinMax {
        /// How many of the smallest samples to drop (a count).
        low: usize,
        /// How many of the largest samples to drop (a count).
        high: usize,
    },
    /// ESD: sequential studentized-residual tests against Rosner's critical
    /// values that stop at the first one that fails, not Rosner's largest one
    /// that passes (see [`Rejection::Esd`]). What Auto picks from 20 frames.
    /// Defaults when chosen: `outliersFraction = 0.3`, `alpha = 0.05`,
    /// `lowRelaxation = 1.5`.
    Esd {
        /// The largest share of the samples that may be removed as outliers, in [0, 1].
        outliers_fraction: f64,
        /// The significance level of each test (dimensionless, e.g. 0.05).
        alpha: f64,
        /// The factor that inflates the scale below the centre, so faint samples are rejected less eagerly.
        low_relaxation: f64,
    },
    /// Robust Chauvenet Rejection. Default when chosen: `limit = 0.5` (Chauvenet's criterion).
    Rcr {
        /// The expected number of samples at least as extreme as the candidate below which it is rejected (0.5 is
        /// Chauvenet's criterion).
        limit: f64,
    },
}

/// The shares of a pixel's median the percentile clip lets a sample stand below and above it, as Athenaeum seeds them:
/// one value for the choice, for the group with a frame of no measured noise and for the frames the noise does not judge
/// alone ([`Known`]).
const PERCENTILE: (f64, f64) = (0.2, 0.1);

impl RejectionChoice {
    /// The ESD parameters Athenaeum seeds, and what [`RejectionChoice::Auto`] resolves to from 20 frames: one value, so
    /// the two cannot drift. None of the three is tuned.
    const SEEDED_ESD: RejectionChoice = RejectionChoice::Esd { outliers_fraction: 0.3, alpha: 0.05, low_relaxation: 1.5 };

    /// The choice a method name stands for, with the parameters Athenaeum seeds when that method is picked (the
    /// numbers the Auto rule itself uses for the method's own size bucket, and the documented defaults of min/max,
    /// ESD and RCR). `name` is the wire name (`auto`, `none`, `percentileClip`, `sigmaClip`, `winsorizedSigma`,
    /// `linearFitClip`, `minMax`, `esd`, `rcr`); any other name is `None`.
    pub fn seeded(name: &str) -> Option<RejectionChoice> {
        Some(match name {
            "auto" => RejectionChoice::Auto,
            "none" => RejectionChoice::None,
            "percentileClip" => RejectionChoice::PercentileClip { low: PERCENTILE.0, high: PERCENTILE.1 },
            "sigmaClip" => RejectionChoice::SigmaClip { sigma_low: 4.0, sigma_high: 3.0 },
            "winsorizedSigma" => RejectionChoice::WinsorizedSigma { sigma_low: 4.0, sigma_high: 3.0 },
            "linearFitClip" => RejectionChoice::LinearFitClip { sigma_low: 5.0, sigma_high: 3.5 },
            "minMax" => RejectionChoice::MinMax { low: 1, high: 1 },
            "esd" => Self::SEEDED_ESD,
            "rcr" => RejectionChoice::Rcr { limit: 0.5 },
            _ => return None,
        })
    }

    /// `n < 8` → expected noise 4.0/3.0 ([`Rejection::ExpectedNoise`]; the percentile clip 0.2/0.1 before, which cut the
    /// noise of a dim sky); `8 ≤ n < 20` → Winsorized 4.0/3.0; `n ≥ 20` → ESD as [`RejectionChoice::seeded`]
    /// has it (linear fit 5.0/3.5 before). Every other choice passes its parameters through unchanged. Min/max and
    /// RCR are user choices only.
    ///
    /// What the ESD stop means for the ladder: the sharpest frames keep their
    /// star cores, and a sample repeated in many frames (a hot pixel in
    /// undithered frames) can stay; the linear fit is the choice for that.
    pub fn resolve(self, n: usize) -> Rejection {
        match self {
            RejectionChoice::Auto => {
                if n < 8 {
                    Rejection::ExpectedNoise {
                        sigma_low: 4.0,
                        sigma_high: 3.0,
                    }
                } else if n < 20 {
                    Rejection::WinsorizedSigma {
                        sigma_low: 4.0,
                        sigma_high: 3.0,
                    }
                } else {
                    Self::SEEDED_ESD.resolve(n)
                }
            }
            RejectionChoice::None => Rejection::None,
            RejectionChoice::PercentileClip { low, high } => {
                Rejection::PercentileClip { low, high }
            }
            RejectionChoice::SigmaClip {
                sigma_low,
                sigma_high,
            } => Rejection::SigmaClip {
                sigma_low,
                sigma_high,
            },
            RejectionChoice::WinsorizedSigma {
                sigma_low,
                sigma_high,
            } => Rejection::WinsorizedSigma {
                sigma_low,
                sigma_high,
            },
            RejectionChoice::LinearFitClip {
                sigma_low,
                sigma_high,
            } => Rejection::LinearFitClip {
                sigma_low,
                sigma_high,
            },
            RejectionChoice::MinMax { low, high } => Rejection::MinMax { low, high },
            RejectionChoice::Esd {
                outliers_fraction,
                alpha,
                low_relaxation,
            } => Rejection::Esd {
                outliers_fraction,
                alpha,
                low_relaxation,
            },
            RejectionChoice::Rcr { limit } => Rejection::Rcr { limit },
        }
    }
}

/// One frame of a group, ready to integrate: its geometry, its measurement and weight, and the bookkeeping the
/// group-level header (`DATE-OBS` span, exposure) needs.
pub struct StackFrame {
    /// The frame's file (a calibrated light).
    pub path: PathBuf,
    /// Subject → reference (identity for the reference frame).
    pub map: PixelMap,
    /// The frame's star and noise measurement, one entry per plane.
    pub measurement: FrameMeasurement,
    /// The frame's weight, per plane and as a mean.
    pub weight: FrameWeight,
    /// The frame's exposure time, in seconds.
    pub exposure_s: f64,
    /// `DATE-OBS` as stored (ISO-8601 text), for the header's earliest/latest.
    pub date_obs: Option<String>,
    /// The catalog frame id, for the fallback warning only — no other field on this type carries identity.
    /// `integrate_planes` carries it into the `frame_id` [`MaterializedFrame`] builds, so
    /// `RegisteredSource::open_materialized`'s fallback `warn!` can name the frame it warped instead of reading it
    /// verbatim.
    pub frame_id: i64,
    /// The materialized registered artifact — already warped into the group's reference geometry, read verbatim by
    /// `integrate_planes`/`normalize_frame` in place of re-warping `path` through `map`. `None` when no fresh
    /// artifact was on disk at snapshot time (`stacking::run::GroupMember` resolves this once, the same `is_fresh`
    /// rule every other cached stage uses) — every reader then falls back to the on-the-fly warp, exactly as before
    /// this field existed.
    pub registered_path: Option<PathBuf>,
}

/// One group's frames and the settings its integration runs with.
pub struct GroupInput<'a> {
    /// The group's frames; the registration maps carry each onto the reference geometry.
    pub frames: &'a [StackFrame],
    /// Index into `frames` of the reference (its measurement normalizes the others).
    pub reference: usize,
    /// The output (reference grid) width, in pixels.
    pub width: usize,
    /// The output (reference grid) height, in pixels.
    pub height: usize,
    /// The number of planes (1 for mono, 3 for colour).
    pub channels: usize,
    /// The resampling kernel used to warp frames onto the reference grid.
    pub interpolation: Interpolation,
    /// The deringing threshold of the cubic and Lanczos kernels (dimensionless, 0 to 1).
    pub clamping: f32,
    /// The integration settings (combine, rejection, weight floor, range limits).
    pub integration: &'a IntegrationConfig,
    /// The normalization settings (output and rejection normalization, local normalization).
    pub normalization: &'a NormalizationConfig,
    /// Per-frame local-normalization grids, one entry per frame (`None` for a frame that has none).
    ///
    /// Per-frame local-normalization grids, indexed like `frames` (not like a group's `included`/`frame_indices`
    /// subset) — `stacking::run` reads these back from cached `.athln` artifacts once stage 6 has run for the group;
    /// `None` for a frame with no sidecar (LN never ran for it, it drives rejection only and its own
    /// `normalize_frame` call failed, or it overlaps the LN reference on under `ln::LN_MIN_OVERLAP` and keeps global
    /// normalization). The whole field is `None` when local normalization never ran for this group at all (disabled,
    /// or a fallback to global normalization); `integrate_group` forwards it verbatim to `integrate_planes`, which
    /// already treats `None` as no grid.
    pub ln: Option<&'a [Option<LnFrameGrids>]>,
    /// The run's rejection-bitmap set for this group, present when drizzle needs the survivor mask.
    ///
    /// The run's per-run rejection- bitmap set for this group, when drizzle wants the survivor mask (`drizzle.enabled
    /// && drizzle.useRejection`) — `stacking::run` creates it (sized to the INCLUDED frame count, in engine order)
    /// before calling `integrate_group`; `None` for every other caller, including the LN reference builder, which
    /// never writes bitmaps. `integrate_group` checks `rej.frames()` against the post-min-weight- drop included count
    /// before handing it to `integrate_planes`.
    pub rej: Option<&'a RejBitmapSet>,
    /// Whether the large-scale SECOND pass should write a bitmap set of its own (`rej/<…>/pass2/`) — i.e. whether
    /// anything will ever READ it.
    ///
    /// The only reader is the Drizzle stage, which is handed pass 2's files
    /// instead of pass 1's precisely because they describe the master it is
    /// depositing into (see `run::drizzle_rejection_paths`). So this flag
    /// carries the run's own `drizzle.enabled && drizzle.useRejection`
    /// decision — the SAME condition that creates `rej` in the first place
    /// — and with drizzle off a large-scale run writes two bitmap sets, not
    /// three: the first pass's `.rej`, its filtered `.rejl` sibling, and
    /// nothing under `pass2/`. That third set is ≈ 3.3 MB per frame per
    /// plane at 26 Mpx (≈ 600 MB on a 208-frame group) that no code would
    /// open.
    ///
    /// `false` for every caller that is not a run: the LN reference builder
    /// and the tests never pass a `rej` set at all, so the flag has nothing
    /// to gate.
    pub second_pass_bitmaps: bool,
    /// Whether to count, per output pixel, how many frames cover it (plane 0).
    ///
    /// Keep plane 0's geometric coverage in [`GroupOutput::coverage`] — the coverage map, and the crop's rectangle.
    /// `false` for every caller that wants neither.
    pub coverage_map: bool,
    /// Whether to measure the master's statistics on covered pixels only (for a grid master).
    ///
    /// Measure the master's statistics (`master_location`, `_scale`, `_noise`, `_psf_snr`, `snr_gain`, FWHM,
    /// eccentricity) on covered pixels only — a grid master's uncovered pixels are 0.0 and would read as data.
    /// Implies the plane-0 count. They are the pixels at least half the group's included frames cover (`ceil(n /
    /// 2)`), whatever their outline, falling back to one frame when those hold no rectangle of [`MIN_STATS_RECT_PX`]
    /// a side. `false` for a frame set: its statistics read every pixel at least one frame covers.
    pub stats_on_covered: bool,
    /// The group's anchor star set per plane, as (column, row) positions in the master's pixel grid.
    ///
    /// The group's anchor star set, one entry per plane, in the DELIVERED grid's pixel coordinates
    /// (`GroupInput::width` x `height`: the grid the registered frames and the master live on, which
    /// `stacking::run::reweigh_groups` reaches by each member's own registration map). `None` entry = the plane fell
    /// back; the whole field is `None` when the group was never reweighed (no aligned member, the LN reference
    /// builder, the probes; every weight mode builds the set). The master's PSF SNR and [`GroupStats::snr_gain`] read
    /// only these stars (see [`common_psf_snr`], `paired_snr_gain`); how the integrate side tells the two apart is
    /// `log_no_positions`.
    pub common_stars: Option<&'a [Option<Vec<(f64, f64)>>]>,
    /// Whether the group's weights are the PSF family's ([`crate::stacking::weights::defers_weight_gate`]). Then the
    /// group's best sub is picked among the frames that measured when one is included ([`pick_eligible`]), never a
    /// frame under ten voters beside them; outside the PSF family every included frame is eligible. `false` for every
    /// caller that has no such group (the LN reference builder, the probes).
    pub psf_family: bool,
}

/// [`GroupStats::snr_gain_version`] of a gain measured now: `5` = `4` read on the pixels the master and the best sub
/// both cover, not on the largest rectangle inside them; `4` = `3` read at other positions (the anchor's candidate
/// stars, not the stars nine tenths of the frames had); `3` = the master crop and the warped best sub are each
/// measured on their own star list by the one path (Mixed noise, the stacking star limit, no width hint), a side
/// reads the weight-1 voters of its own list only (`whole` as stored), and a pair with a side that is not measured is
/// not measured (gain `0.0`, reason "not measured"). `2` = the paired SNR factor `√(PSF SNR master / PSF SNR best
/// sub)` read over the group's anchor stars only, both sides on one aperture correction `c`: a side at floor (i),
/// which carries no `c`, reads with the other side's (`paired_c_stand_ins`). `1` = the same paired factor over every
/// star of the two images (v0.7.0), each side on its own `c`. Absent (`0`) = the pre-v0.7.0 unpaired power ratio.
pub const SNR_GAIN_VERSION: u32 = 5;

/// The version of the master light's combine, rejection and weighting ([`integrate_group`]). A signal version: it
/// enters no hash, and no cache keys this stage. Bump it when a change moves the output numbers; the `stage_goldens`
/// test fails until it does, and Athenaeum's tripwire pins it so the bump is accepted on purpose. 7 = a frame whose field
/// is not the reference's is normalized over the area both show, and the weight of a frame of another pixel scale counts
/// its light in the anchor's pixels (Athenaeum issue #175); one camera's frames that cover the reference keep their
/// bits. 6 = Auto rejects by expected noise, not by the percentile clip, under 8 frames. 5 = the master's
/// statistics (noise, sky, star figures) read the covered pixels only; no pixel of the master moves. 4 = Auto rejects
/// by ESD, not the linear fit, from 20 frames. 3 = no range floor by default: a sample at or below zero enters the
/// combine.
pub const INTEGRATE_VERSION: u32 = 7;

/// The least number of stars the master's PSF SNR and the SNR gain are read on; their `reason` names "under 20 paired".
const SNR_GAIN_MIN_STARS: usize = 20;

/// The smallest covered rectangle (per side, px) a grid master's statistics are measured on. The noise and PSF
/// estimators need a real image: B3-spline smoothing reflects two samples past an edge (a 1-2 px row panics) and both
/// want at least 100 samples. A narrower covered rectangle fails the group instead. The covered pixels must hold a
/// rectangle this large; the statistics then read all of them.
pub const MIN_STATS_RECT_PX: usize = 16;

// `Clone, Serialize, Deserialize, ts_rs::TS` pulled forward from Task 9's own
// ts_export registration work (spec plan, "GroupStats (integrate.rs — derive
// TS)"): Plan 5a Task 6's `stacking::provenance::SummaryGroup.stats` is
// `Option<GroupStats>`, and `RunSummary` (the run's `summary_json` /
// `runs/run-<id>.json` document) must serialize as a whole — the derive is a
// compile-time necessity now, not a design choice made early. Task 9 still
// owns registering the type into `ts_export.rs`'s `stacking.ts`.
/// The group's integration summary: frame counts, rejection fractions, the master's noise and star figures, the SNR
/// gain, exposure totals and timings.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[serde(rename_all = "camelCase")]
pub struct GroupStats {
    /// The group's total frame count, before the min-weight drop.
    pub frames: usize,
    /// How many frames were integrated, after the min-weight drop.
    pub included: usize,
    /// How many frames the min-weight floor removed.
    pub dropped_below_min_weight: usize,
    /// `IntegrationRecipe::describe()` of the resolved recipe.
    pub recipe: String,
    /// `Σ rejected_low / Σ samples_per_frame`, over every included frame and
    /// plane (the engine's `rejected_low`/`samples_per_frame` denominator —
    /// see `StackOutput`'s doc — NOT `base.rejected_fraction`'s, which
    /// counts algorithm rejections only).
    pub rejected_low_fraction: f64,
    /// The same as `rejected_low_fraction` for samples rejected on the high side.
    pub rejected_high_fraction: f64,
    /// Per included frame (engine order), `Σ rejected / Σ samples` over
    /// every plane — the same range-plus-algorithm rejection the group
    /// fractions above count, just narrowed to one frame instead of the
    /// whole group.
    pub rejected_fraction_per_frame: Vec<f64>,
    /// MRS noise of the master per plane, native `[0, 1]` units.
    /// `measure_plane` already reports `ChannelMeasurement.noise` in native
    /// units (it divides the ADU-scaled MRS estimate back down by
    /// `measure::ADU_SCALE` internally, see `measure_plane`'s own code) —
    /// no further conversion happens here.
    pub master_noise: Vec<f64>,
    /// The master's normalization location (median) per plane, in normalized units.
    pub master_location: Vec<f64>,
    /// The master's two-sided scale per plane, in normalized units.
    pub master_scale: Vec<f64>,
    /// Per plane, of the included frame with the highest `weight.normalized_mean`.
    pub best_sub_noise: Vec<f64>,
    /// The master's PSF SNR per plane: over the group's anchor star set when it has one (the stars the master
    /// matches), else over every star of the master. `best_sub_psf_snr` is the best sub's own `psf_snr` - under the
    /// PSF weight family the anchor-compared value after the reweigh (D1w), else its Measure-time one; outside the
    /// family (Noise / Formula / Exposure / Keyword / None) always the Measure-time whole-field figure, because no
    /// frame is weighed on the set there.
    ///
    /// These two are NOT a ratio pair, and nothing divides them to get [`GroupStats::snr_gain`] (that is
    /// `paired_snr_gain`, on the stars matched in BOTH crops): `master_psf_snr` is a sum over the stars the master
    /// matched in its rectangle on a plane that has a set, and the whole-field figure (unmarked) on a plane that fell
    /// back or matched under 20; `best_sub_psf_snr` is the frame's own `psf_snr`, whose flux under the PSF family after D1w
    /// is the paired ratio `r_f` times the anchor's whole-set sum (the stars the frame lacks are extrapolated, not summed),
    /// or its Measure-time figure on a fallback. Under the PSF family they agree only where one set is whole in both images; outside
    /// the family they never agree (the best sub is Measure-time there, the master reads the set).
    pub master_psf_snr: Vec<f64>,
    /// The best sub's own PSF SNR per plane (see `master_psf_snr`; dimensionless).
    pub best_sub_psf_snr: Vec<f64>,
    /// How many times the master's star SNR beats the best sub's, per plane — an SNR (amplitude) factor, `√(PSF SNR
    /// master / PSF SNR best sub)`, since PSF SNR is TFlux²/σ² (a power ratio). The two PSF SNRs are a PAIRED
    /// measurement (`paired_snr_gain`): the best sub read through the same registration warp the master was built
    /// from, both measured with the same options on the same rectangle — a smoothing interpolation lowers a warped
    /// image's noise, so a raw sub against the master over-states the gain. Since v2 TFlux is summed over the group's
    /// anchor stars only, and only the stars matched and usable in BOTH images: a bright clipped star, or a wider
    /// PSF's extra flux, no longer moves the figure. Both sides also read on ONE aperture correction `c` (v2): a side
    /// at floor (i), which has none, reads with the other side's (`paired_c_stand_ins`), warned. They are not
    /// `master_psf_snr` / `best_sub_psf_snr` above, which stay each image's own measurement. `0.0` (with a warn
    /// naming its reason) when the pair cannot be measured: no anchor star set for the plane, or fewer than
    /// 20 stars paired.
    pub snr_gain: Vec<f64>,
    /// Which formula [`Self::snr_gain`] was measured with: [`SNR_GAIN_VERSION`] for the paired SNR factor above
    /// (`1` = over every star of the two images, v0.7.0; `2` = over the stars nine tenths of the frames had;`3` = each
    /// side's own list, weight-1 voters, no width hint; `4` = the positions are the anchor's candidate stars). A
    /// stats document stored before v0.7.0 has no such key and reads `0`: its `snr_gain` is the old unpaired power
    /// ratio, so a reader should show nothing for it instead of passing it off as the same metric; a `1` shows "—"
    /// too, "measured with an older formula".
    #[serde(default)]
    pub snr_gain_version: u32,
    /// The master's star FWHM per plane, in pixels; `None` = the master is not measured (too few voters, or a verdict
    /// that withholds figures), serialized `null`. A stored document with numbers reads as `Some`.
    pub master_fwhm_px: Vec<Option<f64>>,
    /// The master's mean star eccentricity per plane (0 is round, towards 1 is elongated); `None` = not measured.
    pub master_eccentricity: Vec<Option<f64>>,
    /// `Σ exposure_i · weight_i` over included frames, `weight_i` the mean
    /// over planes of frame i's normalized weight (`FrameWeight::normalized_mean`).
    pub weighted_exposure_s: f64,
    /// The summed exposure time of the included frames, in seconds.
    pub total_exposure_s: f64,
    /// Time spent reading the frames, in milliseconds (summed over planes and passes).
    pub read_ms: u64,
    /// Time spent combining samples, in milliseconds (summed over planes and passes).
    pub combine_ms: u64,
    /// Bytes read from the frame files (summed over planes and passes).
    pub bytes_read: u64,
    /// Included frames integrated with an LN grid — `0` when the caller passes no grids at all (`GroupInput.ln:
    /// None`: local normalization off for this group, or `stacking::run` never resolved any), otherwise the count of
    /// included frames whose own `ln[i]` was `Some`.
    pub ln_frames: usize,
    /// The share of all samples that large-scale rejection forced out before the second pass (a fraction, 0 to 1).
    ///
    /// The fraction of all (frame, plane, pixel) samples the PROCESSED bitmaps forced out before the second pass's
    /// algorithm ran — `None` when large-scale rejection did not run for this group at all (off, no bitmap set, or
    /// the first pass's bitmaps could not be trusted; `stacking::run` turns the last two into a run warning).
    #[serde(default)]
    pub large_scale_rejected_fraction: Option<f64>,
}

/// The result of integrating one group: the master pixels, the optional rejection maps and the summary.
#[derive(Debug)]
pub struct GroupOutput {
    /// Master width, in pixels.
    pub width: usize,
    /// Master height, in pixels.
    pub height: usize,
    /// The number of planes (1 for mono, 3 for colour).
    pub channels: usize,
    /// Planar, `channels × width × height`.
    pub data: Vec<f32>,
    /// Per-pixel counts of low-side rejections, in the master's planar layout (`Some` when rejection maps were
    /// requested).
    pub rejection_low: Option<Vec<f32>>,
    /// Per-pixel counts of high-side rejections, in the master's planar layout (`Some` when rejection maps were
    /// requested).
    pub rejection_high: Option<Vec<f32>>,
    /// Indices into the input `frames` that were integrated (after the min-weight drop), in engine order.
    pub included: Vec<usize>,
    /// The group's integration summary.
    pub stats: GroupStats,
    /// The output normalization (scale, offset) each included frame received, per plane.
    ///
    /// Per plane (outer, `channels` long), per included frame (inner, engine order — same order as `included`), the
    /// OUTPUT normalization pair `integrate_planes` computed for it (the same values it fed `StackParams::output`).
    /// The drizzle uses this as the fallback pair for a frame with no LN grid.
    pub output_pairs: Vec<Vec<NormalizationPair>>,
    /// Whether the large-scale second pass wrote a complete rejection-bitmap set of its own.
    ///
    /// The large-scale SECOND pass ran AND wrote a complete rejection-bitmap set of its own
    /// ([`RejBitmapSet::second_pass_path`]). `true` is the ONLY state in which those files describe the master this
    /// call returned — drizzle reads them then, and nothing else (`stacking::run`); `false` covers both "no second
    /// pass" (the pass-1 `.rej` set still describes the master) and "the second pass ran but its own bitmaps are
    /// missing or incomplete", which the run turns into a drizzle skip rather than letting drizzle trust bits that
    /// describe a different integration.
    pub second_pass_rej_ok: bool,
    /// Plane 0's per-pixel count of frames with a finite registered sample
    /// (`Some` when [`GroupInput::coverage_map`] was set). The pass whose
    /// output the master is (the second, when large-scale rejection ran)
    /// supplies it; both passes see the same geometry.
    pub coverage: Option<Vec<f32>>,
    /// The area the master's statistics were measured on, `Some` only when [`GroupInput::stats_on_covered`] was set
    /// (a grid master): the pixels at least half the frames cover (one frame when those are too few), already past
    /// [`MIN_STATS_RECT_PX`]. A grid drizzle measures its own statistics on the same sky, this area scaled by the
    /// drizzle factor.
    pub measure_area: Option<crate::stacking::crop::CoveredArea>,
}

/// Progress callbacks of one group's integration.
pub struct GroupProgress<'a> {
    /// `(plane_index, planes_total)` at the start of each plane.
    pub on_plane: &'a (dyn Fn(usize, usize) + Sync),
    /// The weighted engine's own band-level progress callbacks.
    pub engine: EngineProgress<'a>,
}

/// The two `GroupInput` sanity checks every direct consumer of its
/// `reference`/`channels` fields needs before it can safely index into
/// `frames` with them: the reference index must be in range, and every
/// frame's own measurement must carry as many channels as the group
/// declares (a short one would silently index out of bounds inside
/// `integrate_planes`'s per-plane loop otherwise). Shared by
/// `integrate_group` and `stacking::ln::reference::build_reference` (M2
/// Task 4) so the two checks — and their error texts — cannot drift apart.
pub(crate) fn validate_group_input(input: &GroupInput<'_>) -> Result<(), IntegrationError> {
    let frames = input.frames;
    if input.reference >= frames.len() {
        return Err(IntegrationError::BadInput(format!(
            "reference index {} out of range for {} frames",
            input.reference,
            frames.len()
        )));
    }
    for (i, f) in frames.iter().enumerate() {
        if f.measurement.channels.len() != input.channels {
            return Err(IntegrationError::BadInput(format!(
                "frame {i} ({}) has {} measured channels, the group has {}",
                f.path.display(),
                f.measurement.channels.len(),
                input.channels
            )));
        }
    }
    Ok(())
}

/// Wraps one channel's LN grid as an `integration::engine::LocalNormRowFactory`
/// (M2 Task 6, fix round 1, item 3): calling the returned factory produces a
/// FRESH `LnScratch` and a `FnMut(y_abs, a_row, b_row)` that owns it
/// exclusively, evaluating the row via [`LnGrid::evaluate_row_into`] (see
/// [`LnGrid::evaluate_row`]'s own doc, which names exactly this reuse — one
/// scratch across every row a worker evaluates — as the band loop's job).
/// The engine calls this factory once per worker thread (never per row or
/// pixel), so every worker gets its own private scratch with no lock: a
/// single shared closure behind a `Mutex<LnScratch>` (the fix round 1 review
/// finding) would instead serialize every worker through one frame's
/// scratch, capping parallelism at the frame count.
fn local_norm_row_factory<'g>(grid: &'g LnGrid) -> impl Fn() -> Box<LocalNormRow<'g>> + Sync + 'g {
    move || {
        let mut scratch = LnScratch::for_grid(grid);
        Box::new(move |y: usize, a_row: &mut [f32], b_row: &mut [f32]| {
            grid.evaluate_row_into(y, a_row, b_row, &mut scratch);
        })
    }
}

/// What [`integrate_planes`] counts per output pixel (plan 6b-3 D4).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct CoverageOptions {
    /// Count plane 0's geometric coverage (one plane: debayered planes share
    /// the footprint; a Bayer mosaic is one plane).
    pub count: bool,
    /// Leave every plane's uncovered pixels NaN (a project's LN reference).
    pub empty_as_nan: bool,
}

/// One image's signals over the group's anchor star set (Plan D D1b, PD-3): for each position (the delivered
/// grid's coordinates; `origin` is the image's own origin in that grid, `(0, 0)` unless the image is a crop), the
/// native-unit signal of the one fit within the match radius when it is usable (the set's `flux_fit` rule: a voter by the
/// stored flags; finite positive `signal` and `area`), else `None`. This IS [`common_set::match_member`] through an identity map - the set's own
/// matching rule, radius (`POINT_SOURCE_MATCH_PX`, `POINT_SOURCE_MATCH_PER_FIELD_FWHM` x the larger of the two images'
/// field FWHMs, in the grid's pixels) and uniqueness (two fits within the radius leave the star unmatched), signals
/// divided by `ADU_SCALE`. The frame weight reads the same candidates its own way (`common_set::member_light`: aperture
/// sums, any unclipped matched fit), so its stars are not the gain's. The paired gain and the master's common PSF SNR both
/// read voters, extended ones included.
///
/// `c_stand_in` is `match_member`'s: a fit's `signal` is multiplied by it (a plane at floor (i) carries no `c` in its fits).
/// [`common_psf_snr`] hands 1.0 (the master's own figure, each fit as stored); the paired gain hands each side the stand-in
/// [`paired_c_stand_ins`] chose, so that both sides stand on one `c`.
fn common_signals(
    fits: &[StarFit],
    positions: &[(f64, f64)],
    origin: (usize, usize),
    own_fwhm: f64,
    other_fwhm: f64,
    noise_native: f64,
    c_stand_in: f64,
    // The image's list is whole (`ChannelMeasurement::whole`, as stored): only weight-1 voters are read (spec 5.4).
    whole: bool,
) -> Vec<Option<f64>> {
    let Some(map) = PixelMap::linear(Linear::identity()) else {
        tracing::error!("common set: the identity map has no inverse; no star matched");
        return vec![None; positions.len()];
    };
    let (ox, oy) = (origin.0 as f64, origin.1 as f64);
    let cands: Vec<common_set::Candidate> = positions
        .iter()
        .map(|&(x, y)| common_set::Candidate {
            x: x - ox,
            y: y - oy,
            signal: 0.0,
            ap: [f64::NAN; crate::star_measure::photometry::DISC_STEPS],
            alone_px: f64::INFINITY,
            anchor_fwhm_px: other_fwhm,
            anchor_map_scale: 1.0,
        })
        .collect();
    common_set::match_member(
        &cands,
        &common_set::MemberFrame {
            fits,
            map: &map,
            fwhm_px: own_fwhm,
            noise: noise_native,
            c_stand_in,
            whole,
        },
    )
}

/// The positions of the set inside an image of `size` whose origin in the grid is `origin`. A star outside the image
/// is not asked for: a fit cut by the image's rim could otherwise answer for it.
// doc(hidden): Athenaeum's run tests call it to derive a crop's star positions (`output_tests.rs`)
#[doc(hidden)]
pub fn positions_in_crop(
    positions: &[(f64, f64)],
    origin: (usize, usize),
    size: (usize, usize),
) -> Vec<(f64, f64)> {
    let (x0, y0) = (origin.0 as f64, origin.1 as f64);
    let (x1, y1) = ((origin.0 + size.0) as f64, (origin.1 + size.1) as f64);
    positions
        .iter()
        .copied()
        .filter(|&(x, y)| x >= x0 && x < x1 && y >= y0 && y < y1)
        .collect()
}

/// An image's PSF SNR over the anchor stars (Plan D D1b): `psf_snr(Σ signal, σ_N)` over the `positions` matched in
/// the image's `fits` ([`common_signals`]; `origin` as there, `field_fwhm` the image's own) - the channel's own
/// `psf_snr` formula on the set's stars only, in native units (signals divided by `ADU_SCALE`, `noise_native` the
/// channel's `noise`), so the master's figure and the best sub's `ChannelMeasurement::psf_snr` (the anchor-compared value
/// after D1w) are on one scale. `whole` is the image's `ChannelMeasurement::whole`: a list that is not whole is read at
/// its weight-1 voters only. Returns the figure and how many stars were matched; `Err(matched)` under
/// [`SNR_GAIN_MIN_STARS`] of them.
// doc(hidden): read by Athenaeum's run tests, which compare a master's figure with the best sub's
#[doc(hidden)]
pub fn common_psf_snr(
    fits: &[StarFit],
    positions: &[(f64, f64)],
    origin: (usize, usize),
    noise_native: f64,
    field_fwhm: f64,
    whole: bool,
) -> Result<(f64, usize), usize> {
    let signals = common_signals(fits, positions, origin, field_fwhm, field_fwhm, noise_native, 1.0, whole);
    let n = signals.iter().flatten().count();
    if n < SNR_GAIN_MIN_STARS {
        return Err(n);
    }
    let sum: f64 = signals.iter().flatten().sum();
    Ok((psf_signal::psf_snr(sum, noise_native), n))
}

/// The `c_stand_in` each side of the paired gain reads its signals with, `(master, sub)` (Plan D D1 r4, review r3 I1).
/// A fit's `signal` carries its plane's aperture correction `c` when one was measured and none at floor (i)
/// ([`ChannelMeasurement::at_floor`]: `c = 1` was applied). The two images of the pair must stand on ONE `c`, or the
/// gain reads the ratio of two different ones: a best sub at floor (i) beside a master that kept `c_m` gave a gain
/// high by `c_m` (hc11 G after the width rescue, x1.138 in the fixture). So a side at floor (i) takes the OTHER side's
/// measured `c` ("measured alike", the paired gain's rule) - the other side's, not the group's Measure-time one: the
/// master's `c` is read on resampled pixels with the re-read's own options. Warned, once per plane. With both sides
/// measured, or both at floor, the stand-ins are 1 and the gain is what it was before r4; a pair cannot be made
/// `c`-free (every healthy gain would move by `c_s / c_m`). A side with no fit at all is not at floor (i) and pairs
/// nothing anyway.
fn paired_c_stand_ins(
    master: &ChannelMeasurement,
    sub: &ChannelMeasurement,
    plane: usize,
    frame_id: i64,
) -> (f64, f64) {
    let take = |reason: &str, other_c: Option<f64>| -> f64 {
        let Some(c) = other_c else { return 1.0 };
        warn!(
            plane,
            frame_id,
            c_stand_in = c,
            reason,
            "snr gain: a side of the pair has no aperture correction; it takes the other side's, so both stand on one c"
        );
        c
    };
    match (master.at_floor(), sub.at_floor()) {
        (false, true) => (1.0, take("best sub at floor (i)", master.aperture_correction)),
        (true, false) => (take("master at floor (i)", sub.aperture_correction), 1.0),
        _ => (1.0, 1.0),
    }
}

/// Why [`paired_common_snr`] gave no pair.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PairFault {
    /// A side has no frame figure (`fwhm_px` is `None`): it is not measured, so the pair is not (spec 4.5, 5.6).
    NotMeasured,
    /// Under [`SNR_GAIN_MIN_STARS`] stars paired.
    Paired(usize),
}

/// One plane's PSF SNRs on the stars matched and usable in BOTH crops (`rect` is the crop's place in the grid): the
/// master's, the best sub's, and how many stars paired. `Err(PairFault::Paired(n))` under [`SNR_GAIN_MIN_STARS`] of them,
/// `Err(PairFault::NotMeasured)` when a side has no frame figure. Each side reads the weight-1 voters of its own list
/// (`ChannelMeasurement::whole`, spec 5.4). The match
/// radius reads the larger of the two crops' field FWHMs for both, as `match_member` reads the larger of the anchor's
/// and the member's. Both are on one aperture correction ([`paired_c_stand_ins`]); `plane` and `frame_id` (the best
/// sub) name the pair in that warn.
fn paired_common_snr(
    positions: &[(f64, f64)],
    rect: crate::stacking::crop::CropRect,
    master: &PlaneMeasurement,
    sub: &PlaneMeasurement,
    plane: usize,
    frame_id: i64,
) -> Result<(f64, f64, usize), PairFault> {
    let origin = (rect.x0, rect.y0);
    let inside = positions_in_crop(positions, origin, (rect.width, rect.height));
    let (mc, sc) = (&master.channel, &sub.channel);
    // A side that is not measured makes the pair not measured: no width is invented for it, and no c stand-in is
    // warned about for a pair that is not read.
    let (Some(mf), Some(sf)) = (mc.fwhm_px, sc.fwhm_px) else {
        return Err(PairFault::NotMeasured);
    };
    let (master_c, sub_c) = paired_c_stand_ins(mc, sc, plane, frame_id);
    let in_master = common_signals(&master.fits, &inside, origin, mf, sf, mc.noise, master_c, mc.whole);
    let in_sub = common_signals(&sub.fits, &inside, origin, sf, mf, sc.noise, sub_c, sc.whole);
    let (mut master_sum, mut sub_sum, mut paired) = (0.0, 0.0, 0usize);
    for (m, s) in in_master.iter().zip(&in_sub) {
        if let (Some(m), Some(s)) = (m, s) {
            master_sum += m;
            sub_sum += s;
            paired += 1;
        }
    }
    if paired < SNR_GAIN_MIN_STARS {
        return Err(PairFault::Paired(paired));
    }
    Ok((
        psf_signal::psf_snr(master_sum, mc.noise),
        psf_signal::psf_snr(sub_sum, sc.noise),
        paired,
    ))
}

/// The best sub registered into the delivered grid and cropped, plane by plane, to the area it and the master both cover
/// inside `base` (the gain's re-read of the sub; Plan D D1b; the covered pixels and not a rectangle inside them since
/// Athenaeum issue #129). `Ok(None)`, with a warn, when that area holds no rectangle of [`MIN_STATS_RECT_PX`] on either
/// side: nothing to pair. One frame plane resident at a time, and the area is set on plane 0 and shared by every plane. Factored out of [`paired_snr_gain`] so a test reads the
/// very crop the gain reads (Plan D D1 r3).
fn registered_sub_crop(
    input: &GroupInput<'_>,
    best: &StackFrame,
    master: &[f32],
    base: &crate::stacking::crop::CoveredArea,
    pool: &Arc<rayon::ThreadPool>,
    cancel: &AtomicBool,
) -> Result<Option<(crate::stacking::crop::CoveredArea, Vec<Vec<f32>>)>, IntegrationError> {
    use crate::integration::banded::BandPlanes;
    use crate::integration::source::FrameSource;
    use crate::stacking::crop::{covered_area, crop_plane, largest_covered_rect, CoveredArea};

    let (w, h, channels) = (input.width, input.height, input.channels);
    let plane_len = w * h;
    let mut src = RegisteredSource::open_materialized(
        &[materialized_frame(best)],
        w,
        h,
        0,
        input.interpolation,
        input.clamping,
    )?
    .with_pool(Arc::clone(pool));
    let mut band = BandPlanes::new(&src);
    let mut plane = vec![0f32; plane_len];
    let mut area: Option<CoveredArea> = None;
    let mut sub_planes: Vec<Vec<f32>> = Vec::with_capacity(channels);
    for p in 0..channels {
        if cancel.load(Ordering::Relaxed) {
            warn!(plane = p, "group integration cancelled");
            return Err(IntegrationError::Cancelled);
        }
        src.set_plane(p)?;
        src.read_band_with_progress(0, h, &mut band, 1, &|_: u64| {}, cancel)?;
        band.decode_frame_into(0, &mut plane);
        if p == 0 {
            let mut both = vec![f32::NAN; plane_len];
            for y in base.rect.y0..(base.rect.y0 + base.rect.height).min(h) {
                for x in base.rect.x0..(base.rect.x0 + base.rect.width).min(w) {
                    let k = y * w + x;
                    if base.holds(x, y) && plane[k].is_finite() && master[k].is_finite() {
                        both[k] = 1.0;
                    }
                }
            }
            area = largest_covered_rect(&both, w, h, 1)
                .filter(|r| r.width >= MIN_STATS_RECT_PX && r.height >= MIN_STATS_RECT_PX)
                .and_then(|_| covered_area(&both, w, h, 1));
            if area.is_none() {
                warn!(
                    frame_id = best.frame_id,
                    "snr_gain not measured: the best sub and the master share no usable rectangle; reporting 0.0"
                );
                return Ok(None);
            }
        }
        let r = area.as_ref().expect("set on plane 0").rect;
        sub_planes.push(crop_plane(&plane, w, r));
    }
    Ok(area.map(|a| (a, sub_planes)))
}

/// [`GroupStats::snr_gain`], per plane: `√(PSF SNR master / PSF SNR best
/// sub)` from a paired measurement.
///
/// PSF SNR is `TFlux² / σ²`, a power ratio, so the gain in SNR is its square
/// root. And the two must be measured alike: the master is an average of
/// WARPED frames, and the registration interpolation (the default cubic
/// B-spline smooths, `1/6 4/6 1/6`) lowers the noise of every frame it
/// resamples — the best sub's own measurement, taken on its raw pixels
/// before registration, has none of that. So the best sub is read here
/// through the very source [`integrate_planes`] read it from
/// ([`materialized_frame`]: its registered artifact or the on-the-fly warp),
/// and both images are measured with `measure` (the master's options) on
/// one area: the pixels inside `base` (the master's own statistics area)
/// where both are finite — a warped frame is NaN outside its footprint, and
/// TFlux sums over the stars in the area, so the areas must match.
///
/// Since v2 (Plan D D1b, PD-3) each PSF SNR is read over the group's one star
/// set only (since v4 the anchor's candidates) ([`GroupInput::common_stars`], the grid's coordinates, minus the
/// crop's origin): a star counts when it is matched and usable in BOTH crops
/// ([`paired_common_snr`]), the gain is `√` of the ratio of the two powers. A
/// clipped star, a blend or a wider PSF's extra flux outside the set cannot move
/// it, and it does not grow with the best sub's width.
///
/// The master crop and the best sub are measured the same way: by the one path (`Mixed` noise, since both are resampled:
/// no 3x3 detection median, which a resampled plane's noise does not allow), at the stacking star limit, each on its own
/// star list and with no width hint (v3, spec 5.6; the rescue by the width Measure read on the sub is gone with the
/// hint). Each side reads the weight-1 voters of its own list ([`ChannelMeasurement::whole`]). A side that is not
/// measured (no frame figure) makes the pair not measured.
///
/// One frame plane resident at a time (plus its crop). `0.0` for every
/// plane, with a warn, when the common area holds no rectangle of
/// [`MIN_STATS_RECT_PX`]; `0.0` for a plane without a common set (`reason`
/// "no positions": the plane fell back at the reweigh, or the group was never
/// reweighed) or with fewer than [`SNR_GAIN_MIN_STARS`] stars paired (`reason` "under 20
/// paired", or "not measured" when a side has no frame figure); `0.0` for a plane whose pair has no usable PSF SNR.
fn paired_snr_gain(
    input: &GroupInput<'_>,
    best: &StackFrame,
    master: &[f32],
    base: &crate::stacking::crop::CoveredArea,
    measure: &MeasureOptions,
    pool: &Arc<rayon::ThreadPool>,
    cancel: &AtomicBool,
) -> Result<Vec<f64>, IntegrationError> {
    use crate::stacking::crop::crop_plane;

    let (w, channels) = (input.width, input.channels);
    let plane_len = w * input.height;
    let positions = |p: usize| common_positions(input, p);
    if (0..channels).all(|p| positions(p).is_none()) {
        // No plane has a set: nothing to pair, so neither the best sub nor the master is measured again.
        for p in 0..channels {
            log_no_positions(input, p, best.frame_id);
        }
        return Ok(vec![0.0; channels]);
    }
    let Some((area, sub_planes)) = registered_sub_crop(input, best, master, base, pool, cancel)? else {
        return Ok(vec![0.0; channels]);
    };
    let r = area.rect;

    let measure_pair = |planes: &(dyn Fn(usize) -> Vec<f32> + Sync)| {
        pool.install(|| {
            measure_planes_covered(
                channels,
                r.width,
                r.height,
                measure,
                None,
                |_| area.present.as_deref(),
                |p| {
                    if cancel.load(Ordering::Relaxed) {
                        warn!(plane = p, "group integration cancelled");
                        return Err(IntegrationError::Cancelled);
                    }
                    Ok(Cow::Owned(planes(p)))
                },
            )
        })
    };
    // The master and the best sub are each measured on their own list (the one yardstick has no width hint).
    let master_m = measure_pair(&|p| crop_plane(&master[p * plane_len..(p + 1) * plane_len], w, r))?;
    let sub_m = measure_pair(&|p| sub_planes[p].clone())?;

    Ok(master_m
        .iter()
        .zip(sub_m.iter())
        .enumerate()
        .map(|(p, (m, s))| {
            let Some(set) = positions(p) else {
                log_no_positions(input, p, best.frame_id);
                return 0.0;
            };
            let (master_snr, sub_snr, paired) =
                match paired_common_snr(set, r, &m.measurement, &s.measurement, p, best.frame_id) {
                    Ok(pair) => pair,
                    Err(PairFault::NotMeasured) => {
                        warn!(
                            plane = p,
                            frame_id = best.frame_id,
                            reason = "not measured",
                            "snr_gain not measured: the master or the best sub has no star figure; reporting 0.0"
                        );
                        return 0.0;
                    }
                    Err(PairFault::Paired(paired)) => {
                        warn!(
                            plane = p,
                            frame_id = best.frame_id,
                            paired_stars = paired,
                            reason = "under 20 paired",
                            "snr_gain not measured: too few anchor stars are usable in both the best sub and the master; reporting 0.0"
                        );
                        return 0.0;
                    }
                };
            let gain = if sub_snr > 0.0 { (master_snr / sub_snr).sqrt() } else { f64::NAN };
            debug!(
                plane = p,
                frame_id = best.frame_id,
                master_psf_snr = master_snr,
                best_sub_psf_snr = sub_snr,
                paired_stars = paired,
                crop_x0 = r.x0,
                crop_y0 = r.y0,
                crop_width = r.width,
                crop_height = r.height,
                snr_gain = gain,
                "snr gain measured"
            );
            if gain.is_finite() {
                gain
            } else {
                warn!(
                    plane = p,
                    "snr_gain is not finite (the paired best sub has no usable PSF SNR); reporting 0.0"
                );
                0.0
            }
        })
        .collect())
}

/// Plane `p`'s anchor star set in the delivered grid's coordinates, `None` when the group has none for it (never
/// reweighed, the plane fell back, or an empty set).
fn common_positions<'a>(input: &GroupInput<'a>, p: usize) -> Option<&'a [(f64, f64)]> {
    input
        .common_stars
        .and_then(|sets| sets.get(p))
        .and_then(|set| set.as_deref())
        .filter(|set| !set.is_empty())
}

/// The "no positions" line of a plane without an anchor star set. The integrate side tells the two causes apart
/// by [`GroupInput::common_stars`] itself: `None` = the group was never reweighed (no aligned member, the LN reference
/// builder, the probes) - a configuration, not a fault, so a `debug!`; `Some` with the plane's entry
/// `None` (or empty) = the plane fell back at the reweigh, which warned and put a run warning on it already - kept at
/// `warn!` (the gain's absence is that fallback's consequence).
fn log_no_positions(input: &GroupInput<'_>, plane: usize, frame_id: i64) {
    if input.common_stars.is_none() {
        debug!(
            plane,
            frame_id,
            reason = "no positions",
            "snr_gain not measured: no anchor star set for this plane; reporting 0.0"
        );
    } else {
        warn!(
            plane,
            frame_id,
            reason = "no positions",
            "snr_gain not measured: no anchor star set for this plane; reporting 0.0"
        );
    }
}

/// How [`integrate_planes`] reads one frame: its materialized registered
/// artifact when there is one, else the on-the-fly warp of `path` through
/// `map`.
fn materialized_frame(frame: &StackFrame) -> MaterializedFrame {
    MaterializedFrame {
        registered_path: frame.registered_path.clone(),
        frame_id: Some(frame.frame_id),
        fallback: RegisteredFrame {
            path: frame.path.clone(),
            map: frame.map.clone(),
        },
    }
}

/// What is known of one frame, on one plane, of all that its expected noise rests on.
///
/// **The principle.** The expected noise decides alone only for a frame of which everything the model rests on is known
/// ([`Self::all`]). Any other frame has the percentile clip's room too ([`PERCENTILE`]): it is given the wider of the two
/// limits, so it loses a sample only where both would cut it. The model takes all that a sample stands off by for noise or
/// for the seeing, so what it is not told of cuts sound samples, the more the brighter the light.
///
/// A guess is not knowledge: a gain read off the pixels, or a scale taken from the sky, does not count.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Known {
    /// The gain is stated in the unit of the file itself: the photon noise of the light above the sky. A float light's
    /// `EGAIN` alone is not ([`ChannelMeasurement::uncertain_gain_e_per_unit`]).
    gain: bool,
    /// The frames are compared by the stars' light: the rejection normalizes them by their local grids, and every frame
    /// has one ([`locally_normalized`]). A pair for the whole frame takes its scale from the sky, so a nebula keeps the
    /// difference of transparency; it is no better for the frame the pairs are taken to, as the median a sample is judged
    /// by is made of all the frames, and one of them on such a pair moves it.
    star_light: bool,
    /// The FWHM is measured: how far the core of a star may differ by the seeing.
    fwhm: bool,
}

impl Known {
    /// `star_light` is the group's: whether every frame of it is [`locally_normalized`].
    fn of(frame: &StackFrame, star_light: bool, p: usize) -> Known {
        let fwhm = fwhm_on_the_grid(frame, p).is_some();
        Known { gain: frame.measurement.gain_e_per_unit.is_some(), star_light, fwhm }
    }

    fn all(self) -> bool {
        self.gain && self.star_light && self.fwhm
    }
}

/// Whether the rejection reads frame `i` through its own local grid: not under another rejection normalization, whatever
/// the output's is, nor for a frame `normalize` refused or left on its global pair.
fn locally_normalized(mode: RejectionNormalization, ln: Option<&[Option<LnFrameGrids>]>, i: usize) -> bool {
    mode == RejectionNormalization::Local && ln.and_then(|grids| grids.get(i)).is_some_and(Option::is_some)
}

/// The FWHM of a frame's stars in pixels of the reference grid, where the samples are compared.
fn fwhm_on_the_grid(frame: &StackFrame, p: usize) -> Option<f64> {
    let fwhm = frame.measurement.channels[p].fwhm_px?;
    Some(fwhm * frame.map.linear.scale()).filter(|w| w.is_finite() && *w > 0.0)
}

/// What noise the samples of plane `p` are expected to have ([`Rejection::ExpectedNoise`]), from the frames'
/// measurements, and which of the frames it judges alone ([`Known`]). A frame without a stated gain takes the uncertain one
/// it was measured with, or none (the sky's noise alone) where there is none.
///
/// `in_counts[k]` = frame `frame_indices[k]` is stacked in the camera's counts ([`RegisteredSource::in_counts`]). Measure
/// gives such a frame's sky in counts as well, but its noise and its gain per 65535 of them, as a float frame's; here they
/// are brought to the samples' unit. `star_light` is [`Known`]'s.
fn expected_noise(frames: &[StackFrame], frame_indices: &[usize], in_counts: &[bool], star_light: bool, p: usize) -> ExpectedNoise {
    let of = |(&i, &counts): (&usize, &bool)| {
        let (m, c) = (&frames[i].measurement, &frames[i].measurement.channels[p]);
        let unit = if counts { f64::from(ADU_SCALE) } else { 1.0 };
        let known = Known::of(&frames[i], star_light, p);
        FrameNoise {
            sky: c.median as f32,
            noise: (c.noise * unit) as f32,
            per_light: m.gain_e_per_unit.or(c.uncertain_gain_e_per_unit).map_or(0.0, |g| unit / g) as f32,
            percentile: (!known.all()).then_some((PERCENTILE.0 as f32, PERCENTILE.1 as f32)),
            fwhm: fwhm_on_the_grid(&frames[i], p).map(|w| w as f32),
        }
    };
    let frames: Vec<FrameNoise> = frame_indices.iter().zip(in_counts).map(of).collect();
    // Twice its FWHM from the centre a star is down to about a hundredth of its peak.
    let star_reach = frames.iter().filter_map(|f| f.fwhm).map(|w| (2.0 * w).ceil() as usize).max().unwrap_or(0);
    ExpectedNoise { frames, star_reach }
}

/// Logs, once for the group, which frames the expected noise does not judge alone, and for how many frames each fact of
/// [`Known`] is missing on a plane or more. Nothing when every frame is known.
fn log_missing_facts(input: &GroupInput<'_>, included: &[usize]) {
    let normalized = |&&i: &&usize| locally_normalized(input.normalization.rejection, input.ln, i);
    let grids = included.iter().filter(normalized).count();
    let known: Vec<Vec<Known>> = included
        .iter()
        .map(|&i| (0..input.channels).map(|p| Known::of(&input.frames[i], grids == included.len(), p)).collect())
        .collect();
    let without = |fact: fn(&Known) -> bool| known.iter().filter(|planes| !planes.iter().all(fact)).count();
    let Some(first) = known.iter().position(|planes| !planes.iter().all(|k| k.all())) else { return };
    warn!(
        path = %input.frames[included[first]].path.display(),
        frames = without(|k| k.all()),
        of = included.len(),
        no_stated_gain = without(|k| k.gain),
        no_local_normalization = included.len() - grids,
        no_fwhm = without(|k| k.fwhm),
        "expected noise with the percentile clip's room: a fact it rests on is missing"
    );
}

/// The per-plane engine loop shared by [`integrate_group`] and the LN
/// reference builder (`stacking::ln::reference::build_reference`, M2 Task
/// 4): for every plane, builds the rejection/output normalization pairs of
/// `frame_indices` against `input`'s own normalization reference
/// (`input.frames[input.reference]` — the anchor is always the group's
/// reference, whether or not it is itself one of `frame_indices`), opens a
/// `RegisteredSource` over exactly that subset and runs the weighted engine.
/// `weights[k]` is frame `frame_indices[k]`'s per-channel weight (length
/// `input.channels`; a missing channel weighs zero, same convention as the
/// caller building it) — callers with a real per-frame weight vector pass it
/// through unchanged, callers that want equal weighting (the LN reference)
/// pass all-`1.0` rows. `output_mode`/`rejection_mode`/`recipe`/`write_maps`
/// are explicit rather than read from `input.normalization`/`input.integration`
/// so a caller can force plain global normalization (the LN reference always
/// does) independently of what the group itself is configured to use —
/// `local_for_output` (M2) joins them for the same reason: the LN reference
/// forces it `false` (its own doc: local normalization "doesn't exist yet at
/// reference-build time"). `local_for_rejection` is not a separate parameter
/// — it is `rejection_mode == RejectionNormalization::Local`, since that
/// enum value already says the same thing a caller would otherwise have to
/// repeat.
///
/// `ln` (M2) is `Some` per-frame [`LnFrameGrids`], indexed like
/// `input.frames` (not `frame_indices`) — `None`, the whole option, is every
/// caller today; a frame's own entry is `None` when it has no sidecar. Per
/// plane, this wraps `ln[i].channels[p]` (`i` = the frame's index into
/// `input.frames`) as a `LocalNormRow` via [`local_norm_row`] and hands
/// the resulting per-frame-indices row of closures to
/// [`crate::integration::engine::StackParams::local`] — engine.rs never
/// depends on `LnGrid` directly (see `LocalNormRow`'s own doc for why).
///
/// `rej` (M3 Task 2) is `Some` when the caller wants per-frame rejection
/// bitmaps written for this group — every M1/M2 caller and the LN reference
/// builder pass `None`. Bound per plane via [`RejBitmapSet::plane_sink`] and
/// handed to [`crate::integration::engine::StackParams::rejection_bits`];
/// the caller (`integrate_group`) is responsible for checking
/// `rej.frames() == frame_indices.len()` before calling this — a mismatch
/// here would otherwise surface as an opaque `IntegrationError::BadInput`
/// from deep inside `integrate_stack` instead of a clear one at the group
/// boundary.
///
/// Returns one [`StackOutput`] per plane (in channel order) alongside the
/// OUTPUT normalization pair this call resolved for every entry of
/// `frame_indices`, per plane — the same pairs each plane fed
/// `StackParams::output` — for the caller to fold into
/// [`GroupOutput::output_pairs`] (Task 3's drizzle driver reads them back as
/// its ruling-R-M3-5 fallback pair). No stats/accumulation/writing beyond
/// that: the rest of the tail is the caller's job.
///
/// Runs on `pool`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn integrate_planes<'g>(
    input: &GroupInput<'_>,
    frame_indices: &[usize],
    weights: &[Vec<f32>],
    output_mode: OutputNormalization,
    rejection_mode: RejectionNormalization,
    local_for_output: bool,
    ln: Option<&'g [Option<LnFrameGrids>]>,
    rej: Option<&RejBitmapSet>,
    forced: Option<&RejForcedSource>,
    // The figures of the frames that show another field than the reference, from
    // [`common_areas`]; the caller reads them once, whatever the number of passes.
    areas: &CommonAreas,
    recipe: IntegrationRecipe,
    write_maps: bool,
    coverage: CoverageOptions,
    // An owned `Arc`, not a bare `&rayon::ThreadPool` (perf tier 1 Task 2):
    // this is the one place a `RegisteredSource` gets built for group
    // integration, and `RegisteredSource::with_pool` needs a clonable
    // handle to outlive the call the pool reference alone cannot provide.
    pool: &Arc<rayon::ThreadPool>,
    cancel: &AtomicBool,
    progress: &GroupProgress<'_>,
    io: IoPolicy,
) -> Result<(Vec<StackOutput>, Vec<Vec<NormalizationPair>>), IntegrationError> {
    if weights.len() != frame_indices.len() {
        return Err(IntegrationError::BadInput(format!(
            "{} frame indices but {} weight rows",
            frame_indices.len(),
            weights.len()
        )));
    }
    // Fix round 1, item 4: validate every provided grid's shape BEFORE any
    // rayon worker ever touches it. `LnGrid::evaluate_row_into` `assert!`s
    // `y < ref_height` and the row buffers' length against `ref_width` —
    // both would otherwise panic INSIDE a worker thread the first time a
    // mismatched grid's row got evaluated (Task 7 feeds cached, on-disk
    // sidecars into `ln`, which is exactly the kind of input this needs to
    // refuse cleanly rather than crash on).
    if let Some(grids) = ln {
        if grids.len() != input.frames.len() {
            return Err(IntegrationError::BadInput(format!(
                "local-normalization grids for {} frames, the group has {}",
                grids.len(),
                input.frames.len()
            )));
        }
        for (i, g) in grids.iter().enumerate() {
            let Some(fg) = g else { continue };
            if fg.channels.len() < input.channels {
                return Err(IntegrationError::BadInput(format!(
                    "frame {i} ({}) has {} LN channels, the group has {}",
                    input.frames[i].path.display(),
                    fg.channels.len(),
                    input.channels
                )));
            }
            for (c, grid) in fg.channels.iter().take(input.channels).enumerate() {
                if grid.ref_width != input.width || grid.ref_height != input.height {
                    return Err(IntegrationError::BadInput(format!(
                        "frame {i} ({}) LN grid channel {c} is {}x{}, the group is {}x{}",
                        input.frames[i].path.display(),
                        grid.ref_width,
                        grid.ref_height,
                        input.width,
                        input.height
                    )));
                }
            }
        }
    }
    let frames = input.frames;
    let n = frame_indices.len();
    let local_for_rejection = rejection_mode == RejectionNormalization::Local;
    let mut outputs = Vec::with_capacity(input.channels);
    let mut output_pairs_out: Vec<Vec<NormalizationPair>> = Vec::with_capacity(input.channels);

    // M4c Task 4 fix round 3, ruling R-T4-7: ONE source for the whole
    // group, re-pointed at each plane through `set_plane`, rather than a
    // fresh one per plane. The frame list does not depend on `p` — same
    // paths, same maps — so opening it three times for an OSC group only
    // re-opened every reader and, since M4c, rebuilt every frame's
    // displacement grid twice over for nothing. `set_plane` existed for
    // exactly this and had no production caller until now.
    //
    // Perf tier A Task 6a: read each frame's MATERIALIZED registered
    // artifact when `stacking::run` found one fresh at snapshot time
    // (`StackFrame::registered_path`), falling back per frame to the
    // on-the-fly warp otherwise — `RegisteredSource::open_materialized`
    // owns the readiness check and the ONE fallback `warn!`, see its own
    // doc.
    let registered_frames: Vec<MaterializedFrame> = frame_indices
        .iter()
        .map(|&i| materialized_frame(&frames[i]))
        .collect();
    let mut src = RegisteredSource::open_materialized(
        &registered_frames,
        input.width,
        input.height,
        0,
        input.interpolation,
        input.clamping,
    )?
    .with_pool(Arc::clone(pool));

    let by_expected_noise = matches!(recipe.rejection, Rejection::ExpectedNoise { .. });
    let star_light = frame_indices.iter().all(|&i| locally_normalized(rejection_mode, ln, i));

    for p in 0..input.channels {
        if cancel.load(Ordering::Relaxed) {
            warn!(plane = p, "group integration cancelled");
            return Err(IntegrationError::Cancelled);
        }
        (progress.on_plane)(p, input.channels);

        let ref_ls = frames[input.reference].measurement.channels[p].location_scale();
        let mut rejection_pairs = Vec::with_capacity(n);
        let mut output_pairs = Vec::with_capacity(n);
        let mut plane_weights = Vec::with_capacity(n);
        // M2: this plane's local-normalization row-evaluator FACTORIES, one
        // per entry of `frame_indices` (fix round 1, item 3 — `StackParams::local`
        // now carries factories, not evaluators: the engine calls one once
        // per worker thread, never sharing an evaluator, so no per-frame
        // lock is needed). `local_factories` owns the boxed factory
        // closures (each wraps one frame's already-validated `LnGrid` for
        // channel `p`), `local_refs` is the `&dyn Fn` view `StackParams::local`
        // actually wants. Built even when `ln` is `None` (every entry then
        // comes out `None` too) so the plumbing has one shape regardless —
        // negligible cost, `n` is small.
        let mut local_factories: Vec<Option<Box<LocalNormRowFactory<'_>>>> = Vec::with_capacity(n);
        for (k, &i) in frame_indices.iter().enumerate() {
            let f = &frames[i];
            let (ref_ls, frame_ls) = match areas.get(i).and_then(Option::as_ref) {
                Some(planes) => planes[p],
                None => (ref_ls, f.measurement.channels[p].location_scale()),
            };
            let rp = rejection_pair(ref_ls, frame_ls, rejection_mode);
            let op = output_pair(ref_ls, frame_ls, output_mode);
            rejection_pairs.push(rp);
            output_pairs.push(op);
            plane_weights.push(weights[k].get(p).copied().unwrap_or(0.0));
            let grid = ln
                .and_then(|grids| grids.get(i))
                .and_then(|g| g.as_ref())
                .map(|fg| &fg.channels[p]);
            local_factories.push(grid.map(|grid| {
                Box::new(local_norm_row_factory(grid)) as Box<LocalNormRowFactory<'_>>
            }));
        }
        let local_refs: Vec<Option<&LocalNormRowFactory<'_>>> =
            local_factories.iter().map(|o| o.as_deref()).collect();

        src.set_plane(p)?;

        // M3 Task 2: this plane's rejection-bit sink, when the caller asked
        // for one — an owned `Option<RejPlaneSink>` so `StackParams` can
        // borrow a `&dyn RejectionBitSink` from it for the `integrate_stack`
        // call just below.
        let sink = rej.map(|r| r.plane_sink(p));
        // M4c Task 3: and this plane's forced-rejection source, when the
        // caller is running the SECOND pass over a group's processed
        // (`.rejl`) bitmaps — owned here for the same borrow reason.
        let forced_plane = forced.map(|f| f.plane_source(p));
        let noise = by_expected_noise.then(|| expected_noise(frames, frame_indices, &src.in_counts(), star_light, p));
        let params = StackParams {
            rejection: &rejection_pairs,
            output: &output_pairs,
            weights: &plane_weights,
            range_low: input.integration.range_low.map(|v| v as f32),
            range_high: input.integration.range_high.map(|v| v as f32),
            rejection_maps: write_maps,
            local: ln.is_some().then_some(local_refs.as_slice()),
            local_for_rejection,
            local_for_output,
            rejection_bits: sink.as_ref().map(|s| s as &dyn RejectionBitSink),
            // M4c Task 3: the second pass's forced bits, bound to this
            // plane the same way the sink above is.
            forced_rejection: forced_plane.as_ref().map(|f| f as &dyn RejectionBitSource),
            coverage: coverage.count && p == 0,
            empty_as_nan: coverage.empty_as_nan,
            noise: noise.as_ref(),
        };
        // `EngineProgress` itself is not `Copy` — only its two `&dyn Fn`
        // fields are — so it must be rebuilt (not read) from
        // `progress.engine` each plane, since we only hold
        // `&GroupProgress`, not an owned one.
        let engine_progress = EngineProgress {
            on_band: progress.engine.on_band,
            on_combine: progress.engine.on_combine,
        };
        let mut out = integrate_stack(&src, &params, recipe, pool, cancel, engine_progress, io)?;
        if !coverage.count {
            // counted only to mark the uncovered pixels NaN: a whole plane nobody reads
            out.coverage = None;
        }
        outputs.push(out);
        output_pairs_out.push(output_pairs);
    }

    // Perf tier A M1 fix wave: this call's own LN row-buffer pool (one
    // `(Vec<f32>, Vec<f32>)` per frame, per WORKER thread) is done growing
    // the moment the last plane above returns — release it now rather than
    // letting it sit resident for the rest of the process. Guarded on `ln`
    // itself (not, say, `local_for_output || local_for_rejection`): a
    // non-LN call's `RowState::local` is always empty and its `Drop` never
    // touches the thread-local (see its own doc), so the broadcast would
    // find nothing to clear — skip the cross-thread round trip entirely.
    if ln.is_some() {
        pool.broadcast(|_| crate::integration::engine::release_ln_row_buffers());
    }

    Ok((outputs, output_pairs_out))
}

/// Which frames join the stack once the min-weight floor is applied, the drop's DECISION: a frame whose lowest
/// per-channel normalized weight sits below `min_weight` never joins the stack; the reference is exempt (dropping it
/// would leave nothing to normalize the rest against). Returns the included frame indices into `frames`, in `frames`'
/// own order.
///
/// Extracted so `stacking::run` can compute the SAME set BEFORE calling [`integrate_group`], to size and order a
/// group's rejection-bitmap set to match what `integrate_group` will actually integrate — the two must never disagree
/// about which frames survive the floor, so this is the only place the rule itself is expressed; both callers pass
/// identical inputs and get an identical answer, deterministically.
pub fn included_after_min_weight(
    frames: &[StackFrame],
    reference: usize,
    min_weight: f64,
) -> Vec<usize> {
    frames
        .iter()
        .enumerate()
        .filter_map(|(i, f)| {
            let wmin = f
                .weight
                .normalized
                .iter()
                .cloned()
                .fold(f64::INFINITY, f64::min);
            (wmin >= min_weight || i == reference).then_some(i)
        })
        .collect()
}

/// How many integration passes a group makes: how many times `integrate_planes` runs for it: twice when large-scale
/// rejection is on AND the run created a rejection-bitmap set for the group to derive the structures from (without
/// one there is nothing to filter), once otherwise.
///
/// The ONE place the rule is expressed — `stacking::run` calls it too, to
/// size the Integrate stage's own progress space before `integrate_group`
/// runs, so the two can never disagree about how many plane-slots a group's
/// integration will report.
pub fn large_scale_passes(integration: &IntegrationConfig, has_rej: bool) -> usize {
    if integration.large_scale.enabled && has_rej {
        2
    } else {
        1
    }
}

/// The group's best sub (spec §4.4): the included frame with the highest normalized mean weight, ties broken by the
/// star count read unrounded (spec 5.2, [`star_count_ranks`]), so two frames that both show the same rounded count are
/// still told apart. `None` when no frame is included.
fn best_sub_idx(frames: &[StackFrame], weights: &[FrameWeight], included: &[bool], psf_family: bool) -> Option<usize> {
    let star_counts = star_count_ranks(frames.iter().map(|f| f.measurement.min_stars_weighted()));
    let measurements: Vec<&FrameMeasurement> = frames.iter().map(|f| &f.measurement).collect();
    // Under the PSF family a frame under ten voters is the best sub only when no measured frame is included (issue #38).
    let eligible = pick_eligible(&measurements, included, psf_family);
    best_by_weight(weights, &eligible, &star_counts)
}

/// Filters every included frame's first-pass bitmap to its large-scale
/// structures, writes each as its `.rejl` sibling and reads the set back as
/// the engine's forced-rejection source (M4c Task 3).
///
/// Parallel over FRAMES on the caller's pool, one frame's bitmap in RAM per
/// worker at a time (a 6248x4176 mono bitmap is ≈ 3.3 MB, and
/// [`process_large_scale`] works in two `u8` scratch planes of the same
/// geometry) — never every frame's at once. The `.rejl` files are written
/// rather than kept in memory because they are also what the drizzle stage
/// reads back (the same bits the master was built with) and what a
/// `keepAll` run leaves behind for inspection.
/// `IntegrationError::Cancelled` is returned distinctly — it is the RUN's
/// own cancel, which must propagate rather than degrade into "large-scale
/// rejection skipped"; every other failure comes back as
/// [`IntegrationError::Decode`] carrying the `anyhow` chain, and the caller
/// keeps the first pass's master.
fn build_forced_source(
    rej_set: &RejBitmapSet,
    input: &GroupInput<'_>,
    included_count: usize,
    pool: &rayon::ThreadPool,
    cancel: &AtomicBool,
) -> Result<RejForcedSource, IntegrationError> {
    use rayon::prelude::*;
    let cfg = input.integration.large_scale;
    let (w, h, c) = (input.width, input.height, input.channels);
    pool.install(|| {
        (0..included_count)
            .into_par_iter()
            .map(|k| {
                // Checked per FRAME: the filter is a couple of O(pixels)
                // passes per plane, so this bounds how long a cancel waits
                // to a single frame's own filtering.
                if cancel.load(Ordering::Relaxed) {
                    return Err(IntegrationError::Cancelled);
                }
                let bits = RejBitmap::read(rej_set.path(k), w, h, c)
                    .map_err(|e| IntegrationError::Decode(format!("{e:#}")))?;
                let processed = process_large_scale(&bits, cfg.protected_layers, cfg.growth);
                processed
                    .write(rej_set.processed_path(k).as_path())
                    .map_err(|e| IntegrationError::Decode(format!("{e:#}")))
            })
            .collect::<Result<(), IntegrationError>>()
    })?;
    let paths: Vec<PathBuf> = (0..included_count)
        .map(|k| rej_set.processed_path(k))
        .collect();
    RejForcedSource::load(&paths, w, h, c).map_err(|e| IntegrationError::Decode(format!("{e:#}")))
}

/// Integrates one group, plane by plane: resolves the Auto rejection rule, drops any frame below the weight floor,
/// builds the rejection/output normalization pairs from the reference frame's measurement, and runs the weighted
/// engine once per plane through a `RegisteredSource`. `frames.len() ≥ 3` after the drop, or this refuses.
///
/// Runs on `pool`.
#[allow(clippy::too_many_arguments)]
pub fn integrate_group(
    input: &GroupInput<'_>,
    measure: &MeasureOptions,
    pool: &Arc<rayon::ThreadPool>,
    cancel: &AtomicBool,
    progress: &GroupProgress<'_>,
    io: IoPolicy,
) -> Result<GroupOutput, IntegrationError> {
    let group_start = Instant::now();
    let frames = input.frames;
    if frames.len() < 3 {
        return Err(IntegrationError::BadInput(format!(
            "{} frames, need at least 3 to integrate a group",
            frames.len()
        )));
    }
    validate_group_input(input)?;

    // Min-weight drop (spec §6.2): the DECISION lives in
    // `included_after_min_weight` (M3 Task 5) — `stacking::run` calls the
    // same function, with the same inputs, to size and order a group's
    // rejection-bitmap set BEFORE this call ever runs, so the two must never
    // compute two different answers. The per-frame `warn!`s below are this
    // function's own diagnostics over the extracted result, not a second
    // copy of the drop rule itself.
    let min_weight = input.integration.min_weight;
    let included = included_after_min_weight(frames, input.reference, min_weight);
    let mut included_mask = vec![false; frames.len()];
    for &i in &included {
        included_mask[i] = true;
    }
    let mut dropped_below_min_weight = 0usize;
    for (i, f) in frames.iter().enumerate() {
        if !included_mask[i] {
            let wmin = f
                .weight
                .normalized
                .iter()
                .cloned()
                .fold(f64::INFINITY, f64::min);
            dropped_below_min_weight += 1;
            warn!(
                path = %f.path.display(),
                weight = wmin,
                min_weight,
                "frame dropped below the minimum weight"
            );
        } else if i == input.reference {
            let wmin = f
                .weight
                .normalized
                .iter()
                .cloned()
                .fold(f64::INFINITY, f64::min);
            if wmin < min_weight {
                warn!(
                    path = %f.path.display(),
                    weight = wmin,
                    min_weight,
                    "reference frame is below the minimum weight but is never dropped"
                );
            }
        }
    }
    if included.len() < 3 {
        return Err(IntegrationError::BadInput(format!(
            "fewer than 3 frames after the weight floor ({})",
            included.len()
        )));
    }
    let included_count = included.len();

    // M3 Task 2: a rejection-bitmap set is sized (and its stems ordered) to
    // the frames the RUN expected to be included at the time it created it
    // (Task 5) — the min-weight drop above must not silently shift that
    // count out from under it, or `RejPlaneSink::record_band` would write
    // bits for a frame index that doesn't exist in `set` (or leave a
    // trailing file no included frame ever fills).
    if let Some(rej_set) = input.rej {
        if rej_set.frames() != included_count {
            return Err(IntegrationError::BadInput(format!(
                "rejection bitmap set has {} frames, {included_count} included after the weight floor",
                rej_set.frames()
            )));
        }
        // Fix round 1, I2: the frame-count check above catches a size
        // mismatch, but a set built for the wrong WIDTH/HEIGHT/CHANNELS
        // (e.g. a stale set from a previous, differently-sized group) would
        // otherwise sail through here — `RejPlaneSink::record_band`'s
        // offset arithmetic runs past its own `set_len`'d end, `write_at`
        // silently EXTENDS the file, and the mistake would only surface
        // much later when `RejBitmap::read` reports a length/geometry
        // mismatch — after the group's whole integration has already been
        // paid for. Refused here instead, before any pixel work runs.
        if rej_set.width() != input.width
            || rej_set.height() != input.height
            || rej_set.channels() != input.channels
        {
            return Err(IntegrationError::BadInput(format!(
                "rejection bitmap set geometry {}x{}x{} != group geometry {}x{}x{}",
                rej_set.width(),
                rej_set.height(),
                rej_set.channels(),
                input.width,
                input.height,
                input.channels
            )));
        }
    }

    // A frame whose own weight vector doesn't match the group's channel
    // count silently weighs zero on the missing planes (see the per-plane
    // loop below) — worth a warn per frame, once, not once per plane.
    for &i in &included {
        let f = &frames[i];
        if f.weight.normalized.len() != input.channels {
            warn!(
                path = %f.path.display(),
                weight_channels = f.weight.normalized.len(),
                channels = input.channels,
                "weight channel count differs from the group; missing channels weigh zero"
            );
        }
    }

    let mut recipe = IntegrationRecipe {
        combination: input.integration.combination,
        rejection: input.integration.rejection.resolve(included_count),
    };
    if matches!(recipe.rejection, Rejection::ExpectedNoise { .. }) {
        let without = |i: &&usize| frames[**i].measurement.channels.iter().any(|c| !(c.noise > 0.0 && c.noise.is_finite()));
        if let Some(&i) = included.iter().find(without) {
            warn!(path = %frames[i].path.display(), "a frame has no measured noise; rejecting by the percentile clip");
            recipe.rejection = Rejection::PercentileClip { low: PERCENTILE.0, high: PERCENTILE.1 };
        } else {
            log_missing_facts(input, &included);
        }
    }
    info!(frames = included_count, recipe = %recipe.describe(), "group integration started");

    // The included frame with the highest normalized-mean weight (spec
    // §4.4's "best sub"), fixed once for the whole group — `best_by_weight`
    // is the same helper Plan 2's selection stage uses, restricted here to
    // the frames this group actually kept.
    let weight_snapshot: Vec<FrameWeight> = frames.iter().map(|f| f.weight.clone()).collect();
    let included_mask: Vec<bool> = (0..frames.len()).map(|i| included.contains(&i)).collect();
    let best_idx = best_sub_idx(frames, &weight_snapshot, &included_mask, input.psf_family)
        .expect("included has at least 3 frames");

    let plane_pixels = input.width * input.height;
    let mut data = Vec::with_capacity(plane_pixels * input.channels);
    let mut rejection_low = input
        .integration
        .write_rejection_maps
        .then(|| Vec::with_capacity(plane_pixels * input.channels));
    let mut rejection_high = input
        .integration
        .write_rejection_maps
        .then(|| Vec::with_capacity(plane_pixels * input.channels));

    let mut rejected_low_total = 0u64;
    let mut rejected_high_total = 0u64;
    let mut samples_total = 0u64;
    let mut per_frame_samples = vec![0u64; included_count];
    let mut per_frame_rejected = vec![0u64; included_count];
    let mut read_ms_total = 0u64;
    let mut combine_ms_total = 0u64;
    let mut bytes_read_total = 0u64;

    let mut master_noise = Vec::with_capacity(input.channels);
    let mut master_location = Vec::with_capacity(input.channels);
    let mut master_scale = Vec::with_capacity(input.channels);
    let mut best_sub_noise = Vec::with_capacity(input.channels);
    let mut master_psf_snr = Vec::with_capacity(input.channels);
    let mut best_sub_psf_snr = Vec::with_capacity(input.channels);
    let mut snr_gain = Vec::with_capacity(input.channels);
    let mut master_fwhm_px = Vec::with_capacity(input.channels);
    let mut master_eccentricity = Vec::with_capacity(input.channels);

    // Per-channel weight row for each included frame, in `included` order —
    // the same `.get(p).copied().unwrap_or(0.0)` convention the per-plane
    // loop used inline before this was pulled out into `integrate_planes`
    // (a frame whose own weight vector is short weighs zero on the missing
    // channels, warned above).
    let weights_per_frame: Vec<Vec<f32>> = included
        .iter()
        .map(|&i| {
            let f = &frames[i];
            (0..input.channels)
                .map(|p| f.weight.normalized.get(p).copied().unwrap_or(0.0) as f32)
                .collect()
        })
        .collect();

    // M4c Task 3: with large-scale rejection on, `integrate_planes` runs
    // twice and the plane-progress space is twice as wide — pass 1 reports
    // planes `0..channels`, pass 2 `channels..2·channels`, both against the
    // same doubled total. `stacking::run` derives the SAME total from
    // [`large_scale_passes`], so its own band/combine ticks (which read the
    // plane index this `on_plane` stamps) stay on one scale.
    let passes = large_scale_passes(input.integration, input.rej.is_some());
    let planes_total = input.channels * passes;
    let on_plane_pass1 = |p: usize, _total: usize| (progress.on_plane)(p, planes_total);
    let progress_pass1 = GroupProgress {
        on_plane: &on_plane_pass1,
        engine: EngineProgress {
            on_band: progress.engine.on_band,
            on_combine: progress.engine.on_combine,
        },
    };

    let areas = common_areas(input, &included, input.normalization.output, input.normalization.rejection, pool, cancel)?;
    let (mut outputs, mut output_pairs) = integrate_planes(
        input,
        &included,
        &weights_per_frame,
        input.normalization.output,
        input.normalization.rejection,
        // M2 Task 7: `input.ln` carries whatever real per-frame grids
        // `stacking::run` resolved for this group (`None` when local
        // normalization never ran for it at all) — `local_for_output` is
        // `input.normalization.local.enabled` regardless of whether any
        // frame actually has a grid; a frame with none falls back to its
        // global pair either way (see `integrate_planes`'s own doc).
        input.normalization.local.enabled,
        input.ln,
        input.rej,
        None,
        &areas,
        recipe,
        input.integration.write_rejection_maps,
        CoverageOptions {
            // the statistics below read the covered pixels only
            count: true,
            empty_as_nan: false,
        },
        pool,
        cancel,
        &progress_pass1,
        io,
    )?;

    // M4c Task 3, the second pass (spec §6.2, ruling R-M4c-4): every
    // included frame's first-pass bitmap is filtered to its large-scale
    // structures, written as a `.rejl` sibling, and forced out of a fresh
    // integration — whose output REPLACES the first pass's. Pass 1's own
    // I/O cost is folded into the group's totals below, so the group still
    // reports what the run actually paid.
    let mut large_scale_rejected_fraction: Option<f64> = None;
    let mut second_pass_rej_ok = false;
    let mut pass_one_cost = (0u64, 0u64, 0u64);
    if passes > 1 {
        let rej_set = input
            .rej
            .expect("large_scale_passes only returns 2 when a bitmap set exists");
        // B3's latch (M3): a WRITE fault mid-pass-1 means the bitmaps are
        // incomplete, so the structures derived from them would be wrong —
        // the group keeps pass 1's master, with the reason logged here and
        // surfaced as a run warning by `stacking::run` (which sees
        // `large_scale_rejected_fraction: None` against an enabled config).
        if let Some(reason) = rej_set.failure() {
            warn!(
                error = %reason,
                "large-scale rejection skipped: the first pass's rejection bitmaps are incomplete"
            );
        } else {
            match build_forced_source(rej_set, input, included_count, pool, cancel) {
                Ok(forced) => {
                    pass_one_cost = outputs.iter().fold((0, 0, 0), |acc, o| {
                        (
                            acc.0 + o.base.read_duration.as_millis() as u64,
                            acc.1 + o.base.combine_duration.as_millis() as u64,
                            acc.2 + o.base.bytes_read,
                        )
                    });
                    let forced_fraction = forced.forced_fraction();
                    info!(
                        frames = included_count,
                        protected_layers = input.integration.large_scale.protected_layers,
                        growth = input.integration.large_scale.growth,
                        large_scale_forced = forced_fraction,
                        "large-scale rejection: re-integrating with the processed bitmaps"
                    );
                    let channels = input.channels;
                    let on_plane_pass2 =
                        |p: usize, _total: usize| (progress.on_plane)(channels + p, planes_total);
                    let progress_pass2 = GroupProgress {
                        on_plane: &on_plane_pass2,
                        engine: EngineProgress {
                            on_band: progress.engine.on_band,
                            on_combine: progress.engine.on_combine,
                        },
                    };
                    // Fix round 1, ruling R-T3-1: pass 2 gets a sink of its
                    // OWN — a second, freshly-created set under
                    // `rej/run-<id>/<group>/pass2/`. Its bits are the
                    // master's real rejected set (the forced structures the
                    // engine records as rejections, plus whatever pass 2's
                    // own algorithm and range tests rejected), which is
                    // what drizzle must see; the `.rejl` files stay as the
                    // intermediate that produced the forced set. Never a
                    // rewrite of pass 1's own files: `record_band` skips a
                    // frame with no bits in a band, trusting `create`'s
                    // zero-fill, so pass 1's bits would survive wherever
                    // pass 2 had none. A create failure is not fatal — pass
                    // 2 still runs and the master is still correct; only
                    // drizzle loses its input, which `stacking::run` turns
                    // into the same "drizzle skipped for this group"
                    // degradation a pass-1 bitmap failure already gets.
                    //
                    // …but only when something will READ it: the Drizzle
                    // stage is the one consumer, so a standalone
                    // large-scale run (drizzle off) writes no third set at
                    // all — see `GroupInput::second_pass_bitmaps`.
                    let second_set = if !input.second_pass_bitmaps {
                        None
                    } else {
                        match rej_set.create_second_pass() {
                            Ok(set) => Some(set),
                            Err(e) => {
                                warn!(
                                    error = %format!("{e:#}"),
                                    "the second pass's rejection bitmaps could not be created; \
                                     the master is unaffected"
                                );
                                None
                            }
                        }
                    };
                    let (second, pairs) = integrate_planes(
                        input,
                        &included,
                        &weights_per_frame,
                        input.normalization.output,
                        input.normalization.rejection,
                        input.normalization.local.enabled,
                        input.ln,
                        second_set.as_ref(),
                        Some(&forced),
                        &areas,
                        recipe,
                        input.integration.write_rejection_maps,
                        CoverageOptions {
                            // the statistics below read the covered pixels only
            count: true,
                            empty_as_nan: false,
                        },
                        pool,
                        cancel,
                        &progress_pass2,
                        io,
                    )?;
                    // A WRITE fault mid-pass-2 latches the same way pass
                    // 1's does, and makes that set untrustworthy for the
                    // same reason.
                    second_pass_rej_ok = match second_set.as_ref().and_then(|s| s.failure()) {
                        Some(reason) => {
                            warn!(
                                error = %reason,
                                "the second pass's rejection bitmaps are incomplete; \
                                 the master is unaffected"
                            );
                            false
                        }
                        None => second_set.is_some(),
                    };
                    outputs = second;
                    output_pairs = pairs;
                    large_scale_rejected_fraction = Some(forced_fraction);
                }
                // The run's own cancel propagates; anything else keeps the
                // first pass's master with a warning (`stacking::run`
                // turns the `None` fraction into a run warning).
                Err(IntegrationError::Cancelled) => {
                    warn!("group integration cancelled");
                    return Err(IntegrationError::Cancelled);
                }
                Err(e) => warn!(
                    error = %e,
                    "large-scale rejection skipped: the rejection bitmaps could not be processed"
                ),
            }
        }
    }
    read_ms_total += pass_one_cost.0;
    combine_ms_total += pass_one_cost.1;
    bytes_read_total += pass_one_cost.2;

    let mut coverage: Option<Vec<f32>> = None;
    // The pixels the statistics read (Athenaeum issue #129).
    let mut measure_area = crate::stacking::crop::CoveredArea::full(input.width, input.height);
    for (p, mut out) in outputs.into_iter().enumerate() {
        if p == 0 {
            coverage = out.coverage.take();
        }
        // `integrate_planes` already checks `cancel` before each plane's own
        // engine work; this check stops the tail at the next plane boundary
        // the way the pre-extraction single loop did, and the master
        // measurement after this loop checks it again before each plane.
        if cancel.load(Ordering::Relaxed) {
            warn!(plane = p, "group integration cancelled");
            return Err(IntegrationError::Cancelled);
        }
        // `integrate_planes` no longer exposes a per-plane wall-clock split
        // (it opens ONE `RegisteredSource` for the group — ruling R-T4-7 —
        // and runs every plane's `set_plane` + `integrate_stack` before
        // this tail even starts), so the logged `duration_ms` below is
        // now `out.base`'s own read+combine time plus this tail's own
        // elapsed time — the dominant costs, not the source's
        // (comparatively negligible) setup — rather than the true
        // open-to-tail span the pre-extraction code measured.
        let stats_start = Instant::now();

        read_ms_total += out.base.read_duration.as_millis() as u64;
        combine_ms_total += out.base.combine_duration.as_millis() as u64;
        bytes_read_total += out.base.bytes_read;

        data.extend_from_slice(&out.base.data);
        if let Some(acc) = rejection_low.as_mut() {
            acc.extend_from_slice(
                out.rejection_low
                    .as_deref()
                    .expect("engine returns maps when rejection_maps is set"),
            );
        }
        if let Some(acc) = rejection_high.as_mut() {
            acc.extend_from_slice(
                out.rejection_high
                    .as_deref()
                    .expect("engine returns maps when rejection_maps is set"),
            );
        }

        rejected_low_total += out.rejected_low;
        rejected_high_total += out.rejected_high;
        let plane_samples: u64 = out.samples_per_frame.iter().sum();
        samples_total += plane_samples;
        for k in 0..included_count {
            per_frame_samples[k] += out.samples_per_frame.get(k).copied().unwrap_or(0);
            per_frame_rejected[k] += out.rejected_per_frame.get(k).copied().unwrap_or(0);
        }

        // Master measurement (spec §6) runs after this loop, every plane at
        // once (below); its rectangle is chosen here, on plane 0.
        // Plan 6b-3 D4 refinement (review I1, final review A1): on a grid the
        // statistics come from the pixels at least half the group's frames
        // cover (`k = ceil(n / 2)`; plane 0's count, the planes share the
        // footprint), so the deep centre of the stack is what they describe
        // and not the one-frame fringe a wide offset frame adds. The pixels,
        // not a rectangle inside them (issue #129): frames turned against the
        // grid leave a rectangle under half of what they cover. When the
        // largest rectangle those pixels hold is empty or under
        // [`MIN_STATS_RECT_PX`] on a side the measurement falls back to
        // `k = 1` (a `warn!` names both sizes). The group then fails,
        // visibly, when no frame covers the grid (the master would be all
        // zeros) or when the chosen rectangle is under [`MIN_STATS_RECT_PX`]:
        // whole-plane statistics would read the uncovered 0.0 as data. A frame
        // set reads every pixel a frame covers, on the whole plane: the strips
        // its shifted frames leave bare are 0.0 too.
        if p == 0 && !input.stats_on_covered {
            measure_area.present = coverage.as_deref().and_then(|c| {
                crate::stacking::crop::present_mask(measure_area.rect, |i| c[i] >= 1.0, input.width)
            });
        }
        if p == 0 && input.stats_on_covered {
            let big_enough = |r: &crate::stacking::crop::CropRect| {
                r.width >= MIN_STATS_RECT_PX && r.height >= MIN_STATS_RECT_PX
            };
            let half = u32::try_from(included_count.div_ceil(2))
                .unwrap_or(u32::MAX)
                .max(1);
            let rect_at = |k: u32| {
                coverage.as_deref().and_then(|c| {
                    crate::stacking::crop::largest_covered_rect(c, input.width, input.height, k)
                })
            };
            let mut depth = half;
            let mut held = rect_at(half).filter(big_enough);
            if held.is_none() {
                let one = rect_at(1);
                if let (true, Some(fallback)) = (half > 1, one) {
                    let deep = rect_at(half);
                    warn!(
                        count = half,
                        width = deep.map_or(0, |r| r.width),
                        height = deep.map_or(0, |r| r.height),
                        crop_width = fallback.width,
                        crop_height = fallback.height,
                        "statistics rectangle too small at half coverage; measured at one frame"
                    );
                }
                depth = 1;
                held = one;
            }
            match held {
                Some(r) if big_enough(&r) => {
                    measure_area = coverage
                        .as_deref()
                        .and_then(|c| crate::stacking::crop::covered_area(c, input.width, input.height, depth))
                        .expect("a rectangle at this depth is covered");
                    let r = measure_area.rect;
                    debug!(
                        crop_x0 = r.x0,
                        crop_y0 = r.y0,
                        crop_width = r.width,
                        crop_height = r.height,
                        count = depth,
                        "master statistics on the covered area"
                    )
                }
                Some(r) => {
                    return Err(IntegrationError::BadInput(format!(
                        "the covered part of the grid is only {} x {} px, below the {} x {} px \
                         minimum for the master's statistics",
                        r.width, r.height, MIN_STATS_RECT_PX, MIN_STATS_RECT_PX
                    )));
                }
                None => {
                    return Err(IntegrationError::BadInput(
                        "no frame of this group covers the grid".to_string(),
                    ));
                }
            }
        }
        let plane_duration_ms = (out.base.read_duration
            + out.base.combine_duration
            + stats_start.elapsed())
        .as_millis() as u64;
        // Perf tier A Task 0 (audit §3.3, item I11): the plane's total
        // pixel-stack count — every combine call, one per output pixel —
        // is what `rejection_iters_total`/`lad_steps_total` divide by
        // for the means below.
        let plane_pixels = (out.base.width * out.base.height).max(1) as f64;
        debug!(
            plane = p,
            rejected_low = out.rejected_low,
            rejected_high = out.rejected_high,
            read_ms = out.base.read_duration.as_millis() as u64,
            combine_ms = out.base.combine_duration.as_millis() as u64,
            combine_cpu_ms = out.base.combine_cpu_duration.as_millis() as u64,
            rejection_iters_mean = out.base.rejection_iters_total as f64 / plane_pixels,
            lad_steps_mean = out.base.lad_steps_total as f64 / plane_pixels,
            duration_ms = plane_duration_ms,
            "plane integrated"
        );
    }

    // Master measurement (spec §6), every plane through the one multi-plane
    // entry (Plan A Task 8 fix wave, owner ruling 2026-10-09): a 3-plane
    // master is a debayered OSC group's (Q3) and gets the cross-plane rule,
    // so every plane's verdict pass runs before any plane's statistics —
    // hence here, after the plane loop, on `data` (on the covered rectangle
    // when one was chosen). The entry wants
    // `Option<&Arc<rayon::ThreadPool>>`, which the group driver's plain
    // `&rayon::ThreadPool` can't supply — it runs inside `pool.install`
    // instead so its own parallel work still lands on the caller's pool,
    // with `None` for the explicit handle. `cancel` is checked before each
    // plane is handed over.
    let plane_len = input.width * input.height;
    let crop = Some(measure_area.rect).filter(|r| !r.is_full(input.width, input.height));
    let (measure_w, measure_h) = crop.map_or((input.width, input.height), |r| (r.width, r.height));
    // The master is measured at the stacking star limit like every frame (the one yardstick has no `fitStars`).
    let master_measure = measure.clone();
    let measured = pool.install(|| {
        measure_planes_covered(
            input.channels,
            measure_w,
            measure_h,
            &master_measure,
            None,
            |_| measure_area.present.as_deref(),
            |p| {
                if cancel.load(Ordering::Relaxed) {
                    warn!(plane = p, "group integration cancelled");
                    return Err(IntegrationError::Cancelled);
                }
                let plane_data = &data[p * plane_len..(p + 1) * plane_len];
                Ok(match crop {
                    Some(r) => Cow::Owned(crate::stacking::crop::crop_plane(
                        plane_data,
                        input.width,
                        r,
                    )),
                    None => Cow::Borrowed(plane_data),
                })
            },
        )
    })?;
    for (p, measured) in measured.iter().enumerate() {
        let cm = &measured.measurement.channel;
        master_noise.push(cm.noise);
        master_location.push(cm.location);
        master_scale.push(cm.scale);
        // A figure the master did not measure is stored as absent, never as 0.
        master_fwhm_px.push(cm.fwhm_px);
        master_eccentricity.push(cm.eccentricity);
        // Plan D D1b: over the anchor stars when the plane has them (the stars the master matches, in the
        // crop's own pixels), else every star of the master.
        let master_snr = match (common_positions(input, p), cm.fwhm_px) {
            (None, _) => cm.psf_snr,
            (Some(set), None) => {
                warn!(
                    plane = p,
                    common_stars = set.len(),
                    reason = "not measured",
                    "master psf snr over every star: the master has no star figure"
                );
                cm.psf_snr
            }
            (Some(set), Some(field_fwhm)) => {
                let origin = crop.map_or((0, 0), |r| (r.x0, r.y0));
                let inside = positions_in_crop(set, origin, (measure_w, measure_h));
                let fits = &measured.measurement.fits;
                match common_psf_snr(fits, &inside, origin, cm.noise, field_fwhm, cm.whole) {
                    Ok((snr, _)) => snr,
                    Err(matched) => {
                        warn!(
                            plane = p,
                            common_stars = inside.len(),
                            paired_stars = matched,
                            reason = "under 20 paired",
                            "master psf snr over every star: too few anchor stars matched in the master"
                        );
                        cm.psf_snr
                    }
                }
            }
        };
        master_psf_snr.push(master_snr);

        let best_ch = &frames[best_idx].measurement.channels[p];
        best_sub_noise.push(best_ch.noise);
        best_sub_psf_snr.push(best_ch.psf_snr);
        debug!(
            plane = p,
            duration_ms = measured.wall_ms,
            "master plane measured"
        );
    }

    snr_gain.extend(paired_snr_gain(
        input,
        &frames[best_idx],
        &data,
        &measure_area,
        &master_measure,
        pool,
        cancel,
    )?);

    let rejected_fraction_per_frame: Vec<f64> = (0..included_count)
        .map(|k| {
            let s = per_frame_samples[k];
            if s == 0 {
                0.0
            } else {
                per_frame_rejected[k] as f64 / s as f64
            }
        })
        .collect();

    let total_exposure_s: f64 = included.iter().map(|&i| frames[i].exposure_s).sum();
    let weighted_exposure_s: f64 = included
        .iter()
        .map(|&i| frames[i].exposure_s * frames[i].weight.normalized_mean)
        .sum();

    let rejected_low_fraction = rejected_low_total as f64 / samples_total.max(1) as f64;
    let rejected_high_fraction = rejected_high_total as f64 / samples_total.max(1) as f64;

    info!(
        frames = included_count,
        planes = input.channels,
        rejected_fraction = rejected_low_fraction + rejected_high_fraction,
        duration_ms = group_start.elapsed().as_millis() as u64,
        "group integration finished"
    );

    // M2 Task 7: `input.ln` is `Some` only when `stacking::run` resolved
    // real per-frame grids for this group (see `GroupInput.ln`'s own doc) —
    // count how many of the INCLUDED frames (post min-weight drop) actually
    // carried one.
    let ln_frames = input
        .ln
        .map(|grids| {
            included
                .iter()
                .filter(|&&i| grids.get(i).is_some_and(|g| g.is_some()))
                .count()
        })
        .unwrap_or(0);

    Ok(GroupOutput {
        width: input.width,
        height: input.height,
        channels: input.channels,
        data,
        rejection_low,
        rejection_high,
        included,
        output_pairs,
        second_pass_rej_ok,
        // The count taken only for the statistics is never a coverage map.
        coverage: if input.coverage_map { coverage } else { None },
        measure_area: input.stats_on_covered.then_some(measure_area),
        stats: GroupStats {
            frames: frames.len(),
            included: included_count,
            dropped_below_min_weight,
            recipe: recipe.describe(),
            rejected_low_fraction,
            rejected_high_fraction,
            rejected_fraction_per_frame,
            master_noise,
            master_location,
            master_scale,
            best_sub_noise,
            master_psf_snr,
            best_sub_psf_snr,
            snr_gain,
            snr_gain_version: SNR_GAIN_VERSION,
            master_fwhm_px,
            master_eccentricity,
            weighted_exposure_s,
            total_exposure_s,
            read_ms: read_ms_total,
            combine_ms: combine_ms_total,
            bytes_read: bytes_read_total,
            ln_frames,
            large_scale_rejected_fraction,
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stacking::crop::CoveredArea;
    use crate::fits_writer::{write_fits_f32, Card, CardValue};
    use crate::geometry::{Linear, LinearKind};
    use crate::integration::storage_class::StorageClass;
    use crate::stacking::measure::{measure_frame, measure_planes_diagnosed, ChannelMeasurement};
    use crate::stacking::rej::RejBitmap;
    use crate::test_support::{add_noise, centroid, moffat_stars_field};

    fn pool() -> Arc<rayon::ThreadPool> {
        Arc::new(
            rayon::ThreadPoolBuilder::new()
                .num_threads(2)
                .build()
                .unwrap(),
        )
    }

    fn io(band_budget_bytes: usize) -> IoPolicy {
        IoPolicy {
            band_budget_bytes,
            read_concurrency: 2,
            storage: StorageClass::Local,
            prefetch_local: true,
        }
    }

    fn identity_map() -> PixelMap {
        PixelMap::linear(Linear::identity()).unwrap()
    }

    fn shift_map(dx: f64, dy: f64) -> PixelMap {
        let fwd = Linear {
            kind: LinearKind::Affine,
            m: [[1.0, 0.0, -dx], [0.0, 1.0, -dy], [0.0, 0.0, 1.0]],
        };
        PixelMap::linear(fwd).unwrap()
    }

    /// Spec 5.2: the best sub's tie-break reads the unrounded star count. Two frames of equal weight whose counts
    /// (100.2, 100.4) both show 100: the later one has more stars and wins; `best_by_weight` keeps the last of equals,
    /// so the frame with the lower count sits last in the second ordering and the answer must still be the 100.4 frame.
    #[test]
    fn the_best_sub_reads_the_unrounded_star_count() {
        fn frame(id: i64, stars: f64) -> StackFrame {
            let mut measurement = dummy_measurement(1);
            measurement.channels[0].stars_fitted = stars;
            StackFrame {
                path: PathBuf::from(format!("f{id}.fits")),
                map: identity_map(),
                measurement,
                weight: weight(1.0, 1),
                exposure_s: 60.0,
                date_obs: None,
                frame_id: id,
                registered_path: None,
            }
        }
        for (counts, expected) in [([100.4, 100.2, 50.0], 0), ([100.2, 100.4, 50.0], 1)] {
            let frames: Vec<StackFrame> = counts.iter().enumerate().map(|(i, &c)| frame(i as i64, c)).collect();
            assert_eq!(
                frames.iter().map(|f| f.measurement.min_stars()).collect::<Vec<_>>()[..2],
                [100, 100],
                "premise: both counts round to 100"
            );
            let w: Vec<FrameWeight> = frames.iter().map(|f| f.weight.clone()).collect();
            assert_eq!(best_sub_idx(&frames, &w, &[true, true, true], false), Some(expected), "counts {counts:?}");
        }
    }

    /// Athenaeum issue #38, Codex r1: under the PSF family a frame that did not measure is the best sub only when no
    /// included frame measured, even with more stars and the same weight; outside it every included frame is eligible.
    #[test]
    fn the_best_sub_is_never_a_not_measured_frame_beside_a_measured_one_under_the_psf_family() {
        let frame = |id: i64, measured: bool, stars: f64| {
            let mut measurement = dummy_measurement(1);
            measurement.channels[0].stars_fitted = stars;
            measurement.channels[0].fwhm_px = measured.then_some(3.0);
            StackFrame {
                path: PathBuf::from(format!("f{id}.fits")),
                map: identity_map(),
                measurement,
                weight: weight(1.0, 1),
                exposure_s: 60.0,
                date_obs: None,
                frame_id: id,
                registered_path: None,
            }
        };
        let frames = vec![frame(0, false, 500.0), frame(1, true, 100.0), frame(2, true, 90.0)];
        let w: Vec<FrameWeight> = frames.iter().map(|f| f.weight.clone()).collect();
        assert_eq!(best_sub_idx(&frames, &w, &[true; 3], true), Some(1));
        assert_eq!(best_sub_idx(&frames, &w, &[true; 3], false), Some(0), "outside the PSF family every frame is eligible");
        let sparse = vec![frame(0, false, 500.0), frame(1, false, 100.0)];
        let w: Vec<FrameWeight> = sparse.iter().map(|f| f.weight.clone()).collect();
        assert_eq!(best_sub_idx(&sparse, &w, &[true; 2], true), Some(0), "no measured frame: all are eligible");
    }

    fn weight(w: f64, channels: usize) -> FrameWeight {
        FrameWeight {
            channels: vec![w; channels],
            normalized: vec![w; channels],
            mean: w,
            normalized_mean: w,
            missing: None,
        }
    }

    fn dummy_measurement(channels: usize) -> FrameMeasurement {
        FrameMeasurement {
            width: 10,
            height: 10,
            channels: vec![ChannelMeasurement::default(); channels],
            duration_ms: 0,
            gain_e_per_unit: None,
        }
    }

    fn nop_plane() -> impl Fn(usize, usize) {
        |_, _| {}
    }
    fn nop_band() -> impl Fn(usize, usize, u64, u64) {
        |_, _, _, _| {}
    }

    #[test]
    fn auto_rule_follows_the_group_size() {
        assert_eq!(
            RejectionChoice::Auto.resolve(3),
            Rejection::ExpectedNoise {
                sigma_low: 4.0,
                sigma_high: 3.0
            }
        );
        assert_eq!(
            RejectionChoice::Auto.resolve(7),
            Rejection::ExpectedNoise {
                sigma_low: 4.0,
                sigma_high: 3.0
            }
        );
        assert_eq!(
            RejectionChoice::Auto.resolve(8),
            Rejection::WinsorizedSigma {
                sigma_low: 4.0,
                sigma_high: 3.0
            }
        );
        assert_eq!(
            RejectionChoice::Auto.resolve(19),
            Rejection::WinsorizedSigma {
                sigma_low: 4.0,
                sigma_high: 3.0
            }
        );
        let esd = Rejection::Esd {
            outliers_fraction: 0.3,
            alpha: 0.05,
            low_relaxation: 1.5,
        };
        for n in [20, 208] {
            assert_eq!(RejectionChoice::Auto.resolve(n), esd);
            assert_eq!(RejectionChoice::seeded("esd").unwrap().resolve(n), esd);
        }
        assert_eq!(
            RejectionChoice::SigmaClip {
                sigma_low: 2.0,
                sigma_high: 2.5
            }
            .resolve(500),
            Rejection::SigmaClip {
                sigma_low: 2.0,
                sigma_high: 2.5
            }
        );
    }

    /// Issue #155: four frames of a dim sky (20 e- over 3 e- of other noise) under Auto lose under 1 % of their samples,
    /// where the percentile clip takes a sixth of them or more; a frame with no measured noise leaves the group the
    /// percentile clip.
    #[test]
    fn auto_on_four_dim_frames_cuts_by_the_measured_noise() {
        const SIDE: usize = 128;
        let e_per_unit = 50_000.0f32;
        let dir = tempfile::tempdir().unwrap();
        let mut frames: Vec<StackFrame> = (0..4)
            .map(|i| {
                let mut d = vec![20.0 / e_per_unit; SIDE * SIDE];
                add_noise(&mut d, 29f32.sqrt() / e_per_unit, 15_500 + i);
                let path = dir.path().join(format!("dim{i}.fits"));
                write_fits_f32(&path, SIDE, SIDE, 1, &d, &[]).unwrap();
                let measurement = measure_frame(&path, &MeasureOptions::for_test(9_000), None, &AtomicBool::new(false)).unwrap();
                StackFrame {
                    path,
                    map: identity_map(),
                    measurement,
                    weight: weight(1.0, 1),
                    exposure_s: 60.0,
                    date_obs: None,
                    frame_id: i as i64,
                    registered_path: None,
                }
            })
            .collect();
        let normalization = NormalizationConfig::default();
        let pool = pool();
        let (on_plane, on_band) = (nop_plane(), nop_band());
        let progress = GroupProgress {
            on_plane: &on_plane,
            engine: EngineProgress { on_band: &on_band, on_combine: &on_band },
        };
        let stack = |frames: &[StackFrame], rejection: RejectionChoice| {
            let integration = IntegrationConfig { rejection, ..IntegrationConfig::default() };
            let input = GroupInput {
                psf_family: false,
                frames,
                reference: 0,
                width: SIDE,
                height: SIDE,
                channels: 1,
                interpolation: Interpolation::BicubicBSpline,
                clamping: 0.3,
                integration: &integration,
                normalization: &normalization,
                ln: None,
                rej: None,
                second_pass_bitmaps: false,
                coverage_map: false,
                stats_on_covered: false,
                common_stars: None,
            };
            let options = MeasureOptions::for_test(9_000);
            integrate_group(&input, &options, &pool, &AtomicBool::new(false), &progress, io(20_000_000)).unwrap().stats
        };
        let cut = |stats: &GroupStats| stats.rejected_low_fraction + stats.rejected_high_fraction;
        let auto = stack(&frames, RejectionChoice::Auto);
        assert_eq!(auto.recipe, "Average | Expected noise (4.0/3.0)");
        assert!(cut(&auto) < 0.01, "{}", cut(&auto));
        let percentile = stack(&frames, RejectionChoice::seeded("percentileClip").unwrap());
        assert!(cut(&percentile) > 0.15, "premise: {}", cut(&percentile));

        frames[2].measurement.channels[0].noise = 0.0;
        let without = stack(&frames, RejectionChoice::Auto);
        assert_eq!(without.recipe, "Average | Percentile clip (0.2/0.1)");
        assert_eq!(cut(&without), cut(&percentile));
    }

    /// The side of the drawn nebula frames, and the row a satellite is put on.
    const NEBULA_SIDE: usize = 128;
    const TRAIL_ROW: usize = 60;

    /// The measurement of a frame without stars, given a FWHM of 3 pixels.
    /// The master of [`FIELD`] px that a group of frames leaves, by the global normalization alone: no rejection, no range
    /// floor, no local grid.
    fn stack_globally(frames: &[StackFrame]) -> GroupOutput {
        let normalization = NormalizationConfig::default();
        let integration = IntegrationConfig { rejection: RejectionChoice::None, range_low: None, ..IntegrationConfig::default() };
        let input = GroupInput {
            psf_family: false,
            frames,
            reference: 0,
            width: FIELD.0,
            height: FIELD.1,
            channels: 1,
            interpolation: Interpolation::BicubicBSpline,
            clamping: 0.3,
            integration: &integration,
            normalization: &normalization,
            ln: None,
            rej: None,
            second_pass_bitmaps: false,
            coverage_map: false,
            stats_on_covered: true,
            common_stars: None,
        };
        let (on_plane, on_band) = (nop_plane(), nop_band());
        let engine = EngineProgress { on_band: &on_band, on_combine: &on_band };
        let progress = GroupProgress { on_plane: &on_plane, engine };
        integrate_group(&input, &MeasureOptions::for_test(9_000), &pool(), &AtomicBool::new(false), &progress, io(20_000_000)).unwrap()
    }

    const FIELD: (usize, usize) = (480, 360);
    /// The noise of a pixel of the scene below, and its level away from the nebula.
    const FIELD_NOISE: f32 = 0.002;
    const FIELD_SKY: f64 = 0.02;

    /// Frame `i` of a sky with a nebula in the middle of [`FIELD`], shot by a camera of `size` px whose pixels lie on the
    /// field by `map`, with `gain` times the light on a sky higher by `sky`; the noise is the light's. `edge` columns on the
    /// left are the empty border of an aligned light.
    fn nebula_shot(dir: &std::path::Path, i: usize, size: (usize, usize), map: PixelMap, (gain, sky): (f64, f64), edge: usize) -> StackFrame {
        let mut data = vec![0f32; size.0 * size.1];
        add_noise(&mut data, FIELD_NOISE, 17_500 + i as u64);
        for (k, v) in data.iter_mut().enumerate() {
            if k % size.0 < edge {
                *v = 0.0;
                continue;
            }
            let (x, y) = map.forward((k % size.0) as f64, (k / size.0) as f64);
            let r2 = (x - FIELD.0 as f64 / 2.0).powi(2) + (y - FIELD.1 as f64 / 2.0).powi(2);
            let light = FIELD_SKY + 0.02 * (-r2 / (2.0 * 60f64.powi(2))).exp() + f64::from(*v);
            *v = (gain * light + sky) as f32;
        }
        let path = dir.join(format!("shot{i}.fits"));
        write_fits_f32(&path, size.0, size.1, 1, &data, &[]).unwrap();
        let measurement = measured_with_fwhm(&path);
        StackFrame { path, map, measurement, weight: weight(1.0, 1), exposure_s: 60.0, date_obs: None, frame_id: i as i64, registered_path: None }
    }

    /// Athenaeum issue #175: a camera of a small field that the nebula fills. Over its whole field its sky is the nebula, so
    /// the pair made from the two whole fields took the nebula out of the frame and left a dark rectangle in the master.
    /// Over the area both cameras show, the pair is the frame's own light and sky, and the master has no step.
    #[test]
    fn a_frame_of_a_smaller_field_leaves_no_step_in_the_master() {
        let dir = tempfile::tempdir().unwrap();
        let mut frames: Vec<StackFrame> =
            (0..4).map(|i| nebula_shot(dir.path(), i, FIELD, shift_map(i as f64, -(i as f64)), (1.0, 0.0), 0)).collect();
        let without = stack_globally(&frames);
        // 320 x 300 px of half the size: 160 x 150 px of the field, round the nebula
        let half = Linear { kind: LinearKind::Similarity, m: [[0.5, 0.0, 160.0], [0.0, 0.5, 105.0], [0.0, 0.0, 1.0]] };
        let (gain, sky) = (1.6, 0.03);
        for i in 4..6 {
            frames.push(nebula_shot(dir.path(), i, (320, 300), PixelMap::linear(half).unwrap(), (gain, sky), 0));
        }
        let with = stack_globally(&frames);
        for (k, pair) in with.output_pairs[0].iter().enumerate() {
            let f = &frames[k];
            let whole = output_pair(
                frames[0].measurement.channels[0].location_scale(),
                f.measurement.channels[0].location_scale(),
                OutputNormalization::default(),
            );
            if k < 4 {
                assert_eq!(*pair, whole, "frame {k} shows the reference's field: the figures of its measurement, to the bit");
                continue;
            }
            // what the pair makes of a level of the scene
            let brought = |p: &NormalizationPair, level: f64| f64::from(p.scale) * (gain * level + sky) + f64::from(p.offset);
            for level in [FIELD_SKY + 0.005, FIELD_SKY + 0.02] {
                assert!((brought(pair, level) - level).abs() < 0.3 * f64::from(FIELD_NOISE), "frame {k}: {level} comes out at {}", brought(pair, level));
            }
            assert!((brought(&whole, FIELD_SKY + 0.02) - FIELD_SKY - 0.02).abs() > 2.0 * f64::from(FIELD_NOISE), "premise: the whole fields give another pair");
        }
        // along the outline: 10 x 10 px blocks inside the small field and beside it, the frames with it less those without
        let block = |x0: usize, y0: usize| {
            let d = |k: usize| f64::from(with.data[k] - without.data[k]);
            (0..100).map(|j| d((y0 + j / 10) * FIELD.0 + x0 + j % 10)).sum::<f64>() / 100.0
        };
        for t in (0..150).step_by(10) {
            for (x, y) in [(163, 105 + t.min(135)), (305, 105 + t.min(135)), (165 + t.min(140), 108), (165 + t.min(140), 241)] {
                assert!(block(x, y).abs() < 0.3 * f64::from(FIELD_NOISE), "a step of {:.2e} at ({x}, {y})", block(x, y));
            }
        }
    }

    /// Athenaeum issue #175: a light aligned by another program, with its empty border, no range floor set. The master has
    /// no dark line where the border ends, and the light is normalized over what it shows.
    #[test]
    fn an_empty_border_never_reaches_the_master() {
        let dir = tempfile::tempdir().unwrap();
        let mut frames: Vec<StackFrame> =
            (0..4).map(|i| nebula_shot(dir.path(), i, FIELD, identity_map(), (1.0, 0.0), 0)).collect();
        let without = stack_globally(&frames);
        for i in 4..7 {
            let edge = 90 + i;
            frames.push(nebula_shot(dir.path(), i, FIELD, shift_map(0.4, 0.3), (1.0, 0.01), edge));
        }
        let with = stack_globally(&frames);
        // the mean of each column round the border's end; one master holds the other's frames
        for x in 80..115 {
            let d: f64 = (4..FIELD.1 - 4).map(|y| f64::from(with.data[y * FIELD.0 + x] - without.data[y * FIELD.0 + x])).sum();
            let step = d / (FIELD.1 - 8) as f64;
            assert!(step.abs() < 0.3 * f64::from(FIELD_NOISE), "column {x}: {step:.2e}");
        }
    }

    fn measured_with_fwhm(path: &std::path::Path) -> FrameMeasurement {
        let mut m = measure_frame(path, &MeasureOptions::for_test(9_000), None, &AtomicBool::new(false)).unwrap();
        m.channels[0].fwhm_px = Some(3.0);
        m
    }

    /// `n` frames of a sky of `sky` e- whose left quarter holds a nebula of `light` e- on top, `offset` ADU left in the
    /// level, at 1 e- per ADU, measured from their files; `stated` puts the gain into their headers. They hold no star, so
    /// each is given the same FWHM.
    fn nebula_frames(dir: &std::path::Path, n: usize, (sky, light, offset): (f32, f32, f32), stated: bool) -> Vec<StackFrame> {
        let frame = |i: usize| {
            let mut unit = vec![0f32; NEBULA_SIDE * NEBULA_SIDE];
            add_noise(&mut unit, 1.0, 15_600 + i as u64);
            let level = |k: usize| sky + if k % NEBULA_SIDE < NEBULA_SIDE / 4 { light } else { 0.0 };
            let data: Vec<f32> = unit
                .iter()
                .enumerate()
                .map(|(k, u)| (level(k) + offset + u * (level(k) + 9.0).sqrt()) / 65_535.0)
                .collect();
            let path = dir.join(format!("nebula{i}-{sky}-{light}-{offset}-{stated}.fits"));
            let gain = [Card::new("SLM_GAIN", CardValue::Real(65_535.0)).unwrap()];
            write_fits_f32(&path, NEBULA_SIDE, NEBULA_SIDE, 1, &data, if stated { &gain } else { &[] }).unwrap();
            let measurement = measured_with_fwhm(&path);
            StackFrame {
                path,
                map: identity_map(),
                measurement,
                weight: weight(1.0, 1),
                exposure_s: 60.0,
                date_obs: None,
                frame_id: i as i64,
                registered_path: None,
            }
        };
        (0..n).map(frame).collect()
    }

    /// The stack of [`nebula_frames`] under `rejection`, with its rejection maps: every frame normalized by a local grid that
    /// changes nothing.
    fn stack_nebula(frames: &[StackFrame], rejection: RejectionChoice) -> GroupOutput {
        stack_nebula_by(frames, rejection, RejectionNormalization::Local, &vec![AS_IT_IS; frames.len()])
    }

    /// A local grid (scale, offset) that changes nothing.
    const AS_IT_IS: Option<(f32, f32)> = Some((1.0, 0.0));

    /// As [`stack_nebula`], the frames compared by `mode`; `grids` holds the scale and offset of each frame's local grid,
    /// `None` for a frame `normalize` refused.
    fn stack_nebula_by(
        frames: &[StackFrame],
        rejection: RejectionChoice,
        mode: RejectionNormalization,
        grids: &[Option<(f32, f32)>],
    ) -> GroupOutput {
        let normalization =
            NormalizationConfig { rejection: mode, output: OutputNormalization::None, ..NormalizationConfig::default() };
        let grid = |(a, b)| LnFrameGrids { channels: vec![LnGrid::constant(NEBULA_SIDE, NEBULA_SIDE, 128, a, b)] };
        let grids: Vec<Option<LnFrameGrids>> = grids.iter().map(|g| g.map(grid)).collect();
        let integration = IntegrationConfig { rejection, write_rejection_maps: true, ..IntegrationConfig::default() };
        let input = GroupInput {
            psf_family: false,
            frames,
            reference: 0,
            width: NEBULA_SIDE,
            height: NEBULA_SIDE,
            channels: 1,
            interpolation: Interpolation::BicubicBSpline,
            clamping: 0.3,
            integration: &integration,
            normalization: &normalization,
            ln: Some(&grids),
            rej: None,
            second_pass_bitmaps: false,
            coverage_map: false,
            stats_on_covered: false,
            common_stars: None,
        };
        let (on_plane, on_band) = (nop_plane(), nop_band());
        let progress = GroupProgress {
            on_plane: &on_plane,
            engine: EngineProgress { on_band: &on_band, on_combine: &on_band },
        };
        let options = MeasureOptions::for_test(9_000);
        integrate_group(&input, &options, &pool(), &AtomicBool::new(false), &progress, io(20_000_000)).unwrap()
    }

    /// The share of the samples cut in the nebula and in the sky, their common border left out.
    fn nebula_and_sky_cut(out: &GroupOutput, n: usize) -> (f32, f32) {
        let (low, high) = (out.rejection_low.as_ref().unwrap(), out.rejection_high.as_ref().unwrap());
        let cut = |columns: std::ops::Range<usize>| {
            let at: Vec<usize> = (0..low.len()).filter(|k| columns.contains(&(k % NEBULA_SIDE))).collect();
            at.iter().map(|&k| low[k] + high[k]).sum::<f32>() / (at.len() * n) as f32
        };
        (cut(0..NEBULA_SIDE / 4 - 4), cut(NEBULA_SIDE / 4 + 4..NEBULA_SIDE))
    }

    /// Issue #155, the last review: a nebula of 3 to 60 times the sky keeps its samples when no frame states its gain,
    /// whatever is wrong with the gain Measure read off the pixels: an offset left in the sky makes it too high, a
    /// subtracted sky leaves none. The sky keeps its own too, where the percentile clip takes a twentieth or more.
    #[test]
    fn auto_on_a_few_frames_without_a_gain_keeps_a_bright_nebula_and_a_dim_sky() {
        let dir = tempfile::tempdir().unwrap();
        for levels in [(50.0, 150.0, 0.0), (50.0, 3000.0, 0.0), (50.0, 3000.0, 500.0), (50.0, 3000.0, -50.0)] {
            for n in [3, 5, 7] {
                let frames = nebula_frames(dir.path(), n, levels, false);
                assert!(frames.iter().all(|f| f.measurement.gain_e_per_unit.is_none()), "premise: no frame states a gain");
                let (nebula, sky) = nebula_and_sky_cut(&stack_nebula(&frames, RejectionChoice::Auto), n);
                assert!(nebula < 0.005 && sky < 0.005, "{n} frames of {levels:?}: {nebula} of the nebula, {sky} of the sky cut");
                if levels.2 <= 0.0 {
                    let clip = RejectionChoice::seeded("percentileClip").unwrap();
                    let (_, sky) = nebula_and_sky_cut(&stack_nebula(&frames, clip), n);
                    assert!(sky > 0.05, "premise: the percentile clip cuts {sky} of the sky");
                }
            }
        }
    }

    /// `frames` once more, their values rounded to whole counts and `plant` sigma of the noise at the place added along
    /// [`TRAIL_ROW`] of the second: as unsigned 16-bit numbers (`BZERO` 32768), as 32-bit ones, or as floats from 0 to 1.
    fn in_numbers(dir: &std::path::Path, frames: &[StackFrame], bitpix: i32, stated: bool, plant: f32) -> Vec<StackFrame> {
        let rewrite = |(i, f): (usize, &StackFrame)| {
            let level = crate::integration::plane_reader::PlaneReader::open(&f.path).unwrap().read_plane(0).unwrap();
            let count = |(k, v): (usize, &f32)| {
                let e = v * 65_535.0;
                let hit = if i == 1 && k / NEBULA_SIDE == TRAIL_ROW { plant * (e.max(0.0) + 9.0).sqrt() } else { 0.0 };
                (e + hit).round().clamp(0.0, 65_535.0)
            };
            let counts: Vec<f32> = level.iter().enumerate().map(count).collect();
            let path = dir.join(format!("numbers{i}-{bitpix}-{stated}-{plant}.fits"));
            let gain = [Card::new("SLM_GAIN", CardValue::Real(65_535.0)).unwrap()];
            if bitpix == -32 {
                let unit: Vec<f32> = counts.iter().map(|v| v / 65_535.0).collect();
                write_fits_f32(&path, NEBULA_SIDE, NEBULA_SIDE, 1, &unit, if stated { &gain } else { &[] }).unwrap();
            } else {
                let zero = if bitpix == 16 { 32_768 } else { 0 };
                let mut cards: Vec<(&str, String)> = [("SIMPLE", "T".to_string()), ("BITPIX", bitpix.to_string()), ("NAXIS", "2".into())].to_vec();
                cards.extend(["NAXIS1", "NAXIS2"].map(|k| (k, NEBULA_SIDE.to_string())));
                cards.extend([("BZERO", zero.to_string()), ("BSCALE", "1".into())]);
                cards.extend(stated.then(|| ("EGAIN", "1.0".into())));
                let mut bytes: Vec<u8> = cards.iter().flat_map(|(k, v)| format!("{:<80}", format!("{k:<8}= {v:>20}")).into_bytes()).collect();
                bytes.extend(format!("{:<80}", "END").bytes());
                bytes.resize(bytes.len().next_multiple_of(2880), b' ');
                for &v in &counts {
                    match bitpix {
                        16 => bytes.extend(((v as i32 - zero) as i16).to_be_bytes()),
                        _ => bytes.extend((v as i32).to_be_bytes()),
                    }
                }
                bytes.resize(bytes.len().next_multiple_of(2880), 0);
                std::fs::write(&path, bytes).unwrap();
            }
            let measurement = measured_with_fwhm(&path);
            StackFrame { path, map: identity_map(), measurement, weight: weight(1.0, 1), exposure_s: 60.0, date_obs: None, frame_id: i as i64, registered_path: None }
        };
        frames.iter().enumerate().map(rewrite).collect()
    }

    /// Issue #155: lights of whole numbers are stacked in their counts. With a stated gain they keep the sky and the nebula
    /// and lose a satellite of 20 sigma, sample for sample as the same lights in floats from 0 to 1 do.
    #[test]
    fn auto_on_whole_numbers_with_a_gain_cuts_what_it_cuts_from_the_same_floats() {
        let dir = tempfile::tempdir().unwrap();
        let drawn = nebula_frames(dir.path(), 5, (50.0, 3000.0, 20.0), true);
        let stack = |bitpix: i32, plant: f32| {
            let frames = in_numbers(dir.path(), &drawn, bitpix, true, plant);
            assert!(frames.iter().all(|f| f.measurement.gain_e_per_unit == Some(65_535.0)), "premise: the same stated gain");
            stack_nebula(&frames, RejectionChoice::Auto)
        };
        let cut = |out: &GroupOutput| -> Vec<(f32, f32)> {
            out.rejection_low.as_ref().unwrap().iter().copied().zip(out.rejection_high.as_ref().unwrap().iter().copied()).collect()
        };
        for plant in [0.0, 20.0] {
            let floats = cut(&stack(-32, plant));
            for bitpix in [16, 32] {
                let out = stack(bitpix, plant);
                let other = cut(&out).iter().zip(&floats).filter(|(a, b)| a != b).count();
                assert!(other <= 5, "BITPIX {bitpix}, plant {plant}: {other} of {} pixels cut otherwise than as floats", floats.len());
                if plant == 0.0 {
                    let (nebula, sky) = nebula_and_sky_cut(&out, 5);
                    assert!(nebula < 0.005 && sky < 0.005, "BITPIX {bitpix}: {nebula} of the nebula, {sky} of the sky cut");
                } else {
                    // the nebula's own border is a step, and a step gives room
                    let clear = |x: &usize| x.abs_diff(NEBULA_SIDE / 4) > 4;
                    let high = out.rejection_high.as_ref().unwrap();
                    let left = (0..NEBULA_SIDE).filter(clear).filter(|x| high[TRAIL_ROW * NEBULA_SIDE + x] < 1.0).count();
                    assert_eq!(left, 0, "BITPIX {bitpix}: samples of the satellite left");
                }
            }
        }
    }

    /// Issue #155: without a stated gain they keep the nebula and the sky too, by the gain Measure read off them; it is kept
    /// in the stated one's unit.
    #[test]
    fn auto_on_whole_numbers_without_a_gain_keeps_the_nebula_and_the_sky() {
        let dir = tempfile::tempdir().unwrap();
        for levels in [(50.0, 150.0, 0.0), (50.0, 3000.0, 0.0), (50.0, 3000.0, 500.0)] {
            for n in [3, 5, 7] {
                let drawn = nebula_frames(dir.path(), n, levels, false);
                let read = |bitpix: i32| -> Vec<f64> {
                    let frames = in_numbers(dir.path(), &drawn, bitpix, false, 0.0);
                    assert!(frames.iter().all(|f| f.measurement.gain_e_per_unit.is_none()), "premise: no frame states a gain");
                    let (nebula, sky) = nebula_and_sky_cut(&stack_nebula(&frames, RejectionChoice::Auto), n);
                    assert!(nebula < 0.005 && sky < 0.005, "BITPIX {bitpix}, {n} frames of {levels:?}: {nebula} of the nebula, {sky} of the sky cut");
                    frames.iter().map(|f| f.measurement.channels[0].uncertain_gain_e_per_unit.expect("a gain read off it")).collect()
                };
                let (floats, counts, wide) = (read(-32), read(16), read(32));
                for (f, c) in floats.iter().zip(&counts).chain(floats.iter().zip(&wide)) {
                    assert!((c / f - 1.0).abs() < 0.02, "{n} frames of {levels:?}: {c} e- per unit from counts, {f} from floats");
                }
            }
        }
    }

    fn bits(out: &GroupOutput) -> Vec<u32> {
        [Some(&out.data), out.rejection_low.as_ref(), out.rejection_high.as_ref()]
            .into_iter()
            .flat_map(|plane| plane.unwrap().iter().map(|v| v.to_bits()))
            .collect()
    }

    /// Issue #155: a group whose frames state their gain is the stack it was, to the bit: that of a model with the sky, the
    /// noise and the stated gain and nothing else, whatever the pixels said of the gain.
    #[test]
    fn auto_with_stated_gains_is_the_clip_by_their_noise_to_the_bit() {
        let dir = tempfile::tempdir().unwrap();
        let mut frames = nebula_frames(dir.path(), 5, (50.0, 3000.0, 0.0), true);
        for f in &frames {
            assert_eq!(f.measurement.gain_e_per_unit, Some(65_535.0));
            assert_eq!(f.measurement.channels[0].uncertain_gain_e_per_unit, None, "a stated gain leaves no estimate");
        }
        let model = expected_noise(&frames, &[0, 1, 2, 3, 4], &[false; 5], true, 0);
        for (noise, f) in model.frames.iter().zip(&frames) {
            let c = &f.measurement.channels[0];
            let (sky, sigma, per_light) = (c.median as f32, c.noise as f32, (1.0f64 / 65_535.0) as f32);
            assert_eq!(*noise, FrameNoise { sky, noise: sigma, per_light, percentile: None, fwhm: Some(3.0) });
        }
        let out = stack_nebula(&frames, RejectionChoice::Auto);
        let (nebula, sky) = nebula_and_sky_cut(&out, 5);
        assert!(nebula < 0.005 && sky < 0.005 && nebula + sky > 0.0, "{nebula} {sky}");
        for f in &mut frames {
            f.measurement.channels[0].uncertain_gain_e_per_unit = Some(1.0);
        }
        assert_eq!(bits(&stack_nebula(&frames, RejectionChoice::Auto)), bits(&out));
    }

    /// Issue #155: a working folder measured before the gain was kept says nothing of it. Its frames are judged as frames
    /// without one, by the sky's noise alone and the percentile clip, and keep the nebula and the sky.
    #[test]
    fn auto_on_measurements_without_the_gains_field_keeps_the_nebula_and_the_sky() {
        let dir = tempfile::tempdir().unwrap();
        let mut frames = nebula_frames(dir.path(), 5, (50.0, 3000.0, 0.0), true);
        for f in &mut frames {
            let mut old = serde_json::to_value(&f.measurement).unwrap();
            assert!(old.as_object_mut().unwrap().remove("gainEPerUnit").is_some(), "premise: the field is written now");
            assert!(old["channels"][0].get("uncertainGainEPerUnit").is_none(), "{old}");
            f.measurement = serde_json::from_value(old).unwrap();
        }
        let model = expected_noise(&frames, &[0, 1, 2, 3, 4], &[false; 5], true, 0);
        assert!(model.frames.iter().all(|f| f.per_light == 0.0 && f.percentile == Some((0.2, 0.1))), "{model:?}");
        let out = stack_nebula(&frames, RejectionChoice::Auto);
        assert_eq!(out.stats.recipe, "Average | Expected noise (4.0/3.0)");
        let (nebula, sky) = nebula_and_sky_cut(&out, 5);
        assert!(nebula < 0.005 && sky < 0.005, "{nebula} of the nebula, {sky} of the sky cut");
    }

    /// Issue #155: every frame is judged by its own gain. One without a gain among four with one keeps its nebula,
    /// and gives the others no room: a hit of 8 % of the nebula, over the noise and under the percentile clip, goes from a
    /// frame with a gain and stays in the one without.
    #[test]
    fn auto_judges_each_frame_of_a_mixed_group_by_its_own_gain() {
        let dir = tempfile::tempdir().unwrap();
        let levels = (50.0, 3000.0, 0.0);
        let mut frames = nebula_frames(dir.path(), 5, levels, true);
        frames[2] = nebula_frames(dir.path(), 5, levels, false).swap_remove(2);
        let unstated = |f: &StackFrame| f.measurement.gain_e_per_unit.is_none();
        assert_eq!(frames.iter().map(unstated).collect::<Vec<_>>(), [false, false, true, false, false]);
        let (nebula, sky) = nebula_and_sky_cut(&stack_nebula(&frames, RejectionChoice::Auto), 5);
        assert!(nebula < 0.005 && sky < 0.005, "{nebula} of the nebula, {sky} of the sky cut");

        let mut hit_row = |i: usize| {
            let mut data = crate::integration::plane_reader::PlaneReader::open(&frames[i].path).unwrap().read_plane(0).unwrap();
            data[60 * NEBULA_SIDE..60 * NEBULA_SIDE + NEBULA_SIDE / 4].iter_mut().for_each(|v| *v += 0.08 * 3050.0 / 65_535.0);
            let hit = dir.path().join(format!("hit{i}.fits"));
            write_fits_f32(&hit, NEBULA_SIDE, NEBULA_SIDE, 1, &data, &[]).unwrap();
            let sound = std::mem::replace(&mut frames[i].path, hit);
            let out = stack_nebula(&frames, RejectionChoice::Auto);
            frames[i].path = sound;
            out.rejection_high.unwrap()[60 * NEBULA_SIDE..60 * NEBULA_SIDE + NEBULA_SIDE / 4 - 4].iter().sum::<f32>()
        };
        let (stated, without) = (hit_row(1), hit_row(2));
        assert!(stated >= 20.0, "{stated} of 28 hits cut from a frame with a gain");
        assert!(without <= 4.0, "{without} of 28 cut from the frame without");
    }

    /// Five frames with a stated gain of a nebula 30 times the sky, whose light `spread` at most is lost on the way, and the
    /// local grid (scale, offset) that brings each frame's light back onto the first's with the sky kept.
    fn dimmed_frames(dir: &std::path::Path, spread: f32) -> (Vec<StackFrame>, Vec<Option<(f32, f32)>>) {
        const SKY: f32 = 100.0;
        let through = [0.25, 1.0, 0.0, 0.5, 0.75].map(|share: f32| 1.0 - spread * share);
        let frame = |(i, t): (usize, &f32)| nebula_frames(dir, 5, (SKY, 3000.0 * t, 0.0), true).swap_remove(i);
        let grid = |t: &f32| {
            let scale = through[0] / t;
            Some((scale, SKY * (1.0 - scale) / 65_535.0))
        };
        (through.iter().enumerate().map(frame).collect(), through.iter().map(grid).collect())
    }

    /// Issue #155: the expected noise decides alone only for frames compared by the stars' light. On pairs taken from the
    /// sky, on none, and in a group of which `normalize` refused a frame or more, a nebula seen through a sky of changing
    /// transparency loses no more than the percentile clip takes, or 0.5 %; the sky keeps its samples.
    #[test]
    fn auto_keeps_a_nebula_of_changing_transparency_whatever_the_frames_are_compared_by() {
        use RejectionNormalization::{EqualizeFluxes, Local, None as Unscaled, ScaleZeroOffset};
        let dir = tempfile::tempdir().unwrap();
        for spread in [0.0, 0.05, 0.12] {
            let (frames, whole) = dimmed_frames(dir.path(), spread);
            let refused = |lost: &[usize]| -> Vec<Option<(f32, f32)>> {
                whole.iter().enumerate().map(|(i, g)| g.filter(|_| !lost.contains(&i))).collect()
            };
            let cases = [
                (ScaleZeroOffset, whole.clone()),
                (EqualizeFluxes, whole.clone()),
                (Unscaled, whole.clone()),
                (Local, refused(&[])),
                (Local, refused(&[1])),
                (Local, refused(&[1, 4])),
                (Local, refused(&[1, 3, 4])),
                (Local, refused(&[0, 1, 2, 3, 4])),
            ];
            for (mode, grids) in cases {
                let cut = |rejection| nebula_and_sky_cut(&stack_nebula_by(&frames, rejection, mode, &grids), 5);
                let ((nebula, sky), (percentile, _)) = (cut(RejectionChoice::Auto), cut(RejectionChoice::seeded("percentileClip").unwrap()));
                assert!(
                    nebula <= percentile.max(0.005) && sky < 0.005,
                    "{spread} under {mode:?}, grids {grids:?}: {nebula} of the nebula cut, {percentile} by the percentile clip; {sky} of the sky"
                );
            }
        }
    }

    /// Issue #155: what each fact is worth, on frames alike. With all of them known a hit of 8 % of the nebula, over the noise
    /// and under the percentile clip, goes; with one fact missing it stays: from every frame when a frame has no local
    /// normalization (the median is made of them all), from its own frame alone when that one has no gain or no FWHM.
    #[test]
    fn a_missing_fact_gives_the_percentile_clips_room() {
        let dir = tempfile::tempdir().unwrap();
        let mut frames = nebula_frames(dir.path(), 5, (50.0, 3000.0, 0.0), true);
        let mut data = crate::integration::plane_reader::PlaneReader::open(&frames[1].path).unwrap().read_plane(0).unwrap();
        let hits = TRAIL_ROW * NEBULA_SIDE..TRAIL_ROW * NEBULA_SIDE + NEBULA_SIDE / 4 - 4;
        data[hits.clone()].iter_mut().for_each(|v| *v += 0.08 * 3050.0 / 65_535.0);
        frames[1].path = dir.path().join("hit.fits");
        write_fits_f32(&frames[1].path, NEBULA_SIDE, NEBULA_SIDE, 1, &data, &[]).unwrap();
        let cut = |frames: &[StackFrame], mode, grids: &[Option<(f32, f32)>]| {
            stack_nebula_by(frames, RejectionChoice::Auto, mode, grids).rejection_high.unwrap()[hits.clone()].iter().sum::<f32>()
        };
        let (all, local) = ([AS_IT_IS; 5], RejectionNormalization::Local);
        let mut one_refused = all;
        one_refused[3] = None;
        let known = cut(&frames, local, &all);
        assert!(known >= 20.0, "{known} of 28 cut with every fact known");
        for (mode, grids) in [(local, &one_refused), (RejectionNormalization::ScaleZeroOffset, &all), (RejectionNormalization::None, &all)] {
            let left = cut(&frames, mode, grids);
            assert!(left <= 4.0, "{left} of 28 cut under {mode:?} with {grids:?}");
        }
        for (i, stays) in [(1, true), (2, false)] {
            let fwhm = frames[i].measurement.channels[0].fwhm_px.take();
            let without_fwhm = cut(&frames, local, &all);
            frames[i].measurement.channels[0].fwhm_px = fwhm;
            let gain = frames[i].measurement.gain_e_per_unit.take();
            let without_gain = cut(&frames, local, &all);
            frames[i].measurement.gain_e_per_unit = gain;
            for (fact, n) in [("FWHM", without_fwhm), ("gain", without_gain)] {
                assert!(if stays { n <= 4.0 } else { n >= 20.0 }, "{n} of 28 cut, frame {i} without a {fact}");
            }
        }
    }

    /// Issue #155: a float light that another program calibrated keeps the camera's `EGAIN` and has lost the shift the raw
    /// values were stored with, so the figure is up to 16 times too high. It is no gain in the file's own unit: with every
    /// frame normalized and measured the nebula and the sky keep their samples, and the log counts the frames.
    #[test]
    fn a_bare_egain_on_a_float_light_is_no_known_gain() {
        let dir = tempfile::tempdir().unwrap();
        for levels in [(100.0, 300.0, 0.0), (100.0, 3000.0, 0.0)] {
            let mut frames = nebula_frames(dir.path(), 5, levels, false);
            for (i, f) in frames.iter_mut().enumerate() {
                let data = crate::integration::plane_reader::PlaneReader::open(&f.path).unwrap().read_plane(0).unwrap();
                f.path = dir.path().join(format!("bare{i}-{}.fits", levels.1));
                let card = [Card::new("EGAIN", CardValue::Real(16.0)).unwrap()];
                write_fits_f32(&f.path, NEBULA_SIDE, NEBULA_SIDE, 1, &data, &card).unwrap();
                f.measurement = measured_with_fwhm(&f.path);
            }
            let (out, log) = crate::test_support::capture_logs(|| stack_nebula(&frames, RejectionChoice::Auto));
            let (nebula, sky) = nebula_and_sky_cut(&out, 5);
            assert!(nebula < 0.005 && sky < 0.005, "{levels:?}: {nebula} of the nebula, {sky} of the sky cut");
            assert!(log.contains("no_stated_gain=5 no_local_normalization=0 no_fwhm=0"), "{log}");
        }
    }

    /// Issue #155: the log says how many frames the noise does not judge alone, and for how many each fact is missing;
    /// nothing when none is.
    #[test]
    fn the_log_names_the_missing_facts_and_their_frames() {
        let dir = tempfile::tempdir().unwrap();
        let mut frames = nebula_frames(dir.path(), 5, (50.0, 150.0, 0.0), true);
        let logged = |frames: &[StackFrame], grids: &[Option<(f32, f32)>]| {
            let run = || stack_nebula_by(frames, RejectionChoice::Auto, RejectionNormalization::Local, grids);
            crate::test_support::capture_logs(run).1.lines().filter(|l| l.contains("percentile clip's room")).map(str::to_string).collect::<Vec<_>>()
        };
        assert_eq!(logged(&frames, &[AS_IT_IS; 5]), Vec::<String>::new());
        frames[0].measurement.gain_e_per_unit = None;
        frames[2].measurement.gain_e_per_unit = None;
        frames[2].measurement.channels[0].fwhm_px = None;
        for (grids, with_room, no_grid) in [([AS_IT_IS; 5], 2, 0), ([AS_IT_IS, None, AS_IT_IS, AS_IT_IS, AS_IT_IS], 5, 1)] {
            let lines = logged(&frames, &grids);
            assert_eq!(lines.len(), 1, "{lines:?}");
            for field in [
                format!("frames={with_room} "),
                "of=5 ".to_string(),
                "no_stated_gain=2 ".to_string(),
                format!("no_local_normalization={no_grid} "),
                "no_fwhm=1".to_string(),
            ] {
                assert!(lines[0].contains(&field), "{field}: {}", lines[0]);
            }
        }
    }

    /// Min/max, ESD and RCR pass their own parameters straight through. Auto
    /// never resolves to min/max or RCR, and to ESD only from 20 frames.
    #[test]
    fn the_chosen_rejections_pass_through_and_auto_selects_only_esd_of_them() {
        assert_eq!(
            RejectionChoice::MinMax { low: 1, high: 1 }.resolve(200),
            Rejection::MinMax { low: 1, high: 1 }
        );
        assert_eq!(
            RejectionChoice::Esd {
                outliers_fraction: 0.3,
                alpha: 0.05,
                low_relaxation: 1.5
            }
            .resolve(64),
            Rejection::Esd {
                outliers_fraction: 0.3,
                alpha: 0.05,
                low_relaxation: 1.5
            }
        );
        assert_eq!(
            RejectionChoice::Rcr { limit: 0.5 }.resolve(9),
            Rejection::Rcr { limit: 0.5 }
        );
        for n in [1usize, 2, 3, 7, 8, 19, 20, 64, 208, 1000] {
            let auto = RejectionChoice::Auto.resolve(n);
            assert!(
                matches!(
                    auto,
                    Rejection::ExpectedNoise { .. } | Rejection::WinsorizedSigma { .. } | Rejection::Esd { .. }
                ),
                "Auto must not select min/max, RCR or the linear fit (n = {n})"
            );
            assert_eq!(matches!(auto, Rejection::Esd { .. }), n >= 20, "n = {n}");
        }
    }

    /// camelCase on the wire with the R-M4c-1 defaults, and a round trip
    /// through `serde_json` for each new arm.
    #[test]
    fn the_new_rejection_choices_use_the_spec_wire_names() {
        let c: RejectionChoice =
            serde_json::from_str(r#"{"method":"minMax","low":1,"high":1}"#).unwrap();
        assert_eq!(c, RejectionChoice::MinMax { low: 1, high: 1 });
        let c: RejectionChoice = serde_json::from_str(
            r#"{"method":"esd","outliersFraction":0.3,"alpha":0.05,"lowRelaxation":1.5}"#,
        )
        .unwrap();
        assert_eq!(
            c,
            RejectionChoice::Esd {
                outliers_fraction: 0.3,
                alpha: 0.05,
                low_relaxation: 1.5
            }
        );
        let c: RejectionChoice = serde_json::from_str(r#"{"method":"rcr","limit":0.5}"#).unwrap();
        assert_eq!(c, RejectionChoice::Rcr { limit: 0.5 });
        for choice in [
            RejectionChoice::MinMax { low: 1, high: 1 },
            RejectionChoice::Esd {
                outliers_fraction: 0.3,
                alpha: 0.05,
                low_relaxation: 1.5,
            },
            RejectionChoice::Rcr { limit: 0.5 },
        ] {
            let v = serde_json::to_value(choice).unwrap();
            assert_eq!(
                serde_json::from_value::<RejectionChoice>(v.clone()).unwrap(),
                choice,
                "{v}"
            );
        }
    }

    #[test]
    fn config_serde_names_match_the_spec() {
        let d: IntegrationConfig = serde_json::from_str("{}").unwrap();
        assert_eq!(d.combination, Combination::Average);
        assert_eq!(d.rejection, RejectionChoice::Auto);
        assert_eq!(d.min_weight, 0.005);
        assert_eq!(d.range_low, None);
        assert_eq!(d.range_high, None);
        assert!(!d.write_rejection_maps);
        assert_eq!(d.large_scale, LargeScaleRejection::default());
        let j = serde_json::to_value(&d).unwrap();
        assert_eq!(j["rejection"]["method"], "auto");
        assert_eq!(j["minWeight"], 0.005);
        assert_eq!(j["writeRejectionMaps"], false);
        // M4c Task 3 (spec §9.2, ruling R-M4c-4): one `enabled`, not the
        // spec's original `low`/`high` pair — the bitmap is one bit per
        // pixel and cannot carry the side (see `LargeScaleRejection`).
        assert_eq!(j["largeScale"]["enabled"], false);
        assert_eq!(j["largeScale"]["protectedLayers"], 2);
        assert_eq!(j["largeScale"]["growth"], 2);
        let with_large: IntegrationConfig = serde_json::from_str(
            r#"{"largeScale":{"enabled":true,"protectedLayers":3,"growth":1}}"#,
        )
        .unwrap();
        assert_eq!(
            with_large.large_scale,
            LargeScaleRejection {
                enabled: true,
                protected_layers: 3,
                growth: 1
            }
        );
        let explicit: IntegrationConfig = serde_json::from_str(
            r#"{"rejection":{"method":"linearFitClip","sigmaLow":5.0,"sigmaHigh":3.5},"rangeHigh":0.98}"#,
        )
        .unwrap();
        assert_eq!(
            explicit.rejection,
            RejectionChoice::LinearFitClip {
                sigma_low: 5.0,
                sigma_high: 3.5
            }
        );
        assert_eq!(explicit.range_high, Some(0.98));
        let n: NormalizationConfig = serde_json::from_str("{}").unwrap();
        assert_eq!(
            serde_json::to_value(&n).unwrap()["output"],
            "additiveWithScaling"
        );
        // Local by default since 2026-11-01 (the star-core ruling, OD-1a).
        assert_eq!(serde_json::to_value(&n).unwrap()["rejection"], "local");
        assert_eq!(serde_json::to_value(&n).unwrap()["scaleEstimator"], "bwmv");
        assert_eq!(n.local, LocalNormalizationConfig::default());
        let nv = serde_json::to_value(&n).unwrap();
        assert_eq!(nv["local"]["enabled"], false);
        assert_eq!(nv["local"]["scale"], 1024);
        assert_eq!(nv["local"]["scaleMode"], "auto");
        assert_eq!(nv["local"]["gridSize"], 4);
        assert_eq!(nv["local"]["referenceFrames"], 20);
        assert_eq!(nv["local"]["localScale"], false);
        let with_local: NormalizationConfig = serde_json::from_str(
            r#"{"local":{"enabled":true,"scale":512,"referenceFrames":8,"psfModel":"moffat4","localScale":true}}"#,
        )
        .unwrap();
        assert_eq!(
            with_local.local,
            LocalNormalizationConfig {
                enabled: true,
                scale: 512,
                // A document stored without `scaleMode` decodes to `None`
                // here; `resolve_config` fills it (L-9).
                scale_mode: None,
                grid_size: 4,
                reference_frames: 8,
                local_scale: true,
                star_selection: LnStarSelection::default(),
                // 2026-10-06: F1 growth curve is the default (L-24).
                flux_estimator: LnFluxEstimator::CommonAperture,
                aperture: LnAperture::GrowthCurve,
            }
        );
    }

    /// 2026-10-06 (L-24): a stored `normalization.local` with neither
    /// `fluxEstimator` nor `aperture` resolves to F1 at the growth curve; a
    /// document that names `psfSignal` keeps it.
    #[test]
    fn a_stored_local_document_without_an_estimator_decodes_to_f1_growth_curve() {
        let bare: NormalizationConfig =
            serde_json::from_str(r#"{"local":{"enabled":true,"scale":512}}"#).unwrap();
        assert_eq!(bare.local.flux_estimator, LnFluxEstimator::CommonAperture);
        assert_eq!(bare.local.aperture, LnAperture::GrowthCurve);
        let psf: NormalizationConfig = serde_json::from_str(
            r#"{"local":{"enabled":true,"fluxEstimator":"psfSignal"}}"#,
        )
        .unwrap();
        assert_eq!(psf.local.flux_estimator, LnFluxEstimator::PsfSignal);
    }

    /// M2 fix round 1, item 1(b): `integrate_group` no longer refuses
    /// `normalization.rejection == Local` — the M1 guard predates the real
    /// `GroupInput.ln` conduit (M2 Task 7) and `integrate_planes` already
    /// derives `local_for_rejection` from `rejection_mode` and validates
    /// every grid's shape up front, so there is nothing left for this
    /// function to refuse. A real 4-frame group, every frame carrying a
    /// (trivial, identity `A=1`/`B=0`) grid, integrates cleanly with
    /// `Local` rejection normalization selected, and `GroupStats.ln_frames`
    /// counts every included frame.
    #[test]
    fn a_local_rejection_group_integrates() {
        const W: usize = 96;
        const H: usize = 64;
        let dir = tempfile::tempdir().unwrap();
        let paths: Vec<_> = (0..4)
            .map(|i| {
                let mut d = vec![0.1f32; W * H];
                add_noise(&mut d, 0.003, 950 + i as u64);
                let p = dir.path().join(format!("f{i}.fits"));
                write_fits_f32(&p, W, H, 1, &d, &[]).unwrap();
                p
            })
            .collect();
        let measurements: Vec<_> = paths
            .iter()
            .map(|p| {
                measure_frame(p, &MeasureOptions::for_test(9_000), None, &AtomicBool::new(false)).unwrap()
            })
            .collect();
        let frames: Vec<StackFrame> = paths
            .iter()
            .cloned()
            .zip(measurements)
            .map(|(path, measurement)| StackFrame {
                path,
                map: identity_map(),
                measurement,
                weight: weight(1.0, 1),
                exposure_s: 60.0,
                date_obs: None,
                frame_id: 900002,
                registered_path: None,
            })
            .collect();

        let integration = IntegrationConfig::default();
        let normalization = NormalizationConfig {
            rejection: RejectionNormalization::Local,
            ..NormalizationConfig::default()
        };
        // A grid per frame, every channel identity (`A = 1`, `B = 0`) — this
        // test is about the M1 refusal being gone, not about LN's own
        // numerical behaviour (Task 6's engine tests already cover that).
        let grids: Vec<Option<LnFrameGrids>> = (0..frames.len())
            .map(|_| {
                Some(LnFrameGrids {
                    channels: vec![LnGrid::constant(W, H, 128, 1.0, 0.0)],
                })
            })
            .collect();
        let input = GroupInput {
            psf_family: false,
            frames: &frames,
            reference: 0,
            width: W,
            height: H,
            channels: 1,
            interpolation: Interpolation::Bilinear,
            clamping: 0.3,
            integration: &integration,
            normalization: &normalization,
            ln: Some(&grids),
            rej: None,
            second_pass_bitmaps: false,
            coverage_map: false,
            stats_on_covered: false,
            common_stars: None,
        };
        let pool = pool();
        let on_plane = nop_plane();
        let on_band = nop_band();
        let progress = GroupProgress {
            on_plane: &on_plane,
            engine: EngineProgress {
                on_band: &on_band,
                on_combine: &on_band,
            },
        };
        let out = integrate_group(
            &input,
            &MeasureOptions::for_test(9_000),
            &pool,
            &AtomicBool::new(false),
            &progress,
            io(20_000_000),
        )
        .unwrap();
        assert_eq!(out.stats.included, 4, "{:?}", out.stats);
        assert_eq!(
            out.stats.ln_frames, out.stats.included,
            "every included frame carried a grid: {:?}",
            out.stats
        );
    }

    /// Fix round 1, item 4: an LN grid whose `ref_width`/`ref_height` don't
    /// match the group's declared geometry must be refused up front — before
    /// `RegisteredSource::open` or any rayon worker ever reads it —
    /// `LnGrid::evaluate_row_into` only `assert!`s the mismatch, which would
    /// otherwise panic inside a worker thread the first time this frame's
    /// row got evaluated. Calls `integrate_planes` directly (no file I/O:
    /// the validation runs before any path is opened).
    #[test]
    fn a_mismatched_ln_grid_geometry_is_refused_before_any_worker_runs() {
        let frames = vec![
            StackFrame {
                path: PathBuf::from("a.fits"),
                map: identity_map(),
                measurement: dummy_measurement(1),
                weight: weight(1.0, 1),
                exposure_s: 60.0,
                date_obs: None,
                frame_id: 900003,
                registered_path: None,
            },
            StackFrame {
                path: PathBuf::from("b.fits"),
                map: identity_map(),
                measurement: dummy_measurement(1),
                weight: weight(1.0, 1),
                exposure_s: 60.0,
                date_obs: None,
                frame_id: 900004,
                registered_path: None,
            },
        ];
        let integration = IntegrationConfig::default();
        let normalization = NormalizationConfig::default();
        let input = GroupInput {
            psf_family: false,
            frames: &frames,
            reference: 0,
            width: 20,
            height: 20,
            channels: 1,
            interpolation: Interpolation::Bilinear,
            clamping: 0.3,
            integration: &integration,
            normalization: &normalization,
            ln: None,
            rej: None,
            second_pass_bitmaps: false,
            coverage_map: false,
            stats_on_covered: false,
            common_stars: None,
        };
        // Frame 1's grid is built for a 10x10 reference geometry — the
        // group above declares 20x20.
        let bad_grid = LnGrid::constant(10, 10, 128, 1.0, 0.0);
        let grids: Vec<Option<LnFrameGrids>> = vec![
            None,
            Some(LnFrameGrids {
                channels: vec![bad_grid],
            }),
        ];
        let pool = pool();
        let on_plane = nop_plane();
        let on_band = nop_band();
        let progress = GroupProgress {
            on_plane: &on_plane,
            engine: EngineProgress {
                on_band: &on_band,
                on_combine: &on_band,
            },
        };
        let result = integrate_planes(
            &input,
            &[0, 1],
            &[vec![1.0], vec![1.0]],
            OutputNormalization::default(),
            RejectionNormalization::default(),
            false,
            Some(&grids),
            None,
            None,
            &Vec::new(),
            IntegrationRecipe::average(Rejection::None),
            false,
            CoverageOptions::default(),
            &pool,
            &AtomicBool::new(false),
            &progress,
            io(1_000_000),
        );
        match result {
            Err(IntegrationError::BadInput(msg)) => {
                assert!(msg.contains("10x10"), "{msg}");
                // A5: `msg.contains('1')` was vacuous — "10x10" itself
                // contains '1'. Assert the frame index text precisely
                // instead ("frame 1 (" — `format!("frame {i} (…")`).
                assert!(
                    msg.contains("frame 1 ("),
                    "error should name frame 1 specifically: {msg}"
                );
            }
            Err(other) => panic!("expected BadInput, got {other:?}"),
            Ok(_) => panic!("expected the mismatched grid to be refused"),
        }
    }

    #[test]
    fn frames_below_min_weight_are_dropped_and_fewer_than_three_is_refused() {
        // 96x64: small enough to measure fast, large enough that the
        // background-mesh model (128px cell) degrades gracefully rather
        // than erroring — this test only cares about the min-weight gate,
        // not registration or normalization accuracy, so a flat noisy field
        // (no stars) is enough.
        const W: usize = 96;
        const H: usize = 64;
        let dir = tempfile::tempdir().unwrap();
        let paths: Vec<_> = (0..4)
            .map(|i| {
                let mut d = vec![0.1f32; W * H];
                add_noise(&mut d, 0.003, 900 + i as u64);
                let p = dir.path().join(format!("f{i}.fits"));
                write_fits_f32(&p, W, H, 1, &d, &[]).unwrap();
                p
            })
            .collect();
        let measurements: Vec<_> = paths
            .iter()
            .map(|p| {
                measure_frame(p, &MeasureOptions::for_test(9_000), None, &AtomicBool::new(false)).unwrap()
            })
            .collect();

        let build = |norm_weights: [f64; 4]| -> Vec<StackFrame> {
            paths
                .iter()
                .cloned()
                .zip(measurements.iter().cloned())
                .zip(norm_weights)
                .map(|((path, measurement), w)| StackFrame {
                    path,
                    map: identity_map(),
                    measurement,
                    weight: weight(w, 1),
                    exposure_s: 60.0,
                    date_obs: None,
                    frame_id: 900005,
                    registered_path: None,
                })
                .collect()
        };

        let integration = IntegrationConfig::default(); // min_weight = 0.005
        let normalization = NormalizationConfig::default();
        let pool = pool();
        let on_plane = nop_plane();
        let on_band = nop_band();
        let progress = GroupProgress {
            on_plane: &on_plane,
            engine: EngineProgress {
                on_band: &on_band,
                on_combine: &on_band,
            },
        };

        // 1.0 / 0.8 / 0.5 / 0.001 — the last drops, three remain.
        let frames = build([1.0, 0.8, 0.5, 0.001]);
        let input = GroupInput {
            psf_family: false,
            frames: &frames,
            reference: 0,
            width: W,
            height: H,
            channels: 1,
            interpolation: Interpolation::Bilinear,
            clamping: 0.3,
            integration: &integration,
            normalization: &normalization,
            ln: None,
            rej: None,
            second_pass_bitmaps: false,
            coverage_map: false,
            stats_on_covered: false,
            common_stars: None,
        };
        let out = integrate_group(
            &input,
            &MeasureOptions::for_test(9_000),
            &pool,
            &AtomicBool::new(false),
            &progress,
            io(20_000_000),
        )
        .unwrap();
        assert_eq!(out.included, vec![0, 1, 2]);
        assert_eq!(out.stats.included, 3);
        assert_eq!(out.stats.dropped_below_min_weight, 1);

        // 1.0 / 0.001 / 0.001 / 0.001 — only the reference clears the floor.
        let frames = build([1.0, 0.001, 0.001, 0.001]);
        let input = GroupInput {
            psf_family: false,
            frames: &frames,
            ..input
        };
        let err = integrate_group(
            &input,
            &MeasureOptions::for_test(9_000),
            &pool,
            &AtomicBool::new(false),
            &progress,
            io(20_000_000),
        )
        .unwrap_err();
        match err {
            IntegrationError::BadInput(msg) => assert!(msg.contains("fewer than 3"), "{msg}"),
            other => panic!("expected BadInput, got {other:?}"),
        }
    }

    /// A stats document stored before v0.7.0 has no `snrGainVersion` key: it
    /// reads `0`, so its old power-ratio `snrGain` is told apart from a gain
    /// measured now (the Results panel shows "—" for it). A current document
    /// round-trips its version.
    #[test]
    fn a_pre_v070_stats_document_reads_snr_gain_version_0() {
        let legacy = r#"{"frames":208,"included":208,"droppedBelowMinWeight":0,"recipe":"r",
            "rejectedLowFraction":0.0,"rejectedHighFraction":0.0,"rejectedFractionPerFrame":[],
            "masterNoise":[0.001],"masterLocation":[0.1],"masterScale":[0.01],"bestSubNoise":[0.01],
            "masterPsfSnr":[5305.74],"bestSubPsfSnr":[7.0557],"snrGain":[751.98],
            "masterFwhmPx":[2.5],"masterEccentricity":[0.4],"weightedExposureS":1.0,
            "totalExposureS":1.0,"readMs":0,"combineMs":0,"bytesRead":0,"lnFrames":0}"#;
        let old: GroupStats = serde_json::from_str(legacy).unwrap();
        assert_eq!(old.snr_gain_version, 0);
        assert_eq!(old.snr_gain, vec![751.98]);
        // A document stored with numbers still reads: the master's figures are `Some`.
        assert_eq!((old.master_fwhm_px.clone(), old.master_eccentricity.clone()), (vec![Some(2.5)], vec![Some(0.4)]));

        let mut now = old;
        now.snr_gain_version = SNR_GAIN_VERSION;
        let json = serde_json::to_string(&now).unwrap();
        // A gain measured now is version 5 (4 = on a rectangle, 3 and 2 = other positions, 1 = over every star).
        assert!(json.contains(r#""snrGainVersion":5"#), "{json}");
        let back: GroupStats = serde_json::from_str(&json).unwrap();
        assert_eq!(back.snr_gain_version, SNR_GAIN_VERSION);
    }

    /// The SNR gain is an SNR factor, measured like for like (2026-10-25:
    /// set 109 read 751.98× for 208 frames). Eight equal frames — same
    /// noise, same weight, sub-pixel dithers — integrated through the
    /// smoothing cubic B-spline the registration defaults to: averaging N
    /// equal frames raises the SNR by √N, and the gain must land there. The
    /// old figure (a PSF SNR ratio, i.e. a power ratio, of the warped
    /// master over the raw best sub) is far past even N here.
    #[test]
    fn snr_gain_of_n_equal_frames_is_about_root_n() {
        const FW: usize = 400;
        const FH: usize = 300;
        const BG: f32 = 0.08;
        const NOISE: f32 = 0.01;
        // 30 stars (the 12 of the pre-D1b fixture are under `SNR_GAIN_MIN_STARS`), all of them the anchor star set.
        let set = vec![Some(gain_set())];
        let stars: Vec<(f64, f64, f64)> = gain_set().iter().map(|&(x, y)| (x, y, 0.25)).collect();
        let shifts: [(f64, f64); 8] = [
            (0.0, 0.0),
            (0.5, 0.5),
            (1.3, -0.7),
            (-2.25, 1.6),
            (0.8, 2.4),
            (-1.1, -1.9),
            (2.7, 0.35),
            (-0.45, -2.6),
        ];
        let dir = tempfile::tempdir().unwrap();
        let frames: Vec<StackFrame> = shifts
            .iter()
            .enumerate()
            .map(|(i, &(dx, dy))| {
                let shifted: Vec<(f64, f64, f64)> =
                    stars.iter().map(|&(x, y, a)| (x + dx, y + dy, a)).collect();
                // Moffat stars of beta 4: Gaussian stars do not vote (spec 4.5) and the anchor comparison reads voters.
                let mut data = crate::test_support::moffat_stars_field(FW, FH, &shifted, 4.24, 4.0, BG);
                add_noise(&mut data, NOISE, 700 + i as u64);
                let path = dir.path().join(format!("n{i}.fits"));
                write_fits_f32(&path, FW, FH, 1, &data, &[]).unwrap();
                let map = if i == 0 {
                    identity_map()
                } else {
                    shift_map(dx, dy)
                };
                let measurement = measure_frame(
                    &path,
                    &MeasureOptions::for_test(9_000),
                    None,
                    &AtomicBool::new(false),
                )
                .unwrap();
                StackFrame {
                    path,
                    map,
                    measurement,
                    weight: weight(1.0, 1),
                    exposure_s: 60.0,
                    date_obs: None,
                    frame_id: 910_000 + i as i64,
                    registered_path: None,
                }
            })
            .collect();

        let integration = IntegrationConfig::default();
        let normalization = NormalizationConfig::default();
        let input = GroupInput {
            psf_family: false,
            frames: &frames,
            reference: 0,
            width: FW,
            height: FH,
            channels: 1,
            interpolation: Interpolation::BicubicBSpline,
            clamping: 0.3,
            integration: &integration,
            normalization: &normalization,
            ln: None,
            rej: None,
            second_pass_bitmaps: false,
            coverage_map: false,
            stats_on_covered: false,
            common_stars: Some(&set),
        };
        let on_plane = nop_plane();
        let on_band = nop_band();
        let progress = GroupProgress {
            on_plane: &on_plane,
            engine: EngineProgress {
                on_band: &on_band,
                on_combine: &on_band,
            },
        };
        let out = integrate_group(
            &input,
            &MeasureOptions::for_test(9_000),
            &pool(),
            &AtomicBool::new(false),
            &progress,
            io(40_000_000),
        )
        .unwrap();
        assert_eq!(out.stats.included, 8);
        assert_eq!(out.stats.snr_gain_version, SNR_GAIN_VERSION);
        let gain = out.stats.snr_gain[0];
        let root_n = 8f64.sqrt();
        let old = out.stats.master_psf_snr[0] / out.stats.best_sub_psf_snr[0];
        assert!(
            gain > 0.75 * root_n && gain < 1.25 * root_n,
            "gain {gain}, √N {root_n} (the old power ratio of the warped master over the raw sub: {old})"
        );
        assert!(old > 8.0, "the old figure overshot even N: {old}");
    }

    // ── Plan D D1b: the SNR gain on the anchor star set ───────────────────────────────────────────────────

    const GAIN_W: usize = 400;
    const GAIN_H: usize = 300;
    /// The dithers of the gain fixtures' eight frames (frame 0 is the grid's own).
    const GAIN_SHIFTS: [(f64, f64); 8] = [
        (0.0, 0.0),
        (0.5, 0.5),
        (1.3, -0.7),
        (-2.25, 1.6),
        (0.8, 2.4),
        (-1.1, -1.9),
        (2.7, 0.35),
        (-0.45, -2.6),
    ];
    /// The best sub of the gain fixtures: the one frame weighing 1.0 against the others' 0.5.
    const GAIN_BEST: usize = 3;
    /// The stars of the fixtures are Moffat of this exponent (the wings a real star has; Gaussians do not vote).
    const GAIN_BETA: f64 = 4.0;
    /// A Gaussian's FWHM per sigma, 2 sqrt(2 ln 2): the fixtures state a width as a sigma.
    const GAUSSIAN_FWHM_PER_SIGMA: f64 = 2.354_820_045_030_949_3;

    /// The anchor star set of the gain fixtures, in the delivered grid's coordinates (frame 0's, which is not
    /// shifted): 6 x 5 = 30 stars, above `SNR_GAIN_MIN_STARS`.
    fn gain_set() -> Vec<(f64, f64)> {
        (0..5)
            .flat_map(|j| (0..6).map(move |i| (40.0 + i as f64 * 64.0, 40.0 + j as f64 * 55.0)))
            .collect()
    }

    /// Six places between the set's stars, for stars that are NOT in the set.
    fn gain_off_set() -> Vec<(f64, f64)> {
        [67.5, 177.5]
            .iter()
            .flat_map(|&y| [72.0, 200.0, 328.0].map(|x| (x, y)))
            .collect()
    }

    #[derive(Clone)]
    struct GainSpec {
        /// The best sub's PSF width relative to the other frames' (sigma 1.8 px); its stars keep their flux.
        best_width: f64,
        /// Stars of every frame outside the set: `(x, y, amplitude)`.
        extras: Vec<(f64, f64, f64)>,
        /// Stars of the best sub alone, outside the set.
        best_only: Vec<(f64, f64, f64)>,
        /// The best sub's ceiling (a clipped bright star), when it has one.
        best_ceiling: Option<f32>,
        /// The other frames' weight (the best sub's is 1.0): how much of the master the best sub is.
        rest_weight: f64,
        /// Single-pixel defects of the best sub alone ([`gain_hot_pixels`]): the other seven frames have none at those
        /// pixels, so the master rejects them and the sub's registered read keeps them.
        best_hot_pixels: usize,
        /// Every frame's PSF width relative to the fixture's (sigma 1.8 px, FWHM 4.24): 0.52 is an undersampled field
        /// of FWHM 2.2 px.
        field_width: f64,
    }

    impl Default for GainSpec {
        fn default() -> Self {
            GainSpec {
                best_width: 1.0,
                extras: Vec::new(),
                best_only: Vec::new(),
                best_ceiling: None,
                rest_weight: 0.5,
                best_hot_pixels: 0,
                field_width: 1.0,
            }
        }
    }

    /// A hot pixel's excess over the sky (native units): a strong defect, as an un-darked 120 s sub has. At 0.3 the
    /// warped blobs sit under the stars' own readable reads and the fixture does not reproduce the failure.
    const HOT_PIXEL_ADU: f32 = 0.8;

    /// `n` single-pixel defects for the best sub, as `(x, y)` in its own pixels: a deterministic walk that keeps 8 px
    /// clear of the set's stars (as the sub sees them, shifted by `shift`), 6 px clear of the border and 4 px clear of
    /// each other.
    fn gain_hot_pixels(n: usize, shift: (f64, f64)) -> Vec<(usize, usize)> {
        let stars: Vec<(f64, f64)> = gain_set().iter().map(|&(x, y)| (x + shift.0, y + shift.1)).collect();
        let mut out: Vec<(usize, usize)> = Vec::with_capacity(n);
        let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut next = |span: usize| {
            state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            6 + (state >> 33) as usize % (span - 12)
        };
        while out.len() < n {
            let (x, y) = (next(GAIN_W), next(GAIN_H));
            let on_a_star = stars.iter().any(|&(sx, sy)| (sx - x as f64).hypot(sy - y as f64) < 8.0);
            let near_one = out.iter().any(|&(ox, oy)| ox.abs_diff(x) < 4 && oy.abs_diff(y) < 4);
            if !on_a_star && !near_one {
                out.push((x, y));
            }
        }
        out
    }

    /// Eight dithered frames of the 30-star field, written to `dir`; the frame at `GAIN_BEST` weighs 1.0, the rest
    /// `spec.rest_weight`.
    fn gain_frames(dir: &std::path::Path, spec: &GainSpec) -> Vec<StackFrame> {
        GAIN_SHIFTS
            .iter()
            .enumerate()
            .map(|(i, &(dx, dy))| {
                let best = i == GAIN_BEST;
                let width = if best { spec.best_width } else { 1.0 };
                // The same flux through a wider PSF: the amplitude falls with the area.
                let k = 1.0 / (width * width);
                let mut stars: Vec<(f64, f64, f64)> = gain_set()
                    .iter()
                    .map(|&(x, y)| (x + dx, y + dy, 0.25 * k))
                    .collect();
                stars.extend(spec.extras.iter().map(|&(x, y, a)| (x + dx, y + dy, a * k)));
                if best {
                    stars.extend(spec.best_only.iter().map(|&(x, y, a)| (x + dx, y + dy, a * k)));
                }
                let sigma = 1.8 * spec.field_width * width;
                // Gaussian stars do not vote (spec 4.5), and the anchor comparison reads voters: Moffat stars of beta 4, of the
                // FWHM a Gaussian of `sigma` has.
                let mut data = crate::test_support::moffat_stars_field(
                    GAIN_W,
                    GAIN_H,
                    &stars,
                    GAUSSIAN_FWHM_PER_SIGMA * sigma,
                    GAIN_BETA,
                    0.08,
                );
                if best {
                    for (x, y) in gain_hot_pixels(spec.best_hot_pixels, (dx, dy)) {
                        data[y * GAIN_W + x] += HOT_PIXEL_ADU;
                    }
                }
                if let (true, Some(ceiling)) = (best, spec.best_ceiling) {
                    for v in data.iter_mut() {
                        *v = v.min(ceiling);
                    }
                }
                add_noise(&mut data, 0.01, 700 + i as u64);
                let path = dir.join(format!("g{i}.fits"));
                write_fits_f32(&path, GAIN_W, GAIN_H, 1, &data, &[]).unwrap();
                let measurement = measure_frame(
                    &path,
                    &MeasureOptions::for_test(9_000),
                    None,
                    &AtomicBool::new(false),
                )
                .unwrap();
                StackFrame {
                    path,
                    map: if i == 0 { identity_map() } else { shift_map(dx, dy) },
                    measurement,
                    weight: weight(if best { 1.0 } else { spec.rest_weight }, 1),
                    exposure_s: 60.0,
                    date_obs: None,
                    frame_id: 920_000 + i as i64,
                    registered_path: None,
                }
            })
            .collect()
    }

    /// `integrate_group` over the gain fixture's frames with `set` as the group's common stars; the log of the call.
    fn gain_run(
        frames: &[StackFrame],
        set: Option<&[Option<Vec<(f64, f64)>>]>,
    ) -> (GroupOutput, String) {
        gain_run_with(frames, set, &MeasureOptions::for_test(9_000))
    }

    /// The gain fixture's group input over `frames`, `set` as the group's common stars.
    fn gain_input<'a>(
        frames: &'a [StackFrame],
        set: Option<&'a [Option<Vec<(f64, f64)>>]>,
        integration: &'a IntegrationConfig,
        normalization: &'a NormalizationConfig,
    ) -> GroupInput<'a> {
        GroupInput {
            psf_family: false,
            frames,
            reference: 0,
            width: GAIN_W,
            height: GAIN_H,
            channels: 1,
            interpolation: Interpolation::BicubicBSpline,
            clamping: 0.3,
            integration,
            normalization,
            ln: None,
            rej: None,
            second_pass_bitmaps: false,
            coverage_map: false,
            stats_on_covered: false,
            common_stars: set,
        }
    }

    /// [`gain_run`] with the master's measurement options stated.
    fn gain_run_with(
        frames: &[StackFrame],
        set: Option<&[Option<Vec<(f64, f64)>>]>,
        measure: &MeasureOptions,
    ) -> (GroupOutput, String) {
        let integration = IntegrationConfig::default();
        let normalization = NormalizationConfig::default();
        let input = gain_input(frames, set, &integration, &normalization);
        let on_plane = nop_plane();
        let on_band = nop_band();
        let progress = GroupProgress {
            on_plane: &on_plane,
            engine: EngineProgress {
                on_band: &on_band,
                on_combine: &on_band,
            },
        };
        let pool = pool();
        let (out, log) = crate::test_support::capture_logs(|| {
            integrate_group(
                &input,
                measure,
                &pool,
                &AtomicBool::new(false),
                &progress,
                io(40_000_000),
            )
        });
        (out.unwrap(), log)
    }

    /// The `"snr gain measured"` lines of a captured log, for an assertion message.
    fn measured_lines(log: &str) -> String {
        log.lines()
            .filter(|l| l.contains("snr gain measured"))
            .collect::<Vec<_>>()
            .join("\n")
    }

    /// How many stars the first `paired_stars=` field of a captured log says were paired.
    fn paired_of(log: &str) -> usize {
        let at = log.find("paired_stars=").expect("a paired_stars field") + "paired_stars=".len();
        log[at..]
            .chars()
            .take_while(char::is_ascii_digit)
            .collect::<String>()
            .parse()
            .expect("a count")
    }

    /// The gain reads the set and nothing else: the best sub carries one more bright, clipped star that is not in the
    /// set. Its flux is in the sub's whole-field `TFlux` (the pre-D1b figure moves), and in no common star's signal.
    #[test]
    fn the_paired_gain_reads_only_the_common_stars() {
        let set = vec![Some(gain_set())];
        let dir_a = tempfile::tempdir().unwrap();
        let (plain, log_plain) = gain_run(&gain_frames(dir_a.path(), &GainSpec::default()), Some(&set));
        let dir_b = tempfile::tempdir().unwrap();
        let spec = GainSpec {
            best_only: vec![(200.0, 150.0, 1.5)],
            best_ceiling: Some(0.95),
            ..GainSpec::default()
        };
        let (extra, log_extra) = gain_run(&gain_frames(dir_b.path(), &spec), Some(&set));
        let (a, b) = (plain.stats.snr_gain[0], extra.stats.snr_gain[0]);
        // The upper bound under unequal weights (1.0 for the best sub, 0.5 for the other seven): the SNR gain of an
        // eight-frame stack cannot run past √8; the 25 % is slack for the estimators, not a fitted figure.
        assert!(a > 1.0 && a < 1.25 * 8f64.sqrt(), "gain {a}");
        assert!(
            (b / a - 1.0).abs() < 0.01,
            "gain {a} without the extra star, {b} with it\n{}\n{}",
            measured_lines(&log_plain),
            measured_lines(&log_extra)
        );
        // Not all 30 pair (a fit that is no voter in one image, or that is not isolated or matched uniquely in it, is
        // not usable there), and the extra star moves which one does: that, and the noise estimate, are the 0.4 % above.
        for log in [&log_plain, &log_extra] {
            assert!((25..=30).contains(&paired_of(log)), "{log}");
        }
    }

    /// A wider best sub with the same flux per star: the common stars' signals do not move, so the gain does not.
    /// The wide sub also carries six stars of its own (its "unclipped flux": +40 % of the set's), which the pre-D1b
    /// whole-field PSF SNR counted.
    ///
    /// Why the other seven frames weigh 0.9 and not the default 0.5: the gain still moves a little with the best
    /// sub's share of the master, because the master is built from the wide sub too and so has a mixed PSF, which
    /// Measure's model (times `c`) reads linearly in that share - +6.6 % at the best sub's 22 % share (weight 0.5:
    /// 1 / (1 + 7 x 0.5)), +4.3 % at 13.7 % (weight 0.9), about +0.5 % at none. That is the measuring model, not the
    /// pairing. At 0.9 the margin under the 5 % bar is 0.7 pp, so READ A FAILURE HERE AS THAT ARTEFACT FIRST: D3
    /// moves Measure on both gain crops (PD-10), and a D3 change that shifts the gain a point is not a gain
    /// regression. The pre-D1b whole-field figure moves -25 % on these frames, so the test still separates the
    /// mechanism it names.
    #[test]
    fn snr_gain_does_not_grow_with_the_best_subs_width() {
        let set = vec![Some(gain_set())];
        let dir_a = tempfile::tempdir().unwrap();
        let rest = GainSpec {
            rest_weight: 0.9,
            ..GainSpec::default()
        };
        let (sharp, log_sharp) = gain_run(&gain_frames(dir_a.path(), &rest), Some(&set));
        let dir_b = tempfile::tempdir().unwrap();
        let soft = GainSpec {
            best_width: 1.6,
            best_only: gain_off_set().iter().map(|&(x, y)| (x, y, 0.5)).collect(),
            rest_weight: 0.9,
            ..GainSpec::default()
        };
        let (wide, log) = gain_run(&gain_frames(dir_b.path(), &soft), Some(&set));
        let (a, b) = (sharp.stats.snr_gain[0], wide.stats.snr_gain[0]);
        assert!(a > 1.0 && b > 1.0, "gains {a}, {b}");
        assert!(
            (b / a - 1.0).abs() < 0.05,
            "gain {a} with a sharp best sub, {b} with a 1.6 x wider one\n{}\n{}",
            measured_lines(&log_sharp),
            measured_lines(&log)
        );
        assert!((25..=30).contains(&paired_of(&log)), "{log}");
    }

    /// No set, a plane that fell back, or fewer than `SNR_GAIN_MIN_STARS` stars paired: the gain is 0.0, the master's PSF
    /// SNR keeps its whole-field value, and the log line names the reason at the level of its cause - `debug!` for a
    /// group never reweighed, `warn!` for a fallback and for an "under 20 paired".
    #[test]
    fn a_plane_without_a_paired_set_has_a_zero_gain_and_a_log_line_that_names_its_cause() {
        let dir = tempfile::tempdir().unwrap();
        let frames = gain_frames(dir.path(), &GainSpec::default());
        // A mono group whose one plane fell back: what `stacking::run::reweigh_groups` records for it since D1b r2
        // (`Some([None])`; `a_group_that_fell_back_reaches_the_output_stage_as_a_fallback` pins the run's side).
        let fallen: Vec<Option<Vec<(f64, f64)>>> = vec![None];
        let few = vec![Some(gain_set()[..12].to_vec())];
        let (none, log_none) = gain_run(&frames, None);
        let (fell, log_fell) = gain_run(&frames, Some(&fallen));
        let (under, log_under) = gain_run(&frames, Some(&few));
        // M5: a group never reweighed (no `common_stars` at all) is a configuration, so its "no positions" is a
        // `debug!`; a plane that fell back (D1w warned already) and an "under 20 paired" stay `warn!`.
        for (out, log, reason, level) in [
            (&none, &log_none, "no positions", "DEBUG"),
            (&fell, &log_fell, "no positions", "WARN"),
            (&under, &log_under, "under 20 paired", "WARN"),
        ] {
            assert_eq!(out.stats.snr_gain, vec![0.0], "{reason}");
            let line = log
                .lines()
                .find(|l| l.contains("snr_gain not measured"))
                .unwrap_or_else(|| panic!("no line for {reason}: {log}"));
            assert!(line.contains(level) && line.contains(reason), "{level} / {reason}: {line}");
            assert_eq!(
                log.lines().any(|l| l.contains("WARN") && l.contains("snr_gain not measured")),
                level == "WARN",
                "{reason}: {log}"
            );
            assert!(out.stats.master_psf_snr[0] > 0.0, "{reason}");
        }
        assert!(paired_of(&log_under) <= 12, "{log_under}");
        assert_eq!(none.stats.master_psf_snr, fell.stats.master_psf_snr);
    }

    /// The master's PSF SNR reads the set when there is one: six more stars in every frame, outside the set, are in
    /// the whole-field figure and not in the common one.
    #[test]
    fn the_masters_psf_snr_reads_the_common_stars() {
        let spec = GainSpec {
            extras: gain_off_set().iter().map(|&(x, y)| (x, y, 0.25)).collect(),
            ..GainSpec::default()
        };
        let dir = tempfile::tempdir().unwrap();
        let frames = gain_frames(dir.path(), &spec);
        let set = vec![Some(gain_set())];
        let (with, _) = gain_run(&frames, Some(&set));
        let (without, _) = gain_run(&frames, None);
        let ratio = with.stats.master_psf_snr[0] / without.stats.master_psf_snr[0];
        // 30 of 36 equal stars: the flux sum is 5/6, the power (5/6)^2 = 0.69.
        assert!(ratio > 0.55 && ratio < 0.85, "common / whole-field = {ratio}");
        assert_eq!(with.stats.snr_gain_version, SNR_GAIN_VERSION);
    }

    /// The master's fallback warn names how many of the set's stars the master matched (the count that fell under 20),
    /// beside how many it asked for: 12 stars of the set plus six places without a star in any frame.
    #[test]
    fn the_masters_fallback_warn_names_the_matched_count() {
        let dir = tempfile::tempdir().unwrap();
        let frames = gain_frames(dir.path(), &GainSpec::default());
        let mut asked = gain_set()[..12].to_vec();
        asked.extend(gain_off_set());
        let (_, log) = gain_run(&frames, Some(&[Some(asked)]));
        let line = log
            .lines()
            .find(|l| l.contains("master psf snr over every star"))
            .unwrap_or_else(|| panic!("no master warn: {log}"));
        assert!(line.contains("WARN") && line.contains("under 20 paired"), "{line}");
        assert!(line.contains("common_stars=18"), "{line}");
        let matched = paired_of(line);
        assert!((1..=12).contains(&matched), "matched {matched}: {line}");
    }

    /// Units: over every fit of a measured plane, `common_psf_snr` is the channel's own `psf_snr` - signals divided
    /// by `ADU_SCALE`, the noise native - so the master's and the best sub's figures are on one scale.
    #[test]
    fn common_psf_snr_is_on_the_channels_own_scale() {
        let stars: Vec<(f64, f64, f64)> = gain_set().iter().map(|&(x, y)| (x, y, 0.25)).collect();
        let mut data = moffat_stars_field(GAIN_W, GAIN_H, &stars, GAUSSIAN_FWHM_PER_SIGMA * 1.8, GAIN_BETA, 0.08);
        add_noise(&mut data, 0.01, 4242);
        let m = measure_planes_diagnosed(
            1,
            GAIN_W,
            GAIN_H,
            &MeasureOptions::for_test(9_000),
            None,
            crate::star_measure::PixelNoise::Mixed,
            None,
            None,
            |_| Ok::<_, std::convert::Infallible>(Cow::Borrowed(data.as_slice())),
        )
        .unwrap();
        let (ch, fits) = (&m[0].measurement.channel, &m[0].measurement.fits);
        assert_eq!(fits.len(), 30);
        assert!(fits.iter().all(|f| f.flags.in_statistic()));
        let (snr, n) = common_psf_snr(fits, &gain_set(), (0, 0), ch.noise, ch.fwhm_px.expect("measured"), ch.whole).expect("30 stars");
        assert_eq!(n, 30);
        assert!(ch.psf_snr > 0.0 && ch.noise < 0.1, "noise {}", ch.noise);
        assert!(
            (snr / ch.psf_snr - 1.0).abs() < 1e-9,
            "common {snr}, channel {}",
            ch.psf_snr
        );
    }

    /// Plan D D3 (PD-10), as a truth test (controller ruling 2026-12-15): the master's own measurement
    /// ([`integrate_group`]'s path, `PixelNoise::Mixed`, the master's options) keeps a resolved pair (1.7 F apart,
    /// amplitudes 0.25 and 0.15) as two clean stars. The path refuses a blend only for a seed inside the
    /// half-maximum ellipse of its neighbour, so neither star of the pair is refused. Each star's fit is held to
    /// the SAME star measured alone (its partner removed, the same noise seed): FWHM and signal within 5 % for
    /// the brighter star (a ceiling for the fainter, see the comment at the loop); and
    /// the master's FWHM figure to the pair-free field's within 1 %.
    #[test]
    fn the_master_measurement_keeps_a_resolved_pair_as_two_clean_stars() {
        let fwhm = GAUSSIAN_FWHM_PER_SIGMA * 1.8;
        let sep = 1.7 * fwhm;
        let (a, b) = ((72.0, 122.0, 0.25), (72.0 + sep, 122.0, 0.15));
        let set: Vec<(f64, f64, f64)> = gain_set().iter().map(|&(x, y)| (x, y, 0.25)).collect();
        let measure = |extra: &[(f64, f64, f64)]| {
            let mut stars = set.clone();
            stars.extend_from_slice(extra);
            let mut data = moffat_stars_field(GAIN_W, GAIN_H, &stars, fwhm, GAIN_BETA, 0.08);
            // The same seed and length: the noise is the same pixel for pixel in every field.
            add_noise(&mut data, 0.01, 4244);
            measure_planes_diagnosed(
                1,
                GAIN_W,
                GAIN_H,
                &MeasureOptions::for_test(9_000),
                None,
                crate::star_measure::PixelNoise::Mixed,
                None,
                None,
                |_| Ok::<_, std::convert::Infallible>(Cow::Borrowed(data.as_slice())),
            )
            .unwrap()
            .remove(0)
            .measurement
        };
        let pair = measure(&[a, b]);
        let alone_a = measure(&[a]);
        let alone_b = measure(&[b]);
        let free = measure(&[]);
        let (ch, fits) = (&pair.channel, &pair.fits);
        assert_eq!(ch.stars_detected, 32, "premise: the detector seeds both stars of the pair");
        assert_eq!(ch.refused_by_reason.get("blend"), None, "{:?}", ch.refused_by_reason);
        assert_eq!(fits.len(), 32, "{:?}", ch.refused_by_reason);
        for (x, y) in gain_set() {
            assert!(
                fits.iter().any(|f| (f.x - x).abs() < 1.0 && (f.y - y).abs() < 1.0),
                "set star ({x}, {y}) is fitted"
            );
        }
        let find = |m: &PlaneMeasurement, s: (f64, f64, f64)| {
            m.fits
                .iter()
                .find(|f| (f.x - s.0).abs() < 1.0 && (f.y - s.1).abs() < 1.0)
                .copied()
                .unwrap_or_else(|| panic!("star ({}, {}) is fitted", s.0, s.1))
        };
        // The brighter star is a truth bound (5 %); the fainter is a regression ceiling, not a truth bound: the one
        // fit does not model a neighbour, and the fainter star sits in the brighter one's wing (measured 2026-12-15:
        // FWHM +10.7 %, signal +16.4 % against the star alone). The common set excludes a non-isolated fit (isolation
        // 6 F) and LN measures flux by aperture photometry, so the master's figures do not read it.
        for (name, star, alone, fwhm_bound, signal_bound) in
            [("a", a, &alone_a, 0.05, 0.05), ("b", b, &alone_b, 0.15, 0.25)]
        {
            let (inpair, solo) = (find(&pair, star), find(alone, star));
            let (w_pair, w_solo) = ((inpair.fwhm_x * inpair.fwhm_y).sqrt(), (solo.fwhm_x * solo.fwhm_y).sqrt());
            println!("pair star {name}: fwhm {w_pair:.4} vs alone {w_solo:.4}; signal {:.5} vs {:.5}", inpair.signal, solo.signal);
            assert!((w_pair / w_solo - 1.0).abs() <= fwhm_bound, "star {name}: fwhm {w_pair} vs alone {w_solo}");
            assert!(
                (inpair.signal / solo.signal - 1.0).abs() <= signal_bound,
                "star {name}: signal {} vs alone {}",
                inpair.signal,
                solo.signal
            );
        }
        let (m, f) = (ch.fwhm_px.expect("measured"), free.channel.fwhm_px.expect("measured"));
        println!("master fwhm {m:.4} vs pair-free {f:.4}");
        assert!((m / f - 1.0).abs() <= 0.01, "master fwhm {m} vs pair-free {f}");
    }

    /// A cropped master (`measure_area`): the group's positions are matched in the crop at its own origin, and only
    /// the positions inside the crop are asked for.
    #[test]
    fn common_psf_snr_maps_group_positions_through_the_crops_origin() {
        let stars: Vec<(f64, f64, f64)> = gain_set().iter().map(|&(x, y)| (x, y, 0.25)).collect();
        let mut data = moffat_stars_field(GAIN_W, GAIN_H, &stars, GAUSSIAN_FWHM_PER_SIGMA * 1.8, GAIN_BETA, 0.08);
        add_noise(&mut data, 0.01, 4243);
        let rect = crate::stacking::crop::CropRect {
            x0: 17,
            y0: 11,
            width: 360,
            // Tall enough that no set star is within the fitter's border margin of the crop's edge.
            height: 280,
        };
        let crop = crate::stacking::crop::crop_plane(&data, GAIN_W, rect);
        let m = measure_planes_diagnosed(
            1,
            rect.width,
            rect.height,
            &MeasureOptions::for_test(9_000),
            None,
            crate::star_measure::PixelNoise::Mixed,
            None,
            None,
            |_| Ok::<_, std::convert::Infallible>(Cow::Borrowed(crop.as_slice())),
        )
        .unwrap();
        let (ch, fits) = (&m[0].measurement.channel, &m[0].measurement.fits);
        let inside = positions_in_crop(&gain_set(), (rect.x0, rect.y0), (rect.width, rect.height));
        assert_eq!(inside.len(), 30);
        let (_, n) = common_psf_snr(fits, &inside, (rect.x0, rect.y0), ch.noise, ch.fwhm_px.expect("measured"), ch.whole)
            .expect("30 stars at the crop's origin");
        assert_eq!(n, 30);
        // At the wrong origin the positions are 17 and 11 px off: no star is matched.
        assert!(
            matches!(common_psf_snr(fits, &inside, (0, 0), ch.noise, ch.fwhm_px.expect("measured"), ch.whole), Err(n) if n < SNR_GAIN_MIN_STARS),
            "no star is matched at the wrong origin"
        );
        // A narrower crop leaves the stars outside it out of the request.
        let narrow = positions_in_crop(&gain_set(), (150, 0), (120, GAIN_H));
        assert!(narrow.len() < 30 && narrow.iter().all(|p| p.0 >= 150.0 && p.0 < 270.0));
    }

    /// Plan D D1 r4 (review r3, I1): the paired gain reads both sides on ONE aperture correction. A fit's `signal`
    /// carries its plane's `c` when one was measured and none at floor (i); a side at floor (i) takes the OTHER side's
    /// measured `c` (the master's `c_m` for a floored sub, the sub's for a floored master), so `c` cancels in the ratio.
    /// The four cases of (master, sub) x (measured, floor (i)), on one measured field read twice (the fits are the
    /// same on both sides, so the figures differ by the stand-in alone): both measured and both at floor read bare,
    /// bit for bit what `common_psf_snr` gives; one at floor reads (stand-in)^2 high.
    #[test]
    fn the_paired_common_snr_puts_both_sides_on_one_c() {
        let stars: Vec<(f64, f64, f64)> = gain_set().iter().map(|&(x, y)| (x, y, 0.25)).collect();
        let mut data = moffat_stars_field(GAIN_W, GAIN_H, &stars, GAUSSIAN_FWHM_PER_SIGMA * 1.8, GAIN_BETA, 0.08);
        add_noise(&mut data, 0.01, 4244);
        let base = measure_planes_diagnosed(
            1,
            GAIN_W,
            GAIN_H,
            &MeasureOptions::for_test(9_000),
            None,
            crate::star_measure::PixelNoise::Mixed,
            None,
            None,
            |_| Ok::<_, std::convert::Infallible>(Cow::Borrowed(data.as_slice())),
        )
        .unwrap()
        .remove(0)
        .measurement;
        assert!(base.channel.aperture_correction.is_some() && base.channel.stars_fitted >= 25.0);
        let (own, n) = common_psf_snr(&base.fits, &gain_set(), (0, 0), base.channel.noise, base.channel.fwhm_px.expect("measured"), base.channel.whole)
            .expect("30 stars");
        assert!(n >= 25);
        let rect = crate::stacking::crop::CropRect::full(GAIN_W, GAIN_H);
        // The same fits and noise, whatever `c` the channel is stamped with: the signals carry the module's own.
        let side = |c: Option<f64>| {
            let mut plane = base.clone();
            plane.channel.aperture_correction = c;
            plane
        };
        let read = |master_c: Option<f64>, sub_c: Option<f64>| {
            let (read, log) = crate::test_support::capture_logs(|| {
                paired_common_snr(&gain_set(), rect, &side(master_c), &side(sub_c), 0, 7)
            });
            let (master, sub, paired) = read.expect("the stars pair");
            assert_eq!(paired, n);
            (master, sub, log)
        };
        let (c_m, c_s) = (1.2, 1.1);

        // Both measured: each side's signals already carry its own c; nothing is substituted.
        let (m, s, log) = read(Some(c_m), Some(c_s));
        assert_eq!((m.to_bits(), s.to_bits()), (own.to_bits(), own.to_bits()));
        assert!(!log.contains("c_stand_in"), "{log}");
        // Both at floor (i): both read bare.
        let (m, s, log) = read(None, None);
        assert_eq!((m.to_bits(), s.to_bits()), (own.to_bits(), own.to_bits()));
        assert!(!log.contains("c_stand_in"), "{log}");

        // The sub at floor (i), the master measured at 1.2: the sub's signals are scaled by 1.2, so its PSF SNR by 1.44.
        let (m, s, log) = read(Some(c_m), None);
        assert_eq!(m.to_bits(), own.to_bits());
        assert!((s / own - c_m * c_m).abs() < 1e-9, "sub {s} against {own}");
        let warn = log
            .lines()
            .find(|l| l.contains("WARN") && l.contains("c_stand_in"))
            .unwrap_or_else(|| panic!("no substitution warn: {log}"));
        for want in ["plane=0", "frame_id=7", "c_stand_in=1.2", "best sub at floor (i)"] {
            assert!(warn.contains(want), "{want}: {warn}");
        }
        // The master at floor (i), the sub measured at 1.1: the master's signals are scaled by 1.1.
        let (m, s, log) = read(None, Some(c_s));
        assert_eq!(s.to_bits(), own.to_bits());
        assert!((m / own - c_s * c_s).abs() < 1e-9, "master {m} against {own}");
        let warn = log
            .lines()
            .find(|l| l.contains("WARN") && l.contains("c_stand_in"))
            .unwrap_or_else(|| panic!("no substitution warn: {log}"));
        for want in ["plane=0", "frame_id=7", "c_stand_in=1.1", "master at floor (i)"] {
            assert!(warn.contains(want), "{want}: {warn}");
        }
        // The gain: the same fits on both sides stood at 1 before r4 (no substitution). Now the floored sub's signals
        // are lifted by the master's 1.2 - what a real floored sub (its fits c short) needs - so the gain is 1 / 1.2.
        let (m, s, _) = read(Some(c_m), None);
        assert!(((m / s).sqrt() - 1.0 / c_m).abs() < 1e-9);
    }

    const SHIFTED_EXPOSURES: [f64; 3] = [60.0, 90.0, 120.0];
    const SHIFTED_WEIGHTS: [f64; 3] = [1.0, 0.8, 0.6];

    /// The three shifted frames of the level test: (0,0), (2.4,-1.3) and a
    /// (-5,3)-shifted frame at twice the level, 400x300, written to `dir`.
    fn three_shifted_frames(dir: &std::path::Path) -> Vec<StackFrame> {
        const FW: usize = 400;
        const FH: usize = 300;
        const BG: f32 = 0.08;
        const SIGMA: f64 = 1.8;
        const NOISE: f32 = 0.003;
        let stars: Vec<(f64, f64, f64)> = (0..3)
            .flat_map(|j| {
                (0..4).map(move |i| (50.0 + i as f64 * 100.0, 50.0 + j as f64 * 100.0, 0.25))
            })
            .collect();
        let write_frame =
            |name: &str, dx: f64, dy: f64, scale: f64, seed: u64| -> (PathBuf, PixelMap) {
                let shifted: Vec<(f64, f64, f64)> = stars
                    .iter()
                    .map(|&(x, y, a)| (x + dx, y + dy, a * scale))
                    .collect();
                let mut data = moffat_stars_field(FW, FH, &shifted, GAUSSIAN_FWHM_PER_SIGMA * SIGMA, GAIN_BETA, BG * scale as f32);
                // The brighter frame's noise scales with its level too — a
                // frame that is "twice the level" is twice the level end to
                // end, which is what actually exercises the
                // AdditiveWithScaling pair's scale term below.
                add_noise(&mut data, NOISE * scale as f32, seed);
                let path = dir.join(name);
                write_fits_f32(&path, FW, FH, 1, &data, &[]).unwrap();
                let map = if dx == 0.0 && dy == 0.0 {
                    identity_map()
                } else {
                    shift_map(dx, dy)
                };
                (path, map)
            };

        let (p0, m0) = write_frame("s0.fits", 0.0, 0.0, 1.0, 501);
        let (p1, m1) = write_frame("s1.fits", 2.4, -1.3, 1.0, 502);
        let (p2, m2) = write_frame("s2.fits", -5.0, 3.0, 2.0, 503);

        let meas = |p: &PathBuf| {
            measure_frame(p, &MeasureOptions::for_test(9_000), None, &AtomicBool::new(false)).unwrap()
        };
        let (m0meas, m1meas, m2meas) = (meas(&p0), meas(&p1), meas(&p2));

        let (exposures, weights) = (SHIFTED_EXPOSURES, SHIFTED_WEIGHTS);
        let frames = vec![
            StackFrame {
                path: p0,
                map: m0,
                measurement: m0meas,
                weight: weight(weights[0], 1),
                exposure_s: exposures[0],
                date_obs: None,
                frame_id: 900006,
                registered_path: None,
            },
            StackFrame {
                path: p1,
                map: m1,
                measurement: m1meas,
                weight: weight(weights[1], 1),
                exposure_s: exposures[1],
                date_obs: None,
                frame_id: 900007,
                registered_path: None,
            },
            StackFrame {
                path: p2,
                map: m2,
                measurement: m2meas,
                weight: weight(weights[2], 1),
                exposure_s: exposures[2],
                date_obs: None,
                frame_id: 900008,
                registered_path: None,
            },
        ];
        frames
    }

    #[test]
    fn integrating_a_shifted_brighter_frame_lands_on_the_reference_level() {
        // Fixture bounds picked for this test: 400x300 (the 200x150 size
        // used by the registered-source tests is too small for the
        // background-mesh model's 128px cell to say much), 12 stars on a
        // 4x3 grid, amplitude 0.25 against a noise sigma of 0.003 — SNR far
        // above the detector's default `min_snr` of 5.0, so all three
        // frames and the master fit reliably. "twice the level" (spec
        // sketch) is background 0.08 -> 0.16 with amplitude scaled the same
        // way, not literally "100" — the brief's number was illustrative.
        const FW: usize = 400;
        const FH: usize = 300;
        const BG: f32 = 0.08;
        let stars: Vec<(f64, f64, f64)> = (0..3)
            .flat_map(|j| {
                (0..4).map(move |i| (50.0 + i as f64 * 100.0, 50.0 + j as f64 * 100.0, 0.25))
            })
            .collect();
        let dir = tempfile::tempdir().unwrap();
        let frames = three_shifted_frames(dir.path());
        let (exposures, weights) = (SHIFTED_EXPOSURES, SHIFTED_WEIGHTS);

        let integration = IntegrationConfig::default();
        let normalization = NormalizationConfig::default();
        let input = GroupInput {
            psf_family: false,
            frames: &frames,
            reference: 0,
            width: FW,
            height: FH,
            channels: 1,
            interpolation: Interpolation::Lanczos3,
            clamping: 0.3,
            integration: &integration,
            normalization: &normalization,
            ln: None,
            rej: None,
            second_pass_bitmaps: false,
            coverage_map: false,
            stats_on_covered: false,
            common_stars: None,
        };
        let pool = pool();
        let on_plane = nop_plane();
        let on_band = nop_band();
        let progress = GroupProgress {
            on_plane: &on_plane,
            engine: EngineProgress {
                on_band: &on_band,
                on_combine: &on_band,
            },
        };
        let out = integrate_group(
            &input,
            &MeasureOptions::for_test(9_000),
            &pool,
            &AtomicBool::new(false),
            &progress,
            io(40_000_000),
        )
        .unwrap();

        assert_eq!(out.included, vec![0, 1, 2]);
        assert_eq!((out.width, out.height, out.channels), (FW, FH, 1));

        // A 38×38 star-free patch: ~1400 pixels bring σ of the mean to ≈
        // 4e-5, twenty times inside the 1% bound; a single pixel's σ (≈
        // 1.7e-3) was half the bound.
        let mut patch_sum = 0.0f64;
        let mut patch_n = 0usize;
        for y in 2..40 {
            for x in 2..40 {
                patch_sum += out.data[y * FW + x] as f64;
                patch_n += 1;
            }
        }
        let patch_mean = patch_sum / patch_n as f64;
        assert!(
            (patch_mean - BG as f64).abs() < 0.01 * BG as f64,
            "background {patch_mean} vs {BG}"
        );

        // Measured centroid error tops out around 0.054 px on this fixture
        // (three-way weighted average of independently-noised, sub-pixel
        // shifted, Lanczos3-warped copies of the same field) — looser than
        // the single-frame 0.02 px bound `registered_source.rs` gets on a
        // noiseless fixture, so the bound here is 0.1 px, not 0.05.
        for &(sx, sy, _) in &stars {
            let (cx, cy) = centroid(&out.data, FW, sx, sy, 7, BG);
            assert!(
                (cx - sx).abs() < 0.1 && (cy - sy).abs() < 0.1,
                "star ({sx},{sy}) centroid ({cx},{cy})"
            );
        }

        assert!(
            out.stats.master_noise[0] > 0.0,
            "master_noise {}",
            out.stats.master_noise[0]
        );
        // Plan D D1b: the gain is read over the anchor star set, and this 12-star fixture (the 4x3 grid
        // above) cannot hold `SNR_GAIN_MIN_STARS` of them. This group is handed no set (`common_stars: None`), so its
        // gain is the "no positions" 0.0, which
        // `a_plane_without_a_paired_set_has_a_zero_gain_and_a_log_line_that_names_its_cause` pins; the value
        // itself, its √N bound and its bound under unequal weights are pinned on the 30-star fixture by
        // `snr_gain_of_n_equal_frames_is_about_root_n` and `the_paired_gain_reads_only_the_common_stars`. Before D1b
        // this block asserted `1 < snr_gain < 2`.

        // Frame 2 is genuinely twice the level (signal AND noise), so the
        // AdditiveWithScaling pair that maps it back onto the reference
        // must actually use a scale term near 0.5, not fall back to
        // identity — measured 0.50 on this fixture.
        let pair = output_pair(
            frames[0].measurement.channels[0].location_scale(),
            frames[2].measurement.channels[0].location_scale(),
            OutputNormalization::AdditiveWithScaling,
        );
        assert!((pair.scale - 0.5).abs() < 0.1, "scale term {}", pair.scale);

        let expect_weighted =
            exposures[0] * weights[0] + exposures[1] * weights[1] + exposures[2] * weights[2];
        assert!((out.stats.weighted_exposure_s - expect_weighted).abs() < 1e-9);
        assert!((out.stats.total_exposure_s - exposures.iter().sum::<f64>()).abs() < 1e-9);
    }

    /// Plan 6b-3 D4, spec §5.7: `GroupInput.coverage_map` makes the group
    /// carry plane 0's coverage — whole frames covered everywhere inside,
    /// fewer at a shifted frame's edge — and the master is bit-identical
    /// with it off.
    #[test]
    fn the_group_coverage_is_a_side_output() {
        const FW: usize = 400;
        const FH: usize = 300;
        let dir = tempfile::tempdir().unwrap();
        let frames = three_shifted_frames(dir.path());
        let integration = IntegrationConfig::default();
        let normalization = NormalizationConfig::default();
        let make_input = |coverage_map: bool| GroupInput {
            psf_family: false,
            frames: &frames,
            reference: 0,
            width: FW,
            height: FH,
            channels: 1,
            interpolation: Interpolation::BicubicBSpline,
            clamping: 0.3,
            integration: &integration,
            normalization: &normalization,
            ln: None,
            rej: None,
            second_pass_bitmaps: false,
            coverage_map,
            stats_on_covered: false,
            common_stars: None,
        };
        let on_plane = nop_plane();
        let on_band = nop_band();
        let progress = GroupProgress {
            on_plane: &on_plane,
            engine: EngineProgress {
                on_band: &on_band,
                on_combine: &on_band,
            },
        };
        let pool = pool();
        let off = integrate_group(
            &make_input(false),
            &MeasureOptions::for_test(9_000),
            &pool,
            &AtomicBool::new(false),
            &progress,
            io(1 << 24),
        )
        .unwrap();
        let on = integrate_group(
            &make_input(true),
            &MeasureOptions::for_test(9_000),
            &pool,
            &AtomicBool::new(false),
            &progress,
            io(1 << 24),
        )
        .unwrap();
        assert!(off.coverage.is_none());
        for (a, b) in off.data.iter().zip(&on.data) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        let cov = on.coverage.expect("the coverage plane");
        assert_eq!(cov.len(), FW * FH);
        assert!(cov
            .iter()
            .all(|&c| c == c.trunc() && (0.0..=3.0).contains(&c)));
        assert_eq!(
            cov[(FH / 2) * FW + FW / 2],
            3.0,
            "the centre is covered by every frame"
        );
        assert!(cov[0] < 3.0, "the (-5, 3)-shifted frame leaves the corner");
    }

    /// Runs `three_shifted_frames` through `integrate_group` with
    /// `stats_on_covered` set, every frame's map moved by `shift` (a
    /// whole-frame shift leaves a sliver, or nothing, covered).
    fn integrate_on_covered(
        coverage_map: bool,
        shift: Option<(f64, f64)>,
    ) -> Result<GroupOutput, IntegrationError> {
        let dir = tempfile::tempdir().unwrap();
        let mut frames = three_shifted_frames(dir.path());
        if let Some((dx, dy)) = shift {
            for f in &mut frames {
                f.map = shift_map(dx, dy);
            }
        }
        let integration = IntegrationConfig::default();
        let normalization = NormalizationConfig::default();
        let input = GroupInput {
            psf_family: false,
            frames: &frames,
            reference: 0,
            width: 400,
            height: 300,
            channels: 1,
            interpolation: Interpolation::BicubicBSpline,
            clamping: 0.3,
            integration: &integration,
            normalization: &normalization,
            ln: None,
            rej: None,
            second_pass_bitmaps: false,
            coverage_map,
            stats_on_covered: true,
            common_stars: None,
        };
        let on_plane = nop_plane();
        let on_band = nop_band();
        let progress = GroupProgress {
            on_plane: &on_plane,
            engine: EngineProgress {
                on_band: &on_band,
                on_combine: &on_band,
            },
        };
        integrate_group(
            &input,
            &MeasureOptions::for_test(9_000),
            &pool(),
            &AtomicBool::new(false),
            &progress,
            io(1 << 24),
        )
    }

    /// Review I1, plan 6b-3: with `stats_on_covered` the master's statistics
    /// are those of its largest covered rectangle, not of the whole plane,
    /// and no map is returned unless `coverage_map` asked for one.
    #[test]
    fn stats_on_covered_measure_the_covered_rectangle() {
        let out = integrate_on_covered(false, Some((200.0, 0.0))).unwrap();
        assert!(
            out.coverage.is_none(),
            "the count taken for the statistics is no map"
        );
        let with_map = integrate_on_covered(true, Some((200.0, 0.0))).unwrap();
        let cov = with_map.coverage.as_deref().expect("a coverage map");
        let rect = crate::stacking::crop::largest_covered_rect(cov, 400, 300, 1).unwrap();
        assert!(
            rect.width < 300 && rect.height == 300,
            "a partial rectangle: {rect:?}"
        );
        let sub = crate::stacking::crop::crop_plane(&out.data, 400, rect);
        // The master's own path: mixed pixels (ruling C-10), on the covered rectangle.
        let expect = measure_planes_diagnosed(
            1,
            rect.width,
            rect.height,
            &MeasureOptions::for_test(9_000),
            None,
            crate::star_measure::PixelNoise::Mixed,
            None,
            None,
            |_| Ok::<_, std::convert::Infallible>(Cow::Borrowed(sub.as_slice())),
        )
        .unwrap()
        .remove(0)
        .measurement
        .channel;
        assert_eq!(out.stats.master_noise[0].to_bits(), expect.noise.to_bits());
        assert_eq!(
            out.stats.master_psf_snr[0].to_bits(),
            expect.psf_snr.to_bits()
        );
        let whole = master_channel(&out.data, 400, 300);
        assert_ne!(
            out.stats.master_noise[0].to_bits(),
            whole.noise.to_bits(),
            "the fixture discriminates the rectangle from the whole plane"
        );
    }

    /// One plane measured as the master is (`PixelNoise::Mixed`, the master's options): the figure the master's
    /// statistics are held to, and the discriminators' too.
    fn master_channel(data: &[f32], w: usize, h: usize) -> ChannelMeasurement {
        measure_planes_diagnosed(
            1,
            w,
            h,
            &MeasureOptions::for_test(9_000),
            None,
            crate::star_measure::PixelNoise::Mixed,
            None,
            None,
            |_| Ok::<_, std::convert::Infallible>(Cow::Borrowed(data)),
        )
        .unwrap()
        .remove(0)
        .measurement
        .channel
    }

    /// `stats_on_covered` and a coverage map over one source file placed at
    /// each of `shifts` (a frame per shift, so the group has `shifts.len()`
    /// frames); returns the output and everything `warn!`/`debug!` wrote.
    fn integrate_shifts(shifts: &[(f64, f64)]) -> (Result<GroupOutput, IntegrationError>, String) {
        let dir = tempfile::tempdir().unwrap();
        let base = three_shifted_frames(dir.path());
        let frames: Vec<StackFrame> = shifts
            .iter()
            .enumerate()
            .map(|(i, &(dx, dy))| StackFrame {
                path: base[0].path.clone(),
                map: shift_map(dx, dy),
                measurement: base[0].measurement.clone(),
                weight: weight(1.0, 1),
                exposure_s: 30.0,
                date_obs: None,
                frame_id: 910000 + i as i64,
                registered_path: None,
            })
            .collect();
        let integration = IntegrationConfig::default();
        let normalization = NormalizationConfig::default();
        let input = GroupInput {
            psf_family: false,
            frames: &frames,
            reference: 0,
            width: 400,
            height: 300,
            channels: 1,
            interpolation: Interpolation::BicubicBSpline,
            clamping: 0.3,
            integration: &integration,
            normalization: &normalization,
            ln: None,
            rej: None,
            second_pass_bitmaps: false,
            coverage_map: true,
            stats_on_covered: true,
            common_stars: None,
        };
        let on_plane = nop_plane();
        let on_band = nop_band();
        let progress = GroupProgress {
            on_plane: &on_plane,
            engine: EngineProgress {
                on_band: &on_band,
                on_combine: &on_band,
            },
        };
        let mut result = None;
        let logs = crate::test_support::captured_logs(|| {
            result = Some(integrate_group(
                &input,
                &MeasureOptions::for_test(9_000),
                &pool(),
                &AtomicBool::new(false),
                &progress,
                io(1 << 24),
            ));
        });
        (result.unwrap(), logs)
    }

    /// Final review A1: many narrow central frames plus one wide offset
    /// frame. The statistics describe the deep centre (the largest
    /// rectangle at least half the frames cover), not the one-frame fringe
    /// the offset frame adds to the footprint; the master's pixels are the
    /// same either way.
    #[test]
    fn stats_rectangle_is_the_deep_centre_not_the_wide_footprint() {
        // Four frames at +100 px cover columns 100.., one at -100 covers ..300.
        let shifts = [(100.0, 0.0); 4]
            .into_iter()
            .chain([(-100.0, 0.0)])
            .collect::<Vec<_>>();
        let (out, logs) = integrate_shifts(&shifts);
        let out = out.unwrap();
        let cov = out.coverage.as_deref().expect("a coverage map");
        let deep = crate::stacking::crop::largest_covered_rect(cov, 400, 300, 3).unwrap();
        let wide = crate::stacking::crop::largest_covered_rect(cov, 400, 300, 1).unwrap();
        assert!(
            deep.width < wide.width,
            "the fixture discriminates: deep {deep:?} vs wide {wide:?}"
        );
        assert_eq!(out.measure_area, Some(CoveredArea { rect: deep, present: None }), "k = ceil(5 / 2) = 3");
        let sub = crate::stacking::crop::crop_plane(&out.data, 400, deep);
        let expect = master_channel(&sub, deep.width, deep.height);
        assert_eq!(out.stats.master_noise[0].to_bits(), expect.noise.to_bits());
        let sub_wide = crate::stacking::crop::crop_plane(&out.data, 400, wide);
        let on_wide = master_channel(&sub_wide, wide.width, wide.height);
        assert_ne!(
            out.stats.master_noise[0].to_bits(),
            on_wide.noise.to_bits(),
            "the wide footprint would have measured something else"
        );
        assert!(
            !logs.contains("statistics rectangle too small"),
            "no fallback here: {logs}"
        );
        assert!(
            logs.contains("master statistics on the covered area"),
            "{logs}"
        );
    }

    /// Final review A1: when the half-coverage rectangle is under
    /// `MIN_STATS_RECT_PX` (or empty) the statistics fall back to one frame
    /// of coverage with a warning naming both sizes (a group integrates from
    /// three frames up, so `k >= 2` always; the no-fallback case is the deep
    /// centre test above).
    #[test]
    fn stats_rectangle_falls_back_to_one_frame_with_a_warning() {
        // Three frames, two of them sharing a 5-px strip: depth 2 is a sliver.
        let (out, logs) = integrate_shifts(&[(0.0, 0.0), (395.0, 0.0), (395.0, 0.0)]);
        let out = out.unwrap();
        let cov = out.coverage.as_deref().expect("a coverage map");
        let one = crate::stacking::crop::largest_covered_rect(cov, 400, 300, 1).unwrap();
        assert_eq!(out.measure_area, Some(CoveredArea { rect: one, present: None }), "fell back to k = 1");
        assert!(
            logs.contains("statistics rectangle too small at half coverage"),
            "{logs}"
        );
        assert!(logs.contains("count=2"), "names the depth: {logs}");

        // Two disjoint 150-px footprints and one frame off the grid: no
        // pixel reaches depth 2 at all, still a fallback and not an error.
        let (out, logs) = integrate_shifts(&[(250.0, 0.0), (-250.0, 0.0), (450.0, 0.0)]);
        let out = out.unwrap();
        let cov = out.coverage.as_deref().unwrap();
        assert!(crate::stacking::crop::largest_covered_rect(cov, 400, 300, 2).is_none());
        assert_eq!(
            out.measure_area,
            crate::stacking::crop::covered_area(cov, 400, 300, 1),
            "both footprints, the gap between them absent"
        );
        assert!(out.measure_area.unwrap().present.is_some_and(|m| m.contains(&false)));
        assert!(
            logs.contains("width=0") && logs.contains("height=0"),
            "the missing deep rectangle reads 0 x 0: {logs}"
        );
        assert!(
            logs.contains("statistics rectangle too small at half coverage"),
            "{logs}"
        );
    }

    /// A covered rectangle under `MIN_STATS_RECT_PX` fails the group with a
    /// message that names it, never a panic in the estimators.
    #[test]
    fn a_sliver_of_coverage_fails_the_group_with_its_own_message() {
        // Every frame moved 397 px right: only a 3-px-wide column is covered.
        match integrate_on_covered(false, Some((397.0, 0.0))) {
            Err(IntegrationError::BadInput(m)) => {
                assert!(m.contains("covered part of the grid is only"), "{m}")
            }
            other => panic!("expected a BadInput, got {:?}", other.map(|o| o.width)),
        }
    }

    /// No frame covering the grid at all fails the group, with its own text.
    #[test]
    fn empty_coverage_fails_the_group() {
        match integrate_on_covered(false, Some((5000.0, 0.0))) {
            Err(IntegrationError::BadInput(m)) => {
                assert!(m.contains("no frame of this group covers the grid"), "{m}")
            }
            other => panic!("expected a BadInput, got {:?}", other.map(|o| o.width)),
        }
    }

    #[test]
    fn a_three_plane_group_integrates_plane_by_plane_with_one_map_set_per_plane() {
        const W: usize = 48;
        const H: usize = 36;
        let levels = [0.1f32, 0.2, 0.3];
        let dir = tempfile::tempdir().unwrap();
        let mut base = Vec::with_capacity(3 * W * H);
        for &lvl in &levels {
            base.extend(std::iter::repeat(lvl).take(W * H));
        }
        let mut frames = Vec::new();
        for i in 0..3u64 {
            let mut data = base.clone();
            add_noise(&mut data, 0.0005, 700 + i); // tiny noise so scale isn't exactly zero
            let path = dir.path().join(format!("rgb{i}.fits"));
            write_fits_f32(&path, W, H, 3, &data, &[]).unwrap();
            let measurement = measure_frame(
                &path,
                &MeasureOptions::for_test(9_000),
                None,
                &AtomicBool::new(false),
            )
            .unwrap();
            frames.push(StackFrame {
                path,
                map: identity_map(),
                measurement,
                weight: weight(1.0, 3),
                exposure_s: 30.0,
                date_obs: None,
                frame_id: 900009,
                registered_path: None,
            });
        }

        let mut integration = IntegrationConfig::default();
        integration.write_rejection_maps = true;
        let normalization = NormalizationConfig::default();
        let input = GroupInput {
            psf_family: false,
            frames: &frames,
            reference: 0,
            width: W,
            height: H,
            channels: 3,
            interpolation: Interpolation::Bilinear,
            clamping: 0.3,
            integration: &integration,
            normalization: &normalization,
            ln: None,
            rej: None,
            second_pass_bitmaps: false,
            coverage_map: false,
            stats_on_covered: false,
            common_stars: None,
        };
        let pool = pool();
        let planes_seen = std::sync::Mutex::new(Vec::new());
        let on_plane = |p: usize, total: usize| planes_seen.lock().unwrap().push((p, total));
        let on_band = nop_band();
        let progress = GroupProgress {
            on_plane: &on_plane,
            engine: EngineProgress {
                on_band: &on_band,
                on_combine: &on_band,
            },
        };
        let out = integrate_group(
            &input,
            &MeasureOptions::for_test(9_000),
            &pool,
            &AtomicBool::new(false),
            &progress,
            io(20_000_000),
        )
        .unwrap();

        assert_eq!(out.data.len(), 3 * W * H);
        for (p, &lvl) in levels.iter().enumerate() {
            let plane = &out.data[p * W * H..(p + 1) * W * H];
            let mean: f32 = plane.iter().sum::<f32>() / plane.len() as f32;
            assert!((mean - lvl).abs() < 0.01, "plane {p} mean {mean} vs {lvl}");
        }
        assert_eq!(out.rejection_low.as_ref().unwrap().len(), 3 * W * H);
        assert_eq!(out.rejection_high.as_ref().unwrap().len(), 3 * W * H);
        assert_eq!(*planes_seen.lock().unwrap(), vec![(0, 3), (1, 3), (2, 3)]);
    }

    /// A group of three identical frames of three planes, the planes' stars drawn where `star_planes` says (24 Moffat
    /// stars, FWHM 4.24 px, beta 4, on a 6x4 grid of a 320x256 plane, background 0.08), integrated; the master and its size.
    fn integrate_three_planes(star_planes: [bool; 3]) -> (GroupOutput, usize, usize) {
        let (w, h) = (320usize, 256usize);
        let grid: Vec<(f64, f64, f64)> = (0..4)
            .flat_map(|j| (0..6).map(move |i| (35.0 + 50.0 * i as f64, 30.0 + 45.0 * j as f64, 0.2)))
            .collect();
        let planes: Vec<Vec<f32>> = (0..3u64)
            .map(|p| {
                let stars: &[(f64, f64, f64)] = if star_planes[p as usize] { &grid } else { &[] };
                let mut d = moffat_stars_field(w, h, stars, GAUSSIAN_FWHM_PER_SIGMA * 1.8, GAIN_BETA, 0.08);
                add_noise(&mut d, 0.002, 31 + p);
                d
            })
            .collect();
        let dir = tempfile::tempdir().unwrap();
        let mut frames = Vec::new();
        for i in 0..3u64 {
            let mut data: Vec<f32> = planes.iter().flatten().copied().collect();
            add_noise(&mut data, 0.0005, 910 + i);
            let path = dir.path().join(format!("osc{i}.fits"));
            write_fits_f32(&path, w, h, 3, &data, &[]).unwrap();
            let measurement = measure_frame(
                &path,
                &MeasureOptions::for_test(9_000),
                None,
                &AtomicBool::new(false),
            )
            .unwrap();
            frames.push(StackFrame {
                path,
                map: identity_map(),
                measurement,
                weight: weight(1.0, 3),
                exposure_s: 30.0,
                date_obs: None,
                frame_id: 900021 + i as i64,
                registered_path: None,
            });
        }
        let integration = IntegrationConfig::default();
        let normalization = NormalizationConfig::default();
        let input = GroupInput {
            psf_family: false,
            frames: &frames,
            reference: 0,
            width: w,
            height: h,
            channels: 3,
            interpolation: Interpolation::Bilinear,
            clamping: 0.3,
            integration: &integration,
            normalization: &normalization,
            ln: None,
            rej: None,
            second_pass_bitmaps: false,
            coverage_map: false,
            stats_on_covered: false,
            common_stars: None,
        };
        let on_plane = nop_plane();
        let on_band = nop_band();
        let progress = GroupProgress {
            on_plane: &on_plane,
            engine: EngineProgress {
                on_band: &on_band,
                on_combine: &on_band,
            },
        };
        let out = integrate_group(
            &input,
            &MeasureOptions::for_test(9_000),
            &pool(),
            &AtomicBool::new(false),
            &progress,
            io(1 << 24),
        )
        .unwrap();
        (out, w, h)
    }

    /// Plan A Task 8 fix wave (owner ruling 2026-10-09, review I-1): a 3-plane master's statistics are the multi-plane
    /// entry's. (One list per frame, Task 11a: the clipped-on-G cross flag the test once also pinned is gone with the
    /// flag; the master reads the list the multi-plane entry reads.)
    #[test]
    fn a_three_plane_masters_statistics_go_through_the_multi_plane_entry() {
        let (out, w, h) = integrate_three_planes([true; 3]);
        let n = w * h;
        let master = |p: usize| &out.data[p * n..(p + 1) * n];
        let multi = measure_planes_diagnosed(
            3,
            w,
            h,
            &MeasureOptions::for_test(9_000),
            None,
            crate::star_measure::PixelNoise::Mixed,
            None,
            None,
            |p| Ok::<_, std::convert::Infallible>(Cow::Borrowed(master(p))),
        )
        .unwrap();
        for p in 0..3 {
            let c = &multi[p].measurement.channel;
            assert_eq!(
                out.stats.master_fwhm_px[p].map(f64::to_bits),
                c.fwhm_px.map(f64::to_bits),
                "plane {p}"
            );
            assert!(c.fwhm_px.is_some(), "plane {p}: the premise, a measured master");
            assert_eq!(
                out.stats.master_eccentricity[p].map(f64::to_bits),
                c.eccentricity.map(f64::to_bits),
                "plane {p}"
            );
        }
    }

    /// Spec 5.6: a master of three planes is measured on its G plane (plane 1): the list is read there and mapped onto
    /// every plane. Stars in G alone give every plane a figure, the same one; stars in R and B alone give none.
    #[test]
    fn an_rgb_master_is_measured_on_its_g_plane() {
        let (g_only, ..) = integrate_three_planes([false, true, false]);
        let (fwhm, ecc) = (&g_only.stats.master_fwhm_px, &g_only.stats.master_eccentricity);
        assert!(fwhm.iter().all(Option::is_some) && ecc.iter().all(Option::is_some), "{fwhm:?} {ecc:?}");
        assert!(fwhm.iter().all(|f| f.map(f64::to_bits) == fwhm[0].map(f64::to_bits)), "one list: {fwhm:?}");
        let (not_g, ..) = integrate_three_planes([true, false, true]);
        assert_eq!(not_g.stats.master_fwhm_px, vec![None; 3], "the R and B stars are not the master's list");
        assert_eq!(not_g.stats.master_eccentricity, vec![None; 3]);
    }

    /// Spec 5.6: a master takes the stacking limit (`measure.max_stars`), as every frame does: the master's figures are
    /// the one path's at that limit on the master plane, and a lower limit moves them.
    #[test]
    fn a_master_takes_the_stacking_limit() {
        let dir = tempfile::tempdir().unwrap();
        let frames = gain_frames(dir.path(), &GainSpec::default());
        let (full, _) = gain_run_with(&frames, None, &MeasureOptions::for_test(9_000));
        let limited = MeasureOptions::for_test(12);
        let (low, _) = gain_run_with(&frames, None, &limited);
        let direct = measure_planes_diagnosed(
            1,
            GAIN_W,
            GAIN_H,
            &limited,
            None,
            crate::star_measure::PixelNoise::Mixed,
            None,
            None,
            |_| Ok::<_, std::convert::Infallible>(Cow::Borrowed(low.data.as_slice())),
        )
        .unwrap()
        .remove(0)
        .measurement
        .channel;
        assert_eq!(low.stats.master_psf_snr[0].to_bits(), direct.psf_snr.to_bits());
        assert_eq!(low.stats.master_fwhm_px[0].map(f64::to_bits), direct.fwhm_px.map(f64::to_bits));
        assert_ne!(
            low.stats.master_psf_snr[0].to_bits(),
            full.stats.master_psf_snr[0].to_bits(),
            "the limit reaches the master: 12 stars against every star"
        );
    }

    /// Spec 5.6: the gain's two images are each measured on their own list, with no width hint. The best sub carries more
    /// single-pixel defects than the field has stars (an un-darked sub): the gain is the paired factor of the two
    /// independent measurements of the crops, bit for bit, and is measured.
    #[test]
    fn the_snr_gain_passes_no_width_hint() {
        let spec = GainSpec { best_hot_pixels: 60, ..GainSpec::default() };
        let dir = tempfile::tempdir().unwrap();
        let frames = gain_frames(dir.path(), &spec);
        let set = vec![Some(gain_set())];
        let (out, log) = gain_run(&frames, Some(&set));
        let integration = IntegrationConfig::default();
        let normalization = NormalizationConfig::default();
        let input = gain_input(&frames, Some(&set), &integration, &normalization);
        let (pool, cancel) = (pool(), AtomicBool::new(false));
        let base = CoveredArea::full(GAIN_W, GAIN_H);
        let best = &frames[GAIN_BEST];
        let (area, sub) = registered_sub_crop(&input, best, &out.data, &base, &pool, &cancel)
            .unwrap()
            .expect("the sub and the master cover the grid");
        assert_eq!(area.present, None, "the premise: both cover their whole rectangle");
        let rect = area.rect;
        let measure = |d: &[f32]| {
            measure_planes_diagnosed(
                1,
                rect.width,
                rect.height,
                &MeasureOptions::for_test(9_000),
                None,
                crate::star_measure::PixelNoise::Mixed,
                None,
                None,
                |_| Ok::<_, std::convert::Infallible>(Cow::Borrowed(d)),
            )
            .unwrap()
            .remove(0)
            .measurement
        };
        let master_crop = crate::stacking::crop::crop_plane(&out.data, GAIN_W, rect);
        let (m, s, _) = paired_common_snr(&gain_set(), rect, &measure(&master_crop), &measure(&sub[0]), 0, best.frame_id)
            .expect("the stars pair");
        assert!(out.stats.snr_gain[0] > 0.0, "{log}");
        assert_eq!(out.stats.snr_gain[0].to_bits(), (m / s).sqrt().to_bits());
    }

    /// Athenaeum issue #58: a best sub with four single-pixel defects per star (the master rejects them, the sub's registered
    /// read keeps them) still pairs the set's stars, and its gain is the clean sub's within 5 %.
    #[test]
    fn a_best_sub_full_of_defects_keeps_the_clean_gain() {
        let set = vec![Some(gain_set())];
        let run = |best_hot_pixels: usize| {
            let dir = tempfile::tempdir().unwrap();
            gain_run(&gain_frames(dir.path(), &GainSpec { best_hot_pixels, ..GainSpec::default() }), Some(&set))
        };
        let ((clean, _), (full, log)) = (run(0), run(4 * gain_set().len()));
        assert!(paired_of(&log) >= SNR_GAIN_MIN_STARS, "{log}");
        let (a, b) = (clean.stats.snr_gain[0], full.stats.snr_gain[0]);
        assert!(a > 0.0 && (b / a - 1.0).abs() < 0.05, "gain {a} of the clean sub, {b} with the defects\n{}", measured_lines(&log));
    }

    /// Athenaeum issue #58: an undersampled field (stars Measure reads at 2.5 to 3 px) pairs the set's stars, and its gain is the
    /// well-sampled field's within 5 %: the frames, their weights and their noise are the same, and a gain in signal-to-noise
    /// over one set of stars does not read how wide the stars are.
    #[test]
    fn an_undersampled_field_pairs_and_keeps_its_gain() {
        let set = vec![Some(gain_set())];
        let run = |field_width: f64| {
            let dir = tempfile::tempdir().unwrap();
            let frames = gain_frames(dir.path(), &GainSpec { field_width, ..GainSpec::default() });
            let (out, log) = gain_run(&frames, Some(&set));
            (frames[GAIN_BEST].measurement.channels[0].fwhm_px.expect("Measure reads the sub"), out.stats.snr_gain[0], log)
        };
        let ((_, wide, _), (own, narrow, log)) = (run(1.0), run(0.6));
        assert!(own > 2.5 && own < 3.0, "undersampled: Measure reads {own}");
        assert!(paired_of(&log) >= SNR_GAIN_MIN_STARS, "{log}");
        assert!(wide > 0.0 && (narrow / wide - 1.0).abs() < 0.05, "gain {wide} at 4.2 px, {narrow} at {own}\n{}", measured_lines(&log));
    }

    /// `SNR_GAIN_VERSION` is 5, and a gain measured now says so.
    #[test]
    fn snr_gain_version_is_5() {
        assert_eq!(SNR_GAIN_VERSION, 5);
        let dir = tempfile::tempdir().unwrap();
        let frames = gain_frames(dir.path(), &GainSpec::default());
        let (out, _) = gain_run(&frames, Some(&[Some(gain_set())]));
        assert_eq!(out.stats.snr_gain_version, 5);
    }

    /// Controller ruling 1 (spec 5.4): the gain reads weight-1 voters only. A side whose list is not whole has a rest
    /// fit at a set position, and that fit is not read; the same fit on a whole list is.
    #[test]
    fn the_gain_reads_weight_one_voters_only() {
        let stars: Vec<(f64, f64, f64)> = gain_set().iter().map(|&(x, y)| (x, y, 0.25)).collect();
        let mut data = moffat_stars_field(GAIN_W, GAIN_H, &stars, GAUSSIAN_FWHM_PER_SIGMA * 1.8, GAIN_BETA, 0.08);
        add_noise(&mut data, 0.01, 4245);
        let mut base = measure_planes_diagnosed(
            1,
            GAIN_W,
            GAIN_H,
            &MeasureOptions::for_test(9_000),
            None,
            crate::star_measure::PixelNoise::Mixed,
            None,
            None,
            |_| Ok::<_, std::convert::Infallible>(Cow::Borrowed(data.as_slice())),
        )
        .unwrap()
        .remove(0)
        .measurement;
        assert!(base.channel.whole && base.fits.len() == 30);
        let voters = base.fits.iter().filter(|f| f.flags.contains(crate::star_measure::StarFlags::VOTER)).count();
        assert!(voters >= 26, "premise: a field of voters, {voters}");
        // The list binds: its first four voters are rest fits (no block bit).
        for f in base.fits.iter_mut().filter(|f| f.flags.contains(crate::star_measure::StarFlags::VOTER)).take(4) {
            f.flags = crate::star_measure::StarFlags(f.flags.0 & !crate::star_measure::StarFlags::BLOCK.0);
        }
        let bound = {
            let mut p = base.clone();
            p.channel.whole = false;
            p
        };
        let rect = crate::stacking::crop::CropRect::full(GAIN_W, GAIN_H);
        let (_, _, whole_n) = paired_common_snr(&gain_set(), rect, &base, &base, 0, 7).expect("30 stars pair");
        let (_, _, bound_n) = paired_common_snr(&gain_set(), rect, &bound, &bound, 0, 7).expect("the block's stars pair");
        assert_eq!(whole_n, voters, "a whole list reads every voter");
        assert_eq!(bound_n, voters - 4, "a list that binds reads its block");
        let (_, n) = common_psf_snr(&bound.fits, &gain_set(), (0, 0), bound.channel.noise, bound.channel.fwhm_px.unwrap(), false)
            .expect("the block's stars");
        assert_eq!(n, voters - 4, "the master's common PSF SNR reads the same rule");
    }

    /// Controller ruling 2: a pair with a side that is not measured is not measured (no width is invented for it).
    #[test]
    fn a_pair_with_a_side_not_measured_is_not_measured() {
        let stars: Vec<(f64, f64, f64)> = gain_set().iter().map(|&(x, y)| (x, y, 0.25)).collect();
        let mut data = moffat_stars_field(GAIN_W, GAIN_H, &stars, GAUSSIAN_FWHM_PER_SIGMA * 1.8, GAIN_BETA, 0.08);
        add_noise(&mut data, 0.01, 4246);
        let base = measure_planes_diagnosed(
            1,
            GAIN_W,
            GAIN_H,
            &MeasureOptions::for_test(9_000),
            None,
            crate::star_measure::PixelNoise::Mixed,
            None,
            None,
            |_| Ok::<_, std::convert::Infallible>(Cow::Borrowed(data.as_slice())),
        )
        .unwrap()
        .remove(0)
        .measurement;
        let mut absent = base.clone();
        absent.channel.fwhm_px = None;
        let rect = crate::stacking::crop::CropRect::full(GAIN_W, GAIN_H);
        for (m, s) in [(&absent, &base), (&base, &absent)] {
            assert_eq!(paired_common_snr(&gain_set(), rect, m, s, 0, 7).unwrap_err(), PairFault::NotMeasured);
        }
        assert!(paired_common_snr(&gain_set(), rect, &base, &base, 0, 7).is_ok());
    }

    /// Controller ruling 2, end to end: a best sub whose crop is not measured (its stars clipped flat just above the sky,
    /// so no star votes) stores a gain of 0.0 and warns "not measured" (the `WARN` names the reason; nothing about a
    /// c stand-in is logged for a pair that is not read).
    #[test]
    fn a_best_sub_that_is_not_measured_stores_a_zero_gain_and_warns() {
        let spec = GainSpec { best_ceiling: Some(0.085), ..GainSpec::default() };
        let dir = tempfile::tempdir().unwrap();
        let frames = gain_frames(dir.path(), &spec);
        let set = vec![Some(gain_set())];
        let (out, log) = gain_run(&frames, Some(&set));
        assert_eq!(out.stats.snr_gain, vec![0.0], "{log}");
        let line = log
            .lines()
            .find(|l| l.contains("snr_gain not measured"))
            .unwrap_or_else(|| panic!("no line: {log}"));
        assert!(line.contains("WARN") && line.contains("reason=\"not measured\""), "{line}");
        assert!(!log.contains("c_stand_in"), "{log}");
    }

    /// Controller ruling 3: a master's figures are explicit. A document stored with numbers still reads, and a figure
    /// that is absent is `null`.
    #[test]
    fn a_masters_figures_are_explicit_and_an_old_document_reads() {
        let dir = tempfile::tempdir().unwrap();
        let frames = gain_frames(dir.path(), &GainSpec::default());
        let (out, _) = gain_run(&frames, None);
        let mut v = serde_json::to_value(&out.stats).unwrap();
        v["masterFwhmPx"] = serde_json::json!([3.5]);
        v["masterEccentricity"] = serde_json::json!([null]);
        let back: GroupStats = serde_json::from_value(v).unwrap();
        assert_eq!(back.master_fwhm_px, vec![Some(3.5)]);
        assert_eq!(back.master_eccentricity, vec![None]);
        let text = serde_json::to_string(&back).unwrap();
        assert!(text.contains("\"masterEccentricity\":[null]"), "{text}");
    }

    /// M3 Task 2, brief tests (g) + (h): `integrate_group` with a real
    /// `RejBitmapSet` writes bitmaps whose total rejected-bit count matches
    /// the engine's own raw `rejected_per_frame` (obtained from a second,
    /// bitmap-less `integrate_planes` call on the same fixture — the sink's
    /// presence never changes what gets rejected, engine.rs's own sink test
    /// pins that directly), and `output_pairs` has the shape/contract
    /// `stats::output_pair` documents: one entry per channel, one per
    /// included frame, the reference frame's own pair `(scale 1, offset 0)`
    /// under the default `AdditiveWithScaling` output mode.
    #[test]
    fn integrate_group_writes_rejection_bitmaps_matching_the_engines_rejected_count_and_output_pairs(
    ) {
        const W: usize = 32;
        const H: usize = 24;
        let dir = tempfile::tempdir().unwrap();
        let hot_idx = 3usize;
        let paths: Vec<_> = (0..4)
            .map(|i| {
                let mut d = vec![0.1f32; W * H];
                add_noise(&mut d, 0.0005, 2000 + i as u64);
                if i == hot_idx {
                    d[5 * W + 7] = 0.9;
                }
                let p = dir.path().join(format!("f{i}.fits"));
                write_fits_f32(&p, W, H, 1, &d, &[]).unwrap();
                p
            })
            .collect();
        let measurements: Vec<_> = paths
            .iter()
            .map(|p| {
                measure_frame(p, &MeasureOptions::for_test(9_000), None, &AtomicBool::new(false)).unwrap()
            })
            .collect();
        let frames: Vec<StackFrame> = paths
            .iter()
            .cloned()
            .zip(measurements.iter().cloned())
            .map(|(path, measurement)| StackFrame {
                path,
                map: identity_map(),
                measurement,
                weight: weight(1.0, 1),
                exposure_s: 60.0,
                date_obs: None,
                frame_id: 900010,
                registered_path: None,
            })
            .collect();

        let mut integration = IntegrationConfig::default();
        integration.rejection = RejectionChoice::SigmaClip {
            sigma_low: 3.0,
            sigma_high: 1.0,
        };
        let normalization = NormalizationConfig::default();
        let pool = pool();
        let on_plane = nop_plane();
        let on_band = nop_band();
        let progress = GroupProgress {
            on_plane: &on_plane,
            engine: EngineProgress {
                on_band: &on_band,
                on_combine: &on_band,
            },
        };

        let input_plain = GroupInput {

            psf_family: false,
            frames: &frames,
            reference: 0,
            width: W,
            height: H,
            channels: 1,
            interpolation: Interpolation::Bilinear,
            clamping: 0.3,
            integration: &integration,
            normalization: &normalization,
            ln: None,
            rej: None,
            second_pass_bitmaps: false,
            coverage_map: false,
            stats_on_covered: false,
            common_stars: None,
        };

        // The engine's own raw rejected count, from a bitmap-less
        // `integrate_planes` call directly (bypassing `integrate_group`'s
        // `GroupStats` fractions, which don't expose raw counts).
        let recipe = IntegrationRecipe {
            combination: integration.combination,
            rejection: integration.rejection.resolve(4),
        };
        let (raw_outputs, _) = integrate_planes(
            &input_plain,
            &[0, 1, 2, 3],
            &[vec![1.0], vec![1.0], vec![1.0], vec![1.0]],
            normalization.output,
            normalization.rejection,
            false,
            None,
            None,
            None,
            &Vec::new(),
            recipe,
            false,
            CoverageOptions::default(),
            &pool,
            &AtomicBool::new(false),
            &progress,
            io(20_000_000),
        )
        .unwrap();
        let expected_rejected: u64 = raw_outputs
            .iter()
            .map(|o| o.rejected_per_frame.iter().sum::<u64>())
            .sum();
        assert!(
            expected_rejected > 0,
            "the hot pixel must actually be rejected for this test to be meaningful"
        );

        let rej_dir = dir.path().join("rej");
        let stems: Vec<String> = (0..4).map(|i| format!("f{i}")).collect();
        let set = RejBitmapSet::create(&rej_dir, &stems, W, H, 1).unwrap();

        let input = GroupInput {

            psf_family: false,
            rej: Some(&set),
            ..input_plain
        };
        let out = integrate_group(
            &input,
            &MeasureOptions::for_test(9_000),
            &pool,
            &AtomicBool::new(false),
            &progress,
            io(20_000_000),
        )
        .unwrap();
        assert_eq!(out.included, vec![0, 1, 2, 3]);

        // (h) output_pairs shape + the reference frame's own identity pair.
        assert_eq!(out.output_pairs.len(), 1, "one entry per channel");
        assert_eq!(out.output_pairs[0].len(), out.included.len());
        let ref_pos = out
            .included
            .iter()
            .position(|&i| i == input.reference)
            .unwrap();
        let ref_pair = out.output_pairs[0][ref_pos];
        assert_eq!(
            ref_pair.scale, 1.0,
            "AdditiveWithScaling: the reference frame's own pair is (scale 1, offset 0)"
        );
        assert_eq!(ref_pair.offset, 0.0);

        // (g) total bits set across every frame's bitmap equals the raw
        // engine rejected count above.
        let mut total_bits = 0u64;
        for i in 0..4 {
            let bm = RejBitmap::read(set.path(i), W, H, 1).unwrap();
            for y in 0..H {
                for x in 0..W {
                    if bm.is_rejected(0, x, y) {
                        total_bits += 1;
                    }
                }
            }
        }
        assert_eq!(total_bits, expected_rejected);
    }

    /// M3 Task 2, brief test (i): a rejection-bitmap set sized for the
    /// wrong frame count is refused before any pixel work runs.
    #[test]
    fn integrate_group_refuses_a_rej_set_with_the_wrong_frame_count() {
        const W: usize = 24;
        const H: usize = 16;
        let dir = tempfile::tempdir().unwrap();
        let paths: Vec<_> = (0..4)
            .map(|i| {
                let mut d = vec![0.1f32; W * H];
                add_noise(&mut d, 0.001, 3000 + i as u64);
                let p = dir.path().join(format!("g{i}.fits"));
                write_fits_f32(&p, W, H, 1, &d, &[]).unwrap();
                p
            })
            .collect();
        let measurements: Vec<_> = paths
            .iter()
            .map(|p| {
                measure_frame(p, &MeasureOptions::for_test(9_000), None, &AtomicBool::new(false)).unwrap()
            })
            .collect();
        let frames: Vec<StackFrame> = paths
            .iter()
            .cloned()
            .zip(measurements.iter().cloned())
            .map(|(path, measurement)| StackFrame {
                path,
                map: identity_map(),
                measurement,
                weight: weight(1.0, 1),
                exposure_s: 60.0,
                date_obs: None,
                frame_id: 900011,
                registered_path: None,
            })
            .collect();
        let integration = IntegrationConfig::default();
        let normalization = NormalizationConfig::default();

        let rej_dir = dir.path().join("rej");
        // Wrong frame count on purpose: 3 stems for a 4-frame, no-drop group.
        let stems: Vec<String> = (0..3).map(|i| format!("g{i}")).collect();
        let set = RejBitmapSet::create(&rej_dir, &stems, W, H, 1).unwrap();

        let input = GroupInput {

            psf_family: false,
            frames: &frames,
            reference: 0,
            width: W,
            height: H,
            channels: 1,
            interpolation: Interpolation::Bilinear,
            clamping: 0.3,
            integration: &integration,
            normalization: &normalization,
            ln: None,
            rej: Some(&set),
            second_pass_bitmaps: false,
            coverage_map: false,
            stats_on_covered: false,
            common_stars: None,
        };
        let pool = pool();
        let on_plane = nop_plane();
        let on_band = nop_band();
        let progress = GroupProgress {
            on_plane: &on_plane,
            engine: EngineProgress {
                on_band: &on_band,
                on_combine: &on_band,
            },
        };
        let err = integrate_group(
            &input,
            &MeasureOptions::for_test(9_000),
            &pool,
            &AtomicBool::new(false),
            &progress,
            io(20_000_000),
        )
        .unwrap_err();
        match err {
            IntegrationError::BadInput(msg) => {
                assert!(msg.contains('3') && msg.contains('4'), "{msg}");
            }
            other => panic!("expected BadInput, got {other:?}"),
        }

        // Fix round 1, I2: right frame count (4), wrong geometry — a stale
        // set from a differently-sized group must be refused just as
        // loudly, before any pixel work runs.
        let geom_dir = dir.path().join("rej-geom");
        let stems4: Vec<String> = (0..4).map(|i| format!("g{i}")).collect();
        let wrong_geom_set = RejBitmapSet::create(&geom_dir, &stems4, W / 2, H, 1).unwrap();
        let geom_input = GroupInput {
            psf_family: false,
            rej: Some(&wrong_geom_set),
            ..input
        };
        let err = integrate_group(
            &geom_input,
            &MeasureOptions::for_test(9_000),
            &pool,
            &AtomicBool::new(false),
            &progress,
            io(20_000_000),
        )
        .unwrap_err();
        match err {
            IntegrationError::BadInput(msg) => {
                assert!(msg.contains("geometry"), "{msg}");
            }
            other => panic!("expected BadInput, got {other:?}"),
        }
    }

    // ── M4c Task 3: the large-scale second pass ─────────────────────────

    /// `large_scale_passes` is the ONE expression of "does this group
    /// integrate twice" — `stacking::run` reads it too, for the Integrate
    /// stage's progress space.
    #[test]
    fn large_scale_passes_needs_both_the_flag_and_a_bitmap_set() {
        let mut cfg = IntegrationConfig::default();
        assert_eq!(large_scale_passes(&cfg, false), 1);
        assert_eq!(large_scale_passes(&cfg, true), 1, "off by default");
        cfg.large_scale.enabled = true;
        assert_eq!(
            large_scale_passes(&cfg, false),
            1,
            "no bitmaps to derive structures from → no second pass"
        );
        assert_eq!(large_scale_passes(&cfg, true), 2);
    }

    /// M4c Task 3 (ruling R-M4c-4) end to end through `integrate_group`: one
    /// frame of six carries a 5-px band at 6x the background with a 2-px
    /// SHOULDER on each side that the per-pixel test cannot see (the
    /// shoulder deviates 20 %, the percentile clip's high threshold is
    /// 50 %) — exactly the residual a real trail's faint edges leave.
    ///
    /// Without large-scale rejection the master keeps 1/6 of that shoulder;
    /// with it on, the band's own rejected rows survive the filter, the
    /// disc dilation by 2 px covers the shoulders, and the second pass
    /// forces them out — the master's shoulder rows come out at the other
    /// five frames' own level. Every `.rejl` sibling is written, and the
    /// pixels the forced set never touched stay BIT-identical between the
    /// two runs.
    #[test]
    fn large_scale_rejection_removes_a_bands_shoulder_that_the_per_pixel_test_misses() {
        const W: usize = 64;
        const H: usize = 64;
        const BASE: f32 = 0.1;
        const CORE: std::ops::Range<usize> = 28..33;
        const SHOULDER_LOW: std::ops::Range<usize> = 26..28;
        const SHOULDER_HIGH: std::ops::Range<usize> = 33..35;
        let dir = tempfile::tempdir().unwrap();
        let trail_idx = 3usize;
        // Fix round 1 (ruling R-T3-1): one frame ALSO carries a lone hot
        // pixel far from the trail — the per-pixel test rejects it in both
        // passes, the large-scale filter erases it as speckle, so it is
        // exactly the sample that separates "the forced set" from "the set
        // the master was built with".
        let hot_idx = 1usize;
        let (hot_x, hot_y) = (10usize, 50usize);
        let paths: Vec<_> = (0..6)
            .map(|i| {
                let mut d = vec![BASE; W * H];
                if i == trail_idx {
                    for y in CORE {
                        for x in 0..W {
                            d[y * W + x] = 0.6;
                        }
                    }
                    for y in SHOULDER_LOW.chain(SHOULDER_HIGH) {
                        for x in 0..W {
                            d[y * W + x] = 0.12;
                        }
                    }
                }
                if i == hot_idx {
                    d[hot_y * W + hot_x] = 0.9;
                }
                add_noise(&mut d, 0.0005, 7000 + i as u64);
                let p = dir.path().join(format!("t{i}.fits"));
                write_fits_f32(&p, W, H, 1, &d, &[]).unwrap();
                p
            })
            .collect();
        let frames: Vec<StackFrame> = paths
            .iter()
            .map(|p| StackFrame {
                path: p.clone(),
                map: identity_map(),
                measurement: measure_frame(
                    p,
                    &MeasureOptions::for_test(9_000),
                    None,
                    &AtomicBool::new(false),
                )
                .unwrap(),
                weight: weight(1.0, 1),
                exposure_s: 60.0,
                date_obs: None,
                frame_id: 900012,
                registered_path: None,
            })
            .collect();

        let mut integration = IntegrationConfig::default();
        // 50 % high threshold: the 0.6 core (500 %) is rejected, the 0.12
        // shoulder (20 %) is not.
        integration.rejection = RejectionChoice::PercentileClip {
            low: 0.2,
            high: 0.5,
        };
        let normalization = NormalizationConfig::default();
        let pool = pool();
        let on_plane = nop_plane();
        let on_band = nop_band();
        let progress = GroupProgress {
            on_plane: &on_plane,
            engine: EngineProgress {
                on_band: &on_band,
                on_combine: &on_band,
            },
        };
        let input_off = GroupInput {
            psf_family: false,
            frames: &frames,
            reference: 0,
            width: W,
            height: H,
            channels: 1,
            interpolation: Interpolation::Bilinear,
            clamping: 0.3,
            integration: &integration,
            normalization: &normalization,
            ln: None,
            rej: None,
            second_pass_bitmaps: false,
            coverage_map: false,
            stats_on_covered: false,
            common_stars: None,
        };

        let off = integrate_group(
            &input_off,
            &MeasureOptions::for_test(9_000),
            &pool,
            &AtomicBool::new(false),
            &progress,
            io(20_000_000),
        )
        .unwrap();
        assert_eq!(off.included.len(), 6);
        assert_eq!(
            off.stats.large_scale_rejected_fraction, None,
            "large-scale rejection is off for this run"
        );

        let mut integration_on = integration.clone();
        integration_on.large_scale = LargeScaleRejection {
            enabled: true,
            protected_layers: 2,
            growth: 2,
        };
        let rej_dir = dir.path().join("rej");
        let stems: Vec<String> = (0..6).map(|i| format!("t{i}")).collect();
        let set = RejBitmapSet::create(&rej_dir, &stems, W, H, 1).unwrap();
        let input_on = GroupInput {
            psf_family: false,
            integration: &integration_on,
            rej: Some(&set),
            // This pin reads the second pass's own set, which is what a
            // drizzle-consuming run asks for.
            second_pass_bitmaps: true,
            ..input_off
        };
        let on = integrate_group(
            &input_on,
            &MeasureOptions::for_test(9_000),
            &pool,
            &AtomicBool::new(false),
            &progress,
            io(20_000_000),
        )
        .unwrap();

        // Every included frame got a `.rejl` sibling, and only the trail
        // frame's own carries bits (the others' speckle is erased).
        for k in 0..6 {
            let path = set.processed_path(k);
            assert!(path.exists(), "missing processed sibling: {path:?}");
            let bm = RejBitmap::read(&path, W, H, 1).unwrap();
            let bits = bm.count();
            if k == trail_idx {
                assert!(
                    bits > 0,
                    "the trail frame's processed bitmap must carry bits"
                );
            } else {
                assert_eq!(
                    bits, 0,
                    "frame {k}'s speckle must be erased, got {bits} bits"
                );
            }
        }

        let forced = on
            .stats
            .large_scale_rejected_fraction
            .expect("the second pass ran");
        // 9 rows (5 core + 2 + 2 shoulder) x 64 px of one frame in six.
        let expected = 9.0 * W as f64 / (6.0 * W as f64 * H as f64);
        assert!(
            (forced - expected).abs() < 1e-9,
            "forced fraction {forced} != {expected}"
        );

        // Fix round 1 (ruling R-T3-1): the SECOND pass writes a bitmap set
        // of its own, and those bits are the master's real rejected set —
        // the forced structures PLUS what pass 2's own algorithm rejected,
        // which is what drizzle has to read. Checked three ways: it is a
        // superset of the forced set, it carries the lone hot pixel the
        // filter erased (so it is a STRICT superset — the distinction the
        // ruling exists for), and every frame's own bit count matches the
        // rejection `GroupStats` reports for that frame.
        assert!(on.second_pass_rej_ok, "the second pass wrote its own set");
        let mut second_total = 0u64;
        for k in 0..6 {
            let path = set.second_pass_path(k);
            assert!(path.exists(), "missing second-pass bitmap: {path:?}");
            let second = RejBitmap::read(&path, W, H, 1).unwrap();
            let processed = RejBitmap::read(&set.processed_path(k), W, H, 1).unwrap();
            for y in 0..H {
                for x in 0..W {
                    if processed.is_rejected(0, x, y) {
                        assert!(
                            second.is_rejected(0, x, y),
                            "frame {k} ({x}, {y}): a forced sample must be recorded as rejected"
                        );
                    }
                }
            }
            if k == hot_idx {
                assert!(
                    second.is_rejected(0, hot_x, hot_y),
                    "the hot pixel is an ALGORITHM rejection of the second pass and must be recorded"
                );
                assert!(
                    !processed.is_rejected(0, hot_x, hot_y),
                    "…and the filter erased it, which is why the two sets differ"
                );
            }
            // `rejected_fraction_per_frame` is that frame's rejected
            // samples over its own samples; every sample here is finite
            // (identity maps, one plane), so the denominator is `W · H`.
            let reported =
                (on.stats.rejected_fraction_per_frame[k] * (W * H) as f64).round() as u64;
            assert_eq!(
                second.count(),
                reported,
                "frame {k}: {} recorded bits against {reported} rejected samples in the stats",
                second.count()
            );
            second_total += second.count();
        }
        let forced_total = (forced * (6 * W * H) as f64).round() as u64;
        assert!(
            second_total > forced_total,
            "the second pass's set ({second_total} bits) must be a STRICT superset of the \
             forced set ({forced_total} bits)"
        );

        let row_mean = |data: &[f32], y: usize| -> f64 {
            data[y * W..(y + 1) * W]
                .iter()
                .map(|&v| v as f64)
                .sum::<f64>()
                / W as f64
        };
        let control = row_mean(&off.data, 5);
        for y in SHOULDER_LOW.chain(SHOULDER_HIGH) {
            let without = row_mean(&off.data, y);
            let with = row_mean(&on.data, y);
            assert!(
                (without - control) / control > 0.02,
                "row {y}: without large-scale rejection the shoulder must stay HIGH: \
                 {without} vs control {control}"
            );
            assert!(
                ((with - control) / control).abs() < 0.005,
                "row {y}: with large-scale rejection the shoulder must match the other frames: \
                 {with} vs control {control}"
            );
        }
        // The core rows were rejected per-pixel either way.
        for y in CORE {
            let without = row_mean(&off.data, y);
            let with = row_mean(&on.data, y);
            assert!(
                ((with - without) / control).abs() < 0.005,
                "row {y}: the core is rejected either way: {with} vs {without}"
            );
        }
        // Nothing outside the forced band moved at all.
        for y in 0..H {
            if (24..37).contains(&y) {
                continue;
            }
            for x in 0..W {
                assert_eq!(
                    on.data[y * W + x].to_bits(),
                    off.data[y * W + x].to_bits(),
                    "pixel ({x}, {y}) moved outside the forced band"
                );
            }
        }
    }
}
