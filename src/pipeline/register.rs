//! The `register` stage: every frame onto one reference, then the reweigh.
//!
//! This mirrors Athenaeum's Register stage (`register_group_pass`, then `reweigh_groups`) for one group, without the
//! catalog, the two-pass reference pick, the plate-solve seed and the project grid. The reference is a file the user
//! names (a frame of the stack, or any calibrated FITS) or the best-weighted frame ([`ReferenceChoice`]). Each
//! included frame's stars are read from its star list, Measure's `.p0.athf` (a mono frame and an OSC frame alike; no
//! detection runs here) and aligned onto the reference's; the reference itself, when it is one of the frames, gets
//! the identity. A reference outside the stack has no list there: it is measured on the fly with the stack's Measure
//! options and the mosaic rule, its list used as any frame's and written nowhere.
//!
//! Products, under `<work>/register/`:
//! - `transforms.json`: one row per frame, with its map ([`TransformsReport`]);
//! - `weights.json`: the weights the stage reweighed to ([`WeightsReport`], see [`current_weights`](crate::pipeline::current_weights));
//! - with `write_registered`, `registered/<stem>.fits`: every registered frame resampled into the reference's grid
//!   (NaN outside its coverage) by the warp Athenaeum stacks with.
//!
//! A named reference that the selection left out is kept in the stack with a warning (a manual pin, as in Athenaeum's
//! stage 4) and stays under the weight floor; an auto pick is neither. A registered file carries starloom's own cards
//! (`SLM_VER`, `SLM_CFG`, `SLM_PLV`, `SLM_REF`) and none of its source's `ATH_*` or checksum cards.
//!
//! A frame that fails to register is excluded when `selection.exclude_on_registration_failure` is set (its row says
//! why) and refuses the run otherwise, as Athenaeum's run does. A frame that Measure's selection left out is not
//! registered; its row says so, and a later command that includes it under another config asks for this command
//! again. Everything that decodes a pixel runs on the context's pool.

use std::path::{Path, PathBuf};

use anyhow::{anyhow, bail, Context, Result};
use astroimage::header::{header_key_map, header_text, read_frame_facts, FrameFacts};

use crate::fits_writer::{write_fits_f32_streaming_with, Card, CardValue, Durability, FitsWriteError};
use crate::geometry::header_pixel_scale_arcsec;
use crate::integration::plane_reader::{EmptyBorder, PlaneReader};
use crate::pipeline::calibrate::{card_from_kv, encode_ident, file_name_of};
use crate::pipeline::cards::card_with_optional_comment;
use crate::pipeline::formats::{
    commit_stage, part_path, Entry, MeasureFrame, MeasureReport, TransformFrame, TransformsReport, WeightsReport, NOT_REGISTERED,
    REGISTRATION_FAILED, TRANSFORMS_FILE, WEIGHTS_FILE,
};
use crate::pipeline::measure::fan_out;
use crate::pipeline::versions::recorded_versions;
use crate::pipeline::weights::{keep_named_reference, subset_measure, weigh};
use crate::pipeline::measure::{athf_in, measure_outside_the_stack};
use crate::pipeline::{common_cards, config_hash, frame_stem, finish, same_file, source_facts, warn_user, Ctx, FrameMap, Manifest, Stage, SLM_CFG, SLM_PLV, SLM_VER};
use crate::resample::{warp_rows, Plane};
use crate::stacking::config::AlgorithmConfig;
use crate::stacking::fits_artifact::{read_fits, FitsArtifact};
use crate::stacking::psf_signal::StarFit;
use crate::stacking::register::align::{model_name, Alignment, SeedPolicy, MIN_INLIERS};
use crate::stacking::register::detect::stars_from_fits;
use crate::stacking::register::frame::{
    detect_frame_stars, identity_registration, reference_stars, register_detected, FrameRegistration, ReferenceStars,
};
use crate::stacking::register::wcs_seed::ratio_wants_seed;
use crate::stacking::register::{low_inlier_frames, scale_gate_for, scale_ratio_for};
use crate::stacking::measure::FrameMeasurement;
use crate::stacking::reference::{reference_ranking, settle_reference, Placement, ReferenceOrder, ReferencePass};
use crate::stacking::weights::{defers_weight_gate, star_count_ranks, FrameWeight, NoReference};

/// The stage's folder under the working folder.
pub const REGISTER_DIR: &str = "register";
/// The folder of the registered frames, under [`REGISTER_DIR`].
pub const REGISTERED_DIR: &str = "registered";
/// The card naming the reference a registered frame was resampled onto.
pub const SLM_REF: &str = "SLM_REF";

/// Planes of one reference-geometry channel resident while a worker registers a mono frame (Athenaeum's
/// `REGISTER_PLANES_RESIDENT`, measured there).
const REGISTER_PLANES_RESIDENT: u64 = 4;
/// The same for a three-plane frame (`REGISTER_PLANES_RESIDENT_OSC`).
const REGISTER_PLANES_RESIDENT_OSC: u64 = 6;

/// What a frame is registered onto.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReferenceChoice {
    /// A calibrated plain-FITS file the user names: one of the frames, or any other file (which then supplies the
    /// stars and the grid only, and no frame gets the identity).
    File(PathBuf),
    /// The best-weighted frame among those the selection includes and the Measure-time weight floor leaves in
    /// (`best_by_weight`, ties by star count), picked from the weights `register` computes under its config; when half of
    /// the others or fewer register on it, a frame on which the most do ([`settle_reference`]).
    Auto,
}

/// What `register` leaves, as the stages after it read it.
#[derive(Debug, Clone, PartialEq)]
pub struct RegisterReport {
    /// Where every frame went (`transforms.json`).
    pub transforms: TransformsReport,
    /// The weights the stage reweighed to (`weights.json`).
    pub weights: WeightsReport,
    /// The registered frames written, in frame order; empty unless `write_registered` was set.
    pub registered: Vec<PathBuf>,
}

impl RegisterReport {
    /// Reads the products of a `register` run from the working folder `work_dir`: `register/transforms.json`,
    /// `register/weights.json`, and the registered frames (the `.fits` products of the Register manifest entry, in the
    /// order the entry lists them, which is frame order). A folder with no Register entry is an error.
    pub fn read(work_dir: &Path) -> Result<RegisterReport> {
        let dir = register_dir(work_dir);
        let transforms = TransformsReport::read(&dir.join(TRANSFORMS_FILE))?;
        let weights = WeightsReport::read(&dir.join(WEIGHTS_FILE))?;
        let manifest = Manifest::load(work_dir)?;
        let entry = manifest
            .entry(Stage::Register)
            .ok_or_else(|| anyhow!("{} has no register entry in its manifest; run `starloom register`", work_dir.display()))?;
        let registered: Vec<PathBuf> = entry.products.iter().filter(|p| p.extension().is_some_and(|e| e == "fits")).cloned().collect();
        Ok(RegisterReport { transforms, weights, registered })
    }
}

/// The stage's folder: `<work>/register`.
pub fn register_dir(work_dir: &Path) -> PathBuf {
    work_dir.join(REGISTER_DIR)
}

/// Where `register --write-registered` leaves the registered copy of `frame`: `<work>/register/registered/<stem>.fits`.
pub fn registered_path(work_dir: &Path, frame: &Path) -> PathBuf {
    register_dir(work_dir).join(REGISTERED_DIR).join(format!("{}.fits", frame_stem(frame)))
}

// ---------------------------------------------------------------------------------------------------------------
// The reference
// ---------------------------------------------------------------------------------------------------------------

/// Whether a frame's own star list can register frames: at least [`MIN_INLIERS`] stars after registration's own cuts
/// (`stars_from_fits`, as `detect_frame_stars` takes them), for any frame, measured or not (Athenaeum issue #38, Codex r2:
/// a reference whose list is too short refuses every other frame). A missing or unreadable list is logged by
/// [`frame_list`] and is no usable list.
fn usable_list(fits_root: &Path, file: &Path, cfg: &AlgorithmConfig) -> bool {
    match frame_list(fits_root, file, None) {
        Ok(list) => {
            let usable = stars_from_fits(&list.fits, list.whole, &cfg.registration.detection, cfg.registration.max_stars).len();
            if usable < MIN_INLIERS {
                tracing::warn!(path = %file.display(), count = usable, "register: too few usable stars after cuts; the frame is no reference candidate");
            }
            usable >= MIN_INLIERS
        }
        Err(_) => false,
    }
}

/// The frames the automatic reference may be, in the orders they are tried ([`reference_ranking`], the one rule of the
/// command and of Athenaeum's run), and the frames that could register: included, with a usable star list (`usable`, [`usable_list`],
/// asked once for every included frame, measured or not, whether or not the Measure-time floor is above it). When no
/// frame can be the reference the refusal names the first step that left none ([`NoReference`], the wording core's run
/// uses). Never stored, so a frame that drops out (an unusable list) cannot leave the others behind a preference it set.
fn rank_auto(frames: &[MeasureFrame], psf_family: bool, usable: &dyn Fn(usize) -> bool) -> Result<(ReferenceOrder, Vec<bool>)> {
    let zero = FrameWeight { channels: Vec::new(), normalized: Vec::new(), mean: 0.0, normalized_mean: 0.0, missing: None };
    let none = FrameMeasurement { width: 0, height: 0, channels: Vec::new(), duration_ms: 0, gain_e_per_unit: None };
    let weights: Vec<FrameWeight> = frames.iter().map(|f| f.weight.clone().unwrap_or_else(|| zero.clone())).collect();
    let measurements: Vec<&FrameMeasurement> = frames.iter().map(|f| f.measurement.as_ref().unwrap_or(&none)).collect();
    // A frame with no measurement is not included, so it is no candidate.
    let could: Vec<bool> = frames.iter().enumerate().map(|(i, f)| f.included && f.measurement.is_some() && usable(i)).collect();
    let clear: Vec<bool> = frames.iter().zip(&could).map(|(f, &c)| c && !f.measure_floored).collect();
    // Ranks of the unrounded weighted counts (spec 5.2): two frames that show the same count are still told apart.
    let star_counts = star_count_ranks(frames.iter().map(|f| f.measurement.as_ref().map_or(0.0, |m| m.min_stars_weighted())));
    let order = reference_ranking(&measurements, &weights, &star_counts, &clear, &could, psf_family);
    if order.ranking.is_empty() {
        let step = NoReference::first_empty_step(frames.iter().zip(&could).map(|(f, &c)| (f.included, f.measure_floored, c)));
        bail!("no frame can be the reference: {}; name one with --reference FILE", step.reason());
    }
    Ok((order, could))
}

/// A frame's own star list, Measure's `.p0.athf` (plane 0; a mono frame and an OSC frame alike carry the one list on
/// every plane). A missing or unreadable list is an error, logged here and returned: registration runs no detection
/// of its own, so a frame without its list cannot be registered (spec 5.3). `left_out` is Measure's own reason when it
/// left the frame out of the stack: the error says so instead of "run measure first", which would be false (measure ran).
fn frame_list(fits_root: &Path, file: &Path, left_out: Option<&str>) -> Result<FitsArtifact> {
    let path = athf_in(fits_root, frame_stem(file), 0);
    read_fits(&path).map_err(|e| {
        tracing::error!(path = %path.display(), frame = %file.display(), error = %e, "register: the frame's star list cannot be read");
        match left_out {
            Some(why) => anyhow!(
                "no star list for {} at {} ({e}): measure left the frame out ({why}); name another reference",
                file.display(),
                path.display()
            ),
            None => anyhow!("no readable star list for {} at {} ({e}); run measure first", file.display(), path.display()),
        }
    })
}

// ---------------------------------------------------------------------------------------------------------------
// The registered frames
// ---------------------------------------------------------------------------------------------------------------

/// The keywords a FITS or XISF header text lists, in order, once each.
fn header_keywords(text: &str) -> Vec<String> {
    let mut seen = std::collections::HashSet::new();
    let mut out = Vec::new();
    for line in text.lines() {
        let key = line.split('=').next().unwrap_or("").trim();
        if key.is_empty() || key.contains(' ') || !seen.insert(key.to_string()) {
            continue;
        }
        out.push(key.to_string());
    }
    out
}

/// The header's cards in header order, typed as `card_from_kv` types them. Long and unwritable cards are dropped.
pub(crate) fn header_cards(path: &Path) -> Result<Vec<Card>> {
    let (format, text) = header_text(path).with_context(|| format!("cannot read the header of {}", path.display()))?;
    let map = header_key_map(format, &text).into_legacy_map();
    Ok(header_keywords(&text).iter().filter_map(|k| map.get(k).and_then(|v| card_from_kv(k, v))).collect())
}

/// Structure of the file, which the writer makes itself, and keywords that describe the pixels of the source and not
/// of its resampled copy.
pub(crate) fn is_structural(key: &str) -> bool {
    matches!(
        key,
        "SIMPLE" | "BITPIX" | "EXTEND" | "BZERO" | "BSCALE" | "BLANK" | "PCOUNT" | "GCOUNT" | "XTENSION" | "END" | "COMMENT" | "HISTORY"
            | "CONTINUE" | "DATAMIN" | "DATAMAX" | "ZIMAGE" | crate::calibration_library::light_cal::CEILING_CARD
    ) || key.starts_with("NAXIS")
}

/// A world-coordinate keyword: the axes' `CTYPEn`, `CRVALn`, `CRPIXn`, `CDELTn`, `CROTAn`, `CUNITn`, the `CDi_j`,
/// `PCi_j` and `PVi_m` matrices, the SIP terms and the pole and system cards.
pub(crate) fn is_wcs(key: &str) -> bool {
    const AXIS: [&str; 8] = ["CTYPE", "CRVAL", "CRPIX", "CDELT", "CROTA", "CUNIT", "CRDER", "CSYER"];
    const MATRIX: [&str; 3] = ["CD", "PC", "PV"];
    if matches!(key, "WCSAXES" | "LONPOLE" | "LATPOLE" | "RADESYS" | "EQUINOX" | "EPOCH" | "WCSNAME") {
        return true;
    }
    if AXIS.iter().any(|p| key.strip_prefix(p).is_some_and(|rest| !rest.is_empty() && rest.chars().all(|c| c.is_ascii_digit()))) {
        return true;
    }
    if MATRIX.iter().any(|p| key.strip_prefix(p).is_some_and(|rest| rest.chars().next().is_some_and(|c| c.is_ascii_digit()) && rest.contains('_'))) {
        return true;
    }
    ["A_", "B_", "AP_", "BP_"].iter().any(|p| key.starts_with(p))
}

/// The cards a registered frame does not keep from its source: the mosaic's CFA description (the frame is resampled, so
/// it has none), `CALSTAT` (Athenaeum's, and a registered file is starloom's own, P2-R6) and the stamps of the file
/// itself ([`is_foreign_stamp`]).
fn is_dropped_from_source(key: &str) -> bool {
    matches!(key, "BAYERPAT" | "XBAYROFF" | "YBAYROFF" | "CALSTAT") || is_foreign_stamp(key)
}

/// The cards no copy of a frame keeps: every `ATH_*` card (Athenaeum's, SL-8); the checksums, which describe the source's
/// bytes and would fail on the copy; and the source's own stamps (`SLM_VER`, `SLM_CFG`, `SLM_PLV`, which name the stage
/// that wrote it, and `SLM_REF` of an earlier registration).
pub(crate) fn is_foreign_stamp(key: &str) -> bool {
    matches!(key, "CHECKSUM" | "DATASUM")
        || key.starts_with("ATH_")
        || matches!(key, SLM_VER | SLM_CFG | SLM_PLV | SLM_REF)
}

/// What a registered copy of one frame is made from besides the frame: the folder it goes to, the reference's grid
/// cards and name, and the hash of the config `register` ran with.
struct RegisteredOut<'a> {
    dir: PathBuf,
    wcs: &'a [Card],
    roworder: Option<&'a Card>,
    reference_name: &'a str,
    cfg_hash: &'a str,
}

/// The cards of one registered frame: the source's non-structural cards minus the world-coordinate ones and the
/// foreign ones ([`is_dropped_from_source`]), the reference's world-coordinate cards when it has them (the grid is its
/// grid), then the file's own: `SLM_VER`, `SLM_CFG`, `SLM_PLV` ([`common_cards`]) and `SLM_REF` (P2-R6). `ROWORDER` is
/// the reference's when it has one, because the registered array is the reference's grid.
fn registered_cards(source: &Path, to: &RegisteredOut<'_>) -> Result<Vec<Card>> {
    let mut cards: Vec<Card> = header_cards(source)?
        .into_iter()
        .filter(|c| !is_structural(&c.keyword) && !is_wcs(&c.keyword) && !is_dropped_from_source(&c.keyword))
        .collect();
    if let Some(order) = to.roworder {
        cards.retain(|c| c.keyword != "ROWORDER");
        cards.push(order.clone());
    }
    cards.extend(to.wcs.iter().cloned());
    cards.extend(common_cards(to.cfg_hash)?);
    cards.push(card_with_optional_comment(SLM_REF, CardValue::Str(encode_ident(to.reference_name)), "registration reference")?);
    Ok(cards)
}

/// Resamples every plane of `source` through `map` (frame to reference) into the reference's `ref_w` x `ref_h` grid, NaN
/// outside the frame's coverage and over the empty border another program left ([`EmptyBorder`]), and writes the 32-bit float FITS plane by plane (`write_registered_frame` of
/// Athenaeum's run). Runs on the current rayon pool.
#[allow(clippy::too_many_arguments)]
fn write_registered(
    source: &Path,
    map: &crate::geometry::PixelMap,
    ref_w: usize,
    ref_h: usize,
    cfg: &AlgorithmConfig,
    cards: &[Card],
    out: &Path,
) -> Result<()> {
    // This frame's displacement grid goes back when the function returns, however it returns.
    let _release = map.release_grids_on_drop();
    let reader = PlaneReader::open(source).map_err(|e| anyhow!("{e}"))?;
    let border = EmptyBorder::of(&reader).map_err(|e| anyhow!("{e}"))?;
    let (w, h, channels) = (reader.width(), reader.height(), reader.channels());
    let plane_len = ref_w * ref_h;
    if let Some(parent) = out.parent() {
        std::fs::create_dir_all(parent).with_context(|| format!("cannot create {}", parent.display()))?;
    }
    let interp = cfg.registration.interpolation;
    let clamping = cfg.registration.clamping_threshold;
    write_fits_f32_streaming_with(out, ref_w, ref_h, channels, cards, Durability::Durable, |plane| {
        let mut data = reader.read_plane(plane).map_err(|e| FitsWriteError::Io(std::io::Error::other(e.to_string())))?;
        if let Some(border) = &border {
            border.blank(0, &mut data);
        }
        let src = Plane::full(&data, w, h);
        let mut dst = vec![f32::NAN; plane_len];
        warp_rows(&src, map, ref_w, 0, ref_h, interp, clamping, &mut dst);
        Ok(dst)
    })
    .with_context(|| format!("cannot write {}", out.display()))
}

// ---------------------------------------------------------------------------------------------------------------
// The stage
// ---------------------------------------------------------------------------------------------------------------

/// What one frame's registration on a reference gave: the registration, or why there is none.
type Registered = std::result::Result<FrameRegistration, String>;

/// A reference as the frames are registered onto it.
struct Target {
    file: PathBuf,
    /// Which frame of the stack it is, if any.
    idx: Option<usize>,
    stars: ReferenceStars,
    /// Its pixel scale from its header.
    scale: Option<f64>,
}

impl Target {
    /// `fits` is the reference's star list and `whole` its flag.
    fn new(file: PathBuf, idx: Option<usize>, fits: &[StarFit], whole: bool, facts: Option<&FrameFacts>, cfg: &AlgorithmConfig) -> Result<Target> {
        let stars = reference_stars(&file, &cfg.registration, fits, whole).map_err(|e| {
            tracing::warn!(path = %file.display(), error = %e, "register: the reference's header could not be read");
            anyhow!("reference stars failed for {}: {e}", file.display())
        })?;
        let scale = facts.and_then(|s| header_pixel_scale_arcsec(s.xpixsz_um, s.focallen_mm));
        Ok(Target { file, idx, stars, scale })
    }
}

/// The row of a frame that was aligned.
fn aligned_row(file: &Path, a: &Alignment) -> TransformFrame {
    TransformFrame {
        file: file.to_path_buf(),
        ok: true,
        error: None,
        model: model_name(a.model, a.distortion, a.seed),
        map: Some(a.map.clone()),
        inliers: a.inliers,
        inlier_ratio: a.inlier_ratio,
        rms_px: a.rms_px,
        peak_px: a.peak_px,
        scale: a.scale,
        rotation_deg: a.rotation_deg,
        flipped: a.flipped,
        overlap: a.overlap,
        coverage: a.coverage,
        warnings: a.warnings.clone(),
    }
}

/// The row of a frame with no map: `error` says why.
fn unmapped_row(file: &Path, error: String) -> TransformFrame {
    TransformFrame {
        file: file.to_path_buf(),
        ok: false,
        error: Some(error),
        model: String::new(),
        map: None,
        inliers: 0,
        inlier_ratio: 0.0,
        rms_px: 0.0,
        peak_px: (0.0, 0.0),
        scale: 0.0,
        rotation_deg: 0.0,
        flipped: false,
        overlap: 0.0,
        coverage: 0.0,
        warnings: Vec::new(),
    }
}

/// Registers `frames` (calibrated plain-FITS frames `measure` has rows for) onto `reference`, reweighs, and writes
/// `<work>/register/` ([module docs](self)).
///
/// `measure` holds the stored measurements as `measure.json` has them; the weights, the selection and the
/// Measure-time floor are computed again from it under `cfg` ([`finish`]), and only the frames that selection
/// includes are registered (plus the reference when it is one of the frames). A frame with no row in `measure`
/// refuses the run, naming it and `starloom measure`. `write_registered` also writes every registered frame's
/// resampled copy.
///
/// The products are built in `<work>/register.part/` and renamed into place together with the manifest entry
/// ([`commit_stage`]), so a failure or a cancel leaves no entry and no half-written folder. A group with fewer than
/// three included frames is warned about, as Athenaeum's run skips such a group.
pub fn register(
    ctx: &Ctx<'_>,
    frames: &[PathBuf],
    measure: &MeasureReport,
    reference: &ReferenceChoice,
    cfg: &AlgorithmConfig,
    write_registered: bool,
) -> Result<RegisterReport> {
    if frames.is_empty() {
        refuse!("no frames to register");
    }
    let work = std::path::absolute(ctx.work_dir).with_context(|| format!("cannot make {} absolute", ctx.work_dir.display()))?;
    let sub = subset_measure(measure, frames)?;
    let reference = match reference {
        ReferenceChoice::File(path) => {
            let abs = std::path::absolute(path).with_context(|| format!("cannot make {} absolute", path.display()))?;
            // A light of whole numbers `measure` made a float copy of is that copy from here on.
            ReferenceChoice::File(measure.frame_of(&abs).map_or(abs, |f| f.file.clone()))
        }
        ReferenceChoice::Auto => ReferenceChoice::Auto,
    };
    ctx.check_cancelled()?;
    // Everything below decodes or detects on the caller's pool, never rayon's global one (SL-9).
    ctx.pool.install(|| run(ctx, &work, &sub, &reference, cfg, write_registered))
}

fn run(
    ctx: &Ctx<'_>,
    work: &Path,
    sub: &MeasureReport,
    reference: &ReferenceChoice,
    cfg: &AlgorithmConfig,
    write_registered_files: bool,
) -> Result<RegisterReport> {
    let manifest = Manifest::load(ctx.work_dir)?;
    let files: Vec<PathBuf> = sub.frames.iter().map(|f| f.file.clone()).collect();
    let sources = source_facts(&manifest, &files)?;
    let mut finished = finish(sub, cfg, &sources);

    let fits_root = finished.fits_root(ctx.work_dir);
    // Registers every included frame, and the reference when it is a frame, onto `target`.
    let align = |finished: &MeasureReport, target: &Target, progress: (usize, usize)| -> Result<Vec<Option<Registered>>> {
        let members = members_on(finished, target.idx);
        let done = std::sync::atomic::AtomicUsize::new(progress.0);
        let results = fan_out(ctx, members.len(), ctx.pool.current_num_threads().max(1), |k| {
            let frame = &finished.frames[members[k]];
            let registration = align_one(ctx, cfg, &fits_root, target, &sources, frame, Some(members[k]) == target.idx);
            let n = done.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
            ctx.progress.step("register", n, progress.1);
            registration
        });
        ctx.check_cancelled()?;
        let mut rows: Vec<Option<Registered>> = finished.frames.iter().map(|_| None).collect();
        for (k, r) in results.into_iter().enumerate() {
            rows[members[k]] = Some(r.ok_or_else(|| anyhow!("cancelled"))?);
        }
        Ok(rows)
    };
    // The steps the progress counts: one per frame registered, and one per registered copy written.
    let copies = |n: usize| if write_registered_files { n } else { 0 };

    let pinned = matches!(reference, ReferenceChoice::File(_));
    let (target, mut registrations, steps) = match reference {
        ReferenceChoice::File(path) => {
            let ref_idx = files.iter().position(|f| same_file(f, path));
            let ref_file = ref_idx.map_or_else(|| path.clone(), |i| files[i].clone());
            // Why Measure left a pinned reference out, before the pin keeps it: a missing list is then told with that
            // reason.
            let left_out: Option<String> = ref_idx
                .map(|i| &finished.frames[i])
                .filter(|f| !f.included)
                .map(|f| f.reason.clone().unwrap_or_else(|| "excluded".to_string()));
            // A named reference that the selection left out stays in the stack, as a manual pin does in Athenaeum.
            keep_named_reference(ctx, &mut finished, ref_idx.map(|i| files[i].as_path()))?;
            // Every frame's stars come from its stored star list (spec 5.3), the reference's too when it is a frame of
            // the stack. A reference outside the stack has no list in the working folder and supplies stars and grid only
            // (P2-R3): it is measured on the fly with the stack's Measure options and the mosaic rule, used as any
            // frame's list, and written nowhere.
            let (fits, whole, facts) = match ref_idx {
                Some(i) => {
                    let list = frame_list(&fits_root, &ref_file, left_out.as_deref())?;
                    (list.fits, list.whole, sources.get(&files[i]).cloned())
                }
                None => {
                    let (fits, whole) = measure_outside_the_stack(ctx, cfg, &ref_file)?;
                    let facts = match read_frame_facts(&ref_file) {
                        Ok(facts) => Some(facts),
                        Err(e) => {
                            tracing::warn!(path = %ref_file.display(), error = %format!("{e:#}"), "register: the reference's header could not be read; no pixel scale");
                            None
                        }
                    };
                    (fits, whole, facts)
                }
            };
            let target = Target::new(ref_file, ref_idx, &fits, whole, facts.as_ref(), cfg)?;
            let n = members_on(&finished, ref_idx).len();
            if n == 0 {
                refuse!("no frame is included under this config; there is nothing to register");
            }
            let registrations = align(&finished, &target, (0, n + copies(n)))?;
            (target, registrations, n)
        }
        ReferenceChoice::Auto => {
            let psf_family = defers_weight_gate(cfg.measurement.weight_mode);
            let (order, could) = rank_auto(&finished.frames, psf_family, &|i| usable_list(&fits_root, &files[i], cfg))?;
            let n = members_on(&finished, None).len();
            let mut steps = 0usize;
            let settled = settle_reference(&order, &could, |i| -> Result<_> {
                let list = frame_list(&fits_root, &files[i], None)?;
                let target = Target::new(files[i].clone(), Some(i), &list.fits, list.whole, sources.get(&files[i]), cfg)?;
                let registrations = align(&finished, &target, (steps, steps + n + copies(n)))?;
                steps += n;
                let placed = |r: &Option<Registered>| {
                    let a = r.as_ref()?.as_ref().ok()?.outcome.as_ref().ok()?;
                    Some(Placement { rotation_deg: a.rotation_deg, translation: a.translation })
                };
                Ok(ReferencePass {
                    placed: registrations.iter().map(placed).collect(),
                    diagonal_px: (target.stars.width as f64).hypot(target.stars.height as f64),
                    kept: (target, registrations),
                })
            })?
            .ok_or_else(|| anyhow!("no frame can be the reference"))?;
            if let Some(note) = settled.note(|i| file_name_of(&files[i])) {
                let framing = settled.framing.as_ref();
                tracing::info!(
                    from = %files[settled.tries[0].0].display(),
                    to = %files[settled.reference].display(),
                    registered_before = settled.tries[0].1,
                    registered = settled.registered,
                    others = settled.others,
                    tries = settled.tries.len(),
                    framing_from = framing.map(|f| tracing::field::display(files[f.from].display())),
                    framing_to = framing.map(|f| tracing::field::display(files[f.to].display())),
                    framing_registered = framing.map(|f| f.registered),
                    framing_taken = framing.map(|f| f.taken),
                    corner_px_before = framing.map(|f| f.corner_px.0),
                    corner_px_after = framing.map(|f| f.corner_px.1),
                    "reference settled by what registers on it"
                );
                warn_user(ctx, &note);
            }
            let (target, registrations) = settled.pass.kept;
            (target, registrations, steps)
        }
    };
    let ref_idx = target.idx;
    let members = members_on(&finished, ref_idx);
    let (ref_w, ref_h) = (target.stars.width, target.stars.height);
    let included = finished.frames.iter().filter(|f| f.included).count();
    if included < 3 {
        let message = format!(
            "only {included} of {} frames are included; a stack needs at least 3 (Athenaeum's run skips such a group)",
            files.len()
        );
        warn_user(ctx, &message);
    }

    let planes = members.iter().filter_map(|&i| finished.frames[i].measurement.as_ref()).map(|m| m.channels.len()).max().unwrap_or(1);
    let resident = if planes >= 3 { REGISTER_PLANES_RESIDENT_OSC } else { REGISTER_PLANES_RESIDENT };
    let working_set = resident * ref_w as u64 * ref_h as u64 * 4;
    let concurrency = usize::try_from(ctx.memory_budget_bytes / working_set.max(1)).unwrap_or(usize::MAX).clamp(1, ctx.pool.current_num_threads().max(1));

    // The cards every registered frame shares.
    let reference_header = if write_registered_files { header_cards(&target.file)? } else { Vec::new() };
    let reference_wcs: Vec<Card> = reference_header.iter().filter(|c| is_wcs(&c.keyword)).cloned().collect();
    let reference_roworder: Option<Card> = reference_header.iter().find(|c| c.keyword == "ROWORDER").cloned();
    let reference_name = file_name_of(&target.file);
    let cfg_hash = config_hash(cfg);

    let final_dir = register_dir(work);
    let part_dir = part_path(&final_dir);
    remove_dir_if_present(&part_dir)?;
    std::fs::create_dir_all(&part_dir).with_context(|| format!("cannot create {}", part_dir.display()))?;
    let built = (|| -> Result<(TransformsReport, WeightsReport, Vec<PathBuf>)> {
        let mut transforms = TransformsReport::new(target.file.clone(), cfg.clone(), recorded_versions());
        transforms.reference_pinned = pinned;
        let mut registered: Vec<PathBuf> = Vec::new();
        let mut inlier_rows: Vec<(i64, usize)> = Vec::new();
        for (i, f) in finished.frames.iter().enumerate() {
            let Some(registration) = registrations[i].take() else {
                let why = f.reason.clone().unwrap_or_else(|| "excluded".to_string());
                transforms.frames.push(unmapped_row(&f.file, format!("{NOT_REGISTERED}: {why}")));
                continue;
            };
            match registration.and_then(|r| r.outcome.map_err(|e| format!("{REGISTRATION_FAILED}: {e}"))) {
                Ok(alignment) => {
                    for note in &alignment.warnings {
                        warn_user(ctx, &format!("{}: {note}", f.file.display()));
                    }
                    if Some(i) != ref_idx {
                        inlier_rows.push((i as i64, alignment.inliers));
                    }
                    if write_registered_files {
                        registered.push(registered_path(work, &f.file));
                    }
                    transforms.frames.push(aligned_row(&f.file, &alignment));
                }
                Err(reason) => {
                    // A registration that failed is excluded or refuses the run, as Athenaeum's does.
                    let reason = if reason.starts_with(REGISTRATION_FAILED) { reason } else { format!("{REGISTRATION_FAILED}: {reason}") };
                    if !cfg.selection.exclude_on_registration_failure {
                        refuse!("{}: {reason}", f.file.display());
                    }
                    warn_user(ctx, &format!("{}: {reason}; the frame is excluded", f.file.display()));
                    transforms.frames.push(unmapped_row(&f.file, reason));
                }
            }
        }
        if let Some((median, flagged)) = low_inlier_frames(&inlier_rows) {
            for (i, inliers) in flagged {
                tracing::warn!(
                    path = %files[i as usize].display(),
                    inliers,
                    median_inliers = median,
                    "registration kept under half its group's median inliers"
                );
            }
        }

        if write_registered_files {
            let to = RegisteredOut {
                dir: part_dir.join(REGISTERED_DIR),
                wcs: &reference_wcs,
                roworder: reference_roworder.as_ref(),
                reference_name: reference_name.as_str(),
                cfg_hash: cfg_hash.as_str(),
            };
            let rows: Vec<&TransformFrame> = transforms.frames.iter().filter(|t| t.ok).collect();
            let done = std::sync::atomic::AtomicUsize::new(steps);
            let total = steps + rows.len();
            let written = fan_out(ctx, rows.len(), concurrency, |k| {
                let out = write_registered_copy(rows[k], &to, ref_w, ref_h, cfg);
                let n = done.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
                ctx.progress.step("register", n, total);
                out
            });
            ctx.check_cancelled()?;
            for (row, res) in rows.iter().zip(written) {
                res.ok_or_else(|| anyhow!("cancelled"))?.with_context(|| format!("{}: cannot write the registered frame", row.file.display()))?;
            }
        }

        let weights = weigh(ctx, finished.clone(), &transforms, &sources, cfg)?;
        transforms.write(&part_dir.join(TRANSFORMS_FILE))?;
        weights.write(&part_dir.join(WEIGHTS_FILE))?;
        ctx.check_cancelled()?;
        Ok((transforms, weights, registered))
    })();
    let (transforms, weights, registered) = match built {
        Ok(v) => v,
        Err(e) => {
            remove_part(&part_dir);
            return Err(e);
        }
    };

    let mut products = vec![final_dir.join(TRANSFORMS_FILE), final_dir.join(WEIGHTS_FILE)];
    products.extend(registered.iter().cloned());
    let entry = Entry::new(Stage::Register, cfg, files, products);
    if let Err(e) = commit_stage(ctx.work_dir, &[(part_dir.clone(), final_dir)], entry) {
        remove_part(&part_dir);
        return Err(e);
    }
    tracing::info!(
        frames = transforms.frames.len(),
        registered = transforms.frames.iter().filter(|t| t.ok).count(),
        reference = %transforms.reference.display(),
        "register stage written"
    );
    Ok(RegisterReport { transforms, weights, registered })
}

/// The frames registered onto a reference: the included ones, and the reference `ref_idx` when it is a frame.
fn members_on(report: &MeasureReport, ref_idx: Option<usize>) -> Vec<usize> {
    (0..report.frames.len()).filter(|&i| report.frames[i].included || Some(i) == ref_idx).collect()
}

/// Registers one frame: its stars (its stored star list) and the alignment onto the reference. The reference itself gets
/// the identity. No pixel is read.
fn align_one(
    ctx: &Ctx<'_>,
    cfg: &AlgorithmConfig,
    fits_root: &Path,
    target: &Target,
    sources: &FrameMap<FrameFacts>,
    frame: &MeasureFrame,
    is_reference: bool,
) -> Registered {
    if is_reference {
        return Ok(identity_registration(&target.stars));
    }
    let facts = sources.get(&frame.file);
    let frame_scale = facts.and_then(|s| header_pixel_scale_arcsec(s.xpixsz_um, s.focallen_mm));
    // The gate and the order of Athenaeum's `registration_gate_and_hint`, with no plate-solve hint.
    let gate = scale_gate_for(frame_scale, target.scale);
    let policy = if ratio_wants_seed(scale_ratio_for(frame_scale, target.scale)) { SeedPolicy::WcsFirst } else { SeedPolicy::QuadFirst };
    let list = frame_list(fits_root, &frame.file, None).map_err(|e| format!("{REGISTRATION_FAILED}: {e}"))?;
    let detected = detect_frame_stars(&frame.file, &cfg.registration, &list.fits, list.whole)
        .map_err(|e| format!("{REGISTRATION_FAILED}: {e}"))?;
    if ctx.check_cancelled().is_err() {
        return Err("registration cancelled".to_string());
    }
    Ok(register_detected(&target.stars, &detected, &cfg.registration, None, policy, gate))
}

/// Writes the registered copy of one aligned frame (`row`, an [`aligned_row`]).
fn write_registered_copy(row: &TransformFrame, to: &RegisteredOut<'_>, ref_w: usize, ref_h: usize, cfg: &AlgorithmConfig) -> Result<()> {
    let map = row.map.as_ref().ok_or_else(|| anyhow!("no transform"))?;
    let out = to.dir.join(format!("{}.fits", frame_stem(&row.file)));
    write_registered(&row.file, map, ref_w, ref_h, cfg, &registered_cards(&row.file, to)?, &out)
}

/// Removes a folder a failed run left, when there is one.
fn remove_dir_if_present(dir: &Path) -> Result<()> {
    match std::fs::remove_dir_all(dir) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(e).with_context(|| format!("cannot clear {}", dir.display())),
    }
}

fn remove_part(dir: &Path) {
    if let Err(e) = std::fs::remove_dir_all(dir) {
        if e.kind() != std::io::ErrorKind::NotFound {
            tracing::warn!(path = %dir.display(), error = %e, "cannot remove a half-written stage folder");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stacking::measure::{ChannelMeasurement, FrameMeasurement};

    /// The registered copy is what the on-the-fly warp reads, bit for bit, with the empty border of a light aligned in
    /// another program left out of both (Athenaeum issue #175).
    #[test]
    fn a_registered_copy_leaves_the_empty_border_out() {
        use crate::geometry::{Linear, LinearKind, PixelMap};
        use crate::integration::registered_source::{RegisteredFrame, RegisteredSource};
        use crate::integration::banded::BandPlanes;
        use crate::integration::source::FrameSource;
        let dir = tempfile::tempdir().unwrap();
        let (w, h) = (160usize, 120usize);
        let data: Vec<f32> = (0..w * h).map(|k| if k % w < 20 { 0.0 } else { 0.1 }).collect();
        let source = dir.path().join("moved.fits");
        crate::fits_writer::write_fits_f32(&source, w, h, 1, &data, &[]).unwrap();
        let shift = Linear { kind: LinearKind::Affine, m: [[1.0, 0.0, 3.4], [0.0, 1.0, -2.3], [0.0, 0.0, 1.0]] };
        let map = PixelMap::linear(shift).unwrap();
        let cfg = AlgorithmConfig::default();
        let copy = dir.path().join("r_moved.fits");
        write_registered(&source, &map, w, h, &cfg, &[], &copy).unwrap();
        let written = PlaneReader::open(&copy).unwrap().read_plane(0).unwrap();
        assert!(written.iter().all(|v| v.is_nan() || (v - 0.1).abs() < 1e-5), "the light's sky or nothing");
        assert!(written.iter().filter(|v| v.is_finite()).count() > 15_000);

        let frames = [RegisteredFrame { path: source, map }];
        let (interp, clamping) = (cfg.registration.interpolation, cfg.registration.clamping_threshold);
        let src = RegisteredSource::open(&frames, w, h, 0, interp, clamping).unwrap();
        let mut planes = BandPlanes::new(&src);
        src.read_band_with_progress(0, h, &mut planes, 1, &|_| {}, &std::sync::atomic::AtomicBool::new(false)).unwrap();
        let mut warped = vec![0f32; w * h];
        planes.decode_frame_into(0, &mut warped);
        assert!(written.iter().zip(&warped).all(|(a, b)| a.to_bits() == b.to_bits()));
    }

    /// The frame tried first.
    fn pick_auto(frames: &[MeasureFrame], psf_family: bool, usable: &dyn Fn(usize) -> bool) -> Result<usize> {
        rank_auto(frames, psf_family, usable).map(|(order, _)| order.ranking[0])
    }

    fn row(id: usize, stars: f64) -> MeasureFrame {
        MeasureFrame {
            file: PathBuf::from(format!("f{id}.fits")),
            source: None,
            measurement: Some(FrameMeasurement {
                width: 64,
                height: 48,
                channels: vec![ChannelMeasurement { stars_fitted: stars, ..Default::default() }],
                duration_ms: 0,
                gain_e_per_unit: None,
            }),
            weight: Some(FrameWeight { channels: vec![1.0], normalized: vec![1.0], mean: 1.0, normalized_mean: 1.0, missing: None }),
            included: true,
            reason: None,
            measure_floored: false,
            folded_from: Vec::new(),
        }
    }

    /// Spec 5.2: the automatic reference's tie-break reads the unrounded star count. Equal weight, counts 100.2 and 100.4
    /// both show 100 (a ranking on the rounded count ties and keeps the later frame); the 100.4 frame wins in both orders.
    #[test]
    fn the_automatic_reference_reads_the_unrounded_star_count() {
        for (counts, expected) in [([100.4, 100.2, 50.0], 0), ([100.2, 100.4, 50.0], 1)] {
            let frames: Vec<MeasureFrame> = counts.iter().enumerate().map(|(i, &c)| row(i, c)).collect();
            assert_eq!(
                frames[0].measurement.as_ref().unwrap().min_stars(),
                frames[1].measurement.as_ref().unwrap().min_stars(),
                "premise: both round alike"
            );
            assert_eq!(pick_auto(&frames, true, &|_| true).unwrap(), expected, "counts {counts:?}");
        }
    }

    /// Athenaeum issue #38, Codex r2: the automatic reference must have a usable star list. Three frames with eight usable
    /// stars each and a higher-weight frame with seven: the top-weight frame is skipped and the ranking takes the next, so
    /// the reference can register the others; when no included frame has a usable list the pick refuses with that reason.
    #[test]
    fn the_automatic_reference_has_a_usable_star_list() {
        let mut frames: Vec<MeasureFrame> = (0..4).map(|i| row(i, 50.0)).collect();
        for (i, w) in [(0, 1.0), (1, 0.9), (2, 0.8), (3, 0.7)] {
            frames[i].weight = Some(FrameWeight { channels: vec![w], normalized: vec![w], mean: w, normalized_mean: w, missing: None });
        }
        let usable_counts = [7usize, 8, 8, 8];
        let usable = |i: usize| usable_counts[i] >= MIN_INLIERS;
        assert_eq!(pick_auto(&frames, true, &|_| true).unwrap(), 0, "premise: the seven-star frame wins on weight");
        assert_eq!(pick_auto(&frames, true, &usable).unwrap(), 1, "the next frame with a usable list");
        let err = pick_auto(&frames, true, &|_| false).unwrap_err().to_string();
        assert!(err.contains("no included frame has a usable star list (at least 8 stars after registration's cuts)"), "{err}");
    }

    /// A frame that measured: a FWHM on its one plane.
    fn measured_row(id: usize, stars: f64) -> MeasureFrame {
        let mut f = row(id, stars);
        f.measurement.as_mut().unwrap().channels[0].fwhm_px = Some(3.0);
        f
    }

    /// Athenaeum issue #38, Codex r3 (the Fable judge): the measured preference is evaluated at the pick, over the frames
    /// that are included, clear of the floor and usable. One measured frame with seven usable stars beside three
    /// not-measured frames with eight each, all above the floor: the measured frame is no candidate, so the preference
    /// never fires and a not-measured frame is the reference. With a usable measured frame the preference holds. Outside
    /// the PSF family there is no preference at all.
    #[test]
    fn a_not_measured_reference_is_picked_when_the_only_measured_frame_has_no_usable_list() {
        let mut frames = vec![measured_row(0, 50.0), row(1, 50.0), row(2, 50.0), row(3, 50.0)];
        for (i, w) in [(0, 1.0), (1, 0.9), (2, 0.8), (3, 0.7)] {
            frames[i].weight = Some(FrameWeight { channels: vec![w], normalized: vec![w], mean: w, normalized_mean: w, missing: None });
        }
        let counts = [7usize, 8, 8, 8];
        let usable = |i: usize| counts[i] >= MIN_INLIERS;
        assert_eq!(pick_auto(&frames, true, &usable).unwrap(), 1, "the best not-measured frame with a usable list");
        assert_eq!(pick_auto(&frames, true, &|_| true).unwrap(), 0, "a usable measured frame is preferred");
        // the preference is not stored: a not-measured frame outweighing the measured one still loses to it
        frames[1].weight = Some(FrameWeight { channels: vec![2.0], normalized: vec![2.0], mean: 2.0, normalized_mean: 2.0, missing: None });
        assert_eq!(pick_auto(&frames, true, &|_| true).unwrap(), 0);
        assert_eq!(pick_auto(&frames, false, &|_| true).unwrap(), 1, "outside the PSF family every frame is a candidate");
        // a measured frame under the floor is no candidate and must not block the others
        frames[0].measure_floored = true;
        assert_eq!(pick_auto(&frames, true, &|_| true).unwrap(), 1);
    }

    /// Athenaeum issue #161: a frame whose guiding jumped, in the stack by default or kept, is not the
    /// automatic reference though it weighs the most; when every frame jumped, the best of them is.
    #[test]
    fn a_frame_whose_guiding_jumped_is_no_automatic_reference() {
        let mut frames = vec![measured_row(0, 50.0), measured_row(1, 50.0), measured_row(2, 50.0)];
        for (i, w) in [(0, 0.8), (1, 1.0), (2, 0.9)] {
            frames[i].weight = Some(FrameWeight { channels: vec![w], normalized: vec![w], mean: w, normalized_mean: w, missing: None });
            frames[i].measurement.as_mut().unwrap().channels[0].judged = 347;
        }
        let set = |f: &mut MeasureFrame, light: f64| f.measurement.as_mut().unwrap().channels[0].second_image_light = Some(light);
        set(&mut frames[1], 0.13);
        for psf_family in [true, false] {
            assert_eq!(pick_auto(&frames, psf_family, &|_| true).unwrap(), 2, "psf family {psf_family}");
            assert_eq!(pick_auto(&frames, psf_family, &|i| i == 1).unwrap(), 1, "no other frame can serve");
        }
        frames.iter_mut().for_each(|f| set(f, 0.13));
        assert_eq!(pick_auto(&frames, true, &|_| true).unwrap(), 1, "every frame jumped: the best of them");
    }

    /// Issue #38, Codex r3: one reason per step that empties the mask, in the mask's order.
    #[test]
    fn an_empty_reference_mask_names_the_first_step_that_emptied_it() {
        let mut frames: Vec<MeasureFrame> = (0..3).map(|i| measured_row(i, 50.0)).collect();
        for f in &mut frames {
            f.included = false;
        }
        let reason = |frames: &[MeasureFrame], usable: bool| pick_auto(frames, true, &move |_| usable).unwrap_err().to_string();
        let nothing = reason(&frames, true);
        assert!(nothing.contains("no frame is included to pick a reference from") && nothing.contains("--reference FILE"), "{nothing}");
        for f in &mut frames {
            f.included = true;
            f.measure_floored = true;
        }
        assert!(reason(&frames, true).contains("no included frame is above the weight floor"));
        for f in &mut frames {
            f.measure_floored = false;
        }
        assert!(reason(&frames, false).contains("no included frame has a usable star list (at least 8 stars after registration's cuts)"));
    }
}
