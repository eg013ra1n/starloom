//! The `measure` stage: stars, noise and background of every calibrated frame, then the weights and the selection.
//!
//! This mirrors Athenaeum's Measure stage (`stage_measure`) for one group, without the catalog. A frame is measured
//! in one pass: one star list per frame (a mono or three-plane frame on its plane, an OSC frame on its mosaic's green
//! sites), shared by every channel. The stage leaves these products under `<work>/measure/`:
//!
//! - `measure.json`: the frames' measurements as the module made them (before the group's aperture-correction fold),
//!   the weights and the selection ([`MeasureReport`]);
//! - `measure.csv`: one row per frame and channel with the folded values ([`MEASURE_CSV_COLUMNS`]);
//! - `fits/<stem>.p0.athf`: the frame's accepted star fits (its one list), the file registration, weights and normalization reuse;
//! - with `stars_csv`, `stars/<stem>.p<plane>.csv`: every [`StarFit`] field of every accepted star.
//!
//! [`finish`] is the second half of Athenaeum's `measure_group_finish`: the fold, the weights and the selection,
//! computed from the stored measurements. `measure` runs it once; a later command that runs under another weight mode
//! runs it again over the stored values and never measures again. The fold lives in `finish` only: reading
//! `measure.json` returns the values before it, and a report `finish` has folded says so ([`MeasureReport::folded`]).
//!
//! A light another program saved as whole numbers is brought to 0 to 1 first, in a float copy under `<work>/float/`
//! ([`whole_numbers`](crate::pipeline::whole_numbers)); the copy is what is measured and what the later stages read.
//!
//! Measure reads plain FITS only, as Athenaeum's run does: an XISF or compressed frame is refused with the reason,
//! and `calibrate` writes plain FITS unless `--format xisf` was given. Everything that decodes a pixel or fits a star
//! runs on the context's pool.

use std::collections::BTreeMap;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

use anyhow::{anyhow, bail, Context, Result};
use astroimage::BayerPattern;
use astroimage::header::{normalize_keyword, read_header_key_map, FrameFacts, HeaderKeyMap};

use crate::calibration_library::debayer::bayer_for;
use crate::calibration_library::light_cal::GAIN_CARD;
use crate::calibration_library::flat_cards::slm_cscl;
use crate::geometry::header_pixel_scale_arcsec;
use crate::integration::plane_reader::PlaneReader;
use crate::pipeline::formats::{
    commit_stage, part_path, source_facts, Entry, FoldedPlane, GroupC, Manifest, MeasureFrame, MeasureReport, MEASURE_CSV_COLUMNS,
    MEASURE_REPORT_FILE,
};
use crate::pipeline::cards::SLM_CDBM;
use crate::pipeline::drizzle::mosaic_of;
use crate::pipeline::master::{cfa_of, frame_facts};
use crate::pipeline::versions::recorded_versions;
use crate::pipeline::whole_numbers::{float_dir, needs_a_copy, write_float_copy};
use crate::pipeline::{config_hash, frame_stem, order_lights, warn_user, Ctx, FrameMap, Stage};
use crate::stacking::config::AlgorithmConfig;
use crate::stacking::fits_artifact::write_fits;
use crate::stacking::measure::{
    channel_c_inputs, channel_c_summary, measure_frame_full, substitute_group_c, ChannelMeasurement, FrameMeasurement,
    MeasureOptions, MosaicInput,
};
use crate::stacking::psf_signal::StarFit;
use crate::stacking::weights::{
    compute_group_weights, defers_weight_gate, gross_fault, select_frames, select_frames_deferring_weight_gate, weight_gate, WeightInput,
    WeightMode,
};

/// The stage's folder under the working folder.
pub const MEASURE_DIR: &str = "measure";
/// The folder of a stage's `.athf` star-fit files, under [`MEASURE_DIR`].
const FITS_DIR: &str = "fits";
/// The folder of the optional per-star CSVs, under [`MEASURE_DIR`].
const STARS_DIR: &str = "stars";
/// The `measure.csv` file name, under [`MEASURE_DIR`].
pub const MEASURE_CSV_FILE: &str = "measure.csv";

/// Planes of one channel resident while a frame is measured (Athenaeum's `MEASURE_PLANES_RESIDENT`, measured on a real
/// OSC frame): the working set of one measurement is this many planes of the frame's size, in bytes of `f32`.
const MEASURE_PLANES_RESIDENT: u64 = 8;

/// The reason prefix of a measurement that failed (Athenaeum's text).
const FAILED: &str = "measurement failed";
/// The reason of a frame whose location or scale is not finite (Athenaeum's text).
const NON_FINITE: &str = "measurement invalid: non-finite location/scale";

/// The stage's folder: `<work>/measure`.
pub fn measure_dir(work_dir: &Path) -> PathBuf {
    work_dir.join(MEASURE_DIR)
}

/// Where `measure` leaves the star fits of `frame`: `<work>/measure/fits/<stem>.p0.athf` (only plane 0 is written: the
/// frame's one list; [`read_fits`](crate::stacking::fits_artifact::read_fits) reads it). The file is missing for a frame that was not
/// measured, and when its write failed (that run said so).
pub fn athf_path(work_dir: &Path, frame: &Path, plane: usize) -> PathBuf {
    athf_in(&measure_dir(work_dir), frame_stem(frame), plane)
}

pub(crate) fn athf_in(dir: &Path, stem: &str, plane: usize) -> PathBuf {
    dir.join(FITS_DIR).join(format!("{stem}.p{plane}.athf"))
}

fn stars_in(dir: &Path, stem: &str, plane: usize) -> PathBuf {
    dir.join(STARS_DIR).join(format!("{stem}.p{plane}.csv"))
}

// ---------------------------------------------------------------------------------------------------------------
// Inputs
// ---------------------------------------------------------------------------------------------------------------

/// What `calibrate` does about an XISF frame.
const XISF_HINT: &str = "`starloom calibrate` writes plain FITS unless --format xisf is given, so run it again without that option";
/// What to do about a compressed frame.
const COMPRESSED_HINT: &str = "give measure the plain FITS frames `starloom calibrate` writes, or decompress this one first";

/// The refusal of a frame Measure cannot read (P2-R11): an XISF file or a compressed one, by name or by magic bytes,
/// as `(what it is, what to do)`. `None` for anything else, which the plane reader then judges.
fn unsupported_format(path: &Path) -> Option<(&'static str, &'static str)> {
    let ext = path.extension().and_then(|e| e.to_str()).map(str::to_ascii_lowercase);
    if ext.as_deref() == Some("xisf") {
        return Some(("an XISF file", XISF_HINT));
    }
    if matches!(ext.as_deref(), Some("fz" | "gz")) {
        return Some(("a compressed file", COMPRESSED_HINT));
    }
    let mut magic = [0u8; 8];
    let read = std::fs::File::open(path).and_then(|mut f| f.read_exact(&mut magic));
    match read {
        Ok(()) if magic[..2] == [0x1f, 0x8b] => Some(("a gzip-compressed file", COMPRESSED_HINT)),
        Ok(()) if &magic == b"XISF0100" => Some(("an XISF file", XISF_HINT)),
        _ => None,
    }
}

/// A header card's number by the key as written (Athenaeum reads `FitsHeader::get_f64` with the configured key and does
/// not normalise it): the key map holds the cards' keywords trimmed and upper-cased, as `FitsHeader` does, so a key
/// that normalisation would change (`ssweight`, `SSWEIGHT `) matches no card, exactly as it matches none there. The one
/// divergence is a mixed-case `HIERARCH` keyword, which `FitsHeader` keeps as written and the map upper-cases.
fn number_as_written(map: &HeaderKeyMap, key: &str) -> Option<f64> {
    if normalize_keyword(key).as_deref() != Some(key) {
        return None;
    }
    map.number(key)
}

/// A calibrated frame's gain in e- per calibrated unit: [`GAIN_CARD`], else `EGAIN` times `SLM_CSCL` (P2-R7), when the
/// cards are present and the figure is a positive number; otherwise none, and the measurement looks for a gain itself. An unreadable
/// header is logged and gives none.
fn header_gain(path: &Path) -> Option<f64> {
    let map = match read_header_key_map(path) {
        Ok(map) => map,
        Err(e) => {
            tracing::warn!(path = %path.display(), error = %format!("{e:#}"), "snr: the header could not be read; no gain");
            return None;
        }
    };
    let gain = number_as_written(&map, GAIN_CARD)
        .or_else(|| number_as_written(&map, "EGAIN").zip(slm_cscl(&map)).map(|(egain, cscl)| egain * cscl));
    if gain.is_none() {
        tracing::debug!(path = %path.display(), "snr: neither SLM_GAIN nor EGAIN with SLM_CSCL in the header; the measurement looks for the gain itself");
    }
    gain.filter(|g| g.is_finite() && *g > 0.0)
}

/// Why a frame's mosaic is unusable: the message the frame is excluded with, and whether the mosaic file is simply not
/// there (a folder calibrated before the mosaics were kept).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct MosaicError {
    /// The sentence the frame's reason carries.
    pub(crate) message: String,
    /// The kept mosaic is missing (as against unreadable or pattern-less).
    pub(crate) missing: bool,
}

/// The calibrated CFA mosaic of an OSC frame and its pattern, for the frame's one star list (spec §5.2). Whether a frame
/// is measured on a mosaic is decided by the FILE (its planes, its Bayer pattern, `SLM_CDBM`), never by its name:
///
/// - three planes carrying `SLM_CDBM` are a frame `calibrate` debayered: the list is measured on the mosaic
///   `c_<stem>.fits` it kept beside it ([`keeps_mosaic_for_measure`](crate::stacking::run_helpers::keeps_mosaic_for_measure)),
///   on the mosaic's green sites, never on the debayered planes;
/// - one plane with a Bayer pattern (a raw CFA, or a light calibrated with the debayer off) is its own mosaic, and takes
///   the same path: the same pixels give the same list whether or not the debayer ran;
/// - everything else (mono, or three planes no `calibrate` debayered, whatever the file is called) is measured on its
///   plane, `Ok(None)`.
///
/// A debayered frame whose mosaic is missing, or whose header has no CFA pattern, is an error: it is logged and
/// returned, and the caller excludes the frame with it. The planes are never measured instead (a silent fallback would
/// be another yardstick).
pub(crate) fn osc_mosaic(frame: &Path) -> Result<Option<(PathBuf, BayerPattern)>, MosaicError> {
    let fail = |message: String, missing: bool, mosaic: &Path| {
        tracing::error!(path = %frame.display(), mosaic = %mosaic.display(), reason = %message, "measure: the frame's calibrated mosaic is unusable");
        Err(MosaicError { message, missing })
    };
    let facts = match frame_facts(frame) {
        Ok(facts) => facts,
        Err(e) => return fail(format!("the frame's header could not be read: {e:#}"), false, frame),
    };
    match facts.planes {
        Some(1) => Ok(cfa_of(&facts).map(|geometry| (frame.to_path_buf(), bayer_for(geometry)))),
        Some(planes) if planes > 1 && is_debayered(frame) => {
            let Some(mosaic) = mosaic_of(frame) else {
                return fail(
                    format!(
                        "this frame was debayered by `starloom calibrate` but its name does not say which mosaic is its own (`c_<name>_d.fits` has `c_<name>.fits`); keep calibrate's names"
                    ),
                    false,
                    frame,
                );
            };
            if !mosaic.is_file() {
                return fail(
                    format!(
                        "the calibrated mosaic {} of this debayered frame is missing; run `starloom calibrate` again (it keeps the mosaic of every frame it debayers)",
                        mosaic.display()
                    ),
                    true,
                    &mosaic,
                );
            }
            match frame_facts(&mosaic) {
                Ok(facts) => match cfa_of(&facts) {
                    Some(geometry) => Ok(Some((mosaic, bayer_for(geometry)))),
                    None => fail(format!("the calibrated mosaic {} carries no CFA pattern", mosaic.display()), false, &mosaic),
                },
                Err(e) => fail(format!("the calibrated mosaic {} could not be read: {e:#}", mosaic.display()), false, &mosaic),
            }
        }
        _ => Ok(None),
    }
}

/// Whether the frame's header carries `SLM_CDBM`, the card `calibrate` writes on a frame it debayered. An unreadable
/// header says no (the caller has read it already).
pub(crate) fn is_debayered(frame: &Path) -> bool {
    match read_header_key_map(frame) {
        Ok(map) => map.get(SLM_CDBM).is_some(),
        Err(e) => {
            tracing::warn!(path = %frame.display(), error = %format!("{e:#}"), "measure: the header could not be read; the frame is not taken for a debayered one");
            false
        }
    }
}

/// A reference outside the stack, measured on the fly (README): the frame's star list with the stack's Measure options,
/// the mosaic rule of [`osc_mosaic`] and the frame's own gain, as `measure` would have made it, and nothing written. The
/// list comes back with whether it is whole, which registration reads as it reads any frame's stored list.
pub(crate) fn measure_outside_the_stack(ctx: &Ctx<'_>, cfg: &AlgorithmConfig, file: &Path) -> Result<(Vec<StarFit>, bool)> {
    let opts = cfg.measure_options();
    let mosaic = osc_mosaic(file).map_err(|e| anyhow!("{}: {}", file.display(), e.message))?;
    let input = mosaic.as_ref().map(|(path, pattern)| MosaicInput { path, pattern: *pattern });
    let (measurement, fits) = measure_frame_full(file, input, &opts, Some(&ctx.pool), ctx.cancel, header_gain(file))
        .with_context(|| format!("cannot measure the reference {}", file.display()))?;
    let whole = measurement.channels.first().is_some_and(|c| c.whole);
    Ok((fits, whole))
}

/// One input frame on its way through the stage.
struct Member {
    /// The frame as the later stages read it, absolute: the one given, or its float copy where the stage leaves it.
    file: PathBuf,
    /// The file this stage reads: `file`, or the float copy before it is renamed into place.
    read: PathBuf,
    /// The light of whole numbers the float copy is made from.
    source: Option<PathBuf>,
    /// The frame's file stem, which names its products.
    stem: String,
    /// Why the frame is out before any pixel is read (unreadable); `None` when it will be measured.
    unreadable: Option<String>,
    /// `(width, height)`, from the plane reader.
    size: (usize, usize),
    /// The gain its measurement runs with.
    gain: Option<f64>,
}

/// What a worker leaves of one measured frame: the measurement and the files it wrote (relative to the stage folder).
struct Measured {
    measurement: FrameMeasurement,
    files: Vec<PathBuf>,
    warnings: Vec<String>,
}

/// Runs `work(0)`, `work(1)`, ... `work(jobs - 1)` on the current rayon pool, at most `concurrency` at once, and returns
/// the results by index. A job not started when the caller's cancel flag was raised is `None`.
pub(crate) fn fan_out<T: Send>(
    ctx: &Ctx<'_>,
    jobs: usize,
    concurrency: usize,
    work: impl Fn(usize) -> T + Sync,
) -> Vec<Option<T>> {
    let next = AtomicUsize::new(0);
    let results: Mutex<Vec<Option<T>>> = Mutex::new((0..jobs).map(|_| None).collect());
    rayon::scope(|scope| {
        for _ in 0..concurrency.clamp(1, jobs.max(1)) {
            scope.spawn(|_| loop {
                if ctx.check_cancelled().is_err() {
                    return;
                }
                let i = next.fetch_add(1, Ordering::Relaxed);
                if i >= jobs {
                    return;
                }
                let out = work(i);
                results.lock().unwrap_or_else(std::sync::PoisonError::into_inner)[i] = Some(out);
            });
        }
    });
    results.into_inner().unwrap_or_else(std::sync::PoisonError::into_inner)
}

// ---------------------------------------------------------------------------------------------------------------
// The products of a measured frame
// ---------------------------------------------------------------------------------------------------------------

/// A number as the CSV files hold it: shortest round-trip text, empty when it is not finite.
fn num(v: f64) -> String {
    if v.is_finite() {
        v.to_string()
    } else {
        String::new()
    }
}

/// A CSV field, quoted when it holds a separator, a quote or a line break.
fn csv_field(text: &str) -> String {
    if text.contains([',', '"', '\n', '\r']) {
        format!("\"{}\"", text.replace('"', "\"\""))
    } else {
        text.to_string()
    }
}

/// The columns of a per-star CSV, in order: every [`StarFit`] field (`flags` as the `.athf` byte, then its names).
const STAR_COLUMNS: [&str; 28] = [
    "x",
    "y",
    "background",
    "amplitude",
    "fwhm_x",
    "fwhm_y",
    "fwtm_x",
    "fwtm_y",
    "theta",
    "beta",
    "residual",
    "signal",
    "area",
    "peak5",
    "sky_ring",
    "sky_ring_sigma",
    "sky_ring_n",
    "snr",
    "ap0",
    "ap1",
    "ap2",
    "ap3",
    "ap4",
    "ap5",
    "ap6",
    "hfr",
    "flags",
    "flag_names",
];

fn write_stars_csv(path: &Path, fits: &[StarFit]) -> std::io::Result<()> {
    let mut text = STAR_COLUMNS.join(",");
    text.push('\n');
    for f in fits {
        let mut row = vec![
            num(f.x),
            num(f.y),
            num(f.background),
            num(f.amplitude),
            num(f.fwhm_x),
            num(f.fwhm_y),
            num(f.fwtm_x),
            num(f.fwtm_y),
            num(f.theta),
            num(f.beta),
            num(f.residual),
            num(f.signal),
            num(f.area),
            num(f.peak5),
            num(f.sky_ring),
            num(f.sky_ring_sigma),
            f.sky_ring_n.to_string(),
            num(f.snr),
        ];
        row.extend(f.ap.map(num));
        row.extend([
            num(f.hfr),
            f.flags.0.to_string(),
            f.flags.names().join("|"),
        ]);
        text.push_str(&row.join(","));
        text.push('\n');
    }
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(path, text)
}

/// Writes one measured frame's `.p0.athf` star list (and its star CSV per plane when asked) into `dir`. A write that fails
/// is a warning here, never silent, and the frame has no list: a consumer that needs it (registration, weights, LN)
/// refuses the frame with the missing list named; nothing falls back to a detection of its own.
fn persist(dir: &Path, stem: &str, whole: bool, fits: &[Vec<StarFit>], stars_csv: bool) -> (Vec<PathBuf>, Vec<String>) {
    let mut files = Vec::new();
    let mut warnings = Vec::new();
    for (plane, plane_fits) in fits.iter().enumerate() {
        // The frame's one star list is `.p0.athf`: every consumer (registration, weights, LN) reads that file only.
        if plane == 0 {
            let target = athf_in(dir, stem, plane);
            match write_fits(&target, whole, plane_fits) {
                Ok(()) => files.push(target.strip_prefix(dir).map(Path::to_path_buf).unwrap_or(target)),
                Err(e) => {
                    tracing::warn!(path = %target.display(), error = %e, "fits artifact write failed; the frame has no star list");
                    warnings.push(format!("{}: the star fits of the frame could not be written ({e})", stem));
                }
            }
        }
        if stars_csv {
            let target = stars_in(dir, stem, plane);
            match write_stars_csv(&target, plane_fits) {
                Ok(()) => files.push(target.strip_prefix(dir).map(Path::to_path_buf).unwrap_or(target)),
                Err(e) => {
                    tracing::warn!(path = %target.display(), error = %e, "star csv write failed");
                    warnings.push(format!("{}: the star list of plane {plane} could not be written ({e})", stem));
                }
            }
        }
    }
    (files, warnings)
}

// ---------------------------------------------------------------------------------------------------------------
// The stage
// ---------------------------------------------------------------------------------------------------------------

/// Measures `frames` (calibrated plain-FITS frames) and writes `<work>/measure/` ([module docs](self)).
///
/// `cfg` is the effective config; the stage reads its `measurement` (the star limit, the detection threshold, the weight
/// mode, formula and keyword), `selection` and the scale estimator of `normalization`. The frames are taken in this
/// order (`DATE-OBS` of the raw light, then input position), and the manifest entry records that order.
///
/// `gain` is `--gain`, for every frame: e- per calibrated unit of a float file, e- per ADU of an integer one. Without it a frame's gain is
/// `SLM_GAIN`, else `EGAIN` times `SLM_CSCL`, from its header, and a run with frames that have neither says so once.
/// `stars_csv` adds a CSV of every accepted star per plane.
///
/// A frame of whole numbers is written to `<work>/float/<stem>.fits` as 32-bit float from 0 to 1 and measured there: the
/// report's row names the copy, and the light it was made from as its `source`. One whose header does not tell its scale
/// refuses the whole run before any pixel is read.
///
/// A frame's exposure and date come from the raw light's facts the `calibrate` entry recorded for it, else from the
/// frame's own header; the weight keyword is read from the calibrated frame's header. `fwhm_arcsec` in `measure.csv`
/// needs the pixel size and focal length of those facts and is empty without them.
///
/// A frame whose measurement fails, or whose header cannot be read, is excluded with the reason and a warning and the
/// run goes on; one that is XISF or compressed refuses the whole run, and so does a run in which no frame could be
/// measured (nothing is written then). A group with fewer than 3 included frames is warned about: Athenaeum's run
/// skips such a group, and a stack needs the 3. The returned report is what `measure.json` holds: measurements before
/// the fold, weights and selection after it. The products are built in `<work>/measure.part/` and renamed into place
/// together with the manifest entry ([`commit_stage`]), so a failure or a cancel leaves no entry and no half-written
/// folder. Everything that decodes a pixel or fits a star runs on the context's pool.
pub fn measure(
    ctx: &Ctx<'_>,
    cfg: &AlgorithmConfig,
    frames: &[PathBuf],
    gain: Option<f64>,
    stars_csv: bool,
) -> Result<MeasureReport> {
    if frames.is_empty() {
        refuse!("no frames to measure");
    }
    if let Some(g) = gain {
        if !g.is_finite() || g <= 0.0 {
            refuse!("--gain must be a positive number, got {g}");
        }
    }
    let work = std::path::absolute(ctx.work_dir).with_context(|| format!("cannot make {} absolute", ctx.work_dir.display()))?;
    let mut files: Vec<PathBuf> = Vec::with_capacity(frames.len());
    for frame in frames {
        let abs = std::path::absolute(frame).with_context(|| format!("cannot make {} absolute", frame.display()))?;
        if let Some((what, hint)) = unsupported_format(&abs) {
            refuse!("{}: measure reads plain FITS only, and this is {what}; {hint}", abs.display());
        }
        files.push(abs);
    }
    // Two frames with one stem would write one product twice.
    let mut seen: BTreeMap<String, &Path> = BTreeMap::new();
    for file in &files {
        if let Some(first) = seen.insert(frame_stem(file).to_lowercase(), file) {
            refuse!("{} and {} have the same name apart from the extension; their products would overwrite each other", first.display(), file.display());
        }
    }
    ctx.check_cancelled()?;

    // Everything below decodes or fits on the caller's pool, never rayon's global one (SL-9).
    ctx.pool.install(|| run(ctx, cfg, &work, files, gain, stars_csv))
}

fn run(
    ctx: &Ctx<'_>,
    cfg: &AlgorithmConfig,
    work: &Path,
    files: Vec<PathBuf>,
    gain: Option<f64>,
    stars_csv: bool,
) -> Result<MeasureReport> {
    // The raw lights' facts: exposure and date (P2-R3), and the pixel scale.
    let manifest = Manifest::load(ctx.work_dir)?;
    // A frame whose header cannot be read has no facts; the plane reader then excludes it with its own reason, as
    // Athenaeum excludes a calibrated frame it cannot read, and the run goes on.
    let mut sources: FrameMap<FrameFacts> = FrameMap::new();
    for file in &files {
        match source_facts(&manifest, std::slice::from_ref(file)) {
            Ok(one) => sources.extend(one),
            Err(e) => {
                tracing::warn!(path = %file.display(), error = %format!("{e:#}"), "frame header facts could not be read; the frame has none");
                sources.insert(file.clone(), FrameFacts::default());
            }
        }
    }
    let facts: Vec<FrameFacts> = files.iter().map(|f| sources[f].clone()).collect();
    let order = order_lights(&files, &facts)?;
    let files: Vec<PathBuf> = order.iter().map(|&i| files[i].clone()).collect();

    let opts = cfg.measure_options();

    // What each frame is: its size and planes, and its gain.
    let float_final = float_dir(work);
    let float_part = part_path(&float_final);
    let mut members: Vec<Member> = Vec::with_capacity(files.len());
    for file in &files {
        let mut whole = false;
        let (unreadable, size) = match PlaneReader::open(file) {
            Ok(r) if r.channels() > 0 => {
                whole = needs_a_copy(file, &r)?;
                (None, (r.width(), r.height()))
            }
            Ok(_) => (Some("calibrated frame has no planes".to_string()), (0, 0)),
            Err(e) => (Some(format!("calibrated frame unreadable: {e}")), (0, 0)),
        };
        let stem = frame_stem(file).to_string();
        members.push(if whole {
            let name = format!("{stem}.fits");
            let copy = float_final.join(&name);
            sources.insert(copy.clone(), sources[file].clone());
            // its gain is read off the copy, once that is written
            Member { file: copy, read: float_part.join(name), source: Some(file.clone()), stem, unreadable, size, gain: None }
        } else {
            let gain = if unreadable.is_none() { gain.or_else(|| header_gain(file)) } else { None };
            Member { file: file.clone(), read: file.clone(), source: None, stem, unreadable, size, gain }
        });
    }
    let copies = members.iter().any(|m| m.source.is_some());
    // The folder as the file system resolves it: another spelling or a link names the same files.
    let float_real = float_final.canonicalize().ok();
    let in_float = |file: &Path| {
        let within = |p: &Path| p.canonicalize().is_ok_and(|p| float_real.as_ref().is_some_and(|dir| p.starts_with(dir)));
        within(file) || file.parent().is_some_and(within)
    };
    if let Some(given) = members.iter().map(|m| m.source.as_ref().unwrap_or(&m.file)).find(|f| copies && in_float(f)) {
        refuse!(
            "{}: this run writes {} again, with the float copy of every light of whole numbers, and the file would be lost; \
             give measure the light it was made from, or move it to another folder",
            given.display(),
            float_final.display()
        );
    }
    // One user-facing warning: the sentence to the progress sink and the log, once ([`warn_user`]).
    let warn = |message: &str| warn_user(ctx, message);
    for m in members.iter().filter(|m| m.unreadable.is_some()) {
        let reason = m.unreadable.as_deref().unwrap_or_default();
        warn(&format!("{}: {reason}; the frame is excluded", m.file.display()));
    }
    let measurable: Vec<usize> = (0..members.len()).filter(|&i| members[i].unreadable.is_none()).collect();

    let final_dir = measure_dir(work);
    let part_dir = part_path(&final_dir);
    remove_dir_if_present(&part_dir)?;
    remove_dir_if_present(&float_part)?;
    let clean = || {
        for dir in [&part_dir, &float_part] {
            if let Err(e) = remove_dir_if_present(dir) {
                tracing::warn!(path = %dir.display(), error = %format!("{e:#}"), "cannot remove a half-written stage folder");
            }
        }
    };
    std::fs::create_dir_all(&part_dir).with_context(|| format!("cannot create {}", part_dir.display()))?;
    let built = (|| -> Result<(MeasureReport, Vec<PathBuf>)> {
        write_float_copies(ctx, cfg, &mut members, gain)?;
        for m in members.iter().filter(|m| m.source.is_some()) {
            sources.insert(m.read.clone(), sources[&m.file].clone());
        }
        let (report, csv, produced) = build(ctx, cfg, &opts, &members, &measurable, &sources, &part_dir, stars_csv, &warn)?;
        report.write(&part_dir.join(MEASURE_REPORT_FILE))?;
        std::fs::write(part_dir.join(MEASURE_CSV_FILE), csv).with_context(|| format!("cannot write {}", MEASURE_CSV_FILE))?;
        ctx.check_cancelled()?;
        Ok((report, produced))
    })();
    let (report, mut produced) = match built {
        Ok(v) => v,
        Err(e) => {
            clean();
            return Err(e);
        }
    };

    let mut products = vec![final_dir.join(MEASURE_REPORT_FILE), final_dir.join(MEASURE_CSV_FILE)];
    produced.sort();
    products.extend(produced.into_iter().map(|rel| final_dir.join(rel)));
    // The report last: it names the copies ([`commit_stage`]).
    let mut moves = Vec::new();
    if copies {
        products.extend(members.iter().filter(|m| m.source.is_some()).map(|m| m.file.clone()));
        moves.push((float_part.clone(), float_final));
    }
    moves.push((part_dir.clone(), final_dir));
    let entry = Entry::new(Stage::Measure, cfg, files, products);
    if let Err(e) = commit_stage(ctx.work_dir, &moves, entry) {
        clean();
        return Err(e);
    }
    tracing::info!(
        frames = report.frames.len(),
        included = report.frames.iter().filter(|f| f.included).count(),
        "measure stage written"
    );
    Ok(report)
}

/// Writes the float copy of every member that needs one, as many at once as the memory budget holds, and reads the
/// member's gain: `gain` (`--gain`, e- per ADU of the light of whole numbers) in the copy's unit, else the copy's header.
/// A copy that cannot be made fails the stage.
fn write_float_copies(ctx: &Ctx<'_>, cfg: &AlgorithmConfig, members: &mut [Member], gain: Option<f64>) -> Result<()> {
    let jobs: Vec<(usize, PathBuf)> =
        members.iter().enumerate().filter_map(|(i, m)| m.source.clone().map(|source| (i, source))).collect();
    if jobs.is_empty() {
        return Ok(());
    }
    let cfg_hash = config_hash(cfg);
    let concurrency = frames_at_once(ctx, jobs.iter().map(|&(i, _)| members[i].size));
    let written = fan_out(ctx, jobs.len(), concurrency, |k| {
        let (i, source) = &jobs[k];
        write_float_copy(source, &members[*i].read, &cfg_hash)
    });
    ctx.check_cancelled()?;
    for ((i, source), full) in jobs.iter().zip(written) {
        let full = full
            .ok_or_else(|| anyhow!("cancelled"))?
            .with_context(|| format!("{}: cannot be brought from whole numbers to 0 to 1", source.display()))?;
        members[*i].gain = gain.map(|g| g * full).or_else(|| header_gain(&members[*i].read));
    }
    Ok(())
}

/// How many frames of these sizes are worked on at once: the context's memory budget over the working set of the largest
/// ([`MEASURE_PLANES_RESIDENT`]), at most one per thread.
fn frames_at_once(ctx: &Ctx<'_>, sizes: impl Iterator<Item = (usize, usize)>) -> usize {
    let (max_w, max_h) = sizes.fold((0u64, 0u64), |(w, h), size| (w.max(size.0 as u64), h.max(size.1 as u64)));
    let working_set = MEASURE_PLANES_RESIDENT * max_w * max_h * 4;
    usize::try_from(ctx.memory_budget_bytes / working_set.max(1)).unwrap_or(usize::MAX).clamp(1, ctx.pool.current_num_threads().max(1))
}

/// Removes a folder a killed run left, when there is one.
fn remove_dir_if_present(dir: &Path) -> Result<()> {
    match std::fs::remove_dir_all(dir) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(e).with_context(|| format!("cannot clear {}", dir.display())),
    }
}

/// The measurement proper: every measurable frame measured into `dir`, then the weights and selection. Returns the report
/// `measure.json` holds, the text of `measure.csv` and the files written (relative to the stage folder).
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn build(
    ctx: &Ctx<'_>,
    cfg: &AlgorithmConfig,
    opts: &MeasureOptions,
    members: &[Member],
    measurable: &[usize],
    sources: &FrameMap<FrameFacts>,
    dir: &Path,
    stars_csv: bool,
    warn: &dyn Fn(&str),
) -> Result<(MeasureReport, String, Vec<PathBuf>)> {
    let mut report = MeasureReport::new(cfg.clone(), recorded_versions());
    report.frames = members
        .iter()
        .map(|m| MeasureFrame {
            // what this stage reads, until the frames are weighed (the keyword weight reads the header)
            file: m.read.clone(),
            source: m.source.clone(),
            measurement: None,
            weight: None,
            included: false,
            reason: m.unreadable.clone(),
            measure_floored: false,
            folded_from: Vec::new(),
        })
        .collect();
    let mut produced: Vec<PathBuf> = Vec::new();

    let concurrency = frames_at_once(ctx, measurable.iter().map(|&i| members[i].size));
    let total = measurable.len();
    let done = AtomicUsize::new(0);
    let tick = |units: usize| {
        let n = done.fetch_add(units, Ordering::Relaxed) + units;
        ctx.progress.step("measure", n, total);
    };
    let exclude = |report: &mut MeasureReport, i: usize, reason: String| {
        tracing::warn!(path = %members[i].file.display(), reason = %reason, "frame excluded");
        report.frames[i].included = false;
        report.frames[i].reason = Some(reason);
    };

    let missing_mosaics = AtomicUsize::new(0);
    {
        let results = fan_out(ctx, measurable.len(), concurrency, |k| {
            let m = &members[measurable[k]];
            let out = osc_mosaic(&m.read)
                .map_err(|e| {
                    if e.missing {
                        missing_mosaics.fetch_add(1, Ordering::Relaxed);
                    }
                    format!("{FAILED}: {}", e.message)
                })
                .and_then(|mosaic| {
                    let input = mosaic.as_ref().map(|(path, pattern)| MosaicInput { path, pattern: *pattern });
                    measure_frame_full(&m.read, input, opts, Some(&ctx.pool), ctx.cancel, m.gain).map_err(|e| format!("{FAILED}: {e}"))
                })
                .map(|(measurement, fits)| {
                    // The frame's ONE list is written for every plane as before (Task 11c settles the files).
                    let by_plane = vec![fits; measurement.channels.len()];
                    let whole = measurement.channels.first().is_some_and(|c| c.whole);
                    let (files, warnings) = persist(dir, &m.stem, whole, &by_plane, stars_csv);
                    Measured { measurement, files, warnings }
                });
            tick(1);
            out
        });
        ctx.check_cancelled()?;
        for (k, res) in results.into_iter().enumerate() {
            let i = measurable[k];
            match res.ok_or_else(|| anyhow!("cancelled"))? {
                Ok(done) => take(&mut report, i, done, &mut produced, warn),
                Err(message) => exclude(&mut report, i, message),
            }
        }
    }

    // A measure in which no frame was measured has nothing to store: it fails, naming why each frame is out.
    if report.frames.iter().all(|f| f.measurement.is_none()) {
        let reasons: Vec<String> = report
            .frames
            .iter()
            .map(|f| format!("{}: {}", f.source.as_ref().unwrap_or(&f.file).display(), f.reason.as_deref().unwrap_or("not measured")))
            .collect();
        // Every frame out for want of its kept mosaic (a folder calibrated before they were kept) is an input the user
        // must change: a refusal, as for any product a stage needs that is not there.
        if missing_mosaics.load(Ordering::Relaxed) == members.len() {
            refuse!("no frame could be measured: {}", reasons.join("; "));
        }
        bail!("no frame could be measured: {}", reasons.join("; "));
    }

    // By the gain each frame was measured with.
    let measured: Vec<&FrameMeasurement> = report.frames.iter().filter_map(|f| f.measurement.as_ref()).collect();
    let unstated = measured.iter().filter(|m| m.gain_e_per_unit.is_none()).count();
    if unstated > 0 {
        warn(&format!(
            "{unstated} of {} frames state no gain in their own unit (SLM_GAIN, or EGAIN with SLM_CSCL), so they were measured \
             with an uncertain one (EGAIN alone, else estimated from the pixels); give --gain to state it",
            measured.len()
        ));
    }

    // Weights and selection over what was measured; the stored measurements stay as the module made them.
    let mut finished = finish(&report, cfg, sources);
    for ((stored, done), m) in report.frames.iter_mut().zip(&mut finished.frames).zip(members) {
        stored.file = m.file.clone();
        done.file = m.file.clone();
        stored.weight = done.weight.clone();
        stored.included = done.included;
        stored.reason = done.reason.clone();
        stored.measure_floored = done.measure_floored;
    }
    report.group_c = finished.group_c.clone();
    let included = report.frames.iter().filter(|f| f.included).count();
    if included < 3 {
        warn(&format!("only {included} of {} frames are included; a stack needs at least 3", report.frames.len()));
    }
    let csv = measure_csv(&finished, sources);
    Ok((report, csv, produced))
}

/// Records a measured frame in the report and its files in `produced`; the worker's warnings are raised here.
fn take(report: &mut MeasureReport, i: usize, done: Measured, produced: &mut Vec<PathBuf>, warn: &dyn Fn(&str)) {
    report.frames[i].measurement = Some(done.measurement);
    produced.extend(done.files);
    for w in &done.warnings {
        warn(w);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Weights and selection
// ---------------------------------------------------------------------------------------------------------------

/// The weight keyword's value in a calibrated frame's header, by the key as written ([`number_as_written`]); `None`
/// when the header is unreadable (logged: the frame then has no weight) or the card is missing.
fn keyword_value(path: &Path, keyword: &str) -> Option<f64> {
    let map: HeaderKeyMap = match read_header_key_map(path) {
        Ok(map) => map,
        Err(e) => {
            tracing::warn!(path = %path.display(), keyword, error = %format!("{e:#}"), "weight keyword: the header could not be read; no value");
            return None;
        }
    };
    number_as_written(&map, keyword)
}

/// Puts the planes a fold substituted back to the values the module measured (each row's `folded_from`), and clears
/// the records: the report is then what `measure` stored, apart from [`MeasureReport::folded`] and `group_c`, which
/// `finish` sets again. The records sit on their own frame's row, so a report whose frames were removed or reordered
/// unfolds each frame by its own figures. A record that names no plane of its frame is logged and skipped.
fn unfold(report: &mut MeasureReport) {
    for f in &mut report.frames {
        for p in std::mem::take(&mut f.folded_from) {
            match f.measurement.as_mut().and_then(|m| m.channels.get_mut(p.plane)) {
                Some(c) => {
                    c.tflux = p.tflux;
                    c.tmean_flux = p.tmean_flux;
                    c.psf_signal_weight = p.psf_signal_weight;
                    c.psf_snr = p.psf_snr;
                    c.aperture_correction_group = None;
                }
                None => tracing::warn!(file = %f.file.display(), plane = p.plane, "measure: a folded plane is not in its frame; skipped"),
            }
        }
    }
}

/// The second half of Athenaeum's `measure_group_finish`, over the stored measurements: the group's aperture-correction
/// fold, the weights of `cfg.measurement.weight_mode`, and the selection of `cfg.selection`. Returns a copy of `report`
/// with `config` set to `cfg`, every measured frame's measurement **folded** (a plane at the fit-call floor takes its
/// channel's median aperture correction), and its `weight`, `included`, `reason` and `measure_floored` recomputed; a frame
/// with no measurement keeps its reason. `group_c` holds the per-plane inputs of the fold.
///
/// `report` holds the module's values, as `measure.json` stores them. The result is marked
/// [`folded`](MeasureReport::folded) and records the values the fold replaced (each row's
/// [`MeasureFrame::folded_from`]). A report that is already marked is put back to its measured values first and
/// folded again under `cfg`, so the fold, which depends on which frames the selection's gross bars leave out, is
/// always the one `cfg` gives: finishing a result under other bars gives exactly what finishing the measured report
/// under those bars gives. `sources` gives each frame's raw-light facts by the frame's path: the exposure the
/// exposure weight reads comes from there (a frame with no entry has none), and a caller takes the map from the
/// manifest ([`source_facts`]). The keyword weight reads the calibrated frame's header, as Athenaeum's run does.
pub fn finish(report: &MeasureReport, cfg: &AlgorithmConfig, sources: &FrameMap<FrameFacts>) -> MeasureReport {
    let mut out = report.clone();
    out.config = cfg.clone();
    // A folded report is put back to the values the module measured before the fold is made again: the fold depends on
    // which frames the selection's gross bars leave out (`gross_fault`), so a fold made under other bars is not reused
    // (Athenaeum issue #29, Codex r2). The values the fold replaced are restored exactly, so a re-finish gives the bits
    // a direct finish under `cfg` gives.
    unfold(&mut out);
    out.folded = true;
    out.group_c.clear();
    for f in &mut out.frames {
        if f.measurement.is_some() {
            f.weight = None;
            f.included = false;
            f.reason = None;
            f.measure_floored = false;
        }
    }

    // The fold: one channel at a time, over every measured member (never narrowed to the included ones), except a frame
    // that fails a gross bar of its own Measure (`gross_fault`, Athenaeum issue #29): it donates no `c` and takes none,
    // as in the run's `measure_group_finish`.
    let channels = out.frames.iter().filter_map(|f| f.measurement.as_ref()).map(|m| m.channels.len()).max().unwrap_or(0);
    for plane in 0..channels {
        let kept = channel_c_inputs(
            out.frames
                .iter()
                .filter_map(|f| f.measurement.as_ref())
                .filter(|m| gross_fault(m, &cfg.selection).is_none())
                .filter_map(|m| m.channels.get(plane)),
        );
        let c = channel_c_summary(&kept);
        out.group_c.push(GroupC { plane, planes: c.planes, count: c.count, median: c.median, min: c.min, max: c.max });
        match (c.median, c.min, c.max) {
            (Some(median), Some(min), Some(max)) => tracing::info!(
                plane,
                planes = c.planes,
                count = c.count,
                aperture_correction = median,
                aperture_correction_min = min,
                aperture_correction_max = max,
                "measure: aperture correction resolved per channel"
            ),
            _ => tracing::info!(plane, planes = c.planes, count = c.count, "measure: aperture correction resolved per channel"),
        }
        // The values the substitution is about to replace (every plane that takes the group's `c`: at the floor, or a
        // not-measured plane that kept fits, outside the gross frames), which
        // `unfold` puts back; each goes onto the row of its own frame once the substitution happened.
        let before: Vec<(usize, FoldedPlane)> = out
            .frames
            .iter()
            .enumerate()
            .filter_map(|(frame, f)| Some((frame, f.measurement.as_ref()?)))
            .filter(|(_, m)| gross_fault(m, &cfg.selection).is_none())
            .filter_map(|(frame, m)| Some((frame, m.channels.get(plane)?)))
            .filter(|(_, c)| c.takes_group_c())
            .map(|(frame, c)| {
                (frame, FoldedPlane { plane, tflux: c.tflux, tmean_flux: c.tmean_flux, psf_signal_weight: c.psf_signal_weight, psf_snr: c.psf_snr })
            })
            .collect();
        let mut at_plane: Vec<&mut ChannelMeasurement> = out
            .frames
            .iter_mut()
            .filter_map(|f| f.measurement.as_mut())
            .filter(|m| gross_fault(m, &cfg.selection).is_none())
            .filter_map(|m| m.channels.get_mut(plane))
            .collect();
        if let Some((m, count)) = substitute_group_c(&mut at_plane) {
            for (frame, record) in before {
                out.frames[frame].folded_from.push(record);
            }
            tracing::info!(plane, count, aperture_correction = m, "measure: floored planes took the group channel's median aperture correction");
        }
    }

    // A non-finite location or scale takes the frame out of the weighing.
    let mut weigh: Vec<usize> = Vec::new();
    for (i, f) in out.frames.iter_mut().enumerate() {
        let Some(m) = &f.measurement else { continue };
        if m.channels.iter().any(|c| !c.location.is_finite() || !c.scale.is_finite()) {
            f.included = false;
            f.reason = Some(NON_FINITE.to_string());
            continue;
        }
        weigh.push(i);
    }
    if weigh.is_empty() {
        return out;
    }

    let mode = cfg.measurement.weight_mode;
    if mode == WeightMode::Keyword && normalize_keyword(&cfg.measurement.keyword).as_deref() != Some(cfg.measurement.keyword.as_str()) {
        tracing::warn!(
            keyword = %cfg.measurement.keyword,
            "weight keyword is not a card name as written (upper case, no surrounding space); no frame has a value"
        );
    }
    let keywords: Vec<Option<f64>> = weigh
        .iter()
        .map(|&i| if mode == WeightMode::Keyword { keyword_value(&out.frames[i].file, &cfg.measurement.keyword) } else { None })
        .collect();
    let (weights, reasons) = {
        let inputs: Vec<WeightInput> = weigh
            .iter()
            .zip(&keywords)
            .filter_map(|(&i, &keyword_value)| {
                let f = &out.frames[i];
                Some(WeightInput {
                    measurement: f.measurement.as_ref()?,
                    exposure_s: sources.get(&f.file).and_then(|s| s.exptime_s),
                    keyword_value,
                    kept: false, // the CLI keeps nothing
                })
            })
            .collect();
        // A gross frame sets no maximum and weighs 0 (`compute_group_weights`), so it never floors a healthy frame.
        let w = compute_group_weights(&inputs, mode, &cfg.measurement.formula, &vec![false; inputs.len()], &cfg.selection);
        let manual = vec![false; inputs.len()];
        // The PSF family's 5 % floor is applied to the anchor-compared weight after registration; here only a weight of zero
        // is refused.
        let sel = if defers_weight_gate(mode) {
            select_frames_deferring_weight_gate(&inputs, &w, &manual, &cfg.selection)
        } else {
            select_frames(&inputs, &w, &manual, &cfg.selection)
        };
        (w, sel)
    };
    for (k, &i) in weigh.iter().enumerate() {
        let f = &mut out.frames[i];
        match &reasons[k] {
            Some(reason) => {
                f.included = false;
                f.reason = Some(reason.clone());
                tracing::warn!(path = %f.file.display(), reason = %reason, "frame excluded");
            }
            None => {
                f.included = true;
                // The deferred floor will judge the frame after registration; the reference pick must not see it. Only the
                // floor is stored: the measured preference is evaluated at each pick (issue #38, Codex r3), `register::pick_auto`.
                f.measure_floored = defers_weight_gate(mode) && weight_gate(&weights[k], &cfg.selection).is_some();
            }
        }
        tracing::debug!(path = %f.file.display(), weight = weights[k].normalized_mean, included = f.included, "frame measured");
        f.weight = Some(weights[k].clone());
    }
    out
}

/// `measure.csv`: one row per frame and channel with the folded values of `finished`, in [`MEASURE_CSV_COLUMNS`] order.
/// A frame with no measurement gets one row with its reason. `fwhm_arcsec` is `fwhm_px` times the pixel scale of the
/// raw light's pixel size and focal length, empty without them; `weight` is the channel's normalized weight; a
/// non-finite number is empty.
fn measure_csv(finished: &MeasureReport, sources: &FrameMap<FrameFacts>) -> String {
    let mut text = MEASURE_CSV_COLUMNS.join(",");
    text.push('\n');
    for f in &finished.frames {
        let file = csv_field(&f.file.to_string_lossy());
        let reason = csv_field(f.reason.as_deref().unwrap_or(""));
        let scale = sources.get(&f.file).and_then(|s| header_pixel_scale_arcsec(s.xpixsz_um, s.focallen_mm));
        let tail = [f.included.to_string(), reason];
        let Some(m) = &f.measurement else {
            let mut row = vec![file, String::new()];
            row.extend(std::iter::repeat(String::new()).take(MEASURE_CSV_COLUMNS.len() - 4));
            row.extend(tail);
            text.push_str(&row.join(","));
            text.push('\n');
            continue;
        };
        for (ch, c) in m.channels.iter().enumerate() {
            let weight = f.weight.as_ref().and_then(|w| w.normalized.get(ch)).copied();
            let row = [
                file.clone(),
                ch.to_string(),
                c.fwhm_px.map(num).unwrap_or_default(),
                c.fwhm_px.and_then(|w| scale.map(|s| num(w * s))).unwrap_or_default(),
                c.eccentricity.map(num).unwrap_or_default(),
                c.stars_detected.to_string(),
                c.stars_fitted.to_string(),
                num(c.snr_weight),
                num(c.psf_signal_weight),
                num(c.psf_snr),
                num(c.noise),
                num(c.median),
                num(c.mad),
                num(c.location),
                num(c.scale),
                weight.map(num).unwrap_or_default(),
                tail[0].clone(),
                tail[1].clone(),
            ];
            text.push_str(&row.join(","));
            text.push('\n');
        }
    }
    text
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pipeline::weights::subset_measure;

    /// A plane the fold sees: measured (a fit), `c` its own aperture correction, the gross facts of a trailed frame when
    /// `gross` (Athenaeum issue #29).
    fn fold_plane(c: Option<f64>, gross: bool) -> FrameMeasurement {
        let plane = ChannelMeasurement {
            stars_fitted: 400.0,
            stars_unsaturated: 380.0,
            fwhm_px: Some(3.0),
            aperture_correction: c,
            aperture_se: c.map(|_| 0.01),
            aperture_stars: c.map(|_| 20),
            tflux: 1.0,
            tmean_flux: 1.0,
            psf_signal_weight: 1.0,
            psf_snr: 1.0,
            judged: if gross { 347 } else { 0 },
            streak_share: gross.then_some(0.7),
            streak_cover: if gross { 0.9 } else { 0.0 },
            ..ChannelMeasurement::default()
        };
        FrameMeasurement { width: 10, height: 10, channels: vec![plane], duration_ms: 0, gain_e_per_unit: None }
    }

    /// Athenaeum issue #29, Codex r1: the CLI's fold leaves a gross frame out of the donation and out of the take, as the
    /// run's `measure_group_finish` does. Healthy donors at 1.1 and 1.2, a gross donor at 1.5, a healthy floored plane
    /// and a gross floored plane: the healthy one takes 1.15 (the median of the healthy donors, not 1.2), and the gross
    /// one takes nothing.
    #[test]
    fn the_fold_leaves_a_gross_frame_out_of_the_donation_and_the_take() {
        let cfg = AlgorithmConfig::default();
        let report = fold_report(&cfg);
        assert!(gross_fault(report.frames[2].measurement.as_ref().unwrap(), &cfg.selection).is_some());
        assert!(gross_fault(report.frames[0].measurement.as_ref().unwrap(), &cfg.selection).is_none());
        let folded = finish(&report, &cfg, &FrameMap::default());
        let at = |i: usize| &folded.frames[i].measurement.as_ref().unwrap().channels[0];
        assert_eq!(folded.group_c[0].median, Some(1.15), "the gross donor gives no c");
        assert_eq!(folded.group_c[0].planes, 2);
        assert_eq!(at(3).aperture_correction_group, Some(1.15));
        assert_eq!(at(3).tflux.to_bits(), 1.15f64.to_bits());
        assert_eq!(at(4).aperture_correction_group, None, "the gross frame takes none");
        assert_eq!(at(4).tflux.to_bits(), 1.0f64.to_bits());
        assert_eq!(at(2).aperture_correction, Some(1.5), "its own c is left as measured");
    }

    /// The report of [`the_fold_leaves_a_gross_frame_out_of_the_donation_and_the_take`]: five one-plane frames.
    fn fold_report(cfg: &AlgorithmConfig) -> MeasureReport {
        let mut report = MeasureReport::new(cfg.clone(), BTreeMap::new());
        let planes = [(Some(1.1), false), (Some(1.2), false), (Some(1.5), true), (None, false), (None, true)];
        for (i, (c, gross)) in planes.into_iter().enumerate() {
            report.frames.push(MeasureFrame {
                file: PathBuf::from(format!("f{i}.fits")),
                source: None,
                measurement: Some(fold_plane(c, gross)),
                weight: None,
                included: false,
                reason: None,
                measure_floored: false,
                folded_from: Vec::new(),
            });
        }
        report
    }

    /// Athenaeum issue #29, Codex r2: the fold depends on the gross membership, so a folded report finished under other
    /// bars gives exactly what the measured report finished under those bars gives. Finishing with the trail bar off
    /// (the gross frame donates 1.5 and takes the median 1.2) and then that result with the defaults reads the healthy
    /// floored plane at 1.15 and the gross one untouched, bit for bit as a direct finish does; the other way round too.
    #[test]
    fn a_folded_report_finished_under_other_gross_bars_equals_the_direct_finish() {
        let defaults = AlgorithmConfig::default();
        let mut off = defaults.clone();
        off.selection.max_streak_share = None;
        let report = fold_report(&defaults);
        let json = |r: &MeasureReport| serde_json::to_string(r).unwrap();
        let sources = FrameMap::default();

        let trail_off = finish(&report, &off, &sources);
        assert_eq!(trail_off.group_c[0].median, Some(1.2), "with the bar off the gross frame donates");
        assert_eq!(trail_off.frames[4].measurement.as_ref().unwrap().channels[0].aperture_correction_group, Some(1.2));
        // the records sit on the rows of the frames they belong to (the two floored planes), none elsewhere
        let recorded: Vec<usize> = trail_off.frames.iter().enumerate().filter(|(_, f)| !f.folded_from.is_empty()).map(|(i, _)| i).collect();
        assert_eq!(recorded, vec![3, 4]);
        // the record is stored with the report: a folded report written and read back finishes the same
        let stored: MeasureReport = serde_json::from_str(&serde_json::to_string(&trail_off).unwrap()).unwrap();
        assert_eq!(stored.frames[3].folded_from, trail_off.frames[3].folded_from);
        assert_eq!(serde_json::to_string(&finish(&stored, &defaults, &sources)).unwrap(), serde_json::to_string(&finish(&report, &defaults, &sources)).unwrap());

        let direct = finish(&report, &defaults, &sources);
        let again = finish(&trail_off, &defaults, &sources);
        assert_eq!(again.group_c[0].median, Some(1.15));
        let at = |r: &MeasureReport, i: usize| r.frames[i].measurement.as_ref().unwrap().channels[0].clone();
        assert_eq!(at(&again, 3).tflux.to_bits(), 1.15f64.to_bits());
        assert_eq!(at(&again, 4).aperture_correction_group, None);
        assert_eq!(at(&again, 4).tflux.to_bits(), 1.0f64.to_bits());
        assert_eq!(json(&again), json(&direct));

        // and the other way: the defaults first, then the bar off
        let back = finish(&direct, &off, &sources);
        assert_eq!(json(&back), json(&trail_off));
        // the same bars again change nothing
        assert_eq!(json(&finish(&direct, &defaults, &sources)), json(&direct));
    }

    /// Four frames A, B, C, D with a figure of their own in every field the fold touches: A, B and D donate (1.1, 1.2,
    /// 1.3), C is a healthy floored plane that takes the donors' median. `order` permutes the rows.
    fn abcd_report(cfg: &AlgorithmConfig, order: [usize; 4]) -> MeasureReport {
        let mut report = MeasureReport::new(cfg.clone(), BTreeMap::new());
        let planes = [Some(1.1), Some(1.2), None, Some(1.3)];
        for &i in &order {
            let mut m = fold_plane(planes[i], false);
            let k = (i + 1) as f64;
            m.channels[0].tflux = 10.0 * k;
            m.channels[0].tmean_flux = 20.0 * k;
            m.channels[0].psf_signal_weight = 30.0 * k;
            m.channels[0].psf_snr = 40.0 * k;
            report.frames.push(MeasureFrame {
                file: std::env::temp_dir().join(format!("{}.fits", ["a", "b", "c", "d"][i])),
                source: None,
                measurement: Some(m),
                weight: None,
                included: false,
                reason: None,
                measure_floored: false,
                folded_from: Vec::new(),
            });
        }
        report
    }

    /// Athenaeum issue #29, Codex r3 and the Fable judge: the undo record is on the frame's own row, so removing a frame
    /// with `subset_measure` between two finishes leaves every other frame its own figures. Donors A, B and D and a
    /// floored C in the order A/B/C/D; finish, remove A, finish: the result equals finishing the original, unfolded,
    /// subset. Reversed rows give the same, and so does a serde round trip of the subset.
    #[test]
    fn finish_remove_a_frame_finish_equals_finishing_the_subset() {
        let cfg = AlgorithmConfig::default();
        let sources = FrameMap::default();
        let tmp = std::env::temp_dir();
        let json = |r: &MeasureReport| serde_json::to_string(r).unwrap();
        for order in [[0, 1, 2, 3], [3, 2, 1, 0]] {
            let original = abcd_report(&cfg, order);
            let folded = finish(&original, &cfg, &sources);
            let c_row = folded.frames.iter().find(|f| f.file == tmp.join("c.fits")).unwrap();
            assert_eq!(c_row.folded_from.len(), 1, "the floored C carries its own record");
            assert_eq!(folded.frames.iter().filter(|f| !f.folded_from.is_empty()).count(), 1);

            let keep = [tmp.join("b.fits"), tmp.join("c.fits"), tmp.join("d.fits")];
            let direct = finish(&subset_measure(&original, &keep).unwrap(), &cfg, &sources);
            let via = finish(&subset_measure(&folded, &keep).unwrap(), &cfg, &sources);
            assert_eq!(json(&via), json(&direct), "order {order:?}");
            let c = |r: &MeasureReport| r.frames.iter().find(|f| f.file == tmp.join("c.fits")).unwrap().measurement.as_ref().unwrap().channels[0].clone();
            let d = |r: &MeasureReport| r.frames.iter().find(|f| f.file == tmp.join("d.fits")).unwrap().measurement.as_ref().unwrap().channels[0].clone();
            assert_eq!(d(&via).tflux.to_bits(), 40.0f64.to_bits(), "D keeps its own flux");
            assert_eq!(c(&via).tflux.to_bits(), (30.0 * 1.25f64).to_bits(), "C takes the median of B and D once");

            // the subset written and read back
            let sub = subset_measure(&folded, &keep).unwrap();
            let stored: MeasureReport = serde_json::from_str(&serde_json::to_string(&sub).unwrap()).unwrap();
            assert_eq!(json(&finish(&stored, &cfg, &sources)), json(&direct), "order {order:?}, round trip");
        }
    }

    /// Athenaeum issue #38, Codex r1: a not-measured plane that takes the group's `c` is recorded in `folded_from` as a plane
    /// at floor is, so a second finish (or a finish after a subset) puts it back before it folds again and never applies
    /// `c` twice. Donors A and B at 1.2 and 1.3 (median 1.25) and a not-measured mono frame N with kept fits: finishing
    /// the folded result equals one direct finish, bit for bit, and so does a finish of a subset that keeps N.
    #[test]
    fn a_not_measured_plane_that_took_the_group_c_is_unfolded_by_the_next_finish() {
        let cfg = AlgorithmConfig::default();
        let sources = FrameMap::default();
        let json = |r: &MeasureReport| serde_json::to_string(r).unwrap();
        let mut report = MeasureReport::new(cfg.clone(), BTreeMap::new());
        for (i, c) in [Some(1.2), Some(1.3), None].into_iter().enumerate() {
            let mut m = fold_plane(c, false);
            if i == 2 {
                m.channels[0].fwhm_px = None;
                m.channels[0].eccentricity = None;
                m.channels[0].stars_fitted = 6.0;
            }
            m.channels[0].tflux = 8.0;
            m.channels[0].tmean_flux = 4.0;
            m.channels[0].psf_signal_weight = 2.0;
            m.channels[0].psf_snr = 3.0;
            report.frames.push(MeasureFrame {
                file: std::env::temp_dir().join(format!("n{i}.fits")),
                source: None,
                measurement: Some(m),
                weight: None,
                included: false,
                reason: None,
                measure_floored: false,
                folded_from: Vec::new(),
            });
        }
        let once = finish(&report, &cfg, &sources);
        let n = |r: &MeasureReport| r.frames.last().unwrap().measurement.as_ref().unwrap().channels[0].clone();
        assert_eq!(n(&once).aperture_correction_group, Some(1.25));
        assert_eq!(n(&once).tflux.to_bits(), (8.0f64 * 1.25).to_bits());
        assert_eq!(once.frames[2].folded_from.len(), 1, "the not-measured plane is recorded");
        let twice = finish(&once, &cfg, &sources);
        assert_eq!(n(&twice).tflux.to_bits(), (8.0f64 * 1.25).to_bits(), "c is applied once");
        assert_eq!(json(&twice), json(&once));
        // a stored and re-read folded report finishes the same too
        let stored: MeasureReport = serde_json::from_str(&json(&once)).unwrap();
        assert_eq!(json(&finish(&stored, &cfg, &sources)), json(&once));
        // a subset that keeps N and both donors
        let keep = [std::env::temp_dir().join("n0.fits"), std::env::temp_dir().join("n1.fits"), std::env::temp_dir().join("n2.fits")];
        let via = finish(&subset_measure(&once, &keep).unwrap(), &cfg, &sources);
        assert_eq!(json(&via), json(&once));
        // a subset that drops a donor leaves one peer: no fold, N back at its measured values
        let alone = [std::env::temp_dir().join("n0.fits"), std::env::temp_dir().join("n2.fits")];
        let direct = finish(&subset_measure(&report, &alone).unwrap(), &cfg, &sources);
        let via = finish(&subset_measure(&once, &alone).unwrap(), &cfg, &sources);
        assert_eq!(json(&via), json(&direct));
        assert_eq!(n(&via).tflux.to_bits(), 8.0f64.to_bits());
    }

    /// Athenaeum issue #38, Codex r1 and r3: a not-measured frame sets no weight maximum beside a measured frame, and
    /// `measure_floored` is the weight floor alone (the measured preference is evaluated at each pick, never stored).
    /// Three measured frames of raw weight 1 and a not-measured frame of 0.95 whose group `c` lifts it to 1.484, under a
    /// floor of 0.8: the not-measured frame is capped at 1 and none is floored. A group of not-measured frames alone is
    /// floored by its weight like any frame.
    #[test]
    fn a_not_measured_frame_sets_no_maximum_and_is_floored_by_its_weight_alone() {
        let mut cfg = AlgorithmConfig::default();
        cfg.selection.min_weight_fraction = 0.8;
        let sources = FrameMap::default();
        let frame = |i: usize, c: Option<f64>, measured: bool, w: f64| {
            let mut m = fold_plane(c, false);
            if !measured {
                m.channels[0].fwhm_px = None;
                m.channels[0].eccentricity = None;
                m.channels[0].stars_fitted = 6.0;
            }
            m.channels[0].psf_signal_weight = w;
            MeasureFrame {
                file: std::env::temp_dir().join(format!("r{i}.fits")),
                source: None,
                measurement: Some(m),
                weight: None,
                included: false,
                reason: None,
                measure_floored: false,
                folded_from: Vec::new(),
            }
        };
        let mut report = MeasureReport::new(cfg.clone(), BTreeMap::new());
        report.frames = vec![frame(0, Some(1.2), true, 1.0), frame(1, Some(1.3), true, 1.0), frame(2, Some(1.25), true, 1.0), frame(3, None, false, 0.95)];
        let done = finish(&report, &cfg, &sources);
        assert!(done.frames.iter().all(|f| f.included), "{:?}", done.frames.iter().map(|f| &f.reason).collect::<Vec<_>>());
        assert!(done.frames[..3].iter().all(|f| !f.measure_floored && f.weight.as_ref().unwrap().normalized_mean == 1.0));
        assert!(!done.frames[3].measure_floored, "the preference is not stored: the floor alone");
        assert_eq!(done.frames[3].weight.as_ref().unwrap().normalized_mean, 1.0, "capped at 1");
        // a group of not-measured frames alone: they are the candidates
        let mut only = MeasureReport::new(cfg.clone(), BTreeMap::new());
        only.frames = vec![frame(0, None, false, 1.0), frame(1, None, false, 0.9), frame(2, None, false, 0.1)];
        let done = finish(&only, &cfg, &sources);
        assert!(done.frames[..2].iter().all(|f| f.included && !f.measure_floored));
        assert!(done.frames[2].included && done.frames[2].measure_floored, "under the floor like any frame");
    }

    /// A header that cannot be read is logged, never dropped silently: the weight keyword and the gain both say so.
    #[test]
    fn an_unreadable_header_is_logged_and_gives_no_keyword_value_and_no_gain() {
        let dir = tempfile::tempdir().unwrap();
        let missing = dir.path().join("none.fits");
        let (value, logs) = crate::test_support::capture_logs(|| keyword_value(&missing, "SSWEIGHT"));
        assert_eq!(value, None);
        assert!(logs.contains("weight keyword: the header could not be read"), "{logs}");
        let (gain, logs) = crate::test_support::capture_logs(|| header_gain(&missing));
        assert_eq!(gain, None);
        assert!(logs.contains("snr: the header could not be read"), "{logs}");
    }

    /// A calibrated frame written with `cards`: `planes` planes of the unit-range fixture value.
    fn frame_with(path: &Path, planes: usize, cards: &[crate::fits_writer::Card]) {
        let data = vec![0.1f32; 8 * 8 * planes];
        crate::fits_writer::write_fits_f32(path, 8, 8, planes, &data, cards).unwrap();
    }

    fn card(key: &str, value: &str) -> crate::fits_writer::Card {
        crate::fits_writer::Card::new(key, crate::fits_writer::CardValue::Str(value.to_string())).unwrap()
    }

    fn cfa_cards() -> Vec<crate::fits_writer::Card> {
        vec![card("BAYERPAT", "RGGB")]
    }

    /// Whether a frame is measured on a mosaic is decided by the file (its planes, its Bayer pattern, `SLM_CDBM`), never
    /// by its name: a debayered frame whose kept mosaic is missing is an error, logged and returned (never the debayered
    /// planes measured in its place), and the error says the mosaic is missing.
    #[test]
    fn a_debayered_frame_without_its_mosaic_is_an_error_logged_and_returned() {
        let dir = tempfile::tempdir().unwrap();
        let frame = dir.path().join("c_Light_0001_d.fits");
        frame_with(&frame, 3, &[card("SLM_CDBM", "VNG")]);
        let (got, logs) = crate::test_support::capture_logs(|| osc_mosaic(&frame));
        let error = got.unwrap_err();
        assert!(error.message.contains("c_Light_0001.fits") && error.message.contains("missing") && error.missing, "{error:?}");
        assert!(logs.contains("the frame's calibrated mosaic is unusable"), "{logs}");
        // A mosaic that is there but carries no CFA pattern is an error too, not a missing one.
        frame_with(&dir.path().join("c_Light_0001.fits"), 1, &[]);
        let error = osc_mosaic(&frame).unwrap_err();
        assert!(error.message.contains("no CFA pattern") && !error.missing, "{error:?}");
    }

    /// The file decides: three planes without `SLM_CDBM` and a mono plane are measured on their plane whatever they are
    /// called (`c_X_d` included); a one-plane frame with a Bayer pattern is its own mosaic; a debayered frame is paired
    /// with the mosaic named after it.
    #[test]
    fn the_mosaic_of_a_frame_is_decided_by_the_file_not_its_name() {
        let dir = tempfile::tempdir().unwrap();
        let at = |name: &str| dir.path().join(name);
        frame_with(&at("c_M42_d.fits"), 1, &[]);
        assert_eq!(osc_mosaic(&at("c_M42_d.fits")), Ok(None), "a mono light named M42_d is mono");
        frame_with(&at("rgb_d.fits"), 3, &[]);
        assert_eq!(osc_mosaic(&at("rgb_d.fits")), Ok(None), "three planes with no SLM_CDBM are no debayered light");
        frame_with(&at("c_Light_0002.fits"), 1, &[]);
        assert_eq!(osc_mosaic(&at("c_Light_0002.fits")), Ok(None));
        // One plane with a Bayer pattern (a raw CFA, or a calibrate with the debayer off) is its own mosaic.
        frame_with(&at("c_Light_0003.fits"), 1, &cfa_cards());
        assert_eq!(osc_mosaic(&at("c_Light_0003.fits")), Ok(Some((at("c_Light_0003.fits"), BayerPattern::Rggb))));
        // Even under a `_d` name.
        frame_with(&at("c_Light_0004_d.fits"), 1, &cfa_cards());
        assert_eq!(osc_mosaic(&at("c_Light_0004_d.fits")), Ok(Some((at("c_Light_0004_d.fits"), BayerPattern::Rggb))));
        // A debayered frame is paired with its kept mosaic.
        frame_with(&at("c_Light_0005_d.fits"), 3, &[card("SLM_CDBM", "VNG")]);
        frame_with(&at("c_Light_0005.fits"), 1, &cfa_cards());
        assert_eq!(osc_mosaic(&at("c_Light_0005_d.fits")), Ok(Some((at("c_Light_0005.fits"), BayerPattern::Rggb))));
    }

    /// Spec §11: the gain the host hands the measurement is `EGAIN x SLM_CSCL` e- per calibrated unit, and the module's
    /// calibrated domain reads it as the record's `--egain-cal` gain, e- per working ADU: `EGAIN` itself when the
    /// divisor is 65535.
    #[test]
    fn the_host_gain_equals_the_record_gain_on_a_calibrated_file() {
        use crate::fits_writer::{Card, CardValue};
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("cal.fits");
        let cards = vec![
            Card::new("EGAIN", CardValue::Real(0.25)).unwrap(),
            Card::new("SLM_CSCL", CardValue::Real(65535.0)).unwrap(),
        ];
        crate::fits_writer::write_fits_f32(&path, 8, 8, 1, &[0.1f32; 64], &cards).unwrap();
        let host = header_gain(&path).expect("EGAIN and SLM_CSCL are in the header");
        assert_eq!(host, 0.25 * 65535.0);
        let domain = crate::star_measure::Domain::Calibrated { gain_e_per_unit: Some(host), ceiling: None };
        assert_eq!(domain.gain_e_per_working_adu(), Some(0.25));
        // the file's own `SLM_GAIN` is read before `EGAIN` x `SLM_CSCL`
        let mut cards = cards;
        cards.push(Card::new("SLM_GAIN", CardValue::Real(4096.0)).unwrap());
        crate::fits_writer::write_fits_f32(&path, 8, 8, 1, &[0.1f32; 64], &cards).unwrap();
        assert_eq!(header_gain(&path), Some(4096.0));
    }

    /// The host's gain on the corpus files whose gain the record read from the header (`gain_src` = `header`): the
    /// function the measurement runs on a file, [`crate::stacking::measure::file_domain`] with no stated gain, gives the
    /// record's `gain` column (e- per ADU, four decimals). The files are the camera's raw lights (`EGAIN`, no
    /// `SLM_CSCL`), so the gain is the raw domain's; [`header_gain`] (a calibrated frame's `EGAIN x SLM_CSCL`) states
    /// none on them and is asserted so. Dev Mac only: the corpus rows and files are skipped where they are absent.
    #[test]
    fn the_host_gain_is_pinned_on_the_corpus_files() {
        let Some(home) = std::env::var_os("HOME") else { return };
        let tsv = Path::new(&home).join(".athenaeum-acc/detect-bench/port/ref3/N9000/corpus.tsv");
        let Ok(text) = std::fs::read_to_string(&tsv) else {
            eprintln!("corpus.tsv is absent; the corpus gain pin is skipped");
            return;
        };
        let mut lines = text.lines();
        let head: Vec<&str> = lines.next().unwrap_or("").split('\t').collect();
        let col = |name: &str| head.iter().position(|c| *c == name);
        let (Some(label), Some(gain), Some(src)) = (col("label"), col("gain"), col("gain_src")) else {
            eprintln!("corpus.tsv has no label / gain / gain_src column; the corpus gain pin is skipped");
            return;
        };
        let mut checked = 0;
        for row in lines {
            let cells: Vec<&str> = row.split('\t').collect();
            if cells.get(src) != Some(&"header") || !Path::new(cells[label]).is_file() {
                continue;
            }
            let path = Path::new(cells[label]);
            if path.extension().is_some_and(|e| e.eq_ignore_ascii_case("xisf")) {
                continue; // the stage refuses an XISF frame with its reason (a FITS-only reader): no host gain to pin
            }
            assert_eq!(header_gain(path), None, "{}: a raw light has no SLM_CSCL", cells[label]);
            let reader = crate::integration::plane_reader::PlaneReader::open(path).unwrap();
            let (domain, _, _) = crate::stacking::measure::file_domain(path, &reader, None).unwrap();
            let host = domain.gain_e_per_working_adu();
            // the record holds the header's `EGAIN`; a camera written shifted into 16 bits is read in the file's ADU
            let shift = astroimage::scale::of_path(path).unwrap().scale.shift;
            let want = astroimage::scale::file_gain(cells[gain].parse().unwrap(), shift);
            let got = host.unwrap_or_else(|| panic!("{}: the host states no gain", cells[label]));
            assert!((got - want).abs() < 5e-5, "{}: host {got}, record {want}", cells[label]);
            checked += 1;
        }
        eprintln!("corpus gain pin: {checked} files");
    }
}
