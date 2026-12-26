//! The `normalize` stage: the anchor, the LN reference, its background model and one `.athln` per frame.
//!
//! This mirrors Athenaeum's Normalize stage (`run_group_normalization`) for one group, without the catalog, the
//! artifact cache and the project grid (P2-R3). Under `normalization.local.enabled`, or whenever the rejection
//! normalization is `local` ([`ln_runs`]), it does what the run does:
//!
//! 1. the weights come from [`current_weights`] under the caller's config (P2-R21), and the stack's members are the
//!    frames it includes that have a transform;
//! 2. the normalization anchor is the member that covers the reference rectangle and ranks first by weight over the
//!    square root of its sky ([`pick_ln_anchor_among`]); the LN reference is integrated from the best `referenceFrames`
//!    members in that same order, with the anchor's measurement normalizing the others;
//! 3. the reference's background model is built once per plane, its stars are measured by the one path and fitted once;
//! 4. every member is normalized against the reference, with its star list (Measure's `.p0.athf`) as the seeds of its
//!    scale, refitted with the one fit, and its grids are written as `<work>/ln/<stem>.athln`; a frame whose list or
//!    pairs are too few is the too-few outcome (there is no detection on the warped frame).
//!
//! Products, under `<work>/ln/`: `reference.fits`, `<stem>.athln` for every frame that was
//! normalized, and `normalize.json` ([`NormalizeReport`]). A frame whose own normalization failed is excluded when
//! local normalization drives the output and keeps the global normalization otherwise, as in Athenaeum's run; the
//! report says which, and `stack` reads it.
//!
//! When local normalization cannot run for the group (fewer than 3 frames to build the reference from, a refused
//! background model, or a failed reference build) Athenaeum's run warns and stacks the group on the global
//! normalization. Here that outcome is written down: `<work>/ln/` is replaced by a folder holding only `normalize.json`,
//! with status [`NormalizeStatus::Off`] and the reason, and its manifest entry, so that no earlier run's sidecar is left
//! for `stack` to pick up and `stack` stacks on the global normalization.
//!
//! The stage works from the unwarped calibrated frames and their transforms: the registered copies `register
//! --write-registered` may have written are not read, because they hold the very pixels the warp gives and a stale
//! copy would be used without anyone noticing (P2-R24). A frame's id inside the stage is its index among the frames it
//! was given (the pipeline order), which stands for the catalog id Athenaeum breaks ties on (P2-R10).
//!
//! Known divergences from Athenaeum's run: there is no project grid, so the masked reference never applies, and with it
//! the low-overlap rule (it reads a masked reference's overlap), so this stage never writes a
//! [`FrameStatus::GlobalLowOverlap`] row; a group of fewer than 3 members is an error, where the run skips it; the
//! anchor tie breaks on the frame's index in the pipeline order, where the run breaks it on the catalog id (P2-R3, P2-R10). Everything that decodes a pixel or fits a star runs on the context's
//! pool (SL-9).

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use anyhow::{anyhow, Context, Result};
use astroimage::header::FrameFacts;

use crate::integration::plane_reader::PlaneReader;
use crate::integration::IntegrationError;
use crate::pipeline::formats::{
    commit_stage, part_path, Entry, FrameStatus, MeasureReport, NormalizeFrame, NormalizeReport, NormalizeStatus,
    TransformFrame, NORMALIZE_FILE, NORMALIZE_FORMAT, NORMALIZE_REPORT_VERSION,
};
use crate::pipeline::master::io_policy;
use crate::pipeline::measure::fan_out;
use crate::pipeline::register::RegisterReport;
use crate::pipeline::versions::recorded_versions;
use crate::pipeline::weights::{current_weights, subset_measure};
use crate::pipeline::measure::athf_in;
use crate::pipeline::{common_cards, config_hash, frame_stem, ln_runs, source_facts, warn_user, Ctx, FrameMap, Manifest, Stage};
use crate::resample::Interpolation;
use crate::stacking::common_set;
use crate::stacking::config::AlgorithmConfig;
use crate::stacking::fits_artifact::read_fits;
use crate::stacking::integrate::{GroupInput, StackFrame};
use crate::stacking::ln::{
    build_reference, clipped_stars, effective_scale_mode, normalize_frame, resolve_scale, write_reference,
    BackgroundModel, LnError, LnFrameGrids, LnReference, LnReferenceForDetection,
    LnScaleSeeds, TileTable, CLEANING, LN_MIN_OVERLAP,
};
use crate::stacking::psf_signal::StarFit;
use crate::stacking::run_helpers::{coverage_member_mask, pick_ln_anchor_among, AnchorPick};
use crate::stacking::weights::{defers_weight_gate, pick_eligible, reference_coverage, sky_penalized_order, star_count_ranks, FrameWeight};

/// The stage's folder under the working folder.
pub const NORMALIZE_DIR: &str = "ln";
/// The LN reference, under [`NORMALIZE_DIR`].
pub const LN_REFERENCE_FILE: &str = "reference.fits";
/// Planes of one channel resident while a worker normalizes a frame (Athenaeum's `LN_PLANES_RESIDENT`, measured there).
const LN_PLANES_RESIDENT: u64 = 8;

/// The stage's folder: `<work>/ln`.
pub fn ln_dir(work_dir: &Path) -> PathBuf {
    work_dir.join(NORMALIZE_DIR)
}

/// Where `normalize` leaves the grids of `frame`: `<work>/ln/<stem>.athln`. The file is missing for a frame that was not
/// normalized (it kept the global normalization, was excluded, or was not a member).
pub fn athln_path(work_dir: &Path, frame: &Path) -> PathBuf {
    ln_dir(work_dir).join(format!("{}.athln", frame_stem(frame)))
}

/// A member's measurements, as the anchor pick and the reference ranking read them (`stack` picks its anchor with it
/// too).
pub(crate) struct Ranking {
    weights: Vec<FrameWeight>,
    /// Dense ranks of the unrounded weighted star counts ([`star_count_ranks`], spec 5.2).
    star_counts: Vec<usize>,
    sky: Vec<f64>,
    coverage: Vec<f64>,
    /// Which members a pick may choose among: under the PSF family a frame that did not measure is eligible only when no
    /// measured member is ([`pick_eligible`], issue #38).
    eligible: Vec<bool>,
}

impl Ranking {
    pub(crate) fn of(members: &[&StackFrame], ref_w: usize, ref_h: usize, psf_family: bool) -> Ranking {
        Ranking {
            weights: members.iter().map(|m| m.weight.clone()).collect(),
            star_counts: star_count_ranks(members.iter().map(|m| m.measurement.min_stars_weighted())),
            sky: members.iter().map(|m| m.measurement.mean_median()).collect(),
            coverage: members
                .iter()
                .map(|m| reference_coverage(&m.map, m.measurement.width, m.measurement.height, ref_w, ref_h))
                .collect(),
            eligible: pick_eligible(&members.iter().map(|m| &m.measurement).collect::<Vec<_>>(), &vec![true; members.len()], psf_family),
        }
    }

    /// The members the LN reference's candidates are ranked among, in the order every LN path keeps (Athenaeum issue #38,
    /// Codex r2): the eligible members ([`pick_eligible`]: a frame that did not measure is out of the ranking, and so of the
    /// top N, while a measured member is eligible), then the coverage filter over those alone, dropped with a warning
    /// where fewer than 3 of them pass ([`coverage_member_mask`], the anchor's own).
    pub(crate) fn member_mask(&self) -> (Vec<bool>, Option<usize>) {
        coverage_member_mask(&self.coverage, &self.eligible)
    }

    /// The anchor over these members (`pick_reference_idx` of Athenaeum's run), with the two relaxations the pick made
    /// reported through `ctx` and the log.
    pub(crate) fn anchor(&self, ctx: &Ctx<'_>) -> Option<usize> {
        let (pick, coverage_dropped) = pick_ln_anchor_among(&self.weights, &self.star_counts, &self.sky, &self.coverage, &self.eligible);
        if let Some(count) = coverage_dropped {
            warn_user(ctx, &format!(
                "reference-coverage filter dropped for normalization anchoring: only {count} member(s) cover the reference geometry (need >= 3)"
            ));
        }
        let Some(AnchorPick { idx, sky_fallback, .. }) = pick else {
            tracing::warn!("no admissible member has a usable measured background; no anchor");
            return None;
        };
        if let Some(count) = sky_fallback {
            warn_user(ctx, &format!(
                "no admissible member has a usable measured background: anchored by weight alone among {count} candidate(s)"
            ));
        }
        tracing::info!(weight = self.weights[idx].normalized_mean, background = self.sky[idx], "normalization anchor chosen");
        Some(idx)
    }
}

/// A frame's own star list for the seeds of its scale: Measure's `.p0.athf` (plane 0; the one list every plane of the
/// frame reads). A missing or unreadable list is an empty one, logged at `warn` here: the frame then takes LN's too-few
/// outcome, never a detection on the warped frame.
fn load_fits(fits_root: &Path, file: &Path) -> Vec<Vec<StarFit>> {
    let path = athf_in(fits_root, frame_stem(file), 0);
    let list = if path.exists() {
        read_fits(&path).map(|artifact| artifact.fits).unwrap_or_else(|e| {
            tracing::warn!(path = %path.display(), error = %e, "ln: the frame's star list is unreadable; the frame has no seeds");
            Vec::new()
        })
    } else {
        tracing::warn!(path = %path.display(), "ln: the frame has no star list; the frame has no seeds");
        Vec::new()
    };
    vec![list]
}

/// Normalizes `frames` (calibrated plain-FITS frames `measure` has rows for and `register` has transforms for) against
/// an LN reference built from the best of them, and writes `<work>/ln/` ([module docs](self)).
///
/// `measure` holds the stored measurements, `register` the transforms; the weights and the selection are computed again
/// under `cfg` ([`current_weights`], P2-R21). A frame the config includes that has no transform is an error naming it
/// and `starloom register`; a frame with no row in `measure` is one naming `starloom measure` (P2-R24). Fewer than 3
/// members is an error too.
///
/// When local normalization is not asked for ([`ln_runs`]) the stage does nothing: the report's status is
/// [`NormalizeStatus::NotRequested`], no file is written and no manifest entry is left. When it is asked for and cannot
/// run for the group (fewer than 3 frames to build the reference from, `referenceFrames` under 3, its background model
/// refused, or the reference's build failed) the status is [`NormalizeStatus::Off`], with a warning worded as
/// Athenaeum's run words it, and the outcome is written: `<work>/ln/` is replaced by a folder holding only
/// `normalize.json` (so no earlier run's sidecars are left), with its manifest entry, and `stack` then stacks the group
/// on the global normalization, as Athenaeum's run does. A cancel is an error, never `off`.
///
/// The products are built in `<work>/ln.part/` and renamed into place together with the manifest entry
/// ([`commit_stage`]), so a failure or a cancel leaves no entry and no half-written folder. Everything that decodes a
/// pixel or fits a star runs on the context's pool (SL-9).
pub fn normalize(
    ctx: &Ctx<'_>,
    frames: &[PathBuf],
    measure: &MeasureReport,
    register: &RegisterReport,
    cfg: &AlgorithmConfig,
) -> Result<NormalizeReport> {
    if frames.is_empty() {
        refuse!("no frames to normalize");
    }
    if !ln_runs(cfg) {
        let note = "local normalization is not asked for (normalization.local.enabled is off and normalization.rejection is not local); nothing to do".to_string();
        tracing::info!("{note}");
        return Ok(NormalizeReport::idle(NormalizeStatus::NotRequested, note, cfg.clone(), recorded_versions()));
    }
    let work = std::path::absolute(ctx.work_dir).with_context(|| format!("cannot make {} absolute", ctx.work_dir.display()))?;
    let sub = subset_measure(measure, frames)?;
    ctx.check_cancelled()?;
    // Everything below decodes or detects on the caller's pool, never rayon's global one (SL-9).
    ctx.pool.install(|| run(ctx, &work, &sub, register, cfg))
}

/// Why local normalization cannot run for a group: Athenaeum's `LnFallback`, without the group key.
enum Fallback<'a> {
    /// `referenceFrames` is under 3.
    ReferenceFramesBelowThree { reference_frames: u32 },
    /// Fewer than 3 members can build the reference.
    TooFewMembers { count: usize },
    /// The reference's background model is refused on a plane.
    BackgroundRefused { reason: &'a str },
    /// Building the reference or its products failed.
    BuildFailed { msg: &'a str },
}

/// The warning for a fallback, worded as Athenaeum's `ln_fallback_warning` (`rejection_only` when local normalization
/// was not asked for and only drives the rejection).
fn fallback_warning(rejection_only: bool, what: &Fallback<'_>) -> String {
    const TAIL: &str = "rejection used the global normalization, which can clip star cores where seeing varies";
    match (rejection_only, what) {
        (false, Fallback::BuildFailed { msg }) => format!("local normalization failed: {msg}"),
        (true, Fallback::BuildFailed { msg }) => {
            format!("local rejection normalization could not be computed ({msg}); {TAIL}")
        }
        (false, Fallback::ReferenceFramesBelowThree { reference_frames }) => {
            format!("local normalization off \u{2014} referenceFrames ({reference_frames}) < 3; using global normalization")
        }
        (true, Fallback::ReferenceFramesBelowThree { reference_frames }) => {
            format!("local rejection normalization could not be computed \u{2014} referenceFrames ({reference_frames}) < 3; {TAIL}")
        }
        (false, Fallback::TooFewMembers { count }) => format!(
            "local normalization off \u{2014} only {count} member(s) can build the LN reference (need >= 3); using global normalization"
        ),
        (true, Fallback::TooFewMembers { count }) => format!(
            "local rejection normalization could not be computed \u{2014} only {count} member(s) can build the reference (need >= 3); {TAIL}"
        ),
        (false, Fallback::BackgroundRefused { reason }) => format!(
            "local normalization off \u{2014} the LN reference's background model is refused ({reason}); using global normalization"
        ),
        (true, Fallback::BackgroundRefused { reason }) => format!(
            "local rejection normalization could not be computed \u{2014} the reference frame's background model is refused ({reason}); {TAIL}"
        ),
    }
}

/// The outcome of a group local normalization cannot run for: the warning, and `<work>/ln/` replaced by a folder that
/// holds only `normalize.json` with status [`NormalizeStatus::Off`] (so an earlier run's sidecars, reference and entry
/// are gone), committed with the stage's manifest entry.
fn off(ctx: &Ctx<'_>, work: &Path, cfg: &AlgorithmConfig, files: &[PathBuf], what: Fallback<'_>) -> Result<NormalizeReport> {
    let note = fallback_warning(!cfg.normalization.local.enabled, &what);
    warn_user(ctx, &note);
    let report = NormalizeReport::idle(NormalizeStatus::Off, note, cfg.clone(), recorded_versions());
    let final_dir = ln_dir(work);
    let part_dir = part_path(&final_dir);
    remove_dir_if_present(&part_dir)?;
    std::fs::create_dir_all(&part_dir).with_context(|| format!("cannot create {}", part_dir.display()))?;
    report.write(&part_dir.join(NORMALIZE_FILE)).inspect_err(|_| remove_part(&part_dir))?;
    let entry = Entry::new(Stage::Normalize, cfg, files.to_vec(), vec![final_dir.join(NORMALIZE_FILE)]);
    if let Err(e) = commit_stage(ctx.work_dir, &[(part_dir.clone(), final_dir)], entry) {
        remove_part(&part_dir);
        return Err(e);
    }
    Ok(report)
}

fn run(ctx: &Ctx<'_>, work: &Path, sub: &MeasureReport, register: &RegisterReport, cfg: &AlgorithmConfig) -> Result<NormalizeReport> {
    let ln_cfg = cfg.normalization.local.clone();
    let files: Vec<PathBuf> = sub.frames.iter().map(|f| f.file.clone()).collect();
    let weights = current_weights(ctx, sub, register, cfg)?;
    let manifest = Manifest::load(ctx.work_dir)?;
    let sources: FrameMap<FrameFacts> = source_facts(&manifest, &files)?;

    // The members: included, measured, registered (`GroupMember`s of Athenaeum's output stage), in frame order.
    let rows: FrameMap<&TransformFrame> = register.transforms.frames.iter().map(|t| (t.file.clone(), t)).collect();
    let mut stack_frames: Vec<StackFrame> = Vec::new();
    for (index, w) in weights.frames.iter().enumerate() {
        if !w.included {
            continue;
        }
        let (Some(measurement), Some(map)) = (w.measurement.as_ref(), rows.get(&w.file).and_then(|t| t.map.as_ref())) else {
            continue;
        };
        let facts = sources.get(&w.file);
        stack_frames.push(StackFrame {
            path: w.file.clone(),
            map: map.clone(),
            measurement: measurement.clone(),
            weight: w.weight.clone().unwrap_or(FrameWeight {
                channels: Vec::new(),
                normalized: Vec::new(),
                mean: 0.0,
                normalized_mean: 0.0,
                missing: None,
            }),
            exposure_s: facts.and_then(|f| f.exptime_s).unwrap_or(0.0),
            date_obs: facts.and_then(|f| f.date_obs.clone()),
            frame_id: index as i64,
            // The warp is applied on the fly: a registered copy on disk is the same pixels, and nothing says it is
            // still the one this config's transforms made.
            registered_path: None,
        });
    }
    if stack_frames.len() < 3 {
        refuse!(
            "local normalization needs at least 3 included, registered frames; {} of {} qualify under this config",
            stack_frames.len(),
            files.len()
        );
    }

    // The reference geometry: the registration reference's grid.
    let reference_file = &register.transforms.reference;
    let (ref_w, ref_h) = {
        let reader = PlaneReader::open(reference_file)
            .map_err(|e| anyhow!("cannot read the registration reference {}: {e}", reference_file.display()))?;
        (reader.width(), reader.height())
    };
    let frame_refs: Vec<&StackFrame> = stack_frames.iter().collect();
    let ranking = Ranking::of(&frame_refs, ref_w, ref_h, defers_weight_gate(cfg.measurement.weight_mode));

    // Spec §2.3 (L-10): the one scale rule, on this group's LN geometry.
    let scale_px = resolve_scale(&ln_cfg, ref_w, ref_h);
    tracing::info!(
        ln_scale_px = scale_px,
        ln_scale_mode = effective_scale_mode(&ln_cfg).as_str(),
        ln_flux_estimator = ln_cfg.flux_estimator.as_str(),
        width = ref_w,
        height = ref_h,
        "ln scale resolved"
    );

    // The anchor, then the LN reference's members: the same sky-penalized ranking over the members that cover the
    // reference rectangle (the filter is dropped, with a warning, for a group where fewer than 3 pass).
    let Some(anchor) = ranking.anchor(ctx) else {
        refuse!("no included frame can anchor the normalization");
    };
    let (included_mask, coverage_dropped) = ranking.member_mask();
    if let Some(admissible) = coverage_dropped {
        let message = format!(
            "reference-coverage filter dropped for the LN reference's member list: only {admissible} member(s) cover the reference geometry (need >= 3)"
        );
        warn_user(ctx, &message);
    }
    let ranked = sky_penalized_order(&ranking.weights, &included_mask, &ranking.star_counts, &ranking.sky);
    let n = (ln_cfg.reference_frames as usize).min(ranked.len());
    if n < 3 {
        let what = if (ln_cfg.reference_frames as usize) < 3 {
            Fallback::ReferenceFramesBelowThree { reference_frames: ln_cfg.reference_frames }
        } else {
            Fallback::TooFewMembers { count: ranked.len() }
        };
        return off(ctx, work, cfg, &files, what);
    }
    let reference_members: Vec<usize> = ranked[..n].to_vec();
    let member_file = |k: usize| stack_frames[k].path.clone();

    let final_dir = ln_dir(work);
    let part_dir = part_path(&final_dir);
    remove_dir_if_present(&part_dir)?;
    std::fs::create_dir_all(&part_dir).with_context(|| format!("cannot create {}", part_dir.display()))?;
    let built = build(
        ctx,
        work,
        &sub.fits_root(work),
        cfg,
        &part_dir,
        &stack_frames,
        anchor,
        &reference_members,
        n,
        (ref_w, ref_h),
        scale_px,
    );
    let outcome = match built {
        Ok(outcome) => outcome,
        Err(e) => {
            remove_part(&part_dir);
            // A cancel stays an error; any other failure of the build is Athenaeum's "warn and stack on global".
            ctx.check_cancelled()?;
            let msg = format!("{e:#}");
            tracing::warn!(error = %msg, "local normalization failed for this group; falling back to global normalization");
            return off(ctx, work, cfg, &files, Fallback::BuildFailed { msg: &msg });
        }
    };
    let (mut report, normalized) = match outcome {
        Built::Off(reason) => {
            remove_part(&part_dir);
            return off(ctx, work, cfg, &files, Fallback::BackgroundRefused { reason: &reason });
        }
        Built::Ran { report, normalized } => (report, normalized),
    };
    report.reference_members = reference_members.iter().map(|&k| member_file(k)).collect();
    report.anchor = Some(member_file(anchor));

    // The anchor over what the exclusions left (Athenaeum's run picks it again from the survivors).
    let excluded = report.frames.iter().filter(|f| f.status == FrameStatus::Excluded).count();
    if excluded > 0 {
        let survivors: Vec<usize> =
            (0..stack_frames.len()).filter(|&k| report.frames[k].status != FrameStatus::Excluded).collect();
        if survivors.len() < 3 {
            let message = format!(
                "local normalization left {} frame(s); a stack needs at least 3",
                survivors.len()
            );
            warn_user(ctx, &message);
        } else {
            let refs: Vec<&StackFrame> = survivors.iter().map(|&k| &stack_frames[k]).collect();
            report.anchor_after_exclusions = Ranking::of(&refs, ref_w, ref_h, defers_weight_gate(cfg.measurement.weight_mode)).anchor(ctx).map(|i| member_file(survivors[i]));
        }
    }

    let mut products = vec![final_dir.join(LN_REFERENCE_FILE)];
    products.extend(normalized.iter().map(|&k| athln_path(work, &member_file(k))));
    products.push(final_dir.join(NORMALIZE_FILE));
    report.reference = Some(final_dir.join(LN_REFERENCE_FILE));
    report.write(&part_dir.join(NORMALIZE_FILE)).inspect_err(|_| remove_part(&part_dir))?;
    let entry = Entry::new(Stage::Normalize, cfg, files.clone(), products);
    if let Err(e) = commit_stage(ctx.work_dir, &[(part_dir.clone(), final_dir)], entry) {
        remove_part(&part_dir);
        return Err(e);
    }
    tracing::info!(
        frames = report.frames.len(),
        normalized = normalized.len(),
        reference_frames = report.reference_members.len(),
        ln_scale_px = scale_px,
        "normalize stage written"
    );
    Ok(report)
}

/// What the build left: the report (without the paths and lists [`run`] fills in) and the members that have a sidecar,
/// or the reason the reference's background model was refused (local normalization cannot run for the group).
enum Built {
    Off(String),
    Ran { report: NormalizeReport, normalized: Vec<usize> },
}

/// The LN reference, its background models and every member's sidecar, built into `part_dir`.
#[allow(clippy::too_many_arguments)]
fn build(
    ctx: &Ctx<'_>,
    work: &Path,
    fits_root: &Path,
    cfg: &AlgorithmConfig,
    part_dir: &Path,
    stack_frames: &[StackFrame],
    anchor: usize,
    reference_members: &[usize],
    n: usize,
    (ref_w, ref_h): (usize, usize),
    scale_px: u32,
) -> Result<Built> {
    let ln_cfg = cfg.normalization.local.clone();
    let ln_drives_output = ln_cfg.enabled;
    let channels = stack_frames[anchor].measurement.channels.len();
    let interpolation: Interpolation = cfg.registration.interpolation;
    let clamping = cfg.registration.clamping_threshold;
    let measure_opts = cfg.measure_options();
    let input = GroupInput {
        psf_family: false,
        frames: stack_frames,
        reference: anchor,
        width: ref_w,
        height: ref_h,
        channels,
        interpolation,
        clamping,
        integration: &cfg.integration,
        normalization: &cfg.normalization,
        ln: None,
        rej: None,
        second_pass_bitmaps: false,
        coverage_map: false,
        stats_on_covered: false,
        common_stars: None,
    };
    let io = io_policy(ctx);
    let cards = common_cards(&config_hash(cfg))?;

    // The reference: the best `n` members, integrated.
    let integration_error = |what: &str, e: IntegrationError| match e {
        IntegrationError::Cancelled => anyhow!("cancelled"),
        other => anyhow!("{what}: {other}"),
    };
    let ln_reference: LnReference = build_reference(&input, reference_members, n, &ctx.pool, ctx.cancel, io, &|_, _| {})
        .map_err(|e| integration_error("LN reference build failed", e))?;
    write_reference(&ln_reference, &part_dir.join(LN_REFERENCE_FILE), &cards)?;
    ctx.check_cancelled()?;

    // The reference's background, once per plane. A plane the model refuses makes no frame's sidecar trustworthy.
    let mut ref_models: Vec<BackgroundModel> = Vec::with_capacity(ln_reference.planes.len());
    for (p, plane) in ln_reference.planes.iter().enumerate() {
        let table = TileTable::measure(plane, ln_reference.width, ln_reference.height, &CLEANING, Some(&ctx.pool));
        match BackgroundModel::fit(table, scale_px) {
            Ok(m) => {
                tracing::debug!(
                    channel = p,
                    ln_samples = m.samples,
                    ln_samples_rejected = m.samples_rejected,
                    ln_cells_unsupported = m.cells_unsupported,
                    "ln reference background modelled"
                );
                ref_models.push(m);
            }
            Err(r) => {
                tracing::debug!(channel = p, error = %r, "ln reference background refused");
                return Ok(Built::Off(r.to_string()));
            }
        }
    }

    // The reference's stars, measured by the one path and fitted once; those the sensor clipped in a frame the reference is
    // made of, by that frame's own list, give no pair.
    let clipped: Vec<(f64, f64)> = ln_reference
        .frames_used
        .iter()
        .flat_map(|&k| clipped_stars(&load_fits(fits_root, &stack_frames[k].path)[0], &stack_frames[k].map))
        .collect();
    let reference_for_detection = {
        let _span = tracing::debug_span!("ln_reference").entered();
        LnReferenceForDetection::build(&ln_reference, &measure_opts, Some(&ctx.pool), &clipped)
    };
    ctx.check_cancelled()?;

    // How many frames run at once: the stage's own working set per worker, within the context's budget.
    let working_set = LN_PLANES_RESIDENT * ref_w as u64 * ref_h as u64 * 4;
    let concurrency = usize::try_from(ctx.memory_budget_bytes / working_set.max(1))
        .unwrap_or(usize::MAX)
        .clamp(1, ctx.pool.current_num_threads().max(1));

    let done = AtomicUsize::new(0);
    let tick = || ctx.progress.step("normalize", done.fetch_add(1, Ordering::Relaxed) + 1, stack_frames.len());

    // Every member against the reference.
    let results = fan_out(ctx, stack_frames.len(), concurrency, |k| {
        let frame = &stack_frames[k];
        let fits = load_fits(fits_root, &frame.path);
        let sidecar = part_dir.join(format!("{}.athln", frame_stem(&frame.path)));
        let out = normalize_frame(
            &ln_reference,
            &reference_for_detection,
            &ref_models,
            frame,
            LnScaleSeeds::Measured(&fits),
            &ln_cfg,
            scale_px,
            &measure_opts,
            interpolation,
            clamping,
            &sidecar,
            Some(&ctx.pool),
            ctx.cancel,
        );
        tick();
        out
    });
    ctx.check_cancelled()?;

    let mut report = NormalizeReport {
        format: NORMALIZE_FORMAT.to_string(),
        version: NORMALIZE_REPORT_VERSION,
        status: NormalizeStatus::Ran,
        note: None,
        config: cfg.clone(),
        versions: recorded_versions(),
        local_drives_output: ln_drives_output,
        anchor: None,
        anchor_after_exclusions: None,
        reference_members: Vec::new(),
        scale_px: Some(scale_px),
        reference: None,
        frames: Vec::with_capacity(stack_frames.len()),
    };
    let mut normalized: Vec<usize> = Vec::new();
    let (mut aperture_shortfalls, mut low_overlap) = (0usize, 0usize);
    for (k, res) in results.into_iter().enumerate() {
        let file = stack_frames[k].path.clone();
        let mut row = NormalizeFrame {
            file: file.clone(),
            status: FrameStatus::Normalized,
            athln: None,
            scale: None,
            matches: None,
            scale_source: None,
            overlap: None,
            reason: None,
        };
        // A frame whose own normalization failed: excluded when local normalization drives the output, else kept on the
        // global normalization with a warning.
        let fail = |row: &mut NormalizeFrame, reason: String| {
            if ln_drives_output {
                warn_user(ctx, &format!("{}: {reason}; the frame is excluded", file.display()));
                row.status = FrameStatus::Excluded;
            } else {
                warn_user(ctx, &format!(
                    "{}: local rejection normalization could not be computed ({reason}); this frame's rejection used the global normalization",
                    file.display()
                ));
                row.status = FrameStatus::KeptGlobal;
            }
            row.reason = Some(reason);
        };
        match res.ok_or_else(|| anyhow!("cancelled"))? {
            Ok(outcome) => {
                // Read the sidecar straight back: a file that was written and cannot be read is no normalization.
                match LnFrameGrids::read(&outcome.sidecar) {
                    Ok(_) => {
                        tracing::debug!(
                            path = %file.display(),
                            ln_scale = outcome.scale,
                            ln_matches = outcome.matches,
                            ln_samples = outcome.samples,
                            ln_samples_rejected = outcome.samples_rejected,
                            ln_samples_shared = outcome.samples_shared,
                            ln_cells_unsupported = outcome.cells_unsupported,
                            ln_scale_source = outcome.ln_scale_source,
                            "ln frame normalized"
                        );
                        row.athln = Some(athln_path(work, &file));
                        row.scale = Some(outcome.scale);
                        row.matches = Some(outcome.matches);
                        row.scale_source = Some(outcome.ln_scale_source.to_string());
                        normalized.push(k);
                    }
                    Err(e) => {
                        if let Err(rm) = std::fs::remove_file(&outcome.sidecar) {
                            tracing::warn!(path = %outcome.sidecar.display(), error = %rm, "cannot remove an unreadable sidecar");
                        }
                        fail(&mut row, format!("local normalization: writing .athln sidecar: reading it back failed: {e:#}"));
                    }
                }
            }
            Err(LnError::LowOverlap { fraction }) => {
                tracing::debug!(path = %file.display(), overlap = fraction, "ln: frame keeps global normalization (little overlap with the LN reference)");
                row.status = FrameStatus::GlobalLowOverlap;
                row.overlap = Some(fraction);
                low_overlap += 1;
            }
            Err(e) => {
                if ln_drives_output && matches!(e, LnError::CommonApertureShortfall { .. }) {
                    aperture_shortfalls += 1;
                }
                fail(&mut row, e.to_string());
            }
        }
        report.frames.push(row);
    }
    // A check for the log, never a gate (Athenaeum issue #82): a frame's light (the weights') and its LN scale are two
    // readings of its transparency. `report.frames` is in `stack_frames`' order.
    let readings: Vec<(f64, f64)> = report
        .frames
        .iter()
        .zip(stack_frames.iter())
        .filter_map(|(row, f)| Some((f.measurement.channels.first()?.common_tflux?, row.scale?)))
        .collect();
    if let Some(spread) = common_set::light_scale_spread(&readings) {
        tracing::info!(count = readings.len(), light_scale_sd = spread, "ln: frame light against ln scale");
    }
    if aperture_shortfalls > 0 {
        let message = format!(
            "{aperture_shortfalls} frame(s) were left out of local normalization because the common aperture could not measure enough stars on them; Star flux: PSF signal may keep them"
        );
        warn_user(ctx, &message);
    }
    if low_overlap > 0 {
        let percent = LN_MIN_OVERLAP * 100.0;
        let message = if ln_drives_output {
            format!("local normalization kept {low_overlap} frame(s) on global normalization: under {percent:.0} % overlap with the LN reference")
        } else {
            format!("{low_overlap} frame(s) used the global normalization for rejection: under {percent:.0} % overlap with the reference frame")
        };
        warn_user(ctx, &message);
    }
    Ok(Built::Ran { report, normalized })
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

    /// The fallback sentences are Athenaeum's (`ln_fallback_warning`), without the group key.
    #[test]
    fn fallback_warnings_are_worded_as_the_run_words_them() {
        let cases = [
            Fallback::BuildFailed { msg: "boom" },
            Fallback::ReferenceFramesBelowThree { reference_frames: 2 },
            Fallback::TooFewMembers { count: 2 },
            Fallback::BackgroundRefused { reason: "no background sample" },
        ];
        let tail = "rejection used the global normalization, which can clip star cores where seeing varies";
        let on = [
            "local normalization failed: boom".to_string(),
            "local normalization off \u{2014} referenceFrames (2) < 3; using global normalization".to_string(),
            "local normalization off \u{2014} only 2 member(s) can build the LN reference (need >= 3); using global normalization".to_string(),
            "local normalization off \u{2014} the LN reference's background model is refused (no background sample); using global normalization".to_string(),
        ];
        let rejection_only = [
            format!("local rejection normalization could not be computed (boom); {tail}"),
            format!("local rejection normalization could not be computed \u{2014} referenceFrames (2) < 3; {tail}"),
            format!("local rejection normalization could not be computed \u{2014} only 2 member(s) can build the reference (need >= 3); {tail}"),
            format!("local rejection normalization could not be computed \u{2014} the reference frame's background model is refused (no background sample); {tail}"),
        ];
        for (k, what) in cases.iter().enumerate() {
            assert_eq!(fallback_warning(false, what), on[k], "on {k}");
            assert_eq!(fallback_warning(true, what), rejection_only[k], "rejection only {k}");
        }
    }

    /// Spec 5.2: the anchor's tie-break reads the unrounded star count. Equal weight, sky and coverage; counts 100.2 and
    /// 100.4 both show 100, so a ranking on the rounded count ties and keeps the later frame whichever way round they
    /// sit; the unrounded 100.4 frame must win in both orders.
    #[test]
    fn the_anchor_reads_the_unrounded_star_count() {
        use crate::geometry::{Linear, PixelMap};
        use crate::stacking::measure::{ChannelMeasurement, FrameMeasurement};
        let frame = |id: i64, stars: f64| StackFrame {
            path: PathBuf::from(format!("f{id}.fits")),
            map: PixelMap::linear(Linear::identity()).unwrap(),
            measurement: FrameMeasurement {
                width: 64,
                height: 48,
                channels: vec![ChannelMeasurement { stars_fitted: stars, median: 0.1, ..Default::default() }],
                duration_ms: 0,
            },
            weight: FrameWeight { channels: vec![1.0], normalized: vec![1.0], mean: 1.0, normalized_mean: 1.0, missing: None },
            exposure_s: 60.0,
            date_obs: None,
            frame_id: id,
            registered_path: None,
        };
        for (counts, expected) in [([100.4, 100.2, 50.0], 0), ([100.2, 100.4, 50.0], 1)] {
            let frames: Vec<StackFrame> = counts.iter().enumerate().map(|(i, &c)| frame(i as i64, c)).collect();
            assert_eq!(frames[0].measurement.min_stars(), frames[1].measurement.min_stars(), "premise: both round alike");
            let members: Vec<&StackFrame> = frames.iter().collect();
            let r = Ranking::of(&members, 64, 48, false);
            let (pick, _) = pick_ln_anchor_among(&r.weights, &r.star_counts, &r.sky, &r.coverage, &r.eligible);
            assert_eq!(pick.map(|p| p.idx), Some(expected), "counts {counts:?}");
        }
    }

    /// Athenaeum issue #38, Codex r1: under the PSF family a not-measured frame is no anchor candidate and no LN reference
    /// member while a measured frame is eligible, whatever its weight (a zero weight only sorts last; the frame is
    /// filtered out before the ranking and the top N). A group with no measured frame ranks its frames as before.
    #[test]
    fn a_not_measured_frame_is_filtered_out_of_the_anchor_and_the_reference_members() {
        use crate::geometry::{Linear, PixelMap};
        use crate::stacking::measure::{ChannelMeasurement, FrameMeasurement};
        let frame = |id: i64, measured: bool, weight: f64| StackFrame {
            path: PathBuf::from(format!("f{id}.fits")),
            map: PixelMap::linear(Linear::identity()).unwrap(),
            measurement: FrameMeasurement {
                width: 64,
                height: 48,
                channels: vec![ChannelMeasurement {
                    stars_fitted: 50.0,
                    median: 0.1,
                    fwhm_px: measured.then_some(3.0),
                    ..Default::default()
                }],
                duration_ms: 0,
            },
            weight: FrameWeight { channels: vec![weight], normalized: vec![weight], mean: weight, normalized_mean: weight, missing: None },
            exposure_s: 60.0,
            date_obs: None,
            frame_id: id,
            registered_path: None,
        };
        // the not-measured frame 0 has the top weight; three measured frames follow
        let frames = vec![frame(0, false, 1.0), frame(1, true, 0.9), frame(2, true, 0.8), frame(3, true, 0.7)];
        let members: Vec<&StackFrame> = frames.iter().collect();
        let r = Ranking::of(&members, 64, 48, true);
        assert_eq!(r.eligible, vec![false, true, true, true]);
        let (pick, _) = pick_ln_anchor_among(&r.weights, &r.star_counts, &r.sky, &r.coverage, &r.eligible);
        assert_eq!(pick.map(|p| p.idx), Some(1), "the anchor is a measured frame");
        let ranked = sky_penalized_order(&r.weights, &r.eligible, &r.star_counts, &r.sky);
        assert_eq!(ranked, vec![1, 2, 3], "no not-measured frame in the top N");
        // outside the PSF family nothing is filtered
        assert_eq!(Ranking::of(&members, 64, 48, false).eligible, vec![true; 4]);
        // a group with no measured frame keeps its frames
        let sparse = vec![frame(0, false, 1.0), frame(1, false, 0.5), frame(2, false, 0.4)];
        let members: Vec<&StackFrame> = sparse.iter().collect();
        let r = Ranking::of(&members, 64, 48, true);
        assert_eq!(r.eligible, vec![true; 3]);
        let (pick, _) = pick_ln_anchor_among(&r.weights, &r.star_counts, &r.sky, &r.coverage, &r.eligible);
        assert_eq!(pick.map(|p| p.idx), Some(0));
    }

    /// Athenaeum issue #38, Codex r2: the LN reference's members are the eligible members first, then the coverage filter over
    /// those alone. Three measured frames cover the reference at 100 %, 100 % and 95 % and a not-measured one at 100 %: the
    /// eligible three keep all three (the filter is dropped, 2 passing) and the reference is built; a filter counted over all
    /// four would have kept it, emptied it to two members and fallen back to the global normalization. A group of
    /// not-measured frames alone is ranked as before.
    #[test]
    fn the_coverage_filter_counts_the_eligible_members_only() {
        let frame = |weight: f64| FrameWeight { channels: vec![weight], normalized: vec![weight], mean: weight, normalized_mean: weight, missing: None };
        let ranking = |eligible: Vec<bool>, coverage: Vec<f64>| Ranking {
            weights: vec![frame(1.0), frame(0.9), frame(0.8), frame(0.7)],
            star_counts: vec![0, 0, 0, 0],
            sky: vec![0.1; 4],
            coverage,
            eligible,
        };
        let r = ranking(vec![false, true, true, true], vec![1.0, 1.0, 1.0, 0.95]);
        let (mask, dropped) = r.member_mask();
        assert_eq!((mask.as_slice(), dropped), ([false, true, true, true].as_slice(), Some(2)));
        let ranked = sky_penalized_order(&r.weights, &mask, &r.star_counts, &r.sky);
        assert_eq!(ranked.len(), 3, "the reference has its three members: {ranked:?}");
        // the sparse frame is ranked when no measured frame is
        let r = ranking(vec![true; 4], vec![1.0, 1.0, 1.0, 0.95]);
        let (mask, dropped) = r.member_mask();
        assert_eq!((mask.as_slice(), dropped), ([true, true, true, false].as_slice(), None));
        assert_eq!(sky_penalized_order(&r.weights, &mask, &r.star_counts, &r.sky), vec![0, 1, 2]);
    }
}
