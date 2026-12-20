//! The weights a stage stacks with: Athenaeum's reweigh, over the stored measurements and the stored transforms.
//!
//! Measure weighs every frame on its own measurement. Under the PSF family the weight that counts is the one read on
//! the stars every member has in common, which needs the registration maps: each member's `.athf` star fits are
//! matched through its own map, no pixel is read. [`current_weights`] is that step (`reweigh_groups` in Athenaeum's
//! run) for one group: it takes the stored measurements through [`finish`] under the caller's config, checks that
//! every frame the config includes has a transform, and reweighs. `register`, `normalize` and `stack` each call it,
//! so a weight mode changed between two commands re-weighs without measuring again (P2-R21); `weights.json` is the
//! report of what was used and never an input.
//!
//! A frame the config includes that `register` did not register (it was out of the selection then) is refused,
//! naming the frame and `starloom register` (P2-R24: nothing is compared, a missing input is an ordinary error).

use std::collections::HashSet;
use std::path::{Path, PathBuf};

use anyhow::Result;
use astroimage::header::FrameFacts;

use crate::geometry::PixelMap;
use crate::pipeline::formats::{
    MeasureFrame, MeasureReport, TransformFrame, TransformsReport, WeightFrame, WeightSettings, WeightsReport,
    REGISTRATION_FAILED,
};
use crate::pipeline::register::RegisterReport;
use crate::pipeline::measure::athf_in;
use crate::pipeline::{finish, frame_stem, same_frame, source_facts, warn_user, Ctx, FrameMap, FrameSet, Manifest};
use crate::stacking::common_set;
use crate::stacking::config::AlgorithmConfig;
use crate::stacking::fits_artifact::read_fits;
use crate::stacking::measure::ChannelMeasurement;
use crate::stacking::psf_signal::{self, StarFit};
use crate::stacking::run_helpers::map_scale;
use crate::stacking::weights::{compute_group_weights, defers_weight_gate, weight_gate, FrameWeight, NotMeasuredScale, WeightInput};

/// `reason` of a fallback names "under 20 common stars"; the count it names is the module's.
const _: () = assert!(common_set::COMMON_MIN_STARS == 20);

/// The frames of `measure` that are among `frames`, in `measure`'s order (the pipeline's frame order, P2-R10): the
/// report a command works on when it was given a subset. A frame with no row in `measure` is an error naming it and
/// `starloom measure`.
pub fn subset_measure(measure: &MeasureReport, frames: &[PathBuf]) -> Result<MeasureReport> {
    let mut wanted = FrameSet::new();
    for frame in frames {
        let abs = std::path::absolute(frame).map_err(|e| anyhow::anyhow!("cannot make {} absolute: {e}", frame.display()))?;
        if !measure.frames.iter().any(|f| same_frame(&f.file, &abs)) {
            refuse!("{}: no measurement of this frame in measure.json; run `starloom measure` on it", abs.display());
        }
        wanted.insert(&abs);
    }
    let mut out = measure.clone();
    out.frames.retain(|f| wanted.contains(&f.file));
    Ok(out)
}

/// Why a group keeps its Measure-time weight inputs (ruling PD-6). Nothing here is per frame, and nothing per plane: the
/// group has one set (spec 5.4).
#[derive(Debug, Clone, PartialEq)]
enum Fallback {
    /// Fewer than `COMMON_MIN_STARS` stars are common to the members.
    TooFewStars(usize),
    /// This member has no readable `.athf` (or no measurement).
    MissingFits(usize),
    /// No member at or above the median star count has a FWHM, so there is no anchor.
    NoAnchor,
    /// The match table did not fit the candidates: a wiring bug of this module, never a property of the sky.
    MalformedTable,
}

impl Fallback {
    /// The text of the fallback warning.
    fn reason(&self) -> &'static str {
        match self {
            Fallback::TooFewStars(_) => "under 20 common stars",
            Fallback::MissingFits(_) => "member without a readable .athf",
            Fallback::NoAnchor => "no anchor",
            Fallback::MalformedTable => "match table malformed",
        }
    }

    /// The set size when one was counted, else 0.
    fn common_stars(&self) -> usize {
        match self {
            Fallback::TooFewStars(n) => *n,
            _ => 0,
        }
    }
}

/// The group's set after the match: the set and every member's flux over it, or why there is none.
enum FrameOutcome {
    Measured {
        positions: Vec<(f64, f64)>,
        per_member: Vec<common_set::CommonFlux>,
        /// The anchor's candidate stars the set was drawn from: the denominator of the anchor-map warning (PD-39).
        candidates: usize,
    },
    Fallback(Fallback),
}

/// A member's readable `.athf` fits: the frame's one list, read from plane 0 (every plane's file holds the same list);
/// `None` when it is missing or unreadable (an unreadable one is logged).
fn read_member_fits(fits_root: &Path, file: &Path) -> Option<Vec<StarFit>> {
    let path = athf_in(fits_root, frame_stem(file), 0);
    match read_fits(&path) {
        Ok(artifact) => Some(artifact.fits),
        Err(e) => {
            tracing::warn!(path = %path.display(), error = %e, "weights: fits artifact unreadable");
            None
        }
    }
}

/// The frame's list as the common set reads it: its stored figures and `.athf` fits. A frame that is not measured has no
/// FWHM and so no `MemberFrame`: `None`.
fn member_frame<'a>(ch: &ChannelMeasurement, fits: &'a [StarFit], map: &'a PixelMap) -> Option<common_set::MemberFrame<'a>> {
    Some(common_set::MemberFrame {
        fits,
        map,
        fwhm_px: ch.fwhm_px?,
        noise: ch.list_noise,
        c_stand_in: ch.aperture_correction_group.unwrap_or(1.0),
        whole: ch.whole,
    })
}

/// The common set of the group and every member's flux over it: the anchor's candidates, then each member's match
/// through its own stored map, one member's fits resident at a time (`frame_outcome` of Athenaeum's reweigh, reading the
/// `.athf` files of `fits_root`, the folder of the measurement report in use). One set per FRAME: an OSC frame's three
/// channels share its one list, so the group has one set. A frame that is not measured (no FWHM) is no member of the set (its few
/// voters would count against the set's presence): it has no list to match.
fn frame_outcome(
    ctx: &Ctx<'_>,
    fits_root: &Path,
    frames: &[MeasureFrame],
    members: &[usize],
    maps: &[&PixelMap],
    anchor: usize,
) -> Result<FrameOutcome> {
    let channel_of = |k: usize| frames[members[k]].measurement.as_ref()?.channels.first();
    let missing = |k: usize| FrameOutcome::Fallback(Fallback::MissingFits(members[k]));
    // When any member binds (its list is not whole), the candidates and the warning share use the anchor's block.
    let group_binds = (0..members.len()).any(|k| channel_of(k).is_some_and(|ch| !ch.whole));

    let cands = {
        let Some(ch) = channel_of(anchor) else {
            return Ok(missing(anchor));
        };
        let Some(fits) = read_member_fits(fits_root, &frames[members[anchor]].file) else {
            return Ok(missing(anchor));
        };
        let Some(frame) = member_frame(ch, &fits, maps[anchor]) else {
            return Ok(FrameOutcome::Fallback(Fallback::NoAnchor));
        };
        common_set::candidates(&frame, group_binds)
    };
    let mut usable = Vec::with_capacity(members.len());
    for k in 0..members.len() {
        // Between members: the group's members' `.athf` reads are the longest stretch of the reweigh.
        ctx.check_cancelled()?;
        let Some(ch) = channel_of(k) else {
            return Ok(missing(k));
        };
        let Some(fits) = read_member_fits(fits_root, &frames[members[k]].file) else {
            return Ok(missing(k));
        };
        usable.push(match member_frame(ch, &fits, maps[k]) {
            Some(frame) => common_set::match_member(&cands, &frame),
            None => vec![None; cands.len()],
        });
    }
    Ok(match common_set::common_flux(&cands, &usable, anchor) {
        common_set::CommonOutcome::Measured { positions, per_member } => {
            FrameOutcome::Measured { positions, per_member, candidates: cands.len() }
        }
        common_set::CommonOutcome::TooFewStars { stars } => FrameOutcome::Fallback(Fallback::TooFewStars(stars)),
        common_set::CommonOutcome::MalformedTable => {
            tracing::error!(candidates = cands.len(), members = usable.len(), "weights: common-set match table malformed");
            FrameOutcome::Fallback(Fallback::MalformedTable)
        }
    })
}

/// The weights `cfg` gives the frames of `measure` once they sit on `register`'s transforms: [`finish`] over the stored
/// measurements (the fold, the weights, the selection), then Athenaeum's reweigh. `measure` holds the stored
/// measurements as `measure.json` has them; its frames are the group, so a caller with a subset passes
/// [`subset_measure`]. The raw lights' facts come from the manifest of the working folder (the exposure weight reads
/// them), and the `.athf` star fits from the `fits/` folder beside the measurement report in use (`<work>/measure/fits/` for the
/// working folder's own).
///
/// Under the PSF family every member's weight is recomputed on the stars the members have in common and the weight
/// floor that Measure deferred is applied to it. In every mode the common set is built and returned in the report, for
/// the SNR gain. The reweigh never re-admits an excluded frame. A frame that registration failed on is excluded under
/// `selection.exclude_on_registration_failure` and is an error otherwise.
///
/// A frame the config includes that has no transform is an error that names it and `starloom register`: `register`
/// left it out because the selection it ran with excluded it (P2-R21, P2-R24). Nothing else is compared.
pub fn current_weights(
    ctx: &Ctx<'_>,
    measure: &MeasureReport,
    register: &RegisterReport,
    cfg: &AlgorithmConfig,
) -> Result<WeightsReport> {
    let manifest = Manifest::load(ctx.work_dir)?;
    let files: Vec<PathBuf> = measure.frames.iter().map(|f| f.file.clone()).collect();
    let sources = source_facts(&manifest, &files)?;
    let mut finished = finish(measure, cfg, &sources);
    let named = register.transforms.reference_pinned.then_some(register.transforms.reference.as_path());
    keep_named_reference(ctx, &mut finished, named)?;
    weigh(ctx, finished, &register.transforms, &sources, cfg)
}

/// A manual pin stays in the stack: when `named` (the reference the user named, when they named one) is a frame of
/// `finished` that the selection left out, it is included again, with no reason and a warning, as stage 4 of
/// Athenaeum's run forces its manual reference in (`run/reference.rs`: `included = true`, `reason = None`, "kept despite
/// selection"). `register` and [`current_weights`] both call it right after [`finish`], so the common set, the members'
/// weights and the stack see the same frames. A frame with no measurement cannot be weighed, so it cannot be kept: that
/// is an error naming it, as Athenaeum refuses a manual reference whose calibrated file is missing.
pub(crate) fn keep_named_reference(ctx: &Ctx<'_>, finished: &mut MeasureReport, named: Option<&Path>) -> Result<()> {
    let Some(named) = named else { return Ok(()) };
    let Some(frame) = finished.frames.iter_mut().find(|f| same_frame(&f.file, named)) else { return Ok(()) };
    if frame.included {
        return Ok(());
    }
    let reason = frame.reason.clone().unwrap_or_else(|| "excluded".to_string());
    if frame.measurement.is_none() {
        refuse!("the named reference frame {} is excluded: {reason}", frame.file.display());
    }
    frame.included = true;
    frame.reason = None;
    warn_user(ctx, &format!("named reference frame {} kept despite selection: {reason}", frame.file.display()));
    Ok(())
}

/// [`current_weights`] after [`finish`]: `finished` is `finish`'s result under `cfg`, `transforms` the registration.
pub(crate) fn weigh(
    ctx: &Ctx<'_>,
    mut finished: MeasureReport,
    transforms: &TransformsReport,
    sources: &FrameMap<FrameFacts>,
    cfg: &AlgorithmConfig,
) -> Result<WeightsReport> {
    // Every frame the config includes needs a map; a frame that failed to register is out.
    let rows: FrameMap<&TransformFrame> = transforms.frames.iter().map(|t| (t.file.clone(), t)).collect();
    let mut lacking: Vec<String> = Vec::new();
    for f in finished.frames.iter_mut().filter(|f| f.included) {
        match rows.get(&f.file) {
            Some(t) if t.ok && t.map.is_some() => {}
            Some(t) if t.error.as_deref().is_some_and(|e| e.starts_with(REGISTRATION_FAILED)) => {
                let reason = t.error.clone().unwrap_or_default();
                if !cfg.selection.exclude_on_registration_failure {
                    refuse!("{}: {reason}", f.file.display());
                }
                tracing::warn!(path = %f.file.display(), reason = %reason, "frame excluded");
                f.included = false;
                f.reason = Some(reason);
            }
            Some(t) => lacking.push(format!("{} ({})", f.file.display(), t.error.as_deref().unwrap_or("no transform"))),
            None => lacking.push(format!("{} (no row in transforms.json)", f.file.display())),
        }
    }
    if !lacking.is_empty() {
        let shown = lacking.iter().take(3).cloned().collect::<Vec<_>>().join("; ");
        let more = if lacking.len() > 3 { format!(" and {} more", lacking.len() - 3) } else { String::new() };
        refuse!(
            "{} frame(s) are included under this config but have no transform: {shown}{more}; run `starloom register` \
             with this config",
            lacking.len()
        );
    }

    let settings = WeightSettings {
        weight_mode: cfg.measurement.weight_mode,
        formula: cfg.measurement.formula.clone(),
        keyword: cfg.measurement.keyword.clone(),
        selection: cfg.selection,
    };
    let mut report = WeightsReport::new(settings);

    // The members: included, measured (ten voters or more), weighed, registered. A frame under ten voters is no member of
    // the common set (its few voters would count against the set's presence); under the PSF family it is weighed apart
    // (issue #38), as Athenaeum's reweigh does.
    let members: Vec<usize> = finished
        .frames
        .iter()
        .enumerate()
        .filter(|(_, f)| f.included && f.weight.is_some() && f.measurement.as_ref().is_some_and(|m| m.is_measured()))
        .map(|(i, _)| i)
        .collect();
    let sparse: Vec<usize> = if defers_weight_gate(cfg.measurement.weight_mode) {
        finished
            .frames
            .iter()
            .enumerate()
            .filter(|(_, f)| f.included && f.weight.is_some() && f.measurement.as_ref().is_some_and(|m| !m.is_measured()))
            .map(|(i, _)| i)
            .collect()
    } else {
        Vec::new()
    };
    if !members.is_empty() {
        reweigh(ctx, &mut finished, &members, &sparse, &rows, transforms, sources, cfg, &mut report)?;
    } else {
        // No member, so no set to build: the not-measured frames keep their Measure-time weights, floor judged.
        let pinned: Option<&Path> = transforms.reference_pinned.then_some(transforms.reference.as_path());
        weigh_not_measured(ctx, &mut finished, &sparse, None, pinned, cfg);
    }
    report.frames = finished
        .frames
        .into_iter()
        .map(|f| WeightFrame { file: f.file, measurement: f.measurement, weight: f.weight, included: f.included, reason: f.reason })
        .collect();
    Ok(report)
}

/// `reweigh_group` for the one group: the anchor, the frame's one common set, the PSF family's weights over it and the
/// deferred floor. The frames of `finished` are updated in place and the sets land in `report`.
#[allow(clippy::too_many_arguments)]
fn reweigh(
    ctx: &Ctx<'_>,
    finished: &mut MeasureReport,
    members: &[usize],
    sparse: &[usize],
    rows: &FrameMap<&TransformFrame>,
    transforms: &TransformsReport,
    sources: &FrameMap<FrameFacts>,
    cfg: &AlgorithmConfig,
    report: &mut WeightsReport,
) -> Result<()> {
    // PD-19 b: the set is built in every mode; the channel writes and the weights (phases 2 and 3 below) are the PSF
    // family's.
    let psf_family = defers_weight_gate(cfg.measurement.weight_mode);
    let fits_root = finished.fits_root(ctx.work_dir);

    // Phase 1, on shared borrows: the anchor and the group's one outcome (one set per frame, spec 5.4).
    let maps: Vec<&PixelMap> = members
        .iter()
        .map(|&i| rows.get(&finished.frames[i].file).and_then(|t| t.map.as_ref()).expect("a member has a transform"))
        .collect();
    let (anchor, outcome, nch) = {
        let frames = finished.frames.as_slice();
        let meas = |k: usize| frames[members[k]].measurement.as_ref().expect("a member is measured");
        let n = members.len();
        let nch = (0..n).map(|k| meas(k).channels.len()).max().unwrap_or(0);
        // The frame figures: a frame's star list is one, equal on every channel, so channel 0 speaks for the frame. The
        // weighted count is the list's Horvitz-Thompson sum; a frame that is not measured has no FWHM and is never the anchor.
        let fwhm: Vec<Option<f64>> = (0..n).map(|k| meas(k).mean_fwhm_px_measured()).collect();
        let unsaturated: Vec<f64> = (0..n).map(|k| meas(k).channels.first().map_or(0.0, |c| c.stars_unsaturated)).collect();
        // The frame's place in the pipeline's order stands for the catalog id the tie breaks on.
        let frame_ids: Vec<i64> = members.iter().map(|&i| i as i64).collect();
        let anchor = common_set::pick_anchor(&fwhm, &unsaturated, &frame_ids);

        // The match radius is built from frame-pixel FWHMs and applied in group pixels: a map whose scale is not 1 is
        // not corrected for, only logged.
        for k in 0..n {
            let scale = map_scale(maps[k], meas(k).width, meas(k).height);
            if scale.is_finite() && (scale - 1.0).abs() > 0.05 {
                tracing::debug!(path = %frames[members[k]].file.display(), map_scale = scale, "weights: registration map scale differs from 1");
            }
        }

        let outcome = match anchor {
            None => FrameOutcome::Fallback(Fallback::NoAnchor),
            Some(a) => frame_outcome(ctx, &fits_root, frames, members, &maps, a)?,
        };
        (anchor, outcome, nch)
    };
    let anchor_file = anchor.map(|a| finished.frames[members[a]].file.clone());

    // Phase 2: record the outcome. Every channel of a frame carries the frame's one set and its one PSF-family weight;
    // the group's `common_stars` record keeps one entry per plane for the consumers that index it by plane.
    let any_measured = matches!(outcome, FrameOutcome::Measured { .. });
    let mut paired: Option<Vec<usize>> = None;
    let set: Option<Vec<(f64, f64)>> = match outcome {
        FrameOutcome::Measured { positions, per_member, candidates } => {
            let stars = positions.len();
            if psf_family {
                for (&i, cf) in members.iter().zip(&per_member) {
                    let Some(m) = finished.frames[i].measurement.as_mut() else { continue };
                    // The weight is read once per frame, on the list's own noise (the green sites' for an OSC frame), and
                    // written to every channel (spec 5.4). All native units: the estimators are scale-invariant.
                    let (noise, m_star) = m.channels.first().map_or((0.0, 0.0), |c| (c.list_noise, c.list_m_star));
                    let (weight, snr) = (psf_signal::psf_signal_weight(cf.tflux, cf.tmean_flux, noise, m_star), psf_signal::psf_snr(cf.tflux, noise));
                    for ch in &mut m.channels {
                        ch.common_tflux = Some(cf.tflux);
                        ch.common_tmean_flux = Some(cf.tmean_flux);
                        ch.common_stars = Some(stars);
                        ch.psf_signal_weight = weight;
                        ch.psf_snr = snr;
                    }
                }
            }
            paired = Some(per_member.iter().map(|cf| cf.paired).collect());
            tracing::info!(
                anchor = anchor_file.as_ref().map(|p| p.display().to_string()).unwrap_or_default(),
                common_stars = stars,
                candidates,
                count = members.len(),
                "weights: frame-common star set"
            );
            // PD-39: candidates enter group coordinates through the anchor's one registration map, so an error of that
            // map larger than the match radius takes a star out of every member at once.
            if common_set::set_is_small_against_candidates(stars, candidates) {
                tracing::warn!(
                    common_stars = stars,
                    candidates,
                    "weights: common set far under the anchor's candidates; the anchor's registration map may be wrong"
                );
            }
            Some(positions)
        }
        FrameOutcome::Fallback(f) => {
            tracing::warn!(
                common_stars = f.common_stars(),
                fallback = "measure_time",
                reason = f.reason(),
                "weights: no frame-common star set"
            );
            // Outside the PSF family the group has no weights to keep (they are Measure's either way): what it loses is
            // the SNR gain.
            let consequence = if psf_family { "its weights keep the Measure-time values" } else { "its SNR gain is not measured" };
            let named = match &f {
                Fallback::MissingFits(i) => format!(" ({}; {})", f.reason(), finished.frames[*i].file.display()),
                _ => format!(" ({})", f.reason()),
            };
            warn_user(ctx, &format!("no frame-common star set{named}; {consequence}"));
            None
        }
    };
    // The record stays whenever this phase ran: a group whose set fell back reaches integrate as `Some([None, ...])`, a
    // fallback that warns, so an empty list means "never reweighed" and nothing else.
    report.common_stars = vec![set; nch];
    let paired_by_plane: Vec<Option<Vec<usize>>> = vec![paired; nch];
    if !psf_family {
        // PD-19 b: Measure's weights and its floor stand as they are (PD-5).
        return Ok(());
    }

    // Phase 3: the weights over the members, and the floor that Measure deferred. A group whose set fell back keeps the
    // weights Measure gave it, on its one scale (PD-6); the floor runs on them. Otherwise the members' weights are
    // recomputed from the frame's one set and normalized over the members.
    let recomputed: Option<Vec<FrameWeight>> = any_measured.then(|| {
        let inputs: Vec<WeightInput> = members
            .iter()
            .map(|&i| WeightInput {
                measurement: finished.frames[i].measurement.as_ref().expect("a member is measured"),
                exposure_s: sources.get(&finished.frames[i].file).and_then(|s| s.exptime_s),
                keyword_value: None,
                kept: false, // the CLI keeps nothing
            })
            .collect();
        let excluded = vec![false; inputs.len()];
        // A member that fails a gross bar is a named reference kept despite the selection: it sets no maximum and
        // weighs 0 (`compute_group_weights`), as at Measure.
        compute_group_weights(&inputs, cfg.measurement.weight_mode, &cfg.measurement.formula, &excluded, &cfg.selection)
    });
    let weights: Vec<FrameWeight> = match recomputed {
        Some(w) => w,
        None => members.iter().map(|&i| finished.frames[i].weight.clone().expect("a member is weighed")).collect(),
    };
    // The not-measured frames' scale reads the members' Measure-time weights, taken before the loop below replaces them.
    let scale: Option<NotMeasuredScale> = (any_measured && !sparse.is_empty()).then(|| {
        let measure_time: Vec<&FrameWeight> =
            members.iter().map(|&i| finished.frames[i].weight.as_ref().expect("a member is weighed")).collect();
        NotMeasuredScale::of_members(&measure_time, &weights)
    });
    // PD-17: only a named reference stays under the floor (Athenaeum forces a manual pin in despite the selection); an
    // auto reference is the geometry's origin and nothing more, and is excluded like any frame.
    let pinned: Option<&Path> = transforms.reference_pinned.then_some(transforms.reference.as_path());
    for (k, w) in weights.into_iter().enumerate() {
        let i = members[k];
        for (plane, paired) in paired_by_plane.iter().enumerate() {
            if let (Some(paired), Some(weight)) = (paired, w.normalized.get(plane)) {
                tracing::debug!(path = %finished.frames[i].file.display(), plane, paired_stars = paired[k], weight = *weight, "frame reweighed");
            }
        }
        let gate = weight_gate(&w, &cfg.selection);
        finished.frames[i].weight = Some(w);
        apply_weight_floor(ctx, &mut finished.frames[i], gate, pinned);
    }
    weigh_not_measured(ctx, finished, sparse, scale.as_ref(), pinned, cfg);
    // One scale per weights table (PD-6): a frame the reweigh did not weigh carries no weight.
    if any_measured {
        let member_set: HashSet<usize> = members.iter().chain(sparse).copied().collect();
        for (i, f) in finished.frames.iter_mut().enumerate() {
            if !member_set.contains(&i) {
                f.weight = None;
            }
        }
    }
    Ok(())
}

/// The 5 % weight floor's verdict on one included frame, applied the same way to a member and to a not-measured frame
/// (issue #38): a frame under it is excluded with the floor's reason, except the named reference, which stays with a
/// warning (PD-17). The caller has already stored the frame's weight.
fn apply_weight_floor(ctx: &Ctx<'_>, frame: &mut MeasureFrame, gate: Option<String>, pinned: Option<&Path>) {
    let Some(reason) = gate else { return };
    if pinned.is_some_and(|p| same_frame(p, &frame.file)) {
        warn_user(ctx, &format!("the reference frame {} is kept despite its weight: {reason}", frame.file.display()));
    } else {
        tracing::warn!(path = %frame.file.display(), reason = %reason, "frame excluded");
        frame.included = false;
        frame.reason = Some(reason);
    }
}

/// `weigh_not_measured` of Athenaeum's reweigh: weighs the included, not-measured frames of a PSF-family group (issue #38)
/// on the members' scale when the group has a set (`scale`), at their Measure-time weight when it fell back or has no
/// member (`None`); then the floor and the named-reference exception, as for a member. One `info!` names the frames.
fn weigh_not_measured(
    ctx: &Ctx<'_>,
    finished: &mut MeasureReport,
    sparse: &[usize],
    scale: Option<&NotMeasuredScale>,
    pinned: Option<&Path>,
    cfg: &AlgorithmConfig,
) {
    if sparse.is_empty() {
        return;
    }
    let mut named: Vec<String> = Vec::with_capacity(sparse.len());
    for &i in sparse {
        let measure_time = finished.frames[i].weight.clone().expect("a not-measured frame is weighed");
        let w = match scale {
            Some(scale) => scale.weigh(&measure_time),
            None => measure_time,
        };
        tracing::debug!(path = %finished.frames[i].file.display(), weight = w.normalized_mean, "frame weighed without a star set");
        named.push(finished.frames[i].file.display().to_string());
        let gate = weight_gate(&w, &cfg.selection);
        finished.frames[i].weight = Some(w);
        apply_weight_floor(ctx, &mut finished.frames[i], gate, pinned);
    }
    tracing::info!(
        count = named.len(),
        frames = %named.join(", "),
        basis = if scale.is_some() { "members_scale" } else { "measure_time" },
        "weights: not-measured frames weighed"
    );
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::sync::atomic::AtomicBool;
    use std::sync::Arc;

    use super::*;
    use crate::pipeline::NoProgress;

    fn weight(raw: f64, normalized: f64) -> FrameWeight {
        FrameWeight { channels: vec![raw], normalized: vec![normalized], mean: raw, normalized_mean: normalized, missing: None }
    }

    fn row(name: &str, w: FrameWeight) -> MeasureFrame {
        MeasureFrame {
            file: PathBuf::from(name),
            measurement: None,
            weight: Some(w),
            included: true,
            reason: None,
            measure_floored: true,
            folded_from: Vec::new(),
        }
    }

    fn with_ctx(f: impl FnOnce(&Ctx<'_>)) {
        let pool = Arc::new(rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap());
        let cancel = AtomicBool::new(false);
        let dir = tempfile::tempdir().unwrap();
        let ctx = Ctx { pool, cancel: &cancel, progress: &NoProgress, memory_budget_bytes: 1 << 30, work_dir: dir.path() };
        f(&ctx);
    }

    fn report(frames: Vec<MeasureFrame>) -> MeasureReport {
        let mut r = MeasureReport::new(AlgorithmConfig::default(), BTreeMap::new());
        r.frames = frames;
        r
    }

    /// Athenaeum issue #38, the pipeline's mirror of the reweigh: a not-measured frame is weighed on the members' scale
    /// (its Measure-time raw weight times the median of set weight over Measure-time weight, over the members' maximum,
    /// capped at 1), the 5 % floor judges it as a member, and the named reference stays under it.
    #[test]
    fn a_not_measured_frame_is_weighed_on_the_members_scale_and_meets_the_floor() {
        let cfg = AlgorithmConfig::default();
        // Members: Measure-time raw 4, 2, 1 became 8, 6, 5 on the set (ratios 2, 3, 5: the median is 3; the maximum 8).
        let measure_time = [weight(4.0, 1.0), weight(2.0, 0.5), weight(1.0, 0.25)];
        let set = [weight(8.0, 1.0), weight(6.0, 0.75), weight(5.0, 0.625)];
        let scale = NotMeasuredScale::of_members(&measure_time.iter().collect::<Vec<_>>(), &set);
        assert_eq!((scale.ratio.clone(), scale.max.clone()), (vec![3.0], vec![8.0]));
        let frames = vec![
            row("big.fits", weight(2.0, 0.5)),      // 2 x 3 = 6: 0.75
            row("huge.fits", weight(10.0, 1.0)),    // 30: capped at 1, sets no maximum
            row("faint.fits", weight(0.1, 0.025)),  // 0.3 / 8 = 0.0375: under the floor
            row("pinned.fits", weight(0.1, 0.025)), // the same, but the named reference
        ];
        with_ctx(|ctx| {
            let mut finished = report(frames);
            let pinned = PathBuf::from("pinned.fits");
            weigh_not_measured(ctx, &mut finished, &[0, 1, 2, 3], Some(&scale), Some(&pinned), &cfg);
            let at = |i: usize| finished.frames[i].weight.clone().unwrap();
            assert!((at(0).normalized_mean - 0.75).abs() < 1e-12 && (at(0).channels[0] - 6.0).abs() < 1e-12);
            assert_eq!(at(1).normalized_mean, 1.0, "capped at 1");
            assert!((at(2).normalized_mean - 0.0375).abs() < 1e-12);
            assert!(finished.frames[0].included && finished.frames[1].included);
            assert!(!finished.frames[2].included);
            assert!(finished.frames[2].reason.as_deref().is_some_and(|r| r.contains("below 0.05 of the group maximum")));
            assert!(finished.frames[3].included, "the named reference stays under the floor");
        });
    }

    /// With no set (a group that fell back, or has no member) a not-measured frame keeps its Measure-time weight, and the
    /// floor still judges it.
    #[test]
    fn a_not_measured_frame_without_a_set_keeps_its_measure_time_weight() {
        let cfg = AlgorithmConfig::default();
        with_ctx(|ctx| {
            let mut finished = report(vec![row("a.fits", weight(2.0, 0.5)), row("b.fits", weight(0.1, 0.03))]);
            weigh_not_measured(ctx, &mut finished, &[0, 1], None, None, &cfg);
            assert_eq!(finished.frames[0].weight, Some(weight(2.0, 0.5)));
            assert!(finished.frames[0].included);
            assert!(!finished.frames[1].included, "0.03 is under the 5 % floor");
        });
    }
}
