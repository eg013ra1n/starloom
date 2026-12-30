//! Local normalization: per-frame `A(x,y)`/`B(x,y)` grids in the reference geometry, applied as `v' = A·v + B`.
//! `grid` holds the grid type itself (`LnGrid`), the bicubic B-spline evaluator that turns the coarse stride grid
//! into per-pixel `A`/`B` values, and the `.athln` binary sidecar one frame's grids (one per channel, `LnFrameGrids`)
//! round-trip through. `background` is the robust large-scale surface of one plane on the same stride mesh: of the
//! difference `reference − A·frame` it is `B`. `scale` is the frame-global multiplicative term `s` — the RCR location of
//! matched-star PSF-flux ratios, the grid's `A`. `reference` is the per-group low-noise reference (`LnReference`) the
//! background and scale are measured against, built by sharing `stacking::integrate::integrate_planes`, the same
//! per-plane engine loop `integrate_group` drives.
//!
//! [`normalize_frame`] is the per-frame driver: it warps one calibrated frame into the reference geometry (a
//! one-frame [`crate::integration::registered_source::RegisteredSource`], whole plane per channel), takes the PSF
//! relative scale against the SAME channel of the reference as `A` (`A = s` — or, with `localScale` on, the local scale
//! spline sampled node by node), models `reference − A·frame` over the pixels both have as `B`, and writes the two as one
//! [`LnGrid`] per channel into one `.athln` sidecar. `stacking::run` (the orchestration layer) owns resolving/caching the
//! [`LnReference`] itself, fanning this out over a group's included frames, and recording the outcome in the run's
//! provenance — none of that DB/artifact bookkeeping belongs in this low-level module.

use std::borrow::Cow;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

use rayon::prelude::*;

use crate::geometry::ThinPlateSpline;
use crate::integration::banded::BandPlanes;
use crate::integration::registered_source::{MaterializedFrame, RegisteredFrame, RegisteredSource};
use crate::integration::source::FrameSource;
use crate::integration::stats::median_in_place;
use crate::integration::IntegrationError;
use crate::resample::Interpolation;
use crate::stacking::integrate::{LocalNormalizationConfig, StackFrame};
use crate::stacking::measure::MeasureOptions;
use crate::stacking::psf_signal::StarFit;

pub mod aperture;
pub mod background;
pub mod grid;
pub mod reference;
pub mod scale;
pub mod scale_rule;
pub mod selection;

pub use scale_rule::{
    effective_scale_mode, resolve_scale, snap_ln_scale, LEGACY_DEFAULT_LN_SCALE, LN_SCALES,
    MAX_GRID_SIZE, MIN_GRID_SIZE,
};
pub use aperture::{
    aperture_multiple, circle_flux, ApertureSide, FiniteMask, GROWTH_OUTER_FWHM, GROWTH_PAIRS,
    SKY_INNER_FWHM, SKY_OUTER_FWHM,
};
pub use background::{
    BackgroundModel, BackgroundRefusal, Surface, TileNoise, TileStat, TileTable, HIGH_CLIP,
};
pub use selection::{rank_candidates, Candidates, SelectionRule, SelectionSide};
use grid::LnScratch;
pub use grid::{LnFrameGrids, LnGrid};
pub use reference::{build_reference, read_reference, write_reference, LnReference};
pub use scale::{
    clipped_stars, relative_scale, relative_scale_from_seeds, relative_scale_from_seeds_with_breakdown,
    relative_scale_from_seeds_with_diag, ln_fit_options, PreparedReferenceChannel, ScaleInputs, ScaleMatchDiag, ScaleResult,
    SeedFilterBreakdown, LN_BARYCENTRE_PASS_THRESHOLD, LN_LOCAL_SCALE_MIN_STARS,
    LN_LOCAL_SCALE_SMOOTHING_SIGMAS, LN_RCR_LIMIT,
};

/// The LN model's own version, folded into the normalization subtree so a change in what an existing config produces
/// moves the `ln` and `ln_reference` hashes together. 1 = the cell model (implicit, never written); 2 = the
/// background model at the scale; 3 = the star selection; 4 = the reference-frames saturation map; 5 = the exact
/// linear-fit line (the LN reference is integrated through `LinearFitClip`, so its pixels moved with the
/// least-absolute-deviation line of `INTEGRATE_VERSION` 2); 6 = the one list and the one fit (the seeds are the
/// frame's stored star list on every plane, the reference's seeds come from the one measure path, there is no
/// detection fallback and no seeds calibration); 7 = no low clip in the tile cleaning, every finite pixel up to the
/// high clip enters its tile; 8 = the target's refit stops at the pairs the scale uses, so the common aperture's FWHM
/// is the median over those; 9 = the matched pairs are cleaned at Chauvenet's limit, [`LN_RCR_LIMIT`]; 10 = the stars
/// the sensor clipped, by the SATURATED flags of the frame's list and of the lists of the reference's frames, give no
/// pair, in place of the cut at a fraction of the plane's maximum and of 4's map; 11 = the reference and the warped
/// target are measured and fitted on their covered pixels only, the canvas' fill is no sky and no noise; 12 = `B` is the
/// surface of the one difference `reference − A·frame`, no longer of two backgrounds, and that surface follows a slope to
/// the border (Athenaeum issue #146); 13 = the reference is integrated from frames normalized over the area they share
/// with the group's reference where their fields differ (`INTEGRATE_VERSION` 7, Athenaeum issue #175); bump it again
/// whenever an existing config's output moves.
pub const LN_MODEL_VERSION: u32 = 13;

/// How far from a reference star (px) a frame's star, mapped by its registration, may lie and still be that star: the
/// pairing's radius, and the one a clipped star of a reference frame claims its reference star with.
pub const LN_MATCH_RADIUS_PX: f64 = 4.0;

/// What [`normalize_frame`] is given to seed the relative-scale step with: the frame's ONE star list (every kept fit,
/// sorted by flux, the list Measure stored), which every plane of the frame reads. Their positions are mapped through
/// the frame's registration and refitted on the warped plane with the one fit
/// ([`scale::relative_scale_from_seeds`]); a list under [`scale::MIN_MATCHES`] stars, or one whose pairs fall under it,
/// is [`LnError::TooFewMatches`] (the frame's existing too-few outcome), never a detection on the warped frame.
pub enum LnScaleSeeds<'a> {
    /// The frame's accepted [`StarFit`]s: one list per plane, or the one list of the frame (a slice of one entry is
    /// read by every plane).
    Measured(&'a [Vec<StarFit>]),
}

impl LnScaleSeeds<'_> {
    /// This plane's list: its own entry, else the frame's one list (the first entry).
    fn plane_fits(&self, plane: usize) -> &[StarFit] {
        match self {
            LnScaleSeeds::Measured(fits) => fits
                .get(plane)
                .or_else(|| fits.first())
                .map_or(&[][..], |pf| pf.as_slice()),
        }
    }
}

/// Safety band on the SAMPLED local-scale surface, as a fraction of the global scale `s`: a flat-field residual that
/// moves the relative scale by more than a quarter of `s` between two corners of the same frame is not a flat-field
/// residual — it is a spline that left its node cloud or a fit that went wrong. Such a surface is refused as a whole
/// and the channel keeps the constant `A = s`, loudly. Real vignetting-driven residuals are a few percent, so this is
/// an order of magnitude of headroom, not a working limit.
///
/// It lives here, beside `a_grid`, and not next to the other local-scale constants in [`scale`]: the band is a
/// property of the SAMPLED grid, which is this module's job — `scale` never sees a grid, only the spline it hands
/// over.
pub const LN_LOCAL_SCALE_MAX_DEVIATION: f64 = 0.25;

/// How a group's LN fits treat what a member and the LN reference do not both cover. `Legacy` — every frame set —
/// sanitizes non-finite pixels to the plane's median for detection, exactly as before. `Masked` — a project on its
/// grid — fits each member on its overlap with the reference: detection planes fill the rest with 0.0 (the fast
/// detector leaves values <= 0 out of its global background histogram and exact zeros out of its global RMS; its
/// local steps still see them, which is why seeds near the edge are dropped), and seeds within [`LN_MASK_MARGIN_PX`] of
/// the overlap's edge are dropped. `B` is modelled on the pixels both have in either mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LnOverlap {
    /// The member's pixels are sanitized to the plane median for detection and fitted over the whole frame (a
    /// frame set's behaviour).
    Legacy,
    /// The member is fitted on its overlap with the reference only (a project on its grid).
    Masked,
}

/// Smallest overlap with the LN reference, as a fraction of a member's own footprint, at which the member is
/// locally normalized; below it the member keeps global normalization.
///
/// A member whose overlap with the LN reference is under this fraction of its own footprint keeps global
/// normalization.
pub const LN_MIN_OVERLAP: f64 = 0.25;

/// The PSF fit region's hard cap (`psf_signal::fit_one`, `.min(48)`): a
/// seed this far inside the overlap fits on overlap pixels only.
pub const LN_MASK_MARGIN_PX: usize = 48;

/// `valid` eroded by `margin` (Chebyshev): a pixel stays valid when every
/// pixel within `margin` of it, inside the image, is valid. Two separable
/// passes over prefix sums, `O(width * height)`.
pub fn eroded_mask(valid: &[bool], width: usize, height: usize, margin: usize) -> Vec<bool> {
    let mut rows = vec![false; valid.len()];
    let mut prefix = vec![0u32; width.max(height) + 1];
    for y in 0..height {
        let row = &valid[y * width..(y + 1) * width];
        for x in 0..width {
            prefix[x + 1] = prefix[x] + (!row[x]) as u32;
        }
        for x in 0..width {
            let (a, b) = (x.saturating_sub(margin), (x + margin + 1).min(width));
            rows[y * width + x] = prefix[b] - prefix[a] == 0;
        }
    }
    let mut out = vec![false; valid.len()];
    for x in 0..width {
        for y in 0..height {
            prefix[y + 1] = prefix[y] + (!rows[y * width + x]) as u32;
        }
        for y in 0..height {
            let (a, b) = (y.saturating_sub(margin), (y + margin + 1).min(height));
            out[y * width + x] = prefix[b] - prefix[a] == 0;
        }
    }
    out
}

/// Local-normalization errors shared by every step of the stage: a frame that cannot be trusted for LN (too few
/// matched stars — see [`scale::relative_scale`]), sidecar/artifact I/O, or anything else that needs no variant of
/// its own.
#[derive(Debug)]
pub enum LnError {
    /// Fewer than [`scale::MIN_MATCHES`] star pairs survived matching. The
    /// run excludes the frame from local normalization with this exact
    /// message (`excluded: "local normalization: N matched stars (< 20)"`)
    /// unless its rejection algorithm is not `local`, in which case the frame
    /// keeps global normalization instead and this is logged as a warning.
    TooFewMatches {
        /// Star pairs that survived matching (fewer than the minimum of 20); when the frame's own list is shorter than
        /// the minimum, the stars it lists (no pairing runs then).
        matches: usize,
    },
    /// The common aperture could not measure [`scale::MIN_MATCHES`] pairs: `valid` pairs had a whole circle and a
    /// half-present sky annulus on both frames out of `matched` valid PSF-signal pairs (`fwhm_known = false`: no
    /// finite fitted FWHM sized the aperture at all). Treated exactly like [`Self::TooFewMatches`] everywhere (the
    /// run excludes the frame); only the text differs, so the cause is named.
    CommonApertureShortfall {
        /// Pairs with a whole circle and a half-present sky annulus on both frames.
        valid: usize,
        /// Valid star-flux pairs before the aperture test.
        matched: usize,
        /// `false` when no finite fitted FWHM could size the aperture at all.
        fwhm_known: bool,
    },
    /// Reading or writing a sidecar failed.
    Io(std::io::Error),
    /// Any other failure, with its message.
    Other(String),
    /// The member overlaps the LN reference on too small a share of its footprint.
    ///
    /// The member overlaps the LN reference on less than [`LN_MIN_OVERLAP`] of its own footprint (channel 0). The run
    /// keeps it on its global normalization; it is never an exclusion.
    LowOverlap {
        /// The member's overlap with the reference as a fraction (0 to 1) of its own footprint.
        fraction: f64,
    },
}

impl std::fmt::Display for LnError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            LnError::TooFewMatches { matches } => {
                write!(
                    f,
                    "local normalization: {matches} matched stars (< {})",
                    scale::MIN_MATCHES
                )
            }
            LnError::CommonApertureShortfall {
                valid,
                matched,
                fwhm_known: true,
            } => write!(
                f,
                "local normalization: {valid} of {matched} matched stars fit the common aperture inside the frame (< {}); PSF signal may keep this frame",
                scale::MIN_MATCHES
            ),
            LnError::CommonApertureShortfall {
                matched,
                fwhm_known: false,
                ..
            } => write!(
                f,
                "local normalization: no finite star FWHM among {matched} matched stars to size the common aperture; PSF signal may keep this frame"
            ),
            LnError::Io(e) => write!(f, "local normalization: I/O error: {e}"),
            LnError::Other(msg) => write!(f, "local normalization: {msg}"),
            LnError::LowOverlap { fraction } => write!(
                f,
                "local normalization: the frame overlaps the LN reference on {:.0} % of its footprint (< {:.0} %)",
                fraction * 100.0,
                LN_MIN_OVERLAP * 100.0
            ),
        }
    }
}

impl std::error::Error for LnError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            LnError::Io(e) => Some(e),
            LnError::TooFewMatches { .. }
            | LnError::CommonApertureShortfall { .. }
            | LnError::Other(_)
            | LnError::LowOverlap { .. } => None,
        }
    }
}

/// One frame's stage-6 outcome: where its sidecar landed, the frame-level scale/matches/background-sample counts the
/// run logs and reports in its provenance — averaged/summed across channels when the frame carries more than one (a
/// debayered OSC light): `scale` is the mean of every channel's own [`scale::ScaleResult::scale`] (a single number
/// for `SummaryFrame.ln_scale`/the `FramesTable` UI column; each channel's own value is still exactly what its own
/// [`LnGrid::global_scale`] carries), `matches` and the four background counters are the SUM over channels (how much
/// data backed the whole frame's normalization, not just one channel's).
#[derive(Debug, Clone, Default)]
pub struct LnFrameOutcome {
    /// Where the frame's local-normalization sidecar was written.
    pub sidecar: std::path::PathBuf,
    /// The frame's global relative scale, unitless (mean over channels).
    pub scale: f64,
    /// Matched star pairs the scale rests on (sum over channels).
    pub matches: usize,
    /// Tiles of the difference `reference − A·frame` its final fit used (sum over channels).
    pub samples: usize,
    /// Tiles the fit's rejection rounds left out (sum over channels).
    pub samples_rejected: usize,
    /// Knot cells whose support fell under the floor (sum over channels).
    pub cells_unsupported: usize,
    /// Wall time (ms) spent warping into the reference geometry, summed across every channel.
    pub warp_ms: u64,
    /// Wall time (ms) spent on the target's tile noise and on the difference and its model, summed across every
    /// channel.
    pub background_ms: u64,
    /// Wall time (ms) spent measuring the PSF-flux relative scale, summed
    /// across every channel.
    pub scale_ms: u64,
    /// Wall time (ms) writing the `.athln` sidecar — once for the whole
    /// frame, not per channel.
    pub write_ms: u64,
    /// Of `scale_ms`, how much was mapping and pre-selecting the target's seeds from the frame's list inside
    /// [`scale::relative_scale_from_seeds`] (the mark keeps an old name) — summed across every channel, same contract
    /// as `scale_ms` itself.
    pub detect_ms: u64,
    /// Reserved; always `0`.
    pub refine_ms: u64,
    /// Of `scale_ms`, how much was the one fit of the target's seeds, summed across every channel.
    pub fit_ms: u64,
    /// Of `scale_ms`, how much was matching + RCR (and, when on, the local
    /// scale spline), summed across every channel.
    pub match_ms: u64,
    /// Where the frame's relative scales came from: always `"seeds"` (the frame's one stored list, refitted on the
    /// warped plane by [`scale::relative_scale_from_seeds`]); a frame with too few stars is an error, never a
    /// different source.
    ///
    /// `"detected"` is no longer written. The pipeline's persisted `NormalizeRow::scale_source`
    /// (`pipeline/formats/normalize.rs`) is a free string and DECODES any value, so a report of an old version that
    /// carries `"detected"` still loads. Named `ln_scale_source` after the logging dictionary's own `ln_` prefix
    /// rule, and to keep it clearly apart from `stacking::groups::GroupFrame::scale_source`, the source of the PIXEL
    /// scale, an unrelated thing.
    pub ln_scale_source: &'static str,
    /// Each channel's own final relative scale — the constant term of that
    /// channel's `A` (`scale` above is their mean). Indexed like the LN
    /// reference's planes.
    pub channel_scales: Vec<f64>,
    /// The growth-curve correction factor, unitless, kept for the run summary.
    ///
    /// Kept on the run summary: the growth-curve factor ([`scale::ScaleResult::growth_factor`]), the MEAN over the
    /// channels that report one, like `scale`. `None` unless the growth-curve aperture ran.
    pub growth_factor: Option<f64>,
    /// F1's pair count ([`scale::ScaleResult::growth_pairs`]), the MINIMUM over the channels that report one, so an
    /// OSC channel at floor (ii) (`Some(0)`: no pair had its outer circle on both frames, the 2 x FWHM ratio kept)
    /// shows on the frame instead of being averaged away. `None` exactly when `growth_factor` is.
    pub growth_pairs: Option<usize>,
    /// The TARGET side's aperture correction `c` as the module gave it on the registered plane
    /// ([`scale::ScaleResult::target_aperture_correction`]), the MEAN over the channels, like `fwhm_px`, but only
    /// when EVERY channel measured one (the `beta_own` rule): a target channel at floor (i) makes it `None`.
    pub target_aperture_correction: Option<f64>,
}

/// What one channel's scale call reported for the run summary (Plan B B0, PB-2): F1's growth factor and pair count and
/// the TARGET plane's aperture correction `c`, each `None` where the call did not measure it.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(crate) struct PlaneReadings {
    pub growth_factor: Option<f64>,
    pub growth_pairs: Option<usize>,
    pub target_aperture_correction: Option<f64>,
}

/// The frame-level reading of the planes' [`PlaneReadings`] (R-PB0-5, R-PB0-6): one pure fold, so its rules are pinned
/// without a registered frame.
/// - `growth_pairs` is the MINIMUM over the planes that report one, so an OSC channel at floor (ii) (`Some(0)`) shows on
///   the frame instead of being averaged away;
/// - `growth_factor` is the MEAN over the planes that report one, like `scale`;
/// - `target_aperture_correction` is the MEAN only when EVERY plane carries a `c` (the rule `beta_own` follows): a target
///   plane at floor (i) makes it `None`, never a mean over the others that would hide the floor. `None` for no planes.
pub(crate) fn fold_plane_readings(planes: &[PlaneReadings]) -> PlaneReadings {
    let mean = |v: Vec<f64>| (!v.is_empty()).then(|| v.iter().sum::<f64>() / v.len() as f64);
    let target_cs: Vec<f64> = planes
        .iter()
        .filter_map(|p| p.target_aperture_correction)
        .collect();
    PlaneReadings {
        growth_factor: mean(planes.iter().filter_map(|p| p.growth_factor).collect()),
        growth_pairs: planes.iter().filter_map(|p| p.growth_pairs).min(),
        target_aperture_correction: if target_cs.len() == planes.len() {
            mean(target_cs)
        } else {
            None
        },
    }
}

/// The median of ONLY the finite pixels of `plane` (fix round 1, item 7):
/// [`median_of`]'s `total_cmp`-based sort is a genuine total order even over
/// NaN, so it never panics — but a NaN-laden plane still SKEWS a whole-plane
/// median computed that way, since `total_cmp` sorts every NaN to one
/// extreme rather than treating it as absent (exactly what a warped frame's
/// off-canvas strip is: absent data, not a real low/high value). `f64::NAN`
/// when there is no finite pixel at all — the fully-invalid background-grid
/// refusal upstream (fix round 1, item 3) means this is never the only
/// signal of that case reaching a caller.
fn median_of_finite(plane: &[f32]) -> f64 {
    let mut finite: Vec<f32> = plane.iter().copied().filter(|v| v.is_finite()).collect();
    if finite.is_empty() {
        return f64::NAN;
    }
    // Perf tier A Task 12: `median_in_place` directly on the owned `finite`
    // buffer instead of `median_of`, which itself clones its argument
    // before calling `median_in_place` — this function used to pay for
    // TWO copies of the finite pixels (the `filter().collect()` above, then
    // `median_of`'s own internal `.to_vec()`) for one median. Selection is
    // order-independent (the k-th order statistic of a multiset does not
    // depend on the array's arrangement), so mutating `finite`'s order in
    // place changes nothing here — nothing reads `finite` again afterward.
    median_in_place(&mut finite) as f64
}

/// One channel's `A` grid (ruling R-M4c-8): the global `scale` at every
/// node, or — when `local` carries the local scale spline
/// [`scale::fit_local_scale`] produced — that spline sampled at each
/// node's OWN pixel, `A(i, j) = k · (scale + spline(i·stride, j·stride).0)`.
/// Node `(i, j)` sits at `(i·stride, j·stride)` ([`LnGrid`]'s own mesh
/// convention), which is where the `B` term and the band loop's B-spline
/// both read it.
///
/// The trailing node on each axis overshoots the plane by design
/// (`LnGrid::node_count` makes the mesh REACH the last pixel, so its last
/// address can sit up to `stride − 1` past it) and is **clamped into the
/// plane before the spline is evaluated** — the identical rule
/// [`background::Surface::nodes`] applies to that same node. `A` and `B` are therefore measured at the same pixel at
/// every node, including the trailing one, and the spline is never asked
/// for a position its own node cloud could not have covered.
///
/// The returned flag says whether the spline was actually used. It is
/// `false` for `local: None` and ALSO when the sampled surface left the
/// safety band [`LN_LOCAL_SCALE_MAX_DEVIATION`] defines around `scale` (or
/// produced a non-finite node): such a surface is refused as a whole — a
/// partially-clamped `A` grid would be a quiet lie about what was measured
/// — and the channel keeps the constant `A = scale`, which the caller
/// logs.
///
/// With no spline the grid is `vec![scale as f32; gw·gh]`, bit-for-bit
/// what M2/M3/M4a wrote, which is what keeps every LN pin passing while
/// `localScale` is off.
#[allow(clippy::too_many_arguments)]
fn a_grid(
    local: Option<&ThinPlateSpline>,
    scale: f64,
    gw: usize,
    gh: usize,
    stride: usize,
    ref_width: usize,
    ref_height: usize,
) -> (Vec<f32>, bool) {
    let constant = || (vec![scale as f32; gw * gh], false);
    let Some(spline) = local else {
        return constant();
    };
    let band = LN_LOCAL_SCALE_MAX_DEVIATION * scale.abs();
    let mut a = Vec::with_capacity(gw * gh);
    for j in 0..gh {
        let y = (j * stride).min(ref_height.saturating_sub(1)) as f64;
        for i in 0..gw {
            let x = (i * stride).min(ref_width.saturating_sub(1)) as f64;
            let v = scale + spline.displacement(x, y).0;
            if !v.is_finite() || (v - scale).abs() > band {
                return constant();
            }
            a.push(v as f32);
        }
    }
    (a, true)
}

/// Turns `target` into `reference − A·target`, with `A` as the stack evaluates it from `grid`. A pixel either side does not
/// have (`present` is the target's own coverage; its gaps are filled by now) or has near saturation is NaN: no sky there.
fn difference_in_place(
    target: &mut [f32],
    reference: &[f32],
    present: &FiniteMask,
    grid: &LnGrid,
    pool: Option<&Arc<rayon::ThreadPool>>,
) {
    let w = grid.ref_width;
    let mut body = || {
        target.par_chunks_exact_mut(w).zip(reference.par_chunks_exact(w)).enumerate().for_each_init(
            || (LnScratch::for_grid(grid), vec![0f32; w], vec![0f32; w]),
            |(scratch, a, b), (y, (row, reference))| {
                grid.evaluate_row_into(y, a, b, scratch);
                for (x, (t, &r)) in row.iter_mut().zip(reference).enumerate() {
                    let sky = present.get(x as isize, y as isize) && *t <= HIGH_CLIP && r <= HIGH_CLIP;
                    *t = if sky { r - a[x] * *t } else { f32::NAN };
                }
            },
        )
    };
    match pool {
        Some(pl) => pl.install(body),
        None => body(),
    }
}

/// The reference-side inputs [`normalize_frame`] needs for star detection, computed ONCE PER GROUP — not once per
/// frame, as the very first version of this module did (`sanitized_for_detection` rebuilt the reference's own
/// sanitized copy on every one of a group's `normalize_frame` calls, for no reason: the reference itself never
/// changes across a group's frames). `stacking::run::run_group_normalization` builds one of these right after
/// resolving the group's [`LnReference`], via [`Self::build`], and passes the SAME instance into every
/// `normalize_frame` call the group's fan-out makes.
///
/// `sanitized_planes[p]` is channel `p`'s reference plane with any non-finite pixel replaced by `locations[p]` (the
/// plane's own finite MEDIAN, not a flat `0.0` — a zero floor would drag the detector's global background/σ estimate
/// once the non-finite region is more than a few percent of the plane; a target frame's own off-canvas strip gets the
/// identical treatment, per-frame, for the same reason). `locations[p]` is that channel's median over finite pixels
/// only (see `median_of_finite`) — reused directly as [`LnGrid::location_ref`] so it, too, is computed once, not once
/// per frame.
///
/// `prepared[p]` (final fix wave, I2) is channel `p`'s
/// [`scale::PreparedReferenceChannel`] — the reference side's measured stars,
/// their one fit and the match tree `scale::relative_scale` used to redo on EVERY
/// `normalize_frame` call, hoisted here for the same reason
/// `sanitized_planes`/`locations` already are: the reference is immutable
/// for the whole group, so this is built once and read by every frame's
/// [`scale::relative_scale_from_seeds`] call instead.
///
/// The median sanitizing described here applies to [`LnOverlap::Legacy`]
/// only; [`Self::build_masked`] fills non-finite pixels with 0.0.
///
/// `sanitized_planes[p]` borrows `reference`'s own plane (`Cow::Borrowed`) instead of unconditionally cloning it —
/// the common case, since an all-finite reference plane (the overwhelming majority) needs no sanitizing at all. Only
/// a plane that actually carries a non-finite pixel pays for an owned copy (`Cow::Owned`), exactly as before. This is
/// why the struct now carries a lifetime tied to the `&'a LnReference` [`Self::build`] borrows from.
pub struct LnReferenceForDetection<'a> {
    /// Per channel, the reference plane with non-finite pixels replaced by that channel's median (borrowed
    /// when the plane is all finite).
    pub sanitized_planes: Vec<Cow<'a, [f32]>>,
    /// Per channel, the median over finite reference pixels, in normalized units.
    pub locations: Vec<f64>,
    /// Per channel, the reference's detected stars, fits and match tree, built once for the group.
    pub prepared: Vec<scale::PreparedReferenceChannel>,
    /// Per channel, the reference's local noise, which the star selection reads.
    pub noise: Vec<TileNoise>,
    /// Whether members are fitted over the whole frame or on their overlap with the reference.
    pub overlap: LnOverlap,
    /// Per plane, the RAW reference plane's finite pixels (before any
    /// sanitizing) for the common aperture's presence test (P-8). Legacy
    /// only: `build_masked` leaves it empty because the member's overlap is
    /// the reference side's presence there.
    pub present: Vec<FiniteMask>,
}

impl<'a> LnReferenceForDetection<'a> {
    /// `measure` is the stack's own Measure options — the SAME ones [`normalize_frame`] is given and the frames'
    /// lists were read with: the reference's seeds come from the one measure path on each integrated plane. `pool` is
    /// threaded straight to [`scale::PreparedReferenceChannel::build_on_canvas`] — this runs once per group, not once
    /// per frame.
    ///
    /// `clipped` are the stars the sensor clipped in the frames `reference` is integrated from, in reference pixels
    /// ([`clipped_stars`] of every one of them, one after another): they give no pair on any plane. Empty where no list
    /// is at hand (a test, a probe).
    pub fn build(
        reference: &'a LnReference,
        measure: &MeasureOptions,
        pool: Option<&Arc<rayon::ThreadPool>>,
        clipped: &[(f64, f64)],
    ) -> LnReferenceForDetection<'a> {
        let mut sanitized_planes = Vec::with_capacity(reference.planes.len());
        let mut locations = Vec::with_capacity(reference.planes.len());
        let mut present = Vec::with_capacity(reference.planes.len());
        for plane in &reference.planes {
            // The raw plane, before the sanitizing copy below (P-8).
            present.push(FiniteMask::from_plane(
                plane,
                reference.width,
                reference.height,
            ));
            let location = median_of_finite(plane);
            let sanitized: Cow<'a, [f32]> = if plane.iter().all(|v| v.is_finite()) {
                Cow::Borrowed(plane.as_slice())
            } else {
                Cow::Owned(
                    plane
                        .iter()
                        .map(|&v| if v.is_finite() { v } else { location as f32 })
                        .collect(),
                )
            };
            sanitized_planes.push(sanitized);
            locations.push(location);
        }
        let prepared = sanitized_planes
            .iter()
            .enumerate()
            .map(|(p, plane)| {
                let _plane_span = tracing::debug_span!("ln_reference_plane", plane = p).entered();
                // the median standing in for an uncovered pixel is no data
                let mut channel = scale::PreparedReferenceChannel::build_on_canvas(
                    plane,
                    reference.width,
                    reference.height,
                    measure,
                    pool,
                    present[p].as_bools().as_deref(),
                    None,
                );
                channel.mark_clipped(clipped, LN_MATCH_RADIUS_PX);
                channel
            })
            .collect();
        LnReferenceForDetection {
            sanitized_planes,
            locations,
            prepared,
            noise: tile_noise(reference, pool),
            overlap: LnOverlap::Legacy,
            present,
        }
    }

    /// The `Masked` preparation: non-finite reference pixels — the grid no member covers — become 0.0 for detection,
    /// never the median (the measurement and the fits read the covered pixels only), and the reference's own stars
    /// within [`LN_MASK_MARGIN_PX`] of its coverage edge are dropped before they are fitted. `clipped` is
    /// [`Self::build`]'s.
    ///
    /// Runs on `pool` when given one, otherwise on the caller's current rayon pool.
    pub fn build_masked(
        reference: &'a LnReference,
        measure: &MeasureOptions,
        pool: Option<&Arc<rayon::ThreadPool>>,
        clipped: &[(f64, f64)],
    ) -> LnReferenceForDetection<'a> {
        let mut sanitized_planes = Vec::with_capacity(reference.planes.len());
        let mut locations = Vec::with_capacity(reference.planes.len());
        let mut prepared = Vec::with_capacity(reference.planes.len());
        for (p, plane) in reference.planes.iter().enumerate() {
            let _plane_span = tracing::debug_span!("ln_reference_plane", plane = p).entered();
            let finite: Vec<bool> = plane.iter().map(|v| v.is_finite()).collect();
            let whole = finite.iter().all(|&f| f);
            let sanitized: Cow<'a, [f32]> = if whole {
                Cow::Borrowed(plane.as_slice())
            } else {
                Cow::Owned(
                    plane
                        .iter()
                        .map(|&v| if v.is_finite() { v } else { 0.0 })
                        .collect(),
                )
            };
            let allowed = eroded_mask(
                &finite,
                reference.width,
                reference.height,
                LN_MASK_MARGIN_PX,
            );
            let mut channel = scale::PreparedReferenceChannel::build_on_canvas(
                &sanitized,
                reference.width,
                reference.height,
                measure,
                pool,
                (!whole).then_some(finite.as_slice()),
                Some(&allowed),
            );
            channel.mark_clipped(clipped, LN_MATCH_RADIUS_PX);
            prepared.push(channel);
            locations.push(median_of_finite(plane));
            sanitized_planes.push(sanitized);
        }
        LnReferenceForDetection {
            sanitized_planes,
            locations,
            prepared,
            noise: tile_noise(reference, pool),
            overlap: LnOverlap::Masked,
            present: Vec::new(),
        }
    }

    /// The first channel of the reference that has no tile of sky at all: no member can be normalized to it.
    pub fn channel_without_sky(&self) -> Option<usize> {
        self.noise.iter().position(|n| !n.is_known())
    }
}

/// The local noise of every reference plane.
fn tile_noise(reference: &LnReference, pool: Option<&Arc<rayon::ThreadPool>>) -> Vec<TileNoise> {
    reference
        .planes
        .iter()
        .map(|p| TileNoise::from_table(&TileTable::measure(p, reference.width, reference.height, pool)))
        .collect()
}

/// Warps `frame` into the reference geometry (one-frame [`RegisteredSource`], whole plane per channel — a single band
/// the height of the reference, read once through the [`FrameSource`] trait exactly like every other registered-frame
/// consumer), takes the PSF scale against the SAME channel of `reference`, builds `A = s` and `B`, the surface of
/// `reference − A·frame`, on the stride grid and writes `<stem>.athln` at `sidecar` ([`LnFrameGrids::write`] — tmp
/// file + atomic rename, so a reader never observes a half-written sidecar).
///
/// With `cfg.local_scale` on, `A` is no longer that one number: [`scale::relative_scale_from_seeds`] also fits a
/// thin-plate spline through the matched stars' scale residuals and `a_grid` samples it at every node, so `A` varies
/// smoothly over the frame. Nothing else about the sidecar changes — the format has always carried a full `A` grid —
/// and with the flag off `A` is that one number at every node.
///
/// `interpolation`/`clamping` are the SAME choices the group's own
/// registration uses (`GroupInput::interpolation`/`::clamping`, threaded in
/// by the caller) — not a field of `cfg`, since warping the target with a
/// DIFFERENT kernel than the one that built `reference` (`build_reference`
/// reads them from its own `GroupInput`) would bias the PSF-flux ratio by
/// however the two kernels' effective resolution differs, on top of the real
/// seeing difference the ratio is supposed to measure.
///
/// Fails fast with [`LnError::TooFewMatches`] the moment ANY channel's
/// [`scale::relative_scale`] call comes back short — the caller decides
/// whether that excludes the frame (LN drives OUTPUT normalization) or is
/// merely a warning (LN drives rejection only); a partially-written sidecar
/// (fewer channels than `reference` has planes) would leave stage 7 unable
/// to evaluate every plane's grid, so nothing is written on this path at
/// all. `cancel` is checked once per channel — the per-channel work
/// (star detection + PSF fitting on two planes) is the only part worth
/// interrupting early; a cancel noticed here surfaces as [`LnError::Other`],
/// which the caller (already checking its own cancel flag right after the
/// fan-out that calls this) does not need to interpret specially.
///
/// `seeds` is the frame's ONE star list ([`LnScaleSeeds::Measured`], every kept fit sorted by flux, the list Measure
/// stored), read by every plane: the fits are used as SEED POSITIONS ONLY — mapped through `frame.map`, pre-selected
/// against the reference's own match tree, and refitted on the warped `target` plane with the one fit
/// ([`scale::relative_scale_from_seeds`]). A Moffat fit's own `signal` is not warp-invariant, so the list's fitted
/// values never reach the result. A list under [`scale::MIN_MATCHES`] stars, or a call that comes back with too few
/// pairs, is [`LnError::TooFewMatches`], the frame's existing too-few outcome; there is no detection on the warped
/// frame and no per-group calibration factor (a synthetic-truth test holds the path:
/// `ln_scale_recovers_a_known_scale_within_a_tenth_of_a_percent`). No frame β is read anywhere: the reference's seeds
/// and fits are the one path's too, built by the caller (`stacking::run`'s `LnReferenceForDetection::build` call).
///
/// `scale_px` is the RESOLVED LN scale (`resolve_scale`); `cfg.scale` and `cfg.scale_mode` are not read here.
///
/// Runs on `pool` when given one, otherwise on the caller's current rayon pool.
#[allow(clippy::too_many_arguments)]
pub fn normalize_frame(
    reference: &LnReference,
    reference_for_detection: &LnReferenceForDetection<'_>,
    frame: &StackFrame,
    seeds: LnScaleSeeds<'_>,
    cfg: &LocalNormalizationConfig,
    scale_px: u32,
    measure: &MeasureOptions,
    interpolation: Interpolation,
    clamping: f32,
    sidecar: &Path,
    pool: Option<&Arc<rayon::ThreadPool>>,
    cancel: &AtomicBool,
) -> Result<LnFrameOutcome, LnError> {
    let channels = reference.planes.len();
    if frame.measurement.channels.len() != channels {
        return Err(LnError::Other(format!(
            "frame has {} measured channels, the LN reference has {channels}",
            frame.measurement.channels.len()
        )));
    }
    // `present` is filled for Legacy only (P-8); Masked leaves it empty.
    let present_ok = reference_for_detection.overlap == LnOverlap::Masked
        || reference_for_detection.present.len() == channels;
    if reference_for_detection.sanitized_planes.len() != channels
        || reference_for_detection.locations.len() != channels
        || reference_for_detection.prepared.len() != channels
        || reference_for_detection.noise.len() != channels
        || !present_ok
    {
        return Err(LnError::Other(format!(
            "reference-for-detection has {}/{}/{}/{}/{} channels, the LN reference has {channels}",
            reference_for_detection.sanitized_planes.len(),
            reference_for_detection.locations.len(),
            reference_for_detection.prepared.len(),
            reference_for_detection.noise.len(),
            reference_for_detection.present.len()
        )));
    }
    let stride = (scale_px / 8).max(2) as usize;

    let mut grids = Vec::with_capacity(channels);
    let mut scales = Vec::with_capacity(channels);
    let mut matches_total = 0usize;
    // Plan B B0 (PB-2): F1's growth factor and pairs and the target side's `c`, per channel; folded into the outcome by
    // `fold_plane_readings` once every channel is done.
    let mut plane_readings: Vec<PlaneReadings> = Vec::with_capacity(channels);
    let (mut samples_total, mut samples_rejected_total) = (0usize, 0usize);
    let mut cells_unsupported_total = 0usize;
    // Per-phase wall time, accumulated ACROSS channels — one number per
    // phase for the whole frame (perf tier 1 Task 0).
    let mut warp_ms = 0u64;
    let mut background_ms = 0u64;
    let mut scale_ms = 0u64;
    // Perf tier A Task 0: `scale_ms`'s own sub-phase split, same
    // accumulate-across-channels contract.
    let mut detect_ms = 0u64;
    let mut refine_ms = 0u64;
    let mut fit_ms = 0u64;
    let mut match_ms = 0u64;
    // Every channel reads the frame's stored list as its seed positions; there is no other source.
    let frame_scale_source: &'static str = "seeds";

    // Perf tier 1 Task 8: one `RegisteredSource` per FRAME, re-pointed at
    // each channel with `set_plane` (ruling R-T4-7's own reasoning, applied
    // here) instead of a fresh `RegisteredSource::open` — one
    // `PlaneReader::open` and, under a TPS map, one displacement-grid build
    // per frame rather than one per channel (3x on an OSC frame). `band`
    // and `target` are likewise allocated once and reused across channels:
    // `target` is fully overwritten by `decode_frame_into` on every
    // iteration, so the in-place NaN sanitizing below (which mutates
    // `target` for detection, after the tile table/`median_of_finite`
    // have already read the NaN-preserving version) never leaks into the
    // next channel's warp.
    let t = Instant::now();
    // Perf tier A Task 6a: reads the frame's materialized registered
    // artifact (`frame.registered_path`, resolved once by `stacking::run`)
    // verbatim when it is fresh and usable, falling back to the on-the-fly
    // warp otherwise — see `RegisteredSource::open_materialized`'s own doc.
    let registered = MaterializedFrame {
        registered_path: frame.registered_path.clone(),
        frame_id: Some(frame.frame_id),
        fallback: RegisteredFrame {
            path: frame.path.clone(),
            map: frame.map.clone(),
        },
    };
    let mut src = RegisteredSource::open_materialized(
        &[registered],
        reference.width,
        reference.height,
        0,
        interpolation,
        clamping,
    )
    .map_err(|e| LnError::Other(format!("warping into the reference geometry: {e}")))?;
    if let Some(pl) = pool {
        src = src.with_pool(Arc::clone(pl));
    }
    let mut band = BandPlanes::new(&src);
    let mut target = vec![0f32; reference.width * reference.height];
    warp_ms += t.elapsed().as_millis() as u64;

    for p in 0..channels {
        // The span names the frame and plane for every event of this
        // iteration: scale.rs's "ln relative scale" debug event carries no
        // identity of its own (`frame_id` is the catalog id of a frame-set
        // frame, the `stack_project_frames` handle of a project frame).
        let _ln_span =
            tracing::debug_span!("ln_plane", frame_id = frame.frame_id, plane = p).entered();
        if cancel.load(Ordering::Relaxed) {
            return Err(LnError::Other("cancelled".to_string()));
        }

        let t = Instant::now();
        src.set_plane(p)
            .map_err(|e| LnError::Other(e.to_string()))?;
        let no_progress = |_: u64| {};
        src.read_band_with_progress(0, reference.height, &mut band, 1, &no_progress, cancel)
            .map_err(|e| match e {
                IntegrationError::Cancelled => LnError::Other("cancelled".to_string()),
                other => LnError::Other(format!("warping into the reference geometry: {other}")),
            })?;
        band.decode_frame_into(0, &mut target);
        warp_ms += t.elapsed().as_millis() as u64;

        // Plan 6b-3 D6 (spec §5.6 seam 2): on a grid, a member is fitted on its overlap with the LN reference, never on
        // sanitized NaN.
        let masked = reference_for_detection.overlap == LnOverlap::Masked;
        let mut allowed: Option<Vec<bool>> = None;
        if masked {
            let ref_plane = &reference.planes[p];
            let mut overlap = vec![false; target.len()];
            let (mut covered, mut both) = (0usize, 0usize);
            for (k, o) in overlap.iter_mut().enumerate() {
                let in_target = target[k].is_finite();
                covered += in_target as usize;
                *o = in_target && ref_plane[k].is_finite();
                both += *o as usize;
            }
            if p == 0 {
                let fraction = if covered == 0 {
                    0.0
                } else {
                    both as f64 / covered as f64
                };
                if fraction < LN_MIN_OVERLAP {
                    return Err(LnError::LowOverlap { fraction });
                }
            }
            for (v, &o) in target.iter_mut().zip(&overlap) {
                if !o {
                    *v = f32::NAN;
                }
            }
            allowed = Some(eroded_mask(
                &overlap,
                reference.width,
                reference.height,
                LN_MASK_MARGIN_PX,
            ));
        }

        let t = Instant::now();
        let tgt_noise = TileNoise::from_table(&TileTable::measure(&target, reference.width, reference.height, pool));
        // Fix round 1, item 7: the median over FINITE pixels only — see
        // `median_of_finite`'s own doc for why a NaN-laden plane still needs
        // this even though `total_cmp`-based sorting never panics on NaN.
        let location_tgt = median_of_finite(&target);
        background_ms += t.elapsed().as_millis() as u64;

        // P-8: the target's presence is its finite pixels as they stand NOW
        // - after the masked block NaN'd everything outside the overlap, and
        // before the in-place sanitizing below overwrites every NaN with the
        // fill value (after that the mask could not tell data from fill).
        let tgt_present = FiniteMask::from_plane(&target, reference.width, reference.height);

        // Fix round 1, item 6: sanitize `target` IN PLACE for detection —
        // everything that needed the NaN-preserving version
        // (the tile table, `location_tgt`) has already read it, so
        // there is no separate copy to allocate. A frame's own footprint
        // rarely covers the WHOLE reference canvas once warped (a non-zero
        // registration shift leaves a strip outside the source frame's own
        // extent) — `RegisteredSource::fill_frame` fills exactly that strip
        // with NaN (see its own doc: "band maps outside the source"). The
        // scale call's readers are not NaN-safe (a NaN reaching a median
        // violates the total order Rust's sort requires), so the plane
        // needs a place-holder value in that strip regardless; the plane's
        // own finite median (not a flat `0.0`) keeps a large strip from
        // dragging the global background/σ estimate.
        // `fill`: see [`LnOverlap`] for why Masked uses 0.0 and Legacy the median.
        let fill = if masked { 0.0f32 } else { location_tgt as f32 };
        if !target.iter().all(|v| v.is_finite()) {
            for v in target.iter_mut() {
                if !v.is_finite() {
                    *v = fill;
                }
            }
        }

        // I2 (final fix wave): the reference side (its measured stars, the one fit and the match tree) was
        // already prepared ONCE for the whole group by `LnReferenceForDetection::build`; the scale call below only
        // fits the TARGET, on every call.
        //
        // Task 14 (the one yardstick): the target's seeds are the frame's one stored list (every kept fit, the same
        // for every plane), mapped through `frame.map` and used as SEED POSITIONS ONLY; the one fit reads the flux
        // afresh on the warped plane (`scale::relative_scale_from_seeds`). There is no detection on the warped frame
        // and no fallback to one: a list or a pairing under `MIN_MATCHES` is the frame's too-few outcome.
        // P-8: masked mode - the target is NaN outside the overlap, so its
        // presence IS the overlap, the reference side's too.
        let ref_present = if masked {
            &tgt_present
        } else {
            &reference_for_detection.present[p]
        };
        let inputs = scale::ScaleInputs {
            selection: cfg.star_selection,
            estimator: cfg.flux_estimator,
            aperture: cfg.aperture,
            reference_present: ref_present,
            target_present: &tgt_present,
            reference: SelectionSide::from_the_one_fit(
                &reference_for_detection.sanitized_planes[p],
                reference.width,
                reference.height,
                &reference_for_detection.noise[p],
                Some(reference_for_detection.prepared[p].clipped()),
            ),
            target: SelectionSide::from_the_one_fit(&target, reference.width, reference.height, &tgt_noise, None),
        };
        let t = Instant::now();
        // The frame's one list, mapped, refitted on the warped plane with the one fit; too few stars or pairs is the
        // frame's too-few outcome, never a detection on the warped frame.
        let plane_fits = seeds.plane_fits(p);
        if plane_fits.len() < scale::MIN_MATCHES {
            return Err(LnError::TooFewMatches {
                matches: plane_fits.len(),
            });
        }
        let scale_result = match allowed.as_deref() {
            Some(a) => scale::relative_scale_from_seeds_masked(
                &reference_for_detection.prepared[p],
                plane_fits,
                &frame.map,
                &target,
                reference.width,
                reference.height,
                measure.max_stars,
                LN_MATCH_RADIUS_PX,
                scale::LN_RCR_LIMIT,
                cfg.local_scale,
                pool,
                a,
                &inputs,
            ),
            None => scale::relative_scale_from_seeds(
                &reference_for_detection.prepared[p],
                plane_fits,
                &frame.map,
                &target,
                reference.width,
                reference.height,
                measure.max_stars,
                LN_MATCH_RADIUS_PX,
                scale::LN_RCR_LIMIT,
                cfg.local_scale,
                pool,
                &inputs,
            ),
        }?;
        let channel_scale = scale_result.scale;
        scale_ms += t.elapsed().as_millis() as u64;
        detect_ms += scale_result.timings.detect_ms;
        refine_ms += scale_result.timings.refine_ms;
        fit_ms += scale_result.timings.fit_ms;
        match_ms += scale_result.timings.match_ms;
        matches_total += scale_result.matches;
        plane_readings.push(PlaneReadings {
            growth_factor: scale_result.growth_factor,
            growth_pairs: scale_result.growth_pairs,
            target_aperture_correction: scale_result.target_aperture_correction,
        });
        scales.push(channel_scale);

        // M4c ruling R-M4c-8: `A` is the global scale at every node unless a local scale spline was fitted for this
        // channel, in which case it is that spline sampled node by node.
        let (gw, gh) = LnGrid::grid_dims(reference.width, reference.height, stride);
        let (a, local_used) = a_grid(
            scale_result.local.as_ref(),
            scale_result.scale,
            gw,
            gh,
            stride,
            reference.width,
            reference.height,
        );
        if let Some(spline) = scale_result.local.as_ref() {
            if local_used {
                tracing::debug!(
                    ln_scale = channel_scale,
                    ln_local_nodes = spline.nodes.len(),
                    "local scale: A sampled from the spline"
                );
            } else {
                tracing::warn!(
                    ln_scale = channel_scale,
                    ln_local_nodes = spline.nodes.len(),
                    "local scale: the sampled A grid left the safety band around the global scale; A stays the global scale"
                );
            }
        }
        let mut grid = LnGrid {
            ref_width: reference.width,
            ref_height: reference.height,
            scale: scale_px,
            gw,
            gh,
            a,
            b: vec![0.0; gw * gh],
            global_scale: channel_scale,
            location_ref: reference_for_detection.locations[p],
            location_tgt,
        };

        // `B` is the surface of what is left between the two once the frame is brought to the reference's brightness, by
        // the very `A` the stack applies. The scale call was the target's last reader: the difference takes its place.
        // Nodes outside the pixels both have ARE read (by the B-spline from up to two strides inside, and for the pixels of
        // a member the reference does not cover): the surface goes on there with its own slope.
        let t = Instant::now();
        difference_in_place(&mut target, &reference.planes[p], &tgt_present, &grid, pool);
        let table = TileTable::measure(&target, reference.width, reference.height, pool);
        let model = BackgroundModel::fit(table, scale_px).map_err(|r| {
            tracing::warn!(
                frame_id = frame.frame_id,
                plane = p,
                error = %r,
                "ln: the background model of the difference is refused"
            );
            LnError::Other(format!("background model: {r}"))
        })?;
        grid.b = model.surface.nodes(stride);
        samples_total += model.samples;
        samples_rejected_total += model.samples_rejected;
        cells_unsupported_total += model.cells_unsupported;
        background_ms += t.elapsed().as_millis() as u64;

        grids.push(grid);
    }

    // The one source's warping work for this frame is done — release its
    // displacement grid now rather than letting it ride to the end of the
    // function (the sidecar write below is pure I/O and touches no grid).
    drop(src);

    let t = Instant::now();
    LnFrameGrids { channels: grids }
        .write(sidecar)
        .map_err(|e| LnError::Other(format!("writing .athln sidecar: {e:#}")))?;
    let write_ms = t.elapsed().as_millis() as u64;

    let scale = scales.iter().sum::<f64>() / scales.len().max(1) as f64;
    let folded = fold_plane_readings(&plane_readings);

    Ok(LnFrameOutcome {
        sidecar: sidecar.to_path_buf(),
        scale,
        matches: matches_total,
        samples: samples_total,
        samples_rejected: samples_rejected_total,
        cells_unsupported: cells_unsupported_total,
        warp_ms,
        background_ms,
        scale_ms,
        write_ms,
        detect_ms,
        refine_ms,
        fit_ms,
        match_ms,
        ln_scale_source: frame_scale_source,
        channel_scales: scales,
        growth_factor: folded.growth_factor,
        growth_pairs: folded.growth_pairs,
        target_aperture_correction: folded.target_aperture_correction,
    })
}

#[cfg(test)]
mod tests {
    /// The fixtures' star field: Moffat beta 4 stars (the profile the one fit models), `(x, y, peak)` per star, sky
    /// 0.08, `noise` sigma. Task 14: the Gaussian `synthetic_star_field` of the earlier fixtures became this.
    fn moffat_star_field(
        w: usize,
        h: usize,
        stars: &[(f64, f64, f64)],
        fwhm: f64,
        noise: f32,
        seed: u64,
    ) -> Vec<f32> {
        use crate::test_support::{add_noise, moffat_field, MoffatStar};
        let alpha = fwhm / (2.0 * (2f64.powf(1.0 / 4.0) - 1.0).sqrt());
        let moffat: Vec<MoffatStar> = stars
            .iter()
            .map(|&(x, y, amp)| MoffatStar { x, y, amp, alpha_x: alpha, alpha_y: alpha, theta: 0.0 })
            .collect();
        let mut data = moffat_field(w, h, &moffat, 4.0, 0.08);
        if noise > 0.0 {
            add_noise(&mut data, noise, seed);
        }
        data
    }

    use super::*;

    /// Plan B B0 review fold (R-PB0-6): the pairs reading is the MINIMUM over the planes, so a plane at floor (ii)
    /// (`Some(0)`) shows on the frame; a mean (7) or a first-plane read (12) would fail.
    #[test]
    fn the_frame_pairs_are_the_minimum_over_the_planes() {
        let plane = |pairs| PlaneReadings {
            growth_factor: Some(1.0),
            growth_pairs: pairs,
            target_aperture_correction: Some(1.1),
        };
        let folded = fold_plane_readings(&[plane(Some(12)), plane(Some(0)), plane(Some(9))]);
        assert_eq!(folded.growth_pairs, Some(0));
        // A plane that reports no pair count does not mask the others.
        let folded = fold_plane_readings(&[plane(None), plane(Some(9)), plane(Some(4))]);
        assert_eq!(folded.growth_pairs, Some(4));
        let folded = fold_plane_readings(&[plane(None), plane(None)]);
        assert_eq!(folded.growth_pairs, None);
    }

    /// R-PB0-6: the growth factor is the MEAN over the planes that report one (answer (a): the factor stays a mean,
    /// beside `scale`, itself a mean).
    #[test]
    fn the_frame_growth_factor_is_the_mean_over_the_reporting_planes() {
        let plane = |f| PlaneReadings {
            growth_factor: f,
            growth_pairs: Some(10),
            target_aperture_correction: Some(1.1),
        };
        let folded = fold_plane_readings(&[plane(Some(1.0)), plane(Some(1.5)), plane(Some(2.5))]);
        assert_eq!(folded.growth_factor, Some(5.0 / 3.0));
        let folded = fold_plane_readings(&[plane(Some(1.0)), plane(None), plane(Some(2.0))]);
        assert_eq!(folded.growth_factor, Some(1.5));
        let folded = fold_plane_readings(&[plane(None), plane(None)]);
        assert_eq!(folded.growth_factor, None);
    }

    /// R-PB0-5 (M1): the frame's target `c` is the mean only when EVERY channel carries one; a channel at floor (i)
    /// makes it `None`, so an OSC frame whose B target is at floor never reads as mean(R, G).
    #[test]
    fn the_frame_target_c_is_the_mean_only_when_every_channel_carries_one() {
        let plane = |c| PlaneReadings {
            growth_factor: Some(1.0),
            growth_pairs: Some(10),
            target_aperture_correction: c,
        };
        let with_floor = fold_plane_readings(&[plane(Some(1.1)), plane(Some(1.3)), plane(None)]);
        assert_eq!(with_floor.target_aperture_correction, None);
        let all = fold_plane_readings(&[plane(Some(1.1)), plane(Some(1.3)), plane(Some(1.2))]);
        let mean = (1.1 + 1.3 + 1.2) / 3.0;
        assert_eq!(all.target_aperture_correction, Some(mean));
        let mono = fold_plane_readings(&[plane(Some(1.17))]);
        assert_eq!(mono.target_aperture_correction, Some(1.17));
        let mono_floor = fold_plane_readings(&[plane(None)]);
        assert_eq!(mono_floor.target_aperture_correction, None);
        // The growth readings are untouched by a floor target `c`.
        assert_eq!(with_floor.growth_factor, Some(1.0));
        assert_eq!(with_floor.growth_pairs, Some(10));
        assert_eq!(fold_plane_readings(&[]), PlaneReadings::default());
    }

    /// Small enough that `register::detect::detect_stars` short-circuits
    /// (`w < 8 || h < 8`) to an empty result deterministically, so
    /// `LnReferenceForDetection::build`'s detect+fit path never has to find
    /// a real star for these tests — they check the `Cow` sanitizing
    /// behaviour only.
    fn reference_with_planes(planes: Vec<Vec<f32>>) -> LnReference {
        LnReference {
            width: 4,
            height: 3,
            planes,
            frames_used: Vec::new(),
        }
    }

    #[test]
    fn an_all_finite_reference_borrows_every_plane() {
        let planes = vec![
            vec![
                1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0,
            ],
            vec![0.5f32; 12],
        ];
        let reference = reference_with_planes(planes);
        let for_detection =
            LnReferenceForDetection::build(&reference, &MeasureOptions::for_test(50), None, &[]);
        assert_eq!(for_detection.sanitized_planes.len(), 2);
        for (p, plane) in for_detection.sanitized_planes.iter().enumerate() {
            assert!(
                matches!(plane, Cow::Borrowed(_)),
                "channel {p}: expected a borrowed plane, got an owned copy"
            );
        }
    }

    #[test]
    fn a_plane_with_a_nan_is_sanitized_into_an_owned_copy() {
        let mut plane = vec![
            1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0,
        ];
        plane[5] = f32::NAN;
        let reference = reference_with_planes(vec![plane.clone()]);
        let location = median_of_finite(&plane);

        let for_detection =
            LnReferenceForDetection::build(&reference, &MeasureOptions::for_test(50), None, &[]);
        assert_eq!(for_detection.sanitized_planes.len(), 1);
        match &for_detection.sanitized_planes[0] {
            Cow::Owned(v) => {
                assert!(
                    v.iter().all(|x| x.is_finite()),
                    "sanitized plane must be all-finite"
                );
                assert!(
                    (v[5] as f64 - location).abs() < 1e-9,
                    "the NaN must be replaced by the plane's own finite median: {} vs {location}",
                    v[5]
                );
            }
            Cow::Borrowed(_) => panic!("a plane with a NaN must not be borrowed as-is"),
        }
    }

    /// Perf tier A Task 12 pin: `median_of_finite` (now `median_in_place`
    /// on the owned `finite` buffer, no second copy) must still return
    /// exactly what a from-scratch sort-based median does, on a plane
    /// carrying NaNs, `±Inf`, and ties — the finite-filtering and the
    /// even/odd averaging are the parts a refactor could get wrong, not
    /// the allocation count. The naive reference is written in `f32`
    /// arithmetic for the even-count average (`0.5f32 * (lo + hi)`, cast
    /// to `f64` only at the end) to match `median_in_place`'s own
    /// arithmetic bit for bit — comparing against an `f64`-arithmetic
    /// average would fail on rounding alone, which is not what this pin is
    /// checking.
    #[test]
    fn median_of_finite_matches_a_naive_sort_based_median() {
        fn naive_median_of_finite(plane: &[f32]) -> f64 {
            let mut finite: Vec<f32> = plane.iter().copied().filter(|v| v.is_finite()).collect();
            if finite.is_empty() {
                return f64::NAN;
            }
            finite.sort_by(|a, b| a.total_cmp(b));
            let n = finite.len();
            let mid = n / 2;
            let result: f32 = if n % 2 == 1 {
                finite[mid]
            } else {
                0.5f32 * (finite[mid - 1] + finite[mid])
            };
            result as f64
        }

        let cases: Vec<Vec<f32>> = vec![
            vec![3.0, 1.0, 2.0],                       // odd count
            vec![1.0, 2.0, 2.0, 2.0, 3.0, 4.0],         // even count, ties at the median
            vec![
                1.0,
                f32::NAN,
                2.0,
                f32::INFINITY,
                3.0,
                f32::NEG_INFINITY,
                4.0,
            ], // NaN/+-Inf mixed in among finite values
            vec![5.0, 5.0, 5.0, 5.0],                   // all ties
            vec![f32::NAN, f32::INFINITY, f32::NEG_INFINITY], // nothing finite
            vec![],                                     // empty plane
        ];

        for plane in cases {
            let got = median_of_finite(&plane);
            let want = naive_median_of_finite(&plane);
            if want.is_nan() {
                assert!(got.is_nan(), "plane {plane:?}: expected NaN, got {got}");
            } else {
                assert_eq!(
                    got.to_bits(),
                    want.to_bits(),
                    "plane {plane:?}: {got} vs {want}"
                );
            }
        }
    }

    // ---- M4c ruling R-M4c-8: the `A` grid from the local scale spline --

    const GRID_W: usize = 1024;
    const GRID_H: usize = 768;
    const GRID_STRIDE: usize = 128;
    /// The global scale the tests below build their surface around — a
    /// realistic relative scale, not 1.0, so a bug that returns the
    /// residual instead of `scale + residual` cannot pass.
    const TEST_SCALE: f64 = 0.835;

    /// A linear scale residual across the frame, the shape a flat-field
    /// residual has: `±0.0175` at the two edges, so `A` runs from
    /// `0.8175` to `0.8525` — a 4 % swing, well inside the safety band.
    fn linear_residual(x: f64) -> f64 {
        0.035 * (x / GRID_W as f64 - 0.5)
    }

    /// A thin-plate spline fitted (interpolating, λ = 0) on a 5×4 node
    /// grid carrying [`linear_residual`] as its x channel and zeros as its
    /// y channel — exactly the shape `scale::fit_local_scale` produces.
    fn linear_residual_spline(amplify: f64) -> ThinPlateSpline {
        let mut nodes = Vec::new();
        let mut dx = Vec::new();
        for j in 0..4 {
            for i in 0..5 {
                let x = 60.0 + i as f64 * 220.0;
                let y = 50.0 + j as f64 * 220.0;
                nodes.push((x, y));
                dx.push(amplify * linear_residual(x));
            }
        }
        let dy = vec![0.0f64; nodes.len()];
        ThinPlateSpline::fit(&nodes, &dx, &dy, 0.0)
            .expect("a 5x4 node grid with a linear x channel must be fittable")
    }

    #[test]
    fn a_grid_without_a_spline_is_the_constant_global_scale() {
        let (gw, gh) = LnGrid::grid_dims(GRID_W, GRID_H, GRID_STRIDE);
        let (a, used) = a_grid(None, TEST_SCALE, gw, gh, GRID_STRIDE, GRID_W, GRID_H);
        assert!(!used, "no spline means no local scale");
        assert_eq!(a.len(), gw * gh);
        assert!(
            a.iter().all(|&v| v == TEST_SCALE as f32),
            "every node must be the constant RCR location"
        );
    }

    /// The brief's own acceptance for the local scale: the sampled `A`
    /// grid follows the gradient at the grid's left, centre and right
    /// columns, within 0.01.
    #[test]
    fn a_grid_follows_the_spline_at_the_left_centre_and_right_columns() {
        let (gw, gh) = LnGrid::grid_dims(GRID_W, GRID_H, GRID_STRIDE);
        let spline = linear_residual_spline(1.0);
        let (a, used) = a_grid(
            Some(&spline),
            TEST_SCALE,
            gw,
            gh,
            GRID_STRIDE,
            GRID_W,
            GRID_H,
        );
        assert!(used, "the sampled surface is well inside the safety band");

        let row = gh / 2;
        for i in [0usize, gw / 2, gw - 1] {
            let x = (i * GRID_STRIDE) as f64;
            let got = a[row * gw + i] as f64;
            let want = TEST_SCALE + linear_residual(x);
            assert!(
                (got - want).abs() < 0.01,
                "node column {i} (x = {x}): A = {got}, expected {want} within 0.01"
            );
        }
        // And it is genuinely a GRADIENT, not a constant that happens to
        // sit near the middle of it.
        let left = a[row * gw] as f64;
        let right = a[row * gw + gw - 1] as f64;
        assert!(
            right - left > 0.02,
            "left {left} to right {right} — the grid did not follow the gradient"
        );
    }

    /// Athenaeum issue #58: every node of the `A` grid is the global scale plus the spline read at the node's own pixel, exactly;
    /// the last node of an axis, which lies past the plane, is read at the last pixel. The surface slopes in x and in y, so a
    /// node read anywhere else reads another value.
    #[test]
    fn a_grid_samples_the_spline_at_every_nodes_own_pixel() {
        let (gw, gh) = LnGrid::grid_dims(GRID_W, GRID_H, GRID_STRIDE);
        let nodes: Vec<(f64, f64)> =
            (0..20).map(|k| (60.0 + (k % 5) as f64 * 220.0, 50.0 + (k / 5) as f64 * 220.0)).collect();
        let dx: Vec<f64> = nodes.iter().map(|&(x, y)| linear_residual(x) + 0.02 * (y / GRID_H as f64 - 0.5)).collect();
        let spline = ThinPlateSpline::fit(&nodes, &dx, &vec![0.0; nodes.len()], 0.0).expect("a 5x4 node grid must be fittable");
        let (a, used) = a_grid(Some(&spline), TEST_SCALE, gw, gh, GRID_STRIDE, GRID_W, GRID_H);
        assert!(used, "the sampled surface is well inside the safety band");
        assert!((gw - 1) * GRID_STRIDE > GRID_W - 1 && (gh - 1) * GRID_STRIDE > GRID_H - 1, "the last nodes lie past the plane");
        assert_eq!(a.len(), gw * gh);
        for j in 0..gh {
            for i in 0..gw {
                let (x, y) = ((i * GRID_STRIDE).min(GRID_W - 1) as f64, (j * GRID_STRIDE).min(GRID_H - 1) as f64);
                assert_eq!(a[j * gw + i], (TEST_SCALE + spline.displacement(x, y).0) as f32, "node ({i}, {j})");
            }
        }
    }

    /// A surface that leaves the safety band is refused AS A WHOLE: the
    /// channel keeps the constant `A`, never a partially-clamped grid.
    #[test]
    fn a_sampled_surface_outside_the_safety_band_falls_back_to_the_constant() {
        let (gw, gh) = LnGrid::grid_dims(GRID_W, GRID_H, GRID_STRIDE);
        // 30x the residual above puts the edges at ±0.525 of a 0.835
        // scale, far past `LN_LOCAL_SCALE_MAX_DEVIATION` (0.25).
        let spline = linear_residual_spline(30.0);
        let (a, used) = a_grid(
            Some(&spline),
            TEST_SCALE,
            gw,
            gh,
            GRID_STRIDE,
            GRID_W,
            GRID_H,
        );
        assert!(!used, "the surface left the band and must be refused");
        assert!(
            a.iter().all(|&v| v == TEST_SCALE as f32),
            "the fallback must be the constant global scale, not a clamp"
        );
    }

    // ---- Perf tier 1 Task 8: one `RegisteredSource` per frame ----------

    /// Guards the restructure of [`normalize_frame`]'s warp step: reading a
    /// 3-channel (OSC-shaped) frame's planes by re-pointing ONE
    /// `RegisteredSource` with `set_plane` must warp each channel
    /// bit-for-bit identically to the old per-channel shape (a fresh
    /// `RegisteredSource::open` per channel). Everything `normalize_frame`
    /// does past the warp (the background model, the scale call, the
    /// `.athln` grid it writes) is a pure function of the warped `target`
    /// buffer, so comparing `target` directly — rather than the sidecar
    /// bytes `normalize_frame` itself produces, which would need a second
    /// code path through the whole function to get an "old shape" oracle —
    /// is the whole pin. This passes unchanged before and after the
    /// restructure below: it guards the invariant the restructure relies
    /// on (that `set_plane` reads the same bytes a fresh open would), not a
    /// behaviour the restructure introduces.
    #[test]
    fn one_source_per_frame_warps_each_channel_identically() {
        use crate::fits_writer::write_fits_f32;
        use crate::geometry::{Linear, PixelMap};
        use crate::resample::Interpolation;
        use crate::test_support::gaussian_field;

        let w = 24;
        let h = 20;
        let stars = [(6.3, 5.7, 900.0), (17.0, 13.4, 600.0)];
        let mut data = vec![0f32; w * h * 3];
        for (c, plane) in data.chunks_exact_mut(w * h).enumerate() {
            plane.copy_from_slice(&gaussian_field(w, h, &stars, 1.6, 100.0 + c as f32 * 25.0));
        }
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("osc.fits");
        write_fits_f32(&path, w, h, 3, &data, &[]).unwrap();
        let map = PixelMap::linear(Linear::identity()).unwrap();
        let cancel = AtomicBool::new(false);
        let no_progress = |_: u64| {};

        // Old shape: a fresh `RegisteredSource` per channel.
        let mut old_targets = Vec::new();
        for p in 0..3 {
            let src = RegisteredSource::open(
                &[RegisteredFrame {
                    path: path.clone(),
                    map: map.clone(),
                }],
                w,
                h,
                p,
                Interpolation::BicubicBSpline,
                0.3,
            )
            .unwrap();
            let mut band = BandPlanes::new(&src);
            src.read_band_with_progress(0, h, &mut band, 1, &no_progress, &cancel)
                .unwrap();
            let mut target = vec![0f32; w * h];
            band.decode_frame_into(0, &mut target);
            old_targets.push(target);
        }

        // New shape: one source, re-pointed at each channel with `set_plane`.
        let mut new_targets = Vec::new();
        let mut src = RegisteredSource::open(
            &[RegisteredFrame {
                path: path.clone(),
                map: map.clone(),
            }],
            w,
            h,
            0,
            Interpolation::BicubicBSpline,
            0.3,
        )
        .unwrap();
        let mut band = BandPlanes::new(&src);
        for p in 0..3 {
            src.set_plane(p).unwrap();
            src.read_band_with_progress(0, h, &mut band, 1, &no_progress, &cancel)
                .unwrap();
            let mut target = vec![0f32; w * h];
            band.decode_frame_into(0, &mut target);
            new_targets.push(target);
        }

        for p in 0..3 {
            assert_eq!(
                old_targets[p], new_targets[p],
                "channel {p}: warped target differs between the per-channel-reopen shape and set_plane"
            );
        }
    }

    // ---- Perf tier C Task 2 fix round 4 (ruling C-14) -------------------

    /// The acceptance report attributes every "ln relative scale" event to a
    /// frame and plane by its span (`ln_plane{frame_id, plane}`).
    #[test]
    fn the_scale_event_carries_its_frame_and_plane() {
        use crate::fits_writer::write_fits_f32;
        use crate::geometry::{Linear, PixelMap};
        use crate::resample::Interpolation;
        use crate::stacking::measure::FrameMeasurement;
        use crate::stacking::weights::FrameWeight;

        use self::moffat_star_field as synthetic_star_field;

        const W: usize = 512;
        const H: usize = 384;
        let mut stars: Vec<(f64, f64, f64)> = Vec::new();
        for row in 0..6 {
            for col in 0..10 {
                let x = 26.0 + col as f64 * 46.0 + ((row * 7 + col) % 5) as f64;
                let y = 24.0 + row as f64 * 58.0 + ((row * 3 + col) % 4) as f64;
                stars.push((x, y, 0.10 + ((row * 10 + col) % 9) as f64 * 0.02));
            }
        }
        let reference_plane = synthetic_star_field(W, H, &stars, 4.2, 0.002, 11);
        let target_stars: Vec<(f64, f64, f64)> =
            stars.iter().map(|&(x, y, a)| (x, y, a * 0.9)).collect();
        let target_plane = synthetic_star_field(W, H, &target_stars, 4.2, 0.002, 12);
        let dir = tempfile::tempdir().unwrap();
        let target_path = dir.path().join("target.fits");
        write_fits_f32(&target_path, W, H, 1, &target_plane, &[]).unwrap();

        let reference = LnReference {
            width: W,
            height: H,
            planes: vec![reference_plane],
            frames_used: Vec::new(),
        };
        let cfg = LocalNormalizationConfig {
            enabled: true,
            scale: 256,
            ..LocalNormalizationConfig::default()
        };
        let measure = crate::stacking::measure::MeasureOptions::for_test(200);
        let for_detection = LnReferenceForDetection::build(
            &reference,
            &measure,
            None,
            &[],
        );
        let frame = StackFrame {
            path: target_path,
            map: PixelMap::linear(Linear::identity()).unwrap(),
            measurement: FrameMeasurement {
                width: W,
                height: H,
                channels: vec![Default::default()],
                duration_ms: 0,
                gain_e_per_unit: None,
            },
            weight: FrameWeight {
                channels: vec![1.0],
                normalized: vec![1.0],
                mean: 1.0,
                normalized_mean: 1.0,
                missing: None,
            },
            exposure_s: 180.0,
            date_obs: None,
            frame_id: 7,
            registered_path: None,
        };
        let cancel = AtomicBool::new(false);
        let scale_lines = |logs: &str| -> Vec<String> {
            logs.lines()
                .filter(|l| l.contains("ln relative scale"))
                .map(str::to_string)
                .collect()
        };

        let sidecar = dir.path().join("main.athln");
        let target_fits = crate::stacking::measure::measure_plane_detailed(&target_plane, W, H, &measure, None).fits;
        let logs = crate::test_support::captured_logs(|| {
            normalize_frame(
                &reference,
                &for_detection,
                &frame,
                LnScaleSeeds::Measured(&[target_fits.clone()]),
                &cfg,
                cfg.scale,
                &measure,
                Interpolation::BicubicBSpline,
                0.3,
                &sidecar,
                None,
                &cancel,
            )
            .expect("a clean synthetic field must normalize");
        });
        let lines = scale_lines(&logs);
        assert!(!lines.is_empty(), "no scale event in:\n{logs}");
        for l in &lines {
            assert!(l.contains("ln_plane{frame_id=7 plane=0}"), "{l}");
            assert!(!l.contains("ln_seeds_calibration"), "{l}");
        }
    }

    /// Plan B B0 (ruling R-PB0-13): the LN reference build's own star events name their plane
    /// (`ln_reference_plane{plane}`), on the image pool as well (`install_in_span` carries the span across the hop).
    /// The capture is a thread-local default, so the pool's threads install the same dispatcher when they start.
    #[test]
    fn the_reference_build_events_carry_their_plane_across_the_pool() {
        use self::moffat_star_field as synthetic_star_field;

        const W: usize = 512;
        const H: usize = 384;
        let mut stars: Vec<(f64, f64, f64)> = Vec::new();
        for row in 0..6 {
            for col in 0..10 {
                let x = 26.0 + col as f64 * 46.0 + ((row * 7 + col) % 5) as f64;
                let y = 24.0 + row as f64 * 58.0 + ((row * 3 + col) % 4) as f64;
                stars.push((x, y, 0.10 + ((row * 10 + col) % 9) as f64 * 0.02));
            }
        }
        let reference = LnReference {
            width: W,
            height: H,
            planes: vec![synthetic_star_field(W, H, &stars, 4.2, 0.002, 11)],
            frames_used: Vec::new(),
        };
        let logs = crate::test_support::captured_logs(|| {
            let dispatch = tracing::dispatcher::get_default(|d| d.clone());
            let pool = Arc::new(
                rayon::ThreadPoolBuilder::new()
                    .num_threads(2)
                    .start_handler(move |_| {
                        // The guard is leaked on purpose: the pool thread keeps the capture until it exits.
                        std::mem::forget(tracing::dispatcher::set_default(&dispatch));
                    })
                    .build()
                    .unwrap(),
            );
            let _ = LnReferenceForDetection::build(
                &reference,
                &MeasureOptions::for_test(200),
                Some(&pool),
                &[],
            );
        });
        let lines: Vec<&str> = logs
            .lines()
            .filter(|l| l.contains("aperture correction measured"))
            .collect();
        assert!(!lines.is_empty(), "no reference c event in:\n{logs}");
        for l in lines {
            assert!(l.contains("ln_reference_plane{plane=0}"), "{l}");
        }
    }

    /// End to end through `normalize_frame`, the written `.athln` carries `A = s` (no calibration factor: there is one
    /// path) and the `B` that belongs to it, read back with the real [`LnFrameGrids::read`], not by inspecting the
    /// in-memory grids.
    #[test]
    fn the_written_sidecar_carries_the_measured_a_and_a_matching_b() {
        use crate::fits_writer::write_fits_f32;
        use crate::geometry::{Linear, PixelMap};
        use crate::resample::Interpolation;
        use crate::stacking::measure::FrameMeasurement;
        use self::moffat_star_field as synthetic_star_field;
        use crate::stacking::weights::FrameWeight;

        const W: usize = 512;
        const H: usize = 384;

        // 10x6 stars on a jittered grid, the same field family
        // `ln::scale`'s own tests use — comfortably past `MIN_MATCHES`.
        let mut stars: Vec<(f64, f64, f64)> = Vec::new();
        for row in 0..6 {
            for col in 0..10 {
                let x = 26.0 + col as f64 * 46.0 + ((row * 7 + col) % 5) as f64;
                let y = 24.0 + row as f64 * 58.0 + ((row * 3 + col) % 4) as f64;
                let amp = 0.10 + ((row * 10 + col) % 9) as f64 * 0.02;
                stars.push((x, y, amp));
            }
        }
        let reference_plane = synthetic_star_field(W, H, &stars, 4.2, 0.002, 11);
        // The target is the same field a little fainter, so the measured
        // relative scale is a real number rather than exactly 1.
        let target_stars: Vec<(f64, f64, f64)> =
            stars.iter().map(|&(x, y, a)| (x, y, a * 0.9)).collect();
        let target_plane = synthetic_star_field(W, H, &target_stars, 4.2, 0.002, 12);

        let dir = tempfile::tempdir().unwrap();
        let target_path = dir.path().join("target.fits");
        write_fits_f32(&target_path, W, H, 1, &target_plane, &[]).unwrap();

        let reference = LnReference {
            width: W,
            height: H,
            planes: vec![reference_plane],
            frames_used: Vec::new(),
        };
        let cfg = LocalNormalizationConfig {
            enabled: true,
            scale: 256,
            ..LocalNormalizationConfig::default()
        };
        let measure = crate::stacking::measure::MeasureOptions::for_test(200);
        let for_detection = LnReferenceForDetection::build(
            &reference,
            &measure,
            None,
            &[],
        );

        let frame = StackFrame {
            path: target_path.clone(),
            map: PixelMap::linear(Linear::identity()).unwrap(),
            measurement: FrameMeasurement {
                width: W,
                height: H,
                channels: vec![Default::default()],
                duration_ms: 0,
                gain_e_per_unit: None,
            },
            weight: FrameWeight {
                channels: vec![1.0],
                normalized: vec![1.0],
                mean: 1.0,
                normalized_mean: 1.0,
                missing: None,
            },
            exposure_s: 180.0,
            date_obs: None,
            frame_id: 1,
            registered_path: None,
        };
        let cancel = AtomicBool::new(false);

        // The frame's own list, read by the one measure path, seeds the scale of the one channel.
        let (_, target_fits) = crate::stacking::measure::measure_frame_with_fits(
            &target_path,
            &measure,
            None,
            &cancel,
        )
        .expect("measuring the target's own fits");
        let sidecar = dir.path().join("seeds.athln");
        let outcome = normalize_frame(
            &reference,
            &for_detection,
            &frame,
            LnScaleSeeds::Measured(std::slice::from_ref(&target_fits)),
            &cfg,
            cfg.scale,
            &measure,
            // Bilinear at the identity map reproduces the plane exactly, so the B pin below can rebuild the target's
            // background from the unwarped plane.
            Interpolation::Bilinear,
            0.3,
            &sidecar,
            None,
            &cancel,
        )
        .expect("a clean synthetic field must normalize");
        let grids = LnFrameGrids::read(&sidecar).expect("the sidecar reads back");
        assert_eq!(outcome.ln_scale_source, "seeds");

        let s = outcome.channel_scales[0];
        assert!((s - 1.0 / 0.9).abs() < 0.02, "the scale of a 0.9 target is 1/0.9, got {s}");
        let g = &grids.channels[0];
        assert!(g.a.iter().all(|&v| v == s as f32), "A = s at every node, no calibration factor");
        assert_eq!(g.global_scale, s, "the sidecar's own global scale is the measured one");
        // B is the sky of the reference less A times the frame's (0.08 on both).
        for (i, &b) in g.b.iter().enumerate() {
            let truth = 0.08 * (1.0 - s);
            assert!((b as f64 - truth).abs() < 2e-4, "node {i}: B = {b}, the truth is {truth}");
        }
    }

    /// Athenaeum issue #146: faint stars the reference shows and one frame does not are light both have, so `B` leaves
    /// them alone. 15 stars per 32-px tile inside a disc, with a mean peak of 1.3 of the frame's noise: they lift the frame's
    /// own background there, and the two separate models took that much of their light out of the normalized frame.
    #[test]
    fn faint_stars_drowned_in_the_frames_noise_keep_their_light() {
        const NOISE: f32 = 0.0005;
        let bright = fixture_stars();
        let mut faint = bright.clone();
        let (cx, cy, r) = (256.0, 192.0, 150.0);
        let mut state = 7u64;
        let mut uniform = move || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (state >> 33) as f64 / (1u64 << 31) as f64
        };
        let count = (15.0 * std::f64::consts::PI * r * r / 1024.0) as usize;
        while faint.len() < bright.len() + count {
            let (x, y) = (cx + r * (2.0 * uniform() - 1.0), cy + r * (2.0 * uniform() - 1.0));
            if (x - cx).hypot(y - cy) <= r {
                faint.push((x, y, -1.3 * NOISE as f64 * (1.0 - uniform()).ln()));
            }
        }
        let sky = 0.08;
        let light = |stars: &[(f64, f64, f64)]| moffat_star_field(FX_W, FX_H, stars, 4.2, 0.0, 0);
        let (with, without) = (light(&faint), light(&bright));
        let near = |k: usize| ((k % FX_W) as f64 - cx).hypot((k / FX_W) as f64 - cy) < 0.6 * r;
        let inside: Vec<f64> = (0..FX_W * FX_H).filter(|&k| near(k)).map(|k| (with[k] - without[k]) as f64).collect();
        let faint_light = inside.iter().sum::<f64>() / inside.len() as f64;

        let reference = moffat_star_field(FX_W, FX_H, &faint, 4.2, NOISE / 20f32.sqrt(), 21);
        let frame = moffat_star_field(FX_W, FX_H, &faint, 4.2, NOISE, 22);
        // The fault this holds off, on the same planes: the level of each side by itself differs by the stars' light.
        let level = |plane: &[f32]| {
            let table = TileTable::measure(plane, FX_W, FX_H, None);
            BackgroundModel::fit(table, 256).unwrap().surface.eval(cx, cy)
        };
        let apart = level(&frame) - level(&reference);
        // three sigma of the surface: a third of the noise of one tile's median (1024 pixels) at this scale
        let noise = 3.0 * 0.34 * 1.2533 * NOISE as f64 / 32.0;
        assert!(apart > 2.0 * noise, "the fixture shows no fault: {apart:.2e} of {faint_light:.2e}, noise {noise:.2e}");

        let (outcome, grids) = run_pair_with_grids(vec![reference], vec![frame], &[], |f| vec![f.list]).unwrap();
        let g = &grids.channels[0];
        let taken: Vec<f64> = (0..g.gw * g.gh)
            .filter(|k| near((k / g.gw * g.stride()).min(FX_H - 1) * FX_W + (k % g.gw * g.stride()).min(FX_W - 1)))
            .map(|k| sky * (1.0 - outcome.scale) - g.b[k] as f64)
            .collect();
        let taken = taken.iter().sum::<f64>() / taken.len() as f64;
        assert!(taken.abs() < noise, "B takes {taken:.2e} of the faint stars' {faint_light:.2e}, noise {noise:.2e}");
    }

    /// A reference channel nothing was stacked into says so before any member is tried, in both modes.
    #[test]
    fn a_reference_channel_without_a_pixel_has_no_sky() {
        let (w, h) = (256usize, 128usize);
        let planes = vec![moffat_star_field(w, h, &[], 4.2, 0.002, 3), vec![f32::NAN; w * h]];
        let reference = LnReference { width: w, height: h, planes, frames_used: Vec::new() };
        let measure = MeasureOptions::for_test(50);
        assert_eq!(LnReferenceForDetection::build(&reference, &measure, None, &[]).channel_without_sky(), Some(1));
        assert_eq!(LnReferenceForDetection::build_masked(&reference, &measure, None, &[]).channel_without_sky(), Some(1));
    }

    /// A pixel one side lacks, or has near saturation, is no sky of the difference; the rest is `reference − A·target`.
    #[test]
    fn the_difference_reads_only_the_pixels_both_have() {
        let (w, h) = (64usize, 40usize);
        let grid = LnGrid::constant(w, h, 256, 2.0, 0.0);
        let mut reference = vec![0.5f32; w * h];
        let mut target = vec![0.1f32; w * h];
        reference[3] = f32::NAN;
        reference[4] = 0.9;
        target[5] = 0.9;
        let mut covered = vec![true; w * h];
        covered[w + 6] = false;
        let present = FiniteMask::from_bools(&covered, w, h);
        difference_in_place(&mut target, &reference, &present, &grid, None);
        for (k, v) in target.iter().enumerate() {
            if [3, 4, 5, w + 6].contains(&k) {
                assert!(v.is_nan(), "pixel {k}: {v}");
            } else {
                assert!((v - 0.3).abs() < 1e-6, "pixel {k}: {v}");
            }
        }
    }

    /// Plan 6b-3 D6: erosion by `margin` keeps a pixel only when every
    /// pixel within `margin` of it (inside the image) is valid; the image's
    /// own border is not an edge of the mask.
    #[test]
    fn eroded_mask_shrinks_the_valid_region_by_the_margin() {
        let (w, h) = (20usize, 10usize);
        let valid: Vec<bool> = (0..w * h).map(|k| k % w >= 5).collect();
        let e = eroded_mask(&valid, w, h, 3);
        for y in 0..h {
            for x in 0..w {
                assert_eq!(e[y * w + x], x >= 8, "({x}, {y})");
            }
        }
        assert!(eroded_mask(&vec![true; w * h], w, h, 3).iter().all(|&v| v));
    }

    /// Plan 6b-3 D6, spec §5.6: a member that covers only part of the LN
    /// reference — and a reference that covers only part of the member — is
    /// normalized on their overlap and recovers the truth `R = 1.25·T + 0.03`:
    /// the relative scale within 1 % and the additive term within 0.002 on
    /// every grid node inside the overlap eroded by the 48 px seed margin
    /// (review I2: what a node outside the overlap holds is
    /// the surface's continuation over masked tiles, which the method
    /// does not define). Under a quarter of overlap the frame is refused
    /// `LowOverlap` before any fit.
    #[test]
    fn masked_ln_recovers_a_half_covered_members_scale() {
        use crate::fits_writer::write_fits_f32;
        use crate::geometry::{Linear, PixelMap};
        use crate::resample::Interpolation;
        use crate::stacking::measure::FrameMeasurement;
        use self::moffat_star_field as synthetic_star_field;
        use crate::stacking::weights::FrameWeight;

        const W: usize = 512;
        const H: usize = 384;
        let mut stars: Vec<(f64, f64, f64)> = Vec::new();
        for row in 0..6 {
            for col in 0..10 {
                let x = 26.0 + col as f64 * 46.0 + ((row * 7 + col) % 5) as f64;
                let y = 24.0 + row as f64 * 58.0 + ((row * 3 + col) % 4) as f64;
                stars.push((x, y, 0.10 + ((row * 10 + col) % 9) as f64 * 0.02));
            }
        }
        let field = synthetic_star_field(W, H, &stars, 4.2, 0.002, 11);
        // The reference covers x < 420; the member covers x >= `from`.
        let reference_plane: Vec<f32> = field
            .iter()
            .enumerate()
            .map(|(k, &v)| if k % W < 420 { v } else { f32::NAN })
            .collect();
        let target_of = |from: usize| -> Vec<f32> {
            field
                .iter()
                .enumerate()
                .map(|(k, &v)| {
                    if k % W >= from {
                        (v - 0.03) / 1.25
                    } else {
                        f32::NAN
                    }
                })
                .collect()
        };
        let dir = tempfile::tempdir().unwrap();
        let reference = LnReference {
            width: W,
            height: H,
            planes: vec![reference_plane],
            frames_used: Vec::new(),
        };
        let cfg = LocalNormalizationConfig {
            enabled: true,
            scale: 256,
            // P-13: pre-selection pin (synthetic field has no clipped star).
            star_selection: crate::stacking::integrate::LnStarSelection::OFF,
            ..LocalNormalizationConfig::default()
        };
        let measure = crate::stacking::measure::MeasureOptions::for_test(200);
        let for_detection = LnReferenceForDetection::build_masked(
            &reference,
            &measure,
            None,
            &[],
        );
        assert_eq!(for_detection.overlap, LnOverlap::Masked);
        let cancel = AtomicBool::new(false);
        let run = |from: usize, name: &str| {
            let path = dir.path().join(format!("{name}.fits"));
            write_fits_f32(&path, W, H, 1, &target_of(from), &[]).unwrap();
            let frame = StackFrame {
                path,
                map: PixelMap::linear(Linear::identity()).unwrap(),
                measurement: FrameMeasurement {
                    width: W,
                    height: H,
                    channels: vec![Default::default()],
                    duration_ms: 0,
                    gain_e_per_unit: None,
                },
                weight: FrameWeight {
                    channels: vec![1.0],
                    normalized: vec![1.0],
                    mean: 1.0,
                    normalized_mean: 1.0,
                    missing: None,
                },
                exposure_s: 180.0,
                date_obs: None,
                frame_id: 1,
                registered_path: None,
            };
            let sidecar = dir.path().join(format!("{name}.athln"));
            let fits = crate::stacking::measure::measure_frame_with_fits(&frame.path, &measure, None, &cancel)
                .expect("measuring the member's own fits")
                .1;
            normalize_frame(
                &reference,
                &for_detection,
                &frame,
                LnScaleSeeds::Measured(std::slice::from_ref(&fits)),
                &cfg,
                cfg.scale,
                &measure,
                Interpolation::Bilinear,
                0.3,
                &sidecar,
                None,
                &cancel,
            )
            .map(|outcome| (outcome, LnFrameGrids::read(&sidecar).unwrap()))
        };

        let (outcome, grids) = run(100, "half").expect("a 78 % overlap normalizes");
        assert!(
            (outcome.scale - 1.25).abs() < 0.0125,
            "scale {}",
            outcome.scale
        );
        // The overlap is x in 100..420; eroded by LN_MASK_MARGIN_PX (48) it is
        // x in 148..372, y in 0..384 (the image border counts as valid, so
        // only the x edges erode). Node (i, j) sits at pixel (i, j)·stride.
        let g = &grids.channels[0];
        let stride = g.stride();
        let mut checked = 0usize;
        for j in 0..g.gh {
            for i in 0..g.gw {
                let (x, y) = (i * stride, j * stride);
                if !(148..372).contains(&x) {
                    continue;
                }
                let b = g.b[j * g.gw + i];
                assert!((b - 0.03).abs() < 0.002, "B node at ({x}, {y}): {b}");
                checked += 1;
            }
        }
        assert!(checked >= 40, "{checked} nodes inside the eroded overlap");

        match run(400, "sliver") {
            Err(LnError::LowOverlap { fraction }) => {
                assert!(fraction < LN_MIN_OVERLAP, "{fraction}");
            }
            other => panic!("a 18 % overlap must be refused LowOverlap, got {other:?}"),
        }
    }

    /// Review of Task 4: a masked member's `(a, b)` coefficients are FINITE on
    /// every node of its registered footprint (and in fact everywhere),
    /// whatever part of it the LN reference does not cover. A non-finite
    /// coefficient would turn a raw-finite sample non-finite after
    /// normalization, over-counting coverage and leaving a pixel at 0.0
    /// instead of NaN under `empty_as_nan`.
    #[test]
    fn masked_ln_coefficients_are_finite_over_the_members_footprint() {
        use crate::fits_writer::write_fits_f32;
        use crate::geometry::{Linear, PixelMap};
        use crate::resample::Interpolation;
        use crate::stacking::measure::FrameMeasurement;
        use self::moffat_star_field as synthetic_star_field;
        use crate::stacking::weights::FrameWeight;

        const W: usize = 512;
        const H: usize = 384;
        let mut stars: Vec<(f64, f64, f64)> = Vec::new();
        for row in 0..14 {
            for col in 0..20 {
                let x = 14.0 + col as f64 * 25.0 + ((row * 7 + col) % 5) as f64;
                let y = 14.0 + row as f64 * 26.0 + ((row * 3 + col) % 4) as f64;
                stars.push((x, y, 0.10 + ((row * 10 + col) % 9) as f64 * 0.02));
            }
        }
        let field = synthetic_star_field(W, H, &stars, 4.2, 0.002, 11);
        // The reference covers x < 420 and y < 300; the member covers
        // x in 120..W and y >= 60, so each leaves a strip the other lacks.
        let reference_plane: Vec<f32> = field
            .iter()
            .enumerate()
            .map(|(k, &v)| {
                if k % W < 420 && k / W < 300 {
                    v
                } else {
                    f32::NAN
                }
            })
            .collect();
        let footprint = |k: usize| k % W >= 120 && k / W >= 60;
        let target: Vec<f32> = field
            .iter()
            .enumerate()
            .map(|(k, &v)| {
                if footprint(k) {
                    (v - 0.03) / 1.25
                } else {
                    f32::NAN
                }
            })
            .collect();
        let dir = tempfile::tempdir().unwrap();
        let reference = LnReference {
            width: W,
            height: H,
            planes: vec![reference_plane],
            frames_used: Vec::new(),
        };
        let cfg = LocalNormalizationConfig {
            enabled: true,
            scale: 256,
            ..LocalNormalizationConfig::default()
        };
        let measure = crate::stacking::measure::MeasureOptions::for_test(200);
        let for_detection = LnReferenceForDetection::build_masked(
            &reference,
            &measure,
            None,
            &[],
        );
        let path = dir.path().join("member.fits");
        write_fits_f32(&path, W, H, 1, &target, &[]).unwrap();
        let frame = StackFrame {
            path,
            map: PixelMap::linear(Linear::identity()).unwrap(),
            measurement: FrameMeasurement {
                width: W,
                height: H,
                channels: vec![Default::default()],
                duration_ms: 0,
                gain_e_per_unit: None,
            },
            weight: FrameWeight {
                channels: vec![1.0],
                normalized: vec![1.0],
                mean: 1.0,
                normalized_mean: 1.0,
                missing: None,
            },
            exposure_s: 180.0,
            date_obs: None,
            frame_id: 1,
            registered_path: None,
        };
        let sidecar = dir.path().join("member.athln");
        let cancel = AtomicBool::new(false);
        let fits = crate::stacking::measure::measure_frame_with_fits(&frame.path, &measure, None, &cancel)
            .expect("measuring the member's own fits")
            .1;
        normalize_frame(
            &reference,
            &for_detection,
            &frame,
            LnScaleSeeds::Measured(std::slice::from_ref(&fits)),
            &cfg,
            cfg.scale,
            &measure,
            Interpolation::Bilinear,
            0.3,
            &sidecar,
            None,
            &cancel,
        )
        .expect("a partially overlapping member normalizes");
        let grids = LnFrameGrids::read(&sidecar).unwrap();
        let g = &grids.channels[0];
        let stride = g.stride();
        let mut on_footprint = 0usize;
        for j in 0..g.gh {
            for i in 0..g.gw {
                let (a, b) = (g.a[j * g.gw + i], g.b[j * g.gw + i]);
                assert!(
                    a.is_finite() && b.is_finite(),
                    "node ({i}, {j}): a {a}, b {b}"
                );
                if footprint(((j * stride).min(H - 1)) * W + (i * stride).min(W - 1)) {
                    // Outside the overlap the surface goes on with its own
                    // slope, and it is read there: on this flat fixture it
                    // is the same truth B = 0.03.
                    assert!(
                        (b - 0.03).abs() < 0.002,
                        "footprint node ({}, {}): b {b}",
                        i * stride,
                        j * stride
                    );
                    on_footprint += 1;
                }
            }
        }
        assert!(on_footprint >= 20, "{on_footprint} nodes on the footprint");
    }

    /// One pixel invalid gives a (2m+1)^2 hole, clipped at the border: the
    /// column pass of [`eroded_mask`] spreads what the row pass found.
    #[test]
    fn eroded_mask_spreads_one_invalid_pixel_into_a_square_hole() {
        let (w, h, m) = (21usize, 15usize, 3usize);
        for (px, py) in [(10usize, 7usize), (1, 1), (20, 14)] {
            let mut valid = vec![true; w * h];
            valid[py * w + px] = false;
            let e = eroded_mask(&valid, w, h, m);
            for y in 0..h {
                for x in 0..w {
                    let in_hole = x.abs_diff(px) <= m && y.abs_diff(py) <= m;
                    assert_eq!(
                        e[y * w + x],
                        !in_hole,
                        "({x}, {y}) for hole at ({px}, {py})"
                    );
                }
            }
        }
    }

    /// The half-covered fixture shared by the bias guards: the reference
    /// covers x < `ref_cover`, the member x >= `from`, truth
    /// R = 1.25*T + 0.03. The member's own measured fits are the seeds of
    /// its scale (the production path).
    fn masked_probe(
        interpolation: crate::resample::Interpolation,
        ref_cover: usize,
        from: usize,
        mode: LnOverlap,
    ) -> (LnFrameOutcome, LnFrameGrids) {
        masked_probe_with(
            interpolation,
            ref_cover,
            from,
            mode,
            crate::stacking::integrate::LnFluxEstimator::PsfSignal,
            crate::stacking::integrate::LnAperture::Fwhm3,
            0.0,
            false,
        )
    }

    /// [`masked_probe`] with the flux estimator and aperture chosen.
    fn masked_probe_with(
        interpolation: crate::resample::Interpolation,
        ref_cover: usize,
        from: usize,
        mode: LnOverlap,
        estimator: crate::stacking::integrate::LnFluxEstimator,
        aperture: crate::stacking::integrate::LnAperture,
        ramp: f32,
        nan_cores: bool,
    ) -> (LnFrameOutcome, LnFrameGrids) {
        masked_probe_try(
            interpolation,
            ref_cover,
            from,
            mode,
            estimator,
            aperture,
            ramp,
            nan_cores,
            // P-13: the probe pins coverage handling; its synthetic stars include no clipped one.
            crate::stacking::integrate::LnStarSelection::OFF,
            &[],
        )
        .expect("the probe member normalizes")
    }

    /// [`masked_probe_with`] with the star selection and the clipped stars of
    /// the reference's frames chosen, returning `normalize_frame`'s result.
    #[allow(clippy::too_many_arguments)]
    fn masked_probe_try(
        interpolation: crate::resample::Interpolation,
        ref_cover: usize,
        from: usize,
        mode: LnOverlap,
        estimator: crate::stacking::integrate::LnFluxEstimator,
        aperture: crate::stacking::integrate::LnAperture,
        ramp: f32,
        nan_cores: bool,
        star_selection: crate::stacking::integrate::LnStarSelection,
        clipped: &[(f64, f64)],
    ) -> Result<(LnFrameOutcome, LnFrameGrids), LnError> {
        masked_probe_fwhm(
            interpolation,
            ref_cover,
            from,
            mode,
            estimator,
            aperture,
            ramp,
            nan_cores,
            star_selection,
            clipped,
            4.2,
        )
    }

    /// [`masked_probe_try`] with the field's FWHM chosen (final review
    /// recommendation 2: the common aperture's validity rule at `F > 6 px`).
    #[allow(clippy::too_many_arguments)]
    fn masked_probe_fwhm(
        interpolation: crate::resample::Interpolation,
        ref_cover: usize,
        from: usize,
        mode: LnOverlap,
        estimator: crate::stacking::integrate::LnFluxEstimator,
        aperture: crate::stacking::integrate::LnAperture,
        ramp: f32,
        nan_cores: bool,
        star_selection: crate::stacking::integrate::LnStarSelection,
        clipped: &[(f64, f64)],
        fwhm: f64,
    ) -> Result<(LnFrameOutcome, LnFrameGrids), LnError> {
        use crate::fits_writer::write_fits_f32;
        use crate::geometry::{Linear, PixelMap};
        use crate::stacking::measure::FrameMeasurement;
        use crate::stacking::weights::FrameWeight;

        // Task 14: the one fit models Moffat stars, so the ordinary field is one (a Gaussian star leaves the fit a
        // 1.3 % biased scale). The wide arm (FWHM > 6 px, the common aperture's validity rule) keeps its Gaussian
        // field: a Moffat star of FWHM 10 leaves 19 matches there, one under the minimum.
        let synthetic_star_field = if fwhm > 6.0 {
            crate::test_support::synthetic_star_field
        } else {
            moffat_star_field
        };

        const W: usize = 512;
        const H: usize = 384;
        let mut stars: Vec<(f64, f64, f64)> = Vec::new();
        for row in 0..6 {
            for col in 0..10 {
                let x = 26.0 + col as f64 * 46.0 + ((row * 7 + col) % 5) as f64;
                let y = 24.0 + row as f64 * 58.0 + ((row * 3 + col) % 4) as f64;
                stars.push((x, y, 0.10 + ((row * 10 + col) % 9) as f64 * 0.02));
            }
        }
        let mut field = synthetic_star_field(W, H, &stars, fwhm, 0.002, 11);
        // A sky ramp along x (0.0 = none): the same on both frames, so the
        // truth R = 1.25 T + 0.03 holds, but a fill value taken from the
        // plane's global median no longer matches the local sky.
        for (k, v) in field.iter_mut().enumerate() {
            *v += ramp * (k % W) as f32 / W as f32;
        }
        let reference_plane: Vec<f32> = field
            .iter()
            .enumerate()
            .map(|(k, &v)| if k % W < ref_cover { v } else { f32::NAN })
            .collect();
        let mut target: Vec<f32> = field
            .iter()
            .enumerate()
            .map(|(k, &v)| {
                if k % W >= from {
                    (v - 0.03) / 1.25
                } else {
                    f32::NAN
                }
            })
            .collect();
        if nan_cores {
            // A NaN core (a rejected hot pixel) on the TARGET at the pixel
            // nearest the centre of 55 % of the stars; the reference stays
            // clean. A circle with an absent pixel is invalid, so the
            // presence mask must be taken before the sanitizing fill.
            for (i, &(x, y, _)) in stars.iter().enumerate() {
                if i % 20 < 11 {
                    target[y.round() as usize * W + x.round() as usize] = f32::NAN;
                }
            }
        }
        let dir = tempfile::tempdir().unwrap();
        let reference = LnReference {
            width: W,
            height: H,
            planes: vec![reference_plane],
            frames_used: Vec::new(),
        };
        let cfg = LocalNormalizationConfig {
            enabled: true,
            scale: 256,
            star_selection,
            flux_estimator: estimator,
            aperture,
            ..LocalNormalizationConfig::default()
        };
        let measure = crate::stacking::measure::MeasureOptions::for_test(200);
        let for_detection = match mode {
            LnOverlap::Masked => LnReferenceForDetection::build_masked(
                &reference,
                &MeasureOptions::for_test(200),
                None,
                clipped,
            ),
            LnOverlap::Legacy => LnReferenceForDetection::build(
                &reference,
                &MeasureOptions::for_test(200),
                None,
                clipped,
            ),
        };
        let path = dir.path().join("member.fits");
        write_fits_f32(&path, W, H, 1, &target, &[]).unwrap();
        let cancel = AtomicBool::new(false);
        let fits = crate::stacking::measure::measure_frame_with_fits(&path, &measure, None, &cancel)
            .expect("measuring the member's own fits")
            .1;
        // no star of the field is clipped; Measure flags the brightest Gaussian one of the wide arm all the same
        let fits: Vec<StarFit> = fits.into_iter().map(|f| StarFit { flags: Default::default(), ..f }).collect();
        let frame = StackFrame {
            path,
            map: PixelMap::linear(Linear::identity()).unwrap(),
            measurement: FrameMeasurement {
                width: W,
                height: H,
                channels: vec![Default::default()],
                duration_ms: 0,
                gain_e_per_unit: None,
            },
            weight: FrameWeight {
                channels: vec![1.0],
                normalized: vec![1.0],
                mean: 1.0,
                normalized_mean: 1.0,
                missing: None,
            },
            exposure_s: 180.0,
            date_obs: None,
            frame_id: 1,
            registered_path: None,
        };
        let sidecar = dir.path().join("member.athln");
        let outcome = normalize_frame(
            &reference,
            &for_detection,
            &frame,
            LnScaleSeeds::Measured(std::slice::from_ref(&fits)),
            &cfg,
            cfg.scale,
            &measure,
            interpolation,
            0.3,
            &sidecar,
            None,
            &cancel,
        )?;
        Ok((outcome, LnFrameGrids::read(&sidecar).unwrap()))
    }

    /// The star list the Task 14 tests hand `normalize_frame`: plane 0 of the fixture below measured as a one-plane
    /// file (the frame's one list).
    struct ListFixture {
        list: Vec<StarFit>,
    }

    const FX_W: usize = 512;
    const FX_H: usize = 384;

    /// A 10 x 6 grid of Moffat stars, jittered, comfortably past `MIN_MATCHES`.
    fn fixture_stars() -> Vec<(f64, f64, f64)> {
        let mut stars = Vec::new();
        for row in 0..6 {
            for col in 0..10 {
                let x = 26.0 + col as f64 * 46.0 + ((row * 7 + col) % 5) as f64;
                let y = 24.0 + row as f64 * 58.0 + ((row * 3 + col) % 4) as f64;
                stars.push((x, y, 0.10 + ((row * 10 + col) % 9) as f64 * 0.02));
            }
        }
        stars
    }

    /// Runs `normalize_frame` on a `planes`-plane frame: the reference plane `k` is the field (own noise seed), the
    /// member's plane `k` is `(field - 0.03) / truth[k]` (so plane `k`'s scale is `truth[k]`), identity registration,
    /// legacy overlap. `lists` is turned into the seeds from the list measured on the member's plane 0 alone, which
    /// is what `LnScaleSeeds::Measured` carries (a slice of one is the frame's one list).
    fn run_planes(
        truth: &[f64],
        lists: impl FnOnce(ListFixture) -> Vec<Vec<StarFit>>,
    ) -> Result<LnFrameOutcome, LnError> {
        run_field(&fixture_stars(), truth, lists)
    }

    /// [`run_planes`] on the given star field.
    fn run_field(
        stars: &[(f64, f64, f64)],
        truth: &[f64],
        lists: impl FnOnce(ListFixture) -> Vec<Vec<StarFit>>,
    ) -> Result<LnFrameOutcome, LnError> {
        let planes = truth.len();
        let fields: Vec<Vec<f32>> =
            (0..planes).map(|k| moffat_star_field(FX_W, FX_H, stars, 4.2, 0.002, 11 + k as u64)).collect();
        let targets: Vec<Vec<f32>> = fields
            .iter()
            .zip(truth)
            .map(|(f, &t)| f.iter().map(|&v| (v - 0.03) / t as f32).collect())
            .collect();
        run_pair(fields, targets, &[], lists)
    }

    /// `normalize_frame` on the given reference and member planes. The member's list is the one measured on its plane 0,
    /// handed on by `lists`; `clipped` are the stars the reference's members have clipped, in reference pixels.
    fn run_pair(
        fields: Vec<Vec<f32>>,
        targets: Vec<Vec<f32>>,
        clipped: &[(f64, f64)],
        lists: impl FnOnce(ListFixture) -> Vec<Vec<StarFit>>,
    ) -> Result<LnFrameOutcome, LnError> {
        run_pair_with_grids(fields, targets, clipped, lists).map(|(outcome, _)| outcome)
    }

    /// [`run_pair`] with the sidecar it wrote.
    fn run_pair_with_grids(
        fields: Vec<Vec<f32>>,
        targets: Vec<Vec<f32>>,
        clipped: &[(f64, f64)],
        lists: impl FnOnce(ListFixture) -> Vec<Vec<StarFit>>,
    ) -> Result<(LnFrameOutcome, LnFrameGrids), LnError> {
        use crate::fits_writer::write_fits_f32;
        use crate::geometry::{Linear, PixelMap};
        use crate::stacking::measure::FrameMeasurement;
        use crate::stacking::weights::FrameWeight;

        let planes = targets.len();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("member.fits");
        write_fits_f32(&path, FX_W, FX_H, planes, &targets.concat(), &[]).unwrap();
        let first = dir.path().join("first.fits");
        write_fits_f32(&first, FX_W, FX_H, 1, &targets[0], &[]).unwrap();

        let measure = crate::stacking::measure::MeasureOptions::for_test(200);
        let cancel = AtomicBool::new(false);
        let list = crate::stacking::measure::measure_frame_with_fits(&first, &measure, None, &cancel)
            .expect("measuring plane 0")
            .1;
        let seeds = lists(ListFixture { list });

        let reference = LnReference { width: FX_W, height: FX_H, planes: fields, frames_used: Vec::new() };
        let cfg = LocalNormalizationConfig { enabled: true, scale: 256, ..LocalNormalizationConfig::default() };
        let for_detection = LnReferenceForDetection::build(&reference, &measure, None, clipped);
        let frame = StackFrame {
            path,
            map: PixelMap::linear(Linear::identity()).unwrap(),
            measurement: FrameMeasurement {
                width: FX_W,
                height: FX_H,
                channels: vec![Default::default(); planes],
                duration_ms: 0,
                gain_e_per_unit: None,
            },
            weight: FrameWeight {
                channels: vec![1.0; planes],
                normalized: vec![1.0; planes],
                mean: 1.0,
                normalized_mean: 1.0,
                missing: None,
            },
            exposure_s: 180.0,
            date_obs: None,
            frame_id: 1,
            registered_path: None,
        };
        normalize_frame(
            &reference,
            &for_detection,
            &frame,
            LnScaleSeeds::Measured(&seeds),
            &cfg,
            cfg.scale,
            &measure,
            crate::resample::Interpolation::Bilinear,
            0.3,
            &dir.path().join("member.athln"),
            None,
            &cancel,
        )
        .map(|outcome| (outcome, LnFrameGrids::read(&dir.path().join("member.athln")).unwrap()))
    }

    /// Athenaeum issue #80's field: three stars in five are bright and clipped in one frame (they have lost 5 to 15 % of
    /// their light there), the others are not, and one unclipped star five times brighter than any of them sets the plane's
    /// maximum. `[0]` the stars as they are, `[1]` as the clipping frame shows them, `[2]` the clipped ones alone.
    fn clipped_field() -> [Vec<(f64, f64, f64)>; 3] {
        let clips = |i: usize| i % 5 < 3;
        let mut sky: Vec<(f64, f64, f64)> = fixture_stars()
            .into_iter()
            .enumerate()
            .map(|(i, (x, y, _))| (x, y, if clips(i) { 0.16 } else { 0.10 } + 0.0003 * i as f64))
            .collect();
        let clipped: Vec<_> = sky.iter().copied().enumerate().filter(|&(i, _)| clips(i)).map(|(_, s)| s).collect();
        let mut shown = sky.clone();
        for (i, s) in shown.iter_mut().enumerate().filter(|&(i, _)| clips(i)) {
            s.2 *= 0.95 - 0.1 * (i % 7) as f64 / 6.0;
        }
        for v in [&mut sky, &mut shown] {
            v.push((500.0, 368.0, 0.85));
        }
        [sky, shown, clipped]
    }

    fn flagged(list: Vec<StarFit>, at: &[(f64, f64, f64)]) -> Vec<StarFit> {
        list.into_iter()
            .map(|mut f| {
                if at.iter().any(|s| (f.x - s.0).hypot(f.y - s.1) < 3.0) {
                    f.flags |= crate::star_measure::StarFlags::SATURATED;
                }
                f
            })
            .collect()
    }

    fn planes_of(stars: &[(f64, f64, f64)], truth: &[f64], seed: u64) -> Vec<Vec<f32>> {
        truth
            .iter()
            .enumerate()
            .map(|(k, &t)| {
                let f = moffat_star_field(FX_W, FX_H, stars, 4.2, 0.0005, seed + k as u64);
                f.iter().map(|&v| (v - 0.03) / t as f32).collect()
            })
            .collect()
    }

    /// Athenaeum issue #80: the frame's clipped stars, known by its one list, leave the scale of every plane alone, mono
    /// and colour, though every one of their peaks is far under the plane's maximum.
    #[test]
    fn a_frames_clipped_stars_do_not_move_the_scale_of_any_plane() {
        let [sky, shown, clipped] = clipped_field();
        for truth in [vec![1.25], vec![1.25, 1.5, 1.8]] {
            let run = |flag: bool| {
                let reference = planes_of(&sky, &vec![1.0; truth.len()], 21);
                run_pair(reference, planes_of(&shown, &truth, 31), &[], |fx| {
                    vec![if flag { flagged(fx.list, &clipped) } else { fx.list }]
                })
                .expect("the field normalizes")
                .channel_scales
            };
            for (k, ((off, on), want)) in run(false).into_iter().zip(run(true)).zip(&truth).enumerate() {
                assert!(off / want > 1.02, "premise: unflagged they move plane {k}: {off} for {want}");
                assert!((on / want - 1.0).abs() < 0.01, "plane {k}: scale {on}, truth {want}");
            }
        }
    }

    /// Task 14: the frame's one list seeds EVERY plane. A 3-plane frame whose planes carry different scales is handed
    /// the one list (a slice of one entry, as the pipeline's `.p0.athf` reader gives it); each plane must read entry
    /// 0 (`plane_fits`'s fallback) and recover its own scale. A plane that read nothing would be the too-few outcome.
    #[test]
    fn ln_seeds_come_from_the_frame_list_on_every_plane() {
        let truth = [1.25, 1.5, 1.8];
        let outcome = run_planes(&truth, |fx| vec![fx.list]).expect("every plane reads the frame's one list");
        assert_eq!(outcome.channel_scales.len(), 3);
        for (k, (&got, &want)) in outcome.channel_scales.iter().zip(&truth).enumerate() {
            assert!((got / want - 1.0).abs() < 0.015, "plane {k}: scale {got}, truth {want}");
        }
    }

    /// Task 14: the stored list is positions only; the one fit reads every flux afresh on the warped plane. Every
    /// stored value but the position and the flux ORDER is made wrong (flux and amplitude by one factor, the fitted
    /// widths and the exponent scrambled) and the scale is bit-for-bit the one of the honest list.
    #[test]
    fn ln_refits_with_the_one_fit() {
        let honest = run_planes(&[1.25], |fx| vec![fx.list]).expect("the honest list normalizes");
        let scrambled = run_planes(&[1.25], |fx| {
            vec![fx
                .list
                .into_iter()
                .map(|f| StarFit {
                    signal: f.signal * 7.0,
                    amplitude: f.amplitude * 7.0,
                    fwhm_x: f.fwhm_x * 3.0,
                    fwhm_y: f.fwhm_y * 0.5,
                    beta: 1.5,
                    background: 99.0,
                    ..f
                })
                .collect()]
        })
        .expect("a list with scrambled values normalizes");
        assert_eq!(honest.scale, scrambled.scale, "the stored values never reach the scale");
        assert!((honest.scale / 1.25 - 1.0).abs() < 0.015, "scale {}", honest.scale);
    }

    /// Task 14: a frame whose list holds fewer than `MIN_MATCHES` stars takes the too-few outcome at once, counting
    /// the stars it lists, and runs no fit. Four of the 19 stars lie off the canvas: had the early return not been
    /// there, the mapping would drop them and the call would report 15.
    #[test]
    fn a_frame_under_min_matches_takes_the_too_few_outcome() {
        let result = run_planes(&[1.25], |fx| {
            let mut list: Vec<StarFit> = fx.list.into_iter().take(15).collect();
            let off: Vec<StarFit> =
                list.iter().take(4).map(|f| StarFit { x: -50.0 - f.x, ..*f }).collect();
            list.extend(off);
            assert_eq!(list.len(), 19);
            vec![list]
        });
        match result {
            Err(LnError::TooFewMatches { matches }) => assert_eq!(matches, 19),
            other => panic!("expected the too-few outcome counting 19 listed stars, got {other:?}"),
        }
        // The same list with the minimum reached does not take it.
        let ok = run_planes(&[1.25], |fx| vec![fx.list]);
        assert!(ok.is_ok(), "{ok:?}");
    }

    /// Ruling Z2 where production sets it: `normalize_frame`'s sides carry the one fit's working-per-native factor,
    /// so the default selection's peak signal-to-noise cut (40) reads the one fit's working-unit intensities against
    /// the native noise in one unit system. A field of 40 bright stars (peak signal-to-noise 50 and up) and 20 faint
    /// ones (about 15) fits and selects at most the bright ones; with the factor left at 1.0 the cut would pass every star.
    #[test]
    fn normalize_frame_cuts_the_faint_stars_in_one_unit_system() {
        let stars: Vec<(f64, f64, f64)> = fixture_stars()
            .into_iter()
            .enumerate()
            .map(|(i, (x, y, a))| (x, y, if i % 3 == 0 { 0.03 } else { a.max(0.12) }))
            .collect();
        let (outcome, logs) = crate::test_support::capture_logs(|| run_field(&stars, &[1.25], |fx| vec![fx.list]));
        let outcome = outcome.expect("the field normalizes");
        let selected: usize = logs
            .split("ln_selected=")
            .nth(1)
            .and_then(|rest| rest.split(|c: char| !c.is_ascii_digit()).next())
            .and_then(|n| n.parse().ok())
            .unwrap_or_else(|| panic!("no ln_selected in the logs: {logs}"));
        // The walk names the stars the reference side's cut passes, so the faint ones are not even fitted. With the factor
        // left out all 60 would be.
        assert_eq!(outcome.matches, 40, "the 40 bright stars are fitted");
        assert!((scale::MIN_MATCHES..=40).contains(&selected), "{selected} selected");
    }

    /// The model version, and that the normalization hash folds it.
    #[test]
    fn ln_model_version_is_13() {
        assert_eq!(LN_MODEL_VERSION, 13);
        let subtree = crate::stacking::config::normalization_subtree(&crate::stacking::config::AlgorithmConfig::default());
        assert_eq!(subtree["lnModelVersion"], serde_json::json!(13));
    }

    /// Athenaeum issue #80 through `normalize_frame`, in legacy AND masked mode: with every reference star marked clipped no
    /// pair is left (the too-few outcome), and marks that meet no reference star change nothing.
    #[test]
    fn the_marks_of_the_references_frames_reach_the_selection_in_both_modes() {
        use crate::resample::Interpolation;
        use crate::stacking::integrate::{LnAperture, LnFluxEstimator, LnStarSelection};
        let run = |mode, clipped: &[(f64, f64)]| {
            masked_probe_try(
                Interpolation::Bilinear,
                512,
                0,
                mode,
                LnFluxEstimator::PsfSignal,
                LnAperture::Fwhm3,
                0.0,
                false,
                LnStarSelection::OFF,
                clipped,
            )
        };
        let every: Vec<(f64, f64)> = fixture_stars().iter().map(|s| (s.0, s.1)).collect();
        for mode in [LnOverlap::Legacy, LnOverlap::Masked] {
            let all = run(mode, &every);
            assert!(
                matches!(all, Err(LnError::TooFewMatches { .. } | LnError::CommonApertureShortfall { .. })),
                "{mode:?}: {:?}",
                all.map(|(o, _)| o.scale)
            );
            let (none, _) = run(mode, &[]).expect("no mark normalizes");
            let (far, _) = run(mode, &[(-90.0, 5.0), (f64::NAN, 1.0), (49.0, 53.0)]).expect("marks off every star normalize");
            assert_eq!(far.channel_scales, none.channel_scales, "{mode:?}");
        }
    }

    /// Athenaeum issue #80: a star clipped in one frame the reference is made of has lost light in the reference and in no
    /// other frame. That frame's list, mapped by its registration, takes it out of the pairs of every plane, mono and
    /// colour; without it the scale is wrong. A single frame's reference reads its own flags.
    #[test]
    fn a_star_clipped_in_one_frame_of_the_reference_does_not_move_the_scale() {
        use crate::geometry::{Linear, LinearKind, PixelMap};
        let [sky, shown, clipped] = clipped_field();
        // the clipping frame lies 7 px left and 3 px up of the reference's grid
        let (dx, dy) = (7.0, 3.0);
        let shift = PixelMap::linear(Linear { kind: LinearKind::Similarity, m: [[1.0, 0.0, dx], [0.0, 1.0, dy], [0.0, 0.0, 1.0]] })
            .expect("a shift inverts");
        let own = |v: &[(f64, f64, f64)]| v.iter().map(|&(x, y, a)| (x - dx, y - dy, a)).collect::<Vec<_>>();
        let member = moffat_star_field(FX_W, FX_H, &own(&shown), 4.2, 0.0005, 41);
        let member_list =
            crate::stacking::measure::measure_plane_detailed(&member, FX_W, FX_H, &MeasureOptions::for_test(200), None).fits;
        assert!(clipped_stars(&member_list, &shift).is_empty(), "no flag, no mark");
        let marks = clipped_stars(&flagged(member_list, &own(&clipped)), &shift);
        assert!(marks.len() >= 30, "{} marks", marks.len());
        for truth in [vec![1.25], vec![1.25, 1.5, 1.8]] {
            for members in [1usize, 2] {
                // the reference: that frame alone, or its mean with one that does not clip
                let reference: Vec<Vec<f32>> = (0..truth.len() as u64)
                    .map(|k| {
                        let a = moffat_star_field(FX_W, FX_H, &shown, 4.2, 0.0005, 51 + k);
                        if members == 1 {
                            return a;
                        }
                        let b = moffat_star_field(FX_W, FX_H, &sky, 4.2, 0.0005, 61 + k);
                        a.iter().zip(&b).map(|(a, b)| 0.5 * (a + b)).collect()
                    })
                    .collect();
                let run = |marks: &[(f64, f64)]| {
                    run_pair(reference.clone(), planes_of(&sky, &truth, 71), marks, |fx| vec![fx.list])
                        .expect("the field normalizes")
                        .channel_scales
                };
                for (k, ((off, on), want)) in run(&[]).into_iter().zip(run(&marks)).zip(&truth).enumerate() {
                    assert!(off / want < 0.985, "premise: unmarked they move plane {k}: {off} for {want}");
                    assert!((on / want - 1.0).abs() < 0.01, "{members} members, plane {k}: scale {on}, truth {want}");
                }
            }
        }
    }

    /// Bias guard (a): at full coverage Masked is a bit-exact no-op against
    /// Legacy, under the production warp kernel too.
    #[test]
    fn masked_ln_is_a_bit_exact_no_op_at_full_coverage() {
        use crate::resample::Interpolation;
        let bicubic = Interpolation::BicubicBSpline;
        let (lo, lg) = masked_probe(bicubic, 512, 0, LnOverlap::Legacy);
        let (mo, mg) = masked_probe(bicubic, 512, 0, LnOverlap::Masked);
        assert_eq!(lg, mg, "the sidecar grids must be identical");
        assert_eq!(lo.channel_scales, mo.channel_scales);
        assert_eq!(lo.matches, mo.matches);
    }

    /// Bias guard (b): under `BicubicBSpline` the half-covered Masked fit
    /// agrees with Legacy at full coverage to 0.3 %. Both sit ~2.7 % under
    /// 1.25 here: the fixture's reference is raw while the member is read
    /// through the smoothing B-spline kernel, a fixture asymmetry and not a
    /// property of masking.
    #[test]
    fn masked_ln_half_coverage_agrees_with_legacy_full_coverage_under_the_production_kernel() {
        use crate::resample::Interpolation;
        let bicubic = Interpolation::BicubicBSpline;
        let (full, _) = masked_probe(bicubic, 512, 0, LnOverlap::Legacy);
        let (half, _) = masked_probe(bicubic, 420, 100, LnOverlap::Masked);
        let rel = (half.scale - full.scale).abs() / full.scale;
        // Plan A Task 6b round 3 (ruling R9: the fit's start shape from the region's starting square; reported to the
        // controller): half 1.216295 / full 1.213104 (0.263 %) became half 1.217607 / full 1.213308 (0.354 %), both
        // nearer the true 1.25 — the half-covered path, on fewer stars, moved more. The bound 0.003 → 0.004; the LN
        // scale itself is Plan B's to re-baseline (PA-14, spec F-8).
        // Plan A Task 10 (F-5, STOP 4 ruling): each LN side now carries its own aperture correction; with 12
        // footprint qualifiers on the target the half/full ratio has sd 0.99 % over 30 noise seeds (RF7), so the
        // consistency bound 0.004 -> 0.030 (3 sigma). The truth assertions below pass on 30 of 30 seeds.
        assert!(
            rel < 0.030,
            "half {} vs full {}: {rel}",
            half.scale,
            full.scale
        );
        // Plan A Task 6b (round 4a): guard the present level against the true 1.25 too, not only the consistency.
        // The readings: t06a half 1.216921 (|d| 0.033079), full 1.216857 (|d| 0.033143), consistency 0.000053; at 6b
        // round 3 full moved 1.216857 -> 1.213308 (round 1's was 1.213104) and the consistency 0.000053 -> 0.003543
        // (half 1.217607). The
        // bounds are t06a's own half distance and the present full distance. The lab referee over 133 rows: F1, the
        // default, is unchanged (1.539 % -> 1.538 %); psfSel under auto beta moved 1.25 % -> 1.30 %. The level is
        // carried to Tasks 8/9 and Plan B (the LN scale re-baseline, PA-14, spec F-8).
        assert!(
            (half.scale - 1.25).abs() <= 0.0331,
            "half {} is further from 1.25 than t06a's",
            half.scale
        );
        assert!(
            (full.scale - 1.25).abs() <= 0.0370,
            "full {} is further from 1.25 than round 3's",
            full.scale
        );
    }

    /// The production masked scale path: the member's own measured fits seed
    /// the fit (`relative_scale_from_seeds_masked`), same tolerances.
    #[test]
    fn masked_ln_recovers_the_half_covered_scale_from_measured_seeds() {
        use crate::resample::Interpolation;
        let (outcome, grids) =
            masked_probe(Interpolation::Bilinear, 420, 100, LnOverlap::Masked);
        assert_eq!(outcome.ln_scale_source, "seeds");
        assert!(
            (outcome.scale - 1.25).abs() < 0.0125,
            "scale {}",
            outcome.scale
        );
        let g = &grids.channels[0];
        let stride = g.stride();
        let mut checked = 0usize;
        for j in 0..g.gh {
            for i in 0..g.gw {
                let x = i * stride;
                if !(148..372).contains(&x) {
                    continue;
                }
                let b = g.b[j * g.gw + i];
                assert!((b - 0.03).abs() < 0.002, "B node at x {x}: {b}");
                checked += 1;
            }
        }
        assert!(checked >= 40, "{checked} nodes");
    }

    /// Final review I-1: the two shortfall texts name the real cause and stay
    /// short.
    #[test]
    fn the_common_aperture_shortfall_text_names_the_aperture() {
        let a = LnError::CommonApertureShortfall {
            valid: 17,
            matched: 24,
            fwhm_known: true,
        }
        .to_string();
        assert_eq!(
            a,
            "local normalization: 17 of 24 matched stars fit the common aperture inside the frame (< 20); PSF signal may keep this frame"
        );
        let b = LnError::CommonApertureShortfall {
            valid: 0,
            matched: 24,
            fwhm_known: false,
        }
        .to_string();
        assert!(b.contains("no finite star FWHM among 24 matched stars"), "{b}");
        assert!(a.len() < 200 && b.len() < 200);
    }

    /// Final review recommendation 2: the masked (project-grid) path at a wide
    /// field (FWHM 10 px, F ~ 10: 6F-8F annuli of 60-80 px) and 420/100
    /// coverage. Seeds sit at least `LN_MASK_MARGIN_PX` (48) inside the
    /// overlap, so every circle is whole, while the 60-80 px annuli cross the
    /// overlap edge. The aperture's presence mask is the plain overlap (the
    /// strip outside it is 0.0-filled in masked mode and never read), and an
    /// annulus cut by one edge keeps more than half its pixels and counts; the
    /// scale must recover 1.25 from those pairs. A refusal by the half-annulus
    /// rule needs both overlap edges inside one annulus; this geometry refuses
    /// only the row at the image's top edge, so the test pins the reading of
    /// edge-crossing annuli, not a refusal.
    #[test]
    fn the_common_aperture_reads_annuli_crossing_the_overlap_edge_at_a_wide_fwhm() {
        use crate::resample::Interpolation;
        use crate::stacking::integrate::{LnAperture, LnFluxEstimator, LnStarSelection};
        let r = masked_probe_fwhm(
            Interpolation::Bilinear,
            420,
            100,
            LnOverlap::Masked,
            LnFluxEstimator::CommonAperture,
            LnAperture::Fwhm3,
            0.0,
            false,
            LnStarSelection::OFF,
            &[],
            10.0,
        );
        let (outcome, _) = r.expect("a wide-FWHM masked member normalizes");
        assert!(outcome.matches >= scale::MIN_MATCHES, "matches {}", outcome.matches);
        println!(
            "wide masked: scale {} matches {} samples {}",
            outcome.scale, outcome.matches, outcome.samples
        );
        assert!(
            (outcome.scale - 1.25).abs() < 0.0125,
            "scale {} at FWHM 10",
            outcome.scale
        );
    }

    /// F1 through `normalize_frame` (P-8): the masked member (reference
    /// covers x < 420, member x >= 100) and the Legacy full-coverage member
    /// both recover 1.25 under the common aperture within the bar of the
    /// PSF-signal measured-seeds sibling. The third case adds a sky ramp so
    /// the Legacy median fill differs from the local sky at the strip.
    #[test]
    fn the_common_aperture_recovers_the_scale_through_normalize_frame() {
        use crate::resample::Interpolation;
        use crate::stacking::integrate::{LnAperture, LnFluxEstimator};
        // (coverage, member start, mode, sky ramp). The ramp case: Legacy
        // fills the member's NaN strip with the plane's global median, which
        // is not the local sky there, so the circles and annuli that reach
        // the strip must be refused through the presence mask.
        for (cover, from, mode, ramp, nan_cores) in [
            (420usize, 100usize, LnOverlap::Masked, 0.0f32, false),
            (512, 0, LnOverlap::Legacy, 0.0, false),
            (512, 108, LnOverlap::Legacy, 0.03, false),
            // NaN cores on 55 % of the target's stars; only the pairs whose
            // circle is clean may remain. The Legacy case is the one that
            // discriminates a wrong presence mask (an all-present mask gives
            // 1.394). The Masked case cannot: the NaN pixel leaves the
            // overlap, so the 48 px erosion drops the star before any circle
            // is read; it is kept as a recovery pin. It covers more of the
            // field than (420, 100) so that MIN_MATCHES clean pairs remain.
            (500, 0, LnOverlap::Masked, 0.0, true),
            (512, 0, LnOverlap::Legacy, 0.0, true),
        ] {
            let (outcome, _) = masked_probe_with(
                Interpolation::Bilinear,
                cover,
                from,
                mode,
                LnFluxEstimator::CommonAperture,
                LnAperture::Fwhm3,
                ramp,
                nan_cores,
            );
            println!(
                "F1 {mode:?} {from} ramp {ramp} nan_cores {nan_cores} scale {}",
                outcome.scale
            );
            assert!(
                (outcome.scale - 1.25).abs() < 0.0125,
                "{mode:?} ramp {ramp} nan_cores {nan_cores}: scale {}",
                outcome.scale
            );
        }
    }
}
