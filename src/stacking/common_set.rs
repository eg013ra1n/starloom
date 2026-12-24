//! The frame-common star set (Plan D, D1; ruling PD-3; the one yardstick, spec 5.4): the stars that are unclipped and
//! measurable in (almost) every included, aligned member of one group, and each member's flux over exactly those stars.
//!
//! One set per FRAME of a group: an OSC frame has one star list (its mosaic's green sites), shared by its three
//! channels, so the group has one set, not one per plane. Why a set: a frame's PSF-family weight reads its total
//! starlight (`TFlux`, `TMeanFlux`). That total follows the seeing: clipped stars carry most of it and are extrapolated
//! from their wings, and stars stop clipping as the seeing softens. The flux of the SAME unclipped stars in every frame
//! follows the sky's transparency only. The anchor's isolation test reads the fits of its `.athf`, so a star whose fit was
//! refused is not in it. [`candidates`] also reads `StarFlags::BLEND_NEIGHBOUR` (PD-36, a kept fit beside a star refused
//! as a blend) as "not isolated", but nothing sets that mark any more, so a refused blend does not count here (Athenaeum
//! issue #56).
//!
//! Pure logic, no I/O and no weights. The caller (`pipeline/weights.rs::reweigh`, and Athenaeum's run) reads one member's
//! `.athf` fits at a time and hands the module its [`MemberFrame`]. The flux the ratios read is the list's `signal`: the
//! model flux times the applied aperture correction `c` (rustafits' `StarFit::signal`), the one flux every other reader of
//! the list has. A fit is eligible when the stored flags say it is a VOTER (spec 4.5: not clipped, not faint, `beta` free
//! and so on; an extended voter is a voter, R6-REVERT) with a finite positive `signal` and `area`; the anchor's candidates
//! are its voters of weight 1 (every voter of a whole list, the block's voters of a list that is not whole, chosen by the
//! stored flags and never by testing a weight; F2 #8).
//!
//! Steps, in order:
//! 1. [`pick_anchor`]: one member per group, picked without any weight (PD-1).
//! 2. [`candidates`]: the anchor's isolated, unflagged, bright-enough voters, mapped into group coordinates.
//! 3. [`match_member`]: per member, which candidate has a unique, usable fit (through that member's own map).
//! 4. [`common_flux`]: the set (usable in at least [`COMMON_MIN_PRESENCE`] of the members) and every member's paired
//!    flux ratio to the anchor over the stars it has.

use crate::geometry::{KdTree2, PixelMap};
use crate::stacking::measure::ADU_SCALE;
use crate::star_measure::photometry::{
    CORRECTION_ISOLATION_PER_FIELD_FWHM, CORRECTION_MIN_SNR,
};
use crate::star_measure::StarFit;

/// The floor of the match radius, px: the rustafits item `photometry::POINT_SOURCE_MATCH_PX` (1.5) the one yardstick
/// removed with the point-source screen it served; the common set's own match keeps its rule (spec §5.4), so the value
/// lives here now.
const POINT_SOURCE_MATCH_PX: f64 = 1.5;
/// The match radius's growth with the field FWHM (`max(POINT_SOURCE_MATCH_PX, this x max(F_anchor, F_member))`): the
/// removed `photometry::POINT_SOURCE_MATCH_PER_FIELD_FWHM` (0.5), kept here as above.
const POINT_SOURCE_MATCH_PER_FIELD_FWHM: f64 = 0.5;

/// Fewer common stars than this: the group has no common flux (PD-3, PD-6).
pub const COMMON_MIN_STARS: usize = 20;
/// A star joins the set when it is usable in at least this share of the included, aligned members (PD-3).
pub const COMMON_MIN_PRESENCE: f64 = 0.9;
/// A set under this share of the anchor's candidates is logged (PD-39, PD-44): candidates enter group coordinates through
/// the anchor's one registration map ([`candidates`]), so a map that is off by more than the match radius over part of the
/// frame removes those stars from every member at once. A wrong half-frame map halves whatever the group reads: runB mono L
/// read 0.54 on a wrong anchor map and 0.96 on the repaired one. The correct maps read 0.669 (hc11 L: five nights, FWHM
/// 5.6 to 9.2 px), 0.784 (runB OSC p0) and 0.775 (s204 OSC p0; the beta-floor plane's faint set), all from DF's ln-truth
/// final (2026-11-02). So 0.8 was a seeing-spread detector (it fired on 3 of 10 correct group-planes) and 0.6 sits between
/// the two readings. A map error that removes under 40 % of the candidates is silent here. When any member of the group
/// binds, the candidates are the anchor's block ([`candidates`]) and so is this share's denominator (spec 5.4).
pub const COMMON_WARN_SHARE: f64 = 0.6;

/// Whether a set of `stars` out of `candidates` is under [`COMMON_WARN_SHARE`] of them (PD-39). A caller with no
/// candidate has no set to judge.
pub fn set_is_small_against_candidates(stars: usize, candidates: usize) -> bool {
    candidates > 0 && (stars as f64) < COMMON_WARN_SHARE * candidates as f64
}

/// One member frame, as the module reads it. Nothing is owned: the caller keeps one member's fits resident at a time.
#[derive(Debug, Clone, Copy)]
pub struct MemberFrame<'a> {
    /// The frame's accepted fits, as `.athf` stores them (`signal` in the module's ADU units, `area` in px²).
    pub fits: &'a [StarFit],
    /// The member's registration map, frame pixel to group pixel (`PixelMap::forward_exact`; no grid is built).
    pub map: &'a PixelMap,
    /// The frame's star FWHM, px (`ChannelMeasurement::fwhm_px`, the frame figure). A frame that is not measured has none
    /// and is no member: the caller leaves it out of the group.
    pub fwhm_px: f64,
    /// The list's own noise σ_N in native units (`ChannelMeasurement::list_noise`: the green sites' for an OSC frame).
    pub noise: f64,
    /// `aperture_correction_group` of a frame at floor (i), else 1: the fits' `signal` of such a frame carries no `c`,
    /// and `take_group_c` scales the frame's totals by this (PD-3).
    pub c_stand_in: f64,
    /// The frame's list is whole (`ChannelMeasurement::whole`, the `.athf`'s stored flag): every weight is 1.
    pub whole: bool,
}

/// One of the anchor's candidate stars: group coordinates, native flux units. `signal` and `mean` are the model flux
/// times the applied `c` (and its mean over the FWTM area) with the stand-in `c` applied: the scale of the anchor's
/// whole-set sums.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Candidate {
    /// Column in the group's pixel grid, in pixels (0-based, integer values at pixel centres).
    pub x: f64,
    /// Row in the group's pixel grid, in pixels.
    pub y: f64,
    /// The star's `signal` with the stand-in `c`, in normalized units (summed over the star).
    pub signal: f64,
    /// `signal` divided by the star's FWTM area: the mean flux per pixel, in normalized units.
    pub mean: f64,
    /// The anchor's field FWHM, px: the match radius of every member reads it ([`match_member`]).
    pub anchor_fwhm_px: f64,
}

/// A candidate's fit in one member: native flux units, the member's stand-in `c` applied.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Usable {
    /// The member's `signal` for the candidate with the stand-in `c` applied, in normalized units.
    pub signal: f64,
    /// `signal` divided by the star's FWTM area: the mean flux per pixel, in normalized units.
    pub mean: f64,
}

/// One member's flux over the common set, native units: `tflux` and `tmean_flux` are the paired ratio to the anchor (of
/// `signal`, resp. `signal / area`) times the anchor's whole-set sums, `paired` is how many set stars the member has.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CommonFlux {
    /// The member's total flux over the common set, in normalized units.
    pub tflux: f64,
    /// The member's total of the per-pixel mean flux over the common set, in normalized units.
    pub tmean_flux: f64,
    /// How many of the set's stars the member has (a count of stars).
    pub paired: usize,
}

/// What the common-set step found for one group: the set and every member's flux over it, or the reason there is none.
#[derive(Debug, Clone, PartialEq)]
pub enum CommonOutcome {
    /// `positions` are the set's stars in group coordinates; `per_member` is in the order of `usable`.
    Measured {
        /// The set's stars as (column, row) in the group's pixel grid, in pixels.
        positions: Vec<(f64, f64)>,
        /// Each member's flux over the set, in the order of the `usable` argument.
        per_member: Vec<CommonFlux>,
    },
    /// Fewer than [`COMMON_MIN_STARS`] stars are common: no common flux for this group.
    TooFewStars {
        /// How many stars were common (a count, under [`COMMON_MIN_STARS`]).
        stars: usize
    },
    /// The match table does not fit the candidates or the anchor: a wiring bug of the caller, never a property of the
    /// sky. A caller must not read it as "under 20 stars" (PD-6's fallback reason).
    MalformedTable,
}

/// The group's anchor: among the members whose weighted unsaturated-star count (`ChannelMeasurement::stars_unsaturated`,
/// a Horvitz-Thompson sum) is at least the group median, the one with the lowest FWHM (ties: the lower `frame_id`). A
/// member with no FWHM (not measured) or none above zero is never the anchor, and never the sharpest. Returns its index,
/// `None` when no member qualifies (no member, a length mismatch, or no finite positive FWHM among the members at or
/// above the median).
pub fn pick_anchor(fwhm_px: &[Option<f64>], unsaturated: &[f64], frame_ids: &[i64]) -> Option<usize> {
    let n = fwhm_px.len();
    if unsaturated.len() != n || frame_ids.len() != n {
        tracing::error!(
            members = n,
            unsaturated = unsaturated.len(),
            frame_ids = frame_ids.len(),
            "common set: anchor inputs differ in length"
        );
        return None;
    }
    if n == 0 {
        return None;
    }
    let mut sorted = unsaturated.to_vec();
    sorted.sort_unstable_by(f64::total_cmp);
    let median = if n % 2 == 1 {
        sorted[n / 2]
    } else {
        (sorted[n / 2 - 1] + sorted[n / 2]) / 2.0
    };
    let fwhm = |i: usize| fwhm_px[i].filter(|f| f.is_finite() && *f > 0.0);
    (0..n)
        .filter(|&i| unsaturated[i] >= median && fwhm(i).is_some())
        .min_by(|&a, &b| {
            fwhm(a)
                .unwrap_or(f64::INFINITY)
                .total_cmp(&fwhm(b).unwrap_or(f64::INFINITY))
                .then(frame_ids[a].cmp(&frame_ids[b]))
        })
}

/// `c_stand_in` as a factor: a non-finite or non-positive value (never produced by `aperture_correction_group`) reads as 1.
fn c_factor(c: f64) -> f64 {
    if c.is_finite() && c > 0.0 {
        c
    } else {
        tracing::warn!(c_stand_in = c, "common set: unusable c stand-in read as 1");
        1.0
    }
}

/// A fit the set may read the flux of: a voter by the stored flags (an extended voter included; a voter is never clipped,
/// R6-REVERT) with a finite positive `signal` and `area`.
fn flux_fit(f: &StarFit) -> bool {
    f.flags.voter() && f.signal.is_finite() && f.signal > 0.0 && f.area.is_finite() && f.area > 0.0
}

/// The anchor's candidate stars in group coordinates: a `flux_fit` of weight 1 by the stored flags (every voter of a
/// whole list; the voters carrying `StarFlags::BLOCK` when the list is not whole or when `group_binds`, so like is
/// compared with like: an unbound anchor counts all its voters, a bound member holds only its block at weight 1, spec
/// 5.4), no other anchor fit (of any flag) within [`CORRECTION_ISOLATION_PER_FIELD_FWHM`] x the frame's `fwhm_px`, no
/// [`crate::star_measure::StarFlags::BLEND_NEIGHBOUR`] mark (a fit the blend refusal removed from the list lay within that
/// same radius, and Measure set the mark from the same width, PD-36), and the background-limited aperture SNR
/// `signal / (noise * sqrt(area))` at least [`CORRECTION_MIN_SNR`]. `group_binds` is "any member of the group is not
/// whole". Candidates keep the anchor's fit order.
pub fn candidates(anchor: &MemberFrame<'_>, group_binds: bool) -> Vec<Candidate> {
    let f = anchor.fwhm_px;
    if !(f.is_finite() && f > 0.0) || !(anchor.noise.is_finite() && anchor.noise > 0.0) {
        return Vec::new();
    }
    let c = c_factor(anchor.c_stand_in);
    let block_only = group_binds || !anchor.whole;
    // Isolation reads every fit with a position, flagged or not: a clipped neighbour contaminates a star's wings.
    let mut at: Vec<usize> = Vec::with_capacity(anchor.fits.len());
    let mut pts: Vec<(f64, f64)> = Vec::with_capacity(anchor.fits.len());
    for (i, fit) in anchor.fits.iter().enumerate() {
        if fit.x.is_finite() && fit.y.is_finite() {
            at.push(i);
            pts.push((fit.x, fit.y));
        }
    }
    let tree = KdTree2::build(&pts);
    let isolation = CORRECTION_ISOLATION_PER_FIELD_FWHM * f;
    let adu = ADU_SCALE as f64;
    let mut out = Vec::new();
    for (k, &i) in at.iter().enumerate() {
        let fit = &anchor.fits[i];
        if !flux_fit(fit) || (block_only && !fit.flags.block()) {
            continue;
        }
        let signal = fit.signal / adu;
        if signal / (anchor.noise * fit.area.sqrt()) < CORRECTION_MIN_SNR {
            continue;
        }
        // The fit itself is always within the radius: isolated means it is the only one. A fit the blend refusal removed
        // from the list (so from this tree) counts as another one: Measure marked its neighbours (Plan D D3, PD-36).
        if tree.within(pts[k].0, pts[k].1, isolation).len() != 1 || fit.flags.blend_neighbour() {
            continue;
        }
        let (x, y) = anchor.map.forward_exact(fit.x, fit.y);
        if !(x.is_finite() && y.is_finite()) {
            continue;
        }
        out.push(Candidate {
            x,
            y,
            signal: signal * c,
            mean: signal / fit.area * c,
            anchor_fwhm_px: f,
        });
    }
    out
}

/// For each candidate, the member's fit if there is exactly one within the match radius in group coordinates (two
/// within the radius leave the candidate unmatched in this member) and it is a `flux_fit` of weight 1 by the stored
/// flags: every voter of a whole list, the voters carrying [`crate::star_measure::StarFlags::BLOCK`] when the member's list is not whole (a rest
/// fit of a bound member has weight R / visited and is not matched; spec 5.2 and 5.4, S3's proxy matched weight-1 voters
/// alone), with a finite positive `signal` and `area`.
/// The radius is `max(POINT_SOURCE_MATCH_PX, POINT_SOURCE_MATCH_PER_FIELD_FWHM x max(F_anchor, F_member))`. Every member fit
/// with a position counts for the uniqueness, clipped or extended ones too.
pub fn match_member(cands: &[Candidate], member: &MemberFrame<'_>) -> Vec<Option<Usable>> {
    let mut out = vec![None; cands.len()];
    if cands.is_empty() {
        return out;
    }
    let c = c_factor(member.c_stand_in);
    let adu = ADU_SCALE as f64;
    let mut at: Vec<usize> = Vec::with_capacity(member.fits.len());
    let mut pts: Vec<(f64, f64)> = Vec::with_capacity(member.fits.len());
    for (i, fit) in member.fits.iter().enumerate() {
        if !(fit.x.is_finite() && fit.y.is_finite()) {
            continue;
        }
        let (gx, gy) = member.map.forward_exact(fit.x, fit.y);
        if gx.is_finite() && gy.is_finite() {
            at.push(i);
            pts.push((gx, gy));
        }
    }
    let tree = KdTree2::build(&pts);
    for (slot, cand) in out.iter_mut().zip(cands) {
        let radius = POINT_SOURCE_MATCH_PX
            .max(POINT_SOURCE_MATCH_PER_FIELD_FWHM * cand.anchor_fwhm_px.max(member.fwhm_px));
        let hits = tree.within(cand.x, cand.y, radius);
        if hits.len() != 1 {
            continue;
        }
        let fit = &member.fits[at[hits[0].0]];
        if flux_fit(fit) && (member.whole || fit.flags.block()) {
            let signal = fit.signal / adu;
            *slot = Some(Usable {
                signal: signal * c,
                mean: signal / fit.area * c,
            });
        }
    }
    out
}

/// The common set and every member's flux over it. `usable[k]` is member k's [`match_member`] result (the anchor
/// included, in member order), `anchor` the anchor's index in that order.
///
/// A candidate joins the set when it is usable (a matched fit) in at least [`COMMON_MIN_PRESENCE`] of the members; fewer
/// than [`COMMON_MIN_STARS`] such stars leave no common flux ([`CommonOutcome::TooFewStars`]). Member f's flux is the paired
/// ratio to the anchor over the set stars f has (`r_f` for `signal`, `q_f` for the mean flux), times the anchor's sums over
/// the whole set (the scale the master's PSF SNR is read on), so a frame that lost a third of its stars to cloud still
/// weighs by its transparency, not by the stars it lost. A member with no paired star reads 0 with no star paired. The anchor's own entry is the anchor's sums, exactly.
///
/// A table that does not fit (`usable` rows not as long as `cands`, or `anchor` past the table) is a wiring bug of the
/// caller: an `error!`, a `debug_assert!`, and [`CommonOutcome::MalformedTable`] in a release build.
pub fn common_flux(
    cands: &[Candidate],
    usable: &[Vec<Option<Usable>>],
    anchor: usize,
) -> CommonOutcome {
    if anchor >= usable.len() || usable.iter().any(|u| u.len() != cands.len()) {
        tracing::error!(
            candidates = cands.len(),
            members = usable.len(),
            anchor,
            "common set: the match table does not fit the candidates or the anchor"
        );
        debug_assert!(
            false,
            "common set: the match table does not fit the candidates or the anchor"
        );
        return CommonOutcome::MalformedTable;
    }
    let members = usable.len() as f64;
    let set: Vec<usize> = (0..cands.len())
        .filter(|&j| {
            let present = usable.iter().filter(|u| u[j].is_some()).count();
            present as f64 / members >= COMMON_MIN_PRESENCE
        })
        .collect();
    if set.len() < COMMON_MIN_STARS {
        return CommonOutcome::TooFewStars { stars: set.len() };
    }
    let anchor_signal: f64 = set.iter().map(|&j| cands[j].signal).sum();
    let anchor_mean: f64 = set.iter().map(|&j| cands[j].mean).sum();
    let per_member = usable
        .iter()
        .enumerate()
        .map(|(k, u)| {
            if k == anchor {
                return CommonFlux {
                    tflux: anchor_signal,
                    tmean_flux: anchor_mean,
                    paired: set.len(),
                };
            }
            let (mut sig, mut sig_a, mut mean, mut mean_a, mut paired) =
                (0.0, 0.0, 0.0, 0.0, 0usize);
            for &j in &set {
                if let Some(f) = u[j] {
                    sig += f.signal;
                    sig_a += cands[j].signal;
                    mean += f.mean;
                    mean_a += cands[j].mean;
                    paired += 1;
                }
            }
            if paired == 0 {
                return CommonFlux {
                    tflux: 0.0,
                    tmean_flux: 0.0,
                    paired: 0,
                };
            }
            CommonFlux {
                tflux: sig / sig_a * anchor_signal,
                tmean_flux: mean / mean_a * anchor_mean,
                paired,
            }
        })
        .collect();
    CommonOutcome::Measured {
        positions: set.iter().map(|&j| (cands[j].x, cands[j].y)).collect(),
        per_member,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::{DistortionModel, Linear, LinearKind, ThinPlateSpline};
    use crate::star_measure::StarFlags;

    /// R6-REVERT (Task 13, ruling f of 11a): the set's candidates are the weight-1 voters by the stored flags; an extended
    /// voter is a voter and is in, a clipped or any other non-voter is out, and a fit's flux needs a finite positive `signal`.
    #[test]
    fn an_extended_voter_in_the_common_set_is_decided_by_a_test() {
        let f = 3.0;
        let area = AREA_PER_FWHM2 * f * f;
        let bright = 500.0 * NOISE * area.sqrt();
        let fits = vec![
            fit_at(100.0, 100.0, bright, area, f, V),
            fit_at(300.0, 100.0, bright, area, f, V | StarFlags::EXTENDED), // an extended voter: in
            fit_at(500.0, 100.0, bright, area, f, V | StarFlags::EXTENDED | StarFlags::SIBLING_POINT),
            fit_at(700.0, 100.0, bright, area, f, StarFlags::EXTENDED), // extended and no voter: out
            fit_at(900.0, 100.0, bright, area, f, StarFlags::SATURATED), // clipped: out
            fit_at(1100.0, 100.0, bright, area, f, StarFlags::BLOCK), // accepted, no vote: out
            // a clipped star fitted apart carries BLOCK since Athenaeum #37 (registration reads it) and never votes: out
            fit_at(1300.0, 100.0, bright, area, f, StarFlags::SATURATED | StarFlags::BLOCK),
        ];
        let map = identity();
        let xs: Vec<f64> = candidates(&plane(&fits, &map, f), false).iter().map(|c| c.x).collect();
        assert_eq!(xs, vec![100.0, 300.0, 500.0]);
        // The member side reads the same rule.
        let cands = candidates(&plane(&fits, &map, f), false);
        let got = match_member(&cands, &plane(&fits, &map, f));
        assert!(got.iter().all(Option::is_some));
        // a list that is not whole reads BLOCK voters only: the flagged fit with BLOCK is still no candidate, and no
        // candidate matches it (a candidate sitting at its position gets no usable fit)
        let mut block_fits = fits.clone();
        // (`V` carries BLOCK: the two extended voters become rest fits)
        block_fits[1].flags = StarFlags::VOTER | StarFlags::EXTENDED;
        block_fits[2].flags = StarFlags::VOTER | StarFlags::EXTENDED | StarFlags::SIBLING_POINT;
        let bound = MemberFrame { whole: false, ..plane(&block_fits, &map, f) };
        let bound_xs: Vec<f64> = candidates(&bound, false).iter().map(|c| c.x).collect();
        assert_eq!(bound_xs, vec![100.0], "a bound anchor offers its BLOCK voters, not a BLOCK fit that does not vote");
        let at_flagged = vec![Candidate { x: 1300.0, y: 100.0, signal: 1.0, mean: 1.0, anchor_fwhm_px: f }];
        assert!(match_member(&at_flagged, &bound).iter().all(Option::is_none), "a BLOCK fit that does not vote is not matched");
    }

    /// Task 13 (spec 5.4, S3): a whole anchor offers every voter; once any member of the group binds, the candidates are the
    /// anchor's block (the voters carrying `BLOCK`), and a list that is not whole offers its block alone whatever the group.
    #[test]
    fn a_bound_member_makes_the_common_set_use_the_anchors_block() {
        let f = 3.0;
        let area = AREA_PER_FWHM2 * f * f;
        let bright = 500.0 * NOISE * area.sqrt();
        let map = identity();
        let voter = StarFlags::VOTER;
        // Four voters; the two brightest carry the block bit (a list's block is its brightest voters).
        let fits = vec![
            fit_at(100.0, 100.0, bright, area, f, voter | StarFlags::BLOCK),
            fit_at(300.0, 100.0, bright, area, f, voter | StarFlags::BLOCK),
            fit_at(500.0, 100.0, bright, area, f, voter),
            fit_at(700.0, 100.0, bright, area, f, voter),
        ];
        let xs = |frame: &MemberFrame<'_>, binds: bool| candidates(frame, binds).iter().map(|c| c.x).collect::<Vec<f64>>();
        let whole = plane(&fits, &map, f);
        assert_eq!(xs(&whole, false), vec![100.0, 300.0, 500.0, 700.0], "an unbound group reads every voter of a whole anchor");
        assert_eq!(xs(&whole, true), vec![100.0, 300.0], "a bound member in the group: the anchor's block");
        let bound = MemberFrame { whole: false, ..plane(&fits, &map, f) };
        assert_eq!(xs(&bound, false), vec![100.0, 300.0], "a bound anchor offers its block");
        // The warning share's denominator is the candidates read, so the block's count when the group binds.
        assert!(!set_is_small_against_candidates(2, xs(&whole, true).len()));
        assert!(set_is_small_against_candidates(2, xs(&whole, false).len()));
    }

    /// Task 13x (review r1 finding 1; spec 5.2 / 5.4): the set reads weight-1 voters only. A member that is not whole holds
    /// its block at weight 1; its rest fits (a voter without `BLOCK`, weight R / visited) are not matched.
    /// Ten members, the anchor with 30 isolated candidates; star 30 (index 29) is a rest fit in members 1 and 2: it is
    /// present in 8 of 10 (0.8 < 0.9) and leaves the set, which holds 29 stars.
    #[test]
    fn a_rest_fit_of_a_bound_member_is_not_a_weight_one_voter() {
        let world = sky(30, 21);
        let rest = StarFlags::VOTER;
        let mut fits: Vec<Vec<StarFit>> = (0..10).map(|_| fits_of(&world, &Shot::new(1.0, 3.0))).collect();
        for k in [1, 2] {
            fits[k][29].flags = rest;
        }
        let map = identity();
        let frames: Vec<MemberFrame<'_>> = fits
            .iter()
            .enumerate()
            .map(|(k, f)| MemberFrame { whole: !(k == 1 || k == 2), ..plane(f, &map, 3.0) })
            .collect();
        let cands = candidates(&frames[0], true);
        assert_eq!(cands.len(), 30);
        let usable: Vec<_> = frames.iter().map(|m| match_member(&cands, m)).collect();
        assert!(usable[1][29].is_none() && usable[2][29].is_none(), "a rest fit is not matched");
        assert!(usable[3][29].is_some());
        let out = common_flux(&cands, &usable, 0);
        let (positions, per) = measured(&out);
        assert_eq!(positions.len(), 29, "star 30 is present in 8 of 10 members: out of the set");
        assert_eq!(per[0].paired, 29);
        assert_eq!(per[1].paired, 29);
        // The anchor's sums are those of the 29-star set.
        let expect: f64 = cands[..29].iter().map(|c| c.signal).sum();
        assert_eq!(per[0].tflux.to_bits(), expect.to_bits());
    }

    /// Task 13x (review r1 finding 1): a rest fit in ONE member leaves the set as it is (9 of 10 = 0.9) but that member
    /// does not pair the star: its `paired` is one short and its ratio reads the other 29 stars.
    #[test]
    fn a_rest_fit_in_one_member_is_not_paired_there() {
        let world = sky(30, 22);
        let mut fits: Vec<Vec<StarFit>> = (0..10).map(|_| fits_of(&world, &Shot::new(1.0, 3.0))).collect();
        fits[1][29].flags = StarFlags::VOTER;
        // A whole member's voter without the block bit is still a weight-1 voter and is matched.
        fits[2][28].flags = StarFlags::VOTER;
        let map = identity();
        let frames: Vec<MemberFrame<'_>> = fits
            .iter()
            .enumerate()
            .map(|(k, f)| MemberFrame { whole: k != 1, ..plane(f, &map, 3.0) })
            .collect();
        let cands = candidates(&frames[0], true);
        let usable: Vec<_> = frames.iter().map(|m| match_member(&cands, m)).collect();
        let out = common_flux(&cands, &usable, 0);
        let (positions, per) = measured(&out);
        assert_eq!(positions.len(), 30);
        assert_eq!(per[1].paired, 29);
        assert_eq!(per[2].paired, 30, "a whole list's voter is a weight-1 voter whatever its block bit");
        assert_eq!(per[3].paired, 30);
    }

    /// Task 13x (review r1 finding 4): whole lists of unextended voter fits give d2's common flux bit for bit. d2's
    /// arithmetic: the set is the stars usable in 90 % of the members, a member's flux is its paired ratio to the anchor
    /// times the anchor's whole-set sums.
    #[test]
    fn whole_lists_of_voters_read_what_d2_read_bit_for_bit() {
        let world = sky(120, 23);
        let t = [1.0, 0.9, 0.8, 1.1, 0.95, 0.7, 1.0, 0.85, 1.05, 0.9];
        let mut members: Vec<_> = t
            .iter()
            .enumerate()
            .map(|(k, &t)| {
                let shot = Shot { clip: 30.0, seed: 70 + k as u64, ..Shot::new(t, 2.5 + 0.1 * k as f64) };
                (fits_of(&world, &shot), shot.fwhm, 1.0)
            })
            .collect();
        // Two stars the anchor has are unusable in two members (8 of 10: out); one in one member (9 of 10: in).
        members[3].0[10].flags = StarFlags::SATURATED;
        members[6].0[10].flags = StarFlags::SATURATED;
        members[4].0[11].flags = StarFlags::SATURATED;
        let (cands, _usable, out) = run(&members, 0);
        let (positions, per) = measured(&out);
        // d2, written out from its definition over the fits themselves (no match step: member fit j is star j).
        let is_v = |k: usize, j: usize| members[k].0[j].flags == V;
        let anchor_stars: Vec<usize> = (0..world.len()).filter(|&j| is_v(0, j)).collect();
        assert_eq!(cands.len(), anchor_stars.len());
        let set: Vec<usize> = anchor_stars
            .iter()
            .copied()
            .filter(|&j| (0..10).filter(|&k| is_v(k, j)).count() as f64 / 10.0 >= 0.9)
            .collect();
        assert_eq!(positions.len(), set.len());
        let sig = |k: usize, j: usize| members[k].0[j].signal / ADU;
        let mean = |k: usize, j: usize| members[k].0[j].signal / ADU / members[k].0[j].area;
        let a_sig: f64 = set.iter().map(|&j| sig(0, j)).sum();
        let a_mean: f64 = set.iter().map(|&j| mean(0, j)).sum();
        assert_eq!(per[0].tflux.to_bits(), a_sig.to_bits());
        assert_eq!(per[0].tmean_flux.to_bits(), a_mean.to_bits());
        for k in 1..10 {
            let (mut s, mut sa, mut m, mut ma) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
            for &j in set.iter().filter(|&&j| is_v(k, j)) {
                s += sig(k, j);
                sa += sig(0, j);
                m += mean(k, j);
                ma += mean(0, j);
            }
            assert_eq!(per[k].tflux.to_bits(), (s / sa * a_sig).to_bits(), "member {k}");
            assert_eq!(per[k].tmean_flux.to_bits(), (m / ma * a_mean).to_bits(), "member {k}");
        }
        assert!(set.len() < cands.len(), "the scenario drops a star");
    }

    /// Athenaeum issue #58: the set and its fluxes read the list's `signal`, never a fit's aperture sum. A group whose sums are
    /// scaled, missing or negative gives the candidates, the matches and the outcome of the same group with every sum at the
    /// model's signal.
    #[test]
    fn a_common_set_never_reads_the_aperture_sum() {
        let world = sky(120, 23);
        let t = [1.0, 0.9, 0.8, 1.1, 0.95, 0.7, 1.0, 0.85, 1.05, 0.9];
        let members: Vec<_> = t
            .iter()
            .enumerate()
            .map(|(k, &t)| {
                let shot = Shot { clip: 30.0, seed: 70 + k as u64, ..Shot::new(t, 2.5 + 0.1 * k as f64) };
                (fits_of(&world, &shot), shot.fwhm, if k == 0 { 1.25 } else { 1.0 })
            })
            .collect();
        let mut twin = members.clone();
        for f in &mut twin[0].0 {
            f.ap_sum *= 0.8;
        }
        twin[0].0[12].ap_sum = f64::NAN;
        for f in &mut twin[3].0 {
            f.ap_sum = -1.0;
        }
        twin[6].0[20].ap_sum = f64::NAN;
        let (cands, usable, out) = run(&members, 0);
        assert!([(0, 12), (3, 12), (6, 20)].iter().all(|&(k, j)| members[k].0[j].flags == V), "the stars touched are voters");
        assert!(measured(&out).0.len() >= COMMON_MIN_STARS);
        assert_eq!(run(&twin, 0), (cands, usable, out));
    }

    const W: f64 = 2000.0;
    const H: f64 = 1500.0;
    const NOISE: f64 = 1e-3;
    /// `area = AREA_PER_FWHM2 · FWHM²`.
    const AREA_PER_FWHM2: f64 = 7.0;
    const ADU: f64 = ADU_SCALE as f64;
    /// An ordinary fit of a whole list: a voter, in the block.
    const V: StarFlags = StarFlags(32 | 64);

    struct SplitMix(u64);

    impl SplitMix {
        fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }

        /// Uniform in `[0, 1)`.
        fn unit(&mut self) -> f64 {
            (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
        }
    }

    /// One star of the synthetic sky: group coordinates and native flux.
    #[derive(Clone, Copy)]
    struct Star {
        x: f64,
        y: f64,
        flux: f64,
    }

    /// `n` stars on a jittered 20 × 15 lattice (cells of 100 px, jitter ±25 px: at least 50 px apart, far outside 6 F
    /// for every FWHM here), fluxes log-uniform over ×1000.
    fn sky(n: usize, seed: u64) -> Vec<Star> {
        let mut rng = SplitMix(seed);
        (0..n)
            .map(|i| {
                let (cx, cy) = ((i % 20) as f64, (i / 20) as f64);
                Star {
                    x: (cx + 0.5) * 100.0 + (rng.unit() - 0.5) * 50.0,
                    y: (cy + 0.5) * 100.0 + (rng.unit() - 0.5) * 50.0,
                    flux: 10f64.powf(3.0 * rng.unit()),
                }
            })
            .collect()
    }

    /// An exposure of the sky: transparency, field FWHM, the peak level above which a star clips, the position jitter
    /// (px) of the fitter and the seed of that jitter.
    #[derive(Clone, Copy)]
    struct Shot {
        t: f64,
        fwhm: f64,
        clip: f64,
        jitter: f64,
        seed: u64,
    }

    impl Shot {
        fn new(t: f64, fwhm: f64) -> Shot {
            Shot {
                t,
                fwhm,
                clip: f64::INFINITY,
                jitter: 0.0,
                seed: 1,
            }
        }
        fn area(&self) -> f64 {
            AREA_PER_FWHM2 * self.fwhm * self.fwhm
        }
    }

    fn fit_at(
        x: f64,
        y: f64,
        signal_native: f64,
        area: f64,
        fwhm: f64,
        flags: StarFlags,
    ) -> StarFit {
        StarFit {
            x,
            y,
            background: 0.0,
            amplitude: 1.0,
            fwhm_x: fwhm,
            fwhm_y: fwhm,
            fwtm_x: fwhm * 1.8,
            fwtm_y: fwhm * 1.8,
            theta: 0.0,
            beta: 3.0,
            residual: 0.02,
            signal: signal_native * ADU,
            area,
            peak5: f64::NAN,
            sky_ring: f64::NAN,
            sky_ring_sigma: f64::NAN,
            sky_ring_n: 0,
            // A fixture without an opinion on the aperture sum: it is the model's signal (c = 1).
            ap_sum: signal_native * ADU,
            snr: f64::NAN,
            hfr: f64::NAN,
            flags,
            fwhm_eff: None,
            pre_snr: None,
            sigma_d: None,
            weight: 1.0,
        }
    }

    /// The fits one exposure of `sky` yields, in the member's own pixels (the identity map). A star whose peak
    /// (`signal / area`) exceeds `clip` is flagged saturated and its signal is extrapolated high (x 1.5), the way a
    /// clipped star's wings overstate it.
    fn fits_of(sky: &[Star], s: &Shot) -> Vec<StarFit> {
        let mut rng = SplitMix(s.seed);
        sky.iter()
            .map(|st| {
                let signal = s.t * st.flux;
                let sat = signal / s.area() > s.clip;
                let (dx, dy) = (
                    (rng.unit() - 0.5) * 2.0 * s.jitter,
                    (rng.unit() - 0.5) * 2.0 * s.jitter,
                );
                let (flags, signal) = if sat {
                    (StarFlags::SATURATED, signal * 1.5)
                } else {
                    (V, signal)
                };
                fit_at(st.x + dx, st.y + dy, signal, s.area(), s.fwhm, flags)
            })
            .collect()
    }

    fn plane<'a>(fits: &'a [StarFit], map: &'a PixelMap, fwhm: f64) -> MemberFrame<'a> {
        MemberFrame {
            fits,
            map,
            fwhm_px: fwhm,
            noise: NOISE,
            c_stand_in: 1.0,
            whole: true,
        }
    }

    fn identity() -> PixelMap {
        PixelMap::linear(Linear::identity()).expect("identity map")
    }

    /// The whole pipeline over identity-mapped members: candidates of `anchor`, every member's match, the outcome.
    fn run(
        members: &[(Vec<StarFit>, f64, f64)],
        anchor: usize,
    ) -> (Vec<Candidate>, Vec<Vec<Option<Usable>>>, CommonOutcome) {
        let map = identity();
        let frames: Vec<MemberFrame<'_>> = members
            .iter()
            .map(|(fits, fwhm, c)| MemberFrame {
                c_stand_in: *c,
                ..plane(fits, &map, *fwhm)
            })
            .collect();
        let cands = candidates(&frames[anchor], false);
        let usable: Vec<_> = frames.iter().map(|p| match_member(&cands, p)).collect();
        let out = common_flux(&cands, &usable, anchor);
        (cands, usable, out)
    }

    fn measured(out: &CommonOutcome) -> (&Vec<(f64, f64)>, &Vec<CommonFlux>) {
        match out {
            CommonOutcome::Measured {
                positions,
                per_member,
            } => (positions, per_member),
            other => panic!("expected a measured set, got {other:?}"),
        }
    }

    fn rel(a: f64, b: f64) -> f64 {
        (a - b).abs() / b.abs().max(f64::MIN_POSITIVE)
    }

    #[test]
    fn a_common_set_flux_follows_transparency_not_width() {
        let world = sky(300, 11);
        let t = [1.0, 0.95, 0.9, 1.0, 0.85, 1.0];
        let fwhm = [2.0, 2.5, 3.0, 3.5, 4.0, 4.5];
        let members: Vec<_> = t
            .iter()
            .zip(&fwhm)
            .map(|(&t, &f)| {
                (
                    fits_of(
                        &world,
                        &Shot {
                            clip: 15.0,
                            ..Shot::new(t, f)
                        },
                    ),
                    f,
                    1.0,
                )
            })
            .collect();
        let clipped = |k: usize| members[k].0.iter().filter(|f| f.flags.saturated()).count();
        assert!(
            clipped(0) > 20,
            "the sharp member must clip a real share of the sky: {}",
            clipped(0)
        );
        assert_eq!(clipped(5), 0, "the widest member clips nothing");
        let (cands, _usable, out) = run(&members, 0);
        let (positions, per) = measured(&out);
        assert_eq!(
            cands.len(),
            300 - clipped(0),
            "the anchor's candidates are its unclipped stars"
        );
        assert_eq!(
            positions.len(),
            cands.len(),
            "every anchor star is unclipped in every wider member"
        );
        let a = per[0];
        for k in 0..members.len() {
            let ratio = per[k].tflux / a.tflux;
            assert!(
                rel(ratio, t[k]) < 1e-12,
                "member {k}: flux ratio {ratio} vs transparency {}",
                t[k]
            );
            let mean_ratio = per[k].tmean_flux / a.tmean_flux;
            let expect =
                t[k] * AREA_PER_FWHM2 * fwhm[0].powi(2) / (AREA_PER_FWHM2 * fwhm[k].powi(2));
            assert!(
                rel(mean_ratio, expect) < 1e-12,
                "member {k}: mean-flux ratio {mean_ratio} vs {expect}"
            );
            assert_eq!(per[k].paired, cands.len());
        }
        // The old total follows the width: the sum over all fits (clipped ones extrapolated) is not the transparency.
        let naive = |k: usize| members[k].0.iter().map(|f| f.signal).sum::<f64>();
        assert!(
            rel(naive(5) / naive(0), t[5]) > 0.01,
            "the plain total must be width-dependent in this scenario, or the test proves nothing"
        );
    }

    #[test]
    fn clipped_and_non_member_fits_never_move_a_frames_common_flux() {
        let world = sky(300, 12);
        let widths = [2.0, 2.3, 2.6, 2.9, 3.2, 3.5, 3.8, 4.1, 4.4, 4.7];
        let mut members: Vec<_> = widths
            .iter()
            .enumerate()
            .map(|(k, &f)| {
                let shot = Shot {
                    clip: 8.0,
                    jitter: 0.3,
                    seed: 40 + k as u64,
                    ..Shot::new(1.0 - 0.02 * k as f64, f)
                };
                (fits_of(&world, &shot), f, 1.0)
            })
            .collect();
        // Member 3 also has two set stars clipped (9 of 10 members still have them: they stay in the set), and it
        // clips real stars of its own (the flux > 610 ones), which the anchor clips too.
        let faint: Vec<usize> = (0..world.len())
            .filter(|&j| world[j].flux < 100.0)
            .take(2)
            .collect();
        assert_eq!(faint.len(), 2);
        members[3].0[faint[0]].flags = StarFlags::SATURATED;
        members[3].0[faint[1]].flags = StarFlags::SATURATED;
        assert!(members[3].0.iter().filter(|f| f.flags.saturated()).count() > 10);
        let (_cands, _usable, before) = run(&members, 0);
        let (positions, per_before) = measured(&before);
        assert!(positions.len() >= 100);
        let has = |j: usize| {
            positions
                .iter()
                .any(|&(x, y)| (x - world[j].x).abs() < 2.0 && (y - world[j].y).abs() < 2.0)
        };
        assert!(
            has(faint[0]) && has(faint[1]),
            "the two clipped stars of member 3 are still in the set"
        );
        // Member 3 loses its clipped fits and every fit that is not a star of the set.
        let in_set = |f: &StarFit| {
            positions
                .iter()
                .any(|&(px, py)| (px - f.x).abs() < 2.0 && (py - f.y).abs() < 2.0)
        };
        let mut trimmed = members.clone();
        trimmed[3].0.retain(|f| !f.flags.saturated() && in_set(f));
        assert!(
            trimmed[3].0.len() < members[3].0.len(),
            "the trim must remove something"
        );
        let (_c, _u, after) = run(&trimmed, 0);
        let (positions_after, per_after) = measured(&after);
        assert_eq!(positions, positions_after);
        assert_eq!(per_before[3].tflux.to_bits(), per_after[3].tflux.to_bits());
        assert_eq!(
            per_before[3].tmean_flux.to_bits(),
            per_after[3].tmean_flux.to_bits()
        );
        assert_eq!(per_before[3].paired, per_after[3].paired);
    }

    #[test]
    fn a_star_unusable_in_more_than_a_tenth_of_the_members_leaves_the_set() {
        let world = sky(300, 13);
        let mut members: Vec<_> = (0..10)
            .map(|_| (fits_of(&world, &Shot::new(1.0, 3.0)), 3.0, 1.0))
            .collect();
        let sat = |m: &mut (Vec<StarFit>, f64, f64), j: usize| m.0[j].flags = StarFlags::SATURATED;
        // Star 5: clipped in two of ten members (80 % present: out). Star 6: clipped in one (90 %: in).
        sat(&mut members[2], 5);
        sat(&mut members[7], 5);
        sat(&mut members[4], 6);
        let (cands, _usable, out) = run(&members, 0);
        assert_eq!(cands.len(), 300);
        let (positions, per) = measured(&out);
        let has = |j: usize| {
            positions
                .iter()
                .any(|&(x, y)| x == world[j].x && y == world[j].y)
        };
        assert!(!has(5), "star 5 is usable in 8 of 10 members: out");
        assert!(has(6), "star 6 is usable in 9 of 10 members: in");
        assert_eq!(positions.len(), 299);
        assert_eq!(per[0].paired, 299);
        assert_eq!(
            per[4].paired, 298,
            "the member with star 6 clipped pairs without it"
        );
        assert_eq!(
            per[2].paired, 299,
            "star 5 is not in the set: member 2 pairs every set star"
        );
        // Identical exposures: the paired ratio is exactly 1, so member 4 keeps the whole set's flux.
        assert_eq!(per[4].tflux.to_bits(), per[0].tflux.to_bits());
    }

    #[test]
    fn the_anchor_is_the_sharpest_member_with_at_least_the_median_star_count() {
        let f = |v: &[f64]| v.iter().map(|&x| Some(x)).collect::<Vec<_>>();
        // The sharpest member (0) has the fewest unsaturated stars: out. Median 500; the next sharpest at or above it.
        let fwhm = f(&[2.0, 2.5, 3.0, 3.5, 4.0]);
        let unsat = [100.0, 500.0, 520.0, 480.0, 510.0];
        let ids = [10, 11, 12, 13, 14];
        assert_eq!(pick_anchor(&fwhm, &unsat, &ids), Some(1));
        // Ties in FWHM: the lower frame_id, wherever it sits in the order.
        assert_eq!(pick_anchor(&f(&[2.0, 2.0, 2.0]), &[300.0; 3], &[9, 4, 7]), Some(1));
        // An even count: the median is the mean of the two middle values (150), so only the second qualifies.
        assert_eq!(pick_anchor(&f(&[2.0, 3.0]), &[100.0, 200.0], &[1, 2]), Some(1));
        // The count is the weighted (Horvitz-Thompson) sum: fractions count.
        assert_eq!(pick_anchor(&f(&[2.0, 3.0]), &[499.6, 499.7], &[1, 2]), Some(1));
        // A member with no usable FWHM never wins, however many stars it has.
        assert_eq!(pick_anchor(&[None, Some(3.0), Some(0.0)], &[900.0, 500.0, 900.0], &[1, 2, 3]), None);
        assert_eq!(pick_anchor(&[None, Some(3.0), Some(4.0)], &[400.0, 500.0, 500.0], &[1, 2, 3]), Some(1));
        // Nothing to pick from, or inputs that disagree in length.
        assert_eq!(pick_anchor(&[], &[], &[]), None);
        assert_eq!(pick_anchor(&f(&[2.0, 3.0]), &[100.0], &[1, 2]), None);
    }

    /// Task 13 (spec 5.2, path 4's sibling in the group): a frame that was not measured is never ranked the sharpest, and
    /// its absent FWHM is not read as 0.
    #[test]
    fn a_not_measured_frame_is_not_ranked_sharpest() {
        let fwhm = [None, Some(3.0), Some(2.5)];
        assert_eq!(pick_anchor(&fwhm, &[500.0, 500.0, 500.0], &[1, 2, 3]), Some(2));
        assert_eq!(pick_anchor(&[None, None], &[500.0, 500.0], &[1, 2]), None);
    }

    #[test]
    fn a_floored_frames_stand_in_c_scales_its_model_flux() {
        // The flux is the list's `signal`, the model flux times the applied `c`: a floored frame's fits carry no `c`, so
        // its stand-in multiplies its signal, and its ratio to the anchor reads x 1.3 (1 / 1.3 with the anchor floored).
        let world = sky(100, 14);
        let members: Vec<_> = (0..4)
            .map(|k| {
                (
                    fits_of(&world, &Shot::new(1.0, 3.0)),
                    3.0,
                    if k == 2 { 1.3 } else { 1.0 },
                )
            })
            .collect();
        let (_c, _u, out) = run(&members, 0);
        let (_p, per) = measured(&out);
        for k in [1, 3] {
            assert!(rel(per[k].tflux / per[0].tflux, 1.0) < 1e-12, "member {k}");
        }
        assert!(rel(per[2].tflux / per[0].tflux, 1.3) < 1e-12);
        assert!(rel(per[2].tmean_flux / per[0].tmean_flux, 1.3) < 1e-12);
        // The anchor itself is the floored frame: its sums carry the stand-in once, the others read relative to it.
        let members: Vec<_> = (0..4)
            .map(|k| {
                (
                    fits_of(&world, &Shot::new(1.0, 3.0)),
                    3.0,
                    if k == 0 { 1.3 } else { 1.0 },
                )
            })
            .collect();
        let (_c, _u, out) = run(&members, 0);
        let (_p, per) = measured(&out);
        let model: f64 = members[0].0.iter().map(|f| f.signal / ADU).sum();
        assert!(rel(per[0].tflux, 1.3 * model) < 1e-12);
        assert!(rel(per[1].tflux / per[0].tflux, 1.0 / 1.3) < 1e-12);
    }

    #[test]
    fn an_ambiguous_match_is_not_paired() {
        let world = sky(40, 15);
        let anchor = fits_of(&world, &Shot::new(1.0, 3.0));
        let mut member = fits_of(&world, &Shot::new(1.0, 3.0));
        let f = member[7];
        // Star 7 gains a second fit 0.8 px away (both within the 1.5 px radius): ambiguous.
        member.push(StarFit { x: f.x + 0.8, ..f });
        // Star 8's only fit moves to 1.2 px (inside the radius: paired); star 9's to 2.0 px (outside: unmatched).
        member[8].x += 1.2;
        member[9].x += 2.0;
        let map = identity();
        let cands = candidates(&plane(&anchor, &map, 3.0), false);
        assert_eq!(cands.len(), 40);
        let got = match_member(&cands, &plane(&member, &map, 3.0));
        assert!(got[7].is_none(), "two fits in the radius: unmatched");
        assert!(got[8].is_some(), "one fit 1.2 px away: paired");
        assert!(
            got[9].is_none(),
            "the only fit is outside the radius: unmatched"
        );
        assert_eq!(got.iter().filter(|g| g.is_some()).count(), 38);
    }

    #[test]
    fn the_match_radius_grows_with_the_field_fwhm() {
        let world = sky(40, 16);
        let anchor = fits_of(&world, &Shot::new(1.0, 3.0));
        let map = identity();
        let cands = candidates(&plane(&anchor, &map, 3.0), false);
        // A fit 2.4 px off: outside max(1.5, 0.5 x 3) = 1.5, inside max(1.5, 0.5 x 6) = 3 (member FWHM 6).
        let mut member = fits_of(&world, &Shot::new(1.0, 6.0));
        member[3].x += 2.4;
        assert!(match_member(&cands, &plane(&member, &map, 3.0))[3].is_none());
        assert!(match_member(&cands, &plane(&member, &map, 6.0))[3].is_some());
    }

    #[test]
    fn under_twenty_common_stars_there_is_no_common_flux() {
        for (n, stars) in [(19usize, Some(19usize)), (20, None)] {
            let world = sky(n, 17);
            let members: Vec<_> = (0..5)
                .map(|_| (fits_of(&world, &Shot::new(1.0, 3.0)), 3.0, 1.0))
                .collect();
            let (_c, _u, out) = run(&members, 0);
            match stars {
                Some(s) => assert_eq!(out, CommonOutcome::TooFewStars { stars: s }),
                None => assert_eq!(measured(&out).0.len(), 20, "20 stars is enough"),
            }
        }
    }

    #[test]
    fn a_member_without_a_matched_star_has_zero_common_flux() {
        let world = sky(60, 18);
        let mut members: Vec<_> = (0..10)
            .map(|_| (fits_of(&world, &Shot::new(1.0, 3.0)), 3.0, 1.0))
            .collect();
        members[6].0.clear();
        let (_c, _u, out) = run(&members, 0);
        let (positions, per) = measured(&out);
        assert!(
            !positions.is_empty(),
            "nine of ten members still carry the set"
        );
        assert_eq!(
            per[6],
            CommonFlux {
                tflux: 0.0,
                tmean_flux: 0.0,
                paired: 0
            }
        );
        assert!(per[5].tflux > 0.0);
    }

    #[test]
    fn a_cloudy_frame_weighs_by_its_transparency_on_the_stars_it_kept() {
        let world = sky(300, 19);
        let mut members: Vec<_> = (0..10)
            .map(|_| (fits_of(&world, &Shot::new(1.0, 3.0)), 3.0, 1.0))
            .collect();
        // Member 7: half the transparency, and every third fit lost (cloud over a third of the field).
        members[7].0 = fits_of(&world, &Shot::new(0.5, 3.0))
            .into_iter()
            .enumerate()
            .filter(|(i, _)| i % 3 != 0)
            .map(|(_, f)| f)
            .collect();
        let (cands, _u, out) = run(&members, 0);
        let (positions, per) = measured(&out);
        // 9 of 10 members have each of the lost stars: the set keeps all 300.
        assert_eq!(positions.len(), 300);
        let whole: f64 = cands.iter().map(|c| c.signal).sum();
        assert!(
            rel(per[7].tflux, 0.5 * whole) < 1e-12,
            "r_f = 0.5 over the stars it kept: {}",
            per[7].tflux / whole
        );
        assert!(
            (per[7].paired as i64 - 200).abs() <= 1,
            "paired {}",
            per[7].paired
        );
        assert!(per[7].tflux > 0.0);
    }

    #[test]
    fn the_match_goes_through_a_flipped_registration_map() {
        // It maps through TPS frames: hold the grid counters' lock (`grid_counters::exclusive`).
        let _quiet = crate::geometry::pixel_map::grid_counters::exclusive();
        let world = sky(200, 20);
        let anchor_fits = fits_of(&world, &Shot::new(1.0, 3.0));
        let ident = identity();
        let cands = candidates(&plane(&anchor_fits, &ident, 3.0), false);
        assert_eq!(cands.len(), 200);
        // The member was shot rotated by 180 degrees about the field centre and shifted by (17.3, -8.6): a star at
        // group (x, y) sits at (2 cx - x + 17.3, 2 cy - y - 8.6) in its pixels. Its map takes them back.
        let (sx, sy) = (17.3, -8.6);
        let lin = Linear {
            kind: LinearKind::Affine,
            m: [[-1.0, 0.0, W + sx], [0.0, -1.0, H + sy], [0.0, 0.0, 1.0]],
        };
        let flip = PixelMap::linear(lin).expect("rotation map");
        let member_fits: Vec<StarFit> = anchor_fits
            .iter()
            .map(|f| StarFit {
                x: W - f.x + sx,
                y: H - f.y + sy,
                ..*f
            })
            .collect();
        // Through the identity the rotated fits match nothing; through their own map every candidate pairs.
        let blind = match_member(&cands, &plane(&member_fits, &ident, 3.0));
        assert!(blind.iter().filter(|u| u.is_some()).count() < 5);
        let got = match_member(&cands, &plane(&member_fits, &flip, 3.0));
        assert!(
            got.iter().all(|u| u.is_some()),
            "every candidate is paired through the flipped map"
        );

        // A map with a thin-plate-spline layer (a smooth warp of about 1.5 px): the member's pixels are the exact
        // inverse of the map at each group position, so the same pairs come back.
        let warped = {
            let mut rng = SplitMix(99);
            let nodes: Vec<(f64, f64)> =
                (0..60).map(|_| (rng.unit() * W, rng.unit() * H)).collect();
            let field = |x: f64, y: f64| {
                (
                    1.5 * (x / 500.0).sin() * (y / 400.0).cos(),
                    1.5 * (x / 500.0).cos() * (y / 400.0).sin(),
                )
            };
            let (fx, fy): (Vec<f64>, Vec<f64>) = nodes.iter().map(|&(x, y)| field(x, y)).unzip();
            let (ix, iy): (Vec<f64>, Vec<f64>) = (
                fx.iter().map(|v| -v).collect(),
                fy.iter().map(|v| -v).collect(),
            );
            let forward = ThinPlateSpline::fit(&nodes, &fx, &fy, 0.0).expect("forward spline");
            let inverse = ThinPlateSpline::fit(&nodes, &ix, &iy, 0.0).expect("inverse spline");
            let b = forward.node_bounds();
            let (mx, my) = ((b[2] - b[0]) * 0.05, (b[3] - b[1]) * 0.05);
            let model = DistortionModel::tps(
                forward,
                inverse,
                [b[0] - mx, b[1] - my, b[2] + mx, b[3] + my],
            );
            PixelMap::with_distortion_model(lin, model).expect("tps map")
        };
        let warped_fits: Vec<StarFit> = anchor_fits
            .iter()
            .map(|f| {
                let (x, y) = warped.inverse_exact(f.x, f.y);
                StarFit { x, y, ..*f }
            })
            .collect();
        let got = match_member(&cands, &plane(&warped_fits, &warped, 3.0));
        assert!(
            got.iter().all(|u| u.is_some()),
            "every candidate is paired through the spline map"
        );
    }

    #[test]
    fn candidates_are_isolated_unflagged_and_above_the_snr_floor() {
        let f = 3.0;
        let area = AREA_PER_FWHM2 * f * f;
        let signal_at = |snr: f64| snr * NOISE * area.sqrt();
        let bright = signal_at(500.0);
        let fit = |x: f64, y: f64, s: f64, flags: StarFlags| fit_at(x, y, s, area, f, flags);
        let fits = vec![
            fit(100.0, 100.0, bright, V), // 0: ordinary: in
            fit(300.0, 100.0, bright, V | StarFlags::EXTENDED), // 1: an extended voter: in
            fit(500.0, 100.0, bright, V), // 2: neighbour at 5.9 F: out
            fit(500.0 + 5.9 * f, 100.0, bright, V), // 3: its neighbour: out
            fit(700.0, 100.0, bright, V), // 4: neighbour at 6.1 F: in
            fit(700.0 + 6.1 * f, 100.0, bright, V), // 5: its neighbour: in
            fit(900.0, 100.0, signal_at(19.9), V), // 6: SNR 19.9: out
            fit(1100.0, 100.0, signal_at(20.1), V), // 7: SNR 20.1: in
            fit(1300.0, 100.0, bright, V), // 8: a clipped neighbour at 10 px: out
            fit(1310.0, 100.0, bright, StarFlags::SATURATED), // 9: clipped: out
            fit(1500.0, 100.0, f64::NAN, V), // 10: no signal: out
            fit(1700.0, 100.0, bright, V), // 11: ordinary: in
        ];
        let map = identity();
        let cands = candidates(
            &MemberFrame {
                c_stand_in: 1.2,
                ..plane(&fits, &map, f)
            },
            false,
        );
        let xs: Vec<f64> = cands.iter().map(|c| c.x).collect();
        assert_eq!(xs, vec![100.0, 300.0, 700.0, 700.0 + 6.1 * f, 1100.0, 1700.0]);
        // The stand-in c is in the candidate's flux; the SNR proxy reads the fit without it.
        assert!(rel(cands[0].signal, bright * 1.2) < 1e-12);
        assert!(rel(cands[0].mean, bright / area * 1.2) < 1e-12);
        assert_eq!(cands[0].anchor_fwhm_px, f);
        // A plane with no noise or no FWHM has no isolation radius or SNR to judge by: no candidates, never a panic.
        assert!(candidates(&MemberFrame { noise: 0.0, ..plane(&fits, &map, f) }, false).is_empty());
        assert!(candidates(&MemberFrame { fwhm_px: f64::NAN, ..plane(&fits, &map, f) }, false).is_empty());
    }

    /// Plan D D3 (PD-36): a candidate-worthy anchor fit that carries `BLEND_NEIGHBOUR` is not a candidate (the bit is read by
    /// the one test in the isolation loop, not by `flux_fit`), and the same fit without it is.
    #[test]
    fn a_blend_neighbour_is_not_a_candidate() {
        let f = 3.0;
        let area = AREA_PER_FWHM2 * f * f;
        let bright = 500.0 * NOISE * area.sqrt();
        let map = identity();
        let fits_with = |bit: StarFlags| {
            vec![
                fit_at(100.0, 100.0, bright, area, f, V),
                fit_at(300.0, 100.0, bright, area, f, V | bit), // the one under test, alone in 6 F
                fit_at(500.0, 100.0, bright, area, f, V),
            ]
        };
        let xs = |fits: &[StarFit]| candidates(&plane(fits, &map, f), false).iter().map(|c| c.x).collect::<Vec<f64>>();
        assert_eq!(xs(&fits_with(StarFlags::default())), vec![100.0, 300.0, 500.0]);
        assert_eq!(xs(&fits_with(StarFlags::BLEND_NEIGHBOUR)), vec![100.0, 500.0], "marked");
        // An extended voter is a voter; marked, it is out all the same.
        assert_eq!(xs(&fits_with(StarFlags::BLEND_NEIGHBOUR | StarFlags::EXTENDED)), vec![100.0, 500.0], "marked and extended");
    }

    /// Plan D D3 (PD-36), the equivalence: the candidates of a D3 fit list (the Blend-refused fit absent, its neighbours
    /// marked by Measure's `mark_blend_neighbours` at 6 x the plane's `fwhm_px`) are the candidates of the same list with the
    /// refused fit put back and no bit (d2d's isolation, where it was a kept fit). What holds is PD-36's: the bit isolates
    /// the refused fit's neighbours, so a kept fit within 6 F of one is no candidate in either list, and one at 6.1 F is in
    /// both. It does not hold that every refused fit has a kept partner, so none is a candidate in d2d: the Blend's partner
    /// is another seed, and on runB 0124 62 / 38 / 21 refused fits WERE candidates at fdafa818 (D3 removes them by design,
    /// PD-10). The fixture gives each refused fit a kept partner 4 F away, so here it is no candidate in d2d either.
    #[test]
    fn candidates_of_a_d3_list_are_those_of_the_list_with_the_refused_fits_put_back() {
        let f = 3.0;
        let area = AREA_PER_FWHM2 * f * f;
        let bright = 500.0 * NOISE * area.sqrt();
        let ok = V;
        let (mut d2d, mut d3): (Vec<StarFit>, Vec<StarFit>) = (Vec::new(), Vec::new());
        let mut refused: Vec<(f64, f64)> = Vec::new();
        for i in 0..4 {
            let (x, y) = (100.0 + 400.0 * i as f64, 100.0);
            let r = fit_at(x, y, bright, area, f, ok);
            d2d.push(r);
            refused.push((x, y));
            for kept in [
                fit_at(x + 4.0 * f, y, bright, area, f, ok), // its partner: in the contour
                fit_at(x - 5.9 * f, y, bright, area, f, ok), // just inside the isolation radius
                fit_at(x, y + 6.1 * f, bright, area, f, ok), // just outside
            ] {
                d2d.push(kept);
                d3.push(kept);
            }
        }
        // Three stars nothing refused is near: candidates in both.
        for j in 0..3 {
            let g = fit_at(100.0 + 300.0 * j as f64, 800.0, bright, area, f, ok);
            d2d.push(g);
            d3.push(g);
        }
        crate::star_measure::fit::mark_blend_neighbours(
            &mut d3,
            &refused,
            CORRECTION_ISOLATION_PER_FIELD_FWHM * f,
        );
        assert_eq!(
            d3.iter().filter(|g| g.flags.blend_neighbour()).count(),
            8,
            "the partner and the 5.9 F star of each"
        );
        let map = identity();
        let run = |fits: &[StarFit]| candidates(&plane(fits, &map, f), false);
        let (want, got) = (run(&d2d), run(&d3));
        assert_eq!(want.len(), 4 + 3, "the 6.1 F stars and the free three");
        assert_eq!(got, want);
    }

    #[test]
    fn common_weights_are_scale_invariant() {
        let world = sky(150, 21);
        let t = [1.0, 0.9, 0.8, 0.95, 0.7, 1.0, 0.85, 0.9, 1.0, 0.75];
        let build = |scale: f64| -> Vec<(Vec<StarFit>, f64, f64)> {
            t.iter()
                .enumerate()
                .map(|(k, &t)| {
                    let f = 2.0 + 0.3 * k as f64;
                    let mut fits = fits_of(
                        &world,
                        &Shot {
                            clip: 20.0,
                            ..Shot::new(t, f)
                        },
                    );
                    fits.iter_mut().for_each(|x| {
                        x.signal *= scale;
                        x.ap_sum *= scale;
                    });
                    (fits, f, 1.0)
                })
                .collect()
        };
        let run_at = |scale: f64| {
            let members = build(scale);
            let map = identity();
            let planes: Vec<MemberFrame<'_>> = members
                .iter()
                .map(|(fits, f, c)| MemberFrame {
                    noise: NOISE * scale,
                    c_stand_in: *c,
                    ..plane(fits, &map, *f)
                })
                .collect();
            let cands = candidates(&planes[0], false);
            let usable: Vec<_> = planes.iter().map(|p| match_member(&cands, p)).collect();
            common_flux(&cands, &usable, 0)
        };
        let (a, b) = (run_at(1.0), run_at(65535.0));
        let (pa, fa) = measured(&a);
        let (pb, fb) = measured(&b);
        assert_eq!(pa, pb, "the same stars");
        assert!(pa.len() >= 50);
        for k in 0..t.len() {
            let (ra, rb) = (fa[k].tflux / fa[0].tflux, fb[k].tflux / fb[0].tflux);
            let (qa, qb) = (
                fa[k].tmean_flux / fa[0].tmean_flux,
                fb[k].tmean_flux / fb[0].tmean_flux,
            );
            assert!(rel(rb, ra) < 1e-12, "member {k}: r_f {ra} vs {rb}");
            assert!(rel(qb, qa) < 1e-12, "member {k}: q_f {qa} vs {qb}");
            assert_eq!(fa[k].paired, fb[k].paired);
        }
    }

    #[test]
    fn the_presence_rule_counts_the_set_not_the_candidates() {
        // 25 candidates; stars 0..6 are clipped in two of the ten members (8 of 10 present: out), so the SET is 19 while
        // the candidates are 25. A check on the candidates would let this through.
        let world = sky(25, 22);
        let build = |clipped_stars: usize| {
            let mut members: Vec<_> = (0..10)
                .map(|_| (fits_of(&world, &Shot::new(1.0, 3.0)), 3.0, 1.0))
                .collect();
            for j in 0..clipped_stars {
                members[2].0[j].flags = StarFlags::SATURATED;
                members[7].0[j].flags = StarFlags::SATURATED;
            }
            members
        };
        let (cands, _usable, out) = run(&build(6), 0);
        assert_eq!(cands.len(), 25);
        assert_eq!(out, CommonOutcome::TooFewStars { stars: 19 });
        // Five clipped in the two members: the set is 20, the boundary, and measured.
        let (cands, _usable, out) = run(&build(5), 0);
        assert_eq!(cands.len(), 25);
        assert_eq!(measured(&out).0.len(), 20);
    }

    #[test]
    fn a_clipped_second_fit_still_makes_a_match_ambiguous() {
        // Uniqueness reads every member fit with a position, whatever its flags: a clipped neighbour inside the radius
        // contaminates the candidate's wings, so the candidate is unmatched in that member.
        let world = sky(40, 23);
        let anchor = fits_of(&world, &Shot::new(1.0, 3.0));
        let mut member = fits_of(&world, &Shot::new(1.0, 3.0));
        let f = member[11];
        member.push(StarFit {
            x: f.x + 0.8,
            flags: StarFlags::SATURATED,
            fwhm_eff: None,
            pre_snr: None,
            sigma_d: None,
            weight: 1.0,
            ..f
        });
        let map = identity();
        let cands = candidates(&plane(&anchor, &map, 3.0), false);
        assert_eq!(cands.len(), 40);
        let got = match_member(&cands, &plane(&member, &map, 3.0));
        assert!(
            got[11].is_none(),
            "a saturated second fit 0.8 px away: unmatched"
        );
        assert_eq!(got.iter().filter(|g| g.is_some()).count(), 39);
    }

    #[test]
    fn the_match_radius_reads_the_anchors_fwhm_too() {
        // Anchor F 6, member F 3: the radius is max(1.5, 0.5 x max(6, 3)) = 3 px, so a fit 2.4 px off pairs. The radius
        // reads the WIDER of the two fields, whichever side it is on.
        let world = sky(40, 24);
        let anchor = fits_of(&world, &Shot::new(1.0, 6.0));
        let map = identity();
        let cands = candidates(&plane(&anchor, &map, 6.0), false);
        assert_eq!(cands.len(), 40);
        assert!(cands.iter().all(|c| c.anchor_fwhm_px == 6.0));
        let mut member = fits_of(&world, &Shot::new(1.0, 3.0));
        member[3].x += 2.4;
        let got = match_member(&cands, &plane(&member, &map, 3.0));
        assert!(got[3].is_some(), "2.4 px off, anchor F 6: paired");
        // The same fit against an anchor of F 3 and a member of F 3 is outside max(1.5, 1.5).
        let narrow = candidates(&plane(&fits_of(&world, &Shot::new(1.0, 3.0)), &map, 3.0), false);
        assert!(match_member(&narrow, &plane(&member, &map, 3.0))[3].is_none());
    }

    #[test]
    fn a_malformed_match_table_is_its_own_outcome() {
        let world = sky(60, 25);
        let members: Vec<_> = (0..4)
            .map(|_| (fits_of(&world, &Shot::new(1.0, 3.0)), 3.0, 1.0))
            .collect();
        let (cands, usable, _) = run(&members, 0);
        // A member row of the wrong length, and an anchor index past the table.
        let mut short = usable.clone();
        short[2].pop();
        let cases = [(short, 0usize), (usable.clone(), usable.len())];
        for (table, anchor) in cases {
            let got = std::panic::catch_unwind(|| common_flux(&cands, &table, anchor));
            if cfg!(debug_assertions) {
                // A debug build stops at the wiring bug.
                assert!(got.is_err(), "debug_assert on a malformed table");
            } else {
                assert_eq!(
                    got.expect("no panic in release"),
                    CommonOutcome::MalformedTable
                );
            }
        }
    }
}
