//! A frame's light: the stars it shares with one anchor frame of its group, and nothing else.
//!
//! One anchor per group ([`pick_anchor`]); its bright, isolated voters are the group's candidates ([`candidates`]). A
//! frame's light over the anchor's is the median, over the candidates it shares with the anchor, of the two aperture
//! sums' ratio ([`member_light`]): a star is strict once, on the anchor, and in the other frame it only has to be
//! unclipped and matched alone. No star has to be on any third frame, so a group of several framings, or a night with
//! cloud, keeps a figure for every frame that shares three stars with the anchor. A frame's own total would follow its
//! seeing (clipped stars carry most of it and are extrapolated from their wings, and stars stop clipping as the seeing
//! softens), which is why the light is read on the same stars in both frames.
//!
//! A star counts in a frame when its light PREDICTED from the anchor and the ratio has an SNR of [`CORRECTION_MIN_SNR`]
//! or more there. A cut on the frame's own noisy value would keep the faint stars that noise lifted and read the frame
//! too bright (Hogg & Turner 1998). The ratio and the set are read again until the set stops moving.
//!
//! The flux read is one disc for both frames of a pair ([`StarFit::ap`], a ladder of fixed radii `4 x 2^(k/2)` px, each
//! sum less its own ring sky): the first step at or over 3 x the wider of the two frames' FWHM, the top step when none.
//! A disc of each frame's own width holds a share of the star that grows with its FWHM, and its sky ring moves with it; in
//! one disc and one ring everything that is read is the same for both and scales with the frame's transparency. The fitted
//! star flux is not used: it follows the star's shape, which changes over some rigs' fields.
//!
//! The light is counted in the ANCHOR's pixels. A star's sum is over pixels, so a camera whose pixels cover a sixth of the
//! anchor's patch of sky gives six times the sum for the same light, and the weight, which reads light against the noise
//! of one pixel, would be six times too high: on the grid a pixel of either camera is one sample of the sky, with its own
//! noise. A frame of another pixel scale ([`ratio_wants_seed`], 5 %) is brought to the anchor's by the area its pixel
//! covers there; the frames of one rig are left as they are (Athenaeum issue #175).
//!
//! One list per FRAME: an OSC frame has one star list (its mosaic's green sites), shared by its three channels. Pure
//! logic, no I/O and no weights: the caller (`pipeline/weights.rs`, and Athenaeum's run) reads one member's `.athf` fits
//! at a time and hands the module its [`MemberFrame`]. The SNR gain reads the same candidates' positions with its own
//! pairing ([`match_member`]).
//!
//! # References
//!
//! - James Annis, Marcelle Soares-Santos, Michael A. Strauss, Andrew C. Becker, Scott Dodelson, Xiaohui Fan, James E.
//!   Gunn, Jiangang Hao, Zeljko Ivezic, Sebastian Jester, Linhua Jiang, David E. Johnston, Jeffrey M. Kubo, Hubert
//!   Lampeitl, Huan Lin, Robert H. Lupton, Gajus Miknaitis, Hee-Jong Seo, Melanie Simet, Brian Yanny, "The Sloan Digital
//!   Sky Survey Coadd: 275 deg² of deep SDSS imaging on Stripe 82", The Astrophysical Journal 794, 120 (2014): a frame's
//!   scale is the median flux ratio of its reference stars.
//! - Barak Zackay, Eran O. Ofek, "How to COAAD images. I. Optimal source detection and photometry of point sources using
//!   ensembles of images", The Astrophysical Journal 836, 187 (2017): a frame's weight needs its flux scale; the flux is
//!   read in an aperture that holds the star whatever the seeing.
//! - Peter B. Stetson, "On the growth-curve method for calibrating stellar photometry with CCDs", Publications of the
//!   Astronomical Society of the Pacific 102, 932 (1990): a ladder of concentric apertures.
//! - David W. Hogg, Edwin L. Turner, "A maximum likelihood method to improve faint-source flux and color estimates",
//!   Publications of the Astronomical Society of the Pacific 110, 727 (1998): a source selected and measured on one image
//!   reads high near the detection limit.

use crate::geometry::{KdTree2, PixelMap};
use crate::stacking::measure::ADU_SCALE;
use crate::stacking::register::wcs_seed::ratio_wants_seed;
use crate::star_measure::photometry::{
    disc_radius_sq, CORRECTION_ISOLATION_PER_FIELD_FWHM, CORRECTION_MIN_SNR, DISC_STEPS,
};
use crate::star_measure::StarFit;

/// The floor of the match radius, px: the rustafits item `photometry::POINT_SOURCE_MATCH_PX` (1.5) the one yardstick
/// removed with the point-source screen it served; the common set's own match keeps its rule (spec §5.4), so the value
/// lives here now.
const POINT_SOURCE_MATCH_PX: f64 = 1.5;
/// The match radius's growth with the field FWHM (`max(POINT_SOURCE_MATCH_PX, this x max(F_anchor, F_member))`): the
/// removed `photometry::POINT_SOURCE_MATCH_PER_FIELD_FWHM` (0.5), kept here as above.
const POINT_SOURCE_MATCH_PER_FIELD_FWHM: f64 = 0.5;

/// The least radius of a pair's disc, per FWHM of its wider frame. The ladder's steps are x 1.41 apart, so the disc stays
/// under `3 x sqrt(2)` = 4.25 FWHM: inside the [`CORRECTION_ISOLATION_PER_FIELD_FWHM`] (6) the star is alone in.
const DISC_RADIUS_PER_FWHM: f64 = 3.0;

/// The least number of stars a frame's light is read on: the least at which a median outvotes one wrong star.
const SHARED_MIN_STARS: usize = 3;
/// The cap on the rounds the predicted-SNR set and the ratio are read again: a stop for a set that swaps one star back and
/// forth, not a threshold (real lists settle in two or three).
const SHARED_MAX_ROUNDS: usize = 5;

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

/// One of the anchor's candidate stars: group coordinates, native flux units.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Candidate {
    /// Column in the group's pixel grid, in pixels (0-based, integer values at pixel centres).
    pub x: f64,
    /// Row in the group's pixel grid, in pixels.
    pub y: f64,
    /// The star's `signal` with the stand-in `c`, in normalized units (summed over the star).
    pub signal: f64,
    /// The star's disc sums ([`StarFit::ap`]) in normalized units; NaN at a step the list has none for.
    pub ap: [f64; DISC_STEPS],
    /// The distance to the nearest other fit of the anchor, anchor pixels; infinite when there is none.
    pub alone_px: f64,
    /// The anchor's field FWHM, px: the match radius and the isolation of every member read it.
    pub anchor_fwhm_px: f64,
    /// The size of the anchor's pixel in the group's pixels (`Linear::scale` of its map): a member's light is counted in
    /// the anchor's pixels.
    pub anchor_map_scale: f64,
}

/// One member's light against the anchor, native units.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CommonFlux {
    /// The member's ratio to the anchor times the anchor's summed `signal` over its candidates, normalized units, counted
    /// in the anchor's pixels.
    pub tflux: f64,
    /// The mean flux per pixel: the member's light in its own pixels over the median FWTM area of its own voters. How
    /// bright a patch of sky is does not depend on the pixels it is counted in.
    pub tmean_flux: f64,
    /// How many stars the ratio was read on (a count of stars).
    pub paired: usize,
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

/// The distance from the fit at `p` to the nearest other fit of `tree`, which holds none within `clear`.
fn nearest_other(tree: &KdTree2, p: (f64, f64), clear: f64) -> f64 {
    let mut radius = 2.0 * clear;
    while tree.len() > 1 && radius.is_finite() {
        if let Some(&(_, d)) = tree.within(p.0, p.1, radius).get(1) {
            return d;
        }
        radius *= 2.0;
    }
    f64::INFINITY
}

/// The anchor's candidate stars in group coordinates: every `flux_fit` of its list with no other anchor fit (of any flag)
/// within [`CORRECTION_ISOLATION_PER_FIELD_FWHM`] x the frame's `fwhm_px` and the background-limited aperture SNR
/// `signal / (noise * sqrt(area))` at least [`CORRECTION_MIN_SNR`]. A list cut by the star limit offers its rest fits too:
/// a star is compared with itself, so its list weight plays no part. Candidates keep the anchor's fit order.
pub fn candidates(anchor: &MemberFrame<'_>) -> Vec<Candidate> {
    let f = anchor.fwhm_px;
    if !(f.is_finite() && f > 0.0) || !(anchor.noise.is_finite() && anchor.noise > 0.0) {
        return Vec::new();
    }
    let c = c_factor(anchor.c_stand_in);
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
        if !flux_fit(fit) {
            continue;
        }
        let signal = fit.signal / adu;
        if signal / (anchor.noise * fit.area.sqrt()) < CORRECTION_MIN_SNR {
            continue;
        }
        // The fit itself is always within the radius: isolated means it is the only one.
        if tree.within(pts[k].0, pts[k].1, isolation).len() != 1 {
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
            ap: fit.ap.map(|v| v / adu),
            alone_px: nearest_other(&tree, pts[k], isolation),
            anchor_fwhm_px: f,
            anchor_map_scale: anchor.map.linear.scale(),
        });
    }
    out
}

/// For each candidate, the member's one fit within the match radius of it in group coordinates (two within the radius
/// leave the candidate unmatched in this member). The radius is `max(POINT_SOURCE_MATCH_PX,
/// POINT_SOURCE_MATCH_PER_FIELD_FWHM x max(F_anchor, F_member))`. Every member fit with a position counts for the
/// uniqueness, clipped or extended ones too.
fn unique_fits<'a>(cands: &[Candidate], member: &MemberFrame<'a>) -> Vec<Option<&'a StarFit>> {
    if cands.is_empty() {
        return Vec::new();
    }
    let fits: &'a [StarFit] = member.fits;
    let mut at: Vec<usize> = Vec::with_capacity(fits.len());
    let mut pts: Vec<(f64, f64)> = Vec::with_capacity(fits.len());
    for (i, fit) in fits.iter().enumerate() {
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
    cands
        .iter()
        .map(|cand| {
            let radius = POINT_SOURCE_MATCH_PX
                .max(POINT_SOURCE_MATCH_PER_FIELD_FWHM * cand.anchor_fwhm_px.max(member.fwhm_px));
            let hits = tree.within(cand.x, cand.y, radius);
            (hits.len() == 1).then(|| &fits[at[hits[0].0]])
        })
        .collect()
}

/// The SNR gain's pairing: for each candidate, the `signal` (stand-in `c` applied, normalized units) of the member's one
/// fit within the match radius when it is a `flux_fit` of weight 1 by the stored flags: every voter of a whole list, the
/// voters carrying [`crate::star_measure::StarFlags::BLOCK`] when the list is not whole. The frame weight does not use
/// this ([`member_light`]).
pub fn match_member(cands: &[Candidate], member: &MemberFrame<'_>) -> Vec<Option<f64>> {
    let c = c_factor(member.c_stand_in);
    let adu = ADU_SCALE as f64;
    unique_fits(cands, member)
        .into_iter()
        .map(|fit| {
            fit.filter(|f| flux_fit(f) && (member.whole || f.flags.block())).map(|f| f.signal / adu * c)
        })
        .collect()
}

/// The median of a non-empty slice; an even count takes the mean of the two middle values.
fn median(values: &mut [f64]) -> f64 {
    let n = values.len();
    let (below, &mut high, _) = values.select_nth_unstable_by(n / 2, f64::total_cmp);
    if n % 2 == 1 {
        high
    } else {
        (below.iter().copied().fold(f64::NEG_INFINITY, f64::max) + high) / 2.0
    }
}

/// The median FWTM area (px²) of the frame's own voters, over its whole list: the frame's star size.
fn frame_area(member: &MemberFrame<'_>) -> Option<f64> {
    let mut areas: Vec<f64> = member
        .fits
        .iter()
        .filter(|f| f.flags.voter() && f.area.is_finite() && f.area > 0.0)
        .map(|f| f.area)
        .collect();
    (!areas.is_empty()).then(|| median(&mut areas))
}

/// The ladder step the two frames of a pair are read at: the first whose radius is [`DISC_RADIUS_PER_FWHM`] x the wider
/// FWHM or more, the top step when none is.
fn pair_step(widest_fwhm_px: f64) -> usize {
    let radius = DISC_RADIUS_PER_FWHM * widest_fwhm_px;
    (0..DISC_STEPS).find(|&k| disc_radius_sq(k) >= radius * radius).unwrap_or(DISC_STEPS - 1)
}

/// One member's light against the anchor, from the anchor's [`candidates`]; the anchor's own is read the same way and
/// its ratio is exactly 1.
///
/// A candidate is shared when it stands alone in the anchor within [`CORRECTION_ISOLATION_PER_FIELD_FWHM`] x the wider
/// of the two frames' FWHM, exactly one fit of the member lies within the match radius, that fit is not clipped, and
/// both have the sum at the pair's step (module docs). The ratio is the median of member flux over anchor flux across the shared stars
/// whose predicted light in the member (anchor flux x ratio) has an SNR of [`CORRECTION_MIN_SNR`] or more over the
/// member's noise and star size; it starts as the median over all shared stars. A negative disc sum in the member
/// stays in: it is noise, and cutting it is a bias. `None` (no light) under 3 shared stars, or for a member
/// with no usable noise, FWHM or voter.
pub fn member_light(cands: &[Candidate], member: &MemberFrame<'_>) -> Option<CommonFlux> {
    if !(member.noise.is_finite() && member.noise > 0.0 && member.fwhm_px.is_finite()) {
        return None;
    }
    let area = frame_area(member)?;
    let adu = ADU_SCALE as f64;
    // (anchor flux, member flux) of every shared star.
    let shared: Vec<(f64, f64)> = cands
        .iter()
        .zip(unique_fits(cands, member))
        .filter_map(|(cand, fit)| {
            let fit = fit?;
            let widest = cand.anchor_fwhm_px.max(member.fwhm_px);
            if fit.flags.saturated() || cand.alone_px <= CORRECTION_ISOLATION_PER_FIELD_FWHM * widest {
                return None;
            }
            let k = pair_step(widest);
            let (a, m) = (cand.ap[k], fit.ap[k] / adu);
            (a.is_finite() && a > 0.0 && m.is_finite()).then_some((a, m))
        })
        .collect();
    if shared.len() < SHARED_MIN_STARS {
        return None;
    }
    let ratio_over = |kept: &[bool]| {
        let mut ratios: Vec<f64> = shared.iter().zip(kept).filter(|(_, &k)| k).map(|(&(a, m), _)| m / a).collect();
        median(&mut ratios)
    };
    let floor = CORRECTION_MIN_SNR * member.noise * area.sqrt();
    let mut kept = vec![true; shared.len()];
    let mut ratio = ratio_over(&kept);
    for _ in 0..SHARED_MAX_ROUNDS {
        let next: Vec<bool> = shared.iter().map(|&(a, _)| a * ratio >= floor).collect();
        if next.iter().filter(|&&k| k).count() < SHARED_MIN_STARS {
            return None;
        }
        if next == kept {
            break;
        }
        kept = next;
        ratio = ratio_over(&kept);
    }
    if !(ratio.is_finite() && ratio > 0.0) {
        return None;
    }
    let own = ratio * cands.iter().map(|c| c.signal).sum::<f64>();
    // `shared` holds a star, so there is a candidate
    let pixel = member.map.linear.scale() / cands[0].anchor_map_scale;
    Some(CommonFlux {
        tflux: if ratio_wants_seed(pixel) { own * pixel * pixel } else { own },
        tmean_flux: own / area,
        paired: kept.iter().filter(|&&k| k).count(),
    })
}

/// The standard deviation of `ln(light x LN scale)` over frames, each given as `(light, scale)`: the two are independent
/// readings of a frame's transparency and their product is one number when both are right. A check for the log, never a
/// gate. `None` under two usable frames.
pub fn light_scale_spread(frames: &[(f64, f64)]) -> Option<f64> {
    let logs: Vec<f64> = frames.iter().map(|&(light, scale)| (light * scale).ln()).filter(|v| v.is_finite()).collect();
    let n = logs.len() as f64;
    if logs.len() < 2 {
        return None;
    }
    let mean = logs.iter().sum::<f64>() / n;
    Some((logs.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n).sqrt())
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
        let xs: Vec<f64> = candidates(&plane(&fits, &map, f)).iter().map(|c| c.x).collect();
        assert_eq!(xs, vec![100.0, 300.0, 500.0]);
        // The member side reads the same rule.
        let cands = candidates(&plane(&fits, &map, f));
        let got = match_member(&cands, &plane(&fits, &map, f));
        assert!(got.iter().all(Option::is_some));
        // in a list cut by the star limit the flagged fit with BLOCK is still no candidate, and the gain's pairing does not
        // match it (a candidate sitting at its position gets no usable fit)
        let mut block_fits = fits.clone();
        // (`V` carries BLOCK: the two extended voters become rest fits)
        block_fits[1].flags = StarFlags::VOTER | StarFlags::EXTENDED;
        block_fits[2].flags = StarFlags::VOTER | StarFlags::EXTENDED | StarFlags::SIBLING_POINT;
        let bound = MemberFrame { whole: false, ..plane(&block_fits, &map, f) };
        let bound_xs: Vec<f64> = candidates(&bound).iter().map(|c| c.x).collect();
        assert_eq!(bound_xs, vec![100.0, 300.0, 500.0], "every voter, not a BLOCK fit that does not vote");
        let at_flagged = vec![Candidate { x: 1300.0, y: 100.0, signal: 1.0, ap: [1.0; DISC_STEPS], alone_px: f64::INFINITY, anchor_fwhm_px: f, anchor_map_scale: 1.0 }];
        assert!(match_member(&at_flagged, &bound).iter().all(Option::is_none), "a BLOCK fit that does not vote is not matched");
    }

    /// Athenaeum issue #82: a list cut by the star limit offers every voter, its block and its rest, as a whole list does.
    #[test]
    fn a_list_under_the_star_limit_offers_every_voter() {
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
        let xs = |frame: &MemberFrame<'_>| candidates(frame).iter().map(|c| c.x).collect::<Vec<f64>>();
        let whole = plane(&fits, &map, f);
        assert_eq!(xs(&whole), vec![100.0, 300.0, 500.0, 700.0]);
        let bound = MemberFrame { whole: false, ..plane(&fits, &map, f) };
        assert_eq!(xs(&bound), xs(&whole));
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
            // A fixture without an opinion on the disc sums: every step is the model's signal (c = 1).
            ap: [signal_native * ADU; DISC_STEPS],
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

    /// The candidates of member `anchor` and every member's light, identity maps, `(fits, fwhm, stand-in c)` per member.
    fn run(members: &[(Vec<StarFit>, f64, f64)], anchor: usize) -> (Vec<Candidate>, Vec<Option<CommonFlux>>) {
        let map = identity();
        let frames: Vec<MemberFrame<'_>> =
            members.iter().map(|(fits, fwhm, c)| MemberFrame { c_stand_in: *c, ..plane(fits, &map, *fwhm) }).collect();
        let cands = candidates(&frames[anchor]);
        let light = frames.iter().map(|p| member_light(&cands, p)).collect();
        (cands, light)
    }

    fn rel(a: f64, b: f64) -> f64 {
        (a - b).abs() / b.abs().max(f64::MIN_POSITIVE)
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
        let cands = candidates(&plane(&anchor, &map, 3.0));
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
        let cands = candidates(&plane(&anchor, &map, 3.0));
        // A fit 2.4 px off: outside max(1.5, 0.5 x 3) = 1.5, inside max(1.5, 0.5 x 6) = 3 (member FWHM 6).
        let mut member = fits_of(&world, &Shot::new(1.0, 6.0));
        member[3].x += 2.4;
        assert!(match_member(&cands, &plane(&member, &map, 3.0))[3].is_none());
        assert!(match_member(&cands, &plane(&member, &map, 6.0))[3].is_some());
    }

    /// Athenaeum issue #175: a camera whose pixels are 0.4 of the anchor's shows the same stars over 6.25 times the
    /// pixels, so its sums are 6.25 times the anchor's for the same light. The light is the anchor's all the same; the
    /// mean flux per pixel, the brightness of the sky it saw, needs no correction. It holds whichever of the two is the
    /// anchor. Two solves of one rig differ by up to 1.6 %: such a frame keeps its light to the bit.
    #[test]
    fn a_light_is_counted_in_the_anchors_pixels() {
        let world = sky(60, 33);
        let at_scale = |s: f64| {
            let map = PixelMap::linear(Linear { kind: LinearKind::Similarity, m: [[s, 0.0, 0.0], [0.0, s, 0.0], [0.0, 0.0, 1.0]] });
            let pixels = 1.0 / (s * s);
            let fits: Vec<StarFit> = fits_of(&world, &Shot::new(1.0, 3.0))
                .iter()
                .map(|f| StarFit {
                    x: f.x / s,
                    y: f.y / s,
                    signal: f.signal * pixels,
                    area: f.area * pixels,
                    ap: f.ap.map(|v| v * pixels),
                    ..*f
                })
                .collect();
            (fits, map.expect("a scale map"), 3.0 / s)
        };
        let light = |anchor: f64, member: f64| {
            let ((a, am, af), (m, mm, mf)) = (at_scale(anchor), at_scale(member));
            member_light(&candidates(&plane(&a, &am, af)), &plane(&m, &mm, mf)).expect("a light")
        };
        for (anchor, member) in [(1.0, 0.4), (0.4, 1.0), (0.4, 0.4), (1.0, 1.0 / 1.051), (1.0 / 1.051, 1.0)] {
            let (own, other) = (light(anchor, anchor), light(anchor, member));
            assert!(rel(other.tflux, own.tflux) < 1e-9, "{anchor} {member}: {} {}", other.tflux, own.tflux);
            assert!(rel(other.tmean_flux, own.tmean_flux) < 1e-9, "{anchor} {member}");
        }
        // one rig: the map's scale plays no part
        let (fits, map, fwhm) = at_scale(1.0);
        let cands = candidates(&plane(&fits, &map, fwhm));
        let near = PixelMap::linear(Linear { kind: LinearKind::Similarity, m: [[1.0004, 0.0, 0.0], [0.0, 1.0004, 0.0], [0.0, 0.0, 1.0]] });
        let same = member_light(&cands, &plane(&fits, &near.expect("a scale map"), fwhm)).expect("a light");
        assert_eq!(same, member_light(&cands, &plane(&fits, &map, fwhm)).expect("a light"));
    }

    #[test]
    fn the_match_goes_through_a_flipped_registration_map() {
        // It maps through TPS frames: hold the grid counters' lock (`grid_counters::exclusive`).
        let _quiet = crate::geometry::pixel_map::grid_counters::exclusive();
        let world = sky(200, 20);
        let anchor_fits = fits_of(&world, &Shot::new(1.0, 3.0));
        let ident = identity();
        let cands = candidates(&plane(&anchor_fits, &ident, 3.0));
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
        let cands = candidates(&MemberFrame { c_stand_in: 1.2, ..plane(&fits, &map, f) });
        let xs: Vec<f64> = cands.iter().map(|c| c.x).collect();
        assert_eq!(xs, vec![100.0, 300.0, 700.0, 700.0 + 6.1 * f, 1100.0, 1700.0]);
        // The stand-in c is in the candidate's flux; the SNR proxy reads the fit without it.
        assert!(rel(cands[0].signal, bright * 1.2) < 1e-12);
        assert_eq!(cands[0].ap, [bright; DISC_STEPS], "the disc sums carry no c");
        assert_eq!(cands[0].anchor_fwhm_px, f);
        // A plane with no noise or no FWHM has no isolation radius or SNR to judge by: no candidates, never a panic.
        assert!(candidates(&MemberFrame { noise: 0.0, ..plane(&fits, &map, f) }).is_empty());
        assert!(candidates(&MemberFrame { fwhm_px: f64::NAN, ..plane(&fits, &map, f) }).is_empty());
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
        let cands = candidates(&plane(&anchor, &map, 3.0));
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
        let cands = candidates(&plane(&anchor, &map, 6.0));
        assert_eq!(cands.len(), 40);
        assert!(cands.iter().all(|c| c.anchor_fwhm_px == 6.0));
        let mut member = fits_of(&world, &Shot::new(1.0, 3.0));
        member[3].x += 2.4;
        let got = match_member(&cands, &plane(&member, &map, 3.0));
        assert!(got[3].is_some(), "2.4 px off, anchor F 6: paired");
        // The same fit against an anchor of F 3 and a member of F 3 is outside max(1.5, 1.5).
        let narrow = candidates(&plane(&fits_of(&world, &Shot::new(1.0, 3.0)), &map, 3.0));
        assert!(match_member(&narrow, &plane(&member, &map, 3.0))[3].is_none());
    }

    /// The light of member `k` over the anchor's (member 0).
    fn ratio(light: &[Option<CommonFlux>], k: usize) -> f64 {
        light[k].expect("lit").tflux / light[0].expect("the anchor is lit").tflux
    }

    fn shot(world: &[Star], t: f64) -> (Vec<StarFit>, f64, f64) {
        (fits_of(world, &Shot::new(t, 3.0)), 3.0, 1.0)
    }

    /// Twelve frames, each with a different half of the anchor's stars: no star is on nine tenths of them.
    #[test]
    fn every_frame_is_read_on_the_stars_it_shares_with_the_anchor() {
        let world = sky(300, 31);
        let t: Vec<f64> = (0..12).map(|k| 1.0 - 0.05 * k as f64).collect();
        let mut members: Vec<_> = t.iter().map(|&t| shot(&world, t)).collect();
        for (k, m) in members.iter_mut().enumerate().skip(1) {
            let mut rng = SplitMix(500 + k as u64);
            m.0.retain(|_| rng.unit() < 0.5);
        }
        let (cands, light) = run(&members, 0);
        assert_eq!(ratio(&light, 0), 1.0);
        assert_eq!(light[0].unwrap().tflux, cands.iter().map(|c| c.signal).sum::<f64>(), "the anchor's own ratio is 1");
        for k in 1..12 {
            assert!(rel(ratio(&light, k), t[k]) < 0.01, "member {k}: {} against {}", ratio(&light, k), t[k]);
        }
    }

    /// At a quarter of the light a faint shared star is in the frame's list only when noise lifts it over the detection
    /// limit: a median over all of them reads high, the predicted-SNR rule does not.
    #[test]
    fn a_murky_frames_faint_stars_do_not_lift_its_light() {
        let world = sky(300, 32);
        let t = 0.25;
        let area = AREA_PER_FWHM2 * 9.0;
        let sigma = NOISE * area.sqrt();
        // The anchor's SNR: 292 faint stars at 20 to 40, 8 bright ones at 200 to 1000. A star is listed from SNR 10.
        let flux: Vec<f64> = (0..300)
            .map(|i| if i < 292 { sigma * (20.0 + 20.0 * (i as f64 / 292.0)) } else { sigma * (200.0 + 800.0 * ((i - 292) as f64 / 8.0)) })
            .collect();
        let at = |i: usize, v: f64| fit_at(world[i].x, world[i].y, v, area, 3.0, V);
        let anchor: Vec<StarFit> = (0..300).map(|i| at(i, flux[i])).collect();
        let mut rng = SplitMix(77);
        let mut gauss = || (-2.0 * (1.0 - rng.unit()).ln()).sqrt() * (std::f64::consts::TAU * rng.unit()).cos();
        let member: Vec<StarFit> = (0..300)
            .filter_map(|i| {
                let v = t * flux[i] + sigma * gauss();
                (v >= 10.0 * sigma).then(|| at(i, v))
            })
            .collect();
        let mut naive: Vec<f64> = member
            .iter()
            .map(|m| m.signal / anchor.iter().find(|a| a.x == m.x && a.y == m.y).expect("the star").signal)
            .collect();
        assert!(median(&mut naive) > 1.05 * t, "premise: the listed stars read high");
        let (_c, light) = run(&[(anchor.clone(), 3.0, 1.0), (member, 3.0, 1.0)], 0);
        assert!(rel(ratio(&light, 1), t) < 0.02, "{} against {t}", ratio(&light, 1));
    }

    /// The fitted flux reads 15 % low in one corner of the field and the frame shares stars there only: the light follows
    /// the disc sums.
    #[test]
    fn the_light_follows_the_disc_sums_not_the_fitted_flux() {
        let world = sky(300, 33);
        let mut member = fits_of(&world, &Shot::new(0.8, 3.0));
        member.retain(|f| f.x < 1000.0 && f.y < 700.0);
        member.iter_mut().for_each(|f| f.signal *= 0.85);
        let (_c, light) = run(&[shot(&world, 1.0), (member, 3.0, 1.0)], 0);
        assert!(rel(ratio(&light, 1), 0.8) < 1e-12, "{}", ratio(&light, 1));
    }

    /// A neighbour 7 anchor FWHM away is clear for the anchor (6 F) and not for a frame three times wider.
    #[test]
    fn a_neighbour_within_the_wider_frames_isolation_drops_the_star_there() {
        let world = sky(40, 34);
        let mut anchor = fits_of(&world, &Shot::new(1.0, 3.0));
        let near = StarFit { x: anchor[5].x + 7.0 * 3.0, ..anchor[5] };
        anchor.push(near);
        let narrow = anchor.clone();
        let wide = fits_of(&world, &Shot::new(1.0, 9.0));
        let (cands, light) = run(&[(anchor, 2.0, 1.0), (narrow, 2.0, 1.0), (wide, 6.0, 1.0)], 0);
        assert_eq!(cands.len(), 41, "the pair stands alone at the anchor's width");
        assert_eq!(light[1].unwrap().paired, 41);
        assert_eq!(light[2].unwrap().paired, 39, "neither of the pair is read on the wider frame");
    }

    #[test]
    fn one_variable_star_does_not_move_the_light() {
        let world = sky(10, 35);
        let mut member = fits_of(&world, &Shot::new(0.9, 3.0));
        member[4].signal *= 2.0;
        member[4].ap = member[4].ap.map(|v| v * 2.0);
        let (_c, light) = run(&[shot(&world, 1.0), (member, 3.0, 1.0)], 0);
        assert!(rel(ratio(&light, 1), 0.9) < 0.01, "{}", ratio(&light, 1));
    }

    /// The mean flux is the light over the frame's own median star size, not over the shared stars' sizes.
    #[test]
    fn the_mean_flux_reads_the_frames_median_star_area() {
        let world = sky(40, 36);
        let area = AREA_PER_FWHM2 * 9.0;
        let mut member = fits_of(&world, &Shot::new(1.0, 3.0));
        member.iter_mut().for_each(|f| f.area *= 1.69);
        // A hundred voters of the frame's ordinary size, matching no candidate.
        for i in 0..100 {
            member.push(fit_at(3000.0 + 100.0 * i as f64, 3000.0, 1.0, area, 3.0, V));
        }
        let (_c, light) = run(&[shot(&world, 1.0), (member, 3.0, 1.0)], 0);
        let f = light[1].expect("lit");
        assert!(rel(f.tmean_flux, f.tflux / area) < 1e-12, "{} against {}", f.tmean_flux, f.tflux / area);
    }

    #[test]
    fn two_shared_stars_give_no_light_and_three_do() {
        let world = sky(40, 37);
        for (n, lit) in [(2usize, false), (3, true)] {
            let member = fits_of(&world[..n], &Shot::new(1.0, 3.0));
            let (_c, light) = run(&[shot(&world, 1.0), (member, 3.0, 1.0)], 0);
            assert_eq!(light[1].is_some(), lit, "{n} stars");
        }
    }

    /// Every step of the ladder holds another share of the light in the member; the ratio names the step read.
    #[test]
    fn a_pair_is_read_at_the_first_step_at_or_over_three_wider_fwhm() {
        let world = sky(40, 38);
        // (anchor FWHM, member FWHM, step): 3 F = 4 px, just over 4, 6, 9, 24, 33 and 36 px
        for (fa, fm, k) in [(4.0 / 3.0, 1.0, 0), (1.34, 1.0, 1), (2.0, 1.5, 2), (2.0, 3.0, 3), (8.0, 2.0, 6), (2.0, 11.0, 6), (12.0, 2.0, 6)] {
            let anchor = fits_of(&world, &Shot::new(1.0, fa));
            let mut member = fits_of(&world, &Shot::new(1.0, fm));
            for f in &mut member {
                for (step, v) in f.ap.iter_mut().enumerate() {
                    *v *= 1.0 + step as f64;
                }
            }
            let (_c, light) = run(&[(anchor, fa, 1.0), (member, fm, 1.0)], 0);
            assert!(rel(ratio(&light, 1), 1.0 + k as f64) < 1e-12, "F {fa} / {fm}: {} at step {k}", ratio(&light, 1));
        }
    }

    /// A star with no sum at the pair's step (a disc past the plane, a hole) is not shared; a smaller step's does not stand in.
    #[test]
    fn a_star_without_the_sum_at_that_step_is_not_shared() {
        let world = sky(5, 40);
        let mut member = fits_of(&world, &Shot::new(0.5, 3.0));
        // 3 F = 9 px: step 3
        for f in &mut member[..2] {
            f.ap[3] = f64::NAN;
        }
        let (_c, light) = run(&[shot(&world, 1.0), (member.clone(), 3.0, 1.0)], 0);
        assert_eq!(light[1].expect("three others").paired, 3);
        assert!(rel(ratio(&light, 1), 0.5) < 1e-12);
        member[2].ap[3] = f64::NAN;
        let (_c, light) = run(&[shot(&world, 1.0), (member, 3.0, 1.0)], 0);
        assert!(light[1].is_none());
    }

    /// A negative disc sum of a shared star is noise and stays in the median.
    #[test]
    fn a_negative_disc_sum_stays_in_the_ratio() {
        let world = sky(5, 39);
        let mut member = fits_of(&world, &Shot::new(1.0, 3.0));
        member[0].ap = member[0].ap.map(|v| -v);
        member[1].ap = member[1].ap.map(|v| v * 0.5);
        let (_c, light) = run(&[shot(&world, 1.0), (member, 3.0, 1.0)], 0);
        assert_eq!(light[1].unwrap().paired, 5);
        assert!(rel(ratio(&light, 1), 1.0) < 1e-12);
    }

    /// A list that is not whole offers its rest fits to the light (a ratio needs no list weight) and not to the SNR gain.
    #[test]
    fn a_rest_fit_is_read_by_the_light_and_not_by_the_gains_pairing() {
        let world = sky(30, 21);
        let anchor = fits_of(&world, &Shot::new(1.0, 3.0));
        let mut member = anchor.clone();
        member[29].flags = StarFlags::VOTER;
        let map = identity();
        let cands = candidates(&plane(&anchor, &map, 3.0));
        let bound = MemberFrame { whole: false, ..plane(&member, &map, 3.0) };
        assert!(match_member(&cands, &bound)[29].is_none());
        assert_eq!(member_light(&cands, &bound).unwrap().paired, 30);
    }

    #[test]
    fn the_light_and_scale_spread_is_zero_when_they_agree() {
        assert!(light_scale_spread(&[(2.0, 1.0), (1.0, 2.0), (4.0, 0.5)]).unwrap() < 1e-12);
        assert!((light_scale_spread(&[(1.0, 1.0), (1.0, std::f64::consts::E)]).unwrap() - 0.5).abs() < 1e-12);
        assert_eq!(light_scale_spread(&[(1.0, 1.0)]), None);
    }
}
