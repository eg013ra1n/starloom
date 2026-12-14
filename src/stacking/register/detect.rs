//! Registration stars (spec 5.3): the frame's stored star list, chosen by its stored flags, then the saturation /
//! eccentricity / SNR cuts and the brightest-`maxStars` truncation. Nothing in starloom runs a detection of its own.

use super::DetectionConfig;
use crate::stacking::measure::ADU_SCALE;
use crate::stacking::psf_signal::StarFit;

/// Absolute saturation level in native `[0, 1]` units: a star whose
/// `peak + background` reaches it has a flat top and no usable centroid.
pub const SATURATION: f32 = 0.95;

/// One registration star: a point source of the frame's star list (a fit's centre, flux and widths).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Star {
    /// Centroid column in pixels: the detector's weighted mean of pixel column indices, so 0-based with integers at
    /// pixel centres, the crate's convention.
    pub x: f64,
    /// Centroid row in pixels: the weighted mean of pixel row indices, in the same convention as `x`.
    pub y: f64,
    /// Star flux in the plane's native normalized units (the detector's flux divided back by `ADU_SCALE`);
    /// the brightest-first sort key.
    pub flux: f64,
    /// Fitted centroid σ per axis (px) when the detector's refinement
    /// succeeded; `None` keeps the pass-1 centroid unweighted.
    pub sigma: Option<(f64, f64)>,
}

/// This detector's own saturation / eccentricity / SNR cuts (the filter
/// chain of the old detector), applied instead to an already
/// completed PSF fit (Tier C Task 2, spec §2.2.3) — originally shared by
/// Task 2 (LN maps Measure's fits through the registration instead of
/// re-detecting on the warped frame) and the still-pending Task 3
/// (Register reuses Measure's fits for mono frames). Measure's own
/// acceptance (`psf_signal::accept`: centroid tolerance, residual cap,
/// region containment) does not reject a saturated or elongated star the
/// way this module always has, so a caller that wants to treat a
/// `StarFit` list as if it had come through this detector needs this rule
/// applied explicitly.
///
/// **Fix round 2, ruling C-12**: Task 2's own LN path no longer calls this
/// — the diagnostics round (ruling C-11) found a Moffat fit's `signal` is
/// not warp-invariant (a fit on the native frame and a fit of the same
/// star on the warped frame integrate measurably different flux, worse
/// for undersampled stars), so LN now uses Measure's fits as SEED
/// POSITIONS ONLY and re-fits on the warped plane
/// (`stacking::ln::scale::relative_scale_from_seeds`), guarding against a
/// saturated WARPED pixel directly instead of re-checking the (irrelevant,
/// now-discarded) native flux this function was built to validate. Kept,
/// with its own tests intact, for Task 3's still-pending reuse — a mono
/// Register fit genuinely wants this exact rule.
///
/// `fit`'s `background`/`amplitude` are assumed `measure::ADU_SCALE`-scaled
/// — [`measure::measure_plane_with_seeds`] fits at exactly that scale
/// (the same convention `saturation` below already uses), so a `StarFit`
/// read back from a `fits` artifact needs no further conversion for this
/// check alone.
///
/// [`StarFit`] carries no raw detector SNR (there was no detection here —
/// the fit already exists), so this uses `1 / residual` as a proxy:
/// [`StarFit::residual`] is `sqrt(cost/n) / amplitude`, the fit's own RMS
/// residual as a fraction of its amplitude, so its reciprocal reads as an
/// amplitude-to-noise ratio in the same spirit as a detector SNR — not
/// numerically identical to `astroimage`'s own per-star SNR, but it cuts
/// the same population: a fit whose noise is a large fraction of its own
/// signal.
pub(crate) fn passes_register_cuts(fit: &StarFit, cfg: &DetectionConfig) -> bool {
    let saturation = (SATURATION * ADU_SCALE) as f64;
    if fit.background + fit.amplitude >= saturation {
        return false;
    }
    if fit.eccentricity() > cfg.max_eccentricity as f64 {
        return false;
    }
    let snr = if fit.residual > 0.0 {
        1.0 / fit.residual
    } else {
        f64::INFINITY
    };
    if snr < cfg.min_snr as f64 {
        return false;
    }
    true
}

/// Gaussian FWHM -> sigma, `2 * sqrt(2 * ln 2)` — the same conversion
/// rustafits' own fast detector uses for `FastStar::sx`/`sy` (`sigma_x =
/// FWHM_x / 2.3548`), so a fit-derived star's [`Star::sigma`] carries the
/// same per-axis meaning a freshly detected one would, for `align.rs`'s
/// weighted pairing (`pair_projected`) to use identically either way.
const FWHM_TO_SIGMA: f64 = 2.354_820_045_030_949_3;

/// Turn the frame's star list into its registration stars (spec 5.3): the weight-1 fits chosen by the stored flags
/// and never by testing a weight (F2 #8), [`passes_register_cuts`] applied per fit, sorted brightest-first and
/// truncated to `max_stars`.
///
/// `whole` is the list's stored flag. A whole list has every weight 1 and registration reads every accepted fit. A
/// list that binds (is not whole) carries the block, the fits with the `BLOCK` bit: the fits visited until the
/// brightest voters are counted, the same stars in every frame of a group. A rest fit is a per-frame sample and
/// would match poorly across frames, so it is left out. A mono frame's list and an OSC frame's alike: an OSC list's
/// positions are native mosaic pixels, which are the debayered image's own.
///
/// [`Star::flux`] is `fit.signal / ADU_SCALE` (ruling C-18, item 2): a [`StarFit`]'s fields are ADU-scaled
/// (`measure` fits at exactly that scale), where a [`Star`] is in the native `[0, 1]`-ish domain, so a caller that
/// reads `Star.flux` absolutely and not as a same-list ranking key gets the native figure.
///
/// `pub` for the star measurement lab's probe (Athenaeum's `star_probe` example); the run calls it from inside the
/// crate.
pub fn stars_from_fits(
    fits: &[StarFit],
    whole: bool,
    cfg: &DetectionConfig,
    max_stars: usize,
) -> Vec<Star> {
    let mut stars: Vec<Star> = fits
        .iter()
        .filter(|fit| whole || fit.flags.block())
        .filter(|fit| passes_register_cuts(fit, cfg))
        .map(|fit| {
            let (sx, sy) = (fit.fwhm_x / FWHM_TO_SIGMA, fit.fwhm_y / FWHM_TO_SIGMA);
            Star {
                x: fit.x,
                y: fit.y,
                flux: fit.signal / ADU_SCALE as f64,
                sigma: (sx > 0.0 && sy > 0.0).then_some((sx, sy)),
            }
        })
        .collect();
    stars.sort_by(|a, b| b.flux.total_cmp(&a.flux));
    stars.truncate(max_stars);
    stars
}

#[cfg(test)]
/// A [`StarFit`] with every field defaulted to a "good" value — the
/// tests below flip exactly one field per case.
pub(crate) fn good_fit() -> StarFit {
    StarFit {
        x: 100.0,
        y: 100.0,
        background: 100.0,
        amplitude: 5000.0,
        fwhm_x: 3.0,
        fwhm_y: 3.0,
        fwtm_x: 6.0,
        fwtm_y: 6.0,
        theta: 0.0,
        beta: 4.0,
        residual: 0.02,
        signal: 40000.0,
        area: 28.0,
        peak5: f64::NAN,
        sky_ring: f64::NAN,
        sky_ring_sigma: f64::NAN,
        sky_ring_n: 0,
        ap_sum: f64::NAN,
        snr: f64::NAN,
        hfr: f64::NAN,
        flags: crate::star_measure::StarFlags::default(),
        fwhm_eff: None,
        pre_snr: None,
        sigma_d: None,
        weight: 1.0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::star_measure::StarFlags;

    #[test]
    fn passes_register_cuts_keeps_a_good_fit() {
        assert!(passes_register_cuts(
            &good_fit(),
            &DetectionConfig::default()
        ));
    }

    #[test]
    fn passes_register_cuts_drops_a_saturated_fit() {
        let saturated = StarFit {
            // background + amplitude just over `SATURATION * ADU_SCALE`.
            background: 1000.0,
            amplitude: (SATURATION * ADU_SCALE) as f64,
            ..good_fit()
        };
        assert!(!passes_register_cuts(
            &saturated,
            &DetectionConfig::default()
        ));
    }

    #[test]
    fn passes_register_cuts_drops_an_elongated_fit() {
        let elongated = StarFit {
            fwhm_x: 10.0,
            fwhm_y: 1.0,
            ..good_fit()
        };
        assert!(elongated.eccentricity() > DetectionConfig::default().max_eccentricity as f64);
        assert!(!passes_register_cuts(
            &elongated,
            &DetectionConfig::default()
        ));
    }

    #[test]
    fn passes_register_cuts_drops_a_low_snr_fit() {
        // `1 / residual` proxy below `min_snr` (10.0 by default): a
        // residual of 0.5 gives an "SNR" of 2.
        let noisy = StarFit {
            residual: 0.5,
            ..good_fit()
        };
        assert!(!passes_register_cuts(&noisy, &DetectionConfig::default()));
    }

    #[test]
    fn stars_from_fits_converts_position_flux_and_sigma() {
        let fit = good_fit();
        let stars = stars_from_fits(&[fit], true, &DetectionConfig::default(), 10);
        assert_eq!(stars.len(), 1);
        let s = &stars[0];
        assert_eq!((s.x, s.y), (fit.x, fit.y));
        // Ruling C-18, item 2: native domain (`fit.signal / ADU_SCALE`),
        // the SAME domain the old detector stored (`s.flux / ADU_SCALE`) —
        // not the raw ADU-scaled `fit.signal`, which `ln::scale::to_seed`
        // (and any other caller reading `Star.flux` absolutely, not just
        // as a same-list ranking key) would otherwise read ~65535x too
        // large.
        assert_eq!(s.flux, fit.signal / ADU_SCALE as f64);
        assert!(
            s.flux < 2.0,
            "a fit-derived flux must be native-domain like a detected one, not ADU-scaled: {}",
            s.flux
        );
        let (sx, sy) = s.sigma.expect("a well-formed fwhm carries a sigma");
        assert!((sx - fit.fwhm_x / FWHM_TO_SIGMA).abs() < 1e-12);
        assert!((sy - fit.fwhm_y / FWHM_TO_SIGMA).abs() < 1e-12);
    }

    #[test]
    fn stars_from_fits_drops_what_passes_register_cuts_would_drop() {
        let saturated = StarFit {
            background: 1000.0,
            amplitude: (SATURATION * ADU_SCALE) as f64,
            ..good_fit()
        };
        let elongated = StarFit {
            fwhm_x: 10.0,
            fwhm_y: 1.0,
            ..good_fit()
        };
        let stars = stars_from_fits(
            &[good_fit(), saturated, elongated],
            true,
            &DetectionConfig::default(),
            10,
        );
        assert_eq!(stars.len(), 1, "only the good fit must survive: {stars:?}");
    }

    #[test]
    fn stars_from_fits_sorts_brightest_first_and_truncates() {
        let dim = StarFit {
            signal: 10.0,
            ..good_fit()
        };
        let bright = StarFit {
            signal: 90.0,
            ..good_fit()
        };
        let mid = StarFit {
            signal: 50.0,
            ..good_fit()
        };
        let stars = stars_from_fits(&[dim, bright, mid], true, &DetectionConfig::default(), 2);
        assert_eq!(stars.len(), 2);
        // Native domain (ruling C-18, item 2) — divided by `ADU_SCALE`,
        // but the ORDER (and which two of the three survive truncation)
        // is unaffected by that positive monotonic rescale.
        assert_eq!(stars[0].flux, 90.0 / ADU_SCALE as f64);
        assert_eq!(stars[1].flux, 50.0 / ADU_SCALE as f64);
    }

    /// A fit of a list that binds, with the block bit set or not.
    fn listed(x: f64, block: bool) -> StarFit {
        let flags = if block { StarFlags::VOTER | StarFlags::BLOCK } else { StarFlags::VOTER };
        StarFit { x, flags, ..good_fit() }
    }

    /// Spec 5.3: a list that is not whole carries a block, the same stars in every frame of a group, and registration
    /// reads the block only: a rest fit is a per-frame sample and would match poorly across frames.
    #[test]
    fn a_binding_list_gives_registration_its_block_only() {
        let fits = [listed(10.0, true), listed(20.0, false), listed(30.0, true), listed(40.0, false)];
        let stars = stars_from_fits(&fits, false, &DetectionConfig::default(), 100);
        let mut xs: Vec<f64> = stars.iter().map(|s| s.x).collect();
        xs.sort_by(f64::total_cmp);
        assert_eq!(xs, vec![10.0, 30.0], "only the BLOCK fits of a list that is not whole");
    }

    /// A whole list carries every weight 1 and no block bit is needed: every accepted fit is read, whatever its flags.
    #[test]
    fn a_whole_list_gives_registration_every_accepted_fit() {
        let fits = [listed(10.0, true), listed(20.0, false), listed(30.0, true), listed(40.0, false)];
        let stars = stars_from_fits(&fits, true, &DetectionConfig::default(), 100);
        assert_eq!(stars.len(), 4);
        // A fit that was never a voter is read too: the choice is the stored flags, never the weight's value.
        let plain = StarFit { x: 50.0, flags: StarFlags::default(), weight: 1.0, ..good_fit() };
        assert_eq!(stars_from_fits(&[plain], true, &DetectionConfig::default(), 100).len(), 1);
    }

    /// The choice is made by the stored `whole` flag and the `BLOCK` bit, never by testing a weight: a block fit
    /// whose stored weight is not 1 is still in, a rest fit whose weight reads 1 is still out.
    #[test]
    fn the_block_is_chosen_by_the_flag_not_by_the_weight() {
        let block_light = StarFit { weight: 0.37, ..listed(10.0, true) };
        let rest_one = StarFit { weight: 1.0, ..listed(20.0, false) };
        let stars = stars_from_fits(&[block_light, rest_one], false, &DetectionConfig::default(), 100);
        assert_eq!(stars.len(), 1);
        assert_eq!(stars[0].x, 10.0);
    }

    /// The eccentricity cut reads the fit's raw `StarFit::eccentricity()` against `max_eccentricity`; the Rice-debiased
    /// figure of the shape statistic (which `sigma_d` feeds) never loosens it.
    #[test]
    fn registration_cuts_read_the_raw_eccentricity() {
        let cfg = DetectionConfig::default();
        let fit = StarFit { fwhm_x: 7.0, fwhm_y: 2.0, sigma_d: Some(0.6), ..good_fit() };
        assert!(fit.eccentricity() > cfg.max_eccentricity as f64, "the raw figure is over the cut: {}", fit.eccentricity());
        assert!(!passes_register_cuts(&fit, &cfg), "a large sigma_d, which a debias would read, changes nothing");
        let round = StarFit { fwhm_x: 3.0, fwhm_y: 2.6, sigma_d: Some(0.6), ..good_fit() };
        assert!(round.eccentricity() <= cfg.max_eccentricity as f64);
        assert!(passes_register_cuts(&round, &cfg));
    }
}
