//! Registration stars (spec 5.3): the frame's stored star list, chosen by its stored flags, then the eccentricity / SNR
//! cuts and the brightest-`maxStars` truncation. Nothing in starloom runs a detection of its own.
//!
//! # Clipped stars (Athenaeum #37)
//!
//! Registration keeps the clipped stars. Rustafits' per-star clipped-star test (Athenaeum #35) flags a star whose pixels
//! reach its own clip level as `SATURATED` and fits it without those pixels, so its centre does not lean on a flat top;
//! other programs keep such stars for registration (Siril's documentation says that removing them "can break
//! registration"; PixInsight's StarAlignment and ASTAP read them too). A list the star limit cut carries the `BLOCK` fits,
//! and `BLOCK` is also on the flagged clipped stars fitted apart (rustafits sets it on the fits that ran): registration
//! reads the `BLOCK` fits, and tells the clipped stars it keeps by that bit, never by `SATURATED`, which a rest fit
//! whose window meets a clipped pixel carries too. It applies no absolute amplitude cut of its own: the old one
//! (a fitted `background + amplitude` of 0.95 of full scale) was not a test of clipping, because an undersampled,
//! unclipped star's fitted peak passes the level (on the LDN 1217 set at limit 1000 it refused 273 of 506 block fits a
//! frame, none of them flagged clipped), and the clipped ones are already told apart by their flag. The eccentricity
//! and SNR cuts stay, and they are rustafits' [`BlockFloor::keeps`], the predicate the star limit's block floor counts
//! with, so the block holds registration's budget of the stars it keeps.

use super::DetectionConfig;
use crate::stacking::measure::ADU_SCALE;
use crate::star_measure::BlockFloor;
use crate::stacking::psf_signal::StarFit;

/// Absolute saturation level in native `[0, 1]` units: a pixel at or above it has a flat top and no usable value. Local
/// normalization's guard on the warped plane reads it (`ln::scale::warped_pixel_is_saturated`); registration reads no
/// absolute level since Athenaeum #37 (a fit's clipping is its `SATURATED` flag).
pub const SATURATION: f32 = 0.95;

/// One registration star: a point source of the frame's star list (a fit's centre, flux and widths).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Star {
    /// Centroid column in pixels: the fit's centre, so 0-based with integers at pixel centres, the crate's convention.
    pub x: f64,
    /// Centroid row in pixels: the weighted mean of pixel row indices, in the same convention as `x`.
    pub y: f64,
    /// Star flux in the plane's native normalized units (the fit's `signal` divided back by `ADU_SCALE`);
    /// the brightest-first sort key.
    pub flux: f64,
    /// Fitted centroid σ per axis (px) when the fit gave one; `None` leaves the centroid unweighted.
    pub sigma: Option<(f64, f64)>,
}

/// Registration's eccentricity / SNR cuts, applied to a frame's stored PSF fit (spec 5.3): registration runs no detection of
/// its own, so these cuts are what keeps an elongated or noisy fit out of the alignment. Measure's own acceptance
/// (`psf_signal::accept`: centroid tolerance, residual cap, region containment) does not reject an elongated star, so the
/// rule is applied here explicitly. There is no amplitude cut: a clipped star is the `SATURATED` flag's, and registration
/// keeps it (the module doc; Athenaeum #37). LN reads the list's fits as seed positions only and re-fits on the warped
/// plane (ruling C-12: a Moffat fit's `signal` is not warp-invariant); it does not call this.
///
/// [`StarFit`] carries no raw detection SNR (nothing is detected here), so this uses `1 / residual` as a proxy:
/// [`StarFit::residual`] is `sqrt(cost/n) / amplitude`, the fit's own RMS residual as a fraction of its amplitude, so
/// its reciprocal reads as an amplitude-to-noise ratio. It cuts a fit whose noise is a large fraction of its own signal.
pub(crate) fn passes_register_cuts(fit: &StarFit, cfg: &DetectionConfig) -> bool {
    // rustafits' predicate, the one the measurement's block floor counts with (`AlgorithmConfig::block_floor` builds the
    // same from the same two numbers): the two cannot differ
    BlockFloor {
        stars: 0,
        max_eccentricity: f64::from(cfg.max_eccentricity),
        min_fit_snr: f64::from(cfg.min_snr),
    }
    .keeps(fit)
}

/// Gaussian FWHM -> sigma, `2 * sqrt(2 * ln 2)` — the same conversion
/// rustafits' own fast detector uses for `FastStar::sx`/`sy` (`sigma_x =
/// FWHM_x / 2.3548`), so a fit-derived star's [`Star::sigma`] carries the
/// same per-axis meaning a freshly detected one would, for `align.rs`'s
/// weighted pairing (`pair_projected`) to use identically either way.
const FWHM_TO_SIGMA: f64 = 2.354_820_045_030_949_3;

/// Turn the frame's star list into its registration stars (spec 5.3): the fits chosen by the stored flags and never by
/// testing a weight (F2 #8), `passes_register_cuts` applied per fit, sorted brightest-first and truncated to
/// `max_stars`.
///
/// `whole` is the list's stored flag. A whole list has every weight 1 and registration reads every fit of it. A list that
/// binds (is not whole) carries the `BLOCK` fits: the fits visited until the brightest voters are counted (⌈N / 2⌉) and
/// the fits registration keeps (its budget, [`AlgorithmConfig::block_floor`](crate::stacking::config::AlgorithmConfig::block_floor)),
/// so the block holds the budget whatever the star limit, the same stars in every frame of a group; and the clipped stars
/// the per-star test of Athenaeum #35 flagged `SATURATED` and fitted apart without their clipped pixels, which rustafits
/// marks `BLOCK` too (the test reads the detection's data only, so they are the same stars in every frame; clipped stars
/// are what other programs register on, and a field with few unclipped stars would otherwise have none to register by).
/// A rest fit is a per-frame sample and would match poorly across frames, so it is left out, whatever else it carries:
/// the `SATURATED` bit of a rest fit whose window met a clipped pixel is not read. A mono frame's list and an OSC
/// frame's alike: an OSC list's positions are native mosaic pixels, which are the debayered image's own.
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
        ap: [f64::NAN; crate::star_measure::photometry::DISC_STEPS],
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

    /// Athenaeum #37: there is no absolute amplitude cut. A fit whose fitted `background + amplitude` is above 0.95 of full
    /// scale and which is not flagged clipped (an undersampled, unclipped star) is kept; before, it was refused.
    #[test]
    fn passes_register_cuts_keeps_an_unflagged_fit_whose_fitted_peak_is_over_the_old_level() {
        let high = StarFit {
            background: 1000.0,
            amplitude: (SATURATION * ADU_SCALE) as f64,
            ..good_fit()
        };
        assert!(high.background + high.amplitude >= (SATURATION * ADU_SCALE) as f64);
        assert!(!high.flags.saturated());
        assert!(passes_register_cuts(&high, &DetectionConfig::default()));
        // and the stars of a list: read, whole or binding (a block fit)
        let block = StarFit { flags: StarFlags::VOTER | StarFlags::BLOCK, ..high };
        for (fits, whole) in [(vec![high], true), (vec![block], false)] {
            assert_eq!(stars_from_fits(&fits, whole, &DetectionConfig::default(), 10).len(), 1);
        }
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
        // not the raw ADU-scaled `fit.signal`, which any caller reading
        // `Star.flux` absolutely (not just as a same-list ranking key)
        // would otherwise read ~65535x too large.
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
        let noisy = StarFit {
            residual: 0.5,
            ..good_fit()
        };
        let elongated = StarFit {
            fwhm_x: 10.0,
            fwhm_y: 1.0,
            ..good_fit()
        };
        let stars = stars_from_fits(
            &[good_fit(), noisy, elongated],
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

    /// Athenaeum #37 (Codex r1 P2-4): a clipped star fitted apart carries `SATURATED` and `BLOCK`, and is read on a
    /// binding list beside the block. A rest fit that is `SATURATED` alone (its window met a clipped pixel) is a
    /// per-frame sample: it is not read, whatever its bit says. A clipped fit alone gives registration its star.
    #[test]
    fn a_binding_list_gives_registration_its_clipped_fits_by_block_and_not_a_saturated_rest_fit() {
        let clipped = StarFit { flags: StarFlags::SATURATED | StarFlags::BLOCK, ..listed(20.0, false) };
        let sat_rest = StarFit { flags: StarFlags::VOTER | StarFlags::SATURATED, ..listed(40.0, false) };
        let rest = listed(50.0, false);
        let fits = [listed(10.0, true), clipped, listed(30.0, true), sat_rest, rest];
        let stars = stars_from_fits(&fits, false, &DetectionConfig::default(), 100);
        let mut xs: Vec<f64> = stars.iter().map(|s| s.x).collect();
        xs.sort_by(f64::total_cmp);
        assert_eq!(xs, vec![10.0, 20.0, 30.0], "the block and the clipped fit, not a rest fit, flagged or not");
        // a rest fit flagged SATURATED is not read
        assert!(stars_from_fits(&[sat_rest], false, &DetectionConfig::default(), 100).is_empty());
        // a clipped fit alone: registration still has the star
        assert_eq!(stars_from_fits(&[clipped], false, &DetectionConfig::default(), 100).len(), 1);
        // a whole list reads every fit, as before
        assert_eq!(stars_from_fits(&fits, true, &DetectionConfig::default(), 100).len(), 5);
    }

    /// The eccentricity cut still applies to a clipped fit: an elongated flagged fit is cut.
    #[test]
    fn an_elongated_clipped_fit_is_cut() {
        let cfg = DetectionConfig::default();
        let flags = StarFlags::SATURATED | StarFlags::BLOCK;
        let elongated = StarFit { fwhm_x: 10.0, fwhm_y: 1.0, flags, ..good_fit() };
        assert!(elongated.eccentricity() > cfg.max_eccentricity as f64);
        assert!(!passes_register_cuts(&elongated, &cfg));
        assert!(stars_from_fits(&[elongated], false, &cfg, 100).is_empty());
        assert!(stars_from_fits(&[elongated], true, &cfg, 100).is_empty());
        // and so does a noisy one
        let noisy = StarFit { residual: 0.5, flags, ..good_fit() };
        assert!(stars_from_fits(&[noisy], false, &cfg, 100).is_empty());
    }

    /// Codex r1 P1-1: registration's cuts and the block floor's count are one predicate. A fit passes the one exactly
    /// when the other keeps it, at the config's own two numbers.
    #[test]
    fn registrations_cuts_are_the_block_floors_predicate() {
        let cfg = DetectionConfig::default();
        let floor = BlockFloor {
            stars: 1,
            max_eccentricity: f64::from(cfg.max_eccentricity),
            min_fit_snr: f64::from(cfg.min_snr),
        };
        for (fx, fy, residual) in [(3.0, 3.0, 0.02), (10.0, 1.0, 0.02), (3.0, 3.0, 0.5), (3.0, 3.0, 0.1), (3.0, 3.0, 0.0), (6.0, 3.0, 0.01)] {
            let fit = StarFit { fwhm_x: fx, fwhm_y: fy, residual, ..good_fit() };
            assert_eq!(passes_register_cuts(&fit, &cfg), floor.keeps(&fit), "{fx} {fy} {residual}");
        }
    }

    /// Athenaeum #37, Codex r2 P2-3: the floor counts at the precision registration reads. A list is stored with its
    /// widths and residuals as `f32`; a fit the floor counts must be one registration keeps after `read_fits`. A residual
    /// of `0.1_f64` with `minSnr` 10 reads back as `0.100000001...` and is cut by registration, so the floor must not
    /// count it; the floor and `passes_register_cuts` agree on every fit, before and after the round trip.
    #[test]
    fn the_floor_and_registrations_cuts_agree_at_the_precision_of_a_stored_list() {
        use crate::stacking::fits_artifact::{read_fits, write_fits};
        let cfg = DetectionConfig { max_eccentricity: 0.866, ..DetectionConfig::default() };
        assert_eq!(cfg.min_snr, 10.0);
        let floor = BlockFloor {
            stars: 1,
            max_eccentricity: f64::from(cfg.max_eccentricity),
            min_fit_snr: f64::from(cfg.min_snr),
        };
        let fits = [
            StarFit { residual: 0.1, ..good_fit() },
            StarFit { residual: 0.099, ..good_fit() },
            StarFit { residual: 0.125, ..good_fit() },
            StarFit { fwhm_x: 3.0, fwhm_y: 1.4, ..good_fit() },
            StarFit { fwhm_x: 3.0, fwhm_y: 1.6, ..good_fit() },
        ];
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("boundary.athf");
        write_fits(&path, true, &fits).unwrap();
        let back = read_fits(&path).unwrap().fits;
        let counted: Vec<bool> = fits.iter().map(|f| floor.keeps(f)).collect();
        assert_eq!(counted, vec![false, true, false, false, true], "0.1 reads back over 0.1: 1 / residual under 10");
        assert_eq!(counted, back.iter().map(|f| passes_register_cuts(f, &cfg)).collect::<Vec<_>>());
        assert_eq!(counted, back.iter().map(|f| floor.keeps(f)).collect::<Vec<_>>(), "idempotent on a read-back fit");
        // and a stored list's stars are the counted fits: registration reads exactly the ones the floor kept
        assert_eq!(stars_from_fits(&back, true, &cfg, 100).len(), counted.iter().filter(|&&k| k).count());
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
