//! Tests that hold the stacking adapter to `star_measure`, the star-measurement module that lives in rustafits
//! (`astroimage::star_measure`): the adapter and the module must give the same answer on the same plane. They need the
//! stacking adapter and the integration engine, so they sit here and not in the module's own tests.

#[cfg(feature = "stack")]
#[test]
fn module_measure_equals_the_adapter_bit_for_bit() {
    use crate::stacking::measure::{measure_plane_detailed, MeasureOptions as AdapterOptions};
    use crate::star_measure::{measure_plane, MeasureOptions, ADU_SCALE};
    use crate::test_support::fixture_field;
    let (data, w, h) = fixture_field(2026_09_19, 1.0, 0.002); // 150 Gaussian stars, sigma 1.8 px, bg 0.08, noise 0.002
    let pm = measure_plane_detailed(&data, w, h, &AdapterOptions::for_test(9_000), None);
    let m = measure_plane(&data, w, h, &MeasureOptions::with_limit(9_000), None);
    let fits: Vec<_> = m.accepted().map(|s| s.fit.clone()).collect();
    // Debug strings: a fit without a ring sky carries NaN, which `==` never matches.
    assert_eq!(format!("{fits:?}"), format!("{:?}", pm.fits));
    assert_eq!(m.frame.beta, pm.channel.beta);
    assert_eq!(
        m.frame.fwhm_px.map(f64::to_bits),
        pm.channel.fwhm_px.map(f64::to_bits)
    );
    assert_eq!(m.noise.sigma / ADU_SCALE as f64, pm.channel.noise);
    assert_eq!(m.sky.median, pm.channel.median);
    assert_eq!(m.sky.scale, pm.channel.scale);
    assert_eq!(m.sky.noise_scale_high, pm.channel.noise_scale_high);
}

/// `star_measure::robust` against the integration engine's own copies.
mod robust {
    use crate::star_measure::robust::{erfc, erfinv, rcr};

    /// Gaussian samples of σ 1 (`star_measure::robust`'s test helper).
    fn gaussian(n: usize, seed: u64) -> Vec<f64> {
        let mut v = vec![0.0f32; n];
        crate::test_support::add_noise(&mut v, 1.0, seed);
        v.iter().map(|&x| x as f64).collect()
    }

    /// M4c Task 1: `integration::combine` carries a SECOND implementation of
    /// this module's `erfc`, `erfinv` and `rcr` — the integration tree is
    /// ungated and cannot import `stacking`, which is gated behind
    /// `render + solver`. Hold the two copies to the same answers so they
    /// cannot drift apart silently: the error functions bit-for-bit, and the
    /// RCR rejection over 50 random contaminated samples (reached through
    /// the public weighted combiner, whose survivor mask names exactly the
    /// samples the pixel-stack routine kept).
    #[test]
    fn integration_copies_agree_with_this_module() {
        use crate::integration::combine::{
            combine_pixel_weighted, mask_get, mask_words, IntegrationRecipe, Rejection,
        };
        use crate::integration::student_t;

        for i in -500..=500 {
            let x = i as f64 / 100.0;
            assert_eq!(
                erfc(x).to_bits(),
                student_t::erfc(x).to_bits(),
                "erfc({x}): {} vs {}",
                erfc(x),
                student_t::erfc(x)
            );
        }
        for i in -99..=99 {
            let x = i as f64 / 100.0;
            assert_eq!(
                erfinv(x).to_bits(),
                student_t::erfinv(x).to_bits(),
                "erfinv({x}): {} vs {}",
                erfinv(x),
                student_t::erfinv(x)
            );
        }

        let limit = 0.5;
        let mut scratch: Vec<f32> = Vec::new();
        for seed in 0..50u64 {
            // A clean Gaussian plus four distinct planted outliers.
            //
            // The two paths do NOT see the same numbers: `values` is
            // `Vec<f64>` and neither the Gaussian draws nor
            // `6.0 + 0.5·k + 0.01·seed` is f32-exact, so the pixel path's
            // `v as f32` rounds every sample. What makes the comparison
            // sound is that RCR's SURVIVOR SET is robust to that rounding
            // on these samples — the outliers sit whole units clear of the
            // clean population's spread and the survivors are nowhere near
            // the rejection boundary, so a ULP of f32 rounding cannot move
            // a sample across it. A disagreement here is therefore the
            // algorithm drifting apart, not the width; a fixture whose
            // samples crowded the boundary would need matched widths
            // instead.
            let mut values = gaussian(60, 1000 + seed);
            for k in 0..4 {
                values.push(6.0 + 0.5 * k as f64 + 0.01 * seed as f64);
            }
            let n = values.len();
            let mine = rcr(&values, limit);

            let out: Vec<f32> = values.iter().map(|&v| v as f32).collect();
            let mut work: Vec<(f32, u16)> = out
                .iter()
                .enumerate()
                .map(|(i, &v)| (v, i as u16))
                .collect();
            let weights = vec![1.0f32; n];
            let mut mask = vec![0u64; mask_words(n)];
            let (_, rejected, _) = combine_pixel_weighted(
                &mut work,
                &out,
                &weights,
                IntegrationRecipe::average(Rejection::Rcr { limit }),
                &mut mask,
                &mut scratch,
            );
            let theirs: Vec<bool> = (0..n).map(|i| mask_get(&mask, i)).collect();
            assert_eq!(rejected, mine.rejected, "seed {seed}: rejected count");
            assert_eq!(theirs, mine.kept, "seed {seed}: survivor set");
        }
    }
}
