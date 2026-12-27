//! The canvas a stack lies on is no data (Athenaeum issue #129): the same frames on a canvas of their own size, 4 times
//! and 25 times it, and turned by 45 degrees, give the same local-normalization scales, star list, noise and master
//! figures, and those of the known input. Every number is held to the input or to the same pixels measured alone, never
//! to another program.
#![cfg(feature = "stack")]

use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

use starloom::fits_writer::write_fits_f32;
use starloom::geometry::{Linear, LinearKind, PixelMap};
use starloom::integration::engine::EngineProgress;
use starloom::integration::io_policy::IoPolicy;
use starloom::resample::Interpolation;
use starloom::stacking::config::DrizzleKernel;
use starloom::stacking::crop::{crop_plane, largest_covered_rect};
use starloom::stacking::drizzle::{drizzle_group, DrizzleFrame, DrizzleInput, DrizzleProgress};
use starloom::stacking::integrate::{
    integrate_group, GroupInput, GroupProgress, IntegrationConfig, LocalNormalizationConfig, NormalizationConfig, StackFrame,
};
use starloom::stacking::ln::background::{BackgroundModel, TileTable, CLEANING};
use starloom::stacking::ln::{build_reference, normalize_frame, LnReferenceForDetection, LnScaleSeeds};
use starloom::stacking::measure::{measure_frame_full, measure_planes_diagnosed, MeasureOptions};
use starloom::stacking::psf_signal::StarFit;
use starloom::stacking::weights::FrameWeight;
use starloom::star_measure::PixelNoise;
use starloom::storage_class::StorageClass;
use starloom::test_support::{add_noise, moffat_stars_field};

const W: usize = 520;
const H: usize = 400;
const FWHM: f64 = 3.4;
const NOISE: f32 = 0.001;
/// Each frame's transparency: LN's scale of frame `i` is `1 / (GAIN[i] r)`, `r` the reference's own level.
const GAIN: [f64; 6] = [1.0, 0.9, 0.8, 1.1, 0.95, 0.85];
/// Sub-pixel dithers in the frame's own pixels: frame `i` holds the sky moved by `-DITHER[i]` and its map moves it back, so
/// no frame is resampled at whole pixels.
const DITHER: [(f64, f64); 6] = [(0.3, 0.4), (-1.6, 2.3), (2.4, -0.7), (-0.5, -2.6), (1.7, 1.5), (-2.8, 0.6)];

/// 63 stars, each 72 px or more inside the frame: local normalization keeps no star within 48 px of a coverage edge
/// (`LN_MASK_MARGIN_PX`, a square: 68 px on a frame turned by 45 degrees), and the plane's own border is no such edge, so
/// stars nearer it would be in the list on the frame's own canvas only.
fn stars() -> Vec<(f64, f64, f64)> {
    (0..63)
        .map(|k| {
            let (i, j) = (k % 9, k / 9);
            (74.0 + 46.0 * i as f64 + 0.7 * (k % 4) as f64, 74.0 + 41.0 * j as f64 + 0.6 * (k % 5) as f64, 0.06 + 0.03 * (k % 8) as f64)
        })
        .collect()
}

/// The map of a frame dithered by `(dx, dy)` onto a `cw x ch` canvas: the field's centre at its middle, turned by `deg`.
fn placed(cw: usize, ch: usize, deg: f64, (dx, dy): (f64, f64)) -> PixelMap {
    let (s, c) = deg.to_radians().sin_cos();
    let (fx, fy) = (W as f64 / 2.0 - dx, H as f64 / 2.0 - dy);
    let (gx, gy) = (cw as f64 / 2.0, ch as f64 / 2.0);
    PixelMap::linear(Linear {
        kind: LinearKind::Similarity,
        m: [[c, -s, gx - c * fx + s * fy], [s, c, gy - s * fx - c * fy], [0.0, 0.0, 1.0]],
    })
    .expect("a turn inverts")
}

fn one(w: f64) -> FrameWeight {
    FrameWeight { channels: vec![w], normalized: vec![w], mean: w, normalized_mean: w, missing: None }
}

struct Read {
    scales: Vec<f64>,
    matches: Vec<usize>,
    /// The master's noise, and the noise of the largest covered rectangle of the same master measured alone.
    noise: f64,
    noise_alone: f64,
    fwhm: f64,
    /// `sqrt(PSF SNR) x noise`: the stars' light the master measured.
    light: f64,
    snr: f64,
    gain: f64,
    drizzle_noise: f64,
    drizzle_fwhm: f64,
}

fn write(dir: &Path) -> Vec<PathBuf> {
    GAIN.iter()
        .enumerate()
        .map(|(i, &g)| {
            let drawn: Vec<_> = stars().iter().map(|&(x, y, a)| (x - DITHER[i].0, y - DITHER[i].1, a * g)).collect();
            let mut d = moffat_stars_field(W, H, &drawn, FWHM, 4.0, 0.03);
            add_noise(&mut d, NOISE, 900 + i as u64);
            let p = dir.join(format!("f{i}.fits"));
            write_fits_f32(&p, W, H, 1, &d, &[]).unwrap();
            p
        })
        .collect()
}

fn read(paths: &[PathBuf], dir: &Path, (cw, ch, deg): (usize, usize, f64), pool: &Arc<rayon::ThreadPool>) -> Read {
    let opts = MeasureOptions::for_test(9_000);
    let cancel = AtomicBool::new(false);
    let io = IoPolicy { storage: StorageClass::Local, band_budget_bytes: 1 << 26, prefetch_local: false, read_concurrency: 2 };
    let (frames, lists): (Vec<StackFrame>, Vec<Vec<Vec<StarFit>>>) = paths
        .iter()
        .enumerate()
        .map(|(i, p)| {
            let (measurement, fits) = measure_frame_full(p, None, &opts, Some(pool), &cancel, None).unwrap();
            let frame = StackFrame {
                path: p.clone(),
                map: placed(cw, ch, deg, DITHER[i]),
                measurement,
                weight: one(1.0),
                exposure_s: 60.0,
                date_obs: None,
                frame_id: i as i64 + 1,
                registered_path: None,
            };
            (frame, vec![fits])
        })
        .unzip();
    // the stars' true places on the canvas: where the master's PSF SNR and the gain are read
    let to_canvas = placed(cw, ch, deg, (0.0, 0.0));
    let common = vec![Some(stars().iter().map(|&(x, y, _)| to_canvas.forward_exact(x, y)).collect())];
    let (integration, normalization) = (IntegrationConfig::default(), NormalizationConfig::default());
    let input = GroupInput {
        psf_family: false,
        frames: &frames,
        reference: 0,
        width: cw,
        height: ch,
        channels: 1,
        interpolation: Interpolation::BicubicBSpline,
        clamping: 0.3,
        integration: &integration,
        normalization: &normalization,
        ln: None,
        rej: None,
        second_pass_bitmaps: false,
        coverage_map: true,
        stats_on_covered: true,
        common_stars: Some(&common),
    };
    let included: Vec<usize> = (0..frames.len()).collect();
    let reference = build_reference(&input, &included, 6, pool, &cancel, io, &|_, _| {}).unwrap();
    let cfg = LocalNormalizationConfig { enabled: true, scale: 256, ..Default::default() };
    let for_detection = LnReferenceForDetection::build_masked(&reference, &opts, Some(pool), &[]);
    let models = vec![BackgroundModel::fit(TileTable::measure(&reference.planes[0], cw, ch, &CLEANING, Some(pool)), cfg.scale).expect("a background")];
    let ln: Vec<_> = frames
        .iter()
        .zip(&lists)
        .map(|(f, list)| {
            normalize_frame(
                &reference, &for_detection, &models, f, LnScaleSeeds::Measured(list), &cfg, cfg.scale, &opts,
                Interpolation::BicubicBSpline, 0.3, &dir.join(format!("f{}.athln", f.frame_id)), Some(pool), &cancel,
            )
            .map(|o| (o.scale, o.matches))
            .unwrap_or_else(|e| {
                println!("{cw} x {ch} at {deg}: frame {} not normalized: {e}", f.frame_id);
                (f64::NAN, 0)
            })
        })
        .collect();

    let progress = GroupProgress { on_plane: &|_, _| {}, engine: EngineProgress { on_band: &|_, _, _, _| {}, on_combine: &|_, _, _, _| {} } };
    let out = integrate_group(&input, &opts, pool, &cancel, &progress, io).unwrap();
    let covered = largest_covered_rect(out.coverage.as_deref().unwrap(), cw, ch, 6).unwrap();
    let alone = |data: &[f32], rect: starloom::stacking::crop::CropRect, w: usize| {
        let sub = crop_plane(data, w, rect);
        pool.install(|| {
            measure_planes_diagnosed(1, rect.width, rect.height, &opts, None, PixelNoise::Mixed, None, None, |_| {
                Ok::<_, std::convert::Infallible>(std::borrow::Cow::Borrowed(sub.as_slice()))
            })
        })
        .unwrap()
        .remove(0)
        .measurement
        .channel
        .noise
    };
    let noise_alone = alone(&out.data, covered, cw);

    let (weight, pair) = ([1.0f64], [starloom::integration::stats::NormalizationPair::IDENTITY]);
    let dz_frames: Vec<DrizzleFrame<'_>> = frames
        .iter()
        .map(|f| DrizzleFrame { path: &f.path, map: &f.map, weight: &weight, output_pair: &pair, ln: None, rej: None, cfa: None })
        .collect();
    let dz = drizzle_group(
        &DrizzleInput {
            frames: &dz_frames,
            width: cw,
            height: ch,
            channels: 1,
            scale: 2,
            drop_shrink: 0.9,
            kernel: DrizzleKernel::default(),
            use_weights: true,
            use_rejection: false,
            use_local_normalization: false,
            write_weight_map: false,
            write_coverage: false,
            stats_on_covered: true,
            stats_area: out.measure_area.as_ref(),
            measure: &opts,
            ram_total_bytes: Some(64 << 30),
            force_exact_overlap_for_measurement: false,
        },
        pool,
        &cancel,
        &DrizzleProgress { on_frame: &|_, _| {} },
    )
    .unwrap();
    let (noise, snr) = (out.stats.master_noise[0], out.stats.master_psf_snr[0]);
    Read {
        scales: ln.iter().map(|l| l.0).collect(),
        matches: ln.iter().map(|l| l.1).collect(),
        noise,
        noise_alone,
        fwhm: out.stats.master_fwhm_px[0].unwrap_or(f64::NAN),
        light: snr.sqrt() * noise,
        snr,
        gain: out.stats.snr_gain[0],
        drizzle_noise: dz.stats.noise[0] / alone(&dz.data, covered.scaled(2), cw * 2),
        drizzle_fwhm: dz.stats.fwhm_px[0].unwrap_or(f64::NAN),
    }
}

#[test]
fn a_stack_reads_the_same_on_any_canvas() {
    let dir = tempfile::tempdir().unwrap();
    let paths = write(dir.path());
    let pool = Arc::new(rayon::ThreadPoolBuilder::new().num_threads(4).build().unwrap());
    let cases = [("1x", (W, H, 0.0)), ("4x", (2 * W, 2 * H, 0.0)), ("25x", (5 * W, 5 * H, 0.0)), ("4x at 45", (2 * W, 2 * H, 45.0)), ("25x at 45", (5 * W, 5 * H, 45.0))];
    let reads: Vec<(&str, Read)> = cases.iter().map(|&(n, c)| (n, read(&paths, dir.path(), c, &pool))).collect();
    println!("| canvas | worst LN scale off the input | pairs per frame | noise / the covered rectangle's alone | FWHM | stars' light | PSF SNR | SNR gain | drizzle noise / alone | drizzle FWHM |");
    let mut rows = Vec::new();
    for (name, r) in &reads {
        // against the input: scale_i x gain_i is one number, the reference's own level
        let level: Vec<f64> = r.scales.iter().zip(GAIN).map(|(s, g)| s * g).collect();
        let mean = level.iter().sum::<f64>() / level.len() as f64;
        let worst = level.iter().map(|l| (l / mean - 1.0).abs()).fold(0.0, |a: f64, b| if b.is_nan() || b > a { b } else { a });
        let ratio = r.noise / r.noise_alone;
        println!(
            "| {name} | {:.3} % | {:?} | {ratio:.3} | {:.3} | {:.4e} | {:.4e} | {:.3} | {:.3} | {:.3} |",
            100.0 * worst, r.matches, r.fwhm, r.light, r.snr, r.gain, r.drizzle_noise, r.drizzle_fwhm
        );
        rows.push((name, worst, ratio));
    }
    let first = &reads[0].1;
    for ((name, worst, ratio), (_, r)) in rows.iter().zip(&reads) {
        assert!(*worst < 0.005, "{name}: an LN scale is {worst} off the input");
        assert!((ratio - 1.0).abs() < 0.03, "{name}: noise {ratio} of the covered pixels' own");
        assert!((r.drizzle_noise - 1.0).abs() < 0.03, "{name}: drizzle noise {}", r.drizzle_noise);
        assert!((r.light / first.light - 1.0).abs() < 0.01, "{name}: the stars' light {} against {}", r.light, first.light);
        assert!((r.fwhm / first.fwhm - 1.0).abs() < 0.01, "{name}: FWHM {} against {}", r.fwhm, first.fwhm);
        assert_eq!(r.matches, vec![stars().len(); GAIN.len()], "{name}: every star is a pair of every frame");
        for (a, b) in r.scales.iter().zip(&first.scales) {
            assert!((a / b - 1.0).abs() < 0.005, "{name}: LN scale {a} against {b}");
        }
    }
    // the same dithers on a square canvas are resampled alike: the SNR and the gain are then the same too
    for (name, r) in &reads[1..3] {
        assert!((r.snr / first.snr - 1.0).abs() < 0.03, "{name}: PSF SNR {} against {}", r.snr, first.snr);
        assert!((r.gain / first.gain - 1.0).abs() < 0.02, "{name}: SNR gain {} against {}", r.gain, first.gain);
    }
}
