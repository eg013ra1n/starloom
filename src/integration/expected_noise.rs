//! The rejection of a stack too small for its own scatter to say anything (3 to 7 frames, Athenaeum issue #155): a sample
//! is cut when it stands further from the pixel's median than its expected noise and the seeing allow.
//!
//! The noise is that of IRAF's `ccdclip` (the CCD equation, Newberry 1991): the variance of the frame's sky and the
//! photon variance of the light on top of it. For the stars, whose cores the seeing moves by far more than their noise,
//! there are two tolerances in place of `ccdclip`'s fixed sensitivity term:
//!
//! - the share of a star's light by which its peak differs between a frame and the group's typical one, from the FWHMs
//!   Measure found. It is a known difference, so it is added to the limit;
//! - [`SLOPE_SHARE`] of the step between neighbouring pixels of the median image, for what a fraction of a pixel's
//!   shift or a debayer does to a steep star: the derivative term of AstroDrizzle's `driz_cr`. It is a random error, so
//!   it adds in quadrature, as `ccdclip`'s terms do.
//!
//! The sky level, its noise and the gain come from Measure, the scale from the normalization. What none of them says is how
//! much of that noise is left in a registered sample: the resampling averages it away (a cubic B-spline leaves 0.48 of a
//! white noise), and a debayered plane's is not white (0.7 to 1.0 left on real colour frames). [`ExpectedNoise::factor`]
//! reads that one number off the group itself. The methods were read, the code is ours; README, References.
//!
//! **The noise decides alone only for a frame of which everything the model rests on is known**: its gain, that the frames
//! are compared by the stars' light, its FWHM. Any other loses a sample only when the percentile clip would cut it too
//! ([`FrameNoise::percentile`]; the group driver decides). The two fail in opposite places: the percentile clip cuts sound
//! samples where the level is low, and what the model is not told of grows with the level.

use std::sync::atomic::AtomicBool;

use super::banded::BandPlanes;
use super::engine::LocalNormRowFactory;
use super::source::FrameSource;
use super::stats::{NormalizationPair, MAD_TO_SIGMA};
use super::IntegrationError;

/// The share of the step between neighbouring pixels a sample may be off by: `driz_cr_scale` of AstroDrizzle, the default
/// of its first pass.
const SLOPE_SHARE: f32 = 1.2;

/// [`ExpectedNoise::factor`] reads this many strips of [`STRIP_ROWS`] rows, spread evenly over the height: on a frame
/// 6 000 pixels wide 384 000 pixels, which give a median to about 0.3 %.
const STRIPS: usize = 16;
const STRIP_ROWS: usize = 4;

/// What one frame of a stack is expected to differ from the others by, on one plane, in the frame's own units.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FrameNoise {
    /// The frame's sky level.
    pub sky: f32,
    /// The standard deviation of a pixel at that level.
    pub noise: f32,
    /// The photon variance per unit of light above the sky, `1 / gain`; 0 when the gain is not known.
    pub per_light: f32,
    /// For a frame of which not everything the model rests on is known, the shares of a pixel's median by which its sample
    /// may in any case stand below and above it, as [`Rejection::PercentileClip`](super::combine::Rejection::PercentileClip)
    /// has them. `None` = all of it is known, and the noise alone decides.
    pub percentile: Option<(f32, f32)>,
    /// The FWHM of its stars, in pixels of the output; `None` when none was measured.
    pub fwhm: Option<f32>,
}

/// The expected noise of every frame of a stack, in the source's frame order, on one plane.
#[derive(Debug, Clone, PartialEq)]
pub struct ExpectedNoise {
    /// One entry per frame.
    pub frames: Vec<FrameNoise>,
    /// How far a star's light reaches along a row, in pixels. What stands above the lowest median within this distance
    /// is a star's light; what does not (sky, nebula, the disc of a galaxy) gets no tolerance for the seeing.
    pub star_reach: usize,
}

impl ExpectedNoise {
    /// The expected variance of frame `i`'s sample, normalized by `pair`, where the true value is `centre`.
    #[inline]
    fn variance(&self, i: usize, pair: NormalizationPair, centre: f32) -> f32 {
        let f = &self.frames[i];
        let a = pair.scale;
        let light = (centre - pair.offset - a * f.sky).max(0.0);
        a * a * f.noise * f.noise + a * light * f.per_light
    }

    /// The share of the expected noise the registered, normalized samples really have: over a sample of the rows, the
    /// difference between two frames of a pixel in units of the deviation the model gives it, its median absolute value
    /// as a standard deviation. 1 when nothing could be compared.
    ///
    /// A difference holds no structure of the sky. What two frames share (a pattern of the dark) is not in it, nor in what
    /// the rejection compares; an offset the normalization left between them is in both.
    pub(super) fn factor<S: FrameSource + ?Sized>(
        &self,
        src: &S,
        global: &[NormalizationPair],
        local: &[(usize, &LocalNormRowFactory<'_>)],
        range: (Option<f32>, Option<f32>),
        concurrency: usize,
        cancel: &AtomicBool,
    ) -> Result<f32, IntegrationError> {
        let (w, h, n) = (src.width(), src.height(), src.frame_count());
        let rows = STRIP_ROWS.min(h);
        let strips = STRIPS.min(h.div_ceil(rows));
        let mut planes = BandPlanes::new(src);
        let mut grids: Vec<_> = local.iter().map(|&(i, f)| (i, f(), vec![0f32; w], vec![0f32; w])).collect();
        let mut pairs = global.to_vec();
        let mut present: Vec<(f32, usize)> = Vec::with_capacity(n);
        let mut values: Vec<f32> = Vec::with_capacity(n);
        let mut ratios: Vec<f32> = Vec::with_capacity(strips * rows * w * n.saturating_sub(1));
        for k in 0..strips {
            let y0 = ((2 * k + 1) * h / (2 * strips)).saturating_sub(rows / 2).min(h - rows);
            src.read_band_with_progress(y0, rows, &mut planes, concurrency, &|_| {}, cancel)?;
            for row in 0..rows {
                for (_, eval, a, b) in grids.iter_mut() {
                    eval(y0 + row, a, b);
                }
                for x in 0..w {
                    for (i, _, a, b) in &grids {
                        pairs[*i] = NormalizationPair { scale: a[x], offset: b[x] };
                    }
                    present.clear();
                    for (i, pair) in pairs.iter().enumerate() {
                        let raw = planes.sample(i, row * w + x);
                        let v = pair.apply(raw);
                        if v.is_finite() && in_range(raw, range) {
                            present.push((v, i));
                        }
                    }
                    if present.len() < 2 {
                        continue;
                    }
                    values.clear();
                    values.extend(present.iter().map(|p| p.0));
                    let centre = median(&mut values);
                    for two in present.windows(2) {
                        let ((u, i), (v, j)) = (two[0], two[1]);
                        let variance = self.variance(i, pairs[i], centre) + self.variance(j, pairs[j], centre);
                        ratios.push((u - v).abs() / variance.sqrt());
                    }
                }
            }
        }
        if ratios.is_empty() {
            return Ok(1.0);
        }
        let middle = ratios.len() / 2;
        let factor = *ratios.select_nth_unstable_by(middle, f32::total_cmp).1 * MAD_TO_SIGMA;
        Ok(if factor > 0.0 && factor.is_finite() { factor } else { 1.0 })
    }
}

/// How one frame's samples are normalized for the rejection along one row.
#[derive(Clone, Copy)]
pub(super) enum RowPair<'a> {
    /// By one pair.
    Same(NormalizationPair),
    /// By the local normalization's own scale and offset at every pixel.
    Local(&'a [f32], &'a [f32]),
}

impl RowPair<'_> {
    #[inline]
    fn at(self, x: usize) -> NormalizationPair {
        match self {
            RowPair::Same(pair) => pair,
            RowPair::Local(scale, offset) => NormalizationPair { scale: scale[x], offset: offset[x] },
        }
    }

    /// Normalizes a row in place; what is then not finite becomes NaN.
    pub(super) fn apply(self, row: &mut [f32]) {
        let finite = |v: f32| if v.is_finite() { v } else { f32::NAN };
        match self {
            RowPair::Same(pair) => row.iter_mut().for_each(|v| *v = finite(pair.apply(*v))),
            RowPair::Local(scale, offset) => {
                row.iter_mut().zip(scale).zip(offset).for_each(|((v, &a), &b)| *v = finite(a * *v + b));
            }
        }
    }
}

/// The limits of one row of the output.
pub(super) struct RowLimits<'m> {
    model: &'m ExpectedNoise,
    /// [`ExpectedNoise::factor`].
    factor: f32,
    /// How many deviations below and above the median a sample may stand.
    sigmas: (f32, f32),
    /// The median of every pixel's normalized samples; NaN where there is none.
    centres: Vec<f32>,
    /// Whether every sample of a pixel is within the least its limits can be, those of the sky noise alone.
    quiet: Vec<bool>,
}

impl<'m> RowLimits<'m> {
    /// `rows` holds the row's samples, normalized by `pairs`, one frame after the other, NaN for one that does not take
    /// part.
    pub(super) fn new(
        model: &'m ExpectedNoise,
        factor: f32,
        sigmas: (f32, f32),
        rows: &[f32],
        pairs: &[RowPair<'_>],
    ) -> Self {
        let width = rows.len() / model.frames.len();
        let centres = row_medians(rows, width);
        let mut quiet = vec![true; width];
        for ((row, frame), pair) in rows.chunks_exact(width).zip(&model.frames).zip(pairs) {
            let (low, high) = (sigmas.0 * factor * frame.noise, sigmas.1 * factor * frame.noise);
            // Written so that a NaN sample, which takes no part, passes.
            let judge = |q: &mut bool, v: f32, centre: f32, a: f32| {
                *q &= !(v - centre > high * a.abs()) & !(centre - v > low * a.abs());
            };
            let samples = quiet.iter_mut().zip(row).zip(&centres);
            match pair {
                RowPair::Same(p) => samples.for_each(|((q, &v), &c)| judge(q, v, c, p.scale)),
                RowPair::Local(scale, _) => samples.zip(*scale).for_each(|(((q, &v), &c), &a)| judge(q, v, c, a)),
            }
        }
        RowLimits { model, factor, sigmas, centres, quiet }
    }

    /// The median of pixel `x`.
    #[inline]
    pub(super) fn centre(&self, x: usize) -> f32 {
        self.centres[x]
    }

    /// Whether no sample of pixel `x` can be outside its limits, as at nearly every pixel; [`Self::at`] is then not needed.
    #[inline]
    pub(super) fn is_quiet(&self, x: usize) -> bool {
        self.quiet[x]
    }

    /// How far below and above the median each sample of pixel `x` may stand, written into `limits` by frame index;
    /// `pairs` are those the row was normalized by. A frame with a [`FrameNoise::percentile`] is given the wider of that
    /// and its noise's limit, each frame by itself; [`Self::is_quiet`] holds for it, as it only gains room.
    ///
    /// The median is noisy too. To first order it moves by `Σ sign(xᵢ − centre) / Σ (2 φ(0) / sᵢ)` (its influence
    /// function, Hampel 1974), so with `S = Σ 1 / sᵢ` the variance of `xᵢ − median` is `s² − 2 s / S + (π / 2) n / S²`:
    /// under `s²` for frames alike, where `s²` is kept, and over it for a frame much better than the others, whose sound
    /// samples would be cut for the others' noise.
    #[inline]
    pub(super) fn at(
        &self,
        x: usize,
        work: &[(f32, u16)],
        pairs: &[RowPair<'_>],
        limits: &mut [(f32, f32)],
    ) {
        let centre = self.centres[x];
        // `f32::min` and `f32::max` pass over a NaN, a pixel no frame covers.
        let reach = self.model.star_reach;
        let around = &self.centres[x.saturating_sub(reach)..(x + reach + 1).min(self.centres.len())];
        let light = centre - around.iter().copied().fold(centre, f32::min);
        let step = |k: usize| self.centres.get(k).map_or(0.0, |c| (centre - c).abs());
        let slope = SLOPE_SHARE * step(x.wrapping_sub(1)).max(step(x + 1)).max(0.0);
        let mut inverse_sum = 0.0f32;
        for &(_, i) in work {
            let s = self.model.variance(i as usize, pairs[i as usize].at(x), centre).sqrt();
            limits[i as usize].0 = s;
            inverse_sum += 1.0 / s;
        }
        // the typical seeing of the frames that have this pixel: at a border the sharp ones may be missing
        let mut widths: Vec<f32> = work.iter().filter_map(|&(_, i)| self.model.frames[i as usize].fwhm).collect();
        let typical = (!widths.is_empty()).then(|| median(&mut widths));
        let of_median = std::f32::consts::FRAC_PI_2 * work.len() as f32 / (inverse_sum * inverse_sum);
        for &(_, i) in work {
            let frame = &self.model.frames[i as usize];
            let (star_low, star_high) = star_shares(frame.fwhm, typical);
            let s = limits[i as usize].0;
            let deviation = self.factor * (s * s + (of_median - 2.0 * s / inverse_sum).max(0.0)).sqrt();
            let within = |sigma: f32, share: f32| {
                let noise = sigma * deviation;
                share * light + (noise * noise + slope * slope).sqrt()
            };
            let (low, high) = (within(self.sigmas.0, star_low), within(self.sigmas.1, star_high));
            limits[i as usize] = match frame.percentile {
                None => (low, high),
                Some((under, over)) => (low.max(under * centre.abs()), high.max(over * centre.abs())),
            };
        }
    }
}

/// By what share of a star's light a frame of FWHM `fwhm` may stand under and over the typical one: a star's peak goes as
/// `1 / FWHM²` when its light is kept, and what the peak has more the wings have less, so both ways count. No share for a
/// frame, or a group, with no measured stars.
fn star_shares(fwhm: Option<f32>, typical: Option<f32>) -> (f32, f32) {
    let (Some(f), Some(t)) = (fwhm, typical) else { return (0.0, 0.0) };
    let more = (t / f).max(f / t).powi(2);
    (1.0 - 1.0 / more, more - 1.0)
}

/// Whether a raw sample passes the user's range limits.
#[inline]
pub(super) fn in_range(raw: f32, (low, high): (Option<f32>, Option<f32>)) -> bool {
    !low.is_some_and(|lo| raw <= lo) && !high.is_some_and(|hi| raw >= hi)
}

/// The median of a handful of finite values, the mean of the middle two for an even count. Not for an empty set.
#[inline]
pub(super) fn median(v: &mut [f32]) -> f32 {
    v.sort_unstable_by(f32::total_cmp);
    let k = v.len() / 2;
    if v.len() % 2 == 1 {
        v[k]
    } else {
        (v[k - 1] + v[k]) / 2.0
    }
}

/// The median of every column of `rows` (rows of `width` samples, one frame after the other) over its samples that are not
/// NaN, the mean of the middle two for an even count; NaN for a column with none.
fn row_medians(rows: &[f32], width: usize) -> Vec<f32> {
    let n = rows.len() / width;
    let mut counts = vec![0u16; width];
    // A missing sample sorts last.
    let mut sorted: Vec<f32> = rows.to_vec();
    for row in sorted.chunks_exact_mut(width) {
        for (v, count) in row.iter_mut().zip(&mut counts) {
            *count += u16::from(!v.is_nan());
            *v = if v.is_nan() { f32::INFINITY } else { *v };
        }
    }
    // Odd-even transposition: whole rows are compared and exchanged, so the few steps run on many columns at once.
    for pass in 0..n {
        for lower in (pass % 2..n.saturating_sub(1)).step_by(2) {
            let (a, b) = sorted[lower * width..(lower + 2) * width].split_at_mut(width);
            for (a, b) in a.iter_mut().zip(b) {
                let (u, v) = (*a, *b);
                *a = if v < u { v } else { u };
                *b = if v < u { u } else { v };
            }
        }
    }
    let middle = |x: usize, count: usize| (sorted[(count - 1) / 2 * width + x] + sorted[count / 2 * width + x]) / 2.0;
    counts.iter().enumerate().map(|(x, &c)| if c == 0 { f32::NAN } else { middle(x, usize::from(c)) }).collect()
}

#[cfg(test)]
mod tests {
    use super::super::combine::{IntegrationRecipe, Rejection};
    use super::super::engine::{integrate_stack, EngineProgress, StackOutput, StackParams};
    use super::super::io_policy::IoPolicy;
    use super::super::storage_class::StorageClass;
    use super::*;
    use crate::test_support::add_noise;
    use astroimage::stored::SampleKind;

    const W: usize = 192;
    const H: usize = 160;
    const SKY_E: f32 = 20.0;
    const READ_E: f32 = 3.0;
    /// The stars' centres, on whole pixels.
    const STARS: [(usize, usize); 4] = [(30, 30), (150, 40), (90, 80), (40, 130)];
    const TRAIL_ROW: usize = 105;
    const NEW: Rejection = Rejection::ExpectedNoise { sigma_low: 4.0, sigma_high: 3.0 };
    const OLD: Rejection = Rejection::PercentileClip { low: 0.2, high: 0.1 };

    struct Frames(Vec<Vec<f32>>);

    impl FrameSource for Frames {
        fn width(&self) -> usize {
            W
        }
        fn height(&self) -> usize {
            H
        }
        fn frame_count(&self) -> usize {
            self.0.len()
        }
        fn plane_kinds(&self) -> Vec<SampleKind> {
            vec![SampleKind::F32Le; self.0.len()]
        }
        fn bytes_per_row(&self) -> usize {
            self.0.len() * W * 4
        }
        fn band_rows_for_budget(&self, budget_bytes: usize) -> usize {
            (budget_bytes / self.bytes_per_row()).max(1)
        }
        fn read_band_with_progress(
            &self,
            y0: usize,
            rows: usize,
            out: &mut BandPlanes,
            _concurrency: usize,
            _on_bytes: &(dyn Fn(u64) + Sync),
            _cancel: &AtomicBool,
        ) -> Result<(), IntegrationError> {
            out.set_rows(rows);
            for (i, frame) in self.0.iter().enumerate() {
                out.put_lane(i, frame[y0 * W..(y0 + rows) * W].to_vec());
            }
            Ok(())
        }
    }

    /// A group of known truth, in electrons: a dim sky and four bright stars through a sky of its own transparency and
    /// brightness per frame, the FWHM running over 30 %, and in the frames `hit` a satellite of 15 deviations on one row.
    struct Drawn {
        frames: Frames,
        pairs: Vec<NormalizationPair>,
        model: ExpectedNoise,
    }

    fn drawn(n: usize, hit: &[usize]) -> Drawn {
        let mut frames = Vec::new();
        let mut pairs = Vec::new();
        let mut noise = Vec::new();
        let fwhm = |i: usize| 4.0 * (0.85 + 0.3 * i as f32 / (n - 1) as f32);
        for i in 0..n {
            let through = [1.0, 0.7, 0.85, 0.6, 0.95, 0.8, 0.9][i];
            let sky = SKY_E * [1.0, 1.3, 0.8, 1.5, 0.9, 1.1, 1.2][i];
            let sigma = fwhm(i) / 2.354_82;
            let peak = 20_000.0 * through * (4.0 / fwhm(i)).powi(2);
            let deviation = (sky + READ_E * READ_E).sqrt();
            let mut unit = vec![0f32; W * H];
            add_noise(&mut unit, 1.0, 9_000 + i as u64);
            let mut data = vec![0f32; W * H];
            for (k, v) in data.iter_mut().enumerate() {
                let (x, y) = ((k % W) as f32, (k / W) as f32);
                let stars: f32 = STARS
                    .iter()
                    .map(|&(sx, sy)| ((x - sx as f32).powi(2) + (y - sy as f32).powi(2)) / (2.0 * sigma * sigma))
                    .map(|r| peak * (-r).exp())
                    .sum();
                *v = sky + stars + unit[k] * (sky + stars + READ_E * READ_E).sqrt();
                if hit.contains(&i) && k / W == TRAIL_ROW {
                    *v += 15.0 * deviation;
                }
            }
            frames.push(data);
            pairs.push(NormalizationPair { scale: 1.0 / through, offset: SKY_E - sky / through });
            noise.push(FrameNoise { sky, noise: deviation, per_light: 1.0, percentile: None, fwhm: Some(fwhm(i)) });
        }
        let model = ExpectedNoise { frames: noise, star_reach: 10 };
        Drawn { frames: Frames(frames), pairs, model }
    }

    fn stack(d: &Drawn, rejection: Rejection, band_rows: usize) -> Result<StackOutput, IntegrationError> {
        let weights = vec![1.0f32; d.pairs.len()];
        let params = StackParams {
            rejection: &d.pairs,
            output: &d.pairs,
            weights: &weights,
            range_low: None,
            range_high: None,
            rejection_maps: true,
            local: None,
            local_for_rejection: false,
            local_for_output: false,
            rejection_bits: None,
            forced_rejection: None,
            coverage: false,
            empty_as_nan: false,
            noise: matches!(rejection, Rejection::ExpectedNoise { .. }).then_some(&d.model),
        };
        let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build().unwrap();
        let nop = |_: usize, _: usize, _: u64, _: u64| {};
        let progress = EngineProgress { on_band: &nop, on_combine: &nop };
        let io = IoPolicy {
            band_budget_bytes: band_rows * d.frames.bytes_per_row(),
            read_concurrency: 1,
            storage: StorageClass::Local,
            prefetch_local: false,
        };
        integrate_stack(&d.frames, &params, IntegrationRecipe::average(rejection), &pool, &AtomicBool::new(false), progress, io)
    }

    fn rejected(out: &StackOutput, x: usize, y: usize) -> f32 {
        out.rejection_low.as_ref().unwrap()[y * W + x] + out.rejection_high.as_ref().unwrap()[y * W + x]
    }

    fn is_sky(x: usize, y: usize) -> bool {
        y != TRAIL_ROW && STARS.iter().all(|&(sx, sy)| x.abs_diff(sx).max(y.abs_diff(sy)) > 16)
    }

    /// The mean over the sky, and the share of its samples cut.
    fn sky_of(out: &StackOutput, n: usize) -> (f32, f32) {
        let sky: Vec<(usize, usize)> = (0..W * H).map(|k| (k % W, k / W)).filter(|&(x, y)| is_sky(x, y)).collect();
        let mean = sky.iter().map(|&(x, y)| out.base.data[y * W + x]).sum::<f32>() / sky.len() as f32;
        (mean, sky.iter().map(|&(x, y)| rejected(out, x, y)).sum::<f32>() / (sky.len() * n) as f32)
    }

    /// Issue #155: the percentile clip cuts a dim sky's own noise, more of it above the median than below; the clip by
    /// expected noise leaves it, takes the satellite and keeps the cores of the sharpest frame.
    #[test]
    fn a_dim_sky_keeps_its_samples_the_satellite_goes_and_the_star_cores_stay() {
        for n in 3..=7 {
            let d = drawn(n, &[1]);
            let (new, old) = (stack(&d, NEW, H).unwrap(), stack(&d, OLD, H).unwrap());
            let none = stack(&d, Rejection::None, H).unwrap();
            let truth = sky_of(&none, n).0;
            let ((sky, cut), (old_sky, old_cut)) = (sky_of(&new, n), sky_of(&old, n));
            assert!(cut < 0.005, "{n} frames: {cut} of the sound sky samples cut");
            assert!(old_cut > 0.2 && truth - old_sky > 0.2, "premise, {n} frames: {old_cut}, {truth} to {old_sky}");
            assert!((sky - truth).abs() < 0.05, "{n} frames: the sky moved from {truth} to {sky}");

            let trail = |out: &StackOutput| {
                (0..W).map(|x| out.base.data[TRAIL_ROW * W + x]).sum::<f32>() / W as f32 - truth
            };
            assert!(trail(&none) > 10.0, "premise: the satellite is in the plain mean");
            assert!(trail(&new).abs() < 0.5, "{n} frames: {} e- of the satellite left", trail(&new));

            for (x, y) in STARS {
                assert_eq!(rejected(&new, x, y), 0.0, "{n} frames: a core at {x},{y} was cut");
                assert!(rejected(&old, x, y) > 0.0, "premise, {n} frames: the percentile clip cuts the core at {x},{y}");
            }
        }
    }

    /// Two of five: the median still stands on a sound sample.
    #[test]
    fn a_satellite_in_two_of_five_frames_goes_from_both() {
        let d = drawn(5, &[1, 3]);
        let out = stack(&d, NEW, H).unwrap();
        let both = (0..W).filter(|&x| rejected(&out, x, TRAIL_ROW) >= 2.0).count();
        assert!(both > W * 95 / 100, "{both} of {W} pixels lost both");
    }

    #[test]
    fn the_height_of_a_band_moves_no_bit() {
        let d = drawn(5, &[1]);
        let whole = stack(&d, NEW, H).unwrap();
        for band_rows in [1, 7, 64] {
            let banded = stack(&d, NEW, band_rows).unwrap();
            assert!(whole.base.data.iter().zip(&banded.base.data).all(|(a, b)| a.to_bits() == b.to_bits()), "{band_rows}");
            assert_eq!(whole.rejected_per_frame, banded.rejected_per_frame);
        }
    }

    /// What resampling leaves of a frame's noise is read off the frames: here half of what the model was told.
    #[test]
    fn the_factor_is_the_share_of_the_noise_the_samples_have() {
        let mut d = drawn(4, &[1]);
        let factor = |d: &Drawn| d.model.factor(&d.frames, &d.pairs, &[], (None, None), 1, &AtomicBool::new(false)).unwrap();
        assert!((factor(&d) - 1.0).abs() < 0.03, "{}", factor(&d));
        for f in &mut d.model.frames {
            f.noise *= 2.0;
            f.per_light *= 4.0;
        }
        assert!((factor(&d) - 0.5).abs() < 0.015, "{}", factor(&d));
        let nothing = Drawn { frames: Frames(vec![vec![f32::NAN; W * H]; 4]), ..d };
        assert_eq!(factor(&nothing), 1.0);
    }

    /// A star's peak goes as 1 / FWHM² with its light kept: 4 px against a typical 5 px stands 56 % over at the centre, and by
    /// the same share of the other frame's light under it in the wings; no star measured, no share.
    #[test]
    fn a_frames_share_of_a_stars_light_follows_its_fwhm() {
        let (low, high) = star_shares(Some(4.0), Some(5.0));
        assert!((high - 0.5625).abs() < 1e-6 && (low - 0.36).abs() < 1e-6, "{low} {high}");
        assert_eq!(star_shares(Some(5.0), Some(4.0)), (low, high));
        assert_eq!(star_shares(Some(5.0), Some(5.0)), (0.0, 0.0));
        assert_eq!(star_shares(None, Some(5.0)), (0.0, 0.0));
    }

    /// Codex on #155: of five frames, three sharp and two soft, two sharp ones do not reach a star at the border. The one that
    /// does stands far over the median of the soft ones, and keeps its core.
    #[test]
    fn a_star_at_the_border_is_judged_by_the_seeing_of_the_frames_that_have_it() {
        let widths = [3.0f32, 3.0, 3.0, 6.0, 6.0];
        let frame = |w: f32| FrameNoise { sky: 0.0, noise: 0.0001, per_light: 0.0, percentile: None, fwhm: Some(w) };
        let model = ExpectedNoise { frames: widths.map(frame).to_vec(), star_reach: 12 };
        let pairs = [RowPair::Same(NormalizationPair::IDENTITY); 5];
        // a row through the star's centre: the light goes as 1 / FWHM² at the peak
        let light = |w: f32, x: usize| {
            let r = (x as f32 - 20.0) / (w / 2.354_82);
            0.1 * (3.0 / w).powi(2) * (-r * r / 2.0).exp()
        };
        let rows: Vec<f32> = widths
            .iter()
            .enumerate()
            .flat_map(|(i, &w)| (0..41).map(move |x| if i == 1 || i == 2 { f32::NAN } else { light(w, x) }))
            .collect();
        let row = RowLimits::new(&model, 1.0, (4.0, 3.0), &rows, &pairs);
        assert!(!row.is_quiet(20));
        let work = [0usize, 3, 4].map(|i| (rows[i * 41 + 20], i as u16));
        let mut limits = vec![(0.0, 0.0); 5];
        row.at(20, &work, &pairs, &mut limits);
        for (v, i) in work {
            let (low, high) = limits[i as usize];
            assert!(row.centre(20) - v <= low && v - row.centre(20) <= high, "frame {i}: {v} about {}, {low} {high}", row.centre(20));
        }
    }

    /// A frame much better than the others is given their median's noise too; frames alike keep their own.
    #[test]
    fn a_much_better_frame_is_not_judged_by_its_own_noise_alone() {
        let frame = |noise| FrameNoise { sky: 0.0, noise, per_light: 0.0, percentile: None, fwhm: None };
        let limit = |noises: &[f32]| {
            let model = ExpectedNoise { frames: noises.iter().map(|&s| frame(s)).collect(), star_reach: 2 };
            let pairs = vec![RowPair::Same(NormalizationPair::IDENTITY); noises.len()];
            let row = RowLimits::new(&model, 1.0, (4.0, 3.0), &vec![0f32; noises.len()], &pairs);
            let work: Vec<(f32, u16)> = (0..noises.len()).map(|i| (0.0, i as u16)).collect();
            let mut limits = vec![(0.0, 0.0); noises.len()];
            row.at(0, &work, &pairs, &mut limits);
            limits
        };
        for (low, high) in limit(&[1.0; 5]) {
            assert!((low - 4.0).abs() < 1e-5 && (high - 3.0).abs() < 1e-5, "{low} {high}");
        }
        // S = 2: the variance of the good one's difference is 1 - 2 / 2 + (pi / 2) 5 / 4
        let mixed = limit(&[1.0, 4.0, 4.0, 4.0, 4.0]);
        assert!((mixed[0].1 - 3.0 * (std::f32::consts::FRAC_PI_2 * 5.0 / 4.0).sqrt()).abs() < 1e-4, "{mixed:?}");
        assert!((mixed[1].1 - 12.0).abs() < 1e-4, "{mixed:?}");
    }

    /// Issue #155: the percentile's room is given to the frame that has it and to no other, whose limits keep every bit.
    #[test]
    fn a_frame_without_a_stated_gain_has_the_wider_of_the_two_limits_and_the_others_their_own() {
        let limit = |level: f32, percentile: Option<(f32, f32)>| {
            let frame = |percentile| FrameNoise { sky: 1.0, noise: 1.0, per_light: 0.5, percentile, fwhm: None };
            let mut frames = vec![frame(None); 5];
            frames[2] = frame(percentile);
            let model = ExpectedNoise { frames, star_reach: 2 };
            let pairs = [RowPair::Same(NormalizationPair::IDENTITY); 5];
            let row = RowLimits::new(&model, 1.0, (4.0, 3.0), &[level; 5], &pairs);
            let work = [0u16, 1, 2, 3, 4].map(|i| (level, i));
            let mut limits = vec![(0.0, 0.0); 5];
            row.at(0, &work, &pairs, &mut limits);
            limits
        };
        for (level, by_level) in [(2.0f32, false), (1000.0, true)] {
            let (stated, mixed) = (limit(level, None), limit(level, Some((0.2, 0.1))));
            for i in [0, 1, 3, 4] {
                assert_eq!((mixed[i].0.to_bits(), mixed[i].1.to_bits()), (stated[i].0.to_bits(), stated[i].1.to_bits()));
            }
            assert_eq!(mixed[2], if by_level { (0.2 * level, 0.1 * level) } else { stated[2] }, "{stated:?}");
        }
    }

    #[test]
    fn the_medians_of_a_row_pass_over_the_missing_samples() {
        let nan = f32::NAN;
        let rows = [[3.0, nan, 1.0, nan], [1.0, 5.0, 2.0, nan], [2.0, 4.0, nan, nan], [9.0, 6.0, nan, nan]].concat();
        let medians = row_medians(&rows, 4);
        assert_eq!(medians[..3], [2.5, 5.0, 1.5]);
        assert!(medians[3].is_nan());
        for n in 1..9usize {
            let mut rows = vec![0f32; n * 50];
            add_noise(&mut rows, 1.0, n as u64);
            for (x, median_of_row) in row_medians(&rows, 50).into_iter().enumerate() {
                assert_eq!(median_of_row, median(&mut (0..n).map(|i| rows[i * 50 + x]).collect::<Vec<_>>()), "{n} {x}");
            }
        }
    }

    #[test]
    fn the_rule_is_refused_where_the_noise_is_not_known() {
        let mut d = drawn(4, &[]);
        d.model.frames.pop();
        assert!(matches!(stack(&d, NEW, H), Err(IntegrationError::BadInput(_))), "one frame has no noise");
    }
}
