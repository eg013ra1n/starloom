//! Test-only: the previous ESD critical values and line fit, kept beside the new ones only to time them (starloom
//! 0.3.0's speed bars; the old routines are in no build of the library). Run with
//! `cargo test --release --lib bench_previous -- --ignored --nocapture --test-threads=1`.
//!
//! The copies below are the 0.2 routines with their comments stripped: the bisection over the incomplete beta
//! (`previous_esd_critical`) and the slope bisection with its windowed residual median and vector kernels
//! (`previous_line_with`). They also serve as the oracle of the non-finite guard, which the new line keeps bit for bit.

use super::simd::{self, Kernel};
use super::{lad_line, Sample, LINEAR_FIT_SIGMA_SCALE, MAX_REJECTION_ITERS};
use crate::integration::student_t::{clear_esd_memo, with_esd_lambdas};
use std::cell::RefCell;
use std::hint::black_box;
use std::time::Instant;

/// The previous line on the process's kernel (the oracle of the non-finite guard).
pub(super) fn previous_line(values: &[f64], warm_start_b: Option<f64>) -> (f64, f64) {
    previous_line_with(values, warm_start_b, simd::active())
}

/// Seconds per call of `f`, the best of five rounds of `reps` calls.
fn time_per_call(reps: usize, mut f: impl FnMut()) -> f64 {
    let mut best = f64::INFINITY;
    for _ in 0..5 {
        let t = Instant::now();
        for _ in 0..reps {
            f();
        }
        best = best.min(t.elapsed().as_secs_f64() / reps as f64);
    }
    best
}

/// Calls of `f` that fill about `budget` seconds.
fn reps_for(budget: f64, mut f: impl FnMut()) -> usize {
    let t = Instant::now();
    f();
    let one = t.elapsed().as_secs_f64().max(1e-9);
    ((budget / one) as usize).clamp(1, 1_000_000)
}

#[test]
#[ignore = "timing; run with --release --ignored"]
fn bench_previous_esd_cold_fill() {
    eprintln!("ESD cold fill of with_esd_lambdas, k = trunc(0.3 n), alpha 0.05: seconds per fill");
    eprintln!("| n | k | previous | new | new/previous |");
    for n in [20usize, 208, 2000, 20000] {
        let k = n * 3 / 10;
        let old = || {
            let v: Vec<f64> = (0..k).map(|i| previous_esd_critical(n, i, 0.05)).collect();
            black_box(v);
        };
        let new = || {
            clear_esd_memo();
            black_box(with_esd_lambdas(n, 0.05, k, |l| l[k - 1]));
        };
        let (ro, rn) = (reps_for(0.05, old), reps_for(0.05, new));
        let (to, tn) = (time_per_call(ro, old), time_per_call(rn, new));
        eprintln!("| {n} | {k} | {to:.3e} | {tn:.3e} | {:.3} |", tn / to);
    }
}

/// SplitMix64 + Box–Muller, as the rest of the crate's tests.
struct Rng(u64);
impl Rng {
    fn next_f64(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }
    fn gauss(&mut self) -> f64 {
        let u1 = self.next_f64().max(1e-12);
        let u2 = self.next_f64();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }
}

/// The production shape: N(100, 5) with 5 % high outliers, rounded through f32, sorted ascending.
fn production_stacks(k: usize, count: usize, seed: u64) -> Vec<Vec<f64>> {
    let mut rng = Rng(seed);
    (0..count)
        .map(|_| {
            let mut v: Vec<f64> = (0..k)
                .map(|_| {
                    let x = if rng.next_f64() < 0.05 { 150.0 + 100.0 * rng.next_f64() } else { 100.0 + 5.0 * rng.gauss() };
                    f64::from(x as f32)
                })
                .collect();
            v.sort_by(f64::total_cmp);
            v
        })
        .collect()
}

/// `reject_linear_fit`'s loop over an explicit line, so both lines are timed through the same rejection.
fn reject_with<T: Sample>(values: &mut [T], line: impl Fn(&[f64], Option<f64>) -> (f64, f64)) -> usize {
    let n = values.len();
    super::sort_asc(values);
    let mut kept = n;
    let mut warm = None;
    let mut scratch: Vec<f64> = Vec::with_capacity(n);
    for _ in 0..MAX_REJECTION_ITERS {
        let k = kept;
        scratch.clear();
        scratch.extend(values[..k].iter().map(|s| s.value() as f64));
        let (a, b) = line(&scratch, warm);
        warm = Some(b);
        let (mut abs_sum, mut sabs) = (0.0, 0.0);
        for (i, &y) in scratch.iter().enumerate() {
            abs_sum += (y - (a + b * i as f64)).abs();
            sabs += y.abs();
        }
        let kf = k as f64;
        let adev = abs_sum / kf;
        let s = LINEAR_FIT_SIGMA_SCALE * 2.0 * adev;
        if adev <= 1e-9 * (sabs / kf).max(1.0) {
            break;
        }
        let mut w = 0;
        for i in 0..k {
            let r = values[i].value() as f64 - (a + b * i as f64);
            if r >= -5.0 * s && r <= 3.5 * s {
                values[w] = values[i];
                w += 1;
            }
        }
        if w == kept || w == 0 {
            break;
        }
        kept = w;
    }
    kept
}

#[test]
#[ignore = "timing; run with --release --ignored"]
fn bench_previous_line_fit() {
    let kernels: Vec<Kernel> = Kernel::available();
    eprintln!("line fit per call, sorted N(100,5) + 5 % outliers through f32; previous on each kernel, seconds per call");
    eprintln!("| k | start | previous scalar | previous vector | new | new/previous(default kernel) |");
    for k in [20usize, 60, 208, 1000] {
        let count = (200_000 / k).clamp(64, 4096);
        let stacks = production_stacks(k, count, 0x51A7_0000 + k as u64);
        let cold_new: Vec<f64> = stacks.iter().map(|v| lad_line(v, None).1).collect();
        // The warm seed: the optimum perturbed by ±5 % (alternating), the same for both lines.
        let warm: Vec<f64> = cold_new.iter().enumerate().map(|(j, &b)| b * if j % 2 == 0 { 1.05 } else { 0.95 }).collect();
        for warm_start in [false, true] {
            let seed = |j: usize| if warm_start { Some(warm[j]) } else { None };
            let mut row = Vec::new();
            for &kernel in &kernels {
                let f = || {
                    for (j, v) in stacks.iter().enumerate() {
                        black_box(previous_line_with(v, seed(j), kernel));
                    }
                };
                row.push(time_per_call(reps_for(0.1, f), f) / count as f64);
            }
            let f = || {
                for (j, v) in stacks.iter().enumerate() {
                    black_box(lad_line(v, seed(j)));
                }
            };
            let tn = time_per_call(reps_for(0.1, f), f) / count as f64;
            let default = simd::active();
            let td = row[kernels.iter().position(|&x| x == default).unwrap()];
            let scalar = row[0];
            let vector = row.get(1).copied().unwrap_or(f64::NAN);
            let start = if warm_start { "warm" } else { "cold" };
            eprintln!("| {k} | {start} | {scalar:.3e} | {vector:.3e} | {tn:.3e} | {:.3} |", tn / td);
        }
    }
    eprintln!("whole linear-fit rejection (5.0/3.5) per stack, same stacks as f32: seconds per stack");
    eprintln!("| k | previous (default kernel) | new | new/previous |");
    for k in [20usize, 60, 208, 1000] {
        let count = (200_000 / k).clamp(64, 4096);
        let stacks: Vec<Vec<f32>> = production_stacks(k, count, 0x51A7_1000 + k as u64)
            .into_iter()
            .map(|v| v.into_iter().map(|x| x as f32).collect())
            .collect();
        let run = |line: &dyn Fn(&[f64], Option<f64>) -> (f64, f64)| {
            let mut kept = 0;
            for v in &stacks {
                let mut w = v.clone();
                kept += reject_with(&mut w, line);
            }
            black_box(kept);
        };
        let old = || run(&|v, w| previous_line(v, w));
        let new = || run(&|v, w| lad_line(v, w));
        let to = time_per_call(reps_for(0.1, old), old) / count as f64;
        let tn = time_per_call(reps_for(0.1, new), new) / count as f64;
        eprintln!("| {k} | {to:.3e} | {tn:.3e} | {:.3} |", tn / to);
    }
}

// ── The previous line fit (a test-only copy, comments stripped) ──────────────

thread_local! {
    static PREVIOUS_LINE_SCRATCH: RefCell<(Vec<f64>, Vec<f64>, Vec<u32>, simd::SelectScratch)> =
        RefCell::new((Vec::new(), Vec::new(), Vec::new(), simd::SelectScratch::default()));
}

#[inline]
fn robust_sign(x: f64) -> f64 {
    if x >= 0.0 {
        1.0
    } else {
        -1.0
    }
}

#[derive(Clone, Copy)]
struct ResidualWindow {
    lo: f64,
    hi: f64,
    below: usize,
    le: usize,
}

#[allow(clippy::too_many_arguments)]
fn residual_median_in_window(
    values: &[f64],
    b: f64,
    window: ResidualWindow,
    residuals: &mut Vec<f64>,
    window_values: &mut Vec<f64>,
    members: &mut Vec<u32>,
    members_valid: &mut bool,
    kernel: Kernel,
    sel: &mut simd::SelectScratch,
) -> WindowMedian {
    let m = residuals.len();
    let k = m / 2;
    let odd = m % 2 == 1;
    let ResidualWindow { lo: lo_bound, hi: hi_bound, below, le } = window;
    if below > if odd { k } else { k - 1 } || k >= le {
        return WindowMedian::Miss;
    }
    let inside = le - below;
    let in_window = |r: f64| r >= lo_bound && r <= hi_bound;
    let (lo, hi) = if inside > m / 2 {
        *members_valid = false;
        if let Kernel::Vector(_) = kernel {
            let Some((lo, hi)) = simd::select_order_stats(residuals, k, !odd, sel) else {
                return WindowMedian::Undecided;
            };
            if lo == 0.0 || hi == 0.0 {
                return WindowMedian::Undecided;
            }
            return WindowMedian::Found(if odd { hi } else { 0.5 * (lo + hi) }, lo, hi);
        }
        let (left, hi, _) = residuals.select_nth_unstable_by(k, f64::total_cmp);
        let hi = *hi;
        let lo = if odd { hi } else { left.iter().cloned().fold(f64::NEG_INFINITY, f64::max) };
        if lo == 0.0 || hi == 0.0 {
            residuals.clear();
            residuals.extend(values.iter().enumerate().map(|(i, &y)| y - b * i as f64));
            return WindowMedian::Miss;
        }
        (lo, hi)
    } else {
        let mut found = false;
        if *members_valid {
            let mut w = 0usize;
            for p in 0..members.len() {
                let i = members[p];
                members[w] = i;
                w += in_window(residuals[i as usize]) as usize;
            }
            found = w == inside;
            members.truncate(w);
        }
        if !found {
            members.clear();
            members.resize(m, 0);
            let mut w = 0usize;
            let mut chunks = residuals.chunks_exact(8);
            let mut base = 0u32;
            for chunk in &mut chunks {
                let n_in: usize = chunk.iter().map(|&r| in_window(r) as usize).sum();
                if n_in > 0 {
                    for (o, &r) in chunk.iter().enumerate() {
                        members[w] = base + o as u32;
                        w += in_window(r) as usize;
                    }
                }
                base += 8;
            }
            for (o, &r) in chunks.remainder().iter().enumerate() {
                members[w] = base + o as u32;
                w += in_window(r) as usize;
            }
            members.truncate(w);
        }
        *members_valid = true;
        window_values.clear();
        window_values.extend(members.iter().map(|&i| residuals[i as usize]));
        let (lo, hi) = if let Kernel::Vector(_) = kernel {
            match simd::select_order_stats(window_values, k - below, !odd, sel) {
                Some(r) => r,
                None => return WindowMedian::Undecided,
            }
        } else {
            let (left, hi, _) = window_values.select_nth_unstable_by(k - below, f64::total_cmp);
            let hi = *hi;
            (if odd { hi } else { left.iter().cloned().fold(f64::NEG_INFINITY, f64::max) }, hi)
        };
        if lo == 0.0 || hi == 0.0 {
            return if let Kernel::Vector(_) = kernel { WindowMedian::Undecided } else { WindowMedian::Miss };
        }
        (lo, hi)
    };
    WindowMedian::Found(if odd { hi } else { 0.5 * (lo + hi) }, lo, hi)
}

enum WindowMedian {
    Found(f64, f64, f64),
    Miss,
    Undecided,
}

fn previous_line_with(values: &[f64], warm_start_b: Option<f64>, kernel: Kernel) -> (f64, f64) {
    let n = values.len();
    if n == 0 {
        return (0.0, 0.0);
    }
    if n == 1 {
        return (values[0], 0.0);
    }
    let nf = n as f64;
    let (mut sx, mut sy, mut sxx, mut sxy) = (0.0, 0.0, 0.0, 0.0);
    for (i, &y) in values.iter().enumerate() {
        let x = i as f64;
        sx += x;
        sy += y;
        sxx += x * x;
        sxy += x * y;
    }
    let del = nf * sxx - sx * sx;
    if del.abs() <= f64::EPSILON {
        return (sy / nf, 0.0);
    }
    let b_ls = (nf * sxy - sx * sy) / del;
    let a_ls = (sy - b_ls * sx) / nf;
    let mut chisq = 0.0;
    for (i, &y) in values.iter().enumerate() {
        let resid = y - (a_ls + b_ls * i as f64);
        chisq += resid * resid;
    }
    let sigma_b = (chisq / del).sqrt();
    if !(sigma_b > 0.0) {
        return (a_ls, b_ls);
    }

    let values_finite = sigma_b.is_finite();

    PREVIOUS_LINE_SCRATCH.with(|cell| {
        let (scratch, window_values, members, sel) = &mut *cell.borrow_mut();
        let mut prev: Option<(f64, f64, f64)> = None;
        let mut members_valid = false;
        let mut eval_at = |b: f64| -> (f64, f64) {
            let m = values.len();
            let bounds = match prev {
                Some((pb, plo, phi)) if values_finite && b.is_finite() => {
                    let db = b - pb;
                    let span = (m - 1) as f64;
                    let margin =
                        16.0 * f64::EPSILON * (plo.abs() + phi.abs() + (b.abs() + pb.abs() + db.abs()) * span);
                    let lo = plo - db.max(0.0) * span - margin;
                    let hi = phi + (-db).max(0.0) * span + margin;
                    if lo <= hi { Some((lo, hi)) } else { None }
                }
                _ => None,
            };
            scratch.clear();
            let windowed: WindowMedian = match bounds {
                Some((lo, hi)) => {
                    let (below, le) = if let Kernel::Vector(t) = kernel {
                        kernels::residuals_counted(t, values, b, lo, hi, scratch)
                    } else {
                        let (mut below, mut le) = (0usize, 0usize);
                        scratch.extend(values.iter().enumerate().map(|(i, &y)| {
                            let r = y - b * i as f64;
                            below += (r < lo) as usize;
                            le += (r <= hi) as usize;
                            r
                        }));
                        (below, le)
                    };
                    let window = ResidualWindow { lo, hi, below, le };
                    residual_median_in_window(
                        values,
                        b,
                        window,
                        scratch,
                        window_values,
                        members,
                        &mut members_valid,
                        kernel,
                        sel,
                    )
                }
                None => {
                    if let Kernel::Vector(t) = kernel {
                        kernels::residuals(t, values, b, scratch);
                    } else {
                        scratch.extend(values.iter().enumerate().map(|(i, &y)| y - b * i as f64));
                    }
                    WindowMedian::Miss
                }
            };
            let partitioned = match (&windowed, kernel) {
                (WindowMedian::Miss, Kernel::Vector(_)) if values_finite && b.is_finite() => {
                    match simd::select_order_stats(scratch, m / 2, m % 2 == 0, sel) {
                        Some((lo, hi)) if lo != 0.0 && hi != 0.0 => {
                            Some((if m % 2 == 1 { hi } else { 0.5 * (lo + hi) }, lo, hi))
                        }
                        _ => None,
                    }
                }
                _ => None,
            };
            let a = if let WindowMedian::Found(a, lo, hi) = windowed {
                prev = Some((b, lo, hi));
                a
            } else if let Some((a, lo, hi)) = partitioned {
                prev = Some((b, lo, hi));
                a
            } else {
                let cmp = |p: &f64, q: &f64| p.partial_cmp(q).unwrap_or(std::cmp::Ordering::Equal);
                if m % 2 == 1 {
                    let a = *scratch.select_nth_unstable_by(m / 2, cmp).1;
                    prev = Some((b, a, a));
                    a
                } else {
                    let (lo, hi, _) = scratch.select_nth_unstable_by(m / 2, cmp);
                    let lo_max = lo.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                    let hi = *hi;
                    prev = Some((b, lo_max, hi));
                    0.5 * (lo_max + hi)
                }
            };
            let sum = if let Kernel::Vector(t) = kernel {
                kernels::sign_sum(t, values, a, b)
            } else {
                kernels::sign_sum_scalar(values, a, b)
            };
            (sum, a)
        };

        let mut b1 = warm_start_b.unwrap_or(b_ls);
        let (mut f1, a1) = eval_at(b1);
        if f1 == 0.0 {
            return (a1, b1);
        }
        let mut b2 = b1 + 3.0 * sigma_b * robust_sign(f1);
        let (mut f2, _) = eval_at(b2);

        let mut widenings = 0u32;
        while f1 * f2 > 0.0 && widenings < 32 {
            b2 = b1 + 2.0 * (b2 - b1);
            f2 = eval_at(b2).0;
            widenings += 1;
        }
        if f1 * f2 > 0.0 {
            return (a_ls, b_ls);
        }

        let tol = 1e-3 * sigma_b;
        let mut iters = 0u32;
        let mut last_a = a1;
        let mut last_b = b1;
        while (b2 - b1).abs() >= tol && iters < 60 {
            let bb = 0.5 * (b1 + b2);
            if bb == b1 || bb == b2 {
                break;
            }
            let (fb, ab) = eval_at(bb);
            if fb == 0.0 {
                return (ab, bb);
            }
            last_a = ab;
            last_b = bb;
            if fb * f1 >= 0.0 {
                b1 = bb;
                f1 = fb;
            } else {
                b2 = bb;
            }
            iters += 1;
        }
        (last_a, last_b)
    })
}

/// The previous element-wise kernels (scalar and vector), as they were.
mod kernels {
    use super::simd::VectorToken;

    const SIGN_SUM_EXACT_MAX: usize = 1 << 24;


    pub(super) fn residuals(t: VectorToken, values: &[f64], b: f64, out: &mut Vec<f64>) {
        let m = values.len();
        out.clear();
        out.reserve(m);
        unsafe {
            arch::residuals(t, values.as_ptr(), m, b, out.as_mut_ptr());
            out.set_len(m);
        }
    }

    pub(super) fn residuals_counted(
        t: VectorToken,
        values: &[f64],
        b: f64,
        lo: f64,
        hi: f64,
        out: &mut Vec<f64>,
    ) -> (usize, usize) {
        let m = values.len();
        out.clear();
        out.reserve(m);
        unsafe {
            let counts = arch::residuals_counted(t, values.as_ptr(), m, b, lo, hi, out.as_mut_ptr());
            out.set_len(m);
            counts
        }
    }

    pub(super) fn sign_sum(t: VectorToken, values: &[f64], a: f64, b: f64) -> f64 {
        let m = values.len();
        if m > SIGN_SUM_EXACT_MAX {
            return sign_sum_scalar(values, a, b);
        }
        unsafe { arch::sign_sum(t, values.as_ptr(), m, a, b) as f64 }
    }

    pub(super) fn sign_sum_scalar(values: &[f64], a: f64, b: f64) -> f64 {
        let mut sum = 0.0;
        for (i, &y) in values.iter().enumerate() {
            let resid = y - (a + b * i as f64);
            if resid > 0.0 {
                sum += i as f64;
            } else if resid < 0.0 {
                sum -= i as f64;
            }
        }
        sum
    }

    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    mod arch {
        use super::VectorToken;
        use std::arch::aarch64::*;

        const LANES0: [f64; 2] = [0.0, 1.0];
        const LANES1: [f64; 2] = [2.0, 3.0];
        const RANKS0: [u64; 2] = [0, 1];
        const RANKS1: [u64; 2] = [2, 3];

        #[inline]
        pub(super) unsafe fn residuals(
            _t: VectorToken,
            y: *const f64,
            m: usize,
            b: f64,
            out: *mut f64,
        ) {
            let vb = vdupq_n_f64(b);
            let four = vdupq_n_f64(4.0);
            let mut x0 = vld1q_f64(LANES0.as_ptr());
            let mut x1 = vld1q_f64(LANES1.as_ptr());
            let mut i = 0usize;
            while i + 4 <= m {
                let r0 = vsubq_f64(vld1q_f64(y.add(i)), vmulq_f64(vb, x0));
                let r1 = vsubq_f64(vld1q_f64(y.add(i + 2)), vmulq_f64(vb, x1));
                vst1q_f64(out.add(i), r0);
                vst1q_f64(out.add(i + 2), r1);
                x0 = vaddq_f64(x0, four);
                x1 = vaddq_f64(x1, four);
                i += 4;
            }
            while i < m {
                *out.add(i) = *y.add(i) - b * i as f64;
                i += 1;
            }
        }

        #[inline]
        pub(super) unsafe fn residuals_counted(
            _t: VectorToken,
            y: *const f64,
            m: usize,
            b: f64,
            lo: f64,
            hi: f64,
            out: *mut f64,
        ) -> (usize, usize) {
            let vb = vdupq_n_f64(b);
            let vlo = vdupq_n_f64(lo);
            let vhi = vdupq_n_f64(hi);
            let four = vdupq_n_f64(4.0);
            let mut x0 = vld1q_f64(LANES0.as_ptr());
            let mut x1 = vld1q_f64(LANES1.as_ptr());
            let (mut below0, mut below1) = (vdupq_n_u64(0), vdupq_n_u64(0));
            let (mut le0, mut le1) = (vdupq_n_u64(0), vdupq_n_u64(0));
            let mut i = 0usize;
            while i + 4 <= m {
                let r0 = vsubq_f64(vld1q_f64(y.add(i)), vmulq_f64(vb, x0));
                let r1 = vsubq_f64(vld1q_f64(y.add(i + 2)), vmulq_f64(vb, x1));
                vst1q_f64(out.add(i), r0);
                vst1q_f64(out.add(i + 2), r1);
                below0 = vsubq_u64(below0, vcltq_f64(r0, vlo));
                below1 = vsubq_u64(below1, vcltq_f64(r1, vlo));
                le0 = vsubq_u64(le0, vcleq_f64(r0, vhi));
                le1 = vsubq_u64(le1, vcleq_f64(r1, vhi));
                x0 = vaddq_f64(x0, four);
                x1 = vaddq_f64(x1, four);
                i += 4;
            }
            let mut below = vaddvq_u64(vaddq_u64(below0, below1)) as usize;
            let mut le = vaddvq_u64(vaddq_u64(le0, le1)) as usize;
            while i < m {
                let r = *y.add(i) - b * i as f64;
                *out.add(i) = r;
                below += (r < lo) as usize;
                le += (r <= hi) as usize;
                i += 1;
            }
            (below, le)
        }

        #[inline]
        pub(super) unsafe fn sign_sum(_t: VectorToken, y: *const f64, m: usize, a: f64, b: f64) -> i64 {
            let va = vdupq_n_f64(a);
            let vb = vdupq_n_f64(b);
            let four = vdupq_n_f64(4.0);
            let four_u = vdupq_n_u64(4);
            let mut x0 = vld1q_f64(LANES0.as_ptr());
            let mut x1 = vld1q_f64(LANES1.as_ptr());
            let mut k0 = vld1q_u64(RANKS0.as_ptr());
            let mut k1 = vld1q_u64(RANKS1.as_ptr());
            let (mut pos0, mut pos1) = (vdupq_n_u64(0), vdupq_n_u64(0));
            let (mut neg0, mut neg1) = (vdupq_n_u64(0), vdupq_n_u64(0));
            let mut i = 0usize;
            while i + 4 <= m {
                let r0 = vsubq_f64(vld1q_f64(y.add(i)), vaddq_f64(va, vmulq_f64(vb, x0)));
                let r1 = vsubq_f64(vld1q_f64(y.add(i + 2)), vaddq_f64(va, vmulq_f64(vb, x1)));
                pos0 = vaddq_u64(pos0, vandq_u64(vcgtzq_f64(r0), k0));
                pos1 = vaddq_u64(pos1, vandq_u64(vcgtzq_f64(r1), k1));
                neg0 = vaddq_u64(neg0, vandq_u64(vcltzq_f64(r0), k0));
                neg1 = vaddq_u64(neg1, vandq_u64(vcltzq_f64(r1), k1));
                x0 = vaddq_f64(x0, four);
                x1 = vaddq_f64(x1, four);
                k0 = vaddq_u64(k0, four_u);
                k1 = vaddq_u64(k1, four_u);
                i += 4;
            }
            let mut sum =
                vaddvq_u64(vaddq_u64(pos0, pos1)) as i64 - vaddvq_u64(vaddq_u64(neg0, neg1)) as i64;
            while i < m {
                let resid = *y.add(i) - (a + b * i as f64);
                if resid > 0.0 {
                    sum += i as i64;
                } else if resid < 0.0 {
                    sum -= i as i64;
                }
                i += 1;
            }
            sum
        }
    }

    #[cfg(target_arch = "x86_64")]
    mod arch {
        use super::VectorToken;
        use std::arch::x86_64::*;

        #[inline]
        pub(super) unsafe fn residuals(
            _t: VectorToken,
            y: *const f64,
            m: usize,
            b: f64,
            out: *mut f64,
        ) {
            residuals_avx2(y, m, b, out)
        }

        #[inline]
        pub(super) unsafe fn residuals_counted(
            _t: VectorToken,
            y: *const f64,
            m: usize,
            b: f64,
            lo: f64,
            hi: f64,
            out: *mut f64,
        ) -> (usize, usize) {
            residuals_counted_avx2(y, m, b, lo, hi, out)
        }

        #[inline]
        pub(super) unsafe fn sign_sum(_t: VectorToken, y: *const f64, m: usize, a: f64, b: f64) -> i64 {
            sign_sum_avx2(y, m, a, b)
        }

        #[inline]
        #[target_feature(enable = "avx2")]
        unsafe fn hsum_epi64(v: __m256i) -> i64 {
            let mut lanes = [0i64; 4];
            _mm256_storeu_si256(lanes.as_mut_ptr() as *mut __m256i, v);
            lanes[0]
                .wrapping_add(lanes[1])
                .wrapping_add(lanes[2])
                .wrapping_add(lanes[3])
        }

        #[target_feature(enable = "avx2")]
        unsafe fn residuals_avx2(y: *const f64, m: usize, b: f64, out: *mut f64) {
            let vb = _mm256_set1_pd(b);
            let four = _mm256_set1_pd(4.0);
            let mut x = _mm256_setr_pd(0.0, 1.0, 2.0, 3.0);
            let mut i = 0usize;
            while i + 4 <= m {
                let r = _mm256_sub_pd(_mm256_loadu_pd(y.add(i)), _mm256_mul_pd(vb, x));
                _mm256_storeu_pd(out.add(i), r);
                x = _mm256_add_pd(x, four);
                i += 4;
            }
            while i < m {
                *out.add(i) = *y.add(i) - b * i as f64;
                i += 1;
            }
        }

        #[target_feature(enable = "avx2")]
        unsafe fn residuals_counted_avx2(
            y: *const f64,
            m: usize,
            b: f64,
            lo: f64,
            hi: f64,
            out: *mut f64,
        ) -> (usize, usize) {
            let vb = _mm256_set1_pd(b);
            let vlo = _mm256_set1_pd(lo);
            let vhi = _mm256_set1_pd(hi);
            let four = _mm256_set1_pd(4.0);
            let mut x = _mm256_setr_pd(0.0, 1.0, 2.0, 3.0);
            let mut below = _mm256_setzero_si256();
            let mut le = _mm256_setzero_si256();
            let mut i = 0usize;
            while i + 4 <= m {
                let r = _mm256_sub_pd(_mm256_loadu_pd(y.add(i)), _mm256_mul_pd(vb, x));
                _mm256_storeu_pd(out.add(i), r);
                below = _mm256_sub_epi64(
                    below,
                    _mm256_castpd_si256(_mm256_cmp_pd::<_CMP_LT_OQ>(r, vlo)),
                );
                le = _mm256_sub_epi64(le, _mm256_castpd_si256(_mm256_cmp_pd::<_CMP_LE_OQ>(r, vhi)));
                x = _mm256_add_pd(x, four);
                i += 4;
            }
            let mut below = hsum_epi64(below) as usize;
            let mut le = hsum_epi64(le) as usize;
            while i < m {
                let r = *y.add(i) - b * i as f64;
                *out.add(i) = r;
                below += (r < lo) as usize;
                le += (r <= hi) as usize;
                i += 1;
            }
            (below, le)
        }

        #[target_feature(enable = "avx2")]
        unsafe fn sign_sum_avx2(y: *const f64, m: usize, a: f64, b: f64) -> i64 {
            let va = _mm256_set1_pd(a);
            let vb = _mm256_set1_pd(b);
            let zero = _mm256_setzero_pd();
            let four = _mm256_set1_pd(4.0);
            let four_i = _mm256_set1_epi64x(4);
            let mut x = _mm256_setr_pd(0.0, 1.0, 2.0, 3.0);
            let mut k = _mm256_setr_epi64x(0, 1, 2, 3);
            let mut pos = _mm256_setzero_si256();
            let mut neg = _mm256_setzero_si256();
            let mut i = 0usize;
            while i + 4 <= m {
                let r = _mm256_sub_pd(
                    _mm256_loadu_pd(y.add(i)),
                    _mm256_add_pd(va, _mm256_mul_pd(vb, x)),
                );
                let gt = _mm256_castpd_si256(_mm256_cmp_pd::<_CMP_GT_OQ>(r, zero));
                let lt = _mm256_castpd_si256(_mm256_cmp_pd::<_CMP_LT_OQ>(r, zero));
                pos = _mm256_add_epi64(pos, _mm256_and_si256(gt, k));
                neg = _mm256_add_epi64(neg, _mm256_and_si256(lt, k));
                x = _mm256_add_pd(x, four);
                k = _mm256_add_epi64(k, four_i);
                i += 4;
            }
            let mut sum = hsum_epi64(pos) - hsum_epi64(neg);
            while i < m {
                let resid = *y.add(i) - (a + b * i as f64);
                if resid > 0.0 {
                    sum += i as i64;
                } else if resid < 0.0 {
                    sum -= i as i64;
                }
                i += 1;
            }
            sum
        }
    }

    #[cfg(not(any(
        all(target_arch = "aarch64", target_feature = "neon"),
        target_arch = "x86_64"
    )))]
    mod arch {
        use super::VectorToken;

        pub(super) unsafe fn residuals(
            _t: VectorToken,
            y: *const f64,
            m: usize,
            b: f64,
            out: *mut f64,
        ) {
            for i in 0..m {
                *out.add(i) = *y.add(i) - b * i as f64;
            }
        }

        pub(super) unsafe fn residuals_counted(
            _t: VectorToken,
            y: *const f64,
            m: usize,
            b: f64,
            lo: f64,
            hi: f64,
            out: *mut f64,
        ) -> (usize, usize) {
            let (mut below, mut le) = (0, 0);
            for i in 0..m {
                let r = *y.add(i) - b * i as f64;
                *out.add(i) = r;
                below += (r < lo) as usize;
                le += (r <= hi) as usize;
            }
            (below, le)
        }

        pub(super) unsafe fn sign_sum(_t: VectorToken, y: *const f64, m: usize, a: f64, b: f64) -> i64 {
            let mut sum = 0i64;
            for i in 0..m {
                let resid = *y.add(i) - (a + b * i as f64);
                if resid > 0.0 {
                    sum += i as i64;
                } else if resid < 0.0 {
                    sum -= i as i64;
                }
            }
            sum
        }
    }

}

// ── The previous ESD critical values (a test-only copy, comments stripped) ───

fn previous_ln_gamma(x: f64) -> f64 {
    const COF: [f64; 6] = [
        76.180_091_729_471_46,
        -86.505_320_329_416_77,
        24.014_098_240_830_91,
        -1.231_739_572_450_155,
        0.120_865_097_386_617_9e-2,
        -0.539_523_938_495_3e-5,
    ];
    let mut tmp = x + 5.5;
    tmp -= (x + 0.5) * tmp.ln();
    let mut y = x;
    let mut ser = 1.000_000_000_190_015;
    for c in COF {
        y += 1.0;
        ser += c / y;
    }
    -tmp + (2.506_628_274_631_000_5 * ser / x).ln()
}

fn previous_beta_fraction(a: f64, b: f64, x: f64) -> f64 {
    const MAX_ITERS: usize = 300;
    const EPS: f64 = 3e-14;
    const TINY: f64 = 1e-300;

    let qab = a + b;
    let qap = a + 1.0;
    let qam = a - 1.0;
    let mut c = 1.0;
    let mut d = 1.0 - qab * x / qap;
    if d.abs() < TINY {
        d = TINY;
    }
    d = 1.0 / d;
    let mut h = d;
    for m in 1..=MAX_ITERS {
        let mf = m as f64;
        let m2 = 2.0 * mf;
        let mut aa = mf * (b - mf) * x / ((qam + m2) * (a + m2));
        d = 1.0 + aa * d;
        if d.abs() < TINY {
            d = TINY;
        }
        c = 1.0 + aa / c;
        if c.abs() < TINY {
            c = TINY;
        }
        d = 1.0 / d;
        h *= d * c;
        aa = -(a + mf) * (qab + mf) * x / ((a + m2) * (qap + m2));
        d = 1.0 + aa * d;
        if d.abs() < TINY {
            d = TINY;
        }
        c = 1.0 + aa / c;
        if c.abs() < TINY {
            c = TINY;
        }
        d = 1.0 / d;
        let del = d * c;
        h *= del;
        if (del - 1.0).abs() <= EPS {
            break;
        }
    }
    h
}

fn previous_incomplete_beta(x: f64, a: f64, b: f64) -> f64 {
    if !(x > 0.0) {
        return 0.0;
    }
    if x >= 1.0 {
        return 1.0;
    }
    if !(a > 0.0) || !(b > 0.0) {
        return f64::NAN;
    }
    let ln_beta = previous_ln_gamma(a + b) - previous_ln_gamma(a) - previous_ln_gamma(b);
    let bt = (ln_beta + a * x.ln() + b * (1.0 - x).ln()).exp();
    if x < (a + 1.0) / (a + b + 2.0) {
        bt * previous_beta_fraction(a, b, x) / a
    } else {
        1.0 - bt * previous_beta_fraction(b, a, 1.0 - x) / b
    }
}

const T_QUANTILE_MAX: f64 = 1e3;

fn previous_t_quantile(p: f64, nu: f64) -> f64 {
    if !(p > 0.0) {
        return f64::INFINITY;
    }
    if p >= 0.5 {
        return 0.0;
    }
    if !(nu > 0.0) {
        return f64::NAN;
    }
    let tail = |t: f64| 0.5 * previous_incomplete_beta(nu / (nu + t * t), 0.5 * nu, 0.5);
    let (mut lo, mut hi) = (0.0f64, T_QUANTILE_MAX);
    if tail(hi) > p {
        return hi;
    }
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if mid == lo || mid == hi {
            break;
        }
        if tail(mid) > p {
            lo = mid;
        } else {
            hi = mid;
        }
        if hi - lo <= 1e-12 * (1.0 + hi) {
            break;
        }
    }
    0.5 * (lo + hi)
}

fn previous_esd_critical(n: usize, i: usize, alpha: f64) -> f64 {
    if i + 3 > n || !(alpha > 0.0) || alpha >= 1.0 {
        return f64::INFINITY;
    }
    let nn = (n - i) as f64;
    let nu = nn - 2.0;
    let t = previous_t_quantile(alpha / (2.0 * nn), nu);
    if !t.is_finite() {
        return f64::INFINITY;
    }
    t * (nn - 1.0) / ((nu + t * t) * nn).sqrt()
}

