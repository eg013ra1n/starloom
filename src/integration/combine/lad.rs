//! The least-absolute-deviation line `y = a + b·i` over `values[i]`, `i = 0..k−1` (math reference §3.4): the line
//! [`super::reject_linear_fit`] clips against.
//!
//! # Method
//!
//! `F(a, b) = Σ|y_i − a − b·i|` is convex and piecewise linear, and a minimum is reached on a line through two data
//! points (a vertex). The search walks from vertex to vertex, each step strictly lowering `F`:
//!
//! 1. **Start.** `b0` = the warm-start slope if finite, else the least-squares slope if finite, else 0; the pivot `p`
//!    is the index of the `⌊(k−1)/2⌋`-th smallest `y_i − b0·i` (ties by index).
//! 2. **Pencil at `p`** (the best line through point `p`; Karst 1958): with the slopes `s_i = (y_i − y_p)/(i − p)`
//!    and the weights `|i − p|`, `F` along the pencil is `Σ|i − p|·|s_i − b|`, so its minimum is the weighted median:
//!    the smallest `s` with `2·Σ_{s_j ≤ s}|j − p| ≥ W`, `W = Σ|i − p|`, found by an O(k) weighted selection.
//! 3. **Test** at the line `(p, b)`, in integers only. `Z = {p} ∪ {i : s_i = b}` are the points on the line; every
//!    other point's residual has the sign `σ_i = sgn(i − p)·sgn(s_i − b)`. With `A0 = Σσ_i`, `A1 = Σσ_i·i` and
//!    `D(c) = Σ_{j∈Z}|j − c|`, the derivative of `F` along a rotation about the point `c ∈ Z` is
//!    `ψ⁺(c) = A0·c − A1 + D(c)` with the slope rising and `ψ⁻(c) = A1 − A0·c + D(c)` with it falling. The line is
//!    optimal exactly when `ψ±(c) ≥ 0` for every `c ∈ Z`: at a vertex the directional derivative is positively
//!    homogeneous and linear between the `2|Z|` rotation rays (the only directions in which a zero residual changes
//!    sign), `|Z| ≥ 2` cuts the plane into sectors narrower than π, so it is non-negative everywhere when it is on
//!    every ray (a pure intercept move lies inside a sector and needs no check of its own). Otherwise the next pivot
//!    is the `c` with the most negative `ψ` (ties: the smallest `c`), whose pencil holds a strictly lower line, and
//!    the search goes back to step 2. This descent between pencils is Wesolowsky's (1981); Bloomfield & Steiger
//!    (1983) survey both. `F` falls strictly over finitely many vertices, so the walk ends (measured pencil steps per
//!    call on the production shape, a sorted Gaussian with 5 % outliers through f32 at `k` = 20–1 000: 2.7–4.6 from
//!    a cold start, 2.1–4.3 from a warm seed 5 % off the optimum; a whole linear-fit rejection makes several calls).
//!
//! The integer test at degenerate vertices (more than two points on the line) is our own formulation, and so is the
//! canonical point below.
//!
//! # The canonical point
//!
//! When the minimiser is a set (a convex polygon; a few percent of real stacks, more with ties), the returned line is
//! a point of it fixed by the data alone: `b*` = the midpoint of its slope interval `[b_lo, b_hi]`, then `a*` = the
//! midpoint of the optimal intercepts at `b*` (the median interval of `y_i − b*·i`; odd `k`: the median). `b_hi` is
//! found by walking up from the optimal vertex: while some `c ∈ Z` has `ψ⁺(c) = 0`, move to the upper end of the
//! optimal slope set of pencil `c`; `b_lo` the same way down. Usually no extra pencil is needed. The answer does not
//! depend on the start (a cold call, a warm one and a badly seeded one return the same bits).
//!
//! # Floating point
//!
//! Every sign decision compares two slopes from the same pivot, and correctly rounded division is monotone in the
//! exact quotient, so when the numerators `y_i − y_p` are exact (f32 data within a dynamic range of 2^29, whose
//! differences fit in 53 bits) rounding can merge two slopes into a false tie but never invert an order. For integer
//! data with `range·k² < 2^52` (every 16-bit ADU stack, `k ≤ 20 000`) every comparison is exact and so is the
//! optimum; on general f64 data the numerators round too, an ulp-level inversion is possible, and the optimum is
//! exact only up to such ulp-level ties. `W`, `A0`, `A1` and `D` are integers. Only `+ − × ÷` and comparisons run,
//! so the result is the same bits on every platform.
//!
//! A non-finite `y` returns the least-squares line before any of this (the guard [`least_squares_line`] keeps, bit
//! for bit, from the earlier routine); `k = 0` gives `(0, 0)` and `k = 1` gives `(y_0, 0)`.

use std::cell::{Cell, RefCell};

use super::simd::{select_order_stats, SelectScratch};
use super::LAD_STEPS;

/// Slices at or below this length are sorted outright by the weighted selection.
const SMALL_SORT: usize = 16;

/// Window passes a pencil tries before it selects over every slope.
const GALLOP_MAX: i32 = 24;

/// Halvings of a crowded window a pencil tries before it selects over what is left.
const HALVE_MAX: u32 = 60;

/// Halvings in a row that leave a crowded window as full as before: the halving stops there.
const STALL_MAX: u32 = 3;

/// The buffers one call reuses (grown, never shrunk): the slopes from the current pivot in index order, the
/// selection's `(slope, weight)` pairs, the points on the line, the residuals, and the residual selection's buffers.
#[derive(Default)]
struct Scratch {
    slopes: Vec<f64>,
    work: Vec<(f64, u32)>,
    on_line: Vec<u32>,
    residuals: Vec<f64>,
    select: SelectScratch,
    /// The start's slope and the two middle values of `y_i − b0·i` (equal for odd `k`): when the walk ends on that
    /// very slope, the intercept is read from here instead of selecting again.
    start_median: Option<(f64, f64, f64)>,
    /// Test-only: how the calling thread's last [`lad_line`] call ended its descent — `Some(true)` on a vertex that
    /// passed the step-3 test, `Some(false)` when the step cap stopped it first, `None` when no descent ran.
    #[cfg(test)]
    last_descent: Option<bool>,
}

thread_local! {
    // The line runs inside the per-pixel band loop: one set of buffers per thread, not a fresh `Vec` per pixel.
    static SCRATCH: RefCell<Scratch> = RefCell::new(Scratch::default());
    // The pencil window's first half-width relative to the slope scale, learned from the calls before on this
    // thread. It only decides how many passes a pencil takes, never what it returns.
    static WINDOW_REL: Cell<f64> = const { Cell::new(1.0 / 4096.0) };
}

/// The least-squares line over `values` (the guard a non-finite input takes, and the cold start's slope): the earlier
/// routine's expressions, unchanged, so a NaN- or inf-carrying stack keeps the answer it had.
pub(super) fn least_squares_line(values: &[f64]) -> (f64, f64) {
    let n = values.len();
    let nf = n as f64;
    let (mut sx, mut sy, mut sxx, mut sxy) = (0.0, 0.0, 0.0, 0.0);
    for (i, &y) in values.iter().enumerate() {
        let x = i as f64;
        sx += x;
        sy += y;
        sxx += x * x;
        sxy += x * y;
    }
    // del = n·Σ(x − x̄)², strictly positive for n >= 2 distinct ranks.
    let del = nf * sxx - sx * sx;
    if del.abs() <= f64::EPSILON {
        return (sy / nf, 0.0); // unreachable for distinct ranks; guard only
    }
    let b_ls = (nf * sxy - sx * sy) / del;
    let a_ls = (sy - b_ls * sx) / nf;
    (a_ls, b_ls)
}

/// Test-only: records that the calling thread's last call ran no descent.
#[cfg(test)]
fn no_descent() {
    SCRATCH.with(|cell| cell.borrow_mut().last_descent = None);
}

#[cfg(not(test))]
#[inline(always)]
fn no_descent() {}

/// The least-absolute-deviation line `(a, b)` over `values` (see the module doc). `warm_start_b`, the caller's
/// previous slope, only shortens the walk: the answer is the same bits from any start.
pub(crate) fn lad_line(values: &[f64], warm_start_b: Option<f64>) -> (f64, f64) {
    let k = values.len();
    if k < 2 {
        no_descent();
        return if k == 0 { (0.0, 0.0) } else { (values[0], 0.0) };
    }
    let b0 = match warm_start_b {
        Some(b) if b.is_finite() => b,
        _ => {
            let (_, b) = least_squares_line(values);
            if b.is_finite() {
                b
            } else {
                0.0
            }
        }
    };
    SCRATCH.with(|cell| {
        let scratch = &mut *cell.borrow_mut();
        let mut steps = 0u64;
        let line = canonical_line(values, b0, scratch, &mut steps);
        LAD_STEPS.with(|c| c.set(c.get() + steps));
        line
    })
    .unwrap_or_else(|| {
        no_descent();
        least_squares_line(values)
    })
}

/// The descent (steps 1–3) and the canonical point; `None` when a sample is not finite (the caller takes the
/// least-squares guard).
fn canonical_line(values: &[f64], b0: f64, sc: &mut Scratch, steps: &mut u64) -> Option<(f64, f64)> {
    let k = values.len();
    // `cap` bounds the pencil steps of one call, the descent's and (twice over, per direction) the canonical walk's.
    // Each step lowers F strictly, so no vertex comes back and the descent ends on an optimal vertex long before the
    // cap (a few steps in practice); the cap only bounds a walk that ulp-level false ties could confuse. At the cap
    // the descent stops where it is: the line returned is the last pencil's best line through its pivot (a vertex
    // that failed the test, so not necessarily the minimum), with the median intercept at its slope and no canonical
    // walk (`last_descent` reads `Some(false)` in tests). The tests assert the cap is never reached on their corpus.
    let cap = 4 * k as u64 + 8;
    let scale = (values[k - 1] - values[0]).abs() / k as f64;
    let mut p = start_pivot(values, b0, sc)?;
    let mut hint = b0;
    let (mut b, mut test) = loop {
        *steps += 1;
        let (b, _) = pencil(values, p, hint, scale, sc);
        let test = vertex_test(&sc.slopes, p, b, &mut sc.on_line);
        if test.worst >= 0 || *steps >= cap {
            break (b, test);
        }
        p = test.worst_at;
        hint = b;
    };
    #[cfg(test)]
    {
        sc.last_descent = Some(test.worst >= 0);
    }
    if test.worst < 0 {
        // Stopped by the cap: no optimal vertex to walk from.
        test.rise_flat = None;
        test.fall_flat = None;
    }
    let (b_lo, b_hi) = match (test.fall_flat, test.rise_flat) {
        (None, None) => (b, b),
        (fall, rise) => {
            let b_hi = walk(values, b, rise, true, scale, sc, steps, cap);
            let b_lo = walk(values, b, fall, false, scale, sc, steps, cap);
            (b_lo, b_hi)
        }
    };
    if b_lo != b_hi {
        b = 0.5 * (b_lo + b_hi);
    }
    // A zero slope is +0.0 whichever pivot it was divided from (`0/1` and `0/−1` differ in sign only).
    let b = b + 0.0;
    Some((median_intercept(values, b, sc), b))
}

/// The `rank`-th smallest of `v` (NaN-free) by value: the branch-free selection, or the standard one past its round
/// cap. A zero may come back with either sign; callers compare numerically or normalise it.
#[inline]
fn order_stats(v: &[f64], rank: usize, need_lower: bool, sel: &mut SelectScratch, spare: &mut Vec<f64>) -> (f64, f64) {
    if let Some(r) = select_order_stats(v, rank, need_lower, sel) {
        return r;
    }
    spare.clear();
    spare.extend_from_slice(v);
    let (left, &mut kth, _) = spare.select_nth_unstable_by(rank, f64::total_cmp);
    let lower = if need_lower { left.iter().copied().fold(f64::NEG_INFINITY, f64::max) } else { kth };
    (lower, kth)
}

/// Step 1's pivot: the index of the `⌊(k−1)/2⌋`-th smallest `y_i − b0·i`, ties by index; `None` when a sample is not
/// finite (nothing is selected then).
#[inline]
fn start_pivot(values: &[f64], b0: f64, sc: &mut Scratch) -> Option<usize> {
    let k = values.len();
    let r = &mut sc.residuals;
    if r.len() != k {
        r.resize(k, 0.0);
    }
    let mut finite = true;
    for (i, (o, &y)) in r.iter_mut().zip(values).enumerate() {
        *o = y - b0 * i as f64;
        finite &= y.is_finite();
    }
    if !finite {
        return None;
    }
    let rank = (k - 1) / 2;
    // One selection serves the pivot (rank `⌊(k−1)/2⌋`: the lower middle value of an even `k`, the middle one of an
    // odd `k`) and the intercept when the line ends at this slope.
    let (lower, upper) = order_stats(r, k / 2, k % 2 == 0, &mut sc.select, &mut sc.slopes);
    sc.start_median = Some((b0, lower, upper));
    let v = if k % 2 == 0 { lower } else { upper };
    // Of the residuals equal to `v` (numerically), the one at rank `rank` in index order.
    let mut skip = rank - r.iter().filter(|&&x| x < v).count();
    for (i, &x) in r.iter().enumerate() {
        if x == v {
            if skip == 0 {
                return Some(i);
            }
            skip -= 1;
        }
    }
    Some(rank) // unreachable: `v` is one of the residuals
}

/// `Σ_i |i − p|·[s_i ≤ x]` and how many slopes are `≤ x`, in one pass (the pivot's own slope is NaN and weighs 0).
fn weight_count_le(slopes: &[f64], p: usize, x: f64) -> (u64, u64) {
    let p = p as i64;
    let (mut w, mut c) = (0u64, 0u64);
    for (i, &s) in slopes.iter().enumerate() {
        let inside = (s <= x) as u64;
        w += inside * (i as i64 - p).unsigned_abs();
        c += inside;
    }
    (w, c)
}

/// [`weight_count_le`] and `Σ_i |i − p|·[s_i < x]` as well, in one pass: `(w_le, w_lt, count_le)`.
#[inline(always)]
fn weights_at(slopes: &[f64], p: usize, x: f64) -> (u64, u64, u64) {
    let p = p as i64;
    let (mut le, mut lt, mut c) = (0u64, 0u64, 0u64);
    for (i, &s) in slopes.iter().enumerate() {
        let d = (i as i64 - p).unsigned_abs();
        le += (s <= x) as u64 * d;
        lt += (s < x) as u64 * d;
        c += (s <= x) as u64;
    }
    (le, lt, c)
}

/// The smallest slope above `x` (+∞ when none).
fn min_above(slopes: &[f64], x: f64) -> f64 {
    slopes.iter().fold(f64::INFINITY, |m, &s| if s > x && s < m { s } else { m })
}

/// Step 2: the slopes from pivot `p` into `slopes` (index order; `slopes[p]` is `0/0`) and the optimal slope set of
/// the pencil, `(lo, hi)`: `lo` the weighted median, `hi` the next larger slope when the cumulative weight meets
/// `W/2` exactly at `lo` (the pencil is flat between them), else `lo`.
///
/// The weighted median is searched near `hint` (the slope of the line the walk comes from, or the start's slope): one
/// pass weighs the slopes at and below it, which says on which side the median lies; windows widening eightfold from
/// `hint` on that side are weighed until one holds it; only that window's slopes are selected. The value is the
/// weighted median whatever the hint — a far hint only costs passes — and the selection over every slope remains for
/// a window that never closes. A window crowded with slopes is halved at most `HALVE_MAX` times, and not past
/// `STALL_MAX` halvings in a row that take nothing out of it (see the loop).
fn pencil(values: &[f64], p: usize, hint: f64, scale: f64, sc: &mut Scratch) -> (f64, f64) {
    let k = values.len();
    let (yp, pf) = (values[p], p as f64);
    let slopes = &mut sc.slopes;
    slopes.clear();
    slopes.extend(values.iter().enumerate().map(|(i, &y)| (y - yp) / (i as f64 - pf)));
    let (below, above) = (p as u64, (k - 1 - p) as u64);
    let total = below * (below + 1) / 2 + above * (above + 1) / 2;
    if hint.is_finite() {
        let (le, lt, c_hint) = weights_at(slopes, p, hint);
        if 2 * le >= total && 2 * lt < total {
            // The hint is the median.
            return (hint, if 2 * le == total { min_above(slopes, hint) } else { hint });
        }
        let up = 2 * le < total;
        let rel = WINDOW_REL.with(Cell::get);
        let mut delta = rel * (hint.abs() + scale);
        // Each edge is weighed with the count of slopes at or below it, so the window's population is known before
        // any slope is moved.
        let (mut lo_e, mut hi_e, mut base) = (hint, hint, le);
        let (mut c_lo, mut c_hi) = (c_hint, c_hint);
        for pass in 0..GALLOP_MAX {
            let found = if up {
                hi_e = lo_e + delta;
                let (w, c) = weight_count_le(slopes, p, hi_e);
                c_hi = c;
                let found = 2 * w >= total;
                if !found {
                    lo_e = hi_e;
                    base = w;
                    c_lo = c;
                }
                found
            } else {
                lo_e = hi_e - delta;
                let (w, c) = weight_count_le(slopes, p, lo_e);
                c_lo = c;
                let found = 2 * w < total;
                if found {
                    base = w;
                } else {
                    hi_e = lo_e;
                    c_hi = c;
                }
                found
            };
            if found {
                // The median lies in (lo_e, hi_e], with `base` weighing every slope at or below lo_e. A crowded
                // window is halved by one more weighing while that is cheaper than selecting over it. Halving stops
                // after `STALL_MAX` rounds in a row that take no slope out of the window (the slopes left are equal,
                // or a halving cannot split them: many slopes equal to the median exactly would otherwise halve the
                // window down to the last representable value, some 1 000 rounds) and after `HALVE_MAX` rounds. Either way the answer
                // is the same: the weighted median is the smallest slope with `2·W(≤ s) ≥ total`, and any window
                // that holds it selects it, so the halving only decides how many slopes the selection sees.
                let first = c_hi - c_lo;
                let crowded = (k as u64 / 16).max(16);
                let (mut halvings, mut stalled) = (0, 0);
                while c_hi - c_lo > crowded && halvings < HALVE_MAX {
                    halvings += 1;
                    let population = c_hi - c_lo;
                    let mid = lo_e + 0.5 * (hi_e - lo_e);
                    if !(mid > lo_e && mid < hi_e) {
                        break;
                    }
                    let (w, c) = weight_count_le(slopes, p, mid);
                    if 2 * w >= total {
                        hi_e = mid;
                        c_hi = c;
                    } else {
                        lo_e = mid;
                        base = w;
                        c_lo = c;
                    }
                    stalled = if c_hi - c_lo == population { stalled + 1 } else { 0 };
                    if stalled == STALL_MAX {
                        break;
                    }
                }
                let n = compact_window(slopes, p, lo_e, hi_e, &mut sc.work);
                let new_rel = if pass == 0 && first > 24 { rel * 0.25 } else if pass >= 2 { rel * 8.0 } else { rel };
                WINDOW_REL.with(|c| c.set(new_rel.clamp(1e-18, 1.0)));
                let (lo, hi) = weighted_median(&mut sc.work[..n], total, base);
                return (lo, hi.unwrap_or_else(|| min_above(&sc.slopes, hi_e)));
            }
            delta *= 8.0;
            if !delta.is_finite() {
                break;
            }
        }
    }
    let n = compact_window(slopes, p, f64::NAN, f64::NAN, &mut sc.work);
    let (lo, hi) = weighted_median(&mut sc.work[..n], total, 0);
    (lo, hi.unwrap_or(f64::INFINITY))
}

/// The `(slope, weight)` pairs with `lo_e < s ≤ hi_e` into the front of `work` (every non-NaN slope when the edges
/// are NaN), branch-free; returns how many.
fn compact_window(slopes: &[f64], p: usize, lo_e: f64, hi_e: f64, work: &mut Vec<(f64, u32)>) -> usize {
    work.clear();
    work.resize(slopes.len(), (0.0, 0));
    let all = lo_e.is_nan();
    let mut n = 0usize;
    for (i, &s) in slopes.iter().enumerate() {
        work[n] = (s, (i as i64 - p as i64).unsigned_abs() as u32);
        let inside = if all { i != p } else { s > lo_e && s <= hi_e };
        n += inside as usize;
    }
    n
}

/// The weighted median of `(slope, weight)` pairs lying above slopes that weigh `below`, all weights `total`: the
/// smallest slope `lo` with `2·(below + Σ_{s ≤ lo} w) ≥ total`, and the upper end of the optimal set (see
/// [`pencil`]) — `None` when that is the first slope above every pair given. O(n) expected: a three-way partition
/// around a median-of-three pivot keeps only the side holding the answer; a slice that partitions badly too often is
/// sorted instead.
fn weighted_median(work: &mut [(f64, u32)], total: u64, below: u64) -> (f64, Option<f64>) {
    let (mut lo, mut hi) = (0usize, work.len());
    let mut below = below; // weight of the pairs known to lie below the live slice
    let mut next_up: Option<f64> = None; // the smallest slope known to lie above it, if known
    let mut rounds_left = 2 * (usize::BITS - work.len().leading_zeros()) + 8;
    loop {
        let n = hi - lo;
        if n <= SMALL_SORT || rounds_left == 0 {
            let r = &mut work[lo..hi];
            if n <= SMALL_SORT {
                insertion_sort(r);
            } else {
                r.sort_unstable_by(|x, y| x.0.total_cmp(&y.0));
            }
            let mut cum = below;
            let mut j = 0;
            while j < r.len() {
                let v = r[j].0;
                let mut l = j;
                while l < r.len() && r[l].0 == v {
                    cum += u64::from(r[l].1);
                    l += 1;
                }
                if 2 * cum >= total {
                    let up = if 2 * cum == total { r.get(l).map(|x| x.0).or(next_up) } else { Some(v) };
                    return (v, up);
                }
                j = l;
            }
            // Unreachable: the weights below and inside the slice reach `total`.
            return (r.last().map_or(f64::INFINITY, |x| x.0), next_up);
        }
        rounds_left -= 1;
        let r = &mut work[lo..hi];
        let pivot = median_of_three(r[0].0, r[n / 2].0, r[n - 1].0);
        let (mut lt, mut i, mut gt) = (0usize, 0usize, n);
        let (mut w_less, mut w_eq) = (0u64, 0u64);
        while i < gt {
            let s = r[i].0;
            if s < pivot {
                w_less += u64::from(r[i].1);
                r.swap(lt, i);
                lt += 1;
                i += 1;
            } else if s > pivot {
                gt -= 1;
                r.swap(i, gt);
            } else {
                w_eq += u64::from(r[i].1);
                i += 1;
            }
        }
        if 2 * (below + w_less) >= total {
            hi = lo + lt;
            next_up = Some(pivot);
        } else if 2 * (below + w_less + w_eq) >= total {
            let up = if 2 * (below + w_less + w_eq) == total {
                match r[gt..].iter().map(|x| x.0).reduce(f64::min) {
                    Some(m) => Some(next_up.map_or(m, |u| u.min(m))),
                    None => next_up,
                }
            } else {
                Some(pivot)
            };
            return (pivot, up);
        } else {
            below += w_less + w_eq;
            lo += gt;
        }
    }
}

/// The middle of three slopes (all finite or ±inf, never NaN): one of them, so the partition's equal part is never
/// empty.
#[inline]
fn median_of_three(a: f64, b: f64, c: f64) -> f64 {
    if a < b {
        if b < c {
            b
        } else if a < c {
            c
        } else {
            a
        }
    } else if a < c {
        a
    } else if b < c {
        c
    } else {
        b
    }
}

fn insertion_sort(r: &mut [(f64, u32)]) {
    for i in 1..r.len() {
        let x = r[i];
        let mut j = i;
        while j > 0 && r[j - 1].0 > x.0 {
            r[j] = r[j - 1];
            j -= 1;
        }
        r[j] = x;
    }
}

/// Step 3's outcome at a line `(p, b)`.
#[derive(Debug, PartialEq)]
struct VertexTest {
    /// The most negative `ψ` over `Z` and both directions (`>= 0`: optimal) ...
    worst: i64,
    /// ... and the point it rotates about (ties: the smallest).
    worst_at: usize,
    /// The smallest `c ∈ Z` with `ψ⁺(c) = 0` (the minimiser continues to steeper lines about it), if any.
    rise_flat: Option<usize>,
    /// The smallest `c ∈ Z` with `ψ⁻(c) = 0`, if any.
    fall_flat: Option<usize>,
}

/// Step 3: the exact first-order test at the line through point `p` with slope `b` (one of `slopes`), in integers;
/// the sign sums are branch-free.
///
/// `ψ⁺(c) = A0·c − A1 + D(c)` and `ψ⁻(c) = A1 − A0·c + D(c)` are convex in `c` (`D` is a sum of `|j − c|`), so over
/// the ascending points `c_0 < … < c_{m−1}` of `Z` each is a convex sequence: it falls while the slope between
/// `c_j` and `c_{j+1}`, `±A0 + 2j + 2 − m` (the points left of `c` minus those right of it, plus `±A0`), is negative,
/// and its smallest value, and the first `c` that takes it, sit at the first `j` where that slope is not negative. The
/// test needs only those two minima (is each `≥ 0`, and where is it `0`), so it weighs two points of `Z` instead of
/// all of them; a negative minimum (a vertex that is not optimal) names its rotation point the same way. The result is
/// the one [`vertex_scan`] gives by weighing every point, in integers, so no answer depends on which one ran.
fn vertex_test(slopes: &[f64], p: usize, b: f64, on_line: &mut Vec<u32>) -> VertexTest {
    let (mut a0, mut a1) = (0i64, 0i64);
    if on_line.len() < slopes.len() + 1 {
        on_line.resize(slopes.len() + 1, 0);
    }
    let mut nz = 0usize;
    // Left of the pivot `i − p < 0`, so the residual's sign is the opposite of `s_i − b`'s.
    for (i, &s) in slopes[..p].iter().enumerate() {
        let sg = (s < b) as i64 - (s > b) as i64;
        a0 += sg;
        a1 += sg * i as i64;
        on_line[nz] = i as u32;
        nz += (s == b) as usize;
    }
    on_line[nz] = p as u32;
    nz += 1;
    for (j, &s) in slopes[p + 1..].iter().enumerate() {
        let i = (p + 1 + j) as i64;
        let sg = (s > b) as i64 - (s < b) as i64;
        a0 += sg;
        a1 += sg * i;
        on_line[nz] = i as u32;
        nz += (s == b) as usize;
    }
    let z = &on_line[..nz];
    if nz < 2 {
        return vertex_scan(z, a0, a1, p);
    }
    let m = nz as i64;
    let sum: i64 = z.iter().map(|&c| i64::from(c)).sum();
    // The first index at which the slope `sign·A0 + 2j + 2 − m` is not negative.
    let first_rising = |sign: i64| ((m - 2 - sign * a0 + 1).div_euclid(2)).clamp(0, m - 1) as usize;
    let psi = |j: usize, rise: bool| {
        let c = i64::from(z[j]);
        let prefix: i64 = z[..j].iter().map(|&x| i64::from(x)).sum();
        let j = j as i64;
        let d = c * j - prefix + (sum - prefix - c) - c * (m - 1 - j);
        if rise {
            a0 * c - a1 + d
        } else {
            a1 - a0 * c + d
        }
    };
    let (jr, jf) = (first_rising(1), first_rising(-1));
    let (rise, fall) = (psi(jr, true), psi(jf, false));
    if rise < 0 || fall < 0 {
        return vertex_scan(z, a0, a1, p);
    }
    let (cr, cf) = (z[jr] as usize, z[jf] as usize);
    let worst = rise.min(fall);
    let worst_at = match (rise == worst, fall == worst) {
        (true, true) => cr.min(cf),
        (true, false) => cr,
        _ => cf,
    };
    VertexTest { worst, worst_at, rise_flat: (rise == 0).then_some(cr), fall_flat: (fall == 0).then_some(cf) }
}

/// [`vertex_test`]'s second half by weighing every point of `Z` (`z`, ascending), from a running prefix sum: the
/// answer whatever the minima are, and the one a vertex that is not optimal takes.
fn vertex_scan(z: &[u32], a0: i64, a1: i64, p: usize) -> VertexTest {
    let nz = z.len() as i64;
    let sum: i64 = z.iter().map(|&c| i64::from(c)).sum();
    let mut prefix = 0i64;
    let mut out = VertexTest { worst: i64::MAX, worst_at: p, rise_flat: None, fall_flat: None };
    for (j, &c) in z.iter().enumerate() {
        let (c, j) = (i64::from(c), j as i64);
        let d = c * j - prefix + (sum - prefix - c) - c * (nz - 1 - j);
        let rise = a0 * c - a1 + d;
        let fall = a1 - a0 * c + d;
        let m = rise.min(fall);
        if m < out.worst {
            out.worst = m;
            out.worst_at = c as usize;
        }
        if rise == 0 && out.rise_flat.is_none() {
            out.rise_flat = Some(c as usize);
        }
        if fall == 0 && out.fall_flat.is_none() {
            out.fall_flat = Some(c as usize);
        }
        prefix += c;
    }
    out
}

/// The far end of the optimal slope interval from the optimal vertex with slope `b`, in the direction `rise`: while a
/// point `c` on the line has a zero rotation derivative that way, move to the far end of pencil `c`'s optimal slope
/// set. `flat` is the first such `c` of the starting vertex's test.
#[allow(clippy::too_many_arguments)]
fn walk(
    values: &[f64],
    b: f64,
    flat: Option<usize>,
    rise: bool,
    scale: f64,
    sc: &mut Scratch,
    steps: &mut u64,
    cap: u64,
) -> f64 {
    let (mut b, mut flat) = (b, flat);
    while let Some(c) = flat {
        if *steps >= 2 * cap {
            break;
        }
        *steps += 1;
        let (lo, hi) = pencil(values, c, b, scale, sc);
        let next = if rise { hi } else { lo };
        // `b` is optimal in pencil `c`, so the far end lies beyond it; anything else is a false tie: stop.
        if !(if rise { next > b } else { next < b }) {
            break;
        }
        b = next;
        let test = vertex_test(&sc.slopes, c, b, &mut sc.on_line);
        flat = if rise { test.rise_flat } else { test.fall_flat };
    }
    b
}

/// The midpoint of the median interval of `y_i − b·i` (odd `k`: the median), the optimal intercepts at slope `b`; a
/// zero comes back as +0.0, so the bits do not depend on the selection's path.
#[inline]
fn median_intercept(values: &[f64], b: f64, sc: &mut Scratch) -> f64 {
    let k = values.len();
    let (lower, upper) = match sc.start_median {
        Some((b0, lower, upper)) if b0.to_bits() == b.to_bits() => (lower, upper),
        _ => {
            let r = &mut sc.residuals;
            r.clear();
            r.extend(values.iter().enumerate().map(|(i, &y)| y - b * i as f64));
            order_stats(r, k / 2, k % 2 == 0, &mut sc.select, &mut sc.slopes)
        }
    };
    let a = if k % 2 == 1 { upper } else { 0.5 * (lower + upper) };
    a + 0.0
}

#[cfg(test)]
mod tests {
    use super::super::test_stacks::{pathological_stack, Rng, PATHOLOGICAL_NAMES, PATHOLOGICAL_SHAPES};
    use super::*;

    /// The method note's five shapes, rounded through f32 and sorted ascending (what `reject_linear_fit` hands over):
    /// 0 normal with 0–20 % high outliers, 1 uniform, 2 ADU integers with ties, 3 values in {0, 1, 2}, 4 a noisy ramp.
    fn stack(rng: &mut Rng, k: usize, shape: u64) -> Vec<f64> {
        let outliers = 0.2 * rng.next_f64();
        let mut v: Vec<f64> = (0..k)
            .map(|i| {
                let x = match shape {
                    0 if rng.next_f64() < outliers => 120.0 + 180.0 * rng.next_f64(),
                    0 => 100.0 + 5.0 * rng.gauss(),
                    1 => 100.0 * rng.next_f64(),
                    2 => (1000.0 + 3.0 * rng.gauss()).round(),
                    3 => (3.0 * rng.next_f64()).floor(),
                    _ => 10.0 + 0.5 * i as f64 + 0.3 * rng.gauss(),
                };
                f64::from(x as f32)
            })
            .collect();
        v.sort_by(f64::total_cmp);
        v
    }

    fn two_sum(a: f64, b: f64) -> (f64, f64) {
        let s = a + b;
        let bb = s - a;
        (s, (a - (s - bb)) + (b - bb))
    }

    /// `Σ|y_i − a − b·i|` in double-double (each residual and the sum carry their rounding error), so two lines a few
    /// ulp apart compare by their true objectives.
    fn objective(values: &[f64], a: f64, b: f64) -> f64 {
        let (mut hi, mut lo) = (0.0f64, 0.0f64);
        for (i, &y) in values.iter().enumerate() {
            let x = i as f64;
            let p = b * x;
            let pe = b.mul_add(x, -p); // b·x = p + pe exactly
            let (s1, e1) = two_sum(y, -a);
            let (s2, e2) = two_sum(s1, -p);
            let (rh, rl) = two_sum(s2, e1 + e2 - pe);
            let (rh, rl) = if rh < 0.0 || (rh == 0.0 && rl < 0.0) { (-rh, -rl) } else { (rh, rl) };
            let (h, e) = two_sum(hi, rh);
            hi = h;
            lo += e + rl;
        }
        hi + lo
    }

    /// The minimum over every line through two data points (a minimum of `F` is one of them).
    fn brute_force_min(values: &[f64]) -> f64 {
        let k = values.len();
        let mut best = f64::INFINITY;
        for i in 0..k {
            for j in i + 1..k {
                let b = (values[j] - values[i]) / (j - i) as f64;
                let a = values[i] - b * i as f64;
                best = best.min(objective(values, a, b));
            }
        }
        best
    }

    fn bits(l: (f64, f64)) -> (u64, u64) {
        (l.0.to_bits(), l.1.to_bits())
    }

    fn descent_passed() -> bool {
        SCRATCH.with(|cell| cell.borrow().last_descent) == Some(true)
    }

    /// Bars (1) and (2) of the method note: on 1 560 seeded stacks (k = 2..=40, 8 seeds, 5 shapes) the line reaches
    /// the brute-force minimum (within 1e−12 of it, in double-double), its descent ends on a vertex that passes the
    /// step-3 test, and the canonical point is the same bits from a cold start, from `b*` and from `3b* + 1`.
    #[test]
    fn lad_line_reaches_the_minimum_and_one_canonical_point_from_any_start() {
        let mut worst = 0.0f64;
        for shape in 0..5u64 {
            for k in 2..=40usize {
                for seed in 0..8u64 {
                    let mut rng = Rng(0x1AD0_0000 ^ (shape << 40) ^ ((k as u64) << 16) ^ seed);
                    let v = stack(&mut rng, k, shape);
                    let cold = lad_line(&v, None);
                    assert!(descent_passed(), "shape {shape} k {k} seed {seed}: the descent did not end on the test");
                    let f_min = brute_force_min(&v);
                    let f = objective(&v, cold.0, cold.1);
                    assert!(f <= f_min * (1.0 + 1e-12), "shape {shape} k {k} seed {seed}: F {f:e} above the minimum {f_min:e} ({v:?})");
                    if f_min > 0.0 {
                        worst = worst.max((f - f_min) / f_min);
                    }
                    for warm in [cold.1, 3.0 * cold.1 + 1.0] {
                        let w = lad_line(&v, Some(warm));
                        assert!(descent_passed());
                        assert_eq!(bits(w), bits(cold), "shape {shape} k {k} seed {seed}: warm {warm} gave {w:?}, cold {cold:?}");
                    }
                }
            }
        }
        eprintln!("lad_line: worst relative excess over the brute force {worst:e}");
    }

    /// Unsorted input and larger stacks: the method uses no ordering of `y`, and the exactness does not fade with `k`.
    #[test]
    fn lad_line_is_exact_on_unsorted_and_larger_stacks() {
        let mut rng = Rng(0x1AD0_0001);
        for shape in 0..5u64 {
            for k in [7usize, 23, 40] {
                let mut v = stack(&mut rng, k, shape);
                for i in (1..k).rev() {
                    let j = (rng.next_f64() * (i + 1) as f64) as usize;
                    v.swap(i, j);
                }
                let l = lad_line(&v, None);
                let f_min = brute_force_min(&v);
                assert!(objective(&v, l.0, l.1) <= f_min * (1.0 + 1e-12), "unsorted shape {shape} k {k}");
            }
            let v = stack(&mut rng, 200, shape);
            let l = lad_line(&v, None);
            assert!(descent_passed());
            let f_min = brute_force_min(&v);
            assert!(objective(&v, l.0, l.1) <= f_min * (1.0 + 1e-12), "k 200 shape {shape}");
        }
    }

    /// `|got − want|` within 4 ulp of `scale`.
    fn near(got: f64, want: f64, scale: f64) -> bool {
        let unit = f64::from_bits(scale.abs().to_bits() & 0x7ff0_0000_0000_0000) * f64::EPSILON;
        (got - want).abs() <= 4.0 * unit
    }

    /// The method note's case table (`task-6-lad-cases.md`): the exact minimum and the canonical point, each within
    /// 4 ulp (the intercept's ulp taken at the data's scale when the exact intercept is 0).
    #[test]
    fn lad_line_reproduces_the_exact_cases() {
        let cases: [(&[f64], f64, f64, f64); 13] = [
            (&[3.0, 7.0], 0.0, 3.0, 4.0),
            (&[0.0, 1.0, 1.0], 0.5, 0.0, 0.5),
            (&[5.0, 5.0, 5.0, 5.0, 5.0], 0.0, 5.0, 0.0),
            (&[0.0, 1.0, 2.0, 3.0, 100.0], 96.0, 0.0, 1.0),
            (&[0.0, 0.0, 0.0, 1.0], 1.0, -1.0 / 8.0, 1.0 / 4.0),
            (&[0.0, 0.0, 1.0, 1.0], 2.0 / 3.0, 0.0, 1.0 / 3.0),
            (&[0.0, 0.0, 1.0, 1.0, 2.0, 2.0], 6.0 / 5.0, 0.0, 2.0 / 5.0),
            (&[0.0, 1e300, 1e300], 5.000_000_000_000_000_3e299, 0.0, 5.000_000_000_000_000_3e299),
            (&[0.0, 0.0, 1.0, 1.0], 2.0 / 3.0, 0.0, 1.0 / 3.0),
            (&[998.0, 1001.0, 1002.0, 1002.0], 3.0, 7991.0 / 8.0, 5.0 / 4.0),
            (&[996.0, 997.0, 1000.0, 1004.0], 3.0, 7961.0 / 8.0, 11.0 / 4.0),
            (&[999.0, 1000.0, 1001.0, 1010.0], 8.0, 998.0, 3.0),
            (&[999.0, 1000.0, 1001.0, 1006.0], 4.0, 1997.0 / 2.0, 2.0),
        ];
        for (v, f_ref, a_ref, b_ref) in cases {
            let y_scale = v.iter().fold(0.0f64, |m, y| m.max(y.abs()));
            for warm in [None, Some(0.0), Some(-7.5)] {
                let (a, b) = lad_line(v, warm);
                let f = objective(v, a, b);
                let ok_f = if f_ref == 0.0 { f == 0.0 } else { near(f, f_ref, f_ref) };
                let ok_b = if b_ref == 0.0 { b == 0.0 } else { near(b, b_ref, b_ref) };
                let ok_a = near(a, a_ref, a_ref.abs().max(y_scale));
                assert!(ok_f && ok_a && ok_b, "{v:?} warm {warm:?}: ({a:?}, {b:?}) F {f:?}, want ({a_ref:?}, {b_ref:?}) F {f_ref:?}");
            }
        }
        assert_eq!(lad_line(&[], None), (0.0, 0.0));
        assert_eq!(lad_line(&[4.5], Some(3.0)), (4.5, 0.0));
    }

    /// The least-squares line from its normal equations, typed afresh here (the guard's formula): `n·Σx² − (Σx)²`
    /// in the denominator, the slope, then the intercept. A NaN or an infinity in `y` runs through it unchanged.
    fn least_squares_oracle(y: &[f64]) -> (f64, f64) {
        let n = y.len() as f64;
        let sx: f64 = (0..y.len()).map(|i| i as f64).sum();
        let sxx: f64 = (0..y.len()).map(|i| (i as f64) * (i as f64)).sum();
        let sy: f64 = y.iter().sum();
        let sxy: f64 = y.iter().enumerate().map(|(i, v)| i as f64 * v).sum();
        let del = n * sxx - sx * sx;
        let b = (n * sxy - sx * sy) / del;
        ((sy - b * sx) / n, b)
    }

    /// A non-finite sample returns the least-squares line of the normal equations, bit for bit (a NaN propagates
    /// through it as it would through any evaluation of the formula), from any start.
    #[test]
    fn lad_line_returns_the_least_squares_line_on_non_finite_input() {
        let cases: [&[f64]; 6] = [
            &[1.0, 2.0, f64::NAN, 4.0, 5.0],
            &[f64::NAN, f64::NAN, f64::NAN],
            &[1.0, 2.0, 3.0, 4.0, f64::INFINITY, 6.0],
            &[f64::NEG_INFINITY, 0.0, 1.0],
            &[f64::INFINITY, f64::NEG_INFINITY],
            &[0.5, f64::NAN],
        ];
        for v in cases {
            let want = least_squares_oracle(v);
            for warm in [None, Some(0.25), Some(f64::NAN)] {
                assert_eq!(bits(lad_line(v, warm)), bits(want), "{v:?} warm {warm:?}");
                assert_eq!(SCRATCH.with(|c| c.borrow().last_descent), None, "{v:?}: no descent ran");
            }
        }
        // And on finite data the oracle is the cold start's slope, not the answer: sanity of the formula itself.
        let (a, b) = least_squares_oracle(&[1.0, 3.0, 5.0, 7.0]);
        assert!((a - 1.0).abs() < 1e-12 && (b - 2.0).abs() < 1e-12);
    }

    /// The pencil's weighted median against a sort: every split of the weight, ties included, both ends.
    #[test]
    fn weighted_median_matches_a_sorted_scan() {
        let mut rng = Rng(0x1AD0_0002);
        for trial in 0..4000 {
            let n = 1 + trial % 90;
            let distinct = 1 + (rng.next_f64() * n as f64) as usize;
            let pairs: Vec<(f64, u32)> = (0..n)
                .map(|_| ((rng.next_f64() * distinct as f64).floor() - 3.0, 1 + (rng.next_f64() * 9.0) as u32))
                .collect();
            let total: u64 = pairs.iter().map(|p| u64::from(p.1)).sum();
            let mut sorted = pairs.clone();
            sorted.sort_by(|x, y| x.0.total_cmp(&y.0));
            let mut cum = 0u64;
            let mut want = None;
            for (j, p) in sorted.iter().enumerate() {
                cum += u64::from(p.1);
                let last_of_value = sorted.get(j + 1).is_none_or(|q| q.0 != p.0);
                if last_of_value && 2 * cum >= total {
                    let up = if 2 * cum == total { sorted.get(j + 1).map_or(f64::INFINITY, |q| q.0) } else { p.0 };
                    want = Some((p.0, up));
                    break;
                }
            }
            let (want_lo, want_hi) = want.unwrap();
            let mut work = pairs.clone();
            let (lo, hi) = weighted_median(&mut work, total, 0);
            assert_eq!((lo, hi.unwrap_or(f64::INFINITY)), (want_lo, want_hi), "trial {trial}: {pairs:?}");
            // The same median from the pairs at or above it alone, the rest given as weight below.
            let below: u64 = pairs.iter().filter(|q| q.0 < want_lo).map(|q| u64::from(q.1)).sum();
            let mut upper: Vec<(f64, u32)> = pairs.iter().copied().filter(|q| q.0 >= want_lo).collect();
            let (lo, hi) = weighted_median(&mut upper, total, below);
            assert_eq!((lo, hi.unwrap_or(f64::INFINITY)), (want_lo, want_hi), "trial {trial} offset {below}");
        }
    }
    /// The slopes the pencil at `p` hands the vertex test: run the pencil, return `(slopes, b)`.
    fn pencil_at(v: &[f64], p: usize) -> (Vec<f64>, f64) {
        let mut sc = Scratch::default();
        let scale = (v[v.len() - 1] - v[0]).abs() / v.len() as f64;
        let (b, _) = pencil(v, p, f64::NAN, scale, &mut sc);
        (sc.slopes.clone(), b)
    }

    /// Method note bar (1) and (2) on the crowded shapes (a saturated core, 80 % zeros, x16 quantization): the minimum,
    /// the descent ending on a vertex that passes the test, identical bits from cold, `b*` and `3b* + 1`.
    #[test]
    fn lad_line_is_exact_and_canonical_on_crowded_stacks() {
        for shape in 0..PATHOLOGICAL_SHAPES {
            for k in 2..=40usize {
                for seed in 0..6u64 {
                    let mut rng = Rng(0xC20D_0000 ^ (shape << 40) ^ ((k as u64) << 16) ^ seed);
                    let v = pathological_stack(&mut rng, k, shape);
                    let cold = lad_line(&v, None);
                    assert!(descent_passed(), "crowded shape {shape} k {k} seed {seed}: the descent did not end on the test");
                    let f_min = brute_force_min(&v);
                    let f = objective(&v, cold.0, cold.1);
                    assert!(f <= f_min * (1.0 + 1e-12), "crowded shape {shape} k {k} seed {seed}: F {f:e} above {f_min:e} ({v:?})");
                    for warm in [cold.1, 3.0 * cold.1 + 1.0, -2.5] {
                        let w = lad_line(&v, Some(warm));
                        assert!(descent_passed());
                        assert_eq!(bits(w), bits(cold), "crowded shape {shape} k {k} seed {seed}: warm {warm} gave {w:?}, cold {cold:?}");
                    }
                }
            }
            for (k, seeds) in [(60usize, 4u64), (200, 2)] {
                for seed in 0..seeds {
                    let mut rng = Rng(0xC20D_1000 ^ (shape << 40) ^ ((k as u64) << 16) ^ seed);
                    let v = pathological_stack(&mut rng, k, shape);
                    let cold = lad_line(&v, None);
                    assert!(descent_passed(), "crowded shape {shape} k {k} seed {seed}");
                    let f_min = brute_force_min(&v);
                    assert!(objective(&v, cold.0, cold.1) <= f_min * (1.0 + 1e-12), "crowded shape {shape} k {k} seed {seed}");
                    assert_eq!(bits(lad_line(&v, Some(cold.1))), bits(cold), "crowded shape {shape} k {k} seed {seed}: warm");
                }
            }
        }
    }

    /// The learned window only decides how many passes a pencil takes: a window of 1e−18 of the slope scale (every
    /// gallop pass grows it eightfold), one of 1.0 (the first pass holds nearly every slope) and the default give the
    /// same bits, and every descent ends on a vertex that passed the test (the step cap is never reached).
    #[test]
    fn lad_line_does_not_depend_on_the_learned_window() {
        let mut stacks: Vec<Vec<f64>> = Vec::new();
        let mut rng = Rng(0x71DE_0000);
        for shape in 0..5u64 {
            for k in [9usize, 30, 61, 208, 1000] {
                stacks.push(stack(&mut rng, k, shape));
            }
        }
        for shape in 0..PATHOLOGICAL_SHAPES {
            for k in [30usize, 60, 200] {
                stacks.push(pathological_stack(&mut rng, k, shape));
            }
        }
        for (n, v) in stacks.iter().enumerate() {
            WINDOW_REL.with(|c| c.set(1.0 / 4096.0));
            let base = lad_line(v, None);
            assert!(descent_passed(), "stack {n}: the descent did not end on an optimal vertex");
            for rel in [1e-18, 1e-12, 1.0] {
                for warm in [None, Some(base.1), Some(0.3 * base.1 - 2.0)] {
                    WINDOW_REL.with(|c| c.set(rel));
                    let got = lad_line(v, warm);
                    assert!(descent_passed(), "stack {n} window {rel} warm {warm:?}: not an optimal vertex");
                    assert_eq!(bits(got), bits(base), "stack {n} (k {}) window {rel} warm {warm:?}", v.len());
                }
            }
        }
    }

    /// The descent ends on a vertex that passes the step-3 test on every stack of the corpus (the production shape at
    /// the bench's sizes, the five shapes, the crowded shapes), cold and warm: the step cap never decides an answer.
    #[test]
    fn lad_descent_ends_on_an_optimal_vertex_on_the_corpus() {
        let mut rng = Rng(0x0D35_0000);
        for k in [20usize, 60, 208, 1000] {
            for _ in 0..40 {
                let mut v: Vec<f64> = (0..k)
                    .map(|_| {
                        let x = if rng.next_f64() < 0.05 { 150.0 + 100.0 * rng.next_f64() } else { 100.0 + 5.0 * rng.gauss() };
                        f64::from(x as f32)
                    })
                    .collect();
                v.sort_by(f64::total_cmp);
                let cold = lad_line(&v, None);
                assert!(descent_passed(), "production k {k}");
                let warm = lad_line(&v, Some(cold.1 * 1.05));
                assert!(descent_passed(), "production k {k} warm");
                assert_eq!(bits(warm), bits(cold));
            }
        }
        for shape in 0..5u64 {
            for k in 2..=120usize {
                let v = stack(&mut rng, k, shape);
                lad_line(&v, None);
                assert!(descent_passed(), "shape {shape} k {k}");
            }
        }
        for shape in 0..PATHOLOGICAL_SHAPES {
            for k in 2..=120usize {
                let v = pathological_stack(&mut rng, k, shape);
                lad_line(&v, None);
                assert!(descent_passed(), "crowded shape {shape} k {k}");
            }
        }
    }

    /// The vertex test that weighs two points of `Z` is the one that weighs them all: every pivot of a spread of
    /// stacks, at the pencil's best slope (an optimal vertex for some pivots, not for others).
    #[test]
    fn vertex_test_matches_the_scan_over_every_point() {
        let mut rng = Rng(0x7E57_0000);
        let mut on_line = Vec::new();
        let mut optimal = 0;
        for shape in 0..5u64 {
            for k in [2usize, 3, 4, 5, 8, 13, 24, 40] {
                for _ in 0..4 {
                    for v in [stack(&mut rng, k, shape), pathological_stack(&mut rng, k, shape % PATHOLOGICAL_SHAPES)] {
                        for p in 0..k {
                            let (slopes, b) = pencil_at(&v, p);
                            let fast = vertex_test(&slopes, p, b, &mut on_line);
                            // The scan, from the same sums.
                            let (mut a0, mut a1) = (0i64, 0i64);
                            let mut z = Vec::new();
                            for (i, &s) in slopes.iter().enumerate() {
                                if i == p {
                                    z.push(i as u32);
                                    continue;
                                }
                                let sg = (i as i64 - p as i64).signum() * ((s > b) as i64 - (s < b) as i64);
                                a0 += sg;
                                a1 += sg * i as i64;
                                if s == b {
                                    z.push(i as u32);
                                }
                            }
                            let slow = vertex_scan(&z, a0, a1, p);
                            assert_eq!(fast, slow, "shape {shape} k {k} pivot {p}: {v:?}");
                            optimal += (fast.worst >= 0) as usize;
                        }
                    }
                }
            }
        }
        assert!(optimal > 100, "only {optimal} optimal vertices in the sample");
    }

    /// Seconds per call of `f`, the best of five rounds of `reps` calls.
    fn time_per_call(reps: usize, mut f: impl FnMut()) -> f64 {
        let mut best = f64::INFINITY;
        for _ in 0..5 {
            let t = std::time::Instant::now();
            for _ in 0..reps {
                f();
            }
            best = best.min(t.elapsed().as_secs_f64() / reps as f64);
        }
        best
    }

    /// Timing of the line and its pencil steps per call (no routine to compare with: the 0.2 routine it replaced is gone,
    /// its numbers are in the CHANGELOG and the release notes). Run with
    /// `cargo test --release --lib bench_lad_line -- --ignored --nocapture`.
    #[test]
    #[ignore = "timing; run with --release --ignored"]
    fn bench_lad_line() {
        eprintln!("| stack | k | start | seconds per call | pencil steps per call |");
        let mut rng = Rng(0x51A7_0000);
        for shape in 0..=PATHOLOGICAL_SHAPES {
            for k in [20usize, 30, 60, 200, 1000] {
                let count = (100_000 / k).clamp(64, 2048);
                let stacks: Vec<Vec<f64>> = (0..count)
                    .map(|_| {
                        if shape == PATHOLOGICAL_SHAPES {
                            let mut v: Vec<f64> = (0..k)
                                .map(|_| {
                                    let x = if rng.next_f64() < 0.05 { 150.0 + 100.0 * rng.next_f64() } else { 100.0 + 5.0 * rng.gauss() };
                                    f64::from(x as f32)
                                })
                                .collect();
                            v.sort_by(f64::total_cmp);
                            v
                        } else {
                            pathological_stack(&mut rng, k, shape)
                        }
                    })
                    .collect();
                let cold: Vec<f64> = stacks.iter().map(|v| lad_line(v, None).1).collect();
                for warm_start in [false, true] {
                    let seed = |j: usize| warm_start.then(|| cold[j] * if j % 2 == 0 { 1.05 } else { 0.95 });
                    let run = || {
                        for (j, v) in stacks.iter().enumerate() {
                            std::hint::black_box(lad_line(v, seed(j)));
                        }
                    };
                    let _ = super::super::take_rejection_counters();
                    run();
                    let steps = super::super::take_rejection_counters().1 as f64 / count as f64;
                    let t = time_per_call(1 + (0.1 / time_per_call(1, run)) as usize, run) / count as f64;
                    let name = if shape == PATHOLOGICAL_SHAPES { "production" } else { PATHOLOGICAL_NAMES[shape as usize] };
                    eprintln!("| {name} | {k} | {} | {t:.3e} | {steps:.2} |", if warm_start { "warm" } else { "cold" });
                }
            }
        }
    }
}
