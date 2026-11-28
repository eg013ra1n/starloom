//! The generalized-ESD critical values (Rosner 1983) and the Student's t quantile they are read from, and the
//! error-function family the rejection routines in [`super::combine`] need — all dependency-free (ruling R-M4c-2).
//!
//! Why a second copy of `erfc`/`erfinv` exists: `stacking::robust` already
//! carries the same formulas, but `stacking` is gated behind
//! `render + solver` while `integration` is not, so the integration engine
//! cannot import them. This module is the ungated copy; a test in
//! `stacking::robust` cross-checks the two against each other so they can
//! never drift apart silently.
//!
//! # The t quantile, written for the ESD domain
//!
//! The generalized-ESD critical value `λ_i` (math reference §3.4) is the one consumer of the t quantile, always in the
//! upper tail: `p = α/(2m) ≤ 1/6` for a stack of `m ≥ 3` samples. With `θ = arctan(t/√ν)`, `s = sin θ = t/√(ν + t²)`
//! and `c = cos θ`, the critical value needs only `s`: `λ = t(m−1)/√((ν+t²)m) = (m−1)·s/√m`, bounded by `(m−1)/√m` for
//! every `t`, so no cap on `t` is needed.
//!
//! The tail `Q(t) = P(T > t) = (1/B(½, ν/2))·∫_s^1 (1−u²)^{ν/2−1} du` (A&S 26.7.1 in the substitution `u = sin`) is
//! evaluated without a difference of large numbers: expanding `(1+u)^{ν/2−1}` binomially about `u = s` and
//! integrating term by term gives
//!
//! ```text
//! Q = c^ν / ((1+s)·B(½, ν/2)) · S,   S = Σ_{i≥0} g_i w^i,   w = (1−s)/(1+s),
//! g_0 = 2/ν,   g_{i+1} = g_i·(ν−2−2i)/(ν+2+2i)          [S = (2/ν)·₂F₁(1−ν/2, 1; ν/2+1; −w)]
//! ```
//!
//! a finite sum of positive terms for even `ν` and, for odd `ν`, positive terms followed by an alternating tail; every
//! term ratio is below `w` in magnitude. This series was derived for this crate (it was not found in the literature
//! searched; no claim beyond that). `c^ν` is `exp(−(ν/2)·ln1p(t²/ν))` and `w = x/(1+s)²` with `x = ν/(ν+t²)`, so
//! nothing cancels in either tail. The normaliser `1/B(½, ν/2) = Γ((ν+1)/2)/(√π·Γ(ν/2))` is the exact half-integer
//! recurrence up to `ν = 64` and the difference of two Stirling series (DLMF §5.11) above it.
//!
//! The root of `ln Q(e^u) = ln p` is found by Halley's method in `u = ln t`, where both derivatives are closed forms of
//! `s` and `S`; the start is the smaller of the leading tail term's root and two Cornish–Fisher terms (A&S 26.7.5)
//! around the normal deviate of A&S 26.2.23. Measured on 616 reference values (`m` = 3..20 000, `α` = 0.5..1e−6,
//! `tests/fixtures/esd-lambda-oracle.tsv`): about 3 steps, every `λ` within 4 ulp.
//!
//! A 26 Mpx plane hands the rejection routine tens of millions of pixel stacks that all share the same frame count, so
//! the `λ` vector is memoised per `(n, alpha)` in a thread-local (R-M4c-2) — `with_esd_lambdas` is the only way the hot
//! path reads it.

use std::cell::RefCell;
use std::collections::HashMap;

// ── Error-function family (ungated copy of `stacking::robust`'s) ────────────

/// Complementary error function, computed without cancellation in the tail
/// (Abramowitz & Stegun 7.1.26, |error| ≤ 1.5e-7).
pub fn erfc(x: f64) -> f64 {
    if x < 0.0 {
        2.0 - erfc_pos(-x)
    } else {
        erfc_pos(x)
    }
}

fn erfc_pos(x: f64) -> f64 {
    const P: f64 = 0.3275911;
    const A: [f64; 5] = [
        0.254829592,
        -0.284496736,
        1.421413741,
        -1.453152027,
        1.061405429,
    ];
    let t = 1.0 / (1.0 + P * x);
    let poly = t * (A[0] + t * (A[1] + t * (A[2] + t * (A[3] + t * A[4]))));
    poly * (-x * x).exp()
}

/// Inverse error function (Giles 2012, "Approximating the erfinv Function", GPU Computing Gems Jade Edition: the
/// single-precision coefficient set evaluated in f64: relative error ≈ 1e-6 on (−1, 1)).
pub fn erfinv(x: f64) -> f64 {
    if x <= -1.0 {
        return f64::NEG_INFINITY;
    }
    if x >= 1.0 {
        return f64::INFINITY;
    }
    let w = -((1.0 - x) * (1.0 + x)).ln();
    let p = if w < 5.0 {
        let w = w - 2.5;
        let mut p = 2.81022636e-08;
        p = 3.43273939e-07 + p * w;
        p = -3.5233877e-06 + p * w;
        p = -4.39150654e-06 + p * w;
        p = 0.00021858087 + p * w;
        p = -0.00125372503 + p * w;
        p = -0.00417768164 + p * w;
        p = 0.246640727 + p * w;
        1.50140941 + p * w
    } else {
        let w = w.sqrt() - 3.0;
        let mut p = -0.000200214257;
        p = 0.000100950558 + p * w;
        p = 0.00134934322 + p * w;
        p = -0.00367342844 + p * w;
        p = 0.00573950773 + p * w;
        p = -0.0076224613 + p * w;
        p = 0.00943887047 + p * w;
        p = 1.00167406 + p * w;
        2.83297682 + p * w
    };
    p * x
}


// ── Student's t upper tail and quantile (the ESD domain, `p ≤ 1/6`) ──────────

/// `1/B(½, ν/2) = Γ((ν+1)/2) / (√π·Γ(ν/2))` for an integer `ν ≥ 1`.
///
/// Up to `ν = 64` the exact recurrence `r_{ν+2} = r_ν·(ν+1)/ν` from `r_1 = 1/π`, `r_2 = 1/2` (a division and a multiplication per step, so up to 63 roundings, at ν = 63 with the rounded `1/π`).
/// Above it, with `z = ν/2 > 32`, the difference of the Stirling series of `ln Γ(z + h)` at `h = ½` and `h = 0` (DLMF
/// §5.11, `B_k(½) = (2^{1−k} − 1)·B_k`): `√(z/π)·exp(−1/(8z) + 1/(192z³) − 1/(640z⁵) + 17/(14336z⁷) − 31/(18432z⁹))`,
/// truncation below 2e−19.
fn inv_beta_half(nu: u32) -> f64 {
    if nu <= 64 {
        let (mut r, mut e) = if nu % 2 == 0 { (0.5, 2u32) } else { (std::f64::consts::FRAC_1_PI, 1u32) };
        while e < nu {
            r *= (f64::from(e) + 1.0) / f64::from(e);
            e += 2;
        }
        return r;
    }
    let z = 0.5 * f64::from(nu);
    let z2 = z * z;
    let series = (-1.0 / 8.0
        + (1.0 / 192.0 + (-1.0 / 640.0 + (17.0 / 14336.0 - 31.0 / 18432.0 / z2) / z2) / z2) / z2)
        / z;
    (z / std::f64::consts::PI).sqrt() * series.exp()
}

/// A tail term below this fraction of the running sum ends the series `S`: every later term is smaller by at least the
/// factor `w`, so what is left is below one ulp of `S` (an alternating tail) or `w/(1−w)` of the last term.
const TAIL_SERIES_EPS: f64 = 1.0 / (1u64 << 56) as f64;

/// The upper tail at `t = e^u` for `ν` degrees of freedom: `(ln Q, S, s)` with `Q = P(T > t)`, `S` the module's series
/// and `s = t/√(ν + t²)`. `ln_inv_beta` is `ln(1/B(½, ν/2))`.
fn upper_tail(u: f64, nu: f64, ln_inv_beta: f64) -> (f64, f64, f64) {
    let t = u.exp();
    let r2 = nu / (t * t); // ν/t²: 0 when t² overflows
    let s = 1.0 / (1.0 + r2).sqrt();
    let x = r2 / (1.0 + r2); // cos²θ = ν/(ν + t²)
    let w = x / ((1.0 + s) * (1.0 + s)); // (1 − s)/(1 + s), without the cancellation
    let mut g = 2.0 / nu;
    let mut sum = g;
    let mut w_pow = 1.0;
    let mut i = 0.0;
    loop {
        g *= (nu - 2.0 - 2.0 * i) / (nu + 2.0 + 2.0 * i);
        i += 1.0;
        if g == 0.0 {
            break; // even ν: the sum is finite
        }
        w_pow *= w;
        let term = g * w_pow;
        sum += term;
        if term.abs() <= TAIL_SERIES_EPS * sum {
            break;
        }
    }
    let tt = t * t / nu;
    // ln(1 + t²/ν); once t²/ν is past 1e300 (or overflows: α below ~1e−290 at ν = 1) from ln t itself.
    let ln_1p_tt = if tt < 1e300 { tt.ln_1p() } else { 2.0 * u - nu.ln() + r2.ln_1p() };
    let ln_q = -0.5 * nu * ln_1p_tt + sum.ln() - s.ln_1p() + ln_inv_beta;
    (ln_q, sum, s)
}

/// The upper-tail standard normal deviate for `0 < p ≤ ½` (A&S 26.2.23, |error| < 4.5e−4): the start's centre.
fn normal_upper_deviate(p: f64) -> f64 {
    let t = (-2.0 * p.ln()).sqrt();
    t - (2.515517 + t * (0.802853 + t * 0.010328)) / (1.0 + t * (1.432788 + t * (0.189269 + t * 0.001308)))
}

/// The Halley start: the smaller of the leading tail term's root `√ν·(p·ν·B)^{−1/ν}` (right far in the tail, at small
/// `ν`) and two Cornish–Fisher terms of A&S 26.7.5 around the normal deviate (right near the centre, at large `ν`).
fn t_start(p: f64, nu: f64, inv_beta: f64) -> f64 {
    let t_tail = nu.sqrt() * (-(p * nu / inv_beta).ln() / nu).exp();
    let z = normal_upper_deviate(p);
    let z3 = z * z * z;
    let t_cf = z + (z3 + z) / (4.0 * nu) + (5.0 * z3 * z * z + 16.0 * z3 + 3.0 * z) / (96.0 * nu * nu);
    t_tail.min(t_cf)
}

/// Halley steps after which the root search stops whatever the step size (measured: mean 3.0, at most 5).
const HALLEY_MAX_STEPS: usize = 8;

/// The Halley step `Δu` below which the root is taken as found (the step is applied first).
const HALLEY_STEP_TOL: f64 = 1e-15;

/// `ln t` of the upper-tail quantile `P(T > t) = p`, `ν = nu`, `p ∈ (0, 1/6]` (unchecked here).
///
/// Halley's method on `h(u) = ln Q(e^u) − ln p`. With `E = −h' = t·f(t)/Q = s(1+s)/S` and
/// `h'' = −E·(1 − (ν+1)s² + E)`, the step is `Δu = (h/E)/(1 − h·h''/(2E²))`, the Newton step `h/E` when that
/// denominator is not finite.
fn log_t_quantile(p: f64, nu: u32) -> f64 {
    let nuf = f64::from(nu);
    let inv_beta = inv_beta_half(nu);
    let ln_inv_beta = inv_beta.ln();
    let ln_p = p.ln();
    let mut u = t_start(p, nuf, inv_beta).ln();
    for _ in 0..HALLEY_MAX_STEPS {
        let (ln_q, sum, s) = upper_tail(u, nuf, ln_inv_beta);
        let e = s * (1.0 + s) / sum;
        let g = ln_q - ln_p;
        let newton = g / e;
        let h2 = -e * (1.0 - (nuf + 1.0) * s * s + e);
        let halley = newton / (1.0 - g * h2 / (2.0 * e * e));
        let du = if halley.is_finite() { halley } else { newton };
        if !du.is_finite() {
            break;
        }
        u += du;
        if du.abs() <= HALLEY_STEP_TOL {
            break;
        }
    }
    u
}

/// Upper-tail Student's t quantile for the ESD domain: the `t` with `P(T > t) = p` for `nu` degrees of freedom,
/// `p ∈ (0, 1/6]` (`esd_critical` asks `p = α/(2m)` with `α < 1`, `m ≥ 3`).
///
/// Degenerate input answers rather than panicking: `p ≤ 0` (or NaN) → `+∞`; `nu = 0` or `p > 1/6` → NaN (outside the
/// domain the start and the step count were measured on; the centre of a small odd `ν` would need another form of the
/// tail). Past `f64::MAX` (α below ~1e−307 at `ν = 1`) the answer is `+∞`.
pub(crate) fn t_quantile(p: f64, nu: u32) -> f64 {
    if !(p > 0.0) {
        return f64::INFINITY;
    }
    if nu == 0 || p > 1.0 / 6.0 {
        return f64::NAN;
    }
    log_t_quantile(p, nu).exp()
}

// ── Generalized-ESD critical values ────────────────────────────────────────

/// The two-tailed Rosner critical value `λ_i` for a stack of `n` samples
/// with `i` already removed, at significance `alpha` (math reference §3.4):
/// `m = n − i`, `p = α/(2m)`, `t = t_{p, m−2}`, `s = t/√(m−2+t²)`,
/// `λ_i = (m−1)·s/√m` (the same value as `t·(m−1)/√((m−2+t²)·m)`, read from
/// `s` so that a `t` past `f64::MAX` still gives its limit `(m−1)/√m`).
///
/// Returns `+∞` when the test is not defined (`n − i < 3`, so the residual's
/// degrees of freedom would be non-positive, or an `alpha` outside `(0, 1)`)
/// — an infinite critical value means "nothing here is an outlier", which is
/// the safe answer for a rejection routine.
pub(crate) fn esd_critical(n: usize, i: usize, alpha: f64) -> f64 {
    if i + 3 > n || !(alpha > 0.0) || alpha >= 1.0 {
        return f64::INFINITY;
    }
    let m = n - i;
    let Ok(nu) = u32::try_from(m - 2) else {
        return f64::INFINITY; // no stack has 4 billion frames
    };
    let mf = m as f64;
    let t = t_quantile(alpha / (2.0 * mf), nu);
    if t.is_nan() {
        return f64::INFINITY;
    }
    let s = 1.0 / (1.0 + f64::from(nu) / (t * t)).sqrt();
    (mf - 1.0) * s / mf.sqrt()
}

/// Distinct `(n, alpha)` keys the memo holds before it is dropped wholesale.
/// A band loop asks for one frame count (plus the handful of smaller ones
/// produced by missing/range-rejected samples), so the live key set is tiny;
/// the cap only stops an adversarial caller from growing the map without
/// bound.
const ESD_MEMO_MAX_KEYS: usize = 4096;

thread_local! {
    /// `(n, alpha's bits)` → the `λ_0..λ_{k−1}` vector, grown on demand
    /// (ruling R-M4c-2). Every pixel stack of a plane shares one key, so each
    /// `λ` is computed at most once per distinct `(n, alpha)`.
    static ESD_LAMBDA_MEMO: RefCell<HashMap<(usize, u64), Vec<f64>>> =
        RefCell::new(HashMap::new());
}

/// Call `f` with the first `k` ESD critical values for a stack of `n`
/// samples at significance `alpha`, computing and memoising any not cached
/// yet.
///
/// Contract: `f` must not itself call back into this function — the
/// thread-local memo is borrowed for the duration (a re-entrant call would
/// panic on the `RefCell`). The only caller is `combine::reject_esd`, whose
/// body reads the slice and nothing else.
pub(crate) fn with_esd_lambdas<R>(
    n: usize,
    alpha: f64,
    k: usize,
    f: impl FnOnce(&[f64]) -> R,
) -> R {
    let key = (n, alpha.to_bits());
    ESD_LAMBDA_MEMO.with(|cell| {
        let mut memo = cell.borrow_mut();
        if memo.len() >= ESD_MEMO_MAX_KEYS && !memo.contains_key(&key) {
            memo.clear();
        }
        let lambdas = memo.entry(key).or_default();
        while lambdas.len() < k {
            let i = lambdas.len();
            lambdas.push(esd_critical(n, i, alpha));
        }
        f(&lambdas[..k])
    })
}

/// Test-only: empty the calling thread's memo (the cold fill the bench times).
#[cfg(test)]
pub(crate) fn clear_esd_memo() {
    ESD_LAMBDA_MEMO.with(|cell| cell.borrow_mut().clear());
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `|got − want|` in units in the last place of `want`.
    fn ulps(got: f64, want: f64) -> f64 {
        let unit = f64::from_bits(want.abs().to_bits() & 0x7ff0_0000_0000_0000) * f64::EPSILON;
        (got - want).abs() / unit
    }

    /// The reference table: `(m, alpha, lambda)` rows, mpmath at 50 digits printed to 17 (see the file's header).
    fn oracle_rows() -> Vec<(usize, f64, f64)> {
        include_str!("../../tests/fixtures/esd-lambda-oracle.tsv")
            .lines()
            .filter(|l| !l.starts_with('#') && !l.starts_with("m\t") && !l.trim().is_empty())
            .map(|l| {
                let f: Vec<&str> = l.split('\t').collect();
                (f[0].parse().unwrap(), f[1].parse().unwrap(), f[2].parse().unwrap())
            })
            .collect()
    }

    #[test]
    fn esd_lambda_matches_the_reference_table_within_4_ulp() {
        let rows = oracle_rows();
        assert_eq!(rows.len(), 616);
        let mut worst = (0.0f64, 0usize, 0.0f64);
        let mut sum = 0.0;
        for &(m, alpha, want) in &rows {
            let got = esd_critical(m, 0, alpha);
            let e = ulps(got, want);
            sum += e;
            if e > worst.0 {
                worst = (e, m, alpha);
            }
            assert!(e <= 4.0, "m {m} alpha {alpha}: {got:?} vs {want:?}, {e:.2} ulp");
        }
        eprintln!("esd lambda: worst {:.2} ulp at m {} alpha {}, mean {:.2} ulp", worst.0, worst.1, worst.2, sum / rows.len() as f64);
    }

    #[test]
    fn esd_lambda_meets_the_closed_forms_at_three_and_four_samples() {
        // m = 3 (ν = 1, Cauchy): s = cos(πα/6), λ = 2·cos(πα/6)/√3.
        // m = 4 (ν = 2): Q = (1 − s)/2, λ = 3/2 − 3α/8.
        // Both far past the old t cap at small α (t ≈ 1.9e12 at m = 3, α = 1e−12).
        const TWO_OVER_SQRT3: f64 = 1.154_700_538_379_251_5;
        for alpha in [1e-12, 1e-9, 1e-6, 0.3, 0.9] {
            let want3 = TWO_OVER_SQRT3 * (std::f64::consts::PI * alpha / 6.0).cos();
            let got3 = esd_critical(3, 0, alpha);
            assert!(ulps(got3, want3) <= 4.0, "m 3 alpha {alpha}: {got3:?} vs {want3:?}, {:.2} ulp", ulps(got3, want3));
            let want4 = 1.5 - 3.0 * alpha / 8.0;
            let got4 = esd_critical(4, 0, alpha);
            assert!(ulps(got4, want4) <= 4.0, "m 4 alpha {alpha}: {got4:?} vs {want4:?}, {:.2} ulp", ulps(got4, want4));
        }
    }

    #[test]
    fn esd_critical_matches_rosners_table_and_decreases_as_samples_leave() {
        // Rosner (1983) tabulates λ_1 = 3.13 for n = 50 at α = 0.05; the reference value is 3.1282473343309718.
        let l = esd_critical(50, 0, 0.05);
        assert!(ulps(l, 3.128_247_334_330_971_8) <= 4.0, "{l:?}");
        assert_eq!((l * 100.0).round() / 100.0, 3.13);
        // A smaller remaining set has a smaller critical value: λ_i strictly decreasing in i, to the last defined one.
        for n in [10usize, 50, 208, 2000] {
            for alpha in [0.5, 0.05, 1e-6] {
                let lambdas: Vec<f64> = (0..=n - 3).map(|i| esd_critical(n, i, alpha)).collect();
                for (i, w) in lambdas.windows(2).enumerate() {
                    assert!(w[1] < w[0], "n {n} alpha {alpha}: λ_{} = {} >= λ_{i} = {}", i + 1, w[1], w[0]);
                }
            }
        }
        // Undefined tests report +∞ (nothing is an outlier).
        assert_eq!(esd_critical(3, 1, 0.05), f64::INFINITY);
        assert_eq!(esd_critical(50, 0, 0.0), f64::INFINITY);
        assert_eq!(esd_critical(50, 0, 1.0), f64::INFINITY);
        assert_eq!(esd_critical(50, 0, f64::NAN), f64::INFINITY);
    }

    #[test]
    fn esd_critical_reaches_its_bound_for_a_vanishing_alpha() {
        // λ < (m − 1)/√m for every t, and tends to it: at m = 3 and α = 1e−300 the quantile t ≈ 1.9e300 (t² overflows),
        // at α = 5e−324 it is past f64::MAX; both still read λ from s.
        for alpha in [1e-300, 5e-324] {
            let l = esd_critical(3, 0, alpha);
            assert!(l.is_finite() && l <= 2.0 / 3f64.sqrt() + 1e-15, "{l:?}");
            assert!(ulps(l, 1.154_700_538_379_251_5) <= 1.0, "{l:?}");
        }
        let l4 = esd_critical(4, 0, 1e-300);
        assert!(ulps(l4, 1.5) <= 1.0, "{l4:?}");
    }

    #[test]
    fn t_quantile_meets_the_closed_forms_and_published_values() {
        // ν = 1: t = cot(πp). ν = 2: s = 1 − 2p, t = √2·s/√(1 − s²) = (1 − 2p)/√(2p(1 − p)).
        for p in [1e-12, 1e-6, 1e-3, 0.01, 0.1, 1.0 / 6.0] {
            let want1 = 1.0 / (std::f64::consts::PI * p).tan();
            let got1 = t_quantile(p, 1);
            assert!(((got1 - want1) / want1).abs() < 1e-14, "nu 1 p {p}: {got1:?} vs {want1:?}");
            let want2 = (1.0 - 2.0 * p) / (2.0 * p * (1.0 - p)).sqrt();
            let got2 = t_quantile(p, 2);
            assert!(((got2 - want2) / want2).abs() < 1e-14, "nu 2 p {p}: {got2:?} vs {want2:?}");
        }
        // Printed t tables (two-sided 5 % at ν = 10, 1 % at ν = 30) and the normal limit.
        assert!((t_quantile(0.025, 10) - 2.228_138_852).abs() < 1e-9, "{}", t_quantile(0.025, 10));
        assert!((t_quantile(0.005, 30) - 2.749_995_65).abs() < 1e-7, "{}", t_quantile(0.005, 30));
        assert!((t_quantile(0.025, 1_000_000) - 1.959_966).abs() < 1e-6, "{}", t_quantile(0.025, 1_000_000));
        // Degenerate input answers at the limits.
        assert_eq!(t_quantile(0.0, 10), f64::INFINITY);
        assert_eq!(t_quantile(f64::NAN, 10), f64::INFINITY);
        assert!(t_quantile(0.2, 10).is_nan());
        assert!(t_quantile(0.025, 0).is_nan());
        // Monotone in p and in ν.
        assert!(t_quantile(0.01, 10) > t_quantile(0.05, 10));
        assert!(t_quantile(0.025, 5) > t_quantile(0.025, 50));
    }

    #[test]
    fn the_stirling_ratio_continues_the_exact_recurrence() {
        // Above ν = 64 the normaliser is a Stirling difference; the recurrence carried on past 64 must agree with it
        // to rounding (the recurrence gathers one rounding per step, so the bound grows with ν).
        let mut exact = vec![0.0f64; 401];
        exact[1] = std::f64::consts::FRAC_1_PI;
        exact[2] = 0.5;
        for nu in 3..=400usize {
            let e = (nu - 2) as f64;
            exact[nu] = exact[nu - 2] * ((e + 1.0) / e);
        }
        for nu in 1..=400u32 {
            let want = exact[nu as usize];
            let rel = ((inv_beta_half(nu) - want) / want).abs();
            assert!(rel < 1e-14, "nu {nu}: {} vs {want} ({rel:e})", inv_beta_half(nu));
        }
    }

    #[test]
    fn esd_lambda_memo_returns_the_same_values_as_direct_computation() {
        let direct: Vec<f64> = (0..6).map(|i| esd_critical(20, i, 0.05)).collect();
        let memoed = with_esd_lambdas(20, 0.05, 6, |l| l.to_vec());
        assert_eq!(memoed, direct);
        // A second, longer request extends the same cached vector.
        let longer = with_esd_lambdas(20, 0.05, 9, |l| l.to_vec());
        assert_eq!(&longer[..6], &direct[..]);
        assert_eq!(longer.len(), 9);
        // A different alpha is a different key.
        let other = with_esd_lambdas(20, 0.01, 6, |l| l.to_vec());
        assert!(other[0] > direct[0], "{:?} vs {:?}", other[0], direct[0]);
        // Keyed on alpha's bits: two alphas that used to share a key (both round to 1 at 1e−6 resolution) do not.
        let a = with_esd_lambdas(20, 1e-6, 1, |l| l[0]);
        let b = with_esd_lambdas(20, 1.4e-6, 1, |l| l[0]);
        assert_eq!(a, esd_critical(20, 0, 1e-6));
        assert_eq!(b, esd_critical(20, 0, 1.4e-6));
        assert!(a > b, "{a} vs {b}");
    }

    #[test]
    fn erfc_reference_values() {
        assert!((erfc(0.0) - 1.0).abs() < 2e-7);
        assert!((erfc(1.0) - 0.157_299_207).abs() < 2e-7);
        assert!((erfc(3.0) - 2.209_049_7e-5).abs() < 3e-7);
        assert!((erfc(-1.0) - (2.0 - erfc(1.0))).abs() < 1e-12);
    }

    #[test]
    fn erfinv_inverts_erf() {
        assert_eq!(erfinv(0.0), 0.0);
        assert!((erfinv(0.5) - 0.476_936_276).abs() < 1e-5);
        for &x in &[-0.9, -0.5, 0.1, 0.3, 0.683, 0.9] {
            let y = erfinv(x);
            assert!(((1.0 - erfc(y)) - x).abs() < 1e-5, "x = {x}");
        }
    }

    /// Timing of the cold fill of the λ vector, `k = ⌊0.3·n⌋` and α = 0.05 (the 0.2 routine it replaced is gone; its
    /// numbers are in the CHANGELOG). Run with `cargo test --release --lib bench_esd_cold_fill -- --ignored --nocapture`.
    #[test]
    #[ignore = "timing; run with --release --ignored"]
    fn bench_esd_cold_fill() {
        eprintln!("| n | k | seconds per fill |");
        for n in [20usize, 208, 2000, 20000] {
            let k = n * 3 / 10;
            let fill = || {
                clear_esd_memo();
                std::hint::black_box(with_esd_lambdas(n, 0.05, k, |l| l[k - 1]));
            };
            let t = std::time::Instant::now();
            fill();
            let reps = ((0.1 / t.elapsed().as_secs_f64().max(1e-9)) as usize).clamp(1, 100_000);
            let best = (0..5)
                .map(|_| {
                    let t = std::time::Instant::now();
                    for _ in 0..reps {
                        fill();
                    }
                    t.elapsed().as_secs_f64() / reps as f64
                })
                .fold(f64::INFINITY, f64::min);
            eprintln!("| {n} | {k} | {best:.3e} |");
        }
    }
}
