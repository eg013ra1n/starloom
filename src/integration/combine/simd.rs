//! The vector selection of [`super::median_unsorted`] (fast-measurement S1): a branch-free three-way partition
//! ([`select_order_stats`]) whose results are bit-identical to the scalar sort, which stays as the oracle and the
//! fallback ([`Kernel::Scalar`]).
//!
//! - **Comparisons and integer counts** are the ordered IEEE comparisons (false on NaN).
//! - **The selection** runs on a NaN-free set. Every floating-point reduction keeps its scalar order; the only one
//!   left is the even-`m` lower median's max, which is exact.
//!
//! Why the selection returns the full selection's bits. On NaN-free input
//! the scalar comparator is a total preorder whose only non-trivial
//! equivalence is `−0.0 == +0.0`, so the `k`-th order statistic is one value,
//! and a nonzero value has one bit pattern (`±inf` included): ANY correct
//! selection returns it. A zero order statistic is the exception — which zero
//! a selection lands on depends on the algorithm — so the caller hands every
//! zero result back to the scalar sort.
//!
//! The kernel is resolved once per process ([`active`]): NEON on aarch64
//! (baseline), AVX2 on x86_64 (runtime-detected), else scalar; the environment
//! variable [`FORCE_SCALAR_ENV`] forces the scalar path (proofs, timing).

use std::sync::atomic::{AtomicU8, Ordering};

/// Setting this environment variable (to anything but `0` or empty) forces
/// [`Kernel::Scalar`] for the process — the before arm of a timing or an
/// identity proof on one binary.
pub(crate) const FORCE_SCALAR_ENV: &str = "STARLOOM_SCALAR_SELECTION";

/// Proof that this CPU runs the vector kernels: constructed only by
/// [`VectorToken::detect`], so a [`Kernel::Vector`] can never reach an
/// AVX2 instruction on a CPU without AVX2.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct VectorToken(());

impl VectorToken {
    pub(crate) fn detect() -> Option<Self> {
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        {
            Some(VectorToken(()))
        }
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx2") {
                Some(VectorToken(()))
            } else {
                None
            }
        }
        #[cfg(not(any(
            all(target_arch = "aarch64", target_feature = "neon"),
            target_arch = "x86_64"
        )))]
        {
            None
        }
    }
}

/// Which selection code [`super::median_unsorted`] runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Kernel {
    /// The scalar code: the oracle and the fallback.
    Scalar,
    /// The branch-free selection, on a CPU with NEON (aarch64) or AVX2 (x86_64).
    Vector(VectorToken),
}

impl Kernel {
    fn name(self) -> &'static str {
        match self {
            Kernel::Scalar => "scalar",
            Kernel::Vector(_) if cfg!(target_arch = "x86_64") => "avx2",
            Kernel::Vector(_) => "neon",
        }
    }

    /// Every kernel this CPU can run, scalar first (the tests run each).
    #[cfg(test)]
    pub(crate) fn available() -> Vec<Kernel> {
        let mut v = vec![Kernel::Scalar];
        v.extend(VectorToken::detect().map(Kernel::Vector));
        v
    }
}

/// 0 = unresolved, 1 = scalar, 2 = vector.
static RESOLVED: AtomicU8 = AtomicU8::new(0);

#[cfg(test)]
thread_local! {
    static FORCED: std::cell::Cell<Option<Kernel>> = const { std::cell::Cell::new(None) };
}

/// Test-only: run the calling thread's selections on `kernel`
/// (`None` = the resolved one).
#[cfg(test)]
pub(crate) fn force(kernel: Option<Kernel>) {
    FORCED.with(|c| c.set(kernel));
}

/// The process's kernel (one relaxed load after the first call).
#[inline]
pub(crate) fn active() -> Kernel {
    #[cfg(test)]
    if let Some(k) = FORCED.with(std::cell::Cell::get) {
        return k;
    }
    match RESOLVED.load(Ordering::Relaxed) {
        1 => Kernel::Scalar,
        // `resolve` stored 2 only after `detect()` returned a token on this
        // process's CPU, so the proof is still valid; no re-detection.
        2 => Kernel::Vector(VectorToken(())),
        _ => resolve(),
    }
}

#[cold]
fn resolve() -> Kernel {
    let forced = std::env::var_os(FORCE_SCALAR_ENV).is_some_and(|v| !v.is_empty() && v != "0");
    let kernel = match (forced, VectorToken::detect()) {
        (false, Some(t)) => Kernel::Vector(t),
        _ => Kernel::Scalar,
    };
    let code = if kernel == Kernel::Scalar { 1 } else { 2 };
    if RESOLVED.swap(code, Ordering::Relaxed) != code {
        tracing::info!(
            kind = kernel.name(),
            forced,
            "integration selection kernel resolved"
        );
    }
    kernel
}

// ── Selection ───────────────────────────────────────────────────────────────

/// [`select_order_stats`]' ping-pong buffers (grown, never shrunk).
#[derive(Default)]
pub(crate) struct SelectScratch {
    a: Vec<f64>,
    b: Vec<f64>,
}

/// Three-way partition of `src` around `p` into `dst` (same length): the
/// elements `< p` at the front in source order, the elements `> p` at the
/// back in reverse source order; the elements equal to `p` are counted by
/// the caller (`len − less − greater`), not stored. Branch-free compressed
/// stores: every element is written at both open ends and each end advances
/// by its comparison bit. Returns `(less, greater)`.
#[inline(always)]
fn partition3(src: &[f64], p: f64, dst: &mut [f64]) -> (usize, usize) {
    let len = src.len();
    assert_eq!(dst.len(), len);
    if len == 0 {
        return (0, 0);
    }
    let top = len - 1;
    let d = dst.as_mut_ptr();
    let (mut nl, mut ng) = (0usize, 0usize);
    for &x in src {
        // SAFETY: before element `j` is stored, `nl + ng <= j <= top`, so
        // `nl <= top` and `top − ng >= 0`: both stores are inside `dst`, and
        // neither overwrites a kept element (each lands on its end's next
        // free slot; the two coincide only on the last element, which both
        // then hold).
        unsafe {
            *d.add(nl) = x;
            *d.add(top - ng) = x;
        }
        nl += (x < p) as usize;
        ng += (x > p) as usize;
    }
    (nl, ng)
}

/// A pivot drawn from `v`'s own elements (so it lands in the equal class and
/// every round shrinks the set): the median of the first, middle and last.
/// (Measured: picking the min / median / max of the three by the target
/// rank instead costs 1.03–1.10× per call of the line fit this selection first served.)
#[inline(always)]
fn pivot(v: &[f64]) -> f64 {
    let n = v.len();
    if n < 3 {
        return v[0];
    }
    let (a, b, c) = (v[0], v[n / 2], v[n - 1]);
    let (lo, hi) = if a < b { (a, b) } else { (b, a) };
    if c < lo {
        lo
    } else if c > hi {
        hi
    } else {
        c
    }
}

/// The `k`-th order statistic (0-based, ascending) of a NaN-free `src` and,
/// when `need_lower`, the `(k − 1)`-th — `(lower, kth)`, `lower == kth` when
/// not asked for. `src` is not modified. Quickselect on [`partition3`]:
/// elements equal to the pivot leave the set at once, so ties cost nothing.
/// A returned zero may carry either sign (module doc): the caller treats a
/// zero as "not decided here".
///
/// The `(k − 1)`-th: in the round that finds the `k`-th inside the pivot's
/// equal class, it is the pivot again when the class holds rank `k − 1` too,
/// else the max of that round's less part, else (empty less part) the max of
/// everything already discarded below — the last pivot the search moved
/// right of, which is that discarded set's max.
///
/// Worst case: a median-of-3 quickselect is O(n²) on adversarial order, so
/// the rounds are capped at `2·⌈log₂ n⌉ + 8` and the call returns `None` —
/// the caller then runs the scalar selection, which yields the same order
/// statistic (one bit pattern per nonzero value on NaN-free input).
pub(crate) fn select_order_stats(
    src: &[f64],
    k: usize,
    need_lower: bool,
    s: &mut SelectScratch,
) -> Option<(f64, f64)> {
    let rounds = 2 * (usize::BITS - src.len().leading_zeros()) as usize + 8;
    select_order_stats_capped(src, k, need_lower, s, rounds)
}

/// [`select_order_stats`] with an explicit round cap (`None` past it).
pub(crate) fn select_order_stats_capped(
    src: &[f64],
    k: usize,
    need_lower: bool,
    s: &mut SelectScratch,
    max_rounds: usize,
) -> Option<(f64, f64)> {
    #[derive(Clone, Copy)]
    enum Loc {
        Src,
        A,
        B,
    }
    let n = src.len();
    assert!(
        k < n && (!need_lower || k >= 1),
        "select_order_stats: rank {k} of {n}"
    );
    if s.a.len() < n {
        s.a.resize(n, 0.0);
    }
    if s.b.len() < n {
        s.b.resize(n, 0.0);
    }
    let (mut loc, mut start, mut len, mut k) = (Loc::Src, 0usize, n, k);
    let mut left_max = f64::NEG_INFINITY;
    let mut rounds = 0usize;
    loop {
        if rounds >= max_rounds {
            return None;
        }
        rounds += 1;
        let (from, to, next): (&[f64], &mut [f64], Loc) = match loc {
            Loc::Src => (&src[start..start + len], &mut s.a[..len], Loc::A),
            Loc::A => (&s.a[start..start + len], &mut s.b[..len], Loc::B),
            Loc::B => (&s.b[start..start + len], &mut s.a[..len], Loc::A),
        };
        let p = pivot(from);
        let (nl, ng) = partition3(from, p, to);
        let ne = len - nl - ng;
        if k < nl {
            (loc, start, len) = (next, 0, nl);
        } else if k < nl + ne {
            let lower = if !need_lower || k > nl {
                p
            } else if nl > 0 {
                to[..nl].iter().copied().fold(f64::NEG_INFINITY, f64::max)
            } else {
                left_max
            };
            return Some((lower, p));
        } else {
            left_max = p;
            k -= nl + ne;
            (loc, start, len) = (next, len - ng, ng);
        }
    }
}
