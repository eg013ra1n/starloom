# The ESD critical values and the least-absolute-deviation line (0.3.0)

starloom 0.3.0 rewrote two rejection kernels: the critical values of the generalized ESD rejection, and the
least-absolute-deviation (LAD) line that the linear-fit clip measures its residuals from. This note gives the methods,
what was measured against the 0.2 routines, and the literature searched before calling a formula our own. The proofs
and every detail of the code are in the module docs of `src/integration/student_t.rs` and
`src/integration/combine/lad.rs`. The papers are listed at the end and in the README's References.

## Why

Before the first crates.io release, a check found that three 0.2 routines followed the code listings of *Numerical
Recipes*:
- `gammln`, the Lanczos ln Γ;
- `betacf`, the continued fraction of the incomplete beta function, which the t quantile was read from;
- `medfit` and `rofunc`, the LAD line.

No code is taken from another program or from a book's code listing (see the README, "Where the methods come
from"). So all three were rewritten from the primary sources. The bar was that each result had to come out better than
before: more exact, and no slower.

## The ESD critical values

Rosner's (1983) critical value at step i, for m samples, is read from a Student's t quantile at
`p = α/(2(m − i + 1))`. On the ESD domain that is always the upper tail, `p ≤ 1/6`.

**The identity.** Write `θ = arctan(t/√ν)`, `s = sin θ = t/√(ν + t²)` and `c = cos θ`. Then
`λ = t(m−1)/√((ν+t²)m) = (m−1)·s/√m`. λ needs only `s`, and `(m−1)/√m` bounds it for every t, so no cap on t is needed.
The 0.2 routine capped t at 10³, and that cap was its largest error.

**The tail, free of cancellation.** In the angle form (Abramowitz & Stegun 26.7.1, `u = sin`),
`Q(t) = P(T > t) = (1/B(½, ν/2))·∫_s^1 (1−u²)^{ν/2−1} du`. The steps:
1. Write `(1−u²)^a = (1−u)^a (1+u)^a`, with `a = ν/2 − 1`.
2. Expand `(1+u)^a` binomially about `u = s`.
3. Integrate term by term, using `∫_s^1 (1−u)^a (u−s)^i du = (1−s)^{a+i+1} B(a+1, i+1)`.

The result is:

```text
Q = c^ν / ((1+s)·B(½, ν/2)) · S,   S = Σ_{i≥0} g_i w^i,   w = (1−s)/(1+s) = c²/(1+s)²,
g_0 = 2/ν,   g_{i+1} = g_i·(ν−2−2i)/(ν+2+2i)          [S = (2/ν)·₂F₁(1−ν/2, 1; ν/2+1; −w)]
```

- **Even ν.** The sum is finite (`g` reaches 0 at `i = ν/2`) and every term is positive. It is the classical finite
  sum of A&S 26.7.4, in a form with no cancellation.
- **Odd ν.** The terms are positive up to `i ≤ (ν−2)/2`, then the tail alternates. Every term ratio is below `w` in
  magnitude, and on the ESD domain `w ≤ 0.08` at ν = 1 and `w ≤ 0.19` at ν = 3.
- **Nothing cancels in either tail.** `c^ν` is computed as `exp(−(ν/2)·ln1p(t²/ν))`, and `w` as `x/(1+s)²` with
  `x = ν/(ν+t²)`.
- **Checks.** ν = 2 gives `Q = ½(1−s)`. ν = 1 gives `Q → arctan(1/t)/π`. For three and four frames the closed forms
  are `λ(3, α) = 2cos(πα/6)/√3` and `λ(4, α) = 3/2 − 3α/8`.

**The normaliser.** `1/B(½, ν/2) = Γ((ν+1)/2)/(√π Γ(ν/2))` is a ratio of gamma functions half an integer apart, so no
ln Γ is needed:
- **ν ≤ 64:** the exact recurrence `r_{ν+2} = r_ν·(ν+1)/ν`, starting from `r_1 = 1/π` and `r_2 = 1/2`.
- **ν > 64:** the difference of two Stirling series of ln Γ(z + h), at h = ½ and h = 0 (DLMF §5.11), with
  `z = ν/2`:

  ```text
  √(z/π)·exp(−1/(8z) + 1/(192z³) − 1/(640z⁵) + 17/(14336z⁷) − 31/(18432z⁹))
  ```

  Its truncation error is below 2·10⁻¹⁹.

**The root.** `ln Q(e^u) = ln p` is solved by Halley's method in `u = ln t`, where both derivatives are closed forms
of `s` and `S`. The start is the smaller of two estimates:
- the root of the series' leading term;
- two Cornish–Fisher terms (A&S 26.7.5) around the normal deviate of A&S 26.2.23.

It takes about 3 steps (at most 5 on 1 500 random (m, α) pairs).

**Measured.** The reference values are 616 (m, α) points: m = 3 to 50, then 40 sizes up to 20 000 frames; α from 0.5
to 10⁻⁶. They were computed with mpmath at 50 digits, checked by a second root of the complementary form and by the
closed forms. They are kept in `tests/fixtures/esd-lambda-oracle.tsv`, and the tests hold every λ within 4 ulp of
them. The 0.2 routine was measured through a line-for-line port of it.

| | 0.2 (bisection on the continued fraction, t ≤ 10³) | 0.3.0 |
| ---- | ---- | ---- |
| error, typical | median 833 ulp, p99 4 954 ulp; 97.6 % of the points above 4 ulp | mean 0.72 ulp |
| error, worst | 7.5·10⁻⁷ relative at 3 and 4 frames with α = 10⁻⁶ (the cap); 9.5·10⁻¹³ where the cap did not bind | 3.0 ulp |
| work per λ | about 48 bisections, each a continued fraction (176–483 iterations per λ) and 3 ln Γ | about 3 Halley steps, 16–711 series terms per λ |
| filling the λ table for one frame count | 1 | 0.045 / 0.047 / 0.071 / 0.228 of the old time at 20 / 208 / 2 000 / 20 000 frames |

## The least-absolute-deviation line

The linear-fit clip fits `y = a + b·i` to the sorted stack by least absolute deviations. `F(a, b) = Σ|y_i − a − b·i|`
is convex and piecewise linear, so a minimum is reached on a line through two data points. The 0.2 routine bracketed
the slope and bisected a sign function, so it stopped near the minimum rather than on it.

**The method** is the exact descent of the LAD literature: Karst's (1958) pencil step and Wesolowsky's (1981) descent
between pencils, both surveyed by Bloomfield & Steiger (1983).
1. **Start.** From a pivot point, take the slope from a warm start, or the least-squares slope, or 0.
2. **Pencil.** The best line through the pivot is a weighted median of the slopes from it.
3. **Test.** An exact first-order test, in integers, decides whether that line is optimal. If it is not, the test
   names the next pivot, whose pencil holds a strictly lower line, and the search returns to step 2.

`F` falls strictly at every step over a finite set of vertices, so the walk ends. The module doc gives the test's
proof, the canonical point and the floating-point argument.

**Two details are ours:**
- **The test at a degenerate vertex,** one with more than two points on the line. It checks the derivative along every
  rotation about a point on the line (ψ⁺ and ψ⁻ in the module doc), with integer sums only.
- **The canonical point.** When the minimum is not unique (a few percent of real stacks, more with ties), the line
  returned is the midpoint of the optimal slopes, then the midpoint of the optimal intercepts. The answer then depends
  on the data alone, never on where the search started.

**Rounding.** Every sign decision compares two slopes from the same pivot, and correctly rounded division keeps their
order, so rounding can merge two slopes into a false tie but never swap them. For integer data with `range·k² < 2^52`
(every 16-bit stack up to 20 000 frames) every comparison is exact, and so is the optimum. Only `+ − × ÷` and
comparisons run, so the result is the same bits on every platform.

**Measured.** The exact minimum came from a brute force over every line through two points, in exact rationals. It
was measured on 2 360 seeded stacks of 2 to 60 frames, in five shapes:
- normal with 0–20 % outliers;
- uniform;
- 16-bit integers with ties;
- values in {0, 1, 2};
- a noisy ramp.

The test suite keeps 1 560 of them, and some crowded ones.

| | 0.2 | 0.3.0 |
| ---- | ---- | ---- |
| stacks above the exact minimum | 93.4 % from a cold start, 93.1 % warm | none (worst excess 9.8·10⁻¹⁵, the rounding of `F`) |
| worst relative excess | 3.6·10⁻⁴ cold, 4.9·10⁻⁴ warm | — |
| a minimum that is not unique | a point of the set that depends on the start | the canonical point: the same bits from a cold, a warm and a badly seeded start |

Speed, as the new routine's time over the old one's (release build, Apple M4 Max):

| | ratio |
| ---- | ---- |
| one line, cold start, k = 20 / 60 / 208 / 1 000 | 0.55 / 0.65 / 0.69 / 0.66 |
| one line, warm start | 0.39 / 0.45 / 0.61 / 0.79 |
| the whole linear-fit rejection of a pixel stack | 0.46 / 0.55 / 0.59 / 0.63 |
| crowded stacks (a saturated core, 80 % exact zeros, values quantized by 16), k = 30–200 | 0.06–0.32, except one cell at 1.04 |

The one cell above 1 is a warm start on a saturated core at k = 30. There the old routine stopped after one evaluation,
and the new one costs 2.7 ns more per call. That was accepted for exactness.

## On a real group

The rewrite moves output bits, so it was judged as every numeric change is: on a whole group, at master level. The
group was 92 mono lights, calibrated, measured and registered once, then stacked by the 0.2 and the 0.3.0 kernels.
The default rejection at 92 frames was the linear-fit clip (5.0 / 3.5) in 0.3.0; after it, `auto` takes ESD from 20 frames.

| | linear-fit clip | ESD (0.3 / 0.05 / 1.5) |
| ---- | ---- | ---- |
| master noise, after / before | 1.00004 | 1.00001 |
| rejected pixels, before → after | 1.795 % → 1.795 % | 0.156 % → 0.156 % |
| pixels moved by the rejection alone (local normalization off) | 5 468 (0.021 %) | none |
| wall time of the stack | 61.5 s → 52.4 s | 41.4 s → 41.6 s |

With local normalization on, most master pixels move by about 10⁻⁴ of the noise. The cause is the normalization
reference, which is itself combined by the linear-fit clip, so `LN_MODEL_VERSION` rose to 5.

## What is new and what is not

- **The t quantile.** Halley's method in log–log coordinates is standard numerics. The tail series
  `S = (2/ν)·₂F₁(1−ν/2, 1; ν/2+1; −w)` with `w = (1−s)/(1+s)` was derived for this crate: finite and positive for even
  ν, free of cancellation in both tails. We did not find it in these sources:
  - A&S 26.7 (the closed forms and the Cornish–Fisher expansion);
  - Hill's 1970 algorithms 395 and 396;
  - Gil, Segura & Temme (2021), who give ₂F₁ forms in −t²/ν and −ν/t² and a uniform expansion in erfc, but not this
    one;
  - web searches.

  The search was not exhaustive, so this is not a claim that the series is new.
- **The LAD line.** The method is standard (Karst 1958; Wesolowsky 1981; Bloomfield & Steiger 1983). Ours are the
  details: the integer test at a degenerate vertex, the sign classification by slope comparison, and the canonical
  point. Exact LAD lines in linear time (Imai, Kato & Yamamoto 1989) and near-linear time (Volz, Storath & Weinmann 2025)
  exist. They are not needed at stack sizes. No method that uses a sorted y over equally spaced x was found, and none was derived.

## References

- Abramowitz, M., Stegun, I. A. (eds.) (1964). Handbook of Mathematical Functions with Formulas, Graphs, and
  Mathematical Tables. National Bureau of Standards, Applied Mathematics Series 55. §26.2.23, §26.7.1, §26.7.3–26.7.5.
- NIST Digital Library of Mathematical Functions, §5.11, Asymptotic Expansions. [dlmf.nist.gov/5.11](https://dlmf.nist.gov/5.11)
- Rosner, B. (1983). Percentage Points for a Generalized ESD Many-Outlier Procedure. Technometrics 25, 165–172.
  [doi:10.1080/00401706.1983.10487848](https://doi.org/10.1080/00401706.1983.10487848)
- Hill, G. W. (1970). Algorithm 395: Student's t-distribution; Algorithm 396: Student's t-quantiles. Communications of
  the ACM 13, 617–620. [doi:10.1145/355598.355599](https://doi.org/10.1145/355598.355599),
  [doi:10.1145/355598.355600](https://doi.org/10.1145/355598.355600) (searched, not used)
- Gil, A., Segura, J., Temme, N. M. (2021). A new asymptotic representation and inversion method for the Student's t
  distribution. Integral Transforms and Special Functions 33, 597–608.
  [doi:10.1080/10652469.2021.2007906](https://doi.org/10.1080/10652469.2021.2007906)
- Karst, O. J. (1958). Linear Curve Fitting Using Least Deviations. Journal of the American Statistical Association
  53, 118–132. [doi:10.1080/01621459.1958.10501430](https://doi.org/10.1080/01621459.1958.10501430)
- Wesolowsky, G. O. (1981). A new descent algorithm for the least absolute value regression problem. Communications in
  Statistics – Simulation and Computation 10, 479–491.
  [doi:10.1080/03610918108812224](https://doi.org/10.1080/03610918108812224)
- Bloomfield, P., Steiger, W. L. (1983). Algorithms for LAD. In: Least Absolute Deviations: Theory, Applications, and
  Algorithms. Birkhäuser. [doi:10.1007/978-1-4684-8574-5_7](https://doi.org/10.1007/978-1-4684-8574-5_7)
- Imai, H., Kato, K., Yamamoto, P. (1989). A linear-time algorithm for linear L1 approximation of points. Algorithmica
  4, 77–96. [doi:10.1007/BF01553880](https://doi.org/10.1007/BF01553880)
- Volz, M., Storath, M., Weinmann, A. (2025). Fast and exact least absolute deviations line fitting via piecewise affine
  lower-bounding. [arXiv:2512.20682](https://arxiv.org/abs/2512.20682)
