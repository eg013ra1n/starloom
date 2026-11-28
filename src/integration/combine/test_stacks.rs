//! Test-only: the random generator and the stack shapes the line's tests and its bench share.

/// SplitMix64 + Box–Muller (no `rand` dependency).
pub(super) struct Rng(pub u64);

impl Rng {
    pub(super) fn next_f64(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }

    pub(super) fn gauss(&mut self) -> f64 {
        let u1 = self.next_f64().max(1e-12);
        let u2 = self.next_f64();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }
}

/// How many shapes [`pathological_stack`] makes.
pub(super) const PATHOLOGICAL_SHAPES: u64 = 3;

/// The names of the shapes, for a bench's rows.
pub(super) const PATHOLOGICAL_NAMES: [&str; 3] = ["saturated core, one unsaturated", "80 % exact zeros", "x16-quantized, modal >= 0.8"];

/// Stacks whose slopes from a pivot crowd on one value (many equal to the median exactly), rounded through f32 and
/// sorted ascending: 0 a saturated core (every frame at 65535 but one lower), 1 about 80 % exact zeros over a positive
/// tail, 2 values quantized to multiples of 16 with a modal value holding at least 80 % of the frames.
pub(super) fn pathological_stack(rng: &mut Rng, k: usize, shape: u64) -> Vec<f64> {
    let modal = 0.8 + 0.15 * rng.next_f64();
    let lone = (k as f64 * rng.next_f64()) as usize % k;
    let mut v: Vec<f64> = (0..k)
        .map(|i| {
            let x = match shape {
                0 if i == lone => 20_000.0 + 40_000.0 * rng.next_f64(),
                0 => 65_535.0,
                1 if rng.next_f64() < modal => 0.0,
                1 => 1.0 + 3000.0 * rng.next_f64(),
                _ if rng.next_f64() < modal => 1600.0,
                _ => 1600.0 + 16.0 * (6.0 * rng.gauss()).round(),
            };
            f64::from(x as f32)
        })
        .collect();
    v.sort_by(f64::total_cmp);
    v
}
