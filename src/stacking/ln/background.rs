//! The LN background model at the scale: the large-scale surface of ONE plane, the difference `reference − A · frame`
//! over the pixels both have ([`super::normalize_frame`] makes it). The surface is the grid's `B`.
//!
//! The difference is modelled and not each side by itself, because a side's own background is its sky plus the light of
//! the stars nobody cut out of it: on the deep reference faint stars are seen and cut, on one frame they drown in the
//! noise and lift the level, and `B` took their light away (Athenaeum issue #146). In the difference a star stands on
//! both sides, so its light is gone before anything is cut, seen or not; what a star leaves there (another seeing, a
//! clipped core) the tile's own clip takes.
//!
//! 32-px tiles give robust samples (clip, median); a tensor cubic B-spline with knot spacing = the LN scale is fitted to
//! them with two rejection rounds and a sample-count floor per knot cell, and evaluated on the `scale/8` node mesh
//! [`super::grid::LnGrid`] uses — node `(i, j)` at pixel `(i·stride, j·stride)`, the trailing node clamped into the
//! plane. There is no cell validity gate and no neighbour fill: a tile with too few present pixels is simply not a
//! sample, and the surface goes on over it with its own slope.
//!
//! **The penalty costs a plane nothing.** The coefficients are held by their second differences (Eilers & Marx 1996; the
//! discrete bending energy of a thin plate, Duchon 1977). Until `LN_MODEL_VERSION` 11 they were held by their first
//! differences, which asks for a level surface: past the last tile centres it bent a slope flat (12.7 ADU in the corner
//! of a 300 ADU gradient), and the rejection then judged the sound corner tiles by that surface and threw half of them
//! out (20 ADU).
//!
//! Pixels above [`HIGH_CLIP`] are no sample: near saturation for a 16-bit camera, in the pipeline's normalized units
//! (float32 in [0, 1], ADU / 65535). There is no low threshold: a dark sky stands around 0, and a tile cut there reads
//! it high; dead pixels are left to the tile's own sigma clip.
//!
//! # Tried and not used
//!
//! **Reading the plane 4×4-BINNED was tried and measured out.** `clip_and_bin` fused
//! `clean_plane`'s two passes into a `LN_BIN = 4` reduction (clip-then-bin: the hot-pixel rescue and the `[low_clip,
//! high_clip]` clip of that time applied per SOURCE pixel, then the survivors of each 4×4 block averaged) and had the cell loop gather bins instead of pixels. It is genuinely much faster — `background_ms` 83 →
//! 15 on a 4-wide pool, 73 → 10 on a 10-wide one, per mono frame — and it cost ≈ 104 MB of transient allocation per
//! channel less. It was reverted anyway:
//!
//! On the FULL 197-frame set the `B` grid it produces moves by **2.4e-3 of sky at the MEDIAN node** (mono; OSC
//! green/blue 1.2–1.6e-3), p99 1.4e-2, with single nodes reaching 4× sky through the hard validity gate and
//! `ln_cells_rejected` up by a median of 1 (max 10) per frame. That carries into the masters: mono master MAD **+1.88
//! %** and OSC blue FWHM **+2.67 %**, against the tier's own 1 % bars, with medians drifting to ±0.07 %. A
//! three-frame probe had reported a median node move of 9e-4 — it **understated the full-group move by ≈ 2.5×**.
//!
//! The cause is not the validity gate and cannot be fixed by softening it: the difference between a mean of 16 binned
//! pixels and the per-pixel median of a 128-px cell lives in the MEDIAN of the distribution on a crowded sky (binning
//! smears star flux *below* the per-cell rejection bound instead of letting the clip remove it), not only in the
//! tail. The whole item was worth ≈ 0.4 min of a 14-minute run (measured in perf tier C).

use std::sync::Arc;

use rayon::prelude::*;
use tracing::warn;

use super::grid::LnGrid;
use crate::integration::stats::{median_in_place, MAD_TO_SIGMA};

/// Iterative per-cell median±sigma clipping stops after this many rounds
/// even if the kept set has not yet stabilized.
const MAX_SIGMA_CLIP_ROUNDS: usize = 5;

/// Pixels above this fraction of full scale (1.0 normalized) are near saturation and enter no tile.
pub const HIGH_CLIP: f32 = 0.85;
/// Tile edge in pixels (L-2): non-overlapping, anchored at (0, 0).
pub const TILE_PX: usize = 32;
/// A tile is a sample when at least this many of its pixels are present
/// (a quarter of a full tile).
pub const MIN_TILE_PRESENT: usize = 256;
/// In-tile clip, in MAD-sigma of the tile (L-1).
pub const TILE_CLIP_SIGMA: f32 = 3.0;
/// Sample rejection against the fitted surface, in MAD-sigma of the
/// residuals (L-1).
pub const SAMPLE_CLIP_SIGMA: f64 = 3.0;
/// Rejection rounds; the fit after the last round is final (step 5).
pub const SAMPLE_REJECTION_ROUNDS: usize = 2;
/// A knot cell (scale × scale) is supported at this many accepted samples
/// (L-4). A plane is refused only when no cell is supported.
pub const MIN_SAMPLES_PER_KNOT_CELL: usize = 8;
/// λ = this × the median non-zero diagonal of BᵀB. It is there for the coefficients the data reach only through a
/// B-spline tail: at 1e-4 they carried the tiles' noise into gaps many times over (P-20). At 1e-2 the noise of the
/// surface where there are tiles is what it was with the first differences (0.19 of one tile's, whole plane seen).
/// What it follows is a little less: a wave 3 knots long by 0.91 to 0.93 of its height, with the first differences by
/// 0.97; from 4 knots on the two agree within 1 %.
pub const BENDING_PENALTY_REL: f64 = 1e-2;
const MAD_TO_SIGMA_F64: f64 = 1.4826;

/// One tile's statistic. `value`/`sigma` are NaN when the tile is not a sample.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TileStat {
    /// Tile left edge, in pixels (inclusive).
    pub x0: u32,
    /// Tile top edge, in pixels (inclusive).
    pub y0: u32,
    /// Tile right edge, in pixels (exclusive).
    pub x1: u32,
    /// Tile bottom edge, in pixels (exclusive).
    pub y1: u32,
    /// How many of the tile's pixels are present (finite data).
    pub present: u32,
    /// The tile's background level: the median after clipping, in normalized units; NaN when the tile is not
    /// a sample.
    pub value: f32,
    /// The tile's noise: the MAD-based sigma of the clipped pixels, in normalized units; NaN when the tile is
    /// not a sample.
    pub sigma: f32,
}

impl TileStat {
    /// Whether the tile has enough present pixels to be a background sample.
    pub fn is_sample(&self) -> bool {
        self.present as usize >= MIN_TILE_PRESENT
    }

    /// The centre of the tile's pixel extent (not of its present pixels).
    pub fn centre(&self) -> (f64, f64) {
        (
            (self.x0 + self.x1 - 1) as f64 * 0.5,
            (self.y0 + self.y1 - 1) as f64 * 0.5,
        )
    }
}

/// Every tile of one plane, row-major (`tiles[v * tw + u]`).
#[derive(Debug, Clone, PartialEq)]
pub struct TileTable {
    /// Plane width in pixels.
    pub width: usize,
    /// Plane height in pixels.
    pub height: usize,
    /// Tile columns.
    pub tw: usize,
    /// Tile rows.
    pub th: usize,
    /// The tiles, row-major (`tiles[v * tw + u]`).
    pub tiles: Vec<TileStat>,
}

#[derive(Default)]
struct TileScratch {
    vals: Vec<f32>,
    dev: Vec<f32>,
}

impl TileTable {
    /// The robust level and noise of every tile of `plane`, over its finite pixels up to [`HIGH_CLIP`]. A tile is a
    /// pure function of `plane`, so the parallel collect (index order) is bit-identical to a serial loop.
    ///
    /// Runs on `pool` when given one, otherwise on the caller's current rayon pool.
    pub fn measure(
        plane: &[f32],
        width: usize,
        height: usize,
        pool: Option<&Arc<rayon::ThreadPool>>,
    ) -> TileTable {
        let need = width.saturating_mul(height);
        // M-3: a length mismatch is a programming error, not an empty image.
        if plane.len() < need {
            warn!(
                plane_len = plane.len(),
                expected = need,
                width,
                height,
                "ln tile table: the plane is shorter than width x height; returning an empty table"
            );
            debug_assert!(false, "tile table input shorter than {width}x{height}");
        }
        if need == 0 || plane.len() < need {
            return TileTable {
                width,
                height,
                tw: 0,
                th: 0,
                tiles: Vec::new(),
            };
        }
        let (tw, th) = (width.div_ceil(TILE_PX), height.div_ceil(TILE_PX));
        let body = || {
            (0..tw * th)
                .into_par_iter()
                .map_init(TileScratch::default, |s, idx| {
                    let (x0, y0) = ((idx % tw) * TILE_PX, (idx / tw) * TILE_PX);
                    let (x1, y1) = ((x0 + TILE_PX).min(width), (y0 + TILE_PX).min(height));
                    measure_tile(plane, width, (x0, y0, x1, y1), s)
                })
                .collect::<Vec<TileStat>>()
        };
        let tiles = match pool {
            Some(pl) => pl.install(body),
            None => body(),
        };
        TileTable {
            width,
            height,
            tw,
            th,
            tiles,
        }
    }
}

/// One tile's clip, median and noise.
fn measure_tile(
    plane: &[f32],
    width: usize,
    (x0, y0, x1, y1): (usize, usize, usize, usize),
    s: &mut TileScratch,
) -> TileStat {
    s.vals.clear();
    for row in plane.chunks_exact(width).take(y1).skip(y0) {
        s.vals.extend(row[x0..x1].iter().filter(|v| v.is_finite() && **v <= HIGH_CLIP));
    }
    let present = s.vals.len() as u32;
    let (x0, y0, x1, y1) = (x0 as u32, y0 as u32, x1 as u32, y1 as u32);
    if s.vals.len() < MIN_TILE_PRESENT {
        return TileStat {
            x0,
            y0,
            x1,
            y1,
            present,
            value: f32::NAN,
            sigma: f32::NAN,
        };
    }
    for _ in 0..MAX_SIGMA_CLIP_ROUNDS {
        let med = median_in_place(&mut s.vals);
        s.dev.clear();
        s.dev.extend(s.vals.iter().map(|&v| (v - med).abs()));
        let mad = median_in_place(&mut s.dev);
        if mad <= 0.0 {
            break;
        }
        let bound = TILE_CLIP_SIGMA * MAD_TO_SIGMA * mad;
        let before = s.vals.len();
        s.vals.retain(|&v| (v - med).abs() <= bound);
        if s.vals.len() == before {
            break;
        }
    }
    let value = median_in_place(&mut s.vals);
    s.dev.clear();
    s.dev.extend(s.vals.iter().map(|&v| (v - value).abs()));
    let sigma = MAD_TO_SIGMA * median_in_place(&mut s.dev);
    TileStat {
        x0,
        y0,
        x1,
        y1,
        present,
        value,
        sigma,
    }
}

/// A smooth background surface: a tensor-product uniform cubic B-spline on
/// knots `t_k = (k − 3)·knot` along each axis (L-3), `nx × ny` coefficients
/// row-major (`coeffs[j * nx + i]`).
#[derive(Debug, Clone, PartialEq)]
pub struct Surface {
    /// Plane width in pixels.
    pub width: usize,
    /// Plane height in pixels.
    pub height: usize,
    /// Knot spacing in pixels (the LN scale).
    pub knot: f64,
    /// Coefficient columns.
    pub nx: usize,
    /// Coefficient rows.
    pub ny: usize,
    /// The B-spline coefficients, row-major (`coeffs[j * nx + i]`), in normalized units.
    pub coeffs: Vec<f64>,
}

/// The four uniform cubic B-spline weights at local position `t ∈ [0, 1]`.
fn cubic_weights(t: f64) -> [f64; 4] {
    let (t2, t3) = (t * t, t * t * t);
    [
        (1.0 - t).powi(3) / 6.0,
        (3.0 * t3 - 6.0 * t2 + 4.0) / 6.0,
        (-3.0 * t3 + 3.0 * t2 + 3.0 * t + 1.0) / 6.0,
        t3 / 6.0,
    ]
}

/// The span (first of the four active basis functions) and local `t` of a
/// coordinate. The last pixel of an extent that is an exact multiple of the
/// knot spacing lands at `t = 1` of the last span.
fn span(v: f64, knot: f64, n: usize) -> (usize, f64) {
    let u = v / knot;
    let m = (u.floor().max(0.0) as usize).min(n - 4);
    (m, u - m as f64)
}

impl Surface {
    /// `(nx, ny)` for a plane at a knot spacing: `ceil((extent − 1)/knot) + 3`.
    fn dims(width: usize, height: usize, knot: usize) -> (usize, usize) {
        (
            (width - 1).div_ceil(knot) + 3,
            (height - 1).div_ceil(knot) + 3,
        )
    }

    /// The surface value at pixel position `(x, y)`, in normalized units; a position outside the plane is
    /// clamped to its edge.
    pub fn eval(&self, x: f64, y: f64) -> f64 {
        let x = x.clamp(0.0, (self.width - 1) as f64);
        let y = y.clamp(0.0, (self.height - 1) as f64);
        let (mx, tx) = span(x, self.knot, self.nx);
        let (my, ty) = span(y, self.knot, self.ny);
        let (wx, wy) = (cubic_weights(tx), cubic_weights(ty));
        let mut s = 0.0;
        for (b, wyb) in wy.iter().enumerate() {
            let row = (my + b) * self.nx + mx;
            for (a, wxa) in wx.iter().enumerate() {
                s += wyb * wxa * self.coeffs[row + a];
            }
        }
        s
    }

    /// The surface at every LN mesh node: node `(i, j)` at pixel `(i·stride, j·stride)`, clamped into the plane,
    /// row-major — the layout `LnGrid::b` uses.
    pub fn nodes(&self, stride: usize) -> Vec<f32> {
        let (gw, gh) = LnGrid::grid_dims(self.width, self.height, stride);
        let mut out = Vec::with_capacity(gw * gh);
        for j in 0..gh {
            let y = (j * stride).min(self.height - 1) as f64;
            for i in 0..gw {
                let x = (i * stride).min(self.width - 1) as f64;
                out.push(self.eval(x, y) as f32);
            }
        }
        out
    }
}

/// Why a plane has no background model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BackgroundRefusal {
    /// No tile has [`MIN_TILE_PRESENT`] present pixels.
    NoSamples,
    /// No knot cell holds [`MIN_SAMPLES_PER_KNOT_CELL`] accepted samples.
    NoSupportedCell,
    /// The samples do not fix a surface: they lie on one line, so the slope across it is unknown.
    Singular,
}

impl std::fmt::Display for BackgroundRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            BackgroundRefusal::NoSamples => "no background sample",
            BackgroundRefusal::NoSupportedCell => "no supported knot cell",
            BackgroundRefusal::Singular => "the background fit is singular",
        })
    }
}

impl std::error::Error for BackgroundRefusal {}

/// The model of one plane. `accepted[k]` is tile `k`'s membership in the final fit; `samples` counts them,
/// `samples_rejected` the samples the rounds left out, `cells` the knot cells and `cells_unsupported` those under the
/// floor.
#[derive(Debug, Clone)]
pub struct BackgroundModel {
    /// The tiles the model was fitted to.
    pub table: TileTable,
    /// The LN scale in pixels; the knot spacing of the surface.
    pub scale: u32,
    /// The fitted background surface.
    pub surface: Surface,
    /// Per tile, whether it belongs to the final fit.
    pub accepted: Vec<bool>,
    /// Tiles in the final fit.
    pub samples: usize,
    /// Samples the rejection rounds left out.
    pub samples_rejected: usize,
    /// Knot cells with fewer accepted samples than the floor.
    pub cells_unsupported: usize,
    /// Knot cells in all.
    pub cells: usize,
}

impl BackgroundModel {
    /// Fits the surface to the table's tiles at the given LN scale (pixels), with two sample-rejection
    /// rounds, or says why the plane has no model.
    pub fn fit(table: TileTable, scale: u32) -> Result<BackgroundModel, BackgroundRefusal> {
        let (width, height) = (table.width, table.height);
        if width < 2 || height < 2 || table.tiles.is_empty() {
            return Err(BackgroundRefusal::NoSamples);
        }
        let knot = scale.max(1) as usize;
        let (nx, ny) = Surface::dims(width, height, knot);
        let all: Vec<usize> = (0..table.tiles.len())
            .filter(|&k| table.tiles[k].is_sample())
            .collect();
        if all.is_empty() {
            return Err(BackgroundRefusal::NoSamples);
        }
        let solve = |ids: &[usize]| -> Result<Vec<f64>, BackgroundRefusal> {
            fit_coeffs(&table, knot as f64, nx, ny, ids).ok_or(BackgroundRefusal::Singular)
        };
        let mut accepted_ids = all.clone();
        let mut surface = Surface {
            width,
            height,
            knot: knot as f64,
            nx,
            ny,
            coeffs: solve(&accepted_ids)?,
        };
        let mut resid = vec![0f64; table.tiles.len()];
        for _ in 0..SAMPLE_REJECTION_ROUNDS {
            for &k in &all {
                let (x, y) = table.tiles[k].centre();
                resid[k] = table.tiles[k].value as f64 - surface.eval(x, y);
            }
            let sigma_e = MAD_TO_SIGMA_F64 * mad_f64(accepted_ids.iter().map(|&k| resid[k]));
            // P-21: tile values are f32, so a residual MAD below a few f32 ulps of the level is rounding, not noise.
            // The level is that of the plane fitted, here a difference: near 0 for a frame like its reference. There
            // the guard catches little more than σ_e = 0, an exact fit, and residuals of rounding size can be
            // clipped, which matters to synthetic planes only: a real tile's noise is far above both.
            let level = median_f64_sorted(
                &mut accepted_ids
                    .iter()
                    .map(|&k| table.tiles[k].value as f64)
                    .collect::<Vec<_>>(),
            )
            .abs();
            let next: Vec<usize> = if sigma_e > 1e-6 * level {
                all.iter()
                    .copied()
                    .filter(|&k| resid[k].abs() <= SAMPLE_CLIP_SIGMA * sigma_e)
                    .collect()
            } else {
                all.clone()
            };
            // P-9: a round that would keep nothing rejects nothing.
            accepted_ids = if next.is_empty() { all.clone() } else { next };
            surface.coeffs = solve(&accepted_ids)?;
        }
        let (supported, cells) = supported_cells(&table, knot as f64, nx, ny, &accepted_ids);
        if supported == 0 {
            return Err(BackgroundRefusal::NoSupportedCell);
        }
        let mut accepted = vec![false; table.tiles.len()];
        for &k in &accepted_ids {
            accepted[k] = true;
        }
        Ok(BackgroundModel {
            samples: accepted_ids.len(),
            samples_rejected: all.len() - accepted_ids.len(),
            cells_unsupported: cells - supported,
            cells,
            accepted,
            surface,
            scale,
            table,
        })
    }
}

/// `(supported, total)` knot cells for the samples `ids` (L-4).
fn supported_cells(
    table: &TileTable,
    knot: f64,
    nx: usize,
    ny: usize,
    ids: &[usize],
) -> (usize, usize) {
    let (cx, cy) = (nx - 3, ny - 3);
    let mut counts = vec![0usize; cx * cy];
    for &k in ids {
        let (x, y) = table.tiles[k].centre();
        let (mx, _) = span(x, knot, nx);
        let (my, _) = span(y, knot, ny);
        counts[my * cx + mx] += 1;
    }
    (
        counts
            .iter()
            .filter(|&&c| c >= MIN_SAMPLES_PER_KNOT_CELL)
            .count(),
        cx * cy,
    )
}

/// `median |e − median(e)|` in f64 (even counts: the mean of the middle two).
fn mad_f64(values: impl Iterator<Item = f64>) -> f64 {
    let mut v: Vec<f64> = values.collect();
    if v.is_empty() {
        return 0.0;
    }
    let med = median_f64_sorted(&mut v);
    let mut dev: Vec<f64> = v.iter().map(|e| (e - med).abs()).collect();
    median_f64_sorted(&mut dev)
}

/// What the star selection reads of one side, the reference or a frame: each tile's σ and the plane median of those.
#[derive(Debug, Clone)]
pub struct TileNoise {
    tw: usize,
    th: usize,
    sigma: Vec<f32>,
    plane_sigma: f64,
}

impl TileNoise {
    /// The noise reading of a plane's tiles.
    pub fn from_table(t: &TileTable) -> TileNoise {
        let sigma: Vec<f32> = t.tiles.iter().map(|t| t.sigma).collect();
        let mut finite: Vec<f64> = sigma
            .iter()
            .filter(|s| s.is_finite())
            .map(|&s| s as f64)
            .collect();
        let plane_sigma = if finite.is_empty() {
            f64::NAN
        } else {
            median_f64_sorted(&mut finite)
        };
        TileNoise {
            tw: t.tw,
            th: t.th,
            sigma,
            plane_sigma,
        }
    }

    /// A noise reading with one sigma (normalized units) for the whole plane and no per-tile detail.
    pub fn uniform(sigma: f64) -> TileNoise {
        TileNoise {
            tw: 0,
            th: 0,
            sigma: Vec::new(),
            plane_sigma: sigma,
        }
    }

    /// `false` when no tile of the plane is a sample: there is no sky to read.
    pub fn is_known(&self) -> bool {
        self.plane_sigma.is_finite()
    }

    /// The background noise sigma near pixel position `(x, y)`, in normalized units.
    ///
    /// L-12: the median σ of the samples in the 3 × 3 tile block
    /// around the tile holding (x, y); the plane median when that block has
    /// none.
    pub fn sigma_local(&self, x: f64, y: f64) -> f64 {
        if self.tw == 0 || self.th == 0 || !(x.is_finite() && y.is_finite()) {
            return self.plane_sigma;
        }
        let u = ((x.max(0.0) as usize) / TILE_PX).min(self.tw - 1);
        let v = ((y.max(0.0) as usize) / TILE_PX).min(self.th - 1);
        let mut block = Vec::with_capacity(9);
        for vv in v.saturating_sub(1)..=(v + 1).min(self.th - 1) {
            for uu in u.saturating_sub(1)..=(u + 1).min(self.tw - 1) {
                let s = self.sigma[vv * self.tw + uu];
                if s.is_finite() {
                    block.push(s as f64);
                }
            }
        }
        if block.is_empty() {
            self.plane_sigma
        } else {
            median_f64_sorted(&mut block)
        }
    }
}

fn median_f64_sorted(v: &mut [f64]) -> f64 {
    v.sort_by(f64::total_cmp);
    let n = v.len();
    if n % 2 == 1 {
        v[n / 2]
    } else {
        0.5 * (v[n / 2 - 1] + v[n / 2])
    }
}

/// Penalized least squares on the samples `ids` (ascending tile order). The normal matrix and the right-hand side
/// accumulate in f64 in `ids` order and the solve is a serial dense Cholesky, so the fit is deterministic. `None` when the
/// samples do not fix a surface.
fn fit_coeffs(table: &TileTable, knot: f64, nx: usize, ny: usize, ids: &[usize]) -> Option<Vec<f64>> {
    let n = nx * ny;
    let mut ata = vec![0f64; n * n];
    let mut atb = vec![0f64; n];
    let (mut idx, mut w) = ([0usize; 16], [0f64; 16]);
    for &k in ids {
        let (x, y) = table.tiles[k].centre();
        let (mx, tx) = span(x, knot, nx);
        let (my, ty) = span(y, knot, ny);
        let (wx, wy) = (cubic_weights(tx), cubic_weights(ty));
        for b in 0..4 {
            for a in 0..4 {
                idx[b * 4 + a] = (my + b) * nx + mx + a;
                w[b * 4 + a] = wy[b] * wx[a];
            }
        }
        for p in 0..16 {
            let row = idx[p] * n;
            for q in 0..16 {
                ata[row + idx[q]] += w[p] * w[q];
            }
            atb[idx[p]] += w[p] * table.tiles[k].value as f64;
        }
    }
    let mut diag: Vec<f64> = (0..n)
        .map(|k| ata[k * n + k])
        .filter(|&d| d > 0.0)
        .collect();
    if diag.is_empty() {
        return None;
    }
    // The bending energy ∬ (z_xx² + 2·z_xy² + z_yy²) in differences of the coefficients: each term is zero on a plane.
    let lambda = BENDING_PENALTY_REL * median_f64_sorted(&mut diag);
    let mut hold = |weight: f64, term: &[(usize, f64)]| {
        for &(p, a) in term {
            for &(q, b) in term {
                ata[p * n + q] += weight * a * b;
            }
        }
    };
    for j in 0..ny {
        for i in 0..nx {
            let k = j * nx + i;
            if i + 2 < nx {
                hold(lambda, &[(k, 1.0), (k + 1, -2.0), (k + 2, 1.0)]);
            }
            if j + 2 < ny {
                hold(lambda, &[(k, 1.0), (k + nx, -2.0), (k + 2 * nx, 1.0)]);
            }
            if i + 1 < nx && j + 1 < ny {
                hold(2.0 * lambda, &[(k, 1.0), (k + 1, -1.0), (k + nx, -1.0), (k + nx + 1, 1.0)]);
            }
        }
    }
    cholesky_in_place(&mut ata, n)?;
    Some(cholesky_solve(&ata, n, atb))
}

/// Lower Cholesky factor in place (the upper triangle is left stale).
/// `None` when a pivot is zero to rounding: the matrix has no inverse.
fn cholesky_in_place(m: &mut [f64], n: usize) -> Option<()> {
    for j in 0..n {
        let full = m[j * n + j];
        let mut d = full;
        for k in 0..j {
            d -= m[j * n + k] * m[j * n + k];
        }
        if !(d > n as f64 * f64::EPSILON * full) {
            return None;
        }
        let d = d.sqrt();
        m[j * n + j] = d;
        for i in j + 1..n {
            let mut s = m[i * n + j];
            for k in 0..j {
                s -= m[i * n + k] * m[j * n + k];
            }
            m[i * n + j] = s / d;
        }
    }
    Some(())
}

fn cholesky_solve(l: &[f64], n: usize, mut b: Vec<f64>) -> Vec<f64> {
    for i in 0..n {
        let mut s = b[i];
        for k in 0..i {
            s -= l[i * n + k] * b[k];
        }
        b[i] = s / l[i * n + i];
    }
    for i in (0..n).rev() {
        let mut s = b[i];
        for k in i + 1..n {
            s -= l[k * n + i] * b[k];
        }
        b[i] = s / l[i * n + i];
    }
    b
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pool() -> Arc<rayon::ThreadPool> {
        Arc::new(
            rayon::ThreadPoolBuilder::new()
                .num_threads(4)
                .build()
                .unwrap(),
        )
    }

    /// The trailing node overshoots the plane by design and is clamped into
    /// it: on 1026 × 514 at scale 256 every node of a flat plane is the sky.
    #[test]
    fn trailing_nodes_are_clamped_into_the_plane() {
        let (w, h) = (1026usize, 514usize);
        let m = model(&vec![0.1f32; w * h], w, h, 256);
        let nodes = m.surface.nodes(32);
        assert_eq!(nodes.len(), {
            let (gw, gh) = LnGrid::grid_dims(w, h, 32);
            gw * gh
        });
        assert!(nodes.iter().all(|v| (v - 0.1).abs() < 1e-6), "{nodes:?}");
    }

    /// Deterministic Gaussian noise (xorshift64 + Box–Muller), so every pin
    /// is reproducible without a `rand` dependency.
    fn noisy(
        width: usize,
        height: usize,
        sky: impl Fn(f64, f64) -> f64,
        sigma: f64,
        seed: u64,
    ) -> Vec<f32> {
        let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        let mut uniform = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            ((state >> 11) as f64 + 0.5) / (1u64 << 53) as f64
        };
        let mut spare: Option<f64> = None;
        let mut out = Vec::with_capacity(width * height);
        for y in 0..height {
            for x in 0..width {
                let g = match spare.take() {
                    Some(g) => g,
                    None => {
                        let (u1, u2) = (uniform(), uniform());
                        let r = (-2.0 * u1.ln()).sqrt();
                        let t = std::f64::consts::TAU * u2;
                        spare = Some(r * t.sin());
                        r * t.cos()
                    }
                };
                out.push((sky(x as f64, y as f64) + sigma * g) as f32);
            }
        }
        out
    }

    fn model(plane: &[f32], w: usize, h: usize, scale: u32) -> BackgroundModel {
        BackgroundModel::fit(TileTable::measure(plane, w, h, None), scale)
            .expect("the fixture has samples")
    }

    #[test]
    fn sigma_local_reads_the_three_by_three_block_or_the_plane_median() {
        let (w, h) = (512usize, 256usize);
        // Left half σ = 0.001, right half σ = 0.01.
        let mut plane = noisy(w, h, |_, _| 0.1, 0.001, 4);
        let right = noisy(w, h, |_, _| 0.1, 0.01, 5);
        for y in 0..h {
            for x in w / 2..w {
                plane[y * w + x] = right[y * w + x];
            }
        }
        let n = TileNoise::from_table(&TileTable::measure(&plane, w, h, None));
        assert!((n.sigma_local(64.0, 128.0) / 0.001 - 1.0).abs() < 0.15);
        assert!((n.sigma_local(448.0, 128.0) / 0.01 - 1.0).abs() < 0.15);
        // No tile at all: the plane median.
        let u = TileNoise::uniform(0.003);
        assert_eq!(u.sigma_local(10.0, 10.0), 0.003);
    }

    fn node_xy(i: usize, j: usize, stride: usize, w: usize, h: usize) -> (f64, f64) {
        (
            (i * stride).min(w - 1) as f64,
            (j * stride).min(h - 1) as f64,
        )
    }

    /// P-21: no sample is rejected on rounding-level residuals.
    #[test]
    fn a_constant_plane_gives_constant_nodes() {
        let (w, h) = (1024usize, 768usize);
        let m = model(&vec![0.1f32; w * h], w, h, 256);
        for v in m.surface.nodes(32) {
            assert!(((v as f64) / 0.1 - 1.0).abs() < 1e-7, "{v}");
        }
        assert_eq!(m.samples_rejected, 0);
        assert_eq!(m.cells_unsupported, 0);
    }

    /// A slope costs the penalty nothing, so it is followed to the last pixel, past the last tile centres (issue #146:
    /// the first differences bent it flat by up to 2e-2 of its amplitude at the corners).
    #[test]
    fn a_linear_gradient_is_followed_to_the_corners() {
        let (w, h, scale) = (2048usize, 1536usize, 512u32);
        let amp = 0.02;
        let sky =
            |x: f64, y: f64| 0.1 + amp * (0.6 * x / (w - 1) as f64 + 0.4 * y / (h - 1) as f64);
        let plane: Vec<f32> = (0..w * h)
            .map(|k| sky((k % w) as f64, (k / w) as f64) as f32)
            .collect();
        let m = model(&plane, w, h, scale);
        let stride = 64;
        let (gw, gh) = LnGrid::grid_dims(w, h, stride);
        let nodes = m.surface.nodes(stride);
        for j in 0..gh {
            for i in 0..gw {
                let (x, y) = node_xy(i, j, stride, w, h);
                let err = (nodes[j * gw + i] as f64 - sky(x, y)).abs() / amp;
                assert!(err <= 1e-5, "node ({i},{j}): {err:e} of the amplitude");
            }
        }
    }

    /// Issue #146: a steep gradient (300 ADU over the field and curved, tile noise 1.2 ADU) keeps its corner tiles. With
    /// the first differences the surface was 12 ADU off there, the rejection took 31 of the 64 sound tiles of one corner
    /// out for it, and the error went to 20 ADU.
    #[test]
    fn a_steep_gradient_keeps_its_corner_tiles() {
        let (w, h, adu) = (2048usize, 2048usize, 1.0 / 65535.0);
        let sky = |x: f64, y: f64| {
            let t = (x - y) / 2048.0 * std::f64::consts::FRAC_1_SQRT_2;
            300.0 * (t + 0.6 * t * t) * adu
        };
        let m = model(&noisy(w, h, sky, 30.0 * adu, 9), w, h, 512);
        for (u0, v0) in [(0usize, 0usize), (56, 0), (0, 56), (56, 56)] {
            let kept = (0..64).filter(|k| m.accepted[(v0 + k / 8) * 64 + u0 + k % 8]).count();
            assert!(kept >= 60, "{kept} of 64 tiles kept in the corner at tile ({u0}, {v0})");
        }
        for (x, y) in [(0.0, 0.0), (2047.0, 0.0), (0.0, 2047.0), (2047.0, 2047.0)] {
            let err = (m.surface.eval(x, y) - sky(x, y)) / adu;
            assert!(err.abs() < 4.0, "corner ({x}, {y}): {err:.2} ADU");
        }
    }

    /// The covered part is right, and past its edge the surface goes on with its own slope: over the uncovered strip (650
    /// px, a third of the plane) a gradient stays within a tenth of its amplitude and a flat sky within 2 % of the sky.
    #[test]
    fn an_off_canvas_strip_goes_on_with_the_slope_of_the_covered_part() {
        let (w, h, scale) = (2048usize, 1536usize, 512u32);
        let stride = 64;
        for grad in [0.03f64, 0.0] {
            let sky = |x: f64, _y: f64| 0.1 + grad * x / (w - 1) as f64;
            let mut plane = noisy(w, h, sky, 0.002, 3);
            for y in 0..h {
                for x in 1400..w {
                    plane[y * w + x] = f32::NAN;
                }
            }
            let m = model(&plane, w, h, scale);
            let (gw, gh) = LnGrid::grid_dims(w, h, stride);
            let nodes = m.surface.nodes(stride);
            for j in 0..gh {
                for i in 0..gw {
                    let (x, y) = node_xy(i, j, stride, w, h);
                    let (v, bar) = (nodes[j * gw + i] as f64, if x >= 1400.0 { 0.02 * 0.1 } else { 0.003 * 0.1 });
                    assert!((v - sky(x, y)).abs() <= bar, "grad {grad}: node ({i},{j}) {v} vs {}", sky(x, y));
                }
            }
        }
    }

    fn assert_tables_bit_identical(a: &TileTable, b: &TileTable) {
        assert_eq!(
            (a.width, a.height, a.tw, a.th),
            (b.width, b.height, b.tw, b.th)
        );
        assert_eq!(a.tiles.len(), b.tiles.len());
        for (k, (s, t)) in a.tiles.iter().zip(&b.tiles).enumerate() {
            assert_eq!(
                (s.x0, s.y0, s.x1, s.y1, s.present),
                (t.x0, t.y0, t.x1, t.y1, t.present),
                "tile {k}"
            );
            assert_eq!(
                s.value.to_bits(),
                t.value.to_bits(),
                "tile {k} value {} vs {}",
                s.value,
                t.value
            );
            assert_eq!(s.sigma.to_bits(), t.sigma.to_bits(), "tile {k} sigma");
        }
    }

    /// A field with hot pixels (above the 0.85 clip), saturated stars, a NaN
    /// and an Inf, over a partial last tile on both axes (530 × 400).
    fn dirty_field() -> (Vec<f32>, usize, usize) {
        let (w, h) = (530usize, 400usize);
        let mut plane = noisy(w, h, |x, y| 0.08 + 2e-5 * x + 1e-5 * y, 0.003, 7);
        for k in 0..300 {
            let (x, y) = ((k * 53) % w, (k * 97) % h);
            plane[y * w + x] = 0.95;
        }
        for (cx, cy) in [(100usize, 100usize), (400, 300)] {
            for y in cy - 3..=cy + 3 {
                for x in cx - 3..=cx + 3 {
                    plane[y * w + x] = 0.97;
                }
            }
        }
        plane[5 * w + 5] = f32::NAN;
        plane[9 * w + 9] = f32::INFINITY;
        (plane, w, h)
    }

    #[test]
    fn the_model_is_bit_identical_with_and_without_a_pool_and_run_to_run() {
        let (plane, w, h) = dirty_field();
        let serial =
            BackgroundModel::fit(TileTable::measure(&plane, w, h, None), 256).unwrap();
        let again =
            BackgroundModel::fit(TileTable::measure(&plane, w, h, None), 256).unwrap();
        let pooled = BackgroundModel::fit(
            TileTable::measure(&plane, w, h, Some(&pool())),
            256,
        )
        .unwrap();
        for other in [&again, &pooled] {
            assert_tables_bit_identical(&serial.table, &other.table);
            assert_eq!(serial.accepted, other.accepted);
            let bits = |m: &BackgroundModel| {
                m.surface
                    .coeffs
                    .iter()
                    .map(|c| c.to_bits())
                    .collect::<Vec<_>>()
            };
            assert_eq!(bits(&serial), bits(other));
        }
    }

    #[test]
    fn a_plane_with_no_present_pixel_is_refused() {
        let (w, h) = (256usize, 256usize);
        let r = BackgroundModel::fit(
            TileTable::measure(&vec![f32::NAN; w * h], w, h, None),
            256,
        );
        assert_eq!(r.err(), Some(BackgroundRefusal::NoSamples));
    }

    /// Athenaeum #72: a dark sky stands around 0, and every finite pixel of it
    /// is a sample. Gaussian noise of 8 ADU about +2 ADU, one pixel in 101 dead
    /// (far below the sky): each tile reads the level, neither lifted by a cut
    /// at zero (which would read about +6 ADU) nor pulled down by the dead ones.
    #[test]
    fn a_dark_sky_around_zero_reads_its_level_in_every_tile() {
        let (w, h) = (128usize, 96usize);
        let adu = 1.0f32 / 65535.0;
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let mut uniform = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            ((state >> 11) as f64 + 0.5) / (1u64 << 53) as f64
        };
        let plane: Vec<f32> = (0..w * h)
            .map(|i| {
                let (a, b) = (uniform(), uniform());
                let gauss = (-2.0 * a.ln()).sqrt() * (std::f64::consts::TAU * b).cos();
                if i % 101 == 0 {
                    -500.0 * adu
                } else {
                    (2.0 + 8.0 * gauss as f32) * adu
                }
            })
            .collect();
        let table = TileTable::measure(&plane, w, h, None);
        assert_eq!(table.tiles.len(), 12);
        for tile in &table.tiles {
            // the median of 1024 samples of sigma 8 has a sigma of 0.31 ADU
            assert!(
                (tile.value / adu - 2.0).abs() < 1.2,
                "tile at {},{}: {} ADU",
                tile.x0,
                tile.y0,
                tile.value / adu
            );
        }
    }

    /// L-4: a knot cell needs 8 accepted samples. Seven sample tiles in one
    /// cell of a 1024 × 768 plane at scale 256 refuse; eight fit.
    #[test]
    fn the_sample_floor_refuses_a_plane_with_no_supported_cell() {
        let (w, h) = (1024usize, 768usize);
        for (tiles, ok) in [(7usize, false), (8, true)] {
            let mut plane = vec![f32::NAN; w * h];
            for t in 0..tiles {
                let (x0, y0) = ((t % 4) * TILE_PX, (t / 4) * TILE_PX);
                for y in y0..y0 + TILE_PX {
                    for x in x0..x0 + TILE_PX {
                        plane[y * w + x] = 0.1;
                    }
                }
            }
            let r = BackgroundModel::fit(TileTable::measure(&plane, w, h, None), 256);
            assert_eq!(r.is_ok(), ok, "{tiles} sample tiles");
            if !ok {
                assert_eq!(r.err(), Some(BackgroundRefusal::NoSupportedCell));
            }
        }
    }

    /// Eight tiles in one row fix a level and a slope along the row, never the slope across it: refused, not guessed.
    #[test]
    fn samples_on_one_line_fix_no_surface() {
        let (w, h) = (1024usize, 768usize);
        let mut plane = vec![f32::NAN; w * h];
        for y in 0..TILE_PX {
            plane[y * w..y * w + 8 * TILE_PX].fill(0.1);
        }
        let r = BackgroundModel::fit(TileTable::measure(&plane, w, h, None), 256);
        assert_eq!(r.err(), Some(BackgroundRefusal::Singular));
    }

    /// Step 5: a tile-aligned 3 × 3 block offset by +20 % of sky is
    /// rejected and the surface stays on the sky. Prototype (an unaligned
    /// block, λ = 1e-2): 9–10 rejected, max node error ≤ 0.13 % of sky.
    #[test]
    fn the_rejection_rounds_remove_an_outlier_block() {
        let (w, h) = (1024usize, 768usize);
        let mut plane = noisy(w, h, |_, _| 0.1, 0.002, 5);
        for y in 320..416 {
            for x in 512..608 {
                plane[y * w + x] += 0.02;
            }
        }
        let m = model(&plane, w, h, 256);
        assert!(m.samples_rejected >= 9, "{} rejected", m.samples_rejected);
        for v in m.surface.nodes(32) {
            assert!((v as f64 - 0.1).abs() <= 0.005 * 0.1, "{v}");
        }
    }
}
