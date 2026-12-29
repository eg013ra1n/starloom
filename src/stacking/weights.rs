//! Frame weights, selection and reference choice (math reference §1.2, §1.5, §2.5, §3.7). Weights are per channel and
//! normalized by the group maximum per channel; the frame-level weight is the mean over channels. This module holds
//! the weight modes, the formulas, frame selection, `best_by_weight`, the sky-penalized order and the
//! reference-coverage estimator; the two-pass reference pick and the local-normalization field belong to the caller.

use serde::{Deserialize, Serialize};

use super::measure::{ChannelMeasurement, FrameMeasurement};
use crate::geometry::PixelMap;
use crate::star_measure::verdict::TRAIL_SECOND_IMAGE;

/// How a frame's quality becomes its stacking weight: a star-based estimator, the noise, a user formula, the exposure
/// time, a FITS keyword's value, or no weighting at all.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[serde(rename_all = "camelCase")]
pub enum WeightMode {
    /// PSF Signal Weight: the frame's star flux over its noise and background (see `psf_signal::psf_signal_weight`);
    /// the default.
    #[default]
    PsfSignalWeight,
    /// PSF SNR: the star flux squared over the noise variance (see `psf_signal::psf_snr`).
    PsfSnr,
    /// `(noiseScale / σ_N)²` with `noiseScale` the mean of the two noise-scale factors.
    Noise,
    /// The classic formula with the user's `FormulaWeights`.
    Formula,
    /// The exposure time in seconds (a frame with no exposure time has no weight).
    Exposure,
    /// The numeric value of the FITS keyword named by `MeasurementConfig::keyword` (a frame without a finite value has
    /// no weight).
    Keyword,
    /// Every frame weighs 1.
    None,
}

/// The coefficients of the user formula weight (`WeightMode::Formula`): how many points a sharp, round, high-SNR,
/// star-rich frame earns, plus a flat pedestal. The terms are in the same arbitrary weight points; only their ratios
/// matter.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[serde(rename_all = "camelCase", default)]
pub struct FormulaWeights {
    /// Points for the sharpest FWHM in the group (the term scales down to 0 at the widest FWHM).
    pub fwhm: f64,
    /// Points for the roundest stars in the group (0 at the most eccentric).
    pub eccentricity: f64,
    /// Points for the highest SNR weight in the group (0 at the lowest).
    pub snr: f64,
    /// Points for the most fitted stars in the group (0 at the fewest).
    pub stars: f64,
    /// Points every frame earns regardless of its measurements.
    pub pedestal: f64,
}

impl Default for FormulaWeights {
    fn default() -> Self {
        FormulaWeights {
            fwhm: 15.0,
            eccentricity: 15.0,
            snr: 20.0,
            stars: 0.0,
            pedestal: 50.0,
        }
    }
}

/// One frame's inputs to the weight computation: its measurement plus the optional exposure time and keyword value.
pub struct WeightInput<'a> {
    /// The frame's star and noise measurement (one entry per colour channel).
    pub measurement: &'a FrameMeasurement,
    /// `EXPTIME`, for `WeightMode::Exposure`.
    pub exposure_s: Option<f64>,
    /// The configured keyword's value, for `WeightMode::Keyword`.
    pub keyword_value: Option<f64>,
    /// The user keeps this frame: the gross bars and the four caps (FWHM, eccentricity, elongation, stars) are waived
    /// for it, in the selection ([`select_frames`]) and in the weights (a gross frame that is kept sets the weight
    /// maximum like any frame, [`compute_group_weights`]). Keeping never waives the manual exclusion, a missing
    /// weight, or the weight gate.
    pub kept: bool,
}

/// A frame's stacking weight: per colour channel, raw and divided by the group's best, plus the channel mean.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct FrameWeight {
    /// Raw weight per channel.
    pub channels: Vec<f64>,
    /// `channels / max over the group's non-excluded frames`, per channel.
    pub normalized: Vec<f64>,
    /// The mean of `channels` (raw weight units of the mode).
    pub mean: f64,
    /// The mean of `normalized` over the channels (at most 1; 0 for a frame without a weight).
    pub normalized_mean: f64,
    /// Why this frame has no usable weight (a missing exposure or keyword).
    pub missing: Option<String>,
}

#[derive(Clone, Copy)]
struct Range {
    lo: f64,
    hi: f64,
}

impl Range {
    fn empty() -> Self {
        Range {
            lo: f64::INFINITY,
            hi: f64::NEG_INFINITY,
        }
    }
    fn add(&mut self, v: f64) {
        self.lo = self.lo.min(v);
        self.hi = self.hi.max(v);
    }
    /// `(v − lo)/(hi − lo)`; a degenerate range scores full credit.
    fn credit_up(&self, v: f64) -> f64 {
        if self.hi > self.lo {
            ((v - self.lo) / (self.hi - self.lo)).clamp(0.0, 1.0)
        } else {
            1.0
        }
    }
    /// `1 − (v − lo)/(hi − lo)`; a degenerate range scores full credit.
    fn credit_down(&self, v: f64) -> f64 {
        if self.hi > self.lo {
            (1.0 - (v - self.lo) / (self.hi - self.lo)).clamp(0.0, 1.0)
        } else {
            1.0
        }
    }
}

#[derive(Clone, Copy)]
struct FormulaRanges {
    fwhm: Range,
    ecc: Range,
    snr: Range,
    stars: Range,
}

fn formula_ranges(inputs: &[WeightInput], excluded: &[bool], nch: usize) -> Vec<FormulaRanges> {
    let mut out = vec![
        FormulaRanges {
            fwhm: Range::empty(),
            ecc: Range::empty(),
            snr: Range::empty(),
            stars: Range::empty()
        };
        nch
    ];
    for (i, inp) in inputs.iter().enumerate() {
        if excluded.get(i).copied().unwrap_or(false) {
            continue;
        }
        for (c, ch) in inp.measurement.channels.iter().enumerate().take(nch) {
            if let Some((fwhm, ecc)) = psf_figures(ch) {
                out[c].fwhm.add(fwhm);
                out[c].ecc.add(ecc);
            }
            out[c].snr.add(ch.snr_weight);
            out[c].stars.add(ch.stars_fitted as f64);
        }
    }
    out
}

/// Whether the channel's frame is PSF-measured: its star list gave both the FWHM and the eccentricity (a frame under
/// [`crate::stacking::measure`]'s minimum voters has neither: `None`) and it has at least one accepted fit not
/// flagged saturated. Without them the channel is out of the formula's FWHM and eccentricity terms; a 0.0 is never
/// read as the sharpest, roundest frame.
pub fn psf_measured(ch: &ChannelMeasurement) -> bool {
    psf_figures(ch).is_some()
}

/// The channel's FWHM and eccentricity when [`psf_measured`].
fn psf_figures(ch: &ChannelMeasurement) -> Option<(f64, f64)> {
    if ch.stars_unsaturated > 0.0 {
        Some((ch.fwhm_px?, ch.eccentricity?))
    } else {
        None
    }
}

/// `W = A·(1 − ΔFWHM) + B·(1 − ΔEcc) + C·ΔSNRW + D·ΔStars + P` with each Δ
/// normalized to the group range (math reference §1.5).
///
/// **The unmeasured-PSF rule** (Plan A Task 8 fix wave, review M-3): a channel with `stars_unsaturated == 0` (no
/// accepted fit, or every one flagged saturated) has no FWHM or eccentricity; it is left out of the group's `fwhm`
/// and `ecc` ranges and its two terms give zero credit. Its SNR, stars and pedestal terms are unchanged. Without the
/// rule its 0.0 reads as the sharpest, roundest channel: full credit, and the group range stretched down to 0 (Task 8
/// widened that case from "no fit" to "every fit flagged").
fn formula_weight(ch: &ChannelMeasurement, f: &FormulaWeights, r: &FormulaRanges) -> f64 {
    let (fwhm, ecc) = match psf_figures(ch) {
        Some((f, e)) => (r.fwhm.credit_down(f), r.ecc.credit_down(e)),
        None => (0.0, 0.0),
    };
    f.fwhm * fwhm
        + f.eccentricity * ecc
        + f.snr * r.snr.credit_up(ch.snr_weight)
        + f.stars * r.stars.credit_up(ch.stars_fitted as f64)
        + f.pedestal
}

fn mean(v: &[f64]) -> f64 {
    if v.is_empty() {
        0.0
    } else {
        v.iter().sum::<f64>() / v.len() as f64
    }
}

/// Weights for one group. `excluded[i]` marks frames that must not set the
/// per-channel maximum (manual exclusions); their weights are still
/// computed. Non-finite or non-positive raw weights become 0.
pub fn compute_weights(
    inputs: &[WeightInput],
    mode: WeightMode,
    formula: &FormulaWeights,
    excluded: &[bool],
) -> Vec<FrameWeight> {
    let nch = inputs
        .iter()
        .map(|i| i.measurement.channels.len())
        .max()
        .unwrap_or(0);
    if nch > 0 && inputs.iter().any(|i| i.measurement.channels.len() != nch) {
        tracing::warn!(
            channels = nch,
            "frames in one group have different channel counts; missing channels weigh zero"
        );
    }
    let ranges = (mode == WeightMode::Formula).then(|| formula_ranges(inputs, excluded, nch));
    let mut out: Vec<FrameWeight> = inputs
        .iter()
        .map(|inp| {
            let mut missing = None;
            let channels: Vec<f64> = (0..nch)
                .map(|c| {
                    let ch = match inp.measurement.channels.get(c) {
                        Some(ch) => ch,
                        None => return 0.0,
                    };
                    let w = match mode {
                        WeightMode::PsfSignalWeight => ch.psf_signal_weight,
                        WeightMode::PsfSnr => ch.psf_snr,
                        WeightMode::Noise => {
                            let ns = 0.5 * (ch.noise_scale_low + ch.noise_scale_high);
                            if ch.noise > 0.0 {
                                (ns / ch.noise).powi(2)
                            } else {
                                0.0
                            }
                        }
                        WeightMode::Formula => {
                            formula_weight(ch, formula, &ranges.as_ref().unwrap()[c])
                        }
                        WeightMode::Exposure => match inp.exposure_s {
                            Some(e) if e > 0.0 => e,
                            _ => {
                                missing = Some("no exposure time".to_string());
                                0.0
                            }
                        },
                        WeightMode::Keyword => match inp.keyword_value {
                            Some(k) if k.is_finite() => k,
                            _ => {
                                missing = Some("no weight keyword value".to_string());
                                0.0
                            }
                        },
                        WeightMode::None => 1.0,
                    };
                    if w.is_finite() && w > 0.0 {
                        w
                    } else {
                        0.0
                    }
                })
                .collect();
            FrameWeight {
                mean: mean(&channels),
                channels,
                normalized: Vec::new(),
                normalized_mean: 0.0,
                missing,
            }
        })
        .collect();
    for c in 0..nch {
        let max = out
            .iter()
            .enumerate()
            .filter(|(i, w)| !excluded.get(*i).copied().unwrap_or(false) && w.missing.is_none())
            .map(|(_, w)| w.channels[c])
            .fold(0.0f64, f64::max);
        for w in &mut out {
            w.normalized
                .push(if max > 0.0 { w.channels[c] / max } else { 0.0 });
        }
    }
    for w in &mut out {
        w.normalized_mean = mean(&w.normalized);
    }
    out
}

/// [`compute_weights`] for a group under its selection, the weights every run path selects on: a frame that fails a
/// gross bar ([`gross_fault`] under `selection`) sets no maximum (nor a [`WeightMode::Formula`] range), as a frame in
/// `excluded` does not, and its weight is 0 on every channel. A grossly trailed frame's raw weight can be the group's
/// largest (its streaks hold the light of round stars), and the 5 % floor ([`weight_gate`]) would then drop healthy
/// frames; selection drops the gross frame itself under every weight mode ([`select_frames`]), and a path that keeps
/// it in the stack anyway (a manual reference pin) gives it no weight, never a normalized weight over 1. A frame the
/// user keeps ([`WeightInput::kept`]) is no gross frame here: it sets the maximum and weighs like any other.
pub fn compute_group_weights(
    inputs: &[WeightInput],
    mode: WeightMode,
    formula: &FormulaWeights,
    excluded: &[bool],
    selection: &SelectionConfig,
) -> Vec<FrameWeight> {
    let gross: Vec<bool> = inputs.iter().map(|i| !i.kept && gross_fault(i.measurement, selection).is_some()).collect();
    let not_max: Vec<bool> = gross
        .iter()
        .enumerate()
        .map(|(i, &g)| g || excluded.get(i).copied().unwrap_or(false))
        .collect();
    let mut out = compute_weights(inputs, mode, formula, &not_max);
    not_measured_sets_no_maximum(&mut out, inputs, mode, formula, &not_max);
    for (w, _) in out.iter_mut().zip(&gross).filter(|(_, g)| **g) {
        w.channels.fill(0.0);
        w.normalized.fill(0.0);
        w.mean = 0.0;
        w.normalized_mean = 0.0;
    }
    out
}

/// The weight maximum under the PSF family (Athenaeum issue #38, Codex r1): a frame whose star list did not measure (under
/// ten voters) sets no maximum while the group has a measured frame that is weighed (measured, not in `not_max`, a raw
/// weight above 0 on the channel). The measured frames' maximum normalizes every frame, and a not-measured frame's
/// normalized weight is capped at 1: a sparse frame's stand-in `c` can raise its raw weight above every measured frame's,
/// and it must neither push them under the 5 % floor nor weigh over 1. A channel with no such measured frame, a group with
/// no measured frame and every mode outside the PSF family ([`defers_weight_gate`]) are left as [`compute_weights`] gave them.
fn not_measured_sets_no_maximum(
    out: &mut [FrameWeight],
    inputs: &[WeightInput],
    mode: WeightMode,
    formula: &FormulaWeights,
    not_max: &[bool],
) {
    if !defers_weight_gate(mode) || inputs.iter().all(|i| i.measurement.is_measured()) {
        return;
    }
    let measured: Vec<bool> = inputs.iter().map(|i| i.measurement.is_measured()).collect();
    let weighed = |i: usize| measured[i] && !not_max.get(i).copied().unwrap_or(false) && out[i].missing.is_none();
    if !(0..inputs.len()).any(weighed) {
        return;
    }
    let nch = out.iter().map(|w| w.normalized.len()).max().unwrap_or(0);
    let has_max: Vec<bool> =
        (0..nch).map(|c| (0..inputs.len()).any(|i| weighed(i) && out[i].channels.get(c).copied().unwrap_or(0.0) > 0.0)).collect();
    let alt_not_max: Vec<bool> = not_max.iter().zip(&measured).map(|(&n, &m)| n || !m).collect();
    let alt = compute_weights(inputs, mode, formula, &alt_not_max);
    for (i, (w, a)) in out.iter_mut().zip(&alt).enumerate() {
        for (c, &on) in has_max.iter().enumerate() {
            if on {
                if let (Some(slot), Some(&v)) = (w.normalized.get_mut(c), a.normalized.get(c)) {
                    *slot = if measured[i] { v } else { v.min(1.0) };
                }
            }
        }
        w.normalized_mean = mean(&w.normalized);
    }
}

/// The thresholds that exclude a frame from its group: a weight floor, optional limits on FWHM, eccentricity and star
/// count, and the gross bars on the frame's own Measure (grossly trailed, a second image beside every star, grossly
/// defocused, [`gross_fault`]). A
/// stored config that lacks a field reads its default.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[serde(rename_all = "camelCase", default)]
pub struct SelectionConfig {
    /// Frames below this fraction of the group's maximum weight are excluded.
    pub min_weight_fraction: f64,
    /// Exclude a frame whose mean FWHM over its channels exceeds this, in pixels; `None` = no limit.
    pub max_fwhm_px: Option<f64>,
    /// Exclude a frame whose mean eccentricity over its channels exceeds this (0 = round, towards 1 = elongated);
    /// `None` = no limit.
    pub max_eccentricity: Option<f64>,
    /// Exclude a frame whose lowest per-channel fitted-star count is below this; `None` = no limit.
    pub min_stars: Option<usize>,
    /// Exclude a frame whose mean elongation over its channels exceeds this, in image pixels (the smear: each star's
    /// long-axis FWHM less its short-axis FWHM, the shape voters' median, `ChannelMeasurement::elongation_px`); range
    /// 0.1 to 20 px; `None` = no limit (the default). A stored config without the field reads `None`.
    pub max_elongation_px: Option<f64>,
    /// Exclude a frame whose stars have a second image or a tail beside them that holds more than this share of the light
    /// (`ChannelMeasurement::second_image_light`: the guiding jumped); range 0.01 to 0.5; `None` = no limit (the default).
    /// It is judged with the gross bars ([`GrossFault::SecondImage`]). Analysis calls a frame trailed above 0.06
    /// ([`TRAIL_SECOND_IMAGE`]). Set or not, a frame over that figure is no automatic reference while another frame can be
    /// ([`reference_eligible`]). A stored config without the field reads `None`.
    pub max_second_image_light: Option<f64>,
    /// A frame whose registration failed is dropped from its group. Read by the run orchestration, not by
    /// [`select_frames`] — this stage has no registration outcome to check, so the field is carried here only so a
    /// stored config round-trips.
    pub exclude_on_registration_failure: bool,
    /// The gross trail bar's streak share: a frame of at least [`GROSS_TRAIL_MIN_JUDGED`] judged seeds is grossly
    /// trailed when more than this share of them are streaks (`ChannelMeasurement::streak_share`) and the streaks
    /// cover more than [`Self::streak_cover`] of the field. Range 0.25 to 0.75; default 0.40 (measured on real
    /// frames: a trailed one read 0.465, the usable ones 0.30 at most). `None` = no frame is dropped for its streaks.
    pub max_streak_share: Option<f64>,
    /// The gross trail bar's cover: the share of the field's area (of the 8 × 8 equal cells, all 64 counted) where
    /// the streaks are the majority and not all on one straight line (`ChannelMeasurement::streak_cover`),
    /// so a satellite, a comet's tail or a tree edge (streaks on a line or in a region) does not make a frame
    /// trailed: one line streaks no cell by itself, and it crosses at most 15 cells of the grid, so with a trailed star
    /// or a galaxy beside it in each of them it reads at most 15 / 64 = 0.234 whatever the field's density. Two satellites
    /// streak only the cells they share. Range 0.25 to 0.8 (below 15 / 64 one line can fire the bar); default 0.30
    /// (measured gross trails read 0.34 at least). Read only when [`Self::max_streak_share`] is set.
    pub streak_cover: f64,
    /// The gross defocus bar: a frame whose ring census tested at least [`GROSS_DEFOCUS_MIN_TESTED`] stars is grossly
    /// defocused when more than this share of them are rings (`ChannelMeasurement::rings` of `ring_tested`; the test
    /// is Tokovinin & Heathcote 2006's pupil image). Range 0.3 to 0.9; default 0.5 (measured focus-run donuts read
    /// above it, soft frames 0.50 at most). `None` = the defocus bar is off.
    pub max_ring_share: Option<f64>,
}

impl Default for SelectionConfig {
    fn default() -> Self {
        SelectionConfig {
            min_weight_fraction: 0.05,
            max_fwhm_px: None,
            max_eccentricity: None,
            min_stars: None,
            max_elongation_px: None,
            max_second_image_light: None,
            exclude_on_registration_failure: true,
            max_streak_share: Some(DEFAULT_MAX_STREAK_SHARE),
            streak_cover: DEFAULT_STREAK_COVER,
            max_ring_share: Some(DEFAULT_MAX_RING_SHARE),
        }
    }
}

/// The reason of a frame whose figures were not measured.
pub const NOT_MEASURED: &str = "not measured";

/// The fewest judged seeds the gross trail bar and the second-image bar read (production's trail verdict read at least
/// 100 seeds): a frame with fewer is judged by the other rules alone.
pub const GROSS_TRAIL_MIN_JUDGED: usize = 100;

/// The fewest ring-tested stars the gross defocus bar reads: a frame with fewer is judged by the other rules alone.
pub const GROSS_DEFOCUS_MIN_TESTED: u32 = 10;

/// [`SelectionConfig::max_streak_share`]'s default.
pub const DEFAULT_MAX_STREAK_SHARE: f64 = 0.40;

/// [`SelectionConfig::streak_cover`]'s default.
pub const DEFAULT_STREAK_COVER: f64 = 0.30;

/// [`SelectionConfig::max_ring_share`]'s default.
pub const DEFAULT_MAX_RING_SHARE: f64 = 0.5;

/// The start of every grossly trailed frame's reason ([`GrossFault::reason`]).
pub const TRAILED_REASON_PREFIX: &str = "trailed: ";

/// The start of every grossly defocused frame's reason ([`GrossFault::reason`]).
pub const DEFOCUSED_REASON_PREFIX: &str = "defocused: ";

/// Which gross bar a frame's own Measure fails ([`gross_fault`]), with the facts that fail it. A frame that is not
/// measured (under 10 voters) is a separate fact (`FrameMeasurement::is_measured`): a frame can be both, and a sparse
/// frame (too few judged or tested stars) fails no gross bar.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum GrossFault {
    /// More than [`SelectionConfig::max_streak_share`] of the judged seeds are streaks, over more than
    /// [`SelectionConfig::streak_cover`] of the field.
    Trailed {
        /// The weighted streak share.
        share: f64,
        /// The judged seeds.
        judged: usize,
        /// The streak cover.
        cover: f64,
    },
    /// A second spot or a tail beside every star holds more of the light than
    /// [`SelectionConfig::max_second_image_light`]: the guiding jumped.
    SecondImage {
        /// Its share of the light.
        light: f64,
        /// The bar it is over.
        bar: f64,
    },
    /// More than [`SelectionConfig::max_ring_share`] of the ring-tested stars are rings.
    Defocused {
        /// The ring stars.
        rings: u32,
        /// The testable stars.
        tested: u32,
    },
}

impl GrossFault {
    /// The selection's reason: `trailed: streaks 0.69 of 347 judged stars, over 0.92 of the field`,
    /// `trailed: a second image or a tail beside every star holds 0.16 of the light, above 0.06` or
    /// `defocused: 18 of 30 tested stars are rings` (starting [`TRAILED_REASON_PREFIX`] / [`DEFOCUSED_REASON_PREFIX`]).
    pub fn reason(&self) -> String {
        match *self {
            GrossFault::Trailed { share, judged, cover } => {
                format!("{TRAILED_REASON_PREFIX}streaks {share:.2} of {judged} judged stars, over {cover:.2} of the field")
            }
            GrossFault::SecondImage { light, bar } => {
                let (light, bar) = value_above_bar(light, bar);
                format!("{TRAILED_REASON_PREFIX}a second image or a tail beside every star holds {light} of the light, above {bar}")
            }
            GrossFault::Defocused { rings, tested } => format!("{DEFOCUSED_REASON_PREFIX}{rings} of {tested} tested stars are rings"),
        }
    }
}

/// Whether a selection reason is a gross bar's ([`GrossFault::reason`]).
pub fn is_gross_reason(reason: &str) -> bool {
    reason.starts_with(TRAILED_REASON_PREFIX) || reason.starts_with(DEFOCUSED_REASON_PREFIX)
}

/// The share of the light in a second image or a tail beside every star, when it is over Analysis' own limit
/// (`TRAIL_SECOND_IMAGE`): the guiding jumped. `None` at or under the limit, for a payload without the figure, and for a
/// frame of fewer than [`GROSS_TRAIL_MIN_JUDGED`] judged seeds. `judged` counts the seeds whose fit was tried, not the
/// stars the figure was read from (10 to 200 voters), so the floor says that the field is not a sparse one, where chance
/// neighbours can pass for a second image; it does not count readings. The condition of the reference pick
/// ([`reference_eligible`]), whatever [`SelectionConfig::max_second_image_light`] says.
pub fn second_image_over_limit(m: &FrameMeasurement) -> Option<f64> {
    second_image_over(m, TRAIL_SECOND_IMAGE)
}

/// The second image's share of the light when it is over `bar`, with [`second_image_over_limit`]'s floor of judged seeds.
fn second_image_over(m: &FrameMeasurement, bar: f64) -> Option<f64> {
    second_image_light(m).filter(|&light| light > bar)
}

/// The second image's share of the light, with [`second_image_over_limit`]'s floor of judged seeds.
pub(crate) fn second_image_light(m: &FrameMeasurement) -> Option<f64> {
    let c = m.channels.first()?;
    c.second_image_light.filter(|_| c.judged >= GROSS_TRAIL_MIN_JUDGED)
}

/// The gross bar the frame's own Measure fails under `cfg`: streaks first, then a second image beside every star, then
/// rings; `None` when it fails none, when a bar is off (the second image's is by default), and when the frame
/// has too few judged seeds ([`GROSS_TRAIL_MIN_JUDGED`], both) or ring-tested stars ([`GROSS_DEFOCUS_MIN_TESTED`]) for
/// it. The facts are the frame's one list's, equal on every channel: the first channel's are read. No bar compares a
/// frame with its group.
pub fn gross_fault(m: &FrameMeasurement, cfg: &SelectionConfig) -> Option<GrossFault> {
    let c = m.channels.first()?;
    if let (Some(max), Some(share)) = (cfg.max_streak_share, c.streak_share) {
        if c.judged >= GROSS_TRAIL_MIN_JUDGED && share > max && c.streak_cover > cfg.streak_cover {
            return Some(GrossFault::Trailed { share, judged: c.judged, cover: c.streak_cover });
        }
    }
    if let Some(bar) = cfg.max_second_image_light {
        if let Some(light) = second_image_over(m, bar) {
            return Some(GrossFault::SecondImage { light, bar });
        }
    }
    if let (Some(max), Some(rings), Some(tested)) = (cfg.max_ring_share, c.rings, c.ring_tested) {
        if tested >= GROSS_DEFOCUS_MIN_TESTED && f64::from(rings) > max * f64::from(tested) {
            return Some(GrossFault::Defocused { rings, tested });
        }
    }
    None
}

/// Which rule drops a frame ([`FrameDrop`]): the gross bars, a figure the frame lacks, the four caps (the per-frame
/// rules of [`measurement_drop`]), and the two group rules of the selection ([`selection_drop`]): the weight floor and a
/// missing weight.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[serde(rename_all = "camelCase")]
pub enum DropKind {
    /// The gross trail bar ([`SelectionConfig::max_streak_share`]).
    Trailed,
    /// A second image or a tail beside every star ([`SelectionConfig::max_second_image_light`]).
    SecondImage,
    /// The gross defocus bar ([`SelectionConfig::max_ring_share`]).
    Defocused,
    /// A set cap met a figure the frame lacks (its star list did not measure). Never for the PSF family alone (such a
    /// frame is judged by its weight).
    NotMeasured,
    /// The FWHM cap ([`SelectionConfig::max_fwhm_px`]).
    Fwhm,
    /// The eccentricity cap ([`SelectionConfig::max_eccentricity`]).
    Eccentricity,
    /// The elongation cap ([`SelectionConfig::max_elongation_px`]).
    Elongation,
    /// The star-count floor ([`SelectionConfig::min_stars`]).
    Stars,
    /// The weight floor ([`weight_gate`], [`SelectionConfig::min_weight_fraction`] of the group's best; under the PSF
    /// family at Measure, a weight of zero): the figure is the frame's weight over the group's best, the bar the
    /// fraction. A keep never waives it.
    WeightFloor,
    /// The frame has no weight: its weight input is missing (an exposure or keyword) or none was computed. Neither figure
    /// is set. A keep never waives it.
    NoWeight,
}

/// A frame the selection drops for its own Measure: the rule, the frame's figure, the bar it crossed, and the reason
/// text the selection gives ([`FrameDrop::reason`]). The run and the plan read the same judgement
/// ([`measurement_drop`]), so they cannot diverge.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[serde(rename_all = "camelCase")]
pub struct FrameDrop {
    /// The rule.
    pub kind: DropKind,
    /// The frame's figure the rule read: the streak share, the second image's share of the light, the ring
    /// share (rings over tested), the FWHM in px, the
    /// eccentricity, the elongation in px, the weighted star count; `None` for [`DropKind::NotMeasured`] (the figure is
    /// absent).
    pub value: Option<f64>,
    /// The bar the figure crossed: [`SelectionConfig::max_streak_share`], [`SelectionConfig::max_second_image_light`],
    /// [`SelectionConfig::max_ring_share`], the cap or the floor; the cap's own value for [`DropKind::NotMeasured`] (a set cap met an absent figure).
    pub bar: Option<f64>,
    /// The exact reason text ([`Self::reason`]): it names facts the two figures above do not (the judged seeds and the
    /// cover of a trail, the rings and tested stars of a defocus, the rounded count of a star floor).
    pub text: String,
}

impl FrameDrop {
    /// The selection's reason text for this drop, exactly as `select_frames` gives it.
    pub fn reason(&self) -> String {
        self.text.clone()
    }

    fn of(kind: DropKind, value: Option<f64>, bar: Option<f64>, text: String) -> FrameDrop {
        FrameDrop { kind, value, bar, text }
    }
}

/// The gross bars of the frame's own Measure as a [`FrameDrop`] (trailed first).
fn gross_drop(m: &FrameMeasurement, cfg: &SelectionConfig) -> Option<FrameDrop> {
    Some(match gross_fault(m, cfg)? {
        fault @ GrossFault::Trailed { share, .. } => {
            FrameDrop::of(DropKind::Trailed, Some(share), cfg.max_streak_share, fault.reason())
        }
        fault @ GrossFault::SecondImage { light, bar } => {
            FrameDrop::of(DropKind::SecondImage, Some(light), Some(bar), fault.reason())
        }
        fault @ GrossFault::Defocused { rings, tested } => {
            FrameDrop::of(DropKind::Defocused, Some(f64::from(rings) / f64::from(tested)), cfg.max_ring_share, fault.reason())
        }
    })
}

/// A value above its bar and the bar, as the reason text shows them: two decimals, or as many more as tell the two apart,
/// so a value just above its bar never reads as the bar itself ("1.004 px above 1.000", not "1.00 px above 1.00"). Past
/// six decimals the shortest exact forms are shown, which differ for any two distinct values.
fn value_above_bar(value: f64, bar: f64) -> (String, String) {
    for decimals in 2..=6 {
        let (v, b) = (format!("{value:.decimals$}"), format!("{bar:.decimals$}"));
        if v != b {
            return (v, b);
        }
    }
    (format!("{value}"), format!("{bar}"))
}

/// The reason text of a cap a figure is above: `name`, the value with its `unit` (" px" or ""), "above" and the bar,
/// through [`value_above_bar`]. The one formatter of the FWHM, eccentricity and elongation caps.
fn above_cap(name: &str, unit: &str, value: f64, bar: f64) -> String {
    let (v, b) = value_above_bar(value, bar);
    format!("{name} {v}{unit} above {b}")
}

/// The four caps, in the selection's order (FWHM, eccentricity, elongation, stars). A set cap never passes an absent
/// figure (spec 5.2): the frame is left out as not measured (carrying the cap as the bar).
fn cap_drop(m: &FrameMeasurement, cfg: &SelectionConfig) -> Option<FrameDrop> {
    let not_measured = |bar: f64| FrameDrop::of(DropKind::NotMeasured, None, Some(bar), NOT_MEASURED.to_string());
    if let Some(max) = cfg.max_fwhm_px {
        match m.mean_fwhm_px_measured() {
            None => return Some(not_measured(max)),
            Some(f) if f > max => {
                return Some(FrameDrop::of(DropKind::Fwhm, Some(f), Some(max), above_cap("FWHM", " px", f, max)))
            }
            Some(_) => {}
        }
    }
    if let Some(max) = cfg.max_eccentricity {
        match m.mean_eccentricity_measured() {
            None => return Some(not_measured(max)),
            Some(e) if e > max => {
                return Some(FrameDrop::of(DropKind::Eccentricity, Some(e), Some(max), above_cap("eccentricity", "", e, max)))
            }
            Some(_) => {}
        }
    }
    if let Some(max) = cfg.max_elongation_px {
        match m.mean_elongation_px_measured() {
            None => return Some(not_measured(max)),
            Some(e) if e > max => {
                return Some(FrameDrop::of(DropKind::Elongation, Some(e), Some(max), above_cap("elongation", " px", e, max)))
            }
            Some(_) => {}
        }
    }
    if let Some(min) = cfg.min_stars {
        // The comparison reads the weighted count unrounded (F3 #15); only the count shown is rounded, and a
        // count that rounds up to the minimum is shown with its decimal so the reason does not read as met.
        let s = m.min_stars_weighted();
        if s < min as f64 {
            let shown = m.min_stars();
            let text = if shown >= min { format!("{s:.1} stars below {min}") } else { format!("{shown} stars below {min}") };
            return Some(FrameDrop::of(DropKind::Stars, Some(s), Some(min as f64), text));
        }
    }
    None
}

/// Why the frame's own Measure drops it under `cfg`, `None` when it passes: the per-frame rules of the selection in
/// its order, the gross bars ([`gross_fault`]), then the caps (FWHM, eccentricity, elongation, stars). A frame whose
/// star list did not measure (under [`crate::stacking::measure`]'s ten voters) is not dropped for that under any
/// weight mode (under the PSF family it is judged by its weight, like any frame); only a set cap meets its absent
/// figure and drops it as not measured. It never reads the manual exclusion, a missing weight, the weight gate or a
/// frame the user keeps: the plan reports the drop and marks it kept itself. [`select_frames`] runs these same rules,
/// with the weight gate between the gross bars and the caps.
pub fn measurement_drop(m: &FrameMeasurement, cfg: &SelectionConfig) -> Option<FrameDrop> {
    gross_drop(m, cfg).or_else(|| cap_drop(m, cfg))
}

/// One exclusion reason per frame (`None` = included), checked in this order: manual exclusion, missing weight input,
/// the gross bars ([`gross_fault`], under every weight mode), the weight gate, then the optional FWHM / eccentricity
/// / elongation / star-count filters (frame-level: channel means for FWHM, eccentricity and elongation, the channel
/// minimum for stars). A frame the user keeps ([`WeightInput::kept`]) skips the gross bars and the four filters. The
/// per-frame rules are [`measurement_drop`]'s. `SelectionConfig::exclude_on_registration_failure` is not read here —
/// see its own doc comment. `weights` are [`compute_group_weights`]' under the same `cfg`, so a gross frame set no
/// maximum.
pub fn select_frames(
    inputs: &[WeightInput],
    weights: &[FrameWeight],
    manual_excluded: &[bool],
    cfg: &SelectionConfig,
) -> Vec<Option<String>> {
    select_with(inputs, weights, manual_excluded, cfg, false)
}

/// [`select_frames`] with the weight gate deferred: the PSF-family weights are recomputed on the anchor star set at
/// the end of Register, and the 5 % floor ([`weight_gate`]) is applied to THAT weight, so this early pass refuses a
/// weight of zero only, with its own reason ("weight 0: no PSF signal"). Every other check and reason is
/// [`select_frames`]'s.
pub fn select_frames_deferring_weight_gate(
    inputs: &[WeightInput],
    weights: &[FrameWeight],
    manual_excluded: &[bool],
    cfg: &SelectionConfig,
) -> Vec<Option<String>> {
    select_with(inputs, weights, manual_excluded, cfg, true)
}

fn select_with(
    inputs: &[WeightInput],
    weights: &[FrameWeight],
    manual_excluded: &[bool],
    cfg: &SelectionConfig,
    defers: bool,
) -> Vec<Option<String>> {
    inputs
        .iter()
        .enumerate()
        .map(|(i, inp)| {
            if manual_excluded.get(i).copied().unwrap_or(false) {
                return Some("excluded manually".to_string());
            }
            selection_drop(inp, weights.get(i), cfg, defers).map(|drop| drop.text)
        })
        .collect()
}

/// The selection's verdict on one frame that is not excluded manually, as a [`FrameDrop`]: what [`select_frames`]
/// (`defers_weight_gate` false) or [`select_frames_deferring_weight_gate`] (true) returns for it, rule and figures
/// included; the drop's text is the selection's reason. In order: a missing weight ([`DropKind::NoWeight`]), the
/// gross bars unless kept, the weight gate ([`DropKind::WeightFloor`]; under the deferring selection a weight of zero
/// only), then the four caps unless kept. `w` is the frame's [`compute_group_weights`] entry.
pub fn selection_drop(
    inp: &WeightInput,
    w: Option<&FrameWeight>,
    cfg: &SelectionConfig,
    defers_weight_gate: bool,
) -> Option<FrameDrop> {
    let Some(w) = w else {
        return Some(FrameDrop::of(DropKind::NoWeight, None, None, "no weight computed".to_string()));
    };
    if let Some(m) = &w.missing {
        return Some(FrameDrop::of(DropKind::NoWeight, None, None, m.clone()));
    }
    let m = inp.measurement;
    // A gross frame is dropped under every weight mode, before "not measured", so its reason tells it from a
    // sparse frame (Athenaeum #29). A frame the user keeps waives the gross bars and the caps below.
    if !inp.kept {
        if let Some(drop) = gross_drop(m, cfg) {
            return Some(drop);
        }
    }
    // A frame whose list did not measure (under ten voters) is judged by its weight like any frame (Athenaeum issue #38):
    // a frame with a fitted star has a PSF-family weight, a starless one weighs 0 and leaves at the gate below.
    let gate = if defers_weight_gate { deferred_weight_gate(w, cfg) } else { weight_gate(w, cfg) };
    if let Some(text) = gate {
        return Some(FrameDrop::of(DropKind::WeightFloor, Some(w.normalized_mean), Some(cfg.min_weight_fraction), text));
    }
    if !inp.kept {
        if let Some(drop) = cap_drop(m, cfg) {
            return Some(drop);
        }
    }
    None
}

/// The weight floor of [`select_frames`]: why a frame's normalized weight is below
/// `SelectionConfig::min_weight_fraction` of the group maximum, `None` when it clears the floor. Factored out so the
/// run can apply the same floor, with the same text, to the anchor-compared weight after Register.
pub fn weight_gate(w: &FrameWeight, cfg: &SelectionConfig) -> Option<String> {
    (w.normalized_mean < cfg.min_weight_fraction).then(|| {
        format!(
            "weight {:.3} below {:.2} of the group maximum",
            w.normalized_mean, cfg.min_weight_fraction
        )
    })
}

/// Which frames a pick may choose among: one rule for every pick (the auto registration reference, the two-pass
/// candidates, the LN reference's members, the normalization anchor, the best sub). `admissible` is the pick's own
/// mask (included, covering, clear of the floor, ...); under the PSF family (`psf_family`, [`defers_weight_gate`]) a
/// frame whose star list did not measure (no FWHM: under ten voters) stays admissible only when no measured frame is:
/// where the group has an admissible measured frame, the not-measured ones are filtered out BEFORE the ranking and
/// before a top N is taken, never merely ranked last. Outside the PSF family, and for a group with no admissible
/// measured frame (every frame short of voters), `admissible` is returned as it is. A manual pin is no pick and is
/// not read here.
pub fn pick_eligible(measurements: &[&FrameMeasurement], admissible: &[bool], psf_family: bool) -> Vec<bool> {
    let measured_exists = psf_family
        && measurements.iter().zip(admissible).any(|(m, &a)| a && m.is_measured());
    admissible
        .iter()
        .zip(measurements)
        .map(|(&a, m)| a && (!measured_exists || m.is_measured()))
        .collect()
}

/// Which frames an automatic reference pick may choose among: the one rule of Athenaeum's run and of the CLI's `register`.
/// A frame over the second-image limit ([`second_image_over_limit`]) stays admissible only when every admissible frame
/// is over it, under every weight mode and whether or not the selection drops such frames: the others do not register on
/// such a frame, and its second images raise its weight, so the ranking would choose it. Then the measured preference
/// ([`pick_eligible`]) over what is left. A preference, never an exclusion: a group with an admissible frame keeps one. A
/// reference named by hand is no pick and is not read here; nor are the LN members, the anchor and the best sub, which
/// read [`pick_eligible`] alone.
pub fn reference_eligible(measurements: &[&FrameMeasurement], admissible: &[bool], psf_family: bool) -> Vec<bool> {
    let single: Vec<bool> =
        admissible.iter().zip(measurements).map(|(&a, m)| a && second_image_over_limit(m).is_none()).collect();
    let left = if single.contains(&true) { &single } else { admissible };
    pick_eligible(measurements, left, psf_family)
}

/// The first step of a reference pick's admissible mask that leaves no frame, in the mask's own order: nothing
/// included, then every included frame under the Measure-time weight floor, then no remaining frame with a usable
/// star list. A restriction of the pick itself (a project's WCS tier) comes after these and has its own reason. One
/// text for Athenaeum's run and the CLI's `register`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NoReference {
    /// No frame is included.
    NothingIncluded,
    /// Included frames exist, and every one is under the Measure-time weight floor.
    UnderWeightFloor,
    /// Some included frame is clear of the floor, and none has a usable star list.
    NoUsableList,
}

impl NoReference {
    /// The step that empties `facts`: one `(included, under_floor, usable_list)` triple per frame.
    pub fn first_empty_step(facts: impl IntoIterator<Item = (bool, bool, bool)>) -> NoReference {
        let (mut included, mut clear) = (false, false);
        for (inc, floored, _) in facts {
            included |= inc;
            clear |= inc && !floored;
        }
        if !included {
            NoReference::NothingIncluded
        } else if !clear {
            NoReference::UnderWeightFloor
        } else {
            NoReference::NoUsableList
        }
    }

    /// The reason the run and the CLI tell.
    pub fn reason(self) -> String {
        match self {
            NoReference::NothingIncluded => "no frame is included to pick a reference from".to_string(),
            NoReference::UnderWeightFloor => "no included frame is above the weight floor".to_string(),
            NoReference::NoUsableList => format!(
                "no included frame has a usable star list (at least {} stars after registration's cuts)",
                crate::stacking::register::align::MIN_INLIERS
            ),
        }
    }
}

/// The scale a frame that is no member of the anchor star set is weighed on: per channel, the median over the members
/// of their set weight over their Measure-time weight (raw values), and the members' maximum set weight. Built by
/// [`NotMeasuredScale::of_members`]; read by [`NotMeasuredScale::weigh`].
#[derive(Debug, Clone, PartialEq)]
pub struct NotMeasuredScale {
    /// Per channel: the median over the members of (set weight / Measure-time weight), over the members that have both
    /// above 0; 0 when there is no such member (nothing to judge the frame on).
    pub ratio: Vec<f64>,
    /// Per channel: the members' maximum raw set weight, the divisor of the members' normalized weight.
    pub max: Vec<f64>,
}

impl NotMeasuredScale {
    /// The scale of one group's members: `measure_time[k]` is member `k`'s weight as Measure gave it, `set[k]` its weight
    /// recomputed on the anchor star set ([`compute_group_weights`] over the members, so a gross member weighs 0 and sets
    /// no maximum). Both in the members' order.
    pub fn of_members(measure_time: &[&FrameWeight], set: &[FrameWeight]) -> NotMeasuredScale {
        let nch = set.iter().map(|w| w.channels.len()).max().unwrap_or(0);
        let mut ratio = Vec::with_capacity(nch);
        let mut max = Vec::with_capacity(nch);
        for c in 0..nch {
            let mut r: Vec<f64> = measure_time
                .iter()
                .zip(set)
                .filter_map(|(mt, st)| {
                    let (a, b) = (*mt.channels.get(c)?, *st.channels.get(c)?);
                    (a.is_finite() && b.is_finite() && a > 0.0 && b > 0.0).then(|| b / a)
                })
                .collect();
            r.sort_by(f64::total_cmp);
            ratio.push(match r.len() {
                0 => 0.0,
                n if n % 2 == 1 => r[n / 2],
                n => 0.5 * (r[n / 2 - 1] + r[n / 2]),
            });
            max.push(set.iter().filter_map(|w| w.channels.get(c).copied()).filter(|v| v.is_finite()).fold(0.0f64, f64::max));
        }
        NotMeasuredScale { ratio, max }
    }

    /// The weight of a frame that is no member, from its Measure-time weight: per channel its raw weight times the
    /// members' median ratio, normalized by the members' maximum and capped at 1 (it sets no maximum). A channel with no
    /// ratio or no maximum weighs 0.
    pub fn weigh(&self, measure_time: &FrameWeight) -> FrameWeight {
        let channels: Vec<f64> = measure_time
            .channels
            .iter()
            .enumerate()
            .map(|(c, &raw)| {
                let w = raw * self.ratio.get(c).copied().unwrap_or(0.0);
                if w.is_finite() && w > 0.0 {
                    w
                } else {
                    0.0
                }
            })
            .collect();
        let normalized: Vec<f64> = channels
            .iter()
            .enumerate()
            .map(|(c, &w)| match self.max.get(c) {
                Some(&m) if m > 0.0 => (w / m).min(1.0),
                _ => 0.0,
            })
            .collect();
        FrameWeight { mean: mean(&channels), normalized_mean: mean(&normalized), channels, normalized, missing: None }
    }
}

/// The early gate of [`select_frames_deferring_weight_gate`]: a frame with no weight at all is refused (nothing to
/// reweigh), a frame with a low one is not.
fn deferred_weight_gate(w: &FrameWeight, _cfg: &SelectionConfig) -> Option<String> {
    (w.normalized_mean <= 0.0).then(|| "weight 0: no PSF signal".to_string())
}

/// Whether `mode`'s weight gate is deferred to the end of Register: the PSF family, whose weights are recomputed on
/// the anchor star set. Every other mode is selected as before and its weights are never recomputed; its groups still
/// get the set, for the SNR gain.
pub fn defers_weight_gate(mode: WeightMode) -> bool {
    matches!(mode, WeightMode::PsfSignalWeight | WeightMode::PsfSnr)
}

/// The kernel's rankings ([`best_by_weight`], [`sky_penalized_order`], `pick_ln_anchor`) compare whole star counts,
/// and a frame's count is a weighted sum (a Horvitz-Thompson sum, a real number). This turns the unrounded counts
/// (`FrameMeasurement::min_stars_weighted`) into dense ranks (equal counts share a rank, a higher count has a higher
/// rank), so every comparison and tie-break the kernel makes on the ranks is the comparison of the unrounded values;
/// no count is rounded before it is compared. A count that is shown is rounded where it is shown
/// (`FrameMeasurement::min_stars`).
pub fn star_count_ranks(counts: impl IntoIterator<Item = f64>) -> Vec<usize> {
    let counts: Vec<f64> = counts.into_iter().collect();
    let mut sorted = counts.clone();
    sorted.sort_by(f64::total_cmp);
    sorted.dedup_by(|a, b| a.total_cmp(b).is_eq());
    counts.iter().map(|c| sorted.partition_point(|s| s.total_cmp(c).is_lt())).collect()
}

/// The included frame with the highest normalized mean weight, ties broken by star count (the caller restricts this
/// to one group): the first of [`rank_by_weight`].
pub fn best_by_weight(
    weights: &[FrameWeight],
    included: &[bool],
    star_counts: &[usize],
) -> Option<usize> {
    rank_by_weight(weights, included, star_counts).first().copied()
}

/// The included frames by normalized mean weight, the highest first; ties by star count, the higher first, then by
/// index, the later first (the frame a `max_by` keeps).
pub fn rank_by_weight(weights: &[FrameWeight], included: &[bool], star_counts: &[usize]) -> Vec<usize> {
    let mut ranked: Vec<usize> = (0..weights.len()).filter(|&i| included.get(i).copied().unwrap_or(false)).collect();
    ranked.sort_by(|&a, &b| {
        weights[b]
            .normalized_mean
            .total_cmp(&weights[a].normalized_mean)
            .then(star_counts.get(b).cmp(&star_counts.get(a)))
            .then(b.cmp(&a))
    });
    ranked
}

/// The sky-penalized normalization ranking: the set's reference frame (manual pin or auto [`best_by_weight`]) is the
/// REGISTRATION reference only. Instead, every admissible member (the same `included` gate [`best_by_weight`] applies
/// — the weight-floor/star-count exclusion has already happened upstream in `select_frames`, `included` just carries
/// its verdict) scores
///
/// ```text
/// s_i = weight.normalized_mean / sqrt(sky[i])
/// ```
///
/// where `sky[i]` is the frame's mean per-plane background (mean over
/// `FrameMeasurement.channels[*].median`) — faint-signal SNR scales as
/// `1 / sqrt(background)`, so this both ranks by weight AND penalizes a
/// bright sky. A member whose `sky[i]` is non-finite or `<= 0` is not a
/// candidate at all (dropped from the result, not merely ranked last) —
/// there is no physical background to take a square root of.
///
/// `sky[i]` is floored to `SKY_BACKGROUND_FLOOR_FRACTION` (1%) of the admissible candidates' own median background
/// before the square root — an over-subtracted master dark (a warmer/longer dark, an amp-glow mismatch) can leave a
/// frame's measured background genuinely near zero without the frame's own calibration having failed outright (which
/// is what the `<= 0` drop above already catches); left unfloored, such a frame would win by a landslide and become
/// the anchor AND the whole LN reference, normalizing the master to the one frame whose calibration is suspect. The
/// floor is relative, not absolute, because a real background sits anywhere from ~1e-3 to ~5e-2 in native units
/// depending on the site/target — no single absolute constant would both catch a genuinely broken frame and leave a
/// genuinely dark-sky one alone.
///
/// Returns the admissible candidates' ORIGINAL indices, descending by
/// `s_i`; ties broken by the higher weight, then by star count
/// ([`best_by_weight`]'s own tie-break), then by the higher original
/// index — this last tie-break exists ONLY so a FULL tie (equal score,
/// equal weight, equal star count) matches `best_by_weight`'s own
/// `Iterator::max_by` semantics, which return the LAST of equally maximum
/// elements; without it a stable sort's "first survivor wins" would
/// disagree with `best_by_weight` on that one degenerate case (pinned by
/// `sky_penalized_order_matches_best_by_weight_on_a_full_tie`). On a group
/// whose members share one background (the common case on a single-night
/// set), `s_i` is monotonic in weight, so this order's first element is
/// exactly what [`best_by_weight`] would return — the two rules coincide
/// except when sky varies enough across members to move the ranking (a
/// real single night can drift 20-30% night-to-night with altitude/
/// moonrise, enough to reorder near-ties even without a second night in
/// the mix).
///
/// The caller takes the first element as the group's NORMALIZATION anchor (`GroupInput.reference`,
/// `normalization_reference_frame_id`), and the first `normalization.local.referenceFrames` elements as the LN
/// reference's member list (`stacking::run::run_group_normalization`, in place of ranking by raw weight alone —
/// `stacking::ln::reference:: build_reference` itself is unchanged, it still ranks by weight whatever candidate set
/// it is handed, but the run now hands it this sky-penalized top-N instead of the whole group). An EMPTY result
/// (every member dropped for a non-finite/non-positive background) is the caller's signal to fall back to
/// [`best_by_weight`] — this function itself never fails, an empty `Vec` is a valid, honest answer.
pub fn sky_penalized_order(
    weights: &[FrameWeight],
    included: &[bool],
    star_counts: &[usize],
    sky: &[f64],
) -> Vec<usize> {
    let mut candidates: Vec<usize> = (0..weights.len())
        .filter(|&i| included.get(i).copied().unwrap_or(false))
        .filter(|&i| sky.get(i).is_some_and(|&bg| bg.is_finite() && bg > 0.0))
        .collect();
    if candidates.is_empty() {
        return candidates;
    }
    let median_bg = {
        let mut bgs: Vec<f64> = candidates.iter().map(|&i| sky[i]).collect();
        bgs.sort_by(f64::total_cmp);
        let n = bgs.len();
        if n % 2 == 1 {
            bgs[n / 2]
        } else {
            0.5 * (bgs[n / 2 - 1] + bgs[n / 2])
        }
    };
    let floor = SKY_BACKGROUND_FLOOR_FRACTION * median_bg;
    let score = |i: usize| weights[i].normalized_mean / sky[i].max(floor).sqrt();
    candidates.sort_by(|&a, &b| {
        score(b)
            .total_cmp(&score(a))
            .then_with(|| {
                weights[b]
                    .normalized_mean
                    .total_cmp(&weights[a].normalized_mean)
            })
            .then_with(|| star_counts.get(b).cmp(&star_counts.get(a)))
            .then_with(|| b.cmp(&a))
    });
    candidates
}

/// Fix round 1, Important 2: the floor [`sky_penalized_order`] clamps a
/// candidate's background to, as a fraction of the admissible candidates'
/// own median background — see that function's doc for the rationale.
const SKY_BACKGROUND_FLOOR_FRACTION: f64 = 0.01;

/// Minimum [`reference_coverage`] fraction for a candidate to be admissible as the normalization anchor or an
/// LN-reference member. The threshold was chosen from the estimator's OWN measured values at 6224×4168 (reproducible
/// with [`reference_coverage`] as shipped, a pure rotation about the rectangle's centre) — 1°→1.0, 2°→0.988,
/// 3°→0.980, **4°→0.969 (the first crossing below 0.97)**, 5°→0.957; a 30-px translation dither loses far less,
/// ≈0.995. A rotation this small only clips the four corners' nearest grid cell(s) — the loss is
/// tangential-to-the-boundary near each corner, not radial, so it grows slower than a first guess of "a couple of
/// degrees" suggests; 0.97 is set just past the measured 4° crossing, comfortably below what a real misregistration
/// this filter exists to catch (a different camera angle, a badly failed solve) actually produces.
pub const MIN_REFERENCE_COVERAGE: f64 = 0.97;

/// The fraction of the reference rectangle `[0, ref_w) x [0, ref_h)` a registered frame's own footprint covers: a
/// rotated frame, a frame from a session with another camera angle, or a badly offset one must not become the
/// normalization anchor nor an LN-reference member — normalizing to it (or modelling the LN reference's background on
/// it) would carry its uncovered corners/edges into every other frame.
///
/// Estimated by mapping a 32 x 32 grid of reference-pixel CELL CENTRES
/// (over `[0, ref_w) x [0, ref_h)`) through `map.inverse` (reference pixel
/// → subject pixel) and counting the fraction that lands inside the
/// frame's own native extent `[0, src_w) x [0, src_h)`. Pure/deterministic;
/// the caller compares the result against [`MIN_REFERENCE_COVERAGE`].
pub fn reference_coverage(
    map: &PixelMap,
    src_w: usize,
    src_h: usize,
    ref_w: usize,
    ref_h: usize,
) -> f64 {
    const GRID: usize = 32;
    if ref_w == 0 || ref_h == 0 {
        return 0.0;
    }
    let mut covered = 0usize;
    for gy in 0..GRID {
        let ry = (gy as f64 + 0.5) * ref_h as f64 / GRID as f64;
        for gx in 0..GRID {
            let rx = (gx as f64 + 0.5) * ref_w as f64 / GRID as f64;
            // 1024 probes, and NOT followed by a warp of this frame — a
            // candidate this ranking rejects is never resampled at all.
            // The exact path (ruling R-T4-3a) keeps that from building a
            // half-million-sample displacement grid per candidate.
            let (sx, sy) = map.inverse_exact(rx, ry);
            if sx >= 0.0 && sx < src_w as f64 && sy >= 0.0 && sy < src_h as f64 {
                covered += 1;
            }
        }
    }
    covered as f64 / (GRID * GRID) as f64
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stacking::measure::{MeasureTimings, NoiseSource};

    fn meas(psfsw: &[f64], fwhm: f64, ecc: f64, stars: usize, snrw: f64) -> FrameMeasurement {
        FrameMeasurement {
            width: 10,
            height: 10,
            duration_ms: 0,
            channels: psfsw
                .iter()
                .map(|&w| ChannelMeasurement {
                    stars_detected: stars,
                    stars_fitted: stars as f64,
                    stars_refused: 0,
                    refused_by_reason: Default::default(),
                    stars_unsaturated: stars as f64,
                    beta: Some(4.0),
                    aperture_correction: None,
                    aperture_correction_reported_only: false,
                    aperture_se: None,
                    aperture_stars: None,
                    aperture_correction_group: None,
                    common_tflux: None,
                    common_tmean_flux: None,
                    common_stars: None,
                    fwhm_px: Some(fwhm),
                    eccentricity: Some(ecc),
                    elongation_px: None,
                    tflux: 1.0,
                    tmean_flux: 1.0,
                    mean_flux_rejected: 0,
                    whole: true,
                    m_star: 1.0,
                    n_star: 1.0,
                    list_noise: 0.01,
                    list_m_star: 1.0,
                    noise: 0.01,
                    noise_source: NoiseSource::Mrs,
                    median: 0.1,
                    mad: 0.01,
                    median_mean_dev: 0.012,
                    snr_weight: snrw,
                    noise_scale_low: 0.006,
                    noise_scale_high: 0.006,
                    location: 0.1,
                    scale: 0.01,
                    psf_signal_weight: w,
                    psf_snr: w * 2.0,
                    judged: 0,
                    streak_share: None,
                    streak_cover: 0.0,
                    rings: None,
                    ring_tested: None,
                    second_image_light: None,
                    uncertain_gain_e_per_unit: None,
                    timings: MeasureTimings::default(),
                })
                .collect(),
            gain_e_per_unit: None,
        }
    }
    fn input(m: &FrameMeasurement) -> WeightInput<'_> {
        WeightInput {
            measurement: m,
            exposure_s: Some(120.0),
            keyword_value: None,
            kept: false,
        }
    }

    /// Spec 5.2 (Horvitz-Thompson sums): the ranks keep the order of the unrounded counts; equal counts share a rank.
    #[test]
    fn star_count_ranks_keep_the_order_of_the_unrounded_counts() {
        assert_eq!(star_count_ranks([100.4, 100.2, 100.4, 7.0]), vec![2, 1, 2, 0]);
        assert_eq!(star_count_ranks(std::iter::empty()), Vec::<usize>::new());
        assert_eq!(star_count_ranks([3.0, 3.0]), vec![0, 0], "equal counts tie");
    }

    #[test]
    fn psf_signal_weights_normalize_per_channel_and_average() {
        let ms = [
            meas(&[2.0, 1.0], 3.0, 0.1, 100, 5.0),
            meas(&[1.0, 4.0], 3.0, 0.1, 100, 5.0),
        ];
        let inputs: Vec<WeightInput> = ms.iter().map(input).collect();
        let w = compute_weights(
            &inputs,
            WeightMode::PsfSignalWeight,
            &FormulaWeights::default(),
            &[false, false],
        );
        assert_eq!(w[0].channels, vec![2.0, 1.0]);
        assert_eq!(w[0].normalized, vec![1.0, 0.25]);
        assert_eq!(w[1].normalized, vec![0.5, 1.0]);
        assert!((w[0].mean - 1.5).abs() < 1e-12);
        assert!((w[0].normalized_mean - 0.625).abs() < 1e-12);
        assert!(w.iter().all(|x| x.missing.is_none()));
    }

    #[test]
    fn excluded_frames_do_not_set_the_maximum() {
        let ms = [
            meas(&[10.0], 3.0, 0.1, 100, 5.0),
            meas(&[1.0], 3.0, 0.1, 100, 5.0),
        ];
        let inputs: Vec<_> = ms.iter().map(input).collect();
        let w = compute_weights(
            &inputs,
            WeightMode::PsfSignalWeight,
            &FormulaWeights::default(),
            &[true, false],
        );
        assert_eq!(w[0].normalized, vec![10.0]);
        assert_eq!(w[1].normalized, vec![1.0]);
    }

    #[test]
    fn other_modes() {
        let m = meas(&[2.0], 3.0, 0.1, 100, 5.0);
        let inputs = [
            WeightInput {
                measurement: &m,
                exposure_s: Some(300.0),
                keyword_value: Some(0.7),
                kept: false,
            },
            WeightInput {
                measurement: &m,
                exposure_s: None,
                keyword_value: None,
                kept: false,
            },
        ];
        let f = FormulaWeights::default();
        let none = [false, false];
        let w = compute_weights(&inputs, WeightMode::PsfSnr, &f, &none);
        assert_eq!(w[0].channels, vec![4.0]);
        let w = compute_weights(&inputs, WeightMode::Noise, &f, &none);
        assert!((w[0].channels[0] - (0.006f64 / 0.01).powi(2)).abs() < 1e-12);
        let w = compute_weights(&inputs, WeightMode::Exposure, &f, &none);
        assert_eq!(w[0].channels, vec![300.0]);
        assert_eq!(w[1].channels, vec![0.0]);
        assert_eq!(w[1].missing.as_deref(), Some("no exposure time"));
        assert_eq!(w[0].normalized, vec![1.0]);
        let w = compute_weights(&inputs, WeightMode::Keyword, &f, &none);
        assert_eq!(w[0].channels, vec![0.7]);
        assert_eq!(w[1].missing.as_deref(), Some("no weight keyword value"));
        let w = compute_weights(&inputs, WeightMode::None, &f, &none);
        assert_eq!(w[0].normalized, vec![1.0]);
        assert_eq!(w[1].normalized, vec![1.0]);
    }

    #[test]
    fn formula_mode_ranks_by_the_four_terms() {
        let ms = [
            meas(&[1.0], 2.0, 0.2, 300, 9.0),
            meas(&[1.0], 4.0, 0.2, 100, 1.0),
            meas(&[1.0], 3.0, 0.2, 200, 5.0),
        ];
        let inputs: Vec<_> = ms.iter().map(input).collect();
        let f = FormulaWeights {
            fwhm: 15.0,
            eccentricity: 15.0,
            snr: 20.0,
            stars: 10.0,
            pedestal: 50.0,
        };
        let w = compute_weights(&inputs, WeightMode::Formula, &f, &[false; 3]);
        assert!(
            (w[0].channels[0] - 110.0).abs() < 1e-9,
            "{}",
            w[0].channels[0]
        ); // 15 + 15 + 20 + 10 + 50
        assert!(
            (w[1].channels[0] - 65.0).abs() < 1e-9,
            "{}",
            w[1].channels[0]
        ); // 0 + 15 + 0 + 0 + 50
        assert!(
            (w[2].channels[0] - 87.5).abs() < 1e-9,
            "{}",
            w[2].channels[0]
        ); // 7.5 + 15 + 10 + 5 + 50
        assert_eq!(w[0].normalized, vec![1.0]);
    }

    /// Plan A Task 8 fix wave (review M-3): a channel with no unflagged fit has no FWHM or eccentricity.
    #[test]
    fn a_frame_whose_every_fit_is_flagged_gets_no_fwhm_or_ecc_credit_and_does_not_stretch_the_range(
    ) {
        let mut flagged = meas(&[1.0], 0.0, 0.0, 200, 5.0);
        flagged.channels[0].stars_unsaturated = 0.0;
        let ms = [
            meas(&[1.0], 2.0, 0.2, 300, 5.0),
            meas(&[1.0], 4.0, 0.4, 100, 5.0),
            flagged,
        ];
        let inputs: Vec<_> = ms.iter().map(input).collect();
        let f = FormulaWeights {
            fwhm: 15.0,
            eccentricity: 15.0,
            snr: 0.0,
            stars: 0.0,
            pedestal: 50.0,
        };
        let w = compute_weights(&inputs, WeightMode::Formula, &f, &[false; 3]);
        // the ranges stay [2, 4] px and [0.2, 0.4]: the flagged frame's 0.0 is not a measurement
        assert!(
            (w[0].channels[0] - 80.0).abs() < 1e-9,
            "{}",
            w[0].channels[0]
        ); // 15 + 15 + 50
        assert!(
            (w[1].channels[0] - 50.0).abs() < 1e-9,
            "{}",
            w[1].channels[0]
        ); // 0 + 0 + 50
        assert!(
            (w[2].channels[0] - 50.0).abs() < 1e-9,
            "{}",
            w[2].channels[0]
        ); // no FWHM or ecc credit
    }

    /// Task 11x A1: a frame the star list did not measure (1-9 voters: figures `None`, yet its fits are unsaturated)
    /// gets no FWHM or eccentricity credit and does not stretch the group's range to 0.
    #[test]
    fn a_not_measured_frame_gets_no_fwhm_or_ecc_credit_and_stays_out_of_the_ranges() {
        let mut unmeasured = meas(&[1.0], 0.0, 0.0, 400, 5.0);
        unmeasured.channels[0].fwhm_px = None;
        unmeasured.channels[0].eccentricity = None;
        assert!(unmeasured.channels[0].stars_unsaturated > 0.0);
        let ms = [
            meas(&[1.0], 2.0, 0.2, 300, 5.0),
            meas(&[1.0], 4.0, 0.4, 100, 5.0),
            unmeasured,
        ];
        let inputs: Vec<_> = ms.iter().map(input).collect();
        let f = FormulaWeights {
            fwhm: 15.0,
            eccentricity: 15.0,
            snr: 0.0,
            stars: 0.0,
            pedestal: 50.0,
        };
        let w = compute_weights(&inputs, WeightMode::Formula, &f, &[false; 3]);
        assert!((w[0].channels[0] - 80.0).abs() < 1e-9, "{}", w[0].channels[0]);
        assert!((w[1].channels[0] - 50.0).abs() < 1e-9, "{}", w[1].channels[0]);
        assert!((w[2].channels[0] - 50.0).abs() < 1e-9, "{}", w[2].channels[0]);
    }

    /// Task 13 (spec 5.2, path 1): a frame the star list did not measure is not PSF-measured, though it has unsaturated
    /// fits; either figure absent is enough.
    #[test]
    fn a_not_measured_frame_is_not_psf_measured() {
        let mut m = meas(&[1.0], 3.0, 0.1, 100, 5.0);
        assert!(psf_measured(&m.channels[0]));
        m.channels[0].fwhm_px = None;
        m.channels[0].eccentricity = None;
        assert!(m.channels[0].stars_unsaturated > 0.0, "it has fits; the test is the figures");
        assert!(!psf_measured(&m.channels[0]));
        let mut half = meas(&[1.0], 3.0, 0.1, 100, 5.0);
        half.channels[0].eccentricity = None;
        assert!(!psf_measured(&half.channels[0]), "one figure alone is not a measured frame");
        assert!(!m.is_measured(), "the frame's measured state is its FWHM");
        assert!(half.is_measured(), "the measured state is the FWHM alone");
        assert!(meas(&[1.0, 1.0, 1.0], 3.0, 0.1, 100, 5.0).is_measured());
        assert!(!FrameMeasurement { channels: Vec::new(), ..meas(&[1.0], 3.0, 0.1, 100, 5.0) }.is_measured());
    }

    /// Task 13 (spec 5.2, path 3): a cap that is set never passes an absent figure; the frame is left out with the reason
    /// "not measured", by `select_frames` and by the deferring selection alike. With no cap set `select_frames` keeps it.
    #[test]
    fn a_set_fwhm_cap_never_passes_an_absent_figure() {
        let mut no_fwhm = meas(&[1.0], 3.0, 0.1, 100, 5.0);
        no_fwhm.channels[0].fwhm_px = None;
        no_fwhm.channels[0].eccentricity = None;
        let mut no_ecc = meas(&[1.0], 3.0, 0.1, 100, 5.0);
        no_ecc.channels[0].eccentricity = None;
        let ms = [meas(&[1.0], 3.0, 0.1, 100, 5.0), no_fwhm, no_ecc];
        let inputs: Vec<_> = ms.iter().map(input).collect();
        let w = compute_weights(&inputs, WeightMode::PsfSignalWeight, &FormulaWeights::default(), &[false; 3]);
        let fwhm_cap = SelectionConfig { max_fwhm_px: Some(4.0), ..Default::default() };
        for r in [
            select_frames(&inputs, &w, &[false; 3], &fwhm_cap),
            select_frames_deferring_weight_gate(&inputs, &w, &[false; 3], &fwhm_cap),
        ] {
            assert_eq!(r[0], None);
            assert_eq!(r[1].as_deref(), Some("not measured"));
            assert_eq!(r[2], None, "its FWHM is there and under the cap; only the eccentricity cap reads the other figure");
        }
        let ecc_cap = SelectionConfig { max_eccentricity: Some(0.5), ..Default::default() };
        let r = select_frames(&inputs, &w, &[false; 3], &ecc_cap);
        assert_eq!(r[0], None);
        assert_eq!(r[1].as_deref(), Some("not measured"));
        assert_eq!(r[2].as_deref(), Some("not measured"));
        // No cap set: the frame is not refused for its figures (a frame under 10 voters fails the weights anyway).
        let plain = select_frames(&inputs, &w, &[false; 3], &SelectionConfig::default());
        assert!(plain.iter().all(Option::is_none), "{plain:?}");
    }

    /// Athenaeum issue #38 (replaces Task 13's refusal): under the PSF family a frame whose star list did not measure
    /// (under ten voters) stays in the selection and is judged by its weight like any frame. With a fitted star it has a
    /// positive PSF-family weight and is selected (the 5 % floor judges it after Register); one with no fitted star weighs
    /// 0 and leaves as "weight 0: no PSF signal"; a set cap still never passes its absent figure.
    #[test]
    fn a_not_measured_frame_is_judged_by_its_weight_under_the_psf_family() {
        let unmeasured = |w: f64| {
            let mut m = meas(&[w], 3.0, 0.1, 100, 5.0);
            m.channels[0].fwhm_px = None;
            m.channels[0].eccentricity = None;
            m
        };
        let sparse = unmeasured(0.4);
        let mut starless = unmeasured(0.0);
        starless.channels[0].stars_fitted = 0.0;
        let ms = [meas(&[1.0], 3.0, 0.1, 100, 5.0), sparse, starless];
        let inputs: Vec<_> = ms.iter().map(input).collect();
        let w = compute_group_weights(&inputs, WeightMode::PsfSignalWeight, &FormulaWeights::default(), &[false; 3], &SelectionConfig::default());
        assert!(w[1].normalized_mean > 0.0, "the sparse frame has a weight");
        let r = select_frames_deferring_weight_gate(&inputs, &w, &[false; 3], &SelectionConfig::default());
        assert_eq!(r[0], None);
        assert_eq!(r[1], None, "a not-measured frame with a PSF signal is selected and weighed");
        assert_eq!(r[2].as_deref(), Some("weight 0: no PSF signal"), "a starless frame leaves by its weight");
        let drop = selection_drop(&inputs[2], Some(&w[2]), &SelectionConfig::default(), true).unwrap();
        assert_eq!(drop.kind, DropKind::WeightFloor);
        // the measurement's own judgement never drops it for being not measured
        assert_eq!(measurement_drop(&ms[1], &SelectionConfig::default()), None);
        // a set cap still never passes the absent figure
        let cap = SelectionConfig { max_fwhm_px: Some(4.0), ..Default::default() };
        let r = select_frames_deferring_weight_gate(&inputs, &w, &[false; 3], &cap);
        assert_eq!(r[1].as_deref(), Some(NOT_MEASURED));
        let drop = selection_drop(&inputs[1], Some(&w[1]), &cap, true).unwrap();
        assert_eq!((drop.kind, drop.value, drop.bar), (DropKind::NotMeasured, None, Some(4.0)));
    }

    /// Task 13 / 13x (F3 #15): the star-count minimum reads the weighted count (a Horvitz-Thompson sum under the star
    /// limit) as it is; only the count a reason shows is rounded.
    #[test]
    fn min_stars_reads_the_unrounded_weighted_count() {
        let mut m = meas(&[1.0, 1.0], 3.0, 0.1, 100, 5.0);
        m.channels[0].stars_fitted = 1500.6;
        m.channels[1].stars_fitted = 1700.2;
        assert_eq!(m.min_stars(), 1501);
        assert_eq!(m.min_stars_weighted().to_bits(), 1500.6f64.to_bits());
        let inputs = [input(&m)];
        let w = compute_weights(&inputs, WeightMode::PsfSignalWeight, &FormulaWeights::default(), &[false]);
        // 1500.6 is below 1501, though it rounds to it.
        let cfg = SelectionConfig { min_stars: Some(1501), ..Default::default() };
        assert_eq!(select_frames(&inputs, &w, &[false], &cfg)[0].as_deref(), Some("1500.6 stars below 1501"));
        let cfg = SelectionConfig { min_stars: Some(1500), ..Default::default() };
        assert_eq!(select_frames(&inputs, &w, &[false], &cfg)[0], None);
        let cfg = SelectionConfig { min_stars: Some(1502), ..Default::default() };
        assert_eq!(select_frames(&inputs, &w, &[false], &cfg)[0].as_deref(), Some("1501 stars below 1502"));
    }

    /// `m` with its one list's gross facts (Athenaeum #29) on every channel.
    fn with_facts(mut m: FrameMeasurement, judged: usize, share: f64, cover: f64, rings: u32, tested: u32) -> FrameMeasurement {
        for c in &mut m.channels {
            (c.judged, c.streak_share, c.streak_cover, c.rings, c.ring_tested) = (judged, Some(share), cover, Some(rings), Some(tested));
        }
        m
    }

    /// Athenaeum #29: a grossly trailed and a grossly defocused frame are dropped under the PSF family and under Noise
    /// weights, with their reasons; a frame under both bars, a satellite (many streaks on few cells) and a frame at exactly
    /// half rings are kept.
    #[test]
    fn gross_frames_are_dropped_under_every_weight_mode_with_their_reasons() {
        let ok = |w: f64| meas(&[w], 3.0, 0.1, 400, 5.0);
        let ms = [
            with_facts(ok(1.0), 347, 0.02, 0.0, 0, 30),
            with_facts(ok(0.9), 347, 0.694, 0.92, 0, 30),
            with_facts(ok(0.9), 300, 0.05, 0.0, 18, 30),
            with_facts(ok(0.9), 347, 0.39, 0.92, 15, 30),
            with_facts(ok(0.9), 347, 0.69, 0.22, 0, 30),
        ];
        let inputs: Vec<_> = ms.iter().map(input).collect();
        let cfg = SelectionConfig::default();
        for mode in [WeightMode::PsfSignalWeight, WeightMode::PsfSnr, WeightMode::Noise, WeightMode::Exposure] {
            let w = compute_weights(&inputs, mode, &FormulaWeights::default(), &[false; 5]);
            let r = if defers_weight_gate(mode) {
                select_frames_deferring_weight_gate(&inputs, &w, &[false; 5], &cfg)
            } else {
                select_frames(&inputs, &w, &[false; 5], &cfg)
            };
            assert_eq!(r[0], None, "{mode:?}");
            assert_eq!(r[1].as_deref(), Some("trailed: streaks 0.69 of 347 judged stars, over 0.92 of the field"), "{mode:?}");
            assert_eq!(r[2].as_deref(), Some("defocused: 18 of 30 tested stars are rings"), "{mode:?}");
            assert_eq!(r[3], None, "{mode:?}: under the streak bar, and half rings is not over half");
            assert_eq!(r[4], None, "{mode:?}: the streaks cover too little of the field");
            assert!(is_gross_reason(r[1].as_deref().unwrap()) && is_gross_reason(r[2].as_deref().unwrap()));
        }
        assert!(!is_gross_reason(NOT_MEASURED));
        assert_eq!(gross_fault(&ms[1], &cfg), Some(GrossFault::Trailed { share: 0.694, judged: 347, cover: 0.92 }));
        assert_eq!(gross_fault(&ms[2], &cfg), Some(GrossFault::Defocused { rings: 18, tested: 30 }));
        // a frame failing both is trailed first
        let both = with_facts(ok(0.9), 347, 0.694, 0.92, 18, 30);
        assert!(matches!(gross_fault(&both, &cfg), Some(GrossFault::Trailed { .. })));
    }

    /// `m` with the light of a second image beside its stars (Athenaeum #161) on every channel.
    fn with_second_image(mut m: FrameMeasurement, light: Option<f64>) -> FrameMeasurement {
        m.channels.iter_mut().for_each(|c| c.second_image_light = light);
        m
    }

    /// Athenaeum #161: a frame over the second-image limit is a reference candidate only when every admissible frame is,
    /// in and out of the PSF family; a frame that is not admissible, an old payload and a sparse field change nothing, and
    /// the measured preference reads what is left.
    #[test]
    fn a_second_image_is_no_reference_while_another_candidate_exists() {
        let ok = || with_facts(meas(&[1.0], 3.0, 0.1, 400, 5.0), 347, 0.02, 0.0, 0, 30);
        let over = || with_second_image(ok(), Some(0.162));
        let at = with_second_image(ok(), Some(TRAIL_SECOND_IMAGE));
        let mut sparse = over();
        sparse.channels[0].judged = GROSS_TRAIL_MIN_JUDGED - 1;
        let mut unmeasured = ok();
        unmeasured.channels[0].fwhm_px = None;
        let (o, k) = (over(), ok());
        for psf in [true, false] {
            assert_eq!(reference_eligible(&[&o, &k, &at, &sparse], &[true; 4], psf), [false, true, true, true]);
            assert_eq!(reference_eligible(&[&o, &o], &[true; 2], psf), [true; 2], "every frame is over the limit");
            assert_eq!(reference_eligible(&[&o, &k], &[true, false], psf), [true, false], "the other cannot serve");
            assert_eq!(reference_eligible(&[&o, &unmeasured], &[true; 2], psf), [false, true], "another candidate exists");
            assert_eq!(reference_eligible(&[&o, &k], &[false; 2], psf), [false; 2]);
        }
        assert_eq!(reference_eligible(&[&o, &k, &unmeasured], &[true; 3], true), [false, true, false]);
        assert_eq!(pick_eligible(&[&o, &k], &[true; 2], true), [true; 2], "the other picks do not read the limit");
        assert_eq!(second_image_over_limit(&o), Some(0.162));
    }

    /// Athenaeum #161: a frame whose guiding jumped stays in by default. With the bar set it is dropped over it, never at it,
    /// under every weight mode, with its own reason and figures, and sets no maximum, though its raw weight is the group's
    /// largest (the second images count as stars). The trail bar's `None` changes nothing; a keep waives it.
    #[test]
    fn a_second_image_drops_the_frame_only_over_a_bar_that_is_set() {
        let ok = |w: f64| with_facts(meas(&[w], 3.0, 0.1, 400, 5.0), 347, 0.02, 0.0, 0, 30);
        let ms = [
            ok(1.0),
            with_second_image(ok(100.0), Some(0.162)),
            with_second_image(ok(0.9), Some(TRAIL_SECOND_IMAGE)),
            with_second_image(ok(0.9), Some(0.002)),
        ];
        let inputs: Vec<_> = ms.iter().map(input).collect();
        let default = SelectionConfig::default();
        assert_eq!(default.max_second_image_light, None);
        assert_eq!(ms.iter().map(|m| measurement_drop(m, &default)).collect::<Vec<_>>(), vec![None; 4], "off by default");
        let w = compute_group_weights(&inputs, WeightMode::PsfSignalWeight, &FormulaWeights::default(), &[false; 4], &default);
        assert_eq!(select_frames_deferring_weight_gate(&inputs, &w, &[false; 4], &default), vec![None; 4]);
        let cfg = SelectionConfig { max_second_image_light: Some(TRAIL_SECOND_IMAGE), ..default };
        for mode in [WeightMode::PsfSignalWeight, WeightMode::PsfSnr, WeightMode::Noise, WeightMode::None] {
            let w = compute_group_weights(&inputs, mode, &FormulaWeights::default(), &[false; 4], &cfg);
            assert_eq!((w[0].normalized_mean, w[1].normalized_mean), (1.0, 0.0), "{mode:?}");
            let r = select_with(&inputs, &w, &[false; 4], &cfg, defers_weight_gate(mode));
            let text = "trailed: a second image or a tail beside every star holds 0.16 of the light, above 0.06";
            assert_eq!(r, vec![None, Some(text.to_string()), None, None], "{mode:?}");
            assert!(is_gross_reason(text));
        }
        let drop = measurement_drop(&ms[1], &cfg).unwrap();
        assert_eq!((drop.kind, drop.value, drop.bar), (DropKind::SecondImage, Some(0.162), Some(TRAIL_SECOND_IMAGE)));
        // the bar is the user's: a lower one drops the frame at 0.06, a higher one keeps the frame at 0.162
        let at = |bar: f64| SelectionConfig { max_second_image_light: Some(bar), ..default };
        let drop = measurement_drop(&ms[2], &at(0.05)).unwrap();
        assert_eq!((drop.value, drop.bar), (Some(TRAIL_SECOND_IMAGE), Some(0.05)));
        assert_eq!(measurement_drop(&ms[1], &at(0.2)), None);
        // just over the limit the two figures still read apart
        let near = measurement_drop(&with_second_image(ok(1.0), Some(0.0604)), &cfg).unwrap();
        assert!(near.text.ends_with("holds 0.0604 of the light, above 0.0600"), "{}", near.text);
        // streaks are told first, a second image before rings
        let mut both = with_second_image(with_facts(ok(1.0), 347, 0.694, 0.92, 18, 30), Some(0.4));
        assert!(matches!(gross_fault(&both, &cfg), Some(GrossFault::Trailed { .. })));
        both.channels[0].streak_share = Some(0.1);
        assert_eq!(gross_fault(&both, &cfg), Some(GrossFault::SecondImage { light: 0.4, bar: TRAIL_SECOND_IMAGE }));
        // too few stars to tell a second image from chance neighbours: the trail bar's floor
        let mut sparse = ms[1].clone();
        sparse.channels[0].judged = GROSS_TRAIL_MIN_JUDGED - 1;
        assert_eq!(gross_fault(&sparse, &cfg), None);
        // the trail bar's switch is not this one's; waived by a keep
        let no_streaks = SelectionConfig { max_streak_share: None, ..cfg };
        assert!(matches!(gross_fault(&ms[1], &no_streaks), Some(GrossFault::SecondImage { .. })));
        let keep = [input(&ms[0]), WeightInput { kept: true, ..input(&ms[1]) }];
        let w = compute_group_weights(&keep, WeightMode::PsfSignalWeight, &FormulaWeights::default(), &[false; 2], &cfg);
        assert_eq!(select_frames_deferring_weight_gate(&keep, &w, &[false; 2], &cfg), vec![None; 2]);
        // a payload written before the figure reads none and fails no bar; a frame without one writes no key
        let mut v = serde_json::to_value(&ms[1].channels[0]).unwrap();
        assert_eq!(v.as_object_mut().unwrap().remove("secondImageLight"), Some(serde_json::json!(0.162)));
        let old: ChannelMeasurement = serde_json::from_value(v).unwrap();
        assert_eq!(old.second_image_light, None);
        assert_eq!(gross_fault(&FrameMeasurement { channels: vec![old], ..ms[1].clone() }, &cfg), None);
        assert!(!serde_json::to_string(&ms[0].channels[0]).unwrap().contains("secondImageLight"));
    }

    /// Athenaeum #29: a gross frame's reason comes before "not measured", so a gross verdict is told from a sparse frame;
    /// a frame with too few judged or tested stars fails no gross bar and is judged by the existing rules alone.
    #[test]
    fn a_sparse_frame_fails_no_gross_bar_and_a_gross_one_is_told_from_it() {
        let unmeasured = |m: FrameMeasurement| {
            let mut m = m;
            for c in &mut m.channels {
                (c.fwhm_px, c.eccentricity) = (None, None);
            }
            m
        };
        let ok = |w: f64| meas(&[w], 3.0, 0.1, 400, 5.0);
        let ms = [
            ok(1.0),
            with_facts(ok(0.9), 99, 0.9, 1.0, 0, 30),
            with_facts(ok(0.9), 347, 0.0, 0.0, 9, 9),
            unmeasured(with_facts(ok(0.9), 99, 0.9, 1.0, 9, 9)),
            unmeasured(with_facts(ok(0.9), 800, 0.78, 0.98, 0, 0)),
        ];
        let inputs: Vec<_> = ms.iter().map(input).collect();
        let w = compute_weights(&inputs, WeightMode::PsfSignalWeight, &FormulaWeights::default(), &[false; 5]);
        let r = select_frames_deferring_weight_gate(&inputs, &w, &[false; 5], &SelectionConfig::default());
        assert_eq!(r[0], None);
        assert_eq!(r[1], None, "99 judged seeds: no trail bar");
        assert_eq!(r[2], None, "9 tested stars: no defocus bar");
        assert_eq!(r[3], None, "sparse: judged by its weight, not dropped for being not measured (issue #38)");
        assert_eq!(r[4].as_deref(), Some("trailed: streaks 0.78 of 800 judged stars, over 0.98 of the field"), "gross, and not measured too");
        for m in &ms[1..4] {
            assert_eq!(gross_fault(m, &SelectionConfig::default()), None);
        }
        // an old payload (no facts) fails no gross bar
        assert_eq!(gross_fault(&ok(1.0), &SelectionConfig::default()), None);
        assert_eq!(gross_fault(&FrameMeasurement { channels: Vec::new(), ..ok(1.0) }, &SelectionConfig::default()), None);
    }

    /// Athenaeum #29: `None` switches a bar off; a cover bar of its own moves the trail bar.
    #[test]
    fn none_switches_a_gross_bar_off() {
        let trailed = with_facts(meas(&[1.0], 3.0, 0.1, 400, 5.0), 347, 0.694, 0.92, 18, 30);
        let off = SelectionConfig { max_streak_share: None, ..Default::default() };
        assert_eq!(gross_fault(&trailed, &off), Some(GrossFault::Defocused { rings: 18, tested: 30 }));
        let both_off = SelectionConfig { max_streak_share: None, max_ring_share: None, ..Default::default() };
        assert_eq!(gross_fault(&trailed, &both_off), None);
        let inputs = [input(&trailed)];
        let w = compute_weights(&inputs, WeightMode::Noise, &FormulaWeights::default(), &[false]);
        assert_eq!(select_frames(&inputs, &w, &[false], &both_off), vec![None]);
        let strict_cover = SelectionConfig { streak_cover: 0.95, max_ring_share: None, ..Default::default() };
        assert_eq!(gross_fault(&trailed, &strict_cover), None);
        let loose = SelectionConfig { max_streak_share: Some(0.25), streak_cover: 0.2, ..Default::default() };
        let mild = with_facts(meas(&[1.0], 3.0, 0.1, 400, 5.0), 347, 0.30, 0.25, 0, 30);
        assert!(matches!(gross_fault(&mild, &loose), Some(GrossFault::Trailed { .. })));
        assert_eq!(gross_fault(&mild, &SelectionConfig::default()), None);
    }

    /// Athenaeum #29: a gross frame whose raw weight is the group's largest sets no maximum, under every weight mode, so a
    /// healthy frame is not pushed under the 5 % floor by it; the gross frame weighs 0 and is dropped by its gross reason.
    /// The same frames through `compute_weights` alone floor the healthy one (the premise). A bar switched off makes the
    /// frame an ordinary one again: it sets the maximum.
    #[test]
    fn a_gross_frame_sets_no_maximum_and_never_floors_a_healthy_one() {
        let ok = |w: f64| meas(&[w], 3.0, 0.1, 400, 5.0);
        let mut ms = [
            with_facts(ok(4.0), 347, 0.02, 0.0, 0, 30),
            with_facts(ok(1.0), 347, 0.02, 0.0, 0, 30),
            with_facts(ok(100.0), 347, 0.694, 0.92, 0, 30),
        ];
        // Noise weights: (scale / noise)^2, the trailed frame's largest by far.
        for (m, noise) in ms.iter_mut().zip([0.005, 0.01, 0.0005]) {
            m.channels[0].noise = noise;
        }
        let inputs: Vec<_> = ms.iter().map(input).collect();
        let cfg = SelectionConfig::default();
        for mode in [WeightMode::PsfSignalWeight, WeightMode::PsfSnr, WeightMode::Noise, WeightMode::Formula] {
            let plain = compute_weights(&inputs, mode, &FormulaWeights::default(), &[false; 3]);
            if mode != WeightMode::Formula {
                assert!(weight_gate(&plain[1], &cfg).is_some(), "{mode:?}: premise, the trailed frame floors frame 1");
            }
            let w = compute_group_weights(&inputs, mode, &FormulaWeights::default(), &[false; 3], &cfg);
            assert_eq!(w[0].normalized_mean, 1.0, "{mode:?}: the healthy maximum");
            assert!(weight_gate(&w[1], &cfg).is_none(), "{mode:?}: frame 1 clears the floor");
            assert_eq!((w[2].mean, w[2].normalized_mean), (0.0, 0.0), "{mode:?}: the gross frame weighs 0");
            assert!(w[2].channels.iter().chain(&w[2].normalized).all(|&v| v == 0.0), "{mode:?}");
            let r = if defers_weight_gate(mode) {
                select_frames_deferring_weight_gate(&inputs, &w, &[false; 3], &cfg)
            } else {
                select_frames(&inputs, &w, &[false; 3], &cfg)
            };
            assert_eq!((r[0].as_deref(), r[1].as_deref()), (None, None), "{mode:?}");
            assert!(r[2].as_deref().is_some_and(is_gross_reason), "{mode:?}: {:?}", r[2]);
        }
        // the caller's exclusions still hold beside the gross bars
        let w = compute_group_weights(&inputs, WeightMode::Noise, &FormulaWeights::default(), &[true, false, false], &cfg);
        assert_eq!(w[1].normalized_mean, 1.0, "frame 0 excluded, frame 2 gross: frame 1 is the maximum");
        // with the trail bar off the frame is an ordinary one and sets the maximum
        let off = SelectionConfig { max_streak_share: None, ..cfg };
        let w = compute_group_weights(&inputs, WeightMode::Noise, &FormulaWeights::default(), &[false; 3], &off);
        assert_eq!(w[2].normalized_mean, 1.0);
        assert!(weight_gate(&w[1], &off).is_some());
    }

    /// Athenaeum #29: a stored selection written before the gross bars reads their defaults; a stored `null` is off. An
    /// old channel payload reads no facts.
    #[test]
    fn a_stored_selection_without_the_gross_fields_reads_the_defaults() {
        let old = r#"{"minWeightFraction":0.1,"maxFwhmPx":null,"maxEccentricity":null,"minStars":null,"excludeOnRegistrationFailure":true}"#;
        let cfg: SelectionConfig = serde_json::from_str(old).unwrap();
        assert_eq!(cfg, SelectionConfig { min_weight_fraction: 0.1, ..Default::default() });
        assert_eq!((cfg.max_streak_share, cfg.streak_cover, cfg.max_ring_share), (Some(0.40), 0.30, Some(0.5)));
        let off: SelectionConfig = serde_json::from_str(r#"{"maxStreakShare":null,"maxRingShare":null}"#).unwrap();
        assert_eq!((off.max_streak_share, off.max_ring_share), (None, None));
        let text = serde_json::to_string(&SelectionConfig::default()).unwrap();
        assert!(text.contains(r#""maxStreakShare":0.4"#) && text.contains(r#""streakCover":0.3"#) && text.contains(r#""maxRingShare":0.5"#), "{text}");
        assert_eq!(serde_json::from_str::<SelectionConfig>(&text).unwrap(), SelectionConfig::default());
        // a channel payload written before the facts
        let mut v = serde_json::to_value(&meas(&[1.0], 3.0, 0.1, 400, 5.0).channels[0]).unwrap();
        for k in ["judged", "streakShare", "streakCover", "rings", "ringTested"] {
            assert!(v.as_object_mut().unwrap().remove(k).is_some(), "{k} is serialized");
        }
        let c: ChannelMeasurement = serde_json::from_value(v).unwrap();
        assert_eq!((c.judged, c.streak_share, c.streak_cover, c.rings, c.ring_tested), (0, None, 0.0, None, None));
    }

    /// `m` with the frame's elongation, in px, on every channel.
    fn with_elongation(mut m: FrameMeasurement, px: Option<f64>) -> FrameMeasurement {
        for c in &mut m.channels {
            c.elongation_px = px;
        }
        m
    }

    /// Athenaeum #29 part 3 (Codex r5 P3): a cap's reason text tells a value just above its bar from the bar, for the
    /// FWHM, eccentricity and elongation caps alike; a value two decimals tell apart reads as before.
    #[test]
    fn a_value_just_above_its_cap_never_reads_as_the_cap() {
        assert_eq!(value_above_bar(1.5, 1.25), ("1.50".to_string(), "1.25".to_string()));
        assert_eq!(value_above_bar(1.004, 1.0), ("1.004".to_string(), "1.000".to_string()));
        assert_eq!(value_above_bar(0.880_000_4, 0.88), ("0.8800004".to_string(), "0.88".to_string()));
        let (v, b) = value_above_bar(1.0 + f64::EPSILON, 1.0);
        assert_ne!(v, b, "any two distinct values read apart");
        let base = meas(&[1.0], 3.0, 0.1, 400, 5.0);
        let elongated = with_elongation(base.clone(), Some(1.004));
        let cfg = SelectionConfig { max_elongation_px: Some(1.0), ..Default::default() };
        assert_eq!(measurement_drop(&elongated, &cfg).unwrap().reason(), "elongation 1.004 px above 1.000");
        let fwhm = meas(&[1.0], 4.003, 0.1, 400, 5.0);
        let cfg = SelectionConfig { max_fwhm_px: Some(4.0), ..Default::default() };
        assert_eq!(measurement_drop(&fwhm, &cfg).unwrap().reason(), "FWHM 4.003 px above 4.000");
        let ecc = meas(&[1.0], 3.0, 0.7004, 400, 5.0);
        let cfg = SelectionConfig { max_eccentricity: Some(0.7), ..Default::default() };
        assert_eq!(measurement_drop(&ecc, &cfg).unwrap().reason(), "eccentricity 0.7004 above 0.7000");
    }

    /// Athenaeum #29 part 2: the elongation cap drops over its bar and passes at it; an absent figure under a set cap reads
    /// "not measured"; the cap is off by default.
    #[test]
    fn the_elongation_cap_drops_passes_and_reads_an_absent_figure_as_not_measured() {
        let ok = |px: Option<f64>| with_elongation(meas(&[1.0], 3.0, 0.1, 400, 5.0), px);
        let ms = [ok(Some(0.8)), ok(Some(1.5)), ok(Some(1.25)), ok(None)];
        let inputs: Vec<_> = ms.iter().map(input).collect();
        let w = compute_weights(&inputs, WeightMode::Noise, &FormulaWeights::default(), &[false; 4]);
        let cfg = SelectionConfig { max_elongation_px: Some(1.25), ..Default::default() };
        let r = select_frames(&inputs, &w, &[false; 4], &cfg);
        assert_eq!(r[0], None);
        assert_eq!(r[1].as_deref(), Some("elongation 1.50 px above 1.25"));
        assert_eq!(r[2], None, "at the bar passes");
        assert_eq!(r[3].as_deref(), Some(NOT_MEASURED));
        let drop = measurement_drop(&ms[1], &cfg).unwrap();
        assert_eq!((drop.kind, drop.value, drop.bar), (DropKind::Elongation, Some(1.5), Some(1.25)));
        let drop = measurement_drop(&ms[3], &cfg).unwrap();
        assert_eq!((drop.kind, drop.value, drop.bar), (DropKind::NotMeasured, None, Some(1.25)));
        // off by default: nothing is dropped for it, an absent figure included
        let r = select_frames(&inputs, &w, &[false; 4], &SelectionConfig::default());
        assert_eq!(r, vec![None; 4]);
        assert_eq!(SelectionConfig::default().max_elongation_px, None);
        // the frame's mean over its channels is what the cap reads
        let mut two = with_elongation(meas(&[1.0, 1.0], 3.0, 0.1, 400, 5.0), Some(1.0));
        two.channels[1].elongation_px = Some(2.0);
        assert_eq!(two.mean_elongation_px_measured(), Some(1.5));
    }

    /// Athenaeum #29 part 2: a frame the user keeps waives the gross bars and the four caps, in the selection and in the
    /// weights, and never the manual exclusion, a missing weight or the weight gate.
    #[test]
    fn a_kept_frame_waives_the_gross_bars_and_the_caps_but_not_the_rest() {
        let kept = |m| WeightInput { kept: true, ..input(m) };
        let ok = |w: f64| meas(&[w], 3.0, 0.1, 400, 5.0);
        let cfg = SelectionConfig {
            max_fwhm_px: Some(2.0),
            max_eccentricity: Some(0.05),
            max_elongation_px: Some(0.1),
            min_stars: Some(1000),
            ..Default::default()
        };
        let trailed = with_facts(ok(1.0), 347, 0.694, 0.92, 0, 30);
        let defocused = with_facts(ok(1.0), 300, 0.05, 0.0, 18, 30);
        let capped = with_elongation(ok(1.0), Some(5.0));
        let ms = [&trailed, &defocused, &capped];
        for psf in [false, true] {
            let mode = if psf { WeightMode::PsfSignalWeight } else { WeightMode::Noise };
            let plain: Vec<_> = ms.iter().map(|m| input(m)).collect();
            let keep: Vec<_> = ms.iter().map(|m| kept(m)).collect();
            let w = compute_group_weights(&keep, mode, &FormulaWeights::default(), &[false; 3], &cfg);
            let pick = |inputs: &[WeightInput]| {
                if psf {
                    select_frames_deferring_weight_gate(inputs, &w, &[false; 3], &cfg)
                } else {
                    select_frames(inputs, &w, &[false; 3], &cfg)
                }
            };
            assert!(pick(&plain).iter().all(|r| r.is_some()), "premise: each is dropped when not kept");
            assert_eq!(pick(&keep), vec![None; 3], "psf {psf}: kept frames are in");
            // the manual exclusion and a missing weight are never waived
            let manual = select_frames(&keep, &w, &[true, false, false], &cfg);
            assert_eq!(manual[0].as_deref(), Some("excluded manually"));
            assert_eq!(select_frames(&keep, &w[..2], &[false; 3], &cfg)[2].as_deref(), Some("no weight computed"));
        }
        // a kept frame that did not measure is waived the absent figure's cap like any other, and a weight of zero is
        // never waived (issue #38)
        let unmeasured = {
            let mut m = ok(1.0);
            for c in &mut m.channels {
                (c.fwhm_px, c.eccentricity) = (None, None);
            }
            m
        };
        let inputs = [kept(&unmeasured)];
        let w = compute_weights(&inputs, WeightMode::PsfSignalWeight, &FormulaWeights::default(), &[false]);
        assert_eq!(select_frames_deferring_weight_gate(&inputs, &w, &[false], &cfg)[0], None);
        let mut starless = unmeasured.clone();
        starless.channels[0].psf_signal_weight = 0.0;
        let inputs = [kept(&starless)];
        let w = compute_weights(&inputs, WeightMode::PsfSignalWeight, &FormulaWeights::default(), &[false]);
        assert_eq!(select_frames_deferring_weight_gate(&inputs, &w, &[false], &cfg)[0].as_deref(), Some("weight 0: no PSF signal"));
        // and neither is the weight gate (a kept frame under the floor is dropped by it)
        let mut low = capped.clone();
        low.channels[0].psf_signal_weight = 0.01;
        let both = [kept(&trailed), kept(&low)];
        let w = compute_weights(&both, WeightMode::PsfSignalWeight, &FormulaWeights::default(), &[false; 2]);
        let r = select_frames(&both, &w, &[false; 2], &cfg);
        assert_eq!(r[0], None);
        assert!(r[1].as_deref().is_some_and(|t| t.starts_with("weight ")), "{:?}", r[1]);
        // a kept gross frame sets the weight maximum like any frame; the same frame not kept sets none
        let mut big = trailed.clone();
        big.channels[0].noise = 0.0005;
        let healthy = {
            let mut m = ok(1.0);
            m.channels[0].noise = 0.01;
            m
        };
        let w_kept = compute_group_weights(&[kept(&big), kept(&healthy)], WeightMode::Noise, &FormulaWeights::default(), &[false; 2], &cfg);
        assert_eq!(w_kept[0].normalized_mean, 1.0, "the kept gross frame sets the maximum");
        assert!(w_kept[1].normalized_mean < 0.05);
        let w_plain = compute_group_weights(&[input(&big), input(&healthy)], WeightMode::Noise, &FormulaWeights::default(), &[false; 2], &cfg);
        assert_eq!((w_plain[0].normalized_mean, w_plain[1].normalized_mean), (0.0, 1.0));
    }

    /// Athenaeum #29 part 2: `measurement_drop(...).reason()` is `select_frames`' reason for every per-frame rule, in the
    /// selection's order, under and outside the PSF family.
    #[test]
    fn measurement_drop_reasons_equal_the_selections_for_every_per_frame_case() {
        let ok = || meas(&[1.0], 3.0, 0.1, 400, 5.0);
        let unmeasured = {
            let mut m = ok();
            for c in &mut m.channels {
                (c.fwhm_px, c.eccentricity, c.elongation_px) = (None, None, None);
            }
            m
        };
        let mut few = ok();
        few.channels[0].stars_fitted = 1500.6;
        let cases: Vec<(&str, FrameMeasurement)> = vec![
            ("clean", with_elongation(ok(), Some(0.5))),
            ("trailed", with_facts(ok(), 347, 0.694, 0.92, 0, 30)),
            ("defocused", with_facts(ok(), 300, 0.05, 0.0, 18, 30)),
            ("both gross", with_facts(ok(), 347, 0.694, 0.92, 18, 30)),
            ("unmeasured", unmeasured.clone()),
            ("unmeasured and gross", with_facts(unmeasured, 800, 0.78, 0.98, 0, 0)),
            ("wide", meas(&[1.0], 6.0, 0.1, 400, 5.0)),
            ("eccentric", meas(&[1.0], 3.0, 0.9, 400, 5.0)),
            ("smeared", with_elongation(ok(), Some(4.0))),
            ("no smear figure", ok()),
            ("sparse", meas(&[1.0], 3.0, 0.1, 10, 5.0)),
            ("rounds up", few),
        ];
        let cfgs = [
            SelectionConfig::default(),
            SelectionConfig { max_fwhm_px: Some(4.0), max_eccentricity: Some(0.5), max_elongation_px: Some(1.0), min_stars: Some(50), ..Default::default() },
            SelectionConfig { min_stars: Some(1501), ..Default::default() },
            SelectionConfig { max_streak_share: None, max_ring_share: None, max_elongation_px: Some(1.0), ..Default::default() },
            SelectionConfig { max_second_image_light: Some(TRAIL_SECOND_IMAGE), ..Default::default() },
        ];
        for cfg in &cfgs {
            for psf in [false, true] {
                let mode = if psf { WeightMode::PsfSignalWeight } else { WeightMode::Noise };
                for (name, m) in &cases {
                    let inputs = [input(m)];
                    let mut w = compute_weights(&inputs, mode, &FormulaWeights::default(), &[false]);
                    w[0].normalized_mean = 1.0; // the weight gate is not under test: the frame is the group's maximum
                    let r = if psf {
                        select_frames_deferring_weight_gate(&inputs, &w, &[false], cfg)
                    } else {
                        select_frames(&inputs, &w, &[false], cfg)
                    };
                    let drop = measurement_drop(m, cfg);
                    assert_eq!(drop.as_ref().map(FrameDrop::reason), r[0], "{name}, psf {psf}, {cfg:?}");
                }
            }
        }
        let cfg = &cfgs[0];
        let t = measurement_drop(&cases[1].1, cfg).unwrap();
        assert_eq!((t.kind, t.value, t.bar), (DropKind::Trailed, Some(0.694), Some(0.40)));
        let d = measurement_drop(&cases[2].1, cfg).unwrap();
        assert_eq!((d.kind, d.value, d.bar), (DropKind::Defocused, Some(0.6), Some(0.5)));
        assert_eq!(measurement_drop(&cases[4].1, cfg), None, "with no cap set, an unmeasured frame is not dropped for it");
        let n = measurement_drop(&cases[4].1, &cfgs[1]).unwrap();
        assert_eq!((n.kind, n.value, n.bar), (DropKind::NotMeasured, None, Some(4.0)), "a set cap never passes an absent figure");
        let s = measurement_drop(&cases[11].1, &cfgs[2]).unwrap();
        assert_eq!((s.kind, s.value, s.bar), (DropKind::Stars, Some(1500.6), Some(1501.0)));
        assert_eq!(serde_json::to_value(DropKind::NotMeasured).unwrap(), serde_json::json!("notMeasured"));
    }

    /// Athenaeum #29 part 2, review r1: `selection_drop` is the selection's verdict with its rule. Its text is
    /// `select_frames`' reason (and the deferring selection's) for every frame; a frame under the weight floor is a
    /// `WeightFloor` drop (its weight over the best, the fraction as the bar), a missing exposure a `NoWeight` drop.
    #[test]
    fn selection_drop_names_the_floor_and_a_missing_weight() {
        let ms = [
            meas(&[1.0], 3.0, 0.1, 100, 5.0),
            meas(&[0.02], 3.0, 0.1, 100, 5.0),
            meas(&[0.0], 3.0, 0.1, 100, 5.0),
            with_facts(meas(&[1.0], 3.0, 0.1, 100, 5.0), 347, 0.694, 0.92, 0, 30),
            meas(&[1.0], 6.0, 0.1, 100, 5.0),
        ];
        let cfg = SelectionConfig { max_fwhm_px: Some(4.0), ..Default::default() };
        for (mode, defers) in [(WeightMode::PsfSignalWeight, true), (WeightMode::Noise, false), (WeightMode::PsfSignalWeight, false)] {
            let inputs: Vec<WeightInput> = ms.iter().map(input).collect();
            let w = compute_group_weights(&inputs, mode, &FormulaWeights::default(), &[false; 5], &cfg);
            let texts = if defers {
                select_frames_deferring_weight_gate(&inputs, &w, &[false; 5], &cfg)
            } else {
                select_frames(&inputs, &w, &[false; 5], &cfg)
            };
            for (i, inp) in inputs.iter().enumerate() {
                let drop = selection_drop(inp, w.get(i), &cfg, defers);
                assert_eq!(drop.map(|d| d.text), texts[i], "{mode:?} defers {defers}, frame {i}");
            }
        }
        let inputs: Vec<WeightInput> = ms.iter().map(input).collect();
        let w = compute_group_weights(&inputs, WeightMode::PsfSignalWeight, &FormulaWeights::default(), &[false; 5], &cfg);
        let floor = selection_drop(&inputs[1], Some(&w[1]), &cfg, false).unwrap();
        assert_eq!((floor.kind, floor.value, floor.bar), (DropKind::WeightFloor, Some(w[1].normalized_mean), Some(0.05)));
        assert!(floor.text.starts_with("weight 0.020 below 0.05"), "{}", floor.text);
        let zero = selection_drop(&inputs[2], Some(&w[2]), &cfg, true).unwrap();
        assert_eq!((zero.kind, zero.text.as_str()), (DropKind::WeightFloor, "weight 0: no PSF signal"));
        assert_eq!(selection_drop(&inputs[1], Some(&w[1]), &cfg, true), None, "the deferring selection keeps a low weight");
        assert_eq!(selection_drop(&inputs[0], None, &cfg, false).map(|d| (d.kind, d.text)), Some((DropKind::NoWeight, "no weight computed".to_string())));
        let bare = [WeightInput { exposure_s: None, ..input(&ms[0]) }];
        let no_exposure = compute_group_weights(&bare, WeightMode::Exposure, &FormulaWeights::default(), &[false], &cfg);
        let missing = selection_drop(&bare[0], Some(&no_exposure[0]), &cfg, false).unwrap();
        assert_eq!((missing.kind, missing.value, missing.bar), (DropKind::NoWeight, None, None));
        assert_eq!(Some(missing.text), no_exposure[0].missing);
        assert_eq!(serde_json::to_value(DropKind::WeightFloor).unwrap(), serde_json::json!("weightFloor"));
        assert_eq!(serde_json::to_value(DropKind::NoWeight).unwrap(), serde_json::json!("noWeight"));
    }

    /// Athenaeum issue #38: the members' scale for a frame that is no member: the per-channel median of set over
    /// Measure-time weight, the members' maximum, a cap at 1, no scale when no member has both weights.
    #[test]
    fn the_not_measured_scale_is_the_members_median_ratio_over_their_maximum() {
        let w = |raw: f64| FrameWeight { channels: vec![raw, raw * 2.0], normalized: vec![1.0, 1.0], mean: 0.0, normalized_mean: 1.0, missing: None };
        let mt = [w(4.0), w(2.0), w(1.0), w(0.0)];
        let set = [w(8.0), w(6.0), w(5.0), w(9.0)];
        let scale = NotMeasuredScale::of_members(&mt.iter().collect::<Vec<_>>(), &set);
        // Channel 0: ratios 2, 3, 5 (the member with no Measure-time weight is left out), median 3; the maximum is the
        // members' own, 9. Channel 1 is twice channel 0 on both sides: the same ratios, twice the maximum.
        assert_eq!(scale.ratio, vec![3.0, 3.0]);
        assert_eq!(scale.max, vec![9.0, 18.0]);
        let got = scale.weigh(&w(2.0));
        assert_eq!(got.channels, vec![6.0, 12.0]);
        assert!((got.normalized[0] - 6.0 / 9.0).abs() < 1e-12 && (got.normalized[1] - 12.0 / 18.0).abs() < 1e-12);
        assert!((got.normalized_mean - (6.0 / 9.0 + 12.0 / 18.0) / 2.0).abs() < 1e-12);
        assert_eq!(scale.weigh(&w(100.0)).normalized, vec![1.0, 1.0], "capped at 1");
        assert_eq!(scale.weigh(&w(0.0)).normalized_mean, 0.0, "no weight stays no weight");
        let none = NotMeasuredScale::of_members(&[&w(0.0)], &[w(0.0)]);
        assert_eq!(none.weigh(&w(5.0)).normalized_mean, 0.0, "no member to judge it on");
        // An even number of members: the mean of the two middle ratios.
        let even = NotMeasuredScale::of_members(&[&w(1.0), &w(1.0)], &[w(2.0), w(4.0)]);
        assert_eq!(even.ratio[0], 3.0);
    }

    /// Athenaeum issue #38 (Codex r1): a not-measured frame is eligible for a pick only when no measured frame is; outside
    /// the PSF family the mask stands.
    #[test]
    fn a_not_measured_frame_is_eligible_only_when_no_measured_frame_is() {
        let mut sparse = meas(&[1.0], 3.0, 0.1, 100, 5.0);
        sparse.channels[0].fwhm_px = None;
        let good = meas(&[1.0], 3.0, 0.1, 100, 5.0);
        let ms = [&sparse, &good, &sparse];
        assert_eq!(pick_eligible(&ms, &[true, true, true], true), vec![false, true, false]);
        assert_eq!(pick_eligible(&ms, &[true, false, true], true), vec![true, false, true], "the measured frame is not admissible");
        assert_eq!(pick_eligible(&ms, &[true, true, true], false), vec![true, true, true], "outside the PSF family");
        assert_eq!(pick_eligible(&ms[..1], &[true], true), vec![true], "no measured frame: all are eligible");
        assert_eq!(pick_eligible(&ms, &[false, true, true], true), vec![false, true, false]);
    }

    /// Athenaeum issue #38 (Codex r1): under the PSF family a not-measured frame sets no weight maximum while a measured
    /// frame is weighed, and its normalized weight is capped at 1; a group with no measured frame normalizes over its
    /// frames; outside the PSF family nothing changes.
    #[test]
    fn a_not_measured_frame_sets_no_weight_maximum_under_the_psf_family() {
        let unmeasured = |w: f64| {
            let mut m = meas(&[w], 3.0, 0.1, 100, 5.0);
            m.channels[0].fwhm_px = None;
            m
        };
        let ms = [meas(&[1.0], 3.0, 0.1, 100, 5.0), meas(&[1.0], 3.0, 0.1, 100, 5.0), unmeasured(1.484)];
        let inputs: Vec<_> = ms.iter().map(input).collect();
        let sel = SelectionConfig { min_weight_fraction: 0.8, ..Default::default() };
        let w = compute_group_weights(&inputs, WeightMode::PsfSignalWeight, &FormulaWeights::default(), &[false; 3], &sel);
        assert_eq!(w[0].normalized_mean, 1.0, "the measured frames are not pushed under the floor");
        assert_eq!(w[1].normalized_mean, 1.0);
        assert_eq!(w[2].normalized_mean, 1.0, "capped at 1");
        assert_eq!(w[2].channels, vec![1.484], "the raw weight is untouched");
        assert!(weight_gate(&w[0], &sel).is_none());
        // A smaller sparse weight is normalized by the measured maximum.
        let ms2 = [meas(&[2.0], 3.0, 0.1, 100, 5.0), unmeasured(1.0)];
        let inputs2: Vec<_> = ms2.iter().map(input).collect();
        let w2 = compute_group_weights(&inputs2, WeightMode::PsfSignalWeight, &FormulaWeights::default(), &[false; 2], &SelectionConfig::default());
        assert_eq!((w2[0].normalized_mean, w2[1].normalized_mean), (1.0, 0.5));
        // No measured frame: the group normalizes over its frames as before.
        let ms3 = [unmeasured(1.0), unmeasured(4.0)];
        let inputs3: Vec<_> = ms3.iter().map(input).collect();
        let w3 = compute_group_weights(&inputs3, WeightMode::PsfSignalWeight, &FormulaWeights::default(), &[false; 2], &SelectionConfig::default());
        assert_eq!((w3[0].normalized_mean, w3[1].normalized_mean), (0.25, 1.0));
        // Outside the PSF family nothing changes: the sparse frame's weight sets the maximum.
        let w4 = compute_group_weights(&inputs2, WeightMode::Noise, &FormulaWeights::default(), &[false; 2], &SelectionConfig::default());
        let plain = compute_weights(&inputs2, WeightMode::Noise, &FormulaWeights::default(), &[false; 2]);
        assert_eq!(w4, plain);
    }

    /// Athenaeum #29 part 2 and #161: a stored selection without the elongation cap or the second-image bar reads `None`; a
    /// stored value round-trips.
    #[test]
    fn a_stored_selection_without_the_elongation_cap_reads_none() {
        let old = r#"{"minWeightFraction":0.1,"maxFwhmPx":null}"#;
        let old: SelectionConfig = serde_json::from_str(old).unwrap();
        assert_eq!((old.max_elongation_px, old.max_second_image_light), (None, None));
        let cfg: SelectionConfig = serde_json::from_str(r#"{"maxSecondImageLight":0.06}"#).unwrap();
        assert_eq!(cfg.max_second_image_light, Some(0.06));
        let cfg: SelectionConfig = serde_json::from_str(r#"{"maxElongationPx":1.5}"#).unwrap();
        assert_eq!(cfg.max_elongation_px, Some(1.5));
        assert_eq!(serde_json::from_str::<SelectionConfig>(&serde_json::to_string(&cfg).unwrap()).unwrap(), cfg);
        assert!(serde_json::to_string(&SelectionConfig::default()).unwrap().contains(r#""maxElongationPx":null"#));
    }

    #[test]
    fn selection_reasons_in_order() {
        let ms = [
            meas(&[1.0], 3.0, 0.1, 100, 5.0),
            meas(&[0.02], 3.0, 0.1, 100, 5.0),
            meas(&[0.9], 5.0, 0.1, 100, 5.0),
            meas(&[0.9], 3.0, 0.7, 100, 5.0),
            meas(&[0.9], 3.0, 0.1, 10, 5.0),
            meas(&[0.9], 3.0, 0.1, 100, 5.0),
        ];
        let inputs: Vec<_> = ms.iter().map(input).collect();
        let manual = [false, false, false, false, false, true];
        let w = compute_weights(
            &inputs,
            WeightMode::PsfSignalWeight,
            &FormulaWeights::default(),
            &manual,
        );
        let cfg = SelectionConfig {
            min_weight_fraction: 0.05,
            max_fwhm_px: Some(4.0),
            max_eccentricity: Some(0.5),
            min_stars: Some(50),
            ..Default::default()
        };
        let r = select_frames(&inputs, &w, &manual, &cfg);
        assert_eq!(r[0], None);
        assert_eq!(
            r[1].as_deref(),
            Some("weight 0.020 below 0.05 of the group maximum")
        );
        assert_eq!(r[2].as_deref(), Some("FWHM 5.00 px above 4.00"));
        assert_eq!(r[3].as_deref(), Some("eccentricity 0.70 above 0.50"));
        assert_eq!(r[4].as_deref(), Some("10 stars below 50"));
        assert_eq!(r[5].as_deref(), Some("excluded manually"));
        let included: Vec<bool> = r.iter().map(|x| x.is_none()).collect();
        assert_eq!(
            best_by_weight(&w, &included, &[100, 100, 100, 100, 10, 100]),
            Some(0)
        );
        assert_eq!(best_by_weight(&w, &[false; 6], &[100; 6]), None);
        let r = select_frames(&inputs, &w, &manual, &SelectionConfig::default());
        assert_eq!(r[2], None);
        assert_eq!(r[4], None);
    }

    /// Plan D D1w, PD-5: under a PSF-family mode stage 3 defers the 5 % floor to the anchor-compared weight and refuses only a
    /// weight of zero, with its own reason (the fraction text would be wrong: nothing here was compared to a maximum
    /// that means anything yet). Every other filter and the other reasons are as in [`select_frames`].
    #[test]
    fn the_deferred_selection_keeps_a_low_weight_frame_but_refuses_a_zero_one() {
        let ms = [
            meas(&[1.0], 3.0, 0.1, 100, 5.0),
            meas(&[0.01], 3.0, 0.1, 100, 5.0),
            meas(&[0.0], 3.0, 0.1, 100, 5.0),
            meas(&[0.9], 5.0, 0.1, 100, 5.0),
            meas(&[0.9], 3.0, 0.1, 100, 5.0),
        ];
        let inputs: Vec<_> = ms.iter().map(input).collect();
        let manual = [false, false, false, false, true];
        let w = compute_weights(
            &inputs,
            WeightMode::PsfSignalWeight,
            &FormulaWeights::default(),
            &manual,
        );
        let cfg = SelectionConfig {
            max_fwhm_px: Some(4.0),
            ..Default::default()
        };
        let r = select_frames_deferring_weight_gate(&inputs, &w, &manual, &cfg);
        assert_eq!(r[0], None);
        assert_eq!(r[1], None, "0.01 of the maximum is below the 5 % floor and is kept");
        assert_eq!(r[2].as_deref(), Some("weight 0: no PSF signal"));
        assert_eq!(r[3].as_deref(), Some("FWHM 5.00 px above 4.00"));
        assert_eq!(r[4].as_deref(), Some("excluded manually"));
        // The non-deferring selection still refuses the 0.01 frame, with the fraction text.
        let plain = select_frames(&inputs, &w, &manual, &cfg);
        assert_eq!(
            plain[1].as_deref(),
            Some("weight 0.010 below 0.05 of the group maximum")
        );
    }

    /// Plan D D1w (a pin, not RED): the gate factored out of [`select_frames`] keeps its reason text to the digit.
    #[test]
    fn weight_gate_keeps_its_reason_text() {
        let w = |normalized_mean: f64| FrameWeight {
            channels: vec![],
            normalized: vec![],
            mean: 0.0,
            normalized_mean,
            missing: None,
        };
        let cfg = SelectionConfig::default();
        assert_eq!(
            weight_gate(&w(0.02), &cfg).as_deref(),
            Some("weight 0.020 below 0.05 of the group maximum")
        );
        assert_eq!(weight_gate(&w(0.05), &cfg), None);
        assert_eq!(weight_gate(&w(1.0), &cfg), None);
    }

    /// Plan D D1w, PD-5: the deferral is for the PSF family only.
    #[test]
    fn only_the_psf_modes_defer_the_weight_gate() {
        assert!(defers_weight_gate(WeightMode::PsfSignalWeight));
        assert!(defers_weight_gate(WeightMode::PsfSnr));
        for m in [
            WeightMode::Noise,
            WeightMode::Formula,
            WeightMode::Exposure,
            WeightMode::Keyword,
            WeightMode::None,
        ] {
            assert!(!defers_weight_gate(m), "{m:?}");
        }
    }

    #[test]
    fn ties_in_weight_break_on_star_count() {
        let ms = [
            meas(&[1.0], 3.0, 0.1, 100, 5.0),
            meas(&[1.0], 3.0, 0.1, 150, 5.0),
        ];
        let inputs: Vec<_> = ms.iter().map(input).collect();
        let w = compute_weights(
            &inputs,
            WeightMode::PsfSignalWeight,
            &FormulaWeights::default(),
            &[false, false],
        );
        assert_eq!(best_by_weight(&w, &[true, true], &[100, 150]), Some(1));
    }

    #[test]
    fn missing_inputs_are_named_before_the_weight_gate() {
        let m = meas(&[1.0], 3.0, 0.1, 100, 5.0);
        let inputs = [
            WeightInput {
                measurement: &m,
                exposure_s: Some(60.0),
                keyword_value: None,
                kept: false,
            },
            WeightInput {
                measurement: &m,
                exposure_s: None,
                keyword_value: None,
                kept: false,
            },
        ];
        let w = compute_weights(
            &inputs,
            WeightMode::Exposure,
            &FormulaWeights::default(),
            &[false, false],
        );
        let r = select_frames(&inputs, &w, &[false, false], &SelectionConfig::default());
        assert_eq!(r[0], None);
        assert_eq!(r[1].as_deref(), Some("no exposure time"));
        assert_eq!(
            select_frames(
                &inputs,
                &w[..1],
                &[false, false],
                &SelectionConfig::default()
            )[1]
            .as_deref(),
            Some("no weight computed")
        );
    }

    #[test]
    fn serde_names_match_the_spec() {
        assert_eq!(
            serde_json::to_string(&WeightMode::PsfSignalWeight).unwrap(),
            "\"psfSignalWeight\""
        );
        assert_eq!(
            serde_json::to_string(&WeightMode::PsfSnr).unwrap(),
            "\"psfSnr\""
        );
        assert_eq!(
            serde_json::to_string(&WeightMode::None).unwrap(),
            "\"none\""
        );
        assert_eq!(WeightMode::default(), WeightMode::PsfSignalWeight);
        assert_eq!(
            serde_json::from_str::<FormulaWeights>("{}").unwrap(),
            FormulaWeights::default()
        );
        assert_eq!(
            serde_json::from_str::<SelectionConfig>("{\"maxFwhmPx\":3.5}").unwrap(),
            SelectionConfig {
                max_fwhm_px: Some(3.5),
                ..Default::default()
            }
        );
        let f = serde_json::to_string(&FormulaWeights::default()).unwrap();
        assert!(
            f.contains("\"fwhm\":15.0")
                && f.contains("\"pedestal\":50.0")
                && f.contains("\"stars\":0.0")
        );
        let s = serde_json::to_string(&SelectionConfig::default()).unwrap();
        assert!(s.contains("\"minWeightFraction\":0.05") && s.contains("\"maxFwhmPx\":null"));
        let back: WeightMode = serde_json::from_str("\"keyword\"").unwrap();
        assert_eq!(back, WeightMode::Keyword);
    }

    /// A bare [`FrameWeight`] carrying just `normalized_mean` — the only
    /// field [`sky_penalized_order`]/[`best_by_weight`] read — for the
    /// sky-penalized-ranking tests below, which drive the score directly
    /// rather than through `compute_weights`.
    fn fw(normalized_mean: f64) -> FrameWeight {
        FrameWeight {
            channels: Vec::new(),
            normalized: Vec::new(),
            mean: normalized_mean,
            normalized_mean,
            missing: None,
        }
    }

    /// Ruling R-M3-17 v2: a two-night group where the top-weighted trio is
    /// the bright night and a lower-weighted pair is the dark night — the
    /// sky penalty (`s = w / sqrt(bg)`) must still put the dark-night
    /// frames first, both for the normalization anchor (the first element)
    /// and the LN reference's member list (the first N).
    #[test]
    fn sky_penalized_order_prefers_the_dark_night_over_higher_raw_weight() {
        // Bright night: weights 1.0/0.95/0.9, background 3000 (constant).
        // Dark night: weights 0.6/0.55, background 300 — a 10x darker sky
        // more than offsets the lower raw weight once penalized by
        // 1/sqrt(background).
        let weights = vec![fw(1.0), fw(0.95), fw(0.9), fw(0.6), fw(0.55)];
        let included = [true; 5];
        let star_counts = [100usize; 5];
        let sky = [3000.0, 3000.0, 3000.0, 300.0, 300.0];

        let order = sky_penalized_order(&weights, &included, &star_counts, &sky);
        assert_eq!(
            order,
            vec![3, 4, 0, 1, 2],
            "the dark-night pair (indices 3, 4) must rank ahead of every \
             bright-night frame despite the lower raw weight: {order:?}"
        );
        // The anchor is the order's first element; the LN reference's
        // member list (N=2) is its first two — both dark-night frames.
        assert_eq!(order.first().copied(), Some(3));
        assert_eq!(&order[..2], &[3, 4]);
    }

    /// On equal backgrounds `s_i` is monotonic in weight, so the ranking
    /// must degenerate to `best_by_weight`'s own tie-break (weight, then
    /// star count) — in particular its FIRST element must equal
    /// `best_by_weight`'s pick.
    #[test]
    fn sky_penalized_order_matches_best_by_weight_on_equal_backgrounds() {
        let weights = vec![fw(0.9), fw(0.5), fw(0.9)];
        let included = [true, true, true];
        let star_counts = [100usize, 999, 150];
        let sky = [5.0, 5.0, 5.0];

        let order = sky_penalized_order(&weights, &included, &star_counts, &sky);
        assert_eq!(
            order.first().copied(),
            best_by_weight(&weights, &included, &star_counts),
            "on equal backgrounds the top pick must match best_by_weight: {order:?}"
        );
        // Weight ties (indices 0 and 2) break on star count, matching
        // best_by_weight's own tie-break — index 2 (150 stars) outranks
        // index 0 (100 stars).
        assert_eq!(order, vec![2, 0, 1]);
    }

    /// Fix round 1, Important 4: on a FULL tie (equal score, equal weight,
    /// equal star count) the two rules must still agree — `best_by_weight`
    /// (`Iterator::max_by`) returns the LAST of equally maximum elements,
    /// so `sky_penalized_order`'s own final index tie-break must too.
    #[test]
    fn sky_penalized_order_matches_best_by_weight_on_a_full_tie() {
        let weights = vec![fw(0.7), fw(0.7), fw(0.7)];
        let included = [true, true, true];
        let star_counts = [50usize, 50, 50];
        let sky = [4.0, 4.0, 4.0];

        let order = sky_penalized_order(&weights, &included, &star_counts, &sky);
        assert_eq!(
            order.first().copied(),
            best_by_weight(&weights, &included, &star_counts),
            "on a full tie the top pick must still match best_by_weight's own \
             last-wins semantics: order={order:?}"
        );
        assert_eq!(
            order.first().copied(),
            Some(2),
            "max_by returns the LAST of equally maximum elements"
        );
    }

    /// Fix round 1, Important 2: a near-zero background must not let a
    /// low-weight candidate dominate by raw `1/sqrt(bg)` — it is floored to
    /// a fraction of the admissible candidates' own median background.
    #[test]
    fn sky_penalized_order_floors_a_near_zero_background_so_it_cannot_dominate() {
        // Unfloored, candidate 3's score would be 0.05 / sqrt(1e-6) = 50 —
        // far above every other candidate's ~0.4-0.5. Floored to 1% of the
        // admissible median (4.0), its score becomes 0.05 / sqrt(0.04) =
        // 0.25, below candidate 0's 1.0 / sqrt(4.0) = 0.5.
        let weights = vec![fw(1.0), fw(0.9), fw(0.8), fw(0.05)];
        let included = [true, true, true, true];
        let star_counts = [100usize; 4];
        let sky = [4.0, 4.0, 4.0, 1e-6];

        let order = sky_penalized_order(&weights, &included, &star_counts, &sky);
        assert_eq!(
            order.first().copied(),
            Some(0),
            "the near-zero-background candidate (index 3) must not dominate: order={order:?}"
        );
        assert_ne!(
            order.first().copied(),
            Some(3),
            "an unfloored score of ~50 would otherwise make index 3 win outright"
        );
    }

    /// A frame with no physical background (zero, negative, or non-finite)
    /// is not a candidate at all — never merely ranked last.
    #[test]
    fn sky_penalized_order_skips_non_positive_or_non_finite_background() {
        let weights = vec![fw(1.0), fw(0.5), fw(0.3)];
        let included = [true, true, true];
        let star_counts = [100usize; 3];
        let sky = [0.0, 4.0, 1.0];

        let order = sky_penalized_order(&weights, &included, &star_counts, &sky);
        assert_eq!(
            order,
            vec![2, 1],
            "index 0 (background 0.0) must be dropped entirely, not ranked last: {order:?}"
        );

        let sky_nan = [f64::NAN, 4.0, 1.0];
        let order_nan = sky_penalized_order(&weights, &included, &star_counts, &sky_nan);
        assert_eq!(
            order_nan,
            vec![2, 1],
            "a non-finite background is skipped too"
        );

        let sky_neg = [-3.0, 4.0, 1.0];
        let order_neg = sky_penalized_order(&weights, &included, &star_counts, &sky_neg);
        assert_eq!(
            order_neg,
            vec![2, 1],
            "a negative background is skipped too"
        );
    }

    /// Fix round 1, Important 3: when EVERY admissible member's background
    /// is non-finite/non-positive (a real scenario: an over-subtracted
    /// master dark), the order is a valid, honest empty `Vec` — this
    /// function never fails; the caller (`stacking::run::
    /// process_group_output`'s `pick_reference_idx`) is the one that must
    /// fall back to `best_by_weight`, see the composite test in `run/`.
    #[test]
    fn sky_penalized_order_returns_empty_when_every_candidate_has_no_usable_background() {
        let weights = vec![fw(1.0), fw(0.9), fw(0.5)];
        let included = [true, true, true];
        let star_counts = [100usize; 3];
        let sky = [0.0, f64::NAN, -1.0];

        let order = sky_penalized_order(&weights, &included, &star_counts, &sky);
        assert!(
            order.is_empty(),
            "every candidate has a non-finite/non-positive background: {order:?}"
        );
    }

    /// The same `included` admissibility [`best_by_weight`] applies — an
    /// excluded candidate is skipped however favorable its score.
    #[test]
    fn sky_penalized_order_skips_inadmissible_candidates() {
        let weights = vec![fw(1.0), fw(0.9)];
        let included = [true, false];
        let star_counts = [100usize; 2];
        // Index 1 would win on score alone (much darker sky) if it were
        // admissible.
        let sky = [10.0, 0.01];

        let order = sky_penalized_order(&weights, &included, &star_counts, &sky);
        assert_eq!(order, vec![0]);
    }

    // ── reference_coverage (R-M3-17 v2 addendum) ────────────────────────

    use crate::geometry::{Linear, LinearKind};

    fn identity_map() -> PixelMap {
        PixelMap::linear(Linear::identity()).unwrap()
    }

    fn translated_map(dx: f64, dy: f64) -> PixelMap {
        // Subject -> reference: reference = subject + (dx, dy).
        PixelMap::linear(Linear::from_flat(
            LinearKind::Similarity,
            [1.0, 0.0, dx, 0.0, 1.0, dy, 0.0, 0.0, 1.0],
        ))
        .unwrap()
    }

    /// Subject -> reference: a rotation by `deg` about `(cx, cy)`.
    fn rotated_map(deg: f64, cx: f64, cy: f64) -> PixelMap {
        let theta = deg.to_radians();
        let (c, s) = (theta.cos(), theta.sin());
        // u = c*(x-cx) - s*(y-cy) + cx = c*x - s*y + (cx - c*cx + s*cy)
        // v = s*(x-cx) + c*(y-cy) + cy = s*x + c*y + (cy - s*cx - c*cy)
        let m02 = cx - c * cx + s * cy;
        let m12 = cy - s * cx - c * cy;
        PixelMap::linear(Linear::from_flat(
            LinearKind::Similarity,
            [c, -s, m02, s, c, m12, 0.0, 0.0, 1.0],
        ))
        .unwrap()
    }

    #[test]
    fn reference_coverage_identity_is_full() {
        let map = identity_map();
        assert_eq!(reference_coverage(&map, 6224, 4168, 6224, 4168), 1.0);
    }

    /// A 30-px dither on a several-thousand-px frame loses well under a
    /// percent (the addendum's own "≈ 0.995") — comfortably above
    /// [`MIN_REFERENCE_COVERAGE`], so this candidate must still pass.
    #[test]
    fn reference_coverage_small_dither_passes() {
        let map = translated_map(30.0, 30.0);
        let coverage = reference_coverage(&map, 6224, 4168, 6224, 4168);
        assert!(
            coverage >= MIN_REFERENCE_COVERAGE,
            "a 30-px dither must still pass the coverage gate: {coverage}"
        );
        assert!(
            coverage > 0.98,
            "a 30-px dither on a 6224x4168 frame should lose well under 2%: {coverage}"
        );
    }

    /// A 2-degree rotation about the frame's own centre loses several
    /// percent at the corners — below [`MIN_REFERENCE_COVERAGE`].
    /// The addendum's own worked example ("a 2-degree rotation about the
    /// centre loses several %, below `MIN_REFERENCE_COVERAGE`") does not
    /// hold, numerically, for this exact 32x32-grid estimator at
    /// 6224x4168: a rotation this small only clips the four corners'
    /// nearest grid cell(s) — measured (this test, before the assertion
    /// below existed) at 1deg=1.0, 2deg=0.98828125, 3deg=0.98046875,
    /// 4deg=0.96875 (first crossing), 5deg=0.95703125. The GATE'S OWN
    /// purpose — reject a materially misaligned frame — is what the
    /// composite pipeline test below exercises; this unit test pins a
    /// rotation (5 degrees, comfortably past the 4-degree crossing) that
    /// the estimator, AS LITERALLY SPECIFIED (spec addendum, ruling
    /// R-M3-17 v2), verifiably fails, rather than asserting a "2 degrees"
    /// outcome the algorithm does not actually produce.
    #[test]
    fn reference_coverage_rotation_fails() {
        let map = rotated_map(5.0, 6224.0 / 2.0, 4168.0 / 2.0);
        let coverage = reference_coverage(&map, 6224, 4168, 6224, 4168);
        assert!(
            coverage < MIN_REFERENCE_COVERAGE,
            "a 5-degree rotation must fail the coverage gate: {coverage}"
        );
    }

    /// A native extent LARGER than the reference (e.g. an OSC sensor at
    /// 6248x4176 registered onto a 6224x4168 reference) passes trivially —
    /// every reference cell centre lands well inside the larger subject
    /// extent.
    #[test]
    fn reference_coverage_larger_native_extent_passes() {
        let map = identity_map();
        assert_eq!(reference_coverage(&map, 6248, 4176, 6224, 4168), 1.0);
    }

    /// A native extent SMALLER than the reference (a mismatched camera
    /// angle/sensor) cannot cover the reference rectangle's far corner —
    /// below [`MIN_REFERENCE_COVERAGE`].
    #[test]
    fn reference_coverage_smaller_native_extent_fails() {
        let map = identity_map();
        let coverage = reference_coverage(&map, 6000, 4000, 6224, 4168);
        assert!(
            coverage < MIN_REFERENCE_COVERAGE,
            "a 6000x4000 native extent onto a 6224x4168 reference must fail: {coverage}"
        );
    }

    /// Composite (spec §4.4 addendum to ruling R-M3-17 v2): the coverage
    /// filter runs BEFORE the sky-penalized ranking — a candidate with the
    /// best score but a rotated (poorly-covering) registration must be
    /// skipped in favour of the next-best one that actually covers the
    /// reference geometry. Mirrors exactly what `stacking::run::
    /// process_group_output`'s `pick_reference_idx` closure does: build
    /// the coverage mask, then rank with it as `included`.
    #[test]
    fn coverage_filter_then_sky_penalized_rank_skips_a_rotated_top_score_candidate() {
        let ref_w = 6224usize;
        let ref_h = 4168usize;
        // Frame 0 would have the best sky-penalized score by far (tiny
        // background, high weight) but is registered with a 5-degree
        // rotation — well below MIN_REFERENCE_COVERAGE. Frames 1-3 are
        // identity-registered (full coverage); frame 1 is the
        // best-scoring of THOSE.
        let maps = [
            rotated_map(5.0, ref_w as f64 / 2.0, ref_h as f64 / 2.0),
            identity_map(),
            identity_map(),
            identity_map(),
        ];
        let weights = vec![fw(1.0), fw(0.9), fw(0.6), fw(0.5)];
        let star_counts = [100usize; 4];
        let sky = [1.0, 4.0, 4.0, 4.0];

        let coverage: Vec<f64> = maps
            .iter()
            .map(|m| reference_coverage(m, ref_w, ref_h, ref_w, ref_h))
            .collect();
        let coverage_mask: Vec<bool> = coverage
            .iter()
            .map(|&c| c >= MIN_REFERENCE_COVERAGE)
            .collect();
        assert_eq!(coverage_mask, vec![false, true, true, true], "{coverage:?}");

        // Without the coverage filter, frame 0 would win by a wide margin.
        let unfiltered = sky_penalized_order(&weights, &[true; 4], &star_counts, &sky);
        assert_eq!(unfiltered.first().copied(), Some(0));

        let order = sky_penalized_order(&weights, &coverage_mask, &star_counts, &sky);
        assert_eq!(
            order.first().copied(),
            Some(1),
            "the rotated frame 0 must be skipped for frame 1 (best among the \
             covering candidates): order={order:?}"
        );
    }
}
