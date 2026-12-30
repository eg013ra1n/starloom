//! Per-frame, per-channel measurement of calibrated frames: ONE star list per frame (the one path's
//! [`crate::star_measure::measure_plane`], or on a Bayer mosaic its green sites), the PSF fits, the Horvitz-Thompson
//! sums the weights read, the large-scale background residual, MRS noise, the normalization statistics and the
//! classic SNR weight — everything the weighting, selection and normalization stages consume. Reads through
//! `PlaneReader`, one plane at a time.
//!
//! A mono frame is measured as one White plane; an OSC frame on its calibrated mosaic ([`MosaicInput`]); a three-plane
//! frame without a mosaic on its plane 1. The star-derived fields of a [`ChannelMeasurement`] come from that one list and
//! are equal on every channel; the noise-family fields stay per plane.
//!
//! # References
//!
//! - Horvitz, D. G., & Thompson, D. J. (1952). A generalization of sampling without replacement from a finite
//!   universe. *Journal of the American Statistical Association*, 47, 663. (The weighted counts and sums.)

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use astroimage::BayerPattern;
use serde::{Deserialize, Serialize};
use tracing::{debug, error, warn};

use super::psf_signal::{self, StarFit};
use crate::calibration_library::light_cal::{CEILING_CARD, GAIN_CARD};
use crate::integration::plane_reader::PlaneReader;
use crate::integration::stats::{LocationScale, ScaleEstimator};
use crate::integration::IntegrationError;
use crate::star_measure as sm;

// `ADU_SCALE` (calibrated frames are float32 in `[0, 1]`; the detector and
// the MRS estimator see a copy scaled by it) and `NoiseSource` moved to the
// star-measurement module (Plan A Task 2, ruling F43); re-exported so every
// `measure::ADU_SCALE` caller and `ChannelMeasurement`'s serialized enum are
// untouched.
pub use crate::star_measure::domain::{NoiseSource, ADU_SCALE};

/// The dials of one plane's star measurement. The star profile, the seed detectors and the populations of the
/// released pathare gone with it: a frame is measured by the one path at the star limit [`Self::max_stars`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MeasureOptions {
    /// The star limit N, counted in VOTERS (the stacking limit, range 10 to 1 000 000). A run passes the config's
    /// value (stacking default 9000); there is no `Default`.
    pub max_stars: usize,
    /// The floor on the star limit's block: what registration keeps (`registration.maxStars` and its fit-SNR cut).
    /// Registration reads the block of a list the limit cut, so a limit under twice its budget would hand it fewer
    /// stars than it asks for: whatever the budget is against ⌈N / 2⌉, rule D's block is visited until it holds ⌈N /
    /// 2⌉ voters and that many fits registration keeps ([`sm::BlockFloor`], read at the precision a stored list
    /// holds), and the rest keeps its own `N − ⌈N / 2⌉` voters over what is left. A frame whose first ⌈N / 2⌉ voters
    /// already hold the budget in kept fits has the limit alone's list, bit for bit; a frame where many voters fail
    /// registration's cut gets a longer block, so its figures are not the limit alone's. The default (what a payload
    /// written before this field reads as) asks nothing. A frame can thus carry more measured stars than
    /// [`Self::max_stars`]. [`AlgorithmConfig::block_floor`](crate::stacking::config::AlgorithmConfig::block_floor)
    /// builds it and [`AlgorithmConfig::measure_options`](crate::stacking::config::AlgorithmConfig::measure_options)
    /// sets it; a test or a probe states its own.
    #[serde(default)]
    pub block_floor: sm::BlockFloor,
    /// The scale (dispersion) estimator behind the plane's normalization location and scale (`location`, `scale`).
    pub scale_estimator: ScaleEstimator,
    /// The detection threshold: the matched filter's, in σ of the filtered plane's noise (default
    /// [`DEFAULT_DETECTION_THRESHOLD`] = [`sm::DEFAULT_THRESHOLD`], 6). The measurement hands it to the module's detection as is.
    pub detection_threshold: f64,
}

#[cfg(any(test, feature = "test-support"))]
impl MeasureOptions {
    /// The options a test measures with: the stacking defaults and the given star limit. The product has no `Default`
    /// (the limit comes from the config, Task 11a ruling b).
    pub fn for_test(max_stars: usize) -> MeasureOptions {
        MeasureOptions {
            max_stars,
            block_floor: sm::BlockFloor::NONE,
            scale_estimator: ScaleEstimator::Bwmv,
            detection_threshold: DEFAULT_DETECTION_THRESHOLD,
        }
    }
}

/// Default for [`MeasureOptions::detection_threshold`] and
/// [`crate::stacking::config::MeasurementConfig::detection_threshold`]: the star-measurement module's own
/// ([`sm::DEFAULT_THRESHOLD`], 6).
pub const DEFAULT_DETECTION_THRESHOLD: f64 = sm::DEFAULT_THRESHOLD;

/// The version of starloom's own measure numerics: the adapter's mapping of the module's one list onto a
/// [`PlaneMeasurement`]. rustafits' `MEASURE_VERSION` stays the version of the star fit.
///
/// A change to the numbers this stage produces that is not a star-fit change bumps this constant, so the caches see
/// it without a rustafits bump. Athenaeum's core folds it into the measurement, registration and normalization hashes
/// only when it is not 1 (so no hash changes at 1). The golden test `stage_goldens` keys the measure, register,
/// normalization and integrate rows on it. 2 = the one star list per frame (Horvitz-Thompson sums, `Option` figures).
/// 3 = the flux sums (`tflux`, `tmean_flux` and their RCR) take no fit flagged `SATURATED`. 4 = a binding star
/// limit's list changes under the block's floor: the block runs on until it holds registration's budget of fits it
/// keeps (at every positive budget, at any limit), so the rest is drawn over what is left, and the clipped stars
/// fitted apart carry `BLOCK`; a frame whose first ⌈N / 2⌉ voters already hold the budget in kept fits, and a list
/// that is whole, are the same bits. 5 = the channel carries the frame's gross facts: the judged seeds, the streak
/// share and cover (rustafits' `star_measure::streak`) and the ring census, which stacking's Measure now asks for; no
/// figure moves, the payload does. 6 = the channel carries the frame's elongation in pixels (rustafits'
/// `FrameAggregates::elongation_px`, the median long axis less short axis over the shape voters): the payload gains
/// one field, no figure moves. 7 = the noise a fit reads on a calibrated plane follows the position (rustafits'
/// `MEASURE_VERSION` 12, `domain::noise_by_position`): a star's window, pre-screen, fit and vote SNR read the plane's
/// noise times the local noise shape, so the fits of a calibrated plane move (a raw plane's do not). The stages that
/// read them move with it. 8 = never released (used by work that was dropped). 9 = a calibrated file that states its
/// camera's ceiling (`CEILING_CARD`) is judged for clipped stars against it (rustafits' `MEASURE_VERSION` 14). 10 =
/// every fit of the star list carries its disc sums at fixed radii in place of the 3 FWHM sum (`.athf` 5): the lists
/// move, no figure of a channel does. 11 = the block's floor asks nothing of a star's shape: on a frame where many of
/// the first ⌈N / 2⌉ voters are elongated past 0.8 the block no longer runs on for rounder stars, so a binding list
/// of such a frame moves; every other list is the same bits. 12 = a light that another program aligned is measured on the
/// pixels its image covers, and a mono one as interpolated pixels. A light that fills its canvas is not touched by this; what
/// rustafits' `MEASURE_VERSION` 18 moves on it is told there. 13 = the channel carries the share of the light in a second
/// image or a tail beside every star (rustafits' `FrameAggregates::second_image_light`), which the gross bars and the
/// reference pick read: the payload gains one field, no figure moves.
pub const MEASURE_STAGE_VERSION: u32 = 13;

/// Wall time of one plane's read. Skipped by serde: the cached `metrics` artifact payload must not change shape, and
/// a timing is not a measurement.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct MeasureTimings {
    /// Milliseconds spent reading the plane.
    pub read_ms: u64,
}

/// One channel's measurement, in native `[0, 1]` units.
///
/// The star-derived fields (counts, sums, `fwhm_px`, `eccentricity`, `beta`, the aperture correction, `psf_signal_weight`,
/// `psf_snr`, `whole`) come from the frame's ONE star list and are equal on every channel of a frame; the noise-family
/// fields (`noise`, `median`, `mad`, `location`, `scale`, …) are the plane's own. A figure the frame did not measure
/// (under [`sm::MIN_VOTERS`] voters) is `None`, never 0. An old payload decodes: the removed fields are ignored and the
/// new ones default.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(remote = "Self", rename_all = "camelCase", default)]
pub struct ChannelMeasurement {
    /// Seeds the detector found, a count of stars.
    pub stars_detected: usize,
    /// The fitted stars the frame's list keeps, as a Horvitz-Thompson sum: Σ w over the accepted fits (w = 1 in the star
    /// limit's block, R / visited in the rest, 1 everywhere when the list is [`Self::whole`]); a plain count then.
    pub stars_fitted: f64,
    /// Seeds whose fit RAN and was refused, each for a counted reason (F-0). The seeds no fit was made for (not a
    /// candidate, not visited by the star limit, or stopped by the screen: rustafits' `RefusalCounts::unfitted`) are not
    /// refusals and are not here; they are a log value of the measurement (`"frame star list measured"`), not a field.
    /// `0` in a payload written before that task.
    pub stars_refused: usize,
    /// `stars_refused` by `star_measure::RefusalReason`, keyed by its camelCase name (`{"quality": 12, "duplicate":
    /// 3}`); empty in a payload written by an old version. The unfitted seeds are not in it.
    pub refused_by_reason: BTreeMap<String, usize>,
    /// Of `stars_fitted`, the fits not flagged saturated (F-3), by the same weights.
    pub stars_unsaturated: f64,
    /// The median β of the frame's shape voters (the one path's figure); `None` when the frame is not measured, and may
    /// be `None` on a measured frame (too few shape voters).
    pub beta: Option<f64>,
    /// The plane's aperture correction `c`: the median growth-curve ratio over its isolated unsaturated stars, copied
    /// from the star-measurement module's report at the one place the channel is built (an OSC mosaic's is its
    /// reported, never applied, green-site value). It scales the stars' signals one to one and so enters the weights
    /// as `c^2`. `None` at floor (i) (fewer than 5 ratios: `c = 1` was applied and one `warn!` fired), under 10
    /// voters (no ring read), and in an old payload; then never serialized. A plane with no fit at all (`stars_fitted
    /// == 0`) is `None` too but is NOT floor (i). Not in any stage hash.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub aperture_correction: Option<f64>,
    /// `aperture_correction` is the frame's REPORTED value and was never applied: an OSC mosaic's green-site `c` (the
    /// other channels' signals carry no `c`). Then the frame's signals do not carry `c`, so the plane is never at floor
    /// (i) and never takes the group's `c` ([`Self::at_floor`], [`Self::take_group_c`]). `false` (and not serialized)
    /// everywhere else, so a payload written before this field decodes with its signals carrying `c`.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub aperture_correction_reported_only: bool,
    /// The standard error of [`Self::aperture_correction`] as the median of its ratios (`1.2533 * 1.4826 * MAD /
    /// sqrt(n)`). `Some` exactly when `aperture_correction` is.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub aperture_se: Option<f64>,
    /// The qualifying stars [`Self::aperture_correction`] is the median over (at most 64, at least 5). `Some` exactly
    /// when `aperture_correction` is.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub aperture_stars: Option<usize>,
    /// The aperture correction `c` this plane borrowed from the group's other planes of the same channel because it had
    /// none of its own (dimensionless).
    ///
    /// The group channel's median kept `c` a plane at floor (i) took as its stand-in, set by the group fold
    /// ([`ChannelMeasurement::take_group_c`]) after the plane was measured and persisted: `tflux`, `tmean_flux` carry
    /// it once, `psf_signal_weight`, `psf_snr` twice. `aperture_correction` itself stays `None` (the module's
    /// measurement as kept). In memory only: never in the `metrics` artifact (the fold re-derives it every run), so
    /// `None` and never serialized wherever the fold did not substitute.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub aperture_correction_group: Option<f64>,
    /// The frame's light against its group's anchor, in normalized units.
    ///
    /// One per frame: the median ratio of this frame's disc sums to the anchor's over the stars the two share, times
    /// the anchor's summed `signal` (with the group's `c` stand-in; [`crate::stacking::common_set::CommonFlux`]). The
    /// same value on every plane of the frame. `psf_signal_weight` / `psf_snr` are recomputed from it (and
    /// `common_tmean_flux`) at the end of stage 5, so these three fields tell where the weight came from. `Some` only
    /// on a frame that was reweighed; `None` (and never serialized) at Measure time, in the `metrics` artifact, on a
    /// frame with no light or in a group that fell back, and for the weight modes outside the PSF family. In memory
    /// and in `stacking_run_frames.metrics_json` only: the `metrics` artifact payload stays byte-identical.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub common_tflux: Option<f64>,
    /// The mean-flux twin of [`Self::common_tflux`]: it over the median FWTM area of the frame's own voters; `Some`
    /// exactly when it is.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub common_tmean_flux: Option<f64>,
    /// How many stars this frame's light was read on, the ones it shares with the anchor; `Some(0)` for a frame that
    /// shares under three (it has no [`Self::common_tflux`]).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub common_stars: Option<usize>,
    /// The frame's star FWHM, in pixels: the median over the voters of each one's effective FWHM (the weighted median when
    /// the star limit binds). `None` = not measured (under [`sm::MIN_VOTERS`] voters), never 0.
    pub fwhm_px: Option<f64>,
    /// The frame's star eccentricity (0 is round, towards 1 is elongated): the median debiased eccentricity of the shape
    /// voters. `None` = not measured.
    pub eccentricity: Option<f64>,
    /// The frame's star elongation, in image pixels (the smear): the median over the shape voters of each star's
    /// long-axis FWHM less its short-axis FWHM before the pixel's box (rustafits' `FrameAggregates::elongation_px`).
    /// The frame's one list's figure, equal on every channel; `None` exactly where [`Self::eccentricity`] is, and in
    /// a payload written before it (`MEASURE_STAGE_VERSION` 6).
    pub elongation_px: Option<f64>,
    /// TFlux: the total flux of the frame's accepted stars not flagged saturated (model flux times the aperture correction `c`) as a
    /// Horvitz-Thompson sum (Σ w · signal), in normalized units; one input of the PSF Signal Weight.
    pub tflux: f64,
    /// TMeanFlux: the total of the stars' mean flux per pixel over their FWTM area, each kept unflagged fit's winsorized mean flux
    /// (the winsorization over the kept fits not flagged saturated) times its weight, in normalized units; one input of the PSF Signal
    /// Weight.
    pub tmean_flux: f64,
    /// Mean fluxes RCR flagged in the PSF-signal totals, over the kept fits.
    pub mean_flux_rejected: usize,
    /// The frame's list is whole: the star limit visited every candidate, so every weight is 1 and the sums are the
    /// plain ones.
    pub whole: bool,
    /// M*: the median of the large-scale background residual, in normalized units; 0 when the background model was
    /// unavailable.
    pub m_star: f64,
    /// N*: the large-scale background residual's noise, 2.48308 times its MAD, in normalized units; 0 when the background
    /// model was unavailable. It stands in for `noise` when the multi-resolution estimate was refused.
    pub n_star: f64,
    /// The plane's noise sigma (standard deviation), in normalized units; `noise_source` says which estimator produced
    /// it.
    pub noise: f64,
    /// Which estimator produced `noise`.
    pub noise_source: NoiseSource,
    /// The sky median of the plane's stratified, range-clipped pixel sample, in normalized units.
    pub median: f64,
    /// The median absolute deviation of that sample about `median`, in normalized units.
    pub mad: f64,
    /// The mean absolute deviation of that sample about `median`, in normalized units.
    pub median_mean_dev: f64,
    /// Classic `MedianMeanDev² / Noise²`.
    pub snr_weight: f64,
    /// The standard deviation, in normalized units, of the sample's side below the median (restricted to the median
    /// minus 4 sigma); the low noise-scale factor of the Noise weight mode. 0 when the sample was too small or a side
    /// emptied.
    pub noise_scale_low: f64,
    /// The standard deviation, in normalized units, of the sample's side above the median (restricted to the median
    /// plus 4 sigma); the high noise-scale factor. 0 under the same conditions as `noise_scale_low`.
    pub noise_scale_high: f64,
    /// Normalization location (median) and two-sided scale.
    pub location: f64,
    /// The two-sided scale (dispersion) of the plane, in normalized units, by the configured scale estimator.
    pub scale: f64,
    /// The frame's list's own noise sigma, in normalized units (the green sites' for an OSC frame read on its mosaic;
    /// the list plane's for any other): equal on every channel. The reweigh computes the PSF-family weight from it once
    /// per frame. 0 in a payload written before it; the PSF weights are then 0 there.
    pub list_noise: f64,
    /// The frame's list's own M* (see [`Self::m_star`]), in normalized units; equal on every channel, as [`Self::list_noise`].
    pub list_m_star: f64,
    /// PSF Signal Weight of the frame (see [`psf_signal::psf_signal_weight`]), once per frame from its list with the
    /// list's own noise (the green sites' for an OSC frame) and written to every channel; dimensionless, 0 when it
    /// cannot be computed.
    pub psf_signal_weight: f64,
    /// PSF SNR of the frame (see [`psf_signal::psf_snr`]), once per frame as the weight; dimensionless, 0 when it cannot
    /// be computed.
    pub psf_snr: f64,
    /// The frame's judged seeds (rustafits' `PlaneMeasurement::judged`): every seed of its list whose fit window was
    /// tried, accepted or refused. Equal on every channel (the one list). 0 in a payload written before it.
    pub judged: usize,
    /// The frame's streak share (rustafits' `PlaneMeasurement::streak_share`): the judged seeds the fit refused as a
    /// streak (`Line`, `Runaway`, `CentreAtRim`, `CentreMoved`), weighted by the star limit's design weights; `None` when
    /// no seed was judged and in a payload written before it. Equal on every channel.
    pub streak_share: Option<f64>,
    /// The frame's streak cover (rustafits' `PlaneMeasurement::streak_cover`): the cells of the field's 8 × 8
    /// grid with a weighted streak share over one half and streaks that are not all on one straight line, as a share of all
    /// 64 cells (the share of the field's area where streaks are the majority; the pieces of one line streak no cell, and
    /// with a streak beside it in every cell it crosses it reads at most 15 / 64). 0 in a payload written
    /// before it. Equal on every channel.
    pub streak_cover: f64,
    /// The ring stars of the frame's ring census (rustafits' `PlaneMeasurement::rings`: a core darker than the ring
    /// around it, the pupil's image of a star far out of focus) among [`Self::ring_tested`]; `None` in a payload written
    /// before it. Equal on every channel.
    pub rings: Option<u32>,
    /// The testable stars of the ring census, at most 30 of the brightest (rustafits' `PlaneMeasurement::ring_tested`);
    /// `None` in a payload written before it. Equal on every channel.
    pub ring_tested: Option<u32>,
    /// The share of the light, 0 to 1, that a second spot or a tail holds beside every star of the frame (rustafits'
    /// `FrameAggregates::second_image_light`): the guiding jumped. `None` where nothing stands beside the stars, on a frame
    /// that is not measured and in a payload written before it. Equal on every channel.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub second_image_light: Option<f64>,
    /// The gain the frame was measured with when no one stated one in the file's own unit, in the unit of a stated one
    /// ([`FrameMeasurement::gain_e_per_unit`]) and never to be taken for it. Either a float light's `EGAIN` alone, which is
    /// per count of the camera: it is up to 16 times too high when the raw values were stored shifted, and a light calibrated
    /// by another program no longer shows that. Or, without that card, what Measure read off the pixels: the slope of the
    /// noise against the level on a frame of whole numbers, else the sky over its variance (rustafits' `GainSource::Cells`
    /// and `SkyRatio`), which an offset left in the sky makes too high and read noise too low. The one reader is the
    /// rejection by expected noise, which does not trust it alone. The frame's one list's, equal on every channel; `None`
    /// with a stated gain, where the pixels gave none (a subtracted sky), and in a payload written before it.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub uncertain_gain_e_per_unit: Option<f64>,
    /// Wall time of this plane's read. Not part of the cached `metrics` artifact payload — a timing, not a
    /// measurement.
    #[serde(skip)]
    pub timings: MeasureTimings,
}

impl Serialize for ChannelMeasurement {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        ChannelMeasurement::serialize(self, serializer)
    }
}

impl<'de> Deserialize<'de> for ChannelMeasurement {
    /// Decodes a payload of any age. A payload of 0.3.0 wrote `0.0` for the FWHM and eccentricity of a frame it did
    /// not measure; a measured FWHM is never 0, so a `0.0` FWHM is "not measured" and takes the eccentricity with it
    /// (a measured round star keeps its `0.0` eccentricity).
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let mut c = ChannelMeasurement::deserialize(deserializer)?;
        if c.fwhm_px.is_some_and(|f| f <= 0.0) {
            c.fwhm_px = None;
            c.eccentricity = None;
            c.elongation_px = None;
        }
        Ok(c)
    }
}

impl ChannelMeasurement {
    /// The plane's normalization location and scale as a [`LocationScale`], in normalized units.
    pub fn location_scale(&self) -> LocationScale {
        LocationScale {
            location: self.location as f32,
            scale: self.scale as f32,
        }
    }
}

impl ChannelMeasurement {
    /// A plane at floor (i): a MEASURED plane (its figures exist: 10 or more voters) whose signals carry the applied
    /// `c` and whose own `c` is missing, so the module's "fewer than 5" warn fired on it and `c = 1` was applied. A
    /// frame under ten voters is not measured and never floor; an OSC channel's `c` is reported, never applied
    /// ([`Self::aperture_correction_reported_only`]), so it is never floor either.
    pub fn at_floor(&self) -> bool {
        self.fwhm_px.is_some() && !self.aperture_correction_reported_only && self.aperture_correction.is_none()
    }

    /// Whether the group fold gives this plane the group channel's `c` ([`Self::take_group_c`]): a plane at floor (i)
    /// ([`Self::at_floor`]), or a plane whose frame did not measure (under [`sm::MIN_VOTERS`] voters: no ring was
    /// read, so no `c`) but kept fits (`stars_fitted > 0`) whose `c` was never applied elsewhere (not
    /// [`Self::aperture_correction_reported_only`], no own `c`). Such a frame stays in the stack under the PSF-family
    /// weights; its fits' `signal` is the model flux alone, exactly a floor plane's, so the group's `c` is the same
    /// stand-in. A plane with no fit at all weighs 0 and takes nothing. Only the substitution reads this:
    /// [`Self::at_floor`], [`channel_c_inputs`] and [`channel_c_summary`] are unchanged, so a not-measured plane
    /// donates no `c` and is not counted at floor.
    pub fn takes_group_c(&self) -> bool {
        self.at_floor()
            || (self.fwhm_px.is_none()
                && self.stars_fitted > 0.0
                && !self.aperture_correction_reported_only
                && self.aperture_correction.is_none())
    }

    /// Substitutes the channel's group-median aperture correction `c` for this plane's missing one.
    ///
    /// Take the group channel's median kept `c` `m` as this plane's stand-in. `tflux` and `tmean_flux` scale by `m`,
    /// `psf_signal_weight` (TFlux x TMeanFlux) and `psf_snr` (TFlux squared) by `m * m` - exactly the effect of `c`,
    /// no refit. `aperture_correction` stays `None`; `m` is recorded in `aperture_correction_group`.
    pub fn take_group_c(&mut self, m: f64) {
        self.tflux *= m;
        self.tmean_flux *= m;
        self.psf_signal_weight *= m * m;
        self.psf_snr *= m * m;
        self.aperture_correction_group = Some(m);
    }
}

/// Gives every plane of one colour channel that has no measured aperture correction the median `c` of the planes that
/// do.
///
/// One channel of a group: when at least two planes carry a measured `c`, every plane at floor (i) takes the median
/// of those `c`s ([`ChannelMeasurement::take_group_c`]), and so does every plane of a frame under ten voters that
/// kept fits ([`ChannelMeasurement::takes_group_c`]). Returns `Some((m, planes substituted))`, or `None` when nothing
/// was substituted (under two peers, or no plane at floor). Pure: the caller logs.
pub fn substitute_group_c(planes: &mut [&mut ChannelMeasurement]) -> Option<(f64, usize)> {
    let kept = channel_c_inputs(planes.iter().map(|p| &**p));
    let summary = channel_c_summary(&kept);
    let m = summary.median?;
    if summary.planes < 2 || !m.is_finite() || m <= 0.0 {
        return None;
    }
    let mut n = 0;
    for p in planes.iter_mut().filter(|p| p.takes_group_c()) {
        p.take_group_c(m);
        n += 1;
    }
    (n > 0).then_some((m, n))
}

/// One channel's aperture corrections over a group's measured members (PB-1): what the per-(group, channel)
/// `"measure: aperture correction resolved per channel"` info reports. A pure summary, so it is testable without a
/// run.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct ChannelCSummary {
    /// The planes of this channel that carry a measured `c`.
    pub planes: usize,
    /// The planes of this channel at floor (i): no `c` (the "fewer than 5" `warn!` fired on each).
    pub count: usize,
    /// The median of the measured planes' `c` (the mean of the two middle values over an even number); `None` when
    /// `planes` is 0.
    pub median: Option<f64>,
    /// The lowest measured `c`; `None` when `planes` is 0.
    pub min: Option<f64>,
    /// The highest measured `c`; `None` when `planes` is 0.
    pub max: Option<f64>,
}

/// The inputs of [`channel_c_summary`] for one channel: its plane in each measured member, `Some((c, se, stars))` for
/// a plane that carries a measured `c`, `None` for a plane at floor (i). A plane with no `c` that is not at floor
/// ([`ChannelMeasurement::at_floor`]: a frame under ten voters, whose ring was never read; a defocused, trailed or
/// starless plane; an OSC channel whose `c` was never applied) is left out: `count` is the planes where the "fewer
/// than 5" `warn!` fired, as PB-1 and the logging dictionary say.
pub fn channel_c_inputs<'a>(
    planes: impl IntoIterator<Item = &'a ChannelMeasurement>,
) -> Vec<Option<(f64, f64, usize)>> {
    planes
        .into_iter()
        .filter(|c| c.aperture_correction.is_some() || c.at_floor())
        .map(|c| {
            c.aperture_correction.map(|v| {
                (
                    v,
                    c.aperture_se.unwrap_or(f64::NAN),
                    c.aperture_stars.unwrap_or(0),
                )
            })
        })
        .collect()
}

/// [`ChannelCSummary`] over one channel's plane in each measured member: `Some((c, se, stars))` for a plane that
/// carries a measured `c`, `None` for a plane at floor (i). Reads the kept values; it estimates nothing.
pub fn channel_c_summary(planes: &[Option<(f64, f64, usize)>]) -> ChannelCSummary {
    let mut c: Vec<f64> = planes.iter().flatten().map(|&(c, _, _)| c).collect();
    let measured = c.len();
    let count = planes.len() - measured;
    if c.is_empty() {
        return ChannelCSummary {
            planes: 0,
            count,
            ..ChannelCSummary::default()
        };
    }
    // `median_f64` sorts in place (`total_cmp`), so the extremes are the ends.
    let median = super::groups::median_f64(&mut c);
    ChannelCSummary {
        planes: measured,
        count,
        median: Some(median),
        min: c.first().copied(),
        max: c.last().copied(),
    }
}

/// One frame's measurement: its size and one [`ChannelMeasurement`] per plane (colour channel).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct FrameMeasurement {
    /// Frame width, in pixels.
    pub width: usize,
    /// Frame height, in pixels.
    pub height: usize,
    /// One measurement per plane (1 for mono, 3 for colour).
    pub channels: Vec<ChannelMeasurement>,
    /// Wall time of the whole frame's measurement, in milliseconds.
    pub duration_ms: u64,
    /// The gain the frame was measured with when it was STATED in the unit of the file itself, in e- per unit of its samples
    /// (per 65535 counts on a frame of whole numbers, as [`ChannelMeasurement::noise`] is): the caller's, the header's
    /// [`GAIN_CARD`], or the `EGAIN` of a frame of whole numbers. `None` without one, and in a payload written before this
    /// field. A float light's `EGAIN` alone and a gain read off the pixels are
    /// [`ChannelMeasurement::uncertain_gain_e_per_unit`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gain_e_per_unit: Option<f64>,
}

impl FrameMeasurement {
    /// The mean over planes of `f`; `None` when there are no planes or any plane has no value (not measured).
    fn mean_of_some(&self, f: impl Fn(&ChannelMeasurement) -> Option<f64>) -> Option<f64> {
        if self.channels.is_empty() {
            return None;
        }
        let mut sum = 0.0;
        for c in &self.channels {
            sum += f(c)?;
        }
        Some(sum / self.channels.len() as f64)
    }
    fn mean_of(&self, f: impl Fn(&ChannelMeasurement) -> f64) -> f64 {
        if self.channels.is_empty() {
            0.0
        } else {
            self.channels.iter().map(f).sum::<f64>() / self.channels.len() as f64
        }
    }
    /// The mean over planes of the star FWHM, in pixels; `None` when the frame is not measured (the figure is equal on
    /// every channel of one list).
    pub fn mean_fwhm_px_measured(&self) -> Option<f64> {
        self.mean_of_some(|c| c.fwhm_px)
    }
    /// The mean over planes of the star eccentricity (0 is round, towards 1 is elongated); `None` when not measured.
    pub fn mean_eccentricity_measured(&self) -> Option<f64> {
        self.mean_of_some(|c| c.eccentricity)
    }
    /// The mean over planes of the star elongation, in image pixels (the long axis less the short); `None` when not measured.
    pub fn mean_elongation_px_measured(&self) -> Option<f64> {
        self.mean_of_some(|c| c.elongation_px)
    }
    /// Whether the frame is measured: it has planes and its star list gave a FWHM on every one (equal on every channel
    /// of one list). A frame under [`sm::MIN_VOTERS`] voters is not; its figures are absent, never 0. A measured frame
    /// has its eccentricity too: ten voters always give a shape voter.
    pub fn is_measured(&self) -> bool {
        !self.channels.is_empty() && self.channels.iter().all(|c| c.fwhm_px.is_some())
    }
    /// Mean over planes of `ChannelMeasurement::median` — the frame's sky background level, native `[0, 1]` units.
    /// This is the `sky[i]` `crate::stacking::weights::sky_penalized_order` penalizes the normalization anchor /
    /// LN-reference-member ranking on.
    pub fn mean_median(&self) -> f64 {
        self.mean_of(|c| c.median)
    }
    /// The mean over planes of the PSF Signal Weight.
    pub fn mean_psf_signal_weight(&self) -> f64 {
        self.mean_of(|c| c.psf_signal_weight)
    }
    /// The lowest per-plane fitted-star count as it is, a Horvitz-Thompson sum (0 for a frame with no planes). Every
    /// comparison reads this value; only a count that is shown is rounded ([`Self::min_stars`]).
    pub fn min_stars_weighted(&self) -> f64 {
        self.channels
            .iter()
            .map(|c| c.stars_fitted)
            .fold(None, |m: Option<f64>, v| Some(m.map_or(v, |m| m.min(v))))
            .unwrap_or(0.0)
    }
    /// [`Self::min_stars_weighted`] rounded to a count, for display and for the rankings that read whole counts.
    pub fn min_stars(&self) -> usize {
        self.min_stars_weighted().round() as usize
    }
}

/// One plane's [`ChannelMeasurement`] plus the [`StarFit`]s the frame's list kept. A multi-plane frame's planes carry
/// the SAME list (the frame's one list, on every channel).
#[derive(Debug, Clone, PartialEq)]
pub struct PlaneMeasurement {
    /// The plane's measurement.
    pub channel: ChannelMeasurement,
    /// The accepted star fits of the frame's list (the kept fits: voters and the accepted fits that do not vote), brightest
    /// first, each with its weight and flags.
    pub fits: Vec<StarFit>,
    /// The frame's aperture correction every fit's `signal` carries (the probe's `apertureCorrection`); `None` = none
    /// applied. For a mosaic, the reported green-site value (never applied). Reported, not persisted.
    pub aperture_correction: Option<f64>,
    /// The qualifying stars `aperture_correction` is the median over. Reported, not persisted.
    pub aperture_stars: Option<usize>,
    /// The standard error of `aperture_correction`. Reported, not persisted.
    pub aperture_se: Option<f64>,
    /// The frame's near-clip floor in range units (`None` = no clipped evidence). Reported, not persisted.
    pub clip_floor: Option<f64>,
    /// How many pieces of evidence set `clip_floor`. Reported, not persisted.
    pub clip_evidence: usize,
    /// The module's matched-filter report; `None` when no detection ran. Reported, not persisted.
    pub detection: Option<sm::DetectionReport>,
    /// The gain the frame's fits and SNR used, e- per working ADU (`None` = no photon term), and where it came from.
    /// Reported, not persisted.
    pub gain: Option<f64>,
    /// Where `gain` came from. Reported, not persisted.
    pub gain_source: sm::GainSource,
    /// The voters' median aperture SNR (`None` = not measured). Reported, not persisted.
    pub snr_median: Option<f64>,
    /// The voters' median half-flux radius, px (`None` = not measured). Reported, not persisted.
    pub hfr_median: Option<f64>,
    /// The shot term's spreading by the plane's CFA site share. Reported, not persisted.
    pub shot_spread: f64,
}

/// One plane's result from [`measure_planes_diagnosed`].
#[derive(Debug, Clone)]
pub struct MeasuredPlane {
    /// The plane's measurement, with the fits behind it.
    pub measurement: PlaneMeasurement,
    /// The plane's own wall time in the call (the shared list's time is on the plane that measured it). Reported.
    pub wall_ms: u64,
}

/// A calibrated Bayer mosaic: the file the frame's star list is measured on, through the green path ([`sm::green`]).
/// The debayered frame the other planes come from stays the measurement's `path`.
#[derive(Debug, Clone, Copy)]
pub struct MosaicInput<'a> {
    /// The calibrated mosaic file (one plane, the frame's width and height).
    pub path: &'a Path,
    /// The mosaic's Bayer pattern.
    pub pattern: BayerPattern,
}

/// The Horvitz-Thompson sums of one list's kept fits (spec §5.2): each fit counts for its weight, so a list that is
/// whole (every weight 1) gives the plain counts and sums bit for bit.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
struct HtSums {
    /// Σ w over the kept fits, flagged or not.
    fitted: f64,
    /// Σ w over the kept fits not flagged saturated.
    unsaturated: f64,
    /// Σ w · signal over the kept fits not flagged saturated, with a finite signal.
    tflux: f64,
    /// Σ w · (winsorized mean flux) over the kept fits not flagged saturated.
    tmean_flux: f64,
    /// The mean fluxes RCR flagged.
    rejected: usize,
}

fn kahan(it: impl Iterator<Item = f64>) -> f64 {
    let (mut s, mut c) = (0.0f64, 0.0f64);
    for x in it {
        let y = x - c;
        let t = s + y;
        c = (t - s) - y;
        s = t;
    }
    s
}

/// The sums of the kept fits `fits` (working units), as [`sm::signal_totals`] reads them, weighted by [`StarFit::weight`].
///
/// **`fitted` and `unsaturated` count the list; `tflux`, `tmean_flux` and the RCR read the unclipped fits only.** A fit
/// flagged [`sm::StarFlags::SATURATED`] (a clipped star the per-star test listed, issue #35; or one whose fit window left
/// a pixel out) is a real star of the list: `fitted` counts it, so `fitted` is the list's weight sum and `unsaturated <=
/// fitted <= detected - refused` hold, and the count terms that read it (the formula's star term, `min_stars`) see the
/// stars the frame shows. Its flux is not a measure of the star: the model reaches past the pixels the fit left out, so
/// it feeds neither the flux sums (the PSF signal weight, the fallback reference pick) nor the winsorization and RCR
/// over the mean fluxes (a clipped bright star would sit in the winsorization's tail and move the others' clamp).
/// The winsorization is over the kept unclipped fits, as before (the non-finite mean fluxes dropped, with one warning).
fn ht_sums(fits: &[StarFit]) -> HtSums {
    if fits.is_empty() {
        return HtSums::default();
    }
    let unclipped: Vec<&StarFit> = fits.iter().filter(|f| !f.flags.saturated()).collect();
    let means: Vec<(f64, f64)> =
        unclipped.iter().map(|f| (f.mean_flux(), f.weight)).filter(|(m, _)| m.is_finite()).collect();
    if means.len() != unclipped.len() {
        warn!(count = unclipped.len() - means.len(), "non-finite mean fluxes dropped from the PSF-signal totals");
    }
    let values: Vec<f64> = means.iter().map(|m| m.0).collect();
    let r = sm::robust::rcr(&values, sm::RCR_LIMIT);
    let wins = sm::robust::winsorize(&values, &r.kept);
    HtSums {
        fitted: kahan(fits.iter().map(|f| f.weight)),
        unsaturated: kahan(unclipped.iter().map(|f| f.weight)),
        tflux: kahan(unclipped.iter().filter(|f| f.signal.is_finite()).map(|f| f.weight * f.signal)),
        tmean_flux: kahan(wins.iter().zip(&means).map(|(w, m)| m.1 * w)),
        rejected: r.rejected,
    }
}

/// The module's options for the frame's list: the stacking limit, the calibrated domain with the caller's gain, and the
/// plane facts the caller states. The ring census is on (Athenaeum #29): selection's gross defocus bar reads it, and no
/// figure does.
fn star_options(opts: &MeasureOptions, n_planes: usize, pixel_noise: sm::PixelNoise, domain: sm::Domain) -> sm::MeasureOptions {
    // A three-plane image is a debayered colour image's: its planes 0 / 1 / 2 are R / G / B, and the list is read on G.
    let colour = n_planes == 3;
    sm::MeasureOptions {
        domain,
        detection_threshold: opts.detection_threshold,
        scale_estimator: opts.scale_estimator,
        colour,
        pixel_noise,
        cfa_site_share: colour.then_some(0.5),
        block_floor: opts.block_floor,
        ring_census: true,
        ..sm::MeasureOptions::with_limit(opts.max_stars)
    }
}

/// The plane of an image without a mosaic the star list is read on: the only plane, or plane 1 (G of a debayered image).
fn list_plane(n_planes: usize) -> usize {
    1.min(n_planes.saturating_sub(1))
}

/// The one multi-plane entry: the frame's ONE star list (a mosaic's green sites, else the plane `list_plane` names as
/// the one path measures a plane), mapped onto every plane's [`ChannelMeasurement`]. The star-derived fields are the
/// list's and equal on every channel; the noise-family fields are each plane's own (the list plane's are the module's;
/// the mosaic's list is read on its green phase, and the planes read their own).
///
/// `pixel_noise` is the caller's statement for every plane of the image: `White` for a calibrated sensor frame (the
/// Measure stage's mono plane), `Mixed` for a master (integrated, drizzled) or any debayered / resampled image.
/// `gain_e_per_unit` is the frame's e- per calibrated unit, `None` = the module's own reading.
///
/// `plane(p)` hands plane `p`, in its native units. A plane other than the list's is read once, the list's once for the
/// list and again for its own noise only when the list was a mosaic's.
///
/// Runs on `pool` when given one, otherwise on the caller's current rayon pool.
#[allow(clippy::too_many_arguments)]
pub fn measure_planes_diagnosed<'a, E>(
    n_planes: usize,
    w: usize,
    h: usize,
    opts: &MeasureOptions,
    pool: Option<&Arc<rayon::ThreadPool>>,
    pixel_noise: sm::PixelNoise,
    gain_e_per_unit: Option<f64>,
    mosaic: Option<(&[f32], BayerPattern)>,
    plane: impl FnMut(usize) -> Result<Cow<'a, [f32]>, E>,
) -> Result<Vec<MeasuredPlane>, E> {
    let domain = sm::Domain::Calibrated { gain_e_per_unit, ceiling: None };
    measure_planes_in_domain(n_planes, w, h, opts, pool, pixel_noise, domain, mosaic, &|_| None, plane)
}

/// [`measure_planes_diagnosed`] of planes on a canvas their frames do not fill (a master, an LN reference; `Mixed`
/// noise, no stated gain): `covered(p)` names the pixels of plane `p` that hold data, one flag per pixel; `None` =
/// all. A pixel outside it holds the canvas' fill, not data: the noise, the sky, the background, the star list and
/// every fit read the covered pixels only.
///
/// Runs on `pool` when given one, otherwise on the caller's current rayon pool.
#[allow(clippy::too_many_arguments)]
pub fn measure_planes_covered<'a, 'm, E>(
    n_planes: usize,
    w: usize,
    h: usize,
    opts: &MeasureOptions,
    pool: Option<&Arc<rayon::ThreadPool>>,
    covered: impl Fn(usize) -> Option<&'m [bool]>,
    plane: impl FnMut(usize) -> Result<Cow<'a, [f32]>, E>,
) -> Result<Vec<MeasuredPlane>, E> {
    let domain = sm::Domain::Calibrated { gain_e_per_unit: None, ceiling: None };
    measure_planes_in_domain(n_planes, w, h, opts, pool, sm::PixelNoise::Mixed, domain, None, &covered, plane)
}

/// [`measure_planes_diagnosed`] with the planes' [`sm::Domain`] stated whole: a file the host did not calibrate is the
/// camera's counts ([`sm::Domain::RawAdu`], from [`file_domain`]), not a calibrated unit-range plane.
#[allow(clippy::too_many_arguments)]
fn measure_planes_in_domain<'a, 'm, E>(
    n_planes: usize,
    w: usize,
    h: usize,
    opts: &MeasureOptions,
    pool: Option<&Arc<rayon::ThreadPool>>,
    pixel_noise: sm::PixelNoise,
    domain: sm::Domain,
    mosaic: Option<(&[f32], BayerPattern)>,
    covered: &dyn Fn(usize) -> Option<&'m [bool]>,
    mut plane: impl FnMut(usize) -> Result<Cow<'a, [f32]>, E>,
) -> Result<Vec<MeasuredPlane>, E> {
    let t_list = Instant::now();
    let list_p = list_plane(n_planes);
    let sopts = sm::MeasureOptions {
        mask: covered(list_p).map(<[bool]>::to_vec),
        ..star_options(opts, n_planes, pixel_noise, domain)
    };
    let m = match mosaic {
        Some((mosaic, pattern)) => sm::green::measure_green_sites(mosaic, w, h, pattern, &sopts, pool),
        None => {
            let data = plane(list_p)?;
            let _span = tracing::debug_span!("measure_plane", plane = list_p).entered();
            sm::measure_plane(&data, w, h, &sopts, pool)
        }
    };
    let list_ms = t_list.elapsed().as_millis() as u64;
    debug!(
        stars_detected = m.seeds,
        stars_unfitted = m.refused.unfitted(),
        stars_refused = m.refused.total(),
        whole = m.whole,
        list_ms,
        "frame star list measured"
    );
    // The list's time is on the plane that measured it: the list plane, or plane 0 for a mosaic's green sites.
    let list_owner = if mosaic.is_some() { 0 } else { list_p };
    let fits: Vec<StarFit> = m.accepted().map(|s| s.fit.clone()).collect();
    let ht = ht_sums(&fits);
    let mut out = Vec::with_capacity(n_planes);
    for p in 0..n_planes {
        let t = Instant::now();
        // The plane's own noise and sky: the list plane's are the module's when the list was read on it.
        let (noise, sky) = if mosaic.is_none() && p == list_p {
            (m.noise, m.sky)
        } else {
            let data = plane(p)?;
            let _span = tracing::debug_span!("measure_plane", plane = p).entered();
            let working = sm::to_working_units(&data, &sopts.domain);
            let (noise, _phases) = sm::noise_model(&working, w, h, covered(p), pool);
            let sky = sm::sky_level(&data, w, h, covered(p), &sopts.domain, opts.scale_estimator);
            (noise, sky)
        };
        let channel = channel_of(&m, &ht, &noise, &sky, mosaic.is_some());
        let wall = t.elapsed().as_millis() as u64 + if p == list_owner { list_ms } else { 0 };
        out.push(MeasuredPlane {
            measurement: plane_of(&m, channel, fits.clone(), mosaic.is_some()),
            wall_ms: wall,
        });
    }
    Ok(out)
}

/// The [`ChannelMeasurement`] of the frame's list `m` on a plane whose own noise and sky are `noise` and `sky`.
fn channel_of(
    m: &sm::PlaneMeasurement,
    ht: &HtSums,
    noise: &sm::NoiseModel,
    sky: &sm::SkyLevel,
    mosaic: bool,
) -> ChannelMeasurement {
    let s = ADU_SCALE as f64;
    let sigma = noise.sigma / s;
    let snr_weight = if sigma > 0.0 { (sky.median_mean_dev / sigma).powi(2) } else { 0.0 };
    let (c, se, stars) = if mosaic {
        (m.reported_aperture_correction, m.reported_aperture_se, Some(m.reported_aperture_stars))
    } else {
        (m.aperture_correction, m.aperture_se, m.aperture_stars)
    };
    let mut by_reason = m.refused.by_name();
    by_reason.remove(sm::RefusalReason::Unfitted.name());
    ChannelMeasurement {
        stars_detected: m.seeds,
        stars_fitted: ht.fitted,
        stars_refused: m.refused.total(),
        refused_by_reason: by_reason,
        stars_unsaturated: ht.unsaturated,
        beta: m.frame.beta,
        aperture_correction: c,
        aperture_correction_reported_only: mosaic,
        aperture_se: c.and(se),
        aperture_stars: c.and(stars),
        aperture_correction_group: None,
        common_tflux: None,
        common_tmean_flux: None,
        common_stars: None,
        fwhm_px: m.frame.fwhm_px,
        eccentricity: m.frame.eccentricity,
        elongation_px: m.frame.elongation_px,
        tflux: ht.tflux / s,
        tmean_flux: ht.tmean_flux / s,
        mean_flux_rejected: ht.rejected,
        whole: m.whole,
        m_star: noise.m_star / s,
        n_star: noise.n_star / s,
        list_noise: m.noise.sigma / s,
        list_m_star: m.noise.m_star / s,
        noise: sigma,
        noise_source: noise.source,
        median: sky.median,
        mad: sky.mad,
        median_mean_dev: sky.median_mean_dev,
        snr_weight,
        noise_scale_low: sky.noise_scale_low,
        noise_scale_high: sky.noise_scale_high,
        location: sky.location,
        scale: sky.scale,
        // Once per frame, from the list's own noise (the green sites' for an OSC frame). Both estimators are
        // scale-invariant, so the ADU-unit inputs give the native-unit answer.
        psf_signal_weight: psf_signal::psf_signal_weight(ht.tflux, ht.tmean_flux, m.noise.sigma, m.noise.m_star),
        psf_snr: psf_signal::psf_snr(ht.tflux, m.noise.sigma),
        judged: m.judged,
        streak_share: m.streak_share,
        streak_cover: m.streak_cover,
        rings: m.rings,
        ring_tested: m.ring_tested,
        second_image_light: m.frame.second_image_light,
        uncertain_gain_e_per_unit: m.gain.filter(|_| m.gain_source != sm::GainSource::Stated).map(|g| g * s),
        timings: MeasureTimings::default(),
    }
}

/// The reported part of a [`PlaneMeasurement`] from the module's `m`.
fn plane_of(m: &sm::PlaneMeasurement, channel: ChannelMeasurement, fits: Vec<StarFit>, mosaic: bool) -> PlaneMeasurement {
    let (c, se, stars) = if mosaic {
        (m.reported_aperture_correction, m.reported_aperture_se, Some(m.reported_aperture_stars))
    } else {
        (m.aperture_correction, m.aperture_se, m.aperture_stars)
    };
    PlaneMeasurement {
        channel,
        fits,
        aperture_correction: c,
        aperture_stars: c.and(stars),
        aperture_se: c.and(se),
        clip_floor: m.clip_floor,
        clip_evidence: m.clip_evidence,
        detection: m.detection.clone(),
        gain: m.gain,
        gain_source: m.gain_source,
        snr_median: m.frame.snr_median,
        hfr_median: m.frame.hfr_median,
        shot_spread: m.shot_spread,
    }
}

/// Measure one mono plane as one White plane by the one path (the star limit `opts.max_stars`, the calibrated domain,
/// no stated gain), mapped onto [`ChannelMeasurement`]. Detection, fitting, the background model and MRS run on an
/// ADU-scaled copy; the sample statistics run on the native data. The plane is read whole: the empty border of a light
/// that another program aligned is found where a file is read ([`measure_frame_full`]).
///
/// Runs on `pool` when given one, otherwise on the caller's current rayon pool.
pub fn measure_plane(
    data: &[f32],
    w: usize,
    h: usize,
    opts: &MeasureOptions,
    pool: Option<&Arc<rayon::ThreadPool>>,
) -> ChannelMeasurement {
    measure_plane_detailed(data, w, h, opts, pool).channel
}

/// As [`measure_plane`], with the frame's list of accepted [`StarFit`]s and the module's reported figures.
///
/// Runs on `pool` when given one, otherwise on the caller's current rayon pool.
pub fn measure_plane_detailed(
    data: &[f32],
    w: usize,
    h: usize,
    opts: &MeasureOptions,
    pool: Option<&Arc<rayon::ThreadPool>>,
) -> PlaneMeasurement {
    // One plane, never cancelled and never read twice: the closure cannot fail.
    let measure = || -> Result<Vec<MeasuredPlane>, std::convert::Infallible> {
        measure_planes_diagnosed(1, w, h, opts, pool, sm::PixelNoise::White, None, None, |_| Ok(Cow::Borrowed(data)))
    };
    match measure() {
        Ok(mut v) => v.remove(0).measurement,
        Err(never) => match never {},
    }
}

/// Measure every plane of a calibrated frame; checks `cancel` before each plane.
///
/// Runs on `pool` when given one, otherwise on the caller's current rayon pool.
pub fn measure_frame(
    path: &Path,
    opts: &MeasureOptions,
    pool: Option<&Arc<rayon::ThreadPool>>,
    cancel: &AtomicBool,
) -> Result<FrameMeasurement, IntegrationError> {
    measure_frame_full(path, None, opts, pool, cancel, None).map(|(m, _)| m)
}

/// As `measure_frame`, but also returns the frame's ONE star list (the accepted [`StarFit`]s, equal for every channel of
/// `FrameMeasurement::channels`). The one caller that needs them today is Measure's own stage 3 (`stacking::run`), which
/// persists the list as the on-disk `fits` artifact beside `metrics`.
///
/// Runs on `pool` when given one, otherwise on the caller's current rayon pool.
pub fn measure_frame_with_fits(
    path: &Path,
    opts: &MeasureOptions,
    pool: Option<&Arc<rayon::ThreadPool>>,
    cancel: &AtomicBool,
) -> Result<(FrameMeasurement, Vec<StarFit>), IntegrationError> {
    measure_frame_full(path, None, opts, pool, cancel, None)
}

/// The file's identity as the plane reader sees it: size and modification time.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct FileIdentity {
    len: u64,
    modified: Option<std::time::SystemTime>,
}

impl FileIdentity {
    fn of(path: &Path) -> std::io::Result<FileIdentity> {
        let meta = std::fs::metadata(path)?;
        Ok(FileIdentity {
            len: meta.len(),
            modified: meta.modified().ok(),
        })
    }
}

/// Guards the multi-plane reader (Task 8 close, review M-4): a plane is read once per half, so a file rewritten
/// between the two reads would mix two images in one measurement. The identity is taken at the first read; any later
/// read of a different identity is an error (logged here), never a mixed measurement.
struct ReadGuard<'a> {
    path: &'a Path,
    first: Option<FileIdentity>,
}

impl<'a> ReadGuard<'a> {
    fn new(path: &'a Path) -> Self {
        ReadGuard { path, first: None }
    }

    /// Call before every plane read.
    fn check(&mut self) -> Result<(), IntegrationError> {
        let now = FileIdentity::of(self.path).map_err(|e| {
            error!(path = %self.path.display(), error = %e, "measure: the frame cannot be stat-ed between plane reads");
            IntegrationError::Io(e)
        })?;
        match self.first {
            None => {
                self.first = Some(now);
                Ok(())
            }
            Some(first) if first == now => Ok(()),
            Some(first) => {
                error!(
                    path = %self.path.display(),
                    size_first = first.len,
                    size_now = now.len,
                    "measure: the frame changed between its two plane reads; the measurement is refused"
                );
                Err(IntegrationError::Io(std::io::Error::other(format!(
                    "{} changed between the two reads of one measurement (size {} -> {}, modified time {:?} -> {:?}); \
                     the measurement is refused rather than mixing two versions of the file",
                    self.path.display(),
                    first.len,
                    now.len,
                    first.modified,
                    now.modified
                ))))
            }
        }
    }
}


/// The measurement every `measure_frame*` entry point runs, with the frame's gain given by the caller: `gain` is the
/// frame's e- per calibrated unit, or `None` (the module then reads the frame's own). The frame's ONE star list is
/// measured on `mosaic`'s green sites when the frame has its calibrated mosaic, else on its only plane (mono) or its
/// plane 1 (an image of several planes); it comes back as the second item and is on every channel's fields.
///
/// An integer-sample file (the camera's own counts) is read by the module's own raw reader and measured as Analysis does:
/// a Bayer file on its green sites, a colour file on its plane 1, a mono file on its plane; a `mosaic` given with it is
/// not used (logged). Only a real read error refuses a frame.
///
/// A light that another program aligned holds exact zeros where its image does not reach. They are no sky: the stars, the
/// sky and the noise come from the pixels the image covers ([`sm::domain::covered_pixels`]). A mosaic is a sensor's own
/// frame and has none.
///
/// Runs on `pool` when given one, otherwise on the caller's current rayon pool.
pub fn measure_frame_full(
    path: &Path,
    mosaic: Option<MosaicInput<'_>>,
    opts: &MeasureOptions,
    pool: Option<&Arc<rayon::ThreadPool>>,
    cancel: &AtomicBool,
    gain: Option<f64>,
) -> Result<(FrameMeasurement, Vec<StarFit>), IntegrationError> {
    let start = Instant::now();
    let reader = PlaneReader::open(path)?;
    let (w, h) = (reader.width(), reader.height());
    let n = reader.channels();
    // What the file is: the camera's counts (an integer sample format) or a calibrated plane (a float one). A frame
    // starloom calibrated is always float, so a calibrated mosaic never meets a raw domain.
    let (domain, raw, bare_egain) = file_domain(path, &reader, gain)?;
    // An integer file is the camera's own counts: the calibrated mosaic (a float plane in unit-range units) is not the
    // file's domain, so the file's own read decides (its green sites if it is a Bayer file, else its plane 1 or only
    // plane) and the mosaic is left unread, said once.
    let mosaic = match (mosaic, raw.is_some()) {
        (Some(input), true) => {
            warn!(
                path = %path.display(),
                mosaic = %input.path.display(),
                "measure: an integer-sample frame is measured on its own read; the calibrated mosaic is not used"
            );
            None
        }
        (m, _) => m,
    };
    let mosaic_plane: Option<(Vec<f32>, BayerPattern)> = match mosaic {
        Some(input) => {
            if cancel.load(Ordering::Relaxed) {
                return Err(IntegrationError::Cancelled);
            }
            let mreader = PlaneReader::open(input.path).map_err(|e| {
                error!(
                    path = %path.display(),
                    mosaic = %input.path.display(),
                    error = %e,
                    "measure: the calibrated mosaic could not be opened"
                );
                e
            })?;
            if (mreader.width(), mreader.height(), mreader.channels()) != (w, h, 1) {
                error!(
                    path = %path.display(),
                    mosaic = %input.path.display(),
                    "measure: the calibrated mosaic is not one plane of the frame's size; the measurement is refused"
                );
                return Err(IntegrationError::Io(std::io::Error::other(format!(
                    "{}: the mosaic {} is {}x{}x{}, the frame is {}x{}x{}",
                    path.display(),
                    input.path.display(),
                    mreader.width(),
                    mreader.height(),
                    mreader.channels(),
                    w,
                    h,
                    n
                ))));
            }
            let data = mreader.read_plane(0).map_err(|e| {
                error!(
                    path = %path.display(),
                    mosaic = %input.path.display(),
                    error = %e,
                    "measure: the calibrated mosaic could not be read"
                );
                e
            })?;
            Some((data, input.pattern))
        }
        None => None,
    };
    // A raw Bayer file is measured on its green sites too, from the module's own read of the file.
    let mosaic_ref = mosaic_plane.as_ref().map(|(d, p)| (d.as_slice(), *p)).or_else(|| {
        raw.as_ref().and_then(|r| match &r.planes {
            sm::raw::RawPlanes::Cfa { mosaic, pattern } => Some((mosaic.as_slice(), *pattern)),
            _ => None,
        })
    });
    // `cancel` is checked before each read; a plane is read at most twice. One plane is held at a time, two while the
    // border of a colour light is read.
    let mut read_ms = vec![0u64; n];
    let mut guard = ReadGuard::new(path);
    let _span = tracing::debug_span!("measure_frame", path = %path.display()).entered();
    let mut read = |plane: usize| match raw.as_ref().and_then(|r| raw_plane(r, plane)) {
        Some(data) => {
            if cancel.load(Ordering::Relaxed) {
                return Err(IntegrationError::Cancelled);
            }
            guard.check()?;
            Ok(Cow::Borrowed(data))
        }
        None => read_guarded(&reader, &mut guard, cancel, &mut read_ms, plane),
    };
    // The list's plane is read first and kept for the list: a light without a border costs no second read.
    let list_p = list_plane(n);
    let mut list_data = None;
    let covered = if mosaic_ref.is_some() {
        None
    } else {
        let list = list_data.insert(read(list_p)?);
        sm::domain::covered_pixels(n, w, h, |k| match k {
            0 => Ok(Cow::Borrowed(&**list)),
            k if k <= list_p => read(k - 1),
            k => read(k),
        })?
    };
    if let Some(c) = &covered {
        let share = c.iter().filter(|&&c| c).count() as f64 / c.len() as f64;
        debug!(path = %path.display(), covered_share = share, "measure: the light does not fill its canvas");
    }
    let noise = light_pixel_noise(n, covered.is_some());
    let planes =
        measure_planes_in_domain(n, w, h, opts, pool, noise, domain, mosaic_ref, &|_| covered.as_deref(), |plane| {
            match list_data.take_if(|_| plane == list_p) {
                Some(data) => Ok(data),
                None => read(plane),
            }
        })?;
    Ok(assemble_frame(path, bare_egain, w, h, planes, &read_ms, start.elapsed()))
}

/// Plane `p` of a raw file: a mono file's plane, a mosaic's (its green sites are read from the same samples) or a colour
/// file's plane `p`.
pub(crate) fn raw_plane(frame: &sm::raw::RawFrame, p: usize) -> Option<&[f32]> {
    match &frame.planes {
        sm::raw::RawPlanes::Mono(v) => Some(v),
        sm::raw::RawPlanes::Cfa { mosaic, .. } => Some(mosaic),
        sm::raw::RawPlanes::Rgb(planes) => planes.get(p).map(Vec::as_slice),
    }
}

/// The domain the file's plane is in (Task 11x A3; DOMAIN rulings r1 / r2): the file's SAMPLE FORMAT decides, as the
/// star-measurement module's one function on a file does ([`sm::raw::read_measurement_frame`]).
///
/// - An integer format (FITS `BITPIX` 8, 16, 32) is the camera's counts, [`sm::Domain::RawAdu`]; the module's reader
///   gives the plane (its clip and full scale) and the header's `EGAIN` (e- per ADU), returned with the
///   domain. A colour file (three planes) is read the same way, and measured on its plane 1 with Analysis's colour options.
/// - A float format (`BITPIX` -32, -64) is [`sm::Domain::Calibrated`]: starloom writes every calibrated light as float,
///   so those are the frames starloom, or the host, calibrated. Its full scale is the camera's ceiling when the file
///   states one ([`CEILING_CARD`]). Its gain, when the host states none, is the header's [`GAIN_CARD`], else `EGAIN` in
///   the data's units (e- per ADU of the 16-bit camera times 65535 per unit).
///
/// The host's gain wins when given, in either domain (e- per ADU for a raw file, per calibrated unit for a float one).
///
/// The last item is whether the gain is such an `EGAIN` alone, which is not stated in the file's own unit
/// ([`ChannelMeasurement::uncertain_gain_e_per_unit`]).
pub(crate) fn file_domain(
    path: &Path,
    reader: &PlaneReader,
    gain: Option<f64>,
) -> Result<(sm::Domain, Option<sm::raw::RawFrame>, bool), IntegrationError> {
    use astroimage::stored::SampleKind;
    match reader.kind() {
        SampleKind::F32Be { .. } | SampleKind::F64Be { .. } | SampleKind::F32Le => {
            let (gain_e_per_unit, bare_egain) = match gain {
                Some(_) => (gain, false),
                None => header_gain_per_unit(path).map_or((None, false), |(g, bare)| (Some(g), bare)),
            };
            Ok((sm::Domain::Calibrated { gain_e_per_unit, ceiling: header_ceiling(path) }, None, bare_egain))
        }
        SampleKind::U8 { .. } | SampleKind::I16Be { .. } | SampleKind::I32Be { .. } => {
            let mut frame = sm::raw::read_raw_frame(path).map_err(|e| {
                error!(path = %path.display(), error = %format!("{e:#}"), "measure: the raw frame could not be read");
                IntegrationError::Decode(format!("{}: {e:#}", path.display()))
            })?;
            if let (Some(g), sm::Domain::RawAdu { gain_e_per_adu, .. }) = (gain, &mut frame.domain) {
                *gain_e_per_adu = Some(g);
            }
            Ok((frame.domain, Some(frame), false))
        }
    }
}

/// A float file's gain by its header, in e- per calibrated unit, and whether it is the camera's `EGAIN` alone:
/// [`GAIN_CARD`], else `EGAIN` x [`ADU_SCALE`]; `None` when the header has neither, is unreadable (logged) or the figure is
/// not positive.
fn header_gain_per_unit(path: &Path) -> Option<(f64, bool)> {
    match astroimage::header::read_header_key_map(path) {
        Ok(map) => {
            let stated = |key| map.number(key).filter(|g| g.is_finite() && *g > 0.0);
            let bare = || stated("EGAIN").map(|g| (g * f64::from(ADU_SCALE), true));
            stated(GAIN_CARD).map(|g| (g, false)).or_else(bare)
        }
        Err(e) => {
            warn!(path = %path.display(), error = %format!("{e:#}"), "measure: the header could not be read; no stated gain");
            None
        }
    }
}

/// A float file's camera ceiling, its [`CEILING_CARD`] in the file's unit; `None` when it has none, the header is
/// unreadable (logged) or the value is no level of the unit range. Only starloom's own card is read: a `SATURATE` or
/// `DATAMAX` of another program states a unit of its own.
fn header_ceiling(path: &Path) -> Option<f64> {
    match astroimage::header::read_header_key_map(path) {
        Ok(map) => map.number(CEILING_CARD).filter(|c| c.is_finite() && *c > 0.0 && *c <= 1.0),
        Err(e) => {
            warn!(path = %path.display(), error = %format!("{e:#}"), "measure: the header could not be read; no stated ceiling");
            None
        }
    }
}

/// The Measure stage measures calibrated sensor frames (ruling C-10): one plane is white, a debayered 3-plane frame
/// is mixed. A mono light with an empty border (`moved`) was aligned by another program, and its pixels are interpolated.
fn light_pixel_noise(n: usize, moved: bool) -> sm::PixelNoise {
    match n {
        1 if moved => sm::PixelNoise::Resampled,
        1 => sm::PixelNoise::White,
        3 => sm::PixelNoise::Mixed,
        _ => sm::PixelNoise::Unknown,
    }
}

/// One plane of the frame for the measurement: `cancel` checked first, the read guard's identity check, the read
/// timed into `read_ms[plane]`.
fn read_guarded(
    reader: &PlaneReader,
    guard: &mut ReadGuard<'_>,
    cancel: &AtomicBool,
    read_ms: &mut [u64],
    plane: usize,
) -> Result<Cow<'static, [f32]>, IntegrationError> {
    if cancel.load(Ordering::Relaxed) {
        return Err(IntegrationError::Cancelled);
    }
    guard.check()?;
    let t = Instant::now();
    let data = reader.read_plane(plane)?;
    read_ms[plane] += t.elapsed().as_millis() as u64;
    Ok(Cow::Owned(data))
}


/// The measured planes as the frame's [`FrameMeasurement`] and its one list of fits, with the frame adapter's per-plane
/// log line (`"frame plane measured"`). `bare_egain` = the gain it was measured with is no stated one ([`file_domain`]).
fn assemble_frame(
    path: &Path,
    bare_egain: bool,
    w: usize,
    h: usize,
    planes: Vec<MeasuredPlane>,
    read_ms: &[u64],
    elapsed: Duration,
) -> (FrameMeasurement, Vec<StarFit>) {
    let mut channels = Vec::with_capacity(planes.len());
    let mut list: Vec<StarFit> = Vec::new();
    let mut gain_e_per_unit = None;
    for (plane, measured) in planes.into_iter().enumerate() {
        let pm = measured.measurement;
        let mut m = pm.channel;
        m.timings.read_ms = read_ms[plane];
        debug!(
            path = %path.display(),
            plane,
            stars_detected = m.stars_detected,
            stars_fitted = m.stars_fitted,
            stars_refused = m.stars_refused,
            whole = m.whole,
            beta = m.beta,
            fwhm_px = m.fwhm_px,
            eccentricity = m.eccentricity,
            noise = m.noise,
            psf_signal_weight = m.psf_signal_weight,
            psf_snr = m.psf_snr,
            read_ms = m.timings.read_ms,
            duration_ms = measured.wall_ms,
            "frame plane measured"
        );
        let stated = pm.gain.filter(|_| pm.gain_source == sm::GainSource::Stated).map(|g| g * f64::from(ADU_SCALE));
        if bare_egain {
            m.uncertain_gain_e_per_unit = stated;
        }
        if plane == 0 {
            list = pm.fits;
            gain_e_per_unit = stated.filter(|_| !bare_egain);
        }
        channels.push(m);
    }
    (
        FrameMeasurement {
            width: w,
            height: h,
            channels,
            duration_ms: elapsed.as_millis() as u64,
            gain_e_per_unit,
        },
        list,
    )
}


#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::{add_noise, fixture_field, gaussian_field};

    const RGGB: BayerPattern = BayerPattern::Rggb;

    /// The frame's fits as a Debug string: a fit without a ring sky carries NaN, which `==` never matches.
    fn dbg_fits(fits: &[StarFit]) -> String {
        format!("{fits:?}")
    }

    fn measure_planes(
        planes: &[&[f32]],
        w: usize,
        h: usize,
        opts: &MeasureOptions,
        pixel_noise: sm::PixelNoise,
        mosaic: Option<(&[f32], BayerPattern)>,
    ) -> Vec<MeasuredPlane> {
        measure_planes_diagnosed(
            planes.len(),
            w,
            h,
            opts,
            None,
            pixel_noise,
            None,
            mosaic,
            |p| Ok::<_, std::convert::Infallible>(Cow::Borrowed(planes[p])),
        )
        .unwrap()
    }

    /// A dense synthetic field for the registration budget: `nx` x `ny` round Moffat stars (FWHM 4 px, beta 4) on a
    /// jittered grid, amplitudes 0.10 to 0.30 of full scale, background 0.08, noise 0.002.
    fn dense_field(nx: usize, ny: usize, seed: u64) -> (Vec<f32>, usize, usize) {
        let (step, margin) = (28.0, 30.0);
        let (w, h) = (2 * margin as usize + nx * step as usize, 2 * margin as usize + ny * step as usize);
        let mut rng = crate::geometry::ransac::SplitMix64(seed);
        let mut stars = Vec::new();
        for j in 0..ny {
            for i in 0..nx {
                let x = margin + (i as f64 + 0.5) * step + (rng.next_f64() - 0.5) * 8.0;
                let y = margin + (j as f64 + 0.5) * step + (rng.next_f64() - 0.5) * 8.0;
                stars.push((x, y, 0.1 + 0.2 * rng.next_f64()));
            }
        }
        let mut d = crate::test_support::moffat_stars_field(w, h, &stars, 4.0, 4.0, 0.08);
        add_noise(&mut d, 0.002, seed + 100);
        (d, w, h)
    }

    /// Athenaeum #161: Measure carries the light of a second image beside every star, and the gross bar, when it is set to
    /// Analysis' limit, reads it. Drawn fields of 150 round stars, each with a second image 20 px away that holds the given
    /// share of the light: 3 and 6 % drop no frame, 10 and 30 % drop it.
    #[test]
    fn a_second_image_beside_every_star_is_carried_and_dropped_over_the_bar() {
        use crate::stacking::weights::{gross_fault, GrossFault, SelectionConfig};
        let on = SelectionConfig { max_second_image_light: Some(0.06), ..Default::default() };
        for (share, dropped) in [(0.0, false), (0.03, false), (0.06, false), (0.10, true), (0.30, true)] {
            let (data, w, h) = second_image_field(share, |_| true);
            let opts = MeasureOptions::for_test(9000);
            let mono = as_frame(&measure_planes(&[&data], w, h, &opts, sm::PixelNoise::White, None)[0].measurement, w, h);
            let light = mono.channels[0].second_image_light;
            assert_eq!(gross_fault(&mono, &SelectionConfig::default()), None, "{share}: off by default");
            match gross_fault(&mono, &on) {
                Some(GrossFault::SecondImage { light: l, .. }) => {
                    assert!(dropped, "{share}: dropped at {l}");
                    assert_eq!(Some(l), light);
                    assert!((l - share).abs() < 0.25 * share, "{share} reads {l}");
                }
                other => assert!(other.is_none() && !dropped, "{share}: {other:?}, light {light:?}"),
            }
        }
    }

    /// Athenaeum #161: what stands beside some stars only drops no frame: a second star beside every fifth star of a good
    /// frame, and one satellite across a good frame.
    #[test]
    fn doubled_stars_here_and_there_and_a_satellite_drop_no_frame() {
        use crate::stacking::weights::{gross_fault, SelectionConfig};
        let on = SelectionConfig { max_second_image_light: Some(0.06), ..Default::default() };
        let opts = MeasureOptions::for_test(9000);
        let some = second_image_field(0.30, |k| k % 5 == 0);
        let mut satellite = second_image_field(0.0, |_| false);
        let (w, h) = (satellite.1, satellite.2);
        for i in 0..4 * w {
            let (x, y) = (i as f64 / 4.0, 40.0 + 0.6 * i as f64 / 4.0);
            for (dy, v) in [(-1.0, 0.1), (0.0, 0.2), (1.0, 0.1)] {
                let (px, py) = (x as usize, (y + dy) as usize);
                if py < h {
                    let at = &mut satellite.0[py * w + px];
                    *at = at.max(0.08 + v);
                }
            }
        }
        for (what, (data, w, h)) in [("a double here and there", some), ("a satellite", satellite)] {
            let m = as_frame(&measure_planes(&[&data], w, h, &opts, sm::PixelNoise::White, None)[0].measurement, w, h);
            assert!(m.is_measured(), "premise: {what}");
            assert_eq!(gross_fault(&m, &on), None, "{what}: {:?}", m.channels[0].second_image_light);
        }
    }

    /// The one-plane frame of a measured plane.
    fn as_frame(m: &PlaneMeasurement, w: usize, h: usize) -> FrameMeasurement {
        FrameMeasurement { width: w, height: h, channels: vec![m.channel.clone()], duration_ms: 0, gain_e_per_unit: None }
    }

    /// 150 round Moffat stars (FWHM 4 px) on a jittered grid; each star `doubled` picks has a second image at (16, 12) px
    /// that holds `share` of the light of the two.
    fn second_image_field(share: f64, doubled: impl Fn(usize) -> bool) -> (Vec<f32>, usize, usize) {
        let (nx, ny, step, margin) = (15, 10, 64.0, 40.0);
        let (w, h) = (2 * margin as usize + nx * step as usize, 2 * margin as usize + ny * step as usize);
        let mut rng = crate::geometry::ransac::SplitMix64(161);
        let mut stars = Vec::new();
        for k in 0..nx * ny {
            let x = margin + ((k % nx) as f64 + 0.5) * step + (rng.next_f64() - 0.5) * 40.0;
            let y = margin + ((k / nx) as f64 + 0.5) * step + (rng.next_f64() - 0.5) * 40.0;
            let amp = 0.1 + 0.3 * rng.next_f64();
            stars.push((x, y, amp));
            if share > 0.0 && doubled(k) {
                stars.push((x + 16.0, y + 12.0, amp * share / (1.0 - share)));
            }
        }
        let mut d = crate::test_support::moffat_stars_field(w, h, &stars, 4.0, 4.0, 0.08);
        add_noise(&mut d, 0.001, 261);
        (d, w, h)
    }

    /// Athenaeum #37: a star limit under twice registration's budget still hands registration its budget. The config
    /// builds the options (`AlgorithmConfig::measure_options`, the block's floor is `registration.maxStars`); on a dense
    /// field at a limit of 100 and a budget of 300, the registration stars (`stars_from_fits` of the list, the whole
    /// flag the measurement's) number the budget, where the limit alone gave the block of about half the limit.
    /// Mono and an OSC mosaic's green sites.
    #[test]
    fn a_limit_under_the_registration_budget_still_gives_registration_its_budget() {
        use crate::stacking::config::AlgorithmConfig;
        use crate::stacking::register::detect::stars_from_fits;
        use crate::stacking::register::DetectionConfig;
        let (data, w, h) = dense_field(30, 20, 5);
        let mut cfg = AlgorithmConfig::default();
        cfg.measurement.max_stars = 100;
        cfg.registration.max_stars = 300;
        let opts = cfg.measure_options();
        assert_eq!((opts.max_stars, opts.block_floor.stars), (100, 300));
        let without = MeasureOptions { block_floor: sm::BlockFloor::NONE, ..opts };
        let det = DetectionConfig::default();
        let budget = cfg.registration.max_stars;
        let read = |m: &PlaneMeasurement| stars_from_fits(&m.fits, m.channel.whole, &det, budget).len();

        // mono
        let with = &measure_planes(&[&data], w, h, &opts, sm::PixelNoise::White, None)[0].measurement;
        let alone = &measure_planes(&[&data], w, h, &without, sm::PixelNoise::White, None)[0].measurement;
        assert!(!with.channel.whole && !alone.channel.whole, "the limit binds");
        assert_eq!(read(with), budget, "mono: registration has its budget");
        assert!(read(alone) < budget / 2, "mono: the limit alone gave it {} of {budget}", read(alone));
        // the figures are the limit's own: the rest keeps its N - ceil(N / 2) voters
        let rest = |m: &PlaneMeasurement| m.fits.iter().filter(|f| f.flags.voter() && !f.flags.block()).count();
        assert_eq!((rest(with), rest(alone)), (50, 50));

        // OSC: the mosaic's green sites
        let planes: Vec<Vec<f32>> = (0..3u64)
            .map(|p| {
                let mut d = data.clone();
                add_noise(&mut d, 0.002, 70 + p);
                d
            })
            .collect();
        let refs: Vec<&[f32]> = planes.iter().map(Vec::as_slice).collect();
        let with = &measure_planes(&refs, w, h, &opts, sm::PixelNoise::Mixed, Some((&data, RGGB)))[0].measurement;
        let alone = &measure_planes(&refs, w, h, &without, sm::PixelNoise::Mixed, Some((&data, RGGB)))[0].measurement;
        assert!(!with.channel.whole && !alone.channel.whole, "the limit binds");
        assert_eq!(read(with), budget, "OSC: registration has its budget");
        assert!(read(alone) < budget / 2, "OSC: the limit alone gave it {} of {budget}", read(alone));
        assert_eq!((rest(with), rest(alone)), (50, 50));
    }

    /// Athenaeum #37, Codex r2 P2-3 and P1-1: the budget reaches registration through the stored list. The dense field
    /// is measured at a limit of 100 with a budget of 300 (under twice it), of 40 (under half the limit: the floor holds
    /// there too) and at 400 with 150, written with `write_fits` and read back with `read_fits` (every width and residual
    /// rounded to `f32`): registration's stars from the read-back list number the budget.
    #[test]
    fn the_budget_reaches_registration_through_a_stored_list() {
        use crate::stacking::config::AlgorithmConfig;
        use crate::stacking::fits_artifact::{read_fits, write_fits};
        use crate::stacking::register::detect::stars_from_fits;
        let (data, w, h) = dense_field(30, 20, 5);
        let dir = tempfile::tempdir().unwrap();
        for (n, b) in [(100usize, 300usize), (100, 40), (400, 150)] {
            let mut cfg = AlgorithmConfig::default();
            cfg.measurement.max_stars = n;
            cfg.registration.max_stars = b;
            let m = &measure_planes(&[&data], w, h, &cfg.measure_options(), sm::PixelNoise::White, None)[0].measurement;
            assert!(!m.channel.whole, "N {n}: the limit binds");
            let path = dir.path().join(format!("n{n}-b{b}.athf"));
            write_fits(&path, m.channel.whole, &m.fits).unwrap();
            let back = read_fits(&path).unwrap();
            let det = cfg.registration.detection;
            assert_eq!(stars_from_fits(&back.fits, back.whole, &det, b).len(), b, "N {n} B {b}: the read-back list's budget");
        }
    }

    /// Athenaeum #37, Codex r1 P1-1: the floor counts what registration keeps. A dense field whose brightest 200 stars
    /// are jerked (a second image of 0.45 beside each, which the one-star model leaves over: a `1 / residual` of about 115)
    /// at a registration cut of 150, a limit of 100 and a budget of 300: a floor that counted voters (the block's first 300)
    /// left registration the clean ones among them, about a third of its budget; the floor that counts registration's own
    /// cut goes on into the clean stars and gives it 300. Mono and an OSC mosaic.
    #[test]
    fn a_limit_under_the_registration_budget_gives_the_budget_after_registrations_cut_where_voters_fail_it() {
        use crate::stacking::config::AlgorithmConfig;
        use crate::stacking::register::detect::stars_from_fits;
        use crate::test_support::{moffat_field, MoffatStar};
        let (nx, ny, seed) = (30usize, 20usize, 6u64);
        let (step, margin) = (28.0, 30.0);
        let (w, h) = (2 * margin as usize + nx * step as usize, 2 * margin as usize + ny * step as usize);
        let alpha = 4.0 / (2.0 * (2f64.powf(0.25) - 1.0).sqrt());
        let mut rng = crate::geometry::ransac::SplitMix64(seed);
        let mut stars = Vec::new();
        for k in 0..nx * ny {
            let (i, j) = (k % nx, k / nx);
            let x = margin + (i as f64 + 0.5) * step + (rng.next_f64() - 0.5) * 8.0;
            let y = margin + (j as f64 + 0.5) * step + (rng.next_f64() - 0.5) * 8.0;
            let jerked = k < 200;
            let amp = if jerked { 0.35 + 0.1 * rng.next_f64() } else { 0.1 + 0.2 * rng.next_f64() };
            stars.push(MoffatStar { x, y, amp, alpha_x: alpha, alpha_y: alpha, theta: 0.0 });
            if jerked {
                stars.push(MoffatStar { x: x + 2.4, y, amp: 0.45 * amp, alpha_x: alpha, alpha_y: alpha, theta: 0.0 });
            }
        }
        let mut data = moffat_field(w, h, &stars, 4.0, 0.08);
        add_noise(&mut data, 0.0004, seed + 100);
        let mut cfg = AlgorithmConfig::default();
        cfg.measurement.max_stars = 100;
        cfg.registration.max_stars = 300;
        cfg.registration.detection.min_snr = 150.0;
        let opts = cfg.measure_options();
        // I1's floor: the same budget counted in voters, whatever registration cuts
        let by_voters = MeasureOptions { block_floor: sm::BlockFloor { min_fit_snr: 0.0, ..opts.block_floor }, ..opts };
        let det = cfg.registration.detection;
        let budget = cfg.registration.max_stars;
        let read = |m: &PlaneMeasurement| stars_from_fits(&m.fits, m.channel.whole, &det, budget).len();

        let with = &measure_planes(&[&data], w, h, &opts, sm::PixelNoise::White, None)[0].measurement;
        let counted = &measure_planes(&[&data], w, h, &by_voters, sm::PixelNoise::White, None)[0].measurement;
        assert!(!with.channel.whole && !counted.channel.whole, "the limit binds");
        assert_eq!(read(with), budget, "mono: registration has its budget after its cut");
        assert!(read(counted) < budget * 2 / 3, "mono: counted in voters it had {} of {budget}", read(counted));
        // the block grew, and the rest still keeps its own N - ceil(N / 2) voters
        let rest = |m: &PlaneMeasurement| m.fits.iter().filter(|f| f.flags.voter() && !f.flags.block()).count();
        assert_eq!((rest(with), rest(counted)), (50, 50));
        assert!(with.fits.iter().filter(|f| f.flags.block()).count() > counted.fits.iter().filter(|f| f.flags.block()).count());

        let planes: Vec<Vec<f32>> = (0..3u64)
            .map(|p| {
                let mut d = data.clone();
                add_noise(&mut d, 0.002, 80 + p);
                d
            })
            .collect();
        let refs: Vec<&[f32]> = planes.iter().map(Vec::as_slice).collect();
        let with = &measure_planes(&refs, w, h, &opts, sm::PixelNoise::Mixed, Some((&data, RGGB)))[0].measurement;
        let counted = &measure_planes(&refs, w, h, &by_voters, sm::PixelNoise::Mixed, Some((&data, RGGB)))[0].measurement;
        assert_eq!(read(with), budget, "OSC: registration has its budget after its cut");
        assert!(read(counted) < budget * 2 / 3, "OSC: counted in voters it had {} of {budget}", read(counted));
    }

    #[test]
    fn a_mono_frame_is_measured_as_one_white_plane() {
        let (data, w, h) = fixture_field(7, 1.0, 0.002);
        let got = measure_planes(&[&data], w, h, &MeasureOptions::for_test(9_000), sm::PixelNoise::White, None);
        assert_eq!(got.len(), 1);
        // The module's own one-plane read with the record's options: the same list, bit for bit.
        let m = sm::measure_plane(&data, w, h, &sm::MeasureOptions::with_limit(9_000), None);
        let fits: Vec<StarFit> = m.accepted().map(|s| s.fit.clone()).collect();
        assert!(fits.len() > 100, "{} fits", fits.len());
        assert_eq!(dbg_fits(&got[0].measurement.fits), dbg_fits(&fits));
        let ch = &got[0].measurement.channel;
        assert_eq!(ch.fwhm_px.map(f64::to_bits), m.frame.fwhm_px.map(f64::to_bits));
        assert_eq!(ch.eccentricity.map(f64::to_bits), m.frame.eccentricity.map(f64::to_bits));
        assert!(ch.fwhm_px.is_some() && ch.whole);
        assert_eq!(ch.noise.to_bits(), (m.noise.sigma / ADU_SCALE as f64).to_bits());
    }

    #[test]
    fn an_osc_frame_is_measured_on_its_mosaic_green_sites() {
        let (mosaic, w, h) = fixture_field(8, 1.0, 0.002);
        let planes: Vec<Vec<f32>> = (0..3u64)
            .map(|p| {
                let mut d = mosaic.clone();
                add_noise(&mut d, 0.002, 40 + p);
                d
            })
            .collect();
        let refs: Vec<&[f32]> = planes.iter().map(Vec::as_slice).collect();
        let opts = MeasureOptions::for_test(9_000);
        let got = measure_planes(&refs, w, h, &opts, sm::PixelNoise::Mixed, Some((&mosaic, RGGB)));
        let sopts = star_options(&opts, 3, sm::PixelNoise::Mixed, sm::Domain::default());
        let m = sm::green::measure_green_sites(&mosaic, w, h, RGGB, &sopts, None);
        let fits: Vec<StarFit> = m.accepted().map(|s| s.fit.clone()).collect();
        assert!(!fits.is_empty());
        for g in &got {
            assert_eq!(dbg_fits(&g.measurement.fits), dbg_fits(&fits));
            assert_eq!(g.measurement.channel.whole, m.whole);
            assert_eq!(
                g.measurement.channel.fwhm_px.map(f64::to_bits),
                m.frame.fwhm_px.map(f64::to_bits)
            );
        }
    }

    #[test]
    fn a_three_plane_frame_without_mosaic_is_measured_on_plane_1() {
        let (g, w, h) = fixture_field(9, 1.0, 0.002);
        // Planes 0 and 2 carry no star at all: the list can only come from plane 1.
        let mut r = vec![0.08f32; w * h];
        add_noise(&mut r, 0.002, 51);
        let mut b = vec![0.08f32; w * h];
        add_noise(&mut b, 0.002, 52);
        let opts = MeasureOptions::for_test(9_000);
        let got = measure_planes(&[&r, &g, &b], w, h, &opts, sm::PixelNoise::Mixed, None);
        let sopts = star_options(&opts, 3, sm::PixelNoise::Mixed, sm::Domain::default());
        assert!(sopts.colour && sopts.cfa_site_share == Some(0.5), "what the released path stated for this image");
        let m = sm::measure_plane(&g, w, h, &sopts, None);
        let fits: Vec<StarFit> = m.accepted().map(|s| s.fit.clone()).collect();
        assert!(fits.len() > 50, "{} fits", fits.len());
        for p in &got {
            assert_eq!(dbg_fits(&p.measurement.fits), dbg_fits(&fits));
            assert_eq!(p.measurement.channel.stars_fitted.to_bits(), (fits.len() as f64).to_bits());
        }
    }

    #[test]
    fn osc_channels_carry_the_same_star_fields_and_their_own_noise() {
        let (mosaic, w, h) = fixture_field(10, 1.0, 0.002);
        let sigmas = [0.002f32, 0.004, 0.008];
        let planes: Vec<Vec<f32>> = sigmas
            .iter()
            .enumerate()
            .map(|(p, &s)| {
                let mut d = vec![0.08f32; w * h];
                add_noise(&mut d, s, 60 + p as u64);
                d
            })
            .collect();
        let refs: Vec<&[f32]> = planes.iter().map(Vec::as_slice).collect();
        let got = measure_planes(&refs, w, h, &MeasureOptions::for_test(9_000), sm::PixelNoise::Mixed, Some((&mosaic, RGGB)));
        let c: Vec<&ChannelMeasurement> = got.iter().map(|g| &g.measurement.channel).collect();
        for k in 1..3 {
            assert_eq!(c[k].stars_fitted.to_bits(), c[0].stars_fitted.to_bits());
            assert_eq!(c[k].stars_detected, c[0].stars_detected);
            assert_eq!(c[k].fwhm_px.map(f64::to_bits), c[0].fwhm_px.map(f64::to_bits));
            assert_eq!(c[k].eccentricity.map(f64::to_bits), c[0].eccentricity.map(f64::to_bits));
            assert_eq!(c[k].tflux.to_bits(), c[0].tflux.to_bits());
            assert_eq!(c[k].psf_signal_weight.to_bits(), c[0].psf_signal_weight.to_bits());
            assert_eq!(c[k].psf_snr.to_bits(), c[0].psf_snr.to_bits());
        }
        // Each plane reads its own noise: it grows with the sigma the plane was made with.
        assert!(c[0].noise < c[1].noise && c[1].noise < c[2].noise, "{} {} {}", c[0].noise, c[1].noise, c[2].noise);
    }

    #[test]
    fn a_frame_under_ten_voters_has_no_fwhm_eccentricity_or_beta() {
        let stars: Vec<(f64, f64, f64)> = (0..6).map(|i| (60.0 + 70.0 * i as f64, 100.0 + 30.0 * i as f64, 0.3)).collect();
        let mut data = gaussian_field(480, 320, &stars, 1.8, 0.08);
        add_noise(&mut data, 0.002, 71);
        let got = measure_planes(&[&data], 480, 320, &MeasureOptions::for_test(9_000), sm::PixelNoise::White, None);
        let ch = &got[0].measurement.channel;
        assert!(ch.stars_fitted >= 4.0, "the stars are fitted: {}", ch.stars_fitted);
        assert_eq!((ch.fwhm_px, ch.eccentricity, ch.beta), (None, None, None));
        // The frame says it is not measured: the figures are absent, never a 0.0.
        let fm = FrameMeasurement { width: 480, height: 320, channels: vec![ch.clone()], duration_ms: 0, gain_e_per_unit: None };
        assert_eq!((fm.mean_fwhm_px_measured(), fm.mean_eccentricity_measured()), (None, None));
        assert!(!fm.is_measured());
    }

    /// A plane as the group fold sees it: `fwhm` Some = measured (10 or more voters), `c` its own aperture correction.
    fn plane_with(c: Option<f64>, fwhm: Option<f64>) -> ChannelMeasurement {
        ChannelMeasurement {
            stars_fitted: 400.0,
            stars_unsaturated: 380.0,
            fwhm_px: fwhm,
            aperture_correction: c,
            aperture_se: c.map(|_| 0.01),
            aperture_stars: c.map(|_| 20),
            tflux: 1.0,
            tmean_flux: 1.0,
            psf_signal_weight: 1.0,
            psf_snr: 1.0,
            ..ChannelMeasurement::default()
        }
    }

    /// Task 11x A2: floor (i) is a MEASURED mono plane whose signals carry `c = 1` and whose own `c` is missing.
    #[test]
    fn only_a_measured_plane_with_no_c_is_at_floor() {
        assert!(plane_with(None, Some(3.0)).at_floor(), "measured, no c: floor");
        assert!(!plane_with(Some(1.2), Some(3.0)).at_floor(), "has a c");
        assert!(!plane_with(None, None).at_floor(), "a 5-voter plane is not measured, never floor");
        let mut none = plane_with(None, Some(3.0));
        none.stars_fitted = 0.0;
        none.fwhm_px = None;
        assert!(!none.at_floor(), "no fit at all");
    }

    /// Task 11x A2 (b): an OSC channel's `c` is reported, never applied; it never takes the group's, so a frame with
    /// 3 qualifiers is not floored and does not outweigh its peers.
    #[test]
    fn an_osc_channel_with_no_c_never_takes_the_groups_and_is_not_at_floor() {
        let osc = |c: Option<f64>| ChannelMeasurement {
            aperture_correction_reported_only: true,
            ..plane_with(c, Some(3.0))
        };
        let (mut a, mut b, mut c) = (osc(Some(1.20)), osc(Some(1.30)), osc(None));
        assert!(!c.at_floor());
        assert!(substitute_group_c(&mut [&mut a, &mut b, &mut c]).is_none());
        assert_eq!((c.tflux, c.psf_signal_weight, c.aperture_correction_group), (1.0, 1.0, None));
        let kept = channel_c_inputs([&a, &b, &c]);
        assert_eq!(channel_c_summary(&kept).count, 0, "no 'fewer than 5' warning fired on the mosaic");
    }

    /// Athenaeum issue #38 (Task 11x A2 (a), reworked): a frame under ten voters that kept fits is not a floor plane (it
    /// donates no `c` and is not counted at floor) but takes the group's `c` like one, so its PSF-family weight stands on
    /// the same correction; a plane with no fit at all takes nothing.
    #[test]
    fn a_frame_under_ten_voters_takes_the_group_c_and_is_not_counted_at_floor() {
        let (mut a, mut b) = (plane_with(Some(1.2), Some(3.0)), plane_with(Some(1.3), Some(3.0)));
        let mut floor = plane_with(None, Some(3.0));
        let mut few = plane_with(None, None);
        let mut starless = ChannelMeasurement { stars_fitted: 0.0, ..plane_with(None, None) };
        assert!(!few.at_floor() && few.takes_group_c(), "not floor, but takes the group c");
        assert!(!starless.takes_group_c(), "no fit at all: nothing to scale");
        let kept = channel_c_inputs([&a, &b, &floor, &few, &starless]);
        let summary = channel_c_summary(&kept);
        assert_eq!((summary.planes, summary.count), (2, 1), "only the measured plane at floor is counted");
        assert_eq!(summary.median, Some(1.25), "the not-measured plane donates no c");
        let got = substitute_group_c(&mut [&mut a, &mut b, &mut floor, &mut few, &mut starless]).expect("two planes take it");
        assert_eq!(got.1, 2, "the floor plane and the not-measured plane");
        assert!((got.0 - 1.25).abs() < 1e-12);
        assert_eq!(few.aperture_correction_group, Some(1.25));
        assert_eq!(few.aperture_correction, None, "the module's own c stays None");
        assert!((few.tflux - 1.25).abs() < 1e-12 && (few.tmean_flux - 1.25).abs() < 1e-12);
        assert!((few.psf_signal_weight - 1.25 * 1.25).abs() < 1e-12, "psf_signal_weight scales by m squared");
        assert!((few.psf_snr - 1.25 * 1.25).abs() < 1e-12);
        assert_eq!(starless.aperture_correction_group, None);
        assert_eq!((starless.tflux, starless.psf_signal_weight), (1.0, 1.0));
        assert_eq!(floor.aperture_correction_group, Some(1.25));
    }

    /// An OSC mosaic's not-measured plane never takes a group `c` (its signals never carried one to replace).
    #[test]
    fn a_not_measured_mosaic_plane_never_takes_the_group_c() {
        let osc = |c: Option<f64>, fwhm: Option<f64>| ChannelMeasurement {
            aperture_correction_reported_only: true,
            ..plane_with(c, fwhm)
        };
        let (mut a, mut b, mut few) = (osc(Some(1.2), Some(3.0)), osc(Some(1.3), Some(3.0)), osc(None, None));
        assert!(!few.takes_group_c());
        assert!(substitute_group_c(&mut [&mut a, &mut b, &mut few]).is_none());
    }

    #[test]
    fn a_mosaic_channel_says_its_c_is_reported_only_and_a_mono_plane_does_not() {
        let (mosaic, w, h) = fixture_field(8, 1.0, 0.002);
        let planes: Vec<Vec<f32>> = (0..3u64)
            .map(|p| {
                let mut d = mosaic.clone();
                add_noise(&mut d, 0.002, 40 + p);
                d
            })
            .collect();
        let refs: Vec<&[f32]> = planes.iter().map(Vec::as_slice).collect();
        let opts = MeasureOptions::for_test(9_000);
        let osc = measure_planes(&refs, w, h, &opts, sm::PixelNoise::Mixed, Some((&mosaic, RGGB)));
        assert!(osc.iter().all(|g| g.measurement.channel.aperture_correction_reported_only));
        let mono = measure_planes(&[&mosaic], w, h, &opts, sm::PixelNoise::White, None);
        assert!(!mono[0].measurement.channel.aperture_correction_reported_only);
    }

    /// Task 11x A2 / A4 / A7: what an old payload decodes to, and what a new one writes.
    #[test]
    fn old_payloads_decode_and_the_wire_keeps_the_unfitted_count_out() {
        let old: ChannelMeasurement = serde_json::from_str("{}").unwrap();
        assert!(!old.aperture_correction_reported_only, "an old payload's signals carry its c");
        // A payload before the one yardstick wrote 0.0 for a figure it did not measure.
        let unmeasured: ChannelMeasurement =
            serde_json::from_str(r#"{"fwhmPx": 0.0, "eccentricity": 0.0, "starsFitted": 5.0}"#).unwrap();
        assert_eq!((unmeasured.fwhm_px, unmeasured.eccentricity), (None, None));
        let round: ChannelMeasurement = serde_json::from_str(r#"{"fwhmPx": 2.5, "eccentricity": 0.0}"#).unwrap();
        assert_eq!((round.fwhm_px, round.eccentricity), (Some(2.5), Some(0.0)), "a measured round star stays");
        let json = serde_json::to_string(&plane_with(None, Some(3.0))).unwrap();
        assert!(!json.contains("starsUnfitted"), "{json}");
        assert!(!json.contains("eportedOnly"), "a plane whose signals carry c writes nothing new: {json}");
        let osc = ChannelMeasurement { aperture_correction_reported_only: true, ..plane_with(None, Some(3.0)) };
        let back: ChannelMeasurement = serde_json::from_str(&serde_json::to_string(&osc).unwrap()).unwrap();
        assert!(back.aperture_correction_reported_only);
    }

    /// A 16-bit FITS the way a camera writes it (BZERO 32768) with the given header cards.
    fn write_u16_fits(path: &Path, w: usize, h: usize, adu: &[u16], extra: &[(&str, &str)]) {
        write_u16_fits_planes(path, w, h, &[adu], extra);
    }

    /// As [`write_u16_fits`] with one or three planes (`NAXIS3` 3 for a debayered colour file).
    fn write_u16_fits_planes(path: &Path, w: usize, h: usize, planes: &[&[u16]], extra: &[(&str, &str)]) {
        use std::io::Write;
        let mut cards = vec![
            format!("{:<8}= {:>20}", "SIMPLE", "T"),
            format!("{:<8}= {:>20}", "BITPIX", 16),
            format!("{:<8}= {:>20}", "NAXIS", if planes.len() == 1 { 2 } else { 3 }),
            format!("{:<8}= {:>20}", "NAXIS1", w),
            format!("{:<8}= {:>20}", "NAXIS2", h),
        ];
        if planes.len() > 1 {
            cards.push(format!("{:<8}= {:>20}", "NAXIS3", planes.len()));
        }
        cards.push(format!("{:<8}= {:>20}", "BZERO", "32768.0"));
        cards.push(format!("{:<8}= {:>20}", "BSCALE", "1.0"));
        cards.extend(extra.iter().map(|(k, v)| format!("{k:<8}= {v:>20}")));
        cards.push("END".to_string());
        let mut bytes: Vec<u8> = cards.iter().flat_map(|c| format!("{c:<80}").into_bytes()).collect();
        bytes.resize(bytes.len().div_ceil(2880) * 2880, b' ');
        let mut data: Vec<u8> =
            planes.iter().flat_map(|p| p.iter().flat_map(|&v| ((i32::from(v) - 32768) as i16).to_be_bytes())).collect();
        data.resize(data.len().div_ceil(2880) * 2880, 0);
        let mut f = std::fs::File::create(path).unwrap();
        f.write_all(&bytes).unwrap();
        f.write_all(&data).unwrap();
    }

    /// A unit-range plane as 16-bit counts.
    fn as_adu(plane: &[f32]) -> Vec<u16> {
        plane.iter().map(|&v| (v * 65535.0).round().clamp(0.0, 65535.0) as u16).collect()
    }

    /// Athenaeum issue #143: a light that another program aligned holds exact zeros around its image. The noise, the sky and
    /// the stars are the image's, whatever share of the canvas is empty: read off a mono file and a colour file.
    /// The plane read whole, as it was before, is printed beside them and is far off.
    #[test]
    fn an_aligned_light_is_measured_on_its_image() {
        use crate::test_support::{add_noise, moffat_field, MoffatStar};
        const SIGMA: f64 = 0.001;
        let (w, h) = (1000usize, 700usize);
        let stars: Vec<MoffatStar> = (0..130)
            .map(|k| MoffatStar {
                x: 62.3 + 70.0 * (k % 13) as f64 + 0.37 * (k % 7) as f64,
                y: 35.2 + 68.0 * (k / 13) as f64 + 0.29 * (k % 5) as f64,
                amp: 0.02 + 0.004 * (k % 11) as f64,
                alpha_x: 2.4,
                alpha_y: 2.4,
                theta: 0.0,
            })
            .collect();
        let sky = moffat_field(w, h, &stars, 2.5, 0.02);
        let noisy = |seed: u64| {
            let mut d = sky.clone();
            add_noise(&mut d, SIGMA as f32, seed);
            d
        };
        let planes = [noisy(1), noisy(2), noisy(3)];
        let opts = MeasureOptions::for_test(1_000_000);
        let cancel = AtomicBool::new(false);
        let dir = tempfile::tempdir().unwrap();
        let file = |name: &str, planes: &[Vec<f32>]| {
            let path = dir.path().join(name);
            crate::fits_writer::write_fits_f32(&path, w, h, planes.len(), &planes.concat(), &[]).unwrap();
            measure_frame(&path, &opts, None, &cancel).unwrap().channels
        };
        let whole = measure_plane(&planes[0], w, h, &opts, None);
        for empty in [0.0, 0.12, 0.19, 0.24, 0.26, 0.40] {
            // moved to the right: the left of the canvas is empty
            let border = (empty * w as f64).round() as usize;
            let cut = planes.clone().map(|mut p| {
                p.iter_mut().enumerate().filter(|(i, _)| i % w < border).for_each(|(_, v)| *v = 0.0);
                p
            });
            let old: Result<_, std::convert::Infallible> =
                measure_planes_diagnosed(1, w, h, &opts, None, sm::PixelNoise::White, None, None, |_| {
                    Ok(Cow::Borrowed(&cut[0][..]))
                });
            let old = old.unwrap().remove(0).measurement.channel;
            let mono = file("mono.fits", &cut[..1]).remove(0);
            println!(
                "{:.0} % empty: noise of the plane read whole {:.2}, of its image {:.2}; weight {:.2} and {:.2} of the full frame's",
                100.0 * empty,
                old.noise / SIGMA,
                mono.noise / SIGMA,
                old.psf_signal_weight / whole.psf_signal_weight,
                mono.psf_signal_weight / whole.psf_signal_weight,
            );
            if border == 0 {
                let same = ChannelMeasurement { timings: old.timings.clone(), ..mono.clone() };
                assert_eq!(format!("{old:?}"), format!("{same:?}"), "a light that fills its canvas is what it was");
            }
            let there = stars.iter().filter(|s| s.x > border as f64 + 8.0).count();
            for c in file("colour.fits", &cut).iter().chain([&mono]) {
                assert!((c.noise / SIGMA - 1.0).abs() < 0.03, "{empty}: noise {}", c.noise);
                assert!((c.median / 0.02 - 1.0).abs() < 0.02, "{empty}: sky {}", c.median);
                assert!((0..=2).contains(&(c.stars_detected as i64 - there as i64)), "{empty}: {} of {there}", c.stars_detected);
            }
        }
    }

    /// Task 11x A3 (DOMAIN r1 / r2): an integer file is the camera's counts, `RawAdu`; a float file is `Calibrated`;
    /// the host's gain wins in either domain.
    #[test]
    fn the_domain_of_a_file_follows_its_sample_format_and_the_hosts_gain_wins() {
        let dir = tempfile::tempdir().unwrap();
        let adu: Vec<u16> = (0..64 * 64).map(|i| 1000 + (i % 97) as u16).collect();
        let raw = dir.path().join("raw16.fits");
        write_u16_fits(&raw, 64, 64, &adu, &[("EGAIN", "0.25")]);
        let reader = PlaneReader::open(&raw).unwrap();
        let (domain, frame, bare) = file_domain(&raw, &reader, None).unwrap();
        assert!(!bare, "whole numbers show their shift");
        assert!(frame.is_some(), "the module's reader gave the plane");
        match domain {
            sm::Domain::RawAdu { gain_e_per_adu, .. } => assert_eq!(gain_e_per_adu, Some(0.25), "the header's EGAIN"),
            other => panic!("BITPIX 16 is raw ADU, got {other:?}"),
        }
        match file_domain(&raw, &reader, Some(2.5)).unwrap().0 {
            sm::Domain::RawAdu { gain_e_per_adu, .. } => assert_eq!(gain_e_per_adu, Some(2.5), "the host's gain wins"),
            other => panic!("{other:?}"),
        }
        // A float file calibrated elsewhere: EGAIN without SLM_CSCL is e- per ADU of a 16-bit camera, x 65535 per unit.
        let float = dir.path().join("float.fits");
        let cards = vec![crate::fits_writer::Card::new("EGAIN", crate::fits_writer::CardValue::Real(0.25)).unwrap()];
        crate::fits_writer::write_fits_f32(&float, 8, 8, 1, &[0.1f32; 64], &cards).unwrap();
        let reader = PlaneReader::open(&float).unwrap();
        let (domain, frame, bare) = file_domain(&float, &reader, None).unwrap();
        assert!(bare, "the camera's figure, not the file's");
        assert!(frame.is_none());
        assert_eq!(domain, sm::Domain::Calibrated { gain_e_per_unit: Some(0.25 * ADU_SCALE as f64), ceiling: None });
        let (domain, _, bare) = file_domain(&float, &reader, Some(7.0)).unwrap();
        assert_eq!((domain, bare), (sm::Domain::Calibrated { gain_e_per_unit: Some(7.0), ceiling: None }, false));
        // `SLM_GAIN` is e- per 1.0 of the file, read before the camera's `EGAIN`.
        let cards = ["EGAIN", "SLM_GAIN"]
            .map(|k| crate::fits_writer::Card::new(k, crate::fits_writer::CardValue::Real(4096.0)).unwrap());
        crate::fits_writer::write_fits_f32(&float, 8, 8, 1, &[0.1f32; 64], &cards).unwrap();
        let reader = PlaneReader::open(&float).unwrap();
        let (domain, _, bare) = file_domain(&float, &reader, None).unwrap();
        assert_eq!((domain, bare), (sm::Domain::Calibrated { gain_e_per_unit: Some(4096.0), ceiling: None }, false));
    }

    /// A calibrated file's ceiling is its `SLM_CEIL` card, in the file's unit; another program's card states nothing,
    /// nor does a value outside the unit range.
    #[test]
    fn a_calibrated_files_ceiling_is_read_from_its_own_card_only() {
        let dir = tempfile::tempdir().unwrap();
        let ceiling_of = |name: &str, key: &str, value: f64| {
            let path = dir.path().join(name);
            let cards = vec![crate::fits_writer::Card::new(key, crate::fits_writer::CardValue::Real(value)).unwrap()];
            crate::fits_writer::write_fits_f32(&path, 8, 8, 1, &[0.1f32; 64], &cards).unwrap();
            let reader = PlaneReader::open(&path).unwrap();
            match file_domain(&path, &reader, Some(1.0)).unwrap().0 {
                sm::Domain::Calibrated { ceiling, .. } => ceiling,
                other => panic!("a float file is calibrated: {other:?}"),
            }
        };
        assert_eq!(ceiling_of("ours.fits", "SLM_CEIL", 0.25), Some(0.25));
        assert_eq!(ceiling_of("saturate.fits", "SATURATE", 0.25), None);
        assert_eq!(ceiling_of("adu.fits", "SLM_CEIL", 16383.0), None);
        assert_eq!(ceiling_of("zero.fits", "SLM_CEIL", 0.0), None);
    }

    /// Task 11x A3: a BITPIX 16 light measured without a gain is measured as `RawAdu`: the module's own raw read.
    #[test]
    fn a_bitpix_16_light_is_measured_as_raw_adu_without_a_host_gain() {
        let (field, w, h) = fixture_field(21, 1.0, 0.002);
        let adu: Vec<u16> = field.iter().map(|&v| (v * 65535.0).round().clamp(0.0, 65535.0) as u16).collect();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("light16.fits");
        write_u16_fits(&path, w, h, &adu, &[]);
        let opts = MeasureOptions::for_test(9_000);
        let (got, fits) = measure_frame_full(&path, None, &opts, None, &AtomicBool::new(false), None).unwrap();
        let frame = sm::raw::read_measurement_frame(&path).unwrap();
        let sm::raw::RawPlanes::Mono(plane) = &frame.planes else { panic!("a mono file") };
        let sopts = sm::MeasureOptions { domain: frame.domain, ..sm::MeasureOptions::with_limit(9_000) };
        let m = sm::measure_plane(plane, w, h, &sopts, None);
        let want: Vec<StarFit> = m.accepted().map(|s| s.fit.clone()).collect();
        assert!(want.len() > 100, "{} fits", want.len());
        assert_eq!(dbg_fits(&fits), dbg_fits(&want), "the raw domain's list, not a calibrated one's");
        assert_eq!(got.channels[0].fwhm_px.map(f64::to_bits), m.frame.fwhm_px.map(f64::to_bits));
        assert!(m.gain.is_some(), "premise: the module read a gain off the pixels");
        let kept = m.gain.map(|g| g * 65_535.0);
        assert_eq!((got.gain_e_per_unit, got.channels[0].uncertain_gain_e_per_unit), (None, kept), "in a stated gain's unit");
    }

    /// Athenaeum issue #155: a gain read off the pixels, or a float light's `EGAIN` alone, is never written as a stated one,
    /// nor beside one. The `EGAIN` measures the frame as a stated gain of its size does.
    #[test]
    fn an_uncertain_gain_is_kept_apart_from_a_stated_one() {
        use crate::fits_writer::{write_fits_f32, Card, CardValue};
        let (field, w, h) = fixture_field(21, 1.0, 0.002);
        let dir = tempfile::tempdir().unwrap();
        let measured = |name: &str, cards: &[Card]| {
            let path = dir.path().join(name);
            write_fits_f32(&path, w, h, 1, &field, cards).unwrap();
            measure_frame(&path, &MeasureOptions::for_test(9_000), None, &AtomicBool::new(false)).unwrap()
        };
        let none = measured("none.fits", &[]);
        let c = &none.channels[0];
        assert_eq!(none.gain_e_per_unit, None);
        let read = c.uncertain_gain_e_per_unit.expect("a sky and a noise give one");
        assert!((read / (c.median / (c.noise * c.noise)) - 1.0).abs() < 1e-9, "the sky over its variance: {read}");
        let card = |key: &str, gain: f64| [Card::new(key, CardValue::Real(gain)).unwrap()];
        let stated = measured("stated.fits", &card("SLM_GAIN", 32_767.5));
        assert_eq!((stated.gain_e_per_unit, stated.channels[0].uncertain_gain_e_per_unit), (Some(32_767.5), None));
        let bare = measured("bare.fits", &card("EGAIN", 0.5));
        assert_eq!((bare.gain_e_per_unit, bare.channels[0].uncertain_gain_e_per_unit), (None, Some(32_767.5)));
        let figures = |m: &FrameMeasurement| {
            let mut c = m.channels[0].clone();
            c.uncertain_gain_e_per_unit = None;
            serde_json::to_string(&c).unwrap()
        };
        assert_eq!(figures(&bare), figures(&stated), "no figure depends on where the gain was found");
        assert_ne!(figures(&bare), figures(&none), "premise: the figures read the gain");
        let text = serde_json::to_string(&stated).unwrap();
        assert!(text.contains("\"gainEPerUnit\"") && !text.contains("uncertainGainEPerUnit"), "{text}");
    }

    /// Task 11x B6: an INTEGER three-plane file is measured, not refused: its star list is plane 1's with the module's
    /// own colour options (what Analysis does with a debayered file), in the camera's counts.
    #[test]
    fn an_integer_colour_file_is_measured_on_plane_1_as_analysis_does() {
        let (g, w, h) = fixture_field(9, 1.0, 0.002);
        // Planes 0 and 2 carry no star: the list can only come from plane 1.
        let mut r = vec![0.08f32; w * h];
        add_noise(&mut r, 0.002, 51);
        let mut b = vec![0.08f32; w * h];
        add_noise(&mut b, 0.002, 52);
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("rgb16.fits");
        write_u16_fits_planes(&path, w, h, &[&as_adu(&r), &as_adu(&g), &as_adu(&b)], &[]);
        let opts = MeasureOptions::for_test(9_000);
        let (got, fits) = measure_frame_full(&path, None, &opts, None, &AtomicBool::new(false), None).unwrap();
        assert_eq!(got.channels.len(), 3);
        let frame = sm::raw::read_raw_frame(&path).unwrap();
        assert!(matches!(frame.planes, sm::raw::RawPlanes::Rgb(_)));
        let mut fo = sm::analysis_mode::FrameOptions::default();
        fo.max_stars = 9_000;
        let m = sm::analysis_mode::measure_raw_frame(&frame, &fo, None);
        let want: Vec<StarFit> = m.accepted().map(|s| s.fit.clone()).collect();
        assert!(want.len() > 50, "{} fits", want.len());
        assert_eq!(dbg_fits(&fits), dbg_fits(&want), "plane 1 with the module's colour options, in raw ADU");
        for c in &got.channels {
            assert_eq!(c.fwhm_px.map(f64::to_bits), m.frame.fwhm_px.map(f64::to_bits));
            assert_eq!(c.stars_fitted.to_bits(), (want.len() as f64).to_bits());
        }
    }

    /// Task 11x B6: a raw integer Bayer file is measured on its green sites, as Analysis does.
    #[test]
    fn an_integer_bayer_file_is_measured_on_its_green_sites() {
        let (mosaic, w, h) = fixture_field(12, 1.0, 0.002);
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("mosaic16.fits");
        write_u16_fits(&path, w, h, &as_adu(&mosaic), &[("BAYERPAT", "'RGGB'")]);
        let opts = MeasureOptions::for_test(9_000);
        let (got, fits) = measure_frame_full(&path, None, &opts, None, &AtomicBool::new(false), None).unwrap();
        let frame = sm::raw::read_raw_frame(&path).unwrap();
        let sm::raw::RawPlanes::Cfa { mosaic: raw, pattern } = &frame.planes else { panic!("a Bayer file") };
        let sopts = sm::MeasureOptions { domain: frame.domain, ..sm::MeasureOptions::with_limit(9_000) };
        let m = sm::green::measure_green_sites(raw, w, h, *pattern, &sopts, None);
        let want: Vec<StarFit> = m.accepted().map(|s| s.fit.clone()).collect();
        assert!(want.len() > 50, "{} fits", want.len());
        assert_eq!(dbg_fits(&fits), dbg_fits(&want), "the green sites' list in raw ADU");
        assert_eq!(got.channels.len(), 1);
        assert!(got.channels[0].aperture_correction_reported_only, "a mosaic's c is reported, never applied");
    }

    /// Task 11x B6: an integer file given a calibrated mosaic is not refused: the file's own read decides, and the
    /// ignored mosaic is logged.
    #[test]
    fn an_integer_file_with_a_calibrated_mosaic_is_measured_not_refused() {
        let (field, w, h) = fixture_field(13, 1.0, 0.002);
        let dir = tempfile::tempdir().unwrap();
        let raw = dir.path().join("raw16.fits");
        write_u16_fits(&raw, w, h, &as_adu(&field), &[]);
        let mosaic = dir.path().join("mosaic.fits");
        crate::fits_writer::write_fits_f32(&mosaic, w, h, 1, &field, &[]).unwrap();
        let (res, logs) = crate::test_support::capture_logs(|| {
            measure_frame_full(
                &raw,
                Some(MosaicInput { path: &mosaic, pattern: RGGB }),
                &MeasureOptions::for_test(9_000),
                None,
                &AtomicBool::new(false),
                None,
            )
        });
        let (got, fits) = res.expect("measured, not refused");
        assert!(fits.len() > 50 && got.channels.len() == 1, "{} fits", fits.len());
        assert!(logs.contains("mosaic") && !logs.contains("ERROR"), "{logs}");
    }

    /// Task 11x A6: a mosaic that cannot be read is logged where it is returned.
    #[test]
    fn an_unreadable_mosaic_is_logged_before_the_error_returns() {
        let dir = tempfile::tempdir().unwrap();
        let light = dir.path().join("light.fits");
        crate::fits_writer::write_fits_f32(&light, 8, 8, 1, &[0.1f32; 64], &[]).unwrap();
        let missing = dir.path().join("no-such-mosaic.fits");
        let (res, logs) = crate::test_support::capture_logs(|| {
            measure_frame_full(
                &light,
                Some(MosaicInput { path: &missing, pattern: RGGB }),
                &MeasureOptions::for_test(9_000),
                None,
                &AtomicBool::new(false),
                None,
            )
        });
        assert!(res.is_err());
        assert!(logs.contains("ERROR") && logs.contains("mosaic") && logs.contains("no-such-mosaic"), "{logs}");
    }

    // ---- Task 11x B1: the tests deleted with the old two-pass path whose subjects survive, ported to the one path. ----

    /// A float FITS of `planes` planes (one file per call), for the frame-level tests.
    fn write_planes(dir: &Path, name: &str, planes: &[&[f32]], w: usize, h: usize) -> std::path::PathBuf {
        let all: Vec<f32> = planes.iter().flat_map(|p| p.iter().copied()).collect();
        let path = dir.join(name);
        crate::fits_writer::write_fits_f32(&path, w, h, planes.len(), &all, &[]).unwrap();
        path
    }

    /// M-4: the reader seam is the guard (`measure_planes_diagnosed` takes any `plane(p)` closure, and
    /// `measure_frame_full`'s is `guard.check()` then the read), so the test drives the guard on a real file: stable
    /// across reads is fine, a rewritten file (new size) is an error naming the path, and the error is final.
    #[test]
    fn the_read_guard_refuses_a_file_changed_between_reads() {
        let dir = tempfile::tempdir().unwrap();
        let f = dir.path().join("frame.bin");
        std::fs::write(&f, [0u8; 64]).unwrap();
        let mut g = ReadGuard::new(&f);
        g.check().unwrap();
        g.check().unwrap();
        std::fs::write(&f, [1u8; 80]).unwrap();
        let msg = g.check().unwrap_err().to_string();
        assert!(msg.contains("changed between the two reads") && msg.contains("frame.bin"), "{msg}");
        assert!(msg.contains("64 -> 80"), "{msg}");
        // A vanished file is an error with the io cause, not a silent pass.
        std::fs::remove_file(&f).unwrap();
        assert!(matches!(g.check(), Err(IntegrationError::Io(_))));
    }

    /// Plan B B0 (PB-1, F-11): `c`, its standard error and its star count ride the `metrics` payload under the probe's
    /// spellings, and a payload written before B0 decodes with all three `None`.
    #[test]
    fn channel_c_fields_round_trip_and_an_old_payload_decodes() {
        let c = ChannelMeasurement {
            stars_detected: 5,
            stars_fitted: 3.0,
            aperture_correction: Some(1.17),
            aperture_se: Some(0.004),
            aperture_stars: Some(64),
            ..Default::default()
        };
        let json = serde_json::to_value(&c).unwrap();
        assert_eq!(json["apertureCorrection"], serde_json::json!(1.17));
        assert_eq!(json["apertureSe"], serde_json::json!(0.004));
        assert_eq!(json["apertureStars"], serde_json::json!(64));
        let back: ChannelMeasurement = serde_json::from_value(json).unwrap();
        assert_eq!(back, c);
        let old: ChannelMeasurement = serde_json::from_str("{\"starsDetected\":5,\"starsFitted\":3}").unwrap();
        assert_eq!((old.aperture_correction, old.aperture_se, old.aperture_stars), (None, None, None));
    }

    /// Plan B B0 (PB-1) and Plan D D1w: a channel without `c` and without the frame-common figures writes none of their
    /// keys, so the cached `metrics` payload of a plain frame carries nothing the later plans added. The byte string is
    /// the 11a wire (the figures became `Option`s and `whole` arrived; `MEASURE_STAGE_VERSION` 2), pinned afresh: the
    /// pre-B0 literal could not survive that change. Athenaeum #29 (`MEASURE_STAGE_VERSION` 5) appends the gross facts,
    /// which every channel writes (0 / `null` on a channel that has none); version 6 adds `elongationPx` after `eccentricity`.
    #[test]
    fn a_plain_channel_writes_none_of_the_optional_keys() {
        let plain = ChannelMeasurement { stars_detected: 5, stars_fitted: 3.0, fwhm_px: Some(2.5), ..Default::default() };
        let json = serde_json::to_string(&plain).unwrap();
        for key in [
            "apertureCorrection",
            "apertureSe",
            "apertureStars",
            "apertureCorrectionGroup",
            "commonTflux",
            "commonTmeanFlux",
            "commonStars",
        ] {
            assert!(!json.contains(key), "{key} in {json}");
        }
        assert_eq!(json, PLAIN_CHANNEL_JSON);
    }

    /// A payload whose refusals name the six reasons rustafits removed (Athenaeum issue #75) still opens and keeps their
    /// counts: the reasons are strings on the wire.
    #[test]
    fn a_payload_that_names_a_removed_refusal_reason_still_opens() {
        let named = "\"refusedByReason\":{\"betaBound\":1,\"defocused\":2,\"fitFailed\":3,\"nonFinite\":4,\"quality\":5,\"residualTooLarge\":6,\"trailed\":7}";
        let json = PLAIN_CHANNEL_JSON.replace("\"refusedByReason\":{}", named).replace("\"starsRefused\":0", "\"starsRefused\":28");
        let c: ChannelMeasurement = serde_json::from_str(&json).unwrap();
        assert_eq!((c.stars_detected, c.stars_refused, c.refused_by_reason.len()), (5, 28, 7));
        assert_eq!(c.refused_by_reason.values().sum::<usize>(), 28);
        assert_eq!(serde_json::to_string(&c).unwrap(), json, "it is written back as it was read");
    }

    /// The bytes of [`a_plain_channel_writes_none_of_the_optional_keys`]'s channel on the 11a wire.
    const PLAIN_CHANNEL_JSON: &str = "{\"starsDetected\":5,\"starsFitted\":3.0,\"starsRefused\":0,\"refusedByReason\":{},\"starsUnsaturated\":0.0,\"beta\":null,\"fwhmPx\":2.5,\"eccentricity\":null,\"elongationPx\":null,\"tflux\":0.0,\"tmeanFlux\":0.0,\"meanFluxRejected\":0,\"whole\":false,\"mStar\":0.0,\"nStar\":0.0,\"noise\":0.0,\"noiseSource\":\"mrs\",\"median\":0.0,\"mad\":0.0,\"medianMeanDev\":0.0,\"snrWeight\":0.0,\"noiseScaleLow\":0.0,\"noiseScaleHigh\":0.0,\"location\":0.0,\"scale\":0.0,\"listNoise\":0.0,\"listMStar\":0.0,\"psfSignalWeight\":0.0,\"psfSnr\":0.0,\"judged\":0,\"streakShare\":null,\"streakCover\":0.0,\"rings\":null,\"ringTested\":null}";

    /// Plan D D1w: the frame-common fields ride `stacking_run_frames.metrics_json` under camelCase names and a payload
    /// written before them decodes with all three `None`.
    #[test]
    fn common_set_fields_round_trip_and_an_old_payload_decodes_without_them() {
        let plain = ChannelMeasurement { stars_detected: 5, stars_fitted: 3.0, fwhm_px: Some(2.5), ..Default::default() };
        let reweighed = ChannelMeasurement {
            common_tflux: Some(12.5),
            common_tmean_flux: Some(0.25),
            common_stars: Some(321),
            ..plain
        };
        let value = serde_json::to_value(&reweighed).unwrap();
        assert_eq!(value["commonTflux"], serde_json::json!(12.5));
        assert_eq!(value["commonTmeanFlux"], serde_json::json!(0.25));
        assert_eq!(value["commonStars"], serde_json::json!(321));
        let back: ChannelMeasurement = serde_json::from_value(value).unwrap();
        assert_eq!(back, reweighed);
        let old: ChannelMeasurement = serde_json::from_str("{\"starsDetected\":5,\"starsFitted\":3}").unwrap();
        assert_eq!((old.common_tflux, old.common_tmean_flux, old.common_stars), (None, None, None));
    }

    /// Plan B B4 floor (i), the owner ruling R-PB4-5: a plane at Measure's fit-call floor (measured, no `c`) takes the
    /// group channel's median kept `c` when at least two peers carry one. `tflux` / `tmean_flux` scale by it,
    /// `psf_signal_weight` / `psf_snr` by its square; `aperture_correction` stays `None`, the record sits in
    /// `aperture_correction_group`; peers, a one-peer group and a no-fit plane are untouched; two peers give their mean.
    #[test]
    fn fit_call_floor_behaviour_matches_the_owner_ruling() {
        let peer = |c: f64| ChannelMeasurement {
            stars_detected: 150,
            stars_fitted: 120.0,
            fwhm_px: Some(3.0),
            aperture_correction: Some(c),
            aperture_se: Some(0.004),
            aperture_stars: Some(64),
            tflux: 10.0 * c,
            tmean_flux: 2.0 * c,
            psf_signal_weight: 7.0 * c,
            psf_snr: 9.0 * c,
            ..Default::default()
        };
        let floored = || ChannelMeasurement {
            stars_detected: 60,
            stars_fitted: 40.0,
            fwhm_px: Some(3.0),
            tflux: 10.0,
            tmean_flux: 2.0,
            psf_signal_weight: 7.0,
            psf_snr: 9.0,
            ..Default::default()
        };
        let near = |a: f64, b: f64| (a - b).abs() <= 1e-12 * b.abs();

        let mut planes = vec![peer(1.10), peer(1.30), floored(), peer(1.20)];
        let peers_before = [planes[0].clone(), planes[1].clone(), planes[3].clone()];
        let m = substitute_group_c(planes.iter_mut().collect::<Vec<_>>().as_mut_slice());
        assert_eq!(m.map(|(m, n)| (near(m, 1.2), n)), Some((true, 1)));
        let f = &planes[2];
        assert!(near(f.tflux, 12.0) && near(f.tmean_flux, 2.4), "{f:?}");
        assert!(near(f.psf_signal_weight, 7.0 * 1.44), "{f:?}");
        assert!(near(f.psf_snr, 9.0 * 1.44), "{f:?}");
        assert_eq!(f.aperture_correction, None);
        assert_eq!(f.aperture_correction_group, Some(1.2));
        assert_eq!(planes[0], peers_before[0]);
        assert_eq!(planes[1], peers_before[1]);
        assert_eq!(planes[3], peers_before[2]);

        // One peer: untouched, whatever sits at floor.
        let mut one = vec![peer(1.3), floored()];
        let before = one.clone();
        assert_eq!(substitute_group_c(one.iter_mut().collect::<Vec<_>>().as_mut_slice()), None);
        assert_eq!(one, before);

        // A plane with no fit at all is not at floor (i): untouched, and never counted.
        let no_fit = ChannelMeasurement { stars_detected: 4, stars_fitted: 0.0, tflux: 5.0, ..Default::default() };
        let mut nf = vec![peer(1.1), peer(1.3), no_fit.clone()];
        assert_eq!(substitute_group_c(nf.iter_mut().collect::<Vec<_>>().as_mut_slice()), None);
        assert_eq!(nf[2], no_fit);

        // Two peers: their mean.
        let mut two = vec![peer(1.0), peer(1.5), floored()];
        let got = substitute_group_c(two.iter_mut().collect::<Vec<_>>().as_mut_slice());
        assert!(near(got.unwrap().0, 1.25));
        assert_eq!(two[2].aperture_correction_group, Some(1.25));
    }

    /// Plan B B0 (PB-1): the per-(group, channel) summary of the planes' `c`. `planes` counts the planes that carry a
    /// measured `c`; `count` the planes at floor (i); the median and the extremes are over the measured planes only.
    #[test]
    fn group_c_summary_with_every_plane_at_floor_reports_zero_planes() {
        let all_floor = channel_c_summary(&[None, None, None]);
        assert_eq!((all_floor.planes, all_floor.count), (0, 3));
        assert_eq!((all_floor.median, all_floor.min, all_floor.max), (None, None, None));
        assert_eq!(channel_c_summary(&[]), ChannelCSummary::default());

        let mixed = channel_c_summary(&[
            Some((1.10, 0.004, 64)),
            None,
            Some((1.30, 0.005, 60)),
            Some((1.20, 0.006, 58)),
            None,
        ]);
        assert_eq!((mixed.planes, mixed.count), (3, 2));
        assert_eq!(mixed.median, Some(1.20));
        assert_eq!((mixed.min, mixed.max), (Some(1.10), Some(1.30)));

        let even = channel_c_summary(&[Some((1.0, 0.0, 5)), Some((1.5, 0.0, 5))]);
        assert_eq!((even.planes, even.count), (2, 0));
        assert_eq!(even.median, Some(1.25));
    }

    /// Plan B B0 review fold (R-PB0-4): a plane with no `c` and no fit at all is left out of the per-channel summary,
    /// because the "fewer than 5" warn never fired on it; a measured plane at floor (i) stays and is counted. One no-fit
    /// plane, one floor-(i) plane and two measured planes read `planes 2`, `count 1` over three kept entries.
    #[test]
    fn a_plane_with_no_fit_is_left_out_of_the_channel_c_summary() {
        let no_fit = ChannelMeasurement { stars_detected: 4, stars_fitted: 0.0, ..Default::default() };
        let floor_i = ChannelMeasurement {
            stars_detected: 30,
            stars_fitted: 12.0,
            fwhm_px: Some(3.0),
            ..Default::default()
        };
        let measured = |c: f64| ChannelMeasurement {
            stars_detected: 150,
            stars_fitted: 120.0,
            fwhm_px: Some(3.0),
            aperture_correction: Some(c),
            aperture_se: Some(0.004),
            aperture_stars: Some(64),
            ..Default::default()
        };
        let planes = [no_fit.clone(), floor_i, measured(1.0), measured(1.5)];
        let kept = channel_c_inputs(planes.iter());
        assert_eq!(kept.len(), 3, "the no-fit plane is left out: {kept:?}");
        assert_eq!(kept[0], None, "the floor-(i) plane stays, in order");
        assert_eq!(kept[1], Some((1.0, 0.004, 64)));
        assert_eq!(kept[2], Some((1.5, 0.004, 64)));
        let s = channel_c_summary(&kept);
        assert_eq!((s.planes, s.count), (2, 1));
        assert_eq!(s.median, Some(1.25));
        assert_eq!((s.min, s.max), (Some(1.0), Some(1.5)));

        // A channel whose every plane has no fit reports nothing at all: `planes 0`, `count 0`.
        let none = channel_c_summary(&channel_c_inputs([&no_fit, &no_fit]));
        assert_eq!((none.planes, none.count), (0, 0));
        assert_eq!(none.median, None);

        // A measured plane is never left out, whatever `stars_fitted` says (a payload decoded without the key).
        let odd = ChannelMeasurement { stars_fitted: 0.0, aperture_correction: Some(1.2), ..Default::default() };
        assert_eq!(channel_c_inputs([&odd]).len(), 1);
    }

    /// Plan A Task 4 (F-0): the channel accounts for every seed it detected: the module's seeds are the accepted fits,
    /// the refusals (each for a counted reason, summing to `stars_refused`), and the seeds no fit was made for (not a
    /// refusal, not a field); the keys reach the `metrics` payload and a payload written before the task decodes with no
    /// refusals. Two stars sit 4 px from the right and bottom edges, as the original did to make the accounting
    /// non-trivial; the module now makes no fit for them (unfitted) where it once refused them `outsideImage`, so the
    /// original's "refused for `outsideImage`" is not asserted here (a premise that moved in rustafits).
    #[test]
    fn channel_accounts_for_every_seed_and_an_old_payload_decodes() {
        let (mut data, w, h) = fixture_field(7, 1.0, 0.002);
        for &(sx, sy) in &[(763.0f64, 250.0f64), (250.0, 507.0)] {
            for y in 0..h {
                for x in 0..w {
                    let r2 = (x as f64 - sx).powi(2) + (y as f64 - sy).powi(2);
                    data[y * w + x] += (0.25 * (-r2 / (2.0 * 1.8 * 1.8)).exp()) as f32;
                }
            }
        }
        let opts = MeasureOptions::for_test(9_000);
        let c = measure_planes(&[&data], w, h, &opts, sm::PixelNoise::White, None).remove(0).measurement.channel;
        assert!(c.stars_detected > 0);
        assert_eq!(c.refused_by_reason.values().sum::<usize>(), c.stars_refused);
        assert!(!c.refused_by_reason.contains_key("unfitted"), "the unfitted seeds are not refusals");
        // Every seed is a fit the list kept, a refusal, a fit that ran and was not kept, or a seed no fit was made for.
        let sopts = star_options(&opts, 1, sm::PixelNoise::White, sm::Domain::default());
        let m = sm::measure_plane(&data, w, h, &sopts, None);
        assert_eq!(m.refused.accounted(m.accepted().count()), m.seeds, "the module accounts for every seed (F13)");
        assert_eq!(c.stars_detected, m.seeds);
        assert_eq!(c.stars_refused, m.refused.total());
        assert!(c.stars_fitted as usize + c.stars_refused <= c.stars_detected, "{c:?}");
        let json = serde_json::to_string(&c).unwrap();
        assert!(json.contains("\"starsRefused\":") && json.contains("\"refusedByReason\":"), "{json}");
        let old: ChannelMeasurement = serde_json::from_str("{\"starsDetected\":5,\"starsFitted\":3}").unwrap();
        assert_eq!((old.stars_refused, old.refused_by_reason.len()), (0, 0));
    }

    /// The channel build copies the plane's reported `c`, its standard error and its qualifying-star count; a plane of four
    /// stars is under ten voters, so it is not measured (and not at floor) and has none of the three.
    #[test]
    fn the_channel_copies_the_planes_c_and_a_plane_without_one_keeps_none_of_the_three() {
        let (data, w, h) = crate::test_support::moffat_fixture_field(7, 1.0, 0.002);
        let opts = MeasureOptions::for_test(9_000);
        let p = measure_planes(&[&data], w, h, &opts, sm::PixelNoise::White, None).remove(0).measurement;
        assert!(p.aperture_correction.is_some(), "the 150-star field measures a c: {:?}", p.channel);
        assert_eq!(p.channel.aperture_correction, p.aperture_correction);
        assert_eq!(p.channel.aperture_se, p.aperture_se);
        assert_eq!(p.channel.aperture_stars, p.aperture_stars);
        assert!(p.channel.aperture_stars.unwrap() >= 5);
        assert!(!p.channel.at_floor());

        // Four isolated stars: under ten voters, no ring is read, so no `c`.
        let stars = [(100.0, 100.0, 0.2), (300.0, 120.0, 0.25), (500.0, 300.0, 0.2), (650.0, 400.0, 0.3)];
        let mut sparse = crate::test_support::moffat_stars_field(w, h, &stars, 4.24, 4.0, 0.08);
        add_noise(&mut sparse, 0.002, 107);
        let q = measure_planes(&[&sparse], w, h, &opts, sm::PixelNoise::White, None).remove(0).measurement;
        assert_eq!(q.aperture_correction, None, "{:?}", q.channel);
        assert_eq!((q.channel.aperture_correction, q.channel.aperture_se, q.channel.aperture_stars), (None, None, None));
    }

    /// Athenaeum issue #58: a mono file's one channel reads the truth of its field (150 Moffat stars of FWHM 4.24 on a sky of
    /// 0.08, noise 0.002): the size, the star count, the width, the round shape, the noise, the sky and its scale, the
    /// background residual's N* and M*, the sums, the weights and both noise scales.
    #[test]
    fn a_mono_frames_channel_reads_the_truth() {
        let (data, w, h) = crate::test_support::moffat_fixture_field(7, 1.0, 0.002);
        let dir = tempfile::tempdir().unwrap();
        let path = write_planes(dir.path(), "mono.fits", &[&data], w, h);
        let (m, fits) =
            measure_frame_full(&path, None, &MeasureOptions::for_test(9_000), None, &AtomicBool::new(false), None).unwrap();
        assert_eq!((m.width, m.height, m.channels.len()), (w, h, 1));
        let c = &m.channels[0];
        assert!(fits.len() >= 120 && c.stars_fitted >= 120.0 && c.stars_detected >= fits.len(), "fitted {}", c.stars_fitted);
        assert_eq!(m.min_stars(), fits.len());
        let (fwhm, own) = (2.3548 * 1.8, c.fwhm_px.unwrap());
        assert!((own - fwhm).abs() < 0.1 * fwhm, "fwhm {own}");
        assert!(c.eccentricity.unwrap() < 0.15, "eccentricity {:?}", c.eccentricity);
        assert_eq!(c.noise_source, NoiseSource::Mrs);
        assert!((c.noise - 0.002).abs() < 0.1 * 0.002, "noise {}", c.noise);
        assert!((c.median - 0.08).abs() < 0.001, "median {}", c.median);
        assert!((c.scale - 0.002).abs() < 0.1 * 0.002, "scale {}", c.scale);
        assert!((c.n_star - 0.002).abs() < 0.15 * 0.002, "N* {}", c.n_star);
        assert!(c.m_star > 0.0 && c.tflux > 0.0 && c.tmean_flux > 0.0, "{c:?}");
        assert!(c.psf_signal_weight > 0.0 && c.psf_signal_weight.is_finite(), "{}", c.psf_signal_weight);
        assert!(c.psf_snr > 0.0 && c.snr_weight > 0.0, "{} {}", c.psf_snr, c.snr_weight);
        assert!(c.noise_scale_low > 0.0 && c.noise_scale_high > 0.0, "{} {}", c.noise_scale_low, c.noise_scale_high);
    }

    /// Athenaeum issue #58: a higher detection threshold fits fewer stars, and the PSF Signal Weight moves with the list by less
    /// than three times. The field's faint stars stand under 20 sigma in the matched filter and over 6.
    #[test]
    fn the_psf_signal_weight_barely_moves_with_the_detection_threshold() {
        let (data, w, h) = crate::test_support::moffat_fixture_field(7, 0.08, 0.002);
        let at = |detection_threshold: f64| {
            let opts = MeasureOptions { detection_threshold, ..MeasureOptions::for_test(9_000) };
            measure_planes(&[&data], w, h, &opts, sm::PixelNoise::White, None).remove(0).measurement.channel
        };
        let (low, high) = (at(6.0), at(20.0));
        assert!(high.stars_fitted < low.stars_fitted, "{} fits at 20, {} at 6", high.stars_fitted, low.stars_fitted);
        let r = high.psf_signal_weight / low.psf_signal_weight;
        assert!(r > 1.0 / 3.0 && r < 3.0, "the weight at 20 over the weight at 6: {r}");
    }

    /// Athenaeum issue #58: a measured plane (ten voters or more, a width) with fewer than 5 isolated stars is at the floor: it
    /// reports no `c`, no error of it and no star count, in the channel and in the plane's own figures. Four isolated stars,
    /// and eight pairs 15 px apart that no isolation test passes.
    #[test]
    fn a_plane_at_floor_keeps_no_c_no_error_and_no_count() {
        let (w, h) = (768, 512);
        let mut stars: Vec<(f64, f64, f64)> = vec![(80.3, 90.6, 0.25), (690.4, 420.2, 0.3), (400.7, 60.1, 0.22), (90.5, 430.9, 0.28)];
        for k in 0..8 {
            let (x, y) = (170.0 + (k % 4) as f64 * 130.0, 160.0 + (k / 4) as f64 * 150.0);
            stars.push((x + 0.3, y + 0.6, 0.2 + 0.02 * k as f64));
            stars.push((x + 15.3, y + 0.2, 0.18 + 0.02 * k as f64));
        }
        let mut data = crate::test_support::moffat_stars_field(w, h, &stars, 4.24, 4.0, 0.08);
        add_noise(&mut data, 0.002, 99);
        let p = measure_planes(&[&data], w, h, &MeasureOptions::for_test(9_000), sm::PixelNoise::White, None).remove(0).measurement;
        let c = &p.channel;
        let voters = p.fits.iter().filter(|f| f.flags.voter()).count();
        assert!(voters >= sm::MIN_VOTERS && c.fwhm_px.is_some(), "a measured plane: {voters} voters, {:?}", c.fwhm_px);
        assert!(c.at_floor(), "{c:?}");
        assert_eq!((c.aperture_correction, c.aperture_se, c.aperture_stars), (None, None, None));
        assert_eq!((p.aperture_correction, p.aperture_se, p.aperture_stars), (None, None, None));
    }

    /// A plane with no star at all measures with zero weight and no figure (not 0.0).
    #[test]
    fn a_starless_plane_measures_with_zero_weight() {
        let (w, h) = (256, 256);
        let mut data = vec![0.1f32; w * h];
        add_noise(&mut data, 0.002, 41);
        let got = measure_planes(&[&data], w, h, &MeasureOptions::for_test(9_000), sm::PixelNoise::White, None);
        let c = &got[0].measurement.channel;
        // A noise peak or two may survive the fitter; a real field scores around 1e-3 on this fixture family.
        assert!(c.stars_fitted <= 3.0, "noise peaks fitted as stars: {}", c.stars_fitted);
        assert!(c.psf_signal_weight < 1e-6 && c.psf_snr < 1e-6, "{} {}", c.psf_signal_weight, c.psf_snr);
        assert_eq!((c.fwhm_px, c.eccentricity), (None, None), "under ten voters is not measured");
        assert!((c.noise - 0.002).abs() < 0.1 * 0.002, "noise {}", c.noise);
        assert!((c.location - 0.1).abs() < 0.001, "location {}", c.location);
    }

    /// The frame-level entry on a colour file: every plane gets its own noise and sky, the list is the frame's one (so
    /// the star figures are equal on the planes), the star limit and the cancel flag are honoured, the measurement
    /// round-trips through JSON and a file that is not an image is a bad input.
    #[test]
    fn rgb_frames_measure_each_plane_and_honour_cancel() {
        let (r, w, h) = crate::test_support::moffat_fixture_field(3, 1.0, 0.002);
        let g: Vec<f32> = r.iter().map(|v| v * 0.5).collect();
        let b = r.clone();
        let dir = tempfile::tempdir().unwrap();
        let path = write_planes(dir.path(), "rgb.fits", &[&r, &g, &b], w, h);
        let opts = MeasureOptions::for_test(9_000);
        let m = measure_frame(&path, &opts, None, &AtomicBool::new(false)).unwrap();
        assert_eq!(m.channels.len(), 3);
        let (cr, cg, cb) = (&m.channels[0], &m.channels[1], &m.channels[2]);
        assert!((cg.median - 0.5 * cr.median).abs() < 0.001, "each plane reads its own sky");
        // One list per frame, read on plane 1 (G, half the amplitude): the star figures are the frame's, on every plane.
        assert_eq!(cr.stars_fitted.to_bits(), cg.stars_fitted.to_bits());
        assert_eq!(cb.psf_signal_weight.to_bits(), cr.psf_signal_weight.to_bits());
        assert_eq!(cb.fwhm_px.map(f64::to_bits), cg.fwhm_px.map(f64::to_bits));
        assert!(m.mean_fwhm_px_measured().unwrap() > 3.0 && m.min_stars() >= 120, "{:?} {}", m.mean_fwhm_px_measured(), m.min_stars());
        assert!(m.mean_eccentricity_measured().unwrap() < 0.15 && m.mean_psf_signal_weight() > 0.0);
        assert!(matches!(
            measure_frame(&path, &opts, None, &AtomicBool::new(true)),
            Err(IntegrationError::Cancelled)
        ));
        let json = serde_json::to_string(&m).unwrap();
        assert!(json.contains("\"psfSignalWeight\"") && json.contains("\"noiseSource\":\"mrs\""));
        let back: FrameMeasurement = serde_json::from_str(&json).unwrap();
        assert_eq!((back.width, back.height, back.duration_ms), (m.width, m.height, m.duration_ms));
        assert_eq!(back.channels.len(), m.channels.len());
        let close = |a: f64, b: f64| (a - b).abs() <= 1e-12 * b.abs().max(1e-300);
        let some = |x: Option<f64>| x.unwrap_or(f64::NAN);
        for (a, b) in back.channels.iter().zip(&m.channels) {
            assert_eq!((a.stars_detected, a.noise_source), (b.stars_detected, b.noise_source));
            assert_eq!(a.fwhm_px.is_some(), b.fwhm_px.is_some());
            for (x, y) in [
                (a.stars_fitted, b.stars_fitted),
                (some(a.beta), some(b.beta)),
                (some(a.fwhm_px), some(b.fwhm_px)),
                (some(a.eccentricity), some(b.eccentricity)),
                (a.tflux, b.tflux),
                (a.tmean_flux, b.tmean_flux),
                (a.m_star, b.m_star),
                (a.n_star, b.n_star),
                (a.noise, b.noise),
                (a.median, b.median),
                (a.mad, b.mad),
                (a.median_mean_dev, b.median_mean_dev),
                (a.snr_weight, b.snr_weight),
                (a.noise_scale_low, b.noise_scale_low),
                (a.noise_scale_high, b.noise_scale_high),
                (a.location, b.location),
                (a.scale, b.scale),
                (a.psf_signal_weight, b.psf_signal_weight),
                (a.psf_snr, b.psf_snr),
            ] {
                assert!(close(x, y) || (x.is_nan() && y.is_nan()), "{x} vs {y}");
            }
        }
        let bad = dir.path().join("nope.txt");
        std::fs::write(&bad, b"x").unwrap();
        assert!(measure_frame(&bad, &opts, None, &AtomicBool::new(false)).is_err());
    }

    /// The PSF Signal Weight is quadratic in the signal and inverse-quadratic in the noise: signal x2 gives about x4 on
    /// the weight and the SNR, noise x2 about x0.25, on the same stars.
    #[test]
    fn psf_signal_weight_scales_with_signal_squared_and_inverse_noise_squared() {
        let opts = MeasureOptions::for_test(9_000);
        let run = |amp: f64, noise: f32| {
            let (d, w, h) = crate::test_support::moffat_fixture_field(11, amp, noise);
            measure_planes(&[&d], w, h, &opts, sm::PixelNoise::White, None).remove(0).measurement.channel
        };
        let a = run(1.0, 0.002);
        let b = run(2.0, 0.002);
        let c = run(1.0, 0.004);
        let same_stars = |x: &ChannelMeasurement, y: &ChannelMeasurement| (x.stars_fitted - y.stars_fitted).abs() <= 0.05 * x.stars_fitted;
        assert!(same_stars(&a, &b) && same_stars(&a, &c), "{} {} {}", a.stars_fitted, b.stars_fitted, c.stars_fitted);
        let r = b.psf_signal_weight / a.psf_signal_weight;
        assert!(r > 3.4 && r < 4.6, "signal x2 -> PSFSW ratio {r}");
        let r = b.psf_snr / a.psf_snr;
        assert!(r > 3.6 && r < 4.4, "signal x2 -> PSFSNR ratio {r}");
        let r = c.psf_signal_weight / a.psf_signal_weight;
        assert!(r > 0.19 && r < 0.31, "noise x2 -> PSFSW ratio {r}");
        let r = c.psf_snr / a.psf_snr;
        assert!(r > 0.2 && r < 0.3, "noise x2 -> PSFSNR ratio {r}");
    }

    /// F-6 (Task 11, ruling R11-1): a debayered colour image's list is read on its green plane with the site share 0.5
    /// (shot spread 2), and each star's SNR is S / sigma_S with sigma_S^2 = s S / g + kappa N sigma^2 (1 + N / n)
    /// recomputed from the terms to 1e-9, the correlation the plane's own read. The old per-plane shares 4 / 2 / 4 are
    /// gone with the per-plane lists: the frame has one list, on G.
    #[test]
    fn a_debayered_plane_spreads_the_shot_term_by_its_site_share() {
        let (w, h) = (768usize, 512usize);
        let planes: Vec<Vec<f32>> =
            (0..3).map(|p| crate::test_support::moffat_fixture_field(30 + p as u64, 1.0, 0.002).0).collect();
        let gain = 50000.0;
        let opts = MeasureOptions::for_test(9_000);
        let multi = measure_planes_diagnosed(
            3,
            w,
            h,
            &opts,
            None,
            sm::PixelNoise::Mixed,
            Some(gain),
            None,
            |p| Ok::<_, std::convert::Infallible>(Cow::Borrowed(planes[p].as_slice())),
        )
        .unwrap();
        for (p, m) in multi.iter().map(|m| &m.measurement).enumerate() {
            assert_eq!(m.shot_spread, 2.0, "plane {p}: the list's site share");
            assert!((m.gain.unwrap() - gain / ADU_SCALE as f64).abs() < 1e-12, "plane {p}: {:?}", m.gain);
            assert!(m.fits.len() > 50, "plane {p}: {} fits", m.fits.len());
        }
        let m = &multi[1].measurement;
        let working: Vec<f32> = planes[1].iter().map(|v| v * ADU_SCALE).collect();
        // The fit's SNR reads the matched filter's own noise correlation of the list plane, which the module does not
        // expose; the shot term's spreading and the formula are checked on the white aperture (kappa 1) with the same
        // spreading: sigma_S^2 = s S / g + N sigma^2 (1 + N / n) to 1e-9, and the correlated read is no better than white.
        let noise = sm::ApertureNoise { rho: None, shot_spread: 2.0 };
        let mut checked = 0;
        for f in m.fits.iter().filter(|f| f.snr.is_finite()).take(25) {
            let (white, t) = sm::star_snr(&working, w, h, f, m.gain, None, &noise);
            assert_eq!((t.shot_spread, t.kappa), (2.0, 1.0));
            let var = t.shot_spread * t.s.max(0.0) / m.gain.unwrap()
                + t.n_ap as f64 * t.sigma_sky.powi(2) * (1.0 + t.n_ap as f64 / f64::from(t.n_sky));
            assert!(((t.s / var.sqrt()) / white - 1.0).abs() < 1e-9);
            assert!(f.snr > 0.0 && f.snr <= white * (1.0 + 1e-9), "correlated {} vs white {white}", f.snr);
            checked += 1;
        }
        assert!(checked >= 10, "{checked} stars checked");
    }

    /// Plan B B0 (ruling R-PB0-13): the current tracing span is thread-local, and a plane's fit runs on an image-pool
    /// thread (`pool.install` from a caller that is not a pool worker), so without `install_in_span` its `star_measure`
    /// events (`"ring sky measured"`, `"aperture correction measured"`) were recorded under no span. A frame measured on a
    /// 2-thread pool: both events name their frame and plane.
    #[test]
    fn star_measure_events_keep_their_frame_and_plane_span_across_the_pool() {
        let dir = tempfile::tempdir().unwrap();
        let (plane, w, h) = crate::test_support::moffat_fixture_field(11, 1.0, 0.002);
        let path = write_planes(dir.path(), "pool_span.fits", &[plane.as_slice()], w, h);
        let opts = MeasureOptions::for_test(9_000);
        let logs = crate::test_support::captured_logs(|| {
            let dispatch = tracing::dispatcher::get_default(|d| d.clone());
            let pool = Arc::new(
                rayon::ThreadPoolBuilder::new()
                    .num_threads(2)
                    .start_handler(move |_| {
                        // The guard is leaked on purpose: the pool thread keeps the capture until it exits.
                        std::mem::forget(tracing::dispatcher::set_default(&dispatch));
                    })
                    .build()
                    .unwrap(),
            );
            measure_frame(&path, &opts, Some(&pool), &AtomicBool::new(false)).unwrap();
        });
        for msg in ["ring sky measured", "aperture correction measured"] {
            let lines: Vec<&str> = logs.lines().filter(|l| l.contains(msg)).collect();
            assert!(!lines.is_empty(), "no {msg:?} line in:\n{logs}");
            for l in lines {
                assert!(l.contains("measure_frame{path="), "{msg:?} lost its frame span: {l}");
                assert!(l.contains("measure_plane{plane=0}"), "{msg:?} lost its plane span: {l}");
            }
        }
    }

    /// The config's detection threshold is the matched filter's: `star_options` hands it to the module, and a lower one
    /// finds more of a faint field's stars than a higher one (it was inert before Task 11b).
    #[test]
    fn a_detection_threshold_set_in_the_config_reaches_the_measurement() {
        let mut cfg = crate::stacking::config::AlgorithmConfig::default();
        cfg.measurement.detection_threshold = 4.5;
        let opts = cfg.measure_options();
        let domain = sm::Domain::Calibrated { gain_e_per_unit: None, ceiling: None };
        assert_eq!(star_options(&opts, 1, sm::PixelNoise::White, domain).detection_threshold, 4.5);
        assert_eq!(
            star_options(&MeasureOptions::for_test(9_000), 1, sm::PixelNoise::White, domain).detection_threshold,
            sm::DEFAULT_THRESHOLD
        );
        // A faint field: 150 stars at 1 to 3 sigma of peak signal over the noise.
        let (data, w, h) = fixture_field(11, 0.03, 0.002);
        let detected = |sigma: f64| {
            let mut c = crate::stacking::config::AlgorithmConfig::default();
            c.measurement.detection_threshold = sigma;
            let o = c.measure_options();
            measure_planes(&[&data], w, h, &o, sm::PixelNoise::White, None)[0].measurement.channel.stars_detected
        };
        let (low, high) = (detected(3.0), detected(12.0));
        assert!(low > high, "threshold 3 found {low} stars, threshold 12 found {high}");
    }

    #[test]
    fn counts_and_sums_are_weight_sums_and_equal_plain_counts_when_whole() {
        let (data, w, h) = fixture_field(11, 1.0, 0.002);
        let whole = &measure_planes(&[&data], w, h, &MeasureOptions::for_test(9_000), sm::PixelNoise::White, None)[0].measurement;
        assert!(whole.channel.whole && whole.fits.iter().all(|f| f.weight == 1.0));
        assert_eq!(whole.channel.stars_fitted.to_bits(), (whole.fits.len() as f64).to_bits());
        let unsat = whole.fits.iter().filter(|f| !f.flags.saturated()).count();
        assert_eq!(whole.channel.stars_unsaturated.to_bits(), (unsat as f64).to_bits());
        // A binding limit: N 50 of 150 stars. Each count is a sum of weights, not a number of fits.
        let bound = &measure_planes(&[&data], w, h, &MeasureOptions::for_test(50), sm::PixelNoise::White, None)[0].measurement;
        assert!(!bound.channel.whole, "N 50 binds on 150 stars");
        let sum: f64 = bound.fits.iter().map(|f| f.weight).sum();
        assert!((bound.channel.stars_fitted - sum).abs() <= 1e-9 * sum, "{} vs {sum}", bound.channel.stars_fitted);
        assert!(bound.fits.iter().any(|f| f.weight != 1.0));
        assert!(bound.channel.stars_fitted != bound.fits.len() as f64);
    }

    /// Issue #35: a fit flagged saturated is in the list's counts and in no flux figure. Twelve fits whose fluxes are
    /// spread, four more flagged with fluxes far above them: the sums and the winsorization read the twelve alone, the
    /// RCR count is the twelve's, `fitted` is the list's weight sum and `unsaturated` the twelve's. Fails when the
    /// flagged fits enter `tflux`, `tmean_flux` or the RCR.
    #[test]
    fn a_flagged_fit_is_counted_in_the_list_and_in_no_flux_sum() {
        let clean: Vec<StarFit> = (0..12)
            .map(|i| StarFit { weight: 1.0 + (i % 3) as f64, ..StarFit::test_at(10.0 + i as f64, 10.0, 1000.0 + 37.0 * i as f64) })
            .collect();
        let mut with_flagged = clean.clone();
        for i in 0..4 {
            let mut f = StarFit::test_at(50.0 + i as f64, 50.0, 90_000.0 + 1000.0 * i as f64);
            f.flags = sm::StarFlags::SATURATED;
            f.weight = 2.0;
            with_flagged.push(f);
        }
        let (a, b) = (ht_sums(&clean), ht_sums(&with_flagged));
        assert_eq!(a.tflux.to_bits(), b.tflux.to_bits());
        assert_eq!(a.tmean_flux.to_bits(), b.tmean_flux.to_bits());
        assert_eq!(a.rejected, b.rejected);
        assert_eq!(a.unsaturated.to_bits(), b.unsaturated.to_bits());
        assert_eq!(b.fitted.to_bits(), (a.fitted + 8.0).to_bits());
        // A list of flagged fits alone: counted, no flux, no panic.
        let only: Vec<StarFit> = with_flagged.iter().filter(|f| f.flags.saturated()).cloned().collect();
        let c = ht_sums(&only);
        assert_eq!((c.fitted, c.unsaturated, c.tflux, c.tmean_flux, c.rejected), (8.0, 0.0, 0.0, 0.0, 0));
    }
}
