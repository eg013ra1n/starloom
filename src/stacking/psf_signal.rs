//! The PSF-signal family of frame-quality estimators (math reference §1;
//! spec §4.1): the PSF Signal Weight / PSF SNR formulas, the group β (the
//! cache-key constant is `star_measure::MEASURE_VERSION`). The elliptical
//! Moffat fits, the star flux (from Plan A Task 10 the model's FWTM flux times the plane's aperture correction), the
//! robust totals, the large-scale background residual and MRS
//! noise moved to [`crate::star_measure`] (one star-measurement path, Plan A
//! Task 2) and are re-exported here, so every `psf_signal::…` caller is
//! unchanged. The released fit wrappers and the group β went with the released path (one yardstick, Task 11a).
//! Coordinates are 0-based pixel centres.

pub use crate::star_measure::domain::{
    BACKGROUND_MODEL_CELL_PX, MRS_LAYER1_GAIN, MRS_LAYERS, N_STAR_FROM_MAD,
};
pub use crate::star_measure::{
    background_residual, fwtm_from_alpha, model_flux_in_fwtm, noise_mrs, signal_totals, FitOutcome, FitParams,
    FluxCorrection, Seed, SignalTotals, StarFit, RCR_LIMIT,
};

/// Numerator constant of the PSF Signal Weight formula (see [`psf_signal_weight`]); dimensionless.
pub const PSFSW_NUM: f64 = 5.326e-6;
/// Denominator constant of the PSF Signal Weight formula (see [`psf_signal_weight`]); dimensionless.
pub const PSFSW_DEN: f64 = 9.0e6;
/// Numerator constant of the PSF SNR formula (see [`psf_snr`]); dimensionless.
pub const PSFSNR_NUM: f64 = 1.316e-7;
/// Denominator constant of the PSF SNR formula (see [`psf_snr`]); dimensionless.
pub const PSFSNR_DEN: f64 = 4.987e6;

/// `PSFSW = (5.326e-6 · TFlux · TMeanFlux) / (9.0e6 · σ_N · M*)`; 0 when
/// the denominator is not positive.
pub fn psf_signal_weight(tflux: f64, tmean_flux: f64, sigma_n: f64, m_star: f64) -> f64 {
    if !(sigma_n > 0.0) || !(m_star > 0.0) {
        return 0.0;
    }
    let w = PSFSW_NUM * tflux * tmean_flux / (PSFSW_DEN * sigma_n * m_star);
    if w.is_finite() && w > 0.0 {
        w
    } else {
        0.0
    }
}

/// `PSFSNR = (1.316e-7 · TFlux²) / (4.987e6 · σ_N²)`; 0 when σ_N ≤ 0.
pub fn psf_snr(tflux: f64, sigma_n: f64) -> f64 {
    if !(sigma_n > 0.0) {
        return 0.0;
    }
    let s = PSFSNR_NUM * tflux * tflux / (PSFSNR_DEN * sigma_n * sigma_n);
    if s.is_finite() {
        s
    } else {
        0.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn estimator_formulas_by_hand() {
        let w = psf_signal_weight(1000.0, 50.0, 0.01, 0.007);
        assert!((w - 5.326e-6 * 1000.0 * 50.0 / (9.0e6 * 0.01 * 0.007)).abs() < 1e-12);
        assert_eq!(psf_signal_weight(1000.0, 50.0, 0.0, 0.007), 0.0);
        assert_eq!(psf_signal_weight(1000.0, 50.0, 0.01, 0.0), 0.0);
        let s = psf_snr(1000.0, 0.01);
        assert!((s - 1.316e-7 * 1e6 / (4.987e6 * 1e-4)).abs() < 1e-9);
        assert_eq!(psf_snr(1000.0, 0.0), 0.0);
        // scale invariance: everything ×65535 gives the same weights
        let k = 65535.0;
        assert!(
            (psf_signal_weight(1000.0 * k, 50.0 * k, 0.01 * k, 0.007 * k) - w).abs() < 1e-9 * w
        );
        assert!((psf_snr(1000.0 * k, 0.01 * k) - s).abs() < 1e-9 * s);
    }
}
