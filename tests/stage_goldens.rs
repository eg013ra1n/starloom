//! Stage goldens (spec SL-7): every stage runs on a fixed synthetic input on a 2-thread pool, and its output checksum
//! is tied to the version that owns it. A change that moves a stage's bytes while its version stays is red here, and so
//! is a version bump with no new row, so a numeric change can never reach the caches unversioned.
//!
//! # Recording a row
//!
//! Nothing writes the table. Run
//! `cargo test -p starloom --test stage_goldens -- --nocapture`, copy the literal the failure message (or, on a
//! platform with no rows yet, the `eprintln!`) prints into [`GOLDENS`] by hand, and do it in the same change as the
//! version bump. A change that moves no number records its row with the reason in its commit message.
//!
//! # What a row is valid for
//!
//! A row is valid for the rustafits revision `Cargo.lock` locks (Athenaeum's workspace lock inside Athenaeum; SL-18): the measure, pass-1, register, normalization
//! and integrate stages run rustafits' star fit. A red row right after a rustafits bump means rustafits moved numbers:
//! with its `MEASURE_VERSION` raised the rows ask for a new record; without it, stop the bump (the rustafits rule).
//!
//! # Platforms
//!
//! Every float stage is recorded per platform (`<arch>-<os>`): `exp` and `powf` round one ulp differently from one
//! libm to the next. A platform with no rows of its own checks determinism only (two runs agree) and prints the rows
//! it would record. The one float-free stage, `ln_grid_format`, has the platform `"*"` and is enforced everywhere.
//! A red float row when neither starloom nor rustafits changed points at the system libm first: compare the macOS
//! version recorded beside the rows.
#![cfg(feature = "stack")]

use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

use starloom::calibration_library::cosmetic::{
    apply_hot_pixel_correction, hot_pixel_map_from_dark, HotPixelMapOutcome,
};
use starloom::calibration_library::light_cal::{
    calibrate_light_compute_with_cards, LightCalInputs, NoFlatCards,
};
use starloom::calibration_library::params::{FlatNormMode, LightCalParams};
use starloom::calibration_library::LIGHT_CAL_VERSION;
use starloom::fits_writer::write_fits_f32;
use starloom::geometry::ransac::SplitMix64;
use starloom::geometry::{Linear, LinearKind, PixelMap};
use starloom::integration::combine::{IntegrationRecipe, Rejection};
use starloom::integration::engine::{
    integrate_bias_like, integrate_flat, EngineProgress, FlatPrecal, ENGINE_VERSION,
};
use starloom::integration::io_policy::IoPolicy;
use starloom::integration::stats::NormalizationPair;
use starloom::resample::{warp_rows, Plane};
use starloom::stacking::config::{DrizzleKernel, DRIZZLE_KERNEL_VERSION};
use starloom::stacking::drizzle::{drizzle_group, DrizzleFrame, DrizzleInput, DrizzleProgress};
use starloom::stacking::fits_artifact::{write_fits, FITS_ARTIFACT_VERSION};
use starloom::stacking::integrate::{
    integrate_group, GroupInput, GroupProgress, IntegrationConfig, NormalizationConfig, StackFrame,
    INTEGRATE_VERSION, SNR_GAIN_VERSION,
};
use starloom::stacking::ln::grid::{LnFrameGrids, LnGrid, LN_GRID_VERSION};
use starloom::stacking::ln::reference::LnReference;
use starloom::stacking::ln::{normalize_frame, LnReferenceForDetection, LnScaleSeeds, LN_MODEL_VERSION};
use starloom::stacking::measure::{
    measure_frame_full, MeasureOptions, MeasureTimings, MEASURE_STAGE_VERSION,
};
use starloom::stacking::psf_signal::StarFit;
use starloom::stacking::register::align::{SeedPolicy, ALIGN_VERSION};
use starloom::stacking::register::frame::{reference_stars, register_frame};
use starloom::stacking::register::{scale_gate_for, RegistrationConfig};
use starloom::stacking::weights::FrameWeight;
use starloom::star_measure::{StarFlags, MEASURE_VERSION};
use starloom::storage_class::StorageClass;
use starloom::test_support::{add_noise, synthetic_star_field};

/// One recorded row: a stage's output checksum on a platform, at the versions it was recorded at.
struct Golden {
    stage: &'static str,
    platform: &'static str,
    versions: &'static [(&'static str, u32)],
    checksum: u64,
}

/// One computed stage. `versions` names the owning version first, then the upstream ones the stage's Athenaeum hash
/// folds. `portable` marks a float-free stage (its row's platform is `"*"`).
struct Computed {
    stage: &'static str,
    versions: &'static [&'static str],
    portable: bool,
    checksum: u64,
}

/// The recorded rows, upstream first. A row is recorded by hand (see the module doc).
const GOLDENS: &[Golden] = &[
    // register, warp, ln_model, integrate, snr_gain and pipeline at `ALIGN_VERSION` 5, `LN_MODEL_VERSION` 13 and
    // `INTEGRATE_VERSION` 7 (Athenaeum issue #175: every fixture is one camera's frames over one field, with no empty border):
    // no checksum moved, confirmed by this test on x86_64-linux 2026-12-30. The aarch64-macos and x86_64-windows rows are
    // re-keyed by the versions alone and were not run on those platforms.
    // `LN_MODEL_VERSION` 7 and `INTEGRATE_VERSION` 3 (Athenaeum #72): the aarch64-macos ln_model, integrate, snr_gain and
    // pipeline rows moved by their versions alone, the checksums stand. The x86_64 rows of those stages wait for CI.
    // aarch64-macos, macOS 27.2.1 (sw_vers -productVersion): the stages the one yardstick changed (measure, register, ln_model, integrate, snr_gain, pipeline) re-recorded at rustafits a41b70b (`MEASURE_VERSION` 9, branch feat/one-yardstick); re-recorded again at rustafits 17e1753 (`MEASURE_VERSION` 10, issue #24, the growth curve's sky): the measure, register and integrate checksums did not move, ln_model, snr_gain and pipeline did; the other rows hold from rustafits 1.9.0 (a8e6b79). Re-recorded at rustafits a3def30 (`MEASURE_VERSION` 11, issue #35, the per-star clipped-star test, and starloom's flux sums that read no flagged fit): no checksum moved (no fixture holds a clipped star), only the version the row is keyed on. The x86_64 rows of those stages are the MEASURE_VERSION 11 ones from Athenaeum pipeline 559; the x86_64 rows of the other stages, the pipeline rows included, are still the 0.3.0 ones. The aarch64-macos rows carrying `MEASURE_STAGE_VERSION` are re-keyed at 3 (issue #35: the flux sums take no fit flagged saturated; no checksum moved, no fixture holds a clipped star), and so are the x86_64 rows of measure, register, ln_model, integrate and snr_gain (pipeline 559). The aarch64-macos rows of register, warp and pipeline are re-keyed at `ALIGN_VERSION` 3 (issue #37: registration's star list reads the fits flagged clipped beside the block and applies no absolute amplitude cut; no checksum moved, no fixture holds a clipped star or a binding list, run by hand 2026-12-19); so are the x86_64-linux and x86_64-windows rows of register and warp (Athenaeum pipeline 563, below). The aarch64-macos rows carrying `MEASURE_STAGE_VERSION` are re-keyed at 4 (issue #37, round F1: a binding limit's list changes under the block's floor, and the clipped stars fitted apart carry `BLOCK`; no checksum moved, no fixture holds a binding list or a clipped star, run by hand 2026-12-19); so are the x86_64 rows of measure, register, ln_model, integrate and snr_gain (pipeline 563, below: no checksum moved). The x86_64 pipeline rows stay the 0.3.0 ones: Athenaeum's CI builds no `pipeline` feature. The aarch64-macos rows carrying `MEASURE_STAGE_VERSION` are re-keyed at 5 (Athenaeum issue #29: the channel carries the gross facts, the judged seeds, the streak share and cover and the ring census, which stacking's Measure now asks for), copied from this test's output 2026-12-20: the measure checksum moved (the payload gains the five fields), register, ln_model, integrate, snr_gain and pipeline did not (no figure reads the facts). The x86_64 rows skipped 5 (recorded at 6, below); the aarch64-macos rows carrying `MEASURE_STAGE_VERSION` are re-keyed again at 6 (Athenaeum issue #29 part 2: the channel carries the frame's elongation in pixels, rustafits' `FrameAggregates::elongation_px`), copied from this test's output 2026-12-20: the measure checksum moved (0x8fd3ce1f0cd5b581 to 0x95b6867b9c43fba7: the payload gains `elongationPx`), register, ln_model, integrate, snr_gain and pipeline did not (no figure moves; the pipeline checksum hashes plane data only, its row is re-keyed). The x86_64 rows of measure, register, ln_model, integrate and snr_gain are re-recorded at 6 from Athenaeum pipeline 565 (below): only the measure checksum moved, to the aarch64-macos value (the measure payload is the same on the three platforms); the x86_64 pipeline rows stay the 0.3.0 ones. The aarch64-macos rows carrying `MEASURE_STAGE_VERSION` are re-keyed at 7 and `MEASURE_VERSION` 12 (Athenaeum issue #42: a calibrated plane's fits read the noise by position, rustafits 282113e), copied from this test's output 2026-12-21: the measure checksum did not move (0x95b6867b9c43fba7), register (0x9e7bb9b8e0bf1ed0 to 0xa32339048eeaa03a), ln_model (0x883c4ae308fcf727 to 0xa473dca3f4a17959) and pipeline (0xf3d9713da0327887 to 0x293bdaaf74f2af6f) moved with the calibrated fixture's fits, integrate and snr_gain did not. The x86_64 rows of measure, register, ln_model, integrate and snr_gain are re-recorded at 7 and 12 from Athenaeum pipeline 569 (below): register and ln_model moved, measure, integrate and snr_gain did not (the x86_64 pipeline rows stay the 0.3.0 ones). The aarch64-macos rows carrying `MEASURE_STAGE_VERSION` or `LIGHT_CAL_VERSION` are re-keyed at 9, `MEASURE_VERSION` 14 and `LIGHT_CAL_VERSION` 2 (Athenaeum issue #70: each frame's own scale, the camera's ceiling), copied from this test's output 2026-12-23. The x86_64 rows of those stages are owed to CI. The aarch64-macos rows carrying `MEASURE_VERSION` are re-keyed at 15 (Athenaeum issue #57: the star SNR reads the plane's noise correlation again), copied from this test's output 2026-12-24: no checksum moved, the measure, register, ln_model, integrate, snr_gain and pipeline ones included (no checksummed figure of these fixtures reads that SNR). The x86_64 rows are owed to CI.
    // aarch64-macos at `MEASURE_STAGE_VERSION` 11 and `ALIGN_VERSION` 4 (Athenaeum issue #86: no cut on a star's shape, in registration and in the block's floor), copied from this test's output on the dev Mac 2026-12-26: the pipeline checksum moved (each of its lights holds three blended pairs of eccentricity 0.80 to 0.87, which registration now reads), no other did (no other fixture holds such a fit, and none a binding list).
    // aarch64-macos, the six rows at `MEASURE_STAGE_VERSION` 12, `MEASURE_VERSION` 18 and `INTEGRATE_VERSION` 6 (Athenaeum issues #143,
    // #150 and #155), and the x86_64-linux row of measure, whose record gained the frame's stated gain (no other figure moved):
    // copied from this test's output on the dev Mac and on our Linux runner 2026-12-28.
    // aarch64-macos, the six rows at `MEASURE_STAGE_VERSION` 13 (Athenaeum issue #161: the payload gains the light of a second
    // image, no figure moves): the checksums of 12 stand, confirmed by this test on the dev Mac 2026-12-29.
    Golden { stage: "measure", platform: "aarch64-macos", versions: &[("MEASURE_STAGE_VERSION", 13), ("MEASURE_VERSION", 18)], checksum: 0x8e41f2a55348d4d2 },
    Golden { stage: "register", platform: "aarch64-macos", versions: &[("ALIGN_VERSION", 5), ("MEASURE_STAGE_VERSION", 13), ("MEASURE_VERSION", 18)], checksum: 0x64075be276965132 },
    Golden { stage: "warp", platform: "aarch64-macos", versions: &[("ALIGN_VERSION", 5)], checksum: 0x57b84de494726d1c },
    // aarch64-macos and `*`, re-recorded at `MEASURE_STAGE_VERSION` 10, `MEASURE_VERSION` 16 and `FITS_ARTIFACT_VERSION` 5 (Athenaeum issues #82 and #83: disc sums at fixed radii), copied from this test's output on the dev Mac 2026-12-26: the `.athf` bytes, snr_gain and pipeline moved (the frame weights read one disc), no other checksum did. The x86_64 rows are owed (Athenaeum #16).
    // aarch64-macos, re-recorded at `LN_MODEL_VERSION` 10 (Athenaeum issue #80: clipped stars are left out by the lists' marks), copied from this test's output on the dev Mac 2026-12-25, never computed by hand; equal to the x86_64-linux value.
    Golden { stage: "ln_model", platform: "aarch64-macos", versions: &[("LN_MODEL_VERSION", 13), ("MEASURE_STAGE_VERSION", 13), ("MEASURE_VERSION", 18)], checksum: 0xab6aeb15013f9a2e },
    // aarch64-macos: ln_model, integrate, snr_gain and pipeline at `LN_MODEL_VERSION` 11, `INTEGRATE_VERSION` 5 and `SNR_GAIN_VERSION` 5 (Athenaeum issue #129), copied from this test's output on the dev Mac 2026-12-26; no checksum moved.
    // Float-free, enforced on every platform.
    Golden { stage: "ln_grid_format", platform: "*", versions: &[("LN_GRID_VERSION", 1)], checksum: 0x0c6a45d93ef3d17b },
    Golden { stage: "fits_artifact_format", platform: "*", versions: &[("FITS_ARTIFACT_VERSION", 5)], checksum: 0xebea589c4d36af33 },
    // aarch64-macos integrate, snr_gain and pipeline at `INTEGRATE_VERSION` 4 (Athenaeum #78: Auto is ESD from 20 frames),
    // copied from this test's output: by their version alone, no fixture group reaches 20 frames. x86_64 waits for CI.
    // aarch64-macos: the same three, still at `INTEGRATE_VERSION` 6, which no release has (Athenaeum issue #155: a frame
    // without a stated gain, as those of the fixtures, loses only what the percentile clip would cut too), copied from this
    // test's output on the dev Mac 2026-12-28.
    Golden { stage: "integrate", platform: "aarch64-macos", versions: &[("INTEGRATE_VERSION", 7), ("ENGINE_VERSION", 2), ("MEASURE_STAGE_VERSION", 13), ("MEASURE_VERSION", 18)], checksum: 0xbeeaee875bbeb3be },
    // aarch64-macos snr_gain and pipeline at `SNR_GAIN_VERSION` 4 (Athenaeum issue #82), copied from this test's output
    // on the dev Mac 2026-12-26: the gain's checksum stands (its fixture hands the positions in). x86_64 waits for CI.
    Golden { stage: "snr_gain", platform: "aarch64-macos", versions: &[("SNR_GAIN_VERSION", 5), ("INTEGRATE_VERSION", 7), ("ENGINE_VERSION", 2), ("MEASURE_STAGE_VERSION", 13), ("MEASURE_VERSION", 18)], checksum: 0x59fc3761cb691b49 },
    Golden { stage: "drizzle", platform: "aarch64-macos", versions: &[("DRIZZLE_KERNEL_VERSION", 2)], checksum: 0xbedfc3aff9989e37 },
    Golden { stage: "master_bias", platform: "aarch64-macos", versions: &[("ENGINE_VERSION", 2)], checksum: 0x9bda271ac4ddb582 },
    Golden { stage: "master_flat", platform: "aarch64-macos", versions: &[("ENGINE_VERSION", 2)], checksum: 0x606511c5b2815ad7 },
    Golden { stage: "master_linear_fit", platform: "aarch64-macos", versions: &[("ENGINE_VERSION", 2)], checksum: 0xb31a98695445be92 },
    Golden { stage: "master_esd", platform: "aarch64-macos", versions: &[("ENGINE_VERSION", 2)], checksum: 0x0592a4bcfa168b06 },
    Golden { stage: "master_linear_fit_ties", platform: "aarch64-macos", versions: &[("ENGINE_VERSION", 2)], checksum: 0xc2a501f402e6ca7c },
    Golden { stage: "master_esd_n78", platform: "aarch64-macos", versions: &[("ENGINE_VERSION", 2)], checksum: 0x948ed0d6396d542f },
    Golden { stage: "light_cal", platform: "aarch64-macos", versions: &[("LIGHT_CAL_VERSION", 2)], checksum: 0x1c7a4c66d0374d8c },
    Golden { stage: "cosmetic", platform: "aarch64-macos", versions: &[("LIGHT_CAL_VERSION", 2)], checksum: 0x7f7b15225c17ae02 },
    // The whole chain (`pipeline::run`, with the drizzle): PIPELINE_VERSION first, then every stage and format version it runs. The checksum hashes plane data only.
    #[cfg(feature = "pipeline")]
    // aarch64-macos, re-recorded at `LN_MODEL_VERSION` 10 (Athenaeum issue #80: clipped stars are left out by the lists' marks), copied from this test's output on the dev Mac 2026-12-25, never computed by hand; the checksum stands.
    // Re-recorded at `SNR_GAIN_VERSION` 4 (Athenaeum issue #82): the checksum moved with the frame weights, which have no
    // version of their own (they are computed again in every run).
    Golden { stage: "pipeline", platform: "aarch64-macos", versions: &[("PIPELINE_VERSION", 1), ("LIGHT_CAL_VERSION", 2), ("ENGINE_VERSION", 2), ("MEASURE_STAGE_VERSION", 13), ("MEASURE_VERSION", 18), ("ALIGN_VERSION", 5), ("LN_MODEL_VERSION", 13), ("LN_GRID_VERSION", 1), ("FITS_ARTIFACT_VERSION", 5), ("INTEGRATE_VERSION", 7), ("SNR_GAIN_VERSION", 5), ("DRIZZLE_KERNEL_VERSION", 2)], checksum: 0x62e5331027913912 },
    // x86_64-linux, GitHub runner ubuntu-26.04, image 20261116.88.1, rustafits 1.10.0 (the revision `Cargo.lock` locks): copied from the CI output of run 45576945801
    // (PR #2), never computed by hand; the rows of measure, register, ln_model, integrate and snr_gain are replaced just below.
    // x86_64-linux, our Linux CI runner (Ubuntu 24.04 container, glibc 2.39): warp copied from the output of Athenaeum pipeline 563 (job 2424, test/issue-37 at 5bf3a44c, rustafits feat/one-yardstick 6c19f2b, `ALIGN_VERSION` 3); measure, register, ln_model, integrate and snr_gain copied from the output of Athenaeum pipeline 565 (job 2428, test/issue-29 at 9936ef0f, rustafits feat/one-yardstick e9286e6 through Athenaeum's [patch], `MEASURE_STAGE_VERSION` 6, Athenaeum issue #29), never computed by hand; against pipeline 563's rows only the measure checksum moved (0x59dc8a4f83b5df70 to 0x95b6867b9c43fba7, the aarch64-macos value: the channel carries the gross facts and `elongationPx`), the other four are re-keyed only. Measure, register, ln_model, integrate and snr_gain re-recorded at `MEASURE_STAGE_VERSION` 7 and `MEASURE_VERSION` 12 from the output of Athenaeum pipeline 569 (job 2437, test/issue-42-rows at 0e80c2fb, this test run with --nocapture, rustafits feat/one-yardstick 5b675a4 through Athenaeum's [patch], Athenaeum issue #42), never computed by hand: register moved (0x5743a468b04c246d to 0x5d30ecf5818bfbdd) and ln_model (0x883c4ae308fcf727 to 0xa473dca3f4a17959, the aarch64-macos value) with the calibrated fixture's fits, measure, integrate and snr_gain are re-keyed only.
    // x86_64-linux: measure, register, integrate, snr_gain, light_cal and cosmetic took the version numbers of issues #42 to #72 on 2026-12-25 (Athenaeum issue #80, this test's output on our Linux runner); their checksums did not move.
    // x86_64-linux: the six rows that carry `MEASURE_VERSION` are re-keyed at 16 (Athenaeum issue #83: a mosaic star carries an aperture sum; no fixture is a mosaic), and integrate, snr_gain and pipeline at `INTEGRATE_VERSION` 4 (issue #78, owed until now), from this test's output on our Linux runner 2026-12-26; no checksum moved.
    // The same six again at `MEASURE_STAGE_VERSION` 10, `SNR_GAIN_VERSION` 4 and `FITS_ARTIFACT_VERSION` 5 (Athenaeum issue #82: seven disc sums a star), copied from this test's output on our Linux runner 2026-12-26; only pipeline's checksum moved, to the macOS one.
    // x86_64-linux at `MEASURE_STAGE_VERSION` 11 and `ALIGN_VERSION` 4 (Athenaeum issue #86: no cut on a star's shape), copied from this test's output on our Linux runner 2026-12-26 (Athenaeum `39d47ce8`, starloom 8938828, rustafits 52a5b0c), never computed by hand.
    // x86_64-linux: the six rows that carry `MEASURE_VERSION` are re-keyed at 17 (Athenaeum issue #139: a mosaic's half-flux radius and star count, which no stage computes with), from this test's output on our Linux runner 2026-12-27; no checksum moved. The aarch64-macos rows the same way on the dev Mac 2026-12-27, no checksum moved. The x86_64-windows rows are owed.
    // x86_64-linux: the same six at `MEASURE_STAGE_VERSION` 12 and `MEASURE_VERSION` 18 (Athenaeum issue #143: frames that are not a camera's own), from this test's output on our Linux runner 2026-12-28: register, ln_model, snr_gain and pipeline moved with the fits they read (a star's angle has no limits, the correlation of a master's noise is read over 3 px without the faint stars' part), measure and integrate did not. The aarch64-macos and x86_64-windows rows are owed.
    // x86_64-linux, the six rows at `MEASURE_STAGE_VERSION` 13 (Athenaeum issue #161), copied from this test's output on our
    // Linux machine 2026-12-29: no checksum moved.
    Golden { stage: "measure", platform: "x86_64-linux", versions: &[("MEASURE_STAGE_VERSION", 13), ("MEASURE_VERSION", 18)], checksum: 0x8e41f2a55348d4d2 },
    Golden { stage: "register", platform: "x86_64-linux", versions: &[("ALIGN_VERSION", 5), ("MEASURE_STAGE_VERSION", 13), ("MEASURE_VERSION", 18)], checksum: 0x585b217cbec0542d },
    Golden { stage: "warp", platform: "x86_64-linux", versions: &[("ALIGN_VERSION", 5)], checksum: 0x57b84de494726d1c },
    // x86_64-linux, re-recorded at `LN_MODEL_VERSION` 10 (Athenaeum issue #80: clipped stars are left out by the lists' marks), copied from this test's output on our Linux runner (Ubuntu 26.04) 2026-12-25, never computed by hand.
    // x86_64-linux: ln_model, integrate, snr_gain and pipeline at `LN_MODEL_VERSION` 11, `INTEGRATE_VERSION` 5 and `SNR_GAIN_VERSION` 5 (Athenaeum issue #129: a canvas is read on its covered pixels), copied from this test's output on our Linux runner 2026-12-26; no checksum moved (every fixture fills its canvas). The aarch64-macos and x86_64-windows rows are owed.
    // x86_64-linux: ln_model and pipeline at `LN_MODEL_VERSION` 12 (Athenaeum issue #146: one background, of the difference), copied from this test's output on our Linux runner 2026-12-28; both checksums moved. The aarch64-macos and x86_64-windows rows are owed.
    Golden { stage: "ln_model", platform: "x86_64-linux", versions: &[("LN_MODEL_VERSION", 13), ("MEASURE_STAGE_VERSION", 13), ("MEASURE_VERSION", 18)], checksum: 0xab6aeb15013f9a2e },
    // x86_64-linux: integrate, snr_gain and pipeline at `INTEGRATE_VERSION` 6 (Athenaeum issue #155: under 8 frames Auto rejects by expected noise), copied from this test's output on our Linux runner 2026-12-28; the three checksums moved. The aarch64-macos and x86_64-windows rows are owed.
    // x86_64-linux: integrate, pipeline, snr_gain moved with the rule for a frame of which not all is known (Athenaeum issue #155), under the unreleased `INTEGRATE_VERSION` 6; copied from our Linux runner (linrunner1, Athenaeum b3c27fde)
    Golden { stage: "integrate", platform: "x86_64-linux", versions: &[("INTEGRATE_VERSION", 7), ("ENGINE_VERSION", 2), ("MEASURE_STAGE_VERSION", 13), ("MEASURE_VERSION", 18)], checksum: 0xbeeaee875bbeb3be },
    Golden { stage: "snr_gain", platform: "x86_64-linux", versions: &[("SNR_GAIN_VERSION", 5), ("INTEGRATE_VERSION", 7), ("ENGINE_VERSION", 2), ("MEASURE_STAGE_VERSION", 13), ("MEASURE_VERSION", 18)], checksum: 0x0ee6f749695f8be9 },
    Golden { stage: "drizzle", platform: "x86_64-linux", versions: &[("DRIZZLE_KERNEL_VERSION", 2)], checksum: 0xbedfc3aff9989e37 },
    Golden { stage: "master_bias", platform: "x86_64-linux", versions: &[("ENGINE_VERSION", 2)], checksum: 0x9bda271ac4ddb582 },
    Golden { stage: "master_flat", platform: "x86_64-linux", versions: &[("ENGINE_VERSION", 2)], checksum: 0x606511c5b2815ad7 },
    Golden { stage: "light_cal", platform: "x86_64-linux", versions: &[("LIGHT_CAL_VERSION", 2)], checksum: 0x1c7a4c66d0374d8c },
    Golden { stage: "cosmetic", platform: "x86_64-linux", versions: &[("LIGHT_CAL_VERSION", 2)], checksum: 0x7f7b15225c17ae02 },
    // x86_64-linux: the four rejection-kernel stages, copied from the CI output of run 46185787088 (PR #3), never computed by hand.
    Golden { stage: "master_linear_fit", platform: "x86_64-linux", versions: &[("ENGINE_VERSION", 2)], checksum: 0xb31a98695445be92 },
    Golden { stage: "master_esd", platform: "x86_64-linux", versions: &[("ENGINE_VERSION", 2)], checksum: 0x0592a4bcfa168b06 },
    Golden { stage: "master_linear_fit_ties", platform: "x86_64-linux", versions: &[("ENGINE_VERSION", 2)], checksum: 0xc2a501f402e6ca7c },
    Golden { stage: "master_esd_n78", platform: "x86_64-linux", versions: &[("ENGINE_VERSION", 2)], checksum: 0x948ed0d6396d542f },
    #[cfg(feature = "pipeline")]
    // x86_64-linux, re-recorded at `LN_MODEL_VERSION` 10 (Athenaeum issue #80: clipped stars are left out by the lists' marks), copied from this test's output on our Linux runner (Ubuntu 26.04) 2026-12-25, never computed by hand.
    Golden { stage: "pipeline", platform: "x86_64-linux", versions: &[("PIPELINE_VERSION", 1), ("LIGHT_CAL_VERSION", 2), ("ENGINE_VERSION", 2), ("MEASURE_STAGE_VERSION", 13), ("MEASURE_VERSION", 18), ("ALIGN_VERSION", 5), ("LN_MODEL_VERSION", 13), ("LN_GRID_VERSION", 1), ("FITS_ARTIFACT_VERSION", 5), ("INTEGRATE_VERSION", 7), ("SNR_GAIN_VERSION", 5), ("DRIZZLE_KERNEL_VERSION", 2)], checksum: 0x62e5331027913912 },
    // x86_64-windows, GitHub runner windows-2025-vs2026, image 20261116.315.1, rustafits 1.10.0 (the revision `Cargo.lock` locks): copied from the CI output of run 45576945801
    // (PR #2), never computed by hand; the rows of measure, register, ln_model, integrate and snr_gain are replaced just below.
    // x86_64-windows, our Windows CI runner (Windows 11, MSVC): warp copied from the output of Athenaeum pipeline 563 (job 2425, test/issue-37 at 5bf3a44c, rustafits feat/one-yardstick 6c19f2b, `ALIGN_VERSION` 3); measure, register, ln_model, integrate and snr_gain copied from the output of Athenaeum pipeline 565 (job 2429, test/issue-29 at 9936ef0f, rustafits feat/one-yardstick e9286e6 through Athenaeum's [patch], `MEASURE_STAGE_VERSION` 6, Athenaeum issue #29), never computed by hand; against pipeline 563's rows only the measure checksum moved (0x59dc8a4f83b5df70 to 0x95b6867b9c43fba7, the aarch64-macos value: the channel carries the gross facts and `elongationPx`), the other four are re-keyed only. Measure, register, ln_model, integrate and snr_gain re-recorded at `MEASURE_STAGE_VERSION` 7 and `MEASURE_VERSION` 12 from the output of Athenaeum pipeline 569 (job 2438, test/issue-42-rows at 0e80c2fb, this test run with --nocapture, rustafits feat/one-yardstick 5b675a4 through Athenaeum's [patch], Athenaeum issue #42), never computed by hand: register moved (0x1c7046b06a8c46ae to 0x4ce6e21be31faf8b) and ln_model (0x883c4ae308fcf727 to 0xa473dca3f4a17959, the aarch64-macos value) with the calibrated fixture's fits, measure, integrate and snr_gain are re-keyed only.
    // x86_64-windows, our Windows CI runner: the nine rows of the round's versions (measure, register, warp, ln_model, integrate, snr_gain, light_cal, cosmetic, pipeline), copied from the output of Athenaeum pipeline 579 (job 2462, `afd4fe6f`, starloom a3a2150, rustafits 1a583ce, Athenaeum issue #16), never computed by hand; ln_model's and pipeline's checksums moved (issues #61, #77, #80, #82, #86), the others stand.
    // x86_64-windows: measure, register, ln_model, integrate and snr_gain at `MEASURE_STAGE_VERSION` 12, `MEASURE_VERSION` 18, `LN_MODEL_VERSION` 12 and `INTEGRATE_VERSION` 6 (Athenaeum issues #143, #146, #150, #155), copied from the output of Athenaeum pipeline 618 (job 2537, our Windows CI runner), never computed by hand; all but register equal the aarch64-macos and x86_64-linux values. The pipeline row is owed to this repository's own CI.
    // x86_64-windows, the six rows at `MEASURE_STAGE_VERSION` 13 (Athenaeum issue #161): re-keyed by the version alone, the
    // checksums of 12 stand and were not run on this platform.
    Golden { stage: "measure", platform: "x86_64-windows", versions: &[("MEASURE_STAGE_VERSION", 13), ("MEASURE_VERSION", 18)], checksum: 0x8e41f2a55348d4d2 },
    Golden { stage: "register", platform: "x86_64-windows", versions: &[("ALIGN_VERSION", 5), ("MEASURE_STAGE_VERSION", 13), ("MEASURE_VERSION", 18)], checksum: 0x621de0d305ef5b86 },
    Golden { stage: "warp", platform: "x86_64-windows", versions: &[("ALIGN_VERSION", 5)], checksum: 0x57b84de494726d1c },
    // x86_64-windows: ln_model, integrate and snr_gain at `LN_MODEL_VERSION` 11, `INTEGRATE_VERSION` 5 and `SNR_GAIN_VERSION` 5 (Athenaeum issue #129), copied from the output of Athenaeum pipeline 594 (job 2489, our Windows CI runner), never computed by hand; no checksum moved. The pipeline row comes from this repository's own CI (run 52027862786).
    Golden { stage: "ln_model", platform: "x86_64-windows", versions: &[("LN_MODEL_VERSION", 13), ("MEASURE_STAGE_VERSION", 13), ("MEASURE_VERSION", 18)], checksum: 0xab6aeb15013f9a2e },
    // x86_64-windows: integrate, snr_gain moved with the rule for a frame of which not all is known (Athenaeum issue #155), under the unreleased `INTEGRATE_VERSION` 6; copied from the output of Athenaeum pipeline 621 (job 2540, wintest/line-n at b3c27fde)
    Golden { stage: "integrate", platform: "x86_64-windows", versions: &[("INTEGRATE_VERSION", 7), ("ENGINE_VERSION", 2), ("MEASURE_STAGE_VERSION", 13), ("MEASURE_VERSION", 18)], checksum: 0xbeeaee875bbeb3be },
    Golden { stage: "snr_gain", platform: "x86_64-windows", versions: &[("SNR_GAIN_VERSION", 5), ("INTEGRATE_VERSION", 7), ("ENGINE_VERSION", 2), ("MEASURE_STAGE_VERSION", 13), ("MEASURE_VERSION", 18)], checksum: 0x84d325a7b7d57e4f },
    Golden { stage: "drizzle", platform: "x86_64-windows", versions: &[("DRIZZLE_KERNEL_VERSION", 2)], checksum: 0xbedfc3aff9989e37 },
    Golden { stage: "master_bias", platform: "x86_64-windows", versions: &[("ENGINE_VERSION", 2)], checksum: 0x9bda271ac4ddb582 },
    Golden { stage: "master_flat", platform: "x86_64-windows", versions: &[("ENGINE_VERSION", 2)], checksum: 0x606511c5b2815ad7 },
    Golden { stage: "light_cal", platform: "x86_64-windows", versions: &[("LIGHT_CAL_VERSION", 2)], checksum: 0x1c7a4c66d0374d8c },
    Golden { stage: "cosmetic", platform: "x86_64-windows", versions: &[("LIGHT_CAL_VERSION", 2)], checksum: 0x7f7b15225c17ae02 },
    // x86_64-windows: the four rejection-kernel stages, copied from the CI output of run 46185787088 (PR #3), never computed by hand.
    Golden { stage: "master_linear_fit", platform: "x86_64-windows", versions: &[("ENGINE_VERSION", 2)], checksum: 0xb31a98695445be92 },
    Golden { stage: "master_esd", platform: "x86_64-windows", versions: &[("ENGINE_VERSION", 2)], checksum: 0x0592a4bcfa168b06 },
    Golden { stage: "master_linear_fit_ties", platform: "x86_64-windows", versions: &[("ENGINE_VERSION", 2)], checksum: 0xc2a501f402e6ca7c },
    Golden { stage: "master_esd_n78", platform: "x86_64-windows", versions: &[("ENGINE_VERSION", 2)], checksum: 0x948ed0d6396d542f },
    // x86_64-windows: pipeline at `MEASURE_STAGE_VERSION` 12, `MEASURE_VERSION` 18, `LN_MODEL_VERSION` 12 and `INTEGRATE_VERSION` 6, copied from the Windows job of the 0.5.0 pull request (#9, run 52393571996)
    #[cfg(feature = "pipeline")]
    Golden { stage: "pipeline", platform: "x86_64-windows", versions: &[("PIPELINE_VERSION", 1), ("LIGHT_CAL_VERSION", 2), ("ENGINE_VERSION", 2), ("MEASURE_STAGE_VERSION", 13), ("MEASURE_VERSION", 18), ("ALIGN_VERSION", 5), ("LN_MODEL_VERSION", 13), ("LN_GRID_VERSION", 1), ("FITS_ARTIFACT_VERSION", 5), ("INTEGRATE_VERSION", 7), ("SNR_GAIN_VERSION", 5), ("DRIZZLE_KERNEL_VERSION", 2)], checksum: 0x62e5331027913912 },
];

/// The live value of a named version constant.
fn live_version(name: &str) -> u32 {
    match name {
        "MEASURE_STAGE_VERSION" => MEASURE_STAGE_VERSION,
        "MEASURE_VERSION" => MEASURE_VERSION,
        "ALIGN_VERSION" => ALIGN_VERSION,
        "LN_MODEL_VERSION" => LN_MODEL_VERSION,
        "LN_GRID_VERSION" => u32::from(LN_GRID_VERSION),
        "FITS_ARTIFACT_VERSION" => u32::from(FITS_ARTIFACT_VERSION),
        "INTEGRATE_VERSION" => INTEGRATE_VERSION,
        "ENGINE_VERSION" => ENGINE_VERSION,
        "SNR_GAIN_VERSION" => SNR_GAIN_VERSION,
        "DRIZZLE_KERNEL_VERSION" => DRIZZLE_KERNEL_VERSION,
        "LIGHT_CAL_VERSION" => LIGHT_CAL_VERSION,
        #[cfg(feature = "pipeline")]
        "PIPELINE_VERSION" => starloom::pipeline::PIPELINE_VERSION,
        other => panic!("stage_goldens: unknown version name {other}"),
    }
}

/// xxh3-64 over the parts, each prefixed by its length as `u64` little-endian.
fn digest(parts: &[&[u8]]) -> u64 {
    let mut h = xxhash_rust::xxh3::Xxh3::new();
    for p in parts {
        h.update(&(p.len() as u64).to_le_bytes());
        h.update(p);
    }
    h.digest()
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn f64_bytes(v: &[f64]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_bits().to_le_bytes()).collect()
}

/// An optional plane: a presence byte, then the samples.
fn opt_f32_bytes(v: &Option<Vec<f32>>) -> Vec<u8> {
    match v {
        Some(v) => [&[1u8][..], &f32_bytes(v)].concat(),
        None => vec![0u8],
    }
}

/// The row literal for `c` on `platform`, as it is pasted into [`GOLDENS`].
fn literal(platform: &str, c: &Computed, live: &dyn Fn(&str) -> u32) -> String {
    let versions: Vec<String> = c
        .versions
        .iter()
        .map(|n| format!("(\"{n}\", {})", live(n)))
        .collect();
    format!(
        "Golden {{ stage: \"{}\", platform: \"{platform}\", versions: &[{}], checksum: {:#018x} }},",
        c.stage,
        versions.join(", "),
        c.checksum
    )
}

/// A table row as it is written in [`GOLDENS`] (the literal a failure message about the row carries).
fn row_literal(g: &Golden) -> String {
    let versions: Vec<String> = g.versions.iter().map(|(n, v)| format!("(\"{n}\", {v})")).collect();
    format!(
        "Golden {{ stage: \"{}\", platform: \"{}\", versions: &[{}], checksum: {:#018x} }},",
        g.stage,
        g.platform,
        versions.join(", "),
        g.checksum
    )
}

/// Compares the computed stages with the table on `platform`. A float stage on a platform with no rows checks
/// determinism only (the caller did that) and passes; a `portable` stage is checked against its `"*"` row everywhere.
/// A row of the table that reads as coverage but covers nothing fails too: a row whose stage is no longer computed
/// (a renamed or dropped stage) and a second row for the same (stage, platform). That holds for the rows of `platform`
/// when it has rows and for the `"*"` rows on every platform.
fn check(
    table: &[Golden],
    platform: &str,
    computed: &[Computed],
    live: &dyn Fn(&str) -> u32,
) -> Result<(), String> {
    let has_rows = table.iter().any(|g| g.platform == platform);
    let mut failures = Vec::new();
    for c in computed {
        if !c.portable && !has_rows {
            continue;
        }
        let row_platform = if c.portable { "*" } else { platform };
        let lit = literal(row_platform, c, live);
        let Some(row) = table
            .iter()
            .find(|g| g.stage == c.stage && g.platform == row_platform)
        else {
            failures.push(format!(
                "{} ({row_platform}): no golden row; record: {lit}",
                c.stage
            ));
            continue;
        };
        let moved = c.versions.iter().find_map(|name| {
            let now = live(name);
            let recorded = row.versions.iter().find(|(n, _)| n == name).map(|&(_, v)| v);
            (recorded != Some(now)).then_some((*name, now, recorded))
        });
        if let Some((name, now, recorded)) = moved {
            let recorded = recorded.map_or("none".to_string(), |v| v.to_string());
            failures.push(format!(
                "{} ({row_platform}): {name} is {now}, the row was recorded at {recorded}: record the new row in the \
                 same change. New row: {lit}",
                c.stage
            ));
        } else if row.checksum != c.checksum {
            let own = c.versions[0];
            failures.push(format!(
                "{} ({row_platform}): the output changed while {own} stayed {}: bump {own} in the same change (SL-7) \
                 and record the new row; a change that moves no number records the row with the reason in its \
                 commit. New row: {lit}",
                c.stage,
                live(own)
            ));
        }
    }
    for (at, row) in table.iter().enumerate() {
        let star = row.platform == "*";
        if !star && !(has_rows && row.platform == platform) {
            continue;
        }
        let key = (row.stage, row.platform);
        if table[..at].iter().any(|g| (g.stage, g.platform) == key) {
            failures.push(format!(
                "{} ({}): a second row for the same stage and platform; the first one is the one checked: remove \
                 one. Row: {}",
                row.stage,
                row.platform,
                row_literal(row)
            ));
        }
        if !computed.iter().any(|c| c.stage == row.stage && c.portable == star) {
            failures.push(format!(
                "{} ({}): the table has a row for a stage that is no longer computed: remove it or restore the \
                 stage. Row: {}",
                row.stage,
                row.platform,
                row_literal(row)
            ));
        }
    }
    if failures.is_empty() {
        Ok(())
    } else {
        Err(failures.join("\n"))
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Fixtures. Every input is built from public items; a fixture never changes once recorded.
// ---------------------------------------------------------------------------------------------------------------

fn io() -> IoPolicy {
    IoPolicy {
        band_budget_bytes: 64 << 20,
        read_concurrency: 2,
        storage: StorageClass::Local,
        prefetch_local: false,
    }
}

fn write_mono(dir: &Path, name: &str, w: usize, h: usize, data: &[f32]) -> PathBuf {
    let p = dir.join(name);
    write_fits_f32(&p, w, h, 1, data, &[]).unwrap();
    p
}

fn shift_map(dx: f64, dy: f64) -> PixelMap {
    let fwd = Linear {
        kind: LinearKind::Affine,
        m: [[1.0, 0.0, -dx], [0.0, 1.0, -dy], [0.0, 0.0, 1.0]],
    };
    PixelMap::linear(fwd).unwrap()
}

/// `n` stars on a `size`-square plane: `x = lo + span·u`, `y = lo + span·u`, `amp = 0.1 + 0.4·u`, drawn in that order
/// from `SplitMix64(seed)`.
fn random_stars(seed: u64, n: usize, lo: f64, span: f64) -> Vec<(f64, f64, f64)> {
    let mut rng = SplitMix64(seed);
    (0..n)
        .map(|_| {
            let x = lo + span * rng.next_f64();
            let y = lo + span * rng.next_f64();
            let amp = 0.1 + 0.4 * rng.next_f64();
            (x, y, amp)
        })
        .collect()
}

fn no_progress() -> (impl Fn(usize, usize) + Sync, impl Fn(usize, usize, u64, u64) + Sync) {
    (|_: usize, _: usize| {}, |_: usize, _: usize, _: u64, _: u64| {})
}

fn weight(w: f64) -> FrameWeight {
    FrameWeight {
        channels: vec![w],
        normalized: vec![w],
        mean: w,
        normalized_mean: w,
        missing: None,
    }
}

/// Stage rows in upstream-first order. Each stage runs inside `pool.install`.
fn compute(pool: &Arc<rayon::ThreadPool>) -> Vec<Computed> {
    let dir = tempfile::tempdir().unwrap();
    let d = dir.path();
    let cancel = AtomicBool::new(false);
    let mut rows = Vec::new();

    // measure: one 768x512 one-plane frame.
    let (field, w, h) = starloom::test_support::fixture_field(7, 1.0, 0.002);
    let measured = write_mono(d, "measure.fits", w, h, &field);
    let opts = MeasureOptions::for_test(9_000);
    let (mut m, _) = pool
        .install(|| {
            measure_frame_full(&measured, None, &opts, Some(pool), &cancel, Some(1.0))
        })
        .unwrap();
    m.duration_ms = 0;
    for c in &mut m.channels {
        c.timings = MeasureTimings::default();
    }
    rows.push(Computed {
        stage: "measure",
        versions: &["MEASURE_STAGE_VERSION", "MEASURE_VERSION"],
        portable: false,
        checksum: digest(&[&serde_json::to_vec(&m).unwrap()]),
    });

    // register: 40 stars, the subject shifted by (3.25, -2.5).
    let stars = random_stars(11, 40, 16.0, 224.0);
    let shifted: Vec<(f64, f64, f64)> = stars.iter().map(|&(x, y, a)| (x + 3.25, y - 2.5, a)).collect();
    let reference_plane = synthetic_star_field(256, 256, &stars, 3.0, 0.002, 11);
    let subject_plane = synthetic_star_field(256, 256, &shifted, 3.0, 0.002, 12);
    let ref_path = write_mono(d, "reference.fits", 256, 256, &reference_plane);
    let sub_path = write_mono(d, "subject.fits", 256, 256, &subject_plane);
    let cfg = RegistrationConfig::default();
    // Registration reads each frame's stored star list (spec 5.3), the list Measure writes: both frames are measured.
    let reg_opts = MeasureOptions::for_test(9_000);
    let (ref_m, ref_fits) = measure_frame_full(&ref_path, None, &reg_opts, Some(pool), &cancel, None).unwrap();
    let (sub_m, sub_fits) = measure_frame_full(&sub_path, None, &reg_opts, Some(pool), &cancel, None).unwrap();
    let reg = pool.install(|| {
        let reference = reference_stars(&ref_path, &cfg, &ref_fits, ref_m.channels[0].whole).unwrap();
        register_frame(
            &reference,
            &sub_path,
            &sub_fits,
            sub_m.channels[0].whole,
            &cfg,
            &cancel,
            None,
            SeedPolicy::QuadFirst,
            scale_gate_for(None, None),
        )
        .unwrap()
    });
    let alignment = reg.outcome.expect("the register fixture aligns");
    rows.push(Computed {
        stage: "register",
        versions: &["ALIGN_VERSION", "MEASURE_STAGE_VERSION", "MEASURE_VERSION"],
        portable: false,
        checksum: digest(&[
            alignment.map.to_json().as_bytes(),
            &(alignment.inliers as u64).to_le_bytes(),
            &f64_bytes(&[alignment.rms_px]),
        ]),
    });

    // warp: the register reference through a similarity (0.3 deg, shift (0.37, -0.61)).
    let (s, c) = 0.3f64.to_radians().sin_cos();
    let similarity = Linear {
        kind: LinearKind::Similarity,
        m: [[c, -s, 0.37], [s, c, -0.61], [0.0, 0.0, 1.0]],
    };
    let map = PixelMap::linear(similarity).unwrap();
    let mut warped = vec![0f32; 256 * 256];
    pool.install(|| {
        warp_rows(
            &Plane::full(&reference_plane, 256, 256),
            &map,
            256,
            0,
            256,
            cfg.interpolation,
            cfg.clamping_threshold,
            &mut warped,
        )
    });
    rows.push(Computed {
        stage: "warp",
        versions: &["ALIGN_VERSION"],
        portable: false,
        checksum: digest(&[&f32_bytes(&warped)]),
    });

    // ln_model: a 256x256 reference and a target with the same stars, x1.1 + 0.01.
    let ln_stars: Vec<(f64, f64, f64)> = (0..8)
        .flat_map(|row| {
            (0..8).map(move |col| {
                let x = 18.0 + col as f64 * 31.0 + ((row * 7 + col) % 5) as f64;
                let y = 18.0 + row as f64 * 31.0 + ((row * 3 + col) % 4) as f64;
                (x, y, 0.10 + ((row * 8 + col) % 9) as f64 * 0.02)
            })
        })
        .collect();
    let ln_ref_plane = synthetic_star_field(256, 256, &ln_stars, 4.2, 0.002, 11);
    let ln_target: Vec<f32> = ln_ref_plane.iter().map(|&v| v * 1.1 + 0.01).collect();
    let ln_path = write_mono(d, "ln_member.fits", 256, 256, &ln_target);
    let ln_reference = LnReference {
        width: 256,
        height: 256,
        planes: vec![ln_ref_plane],
        frames_used: Vec::new(),
    };
    let ln_cfg = starloom::stacking::integrate::LocalNormalizationConfig {
        enabled: true,
        scale: 128,
        ..Default::default()
    };
    let ln_measure = MeasureOptions::for_test(200);
    let ln_sidecar = d.join("ln_member.athln");
    pool.install(|| {
        // The member's own star list: the one measure path on the member's plane (the frame's `.p0` list).
        let (_, member_fits) = measure_frame_full(&ln_path, None, &ln_measure, Some(pool), &cancel, None)
            .expect("the LN fixture member measures");
        let for_detection = LnReferenceForDetection::build(&ln_reference, &ln_measure, Some(pool), &[]);
        let frame = StackFrame {
            path: ln_path.clone(),
            map: PixelMap::linear(Linear::identity()).unwrap(),
            measurement: starloom::stacking::measure::FrameMeasurement {
                width: 256,
                height: 256,
                channels: vec![Default::default()],
                duration_ms: 0,
                gain_e_per_unit: None,
            },
            weight: weight(1.0),
            exposure_s: 180.0,
            date_obs: None,
            frame_id: 1,
            registered_path: None,
        };
        normalize_frame(
            &ln_reference,
            &for_detection,
            &frame,
            LnScaleSeeds::Measured(std::slice::from_ref(&member_fits)),
            &ln_cfg,
            ln_cfg.scale,
            &ln_measure,
            cfg.interpolation,
            cfg.clamping_threshold,
            &ln_sidecar,
            Some(pool),
            &cancel,
        )
        .expect("the LN fixture member normalizes");
    });
    rows.push(Computed {
        stage: "ln_model",
        versions: &["LN_MODEL_VERSION", "MEASURE_STAGE_VERSION", "MEASURE_VERSION"],
        portable: false,
        checksum: digest(&[&std::fs::read(&ln_sidecar).unwrap()]),
    });

    // ln_grid_format: one grid of literal values (gw = gh = 3), no float arithmetic.
    let grid = LnGrid {
        ref_width: 33,
        ref_height: 33,
        scale: 128,
        gw: 3,
        gh: 3,
        a: (0..9).map(|i| 1.0 + 0.0625 * i as f32).collect(),
        b: (0..9).map(|i| -0.25 + 0.03125 * i as f32).collect(),
        global_scale: 1.0625,
        location_ref: 0.25,
        location_tgt: 0.1875,
    };
    let grid_path = d.join("literal.athln");
    pool.install(|| LnFrameGrids { channels: vec![grid] }.write(&grid_path).unwrap());
    rows.push(Computed {
        stage: "ln_grid_format",
        versions: &["LN_GRID_VERSION"],
        portable: true,
        checksum: digest(&[&std::fs::read(&grid_path).unwrap()]),
    });

    // fits_artifact_format: five star fits of literal values (binary fractions only, so no float rounding enters), as
    // `write_fits` lays them out.
    let fits: Vec<StarFit> = (0..5u32)
        .map(|i| {
            let f = f64::from(i);
            StarFit {
                x: 100.5 + 64.25 * f,
                y: 200.25 + 32.5 * f,
                background: 0.0625 + 0.015625 * f,
                amplitude: 0.5 + 0.125 * f,
                fwhm_x: 2.5 + 0.25 * f,
                fwhm_y: 2.75 + 0.25 * f,
                fwtm_x: 4.5 + 0.5 * f,
                fwtm_y: 4.75 + 0.5 * f,
                theta: 0.125 * f,
                beta: 3.5 + 0.25 * f,
                residual: 0.03125 * (f + 1.0),
                signal: 1024.0 * (f + 1.0),
                area: 24.0 + f,
                peak5: f64::NAN,
                sky_ring: f64::NAN,
                sky_ring_sigma: f64::NAN,
                sky_ring_n: 0,
                ap: std::array::from_fn(|k| if i == 3 && k > 2 { f64::NAN } else { 4096.5 + 512.0 * f + 16.0 * k as f64 }),
                snr: f64::NAN,
                hfr: f64::NAN,
                flags: StarFlags(u8::try_from(i).expect("a small index")),
                fwhm_eff: None,
                pre_snr: None,
                sigma_d: None,
                weight: 1.0,
            }
        })
        .collect();
    let athf_path = d.join("literal.athf");
    write_fits(&athf_path, true, &fits).expect("the fits artifact writes");
    rows.push(Computed {
        stage: "fits_artifact_format",
        versions: &["FITS_ARTIFACT_VERSION"],
        portable: true,
        checksum: digest(&[&std::fs::read(&athf_path).unwrap()]),
    });

    // integrate + snr_gain: 5 frames 128x128, identity maps, one with a planted hot column.
    let int_stars = random_stars(21, 24, 8.0, 112.0);
    let int_paths: Vec<PathBuf> = (0..5u64)
        .map(|i| {
            let mut plane = synthetic_star_field(128, 128, &int_stars, 3.0, 0.003, 100 + i);
            if i == 2 {
                for y in 0..128 {
                    plane[y * 128 + 40] += 0.5;
                }
            }
            write_mono(d, &format!("int{i}.fits"), 128, 128, &plane)
        })
        .collect();
    let int_frames: Vec<StackFrame> = int_paths
        .iter()
        .map(|p| StackFrame {
            path: p.clone(),
            map: PixelMap::linear(Linear::identity()).unwrap(),
            measurement: pool
                .install(|| {
                    measure_frame_full(p, None, &opts, Some(pool), &cancel, None)
                })
                .unwrap()
                .0,
            weight: weight(1.0),
            exposure_s: 60.0,
            date_obs: None,
            frame_id: 1,
            registered_path: None,
        })
        .collect();
    let integration = IntegrationConfig::default();
    let normalization = NormalizationConfig::default();
    let input = GroupInput {
        psf_family: false,
        frames: &int_frames,
        reference: 0,
        width: 128,
        height: 128,
        channels: 1,
        interpolation: RegistrationConfig::default().interpolation,
        clamping: 0.3,
        integration: &integration,
        normalization: &normalization,
        ln: None,
        rej: None,
        second_pass_bitmaps: false,
        coverage_map: false,
        stats_on_covered: false,
        common_stars: None,
    };
    let (on_plane, on_band) = no_progress();
    let progress = GroupProgress {
        on_plane: &on_plane,
        engine: EngineProgress {
            on_band: &on_band,
            on_combine: &on_band,
        },
    };
    let out = pool
        .install(|| integrate_group(&input, &opts, pool, &cancel, &progress, io()))
        .unwrap();
    rows.push(Computed {
        stage: "integrate",
        versions: &["INTEGRATE_VERSION", "ENGINE_VERSION", "MEASURE_STAGE_VERSION", "MEASURE_VERSION"],
        portable: false,
        checksum: digest(&[
            &f32_bytes(&out.data),
            &opt_f32_bytes(&out.rejection_low),
            &opt_f32_bytes(&out.rejection_high),
        ]),
    });
    rows.push(Computed {
        stage: "snr_gain",
        versions: &[
            "SNR_GAIN_VERSION",
            "INTEGRATE_VERSION",
            "ENGINE_VERSION",
            "MEASURE_STAGE_VERSION",
            "MEASURE_VERSION",
        ],
        portable: false,
        checksum: digest(&[
            &f64_bytes(&out.stats.snr_gain),
            &f64_bytes(&out.stats.master_psf_snr),
            &f64_bytes(&out.stats.best_sub_psf_snr),
        ]),
    });

    // drizzle: 3 frames 96x96, scale 2, the default kernel, weights on, rejection and LN off.
    let dz_stars = random_stars(31, 20, 8.0, 80.0);
    let shifts = [(0.0, 0.0), (0.37, -0.21), (-0.43, 0.29)];
    let dz_paths: Vec<PathBuf> = shifts
        .iter()
        .enumerate()
        .map(|(i, &(dx, dy))| {
            let moved: Vec<(f64, f64, f64)> = dz_stars.iter().map(|&(x, y, a)| (x + dx, y + dy, a)).collect();
            let plane = synthetic_star_field(96, 96, &moved, 3.0, 0.002, 200 + i as u64);
            write_mono(d, &format!("dz{i}.fits"), 96, 96, &plane)
        })
        .collect();
    let dz_maps: Vec<PixelMap> = shifts.iter().map(|&(dx, dy)| shift_map(dx, dy)).collect();
    let dz_weight = [1.0f64];
    let dz_pair = [NormalizationPair::IDENTITY];
    let dz_frames: Vec<DrizzleFrame<'_>> = dz_paths
        .iter()
        .zip(&dz_maps)
        .map(|(p, m)| DrizzleFrame {
            path: p,
            map: m,
            weight: &dz_weight,
            output_pair: &dz_pair,
            ln: None,
            rej: None,
            cfa: None,
        })
        .collect();
    let dz_input = DrizzleInput {
        frames: &dz_frames,
        width: 96,
        height: 96,
        channels: 1,
        scale: 2,
        drop_shrink: 0.9,
        kernel: DrizzleKernel::default(),
        use_weights: true,
        use_rejection: false,
        use_local_normalization: false,
        write_weight_map: true,
        write_coverage: false,
        stats_on_covered: false,
        stats_area: None,
        measure: &opts,
        ram_total_bytes: Some(8 << 30),
        force_exact_overlap_for_measurement: false,
    };
    let (dz_on_frame, _) = no_progress();
    let dz = pool
        .install(|| {
            drizzle_group(&dz_input, pool, &cancel, &DrizzleProgress { on_frame: &dz_on_frame })
        })
        .unwrap();
    rows.push(Computed {
        stage: "drizzle",
        versions: &["DRIZZLE_KERNEL_VERSION"],
        portable: false,
        checksum: digest(&[&f32_bytes(&dz.data), &opt_f32_bytes(&dz.weight)]),
    });

    // master_bias: 7 frames 64x64 at 500 DN plus noise, one hot pixel.
    let bias_paths: Vec<PathBuf> = (0..7u64)
        .map(|i| {
            let mut plane = vec![500.0f32; 64 * 64];
            add_noise(&mut plane, 2.0, 300 + i);
            if i == 3 {
                plane[17 * 64 + 23] = 9000.0;
            }
            write_mono(d, &format!("bias{i}.fits"), 64, 64, &plane)
        })
        .collect();
    let (_, on_band) = no_progress();
    let bias = pool
        .install(|| {
            integrate_bias_like(
                &bias_paths,
                IntegrationRecipe::average(Rejection::WinsorizedSigma {
                    sigma_low: 3.0,
                    sigma_high: 3.0,
                }),
                pool,
                d,
                &cancel,
                EngineProgress {
                    on_band: &on_band,
                    on_combine: &on_band,
                },
                io(),
            )
        })
        .unwrap();
    rows.push(Computed {
        stage: "master_bias",
        versions: &["ENGINE_VERSION"],
        portable: false,
        checksum: digest(&[&f32_bytes(&bias.data), &f64_bytes(&[bias.rejected_fraction])]),
    });

    // master_flat: 5 flats 64x64, vignetting and exposure drift, a synthetic bias of 500 DN.
    let drift = [1.0f32, 1.4, 2.0, 2.6, 3.5];
    let flat_paths: Vec<PathBuf> = drift
        .iter()
        .enumerate()
        .map(|(i, &k)| {
            let mut plane = vec![0f32; 64 * 64];
            for y in 0..64usize {
                for x in 0..64usize {
                    let (dx, dy) = (x as f32 - 31.5, y as f32 - 31.5);
                    let vignette = 1.0 - 0.0002 * (dx * dx + dy * dy);
                    plane[y * 64 + x] = 500.0 + 4000.0 * k * vignette;
                }
            }
            add_noise(&mut plane, 3.0, 400 + i as u64);
            write_mono(d, &format!("flat{i}.fits"), 64, 64, &plane)
        })
        .collect();
    let flat = pool
        .install(|| {
            integrate_flat(
                &flat_paths,
                &FlatPrecal::SyntheticBias(500.0),
                IntegrationRecipe::median(Rejection::None),
                pool,
                d,
                &cancel,
                EngineProgress {
                    on_band: &on_band,
                    on_combine: &on_band,
                },
                io(),
            )
        })
        .unwrap();
    rows.push(Computed {
        stage: "master_flat",
        versions: &["ENGINE_VERSION"],
        portable: false,
        checksum: digest(&[&f32_bytes(&flat.data), &f64_bytes(&flat.flat_norm.into_iter().collect::<Vec<_>>())]),
    });

    // master_linear_fit / master_esd (and the two fixtures after them): the two rejections whose kernels starloom 0.3.0
    // rewrote (the least-absolute-deviation line, the ESD critical values). A natural stack almost never puts a sample
    // within a rounding of a threshold, so each fixture sweeps one sample across its rejection boundary in steps finer
    // than the rejections' own spread. What that proves: the rejected set, which a kernel whose numbers cross the
    // boundary at that resolution moves, and the checksum with it; it does not prove a kernel change smaller than the
    // sweep's step (the f32 grid of the sample is far coarser than a few ulp of the critical value). The kernels' own
    // accuracy is the unit tests' (the oracle rows, the brute-force minimum).
    //
    // master_linear_fit: 20 frames 32x32. Nineteen hold one fixed noisy sample set (1000 + 5·N(0,1) DN) on every
    // pixel; the twentieth holds the top sample, swept over the pixels by ±2e−5 around the amplitude where the clip
    // at 5.0/3.5 starts to reject it: with the least-absolute-deviation line L (the top sample sits above it, so L
    // does not depend on its height), F the other samples' absolute residual sum and s = 2·(F + r)/20, the top
    // residual r is rejected once r > 3.5·s, i.e. r > 7F/13. L is found here by brute force over the lines through
    // two samples, independently of the crate.
    let lf_base: Vec<f32> = {
        let mut rng = SplitMix64(970);
        let mut v: Vec<f32> = (0..19)
            .map(|_| {
                let (u1, u2) = (rng.next_f64().max(1e-12), rng.next_f64());
                (1000.0 + 5.0 * (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()) as f32
            })
            .collect();
        v.sort_by(f32::total_cmp);
        v
    };
    let lf_top = {
        let y: Vec<f64> = lf_base.iter().map(|&v| f64::from(v)).chain([1e5]).collect();
        let objective = |a: f64, b: f64| y.iter().enumerate().map(|(i, v)| (v - a - b * i as f64).abs()).sum::<f64>();
        let mut best = (f64::INFINITY, 0.0, 0.0);
        for i in 0..20 {
            for j in i + 1..20 {
                let b = (y[j] - y[i]) / (j - i) as f64;
                let a = y[i] - b * i as f64;
                let f = objective(a, b);
                if f < best.0 {
                    best = (f, a, b);
                }
            }
        }
        let (f, a, b) = best;
        let at_top = a + 19.0 * b;
        let rest = f - (1e5 - at_top);
        at_top + 7.0 * rest / 13.0
    };
    let lf_paths: Vec<PathBuf> = (0..20usize)
        .map(|f| {
            let plane: Vec<f32> = (0..32 * 32)
                .map(|j| if f < 19 { lf_base[f] } else { (lf_top * (1.0 + (j as f64 - 512.0) * 4e-8)) as f32 })
                .collect();
            write_mono(d, &format!("lf{f}.fits"), 32, 32, &plane)
        })
        .collect();
    // master_esd: 3 frames 32x32 at α = 1e−6, where the critical value is the t quantile's far tail (ν = 1, t ≈ 2e6).
    // Per pixel the samples a < b < c have the median b as centre and s² = ((b−a)² + (c−b)²)/2, so c is rejected when
    // √2/√(1+q²) ≥ λ, q = (b−a)/(c−b), λ = 2·cos(πα/6)/√3: below q = 1/√2 up to a few 1e−13. a sweeps 1e−8 per pixel
    // across that boundary (b = 0.0707106781, c − b ≈ 0.1).
    let esd_paths: Vec<PathBuf> = (0..3usize)
        .map(|f| {
            let plane: Vec<f32> = (0..32 * 32)
                .map(|j| match f {
                    0 => ((j as f64 - 512.0) * 1e-8) as f32,
                    1 => 0.070_710_678_1,
                    _ => 0.170_710_678_1,
                })
                .collect();
            write_mono(d, &format!("esd{f}.fits"), 32, 32, &plane)
        })
        .collect();
    // master_linear_fit_ties: 20 frames 32x32 whose line is NOT unique. Nineteen frames hold the integer samples below
    // (ADU-like, with ties) on every pixel; with the twentieth far above them the least-absolute-deviation lines are
    // a polygon (slopes 5/11 .. 1/2), and the crate returns its canonical point: b* the middle of the slopes, a* the
    // middle of the median interval of y_i − b*·i. A clip against another optimal line (a vertex of the polygon, the
    // start's choice) puts the boundary about 0.4 DN away: with F the other samples' absolute residual sum about the
    // line and L its value at the top, the top (above the line) is rejected once r > 3.5·s, s = 2·(F + r)/20, that is
    // x > L + 7F/13. Here the polygon is found by brute force over the lines through two samples, independently of
    // the crate, and the twentieth frame holds the boundary of the canonical line swept by 1e−3 DN per pixel across
    // 1 024 pixels, halfway between two pixels (so 512 pixels reject and 512 keep, which is asserted).
    let lt_base: [f32; 19] = [
        996.0, 997.0, 997.0, 997.0, 998.0, 998.0, 998.0, 999.0, 999.0, 999.0, 1000.0, 1000.0, 1001.0, 1001.0, 1003.0, 1004.0, 1004.0,
        1004.0, 1004.0,
    ];
    let lt_top = {
        let y: Vec<f64> = lt_base.iter().map(|&v| f64::from(v)).chain([1e5]).collect();
        let objective = |a: f64, b: f64| y.iter().enumerate().map(|(i, v)| (v - a - b * i as f64).abs()).sum::<f64>();
        let lines: Vec<(f64, f64, f64)> = (0..20usize)
            .flat_map(|i| (i + 1..20).map(move |j| (i, j)))
            .map(|(i, j)| {
                let b = (y[j] - y[i]) / (j - i) as f64;
                let a = y[i] - b * i as f64;
                (objective(a, b), a, b)
            })
            .collect();
        let f_min = lines.iter().map(|l| l.0).fold(f64::INFINITY, f64::min);
        let slopes: Vec<f64> = lines.iter().filter(|l| l.0 <= f_min + 1e-9).map(|l| l.2).collect();
        let (b_lo, b_hi) = (slopes.iter().copied().fold(f64::INFINITY, f64::min), slopes.iter().copied().fold(f64::NEG_INFINITY, f64::max));
        assert!(b_hi - b_lo > 0.03, "the fixture's minimiser must be a set: slopes {b_lo}..{b_hi}");
        let b = 0.5 * (b_lo + b_hi);
        let mut r: Vec<f64> = y.iter().enumerate().map(|(i, v)| v - b * i as f64).collect();
        r.sort_by(f64::total_cmp);
        let a = 0.5 * (r[9] + r[10]);
        let rest: f64 = (0..19).map(|i| (y[i] - a - b * i as f64).abs()).sum();
        a + 19.0 * b + 7.0 * rest / 13.0
    };
    let lt_paths: Vec<PathBuf> = (0..20usize)
        .map(|f| {
            let plane: Vec<f32> =
                (0..32 * 32).map(|j| if f < 19 { lt_base[f] } else { (lt_top + (j as f64 - 511.5) * 1e-3) as f32 }).collect();
            write_mono(d, &format!("lt{f}.fits"), 32, 32, &plane)
        })
        .collect();
    // master_esd_n78: 78 frames 32x32 at α = 0.05, outliers fraction 0.3 (23 outliers at most). The λ of the first
    // step is λ(78, 0.05) = 3.2970334113824977 (the oracle row of `tests/fixtures/esd-lambda-oracle.tsv`): ν = 76 is
    // even (the finite series of 38 positive terms) and above 64 (the Stirling form of the normalizer), and the later
    // steps' λ(77 .. 56) run through the odd ν and the recurrence form too. Seventy-seven frames hold one fixed noisy
    // sample set (1000 + 5·N(0,1) DN) on every pixel; the seventy-eighth holds the top sample. The centre is the mean
    // of sorted ranks 15..55 (the trimmed middle, which the top never enters), so with u = x − μ, S0 the other
    // samples' sum of squares about μ and s² = (S0 + u²)/77 the top is rejected once u/s ≥ λ, i.e. u ≥ λ·√(S0/(77−λ²)).
    // The sample is swept over the pixels through 1 024 consecutive f32 values around that boundary (steps of one f32
    // ulp of the sample), and the rejected count is asserted against the model.
    const ESD_LAMBDA_78: f64 = 3.297_033_411_382_497_7;
    let ed_base: Vec<f32> = {
        let mut rng = SplitMix64(971);
        let mut v: Vec<f32> = (0..77)
            .map(|_| {
                let (u1, u2) = (rng.next_f64().max(1e-12), rng.next_f64());
                (1000.0 + 5.0 * (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()) as f32
            })
            .collect();
        v.sort_by(f32::total_cmp);
        v
    };
    let (ed_top, ed_rejected) = {
        let mu = ed_base[15..55].iter().map(|&v| f64::from(v)).sum::<f64>() / 40.0;
        let s0: f64 = ed_base.iter().map(|&v| (f64::from(v) - mu).powi(2)).sum();
        let x_star = mu + ESD_LAMBDA_78 * (s0 / (77.0 - ESD_LAMBDA_78 * ESD_LAMBDA_78)).sqrt();
        let low = (mu - f64::from(ed_base[0])) / (1.5 * ((s0 + (x_star - mu).powi(2)) / 77.0).sqrt());
        assert!(low < ESD_LAMBDA_78 - 0.2, "the low side must not be the extreme one: {low}");
        let centre = (x_star as f32).to_bits();
        let grid: Vec<f32> = (0..1024u32).map(|j| f32::from_bits(centre + j - 512)).collect();
        let margin = grid.iter().map(|&x| (f64::from(x) - x_star).abs()).fold(f64::INFINITY, f64::min);
        assert!(margin > 1e-7, "a grid point sits on the boundary: {margin:e}");
        let rejected = grid.iter().filter(|&&x| f64::from(x) > x_star).count();
        (grid, rejected)
    };
    let ed_paths: Vec<PathBuf> = (0..78usize)
        .map(|f| {
            let plane: Vec<f32> = (0..32 * 32).map(|j| if f < 77 { ed_base[f] } else { ed_top[j] }).collect();
            write_mono(d, &format!("ed{f}.fits"), 32, 32, &plane)
        })
        .collect();
    // (stage, frames, rejection, the rejected samples and frames the fixture's own model expects, if it has one)
    let rejections = [
        ("master_linear_fit", &lf_paths, Rejection::LinearFitClip { sigma_low: 5.0, sigma_high: 3.5 }, None),
        ("master_esd", &esd_paths, Rejection::Esd { outliers_fraction: 0.3, alpha: 1e-6, low_relaxation: 1.5 }, None),
        ("master_linear_fit_ties", &lt_paths, Rejection::LinearFitClip { sigma_low: 5.0, sigma_high: 3.5 }, Some((512, 20))),
        ("master_esd_n78", &ed_paths, Rejection::Esd { outliers_fraction: 0.3, alpha: 0.05, low_relaxation: 1.5 }, Some((ed_rejected, 78))),
    ];
    for (stage, paths, rejection, expected) in rejections {
        let master = pool
            .install(|| {
                integrate_bias_like(
                    paths,
                    IntegrationRecipe::average(rejection),
                    pool,
                    d,
                    &cancel,
                    EngineProgress {
                        on_band: &on_band,
                        on_combine: &on_band,
                    },
                    io(),
                )
            })
            .unwrap();
        if let Some((rejected, frames)) = expected {
            let want = rejected as f64 / (1024.0 * frames as f64);
            assert!(
                (master.rejected_fraction - want).abs() < 1e-12,
                "{stage}: rejected fraction {} against the model's {want}",
                master.rejected_fraction
            );
        }
        rows.push(Computed {
            stage,
            versions: &["ENGINE_VERSION"],
            portable: false,
            checksum: digest(&[&f32_bytes(&master.data), &f64_bytes(&[master.rejected_fraction])]),
        });
    }

    // light_cal: light, dark, flat and bias 64x64 as FITS, no caller card, the flat normalized.
    let ramp = |base: f32, slope: f32, sigma: f32, seed: u64| {
        let mut plane: Vec<f32> = (0..64 * 64).map(|k| base + slope * (k % 64) as f32).collect();
        add_noise(&mut plane, sigma, seed);
        plane
    };
    let light_path = write_mono(d, "cal_light.fits", 64, 64, &ramp(8000.0, 20.0, 6.0, 500));
    let dark_path = write_mono(d, "cal_dark.fits", 64, 64, &ramp(1000.0, 0.0, 2.0, 501));
    let bias_path = write_mono(d, "cal_bias.fits", 64, 64, &ramp(990.0, 0.0, 1.0, 503));
    let flat_path = write_mono(d, "cal_flat.fits", 64, 64, &ramp(30000.0, -60.0, 8.0, 502));
    let cal_inputs = LightCalInputs {
        light_path,
        dark_path: Some(dark_path),
        bias_path: Some(bias_path),
        flat_path: Some(flat_path),
        flat_norm: true,
        flat_norm_mode: FlatNormMode::CentralThird,
        cfa_geometry: None,
        params: LightCalParams::default(),
        output_path: d.join("cal_out.fits"),
        cards: vec![],
        scratch_dir: d.to_path_buf(),
    };
    let (calibrated, _) = pool
        .install(|| calibrate_light_compute_with_cards(&cal_inputs, None, &NoFlatCards, &cancel))
        .unwrap();
    rows.push(Computed {
        stage: "light_cal",
        versions: &["LIGHT_CAL_VERSION"],
        portable: false,
        checksum: digest(&[&f32_bytes(&calibrated.data)]),
    });

    // cosmetic: a 64x64 dark and a light with the same 6 spikes.
    let spikes = [101usize, 777, 1500, 2222, 3001, 4000];
    let mut cos_dark = vec![300.0f32; 64 * 64];
    add_noise(&mut cos_dark, 2.0, 600);
    let mut cos_light = vec![1000.0f32; 64 * 64];
    add_noise(&mut cos_light, 5.0, 601);
    for &k in &spikes {
        cos_dark[k] = 5000.0;
        cos_light[k] = 4000.0;
    }
    let cos_dark_path = write_mono(d, "cos_dark.fits", 64, 64, &cos_dark);
    let (map, corrected_count) = pool.install(|| {
        let map = match hot_pixel_map_from_dark(&cos_dark_path, d).unwrap() {
            HotPixelMapOutcome::Map(m) => m,
            HotPixelMapOutcome::Refused(why) => panic!("the cosmetic fixture's dark was refused: {why}"),
        };
        let corrected_count = apply_hot_pixel_correction(&mut cos_light, 64, 64, &map, None);
        (map, corrected_count)
    });
    rows.push(Computed {
        stage: "cosmetic",
        versions: &["LIGHT_CAL_VERSION"],
        portable: false,
        checksum: digest(&[
            &f32_bytes(&cos_light),
            &(map.len() as u64).to_le_bytes(),
            &corrected_count.to_le_bytes(),
        ]),
    });

    #[cfg(feature = "pipeline")]
    rows.push(pipeline_row(pool, d));

    rows
}

/// A raw 16-bit 768x512 light of `stars` moved by `(dx, dy)`: DN = 100 + 50000 times the noisy field.
#[cfg(feature = "pipeline")]
fn raw_light(path: &Path, stars: &[(f64, f64, f64)], dx: f64, dy: f64, seed: u64) -> PathBuf {
    let moved: Vec<(f64, f64, f64)> = stars.iter().map(|&(x, y, a)| (x + dx, y + dy, a)).collect();
    let mut field = starloom::test_support::gaussian_field(768, 512, &moved, 1.8, 0.08);
    add_noise(&mut field, 0.002, seed);
    write_u16_fits(path, 768, 512, &field.iter().map(|&v| (100.0 + f64::from(v.clamp(0.0, 1.0)) * 50_000.0).round() as u16).collect::<Vec<_>>())
}

/// A BITPIX 16 FITS with BZERO 32768, the way a camera writes it.
#[cfg(feature = "pipeline")]
fn write_u16_fits(path: &Path, w: usize, h: usize, values: &[u16]) -> PathBuf {
    let mut cards: Vec<String> = vec![
        format!("{:<8}= {:>20}", "SIMPLE", "T"),
        format!("{:<8}= {:>20}", "BITPIX", 16),
        format!("{:<8}= {:>20}", "NAXIS", 2),
        format!("{:<8}= {:>20}", "NAXIS1", w),
        format!("{:<8}= {:>20}", "NAXIS2", h),
        format!("{:<8}= {:>20}", "BZERO", 32768),
        format!("{:<8}= {:>20}", "BSCALE", 1),
        format!("{:<8}= {:>20}", "EXPTIME", "300.0"),
        "END".to_string(),
    ];
    let mut bytes = Vec::new();
    for c in cards.drain(..) {
        bytes.extend_from_slice(format!("{c:<80}").as_bytes());
    }
    bytes.resize(bytes.len().div_ceil(2880) * 2880, b' ');
    for &v in values {
        bytes.extend_from_slice(&((i32::from(v) - 32768) as i16).to_be_bytes());
    }
    bytes.resize(bytes.len().div_ceil(2880) * 2880, 0);
    std::fs::write(path, bytes).unwrap();
    path.to_path_buf()
}

/// `pipeline`: `run` over four raw lights of one star field (a raw master dark among them), default config with the
/// drizzle on at scale 2 and the shipped local-normalization setting (local normalization for the rejection only): the
/// checksum covers the plane data of the master and of the drizzled master, and no header card (the cards are pinned by
/// the pipeline's own tests, and `SWCREATE`, `SLM_VER` and `SLM_CFG` carry the build). It moves with any stage version
/// and with the formats the chain writes and reads back (`LN_GRID_VERSION`, `FITS_ARTIFACT_VERSION`), and with `PIPELINE_VERSION` when the glue between the stages changes those bytes (the
/// order frames are taken in, the gates on local normalization and the rejection bitmaps).
#[cfg(feature = "pipeline")]
fn pipeline_row(pool: &Arc<rayon::ThreadPool>, d: &Path) -> Computed {
    use starloom::integration::plane_reader::PlaneReader;
    use starloom::pipeline::{run, CalGroup, CalSource, Ctx, NoProgress, ReferenceChoice};
    use starloom::stacking::config::{algorithm_preset, StackingPreset};

    let raw = d.join("pipeline-raw");
    std::fs::create_dir_all(&raw).unwrap();
    let stars = random_stars(21, 150, 40.0, 440.0);
    let lights: Vec<PathBuf> = [(0.0, 0.0), (3.0, -2.0), (-4.0, 5.0), (1.0, 2.0)]
        .iter()
        .enumerate()
        .map(|(k, &(dx, dy))| raw_light(&raw.join(format!("Light_{k:04}.fits")), &stars, dx, dy, 700 + k as u64))
        .collect();
    let darks: Vec<PathBuf> = (0..4u64)
        .map(|k| {
            let mut plane = vec![100.0f32; 768 * 512];
            add_noise(&mut plane, 2.0, 800 + k);
            write_u16_fits(&raw.join(format!("Dark_{k:04}.fits")), 768, 512, &plane.iter().map(|&v| v.round() as u16).collect::<Vec<_>>())
        })
        .collect();
    let groups = [CalGroup { lights, dark: Some(CalSource::Raw(darks)), flat: None, bias: None, flat_precal: None }];
    let mut cfg = algorithm_preset(StackingPreset::Default);
    cfg.drizzle.enabled = true;
    let cancel = AtomicBool::new(false);
    let work = d.join("pipeline-work");
    let ctx = Ctx { pool: pool.clone(), cancel: &cancel, progress: &NoProgress, memory_budget_bytes: 1 << 30, work_dir: &work };
    let report = run(&ctx, &groups, &cfg, &ReferenceChoice::Auto, &d.join("pipeline-out"), starloom::fits_writer::OutputFormat::Fits).unwrap();
    let planes = |path: &Path| {
        let r = PlaneReader::open(path).unwrap();
        (0..r.channels()).flat_map(|c| f32_bytes(&r.read_plane(c).unwrap())).collect::<Vec<u8>>()
    };
    let drizzled = report.stack.drizzle.as_ref().expect("the drizzle ran");
    Computed {
        stage: "pipeline",
        versions: PIPELINE_VERSIONS,
        portable: false,
        checksum: digest(&[&planes(&report.stack.master), &planes(&drizzled.master)]),
    }
}

/// The versions the `pipeline` row is keyed on: the pipeline's own, then every stage version and every format version
/// `run` goes through (the pass-1 artifact, the local-normalization grid and the FITS artifact it writes and reads back).
#[cfg(feature = "pipeline")]
const PIPELINE_VERSIONS: &[&str] = &[
    "PIPELINE_VERSION",
    "LIGHT_CAL_VERSION",
    "ENGINE_VERSION",
    "MEASURE_STAGE_VERSION",
    "MEASURE_VERSION",
    "ALIGN_VERSION",
    "LN_MODEL_VERSION",
    "LN_GRID_VERSION",
    "FITS_ARTIFACT_VERSION",
    "INTEGRATE_VERSION",
    "SNR_GAIN_VERSION",
    "DRIZZLE_KERNEL_VERSION",
];

fn platform() -> String {
    format!("{}-{}", std::env::consts::ARCH, std::env::consts::OS)
}

fn the_pool() -> Arc<rayon::ThreadPool> {
    Arc::new(rayon::ThreadPoolBuilder::new().num_threads(2).build().unwrap())
}

/// The goldens: every stage's checksum equals its row, and two runs on the fixed pool agree.
#[test]
fn stage_outputs_match_their_goldens() {
    assert!(
        std::env::var_os("STARLOOM_SCALAR_SELECTION").is_none(),
        "goldens are recorded on the default kernel selection; unset STARLOOM_SCALAR_SELECTION"
    );
    let pool = the_pool();
    let first = compute(&pool);
    let second = compute(&pool);
    for (a, b) in first.iter().zip(&second) {
        assert_eq!(
            a.checksum, b.checksum,
            "{}: two runs gave {:#018x} and {:#018x}: not deterministic on a fixed 2-thread pool",
            a.stage, a.checksum, b.checksum
        );
    }
    let platform = platform();
    if !GOLDENS.iter().any(|g| g.platform == platform) {
        eprintln!("no golden rows for {platform}: determinism checked only");
        for c in &first {
            eprintln!("{}", literal(if c.portable { "*" } else { &platform }, c, &live_version));
        }
    }
    if let Err(report) = check(GOLDENS, &platform, &first, &live_version) {
        panic!("{report}");
    }
}

fn one_row_table() -> Vec<Golden> {
    vec![Golden {
        stage: "measure",
        platform: "p",
        versions: &[("MEASURE_VERSION", 8)],
        checksum: 1,
    }]
}

fn measure_computed(checksum: u64) -> Vec<Computed> {
    vec![Computed {
        stage: "measure",
        versions: &["MEASURE_VERSION"],
        portable: false,
        checksum,
    }]
}

#[test]
fn a_moved_checksum_under_the_same_version_asks_for_a_bump() {
    let err = check(&one_row_table(), "p", &measure_computed(2), &|_| 8).unwrap_err();
    assert!(err.contains("bump MEASURE_VERSION"), "{err}");
    assert!(err.contains("New row:"), "{err}");
}

#[test]
fn a_moved_version_asks_for_a_new_row() {
    let err = check(&one_row_table(), "p", &measure_computed(1), &|_| 9).unwrap_err();
    assert!(err.contains("MEASURE_VERSION is 9"), "{err}");
    assert!(err.contains("New row:"), "{err}");
}

#[test]
fn a_platform_without_rows_checks_determinism_only() {
    assert!(check(&one_row_table(), "q", &measure_computed(2), &|_| 8).is_ok());
}

#[test]
fn a_star_row_is_enforced_on_every_platform() {
    let table = [Golden {
        stage: "ln_grid_format",
        platform: "*",
        versions: &[("LN_GRID_VERSION", 1)],
        checksum: 1,
    }];
    let computed = [Computed {
        stage: "ln_grid_format",
        versions: &["LN_GRID_VERSION"],
        portable: true,
        checksum: 2,
    }];
    let err = check(&table, "q", &computed, &|_| 1).unwrap_err();
    assert!(err.contains("bump LN_GRID_VERSION"), "{err}");
}

#[test]
fn a_row_for_a_stage_no_longer_computed_fails() {
    let mut table = one_row_table();
    table.push(Golden {
        stage: "dropped_stage",
        platform: "p",
        versions: &[("MEASURE_VERSION", 8)],
        checksum: 3,
    });
    let err = check(&table, "p", &measure_computed(1), &|_| 8).unwrap_err();
    assert!(err.contains("no longer computed"), "{err}");
    assert!(err.contains("stage: \"dropped_stage\", platform: \"p\""), "{err}");
    // A star row for a stage that is gone fails on every platform, even one with no rows of its own.
    let star = [Golden {
        stage: "dropped_grid_2",
        platform: "*",
        versions: &[("LN_GRID_VERSION", 1)],
        checksum: 4,
    }];
    let err = check(&star, "q", &measure_computed(1), &|_| 8).unwrap_err();
    assert!(err.contains("no longer computed"), "{err}");
    assert!(err.contains("platform: \"*\""), "{err}");
}

#[test]
fn a_second_row_for_one_stage_and_platform_fails() {
    let mut table = one_row_table();
    table.push(Golden {
        stage: "measure",
        platform: "p",
        versions: &[("MEASURE_VERSION", 8)],
        checksum: 5,
    });
    let err = check(&table, "p", &measure_computed(1), &|_| 8).unwrap_err();
    assert!(err.contains("a second row"), "{err}");
    assert!(err.contains("checksum: 0x0000000000000005"), "{err}");
    let star = |checksum| Golden {
        stage: "ln_grid_format",
        platform: "*",
        versions: &[("LN_GRID_VERSION", 1)],
        checksum,
    };
    let table = [star(1), star(2)];
    let computed = [Computed {
        stage: "ln_grid_format",
        versions: &["LN_GRID_VERSION"],
        portable: true,
        checksum: 1,
    }];
    let err = check(&table, "q", &computed, &|_| 1).unwrap_err();
    assert!(err.contains("a second row"), "{err}");
}
