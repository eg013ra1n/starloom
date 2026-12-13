//! `run`: the stages one after another over all the groups' lights, into one working folder.
//!
//! It is a sequence of the stage functions, not a second implementation (P2-R3): `calibrate` (which builds the masters
//! of every `CalSource::Raw` first), `measure`, `register`, `normalize` (only when [`ln_runs`]) and `stack` (with the
//! drizzle). Nothing is checked between the stages and nothing is cached (P2-R24): `run` makes one master from all the
//! lights, and a plan's groups are calibration groups only (P2-R12). The calibrated frames go to `<work>/calibrated/`
//! as plain FITS, which is what the later stages read (P2-R11); `format` is the master's container.
//!
//! The caller clears `<work>/.tmp/` ([`begin_writing`](crate::pipeline::begin_writing)) as it does for any writing
//! command.
//!
//! The calibration keeps the mosaic of every OSC light it debayers by itself
//! ([`keeps_mosaic_for_measure`](crate::stacking::run_helpers::keeps_mosaic_for_measure) is the one place, asked per
//! light inside `calibrate`), so `run` decides nothing about it and reads no header.

use std::path::{Path, PathBuf};

use anyhow::Result;

use crate::fits_writer::OutputFormat;
use crate::pipeline::calibrate::{calibrate, CalibrateReport};
use crate::pipeline::formats::{MeasureReport, NormalizeReport};
use crate::pipeline::inputs::CalGroup;
use crate::pipeline::measure::measure;
use crate::pipeline::normalize::normalize;
use crate::pipeline::register::{register, ReferenceChoice, RegisterReport};
use crate::pipeline::stack::{stack, StackReport};
use crate::pipeline::{ln_runs, Ctx};
use crate::stacking::config::AlgorithmConfig;

/// The folder under the working folder the calibrated frames (and their mosaics) go to.
pub const CALIBRATED_DIR: &str = "calibrated";

/// What every stage of a [`run`] left.
#[derive(Debug, Clone)]
pub struct RunReport {
    /// The calibrated frames and the masters built for them.
    pub calibrate: CalibrateReport,
    /// The measurements, weights and selection.
    pub measure: MeasureReport,
    /// The transforms and the reweigh.
    pub register: RegisterReport,
    /// Local normalization's report; `None` when [`ln_runs`] is false and the stage was not run.
    pub normalize: Option<NormalizeReport>,
    /// The master, its maps and the drizzle.
    pub stack: StackReport,
}

/// `<work>/calibrated`: where [`run`] puts the calibrated frames.
pub fn calibrated_dir(work_dir: &Path) -> PathBuf {
    work_dir.join(CALIBRATED_DIR)
}

/// Runs master, calibrate, measure, register, normalize and stack over every group's lights ([module docs](self)).
///
/// `reference` is what `register` aligns onto; `out_dir` and `format` are where the master (and the drizzle) go.
/// A stage's failure or refusal fails the run with that stage's error; the products of the stages before it stay.
pub fn run(
    ctx: &Ctx<'_>,
    groups: &[CalGroup],
    cfg: &AlgorithmConfig,
    reference: &ReferenceChoice,
    out_dir: &Path,
    format: OutputFormat,
) -> Result<RunReport> {
    let calibrated = calibrate(ctx, cfg, groups, &cfg.calibration, &calibrated_dir(ctx.work_dir), OutputFormat::Fits)?;
    let frames: Vec<PathBuf> = calibrated.frames.iter().map(|f| f.output.clone()).collect();
    let measured = measure(ctx, cfg, &frames, None, false)?;
    let registered = register(ctx, &frames, &measured, reference, cfg, false)?;
    let normalized = if ln_runs(cfg) { Some(normalize(ctx, &frames, &measured, &registered, cfg)?) } else { None };
    let stacked = stack(ctx, cfg, &frames, &measured, &registered, normalized.as_ref(), out_dir, format)?;
    Ok(RunReport { calibrate: calibrated, measure: measured, register: registered, normalize: normalized, stack: stacked })
}
