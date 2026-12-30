//! The working-folder pipeline: the stages a command line drives (`master`, `calibrate`, `measure`, `register`,
//! `normalize`, `stack`, `run`), the inputs they take, the config levels that drive them and the versioned files
//! they leave in a working folder.
//!
//! This module is the skeleton the stages hang on:
//! - [`Ctx`] and [`Progress`]: what a stage runs with (the caller's rayon pool, a cancel flag, a progress sink, a
//!   memory budget, the working folder). The pipeline never builds a thread pool and writes nothing to stdout or
//!   stderr: logs are `tracing`, and the caller's [`Progress`] carries what a person should see.
//! - [`inputs`]: file, folder and glob arguments expanded the same way on every platform, the frame order a stack
//!   uses, the calibration plan file.
//! - [`config`]: the effective [`AlgorithmConfig`](crate::stacking::config::AlgorithmConfig) (preset, file, `--set`,
//!   then Athenaeum's resolution), the keys a file held that it does not read, the stage hashes, the whole-config hash
//!   and [`ln_runs`].
//! - [`versions`]: every version constant by one name, as entries and reports record them.
//! - [`cards`]: the `SLM_*` cards every file the pipeline writes carries.
//! - [`master`] and [`calibrate`](mod@calibrate): the first two stages. [`build_master`] integrates raw bias, dark or
//!   flat frames into a master; [`calibrate()`](calibrate::calibrate) turns raw lights into calibrated frames, refusing
//!   a mismatch from the headers before any pixel is read ([`preflight`]). Raw frames may be compressed. The camera's
//!   gain of lights that state none is measured from the lights themselves, night by night.
//! - [`measure`](mod@measure): the third stage. [`measure()`](measure::measure) measures every calibrated frame (one pass: one star
//!   list per frame), writes `measure.json`, `measure.csv` and the `.athf` star fits, and [`finish`]
//!   turns stored measurements into weights and a selection under any config. A light another program saved as whole
//!   numbers is brought to 0 to 1 here, once, in a float copy the later stages read ([`whole_numbers`]).
//! - [`register`](mod@register): the fourth stage. [`register()`](register::register) aligns every included frame onto one
//!   reference (a file, or the best-weighted frame), writes `transforms.json`, then reweighs ([`current_weights`]) and
//!   writes `weights.json`; with a flag it also writes each frame resampled into the reference's grid.
//! - [`normalize`](mod@normalize): the fifth stage. [`normalize()`](normalize::normalize) builds the LN reference and
//!   writes one `.athln` per frame and `normalize.json` under `<work>/ln/`, when local normalization is asked for
//!   ([`ln_runs`]); a group it cannot run for gets `normalize.json` alone with status `off`, and `stack` then uses the
//!   global normalization.
//! - [`stack`](mod@stack): the sixth stage. [`stack()`](stack::stack) re-weighs from the stored measurements and
//!   transforms, integrates the included frames with rejection, their weights and their local normalization, and
//!   writes the master light (and its rejection maps) with starloom's own cards.
//! - [`run`](mod@run): the stages in a row over all the groups' lights, into one working folder; and drizzle, which
//!   [`stack`](mod@stack) runs when asked ([`drizzle`](mod@drizzle)).
//! - [`formats`]: the manifest (`starloom.json`, with the command history) and the measure, transforms, weights and
//!   normalize reports, each tagged and versioned, plus the rules that keep a half-written stage from looking done.
//!
//! # Manual mode
//!
//! The stages are not linked. The CLI never compares one stage's products with another's and never refuses a product
//! as stale: the user decides what to re-run and what to clean between stages. A later command uses the products it
//! is given, or else those it finds in the working folder (a command given no frames takes the previous stage's from
//! the manifest). A missing input (a frame with no measurement, transform or `.athln`) is an ordinary error that
//! names the frame and the command that makes it. The manifest is a journal of what each command did (products,
//! sources, config hash, versions, history) for the user to read; nothing checks it.
//!
//! # The working folder
//!
//! A stage builds each product beside its destination ([`formats::part_path`]) and renames it into place, so an
//! output folder on another volume works; then it writes its manifest entry ([`formats::commit_stage`]), so an
//! interrupted stage leaves no entry and nothing named like a finished product. Every command that writes clears the
//! scratch folder `<work>/.tmp/` when it starts ([`formats::begin_writing`]). One command runs in a working folder at
//! a time: nothing locks the folder, and two at once would interleave their manifest writes.

/// An input the caller must change: a frame with no transform, a plan with no lights, a calibration that does not fit
/// the frame size, fewer than three frames to stack. The command line exits 2 on it (and 1 on any other error); a
/// library caller finds it with [`is_refusal`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Refusal(String);

impl Refusal {
    /// A refusal that says `message`.
    pub fn new(message: impl Into<String>) -> Refusal {
        Refusal(message.into())
    }
}

impl std::fmt::Display for Refusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Refusal {}

/// Whether `error`, or anything it wraps, is a [`Refusal`]: the input was at fault, not the machine.
pub fn is_refusal(error: &anyhow::Error) -> bool {
    error.chain().any(|e| e.is::<Refusal>())
}

/// `return Err(Refusal ...)`: `bail!` for an input the caller must change.
macro_rules! refuse {
    ($($arg:tt)*) => {
        return Err($crate::pipeline::Refusal::new(format!($($arg)*)).into())
    };
}

/// The target of the event `warn_user` logs. The command line keeps this target off stderr, where the progress sink
/// prints the same sentence once.
pub const USER_WARNING_TARGET: &str = "starloom::user_warning";

/// Tells the caller something a person should know that does not stop the work: the sentence goes to the progress sink
/// (the command line prints it once on stderr; a stage's report collects it) and, as one `warn` event, to the log.
/// Every user-facing warning of a stage goes through here, so no sink prints it twice.
pub(crate) fn warn_user(ctx: &Ctx<'_>, message: &str) {
    tracing::warn!(target: USER_WARNING_TARGET, text = message, "user warning");
    ctx.progress.warn(message);
}

pub mod calibrate;
pub mod cards;
pub mod config;
pub mod drizzle;
pub mod formats;
pub mod frame_key;
pub mod inputs;
pub mod master;
pub mod measure;
mod night_gain;
pub mod normalize;
pub mod register;
pub mod run;
pub mod stack;
pub mod versions;
pub mod weights;
pub mod whole_numbers;

use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

pub use calibrate::{calibrate, preflight, preflight_with, CalibrateReport, CalibratedFrameReport};
pub use cards::{common_cards, SLM_CFG, SLM_PLV, SLM_VER};
pub use config::{config_hash, effective_config, ln_runs, stage_hash};
pub use formats::{
    append_history, begin_writing, commit_stage, frames_or_upstream, part_path, source_facts, Entry, HistoryRow, Manifest,
    MeasureFrame, MeasureReport,
};
pub use frame_key::{same_file, same_frame, windows_key, FrameKey, FrameMap, FrameSet};
pub use inputs::{
    expand_calibration_frames, expand_inputs, frame_stem, order_lights, parse_date_obs, read_plan, CalGroup, CalSource,
    FlatPrecalSource, InputKind,
};
pub use master::{build_master, MasterKind, MasterReport};
pub use register::{register, register_dir, registered_path, ReferenceChoice, RegisterReport, REGISTER_DIR, REGISTERED_DIR, SLM_REF};
pub use normalize::{athln_path, ln_dir, normalize, LN_REFERENCE_FILE, NORMALIZE_DIR};
pub use drizzle::DrizzleReport;
pub use run::{calibrated_dir, run, RunReport, CALIBRATED_DIR};
pub use stack::{master_path, stack, stack_dir, StackReport, MASTER_STEM, MASTER_VERSION_CARDS, STACK_DIR};
pub use weights::{current_weights, subset_measure};
pub use measure::{athf_path, finish, measure, measure_dir, MEASURE_CSV_FILE, MEASURE_DIR};
pub use versions::{all_versions, recorded_versions, VERSION_CARDS};
pub use whole_numbers::{float_dir, FLOAT_DIR};

/// The version of the pipeline as a whole: what the cards `SLM_PLV` records, and what a golden row of the whole
/// chain is keyed on. A change to the pipeline's own glue that moves the plane data of a product without moving a stage
/// version (the order frames are taken in, the gates on local normalization and the rejection bitmaps) bumps it. The
/// golden row of the chain hashes plane data only: a change to the cards a product carries moves no row, and is the
/// pipeline tests' to catch.
pub const PIPELINE_VERSION: u32 = 1;

/// The stages that leave an entry in the manifest, in the order a chain runs them. Drizzle is part of `Stack`, and
/// `master` leaves its masters beside the calibrated frames without an entry of its own.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum Stage {
    /// Light calibration: raw lights to calibrated frames.
    Calibrate,
    /// Star measurement, weights and frame selection.
    Measure,
    /// Registration of every frame onto one reference.
    Register,
    /// Local normalization.
    Normalize,
    /// Rejection, integration and drizzle.
    Stack,
}

impl Stage {
    /// The stage's command name, as the manifest and the "run `starloom <stage>`" messages spell it.
    pub fn name(self) -> &'static str {
        match self {
            Stage::Calibrate => "calibrate",
            Stage::Measure => "measure",
            Stage::Register => "register",
            Stage::Normalize => "normalize",
            Stage::Stack => "stack",
        }
    }
}

/// Where a stage reports what it is doing. The caller decides what that is: the command line prints to stderr, a
/// library caller may ignore it. It is `Sync` because the stages call it from pool threads.
pub trait Progress: Sync {
    /// `done` of `total` units of `stage` are finished (a frame, a plane, a step). `stage` is the command's name, or
    /// `drizzle` for the drizzle inside `stack`, which counts its own units from zero after the integration's.
    fn step(&self, stage: &str, done: usize, total: usize);
    /// Something a person should know that does not stop the work: a skipped frame, a mismatch that only warns.
    fn warn(&self, message: &str);
}

/// A [`Progress`] that discards everything, for a caller that wants none.
#[derive(Debug, Clone, Copy, Default)]
pub struct NoProgress;

impl Progress for NoProgress {
    fn step(&self, _stage: &str, _done: usize, _total: usize) {}
    fn warn(&self, _message: &str) {}
}

/// What a stage runs with. The pool is the caller's: a stage installs work on it and never builds one.
pub struct Ctx<'a> {
    /// The rayon pool every parallel step runs on.
    pub pool: Arc<rayon::ThreadPool>,
    /// Set by the caller to stop the stage; a stage checks it between frames ([`Ctx::check_cancelled`]) and leaves
    /// no manifest entry when it stops.
    pub cancel: &'a AtomicBool,
    /// Where progress and warnings go.
    pub progress: &'a dyn Progress,
    /// How many bytes of working memory the stage may plan for, which bounds how many frames it holds at once.
    pub memory_budget_bytes: u64,
    /// The working folder: the manifest, the stages' products and `.tmp/` live under it.
    pub work_dir: &'a Path,
}

impl Ctx<'_> {
    /// `Err` when the caller has asked to stop. Stages call it between frames and propagate the error with `?`.
    pub fn check_cancelled(&self) -> anyhow::Result<()> {
        if self.cancel.load(Ordering::Relaxed) {
            anyhow::bail!("cancelled");
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_cancelled_context_stops_the_stage_with_an_error() {
        let pool = Arc::new(rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap());
        let cancel = AtomicBool::new(false);
        let dir = tempfile::tempdir().unwrap();
        let ctx = Ctx {
            pool,
            cancel: &cancel,
            progress: &NoProgress,
            memory_budget_bytes: 1 << 30,
            work_dir: dir.path(),
        };
        assert!(ctx.check_cancelled().is_ok());
        cancel.store(true, Ordering::Relaxed);
        assert_eq!(ctx.check_cancelled().unwrap_err().to_string(), "cancelled");
    }

    #[test]
    fn a_refusal_is_found_through_context_and_nothing_else_is_one() {
        let refused = anyhow::Error::from(Refusal::new("no frames to stack")).context("while stacking");
        assert!(is_refusal(&refused));
        assert_eq!(format!("{:#}", refused), "while stacking: no frames to stack");
        assert!(!is_refusal(&anyhow::anyhow!("disk full")));
        assert!(!is_refusal(&anyhow::Error::from(std::io::Error::other("disk full")).context("while stacking")));
    }

    #[test]
    fn stage_names_are_the_command_names() {
        let names: Vec<&str> = [Stage::Calibrate, Stage::Measure, Stage::Register, Stage::Normalize, Stage::Stack]
            .into_iter()
            .map(Stage::name)
            .collect();
        assert_eq!(names, ["calibrate", "measure", "register", "normalize", "stack"]);
        assert_eq!(serde_json::to_string(&Stage::Normalize).unwrap(), "\"normalize\"");
    }
}
