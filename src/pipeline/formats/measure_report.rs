//! `measure.json`: what `measure` found in every frame.
//!
//! The report stores the module's values **before** the group's fold (the floored planes' stand-in aperture
//! correction). The fold is not applied by [`MeasureReport::read`]: [`finish`](crate::pipeline::finish) applies it,
//! as Athenaeum's run does on every run (`measure_group_finish`), so a later command recomputes the fold, the weights
//! and the selection from the stored values under its own config. `weight` and `included` are what the `measure`
//! command computed; they are a record, never an input.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

use super::{read_versioned, write_json_atomic};
use crate::pipeline::same_frame;
use crate::stacking::config::AlgorithmConfig;
use crate::stacking::measure::FrameMeasurement;
use crate::stacking::weights::FrameWeight;

/// The file name, under the working folder's `measure/` folder.
pub const MEASURE_REPORT_FILE: &str = "measure.json";
/// The `format` tag.
pub const MEASURE_REPORT_FORMAT: &str = "starloom-measure";
/// The version. Another version is refused. Version 2 dropped `groupBeta` (there is no group profile); a version 1
/// folder was measured by the two-pass model and is measured again. Version 3 added a report-level `foldedFrom` (the
/// values a fold replaced, so a folded report is finished again under other gross bars exactly as a measured one is);
/// version 4 moved that record onto each frame's own row ([`MeasureFrame::folded_from`]), so it follows the frame
/// through [`subset_measure`](crate::pipeline::subset_measure); version 5 carries the channel's `elongationPx` (a
/// version 4 file would read it as absent, which a set elongation cap would call not measured). A version 2, 3 or 4
/// folder is measured again (a version 3 folded file would be folded twice).
pub const MEASURE_REPORT_VERSION: u32 = 5;
/// The columns of `measure.csv`, in order: one row per frame and channel, with the folded values.
pub const MEASURE_CSV_COLUMNS: [&str; 18] = [
    "file",
    "channel",
    "fwhm_px",
    "fwhm_arcsec",
    "eccentricity",
    "stars_detected",
    "stars_fitted",
    "snr_weight",
    "psf_signal_weight",
    "psf_snr",
    "noise",
    "median",
    "mad",
    "location",
    "scale",
    "weight",
    "included",
    "reason",
];

/// One colour channel's aperture-correction inputs over the group, the numbers the group's fold reads
/// ([`channel_c_summary`](crate::stacking::measure::channel_c_summary)).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GroupC {
    /// The plane (colour channel).
    pub plane: usize,
    /// The frames whose plane carries a measured aperture correction.
    pub planes: usize,
    /// The frames whose plane is at the fit-call floor, with none.
    pub count: usize,
    /// The median of the measured corrections; `None` when none was measured.
    pub median: Option<f64>,
    /// The lowest measured correction.
    pub min: Option<f64>,
    /// The highest measured correction.
    pub max: Option<f64>,
}

/// A plane's values before the group's fold replaced them: the four a floored plane's stand-in aperture correction
/// scales ([`ChannelMeasurement::take_group_c`](crate::stacking::measure::ChannelMeasurement::take_group_c)), so
/// [`finish`](crate::pipeline::finish) can put them back exactly and fold again under other gross bars. It lives on
/// the row of the frame it belongs to ([`MeasureFrame::folded_from`]).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct FoldedPlane {
    /// The plane (colour channel) of the frame's measurement.
    pub plane: usize,
    /// The plane's `tflux` before the fold.
    pub tflux: f64,
    /// The plane's `tmean_flux` before the fold.
    pub tmean_flux: f64,
    /// The plane's `psf_signal_weight` before the fold.
    pub psf_signal_weight: f64,
    /// The plane's `psf_snr` before the fold.
    pub psf_snr: f64,
}

/// One frame's row.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MeasureFrame {
    /// The calibrated frame, absolute: the file every later step reads.
    pub file: PathBuf,
    /// The light of whole numbers `file` is the float copy of (`<work>/float/`), absolute; `None` for a frame measured as
    /// it was given.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<PathBuf>,
    /// The module's measurement, before the fold; `None` for a frame that was never measured (it was unreadable or its
    /// measurement failed: `reason` says which).
    pub measurement: Option<FrameMeasurement>,
    /// The weight `measure` computed; `None` for a frame with no measurement and for one whose measurement is not
    /// finite (nothing to weigh).
    pub weight: Option<FrameWeight>,
    /// Whether `measure` kept the frame.
    pub included: bool,
    /// Why it did not, or a note on why it did.
    pub reason: Option<String>,
    /// Whether the weight floor the PSF weight modes defer (Athenaeum's PD-18) will exclude the frame: its weight at
    /// `measure` time is below `selection.min_weight_fraction` of the group's best, and the frame is kept for now
    /// because registration judges the floor on the weight over the stars the members have in common. The reference
    /// pick must not choose such a frame. Always `false` under the other weight modes (they exclude at `measure` time)
    /// and for a frame that is not included.
    pub measure_floored: bool,
    /// The values the group's fold replaced in this frame's planes, one record per substituted plane; empty in an
    /// unfolded row and when the fold substituted nothing in the frame. It lives on the frame's own row, not in a
    /// report-level list, so that removing or reordering frames ([`subset_measure`](crate::pipeline::subset_measure),
    /// a pub `frames` vector) cannot separate a record from its frame ([`finish`](crate::pipeline::finish) walks the
    /// rows to put the values back).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub folded_from: Vec<FoldedPlane>,
}

/// The `measure` stage's report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MeasureReport {
    /// Always [`MEASURE_REPORT_FORMAT`].
    pub format: String,
    /// Always [`MEASURE_REPORT_VERSION`].
    pub version: u32,
    /// The effective config the stage ran with.
    pub config: AlgorithmConfig,
    /// Every version of the build that made the report, by constant name
    /// ([`all_versions`](crate::pipeline::versions::all_versions)).
    pub versions: BTreeMap<String, u32>,
    /// The aperture-correction inputs per plane.
    pub group_c: Vec<GroupC>,
    /// One row per frame, in the pipeline's frame order.
    pub frames: Vec<MeasureFrame>,
    /// Whether the group's aperture-correction fold is already applied to the measurements: `false` in everything
    /// `measure` stores and returns, `true` in what [`finish`](crate::pipeline::finish) returns. `finish` puts a folded
    /// report back to its measured values (each row's [`MeasureFrame::folded_from`]) and folds it again under its own
    /// config, because the fold depends on the frames the selection's gross bars leave out. No stage writes a folded
    /// report (`measure.json` is stored unfolded and every stage folds in memory); the flag and the records exist so
    /// that `finish`, a public function, is exact on a report it already made.
    #[serde(default, skip_serializing_if = "is_false")]
    pub folded: bool,
    /// The folder the report was read from (`<work>/measure/` for a report `measure` left), which holds its `fits/`
    /// folder of `.athf` files: a stage that reads the report from another working folder reads Measure's star fits
    /// from there, not from its own. Not stored: `measure.json` holds no path of its own folder, so a copied or moved
    /// folder still finds its fits. `None` for a report built in memory, whose fits are in the working folder's.
    #[serde(skip)]
    pub source_dir: Option<PathBuf>,
}

fn is_false(b: &bool) -> bool {
    !*b
}

impl MeasureReport {
    /// An empty report for `config` and `versions`, to be filled with frames.
    pub fn new(config: AlgorithmConfig, versions: BTreeMap<String, u32>) -> MeasureReport {
        MeasureReport {
            format: MEASURE_REPORT_FORMAT.to_string(),
            version: MEASURE_REPORT_VERSION,
            config,
            versions,
            group_c: Vec::new(),
            frames: Vec::new(),
            folded: false,
            source_dir: None,
        }
    }

    /// The folder holding this report's `fits/` folder: where it was read from, else `<work>/measure/`.
    pub fn fits_root(&self, work_dir: &Path) -> PathBuf {
        self.source_dir.clone().unwrap_or_else(|| crate::pipeline::measure_dir(work_dir))
    }

    /// The row of `frame` (absolute): the one it was measured as, or the one whose float copy was made from it.
    pub fn frame_of(&self, frame: &Path) -> Option<&MeasureFrame> {
        let made_from = |f: &&MeasureFrame| f.source.as_deref().is_some_and(|s| same_frame(s, frame));
        self.frames.iter().find(|f| same_frame(&f.file, frame)).or_else(|| self.frames.iter().find(made_from))
    }

    /// Reads a report; another version or another kind of file is refused.
    pub fn read(path: &Path) -> Result<MeasureReport> {
        let mut report: MeasureReport = read_versioned(path, MEASURE_REPORT_FORMAT, MEASURE_REPORT_VERSION)?;
        let abs = std::path::absolute(path).with_context(|| format!("cannot make {} absolute", path.display()))?;
        report.source_dir = abs.parent().map(Path::to_path_buf);
        Ok(report)
    }

    /// Writes the report atomically to `path` (staged beside it, then renamed).
    pub fn write(&self, path: &Path) -> Result<()> {
        write_json_atomic(path, self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The plan's column list (Task 8, `measure.csv`), spelled out.
    #[test]
    fn measure_csv_has_the_plan_s_eighteen_columns() {
        let plan = "file, channel, fwhm_px, fwhm_arcsec, eccentricity, stars_detected, stars_fitted, snr_weight, \
                    psf_signal_weight, psf_snr, noise, median, mad, location, scale, weight, included, reason";
        let listed: Vec<&str> = plan.split(',').map(str::trim).collect();
        assert_eq!(MEASURE_CSV_COLUMNS.as_slice(), listed.as_slice());
    }
}
