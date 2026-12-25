//! `normalize.json`: what `normalize` did, for the user to read.
//!
//! Nothing reads it back to compare (P2-R24); `stack` reads its per-frame statuses and its group status. It records what
//! Athenaeum's local-normalization hashes fold: the anchor,
//! the frames the LN reference was built from (ranked as the stage ranked them), plus the LN scale. (Versions before 3 also
//! carried the frames of the seeds calibration and its factor `k` per plane; they decode and are ignored.) A later command finds a frame's `.athln` by its name
//! ([`athln_path`](crate::pipeline::athln_path)).
//!
//! Versions 1 and 2 are read. Version 1 also recorded `referenceBeta`, the β the reference was fitted at; version 2 does
//! not (the one yardstick fits the reference at the native plane, with no chosen β), and a version 1 report decodes
//! without it.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use anyhow::Result;
use serde::{Deserialize, Serialize};

use super::{read_versioned_from, write_json_atomic};
use crate::stacking::config::AlgorithmConfig;

/// The file name.
pub const NORMALIZE_FILE: &str = "normalize.json";
/// The `format` tag.
pub const NORMALIZE_FORMAT: &str = "starloom-normalize";
/// The version. Another version is refused, except the ones before it ([`NORMALIZE_REPORT_OLDEST`]): version 2 dropped
/// `referenceBeta` (the one yardstick fits the reference at the native plane, no β), and a version 1 report decodes
/// without it; version 3 dropped `calibrationFrames` and `k` (the seeds calibration is gone with the detection path it
/// compared against); version 4 dropped `referenceSaturation` (Athenaeum issue #80: the stars the frames' lists flag, not
/// a map of the plane). An older report decodes with what was dropped ignored.
pub const NORMALIZE_REPORT_VERSION: u32 = 4;
/// The oldest version [`NormalizeReport::read`] still reads.
pub const NORMALIZE_REPORT_OLDEST: u32 = 1;

/// What the stage did with the group.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum NormalizeStatus {
    /// The LN reference was built and every member was tried: the products are in `ln/`.
    Ran,
    /// Local normalization is not asked for (`normalization.local.enabled` is off and `normalization.rejection` is not
    /// `local`): the stage did nothing and left no entry.
    NotRequested,
    /// Local normalization was asked for and could not run for the group (fewer than 3 frames to build the reference
    /// from, `referenceFrames` under 3, the reference's background model refused, or the reference's build failed);
    /// `note` says why. The stage wrote this report alone into `ln/` (an earlier run's sidecars are gone) with its
    /// manifest entry, and the stack uses the global normalization, as Athenaeum's run does.
    Off,
}

/// What became of one frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum FrameStatus {
    /// Its `.athln` was written and read back.
    Normalized,
    /// It overlaps the LN reference on too little of its footprint and keeps the global normalization (no `.athln`).
    GlobalLowOverlap,
    /// Its own normalization failed while local normalization only drives rejection: it keeps the global one (no
    /// `.athln`).
    KeptGlobal,
    /// Its own normalization failed while local normalization drives the output: the frame is left out of the stack
    /// (no `.athln`).
    Excluded,
}

/// One frame's row.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct NormalizeFrame {
    /// The calibrated frame, absolute.
    pub file: PathBuf,
    /// What became of it.
    pub status: FrameStatus,
    /// Its sidecar (`<work>/ln/<stem>.athln`) when [`FrameStatus::Normalized`].
    pub athln: Option<PathBuf>,
    /// Its relative scale, the mean over planes, when normalized.
    pub scale: Option<f64>,
    /// The star pairs the scale rests on (summed over planes), when normalized.
    pub matches: Option<usize>,
    /// `seeds` (the frame's stored list seeded the scale), when normalized. Task 14 removed the detection fallback, so
    /// `detected` is no longer written; the field stays a free string so a report written before it, carrying
    /// `detected`, still decodes.
    pub scale_source: Option<String>,
    /// The overlap with the LN reference, 0 to 1, for [`FrameStatus::GlobalLowOverlap`].
    pub overlap: Option<f64>,
    /// Why, for [`FrameStatus::KeptGlobal`] and [`FrameStatus::Excluded`].
    pub reason: Option<String>,
}

/// The `normalize` stage's report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct NormalizeReport {
    /// Always [`NORMALIZE_FORMAT`].
    pub format: String,
    /// Always [`NORMALIZE_REPORT_VERSION`].
    pub version: u32,
    /// What the stage did.
    pub status: NormalizeStatus,
    /// Why the stage did nothing, for [`NormalizeStatus::NotRequested`] and [`NormalizeStatus::Off`].
    pub note: Option<String>,
    /// The effective config the stage ran with.
    pub config: AlgorithmConfig,
    /// Every version of the build that made the report, by constant name
    /// ([`all_versions`](crate::pipeline::versions::all_versions)).
    pub versions: BTreeMap<String, u32>,
    /// Whether local normalization drives the output (`normalization.local.enabled`), so that a frame whose own
    /// normalization failed is excluded, rather than driving rejection only.
    pub local_drives_output: bool,
    /// The normalization anchor the LN reference was built against: the member the sky-penalized ranking puts first
    /// among those that cover the reference rectangle.
    pub anchor: Option<PathBuf>,
    /// The anchor over the frames that were left after the exclusions, when any frame was excluded.
    pub anchor_after_exclusions: Option<PathBuf>,
    /// The frames the LN reference was integrated from, in the order the stage ranked them (`referenceFrames` of the
    /// best, sky-penalized).
    pub reference_members: Vec<PathBuf>,
    /// The LN scale the grids were made at, in pixels.
    pub scale_px: Option<u32>,
    /// The LN reference (`<work>/ln/reference.fits`).
    pub reference: Option<PathBuf>,
    /// One row per member of the stack, in the pipeline's frame order (P2-R10); a frame that was not a member (it was
    /// out of the selection, or has no transform) has none.
    pub frames: Vec<NormalizeFrame>,
}

impl NormalizeReport {
    /// A report of a stage that did nothing, with `status` and `note`.
    pub fn idle(status: NormalizeStatus, note: String, config: AlgorithmConfig, versions: BTreeMap<String, u32>) -> NormalizeReport {
        NormalizeReport {
            format: NORMALIZE_FORMAT.to_string(),
            version: NORMALIZE_REPORT_VERSION,
            status,
            note: Some(note),
            local_drives_output: config.normalization.local.enabled,
            config,
            versions,
            anchor: None,
            anchor_after_exclusions: None,
            reference_members: Vec::new(),
            scale_px: None,
            reference: None,
            frames: Vec::new(),
        }
    }

    /// Reads a report; another version or another kind of file is refused.
    pub fn read(path: &Path) -> Result<NormalizeReport> {
        read_versioned_from(path, NORMALIZE_FORMAT, NORMALIZE_REPORT_OLDEST, NORMALIZE_REPORT_VERSION)
    }

    /// Writes the report atomically to `path` (staged beside it, then renamed).
    pub fn write(&self, path: &Path) -> Result<()> {
        write_json_atomic(path, self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stacking::config::{algorithm_preset, StackingPreset};

    fn report() -> NormalizeReport {
        NormalizeReport::idle(
            NormalizeStatus::Off,
            "test".to_string(),
            algorithm_preset(StackingPreset::Default),
            BTreeMap::new(),
        )
    }

    /// Task 11x A5 and Task 14: the report is version 4 (version 2 lost `referenceBeta`, version 3 lost `calibrationFrames` and
    /// `k`, version 4 lost `referenceSaturation`); a version 1, 2 or 3 report still decodes, another does not.
    #[test]
    fn version_four_reads_older_reports_and_refuses_the_rest() {
        assert_eq!(NORMALIZE_REPORT_VERSION, 4);
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("normalize.json");
        report().write(&path).unwrap();
        let text = std::fs::read_to_string(&path).unwrap();
        assert!(text.contains("\"version\": 4"), "{text}");
        assert!(!text.contains("calibrationFrames") && !text.contains("\"k\""), "{text}");
        assert_eq!(NormalizeReport::read(&path).unwrap(), report());
        let v3 = text
            .replace("\"version\": 4", "\"version\": 3")
            .replace("\"scalePx\"", "\"referenceSaturation\": \"ln/reference-saturation.fits\",\n  \"scalePx\"");
        std::fs::write(&path, &v3).unwrap();
        assert_eq!(NormalizeReport::read(&path).unwrap().version, 3, "a version 3 report decodes and keeps its version");
        let v2 = text
            .replace("\"version\": 4", "\"version\": 2")
            .replace("\"scalePx\"", "\"calibrationFrames\": [],\n  \"k\": [1.0],\n  \"scalePx\"");
        std::fs::write(&path, &v2).unwrap();
        assert_eq!(NormalizeReport::read(&path).unwrap().version, 2, "a version 2 report decodes and keeps its version");
        let v1 = text
            .replace("\"version\": 4", "\"version\": 1")
            .replace("\"scalePx\"", "\"referenceBeta\": 4.0,\n  \"calibrationFrames\": [],\n  \"k\": [],\n  \"scalePx\"");
        std::fs::write(&path, &v1).unwrap();
        assert_eq!(NormalizeReport::read(&path).unwrap().version, 1, "an old report decodes and keeps its version");
        std::fs::write(&path, text.replace("\"version\": 4", "\"version\": 5")).unwrap();
        assert!(NormalizeReport::read(&path).is_err());
    }
}
