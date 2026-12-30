//! The location and scale of a frame and of the reference over the patch of sky both of them show.
//!
//! Global normalization brings a frame to the reference by two figures of each, the location and the scale of its pixels
//! ([`output_pair`](crate::integration::stats::output_pair)). Measure reads them over the frame's whole field. That is
//! right as long as the two fields are one. The sky of a frame that shows a part of the reference's field is another
//! sky: where the nebula fills the small field, its median stands higher than the median of the large one, the pair takes
//! the difference for a brighter sky background and subtracts it, and the frame enters the master too dark, with a step
//! along its whole outline (Athenaeum issue #175). So such a frame and the reference are both read again, over the pixels
//! whose patch of sky the other one shows too, by the statistic Measure uses.
//!
//! Only a frame whose outline, or the reference's, crosses the master is read again: one that shares less than
//! [`MIN_REFERENCE_COVERAGE`] of the area the two cover there. Every other frame keeps the figures of its measurement.
//!
//! Each frame is read in its own pixels, not resampled: resampling takes a share of the noise that depends on where the
//! samples fall between the pixels, and the scale is mostly noise. The figures so run into Measure's as the shared area
//! grows to the whole field.
//!
//! # References
//!
//! - Joseph C. Jacob, Daniel S. Katz, G. Bruce Berriman, John Good, Anastasia C. Laity, Ewa Deelman, Carl Kesselman,
//!   Gurmeet Singh, Mei-Hui Su, Thomas A. Prince, Roy Williams, "Montage: a grid portal and software toolkit for
//!   science-grade astronomical image mosaicking", International Journal of Computational Science and Engineering 4, 73
//!   (2009): the backgrounds of overlapping images are matched on the area where they overlap.

use std::borrow::Cow;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use rayon::prelude::*;
use tracing::{debug, info, warn};

use super::integrate::{GroupInput, StackFrame, MIN_STATS_RECT_PX};
use super::measure::{file_domain, raw_plane};
use super::weights::MIN_REFERENCE_COVERAGE;
use crate::geometry::PixelMap;
use crate::integration::plane_reader::{EmptyBorder, PlaneReader};
use crate::integration::stats::{LocationScale, OutputNormalization, RejectionNormalization, ScaleEstimator};
use crate::integration::IntegrationError;
use crate::star_measure as sm;

/// Per frame of the group, in `GroupInput::frames` order: `None` = the figures of its measurement and the reference's; else,
/// per plane, the reference's and the frame's over the area both show.
pub(crate) type CommonAreas = Vec<Option<Vec<(LocationScale, LocationScale)>>>;

/// The probes along each side of the master that tell how much of it two frames share, as many as
/// [`reference_coverage`](super::weights::reference_coverage) takes.
const PROBES: usize = 32;
/// The side of the squares, px, a frame is cut into to tell which of its pixels the other frame shows: the edge of the shared
/// area is known to half of it, which a median and a scale over the area do not feel.
const CELL_PX: usize = 16;

/// One frame's file, opened, and where it lies on the master.
struct Field<'a> {
    path: &'a Path,
    map: &'a PixelMap,
    reader: PlaneReader,
    border: Option<EmptyBorder>,
}

impl<'a> Field<'a> {
    fn open(frame: &'a StackFrame) -> Result<Field<'a>, IntegrationError> {
        let reader = PlaneReader::open(&frame.path)?;
        let border = EmptyBorder::of(&reader)?;
        Ok(Field { path: &frame.path, map: &frame.map, reader, border })
    }

    /// Whether the frame has a pixel with data at (`x`, `y`) of the master.
    fn shows(&self, x: f64, y: f64) -> bool {
        let (sx, sy) = self.map.inverse_exact(x, y);
        let (sx, sy) = ((sx + 0.5).floor(), (sy + 0.5).floor());
        // a position that is not a number fails the first test
        sx >= 0.0
            && sy >= 0.0
            && sx < self.reader.width() as f64
            && sy < self.reader.height() as f64
            && !self.border.as_ref().is_some_and(|b| b.holds(sx as usize, sy as usize))
    }

    /// Which of this frame's pixels show a patch of sky that `other` shows too, its own empty border left out.
    fn shared_with(&self, other: &Field<'_>) -> Vec<bool> {
        let (w, h) = (self.reader.width(), self.reader.height());
        let mut shared = vec![false; w * h];
        shared.par_chunks_mut(w * CELL_PX).enumerate().for_each(|(band, rows)| {
            let y0 = band * CELL_PX;
            let y = y0 as f64 + ((rows.len() / w) as f64 - 1.0) / 2.0;
            for x0 in (0..w).step_by(CELL_PX) {
                let x1 = (x0 + CELL_PX).min(w);
                let (gx, gy) = self.map.forward_exact((x0 + x1 - 1) as f64 / 2.0, y);
                if other.shows(gx, gy) {
                    rows.chunks_exact_mut(w).for_each(|row| row[x0..x1].fill(true));
                }
            }
            if let Some(border) = &self.border {
                border.clear(y0, rows);
            }
        });
        shared
    }

    /// The location and scale of plane `p` over the pixels `shared` marks, by the statistic and in the unit of Measure;
    /// `None` where the area is too small for one, or flat.
    fn figures(&self, p: usize, shared: &[bool], est: ScaleEstimator) -> Result<Option<LocationScale>, IntegrationError> {
        if shared.iter().filter(|&&s| s).count() < MIN_STATS_RECT_PX * MIN_STATS_RECT_PX {
            return Ok(None);
        }
        let (domain, raw, _) = file_domain(self.path, &self.reader, None)?;
        let data: Cow<'_, [f32]> = match raw.as_ref().and_then(|r| raw_plane(r, p)) {
            Some(plane) => Cow::Borrowed(plane),
            None => Cow::Owned(self.reader.read_plane(p)?),
        };
        let sky = sm::sky_level(&data, self.reader.width(), self.reader.height(), Some(shared), &domain, est);
        let ls = LocationScale { location: sky.location as f32, scale: sky.scale as f32 };
        Ok((ls.location.is_finite() && ls.scale.is_finite() && ls.scale > 0.0).then_some(ls))
    }
}

/// The share of the area that `a` and `b` cover on the master (`width` x `height`) which both cover; `None` when neither
/// is on it.
fn shared_part(a: &Field<'_>, b: &Field<'_>, width: usize, height: usize) -> Option<f64> {
    let at = |k: usize, side: usize| (k as f64 + 0.5) * side as f64 / PROBES as f64 - 0.5;
    let (both, either) = (0..PROBES * PROBES)
        .into_par_iter()
        .map(|k| {
            let (x, y) = (at(k % PROBES, width), at(k / PROBES, height));
            let (a, b) = (a.shows(x, y), b.shows(x, y));
            (usize::from(a && b), usize::from(a || b))
        })
        .reduce(|| (0, 0), |s, t| (s.0 + t.0, s.1 + t.1));
    (either > 0).then(|| both as f64 / either as f64)
}

/// The figures of `frame` and of the reference over the area both show; `None` when it is to keep those of its
/// measurement.
fn of_frame(
    input: &GroupInput<'_>,
    reference: &Field<'_>,
    frame: &StackFrame,
) -> Result<Option<Vec<(LocationScale, LocationScale)>>, IntegrationError> {
    let field = Field::open(frame)?;
    let Some(share) = shared_part(reference, &field, input.width, input.height) else {
        return Ok(None);
    };
    if share >= MIN_REFERENCE_COVERAGE {
        return Ok(None);
    }
    let est = input.normalization.scale_estimator;
    let (of_reference, of_field) = (reference.shared_with(&field), field.shared_with(reference));
    let mut planes = Vec::with_capacity(input.channels);
    for p in 0..input.channels {
        let (r, f) = (reference.figures(p, &of_reference, est)?, field.figures(p, &of_field, est)?);
        let (Some(r), Some(f)) = (r, f) else {
            warn!(
                path = %frame.path.display(),
                frame_id = frame.frame_id,
                plane = p,
                shared = share,
                "normalization: the area shared with the reference is too small to read; the whole field's figures stand"
            );
            return Ok(None);
        };
        debug!(
            path = %frame.path.display(),
            frame_id = frame.frame_id,
            plane = p,
            shared = share,
            location = f.location,
            scale = f.scale,
            reference_location = r.location,
            reference_scale = r.scale,
            "normalization: frame and reference read over the area they share"
        );
        planes.push((r, f));
    }
    Ok(Some(planes))
}

/// The figures the frames `frame_indices` of the group are normalized by where their own field is not the reference's
/// (module docs). A frame whose file cannot be read here keeps the figures of its measurement, with a warning: its
/// registered copy may still be there to stack. Runs on `pool`.
pub(crate) fn common_areas(
    input: &GroupInput<'_>,
    frame_indices: &[usize],
    output_mode: OutputNormalization,
    rejection_mode: RejectionNormalization,
    pool: &Arc<rayon::ThreadPool>,
    cancel: &AtomicBool,
) -> Result<CommonAreas, IntegrationError> {
    let mut areas: CommonAreas = vec![None; input.frames.len()];
    if output_mode == OutputNormalization::None && rejection_mode == RejectionNormalization::None {
        return Ok(areas);
    }
    let unread = |frame: &StackFrame, e: IntegrationError| {
        warn!(
            path = %frame.path.display(),
            frame_id = frame.frame_id,
            error = %e,
            "normalization: the frame could not be read; the whole field's figures stand"
        );
    };
    let reference = match Field::open(&input.frames[input.reference]) {
        Ok(field) => field,
        Err(e) => {
            unread(&input.frames[input.reference], e);
            return Ok(areas);
        }
    };
    for &i in frame_indices.iter().filter(|&&i| i != input.reference) {
        if cancel.load(Ordering::Relaxed) {
            return Err(IntegrationError::Cancelled);
        }
        match pool.install(|| of_frame(input, &reference, &input.frames[i])) {
            Ok(planes) => areas[i] = planes,
            Err(e) => unread(&input.frames[i], e),
        }
    }
    let partial = areas.iter().flatten().count();
    if partial > 0 {
        info!(count = partial, of = frame_indices.len(), "normalization: frames read over the area they share with the reference");
    }
    Ok(areas)
}
