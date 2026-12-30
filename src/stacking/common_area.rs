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
//! A pixel is part of that area when it holds data and so does the pixel of the other frame that lies on the same patch of
//! sky, each judged at its own centre. Both sides are then one patch of sky to half a pixel; a coarser cut would leave
//! each frame another strip of a sloping sky, and the pair an offset. No data is what lies outside a frame, its empty border and a
//! sample that is not a number.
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
/// The distance, px, of the points at which the map from one frame to the other is evaluated; it is linear between them, to
/// far under a hundredth of a pixel, as the displacement grids of [`PixelMap`] are at twice the distance.
const MAP_STEP_PX: usize = 16;

/// One frame's file, opened, and where it lies on the master.
struct Field<'a> {
    path: &'a Path,
    map: &'a PixelMap,
    reader: PlaneReader,
    border: Option<EmptyBorder>,
    /// At which of the [`PROBES`] x [`PROBES`] probes of the master it has data.
    shows: Vec<bool>,
}

impl<'a> Field<'a> {
    /// The frame at `path`, which `map` lays on a master of `width` x `height`.
    fn open(path: &'a Path, map: &'a PixelMap, (width, height): (usize, usize)) -> Result<Field<'a>, IntegrationError> {
        let reader = PlaneReader::open(path)?;
        let border = EmptyBorder::of(&reader)?;
        let mut field = Field { path, map, reader, border, shows: Vec::new() };
        let at = |k: usize, side: usize| (k as f64 + 0.5) * side as f64 / PROBES as f64 - 0.5;
        let probes: Vec<Option<usize>> = (0..PROBES * PROBES)
            .into_par_iter()
            .map(|k| {
                let (x, y) = map.inverse_exact(at(k % PROBES, width), at(k / PROBES, height));
                let pixel = field.pixel_at(x, y)?;
                let w = field.reader.width();
                (!field.border.as_ref().is_some_and(|b| b.holds(pixel % w, pixel / w))).then_some(pixel)
            })
            .collect();
        field.shows = field.with_data(&probes)?;
        Ok(field)
    }

    /// The pixel that holds the point (`x`, `y`) of this frame.
    fn pixel_at(&self, x: f64, y: f64) -> Option<usize> {
        let (x, y) = ((x + 0.5).floor(), (y + 0.5).floor());
        let (w, h) = (self.reader.width(), self.reader.height());
        // a position that is not a number fails the first test
        (x >= 0.0 && y >= 0.0 && x < w as f64 && y < h as f64).then(|| y as usize * w + x as usize)
    }

    /// Which of `pixels` hold a number in every plane. A look at [`PROBES`] rows tells a frame without a gap, as nearly all
    /// are, from one whose rows have to be read one by one.
    fn with_data(&self, pixels: &[Option<usize>]) -> Result<Vec<bool>, IntegrationError> {
        let (w, h) = (self.reader.width(), self.reader.height());
        let mut data: Vec<bool> = pixels.iter().map(Option::is_some).collect();
        let (mut row, mut scratch) = (vec![0f32; w], Vec::new());
        for p in 0..self.reader.channels() {
            let mut gaps = false;
            for k in 0..PROBES {
                self.reader.read_rows_with_scratch(p, (2 * k + 1) * h / (2 * PROBES), 1, &mut row, &mut scratch)?;
                gaps |= row.iter().any(|v| !v.is_finite());
            }
            if !gaps {
                continue;
            }
            let mut by_row: Vec<(usize, usize)> = pixels.iter().enumerate().filter_map(|(k, &pixel)| Some((pixel?, k))).collect();
            by_row.sort_unstable();
            let mut held = None;
            for (pixel, k) in by_row {
                if held != Some(pixel / w) {
                    self.reader.read_rows_with_scratch(p, pixel / w, 1, &mut row, &mut scratch)?;
                    held = Some(pixel / w);
                }
                data[k] &= row[pixel % w].is_finite();
            }
        }
        Ok(data)
    }

    /// Plane `p` in Measure's unit, its empty border no data (NaN), and the domain Measure reads it in.
    fn plane(&self, p: usize) -> Result<(Vec<f32>, sm::Domain), IntegrationError> {
        let (domain, raw, _) = file_domain(self.path, &self.reader, None)?;
        let mut data = match raw.as_ref().and_then(|r| raw_plane(r, p)) {
            Some(plane) => plane.to_vec(),
            None => self.reader.read_plane(p)?,
        };
        if let Some(border) = &self.border {
            border.blank(0, &mut data);
        }
        Ok((data, domain))
    }

    /// Which pixels of this frame's plane `own` hold data where the plane `others` of `other` does too.
    fn shared_with(&self, own: &[f32], other: &Field<'_>, others: &[f32]) -> Vec<bool> {
        let (w, h) = (self.reader.width(), self.reader.height());
        let columns = w.div_ceil(MAP_STEP_PX) + 1;
        let across: Vec<(f64, f64)> = (0..columns * (h.div_ceil(MAP_STEP_PX) + 1))
            .into_par_iter()
            .map(|k| {
                let (x, y) = self.map.forward_exact((k % columns * MAP_STEP_PX) as f64, (k / columns * MAP_STEP_PX) as f64);
                other.map.inverse_exact(x, y)
            })
            .collect();
        let between = |a: (f64, f64), b: (f64, f64), t: f64| (a.0 + (b.0 - a.0) * t, a.1 + (b.1 - a.1) * t);
        let part = |at: usize| (at % MAP_STEP_PX) as f64 / MAP_STEP_PX as f64;
        let mut shared = vec![false; w * h];
        shared.par_chunks_mut(w).zip(own.par_chunks(w)).enumerate().for_each(|(y, (row, own))| {
            let above = &across[y / MAP_STEP_PX * columns..][..columns];
            let below = &across[(y / MAP_STEP_PX + 1) * columns..][..columns];
            let ends: Vec<(f64, f64)> = above.iter().zip(below).map(|(&a, &b)| between(a, b, part(y))).collect();
            for (x, (shared, own)) in row.iter_mut().zip(own).enumerate() {
                let i = x / MAP_STEP_PX;
                let (ox, oy) = between(ends[i], ends[i + 1], part(x));
                *shared = own.is_finite() && other.pixel_at(ox, oy).is_some_and(|k| others[k].is_finite());
            }
        });
        shared
    }

    /// The location and scale of `data`, a plane of this frame, over the pixels `shared` marks, by the statistic of Measure;
    /// `None` where the area is too small for one, or flat.
    fn figures(&self, data: &[f32], domain: &sm::Domain, shared: &[bool], est: ScaleEstimator) -> Option<LocationScale> {
        if shared.iter().filter(|&&s| s).count() < MIN_STATS_RECT_PX * MIN_STATS_RECT_PX {
            return None;
        }
        let sky = sm::sky_level(data, self.reader.width(), self.reader.height(), Some(shared), domain, est);
        let ls = LocationScale { location: sky.location as f32, scale: sky.scale as f32 };
        (ls.location.is_finite() && ls.scale.is_finite() && ls.scale > 0.0).then_some(ls)
    }
}

/// The share of the area that `a` and `b` cover on the master which both cover; `None` when neither is on it.
fn shared_part(a: &Field<'_>, b: &Field<'_>) -> Option<f64> {
    let count = |f: fn(bool, bool) -> bool| a.shows.iter().zip(&b.shows).filter(|(&a, &b)| f(a, b)).count();
    let (both, either) = (count(|a, b| a && b), count(|a, b| a || b));
    (either > 0).then(|| both as f64 / either as f64)
}

/// The figures of plane `p` of `reference` and of `field` over the area both show, in that order; `None` when it is too small,
/// or one of them is flat there.
fn over_shared(
    reference: &Field<'_>,
    field: &Field<'_>,
    p: usize,
    est: ScaleEstimator,
) -> Result<Option<(LocationScale, LocationScale)>, IntegrationError> {
    let ((r, r_domain), (f, f_domain)) = (reference.plane(p)?, field.plane(p)?);
    let of_reference = reference.figures(&r, &r_domain, &reference.shared_with(&r, field, &f), est);
    let of_field = field.figures(&f, &f_domain, &field.shared_with(&f, reference, &r), est);
    Ok(of_reference.zip(of_field))
}

/// The figures of `frame` and of the reference over the area both show; `None` when it is to keep those of its
/// measurement.
fn of_frame(
    input: &GroupInput<'_>,
    reference: &Field<'_>,
    frame: &StackFrame,
) -> Result<Option<Vec<(LocationScale, LocationScale)>>, IntegrationError> {
    let field = Field::open(&frame.path, &frame.map, (input.width, input.height))?;
    let Some(share) = shared_part(reference, &field) else {
        return Ok(None);
    };
    if share >= MIN_REFERENCE_COVERAGE {
        return Ok(None);
    }
    let mut planes = Vec::with_capacity(input.channels);
    for p in 0..input.channels {
        let Some((r, f)) = over_shared(reference, &field, p, input.normalization.scale_estimator)? else {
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
    let base = &input.frames[input.reference];
    let reference = match pool.install(|| Field::open(&base.path, &base.map, (input.width, input.height))) {
        Ok(field) => field,
        Err(e) => {
            unread(base, e);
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fits_writer::write_fits_f32;
    use crate::geometry::{Linear, LinearKind};
    use crate::test_support::add_noise;

    const SIDE: usize = 512;
    const NOISE: f32 = 0.0005;

    fn shifted(dx: f64) -> PixelMap {
        PixelMap::linear(Linear { kind: LinearKind::Similarity, m: [[1.0, 0.0, dx], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]] }).unwrap()
    }

    /// A frame of `width` x [`SIDE`] px whose pixel in column `x` holds `value(x)` and noise.
    fn shot(dir: &Path, name: &str, width: usize, value: impl Fn(usize) -> f32) -> std::path::PathBuf {
        let mut data = vec![0f32; width * SIDE];
        add_noise(&mut data, NOISE, name.bytes().map(u64::from).sum());
        data.iter_mut().enumerate().for_each(|(k, v)| *v += value(k % width));
        let path = dir.join(name);
        write_fits_f32(&path, width, SIDE, 1, &data, &[]).unwrap();
        path
    }

    fn whole_minus(reference: &Field<'_>, field: &Field<'_>) -> f32 {
        let (r, f) = over_shared(reference, field, 0, ScaleEstimator::Bwmv).unwrap().expect("figures");
        r.location - f.location
    }

    /// The drift of a night, 20 px, over a sky that slopes. The two frames show the same sky, so the pair has no offset; each
    /// side is cut to it at the pixel. Cut in squares of 16 px, the two strips lay 4 px apart, and the pair had 4 px of slope.
    #[test]
    fn a_drift_over_a_sloping_sky_gives_no_offset() {
        let dir = tempfile::tempdir().unwrap();
        let slope = 1e-4f32;
        let paths = [shot(dir.path(), "first.fits", SIDE, |x| 0.02 + slope * x as f32), shot(dir.path(), "drifted.fits", SIDE, |x| 0.02 + slope * (x + 20) as f32)];
        let maps = [shifted(0.0), shifted(20.0)];
        let [first, drifted] = [0, 1].map(|i| Field::open(&paths[i], &maps[i], (SIDE, SIDE)).unwrap());
        assert!(shared_part(&first, &drifted).unwrap() < MIN_REFERENCE_COVERAGE, "premise: the drift is read again");
        let (a, b) = (first.plane(0).unwrap().0, drifted.plane(0).unwrap().0);
        for (k, s) in first.shared_with(&a, &drifted, &b).into_iter().enumerate() {
            assert_eq!(s, k % SIDE >= 20, "column {} of the first frame", k % SIDE);
        }
        for (k, s) in drifted.shared_with(&b, &first, &a).into_iter().enumerate() {
            assert_eq!(s, k % SIDE < SIDE - 20, "column {} of the drifted frame", k % SIDE);
        }
        let offset = whole_minus(&first, &drifted);
        assert!(offset.abs() < 0.5 * slope, "{:.2} px of slope", offset / slope);
    }

    /// A sample that is not a number is no data on either side: a nebula the reference has no pixel for is not read in the
    /// frame, and a frame that holds NaN where another writes zeros does not pass for one that covers the field.
    #[test]
    fn a_pixel_without_a_number_is_outside_the_shared_area() {
        let dir = tempfile::tempdir().unwrap();
        let sky = |x: usize| if (50..150).contains(&x) { 0.05 } else { 0.02 };
        let gap = shot(dir.path(), "gap.fits", SIDE, |x| if x < 150 { f32::NAN } else { sky(x) });
        let full = shot(dir.path(), "full.fits", SIDE, sky);
        let small = shot(dir.path(), "small.fits", 160, |x| sky(x + 50));
        let (still, aside) = (shifted(0.0), shifted(50.0));
        let open = |path, map| Field::open(path, map, (SIDE, SIDE)).unwrap();
        let (gap, full, small) = (open(&gap, &still), open(&full, &still), open(&small, &aside));
        for (reference, field) in [(&gap, &small), (&small, &gap), (&gap, &full), (&full, &gap)] {
            let offset = whole_minus(reference, field);
            assert!(offset.abs() < 0.3 * NOISE, "{offset:.2e}");
        }
        let share = shared_part(&full, &gap).unwrap();
        assert!((share - (SIDE - 150) as f64 / SIDE as f64).abs() < 0.03, "{share}");
    }
}
