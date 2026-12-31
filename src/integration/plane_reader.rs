//! Positional reads of a row window of ONE plane of ONE uncompressed FITS
//! file — the reader behind lazy registration, measurement and drizzle,
//! which all read calibrated frames (1 plane mono, 3 planes debayered OSC)
//! one frame at a time. The layout, the positional reads and the decode are
//! `astroimage::stored`'s, as the banded reader's are.

use std::borrow::Cow;
use std::path::Path;

use astroimage::star_measure::domain::covered_pixels;
use astroimage::stored::{Reader, SampleKind};

use super::IntegrationError;

/// A reader of rows of one plane of one uncompressed FITS file: a mono frame has 1 plane, a debayered color frame 3.
pub struct PlaneReader {
    reader: Reader,
}

impl PlaneReader {
    /// Opens `path` and reads its header; fails with [`IntegrationError::BadInput`] when it is not an uncompressed
    /// 1- or 3-plane FITS image.
    pub fn open(path: &Path) -> Result<PlaneReader, IntegrationError> {
        let reader = Reader::open(path).ok_or_else(|| {
            IntegrationError::BadInput(format!(
                "{}: not an uncompressed 1- or 3-plane FITS image",
                path.display()
            ))
        })?;
        Ok(PlaneReader { reader })
    }

    /// Image width, in pixels.
    pub fn width(&self) -> usize {
        self.reader.layout().width
    }
    /// Image height, in pixels.
    pub fn height(&self) -> usize {
        self.reader.layout().height
    }
    /// Number of planes: 1 for a mono frame, 3 for a color one.
    pub fn channels(&self) -> usize {
        self.reader.layout().planes
    }
    /// How the stored samples decode to physical values.
    pub fn kind(&self) -> SampleKind {
        self.reader.layout().kind
    }

    /// Rows `[y0, y0 + rows)` of `plane`, decoded into `dst` (len `rows × width`).
    /// Allocates a fresh byte buffer per call; a loop over many bands should
    /// use [`PlaneReader::read_rows_with_scratch`].
    pub fn read_rows(
        &self,
        plane: usize,
        y0: usize,
        rows: usize,
        dst: &mut [f32],
    ) -> Result<(), IntegrationError> {
        let mut scratch = Vec::new();
        self.read_rows_with_scratch(plane, y0, rows, dst, &mut scratch)
    }

    /// Same as [`PlaneReader::read_rows`], reusing `scratch` for the raw
    /// bytes (grown as needed, never shrunk; untouched when `rows == 0`).
    pub fn read_rows_with_scratch(
        &self,
        plane: usize,
        y0: usize,
        rows: usize,
        dst: &mut [f32],
        scratch: &mut Vec<u8>,
    ) -> Result<(), IntegrationError> {
        if plane >= self.channels() {
            return Err(IntegrationError::BadInput(format!(
                "plane {plane} of a {}-plane image",
                self.channels()
            )));
        }
        if y0 + rows > self.height() {
            return Err(IntegrationError::BadInput(format!(
                "rows {y0}+{rows} beyond height {}",
                self.height()
            )));
        }
        if dst.len() != rows * self.width() {
            return Err(IntegrationError::BadInput(format!(
                "destination holds {} samples, {} rows need {}",
                dst.len(),
                rows,
                rows * self.width()
            )));
        }
        if rows == 0 {
            return Ok(());
        }
        let kind = self.kind();
        let need = rows * self.width() * kind.bytes_per_sample();
        if scratch.len() < need {
            scratch.resize(need, 0);
        }
        self.reader.read_rows(plane, y0, &mut scratch[..need])?;
        kind.decode_run(&scratch[..need], 0, dst);
        Ok(())
    }

    /// Reads and decodes one whole plane, `width * height` samples, row-major, in the file's physical unit; `plane`
    /// must be below [`PlaneReader::channels`].
    pub fn read_plane(&self, plane: usize) -> Result<Vec<f32>, IntegrationError> {
        let mut out = vec![0f32; self.width() * self.height()];
        self.read_rows(plane, 0, self.height(), &mut out)?;
        Ok(out)
    }
}

/// How far apart the rows are that are looked at for the start of an empty border: a side of one is 64 pixels or longer
/// ([`covered_pixels`]), so one of these rows meets it.
const BORDER_LOOK_ROWS: usize = 64;

/// A run of zeros is a side of a border, not a clipped sky, when chance gives one like it at fewer places than this: the
/// bound behind the 64 pixels [`covered_pixels`] asks of an edge.
const BORDER_CHANCE: f64 = 1e-6;

/// The empty border of a light that another program aligned: the exact zeros it wrote where its image has no pixel. They
/// are no data. Resampled as if they were, they are mixed into the sky beside them, and the master gets a dark line along
/// the outline of the frame.
///
/// The candidates are those of [`covered_pixels`], the rule Measure reads such a light with: the zeros that a straight line
/// joins to an edge. Where the image itself holds zeros (a sky without a pedestal, clipped at 0), such a line runs on into
/// it for a few pixels. A border is solid, so a line counts only as deep as its neighbours along the edge do too: as
/// many of them side by side as chance does not give, `p^n` under [`BORDER_CHANCE`] for the share `p` of the image's own
/// pixels that are 0. An image without a zero of its own has `n = 1`: its border is the candidates.
///
/// Kept as the runs of empty columns of each row: a frame has two of them at most, but for a bent outline.
pub struct EmptyBorder {
    width: usize,
    rows: Vec<Vec<(u32, u32)>>,
}

impl EmptyBorder {
    /// The empty border of `reader`'s image; `None` when the image fills its canvas, which is told from a look at the
    /// edges (one row in 64).
    pub fn of(reader: &PlaneReader) -> Result<Option<EmptyBorder>, IntegrationError> {
        let (w, h) = (reader.width(), reader.height());
        if w == 0 || h == 0 || !Self::may_have_one(reader, w, h)? {
            return Ok(None);
        }
        let mut zero = vec![true; w * h];
        let covered = covered_pixels(reader.channels(), w, h, |p| {
            let plane = reader.read_plane(p)?;
            zero.iter_mut().zip(&plane).for_each(|(z, v)| *z &= *v == 0.0);
            Ok::<_, IntegrationError>(Cow::Owned(plane))
        })?;
        let covered = covered.map(|c| {
            let image = c.iter().filter(|&&c| c).count();
            let own_zeros = c.iter().zip(&zero).filter(|(&c, &z)| c && z).count();
            solid_border(c, w, h, own_zeros as f64 / image as f64)
        });
        let covered = covered.filter(|c| c.contains(&false));
        let empty_runs = |row: &[bool]| {
            let (mut runs, mut x) = (Vec::new(), 0);
            while x < w {
                let empty = row[x..].iter().take_while(|&&c| !c).count();
                if empty > 0 {
                    runs.push((x as u32, (x + empty) as u32));
                }
                x += empty;
                x += row[x..].iter().take_while(|&&c| c).count();
            }
            runs
        };
        Ok(covered.map(|c| EmptyBorder { width: w, rows: c.chunks_exact(w).map(empty_runs).collect() }))
    }

    /// Whether an edge of plane 0 holds a zero where a side of a border would: anywhere on the first and the last row, or at
    /// either end of a row in 64.
    fn may_have_one(reader: &PlaneReader, w: usize, h: usize) -> Result<bool, IntegrationError> {
        let (mut row, mut scratch) = (vec![0f32; w], Vec::new());
        for y in (0..h).step_by(BORDER_LOOK_ROWS).chain([h - 1]) {
            reader.read_rows_with_scratch(0, y, 1, &mut row, &mut scratch)?;
            let edge_row = y == 0 || y == h - 1;
            if row[0] == 0.0 || row[w - 1] == 0.0 || (edge_row && row.contains(&0.0)) {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// Marks the border's pixels as no data (NaN) in `rows`, whole rows of any plane of the image from row `y0` on.
    pub fn blank(&self, y0: usize, rows: &mut [f32]) {
        for (row, runs) in rows.chunks_exact_mut(self.width).zip(&self.rows[y0..]) {
            for &(from, to) in runs {
                row[from as usize..to as usize].fill(f32::NAN);
            }
        }
    }

    /// Whether pixel (`x`, `y`) of the image is in the border.
    pub fn holds(&self, x: usize, y: usize) -> bool {
        self.rows[y].iter().any(|&(from, to)| (from as usize..to as usize).contains(&x))
    }
}

/// `covered` (`false` = a candidate for the border) with only the solid part of the candidates left out, for an image of
/// which the share `p` is 0 ([`EmptyBorder`]).
fn solid_border(covered: Vec<bool>, w: usize, h: usize, p: f64) -> Vec<bool> {
    if p <= 0.0 {
        return covered;
    }
    let side_by_side = (BORDER_CHANCE.ln() / p.ln()).ceil().max(1.0) as usize;
    let mut solid = vec![true; covered.len()];
    // each edge: its first pixel, the step along it, the step inwards, its length and the canvas' depth behind it
    let (row, last) = (w as isize, w * h - 1);
    let edges = [(0, 1, row, w, h), (last, -1, -row, w, h), (0, row, 1, h, w), (last, -row, -1, h, w)];
    for (first, along, inwards, length, depth) in edges {
        let at = |k: usize, d: usize| (first as isize + k as isize * along + d as isize * inwards) as usize;
        let lines: Vec<usize> = (0..length).map(|k| (0..depth).take_while(|&d| !covered[at(k, d)]).count()).collect();
        // the depth a stretch of the edge has from end to end, and for each line the deepest stretch it is in
        let mut deep = vec![0; length];
        for (from, stretch) in lines.windows(side_by_side.min(length)).enumerate() {
            let all = stretch.iter().copied().min().unwrap_or(0);
            if all > 0 {
                deep[from..from + stretch.len()].iter_mut().for_each(|d| *d = all.max(*d));
            }
        }
        for (k, &deep) in deep.iter().enumerate() {
            (0..deep).for_each(|d| solid[at(k, d)] = false);
        }
    }
    solid
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fits_writer::write_fits_f32;
    use crate::integration::banded::BandSource;
    use std::io::Write;

    fn f32_fixture(
        dir: &std::path::Path,
        name: &str,
        w: usize,
        h: usize,
        channels: usize,
    ) -> (std::path::PathBuf, Vec<f32>) {
        let data: Vec<f32> = (0..w * h * channels)
            .map(|i| i as f32 * 0.5 - 7.0)
            .collect();
        let p = dir.join(name);
        write_fits_f32(&p, w, h, channels, &data, &[]).unwrap();
        (p, data)
    }

    /// Minimal BITPIX=16 writer (unsigned convention BZERO=32768).
    fn u16_fixture(
        dir: &std::path::Path,
        name: &str,
        w: usize,
        h: usize,
    ) -> (std::path::PathBuf, Vec<u16>) {
        let p = dir.join(name);
        let mut header = Vec::new();
        for line in [
            format!("{:<80}", "SIMPLE  =                    T"),
            format!("{:<80}", "BITPIX  =                   16"),
            format!("{:<80}", "NAXIS   =                    2"),
            format!("{:<80}", format!("NAXIS1  = {:>20}", w)),
            format!("{:<80}", format!("NAXIS2  = {:>20}", h)),
            format!("{:<80}", "BZERO   =              32768.0"),
            format!("{:<80}", "BSCALE  =                  1.0"),
            format!("{:<80}", "END"),
        ] {
            header.extend_from_slice(line.as_bytes());
        }
        header.resize(2880, b' ');
        let vals: Vec<u16> = (0..w * h).map(|i| (1000 + i * 3) as u16).collect();
        let mut f = std::fs::File::create(&p).unwrap();
        f.write_all(&header).unwrap();
        let mut data = Vec::with_capacity(w * h * 2);
        for &v in &vals {
            let raw = (v as i32 - 32768) as i16;
            data.extend_from_slice(&raw.to_be_bytes());
        }
        let pad = (2880 - data.len() % 2880) % 2880;
        data.extend(std::iter::repeat(0u8).take(pad));
        f.write_all(&data).unwrap();
        (p, vals)
    }

    #[test]
    fn reads_rows_of_a_single_plane_file() {
        let dir = tempfile::tempdir().unwrap();
        let (p, data) = f32_fixture(dir.path(), "mono.fits", 9, 7, 1);
        let r = PlaneReader::open(&p).unwrap();
        assert_eq!((r.width(), r.height(), r.channels()), (9, 7, 1));
        let mut dst = vec![0f32; 3 * 9];
        r.read_rows(0, 2, 3, &mut dst).unwrap();
        assert_eq!(&dst[..], &data[2 * 9..5 * 9]);
        assert_eq!(r.read_plane(0).unwrap(), data);
    }

    #[test]
    fn reads_the_third_plane_of_an_rgb_file() {
        let dir = tempfile::tempdir().unwrap();
        let (p, data) = f32_fixture(dir.path(), "rgb.fits", 6, 5, 3);
        let r = PlaneReader::open(&p).unwrap();
        assert_eq!(r.channels(), 3);
        let mut dst = vec![0f32; 2 * 6];
        r.read_rows(2, 3, 2, &mut dst).unwrap();
        let plane = 2 * 6 * 5;
        assert_eq!(&dst[..], &data[plane + 3 * 6..plane + 5 * 6]);
    }

    #[test]
    fn decodes_bzero_scaled_sixteen_bit_data() {
        let dir = tempfile::tempdir().unwrap();
        let (p, vals) = u16_fixture(dir.path(), "u16.fits", 5, 4);
        let r = PlaneReader::open(&p).unwrap();
        let got = r.read_plane(0).unwrap();
        for (g, v) in got.iter().zip(vals.iter()) {
            assert_eq!(*g, *v as f32);
        }
    }

    #[test]
    fn out_of_range_requests_are_rejected() {
        let dir = tempfile::tempdir().unwrap();
        let (p, _) = f32_fixture(dir.path(), "mono.fits", 4, 4, 1);
        let r = PlaneReader::open(&p).unwrap();
        let mut dst = vec![0f32; 4];
        assert!(matches!(
            r.read_rows(1, 0, 1, &mut dst),
            Err(IntegrationError::BadInput(_))
        ));
        assert!(matches!(
            r.read_rows(0, 3, 2, &mut dst),
            Err(IntegrationError::BadInput(_))
        ));
        let mut short = vec![0f32; 3];
        assert!(matches!(
            r.read_rows(0, 0, 1, &mut short),
            Err(IntegrationError::BadInput(_))
        ));
    }

    #[test]
    fn a_three_plane_file_still_takes_the_band_source_spill_error() {
        // `BandSource` must keep refusing multi-plane frames exactly as
        // before this task — through the spill path's 1-channel message.
        let dir = tempfile::tempdir().unwrap();
        let (p, _) = f32_fixture(dir.path(), "rgb.fits", 6, 5, 3);
        let err = BandSource::open(&[p], dir.path(), 1)
            .err()
            .expect("must be rejected");
        assert!(format!("{err}").contains("1-channel"), "{err}");
    }

    #[test]
    fn probe_bitpix_still_answers_none_for_a_three_plane_file() {
        let dir = tempfile::tempdir().unwrap();
        let (p, _) = f32_fixture(dir.path(), "rgb.fits", 6, 5, 3);
        assert_eq!(crate::integration::banded::probe_bitpix(&p), None);
        let (m, _) = f32_fixture(dir.path(), "mono.fits", 6, 5, 1);
        assert_eq!(crate::integration::banded::probe_bitpix(&m), Some(-32));
    }

    #[test]
    fn zero_rows_is_ok_and_touches_nothing() {
        let dir = tempfile::tempdir().unwrap();
        let (p, _) = f32_fixture(dir.path(), "mono.fits", 4, 4, 1);
        let r = PlaneReader::open(&p).unwrap();
        let mut dst: [f32; 0] = [];
        r.read_rows(0, 2, 0, &mut dst).unwrap();
        let mut scratch = vec![7u8; 3];
        r.read_rows_with_scratch(0, 4, 0, &mut dst, &mut scratch).unwrap();
        assert_eq!(scratch, vec![7u8; 3], "zero rows must not touch the scratch buffer");
    }

    #[test]
    fn a_non_fits_file_is_bad_input() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("notes.txt");
        std::fs::write(&p, b"hello, not a fits file").unwrap();
        assert!(matches!(
            PlaneReader::open(&p),
            Err(IntegrationError::BadInput(_))
        ));
    }

    #[test]
    fn read_plane_returns_the_middle_plane_of_an_rgb_file() {
        let dir = tempfile::tempdir().unwrap();
        let (p, data) = f32_fixture(dir.path(), "rgb.fits", 6, 5, 3);
        let r = PlaneReader::open(&p).unwrap();
        assert_eq!(r.read_plane(1).unwrap(), data[30..60].to_vec());
    }

    #[test]
    fn scratch_reuse_matches_fresh_reads() {
        let dir = tempfile::tempdir().unwrap();
        let (p, data) = f32_fixture(dir.path(), "mono.fits", 9, 7, 1);
        let r = PlaneReader::open(&p).unwrap();
        let mut scratch = Vec::new();
        let mut a = vec![0f32; 2 * 9];
        r.read_rows_with_scratch(0, 1, 2, &mut a, &mut scratch).unwrap();
        assert_eq!(&a[..], &data[9..27]);
        let mut b = vec![0f32; 4 * 9];
        r.read_rows_with_scratch(0, 3, 4, &mut b, &mut scratch).unwrap();
        assert_eq!(&b[..], &data[27..63]);
        assert!(scratch.len() >= 4 * 9 * 4, "scratch grows to the largest read");
    }

    /// The empty border is the zeros joined to an edge in every plane: a zero inside the image, a clipped sky on the edge
    /// and a colour that is 0 at the edge are data (`covered_pixels`' own rule; here, that the reader finds the same).
    #[test]
    fn the_empty_border_is_found_from_the_file_and_marks_its_pixels_only() {
        let dir = tempfile::tempdir().unwrap();
        let (w, h) = (200usize, 150usize);
        let write = |name: &str, planes: &[Vec<f32>]| {
            let path = dir.path().join(name);
            write_fits_f32(&path, w, h, planes.len(), &planes.concat(), &[]).unwrap();
            PlaneReader::open(&path).unwrap()
        };
        // a slanted left side (12 to 27 columns), 9 rows at the bottom, a hole of zeros inside, single zeros on two edges
        let empty = |k: usize| k % w < 12 + (k / w) / 10 || k / w >= h - 9;
        let hole = |k: usize| (80..100).contains(&(k % w)) && (60..70).contains(&(k / w));
        let zero_at = [100, 199 + 40 * w];
        let mut image: Vec<f32> = (0..w * h).map(|k| if empty(k) || hole(k) { 0.0 } else { 0.1 }).collect();
        zero_at.iter().for_each(|&k| image[k] = 0.0);
        let full: Vec<f32> = (0..w * h).map(|k| if hole(k) || zero_at.contains(&k) { 0.0 } else { 0.1 }).collect();

        let border = EmptyBorder::of(&write("moved.fits", &[image.clone()])).unwrap().expect("a border");
        for (y0, rows) in [(0, h), (37, 60), (h - 12, 12)] {
            let mut band = image[y0 * w..(y0 + rows) * w].to_vec();
            border.blank(y0, &mut band);
            for (i, v) in band.iter().enumerate() {
                let k = y0 * w + i;
                assert_eq!(v.is_nan(), empty(k), "pixel {k}");
                assert_eq!(border.holds(k % w, k / w), empty(k), "holds at pixel {k}");
                assert!(v.is_nan() || *v == image[k]);
            }
        }
        assert!(EmptyBorder::of(&write("full.fits", &[full.clone()])).unwrap().is_none(), "zeros of the image are no border");
        assert!(EmptyBorder::of(&write("red.fits", &[image.clone(), full.clone(), full])).unwrap().is_none(), "one colour is 0");
        assert!(EmptyBorder::of(&write("rgb.fits", &[image.clone(), image.clone(), image])).unwrap().is_some());
    }

    /// Athenaeum issue #175: a sky without a pedestal, 70 % of it clipped at 0. Beside a dead column, or a border one
    /// column wide, the column alone is no data, and the zeros of the sky stay. A slanted border there is found whole.
    #[test]
    fn a_clipped_sky_beside_an_edge_of_zeros_is_no_border() {
        use crate::geometry::ransac::SplitMix64;
        let dir = tempfile::tempdir().unwrap();
        let (w, h) = (400usize, 2000usize);
        let mut rng = SplitMix64(175);
        let sky: Vec<f32> = (0..w * h).map(|_| if rng.next_f64() < 0.7 { 0.0 } else { 0.001 }).collect();
        let marked = |name: &str, empty: &dyn Fn(usize) -> bool| -> Vec<bool> {
            let path = dir.path().join(name);
            let mut image: Vec<f32> = sky.iter().enumerate().map(|(k, &v)| if empty(k) { 0.0 } else { v }).collect();
            write_fits_f32(&path, w, h, 1, &image, &[]).unwrap();
            if let Some(border) = EmptyBorder::of(&PlaneReader::open(&path).unwrap()).unwrap() {
                border.blank(0, &mut image);
            }
            image.iter().map(|v| v.is_nan()).collect()
        };
        assert!(!marked("sky.fits", &|_| false).contains(&true), "a clipped sky has no border");
        let column = |k: usize| k % w == 0;
        for (k, m) in marked("column.fits", &column).into_iter().enumerate() {
            assert_eq!(m, column(k), "pixel {} of row {}", k % w, k / w);
        }
        // a frame turned by 1.1 degrees: 2 to 42 columns
        let slanted = |k: usize| k % w < 2 + (k / w) / 50;
        let found = marked("slanted.fits", &slanted);
        let (mut missed, mut sky_taken) = (0, 0);
        for (k, &m) in found.iter().enumerate() {
            missed += usize::from(slanted(k) && !m);
            sky_taken += usize::from(!slanted(k) && m);
        }
        // the tip at the corner is shorter than chance allows: 39 rows of a slant of 1 in 50
        assert!(missed <= 39 * 39 / 50, "{missed} pixels of the border stay");
        // each of the 40 steps runs on for the 0.7 / 0.3 pixels chance gives; every single line of the 2 000 would
        assert!(sky_taken < 2 * 40 * 7 / 3, "{sky_taken} pixels of the sky go");
    }
}
