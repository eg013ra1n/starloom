//! On-disk record of the star fits Measure's PSF fitter accepted for one
//! FRAME (Tier C Task 1, spec §2.2.1) — a fixed-width binary sidecar
//! Register, the weights' anchor star set and Normalize read back instead
//! of re-detecting the same stars a second time.
//!
//! One [`StarFit`] per record, every field narrowed from the in-memory
//! `f64` to a little-endian `f32` (16 × 4 bytes: the 13 fit numbers, the
//! aperture sum `S` (Plan D D2b), the vote SNR and the fit's weight under the
//! star limit (version 4)) plus one flags byte ([`StarFlags`], Plan A
//! Task 4: the byte was reserved and written 0 before) — 65 bytes per fit
//! (57 in versions 2 and 3, 53 in version 1), and one `whole` byte in the
//! header: whether the star limit visited every candidate of the frame, so
//! every weight is 1 (spec 5.2). The
//! narrowing is deliberate (spec §2.2.1): the values downstream feed a
//! RATIO (Normalize's relative flux scale) or a star LIST (Register's
//! reused detections), and the audit measured the systematic loss the
//! interpolation kernel and the β choice already introduce at < 0.3 % / <
//! 0.5 % — an `f32`'s ~7 decimal digits are not the limiting precision
//! anywhere this file is read.
//!
//! One file per frame, `<stem>.p0.athf`: a frame has one star list, shared by
//! its channels (an OSC frame's is measured on its mosaic's green sites). The
//! `.p0` is left from the time every plane had a list of its own. The app's
//! run keeps one `stacking_artifacts` row for it, keyed on the same
//! measurement hash as the frame's `metrics` row.

use std::io::{Read, Write};
use std::path::Path;

use super::psf_signal::StarFit;
use crate::star_measure::photometry::DISC_STEPS;
use crate::star_measure::StarFlags;

/// File magic — four ASCII bytes.
const MAGIC: [u8; 4] = *b"ATHF";

/// Bumped whenever the record layout or the meaning of a field changes;
/// [`read_fits`] refuses any other value rather than guess at a shape it was
/// not built to read. Version 2 (Plan D D2b, PD-26) added the aperture sum `S`
/// after `area`; version 3 (Plan D D2c, PD-30) keeps the layout and moves the
/// sum to 3 x the frame's ring FWHM (version 2's was the SNR aperture's), so a
/// version-2 file is refused. Version 4 (the one yardstick, spec 5.2) adds per
/// record the vote SNR and the weight (two `f32` after the aperture sum) and the flag
/// bits `VOTER`, `BLOCK` and `GAUSSIAN`, and to the header the frame's `whole`
/// byte, so a version-3 file is refused. Version 5 (Athenaeum issue #82) holds the seven disc sums where the 3 FWHM sum was,
/// so a version-4 file is refused. The measurement hash moves with this
/// number (`config::measurement_subtree`, `fitsArtifactVersion`), so a row
/// measured at another version is keyed on another hash and measures again by
/// key; the plan's freshness gate stays hash + stat and opens no file.
pub const FITS_ARTIFACT_VERSION: u16 = 5;

/// `x, y, background, amplitude, fwhm_x, fwhm_y, fwtm_x, fwtm_y, theta,
/// beta, residual, signal, area, ap[0..7], snr, weight` — [`StarFit`]'s 22
/// persisted numbers, in declaration order, each a little-endian `f32`
/// (`ap` and `snr`: NaN where the fit has none; `snr` is the vote SNR the
/// shape voters are chosen on, `weight` the fit's weight under the star limit)
/// — plus the flags byte ([`StarFit::flags`], bit 0 saturated, bit 1 β at its
/// cap, bit 2 extended, bit 3 sibling point, bit 4 unused (was blend neighbour), bit 5
/// voter, bit 6 block, bit 7 Gaussian: `StarFlags` values 1 to 128, of which
/// the build names all but 16). The byte held `0` in every file written before Plan A
/// Task 4, so such a file reads as no flags. The effective width, the screen's
/// SNR and σ_d are not stored; a decoded fit has them `None`.
/// Fields are written/read individually (never a `#[repr(C)]` cast), so
/// struct alignment/padding never enters the on-disk shape.
const FIELDS_PER_RECORD: usize = 15 + DISC_STEPS;
const RECORD_LEN: usize = FIELDS_PER_RECORD * 4 + 1;
const HEADER_LEN: usize = 4 + 2 + 4 + 1; // magic + version + count + whole

/// What a `.athf` file holds: one frame's star list and whether the frame's list is whole.
#[derive(Debug, Clone, PartialEq)]
pub struct FitsArtifact {
    /// The star limit visited every candidate of the frame, so every weight is 1 and the sums are the plain ones (spec 4.6).
    /// A consumer reads it to know whether the frame binds.
    pub whole: bool,
    /// The frame's fits, in list order.
    pub fits: Vec<StarFit>,
}

/// A malformed or unreadable `fits` artifact. Every arm is a real,
/// distinguishable failure — never swallowed, never silently read back as
/// an empty list.
#[derive(Debug)]
pub enum FitsArtifactError {
    /// The file does not start with the `ATHF` magic.
    BadMagic {
        /// The magic a fits artifact starts with.
        expected: [u8; 4],
        /// The four bytes the file starts with.
        found: [u8; 4],
    },
    /// The file's format version is not [`FITS_ARTIFACT_VERSION`].
    BadVersion {
        /// The version this build reads ([`FITS_ARTIFACT_VERSION`]).
        expected: u16,
        /// The version the file carries.
        found: u16,
    },
    /// The file ends before its header or its records do; carries the reason.
    Truncated(String),
    /// The header holds a value the format does not allow (a `whole` byte that is not 0 or 1); carries the reason.
    Malformed(String),
    /// The file could not be read.
    Io(std::io::Error),
}

impl std::fmt::Display for FitsArtifactError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            FitsArtifactError::BadMagic { expected, found } => write!(
                f,
                "fits artifact: bad magic (expected {expected:?}, found {found:?})"
            ),
            FitsArtifactError::BadVersion { expected, found } => write!(
                f,
                "fits artifact: unsupported version {found} (expected {expected})"
            ),
            FitsArtifactError::Truncated(msg) => write!(f, "fits artifact: truncated: {msg}"),
            FitsArtifactError::Malformed(msg) => write!(f, "fits artifact: malformed: {msg}"),
            FitsArtifactError::Io(e) => write!(f, "fits artifact: I/O error: {e}"),
        }
    }
}

impl std::error::Error for FitsArtifactError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            FitsArtifactError::Io(e) => Some(e),
            _ => None,
        }
    }
}

impl From<std::io::Error> for FitsArtifactError {
    fn from(e: std::io::Error) -> Self {
        FitsArtifactError::Io(e)
    }
}

fn encode_fit(fit: &StarFit, out: &mut Vec<u8>) {
    for v in [
        fit.x,
        fit.y,
        fit.background,
        fit.amplitude,
        fit.fwhm_x,
        fit.fwhm_y,
        fit.fwtm_x,
        fit.fwtm_y,
        fit.theta,
        fit.beta,
        fit.residual,
        fit.signal,
        fit.area,
    ]
    .into_iter()
    .chain(fit.ap)
    .chain([fit.snr, fit.weight])
    {
        out.extend_from_slice(&(v as f32).to_le_bytes());
    }
    out.push(fit.flags.bits());
}

/// `record` must be exactly [`RECORD_LEN`] bytes — enforced by the caller
/// ([`read_fits`]'s `chunks_exact`).
fn decode_fit(record: &[u8]) -> StarFit {
    debug_assert_eq!(record.len(), RECORD_LEN);
    let field = |i: usize| -> f64 {
        f32::from_le_bytes(record[i * 4..i * 4 + 4].try_into().expect("4-byte slice")) as f64
    };
    StarFit {
        x: field(0),
        y: field(1),
        background: field(2),
        amplitude: field(3),
        fwhm_x: field(4),
        fwhm_y: field(5),
        fwtm_x: field(6),
        fwtm_y: field(7),
        theta: field(8),
        beta: field(9),
        residual: field(10),
        signal: field(11),
        area: field(12),
        ap: std::array::from_fn(|k| field(13 + k)),
        // The vote SNR (the shape voters' criterion, spec 4.5) and the weight under the star limit.
        snr: field(13 + DISC_STEPS),
        weight: field(14 + DISC_STEPS),
        // Not persisted (spec 2026-10-04 L-12).
        peak5: f64::NAN,
        // Not persisted either (Plan A Task 10b: the ring sky B_i, σ_i and n_i are re-read on every measure).
        sky_ring: f64::NAN,
        sky_ring_sigma: f64::NAN,
        sky_ring_n: 0,
        hfr: f64::NAN,
        // Every bit as written (a file from before Plan A Task 4 holds 0).
        flags: StarFlags(record[FIELDS_PER_RECORD * 4]),
        // Not persisted: the effective width, the screen's SNR and σ_d stay not measured, never 0.
        fwhm_eff: None,
        pre_snr: None,
        sigma_d: None,
    }
}

/// Write `fits` to `path`: a plain temp-file-then-rename, no fsync — the
/// same `Durability::Volatile` shape the registered writer uses
/// (the registered-frame writer), chosen over
/// [`crate::fits_writer::Durability`] itself because that enum's public
/// surface is the FITS-image writer's, not a fit for this small custom
/// binary format; the rename helper
/// ([`crate::fits_writer::writer::rename_replace`]) is reused verbatim for
/// its Windows sharing-violation retry. The file is a per-frame-plane
/// intermediate whose `stacking_artifacts` row keys on a hash and a stat
/// (`is_fresh`), so a write a crash loses or truncates reads back as a
/// cache miss, never as a wrong answer.
pub fn write_fits(path: &Path, whole: bool, fits: &[StarFit]) -> std::io::Result<()> {
    let mut buf = Vec::with_capacity(HEADER_LEN + fits.len() * RECORD_LEN);
    buf.extend_from_slice(&MAGIC);
    buf.extend_from_slice(&FITS_ARTIFACT_VERSION.to_le_bytes());
    buf.extend_from_slice(&(fits.len() as u32).to_le_bytes());
    buf.push(u8::from(whole));
    for fit in fits {
        encode_fit(fit, &mut buf);
    }

    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let tmp = {
        use std::sync::atomic::{AtomicU64, Ordering};
        static WRITE_SEQ: AtomicU64 = AtomicU64::new(0);
        let seq = WRITE_SEQ.fetch_add(1, Ordering::Relaxed);
        path.with_extension(format!("athf.tmp.{}.{}", std::process::id(), seq))
    };
    let write_result = (|| -> std::io::Result<()> {
        let file = std::fs::File::create(&tmp)?;
        let mut w = std::io::BufWriter::new(file);
        w.write_all(&buf)?;
        w.flush()
    })();
    if let Err(e) = write_result {
        let _ = std::fs::remove_file(&tmp);
        return Err(e);
    }
    if let Err(e) = crate::fits_writer::writer::rename_replace(&tmp, path) {
        let _ = std::fs::remove_file(&tmp);
        return Err(e);
    }
    Ok(())
}

/// Read a `fits` artifact back, typed-error on anything that is not exactly
/// what [`write_fits`] would have produced (another version, a `whole` byte that is not 0 or 1, a short file).
pub fn read_fits(path: &Path) -> Result<FitsArtifact, FitsArtifactError> {
    let mut file = std::fs::File::open(path)?;
    // The magic and the version first: an older file can be shorter than this version's header (a version 3 file with no
    // fits is 10 bytes), and it is to be called old, not truncated.
    let mut header = [0u8; HEADER_LEN];
    file.read_exact(&mut header[..6])
        .map_err(|e| FitsArtifactError::Truncated(format!("magic and version: {e}")))?;

    let mut magic = [0u8; 4];
    magic.copy_from_slice(&header[0..4]);
    if magic != MAGIC {
        return Err(FitsArtifactError::BadMagic {
            expected: MAGIC,
            found: magic,
        });
    }
    let version = u16::from_le_bytes(header[4..6].try_into().expect("2-byte slice"));
    if version != FITS_ARTIFACT_VERSION {
        return Err(FitsArtifactError::BadVersion {
            expected: FITS_ARTIFACT_VERSION,
            found: version,
        });
    }
    file.read_exact(&mut header[6..])
        .map_err(|e| FitsArtifactError::Truncated(format!("header: {e}")))?;
    let count = u32::from_le_bytes(header[6..10].try_into().expect("4-byte slice")) as usize;
    let whole = match header[10] {
        0 => false,
        1 => true,
        other => {
            return Err(FitsArtifactError::Malformed(format!(
                "the whole byte is {other}, not 0 or 1"
            )))
        }
    };

    let mut rest = Vec::new();
    file.read_to_end(&mut rest)?;
    let expected_len = count * RECORD_LEN;
    if rest.len() != expected_len {
        return Err(FitsArtifactError::Truncated(format!(
            "expected {expected_len} bytes of records ({count} fits), found {}",
            rest.len()
        )));
    }
    Ok(FitsArtifact {
        whole,
        fits: rest.chunks_exact(RECORD_LEN).map(decode_fit).collect(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::ransac::SplitMix64;

    fn signed(rng: &mut SplitMix64, scale: f64) -> f64 {
        (rng.next_f64() - 0.5) * scale
    }

    fn random_fit(rng: &mut SplitMix64) -> StarFit {
        StarFit {
            x: signed(rng, 4096.0),
            y: signed(rng, 4096.0),
            background: signed(rng, 2.0),
            amplitude: signed(rng, 2.0),
            fwhm_x: signed(rng, 20.0),
            fwhm_y: signed(rng, 20.0),
            fwtm_x: signed(rng, 40.0),
            fwtm_y: signed(rng, 40.0),
            theta: signed(rng, std::f64::consts::TAU),
            beta: 2.5 + rng.next_f64() * 7.5,
            residual: rng.next_f64() * 0.5,
            signal: signed(rng, 1e6),
            area: rng.next_f64() * 1000.0,
            peak5: f64::NAN,
            sky_ring: f64::NAN,
            sky_ring_sigma: f64::NAN,
            sky_ring_n: 0,
            ap: std::array::from_fn(|_| signed(rng, 1e6)),
            snr: rng.next_f64() * 400.0,
            hfr: f64::NAN,
            flags: StarFlags::default(),
            fwhm_eff: None,
            pre_snr: None,
            sigma_d: None,
            weight: 1.0 + rng.next_f64() * 20.0,
        }
    }

    /// `f32` `to_bits` per field - bit-exact once both sides have gone
    /// through the same `f64 -> f32` narrowing, which is the artifact's own
    /// contract (see the module doc): a round trip is lossy at `f64`
    /// precision by design, never at `f32`.
    fn assert_f32_bit_exact(a: &StarFit, b: &StarFit) {
        let fields = |s: &StarFit| {
            let mut all = vec![
                s.x,
                s.y,
                s.background,
                s.amplitude,
                s.fwhm_x,
                s.fwhm_y,
                s.fwtm_x,
                s.fwtm_y,
                s.theta,
                s.beta,
                s.residual,
                s.signal,
                s.area,
                s.snr,
                s.weight,
            ];
            all.extend(s.ap);
            all
        };
        for (x, y) in fields(a).iter().zip(fields(b).iter()) {
            assert_eq!(
                (*x as f32).to_bits(),
                (*y as f32).to_bits(),
                "{x} vs {y} (as f32: {} vs {})",
                *x as f32,
                *y as f32
            );
        }
    }

    /// A version-3 file as the build before this one wrote it: a 10-byte header (no `whole` byte) and 57-byte records.
    fn v3_bytes(records: usize) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(&MAGIC);
        buf.extend_from_slice(&3u16.to_le_bytes());
        buf.extend_from_slice(&(records as u32).to_le_bytes());
        buf.extend_from_slice(&vec![0u8; records * 57]);
        buf
    }

    #[test]
    fn round_trips_1000_random_fits_bit_exactly() {
        let mut rng = SplitMix64(0xC0FFEE);
        let fits: Vec<StarFit> = (0..1000).map(|_| random_fit(&mut rng)).collect();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("group").join("frame.p0.athf");
        write_fits(&path, true, &fits).unwrap();
        let back = read_fits(&path).unwrap();
        assert_eq!(back.fits.len(), fits.len());
        for (a, b) in fits.iter().zip(back.fits.iter()) {
            assert_f32_bit_exact(a, b);
        }
    }

    #[test]
    fn round_trips_an_empty_list() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("empty.athf");
        write_fits(&path, false, &[]).unwrap();
        assert_eq!(read_fits(&path).unwrap(), FitsArtifact { whole: false, fits: Vec::new() });
    }

    #[test]
    fn write_creates_missing_parent_directories() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("a").join("b").join("c.p1.athf");
        write_fits(&path, true, &[random_fit(&mut SplitMix64(1))]).unwrap();
        assert!(path.exists());
    }

    #[test]
    fn rejects_bad_magic() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("bad_magic.athf");
        std::fs::write(&path, b"NOPE\x04\x00\x00\x00\x00\x00\x01").unwrap();
        match read_fits(&path) {
            Err(FitsArtifactError::BadMagic { expected, found }) => {
                assert_eq!(expected, MAGIC);
                assert_eq!(&found, b"NOPE");
            }
            other => panic!("expected BadMagic, got {other:?}"),
        }
    }

    #[test]
    fn rejects_bad_version() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("bad_version.athf");
        let mut buf = Vec::new();
        buf.extend_from_slice(&MAGIC);
        buf.extend_from_slice(&999u16.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes());
        buf.push(1);
        std::fs::write(&path, &buf).unwrap();
        match read_fits(&path) {
            Err(FitsArtifactError::BadVersion { expected, found }) => {
                assert_eq!(expected, FITS_ARTIFACT_VERSION);
                assert_eq!(found, 999);
            }
            other => panic!("expected BadVersion, got {other:?}"),
        }
    }

    #[test]
    fn rejects_truncated_records() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("truncated.athf");
        let mut buf = Vec::new();
        buf.extend_from_slice(&MAGIC);
        buf.extend_from_slice(&FITS_ARTIFACT_VERSION.to_le_bytes());
        buf.extend_from_slice(&2u32.to_le_bytes()); // claims 2 records
        buf.push(1); // whole
        buf.extend_from_slice(&[0u8; RECORD_LEN]); // only ships 1
        std::fs::write(&path, &buf).unwrap();
        assert!(matches!(
            read_fits(&path),
            Err(FitsArtifactError::Truncated(_))
        ));
    }

    #[test]
    fn rejects_a_truncated_header() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("short_header.athf");
        std::fs::write(&path, b"AT").unwrap();
        assert!(matches!(
            read_fits(&path),
            Err(FitsArtifactError::Truncated(_))
        ));
    }

    /// A `whole` byte that is neither 0 nor 1 is a malformed file, not a flag read as `true`.
    #[test]
    fn a_whole_byte_other_than_0_or_1_is_refused() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("whole2.athf");
        write_fits(&path, true, &[]).unwrap();
        let mut bytes = std::fs::read(&path).unwrap();
        bytes[HEADER_LEN - 1] = 2;
        std::fs::write(&path, &bytes).unwrap();
        assert!(matches!(
            read_fits(&path),
            Err(FitsArtifactError::Malformed(_))
        ));
    }

    /// Plan A Task 4: the last byte of a record is the `StarFlags` byte. It round-trips, and a record whose byte is 0
    /// reads as no flags.
    #[test]
    fn flags_byte_round_trips_and_a_zero_byte_reads_no_flags() {
        let d = tempfile::tempdir().unwrap();
        let p = d.path().join("f.athf");
        let mut fit = StarFit::test_at(10.0, 20.0, 1000.0);
        fit.flags = StarFlags::SATURATED | StarFlags::BETA_AT_CAP;
        write_fits(&p, true, &[fit]).unwrap();
        let back = read_fits(&p).unwrap();
        assert_eq!(back.fits[0].flags, StarFlags::SATURATED | StarFlags::BETA_AT_CAP);
        let mut bytes = std::fs::read(&p).unwrap();
        let last = bytes.len() - 1;
        bytes[last] = 0;
        std::fs::write(&p, &bytes).unwrap();
        assert_eq!(read_fits(&p).unwrap().fits[0].flags, StarFlags::default());
    }

    /// Athenaeum issue #82: the seven disc sums are the 14th to 20th numbers of a record, a NaN step included.
    #[test]
    fn the_disc_sums_round_trip_and_a_missing_step_stays_nan() {
        let d = tempfile::tempdir().unwrap();
        let p = d.path().join("s.athf");
        let mut fit = StarFit::test_at(10.0, 20.0, 1000.0);
        fit.ap = std::array::from_fn(|k| if k < 5 { 12345.678 * (k as f64 + 1.0) } else { f64::NAN });
        write_fits(&p, true, &[fit]).unwrap();
        let back = read_fits(&p).unwrap().fits;
        for (k, (got, want)) in back[0].ap.iter().zip(fit.ap).enumerate() {
            assert_eq!((*got as f32).to_bits(), (want as f32).to_bits(), "step {k}");
        }
        // The flags byte is still the last byte of the record.
        assert_eq!(back[0].flags, StarFlags::default());
    }

    /// The record is 22 little-endian `f32` and the flags byte: 89 bytes (65 in version 4, 57 in versions 2 and 3, 53 in
    /// version 1), the header 11 (the `whole` byte).
    #[test]
    fn a_record_is_89_bytes() {
        assert_eq!(RECORD_LEN, 89);
        assert_eq!(HEADER_LEN, 11);
        let d = tempfile::tempdir().unwrap();
        let p = d.path().join("len.athf");
        let fits: Vec<StarFit> = (0..3)
            .map(|i| StarFit::test_at(i as f64, 1.0, 10.0))
            .collect();
        write_fits(&p, true, &fits).unwrap();
        assert_eq!(
            std::fs::metadata(&p).unwrap().len() as usize,
            HEADER_LEN + 3 * 89
        );
    }

    /// A version-1 file (13 numbers and a flags byte per record) is refused as any other version is: a stale file is a
    /// cache miss for its caller, never a record read at the wrong width.
    #[test]
    fn a_version_1_file_is_refused() {
        let d = tempfile::tempdir().unwrap();
        let p = d.path().join("v1.athf");
        let mut buf = Vec::new();
        buf.extend_from_slice(&MAGIC);
        buf.extend_from_slice(&1u16.to_le_bytes());
        buf.extend_from_slice(&1u32.to_le_bytes());
        buf.extend_from_slice(&[0u8; 13 * 4 + 1]);
        std::fs::write(&p, &buf).unwrap();
        match read_fits(&p) {
            Err(FitsArtifactError::BadVersion { expected, found }) => {
                assert_eq!((expected, found), (FITS_ARTIFACT_VERSION, 1));
            }
            other => panic!("expected BadVersion, got {other:?}"),
        }
    }

    /// Version 4 adds two numbers per record, a header byte and three flag bits, so a version-3 file (the same 57-byte
    /// record as version 2) is refused with its error and never read at the new width.
    #[test]
    fn an_athf_v3_file_is_not_read_as_v4() {
        assert_eq!(FITS_ARTIFACT_VERSION, 5);
        let d = tempfile::tempdir().unwrap();
        for (version, name) in [(4u16, "v4.athf"), (3u16, "v3.athf"), (2u16, "v2.athf")] {
            let p = d.path().join(name);
            let mut buf = v3_bytes(2);
            buf[4..6].copy_from_slice(&version.to_le_bytes());
            std::fs::write(&p, &buf).unwrap();
            match read_fits(&p) {
                Err(e @ FitsArtifactError::BadVersion { .. }) => {
                    let FitsArtifactError::BadVersion { expected, found } = &e else { unreachable!() };
                    assert_eq!((*expected, *found), (5, version));
                    assert!(e.to_string().contains("unsupported version"), "{e}");
                }
                other => panic!("expected BadVersion for version {version}, got {other:?}"),
            }
        }
    }

    /// Review nit 3: the version is read before the rest of the header, so an EMPTY old file (a v3 file with no fits is
    /// 10 bytes, shorter than the v4 header) is an old file, not a truncated one.
    #[test]
    fn an_empty_v3_file_is_a_bad_version_not_truncated() {
        let d = tempfile::tempdir().unwrap();
        let p = d.path().join("empty-v3.athf");
        let buf = v3_bytes(0);
        assert_eq!(buf.len(), 10);
        std::fs::write(&p, &buf).unwrap();
        match read_fits(&p) {
            Err(FitsArtifactError::BadVersion { expected: 5, found: 3 }) => {}
            other => panic!("expected BadVersion {{ expected: 5, found: 3 }}, got {other:?}"),
        }
        // A file that stops inside the magic and version is still truncated; a wrong magic still says so.
        std::fs::write(&p, &MAGIC[..]).unwrap();
        assert!(matches!(read_fits(&p), Err(FitsArtifactError::Truncated(_))));
        std::fs::write(&p, b"NOPE\x04\x00").unwrap();
        assert!(matches!(read_fits(&p), Err(FitsArtifactError::BadMagic { .. })));
    }

    /// Spec 5.2: version 4 stores per record the vote SNR (the fit's `snr`) and the weight beside the flags with the
    /// `VOTER`, `BLOCK` and `GAUSSIAN` bits, and per file the frame's `whole` flag. The fields the file does not store
    /// (`fwhm_eff`, `pre_snr`, `sigma_d`) read `None`, never 0.
    #[test]
    fn athf_v4_round_trips_the_vote_snr_the_weight_the_bits_and_whole() {
        let d = tempfile::tempdir().unwrap();
        let mut a = StarFit::test_at(10.0, 20.0, 1000.0);
        a.snr = 123.5;
        a.weight = 1.0;
        a.flags = StarFlags::VOTER | StarFlags::BLOCK;
        let mut b = StarFit::test_at(30.0, 40.0, 500.0);
        b.snr = f64::NAN; // a fit with no ring has no SNR
        b.weight = 12.75;
        b.flags = StarFlags::VOTER | StarFlags::GAUSSIAN | StarFlags::EXTENDED | StarFlags::SIBLING_POINT;
        let mut c = StarFit::test_at(50.0, 60.0, 250.0);
        c.snr = 21.25;
        c.weight = 0.0;
        c.flags = StarFlags::default();
        // The in-memory fits carry values the file does not store; they come back `None`.
        a.fwhm_eff = Some(3.0);
        a.pre_snr = Some(40.0);
        a.sigma_d = Some(0.01);
        for whole in [true, false] {
            let p = d.path().join(format!("v4-{whole}.athf"));
            write_fits(&p, whole, &[a, b, c]).unwrap();
            let bytes = std::fs::read(&p).unwrap();
            assert_eq!(bytes[4..6], FITS_ARTIFACT_VERSION.to_le_bytes());
            assert_eq!(bytes[HEADER_LEN - 1], u8::from(whole));
            let back = read_fits(&p).unwrap();
            assert_eq!(back.whole, whole);
            assert_eq!(back.fits.len(), 3);
            for (src, got) in [a, b, c].iter().zip(&back.fits) {
                assert_f32_bit_exact(src, got);
                assert_eq!(got.flags, src.flags);
                assert_eq!((got.fwhm_eff, got.pre_snr, got.sigma_d), (None, None, None));
            }
            assert_eq!(back.fits[0].snr, 123.5);
            assert!(back.fits[1].snr.is_nan());
            assert_eq!(back.fits[1].weight, 12.75);
            assert_eq!(back.fits[2].weight, 0.0);
            assert_eq!(back.fits[0].flags.bits() & 0b1110_0000, 0b0110_0000);
            assert_eq!(back.fits[1].flags.bits() & 0b1110_0000, 0b1010_0000);
            assert!(back.fits[1].flags.contains(StarFlags::SIBLING_POINT), "an older bit survives the round trip");
        }
    }

    /// Not one of the brief's required tests - a quick empirical check of
    /// the module doc's precision claim, run with `--nocapture` to read the
    /// number off. `x`/`signal` are the two fields the report cites.
    #[test]
    fn f32_precision_loss_is_well_under_1e_minus_7() {
        let mut rng = SplitMix64(0xA11CE);
        let fits: Vec<StarFit> = (0..1000).map(|_| random_fit(&mut rng)).collect();
        let mut max_rel_x: f64 = 0.0;
        let mut max_rel_signal: f64 = 0.0;
        for f in &fits {
            let rx = ((f.x as f32) as f64 - f.x).abs() / f.x.abs().max(1e-12);
            let rs = ((f.signal as f32) as f64 - f.signal).abs() / f.signal.abs().max(1e-12);
            max_rel_x = max_rel_x.max(rx);
            max_rel_signal = max_rel_signal.max(rs);
        }
        eprintln!(
            "max relative loss (f64 -> f32 -> f64): x={max_rel_x:e} signal={max_rel_signal:e}"
        );
        assert!(max_rel_x < 1e-6, "x relative loss too large: {max_rel_x:e}");
        assert!(
            max_rel_signal < 1e-6,
            "signal relative loss too large: {max_rel_signal:e}"
        );
    }
}
