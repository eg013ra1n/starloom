//! Banded FITS reader + decode-and-spill fallback (spec §4).
//!
//! Plain uncompressed single-HDU FITS files (the common camera-output case)
//! get direct positional reads of row bands straight off disk. Anything else
//! (XISF, compressed or extension-HDU FITS, nonstandard headers) is decoded
//! once and spilled to a raw little-endian f32 scratch file that is then
//! band-read the same way. Callers never hold more than N × one band in RAM.
//!
//! The pixels are read by `astroimage::stored`: a sample is the file's own
//! stored value (after `BZERO` / `BSCALE` for FITS; an XISF's lower bound taken
//! off, [`read_samples`]), whichever way it was read.

use super::IntegrationError;
use astroimage::scale::{Accumulator, Encoding, Facts, Rule, Scale};
use astroimage::stored::{Image, Layout, Reader, SampleKind};
use astroimage::BayerPattern;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

/// The header card of a float file that states the stored number standing for 1.0 (65535 for a plane in 16-bit
/// counts, 1 for a plane in the unit range). Masters built by starloom carry it, so their scale is never judged from
/// their pixels.
pub const UNIT_CARD: &str = "SLM_FULL";

/// The [`UNIT_CARD`] of a plane whose stored number `full` stands for 1.0.
pub fn unit_card(full: f64) -> Result<crate::fits_writer::Card, crate::fits_writer::FitsWriteError> {
    Ok(crate::fits_writer::Card::new(UNIT_CARD, crate::fits_writer::CardValue::Real(full))?
        .with_comment("stored value that stands for 1.0"))
}

/// How a frame's scale was told.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Told {
    /// By the file itself: its integer container, its XISF `bounds` or its [`UNIT_CARD`].
    Stated,
    /// A float plane that states nothing, read by its pixels as 16-bit counts.
    PixelsCounts,
    /// A float plane that states nothing, read by its pixels as the unit range. A plane near zero in counts looks the
    /// same to this rule; a caller that subtracts one checks its spread.
    PixelsUnit,
}

/// What the samples a [`BandSource`] hands out for one frame are worth (Athenaeum issue #70): the file's scale record
/// (`astroimage::scale`) in the file's stored values.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SampleScale {
    /// The sample that stands for 1.0: `value01 = sample / full`.
    ///
    /// The two part only for a float that states nothing and stands on a higher rung of the float rule (a sky over 65535:
    /// 131071; a unit frame with its sky over 1: 2): `full` stays the family's unit (1 or 65535), so that a light and its
    /// masters subtract in one unit, and [`SampleScale::reader_full`] is the rung a single file is read at.
    pub full: f64,
    /// The sample that stands for 1.0 when the file is read alone, as the measurement reads it: `full`, except on a
    /// higher rung.
    pub reader_full: f64,
    /// For a float file, the file's own stored value that stands for 1.0 (what its [`GAIN_CARD`] is per); `None` for an
    /// integer one.
    ///
    /// [`GAIN_CARD`]: crate::calibration_library::light_cal::GAIN_CARD
    pub file_full: Option<f64>,
    /// The same 1.0 in the counts of the frame's own kind: 255, 65535 or 4294967295 for an integer file, 65535 for a
    /// float one. A light calibrated from this frame is divided by it.
    pub counts: f64,
    /// How `full` was told.
    pub told: Told,
    /// The bits a 16-bit frame's values sit above the camera's (`astroimage::scale::file_gain`).
    pub shift: u8,
    /// The sample at which the frame clips, when it shows it.
    pub ceiling: Option<f64>,
}

/// The largest raw sample a ceiling is stated for: half of the 16-bit scale, the largest clip a camera of 15 bits or
/// fewer written unscaled can have. A frame clipped higher fills the scale and is judged as it always was.
const CEILING_MAX_RAW: f64 = 32767.0;

impl SampleScale {
    /// What a camera's `EGAIN` (e- per sensor ADU) is multiplied by to give e- per 1.0 of the frame in its own counts
    /// (`astroimage::scale::file_gain`).
    pub fn gain_factor(&self) -> f64 {
        astroimage::scale::file_gain(1.0, self.shift) * self.counts
    }

    /// The ceiling a calibrated or converted copy states, as a sample: a frame in 16-bit counts whose clip leaves room
    /// above it (Athenaeum issue #47).
    pub fn stated_ceiling(&self) -> Option<f64> {
        self.ceiling.filter(|&c| self.counts == 65535.0 && c * (self.counts / self.full) <= CEILING_MAX_RAW)
    }
}

/// The header of `path`, refused by name when it is a 32-bit integer XISF, which is not supported, before a pixel is
/// read.
pub fn supported_header(path: &Path) -> Result<astroimage::ImageHeader, IntegrationError> {
    let header = astroimage::ImageConverter::read_header(path).map_err(|e| {
        tracing::error!(path = %path.display(), error = %format!("{e:#}"), "frame header read failed");
        IntegrationError::Decode(format!("{}: {e:#}", path.display()))
    })?;
    if header.format == astroimage::FileFormat::Xisf && header.sample_type == "u32" {
        let reason = "it is a 32-bit integer XISF, which is not supported".to_string();
        tracing::error!(path = %path.display(), reason = %reason, "frame scale cannot be told");
        return Err(IntegrationError::Scale { path: path.to_path_buf(), reason });
    }
    Ok(header)
}

/// Builds one frame's [`SampleScale`] from the samples as they are read, so no file is read a second time for it.
///
/// Make one with [`ScaleFeed::open`] (any file) or [`ScaleFeed::fits`] (header facts alone, as for a ZIP entry), feed
/// it every band with [`ScaleFeed::push`] (when [`ScaleFeed::needs_samples`]) and take [`ScaleFeed::finish`].
pub struct ScaleFeed {
    acc: Option<Accumulator>,
    /// The record a header settled without samples (an XISF float with `bounds`).
    settled: Option<Scale>,
    card: Option<f64>,
    /// The file holds float samples.
    float: bool,
    /// The unit is told from the samples (a float without `bounds`, a 32-bit integer), not from the header.
    unit_from_samples: bool,
}

impl ScaleFeed {
    fn new(facts: Facts, card: Option<f64>) -> ScaleFeed {
        ScaleFeed {
            float: matches!(facts.encoding, Encoding::Float { .. }),
            unit_from_samples: matches!(facts.encoding, Encoding::Integer { bits: 32 } | Encoding::Float { bounds: None }),
            acc: Accumulator::needs_samples(&facts).then(|| Accumulator::new(facts)),
            settled: (!Accumulator::needs_samples(&facts)).then(|| Accumulator::new(facts).finish()),
            card: card.filter(|c| c.is_finite() && *c > 0.0),
        }
    }

    /// The feed of a plain FITS plane that can be read in rows, from header facts alone: its [`Layout`], its
    /// mosaic pattern as `astroimage` reports it, whether it was combined from other frames
    /// (`Facts::header_says_combined`) and its [`UNIT_CARD`].
    pub fn fits(layout: &Layout, pattern: BayerPattern, combined: bool, card: Option<f64>) -> ScaleFeed {
        let bitpix = layout.kind.bitpix();
        let encoding = match bitpix {
            8 | 16 | 32 => Encoding::Integer { bits: bitpix as u8 },
            _ => Encoding::Float { bounds: None },
        };
        let facts =
            Facts { encoding, width: layout.width, height: layout.height, channels: layout.planes, pattern, combined };
        ScaleFeed::new(facts, if bitpix < 0 { card } else { None })
    }

    /// The feed of the file at `path`, FITS or XISF, for the samples a [`BandSource`] over it hands out. Reads headers
    /// only, except for an XISF float that states no `bounds` (not a conforming file), whose pixels are read here.
    pub fn open(path: &Path) -> Result<ScaleFeed, IntegrationError> {
        let fail = |e: anyhow::Error| {
            tracing::error!(path = %path.display(), error = %format!("{e:#}"), "frame scale read failed");
            IntegrationError::Decode(format!("{}: {e:#}", path.display()))
        };
        let header = supported_header(path)?;
        let card = astroimage::header::read_header_key_map(path).map_err(fail)?.number(UNIT_CARD);
        if let Some(reader) = Reader::open(path) {
            let combined = Facts::header_says_combined(|key| header.get(key));
            return Ok(ScaleFeed::fits(reader.layout(), header.bayer_pattern, combined, card));
        }
        let xisf = header.format == astroimage::FileFormat::Xisf;
        let float = matches!(header.sample_type, "f32" | "f64");
        if xisf && float {
            let file = astroimage::scale::of_path(path).map_err(fail)?;
            let mut feed = ScaleFeed::new(file.facts, card);
            feed.acc = None;
            feed.settled = Some(file.scale);
            return Ok(feed);
        }
        let facts = Facts::from_header(&header, None).map_err(fail)?;
        Ok(ScaleFeed::new(facts, if float { card } else { None }))
    }

    /// Whether [`ScaleFeed::finish`] needs the frame's samples.
    pub fn needs_samples(&self) -> bool {
        self.acc.is_some()
    }

    /// Whether the unit of the record ([`SampleScale::full`]) needs the frame's samples; a header settles it otherwise.
    pub fn unit_needs_samples(&self) -> bool {
        self.acc.is_some() && self.unit_from_samples
    }

    /// Takes one block of the frame's samples; `first` is the index of its first sample in the plane.
    pub fn push(&mut self, first: usize, block: &[f32]) {
        if let Some(acc) = &mut self.acc {
            acc.push_f32(first, block);
        }
    }

    /// The record. `Err` says in plain words why the frame's scale cannot be told.
    pub fn finish(&self) -> Result<SampleScale, String> {
        let scale = match (&self.acc, self.settled) {
            (Some(acc), _) => acc.finish(),
            (None, Some(scale)) => scale,
            (None, None) => return Err("the file states no scale".into()),
        };
        let unit = scale.unit.map_err(|why| why.to_string())?;
        // (the file's stored value that stands for 1.0, the same on the float rule's own rung, the counts of its kind,
        // how it was told)
        let (stored_full, stored_rung, counts, told) = match unit.rule {
            Rule::Integer { bits } => {
                let full = ((1u64 << bits) - 1) as f64;
                (full, full, full, Told::Stated)
            }
            Rule::Counts32 => (65535.0, 65535.0, 65535.0, Told::Stated),
            Rule::FloatUnitRange { full_scale } => (1.0, full_scale, 65535.0, Told::PixelsUnit),
            Rule::FloatCounts { full_scale } => (65535.0, full_scale, 65535.0, Told::PixelsCounts),
            Rule::Bounds { lo, hi } => (hi - lo, hi - lo, 65535.0, Told::Stated),
        };
        // the file's own value that stands for 1.0: its card, else its scale
        let file_full = self.float.then(|| self.card.unwrap_or(stored_rung));
        let (mut full, mut reader_full, mut told) = (stored_full, stored_rung, told);
        if let Some(card) = self.card {
            (full, told) = (card, Told::Stated);
            reader_full = full;
        }
        Ok(SampleScale {
            full,
            reader_full,
            file_full,
            counts,
            told,
            shift: scale.shift,
            ceiling: scale.ceiling.map(f64::from),
        })
    }
}

/// For callers with no cancellation source (single-frame precal / light-cal /
/// cosmetic reads, tests): the flag `open` and `read_band` pass on their
/// callers' behalf. Never raised.
static NEVER_CANCELLED: AtomicBool = AtomicBool::new(false);

/// The samples of the file at `path` as a whole image, for the frames that are not read in rows: `astroimage`'s stored
/// values, with an XISF's lower bound taken off so that [`SampleScale::full`] alone says what a sample is worth.
pub fn read_samples(path: &Path) -> anyhow::Result<Image> {
    let mut image = astroimage::stored::read_stored(path)?;
    if let Some((lo, hi)) = image.bounds {
        if lo != 0.0 && lo.is_finite() && hi.is_finite() && lo < hi {
            for v in &mut image.data {
                *v = (f64::from(*v) - lo) as f32;
            }
        }
    }
    Ok(image)
}

/// How many 16-bit DN stand for one sample of the frame at `path`, for a synthetic bias, which is stated in DN: 1
/// except for the frames whose DN are not their stored values. An 8-bit XISF holds 257 DN a step, an 8-bit FITS that is
/// not read in rows 256, a float XISF 65535 over the width of its `bounds` (0:1 when it states none).
pub(crate) fn dn_per_sample(path: &Path) -> Result<f64, IntegrationError> {
    let header = supported_header(path)?;
    let xisf = header.format == astroimage::FileFormat::Xisf;
    Ok(match header.sample_type {
        "u8" if xisf => 257.0,
        "u8" if Reader::open(path).is_none() => 256.0,
        "f32" | "f64" if xisf => {
            let facts = astroimage::scale::of_path(path)
                .map_err(|e| IntegrationError::Decode(format!("{}: {e:#}", path.display())))?
                .facts;
            match facts.encoding {
                Encoding::Float { bounds: Some((lo, hi)) } if lo < hi => 65535.0 / (hi - lo),
                _ => 65535.0,
            }
        }
        _ => 1.0,
    })
}

/// Whether a band of this kind is decoded ONCE into an f32 lane at fill
/// time instead of once per sample on every read (Tier A Task 7, W3).
/// `F32Be`/`F32Le` are the two kinds a real stacking run reads over and
/// over per band — a materialized registered frame or a plain float32
/// calibrated/precal FITS (`F32Be`), and a `RegisteredSource` warp or
/// the decode-and-spill scratch (`F32Le`) — where every rejection pass
/// used to re-run `decode`/`decode_run`'s byte-swap-and-scale on the
/// same bytes. The narrower/scaled integer kinds and `F64Be` stay on
/// the raw-byte-buffer path unchanged: they are read far less often in
/// practice (raw camera subs, not the per-band-per-pass float hot loop)
/// and `decode_run`'s widening cast is already "nearly free" there (see
/// [`BandPlanes`]'s own doc comment).
#[inline]
fn is_lane(kind: SampleKind) -> bool {
    matches!(kind, SampleKind::F32Be { .. } | SampleKind::F32Le)
}

/// A set of frame files read together, one row band at a time, so a stack never holds more than one band of every
/// frame in RAM. All frames must have the same width and height.
pub struct BandSource {
    readers: Vec<Reader>,
    width: usize,
    height: usize,
}

/// BITPIX of a FITS file's primary HDU, for callers that need the source bit
/// depth without opening a full `BandSource` (`None`: unreadable / non-simple —
/// exactly the files the decode-and-spill fallback covers, whose original bit
/// depth this probe cannot speak for).
pub fn probe_bitpix(path: &Path) -> Option<i32> {
    // The 3-D shapes a `Layout` accepts for `PlaneReader` are still spilled by
    // `BandSource`, and this probe answers for the banded reader's world.
    Reader::open(path).map(|r| *r.layout()).filter(|l| l.axes == 2).map(|l| l.kind.bitpix())
}

/// [`probe_bitpix`] over the header bytes of a zip entry (nothing is extracted): the same shape rule, the same
/// `None` for anything the direct reader would not take (an XISF entry among them).
pub fn probe_bitpix_from_header(header: &[u8]) -> Option<i32> {
    Layout::read(&mut &header[..]).filter(|l| l.axes == 2).map(|l| l.kind.bitpix())
}

/// Test-only observation hook (fix round 1, I1 regression pin): records
/// which thread called `spill`, keyed by path so a test can
/// look up its OWN call even if some other test is spilling concurrently in
/// the same process (cargo runs tests in parallel by default, and this is a
/// process-wide `static` — keying by path, unique per test's own `tempdir`,
/// is what keeps two tests' recordings from clobbering each other rather
/// than trusting "the last one" globally). Compiled only under `#[cfg(test)]`
/// — this is pure test instrumentation, never a release-build concern.
#[cfg(test)]
static SPILL_THREAD_LOG: std::sync::Mutex<Vec<(PathBuf, std::thread::ThreadId)>> =
    std::sync::Mutex::new(Vec::new());

#[cfg(test)]
fn spill_thread_for(path: &Path) -> Option<std::thread::ThreadId> {
    SPILL_THREAD_LOG.lock().unwrap().iter().rev().find(|(p, _)| p == path).map(|(_, t)| *t)
}

fn spill(path: &Path, scratch_dir: &Path, idx: usize)
    -> Result<(File, usize, usize), IntegrationError>
{
    #[cfg(test)]
    SPILL_THREAD_LOG.lock().unwrap().push((path.to_path_buf(), std::thread::current().id()));

    supported_header(path)?;

    let image = read_samples(path).map_err(|e| IntegrationError::Decode(format!("{}: {e:#}", path.display())))?;
    // Every consumer of this reader (master build AND light calibration) works
    // strictly per-(x,y) on a 1-channel plane, so the message must not claim to
    // be about calibration *frames* only — it surfaces verbatim to a user whose
    // LIGHT is the multi-channel file.
    if image.channels != 1 {
        return Err(IntegrationError::BadInput(format!(
            "{}: {}-channel image — frames must be 1-channel for calibration (CFA mosaics stay 1-channel; debayered files cannot be calibrated)",
            path.display(), image.channels
        )));
    }
    let (w, h) = (image.width, image.height);
    // `idx` alone repeats across concurrent `BandSource::open` calls in the
    // same process (each call restarts its own per-frame index at 0), so two
    // builds racing the spill fallback at the same `idx` can collide on this
    // path — one truncates/removes the other's scratch file mid-read, causing
    // silent pixel corruption (mirrors the fits_writer/writer.rs tmp-suffix
    // fix on this branch). A process-wide atomic sequence makes every spill
    // path unique regardless of caller overlap.
    static SPILL_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let seq = SPILL_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let scratch_path: PathBuf = scratch_dir.join(format!("athint_scratch_{}_{seq}_{idx}.f32", std::process::id()));
    {
        let mut out = std::io::BufWriter::new(File::create(&scratch_path)?);
        use std::io::Write;
        for &x in &image.data { out.write_all(&x.to_le_bytes())?; }
        out.flush()?;
    }
    let file = File::open(&scratch_path)?;
    // Unlink immediately: the open handle keeps the data readable (POSIX);
    // on Windows removal is deferred by the OS — acceptable for temp data.
    let _ = std::fs::remove_file(&scratch_path);
    Ok((file, w, h))
}

/// What a probe worker found for one path — the header-probe part only.
///
/// Fix round 1 (I1): the decode-and-spill fallback used to run INSIDE the
/// probed worker (the old `open_one`'s `None` arm spilled directly), so it
/// ran on all `concurrency` workers at once. A spill decodes an entire frame
/// into RAM — ~104 MB per frame per the throughput spec —
/// so that was up to `concurrency` decoded frames alive simultaneously
/// (~1.7 GB locally, ~7.8 GB under the network policy), none of which the
/// band budget this whole cycle exists to bound would ever see, for a
/// fallback that used to cost one frame at a time before this task. The
/// concurrency `open` adds is for the header probe's round trips (an `open` plus
/// a couple of small reads), never for the spill — so a `NeedsSpill` verdict
/// carries no reader yet, and `open` (below) performs the actual spill
/// serially, on the calling thread, after every probe worker has joined. Do
/// not fold the spill back into a worker.
enum ProbeOutcome {
    Fits(Reader, usize, usize),
    NeedsSpill,
}

/// Splits `n` items round-robin into `workers` groups (item `i` goes to
/// group `i % workers`), used by both `BandSource::open` and
/// `BandSource::read_band_with_progress` to hand disjoint work to their
/// scoped-thread workers.
///
/// Fix round 1, I2: this replaces a contiguous `n.div_ceil(workers)`-sized
/// chunk split, which silently produced FEWER than `workers` non-empty
/// chunks whenever `workers` did not divide `n` evenly — 100 items at
/// `workers=32` gave chunks of `ceil(100/32) = 4`, hence only
/// `ceil(100/4) = 25` non-empty chunks, a 22% shortfall on exactly the
/// network read-concurrency case this exists for. Round-robin always
/// produces exactly `min(n, workers)` non-empty groups (pinned by
/// `round_robin_groups_never_under_fills_a_non_divisor_pair` below).
fn round_robin_groups<T>(items: impl IntoIterator<Item = T>, workers: usize) -> Vec<Vec<T>> {
    let mut groups: Vec<Vec<T>> = (0..workers).map(|_| Vec::new()).collect();
    for (i, item) in items.into_iter().enumerate() {
        groups[i % workers].push(item);
    }
    groups
}

/// Header-probe only — never spills. See [`ProbeOutcome`]'s doc comment for
/// why the spill lives outside this function.
fn probe_one(p: &Path) -> Result<ProbeOutcome, IntegrationError> {
    match Reader::open(p) {
        // Multi-plane files are `PlaneReader`'s business; a banded source
        // stays single-plane and lets the spill path raise its 1-channel
        // error exactly as before.
        Some(reader) if reader.layout().planes == 1 => {
            let (w, h) = (reader.layout().width, reader.layout().height);
            Ok(ProbeOutcome::Fits(reader, w, h))
        }
        _ => Ok(ProbeOutcome::NeedsSpill),
    }
}

impl BandSource {
    /// Opens every path's reader. A header probe is an `open` plus a couple of
    /// small reads PER FILE, so on a network mount a 100-frame set pays 100
    /// serial round trips before a single pixel is read — measured at 0.55s
    /// even locally. Probing across `concurrency` scoped threads amortizes
    /// that latency the same way `read_band` amortizes the per-band reads.
    /// The decode-and-spill fallback is deliberately NOT part of that
    /// parallel work — see `ProbeOutcome`'s doc comment.
    ///
    /// Readers are assembled back in the caller's `paths` order regardless of
    /// which worker finished first or last: every path has a fixed slot
    /// (indexed by its position in `paths`) that only its own round-robin
    /// owner ever writes, so completion order never leaks into reader order.
    /// That order is load-bearing — `bad_samples_per_frame` is indexed by it,
    /// and so is the per-pixel combine's column.
    ///
    /// Workers are assigned round-robin (`i % workers`), fix round 1 (I2),
    /// not contiguous chunks: a contiguous `n.div_ceil(workers)`-sized split
    /// silently under-fills whenever `workers` doesn't divide `n` evenly —
    /// 100 paths at `workers=32` gives chunk size 4, hence only 25 non-empty
    /// chunks, a 22% shortfall on exactly the network case this concurrency
    /// exists for. Round-robin always produces `min(n, workers)` non-empty
    /// groups.
    pub fn open(paths: &[PathBuf], scratch_dir: &Path, concurrency: usize) -> Result<BandSource, IntegrationError> {
        Self::open_with_cancel(paths, scratch_dir, concurrency, &NEVER_CANCELLED)
    }

    /// `open` with the caller's cancel flag (review 2026-09-06 F2): each probe
    /// worker checks it between files, the assembly loop checks it before
    /// every decode-and-spill (a spill decodes a whole frame, ~100 MB, on
    /// this thread), and a raised flag comes back as `Cancelled` — never as
    /// a half-built source.
    pub fn open_with_cancel(
        paths: &[PathBuf],
        scratch_dir: &Path,
        concurrency: usize,
        cancel: &AtomicBool,
    ) -> Result<BandSource, IntegrationError> {
        if paths.is_empty() {
            return Err(IntegrationError::BadInput("empty frame list".into()));
        }
        let n = paths.len();
        let workers = concurrency.max(1).min(n);

        let mut slots: Vec<Option<Result<ProbeOutcome, IntegrationError>>> = (0..n).map(|_| None).collect();
        // Fix wave item 4 (whole-branch review): `read_band_with_progress`
        // short-circuits `workers == 1` out of `thread::scope` with an
        // explicit justification — a single-frame read is a straight loop
        // identical to pre-Task-5 behavior, and `scope.spawn` panics if the
        // OS refuses a new thread, which would otherwise turn a bare
        // single-frame call into a new panic path for zero parallelism
        // gained. Every `open` call with 1-3 frames and no `IoPolicy` in
        // scope (every precal/light-cal/cosmetic single-few-frame read, and
        // every test that opens one flat) used to pay that same
        // `thread::scope` cost anyway to probe ONE header — this branch
        // makes the same reasoning apply here too, instead of applying to
        // only one of the two identical situations.
        if workers == 1 {
            for (p, slot) in paths.iter().zip(slots.iter_mut()) {
                if cancel.load(Ordering::Relaxed) { break; }
                *slot = Some(probe_one(p));
            }
        } else {
            let mut panicked = false;
            {
                let groups = round_robin_groups(paths.iter().zip(slots.iter_mut()), workers);
                std::thread::scope(|scope| {
                    let mut handles = Vec::with_capacity(workers);
                    for group in groups {
                        handles.push(scope.spawn(move || {
                            for (p, slot) in group {
                                if cancel.load(Ordering::Relaxed) { break; }
                                *slot = Some(probe_one(p));
                            }
                        }));
                    }
                    for h in handles {
                        // A panicked probe thread must surface as an error, never
                        // as a silently missing reader — its slots stay `None`
                        // below, which the assembly loop turns into a hard error.
                        if h.join().is_err() {
                            panicked = true;
                        }
                    }
                });
            }
            if panicked {
                return Err(IntegrationError::BadInput("a frame probe thread panicked".into()));
            }
        }

        // A raised flag leaves probed-but-unassembled slots (and unprobed
        // `None`s) behind; report the cancel, not "never probed".
        if cancel.load(Ordering::Relaxed) {
            return Err(IntegrationError::Cancelled);
        }

        let mut readers = Vec::with_capacity(n);
        let mut dims: Option<(usize, usize)> = None;
        for (idx, (p, slot)) in paths.iter().zip(slots.into_iter()).enumerate() {
            let outcome = slot.ok_or_else(|| {
                IntegrationError::BadInput(format!("{}: never probed (owning thread panicked)", p.display()))
            })??;
            let (reader, w, h) = match outcome {
                ProbeOutcome::Fits(reader, w, h) => (reader, w, h),
                ProbeOutcome::NeedsSpill => {
                    if cancel.load(Ordering::Relaxed) {
                        return Err(IntegrationError::Cancelled);
                    }
                    // Serial, on THIS (the calling) thread — see
                    // `ProbeOutcome`'s doc comment. `idx` is this path's
                    // position in `paths`, matching the pre-parallel loop's
                    // per-`open`-call frame index exactly; path order is
                    // unaffected by which worker probed it.
                    let (file, w, h) = spill(p, scratch_dir, idx)?;
                    let layout =
                        Layout { data_offset: 0, kind: SampleKind::F32Le, axes: 2, width: w, height: h, planes: 1 };
                    (Reader::new(file, layout), w, h)
                }
            };
            match dims {
                None => dims = Some((w, h)),
                Some(d) if d != (w, h) => {
                    return Err(IntegrationError::BadInput(format!(
                        "dimension mismatch: {} is {w}x{h}, expected {}x{}",
                        p.display(), d.0, d.1
                    )));
                }
                _ => {}
            }
            readers.push(reader);
        }
        let (width, height) = dims.unwrap();
        Ok(BandSource { readers, width, height })
    }

    /// Width of every frame, in pixels.
    pub fn width(&self) -> usize { self.width }
    /// Height of every frame, in pixels.
    pub fn height(&self) -> usize { self.height }
    /// The number of frames, in the order the paths were given to `open`.
    pub fn frame_count(&self) -> usize { self.readers.len() }

    pub(crate) fn plane_kinds(&self) -> Vec<SampleKind> {
        self.readers.iter().map(|r| r.layout().kind).collect()
    }

    /// Source bytes `read_band` actually pulls off disk for one row, summed
    /// over every frame in this source: `width * bytes_per_sample` per
    /// frame, where `bytes_per_sample` is `bitpix.unsigned_abs() / 8` for a
    /// direct FITS reader and 4 (f32) for the decode-and-spill scratch
    /// fallback. This counts SOURCE bytes — the same bytes a `BandPlanes`
    /// buffer now holds, since Task 4 stopped widening on read.
    pub fn bytes_per_row(&self) -> usize {
        self.readers.iter().map(|r| self.width * r.layout().kind.bytes_per_sample()).sum()
    }

    /// Rows per band whose band buffers (one per frame, held in the SOURCE's
    /// own byte width — see [`BandPlanes`]) fit `budget_bytes`. Counts every
    /// frame's OWN bytes-per-row, so a BITPIX 16 set gets MORE rows than an
    /// f32 set for the same budget, on top of a fixed `width * 8` bytes of
    /// headroom (replacing the old `frame_count + 2` phantom-frame margin).
    /// That headroom is a bigger share of a small set's per-row cost, so the
    /// ratio is `(4n+8)/(2n+8)` for n frames, not a flat 2x: 1.5x at n=4,
    /// 1.93x at n=50 — asymptotically twice the rows, but only in the limit.
    ///
    /// Floor of 1: the floor must never override the budget (2026-08-02 audit
    /// I5) — at very large frame counts a 16-row floor grew band memory
    /// unbounded. One row per band is slow but bounded.
    pub fn band_rows_for_budget(&self, budget_bytes: usize) -> usize {
        let per_row: usize = self
            .readers
            .iter()
            .map(|r| self.width.saturating_mul(r.layout().kind.bytes_per_sample()))
            .sum::<usize>()
            .saturating_add(self.width.saturating_mul(8))
            .max(1);
        (budget_bytes / per_row).max(1)
    }

    /// Reads rows `[y0, y0+rows)` of every frame straight into `out`. See
    /// [`Self::read_band_with_progress`] for the full contract (positional,
    /// concurrent, `&self`-safe reads) — this is that method with progress
    /// ticking as a no-op, for the many callers (precal loads, cosmetic/
    /// light-cal single-few-frame reads, tests) that don't drive a progress
    /// bar and have no `EngineProgress` in scope.
    pub fn read_band(
        &self,
        y0: usize,
        rows: usize,
        out: &mut BandPlanes,
        concurrency: usize,
    ) -> Result<(), IntegrationError> {
        self.read_band_with_progress(y0, rows, out, concurrency, &|_| {}, &NEVER_CANCELLED)
    }

    /// Reads rows `[y0, y0+rows)` of every frame straight into `out`'s own
    /// per-frame byte buffers — no decode here any more (Task 4): BZERO/BSCALE
    /// and endianness are applied lazily by [`BandPlanes::sample`] /
    /// `decode_row_into` / `decode_frame_into` on read.
    ///
    /// `concurrency` comes from `IoPolicy` (Task 5) and is deliberately NOT
    /// the rayon pool's width. A rayon pool caps parallelism at its own
    /// thread count, which is derived from CPU cores — and a network mount is
    /// latency-bound, so it needs MORE outstanding reads than the machine has
    /// cores to fill the link at all. Scoped OS threads give a pool-independent
    /// count — `min(frame_count, concurrency)` in flight, exactly, via
    /// round-robin assignment (fix round 1, I2; a contiguous chunk split
    /// under-fills whenever `concurrency` doesn't divide the frame count) —
    /// cost ~10-20 us to spawn against a band read measured in seconds, and
    /// are safe to use from inside a `pool.install(..)` (they are not rayon
    /// workers, so they cannot deadlock against the pool that called in).
    /// Taking `&self` (not `&mut self`) is what makes that safe: several
    /// bands, or several frames of one band, can be read from the same
    /// shared `BandSource` at once because there is no cursor to race —
    /// every read through a `Reader` is positional.
    ///
    /// `on_bytes` (fix round 2, I2) is called with the byte count just read,
    /// once per frame, the instant that frame's positional read completes —
    /// including from inside the parallel workers below when `concurrency >
    /// 1`, each holding its own copy of the same `&on_bytes` reference. This
    /// is the only granularity below "one call per band" a reader has to
    /// give: once a set's bands are counted in single digits (Task 6 cut
    /// them from 40 to as few as 2), a caller that only hears from this
    /// method at band END has nothing to report for however long that one
    /// band takes. Never called from the per-pixel combine — only from this
    /// read loop, one call per (frame, band). `on_bytes` must be `Sync`
    /// because of that concurrent-worker use.
    ///
    /// `cancel` (review 2026-09-06 F2) is checked by every worker between
    /// frames, so a Cancel takes effect within one frame's read rather than
    /// one band's (a band can be gigabytes). A worker that hits a read error
    /// raises a shared abort so its siblings stop within one frame too — the
    /// caller is about to discard the band either way. A raised cancel comes
    /// back as `Cancelled` unless a real error happened first; the error wins,
    /// because it is the one the operator has to act on. A worker that
    /// skipped frames because of a cancel is always reported as `Cancelled`,
    /// never as `Ok` — the band is never left half-filled behind an `Ok`.
    pub fn read_band_with_progress(
        &self,
        y0: usize,
        rows: usize,
        out: &mut BandPlanes,
        concurrency: usize,
        on_bytes: &(dyn Fn(u64) + Sync),
        cancel: &AtomicBool,
    ) -> Result<(), IntegrationError> {
        assert_eq!(out.bufs.len(), self.readers.len());
        // `out`'s `width`/`kinds` are snapshotted once at `BandPlanes::new` and
        // never re-derived here, so a `BandPlanes` built from a DIFFERENT
        // `BandSource` with the same frame count would otherwise decode with
        // the wrong row stride and the wrong kinds — silently, no panic. The
        // frame-count check above cannot catch that; this one can, at debug
        // cost only (production never pays for it, same as any other
        // debug_assert invariant check in this crate).
        debug_assert_eq!(
            out.width, self.width,
            "read_band: BandPlanes width {} does not match this BandSource's width {} — \
             was `out` built from a different BandSource?",
            out.width, self.width
        );
        let w = self.width;
        if y0 + rows > self.height {
            return Err(IntegrationError::BadInput(format!("band {y0}+{rows} beyond height {}", self.height)));
        }
        out.rows = rows;

        let n = self.readers.len();
        // Fix round 1, M4: `n == 0` cannot happen through `BandSource::open`
        // (it rejects an empty path list before a `BandSource` ever exists),
        // but the guard used to be a `.max(1)` dressed up as protection while
        // still handing `per = n.div_ceil(workers) == 0` to a chunking call
        // that panics on it. An explicit early return says plainly what is
        // and isn't guaranteed, and costs nothing on the real path.
        if n == 0 {
            return Ok(());
        }
        let workers = concurrency.max(1).min(n);

        // Fix round 1, M3: every calibration/precal call site (light_cal.rs,
        // cosmetic.rs, `masters::load_precal_pixels`) and every test passes
        // `concurrency == 1` — 1-3 frame reads with no `IoPolicy` in scope
        // (spec §8, out of scope). Skip `thread::scope` entirely for that
        // case: it is a straight loop identical to what this method did
        // before this task, and `scope.spawn` panics if the OS refuses a new
        // thread, which would otherwise turn a bare single-frame read into a
        // new panic path for zero parallelism gained.
        if workers == 1 {
            // One reused raw-bytes scratch for every lane-kind (`F32Be`/
            // `F32Le`) frame in the band — Task 7 (Tier A W3): the pread
            // still needs a `&mut [u8]` destination, but the decode runs
            // ONCE here instead of once per sample on every later read, and
            // the scratch itself is dropped at the end of this call, never
            // held alongside the lane (see [`BandPlanes`]'s doc comment).
            let mut raw_scratch: Vec<u8> = Vec::new();
            for (i, reader) in self.readers.iter().enumerate() {
                if cancel.load(Ordering::Relaxed) {
                    return Err(IntegrationError::Cancelled);
                }
                let kind = reader.layout().kind;
                let bpp = kind.bytes_per_sample();
                let need = rows * w * bpp;
                if is_lane(kind) {
                    raw_scratch.resize(need, 0u8);
                    reader.read_rows(0, y0, &mut raw_scratch)?;
                    let lane = &mut out.lanes[i];
                    lane.resize(rows * w, 0.0);
                    kind.decode_run(&raw_scratch[..need], 0, lane);
                } else {
                    let buf = &mut out.bufs[i];
                    buf.resize(need, 0u8);
                    reader.read_rows(0, y0, buf)?;
                }
                on_bytes(need as u64);
            }
            return Ok(());
        }

        // Round-robin, not contiguous chunks (fix round 1, I2) — see
        // `round_robin_groups`'s doc comment. Always produces exactly
        // `workers` non-empty groups here (having passed the `workers == 1`
        // fast path above, and `workers` never exceeds `n`).
        let groups = round_robin_groups(
            self.readers
                .iter()
                .zip(out.bufs.iter_mut())
                .zip(out.lanes.iter_mut())
                .map(|((reader, buf), lane)| (reader, buf, lane)),
            workers,
        );

        let abort = AtomicBool::new(false);
        let abort = &abort;
        // Fix wave (whole-branch review F2/R6): a worker that bails because
        // `cancel` is raised must be reported as `Cancelled`, never as `Ok` —
        // relying on the post-join re-check below to catch a flag that could,
        // in principle, have been lowered again left the guarantee resting on
        // an unwritten assumption. `saw_cancel` makes it structural: any
        // worker that actually saw the cancel stamps it before returning, and
        // the final check ORs that in alongside its own fresh read of `cancel`.
        let saw_cancel = AtomicBool::new(false);
        let saw_cancel = &saw_cancel;
        let mut errors: Vec<IntegrationError> = Vec::new();
        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(workers);
            for group in groups {
                handles.push(scope.spawn(move || -> Result<(), IntegrationError> {
                    // This worker's own raw-bytes scratch (Task 7, Tier A
                    // W3) — reused across every lane-kind frame in its
                    // group, same "per-WORKER pair, grown, never freed"
                    // convention `RegisteredSource::fill_frame` already
                    // established for its own raw/src scratch pair.
                    let mut raw_scratch: Vec<u8> = Vec::new();
                    for (reader, buf, lane) in group {
                        if cancel.load(Ordering::Relaxed) {
                            saw_cancel.store(true, Ordering::Relaxed);
                            return Ok(());
                        }
                        if abort.load(Ordering::Relaxed) {
                            return Ok(());
                        }
                        let kind = reader.layout().kind;
                        let bpp = kind.bytes_per_sample();
                        let need = rows * w * bpp;
                        if is_lane(kind) {
                            raw_scratch.resize(need, 0u8);
                            if let Err(e) = reader.read_rows(0, y0, &mut raw_scratch) {
                                abort.store(true, Ordering::Relaxed);
                                return Err(e.into());
                            }
                            lane.resize(rows * w, 0.0);
                            kind.decode_run(&raw_scratch[..need], 0, lane);
                        } else {
                            buf.resize(need, 0u8);
                            if let Err(e) = reader.read_rows(0, y0, buf) {
                                abort.store(true, Ordering::Relaxed);
                                return Err(e.into());
                            }
                        }
                        on_bytes(need as u64);
                    }
                    Ok(())
                }));
            }
            for h in handles {
                match h.join() {
                    Ok(Err(e)) => errors.push(e),
                    // A panicked reader must surface as an error, never as a
                    // silently short band.
                    Err(_) => errors.push(IntegrationError::BadInput(
                        "a band reader thread panicked".into(),
                    )),
                    Ok(Ok(())) => {}
                }
            }
        });
        // Fix round 1, M2: report every discarded error, not just the one
        // returned below — losing three frames mid-read used to surface only
        // one of them, the other two leaving no trace, against the repo's
        // never-swallow-an-error rule.
        if !errors.is_empty() {
            let mut errors = errors.into_iter();
            let first = errors.next().unwrap();
            for e in errors {
                tracing::warn!(error = %e, "read_band: reader-thread failure discarded in favor of an earlier one");
            }
            return Err(first);
        }
        if cancel.load(Ordering::Relaxed) || saw_cancel.load(Ordering::Relaxed) {
            return Err(IntegrationError::Cancelled);
        }
        Ok(())
    }
}

/// One band of every frame, held in the SOURCE's own sample format.
///
/// Before 2026-09-06 the band was `Vec<Vec<f32>>`, so a BITPIX 16 camera file
/// was widened on the way in and every band cost twice what the data does.
/// Holding raw bytes halves band memory for the common case, which buys MORE
/// rows for the same budget — not a flat 2x (see [`BandSource::band_rows_for_budget`]
/// for the real, headroom-adjusted ratio), i.e. fewer read rounds. The
/// widening happens per sample inside the parallel combine, where it is
/// nearly free.
///
/// Per-frame band storage is one of two representations, chosen once per
/// frame by `is_lane` and never both at once for the same
/// frame (Task 7, Tier A W3): `bufs[frame]` — the source's own raw bytes,
/// decoded per sample/run by `SampleKind::decode`/`decode_run` exactly as
/// before — for every kind that stays on the old path, and `lanes[frame]`
/// — already-decoded f32 — for `F32Be`/`F32Le`, filled ONCE per band
/// (`BandSource::read_band_with_progress`'s lane arm, or
/// `RegisteredSource::read_band_with_progress`'s `put_lane`, which already
/// had the f32 in hand from `fill_frame` and no longer round-trips it
/// through bytes to get it there). A lane-kind frame's `bufs[frame]` is
/// left permanently empty (0 length, 0 capacity) — the two never grow
/// together, so this costs no more memory than the byte buffer alone did.
pub struct BandPlanes {
    bufs: Vec<Vec<u8>>,
    lanes: Vec<Vec<f32>>,
    kinds: Vec<SampleKind>,
    width: usize,
    rows: usize,
}

impl BandPlanes {
    /// Allocates the band buffers for `src`'s frames, each decoded according to its [`SampleKind`].
    pub fn new<S: super::source::FrameSource + ?Sized>(src: &S) -> BandPlanes {
        BandPlanes::with_kinds(src.plane_kinds(), src.width())
    }

    /// The number of frames in the band.
    pub fn frame_count(&self) -> usize { self.kinds.len() }
    /// The number of rows currently held per frame.
    pub fn rows(&self) -> usize { self.rows }

    /// One decoded sample. `idx` is `row_in_band * width + x`.
    #[inline]
    pub fn sample(&self, frame: usize, idx: usize) -> f32 {
        let kind = self.kinds[frame];
        if is_lane(kind) {
            self.lanes[frame][idx]
        } else {
            kind.decode(&self.bufs[frame], idx)
        }
    }

    /// Every frame's samples for one row of the band, frame-major:
    /// `dst[frame * width + x]`. `dst.len()` must be `frame_count * width`.
    pub fn decode_row_into(&self, row_in_band: usize, dst: &mut [f32]) {
        let w = self.width;
        assert_eq!(dst.len(), self.frame_count() * w, "decode_row_into: dst must be frame_count * width");
        for (i, kind) in self.kinds.iter().enumerate() {
            let out = &mut dst[i * w..(i + 1) * w];
            if is_lane(*kind) {
                out.copy_from_slice(&self.lanes[i][row_in_band * w..row_in_band * w + w]);
            } else {
                kind.decode_run(&self.bufs[i], row_in_band * w, out);
            }
        }
    }

    /// One frame's whole band. `dst.len()` must be `rows * width`.
    pub fn decode_frame_into(&self, frame: usize, dst: &mut [f32]) {
        assert_eq!(dst.len(), self.rows * self.width, "decode_frame_into: dst must be rows * width");
        let kind = self.kinds[frame];
        if is_lane(kind) {
            dst.copy_from_slice(&self.lanes[frame]);
        } else {
            kind.decode_run(&self.bufs[frame], 0, dst);
        }
    }

    /// A band buffer set for a source that is not a `BandSource` (a
    /// resampling source hands in its own per-frame kinds — always
    /// `SampleKind::F32Le`, the native little-endian f32 it writes).
    pub(crate) fn with_kinds(kinds: Vec<SampleKind>, width: usize) -> BandPlanes {
        let n = kinds.len();
        BandPlanes { bufs: vec![Vec::new(); n], lanes: vec![Vec::new(); n], kinds, width, rows: 0 }
    }

    pub(crate) fn width(&self) -> usize { self.width }

    pub(crate) fn set_rows(&mut self, rows: usize) { self.rows = rows; }

    /// One frame's already-decoded band, moved in whole (Task 7, Tier A
    /// W3) — `RegisteredSource::read_band_with_progress` calls this with
    /// the f32 samples `fill_frame` already produced (a materialized read
    /// or a warp, both f32-native), so the value never passes through
    /// bytes to get here. `data.len()` must be `rows() * width()` — M1 fix
    /// wave correction: the one caller carries no `debug_assert` of its
    /// own (it never did), so the check is HERE instead, test-only cost.
    pub(crate) fn put_lane(&mut self, frame: usize, data: Vec<f32>) {
        debug_assert_eq!(
            data.len(),
            self.rows * self.width,
            "put_lane: frame {frame}'s band is {} samples, expected rows({}) * width({})",
            data.len(),
            self.rows,
            self.width,
        );
        self.lanes[frame] = data;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fits_writer::write_fits_f32;
    use std::io::Write;

    /// Fix round 1, I2: a contiguous `n.div_ceil(workers)`-sized chunk split
    /// gives FEWER than `workers` non-empty chunks whenever `workers` does
    /// not divide `n` evenly. The reviewer's exact example: 100 items at 32
    /// workers used to give chunks of `ceil(100/32) = 4`, hence only
    /// `ceil(100/4) = 25` non-empty chunks — a 22% shortfall on exactly the
    /// network read-concurrency case this exists for (`n=100, c=32` do not
    /// divide evenly, unlike the 1/4/10/20-reader timing sweep, which can't
    /// show this because every one of those divides 100 evenly). This is a
    /// direct assertion on the grouping itself, not a timing measurement.
    #[test]
    fn round_robin_groups_never_under_fills_a_non_divisor_pair() {
        let groups = round_robin_groups(0..100usize, 32);
        assert_eq!(groups.len(), 32, "one Vec per worker, always");
        assert_eq!(
            groups.iter().filter(|g| !g.is_empty()).count(),
            32,
            "every one of the 32 workers must get at least one item — the old contiguous \
             chunk split only ever populated 25 of them for this exact (n, workers) pair"
        );
        // Every item lands in exactly one group: none dropped, none duplicated.
        let mut seen: Vec<usize> = groups.into_iter().flatten().collect();
        seen.sort_unstable();
        assert_eq!(seen, (0..100).collect::<Vec<_>>());
    }

    fn f32_fixture(dir: &std::path::Path, name: &str, w: usize, h: usize, fill: impl Fn(usize, usize) -> f32) -> std::path::PathBuf {
        let mut data = vec![0f32; w * h];
        for y in 0..h { for x in 0..w { data[y * w + x] = fill(x, y); } }
        let p = dir.join(name);
        write_fits_f32(&p, w, h, 1, &data, &[]).unwrap();
        p
    }

    /// Minimal BITPIX=16 writer (unsigned convention: BZERO=32768, BSCALE=1)
    /// so the u16 fast path is covered without real camera files.
    fn u16_fixture(dir: &std::path::Path, name: &str, w: usize, h: usize, val: u16) -> std::path::PathBuf {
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
        ] { header.extend_from_slice(line.as_bytes()); }
        header.resize(2880, b' ');
        let mut f = std::fs::File::create(&p).unwrap();
        f.write_all(&header).unwrap();
        let raw: i16 = (val as i32 - 32768) as i16; // stored = (phys - BZERO)/BSCALE
        let mut data = Vec::with_capacity(w * h * 2);
        for _ in 0..w * h { data.extend_from_slice(&raw.to_be_bytes()); }
        let pad = (2880 - data.len() % 2880) % 2880;
        data.extend(std::iter::repeat(0u8).take(pad));
        f.write_all(&data).unwrap();
        p
    }

    /// A FITS file that has no `Layout` (a `NAXIS3` of 2 on an otherwise
    /// ordinary 2D f32 image) but that `astroimage::stored::read_stored` (the
    /// decode-and-spill fallback's reader) reads without complaint, since
    /// `NAXIS < 3` makes it ignore NAXIS3 entirely. The cheapest of the
    /// routes to the fallback (a >65-block header, another `NAXIS` or
    /// `BITPIX` take it too): no XISF, no header padding, no RGB (which
    /// would trip `spill`'s own channels-must-be-1 check).
    fn f32_needs_spill_fixture(dir: &std::path::Path, name: &str, w: usize, h: usize, fill: impl Fn(usize, usize) -> f32) -> std::path::PathBuf {
        let p = dir.join(name);
        let mut header = Vec::new();
        for line in [
            format!("{:<80}", "SIMPLE  =                    T"),
            format!("{:<80}", format!("BITPIX  = {:>20}", -32)),
            format!("{:<80}", format!("NAXIS   = {:>20}", 2)),
            format!("{:<80}", format!("NAXIS1  = {:>20}", w)),
            format!("{:<80}", format!("NAXIS2  = {:>20}", h)),
            // The bogus card: a `Layout` requires `naxis3 == 1` (its
            // default when the card is absent) whenever `naxis == 2`.
            // `NAXIS < 3` means `astroimage`'s reader ignores this entirely.
            format!("{:<80}", format!("NAXIS3  = {:>20}", 2)),
            format!("{:<80}", "END"),
        ] { header.extend_from_slice(line.as_bytes()); }
        header.resize(2880, b' ');
        let mut f = std::fs::File::create(&p).unwrap();
        f.write_all(&header).unwrap();
        let mut data = Vec::with_capacity(w * h * 4);
        for y in 0..h { for x in 0..w { data.extend_from_slice(&fill(x, y).to_be_bytes()); } }
        let pad = (2880 - data.len() % 2880) % 2880;
        data.extend(std::iter::repeat(0u8).take(pad));
        f.write_all(&data).unwrap();
        p
    }

    /// Fix round 1, I1 (round 2): pins the two-phase probe/spill shape
    /// end-to-end through the PUBLIC `open`/`read_band` API. The only
    /// existing spill test, `concurrent_spills_at_same_idx_never_cross_contaminate`,
    /// calls the private `spill` directly and so proves nothing
    /// about `ProbeOutcome::NeedsSpill`/`probe_one` or about which thread
    /// ends up running the spill.
    ///
    /// Two things are pinned, at `concurrency = 4` so the real multi-worker
    /// probe path runs:
    /// - FUNCTIONAL: the spilled frame's pixels come back correct AT ITS
    ///   ORIGINAL INDEX (placed non-edge — index 2 of 5 — so a reordering
    ///   bug would not hide at a first/last boundary), alongside its
    ///   ordinary neighbours.
    /// - STRUCTURAL, the one that actually protects I1: a functional-only
    ///   test would still pass if someone moved the spill back onto a probe
    ///   worker — it only checks pixels, and the spill produces byte-identical
    ///   output regardless of which thread runs it. `spill_thread_for`
    ///   (backed by the `#[cfg(test)]`-only `SPILL_THREAD_LOG` hook in
    ///   `spill`) asserts the spill ran on THIS test's own
    ///   thread — `open`'s single-threaded post-join assembly loop — never
    ///   on a probe worker.
    #[test]
    fn decode_and_spill_runs_on_the_caller_not_a_probe_worker() {
        let dir = tempfile::tempdir().unwrap();
        let (w, h) = (16, 12);
        let spilled_path = dir.path().join("spilled.fits");
        let bases = [0.0f32, 1000.0, 5000.0, 2000.0, 3000.0];
        let paths = vec![
            f32_fixture(dir.path(), "a.fits", w, h, move |x, y| bases[0] + (y * w + x) as f32),
            f32_fixture(dir.path(), "b.fits", w, h, move |x, y| bases[1] + (y * w + x) as f32),
            // Non-edge position — index 2 of 5 — where a probe/spill
            // ordering bug would not hide the way it might at index 0 or 4.
            f32_needs_spill_fixture(dir.path(), "spilled.fits", w, h, move |x, y| bases[2] + (y * w + x) as f32),
            f32_fixture(dir.path(), "c.fits", w, h, move |x, y| bases[3] + (y * w + x) as f32),
            f32_fixture(dir.path(), "d.fits", w, h, move |x, y| bases[4] + (y * w + x) as f32),
        ];
        assert_eq!(paths[2], spilled_path);

        let src = BandSource::open(&paths, dir.path(), 4).unwrap();
        let mut planes = BandPlanes::new(&src);
        src.read_band(0, h, &mut planes, 4).unwrap();

        // Functional: every frame's pixels are correct at its ORIGINAL index.
        for (i, &base) in bases.iter().enumerate() {
            for y in 0..h {
                for x in 0..w {
                    assert_eq!(
                        planes.sample(i, y * w + x),
                        base + (y * w + x) as f32,
                        "frame {i} ({x},{y}): pixel mismatch — a probe/spill ordering bug would show up here"
                    );
                }
            }
        }

        // Structural: the spill ran on THIS test's own thread, never a probe
        // worker — the assertion a functional-only pixel check cannot make.
        let spill_thread = spill_thread_for(&spilled_path)
            .expect("spill must have run exactly once for this fixture");
        assert_eq!(
            spill_thread,
            std::thread::current().id(),
            "the decode-and-spill fallback must run on open()'s single-threaded assembly loop, \
             never on a probe worker thread (fix round 1, I1)"
        );
    }

    #[test]
    fn bands_are_read_positionally_from_a_shared_source() {
        // Reads must be positional: `pread` per frame, no shared cursor, so
        // the frames can be filled in parallel. Pinned by reading the SAME
        // source twice from a shared reference — which does not compile
        // against a `&mut self` reader, and would interleave cursors against
        // a seeking one.
        let dir = tempfile::tempdir().unwrap();
        let paths: Vec<_> = (0..8)
            .map(|i| f32_fixture(dir.path(), &format!("p{i}.fits"), 64, 40, move |x, y| (i * 10_000 + y * 64 + x) as f32))
            .collect();
        let src = BandSource::open(&paths, dir.path(), 4).unwrap();

        let read = |y0: usize, rows: usize| {
            let mut planes = BandPlanes::new(&src);
            src.read_band(y0, rows, &mut planes, 4).unwrap();
            (0..planes.frame_count())
                .map(|f| (0..rows * 64).map(|i| planes.sample(f, i)).collect::<Vec<_>>())
                .collect::<Vec<_>>()
        };

        let a = read(8, 4);
        let b = read(8, 4);
        assert_eq!(a, b, "the same band must read identically — a shared cursor would drift");
        for (f, plane) in a.iter().enumerate() {
            assert_eq!(plane[0], (f * 10_000 + 8 * 64) as f32, "frame {f} row 8 col 0");
        }

        // Two bands read concurrently off the same &BandSource.
        let (c, d) = rayon::join(|| read(0, 4), || read(20, 4));
        assert_eq!(c[3][0], (3 * 10_000) as f32);
        assert_eq!(d[3][0], (3 * 10_000 + 20 * 64) as f32);
    }

    #[test]
    fn planes_decode_identically_to_the_old_f32_path() {
        let dir = tempfile::tempdir().unwrap();
        let p1 = f32_fixture(dir.path(), "a.fits", 32, 24, |x, y| (y * 32 + x) as f32);
        let p2 = u16_fixture(dir.path(), "b.fits", 32, 24, 1000);
        let src = BandSource::open(&[p1, p2], dir.path(), 1).unwrap();
        let mut planes = BandPlanes::new(&src);
        src.read_band(10, 4, &mut planes, 1).unwrap();

        assert_eq!(planes.frame_count(), 2);
        assert_eq!(planes.rows(), 4);
        // frame 0: f32 gradient; row 10 col 0 is 10*32
        assert_eq!(planes.sample(0, 0), (10 * 32) as f32);
        assert_eq!(planes.sample(0, 4 * 32 - 1), (13 * 32 + 31) as f32);
        // frame 1: BITPIX 16 with BZERO 32768 — physical value, not stored
        assert_eq!(planes.sample(1, 0), 1000.0);

        // decode_row_into agrees with sample(), frame-major
        let mut row = vec![0f32; 2 * 32];
        planes.decode_row_into(2, &mut row);
        for x in 0..32 {
            assert_eq!(row[x], planes.sample(0, 2 * 32 + x), "frame 0 col {x}");
            assert_eq!(row[32 + x], planes.sample(1, 2 * 32 + x), "frame 1 col {x}");
        }

        // decode_frame_into agrees too
        let mut whole = vec![0f32; 4 * 32];
        planes.decode_frame_into(0, &mut whole);
        for i in 0..4 * 32 {
            assert_eq!(whole[i], planes.sample(0, i), "sample {i}");
        }
    }

    /// Task 7 (Tier A W3) pin, written against the UNCHANGED code first:
    /// `F32Be`'s band is now decoded ONCE into an f32 lane at fill time
    /// (`BandSource::read_band_with_progress`'s lane arm) instead of once
    /// per sample on every `sample`/`decode_row_into`/`decode_frame_into`
    /// call. The oracle here is `SampleKind::decode` called directly on the
    /// file's own raw bytes — a function this task does not touch — so a
    /// match proves the lane reproduces exactly what the untouched
    /// per-sample decode always has, `to_bits`, for a spread of
    /// pathological bit patterns a real calibrated/materialized frame can
    /// legally carry: signed zero, ±Inf, a quiet AND a signalling NaN (with
    /// a nonzero payload, positive and negative), the smallest and largest
    /// subnormals, and the f32 extremes — plus ordinary values. Two rows,
    /// the second a reversal of the first, so `decode_run`'s row-stride
    /// indexing is exercised too, not just sample 0 of a single row.
    #[test]
    fn f32be_lane_matches_direct_decode_for_pathological_bit_patterns() {
        let dir = tempfile::tempdir().unwrap();
        let patterns: Vec<f32> = vec![
            0.0,
            -0.0,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::from_bits(0x7fc0_0001), // quiet NaN, payload 1
            f32::from_bits(0x7f80_0001), // signalling NaN, payload 1
            f32::from_bits(0xffc0_0001), // negative quiet NaN, payload 1
            f32::from_bits(0x0000_0001), // smallest positive subnormal
            f32::from_bits(0x8000_0001), // smallest negative subnormal
            f32::from_bits(0x007f_ffff), // largest subnormal
            f32::MIN_POSITIVE,
            f32::MAX,
            f32::MIN,
            1.0,
            -1.0,
            12345.625,
            -876.5,
        ];
        let w = patterns.len();
        let h = 2;
        let mut data = vec![0f32; w * h];
        data[..w].copy_from_slice(&patterns);
        for (x, &v) in patterns.iter().rev().enumerate() {
            data[w + x] = v;
        }
        let path = f32_fixture(dir.path(), "pathological.fits", w, h, |x, y| data[y * w + x]);

        let src = BandSource::open(&[path.clone()], dir.path(), 1).unwrap();
        let mut planes = BandPlanes::new(&src);
        src.read_band(0, h, &mut planes, 1).unwrap();

        // The oracle: decode the file's own raw bytes directly, bypassing
        // `BandPlanes`/the lane entirely.
        let layout = *Reader::open(&path).unwrap().layout();
        let kind = layout.kind;
        assert!(is_lane(kind), "fixture must exercise the lane path — got {kind:?}");
        let raw = std::fs::read(&path).unwrap();
        let raw_data = &raw[layout.data_offset as usize..];

        for y in 0..h {
            for x in 0..w {
                let idx = y * w + x;
                let want = kind.decode(raw_data, idx);
                let got = planes.sample(0, idx);
                assert_eq!(
                    got.to_bits(),
                    want.to_bits(),
                    "sample ({x},{y}): lane bit pattern {:#x} != direct-decode bit pattern {:#x}",
                    got.to_bits(),
                    want.to_bits(),
                );
            }
        }

        // decode_row_into / decode_frame_into must agree bit-for-bit too —
        // not just the scalar `sample()` path.
        let mut row = vec![0f32; w];
        for y in 0..h {
            planes.decode_row_into(y, &mut row);
            for x in 0..w {
                assert_eq!(row[x].to_bits(), planes.sample(0, y * w + x).to_bits(), "decode_row_into ({x},{y})");
            }
        }
        let mut whole = vec![0f32; w * h];
        planes.decode_frame_into(0, &mut whole);
        for i in 0..w * h {
            assert_eq!(whole[i].to_bits(), planes.sample(0, i).to_bits(), "decode_frame_into sample {i}");
        }
    }

    /// Task 7 (Tier A W3) pin for the OTHER lane producer:
    /// `RegisteredSource::read_band_with_progress` no longer encodes its
    /// already-decoded f32 samples to little-endian bytes just to have
    /// `BandPlanes` decode them straight back (`put_lane` moves the f32
    /// `Vec` in directly) — this pins `put_lane`'s contract in isolation,
    /// at the `BandPlanes`/`SampleKind::F32Le` level, with no disk I/O and
    /// no dependency on `RegisteredSource`'s own warp/materialize
    /// machinery: whatever comes back from `sample`/`decode_row_into`/
    /// `decode_frame_into` for an `F32Le` frame is bit-for-bit what was
    /// put in, for the same pathological patterns as the `F32Be` pin above
    /// (`F32Le`'s `decode` has no bzero/bscale arithmetic at all — pure
    /// byte reassembly — so this is the direct check that `put_lane`
    /// itself introduces no transformation, not even one `decode` would
    /// have been a no-op for).
    #[test]
    fn f32le_lane_put_directly_round_trips_bit_for_bit() {
        let patterns: Vec<f32> = vec![
            0.0,
            -0.0,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::from_bits(0x7fc0_0001),
            f32::from_bits(0x7f80_0001),
            f32::from_bits(0xffc0_0001),
            f32::from_bits(0x0000_0001),
            f32::from_bits(0x8000_0001),
            f32::from_bits(0x007f_ffff),
            f32::MIN_POSITIVE,
            f32::MAX,
            f32::MIN,
            1.0,
            -1.0,
            12345.625,
            -876.5,
        ];
        let w = patterns.len();
        let h = 2;
        let mut data = vec![0f32; w * h];
        data[..w].copy_from_slice(&patterns);
        for (x, &v) in patterns.iter().rev().enumerate() {
            data[w + x] = v;
        }

        let mut planes = BandPlanes::with_kinds(vec![SampleKind::F32Le], w);
        planes.set_rows(h);
        planes.put_lane(0, data.clone());

        for i in 0..w * h {
            assert_eq!(
                planes.sample(0, i).to_bits(),
                data[i].to_bits(),
                "sample {i}: put_lane must round-trip bit-for-bit"
            );
        }

        let mut row = vec![0f32; w];
        for y in 0..h {
            planes.decode_row_into(y, &mut row);
            for x in 0..w {
                assert_eq!(row[x].to_bits(), data[y * w + x].to_bits(), "decode_row_into ({x},{y})");
            }
        }
        let mut whole = vec![0f32; w * h];
        planes.decode_frame_into(0, &mut whole);
        for i in 0..w * h {
            assert_eq!(whole[i].to_bits(), data[i].to_bits(), "decode_frame_into sample {i}");
        }
    }

    #[test]
    fn u16_sources_get_more_rows_than_f32_sources() {
        let dir = tempfile::tempdir().unwrap();
        let u16s: Vec<_> = (0..4)
            .map(|i| u16_fixture(dir.path(), &format!("u{i}.fits"), 100, 200, 500))
            .collect();
        let f32s: Vec<_> = (0..4)
            .map(|i| f32_fixture(dir.path(), &format!("f{i}.fits"), 100, 200, |_, _| 1.0))
            .collect();
        let budget = 1024 * 1024;
        let u_rows = BandSource::open(&u16s, dir.path(), 1).unwrap().band_rows_for_budget(budget);
        let f_rows = BandSource::open(&f32s, dir.path(), 1).unwrap().band_rows_for_budget(budget);
        assert!(
            u_rows > f_rows,
            "BITPIX 16 bands are half the bytes of f32 bands, so the same budget must buy more rows: {u_rows} vs {f_rows}"
        );
    }

    #[test]
    fn band_rows_floor_never_overrides_budget() {
        // Width 9576 matches the real corpus that surfaced the bug (2026-08-02
        // audit I5); this fixture uses a small frame count (4), not that
        // corpus's actual ~3000, since only the per-row width drives the
        // formula under test. One row per band is slow but bounded; the floor
        // must yield to the budget regardless of frame count.
        let dir = tempfile::tempdir().unwrap();
        let paths: Vec<_> = (0..4)
            .map(|i| u16_fixture(dir.path(), &format!("t{i}.fits"), 9576, 8, 1))
            .collect();
        let src = BandSource::open(&paths, dir.path(), 1).unwrap();
        assert_eq!(src.band_rows_for_budget(1), 1, "budget of 1 byte still yields exactly one row");
    }

    #[test]
    fn dimension_mismatch_rejected() {
        let dir = tempfile::tempdir().unwrap();
        let p1 = f32_fixture(dir.path(), "a.fits", 32, 24, |_, _| 0.0);
        let p2 = f32_fixture(dir.path(), "b.fits", 16, 24, |_, _| 0.0);
        assert!(matches!(BandSource::open(&[p1, p2], dir.path(), 1), Err(IntegrationError::BadInput(_))));
    }

    #[test]
    fn concurrent_spills_at_same_idx_never_cross_contaminate() {
        // Root cause: `idx` is a per-`BandSource::open`-call frame index that
        // restarts at 0 every call, so two concurrent builds racing the
        // decode-and-spill fallback (e.g. both integrating their first
        // XISF/nonstandard frame) can land on `idx == 0` at the same time.
        // Before the fix that meant an identical scratch path
        // (`athint_scratch_{pid}_{idx}.f32`) — one thread's create/write
        // could race the other's read/rename, silently corrupting pixels.
        //
        // Crafting a real non-FITS/fallback-triggering fixture is heavy, so
        // this pins the fix at the actual seam: call the private
        // `spill` helper directly from two threads with the
        // SAME `idx`, many times, each spilling a distinct known fill value,
        // and assert every read-back is exactly its own thread's value —
        // never the other thread's, and never garbage from a torn write.
        let scratch = tempfile::tempdir().unwrap();
        let scratch_dir = scratch.path().to_path_buf();

        let run = |tag: f32, scratch_dir: PathBuf| {
            let fixtures = tempfile::tempdir().unwrap();
            for i in 0..25 {
                let p = f32_fixture(fixtures.path(), &format!("f{i}.fits"), 12, 10, move |_, _| tag);
                let (mut file, w, h) = spill(&p, &scratch_dir, 0).unwrap();
                let mut buf = vec![0u8; w * h * 4];
                std::io::Read::read_exact(&mut file, &mut buf).unwrap();
                for c in buf.chunks_exact(4) {
                    let v = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                    assert_eq!(v, tag, "read back the other thread's (or torn) scratch data");
                }
            }
        };

        let (sd1, sd2) = (scratch_dir.clone(), scratch_dir.clone());
        let t1 = std::thread::spawn(move || run(1.0, sd1));
        let t2 = std::thread::spawn(move || run(2.0, sd2));
        t1.join().unwrap();
        t2.join().unwrap();
    }

    #[test]
    fn probe_bitpix_reports_source_depth() {
        let dir = tempfile::tempdir().unwrap();
        let f32_file = f32_fixture(dir.path(), "float.fits", 8, 8, |_, _| 1.0);
        assert_eq!(probe_bitpix(&f32_file), Some(-32));
        let u16_file = u16_fixture(dir.path(), "u16.fits", 8, 8, 1000);
        assert_eq!(probe_bitpix(&u16_file), Some(16));
        // Unreadable / non-FITS: None, so callers keep their own default rather
        // than acting on a guessed depth.
        assert_eq!(probe_bitpix(&dir.path().join("missing.fits")), None);
        let not_fits = dir.path().join("notfits.bin");
        std::fs::write(&not_fits, vec![0u8; 4096]).unwrap();
        assert_eq!(probe_bitpix(&not_fits), None);
    }

    #[test]
    fn bytes_per_row_counts_source_bytes_not_widened_f32() {
        let dir = tempfile::tempdir().unwrap();
        // f32 (BITPIX=-32): 4 bytes/sample, source == widened width.
        let f32_file = f32_fixture(dir.path(), "float.fits", 10, 4, |_, _| 1.0);
        // u16 (BITPIX=16): 2 bytes/sample on disk, even though the decoded
        // sample is f32.
        let u16_file = u16_fixture(dir.path(), "u16.fits", 10, 4, 1000);
        let src = BandSource::open(&[f32_file, u16_file], dir.path(), 1).unwrap();
        assert_eq!(src.bytes_per_row(), 10 * 4 + 10 * 2);
    }

    /// Review 2026-09-06 F2: the read workers never looked at the caller's
    /// cancel flag, so a Cancel waited for the whole band — ~25 s on a 4 GiB
    /// band at 175 MB/s, and seen live (cancel 19:04:07, stop 19:04:13).
    #[test]
    fn read_band_stops_within_one_frame_of_a_cancel() {
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
        let dir = tempfile::tempdir().unwrap();
        let paths: Vec<_> = (0..6)
            .map(|i| f32_fixture(dir.path(), &format!("c{i}.fits"), 8, 8, move |_, _| i as f32))
            .collect();
        let src = BandSource::open(&paths, dir.path(), 1).unwrap();
        let mut planes = BandPlanes::new(&src);
        let cancel = AtomicBool::new(false);
        let frames_read = AtomicUsize::new(0);
        // Raise the flag from inside the first frame's tick: frame 2 must not be read.
        let on_bytes = |_: u64| {
            frames_read.fetch_add(1, Ordering::Relaxed);
            cancel.store(true, Ordering::Relaxed);
        };
        let r = src.read_band_with_progress(0, 8, &mut planes, 1, &on_bytes, &cancel);
        assert!(matches!(r, Err(IntegrationError::Cancelled)), "got {r:?}");
        assert_eq!(frames_read.load(Ordering::Relaxed), 1, "a cancel raised after frame 1 must stop before frame 2");
    }

    #[test]
    fn read_band_honours_a_cancel_under_concurrency() {
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
        let dir = tempfile::tempdir().unwrap();
        let paths: Vec<_> = (0..32)
            .map(|i| f32_fixture(dir.path(), &format!("p{i}.fits"), 8, 8, move |_, _| i as f32))
            .collect();
        let src = BandSource::open(&paths, dir.path(), 4).unwrap();
        let mut planes = BandPlanes::new(&src);
        let cancel = AtomicBool::new(true); // raised before the read starts
        let frames_read = AtomicUsize::new(0);
        let on_bytes = |_: u64| { frames_read.fetch_add(1, Ordering::Relaxed); };
        let r = src.read_band_with_progress(0, 8, &mut planes, 4, &on_bytes, &cancel);
        assert!(matches!(r, Err(IntegrationError::Cancelled)), "got {r:?}");
        assert_eq!(frames_read.load(Ordering::Relaxed), 0, "no worker may read a frame past a raised flag");
    }

    #[test]
    fn open_returns_cancelled_when_the_flag_is_already_raised() {
        use std::sync::atomic::AtomicBool;
        let dir = tempfile::tempdir().unwrap();
        let paths: Vec<_> = (0..8)
            .map(|i| f32_fixture(dir.path(), &format!("o{i}.fits"), 8, 8, move |_, _| i as f32))
            .collect();
        let cancel = AtomicBool::new(true);
        let r = BandSource::open_with_cancel(&paths, dir.path(), 4, &cancel);
        assert!(matches!(r, Err(IntegrationError::Cancelled)), "got {:?}", r.err());
    }

    /// Review 2026-09-06 F6: The probe opened the file for its header and
    /// `probe_one` opened it AGAIN for the reader. The handle is reused now;
    /// this pins that a reader built from the probe's own handle still reads
    /// the right bytes at the right offset (the header read left the cursor
    /// past the header, which must not matter to a positional reader).
    #[test]
    fn a_reader_built_from_the_probe_handle_reads_the_data_section() {
        let dir = tempfile::tempdir().unwrap();
        let p = f32_fixture(dir.path(), "h.fits", 16, 4, |x, y| (y * 16 + x) as f32);
        let src = BandSource::open(&[p], dir.path(), 1).unwrap();
        let mut planes = BandPlanes::new(&src);
        src.read_band(2, 2, &mut planes, 1).unwrap();
        assert_eq!(planes.sample(0, 0), (2 * 16) as f32, "row 2 col 0");
        assert_eq!(planes.sample(0, 2 * 16 - 1), (3 * 16 + 15) as f32, "row 3 col 15");
    }
}
