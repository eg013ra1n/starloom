//! The per-frame registration driver: read a calibrated frame's size through
//! `PlaneReader`, take its registration stars from the frame's stored star list (spec 5.3; no detection runs
//! here), align onto the reference's stars, and turn the outcome into a `registration_results` row.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use tracing::{debug, warn};

use super::align::{
    align_traced, model_name, AlignError, Alignment, DistortionFit, SeedKind, SeedPolicy, SeedTrail,
};
use super::detect::{stars_from_fits, Star};
use super::RegistrationConfig;
use crate::geometry::{Linear, LinearKind, PixelMap};
use crate::integration::plane_reader::PlaneReader;
use crate::integration::IntegrationError;
use crate::stacking::psf_signal::StarFit;

/// The reference frame's registration stars and its size.
#[derive(Debug, Clone)]
pub struct ReferenceStars {
    /// The reference's registration stars, brightest first.
    pub stars: Vec<Star>,
    /// Reference width in pixels.
    pub width: usize,
    /// Reference height in pixels.
    pub height: usize,
}

impl From<&DetectedStars> for ReferenceStars {
    fn from(d: &DetectedStars) -> Self {
        ReferenceStars {
            stars: d.stars.clone(),
            width: d.width,
            height: d.height,
        }
    }
}

/// One frame's registration stars, read from its stored star list (perf tier 1 Task 9,
/// `register_frame`'s split half). Nothing is detected: the stars depend only on the frame's
/// own list and `cfg.registration` — never on a reference — so this
/// value is reusable verbatim for as many registration attempts as a
/// caller likes; `crate::stacking::run`'s two-pass dry pass caches one
/// of these per frame instead of re-reading and re-detecting the same
/// pixels for the persisting pass that follows it.
///
/// `read_ms`/`detect_ms` are the read+detect cost [`detect_frame_stars`]
/// measured to PRODUCE this value — carried here (rather than threaded as
/// extra parameters) so a caller holding an `Arc<DetectedStars>` from
/// earlier can still recover them (`register_frame` uses them to keep
/// `FrameRegistration::duration_ms` reporting the whole frame's cost).
/// [`register_detected`] does not read them: see its own doc comment for
/// why its own logged `read_ms`/`detect_ms` are unconditionally `0`.
///
/// `path` (fix round 1, Important finding 1) is the subject's own path —
/// carried for the same reason: [`register_detected`] has no `Path`
/// parameter of its own (its 6-argument signature is unchanged from the
/// brief), so without this field its `"frame registered"`/`"registration
/// warning"`/`"frame registration failed"` events would carry no
/// identifying field at all when fired from inside the Register fan-out's
/// scoped worker threads, which have no span context either.
#[derive(Debug, Clone)]
pub struct DetectedStars {
    /// The frame's registration stars, brightest first.
    pub stars: Vec<Star>,
    /// Frame width in pixels.
    pub width: usize,
    /// Frame height in pixels.
    pub height: usize,
    /// Time spent reading the frame's header (its size), in milliseconds.
    pub read_ms: u64,
    /// Time spent turning the frame's star list into registration stars, in milliseconds.
    pub detect_ms: u64,
    /// The frame's file path (carried for log lines).
    pub path: PathBuf,
}

/// Test-only call log (perf tier 1 Task 9): every real call to
/// [`detect_frame_stars`] appends the path it was called with. A run-level
/// test can snapshot its length before and after a pipeline stage and
/// filter the new entries by path prefix (every test fixture writes its
/// calibrated frames under its own unique `tempfile::TempDir`) to prove a
/// frame's pixels are read and detected AT MOST ONCE across a run — a
/// cache hit in [`crate::stacking::run`]'s two-pass dry-pass cache reuses a
/// previously detected `Arc<DetectedStars>` and never reaches this
/// function at all.
///
/// A plain `AtomicUsize` was tried first and rejected: `cargo test`'s
/// default parallelism runs many OTHER `stacking::register`/`stacking::run`
/// tests' own `detect_frame_stars` calls concurrently with any one test's
/// measurement window, so a bare process-wide count is not that test's own
/// count — confirmed empirically (a raw counter delta read 7 where a
/// single-threaded run of the same test read 6, `--test-threads=8` over
/// just `stacking::run::` reproduced it every time). Logging the PATH
/// instead of just counting lets a test filter down to calls that are
/// provably its own, immune to how many other tests happen to be
/// registering frames at the same wall-clock moment.
#[cfg(any(test, feature = "test-support"))]
// doc(hidden): an SL-17 test hook (test-support)
#[doc(hidden)]
pub static DETECT_FRAME_STARS_LOG: std::sync::Mutex<Vec<std::path::PathBuf>> =
    std::sync::Mutex::new(Vec::new());

/// One frame's registration verdict against the reference: its size, how many stars were found and either the
/// fitted alignment or why it failed.
#[derive(Debug, Clone)]
pub struct FrameRegistration {
    /// Frame width in pixels.
    pub width: usize,
    /// Frame height in pixels.
    pub height: usize,
    /// Registration stars found on the subject.
    pub detections: usize,
    /// The fitted alignment, or the reason the frame could not be registered.
    pub outcome: Result<Alignment, AlignError>,
    /// Wall time spent on this frame's registration, in milliseconds (including the read and detection time
    /// when it was measured).
    pub duration_ms: u64,
}

/// The reference frame's registration stars, read from its stored star list (spec 5.3): `fits` is the frame's list
/// and `whole` its stored flag. Every accepted fit of a whole list is read, the fits with the `BLOCK` bit of a list
/// that is not whole (see [`stars_from_fits`]); a mono or an OSC frame alike, as the list's positions are native
/// pixels. Only the file's header is read, for its size.
pub fn reference_stars(
    path: &Path,
    cfg: &RegistrationConfig,
    fits: &[StarFit],
    whole: bool,
) -> Result<ReferenceStars, IntegrationError> {
    let t = Instant::now();
    let reader = PlaneReader::open(path)?;
    let (width, height) = (reader.width(), reader.height());
    let read_ms = t.elapsed().as_millis() as u64;
    let t = Instant::now();
    let stars = stars_from_fits(fits, whole, &cfg.detection, cfg.max_stars);
    let detect_ms = t.elapsed().as_millis() as u64;
    debug!(
        path = %path.display(),
        detections = stars.len(),
        read_ms,
        detect_ms,
        star_source = "fits",
        "reference stars detected"
    );
    Ok(ReferenceStars {
        stars,
        width,
        height,
    })
}

/// Read one subject's registration stars from its stored star list: the I/O half of [`register_frame`], split out
/// (perf tier 1 Task 9) so a caller that already knows the frame will be registered more than once (the two-pass
/// dry pass, then the persisting pass) reads it exactly ONCE and reuses the result. Depends only on `path`'s header,
/// the list and `cfg` - never on a reference - which is what makes that reuse safe.
///
/// `fits` is the frame's list (the accepted fits of its one star list, a mono or an OSC frame alike) and `whole` its
/// stored flag: every accepted fit of a whole list is read, the fits with the `BLOCK` bit of a list that is not whole
/// (spec 5.3; [`stars_from_fits`]). No pixel is read, only the header for the frame's size. A list that gives too few
/// stars returns them as they are and registration takes the too-few-stars outcome.
///
/// Logs its own `"frame stars detected"` debug (path, detections, and the read/list split), the ONE place that timing
/// is captured; [`register_detected`]'s own log line does not repeat it.
pub fn detect_frame_stars(
    path: &Path,
    cfg: &RegistrationConfig,
    fits: &[StarFit],
    whole: bool,
) -> Result<DetectedStars, IntegrationError> {
    #[cfg(any(test, feature = "test-support"))]
    DETECT_FRAME_STARS_LOG
        .lock()
        .unwrap()
        .push(path.to_path_buf());
    let t = Instant::now();
    let reader = PlaneReader::open(path)?;
    let (width, height) = (reader.width(), reader.height());
    let read_ms = t.elapsed().as_millis() as u64;
    let t = Instant::now();
    let stars = stars_from_fits(fits, whole, &cfg.detection, cfg.max_stars);
    let detect_ms = t.elapsed().as_millis() as u64;
    debug!(
        path = %path.display(),
        detections = stars.len(),
        read_ms,
        detect_ms,
        star_source = "fits",
        "frame stars detected"
    );
    Ok(DetectedStars {
        stars,
        width,
        height,
        read_ms,
        detect_ms,
        path: path.to_path_buf(),
    })
}

/// Align one frame's already-detected stars onto the reference — the
/// pixel-CPU half of [`register_frame`] (perf tier 1 Task 9): no I/O, no
/// star detection, just [`super::align::align`]. `read_ms`/`detect_ms` on its own
/// `"frame registered"`/`"frame registration failed"` event are therefore
/// UNCONDITIONALLY `0` — this function never reads or detects, whether
/// `detected` was produced moments ago (a fresh [`register_frame`] call)
/// or reused from an earlier detection (a cache hit in
/// `crate::stacking::run`'s two-pass dry pass); that cost is captured
/// once, on [`detect_frame_stars`]'s own `"frame stars detected"` event,
/// wherever it was actually paid. `FrameRegistration::duration_ms` here is
/// align time only — [`register_frame`] adds the detect+read time back on
/// top of it so a caller reading `duration_ms` alone still sees the whole
/// frame's cost.
///
/// `hint`, `policy` and `scale_gate` are M4b's three per-frame inputs,
/// passed straight through to [`super::align::align`]: an optional plate-solve seed,
/// which seed leads (ruling R-T6-9), and the scale window this particular
/// frame is judged against.
///
/// Fix round 1, Important finding 1: `path` on all three logged events
/// (`"frame registered"`, `"registration warning"`, `"frame registration
/// failed"`) comes from `detected.path` — this function has no `Path`
/// parameter of its own, so without it these events, fired from inside
/// the Register fan-out's scoped worker threads (no span context), would
/// carry no identifying field at all. The logging spec's registration
/// entry has always said these events "reuse `path`". Task RL: the plate-solve
/// seed's two refusal events (`log_seed_trail`) carry it for the same reason.
pub fn register_detected(
    reference: &ReferenceStars,
    detected: &DetectedStars,
    cfg: &RegistrationConfig,
    hint: Option<&Linear>,
    policy: SeedPolicy,
    scale_gate: (f64, f64),
) -> FrameRegistration {
    let start = Instant::now();
    let mut trail = SeedTrail::default();
    let outcome = align_traced(
        &detected.stars,
        &reference.stars,
        (reference.width, reference.height),
        (detected.width, detected.height),
        cfg,
        hint,
        policy,
        scale_gate,
        &mut trail,
    );
    let align_ms = start.elapsed().as_millis() as u64;
    let duration_ms = align_ms;
    // The plate-solve seed's refusal, with the frame's path, before the
    // verdict line it explains (Task RL, R4-33 (3)).
    log_seed_trail(&detected.path, &trail);
    match &outcome {
        Ok(a) => {
            debug!(
                path = %detected.path.display(),
                detections = detected.stars.len(),
                inliers = a.inliers,
                rms_px = a.rms_px,
                coverage = a.coverage,
                model = %model_name(a.model, a.distortion, a.seed),
                flipped = a.flipped,
                read_ms = 0,
                detect_ms = 0,
                align_ms,
                duration_ms,
                "frame registered"
            );
            for note in &a.warnings {
                warn!(
                    path = %detected.path.display(),
                    note = %note,
                    "registration warning"
                );
            }
        }
        Err(e) => {
            warn!(
                path = %detected.path.display(),
                detections = detected.stars.len(),
                error = %e,
                read_ms = 0,
                detect_ms = 0,
                align_ms,
                duration_ms,
                "frame registration failed"
            )
        }
    }
    FrameRegistration {
        width: detected.width,
        height: detected.height,
        detections: detected.stars.len(),
        outcome,
        duration_ms,
    }
}

/// Log what [`align_traced`] left of the plate-solve seed (Task RL, R4-33
/// (3)): the refusal that `align` folds into a returned warning or loses
/// behind a quad verdict, and a hint retry that failed. `align` itself logs
/// nothing and does not know the file, so `path` is added here.
fn log_seed_trail(path: &Path, trail: &SeedTrail) {
    if let Some(refused) = &trail.refused {
        match refused.low_coverage {
            Some((coverage, cells)) => warn!(
                path = %path.display(),
                seed = "wcs",
                coverage,
                cells,
                pairs = refused.pairs,
                reason = %refused.reason,
                "plate-solve seed refused; quad seed tried"
            ),
            None => warn!(
                path = %path.display(),
                seed = "wcs",
                pairs = refused.pairs,
                reason = %refused.reason,
                "plate-solve seed refused; quad seed tried"
            ),
        }
    }
    if let Some(error) = &trail.retry_failed {
        warn!(
            path = %path.display(),
            error = %error,
            "plate-solve seed retry failed; quad verdict stands"
        );
    }
}

/// Register one subject onto the reference: [`detect_frame_stars`] then
/// [`register_detected`]. I/O errors and cancellation are `Err`; an
/// alignment failure is a successful measurement of a frame that cannot be
/// registered (`outcome: Err(AlignError)`).
///
/// `fits` and `whole` are the subject's stored star list, as [`detect_frame_stars`] reads them. This composition has
/// no production caller in `stacking::run` (which needs the split below for its own caching), only tests and dev
/// probes.
#[allow(clippy::too_many_arguments)]
pub fn register_frame(
    reference: &ReferenceStars,
    subject: &Path,
    fits: &[StarFit],
    whole: bool,
    cfg: &RegistrationConfig,
    cancel: &AtomicBool,
    hint: Option<&Linear>,
    policy: SeedPolicy,
    scale_gate: (f64, f64),
) -> Result<FrameRegistration, IntegrationError> {
    if cancel.load(Ordering::Relaxed) {
        return Err(IntegrationError::Cancelled);
    }
    let detected = detect_frame_stars(subject, cfg, fits, whole)?;
    if cancel.load(Ordering::Relaxed) {
        return Err(IntegrationError::Cancelled);
    }
    let mut reg = register_detected(reference, &detected, cfg, hint, policy, scale_gate);
    // `register_detected`'s own `duration_ms` is align-only; add back the
    // read time `detect_frame_stars` already spent (and already logged on its
    // own "frame stars detected" event) so this function's
    // `FrameRegistration.duration_ms` still reports the whole frame's cost.
    reg.duration_ms += detected.read_ms + detected.detect_ms;
    Ok(reg)
}

/// The reference frame's own row: an identity map over its stars.
pub fn identity_registration(reference: &ReferenceStars) -> FrameRegistration {
    let map = PixelMap::linear(Linear::identity()).expect("identity is invertible");
    FrameRegistration {
        width: reference.width,
        height: reference.height,
        detections: reference.stars.len(),
        outcome: Ok(Alignment {
            map,
            model: LinearKind::Similarity,
            distortion: DistortionFit::None,
            seed: SeedKind::Quads,
            seed_matches: 0,
            pairs: reference.stars.len(),
            repaired: 0,
            inliers: reference.stars.len(),
            inlier_ratio: 1.0,
            rms_px: 0.0,
            sigma_rms_px: 0.0,
            peak_px: (0.0, 0.0),
            scale: 1.0,
            rotation_deg: 0.0,
            translation: (0.0, 0.0),
            flipped: false,
            quality_score: 1.0,
            overlap: 1.0,
            regularity: 1.0,
            coverage: 1.0,
            ransac_iterations: 0,
            refit_rounds: 0,
            local_rounds: 0,
            warnings: Vec::new(),
        }),
        duration_ms: 0,
    }
}

#[cfg(test)]
mod tests {
    use super::super::align::SCALE_RANGE;
    use super::*;
    use crate::fits_writer::write_fits_f32;
    use crate::geometry::ransac::SplitMix64;
    use crate::test_support::{add_noise, gaussian_field};
    use std::path::PathBuf;

    fn stars(seed: u64, n: usize, w: f64, h: f64) -> Vec<(f64, f64, f64)> {
        let mut rng = SplitMix64(seed);
        (0..n)
            .map(|_| {
                (
                    30.0 + rng.next_f64() * (w - 60.0),
                    30.0 + rng.next_f64() * (h - 60.0),
                    0.1 + rng.next_f64() * 0.4,
                )
            })
            .collect()
    }

    /// Reference = the field; subject = the same stars shifted by (dx, dy)
    /// and rotated by `rot_deg` about the centre (subject → reference is the
    /// inverse of that), written as 1- or 3-plane FITS.
    fn pair(
        dir: &std::path::Path,
        seed: u64,
        dx: f64,
        dy: f64,
        rot_deg: f64,
        planes: usize,
    ) -> (PathBuf, PathBuf, Vec<(f64, f64, f64)>) {
        let (w, h) = (640usize, 480usize);
        let refs = stars(seed, 160, w as f64, h as f64);
        let (s, c) = rot_deg.to_radians().sin_cos();
        let (cx, cy) = (w as f64 / 2.0, h as f64 / 2.0);
        let subs: Vec<(f64, f64, f64)> = refs
            .iter()
            .map(|&(x, y, a)| {
                let (u, v) = (x - cx, y - cy);
                (cx + c * u - s * v + dx, cy + s * u + c * v + dy, a)
            })
            .collect();
        let write = |name: &str, list: &[(f64, f64, f64)]| {
            let mut plane = gaussian_field(w, h, list, 1.6, 0.08);
            add_noise(&mut plane, 0.002, seed + 11);
            let mut all = Vec::new();
            for k in 0..planes {
                all.extend(plane.iter().map(|v| v * (1.0 - 0.2 * k as f32)));
            }
            let p = dir.join(name);
            write_fits_f32(&p, w, h, planes, &all, &[]).unwrap();
            p
        };
        let r = write("reference.fits", &refs);
        let s = write("subject.fits", &subs);
        (r, s, refs)
    }

    /// The frame's own star list, measured the way the Measure stage measures it: the accepted fits and whether the
    /// list is whole (a frame of several planes is read on plane 1, as `measure_frame_with_fits` does).
    fn measured(path: &Path) -> (Vec<StarFit>, bool) {
        let opts = crate::stacking::measure::MeasureOptions::for_test(9_000);
        let (m, fits) =
            crate::stacking::measure::measure_frame_with_fits(path, &opts, None, &AtomicBool::new(false)).unwrap();
        (fits, m.channels[0].whole)
    }

    fn reference_of(path: &Path, cfg: &RegistrationConfig) -> ReferenceStars {
        let (fits, whole) = measured(path);
        assert!(!fits.is_empty(), "the fixture must measure stars");
        reference_stars(path, cfg, &fits, whole).unwrap()
    }

    /// Perf tier 1 Task 9: `register_frame` = `detect_frame_stars` +
    /// `register_detected`, byte-for-byte — the split must not change what
    /// gets detected or how it aligns, only how many times a caller who
    /// already has the detections can skip redoing them.
    #[test]
    fn register_detected_equals_register_frame() {
        let dir = tempfile::tempdir().unwrap();
        let (r, s, _) = pair(dir.path(), 25, 5.0, -3.0, 1.0, 1);
        let cfg = RegistrationConfig::default();
        let reference = reference_of(&r, &cfg);
        let (fits, whole) = measured(&s);
        let cancel = AtomicBool::new(false);
        let direct = register_frame(
            &reference,
            &s,
            &fits,
            whole,
            &cfg,
            &cancel,
            None,
            SeedPolicy::QuadFirst,
            SCALE_RANGE,
        )
        .unwrap();
        let detected = detect_frame_stars(&s, &cfg, &fits, whole).unwrap();
        let split = register_detected(
            &reference,
            &detected,
            &cfg,
            None,
            SeedPolicy::QuadFirst,
            SCALE_RANGE,
        );
        let (a, b) = (direct.outcome.unwrap(), split.outcome.unwrap());
        assert_eq!(a.map.to_json(), b.map.to_json());
        assert_eq!(a.inliers, b.inliers);
        assert_eq!(a.rms_px, b.rms_px);
        assert_eq!(direct.detections, split.detections);
        assert_eq!(direct.width, split.width);
        assert_eq!(direct.height, split.height);
    }

    /// Review r1 I1 (Task RL). The plate-solve seed's refusal reaches the log
    /// from here, with the frame's `path`, and before the verdict line it
    /// explains: under the Register fan-out the lines of different frames
    /// interleave, and a refusal without its file is a number without a
    /// frame. The disjoint-population scene with its chance pairs is the
    /// dropped case: the map is refused for coverage (R4-34 / K1 r1: over the
    /// cells the judged map pairs, the chance pairs among them), then the
    /// quad seed has nothing to match, and `NoSeed` is all the verdict says.
    #[test]
    fn a_refused_plate_solve_seed_is_logged_with_its_path_before_the_verdict() {
        use super::super::align::tests::{disjoint_chance_pairs_scene, disjoint_geometry};
        let (sub, refs, truth) = disjoint_chance_pairs_scene();
        let (ref_geo, sub_geo) = disjoint_geometry();
        let reference = ReferenceStars {
            stars: refs,
            width: ref_geo.0,
            height: ref_geo.1,
        };
        let detected = DetectedStars {
            stars: sub,
            width: sub_geo.0,
            height: sub_geo.1,
            read_ms: 0,
            detect_ms: 0,
            path: PathBuf::from("/data/lights/frame-0042.fits"),
        };
        let cfg = RegistrationConfig::default();
        let (reg, logs) = crate::test_support::capture_logs(|| {
            // Callsites first hit by a test with no subscriber cache "never".
            tracing::callsite::rebuild_interest_cache();
            register_detected(
                &reference,
                &detected,
                &cfg,
                Some(&truth),
                SeedPolicy::WcsFirst,
                SCALE_RANGE,
            )
        });
        assert!(
            matches!(
                reg.outcome,
                Err(AlignError::NoSeed {
                    after_wcs: true,
                    ..
                })
            ),
            "{:?}",
            reg.outcome
        );
        let lines: Vec<&str> = logs.lines().collect();
        let at = |phrase: &str| {
            let hits: Vec<usize> = (0..lines.len())
                .filter(|&i| lines[i].contains(phrase))
                .collect();
            assert_eq!(hits.len(), 1, "{phrase}: {logs}");
            hits[0]
        };
        let refusal = at("plate-solve seed refused; quad seed tried");
        let verdict = at("frame registration failed");
        assert!(refusal < verdict, "{logs}");
        for line in [lines[refusal], lines[verdict]] {
            assert!(line.contains("path=/data/lights/frame-0042.fits"), "{line}");
        }
        let line = lines[refusal];
        assert!(line.contains("WARN"), "{line}");
        assert!(line.contains("seed=\"wcs\""), "{line}");
        assert!(line.contains("coverage="), "{line}");
        let cells: usize = line
            .split("cells=")
            .nth(1)
            .and_then(|t| t.split(|c: char| !c.is_ascii_digit()).next())
            .and_then(|n| n.parse().ok())
            .unwrap_or_else(|| panic!("no cells field: {line}"));
        assert_eq!(cells, 16, "{line}");
        assert!(
            line.contains("pairs=") && line.contains("reason="),
            "{line}"
        );
        // `path` leads the fields, as on the verdict line.
        assert!(
            line.find("path=") < line.find("seed="),
            "path is the first field: {line}"
        );
    }

    /// The negative control: the same frame with no hint tried no
    /// plate-solve seed, so there is no refusal to log — only the verdict.
    #[test]
    fn a_frame_with_no_plate_solve_seed_logs_no_refusal() {
        use super::super::align::tests::{disjoint_geometry, disjoint_population_scene};
        let (sub, refs, _) = disjoint_population_scene();
        let (ref_geo, sub_geo) = disjoint_geometry();
        let reference = ReferenceStars {
            stars: refs,
            width: ref_geo.0,
            height: ref_geo.1,
        };
        let detected = DetectedStars {
            stars: sub,
            width: sub_geo.0,
            height: sub_geo.1,
            read_ms: 0,
            detect_ms: 0,
            path: PathBuf::from("/data/lights/frame-0043.fits"),
        };
        let cfg = RegistrationConfig::default();
        let (reg, logs) = crate::test_support::capture_logs(|| {
            tracing::callsite::rebuild_interest_cache();
            register_detected(
                &reference,
                &detected,
                &cfg,
                None,
                SeedPolicy::QuadFirst,
                SCALE_RANGE,
            )
        });
        assert!(reg.outcome.is_err());
        assert!(logs.contains("frame registration failed"), "{logs}");
        assert!(!logs.contains("plate-solve seed"), "{logs}");
    }

    #[test]
    fn a_three_plane_subject_registers_from_its_list_and_cancel_is_honoured() {
        let dir = tempfile::tempdir().unwrap();
        let (r, s, _) = pair(dir.path(), 22, -3.0, 2.5, 0.0, 3);
        let cfg = RegistrationConfig::default();
        let reference = reference_of(&r, &cfg);
        let (fits, whole) = measured(&s);
        let reg = register_frame(
            &reference,
            &s,
            &fits,
            whole,
            &cfg,
            &AtomicBool::new(false),
            None,
            SeedPolicy::QuadFirst,
            SCALE_RANGE,
        )
        .unwrap();
        let a = reg.outcome.as_ref().unwrap();
        assert!(
            (a.translation.0 - 3.0).abs() < 0.05 && (a.translation.1 + 2.5).abs() < 0.05,
            "{:?}",
            a.translation
        );
        assert!(matches!(
            register_frame(
                &reference,
                &s,
                &fits,
                whole,
                &cfg,
                &AtomicBool::new(true),
                None,
                SeedPolicy::QuadFirst,
                SCALE_RANGE
            ),
            Err(IntegrationError::Cancelled)
        ));
        let bad = dir.path().join("nope.txt");
        std::fs::write(&bad, b"x").unwrap();
        assert!(matches!(
            register_frame(
                &reference,
                &bad,
                &fits,
                whole,
                &cfg,
                &AtomicBool::new(false),
                None,
                SeedPolicy::QuadFirst,
                SCALE_RANGE
            ),
            Err(IntegrationError::BadInput(_))
        ));
    }

    /// The recovered geometry of a registered pair against the fixture's own truth: `pair()` builds the subject as
    /// `subject = R(ROT_DEG)·(reference - centre) + centre + (DX, DY)`, so the recovered alignment (subject ->
    /// reference, a plain similarity with no centre of its own) is a rotation of `-ROT_DEG` and the translation
    /// `centre - R(-ROT_DEG)·(centre + (DX, DY))`, which is not simply `(-DX, -DY)` once the pivot is not the origin.
    #[test]
    fn a_measured_list_registers_onto_the_known_truth() {
        const DX: f64 = 6.0;
        const DY: f64 = -4.0;
        const ROT_DEG: f64 = 1.2;
        let dir = tempfile::tempdir().unwrap();
        let (r, s, _) = pair(dir.path(), 31, DX, DY, ROT_DEG, 1);
        let cfg = RegistrationConfig::default();
        let reference = reference_of(&r, &cfg);
        let true_rotation_deg = -ROT_DEG;
        let true_translation = {
            let (cx, cy) = (reference.width as f64 / 2.0, reference.height as f64 / 2.0);
            let (sin_t, cos_t) = true_rotation_deg.to_radians().sin_cos();
            let (tx, ty) = (cx + DX, cy + DY);
            let rotated = (cos_t * tx - sin_t * ty, sin_t * tx + cos_t * ty);
            (cx - rotated.0, cy - rotated.1)
        };
        let (fits, whole) = measured(&s);
        let detected = detect_frame_stars(&s, &cfg, &fits, whole).unwrap();
        assert!(!detected.stars.is_empty(), "the list must give stars");
        let a = register_detected(&reference, &detected, &cfg, None, SeedPolicy::QuadFirst, SCALE_RANGE)
            .outcome
            .expect("the measured list must register");
        // The recovered geometry itself: rms and inliers alone are offset-blind.
        assert!(
            (a.translation.0 - true_translation.0).abs() < 0.15 && (a.translation.1 - true_translation.1).abs() < 0.15,
            "translation {:?} vs truth {:?}",
            a.translation,
            true_translation
        );
        assert!((a.rotation_deg - true_rotation_deg).abs() < 0.05, "rotation {} vs {}", a.rotation_deg, true_rotation_deg);
    }

    /// A one-colour-sensor frame: the mosaic the star list is measured on (its green sites) and the three-plane frame
    /// the registration reads its size from, both of the field `stars` on a Moffat profile (beta 4: a pure Gaussian
    /// at this signal-to-noise does not vote), the planes of the frame the mosaic's value scaled per channel.
    fn osc_frame(dir: &Path, name: &str, stars: &[(f64, f64, f64)], seed: u64) -> (PathBuf, Vec<StarFit>, bool) {
        use crate::test_support::moffat_stars_field;
        let (w, h) = (768usize, 512usize);
        let mut mosaic = moffat_stars_field(w, h, stars, 4.24, 4.0, 0.08);
        add_noise(&mut mosaic, 0.002, seed);
        let planes: Vec<Vec<f32>> =
            [1.0f32, 0.9, 0.7].iter().map(|k| mosaic.iter().map(|v| v * k).collect()).collect();
        let all: Vec<f32> = planes.iter().flatten().copied().collect();
        let path = dir.join(name);
        write_fits_f32(&path, w, h, 3, &all, &[]).unwrap();
        let opts = crate::stacking::measure::MeasureOptions::for_test(9_000);
        let mut got = crate::stacking::measure::measure_planes_diagnosed(
            3,
            w,
            h,
            &opts,
            None,
            crate::star_measure::PixelNoise::Mixed,
            None,
            Some((&mosaic, astroimage::BayerPattern::Rggb)),
            |p| Ok::<_, std::convert::Infallible>(std::borrow::Cow::Borrowed(planes[p].as_slice())),
        )
        .unwrap();
        let m = got.remove(0).measurement;
        (path, m.fits, m.channel.whole)
    }

    /// An OSC frame's list is read on the mosaic's green sites, so its positions are native mosaic pixels, the
    /// debayered image's own: registration reads them as they are, with no luminance plane built or detected on.
    /// The subject is the reference's stars moved by a known 3.25 px along x and 1.5 px along y.
    #[test]
    fn osc_registration_reads_the_list_in_native_pixels() {
        let dir = tempfile::tempdir().unwrap();
        let mut rng = SplitMix64(77);
        let refs: Vec<(f64, f64, f64)> = (0..140)
            .map(|_| (40.0 + rng.next_f64() * 640.0, 40.0 + rng.next_f64() * 430.0, 0.15 + rng.next_f64() * 0.3))
            .collect();
        let (dx, dy) = (3.25, -1.5);
        let subs: Vec<(f64, f64, f64)> = refs.iter().map(|&(x, y, a)| (x + dx, y + dy, a)).collect();
        let (r, rfits, rwhole) = osc_frame(dir.path(), "osc-ref.fits", &refs, 5);
        let (s, sfits, swhole) = osc_frame(dir.path(), "osc-sub.fits", &subs, 6);
        assert!(rfits.len() > 40 && sfits.len() > 40, "the lists hold stars: {} / {}", rfits.len(), sfits.len());
        let cfg = RegistrationConfig::default();
        let reference = reference_stars(&r, &cfg, &rfits, rwhole).unwrap();
        let reg = register_frame(
            &reference,
            &s,
            &sfits,
            swhole,
            &cfg,
            &AtomicBool::new(false),
            None,
            SeedPolicy::QuadFirst,
            SCALE_RANGE,
        )
        .unwrap();
        let a = reg.outcome.as_ref().expect("the OSC pair registers from its lists");
        assert!(
            (a.translation.0 + dx).abs() < 0.05 && (a.translation.1 + dy).abs() < 0.05,
            "the shift ({dx}, {dy}) is recovered within 0.05 px, got {:?}",
            a.translation
        );
    }

    /// The stars of an evenly trailed frame: each star of `stars` drawn as 21 equal images along a segment of `length` px at
    /// `angle_deg`, centred on the star's place (a constant drift over the exposure).
    fn evenly_trailed(stars: &[(f64, f64, f64)], length: f64, angle_deg: f64) -> Vec<(f64, f64, f64)> {
        const IMAGES: usize = 21;
        let (s, c) = angle_deg.to_radians().sin_cos();
        stars
            .iter()
            .flat_map(|&(x, y, a)| {
                (0..IMAGES).map(move |k| {
                    let t = length * (k as f64 / (IMAGES - 1) as f64 - 0.5);
                    (x + t * c, y + t * s, 2.0 * a / IMAGES as f64)
                })
            })
            .collect()
    }

    /// Athenaeum #86: a frame of evenly trailed stars registers onto a round one, and onto one trailed the other way, mono
    /// and OSC. The trail is the frame's own and common to its stars, so it moves none of them against the others: the
    /// shift comes back within 0.05 px. A cut on the stars' shape (0.8 of eccentricity until #86) left such a frame none.
    #[test]
    fn a_frame_of_evenly_trailed_stars_registers_onto_a_round_one() {
        use crate::test_support::moffat_stars_field;
        let dir = tempfile::tempdir().unwrap();
        let mut rng = SplitMix64(86);
        let refs: Vec<(f64, f64, f64)> = (0..140)
            .map(|_| (40.0 + rng.next_f64() * 640.0, 40.0 + rng.next_f64() * 430.0, 0.15 + rng.next_f64() * 0.3))
            .collect();
        let (dx, dy) = (3.25, -1.5);
        let subs: Vec<(f64, f64, f64)> = refs.iter().map(|&(x, y, a)| (x + dx, y + dy, a)).collect();
        let mono = |name: &str, stars: &[(f64, f64, f64)], seed: u64| {
            let mut plane = moffat_stars_field(768, 512, stars, 4.24, 4.0, 0.08);
            add_noise(&mut plane, 0.002, seed);
            let path = dir.path().join(name);
            write_fits_f32(&path, 768, 512, 1, &plane, &[]).unwrap();
            let (fits, whole) = measured(&path);
            (path, fits, whole)
        };
        let osc = |name: &str, stars: &[(f64, f64, f64)], seed: u64| osc_frame(dir.path(), name, stars, seed);
        let trailed = evenly_trailed(&subs, 10.0, 30.0);
        let other_way = evenly_trailed(&refs, 10.0, 120.0);
        let cfg = RegistrationConfig::default();
        for (reference, subject, what) in [
            (mono("mono-round.fits", &refs, 1), mono("mono-trailed.fits", &trailed, 2), "mono onto round"),
            (mono("mono-other.fits", &other_way, 3), mono("mono-trailed-2.fits", &trailed, 4), "mono onto the other way"),
            (osc("osc-round.fits", &refs, 5), osc("osc-trailed.fits", &trailed, 6), "OSC onto round"),
        ] {
            let (r, rfits, rwhole) = reference;
            let (s, sfits, swhole) = subject;
            let mut ecc: Vec<f64> = sfits.iter().map(StarFit::eccentricity).collect();
            ecc.sort_by(f64::total_cmp);
            assert!(sfits.len() > 80 && ecc[ecc.len() / 10] > 0.8, "{what}: premise, a trailed frame: {} fits", sfits.len());
            let reference = reference_stars(&r, &cfg, &rfits, rwhole).unwrap();
            let detected = detect_frame_stars(&s, &cfg, &sfits, swhole).unwrap();
            let reg = register_detected(&reference, &detected, &cfg, None, SeedPolicy::QuadFirst, SCALE_RANGE);
            let a = reg.outcome.unwrap_or_else(|e| panic!("{what}: {e}"));
            assert!(
                (a.translation.0 + dx).abs() < 0.05 && (a.translation.1 + dy).abs() < 0.05,
                "{what}: the shift ({dx}, {dy}) within 0.05 px, got {:?}",
                a.translation
            );
        }
    }

    /// A frame whose list gives fewer usable stars than registration needs takes the too-few-stars outcome, as a
    /// frame whose detection found too few did.
    #[test]
    fn a_frame_with_too_few_list_stars_takes_the_too_few_outcome() {
        let dir = tempfile::tempdir().unwrap();
        let (r, s, _) = pair(dir.path(), 25, 5.0, -3.0, 1.0, 1);
        let cfg = RegistrationConfig::default();
        let reference = reference_of(&r, &cfg);
        let (mut fits, whole) = measured(&s);
        fits.truncate(super::super::align::MIN_INLIERS - 1);
        let reg = register_frame(
            &reference,
            &s,
            &fits,
            whole,
            &cfg,
            &AtomicBool::new(false),
            None,
            SeedPolicy::QuadFirst,
            SCALE_RANGE,
        )
        .unwrap();
        assert!(
            matches!(reg.outcome, Err(AlignError::TooFewStars { subject, .. }) if subject == reg.detections),
            "{:?}",
            reg.outcome
        );
        // An empty list is the same outcome, not an error of the read.
        let none = register_frame(
            &reference,
            &s,
            &[],
            true,
            &cfg,
            &AtomicBool::new(false),
            None,
            SeedPolicy::QuadFirst,
            SCALE_RANGE,
        )
        .unwrap();
        assert!(matches!(none.outcome, Err(AlignError::TooFewStars { subject: 0, .. })), "{:?}", none.outcome);
    }

    /// Issue #4's lists (`tests/fixtures/sparse-subject-seed/`: `x, y, flux`, brightest first, a 2 000-star reference
    /// and two H-alpha subjects that keep 290 and 126 stars), now as the frames' stored star lists: the lists go
    /// through registration's list reader and the quad seed's retry on the brightest stars of each list still
    /// registers them (2d2823d). 0100 is across a meridian flip from the reference, 0123 is not.
    #[test]
    fn the_sparse_subject_retry_of_4_still_registers() {
        use crate::stacking::measure::ADU_SCALE;
        fn list(text: &str) -> Vec<StarFit> {
            text.lines()
                .skip(1)
                .filter(|l| !l.trim().is_empty())
                .map(|l| {
                    let v: Vec<f64> = l.split(',').map(|c| c.trim().parse().unwrap()).collect();
                    StarFit { x: v[0], y: v[1], signal: v[2] * ADU_SCALE as f64, ..super::super::detect::good_fit() }
                })
                .collect()
        }
        let reference_list = list(include_str!("../../../tests/fixtures/sparse-subject-seed/reference.csv"));
        let geo = (6224usize, 4168usize);
        let cfg = RegistrationConfig::default();
        let dir = tempfile::tempdir().unwrap();
        let blank = dir.path().join("blank.fits");
        // The reader only needs the frame's size from the file: a small stand-in, the lists carry the stars.
        write_fits_f32(&blank, 16, 16, 1, &vec![0.1f32; 256], &[]).unwrap();
        let reference = ReferenceStars {
            stars: super::super::detect::stars_from_fits(&reference_list, true, &cfg.detection, cfg.max_stars),
            width: geo.0,
            height: geo.1,
        };
        assert_eq!(reference.stars.len(), 2000, "the reference list keeps its 2 000 stars through the cuts");
        for (name, text, kept, rotation, translation) in [
            (
                "0100",
                include_str!("../../../tests/fixtures/sparse-subject-seed/subject_Ha_2026-10-25_0100.csv"),
                290,
                -179.668,
                (6381.2, 4274.2),
            ),
            (
                "0123",
                include_str!("../../../tests/fixtures/sparse-subject-seed/subject_Ha_2026-10-25_0123.csv"),
                126,
                0.013,
                (55.7, -57.1),
            ),
        ] {
            let subject_list = list(text);
            let detected = detect_frame_stars(&blank, &cfg, &subject_list, true).unwrap();
            assert_eq!(detected.stars.len(), kept, "{name}: the list's stars all read");
            let sub = DetectedStars { width: geo.0, height: geo.1, ..detected };
            let reg = register_detected(&reference, &sub, &cfg, None, SeedPolicy::QuadFirst, SCALE_RANGE);
            let a = reg.outcome.unwrap_or_else(|e| panic!("{name} registers: {e}"));
            assert!(a.rms_px < 0.2, "{name}: rms {}", a.rms_px);
            assert!((a.rotation_deg - rotation).abs() < 0.01, "{name}: rotation {}", a.rotation_deg);
            assert!(
                (a.translation.0 - translation.0).abs() < 0.1 && (a.translation.1 - translation.1).abs() < 0.1,
                "{name}: translation {:?}",
                a.translation
            );
        }
    }

    /// The reader takes the frame's size from its header and the stars from the list alone: a flat frame, which a
    /// detection could only have found empty, gives exactly [`stars_from_fits`]'s stars of the list.
    #[test]
    fn detect_frame_stars_returns_exactly_the_list_stars() {
        let dir = tempfile::tempdir().unwrap();
        let (w, h) = (64usize, 64usize);
        let flat = vec![0.05f32; w * h];
        let path = dir.path().join("blank.fits");
        write_fits_f32(&path, w, h, 1, &flat, &[]).unwrap();

        let cfg = RegistrationConfig::default();
        let fits: Vec<StarFit> = (0..5)
            .map(|i| StarFit {
                x: 10.0 + i as f64 * 5.0,
                y: 20.0 + i as f64 * 3.0,
                signal: 40000.0 + i as f64 * 1000.0,
                ..super::super::detect::good_fit()
            })
            .collect();
        let expected = stars_from_fits(&fits, true, &cfg.detection, cfg.max_stars);
        assert_eq!(expected.len(), 5, "the fixture fits survive the cuts");
        let out = detect_frame_stars(&path, &cfg, &fits, true).unwrap();
        assert_eq!(out.stars, expected);
        assert_eq!((out.width, out.height), (w, h));
    }
}
