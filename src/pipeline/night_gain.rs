//! The camera's gain of the lights whose headers state none, measured from the given lights themselves: photon noise
//! against the sky level over pairs of consecutive raw lights (rustafits' `star_measure::night_gain`).
//!
//! It is Athenaeum's rule (`analysis::night_gain`): one gain for one camera setting on one night, from up to four pairs
//! spread over the night, at least two of which hold a cell to read ([`choose_pairs`] is the one both call). The command
//! knows only the lights it was given, Athenaeum every light of the night in its catalog.

use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::Result;
use astroimage::header::{read_header_key_map, FrameFacts};
use chrono::{DateTime, NaiveDate, TimeDelta, Utc};

use crate::calibration_library::night_pairs::{choose_pairs, NightLight, MIN_PAIRS};
use crate::pipeline::inputs::parse_date_obs;
use crate::pipeline::{warn_user, Ctx};
use crate::star_measure::night_gain::{cells_gain, pair_cells};
use crate::star_measure::raw::{read_measurement_frame, RawFrame};
use crate::star_measure::Domain;

/// The lights of one camera setting on one night.
struct Night {
    /// Everything of the headers that tells two settings apart, as Athenaeum keys them. The telescope and the focal length
    /// keep two cameras of one model on two telescopes apart.
    setting: String,
    /// The date of the evening.
    date: NaiveDate,
    /// The camera and its gain setting, for a message.
    camera: String,
    /// Indices of the lights, in the order they were taken.
    lights: Vec<usize>,
}

fn taken(facts: &FrameFacts) -> Option<DateTime<Utc>> {
    facts.date_obs.as_deref().and_then(|d| parse_date_obs(d, facts.time_obs.as_deref()))
}

fn setting(f: &FrameFacts, camera: &str) -> String {
    let text = |v: &Option<String>| v.clone().unwrap_or_default();
    format!(
        "{camera}|{}|{:?}|{:?}|{:?}|{:?}x{:?}|{:?}x{:?}|{}",
        text(&f.telescop), f.focallen_mm, f.gain, f.offset, f.xbinning, f.ybinning, f.width, f.height, text(&f.bayerpat)
    )
}

/// Whether the light's header states a gain the calibration can use (`EGAIN`, finite and positive), by the reader
/// Athenaeum asks its stored headers with. A header that cannot be read states none here and fails the calibration.
fn states_gain(light: &Path, facts: &FrameFacts) -> bool {
    let usable = |g: &f64| g.is_finite() && *g > 0.0;
    facts.egain.filter(usable).is_some()
        || read_header_key_map(light)
            .map_err(|e| tracing::warn!(path = %light.display(), error = %format!("{e:#}"), "a light's header could not be read for its gain"))
            .is_ok_and(|keys| keys.number("EGAIN").filter(usable).is_some())
}

/// The gain (e- per ADU of the raw file) of every light of `lights` whose header states none and whose night tells it,
/// else `None`. `order` is the lights' order in time. A night that tells none is warned about once, with the reason; it
/// stops nothing. Runs on the caller's pool; two frames are held at a time.
pub(super) fn night_gains(
    ctx: &Ctx<'_>,
    lights: &[PathBuf],
    facts: &[FrameFacts],
    order: &[usize],
    warnings: &mut Vec<String>,
) -> Result<Vec<Option<f64>>> {
    let silent: Vec<bool> = lights.iter().zip(facts).map(|(l, f)| !states_gain(l, f)).collect();
    let mut gains = vec![None; lights.len()];
    let mut tell = |silent_lights: &[usize], of: String, reason: &str| {
        let count = match silent_lights {
            [one] => format!("1 light ({})", lights[*one].display()),
            all => format!("{} lights", all.len()),
        };
        let message = format!(
            "no camera gain for {count} {of}: the headers state none (EGAIN) and it could not be measured, because {reason}. \
             `starloom measure` then reads an uncertain gain off each frame, unless you give it one with --gain"
        );
        warn_user(ctx, &message);
        warnings.push(message);
    };

    let mut nights: Vec<Night> = Vec::new();
    let mut nameless: Vec<usize> = Vec::new();
    for &i in order {
        let f = &facts[i];
        let (Some(camera), Some(taken)) = (&f.instrume, taken(f)) else {
            nameless.extend(silent[i].then_some(i));
            continue;
        };
        let (setting, date) = (setting(f, camera), (taken - TimeDelta::hours(12)).date_naive());
        match nights.iter_mut().find(|n| n.date == date && n.setting == setting) {
            Some(night) => night.lights.push(i),
            None => {
                let camera = f.gain.map_or_else(|| camera.clone(), |g| format!("{camera}, gain setting {g}"));
                nights.push(Night { setting, date, camera, lights: vec![i] });
            }
        }
    }
    if !nameless.is_empty() {
        tell(&nameless, "without a camera name or a date".into(), "a gain belongs to one camera and one night (INSTRUME, DATE-OBS)");
    }
    for night in &nights {
        let silent: Vec<usize> = night.lights.iter().copied().filter(|&i| silent[i]).collect();
        if silent.is_empty() {
            continue;
        }
        match measure(ctx, lights, facts, night)? {
            Ok(gain) => silent.iter().for_each(|&i| gains[i] = Some(gain)),
            Err(reason) => tell(&silent, format!("of the night of {} ({})", night.date, night.camera), reason),
        }
    }
    Ok(gains)
}

/// The night's gain, or why it has none; the outer error is a cancel.
fn measure(ctx: &Ctx<'_>, lights: &[PathBuf], facts: &[FrameFacts], night: &Night) -> Result<Result<f64, &'static str>> {
    let started = Instant::now();
    let moments: Vec<String> = night.lights.iter().map(|&i| taken(&facts[i]).map(|t| t.to_rfc3339()).unwrap_or_default()).collect();
    let of_night: Vec<NightLight<'_>> = night
        .lights
        .iter()
        .zip(&moments)
        .map(|(&i, taken)| NightLight {
            taken,
            object: facts[i].object.as_deref().unwrap_or(""),
            filter: facts[i].filter.as_deref().unwrap_or(""),
            exptime_s: facts[i].exptime_s.unwrap_or(0.0),
        })
        .collect();
    let (offered, pairs) = choose_pairs(&of_night);
    if pairs.len() < MIN_PAIRS {
        return Ok(Err("it takes two pairs of consecutive lights of one target, filter and exposure, three lights in a row"));
    }
    let mut cells = Vec::new();
    let (mut read, mut used, mut counts) = (0usize, 0usize, true);
    // the second light of a pair is often the first of the next
    let mut last: Option<(usize, RawFrame)> = None;
    for &(a, b) in &pairs {
        let first = match last.take() {
            Some((i, frame)) if i == a => Some(frame),
            _ => read_light(ctx, &lights[night.lights[a]])?,
        };
        let second = read_light(ctx, &lights[night.lights[b]])?;
        if let (Some(first), Some(second)) = (&first, &second) {
            let of_pair = pair_cells(first, second, None);
            read += 1;
            used += usize::from(!of_pair.is_empty());
            counts &= matches!(first.domain, Domain::RawAdu { .. });
            cells.extend(of_pair);
        }
        last = second.map(|frame| (b, frame));
    }
    ctx.check_cancelled()?;
    let gain = if used >= MIN_PAIRS { cells_gain(&cells) } else { None };
    tracing::info!(
        setting = %night.setting,
        night = %night.date,
        pairs = used,
        offered,
        count = night.lights.len(),
        gain = ?gain,
        duration_ms = started.elapsed().as_millis() as u64,
        "camera gain measured from the night's lights"
    );
    Ok(gain.ok_or(if read < MIN_PAIRS {
        "fewer than two pairs of its lights could be read"
    } else if !counts {
        "its files hold floating-point numbers, not the camera's counts"
    } else if used < MIN_PAIRS {
        "fewer than two pairs of its lights have a patch of sky that is not clipped, they are overexposed"
    } else {
        "its lights have too small a range of sky levels, or too little sky free of stars, to tell it"
    }))
}

/// A light for the measurement; `None`, and a log line, when it cannot be read. The error is a cancel.
fn read_light(ctx: &Ctx<'_>, light: &Path) -> Result<Option<RawFrame>> {
    ctx.check_cancelled()?;
    Ok(read_measurement_frame(light)
        .map_err(|e| tracing::warn!(path = %light.display(), error = %format!("{e:#}"), "a light could not be read for the night's gain"))
        .ok())
}
