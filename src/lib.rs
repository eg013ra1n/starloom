//! Starloom: an astrophotography stacking kernel.
//!
//! It turns light frames into a stacked master: it calibrates lights against master darks, biases and flats, measures
//! stars, registers the frames, normalizes and weighs them, rejects outlier pixels, integrates and drizzles, and reads
//! and writes FITS and XISF files. The crate also builds a program, `starloom`; the README is its guide.
//!
//! # Layers
//!
//! Each layer is a cargo feature. The default is `stack` and `ts`.
//!
//! | Feature | Modules | What it adds |
//! | ---- | ---- | ---- |
//! | none | [`geometry`], [`resample`], [`fits_writer`], [`calibration_library`] | maps between frames, resampling, FITS and XISF writers, light-calibration parameters |
//! | `engine` | `integration`, `star_measure`, `calibration_library::light_cal` | the integration engine, light calibration, hot-pixel correction (needs `rustafits`) |
//! | `stack` | `stacking` | star measurement of a frame, registration, local normalization, rejection, drizzle, weights and the config (needs `solvemyastro`) |
//! | `pipeline` | `pipeline` | the stages from raw files to a master, in a working folder |
//! | `cli` | `cli` | the `starloom` command |
//! | `ts` | | TypeScript type derives (`ts-rs`) |
//!
//! Where to start: `pipeline::run` for a whole stack from files, `stacking::integrate::integrate_group` for frames you
//! have registered and measured yourself, `stacking::register::align::align` for two star lists.
//!
//! # Example
//!
//! Two star lists give the map between two frames, and the map resamples one frame onto the other:
//!
#![cfg_attr(feature = "stack", doc = "```")]
#![cfg_attr(not(feature = "stack"), doc = "```ignore")]
//! use starloom::resample::{warp_rows, Interpolation, Plane};
//! use starloom::stacking::register::align::{align, SeedPolicy, SCALE_RANGE};
//! use starloom::stacking::register::detect::Star;
//! use starloom::stacking::register::RegistrationConfig;
//!
//! // Stars of the reference, brightest first. In real use they come from the frame's star list.
//! let (width, height) = (1000, 800);
//! let reference: Vec<Star> = (0..200u64)
//!     .map(|i| Star {
//!         x: 20.0 + (i * 7919 % 9600) as f64 / 10.0,
//!         y: 20.0 + (i * i * 6101 % 7600) as f64 / 10.0,
//!         flux: 1000.0 - i as f64,
//!         sigma: None,
//!     })
//!     .collect();
//! // The other frame was shifted: every star sits 5 px left of and 3 px below its place in the reference.
//! let subject: Vec<Star> = reference.iter().map(|s| Star { x: s.x - 5.0, y: s.y + 3.0, ..*s }).collect();
//!
//! let size = (width, height);
//! let config = RegistrationConfig::default();
//! let found = align(&subject, &reference, size, size, &config, None, SeedPolicy::QuadFirst, SCALE_RANGE).unwrap();
//! let (x, y) = found.map.forward(100.0, 100.0); // subject to reference
//! assert!((x - 105.0).abs() < 1e-6 && (y - 97.0).abs() < 1e-6);
//!
//! // Resample the subject's pixels into the reference's grid.
//! let pixels = vec![0.1f32; width * height];
//! let mut registered = vec![0.0f32; width * height];
//! let plane = Plane::full(&pixels, width, height);
//! warp_rows(&plane, &found.map, width, 0, height, Interpolation::Lanczos3, 0.3, &mut registered);
//! assert!((registered[400 * width + 500] - 0.1).abs() < 1e-6);
//! assert!(registered[0].is_nan()); // no pixel of the subject covers this corner
//! ```
//!
//! # Threads
//!
//! The library never builds a thread pool. A function that takes a `pool` runs there; one that runs bare parallel
//! iterators runs on the caller's current rayon pool, so the caller installs it first. Only the `starloom` command
//! builds one.
//!
//! # Units
//!
//! - **DN**: the raw sensor value, 0 to 65535 for a 16-bit camera. Master calibration frames hold their frames' stored
//!   values.
//! - **normalized**: the scale of a calibrated or stacked plane, where 1.0 is the full scale of the file it came from
//!   (65535 for 16-bit data). Values below 0 and above 1 are kept.
//! - **pixels**: image coordinates, 0-based, with integer values at pixel centres; a registration maps subject-frame
//!   pixels to reference-frame pixels.
//! - **e-**: electrons. A gain is in e- per unit of the plane it is given with, as each item says.
//! - **seconds** and **bytes**: durations and memory sizes, unless a name says milliseconds or MB.
//!
//! # Versions
//!
//! Every stage's output is tied to a public version constant: a change to a stage's output bits bumps that stage's
//! version, so a cache can be keyed on it. The README lists the constants under "Versions of the results".

#![deny(missing_docs)]

// Base layer.
pub mod calibration_library;
pub mod fits_writer;
pub mod fs_util;
pub mod geometry;
pub mod orientation;
pub mod resample;
pub mod storage_class;
pub mod sys;

// `engine` layer.
#[cfg(feature = "engine")]
pub mod integration;
#[cfg(feature = "engine")]
pub use astroimage::star_measure;

// `stack` layer.
#[cfg(feature = "stack")]
pub mod stacking;

// `pipeline` layer: the working-folder stages a command line drives.
#[cfg(feature = "pipeline")]
pub mod pipeline;

// `cli` layer: the `starloom` command (arguments, logs, history, the stdout and stderr writers).
#[cfg(feature = "cli")]
pub mod cli;

#[cfg(any(test, feature = "test-support"))]
pub mod test_support;
