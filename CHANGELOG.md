# Changelog

All notable changes to starloom will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.8.0] — 2026-12-31

**What you gain.** Frames of a camera with a smaller field, or with finer pixels, no longer leave a dark rectangle in the
master, and frames another program aligned no longer leave a black line. A group of one camera whose frames cover the
reference gives the same master as before, bit for bit.

**What breaks.** For the command: nothing to change. On a folder that mixes cameras or telescopes, or holds frames another
program aligned, run `register` again, and the steps after it. For the library:

| Changed | Now |
| ---- | ---- |
| `stacking::common_set::Candidate` | a new field, `anchor_map_scale` (the anchor's `map.linear.scale()`): a struct literal needs it |
| `stacking::common_set::CommonFlux::tflux` | counted in the anchor's pixels, no longer in the frame's own |

### Fixed

- **The weight of a frame with another pixel scale** (Athenaeum issue #175). A star's light was summed over the frame's own
  pixels, so a camera with pixels 2.5 times finer weighed 6.4 times too much. The light is now counted in the pixels of
  the group's anchor frame.
- **The normalization of a frame with another field.** The sky and the spread of such a frame were read over its whole field
  and compared with the whole field of the reference. Where a nebula filled the small field it was taken for sky and
  subtracted. Both frames are now read over the area they share, when that is under 97 % of what the two cover. A faint step
  can remain where bright nebula crosses the edge of the small field: the scale is a ratio of noise, not of the stars' light.
- **The black border of a frame another program aligned** is no data to `register`, `normalize` and `stack`, with no option
  set. Its zeros were resampled into the sky beside them. A 0 inside the picture stays a measured value, also in a sky that is
  clipped at 0 up to the edge. `--set integration.rangeLow=0` is no longer needed for such frames; it works as before.
- **The solve as the first guess of a registration** is tried from the same step of pixel scale in both directions: a frame at
  1 / 1.051 of the reference's scale is now treated as one at 1.051.

### Added

- In the library: `integration::plane_reader::EmptyBorder`.
- In the README: how to stack two cameras or telescopes together.

### Changed

- `ALIGN_VERSION` 5, `LN_MODEL_VERSION` 13 and `INTEGRATE_VERSION` 7: a program that caches registrations, normalizations or
  masters by these makes them again.

## [0.7.1] — 2026-12-30

No stack changes by this release, and there is nothing to run again.

### Changed

- It builds with solvemyastro 0.6 as well as 0.5. Starloom takes only the matching of star patterns from it, which is the
  same code in both.
- `postcard`, which no code used any more, is no longer a dependency.

## [0.7.0] — 2026-12-30

**What you gain.** Lights that another program calibrated and saved as whole numbers (16 bits, as ASTAP and Siril can) now
stack like float ones: `normalize` works on them, and the master's SNR gain is measured.

**What breaks.** For the command: nothing to change. Run `measure` again on a folder with such lights, and the steps after
it. For the library:

| Changed | Now |
| ---- | ---- |
| `pipeline::MeasureFrame` | a new field, `source` (`None` for a frame measured as it was given): a struct literal needs it |

### Fixed

- **`measure` brings lights of whole numbers to 0 to 1** (Athenaeum issue #159). The steps after it read values from 0 to 1,
  so `normalize` refused such a group, the stack fell back to the global normalization and the SNR gain was 0. Each such light
  is now written once as 32-bit float into `<work>/float/`, by the scale rule `calibrate` reads a raw light by, and the later
  steps read that copy; they still take the names of your own files. The stack is bit for bit that of a float light of the
  same numbers, and a group may mix both kinds. Nothing changes for float lights.
- `measure` refuses, before it reads a pixel, a light of whole numbers whose `BSCALE` is not 1, and a frame `calibrate`
  debayered that was saved again as whole numbers (itself or its mosaic); the message says what to give instead.
- A header number with a `D` exponent (`2.5D-1`) stays a number when its card is copied into a frame or a master the command
  writes; it became a quoted string.

### Added

- In the library: `pipeline::whole_numbers`, `pipeline::float_dir`, `pipeline::FLOAT_DIR` and `MeasureReport::frame_of`.

## [0.6.1] — 2026-12-29

**What you gain.** A group no longer falls apart because its automatic reference is a frame the others do not register on. Of
39 real groups with bad guiding in them, 37 can now be stacked, 33 before.

**What breaks.** Nothing. To give a group of a working folder of 0.6.0 the new choice, run `register` again, and the steps after
it.

### Added

- **`register --reference auto` leaves a reference the group does not register on** (Athenaeum issue #163). It stays when more
  than half of the others register on it, with the same output and no extra work. If not, other frames are tried, ten at most:
  first those that registered on none of the ones tried, by turns the one with the least second image and the one with the
  best weight. When more frames register on one of them, the reference is the best framed of those frames, once as many
  register on that one too. A warning names the frame left, the one taken and how many registered on each. A reference named
  with `--reference FILE` is taken as it is.
- **Frames under the weight floor of `measure` can be the reference.** One frame whose doubled stars raised its weight can put
  every sound frame of a group under the floor. They are tried after the others; when only frames with a second image are left
  above the floor, they are tried first.
- In the library: `stacking::reference` (`reference_ranking`, `reference_mask`, `settle_reference`, `ReferenceOrder`,
  `SettledReference`, `MAX_REFERENCE_TRIES`; `two_pass_pick_among`, Athenaeum's pick of the framing, moved here) and
  `weights::rank_by_weight`.

### Changed

- `register --write-registered` writes the registered copies after every frame is registered, not one by one along the way. The
  files are the same.

## [0.6.0] — 2026-12-29

**What you gain.** Groups that fell apart because the automatic reference was a frame whose guiding had jumped now stack: of 14
frames of M 51 one was left, and now 12 are. You can also have such frames left out.

**What breaks.** For the command: nothing to change; run `measure` again on a working folder of 0.5.0, and the steps after it.
For the library:

| Changed | Now |
| ---- | ---- |
| `SelectionConfig` | a new field, `max_second_image_light` (`None` by default): a struct literal without `..Default::default()` needs it |
| `GrossFault`, `DropKind` | a new variant, `SecondImage`: a `match` over either needs it |
| `ChannelMeasurement` | a new field, `second_image_light` (`None` where the figure was not measured) |

### Added

- **`register --reference auto` avoids a frame whose guiding jumped** (Athenaeum issue #161). Each of its stars stands twice or
  has a tail, and the second image holds more than 6 % of the light (`star_measure::verdict::TRAIL_SECOND_IMAGE`, the limit at
  which rustafits calls a frame trailed). The second images counted as stars and raised the frame's weight, so it was often
  picked as the reference, and the sound frames then did not register. Now it is picked only when every frame that could be
  the reference jumped, in every weight mode. A reference named with `--reference FILE` is taken as it is. In the library:
  `weights::reference_eligible` and `weights::second_image_over_limit`.
- **`selection.maxSecondImageLight` leaves such frames out of the stack.** Off by default (`null`), 0.01 to 0.5: `measure`
  drops a frame whose second image holds more than this share of the light, with the reason `trailed: a second image or a
  tail beside every star holds 0.16 of the light, above 0.06`.
- Neither judges a frame of fewer than 100 judged seeds (detections whose fit was tried).

### Changed

- `MEASURE_STAGE_VERSION` 13: a measured channel carries the light of the second image. No other figure moves.

## [0.5.0] — 2026-12-29

**What you gain.** Stacks of 3 to 7 frames keep the samples that belong to the picture and lose satellites and cosmic rays
better. Local normalization keeps the light of faint stars in clusters and in the Milky Way. `calibrate` finds the camera's
gain by itself where the files state none.

**What breaks.** For the command: nothing to change; run `measure` and `normalize` again on a working folder of 0.4.0. For the
library:

| Gone or changed | Now |
| ---- | ---- |
| `MEMBRANE_PENALTY_REL` | `BENDING_PENALTY_REL` |
| `TileNoise::from_model`, `TileTable::measure_masked`, `TileTable::restricted`, `LnFrameOutcome::samples_shared` | gone |
| `shared_refit`, `PairSurfaces`, `CleaningParams`, `CLEANING` | gone |
| `TileTable::measure` | no longer takes `&CleaningParams` |
| `normalize_frame` | no longer takes the reference's background models |
| `LnReferenceForDetection` | a new field, `noise` |
| `Rejection` | a new variant, `ExpectedNoise`: a `match` over every method needs it |
| `StackParams` | a new field, `noise` (`None` for every rejection but `ExpectedNoise`) |
| `FrameMeasurement`, `ChannelMeasurement` | new fields `gain_e_per_unit` and `uncertain_gain_e_per_unit` |
| rustafits 2, solvemyastro 0.4 | rustafits 3, solvemyastro 0.5 |

### Added

- **`calibrate` and `run` measure the camera's gain** when the raw lights state none (no `EGAIN`), from the lights themselves,
  for each night and camera setting, and write it as `SLM_GAIN`, which `measure` reads (Athenaeum issue #160). A night that
  does not tell it gives a warning with the reason, never an error. Lights that state a gain come out as before, and
  `measure --gain` still wins. In the library: `calibration_library::night_pairs` (which lights are compared) and
  `LightCalOutcome::apply_measured_gain`. No version moves: the pixels of a calibrated light are the same.

### Changed

- **Auto rejection cuts by the expected noise under 8 frames**, not by a percentile of the pixel's brightness
  (`INTEGRATE_VERSION` 6, `Rejection::ExpectedNoise`; Athenaeum issue #155). On a dim sky the percentile clip cut sound
  samples: 17 to 21 % on four H-alpha frames and over half on six with a sky near zero, whose masters were 20 to 24 %
  noisier than with no rejection. Now 0.1 to 0.3 % go and the noise is within 1 %. Cosmic rays, hot pixels and all but the
  faintest satellites leave less behind, and the star cores of the sharpest frame stay whole. `percentileClip` stays a
  choice, with the same numbers. A group with a frame of no measured noise still takes it. **The noise decides alone only
  for a frame of which everything it rests on is known**: a gain stated in the file's own unit (`--gain`, `SLM_GAIN`,
  `EGAIN` with `SLM_CSCL`), a measured FWHM, and local normalization of the whole group. Any other loses a sample only
  when `percentileClip` would cut it too, so a bright nebula stays whole; what `percentileClip` leaves of a faint satellite
  on it then stays as well. The library's `StackParams` has a new field, `noise`; it is `None` for every other rejection.
  `FrameMeasurement` has one too, `gain_e_per_unit`, the stated gain the frame was measured with, and
  `ChannelMeasurement` has `uncertain_gain_e_per_unit`, the one used where none is stated: a float light's bare `EGAIN`,
  which may be per count of a 12- or 14-bit camera, or an estimate from the pixels.
- rustafits' `MEASURE_VERSION` goes from 16 to 18, and `MEASURE_STAGE_VERSION` to 12: every star list made before is
  measured again. A mono light or a colour light with its mosaic moves by under 1 % when its gain is known. A debayered
  light without its mosaic lists about 1 % fewer stars, its weight moves by under 1 %. The star list of a master, which the
  SNR gain reads, is longer (6 and 17 % on two masters, faint real stars).

### Fixed

- **Local normalization keeps the light of faint stars** (`LN_MODEL_VERSION` 12; issue #7). Where many faint stars stand
  close, a globular cluster or the Milky Way, a master normalized locally lost 12 to 13 % of their light and had a dark patch
  there. Now it is 1 % or less. A strong gradient, such as the Moon's, is followed to the corners: 2 ADU off at 300 ADU
  across the frame, where it was 13. A master that uses local normalization in the rejection only, the default, looks the
  same. `normalize` takes about 9 % more time. In the library `normalize_frame` no longer takes the reference's background
  models, and `shared_refit`, `PairSurfaces`, `CleaningParams` and `CLEANING` are gone.
- **Frames whose stars are drawn out at a slant** are dropped by `max_streak_share` as those along the pixel rows are. A slanted
  trail was counted as several stars, and a frame of 20 px trails entered the stack at most angles. The bars are the same.
  `streak_cover` tells a frame of few stars as well: a cell of the field no longer needs five judged stars, but two streaks
  that are not one satellite.
- **Lights that another program aligned** are measured on the pixels their image covers. The black border was taken for
  sky: with a quarter of the frame empty the noise read a third of its value, and the light weighed far too much. This
  needs a rustafits that has `star_measure::domain::covered_pixels`.
- **`starloom register --write-registered`** no longer fails when the reference's file name is longer than about 45
  characters, nor `starloom master` on a camera, telescope or filter name as long. The card keeps the name and leaves its
  comment out.
- **The warning of `measure` about the gain** said that the SNR had no photon term. It has one, by an uncertain gain, and the
  warning now says so; it no longer names files of whole numbers that state `EGAIN`.
- **Raw lights without a stated gain** have it read from their background without the stars in it, which made it too low.
  **Calibrated ones** no longer take one from a background that was subtracted.

## [0.4.0] — 2026-12-27

**What you gain.** Frames with few stars register, such as a narrowband frame under a bright moon. Frames with soft or
bloated stars are no longer measured on their hot pixels and taken for the sharpest ones. Weights compare the same stars
in every frame, so clouds or another framing no longer upset them. Grossly trailed and defocused frames are dropped, long
stacks keep the star cores of the sharpest frames, and lights, darks and flats of different number formats are brought
to one scale.

**What breaks.** Every measured number changes, a working folder made by 0.3.0 has to be started again, several config
keys and the `--psf` option are gone, and most of the measurement API of the library is new. See
[Upgrading from 0.3.0](#upgrading-from-030).

### Upgrading from 0.3.0

**The command:**

- Start working folders again from `calibrate`: the star lists and the `measure.json` of 0.3.0 are refused. Masters made
  by 0.3.0 can stay; one that does not state its scale is judged from its values.
- Remove `--psf` from your scripts. There is one star model, and each star gets its own fit. `--keep-mosaic` does nothing
  now: the mosaic is always kept.
- `--gain`: nothing changes for float files, which is what `calibrate` writes. The number was and is electrons per 1.0 of
  the file, the camera's e-/ADU times 65535 for a 16-bit camera (0.25 e-/ADU is `--gain 16383.75`). The help of 0.3.0 said
  e-/ADU, which was wrong: correct your number only if you passed plain e-/ADU. For an integer file give plain e-/ADU now.
  You rarely need the option: `calibrate` passes the camera's gain on.
- A config file with a removed key still loads; the key is ignored. In `--set`, replace `measurement.seedThreshold` by
  `measurement.detectionThreshold`, and drop the other removed keys.
- For the old rejection of long stacks, add `--rejection linearFitClip`.
- For frames aligned in another program, whose black borders are 0, set `--set integration.rangeLow=0`.

**The library** (needs rustafits 2.0 and solvemyastro 0.4.2):

| 0.3.0 | 0.4.0 |
| ---- | ---- |
| `measure_frame_pass1`, then `measure_frame_pass2` | `measure::measure_frame_with_fits`, one call; or `measure_frame_full`, which takes a colour frame's `mosaic` and the gain, and no `SeedOverride` |
| `MeasureOptions::default()`, `MeasurementConfig::measure_options()` | `AlgorithmConfig::measure_options()` |
| `register::detect::detect_stars` | `register::detect::stars_from_fits`, on the frame's star list |
| `reference_stars`, `detect_frame_stars`, `register_frame` with optional fits | the same names; the star list and its `whole` flag are required |
| `fits_artifact::write_fits(path, fits)`; `read_fits` gives a `Vec<StarFit>` | `write_fits(path, whole, fits)`; `read_fits` gives a `FitsArtifact` |
| `mean_fwhm_px`, `mean_eccentricity` | `mean_fwhm_px_measured`, `mean_eccentricity_measured`, both an `Option` |
| `common_set::common_flux`, `MemberPlane` | `common_set::member_light`, `MemberFrame` |
| `ln::relative_scale_against` | `ln::relative_scale_from_seeds` |
| `banded::PlaneKind` | `astroimage::stored::SampleKind` |
| `banded::probe_fits`, `FitsInfo` | `astroimage::stored::Reader`, `Layout` |
| `scale_divisor_for_bitpix`, `LightCalInputs::scale_divisor` | none: each file's own scale is read (`integration::banded::SampleScale`) |
| `GroupOutput::measure_rect`, `DrizzleInput::stats_rect` | `GroupOutput::measure_area`, `DrizzleInput::stats_area` |

### Versions

A cache keyed on these misses once.

| Version | 0.3.0 | 0.4.0 |
| ---- | ---- | ---- |
| `LIGHT_CAL_VERSION` | 1 | 2 |
| `MEASURE_STAGE_VERSION` | 1 | 11 |
| `ALIGN_VERSION` | 1 | 4 |
| `LN_MODEL_VERSION` | 5 | 11 |
| `SNR_GAIN_VERSION` | 2 | 5 |
| `INTEGRATE_VERSION` | 2 | 5 |
| `FITS_ARTIFACT_VERSION` (the `.athf` star list) | 3 | 5 |
| `MEASURE_REPORT_VERSION` (`measure.json`) | 1 | 5 |
| `NORMALIZE_REPORT_VERSION` (`normalize.json`; 1 to 3 are still read) | 1 | 4 |
| `MEASURE_VERSION` (in rustafits) | 8 | 16 |

`ENGINE_VERSION` 2, `DRIZZLE_KERNEL_VERSION` 2, `LN_GRID_VERSION` 1, `PIPELINE_VERSION` 1, `MANIFEST_VERSION` 1,
`TRANSFORMS_VERSION` 1 and `WEIGHTS_VERSION` 1 stay. `PASS1_ARTIFACT_VERSION` is gone with its file.

### Breaking

Fields and helpers that were reached only through a removed item are not listed one by one.

- **Config keys removed**: `measurement.psfModel`, `seedSource`, `seedDetector`, `seedThreshold`, `seedPrefilter`,
  `fitStars` and `detectionSigma`, `registration.detection.maxEccentricity`, and `normalization.local.psfModel` and
  `normalization.local.starSelection.saturation`. A stored config that has them loads and the keys
  are dropped (a `seedThreshold` becomes the detection threshold when the file has none); `--set` of one is refused as an
  unknown key.
- **Command line**: `--psf` is gone from `measure` and `run` (exit 2, an unknown argument). `--keep-mosaic` is accepted,
  hidden, and warns that it is implied. For an integer file `--gain` is in electrons per ADU; 0.3.0 read it as
  electrons per 1.0 of the calibrated scale for every file, whatever its help said. For a float file that is still so.
- **File formats**: an `.athf` file or a `measure.json` of 0.3.0 is refused: run `starloom measure` again. The
  `measure --stars` CSV has the columns `ap0` to `ap6` in place of `ap_sum`. A figure a frame does not have is `null` or an
  empty cell, never 0. `normalize` no longer writes a saturation map beside its reference.
- **Library, measuring**: gone are the two passes (`measure_frame_pass1`, `measure_frame_pass1_gain`,
  `measure_frame_pass2`, `measure_planes_pass1`, `measure_planes_pass2`) with the `pass1_artifact` module and
  `pipeline::pass1_path`; the calls that took seeds or hints (`measure_frame_with_seeds`, `measure_plane_with_seeds`,
  `measure_planes_with_width_hints`, `measure_plane_diagnosed`, `SeedOverride`); the `structure` and `prefilter` modules;
  `psf_signal`'s `PsfModel`, `PsfModelTs`, `fit_stars`, `fit_stars_with_beta`, `frame_shape` and `group_beta`;
  `register::detect`'s `detect_stars` and `luminance`; and `StarPopulation`. `measure_frame_full` and
  `measure_frame_with_fits` return one star list per frame, not one per plane. `measure_frame_full`,
  `measure_plane_detailed` and `measure_planes_diagnosed` lose the `seed_source` argument; `measure_frame_full` and
  `measure_planes_diagnosed` gain `mosaic`, and `measure_plane_detailed` returns the `PlaneMeasurement` alone.
- **Library, measurement options**: `MeasureOptions` has no `Default`; `AlgorithmConfig::measure_options()` makes it from a
  config (`MeasurementConfig::measure_options` is gone). It keeps none of `psf_model`, `min_snr`, `detection_sigma`,
  `fit_stars`, `population`, `structure` and the seed fields, and gains `detection_threshold` and `block_floor`. The
  constants and the clamp that went with the old fields are gone too.
- **Library, figures**: a figure that may be missing is an `Option`: `fwhm_px`, `eccentricity` and `beta` of
  `ChannelMeasurement`, the FWHM and eccentricity of `GroupStats` and `DrizzleStats`, and
  `PlaneMeasurement::aperture_stars`. `FrameMeasurement::mean_fwhm_px` and `mean_eccentricity` are
  `mean_fwhm_px_measured` and `mean_eccentricity_measured`. `ChannelMeasurement::stars_fitted` and `stars_unsaturated` are
  weighted counts, `f64`.
- **Library, fields gone**:
  - `ChannelMeasurement`: `beta_own`, `beta_own_at_cap`, `field_width_at_floor`;
  - `PlaneMeasurement`: the verdicts (`trailed`, `trail_share`, `defocused`, `defocus_donuts`, `verdict_fit_failed`), the
    counters (`snr_missing`, `ring_sky_missing`, `aperture_below_snr`, `aperture_rescued`, `aperture_ratios`,
    `point_source_screened`, `cross_flags`), and `beta_source`, `field_width`, `population`, `snr_noise`, `sub_steps`;
    `snr_gain` is now `gain`;
  - `MeasuredPlane`: `seeds`, `diagnostics`, `verdict_ms`; `MeasureTimings`: `noise_ms`, `background_ms`, `detect_ms`,
    `fit_ms`;
  - `MeasureReport`: `group_beta`; `NormalizeReport`: `calibration_frames`, `k`, `reference_beta`, `reference_saturation`.
- **Library, new fields and variants** (code that builds the struct or matches the enum names them): `GroupInput`
  (`psf_family`), `WeightInput` (`kept`), `MeasureFrame` (`folded_from`), `SelectionConfig` (four), `ChannelMeasurement`
  (ten), `PlaneMeasurement` (`gain_source`), `LightCalOutcome` (`scale_divisor`, `gain_factor`, `ceiling`),
  `ScaleResult` (`saturated`), `SelectionSide` (`clipped`, in place of `frames_saturation`);
  `FitsArtifactError::Malformed`, `IntegrationError::Scale`, `XisfBounds::UpTo`.
- **Library, star lists**: `fits_artifact::write_fits(path, whole, fits)` takes the frame's `whole` flag, and `read_fits`
  returns a `FitsArtifact` (`whole`, `fits`), not a `Vec<StarFit>`.
- **Library, weights**: `common_flux`, `CommonOutcome`, `Usable` and the `COMMON_*` constants are gone (`member_light`,
  `light_scale_spread`); `MemberPlane` is `MemberFrame`; `Candidate` carries `ap` and `alone_px` in place of `mean`,
  `ap_sum` and `ap_mean`; `pick_anchor` and `match_member` changed their types.
- **Library, normalization**: gone are `relative_scale_against` and its variants, the seeds calibration, `SaturationMask`,
  the reference-frames saturation map and `LnStarSelection::saturation` (`ln::clipped_stars` and
  `PreparedReferenceChannel::mark_clipped` do its work), `LnScaleSeeds::ForcedDetection` and `NoFits`,
  `ScaleResult::beta`, `LnFrameOutcome::channel_from_seeds`, `CleaningParams::low_clip`, and `max` and `plane_max` of the
  tile types. `build_reference` loses `empty_as_nan`, `normalize_frame` loses `seeds_calibration`, `ln_fit_options` gains
  `present`, and `relative_scale` and the builders of the prepared reference take `MeasureOptions` in place of a profile
  and a star count.
- **Library, reading**: `banded::PlaneKind` is `astroimage::stored::SampleKind`; `FitsInfo`, `probe_fits` and
  `fits_info_from_reader` are `astroimage::stored::{Reader, Layout}`. `LightCalInputs::scale_divisor`,
  `scale_divisor_for_bitpix` and `OUTPUT_SCALE_DIVISOR` are gone; `PreloadedPlane` and `FlatPrecal::MasterFrame` carry a
  `scale`; `XisfBounds` is no longer `Eq`, and its `attr` gives a `String`.
- **Rust 1.96** is stated as the oldest compiler (`rust-version`).

### Changed

- **One star list per frame.** `measure` fits each star once and keeps the list. The FWHM, eccentricity and SNR, the
  weights, the stars registration matches and the seeds of local normalization are read from it. 0.3.0 measured a frame
  twice and detected again in `register` and `normalize`, so one frame could carry several star counts and widths.
  `register` needs the frame's list; a reference outside the stack is measured on the fly.
- **A colour frame is measured on its mosaic.** `calibrate` always keeps the calibrated mosaic beside the debayered frame
  (`c_<stem>.fits` next to `c_<stem>_d.fits`), and `measure` reads it; a debayered frame whose mosaic is missing is an
  error. The three channels carry one PSF weight; the noise weights stay per channel.
- **The star limit and the detection threshold.** `measurement.maxStars` counts voting stars: 9000 by default, 10 to
  1 000 000. `measurement.detectionThreshold` is in sigma: 6 by default, 2 to 20. A limited list still holds the stars
  registration asks for (`registration.maxStars`).
- **A frame with fewer than ten voting stars is not measured**: it has no FWHM, eccentricity or beta, never passes a cap
  on one of them, and is never picked as the reference while a measured frame can be. Under the PSF weights it stays in
  the stack at the weight of the stars it has.
- **Each frame's weight is read against one anchor frame** (PSF weights). A frame's light is the median ratio of its
  stars to the anchor's over the stars the two share, so clouds, another framing or a mosaic no longer upset the weights:
  0.3.0 needed stars that nearly every frame had, and without them read each frame's own total, up to 45 % off. Both
  frames are read in one disc and one ring of sky, so the light does not follow the seeing. A frame that shares fewer
  than 3 stars is weighed as a not-measured one, with a warning.
- **Auto rejection uses ESD from 20 frames**, not the linear fit: the star cores of the sharpest frames stay whole on long
  stacks. A hot pixel that falls on one spot in more than about one frame of ten stays. Under 20 frames nothing changes,
  and `linearFitClip` can still be chosen.
- **No sample is dropped for being at or below zero.** It is noise around a dark sky; dropping it lifted the background of
  a narrowband stack and weakened faint signal. `range_low` is off by default: set it to 0 for frames aligned in another
  program, whose black borders are written as 0. The tile cleaning of local normalization has no low clip either.
- **Every frame enters by its own scale**, read from the file. Lights in float give 0 to 1 output (float counts were
  written unscaled). A dark or bias in another unit is converted; one whose scale cannot be read is refused. A master is
  combined in its first frame's unit and states the number that stands for 1.0 (`SLM_FULL`). `BITPIX` 16 without `BZERO`
  is read as written, and with a `BZERO` card that states 0 as unsigned data stored less 32768. A 32-bit integer XISF is
  refused. Lights and masters in 16-bit counts give the same pixels as before.
- **A calibrated light states its gain and its ceiling**: it keeps `EGAIN` and states `SLM_GAIN`, electrons per 1.0 of its
  own values (not after a flat applied without normalization), and `SLM_CEIL` when the camera clips under half scale.
  `measure` reads them. A frame with no gain source has no photon term.
- **A multiplicative normalization leaves a frame whose location is zero or below as it is.**
- **Local normalization**: stars the sensor clipped give no pair, by the mark `measure` made on the frame's own pixels; a
  frame is refitted only on the stars its scale uses (0.3.0 fitted all of them); star pairs that disagree are dropped at
  Chauvenet's limit, 0.5 (was 0.3); the reference marks a pixel no member covers NaN, never 0.
- **Registration keeps clipped stars** and no longer cuts a star for a bright fitted peak, nor for its shape
  (`maxEccentricity`, 0.8): a frame's own trailing is common to its stars, so evenly trailed frames register. A frame
  whose stars a jerk of the mount broke up may still be refused.
- **Stars in a flat-divided frame are fitted with the noise at their place**, so the corners vote as the centre does.
- **Float XISF is read as stored**, and 8-bit frames give 0 to 255 counts in a master whatever the container. A synthetic
  bias is in ADU and converted by the first flat's scale. A FITS that is not read in rows (gzipped, tile-compressed, in an
  extension) reads as its plain twin.
- Rankings compare the weighted star count unrounded.

### Added

- **`measure` and the selection drop a grossly trailed or defocused frame** by its own stars, under every weight mode:
  `maxStreakShare` (0.40) with `streakCover` (0.30), and `maxRingShare` (0.5); the first and the last can be turned off.
  Such a frame sets no weight maximum. The reason names the figures.
- **An elongation cap**, `maxElongationPx` (0.1 to 20 px, off by default): how much longer than wide a frame's stars may
  be, in pixels. `measure.json` carries `elongationPx`.
- For hosts: `weights::{measurement_drop, selection_drop}` say why a frame leaves (`FrameDrop`, `DropKind`),
  `WeightInput::kept` keeps a frame despite the caps and the trailed and defocused rules, and `pick_eligible`,
  `compute_group_weights` and `star_count_ranks` are the rules the pipeline runs on. `NoReference` says which step left no
  frame to pick a reference from.
- A `SLM_GAIN` and unit reader for masters and frames: `integration::banded::{ScaleFeed, SampleScale, Told, unit_card}`,
  `integration::engine::frame_scale`, `light_cal::scale_cards`.

- The API documentation starts with an example and shows every layer; the README has a guide through a whole stack.

### Fixed

- **Quad seed failed when the subject's star list was much sparser than the reference's**
  ([#4](https://github.com/eg013ra1n/starloom/issues/4)): narrowband frames on a bright night were left out.
  When the whole lists give no seed, it is taken once more on the brightest stars of each list, as many as the shorter
  list has; every later step still runs on the whole lists. The frame's result carries a warning.
- **Frames with soft or bloated stars were measured on their hot pixels and got a high weight**
  ([#5](https://github.com/eg013ra1n/starloom/issues/5)). The width of the frame's stars landed at its lowest allowed
  value (1.5 px), the fit locked on to hot pixels and cosmic rays, and such a frame could be taken for the best of its
  group. Now single pixels sharper than a star can be are masked before the stars of a mono frame are listed, each star is
  fitted with its own width, a frame with fewer than ten good stars is said to be not measured, and the weight is read on
  the stars a frame shares with the others.
- **A canvas larger than its frames is no data.** The local normalization reference, the master and the drizzled master are
  measured on the pixels the frames cover. Before, a reference on a canvas its frames covered a small part of took its
  noise from the empty rest and gave no star. On a common canvas (`stats_on_covered`) the statistics read every pixel at
  least half the frames cover, not the largest rectangle inside them, which frames turned against the canvas leave small;
  a master of one frame set no longer reads the bare strips at its edges. The combination itself is as it was: a master
  moves only where another local normalization scale rejects another sample. For hosts:
  `measure::measure_planes_covered`, `crop::covered_area`, `GroupOutput::measure_area` (was `measure_rect`) and
  `DrizzleInput::stats_area` (was `stats_rect`).
- `range_low` and `range_high`, when set, are on the normalization stage's key: a bound set after a first run read the
  reference made without it.

## [0.3.0] — 2026-11-29

Prebuilt `starloom` binaries, crates.io publication, and two rejection kernels rewritten from the published methods with
exact results. Those two move numbers: `ENGINE_VERSION`, `INTEGRATE_VERSION` and `LN_MODEL_VERSION` (the local-
normalization reference is combined by the linear-fit clip) rise (2, 2 and 5). Every other stage version stays
(`MEASURE_STAGE_VERSION` 1, `ALIGN_VERSION` 1, `SNR_GAIN_VERSION` 2, `DRIZZLE_KERNEL_VERSION` 2,
`PASS1_ARTIFACT_VERSION` 1, `LN_GRID_VERSION` 1, `FITS_ARTIFACT_VERSION` 3, `LIGHT_CAL_VERSION` 1, `PIPELINE_VERSION` 1;
rustafits' `MEASURE_VERSION` 8), and every existing golden row keeps its checksum (re-keyed to the new versions); the
aarch64-macos rows run on the same numbers with solvemyastro 0.4.1 and rustafits 1.10.0.

### Added

- **`stack --rejection <method>`** takes every method by name with the parameters Athenaeum seeds when that method is picked: `percentileClip` 0.2/0.1, `sigmaClip` 4/3, `winsorizedSigma` 4/3, `linearFitClip` 5/3.5, `minMax` 1/1, `esd` 0.3/0.05/1.5, `rcr` 0.5 (`auto` and `none` as before; a JSON object still sets every parameter). Until now only `auto` and `none` worked by name. `RejectionChoice::seeded` gives the same choices to a library caller.
- **Prebuilt binaries.** Each release carries `starloom-<version>-<target>.tar.gz` (`.zip` on Windows) for
  `aarch64-apple-darwin`, `x86_64-unknown-linux-gnu` (built on Ubuntu 22.04: glibc 2.35 or newer) and
  `x86_64-pc-windows-msvc` (the Visual C++ runtime linked in, the Universal CRT from Windows itself: nothing to install, and the same floating-point results as a plain build), each with a `.sha256` file. The
  README says how to check one and, on macOS, how to clear the quarantine mark of the unsigned binary.
- **crates.io.** The release workflow publishes the crate (`cargo install starloom --features cli --locked`), and CI
  runs `cargo publish --dry-run --locked` on every push. The package leaves out the agent docs, the CI files and the
  toolchain pin.
- The README says which of the command's files Athenaeum's scanner skips (the intermediates) and which it catalogs (the
  masters).
- The README names the papers the methods come from, by stage, and says that every algorithm was written from scratch
  from them and from Athenaeum's design documents, with no code taken from another program. `CLAUDE.md` states that rule
  (no copied code, other programs used only to compare results) in place of the old ban on naming other programs.
- `docs/methods-0.3.0.md` writes up the two rewritten rejection kernels: the methods, the measurements against the 0.2
  routines, a 92-frame group stacked by both, and the literature searched.

### Changed

- **Exact ESD critical values.** The generalized ESD rejection's critical values are now exact to a few units in the last
  place (within 4 ulp of 50-digit reference values at 616 (m, α) points: m = 3 to 50 and 40 sizes up to 20 000
  frames). Before, they were off by about 800 ulp typically and by up to 7.5e−7 (relative) at stacks of 3 or 4 frames
  with a small `alpha`, where the old search capped the t value. They are also computed 4–20 times faster. A decision changes only for a sample within that
  difference of the threshold.
- **The exact line for linear-fit clipping.** The least-absolute-deviation line the linear-fit clip measures residuals
  against is now the exact minimum. Before, it stopped above the minimum on about 93 % of stacks (by up to 5e−4 of the
  objective, 1.5e−5 on average), and where the minimum is not one line it returned whichever optimal line its search
  reached. It now returns one canonical line there (the middle of the optimal slopes, then of the optimal intercepts),
  the same whatever the starting slope. The line is faster too (0.4–0.8× the time per call, a whole linear-fit
  rejection 0.5–0.7×). Samples near the rejection thresholds can change side, so a master built with linear-fit
  clipping can change slightly.
- Both are deterministic: the same bits on every run and thread count, and for the line on every platform (the ESD values
  use the system math library, as before).
- `ENGINE_VERSION` 1 → 2 (calibration masters and master lights combine through both kernels), `INTEGRATE_VERSION`
  1 → 2 and `LN_MODEL_VERSION` 4 → 5 (the normalization reference is combined by the linear-fit clip, so its pixels move
  with the line; the normalization and seeds-calibration stage hashes fold it, so a cached normalization misses once). The rows of the integrate, SNR gain, master bias, master flat and pipeline goldens keep their checksums under
  the new versions; four new golden stages run the linear-fit and ESD rejections on stacks that sweep one sample
  across its rejection boundary (a stack whose least-absolute-deviation line is not unique, so the canonical line
  decides; a 78-frame stack whose critical value is an even-ν, above-64 one), so a later change that moves a
  rejection decision on those stacks is caught (the unit tests, not these rows, hold the kernels' accuracy).
- Telemetry renames: `IntegrationOutput::medfit_evals_total` is now `lad_steps_total` (the line's pencil steps, not the
  old search's evaluations), and the `plane integrated` log field `medfit_evals_mean` is now `lad_steps_mean`.
- **solvemyastro comes from crates.io** (`0.4.1`, its base layer only) in place of a git revision, so every dependency
  resolves by version and the crate can be published. `Cargo.lock` moves solvemyastro (git 0.2.0 to 0.4.1) and chacha20
  (0.10.1, which crates.io has yanked, to 0.10.2); every stage golden row holds unchanged.
- **Windows: frame paths are compared without regard to case.** Two frame paths that differ only in letter case, the
  drive letter included, or in `/` against `\` are one frame at every stage of the pipeline and the command (the
  manifest's source facts, the measurement, transform and normalization rows, `--reference` inside the frames, the
  given-twice check, the calibration caches). A user who types `D:\Lights\L_01.FITS` for `measure` and
  `d:\lights\l_01.fits` for `register` no longer gets a missing-input refusal. The manifest and the reports keep the
  spelling first recorded. Letters are folded one to one by their simple upper case, as the file system does (the Kelvin
  sign is not `k`), and a verbatim prefix (`\\?\D:\...`, `\\?\UNC\server\share`) is dropped before the comparison.
  Linux and macOS compare paths as before. The pipeline's `source_facts` and `finish` take
  and return a `FrameMap` (in the new `pipeline::frame_key`) in place of a `BTreeMap<PathBuf, _>`.

### Removed

- `integration::student_t::regularized_incomplete_beta` and the public `integration::student_t::t_quantile` (the ESD
  critical values no longer go through either; the t quantile is internal now, written for the ESD test's tail).

### Fixed

- **The log is no longer held in memory for a whole run.** Once a command has read its inputs and its first stage
  starts, the lines held so far go to `logs/<stamp>-<command>.jsonl` and every later line is written as it is made. One
  event is one write, so the lines of two threads never interleave. A log file that cannot be opened is told once on
  stderr, and the summary, the history row (with an empty log file) and the exit code still follow.
- **A refused command no longer leaves a working folder behind.** A command refused (exit 2) before it wrote anything
  into a working folder that did not exist yet used to make `starloom-work/` (in the current folder, without `-w`) with a
  log, a history row and an empty `.tmp`. It now makes nothing and says the refusal on stderr only. A folder that exists,
  or a command that wrote something, keeps its log and history row as before.

### Tests

- Every test names its files and folders with letters, digits, `_` and `-` only.
- A `cli_e2e` test fails when a refused or read-only command leaves `starloom-work/` behind; a Windows-only one retypes
  the frames at each stage in another case.
- The ESD critical values are checked against 616 reference values (`tests/fixtures/esd-lambda-oracle.tsv`) and the closed
  forms at 3 and 4 frames; the linear-fit line against a brute-force minimum on 1 560 seeded stacks and on crowded ones
  (a saturated core, 80 % exact zeros, values quantized by 16), a table of exact cases, the same answer from three
  different starts and from a learned window of any width, and a descent that always ends on an optimal vertex.

## [0.2.0] — 2026-11-25

starloom is now a program as well as a library. The new `starloom` command calibrates, measures, registers, normalizes
and stacks FITS and XISF frames from raw files, with no catalog and no application around it, and it writes the same
bytes as Athenaeum's own run on the same frames, masters and config. No stage output of the existing library moves:
every stage version stays and every existing golden row is unchanged.

### Added

- **The `starloom` command** (feature `cli`; `cargo install --git https://github.com/eg013ra1n/starloom --features cli
  --locked`). Commands: `facts`, `master <bias|dark|flat>`, `calibrate`, `measure`, `register`, `normalize`, `stack`,
  `run` (every stage in one go) and `config show`. Global flags: `-w/--work`, `--preset`, `--config`, `--set
  path=value`, `--threads`, `--memory`, `-v/-vv`. The short flags (`--psf`, `--weights`, `--rejection`, `--drizzle`,
  `--no-debayer`, `--no-hot-pixels`) are each one `--set`. An Athenaeum stacking config works as `--config`; the keys
  the command does not read are named on stderr.
- **A working folder holds the stages' products** (`starloom-work` by default): `masters/`, `calibrated/`, `measure/`,
  `register/`, `ln/`, `stack/`, `logs/` and the manifest `starloom.json`. A command given no frames takes them from the
  previous stage's entry there, in their recorded order, and `--measure`, `--transforms` and `--ln` name the products to
  read instead. Frames given on the command line win. A product named on the command line is read together with its own
  folder, so a stage can run in a fresh working folder.
- **Manual mode.** The stages are not linked. The command never compares one stage's products with another's and never
  refuses a product as stale: you decide what to re-run and what to clean. A missing input (a frame with no
  measurement, transform or normalization file) is an ordinary error that names the frame and the command that makes it.
  The manifest is a journal of what each command did, for you to read.
- **Logs and history.** Every command except `facts` and `config show` writes `<work>/logs/<UTC stamp>-<command>.jsonl`
  (debug-level JSON, whatever `-v` says), appends a row to the manifest's `history` (also when it fails or is
  refused) and ends with one summary line on stderr. stdout carries products only (`facts --json`, `config show`).
  Exit codes: 0 done, 1 an internal or I/O failure, 2 an input you must change (a usage error, a bad `--set` or config,
  a frame with no transform, a calibration that does not fit, a light that is a dark, flat or bias, fewer than three
  frames). There is no Ctrl-C handler: a killed command leaves only `.tmp/` and part files, which the next writing
  command clears.
- **Compressed raw frames.** `master`, `calibrate`, `run` and `facts` take `.fz`, `.fits.gz` and FITS with extension
  HDUs, besides plain FITS and XISF. The products are plain FITS (or XISF with `--format xisf`). Reading a gzip file's
  header inflates the whole file, which takes seconds per frame.
- **`--psf auto|moffat4|moffat=<beta>`.** A Moffat star profile with your own beta (1.5 to 100), in measurement and in
  local normalization. `moffat=4` measures bit for bit like `moffat4` but has its own hash.
- **Files that carry what made them.** Every file the command writes has `SLM_VER`, `SLM_CFG` and `SLM_PLV`; masters
  `SLM_REC` (and a flat's `SLM_FNRM`, `SLM_FNR`, `SLM_FNG`, `SLM_FNB`); calibrated lights an `SLM_` twin of every card
  Athenaeum writes there; master lights `SLM_REF`, `SLM_MSV`, `SLM_MV`, `SLM_ALV`, `SLM_LNV`, `SLM_INV` (and
  `SLM_DZV` on a drizzle). The command writes and reads no `ATH_` card.
- **Versioned working-folder formats**, each tagged and refused when written by another version: the manifest
  `starloom.json`, `measure.json` (with `measure.csv`), `transforms.json`, `weights.json` and `ln/normalize.json`. The
  star fits are `.athf` files and the local-normalization grids `.athln` files, as in Athenaeum. A non-finite float is
  stored as `null`.
- **The `pipeline` layer** (feature `pipeline`, on `stack`) that the command drives, usable as a library on the
  caller's rayon pool: inputs (files, folders and globs expanded by file name, refusing two frames with one stem),
  calibration plans, config levels (preset, file, `--set`, then Athenaeum's resolution), stage hashes, and the stages
  `build_master`, `calibrate`, `measure`, `register`, `normalize`, `stack` and `run`. It builds no thread pool and
  writes nothing to stdout or stderr. Every mismatch it can find from headers alone (a calibration frame of another
  size, a flat of another CFA phase, a raw set of fewer than three frames) is found before any pixel is read.
- **`stacking::config::resolve_algorithm`**, the algorithm half of Athenaeum's config resolution (the clamps, the LN
  fields, the `fitStars` canonical form), so a `--set` value resolves and hashes as it does in Athenaeum.
- A `pipeline` row in the stage goldens (a whole `run` with the drizzle) and a golden row for the `.athf` format.

### Changed

- rustafits 1.10.0 (from crates.io): `.fz`, `.fits.gz` and extension-HDU files, one public header reader, and
  `PsfModel::Moffat(f64)` (the TypeScript mirror carries it too).
- Items that were pure functions of Athenaeum's core moved here byte for byte, and core re-exports them at the old paths:
  `StackingPreset`, `AlgorithmConfig`, `algorithm_preset` and the four stage subtrees, `CalibratedLightOptions`,
  `resolve_recipe`, the debayer glue, `flat_channel_norms`, `sky_penalized_order` and `reference_coverage`,
  `header_pixel_scale_arcsec`, `map_scale`, `wants_cfa_mosaic`, `pick_ln_anchor`, `orientation::row_order_is_bottom_up`
  and the `.athf` format with `FITS_ARTIFACT_VERSION` 3. `light_cal::calibrate_light_compute_resolved` takes a flat
  divisor resolved once for a batch.
- `[profile.release]` is `lto = "thin"`, `codegen-units = 4`, Athenaeum's release profile. Equality with Athenaeum is
  claimed for that profile only.
- CI runs the `cli` layer on Linux, macOS and Windows and installs the binary on Linux.
- The stage golden rows now cover x86_64 Linux and Windows as well as macOS, each copied from its own CI run, so every platform checks its numbers and not only their determinism.

### Differences from Athenaeum's own run

On the pixel path the command mirrors Athenaeum's run step for step (measured on two lab sets, a mono and an OSC one:
equal at every stage, masters, calibrated frames, measurements, transforms, weights, normalization, stack and drizzle).
What it does differently, on purpose:

- It registers everything onto one reference, a calibrated frame you name or the best-weighted frame (`auto`); it has
  no two-pass reference pick, no plate-solve seed, no project grid and no `registration.geometry`. A frame Athenaeum
  rescues with the plate-solve seed can fail here.
- A reference outside the frames gets fresh star detection instead of the measurement's star fits.
- With fewer than three included frames, `measure` and `register` warn and go on where Athenaeum skips the group;
  `stack` still refuses to integrate fewer than three.
- An exact tie between two frames when the normalization anchor is picked breaks on the frame index, not the catalog
  id; so does an exact weight tie in local normalization's seed-calibration frame selection (it can pick another
  sample, hence another scale).
- A Bayer drizzle needs the calibrated mosaics (`calibrate --keep-mosaic`) and is refused without them, where
  Athenaeum falls back to the debayered deposit. No drizzle coverage map is written.
- `run --reference <file>` needs the file to exist before calibration: give a calibrated frame, or use `auto`.
- The frame order is by DATE-OBS, then by input position (Athenaeum's is by DATE-OBS, then catalog id).
- Frame paths are compared as given, case-sensitively, also on Windows.

### Stage versions

No stage version moves: `MEASURE_STAGE_VERSION` 1, `ALIGN_VERSION` 1, `LN_MODEL_VERSION` 4, `SNR_GAIN_VERSION` 2,
`DRIZZLE_KERNEL_VERSION` 2, `PASS1_ARTIFACT_VERSION` 1, the `.athln` `LN_GRID_VERSION` 1, `FITS_ARTIFACT_VERSION` 3
(the `.athf` version, now starloom's), `LIGHT_CAL_VERSION` 1, `INTEGRATE_VERSION` 1, `ENGINE_VERSION` 1; rustafits'
`MEASURE_VERSION` 8. New, for the working folder: `PIPELINE_VERSION`, `MANIFEST_VERSION`, `MEASURE_REPORT_VERSION`,
`TRANSFORMS_VERSION`, `WEIGHTS_VERSION` and `NORMALIZE_REPORT_VERSION`, each 1.

## [0.1.2] — 2026-11-23

Test-only. No stage output moves; every stage version stays and the golden rows are unchanged.

### Fixed

- The drizzle test `deposit_skip_predicate_never_rejects_a_pixel_with_nonzero_clipped_area` holds
  `grid_counters::exclusive()`: it built TPS grids without it, and on a 16-thread Windows runner one of them again
  landed inside `registered_source`'s one-grid-per-frame count. It was the last such test (an `on_build` check run on
  one thread found no other).

### Changed

- This crate's own tests enforce the rule: a TPS grid built while nobody holds the lock panics in the test that built
  it, by name, instead of skewing another test's count (`cfg(test)` only; `test-support` builds are unchanged).

## [0.1.1] — 2026-11-23

Test-only. No stage output moves; every stage version stays and the golden rows are unchanged.

### Fixed

- The drizzle phase-table TPS pin and the common-set flipped-map test hold `grid_counters::exclusive()`, as every
  test that builds a TPS grid must: the counters are process-global, and on a 16-thread Windows runner one of their
  grids landed inside `registered_source`'s one-grid-per-frame count (2, not 1).

## [0.1.0] — 2026-11-23

The stacking kernel as its own repository, extracted from Athenaeum bit for bit: geometry and resampling, the
FITS/XISF writer core, light calibration, star measurement, registration, outlier-rejecting integration, drizzle and
frame weighting, in three layers (base, `engine`, `stack`) plus `ts` and `test-support`. Dependencies resolve by
version: rustafits 1.9.1 from crates.io and solvemyastro by git revision.

### Stage versions

`MEASURE_STAGE_VERSION` 1, `ALIGN_VERSION` 1, `LN_MODEL_VERSION` 4, `SNR_GAIN_VERSION` 2, `DRIZZLE_KERNEL_VERSION` 2,
`PASS1_ARTIFACT_VERSION` 1, the `.athln` `LN_GRID_VERSION` 1, `LIGHT_CAL_VERSION` 1, `INTEGRATE_VERSION` 1, `ENGINE_VERSION` 1; rustafits'
`MEASURE_VERSION` 8. The stage goldens (`tests/stage_goldens.rs`) hold these.
