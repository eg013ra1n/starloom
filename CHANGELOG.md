# Changelog

All notable changes to starloom will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

**Each frame's weight is read against one anchor frame** (Athenaeum issue #82). The PSF-family weight read a frame's
flux on the stars 90 % of the group had, at least 20 of them; a group of several framings or with cloud had none and kept
each frame's own total, up to 45 % off. A frame's light is now the median ratio of its disc sums to the anchor's
over the stars the two share, among those whose predicted light in the frame has SNR 20 or more. A frame sharing under 3
stars is weighed as a not-measured frame and warned. `SNR_GAIN_VERSION` 4 (the gain is read at the anchor's candidate
positions).

Both frames of a pair are read in one disc with one sky ring: the first of the radii `4 x 2^(k/2)` px at or over 3 x the
wider FWHM (a disc of each frame's own FWHM holds more of a soft frame's star, and the light followed the seeing, by
+7.7 % per pixel of FWHM on one rig). `.athf` version 5 holds the seven sums of every star (89 bytes a record; a version 4
file is refused: run `starloom measure` again on the folder), the `measure --stars` CSV has the columns `ap0` to `ap6` in place of `ap_sum`,
`MEASURE_STAGE_VERSION` 10. A star within the ring's radius of a frame's edge is not shared by that pair.

- Gone: `common_flux`, `CommonOutcome`, `Usable`, `COMMON_MIN_STARS`, `COMMON_MIN_PRESENCE`, `COMMON_WARN_SHARE`,
  `set_is_small_against_candidates`, `Candidate::mean`, the anchor-map warning.
- New: `member_light`, `light_scale_spread`, `Candidate::ap` and `alone_px`; `match_member` returns the signals.

**Local normalization leaves out the stars the sensor clipped** (Athenaeum issue #80). Measure marks a star that hit the
sensor's limit on the frame's own pixels; the scale fit did not read the mark. It looked for clipped stars on the
resampled plane, at 0.75 of the plane's maximum, where most of them no longer show. A star marked in the frame's list now
gives no pair, on every colour plane, and stays a neighbour in the other stars' fits; a star marked in the list of a frame
the reference is integrated from gives none either. `LN_MODEL_VERSION` 10, which moves the normalization hash, so every
`.athln` is made again once.

- Gone with the old cut: `LnStarSelection::saturation` (a stored value is ignored), `SaturationMask`, the
  reference-frames map with its file and functions (`build_reference_saturation`, `write_reference_saturation`,
  `read_reference_saturation` and the rest), `TileStat::max` and the plane maximum of the tile table.
- New: `ln::clipped_stars`, `PreparedReferenceChannel::mark_clipped`, `ScaleResult::saturated`;
  `LnReferenceForDetection::build` and `build_masked` take the clipped stars' places in the reference.
- The normalize report is version 4: `referenceSaturation` left it. Older reports are still read.

**Auto rejects by ESD from 20 frames, not by the linear fit** (Athenaeum issue #78). `RejectionChoice::Auto` at 20
frames or more resolves to exactly what `seeded("esd")` gives (outliers 0.3, alpha 0.05, low relaxation 1.5; nothing
tuned). Under 20 frames nothing changes, and `linearFitClip` stays a choice. `INTEGRATE_VERSION` 4. ESD here stops at
the first test that fails, not at Rosner's largest one that passes: on long stacks the star cores of the sharpest
frames stay whole, and a hot pixel that falls on one spot in more than about one frame of ten stays (of 92 samples 8
equal hot ones go, 13 stay).

**Local normalization drops disagreeing star pairs at Chauvenet's limit** (Athenaeum issue #77). The robust fit of the
matched stars' flux ratios used a limit of 0.3, a value taken from another program; it is now `LN_RCR_LIMIT`, 0.5, the
published criterion (Maples et al. 2018). A few more pairs are dropped (on 24 mono and 24 one-shot-colour frames 60 and
126 more of 12 000 and 36 000), none comes back. `LN_MODEL_VERSION` 9, which moves the normalization hash, so every
`.athln` is made again once.

**Local normalization fits only the stars its scale uses** (Athenaeum issue #50). The refit of a frame on the reference's
grid used to fit every star the two share (5 000 to 7 600 per channel on the frames measured) for a scale read from 500.
It now walks the stars in the selection's own order (the reference star's brightness, after the reference side's cuts) and
stops when the selection's `maxStars` pairs are measured (the quota, then the shortfall, then rounds of at least as many as
are fitted already, so a list that ends just under the quota takes a few rounds); with fewer than 20 pairs over the signal-to-noise cut it fits
all of them, as before. A star's fit does not change: the stars left out are still its neighbours. The common aperture's
FWHM is now the median over the pairs used, so the scale moves a little; `LN_MODEL_VERSION` 8, which moves the
normalization hash. `ScaleResult::matches` counts the pairs fitted, and `ref_frames_saturated` the stars that only the
reference-frames mask leaves out, counted before the refit.

**Fields nothing used are gone from `stacking::measure`** (Athenaeum issue #75): `MeasureOptions::min_snr`, which no
measurement read, and `MeasureTimings`' `background_ms`, `noise_ms`, `detect_ms` and `fit_ms`, which were always 0
(`read_ms` stays). Neither is in a stage hash or a stored measurement, so nothing is measured again. A stored measurement
whose `refusedByReason` names one of the six reasons rustafits removed still opens.

**The frame-common star set no longer reads a blend-neighbour mark** (Athenaeum issue #56). rustafits removed
`StarFlags::BLEND_NEIGHBOUR`. Nothing had set it, so no set and no weight moves.

**rustafits' `MEASURE_VERSION` 16** (Athenaeum issue #83). A star of a Bayer mosaic carries the aperture sum in its
`.athf` record (`ap_sum`), which was NaN; nothing here reads it yet, so no weight and no master moves. The measurement,
registration and normalization stage hashes move with the version they fold; no stage golden checksum moved.

**rustafits' `MEASURE_VERSION` 15** (Athenaeum issue #57). The star SNR reads the plane's noise correlation and the
debayer's shot spreading again, on planes stated mixed or unknown. The measurement, registration and normalization stage
hashes move with the version they fold; no stage golden checksum moved.

**rustafits reads the pixels** (Athenaeum issue #73). The band reader and `PlaneReader` take their layout, positional
reads and sample decode from `astroimage::stored`, and a frame that is not read in rows is spilled in its stored values
(`astroimage::stored`), not in the display reader's. Calibrated frames and masters of plain FITS and of 16-bit integer
XISF are unchanged bit for bit. What moved:

- A float XISF sample is exactly the stored f32 (it went through x 65535 and back); a master built from float XISF
  frames holds their stored values and states that unit (`SLM_FULL`).
- A master built from 8-bit XISF, or 8-bit FITS that is not read in rows (gzipped, tile-compressed, in an extension),
  holds 0..255 counts, as one built from plain 8-bit FITS does.
- A synthetic bias (`FlatPrecal::SyntheticBias`) is stated in ADU and converted by the first flat's scale; flats in the
  unit range as float FITS had it subtracted as it stood.
- A 16-bit FITS that is not read in rows and carries a `BZERO` / `BSCALE` other than the usual ones is no longer clamped
  to 0..65535: it reads as its plain twin.

API: `banded::PlaneKind` is `astroimage::stored::SampleKind`; `FitsInfo`, `probe_fits` and `fits_info_from_reader` are
gone (`astroimage::stored::{Reader, Layout}`); `ScaleFeed::fits` takes a `Layout`.

**No sample is dropped for being at or below zero** (Athenaeum issue #72). A calibrated sample below zero is noise around
a dark sky; dropping it lifted the background of a narrowband stack and weakened faint signal.

- `IntegrationConfig::default().range_low` is `None` (was `Some(0.0)`). Set it to 0 for frames already aligned in another
  program, whose black borders are written as 0: without it they enter the combine. `INTEGRATE_VERSION` 3.
- The local normalization's tile cleaning has no low clip (was 4.5e-5 of full scale): every finite pixel up to the high
  clip enters its tile, whose own sigma clip deals with dead pixels. `LN_MODEL_VERSION` 7, which moves the normalization
  stage hash.

- The LN reference marks the pixels no member covers NaN for every caller, never 0.
- `range_low` and `range_high`, when set, are on the normalization stage's key: the LN reference is integrated within
  them, and a bound set after a first run used to read the reference made without it.

API: `CleaningParams::low_clip` is gone; `build_reference` no longer takes `empty_as_nan`.

**Every frame enters by its own scale** (Athenaeum issue #70; needs rustafits' `scale` module and `MEASURE_VERSION` 14).
`MEASURE_STAGE_VERSION` 9 (8 was never released) and `LIGHT_CAL_VERSION` 2, which now enters the calibration stage hash,
so calibrated files are made again once. Lights and masters in 16-bit counts give the same pixel bytes as before.

- BITPIX 16 with a `BZERO` card that states 0 is read as unsigned 16-bit, stored less 32768 (rustafits'
  `scale::fits_bzero`); with no card the signed values are read as written.
- Lights in float give 0-1 output (counts were written through unscaled before). A dark or bias in another unit is
  converted; one whose scale cannot be read is refused (`IntegrationError::Scale`). A float dark or bias that states no
  scale and reads as the unit range is taken as 16-bit counts when it would otherwise scatter more than the frame it is
  subtracted from, and refused when that frame has no scatter to compare with.
- A master is combined in its first frame's unit, whatever the formats of the others, and a flat's pre-calibration
  master is brought into it. Masters state the stored number that stands for 1.0 (`SLM_FULL`).
- A calibrated light keeps the camera's `EGAIN` and states `SLM_GAIN`, e- per 1.0 of its own values (the sensor's gain
  over `2^shift` on a camera written shifted into 16 bits, times the light's full scale); none for a flat applied without
  normalization. Measure reads `SLM_GAIN` first, then `EGAIN`. A light clipped under half scale states its ceiling
  (`SLM_CEIL`), which Measure reads.
- A frame with no gain source has no photon term (the measurement's `gain` is `Option<f64>`, rustafits' gain has no
  fallback). A multiplicative normalization leaves a frame whose location is zero or below as it is.

API: `LightCalInputs` loses `scale_divisor`, `scale_divisor_for_bitpix` and `OUTPUT_SCALE_DIVISOR` are gone,
`LightCalOutcome` gains `scale_divisor`, `gain_factor`, `ceiling` and `apply_to_cards`, `light_cal` gains `GAIN_CARD`,
`PreloadedPlane` gains `scale`, `FlatPrecal::MasterFrame` gains `scale`, `integration::engine` gains `frame_scale`, and
`integration::banded` gains `ScaleFeed`, `SampleScale`, `Told`, `unit_card` and `refuse_int32_xisf` (a 32-bit integer
XISF is refused), `light_cal` also `scale_cards`, `XisfBounds` gains `UpTo` (a master's own full scale; `attr` returns a
`String`) and is no longer `Eq`.

One star list per frame (issue #5) and a registration fix (issue #4). The first changes numbers and file formats: this
is a breaking release for anyone who keeps a working folder or calls the library, and every stacking set is measured
again once (OSC sets from Calibrate on, mono sets from Measure on). It needs the rustafits star measurement of
`MEASURE_VERSION` 12, its `MeasureOptions::block_floor` and its streak facts (`PlaneMeasurement::judged`, `streak_share`, `streak_cover`). Versions that move: `MEASURE_STAGE_VERSION` 7 (2 = the one star list per frame, 3 = the flux sums take no fit flagged saturated, issue #35, 4 = a binding limit's list under the block's floor, issue #37, 5 = the channel carries the gross facts, issue #29, 6 = it carries the elongation, issue #29 part 2, 7 = a calibrated plane's fits read the noise by position, issue #42), `FITS_ARTIFACT_VERSION` 4 (the `.athf` file),
`LN_MODEL_VERSION` 6, `SNR_GAIN_VERSION` 3, `ALIGN_VERSION` 3 (2 = the quad seed's retry on the brightest stars, issue #4; 3 = registration's star list, issue #37), `MEASURE_REPORT_VERSION` 5 and `NORMALIZE_REPORT_VERSION` 3;
`PASS1_ARTIFACT_VERSION` is retired. Every other version stays.

### Changed

- **A calibrated plane's fits read the noise by position** (Athenaeum issue #42; rustafits' `MEASURE_VERSION` 12).
  `MEASURE_STAGE_VERSION` 6 -> 7: a star's window, pre-screen, fit and vote SNR on a flat-divided plane read the plane's
  noise times a local noise shape (the finest a trous layer's scatter per 128-px cell) at the star, where they read one
  noise for the whole frame, so the corners vote as the centre does. A raw plane's figures do not move. The measurement,
  registration and normalization stage hashes move with the versions they fold (the calibration one stands); the
  register, ln_model and pipeline stage goldens move, the measure, integrate and snr_gain ones do not.

- **A frame under ten voters keeps its place in the stack under the PSF-family weights** (Athenaeum issue #38). The
  selection no longer leaves a not-measured frame out for that (`weights::selection_drop` and `measurement_drop` read no
  "not measured" rule of their own; `measurement_drop` lost its `psf_family` argument, and `keep_takes` is gone: a stored
  keep takes wherever it can): such a frame is judged by its weight like any frame, "weight 0: no PSF signal" when it
  kept no fit and the 5 % floor after Register otherwise. A set FWHM, eccentricity, elongation or star-count cap still
  never passes an absent figure (`DropKind::NotMeasured`). `ChannelMeasurement::takes_group_c` makes a not-measured plane
  with kept fits and no `c` take the group channel's median `c` as a plane at floor (i) does (`substitute_group_c`; it
  still donates no `c` and is not counted at floor; the `metrics` payload is unchanged). The reweigh (pipeline
  `current_weights`, mirrored in Athenaeum's run) leaves such a frame out of the frame-common star set and weighs it on
  the members' scale (`weights::NotMeasuredScale`: its Measure-time raw weight times the median over the members of set
  weight over Measure-time weight, over the members' maximum, capped at 1; at its Measure-time weight when the group
  has no set), and the floor and the named-reference exception run on it as on a member. No stage's bytes move and no
  version changes. Two rules hold for it (Codex r1):
  - **One eligibility for every pick** (`weights::pick_eligible`): under the PSF family a not-measured frame is eligible
    for the auto registration reference, the two-pass candidates, the LN reference's members, the normalization anchor
    (`run_helpers::pick_ln_anchor_among`) and the best sub (`GroupInput::psf_family`, a new field) only when the group has
    no eligible measured frame; where it has one, the not-measured frames are filtered out BEFORE the ranking and before
    the top N is taken (a group of short subs alone is judged by their weight like measured frames, so it registers and
    stacks). A manual pin
    stays as it was. `ranking_weights` is gone.
  - **The maximum** (`compute_group_weights`): under the PSF family a not-measured frame sets no Measure-time weight
    maximum while the group has a measured frame that is weighed; the measured frames' maximum normalizes everyone, and a
    not-measured frame's normalized weight is capped at 1 (its stand-in `c` can lift its raw weight over every measured
    frame's, and must not push them under the 5 % floor). A group with no measured frame normalizes over its frames as
    before; outside the PSF family nothing changes.
  - **Codex r2.** The automatic registration reference needs a usable star list (`pipeline::register::pick_auto` skips a
    candidate with fewer than `align::MIN_INLIERS` stars after registration's cuts and takes the next, for any frame).
    The coverage filter of the LN reference's members counts the eligible frames only, in the anchor's order
    (`run_helpers::coverage_member_mask`, used by `pick_ln_anchor_among` and `Ranking::member_mask`). No stage's bytes move.
  - **Codex r3 and the Fable judge.** The measured preference is never stored: `MeasureFrame::measure_floored` is the
    Measure-time weight floor alone again (as PD-18 defined it; `measure.json` carries that meaning, and `finish` recomputes
    it at Register, so no report version moves). `pipeline::register::pick_auto` builds the pick's admissible mask (included,
    clear of the floor, a usable star list, asked for every such frame, measured or not) and evaluates `pick_eligible` over
    it last, so a measured frame with an unusable list or under the floor no longer blocks the not-measured frames. An empty
    mask names the first step that emptied it (`weights::NoReference`: nothing included, every included frame under the
    floor, no usable star list), the wording Athenaeum's run uses. No stage's bytes move.
  - The pipeline's fold records every plane that `takes_group_c()` in `folded_from` (a not-measured plane too), so a
    second finish, or a finish after `subset_measure`, restores it before it folds again.
- **The user's strictness: an elongation cap, a per-frame judgement the plan shares, and a kept frame** (Athenaeum issue
  #29 part 2). `ChannelMeasurement::elongation_px` is the frame's smear in pixels (rustafits'
  `FrameAggregates::elongation_px`: the shape voters' median long-axis FWHM less short-axis FWHM, before the pixel's box;
  `None` exactly where `eccentricity` is; `FrameMeasurement::mean_elongation_px_measured`), and
  `SelectionConfig::max_elongation_px` (range 0.1 to 20 px, default `None` = off; a stored selection without it reads
  `None`) drops a frame over it with `elongation 1.50 px above 1.25`, an absent figure under a set cap reading
  `not measured`. `weights::measurement_drop(measurement, selection, psf_family)` is the one per-frame judgement of
  the selection's rules (the gross bars, "not measured" under the PSF family, then the caps FWHM, eccentricity,
  elongation, stars) as a `FrameDrop { kind: DropKind, value, bar, text }` whose `reason()` is `select_frames`' text; it
  never reads the manual exclusion, a missing weight, the weight gate or a kept frame. `WeightInput::kept` is a frame the
  user keeps: it waives the gross bars and the four caps in `select_frames` and in `compute_group_weights` (a kept gross
  frame sets the weight maximum like any frame), and never the manual exclusion, a missing weight, "not measured" under
  the PSF family or the weight gate. `resolve_algorithm` clamps the gross bars and the elongation cap to their ranges
  (streak share 0.25 to 0.75, cover 0.25 to 0.8, ring share 0.3 to 0.9, elongation 0.1 to 20 px). The Measure payload
  gains `elongationPx` (`MEASURE_STAGE_VERSION` 6) and `measure.json` carries it (`MEASURE_REPORT_VERSION` 5: a version
  4 file is measured again); no figure moves, and the selection's bars stay out of the Measure, registration and
  normalization subtrees. The pipeline and the CLI keep nothing.
  After review: `weights::selection_drop(input, weight, selection, defers_weight_gate)` is the selection's verdict on
  one frame as a `FrameDrop` (`select_frames` and the deferring selection return its text), and `DropKind` gains
  `WeightFloor` (the weight gate: the frame's weight over the best, the fraction as the bar) and `NoWeight` (a missing
  weight input); `weights::keep_takes(measurement, psf_family)` is the one rule for whether a stored keep takes (not for
  a frame that did not measure under the PSF family); and `resolve_ln_fields`, the path every entry point shares, now
  clamps the selection's ranges, so a plan override or a decoded preset resolves them as `resolve_algorithm` does. No
  output bit moves. Part 3: the FWHM, eccentricity and elongation caps' reason text tells a value just above its bar
  from the bar (`FWHM 4.003 px above 4.000`, never `4.00 px above 4.00`): two decimals, or as many more as the two need.
- **Selection drops a grossly trailed or grossly defocused frame by its own Measure** (Athenaeum issue #29), under every
  weight mode and before "not measured", so a gross frame is told from a sparse one. Stacking's Measure asks for the
  ring census, and `ChannelMeasurement` carries the frame's one list's `judged`, `streakShare`, `streakCover`, `rings` and
  `ringTested` (a payload written before them reads 0 / `null`: no gross bar). `weights::gross_fault` says which bar a
  frame fails (`GrossFault::Trailed` / `Defocused`): trailed at `GROSS_TRAIL_MIN_JUDGED` (100) judged seeds or more,
  a streak share over `SelectionConfig::max_streak_share` (default 0.40, `None` = off) and a cover over `streak_cover`
  (default 0.30, range 0.25 to 0.8: the cells with 5 judged seeds or more and a streak share over one half, as a share
  of all 64 cells of the 8 × 8 grid, so one straight line reads at most 15 / 64 = 0.234 (two parallel trails up to about 30 / 64, a residual) and a sparse field cannot read as
  grossly trailed); defocused at `GROSS_DEFOCUS_MIN_TESTED` (10) tested stars or more and a ring share over
  `max_ring_share` (default 0.5, `None` = off). A stored selection without the fields reads the defaults. The reasons
  read `trailed: streaks 0.69 of 347 judged stars, over 0.92 of the field` and `defocused: 18 of 30 tested stars are
  rings` (`TRAILED_REASON_PREFIX`, `DEFOCUSED_REASON_PREFIX`, `is_gross_reason`). No figure moves; the measure payload
  does (`MEASURE_STAGE_VERSION` 5), and the bars are hashed where selection is (the stack stage hash, the config hash),
  never in the Measure, registration or normalization subtrees.
  `MEASURE_REPORT_VERSION` 4: a folded report (`finish`'s result) records the values the fold replaced on each
  frame's own row (`MeasureFrame::folded_from`; no stage writes a folded report), and `finish` puts them back and folds
  again under its own selection, so finishing a folded result under other gross bars, or after `subset_measure` removed
  a frame, gives exactly what finishing the measured report under those bars (or its subset) gives (the fold leaves a
  gross frame out of the donation and the take); a version 2 or 3 `measure.json` is refused and measured again.
- **A gross frame sets no weight maximum and weighs 0** (Athenaeum issue #29): `weights::compute_group_weights` is
  `compute_weights` under the group's `SelectionConfig`, the frames that fail a gross bar set no per-channel maximum (nor
  a `Formula` range) and their weight is 0 on every channel, so a trailed frame whose raw weight is the group's largest
  never pushes healthy frames under the 5 % floor, and a named reference kept despite the selection gives it no weight.
  The pipeline's Measure and its weights after registration call it.
- **The star limit never hands registration fewer stars than its budget** (issue #37). `stacking::measure::MeasureOptions`
  gains `block_floor` (rustafits' `BlockFloor`, `#[serde(default)]`: none when a payload lacks it): registration's budget
  and its cut, which the star limit's block must hold in fits registration keeps (`BlockFloor::keeps`, the one
  predicate `register::detect::passes_register_cuts` also asks, so the two cannot differ). The one constructor from a
  config is `AlgorithmConfig::measure_options()` (it replaces `MeasurementConfig::measure_options(scale_estimator)`),
  built on `AlgorithmConfig::block_floor()`: `registration.maxStars` and `registration.detection.minSnr`; the scale
  estimator comes from `normalization`, and every measurement of a run takes the options (frames,
  masters, the SNR gain's crops, LN's reference plane). At every positive budget, whatever it is against ⌈N / 2⌉ (a
  voter need not pass registration's cuts), the block is visited brightest first until it holds ⌈N / 2⌉ voters and the
  budget's worth of kept fits, counted at the precision a stored list holds (`f32`, as `read_fits` returns them); the
  rest keeps its own count over what is left. A frame whose first ⌈N / 2⌉ voters already hold the budget in kept fits
  has the limit alone's list, bit for bit; a frame where many voters fail registration's cuts gets a longer block, so its
  figures at N under twice the budget are not the limit alone's. The measurement and normalization stage hashes fold
  `registrationBlock` (`stars`, `minFitSnr`) whenever the budget is above 0, so every hash at the
  shipped N 9000 and B 2000 carries it and moves. `MEASURE_STAGE_VERSION` 4: a binding config's list moves. The pinned
  measurement, registration and normalization hashes follow; the aarch64-macos golden rows are re-keyed (no checksum
  moved), the x86_64 ones are recorded from CI.
- **Registration keeps the clipped stars** (issue #37). `register::detect::stars_from_fits` reads the fits carrying
  `BLOCK` of a list the limit cut, and rustafits sets `BLOCK` on the flagged clipped stars fitted apart, so those are
  read beside the block (a rest fit that is `SATURATED` alone is not: it is a per-frame sample; a whole list gives every
  fit as before), and
  `passes_register_cuts` no longer cuts a fit whose fitted `background + amplitude` reaches 0.95 of full scale (that was
  no test of clipping: on a real set at limit 1000 it refused 273 of 506 block fits a frame, none flagged clipped); the
  eccentricity and SNR cuts stay. `ALIGN_VERSION` 3. The aarch64-macos golden rows of register, warp and pipeline are
  re-keyed (no checksum moved); the x86_64 rows of those stages are recorded from CI.
- **A star flagged saturated is counted in the list and in no flux sum** (issue #35). The measurement's list now holds the
  clipped stars the per-star test flags (rustafits `MEASURE_VERSION` 11), flagged `SATURATED`. `stars_fitted` and
  `stars_unsaturated` count the list as before; `tflux`, `tmean_flux` and the RCR and winsorization over the mean
  fluxes (the PSF signal weight, `psf_snr` and the fallback reference pick) read the unflagged fits only. The common set
  reads voters, and a flagged fit is never one. Registration and local normalization read a flagged entry as they read
  the list (their own cuts). No stage golden checksum moved (no fixture holds a clipped star); the rows are keyed at `MEASURE_VERSION` 11 and `MEASURE_STAGE_VERSION` 3 (this change's version bump, 2 → 3).
- **Rankings compare the unrounded weighted star count.** The best sub of a group, the automatic reference and the
  normalization anchor break ties by the weighted (Horvitz-Thompson) star count as it is, not rounded to a whole
  number; only a count that is shown is rounded. New public `stacking::weights::star_count_ranks` turns the counts into
  the ranks the rankings read.
- **One star list per frame.** `measure` fits each star once and keeps that list; every figure of the frame is read from
  it: the FWHM, eccentricity and SNR, the PSF-signal weight, the common star set, the seeds of local normalization and
  the stars registration matches. Before, a frame was measured twice (a first pass to pick a group Moffat beta, a second
  at that beta), and registration and normalization ran detections of their own, so one frame could carry several
  different star counts and widths. Now they agree by construction. Frames of one set no longer share a fitted beta.
- **Not measured is explicit.** A frame with fewer than ten voting stars gets no FWHM, eccentricity or beta: they are
  empty (`null` in `measure.json`, an empty cell in `measure.csv`), never 0, and the frame is not measured. The weight
  selection leaves it out with the reason "not measured", a set maximum FWHM or eccentricity never passes it, and it is
  never ranked as the sharpest frame. A master's figures in the stack statistics and the drizzle statistics are
  explicit in the same way (`null` when not measured); a stored document with numbers still reads.
- **One PSF weight per frame.** An OSC frame's three channels carry the same PSF-signal weight, computed from the
  frame's one list and its noise; noise-family weights stay per channel. The common star set has one member per frame
  and reads weight-1 voters; the SNR gain reads weight-1 voters only, and a pair with a side that is not measured is not
  measured (gain 0, with the reason).
- **Registration reads the frame's list.** `register` runs no star detection of its own: it reads the frame's `.athf`
  list (a missing list is an error that names the frame), and a reference outside the stack is measured on the fly with
  the stack's Measure options. Local normalization seeds from the same list and refits with the one fit on the native
  plane; its seeds calibration is gone. The issue #4 retry below runs on these lists.
- **OSC frames are measured on the mosaic.** `calibrate` always keeps the calibrated mosaic beside a debayered frame
  (`c_<stem>.fits` next to `c_<stem>_d.fits`), and `measure` reads it; a debayered frame whose mosaic is missing is an
  error, never a silent fall back to the debayered planes. The file decides what a frame is (planes, Bayer pattern,
  `SLM_CDBM`), never its name. A calibration that writes a frame without a debayer removes the stale `_d` frame an
  earlier run left beside it.
- **The star limit and the detection threshold.** `measurement.maxStars` is the stacking star limit, counted in voting
  stars: default 9000, 10 to 1 000 000 (`--set` refuses a value outside the range; a stored config is clamped with a
  warning). `measurement.detectionThreshold` is the detection threshold in sigma, default 6, clamped to 2..20. Before, the
  threshold that reached the detector was the old `seedThreshold`; a stored config without the new key takes its
  `seedThreshold`.

### Breaking

- **Config keys removed.** `measurement.psfModel`, `seedSource`, `seedDetector`, `seedThreshold`, `seedPrefilter`,
  `fitStars` and `detectionSigma`, and `normalization.local.psfModel`. A stored config or an Athenaeum stacking config
  that still has them loads, and the keys are dropped; `--set` of one of them is refused as an unknown key.
- **Command line.** `--psf` is removed from `measure` and `run` (it exits 2 as an unknown argument). `--keep-mosaic`
  is still accepted, hidden, and warns that it is implied.
- **`.athf` version 4.** Each star record stores the vote SNR and the weight and its flags carry the voter, block and
  Gaussian bits; the header gains the frame's `whole` flag. A version 3 file is refused (measure again).
- **`measure.json` version 2.** The group beta and the one-pass leftovers are gone, the figures may be `null`, and a
  version 1 report is refused. `normalize.json` is version 3 (it no longer records a reference beta or calibration
  frames) and still reads versions 1 and 2.
- **Registration and normalization stage hashes move** (the measurement subtree has the new keys and the stage version),
  so every cached registration and normalization is redone once.
- **Library API.** Removed: the pass-1 artifact, seed sources, the group beta, the structure and prefilter modules, the
  seeds calibration and its types, and `register::detect::detect_stars`. `MeasureOptions` has no `Default` (use the
  constructor or `for_test`). `GroupStats::master_fwhm_px`, `master_eccentricity` and the drizzle statistics' `fwhm_px`
  and `eccentricity` are `Vec<Option<f64>>`. `normalize_frame` and the LN reference builders take the stack's
  `MeasureOptions`; `read_fits` returns the list with its `whole` flag and `write_fits` takes it.

### Fixed

- **Registration of a frame with far fewer stars than the reference** (issue #4). The quad seed matched the whole star
  lists only, and a quad is a star and its three nearest neighbours, so a frame of a bright night that keeps a few
  hundred registration stars against a reference that keeps 2 000 matched 0–2 quads and failed with "quad seed failed"
  (on the reporter's set, 174 of 556 lights). When the whole lists give no seed, the seed is now taken once more on the
  brightest `min(n_subject, n_reference)` stars of each list; pairing, RANSAC, the refit and every gate still run on the
  whole lists. The issue's two frames register at 0.155 and 0.148 px rms (240 and 89 inliers, coverage 1.00), and the
  frame's result carries the warning "quad seed taken on the brightest N stars of each list". A frame whose whole lists
  seed keeps its result bit for bit. `ALIGN_VERSION` rises to 2 (cached registrations are redone once); every golden
  row keeps its checksum.

### Removed

- **Registration's cut on a star's shape** (Athenaeum issue #86): `registration.detection.maxEccentricity`
  (`DetectionConfig::max_eccentricity`, 0.8). It left an evenly trailed frame no stars to register by, though a frame's own
  trailing is common to its stars and moves none against the others: of 33 frames of a colour set with stars of about
  1.45 × 2.4 px it registered 28, and 33 without it; of another set of 28, 12 and 28. What is no star is refused by the
  RANSAC and the coverage gate, as before. A config file that holds the key still loads: `starloom` names it as a key it
  does not read, and `--set registration.detection.maxEccentricity=…` is an unknown key. The user's own frame selection,
  `selection.maxEccentricity`, stays. `ALIGN_VERSION` 4, `MEASURE_STAGE_VERSION` 11 (the star limit's block no longer runs on
  for rounder stars). An exposure the mount jerked, whose stars are hooks or knots, may now be refused where the cut let it
  register on a few stars; two of 698 frames were, both far under the weight floor.
- `ChannelMeasurement::withhold` (Athenaeum's run no longer withholds the figures of a frame its catalog judged; its one
  caller is gone).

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
