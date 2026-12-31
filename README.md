# starloom

Starloom stacks astrophotography frames. It calibrates raw lights with your darks, flats and biases, measures the stars, registers the frames, evens out their backgrounds, rejects satellites and cosmic rays, and integrates what is left into one master light, with drizzle if you ask for it. It reads and writes FITS and XISF, mono and one-shot colour.

It is two things in one crate:

- **a command**, `starloom`, that goes from a folder of raw frames to a master;
- **a Rust library** with the same stages, for your own program. [Athenaeum](https://github.com/eg013ra1n/athenaeum), a desktop application for astrophotographers, is built on it.

Coming from 0.7? The command is used as before. Where a folder mixes cameras or telescopes, or holds frames another program aligned, run `register` again, and the steps after it: the master changes. A folder of one camera whose frames cover the reference gives the same master, bit for bit. Coming from 0.6? The command is used as before; on a folder with lights saved as whole numbers run `measure` again, and the steps after it, and where 0.6.0 lost frames of a group, `register` and the steps after it. Coming from 0.5? The command is used as before: run `measure` again on a folder you have, and the steps after it. A program that uses the library finds what changed in the tables of [0.6.0, 0.7.0 and 0.8.0](https://github.com/eg013ra1n/starloom/blob/main/CHANGELOG.md). Coming from 0.3.0? See [Upgrading from 0.3.0](https://github.com/eg013ra1n/starloom/blob/main/CHANGELOG.md#upgrading-from-030).

## Install

### A prebuilt binary

Prebuilt binaries are on the [GitHub release page](https://github.com/eg013ra1n/starloom/releases) of each version: one archive per target, `starloom-<version>-<target>`, and a `.sha256` file beside it.

| Target | Archive | Needs |
| ---- | ---- | ---- |
| `aarch64-apple-darwin` (Apple silicon) | `.tar.gz` | macOS 11 or newer |
| `x86_64-unknown-linux-gnu` | `.tar.gz` | glibc 2.35 or newer (Ubuntu 22.04, Debian 12, Fedora 36 and newer) |
| `x86_64-pc-windows-msvc` | `.zip` | Windows 10 or newer; no runtime to install (the Visual C++ runtime is linked into the binary; the Universal CRT is part of Windows) |

Each archive holds the `starloom` binary, `LICENSE`, `README.md` and `CHANGELOG.md`. Check the download against its checksum, unpack it and put `starloom` on your `PATH`:

```
shasum -a 256 -c starloom-*-aarch64-apple-darwin.tar.gz.sha256    # macOS; `sha256sum -c` on Linux
tar -xzf starloom-*-aarch64-apple-darwin.tar.gz
```

On Windows, `certutil -hashfile starloom-<version>-x86_64-pc-windows-msvc.zip SHA256` prints the hash to compare with the `.sha256` file, and the archive unpacks with Explorer or `tar -xf`.

The macOS binary is not signed, so macOS marks it as downloaded from the internet and refuses to start it. Clear the mark once:

```
xattr -d com.apple.quarantine ./starloom
```

### From crates.io

```
cargo install starloom --features cli --locked
```

It needs Rust 1.96 or newer. `starloom --version` and `starloom <command> --help` tell the rest.

### As a library

```toml
[dependencies]
starloom = "0.8"
```

This takes the default layers, `stack` and `ts`. See [The library](#the-library).

## Your first stack

Put the raw frames into folders, for example `lights`, `darks` and `flats`, and run:

```
starloom run lights --dark darks --flat flats -w work
```

The master is `work/stack/master.fits`. `--dark` and `--flat` take a folder, a quoted glob, or a master you already have. You need at least three lights, and at least three frames for each master made from raw frames.

`run` subtracts nothing from the flats here. If your flats need a bias or a dark flat, use a plan file. It also holds several nights, or several sets of flats, in one stack. `plan.toml`:

```toml
[[group]]
lights = "lights/*.fits"
dark = "darks"
flat = "flats/*.fits"
flat_precal = 500.0

[[group]]
lights = ["night2/lights"]
dark = "masters/dark_300s.fits"
flat = "masters/flat_L.fits"
```

```
starloom run --plan plan.toml --preset maximum-quality -w work
```

Relative paths and globs start at the plan's own folder. `dark`, `flat` and `bias` are each one master file, or a folder or glob of raw frames, or a list of those. `flat_precal` is a master file or a number of DN to subtract from every flat.

### Step by step

The same stack as separate commands. Each one finds the frames of the step before in the working folder, so you can look at the result, change an option and run a step again:

```
starloom facts lights
starloom master dark 'darks/*.fits' -w work
starloom master flat 'flats/*.fits' --synthetic-bias 500 -w work
starloom calibrate lights --dark work/masters/dark.fits --flat work/masters/flat.fits -w work
starloom measure -w work
starloom register --reference auto -w work
starloom normalize -w work
starloom stack --drizzle -w work
```

1. `facts` prints what the headers say: size, exposure, filter, gain. It writes nothing.
2. `master` makes the master dark and the master flat. `--synthetic-bias 500` subtracts 500 DN from every flat; use your camera's own offset, or `--precal` with a master bias or dark flat.
3. `calibrate` subtracts the dark, divides by the flat, replaces the hot pixels it finds in the master dark and debayers a colour frame. When the lights state no camera gain, it measures it from them.
4. `measure` lists the stars of every frame and weighs the frames. Look into `work/measure/measure.csv`: FWHM, eccentricity, weight, and why a frame was left out.
5. `register` finds how each frame lies on the reference. `auto` takes the frame with the best weight, and one whose guiding jumped only when every frame's did. When half of the other frames or less register on it, `register` tries others and takes the one most frames register on; a warning names both.
6. `normalize` works out how the background and brightness of each frame differ from a reference made of the best frames.
7. `stack` rejects outliers and integrates. `--drizzle` also writes a 2x drizzled master, `work/stack/master_drizzle2x.fits`.

**Do not skip `normalize`.** Local normalization of the output is off by default (`normalization.local.enabled`), but the default *rejection* compares the frames after local normalization (`normalization.rejection` is `local`), and `stack` refuses to start without it. To do without, give a config that does not ask for it to `stack`, such as `--preset fast-preview` or `--set normalization.rejection=scaleZeroOffset`.

**Options belong to a command, not to the folder.** `--preset`, `--config` and `--set` are not remembered: give them again to every step that should use them.

## Commands

| Command | What it does | Main products |
| ---- | ---- | ---- |
| `facts FILES` | prints the header facts of frames, one JSON object per line with `--json` | stdout only |
| `master <bias\|dark\|flat> FILES` | integrates raw frames into a master. Flats: `--precal FILE` or `--synthetic-bias DN`. `--recipe JSON`, `-o FILE` | `masters/<kind>.fits` |
| `calibrate [LIGHTS]` | calibrates raw lights with `--dark`, `--flat`, `--bias` (a master file, or raw frames, a folder or a glob) or a `--plan` file. The bias is used only when there is no dark. Measures the camera's gain when the lights state none. `--no-debayer`, `--no-hot-pixels`, `--format fits\|xisf` | `calibrated/c_<stem>.fits` |
| `measure [FRAMES]` | measures the stars of calibrated frames and weighs the frames. Lights saved as whole numbers (8, 16 or 32 bits) are brought to 0 to 1 first, in float copies. `--gain`, `--stars` | `measure/measure.json`, `measure.csv`, `measure/fits/*.athf`, `float/<stem>.fits` of whole-number lights |
| `register [FRAMES]` | registers every frame onto one reference, then weighs again. `--reference FILE\|auto`, `--write-registered`, `--measure` | `register/transforms.json`, `register/weights.json` |
| `normalize [FRAMES]` | builds the local normalization of every frame, when the config asks for it (the default does). `--measure`, `--transforms` | `ln/normalize.json`, `ln/*.athln` |
| `stack [FRAMES]` | integrates the frames. `--rejection`, `--weights`, `--drizzle`, `--format`, `-o DIR`, `--measure`, `--transforms`, `--ln` | `stack/master.fits`, `stack/weights.json`, and the drizzle and rejection maps when asked |
| `run [LIGHTS]` | every stage in one go. Takes the calibration options (`--dark`, `--flat`, `--bias`, `--plan`), `--reference`, `--format` and `-o`; anything else by `--preset`, `--config` or `--set` | all of the above |
| `config show` | prints the effective config (preset, file, `--set`) as JSON | stdout only |

Every command takes these:

| Option | Meaning |
| ---- | ---- |
| `-w`, `--work DIR` | the working folder, `starloom-work` by default |
| `--preset NAME` | `default`, `fast-preview` (bilinear, sigma clipping, no local normalization) or `maximum-quality` (distortion model, rejection maps, local normalization, 2x drizzle) |
| `--config FILE` | a `.toml` or `.json` config over the preset. A section in the file replaces the preset's section whole. An Athenaeum stacking config works; keys that are not read are named on stderr |
| `--set PATH=VALUE` | one config value by its path in `config show`, repeatable: `--set selection.maxFwhmPx=4.5` |
| `--threads N` | worker threads; by default every core, or `RAYON_NUM_THREADS` |
| `--memory SIZE` | the memory a stage may plan for, such as `16GB`; by default the machine's RAM |
| `-v`, `-vv` | more on stderr |

**Rejection.** `stack --rejection` takes a method by name with its default parameters: `auto`, `none`, `percentileClip` (0.2/0.1), `sigmaClip` (4/3), `winsorizedSigma` (4/3), `linearFitClip` (5/3.5), `minMax` (1/1), `esd` (0.3/0.05/1.5), `rcr` (0.5). A JSON object sets the parameters: `--rejection '{"method":"sigmaClip","sigmaLow":3,"sigmaHigh":3}'`. `auto` cuts by the noise a sample is expected to have under 8 frames, and picks Winsorized sigma from 8 to 19 and ESD from 20. Under 8 frames the noise decides alone only for a frame of which everything it rests on is known: its gain is stated in the file's own unit (**Gain**, below), its FWHM was measured, and `normalize` gave every frame of the group a grid. Any other frame loses a sample only when `percentileClip` would cut it too: a bright nebula stays whole, but so does a faint satellite on it, and the log says which fact is missing. `percentileClip` cuts by a share of a pixel's brightness, not by its noise: where the sky is dim it cuts sound samples.

**Weights.** `stack --weights` takes `psfSignalWeight` (the default), `psfSnr`, `noise`, `formula`, `exposure`, `keyword` or `none`. It weighs again from the stored measurements; nothing is measured twice.

**Gain.** The SNR of a frame needs the camera's gain. `measure` takes `--gain`, else the calibrated file's `SLM_GAIN`, else its `EGAIN`; with none of them the gain is estimated from the pixels. An `EGAIN` alone on a float file (no `SLM_CSCL`) is used too, but it is uncertain, as an estimate is: a light calibrated by another program may state it per count of a 12- or 14-bit camera. The `EGAIN` of a light of whole numbers is taken as e- per ADU of the camera, as `calibrate` takes a raw light's. A warning says how many frames have only an uncertain gain. `--gain` is in electrons per unit of the measured file: per ADU for an integer file, per 1.0 for a float file (what `calibrate` writes), which is the camera's e-/ADU times 65535 for a 16-bit camera: 0.25 e-/ADU is `--gain 16383.75`.

Many cameras state no gain in their files (no `EGAIN`: QHY, ToupTek, DWARF). `calibrate`, and so `run`, then measures it from your raw lights, one gain for each night and camera setting, and writes it into the calibrated files; `measure` picks it up by itself. It takes about a second a night, and a night runs from noon to noon UTC. It needs three lights in a row of one target, filter and exposure, and comes out better from five or more, spread over a night whose sky changes: read from eight lights of a night, it came within 5 % of the gain from flats on six nights of two cameras. When a night does not tell it (too few lights, a sky that hardly changes, overexposed frames), a warning says which night and why, and the lights are calibrated without it; give the gain to `measure --gain` then. `--gain` always wins over the file. A gain your camera states is never measured or changed.

**Lights calibrated by another program.** Give them to `measure`; `calibrate` is not needed. Float lights are read as they are and must hold values from 0 to 1. Lights saved as whole numbers, as ASTAP or Siril write them in 16 bits, are written once as 32-bit float from 0 to 1 into `float/` of the working folder, by the scale rule `calibrate` reads raw lights by, and every later step reads those copies (a 16-bit light's copy is twice its size). You can go on naming your own files: `register`, `normalize` and `stack` find the copy. A float and a whole-number light of the same numbers weigh the same and can be mixed in one stack. Save calibrated lights as 32-bit float when you can: 16 bits round every pixel and cut what stands above full brightness, and no copy brings that back. `measure` refuses a file whose `BSCALE` is not 1, because its header does not say which number is full brightness, and a frame `calibrate` debayered that was saved again as whole numbers. A light the other program also aligned may have a black border of zeros: it is left out by itself, with no option set.

**Two cameras or telescopes in one stack.** Give all their calibrated lights to `measure` and go on as usual. Three things to know:

- **The master has the field and the pixels of the reference.** `--reference FILE` of `register` names a frame of the camera you want it to have; what other frames show beyond its field is not in the master.
- **The headers must give the pixel size and the focal length** (`XPIXSZ`, `FOCALLEN`) when the pixels of the two differ on the sky by more than a quarter: `register` learns the step from them. Without them such a frame does not register.
- **Where one field ends inside the other,** the background is evened out over the area the frames share, and a star's light counts the same whatever the size of the pixels. A faint step can remain where bright nebula crosses the edge of the smaller field.

**Quote your globs** (`--dark 'darks/*.fits'`). The command then expands them the same way on every platform. An unquoted one is expanded by the shell, and `calibrate` would take the other files for lights (it refuses a light whose `IMAGETYP` is Dark, Flat or Bias, and says so).

## The working folder

```
starloom-work/
  starloom.json          the manifest: what each command made, with its config hash and versions, and the history
  masters/               master bias, dark, flat; group-<NN>-<kind>.fits when `calibrate` or `run` made it from raw frames
  calibrated/            c_<stem>.fits (c_<stem>_d.fits after a debayer; the mosaic, which `measure` reads, stays beside it as c_<stem>.fits)
  float/                 <stem>.fits, the 32-bit float copy of every light `measure` was given in whole numbers
  measure/               measure.json, measure.csv, fits/<stem>.p<plane>.athf, stars/ (with --stars)
  register/              transforms.json, weights.json, and the resampled frames with --write-registered
  ln/                    normalize.json, <stem>.athln, reference.fits (the reference it was measured against)
  stack/                 master.fits (or .xisf), master_rejlow.fits, master_rejhigh.fits, master_drizzle<s>x.fits, weights.json
  logs/                  <UTC stamp>-<command>.jsonl
  .tmp/                  scratch; the next writing command clears it
```

A stage builds each product beside its destination and renames it into place, and writes its manifest entry last, so an interrupted stage leaves no entry and nothing named like a finished product. One command runs in a working folder at a time: nothing locks it.

**Frames from the previous stage.** A command given no frames takes them from the manifest, in their recorded order: `measure` takes `calibrate`'s products, and `register`, `normalize` and `stack` take `measure`'s frames. Frames given on the command line win. `--measure FILE`, `--transforms FILE` and `--ln DIR` name the products to read instead of the ones in the working folder; a product named so is read together with its own folder (`--measure X` reads the star fits from the `fits/` folder beside X, and takes X's frames when given none; `--ln DIR` reads the `.athln` files from DIR), so a stage can run in a fresh working folder.

**Manual mode.** The stages are not linked. The command never compares one stage's products with another's and never refuses a product as stale: if you change the config after `measure`, you decide whether to run `measure` again, and what to delete. A missing input (a frame with no measurement, transform or `.athln`) is an ordinary error that names the frame and the command that makes it. The manifest is a journal for you to read, and nothing checks it.

**Logs and history.** Every command except `facts` and `config show` writes `logs/<UTC stamp>-<command>.jsonl` (when it is refused, exit 2, before it wrote anything into a working folder that does not exist yet, it makes no folder, log or history row, and says the refusal on stderr alone): debug-level JSON from `starloom`, `astroimage` and `solvemyastro`, whatever `-v` says, including every `error:`, `note:` and `warning:` line with its reason and the effective config. It also appends a `history` row to the manifest (when it fails or is refused too) and ends with one line on stderr: `starloom <command>: <N> frames (<k> excluded) in <elapsed>; wrote <main product>; log <file>`. stdout carries products only. Logs are never pruned; they are your files. Exit codes: 0 done, 1 an internal or I/O failure, 2 an input you must change (a usage error, which leaves no log and no history row; a bad `--set` or config; a frame with no transform; a calibration that does not fit; fewer than three frames). There is no Ctrl-C handler: a killed command leaves only `.tmp/` and part files.

**Working folders and Athenaeum.** If you also use Athenaeum, its scanner tells the command's files apart. The intermediates carry `SLM_PLV` and neither `SLM_REC` nor `SLM_MSV`: the rejection maps, the drizzle weight map, the calibrated lights, the float copies of whole-number lights, the registered copies and the local-normalization references. Athenaeum's scanner skips them, so a working folder inside a scanned folder does not fill the catalog with frames that are not yours. The masters carry `SLM_REC` (the calibration masters) or `SLM_MSV` (the master light and the drizzled master), and the scanner catalogs them.

## Formats and versions

Each file the working folder holds is tagged with its version and refused when another version wrote it: the manifest `starloom.json` (`MANIFEST_VERSION` 1), `measure.json` (`MEASURE_REPORT_VERSION` 5), `transforms.json` (`TRANSFORMS_VERSION` 1), `weights.json` (`WEIGHTS_VERSION` 1) and `ln/normalize.json` (`NORMALIZE_REPORT_VERSION` 4; it also reads the older versions), besides the `.athf` star fits (`FITS_ARTIFACT_VERSION` 5) and the `.athln` grids (`LN_GRID_VERSION` 1) that Athenaeum writes too. A non-finite float is stored as `null`. Every manifest entry and report records all the version constants of the build by their own names (`PIPELINE_VERSION` and the stage versions below), for you to read.

## Header cards

Every FITS or XISF file the command writes says what made it. It carries `SLM_VER` (the crate version), `SLM_CFG` (the hash of the whole algorithm config) and `SLM_PLV` (`PIPELINE_VERSION`), and never an `ATH_*` card. Masters carry `SLM_REC` (the integration recipe) and a flat `SLM_FNRM`, `SLM_FNR`, `SLM_FNG`, `SLM_FNB`, and all of them `SLM_FULL` (the stored number that stands for 1.0). Frames of different formats within a master, and a flat's pre-calibration master, are combined in the first frame's unit; a float dark or bias that states no scale and reads as the unit range is taken as 16-bit counts when it would otherwise scatter more than the frame it is subtracted from. A master flat's constants are read back from those cards, and a flat without them is recomputed from its pixels. Calibrated lights carry what was applied to them (`SLM_CDRK`, `SLM_CFLT` and `SLM_CBIA` hold the master's file name; `SLM_CSCL` the full scale of the light's counts (255, 65535 or 4294967295; a float light is brought to 16-bit counts); `SLM_CEIL` the camera's ceiling, when the light shows one; `EGAIN` as the camera wrote it, and `SLM_GAIN`, e- per 1.0 of the file's own values, when the raw light states a gain or its night gave one (the comment then says `measured`); `SLM_LCV`; `SLM_CHPX` when the hot-pixel pass ran; `SLM_CDBM` after a debayer). Master lights carry `SLM_REF` (the registration reference) and `SLM_MSV`, `SLM_MV`, `SLM_ALV`, `SLM_LNV`, `SLM_INV` (the measure-stage, rustafits measure, align, LN-model and integrate versions); drizzle outputs add `SLM_DRZ`, `SLM_DRZP`, `SLM_DRZK` and `SLM_DZV`. The gain a measurement uses is `--gain`, else `SLM_GAIN`, else `EGAIN` times `SLM_CSCL`, else none (the SNR then has no shot term, and one warning names the frames and `--gain`).

## Compressed raw input

`facts`, `master`, `calibrate` and `run` take `.fz`, `.fits.gz` (`.fit.gz`, `.fts.gz`) and FITS with extension HDUs, besides plain FITS and XISF, by their logical header. The products are plain FITS, or XISF with `--format xisf`. Reading a gzip file's header inflates the whole file, which takes seconds per frame, and a gzip light is inflated more than once. `measure`, `register`, `normalize` and `stack` read plain FITS only, as Athenaeum's run does, and refuse an XISF or compressed frame with the reason.

## Star measurement

`measure` makes one star list per frame in one pass: every star is fitted once, and every figure of the frame is read from that list: the FWHM, the eccentricity, the SNR, the weights, the stars `register` matches and the seeds of local normalization. A colour frame that `calibrate` debayered is measured on the calibrated mosaic kept beside it. The file decides that (one plane with a Bayer pattern), never its name; a debayered frame whose mosaic is missing is refused.

- **A star that votes** is one the fit measured well: not clipped by the sensor and bright enough over the noise. The figures of a frame are read from the voters.
- **A frame with fewer than ten voters is not measured.** `measure.json` holds `null` and the CSV empty cells for its FWHM and eccentricity. It is not left out for that alone: under the PSF weights it is weighed by the stars it kept, and the 5 % floor (`selection.minWeightFraction`) judges it like any frame. A frame with no fitted star weighs 0 and leaves with the reason "weight 0: no PSF signal". A cap you set on the FWHM, the eccentricity or the elongation drops it as "not measured".
- **A grossly trailed or defocused frame is dropped**, whatever the weights: `selection.maxStreakShare` (0.40) with `selection.streakCover` (0.30), and `selection.maxRingShare` (0.5). Set `maxStreakShare` or `maxRingShare` to `null` to turn that check off.
- **A frame whose guiding jumped is stacked**, but is not picked as the reference while another frame can be: see [below](#frames-whose-guiding-jumped).
- **The caps** `selection.maxFwhmPx`, `maxEccentricity`, `maxElongationPx` (0.1 to 20 px) and `minStars` are off by default.
- **The star limit** `measurement.maxStars` counts voters: 9000 by default, 10 to 1 000 000. **The detection threshold** `measurement.detectionThreshold` is in sigma: 6 by default, 2 to 20. `--set` refuses a star limit outside its range; one in a config file is clamped, with a warning.

### Frames whose guiding jumped

When the mount jumps in the middle of an exposure and stays there, every star of the frame stands twice, or has a tail, always on the same side. Such a frame still looks sharp and full of stars, so FWHM and eccentricity do not give it away. `measure` reads how much of a star's light is in that second image, and writes it to `measure/measure.json` as `secondImageLight`.

**The reference.** `--reference auto` begins with a frame with more than 6 % of the light in the second image only when every frame that could be the reference is like that. The second images are counted as stars and raise the frame's weight, so before 0.6.0 such a frame was often the reference, and the sound frames did not register on it: of 14 frames of M 51 only one was left in the stack, and now 12 are. A frame you name with `--reference FILE` is taken as it is.

A frame that jumped less, or in another way, can still be the best-weighted one. So `auto` also looks at the result: a reference stays when more than half of the other frames register on it. If not, up to ten frames are tried, first those that registered on none of the ones tried before, by turns the one with the least light in a second image and the one with the best weight. When more frames register on one of them, the reference is the best framed of the frames that belong with it, and it is registered on before it is taken:

```
warning: the reference c_98348.fits was left: only 0 of the other 13 frames registered on it; c_101115.fits was taken, 10 of 13 registered, and it is framed as most of them are
```

A good reference costs nothing extra. A try costs one registration of the group from the star lists: for 541 frames of 38 different fields, where nothing could be found, ten tries took 5 seconds instead of 1.

The frame taken can be one with a low weight, even one under `selection.minWeightFraction`, when all the frames above it have second images: registration needs its stars, not its depth. `--reference FILE` names another.

**The stack.** These frames are stacked like any other. When there are a few of them in a group, the rejection takes the second images out and they hardly show. When about half of the group is like that, the stars of the master can get jagged edges. Then leave them out:

```
starloom run lights --dark darks --flat flats --set selection.maxSecondImageLight=0.06 -w work
```

`selection.maxSecondImageLight` is the largest share of the light a second image may hold, 0.01 to 0.5; `null`, the default, leaves no frame out. Step by step, give it to `measure` and to every step after it. `measure/measure.csv` then gives the reason:

```
trailed: a second image or a tail beside every star holds 0.16 of the light, above 0.06
```

You lose the exposure of those frames: with one to four of them in a group, the master was 2 to 9 % noisier without them.

What the check does not see:

- A frame with fewer than 100 judged seeds (detections whose fit was tried) is not checked. In so sparse a field, chance neighbours can pass for a second image.
- A second image of 6 % or less does not keep a frame from being the reference.
- A folder measured by 0.5.0 does not hold the figure. Run `measure` again.

The 6 % is the limit at which rustafits calls a frame trailed (`star_measure::verdict::TRAIL_SECOND_IMAGE`). It is a decision made on real frames, not a number from a publication.

## Where it differs from Athenaeum

This section is for readers who also use Athenaeum. The command follows its stacking run step for step and is built to write the same pixels from the same frames, masters and config. It differs on purpose here:

- one reference for every frame: a calibrated FITS you name (`--reference FILE`, inside or outside the frames) or `auto`, the best-weighted frame at register time, checked by the rule Athenaeum uses (`stacking::reference`). A first reference that stays gets no two-pass pick of the framing here (one found by a search is picked by its framing in both), no plate-solve seed, no project grid and no `registration.geometry`; a frame Athenaeum rescues with the plate-solve seed can fail here, and `register` runs no star detection of its own: every frame's stars are read from its `measure` star list (a missing list is an error), and a reference outside the frames is measured on the fly with the stack's Measure options, its list written nowhere;
- with fewer than three included frames `measure` and `register` warn and go on, where Athenaeum skips the group; `stack` still refuses to integrate fewer than three;
- an exact tie when the normalization anchor is picked breaks on the frame index, not the catalog id;
- a Bayer drizzle needs the calibrated mosaics, which `calibrate` always keeps beside each debayered frame (`--keep-mosaic` is accepted and says it is implied), and is refused without them; no drizzle coverage map is written;
- frames are ordered by DATE-OBS, then by input position; frame paths are compared as `Path`s on Linux and macOS, and on Windows without regard to letter case (the drive letter included) or to `/` against `\`: `D:\Lights\L_01.FITS` typed at one stage and `d:/lights/l_01.fits` at the next are one frame, and the manifest and the reports keep the spelling first recorded;
- `run --reference FILE` needs the file to exist before calibration: give a calibrated frame, or use `auto`;
- the gain of lights that state none is measured by Athenaeum's rule, but from the lights you give the command; Athenaeum reads every light of that night and camera setting in its catalog, of any target and filter. From part of a night the two can differ by several per cent, and with them the SNR and, a little, the weights;
- no list of frames you keep or exclude by hand: give the command the frames you want;
- no cache, no staleness checks, no artifact reuse, no crop, no normalized-frame files, and no user-configured header rules.

## The library

The crate is built in layers, and each layer is a cargo feature, so you build only what you use:

| Feature | Adds | Pulls in |
| ---- | ---- | ---- |
| none | geometry, resampling, the FITS and XISF writers, light-calibration parameter types | nothing heavy |
| `engine` | integration, light calibration, hot-pixel correction | `rustafits` |
| `stack` | star measurement, registration, local normalization, rejection, drizzle, weights, the config | `engine`, `solvemyastro` |
| `pipeline` | the working-folder stages behind the command (`master` to `stack`, and `run`) | `stack`, `toml`, `glob` |
| `cli` | the `starloom` command, with its logs and history | `pipeline`, `clap`, `tracing-subscriber` |
| `ts` | TypeScript type derives | `ts-rs` |
| `test-support` | test hooks and fixtures; not a stable interface | nothing |

The default is `stack` and `ts`. To take less, or more:

```toml
starloom = { version = "0.8", default-features = false, features = ["engine"] }
```

Finding the map between two frames from their star lists:

```rust
use starloom::stacking::register::align::{align, SeedPolicy, SCALE_RANGE};
use starloom::stacking::register::detect::Star;
use starloom::stacking::register::RegistrationConfig;

fn print_shift(subject: &[Star], reference: &[Star], size: (usize, usize)) {
    let config = RegistrationConfig::default();
    match align(subject, reference, size, size, &config, None, SeedPolicy::QuadFirst, SCALE_RANGE) {
        Ok(found) => println!("shift {:?} px, rotation {:.3} deg, rms {:.2} px", found.translation, found.rotation_deg, found.rms_px),
        Err(why) => println!("not registered: {why}"),
    }
}
```

The [API documentation](https://docs.rs/starloom) has a complete example, the units and the conventions. The library runs on the caller's [rayon](https://docs.rs/rayon) pool and builds none; it logs through [`tracing`](https://docs.rs/tracing) and never prints. File writers have plain forms, which write the XISF creator `starloom <version>`, and a `_full` form that takes your own.

## Versions of the results

A stage version is a public constant. When a change moves the output of a stage, that stage's version rises in the same change, so a program that caches results can key them on it.

| Constant | Value | Layer | What it covers |
| ---- | ---- | ---- | ---- |
| `LIGHT_CAL_VERSION` | 2 | base | light calibration; `SLM_LCV` on calibrated lights |
| `MEASURE_STAGE_VERSION` | 13 | `stack` | the measurement of a frame; `SLM_MSV` on master lights |
| `ALIGN_VERSION` | 5 | `stack` | registration; `SLM_ALV` |
| `LN_MODEL_VERSION` | 13 | `stack` | local normalization; `SLM_LNV` |
| `INTEGRATE_VERSION` | 7 | `stack` | rejection, weighting and the statistics of a master light; `SLM_INV` |
| `SNR_GAIN_VERSION` | 5 | `stack` | how much the SNR of the master beats that of the best frame |
| `DRIZZLE_KERNEL_VERSION` | 2 | `stack` | drizzle; `SLM_DZV` |
| `ENGINE_VERSION` | 2 | `engine` | the per-pixel combine, for calibration masters and master lights |
| `FITS_ARTIFACT_VERSION` | 5 | `stack` | the `.athf` star list file |
| `LN_GRID_VERSION` | 1 | `stack` | the `.athln` normalization file |
| `PIPELINE_VERSION` | 1 | `pipeline` | the command's stages; `SLM_PLV` |
| `MEASURE_VERSION` | 18 | `rustafits` | the star fit itself; `SLM_MV` |

## Developing starloom

- **Tests.** `cargo test --features cli` runs everything; `cargo test --no-default-features --features <layer>` one layer. To run the tests of the crates.io tarball, add `--features test-support`.
- **CI** runs every layer on Linux and the `cli` layer on macOS and Windows. Windows builds as the release does, so CI tests the binary that ships. `Cargo.lock` is committed, and the stage goldens hold for the rustafits it locks.
- **Releases** come from `main`. The tag `vX.Y.Z` equals the version in `Cargo.toml`, and the release notes are the changelog's section.
- **Comments in the source** cite "spec §N", "math reference §N", rulings (`R-…`), plans, tasks and issues. Those are Athenaeum's design documents and history, where this crate was first written. The two most cited are public: [the extraction spec](https://github.com/eg013ra1n/athenaeum/blob/ff25561c/docs/superpowers/specs/2026-11-22-starloom-extraction-design.md) and [the stacking math reference](https://github.com/eg013ra1n/athenaeum/blob/ff25561c/docs/superpowers/research/2026-09-08-stacking-math-reference.md).

### Stage goldens

`tests/stage_goldens.rs` runs every stage (measure, register, warp, normalization model, `.athln` and `.athf` formats, integrate, SNR gain, drizzle, master bias, master flat, the linear-fit and ESD masters (each with a second stack: a line whose minimiser is not unique, a 78-frame ESD), light calibration, cosmetic correction, and with the `pipeline` feature the whole `run` chain with its drizzle) on a fixed synthetic input on a 2-thread pool and checksums its output. A change that moves a stage's bytes while its version stays is red, and so is a version bump with no new row.

- **A row is keyed by** the stage name, the platform and the versions it was recorded at: the stage's own version first, then the upstream versions its hash folds (the registration row also carries `MEASURE_STAGE_VERSION` and rustafits' `MEASURE_VERSION`).
- **The platform key** is `<arch>-<os>`, because `exp` and `powf` round one ulp differently from one system math library to the next. Float rows exist for `aarch64-macos`, `x86_64-linux` and `x86_64-windows`; the OS image and the rustafits version each set was recorded with are in the comment above it. A platform outside those three checks determinism only (two runs agree) and prints the rows it would record. The one float-free stage, the `.athln` format, has the platform `"*"` and holds everywhere. A red float row when neither starloom nor rustafits changed points at the system math library first.
- **The build profile.** The float rows hold for the dev profile at opt-level 2, Athenaeum's (its root `Cargo.toml`) and this crate's own standalone (`[profile.dev]` here). At opt-level 0 one measured FWHM rounds one ulp apart and the measure rows go red; never re-record rows from an opt-level 0 build.
- **How a row is recorded.** Nothing writes the table. Run `cargo test -p starloom --features cli --test stage_goldens -- --nocapture` (the `cli` feature also computes the `pipeline` row), copy the literal the failure message prints into the table by hand, and do it in the same change as the version bump. A change that moves no number records its row with the reason in its commit message. The rows of another platform come from its CI log: the `Stage golden rows of this platform` step of the Linux `cli`, macOS and Windows jobs runs the test with `--nocapture`, so the literals of a platform with no rows are in that step's output (copy them from there, never from another machine).
- **The rustafits note.** A row is valid for the rustafits revision `Cargo.lock` locks (Athenaeum's workspace lock inside Athenaeum): the measure, register, normalization and integrate stages run rustafits' star fit. A red row right after a rustafits bump means rustafits moved numbers; if its `MEASURE_VERSION` rose, record new rows, and if not, stop the bump.

## References

Every algorithm in this crate was written from scratch, from the published methods listed under [References](#references) and from derivations written down in Athenaeum's design documents (the [stacking math reference](https://github.com/eg013ra1n/athenaeum/blob/ff25561c/docs/superpowers/research/2026-09-08-stacking-math-reference.md) is the main one). No code was taken or ported from any other program. Other programs were used only to compare results. A few methods have no journal paper (the PSF-signal frame weight, local normalization, the hot-pixel map, the Bayer drizzle); they follow the derivations in that reference, and the References section says which. One formula was derived for this crate itself, the tail series of the ESD test's t quantile (under Rejection). The 0.3.0 rewrite of the ESD critical values and of the linear-fit line is written up in [docs/methods-0.3.0.md](docs/methods-0.3.0.md): the methods, the measurements against the earlier routines and the literature searched.

The papers the methods come from, by stage. Each was checked against its publisher's record (DOI) or, for the two without a DOI, the NASA ADS and Caltech library records. Starloom's own code implements the methods under calibration (hot pixels), registration, resampling, normalization, rejection, weighting and drizzle. Star measurement, the debayer and the noise and scale estimators are called from `rustafits`, and the quad hashing from `solvemyastro`; the code of those methods lives in those crates, and the lines say so ("through `rustafits`", "through `solvemyastro`").

### Calibration

| What it gives us | Paper |
| ---- | ---- |
| The variable-number-of-gradients debayer of an OSC light (through `rustafits`) | Chang, E., Cheung, S., Pan, D. Y. (1999). Color filter array recovery using a threshold-based variable number of gradients. Proc. SPIE 3650, 36. [doi:10.1117/12.342861](https://doi.org/10.1117/12.342861) |

The hot-pixel map (a threshold of `median + k · 1.4826 · MAD` over a master dark, a colour-aware median replacement) and the master-frame recipes have no paper; they follow the derivation in the math reference.

### Star measurement (through `rustafits`)

| What it gives us | Paper |
| ---- | ---- |
| The Moffat star profile that is fitted to every star | Moffat, A. F. J. (1969). A Theoretical Investigation of Focal Stellar Images in the Photographic Emulsion and Application to Photographic Photometry. Astronomy and Astrophysics 3, 455. [ADS 1969A&A.....3..455M](https://ui.adsabs.harvard.edu/abs/1969A&A.....3..455M) |
| The damped least-squares step of the profile fit | Levenberg, K. (1944). A method for the solution of certain non-linear problems in least squares. Quarterly of Applied Mathematics 2, 164. [doi:10.1090/qam/10666](https://doi.org/10.1090/qam/10666) |
| The same method, in the form that is implemented | Marquardt, D. W. (1963). An Algorithm for Least-Squares Estimation of Nonlinear Parameters. Journal of the Society for Industrial and Applied Mathematics 11, 431. [doi:10.1137/0111030](https://doi.org/10.1137/0111030) |
| The frame noise from the multiresolution support (an iterated 3-sigma cut on the wavelet layers) | Starck, J.-L., Murtagh, F. (1998). Automatic Noise Estimation from the Multiresolution Support. Publications of the Astronomical Society of the Pacific 110, 193. [doi:10.1086/316124](https://doi.org/10.1086/316124) |
| The design weights of the star limit's sample, which the frame's sums and the gross trail bar's streak share read | Horvitz, D. G., Thompson, D. J. (1952). A Generalization of Sampling Without Replacement From a Finite Universe. Journal of the American Statistical Association 47, 663. [doi:10.1080/01621459.1952.10483446](https://doi.org/10.1080/01621459.1952.10483446) |
| The ring census (a star far out of focus is the pupil's image, a ring with a dark core), which the gross defocus bar reads | Tokovinin, A., Heathcote, S. (2006). DONUT: Measuring Optical Aberrations from a Single Extrafocal Image. Publications of the Astronomical Society of the Pacific 118, 1165. [doi:10.1086/506972](https://doi.org/10.1086/506972) |

The PSF-signal frame weight and the PSF SNR (the star flux and its mean over the fitted stars, against the frame's noise and sky level) have no paper; they follow the math reference, §1, and the weight reads each frame's flux against one anchor frame (`src/stacking/common_set.rs`), by the methods of the next table.

| What it gives us | Paper |
| ---- | ---- |
| A frame's scale as the median flux ratio of its reference stars | Annis, J., Soares-Santos, M., Strauss, M. A., Becker, A. C., Dodelson, S., Fan, X., Gunn, J. E., Hao, J., Ivezic, Z., Jester, S., Jiang, L., Johnston, D. E., Kubo, J. M., Lampeitl, H., Lin, H., Lupton, R. H., Miknaitis, G., Seo, H.-J., Simet, M., Yanny, B. (2014). The Sloan Digital Sky Survey Coadd: 275 deg2 of deep SDSS imaging on Stripe 82. The Astrophysical Journal 794, 120. [doi:10.1088/0004-637X/794/2/120](https://doi.org/10.1088/0004-637X/794/2/120) |
| Weighing a frame by its flux scale, noise and star size; the flux in an aperture that holds the star | Zackay, B., Ofek, E. O. (2017). How to COAAD images. I. Optimal source detection and photometry of point sources using ensembles of images. The Astrophysical Journal 836, 187. [doi:10.3847/1538-4357/836/2/187](https://doi.org/10.3847/1538-4357/836/2/187) |
| Why a star counts by its predicted light, never by its own noisy one | Hogg, D. W., Turner, E. L. (1998). A maximum likelihood method to improve faint-source flux and color estimates. Publications of the Astronomical Society of the Pacific 110, 727. [doi:10.1086/316173](https://doi.org/10.1086/316173) |

The gross trail bar's cover (the share of the field's 8 × 8 cells in which the streaks are the majority, so a satellite or a comet's tail does not make a frame trailed) has no paper; it is a count over equal areas, and the published test for streaks on one line, the Hough transform (Duda, R. O., Hart, P. E. (1972). Use of the Hough transformation to detect lines and curves in pictures. Communications of the ACM 15, 11. [doi:10.1145/361237.361242](https://doi.org/10.1145/361237.361242)), was not needed by the data.

### Registration and resampling

| What it gives us | Paper |
| ---- | ---- |
| The quad hash of four stars (ratios of their six distances), which seeds the alignment (through `solvemyastro`) | Lang, D., Hogg, D. W., Mierle, K., Blanton, M., Roweis, S. (2010). Astrometry.net: Blind astrometric calibration of arbitrary astronomical images. The Astronomical Journal 139, 1782. [doi:10.1088/0004-6256/139/5/1782](https://doi.org/10.1088/0004-6256/139/5/1782), [arXiv:0910.2233](https://arxiv.org/abs/0910.2233) |
| The retry of the quad seed on the brightest stars of each list, in equal numbers, when the whole lists give no seed | Valdes, F. G., Campusano, L. E., Velásquez, J. D., Stetson, P. B. (1995). FOCAS Automatic Catalog Matching Algorithms. Publications of the Astronomical Society of the Pacific 107, 1119. [doi:10.1086/133667](https://doi.org/10.1086/133667) |
| The random-sample consensus loop that fits a linear model to star pairs with outliers | Fischler, M. A., Bolles, R. C. (1981). Random sample consensus: a paradigm for model fitting with applications to image analysis and automated cartography. Communications of the ACM 24, 381. [doi:10.1145/358669.358692](https://doi.org/10.1145/358669.358692) |
| The normalized direct linear transform for the homography (points shifted to their centroid and scaled to mean distance square root of 2) | Hartley, R. I. (1997). In defense of the eight-point algorithm. IEEE Transactions on Pattern Analysis and Machine Intelligence 19, 580. [doi:10.1109/34.601246](https://doi.org/10.1109/34.601246) |
| The thin-plate spline (radial basis `r² ln r` with an affine part) of the distortion layer and of the local scale model | Bookstein, F. L. (1989). Principal warps: thin-plate splines and the decomposition of deformations. IEEE Transactions on Pattern Analysis and Machine Intelligence 11, 567. [doi:10.1109/34.24792](https://doi.org/10.1109/34.24792) |
| The polynomial distortion layer, which uses the same terms and convention as the SIP header keywords | Shupe, D. L., Moshir, M., Li, J., Makovoz, D., Narron, R., Hook, R. N. (2005). The SIP Convention for Representing Distortion in FITS Image Headers. Astronomical Data Analysis Software and Systems XIV, ASP Conference Series 347, 491. [Caltech library record](https://authors.library.caltech.edu/records/fqnyw-qdw79) |
| The 2-D tree that finds the nearest reference star of every star | Bentley, J. L. (1975). Multidimensional binary search trees used for associative searching. Communications of the ACM 18, 509. [doi:10.1145/361002.361007](https://doi.org/10.1145/361002.361007) |
| The SplitMix64 generator that makes the RANSAC sampling deterministic | Steele, G. L., Lea, D., Flood, C. H. (2014). Fast splittable pseudorandom number generators. Proceedings of the 2014 ACM International Conference on Object Oriented Programming, Systems, Languages, and Applications, 453. [doi:10.1145/2660193.2660195](https://doi.org/10.1145/2660193.2660195) |
| The cubic convolution kernel of the resampling (`BicubicSpline`, a = -0.5) | Keys, R. (1981). Cubic convolution interpolation for digital image processing. IEEE Transactions on Acoustics, Speech, and Signal Processing 29, 1153. [doi:10.1109/TASSP.1981.1163711](https://doi.org/10.1109/TASSP.1981.1163711) |
| The two-parameter cubic filter family (`MitchellNetravali`, B = C = 1/3) | Mitchell, D. P., Netravali, A. N. (1988). Reconstruction filters in computer graphics. ACM SIGGRAPH Computer Graphics 22(4), 221. [doi:10.1145/378456.378514](https://doi.org/10.1145/378456.378514) |
| The Lanczos window (`Lanczos3`, `Lanczos4`) | Duchon, C. E. (1979). Lanczos Filtering in One and Two Dimensions. Journal of Applied Meteorology 18, 1016. [doi:10.1175/1520-0450(1979)018<1016:LFIOAT>2.0.CO;2](https://doi.org/10.1175/1520-0450(1979)018%3C1016:LFIOAT%3E2.0.CO;2) |

The deringing clamps of the cubic and Lanczos kernels, the bicubic B-spline evaluation of the normalization grids and the registration quality gates (inlier ratio, overlap, regularity, RMS) have no paper; they follow math reference §5.

### Normalization

| What it gives us | Paper |
| ---- | ---- |
| The background's surface: cubic B-splines on a coarse grid of knots, held by the differences of their coefficients | Eilers, P. H. C., Marx, B. D. (1996). Flexible smoothing with B-splines and penalties. Statistical Science 11, 89. [doi:10.1214/ss/1038425655](https://doi.org/10.1214/ss/1038425655) |
| The bending energy those differences stand for, which costs a plane nothing | Duchon, J. (1977). Splines minimizing rotation-invariant semi-norms in Sobolev spaces. In: Constructive Theory of Functions of Several Variables, Lecture Notes in Mathematics 571, 85. Springer |
| Reading two frames over the area where they overlap, when their fields differ | Jacob, J. C., Katz, D. S., Berriman, G. B., Good, J., Laity, A. C., Deelman, E., Kesselman, C., Singh, G., Su, M.-H., Prince, T. A., Williams, R. (2009). Montage: a grid portal and software toolkit for science-grade astronomical image mosaicking. International Journal of Computational Science and Engineering 4, 73. [doi:10.1504/IJCSE.2009.026999](https://doi.org/10.1504/IJCSE.2009.026999) |

Local normalization itself (a per-pixel scale and offset on a coarse grid, the background of the difference between the reference and the scaled frame, and the relative scale from the matched stars' flux ratios) has no paper. It follows the derivation in math reference §4 and also uses the thin-plate spline and the robust Chauvenet location listed here.

### Rejection

| What it gives us | Paper |
| ---- | ---- |
| ESD rejection: Rosner's statistic and critical values, with a stop of starloom's own (below) | Rosner, B. (1983). Percentage Points for a Generalized ESD Many-Outlier Procedure. Technometrics 25, 165. [doi:10.1080/00401706.1983.10487848](https://doi.org/10.1080/00401706.1983.10487848) |
| Robust Chauvenet rejection, and the robust location used for the flux ratios of local normalization | Maples, M. P., Reichart, D. E., Konz, N. C., Berger, T. A., Trotter, A. S., Martin, J. R., Dutton, D. A., Paggen, M. L., Joyner, R. E., Salemi, C. P. (2018). Robust Chauvenet Outlier Rejection. The Astrophysical Journal Supplement Series 238, 2. [doi:10.3847/1538-4365/aad23d](https://doi.org/10.3847/1538-4365/aad23d), [arXiv:1807.05276](https://arxiv.org/abs/1807.05276) |
| Winsorizing (clamping the tails to a cut-off) in the winsorized sigma clip | Huber, P. J. (1981). Robust Statistics. Wiley. [doi:10.1002/0471725250](https://doi.org/10.1002/0471725250) |
| The noise a sample is expected to have, in the clip `auto` takes under 8 frames: the variance of the sky and the photons of the light on top of it (the CCD equation) | Newberry, M. V. (1991). Signal-to-noise considerations for sky-subtracted CCD data. Publications of the Astronomical Society of the Pacific 103, 122. [doi:10.1086/132801](https://doi.org/10.1086/132801) |
| The noise of the median itself, from its influence function | Hampel, F. R. (1974). The Influence Curve and Its Role in Robust Estimation. Journal of the American Statistical Association 69, 383. [doi:10.1080/01621459.1974.10482962](https://doi.org/10.1080/01621459.1974.10482962) |
| The inverse error function behind the Chauvenet quantiles | Giles, M. (2012). Approximating the erfinv Function. In: GPU Computing Gems Jade Edition, 109. Elsevier. [doi:10.1016/B978-0-12-385963-1.00010-1](https://doi.org/10.1016/B978-0-12-385963-1.00010-1) |
| The Student's t density in the angle form behind the ESD critical values (26.7.1), the normal quantile (26.2.23) and the Cornish–Fisher terms (26.7.5) that start their root search | Abramowitz, M., Stegun, I. A. (eds.) (1964). Handbook of Mathematical Functions with Formulas, Graphs, and Mathematical Tables. National Bureau of Standards, Applied Mathematics Series 55 |
| The ratio of two gamma functions half an integer apart (the t density's normaliser above ν = 64) | NIST Digital Library of Mathematical Functions, §5.11, Asymptotic Expansions. [dlmf.nist.gov/5.11](https://dlmf.nist.gov/5.11) |
| The best line through one point of the least-absolute-deviation fit (a weighted median of the slopes from it) | Karst, O. J. (1958). Linear Curve Fitting Using Least Deviations. Journal of the American Statistical Association 53, 118. [doi:10.1080/01621459.1958.10501430](https://doi.org/10.1080/01621459.1958.10501430) |
| The descent from one such line to the next | Wesolowsky, G. O. (1981). A new descent algorithm for the least absolute value regression problem. Communications in Statistics – Simulation and Computation 10, 479. [doi:10.1080/03610918108812224](https://doi.org/10.1080/03610918108812224) |
| Both, and the exact methods of least absolute deviations in general | Bloomfield, P., Steiger, W. L. (1983). Algorithms for LAD. In: Least Absolute Deviations: Theory, Applications, and Algorithms. Birkhäuser. [doi:10.1007/978-1-4684-8574-5_7](https://doi.org/10.1007/978-1-4684-8574-5_7) |

**ESD is not Rosner's generalized ESD.** It stops at the first test that fails; the paper takes the largest test that passes. What the stop buys: on long stacks the star cores of the sharpest frames stay whole (on 92 mono frames the median core peak is 1.00 of the unrejected stack; Rosner's rule 0.80, the linear fit 0.94). On 24 colour frames of mixed seeing it cuts a few more cores than the linear fit does. What it costs: equal outliers mask each other. They are removed up to about one frame in ten to twelve (2 of 24, 3 of 30, 8 of 92, 13 of 160) and stay above that, where the linear fit still removes most of 13 of 92, so a hot pixel that falls on one spot in many undithered frames stays. `auto` takes it from 20 frames; `linearFitClip` stays a choice.

The ESD critical value is read from the sine of the t quantile's angle, `λ = (m−1)·sin θ/√m`, so it needs no cap on `t`, and the t tail is the series `S = (2/ν)·₂F₁(1−ν/2, 1; ν/2+1; −w)`, `w = (1 − sin θ)/(1 + sin θ)`: finite and positive for even `ν`, free of cancellation in both tails. That series was derived for this crate; we did not find it in the literature we searched (which is not a claim that it is new; the search is listed in [docs/methods-0.3.0.md](docs/methods-0.3.0.md)). The quantile is the root of the series by Halley's method in `ln t`. The least-absolute-deviation line of the linear-fit clip is a standard exact method (the two papers above); our own parts are its integer first-order test at a vertex with more than two points on the line, and the rule that picks one canonical line (the midpoint of the optimal slopes, then of the optimal intercepts) when the minimum is not unique, so the answer does not depend on where the search starts.

**The clip by expected noise** (3 to 7 frames under `auto`) follows two programs' published descriptions; both were read, no code was taken. IRAF's `ccdclip` (`imcombine`, help page) clips by the CCD equation about the median until nothing more goes; we take its noise terms, from the measured sky noise and the gain, and its loop. AstroDrizzle's `driz_cr` (DrizzlePac, `drizCR.py`) tolerates 1.2 times the step between neighbouring pixels of the median image (`driz_cr_scale`); we take that number, in quadrature with the noise. Two parts are our own: the seeing's share of a star's light, `(FWHM_median / FWHM)²`, in place of `ccdclip`'s fixed sensitivity term, and the factor that says how much of the measured noise is left after the debayer and the resampling, read off the differences between the group's own frames. Siril and PixInsight advise the percentile clip for such small sets; its limits do not know the noise.

Min/max, percentile and sigma clipping have no paper. They are the usual clipping rules of the stacking literature, and the exact loops (the rejection loop of the linear fit around its line, the 1.134 winsorizing correction) are written down in math reference §3.4.

### Integration and weighting

| What it gives us | Paper |
| ---- | ---- |
| The biweight midvariance, the default scale estimator of the normalization and the weights (through `rustafits`) | Beers, T. C., Flynn, K., Gebhardt, K. (1990). Measures of location and scale for velocities in clusters of galaxies - A robust approach. The Astronomical Journal 100, 32. [doi:10.1086/115487](https://doi.org/10.1086/115487) |
| The same estimator in the form that is implemented (sigma-consistent, with the 9 MAD window) | Wilcox, R. R. (2012). Introduction to Robust Estimation and Hypothesis Testing, 3rd ed., section 3.12.1. Academic Press. [doi:10.1016/C2010-0-67044-1](https://doi.org/10.1016/C2010-0-67044-1) |

The weighted average, the output normalization modes and the weight modes (PSF signal weight, PSF SNR, noise, exposure, keyword) have no paper; they follow math reference §3.6, §3.7 and §1.

### Drizzle

| What it gives us | Paper |
| ---- | ---- |
| The drizzle equations (`W' = a·w + W`, `I' = (d·a·w·s² + I·W) / W'`), the drop shrink and the square kernel | Fruchter, A. S., Hook, R. N. (2002). Drizzle: A Method for the Linear Reconstruction of Undersampled Images. Publications of the Astronomical Society of the Pacific 114, 144. [doi:10.1086/338393](https://doi.org/10.1086/338393), [arXiv:astro-ph/9808087](https://arxiv.org/abs/astro-ph/9808087) |

The inverse-mapping form (one source pixel at a time, clipped to the output pixels), the circle and Gaussian kernel tables and the Bayer drizzle (a mosaic sample reaches only the plane of its own colour) have no paper; they follow math reference §6.

### Statistics

The median, the median absolute deviation (scaled by 1.4826 to a standard deviation) and the average deviation are textbook estimators and have no citation. The scale estimators of the previous sections are the ones that do.

## Licence

Apache-2.0. See [LICENSE](LICENSE).
