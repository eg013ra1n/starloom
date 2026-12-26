# starloom

Starloom is the astrophotography stacking kernel behind Athenaeum: geometry and resampling, FITS/XISF writing, light calibration, star measurement, registration, outlier-rejecting integration, drizzle and frame weighting, as a library that runs on the caller's rayon pool. It is built in layers, and each layer is a cargo feature, so a consumer pays only for what it uses.

| Feature | Layer | Adds | Pulls in |
| ---- | ---- | ---- | ---- |
| none | base | geometry, resampling, the FITS/XISF writer core, the platform memory probe, light-calibration parameter types | nothing heavy |
| `engine` | 2 | integration, light calibration, cosmetic correction | `rustafits` |
| `stack` | 3 | registration, measurement, rejection, drizzle, frame weighting and the algorithm config | `engine`, `solvemyastro`, `postcard` |
| `pipeline` | 4 | the working-folder stages a command line drives (inputs, config levels, versioned folder formats, `master` to `stack`, `run`) | `stack`, `toml`, `glob` |
| `cli` | 5 | the `starloom` command, with its logs and history | `pipeline`, `clap`, `tracing-subscriber` |
| `ts` | — | ts-rs type derives (on by default) | `ts-rs` |
| `test-support` | — | test hooks and fixtures that dependent crates' tests read; never in default | nothing |

`default = ["stack", "ts"]`. The crate is standalone: its manifest has no `[workspace]` table. Licence: Apache-2.0.

**Where the methods come from.** Every algorithm in this crate was written from scratch, from the published methods listed under [References](#references) and from derivations written down in Athenaeum's design documents (the [stacking math reference](https://github.com/eg013ra1n/athenaeum/blob/ff25561c/docs/superpowers/research/2026-09-08-stacking-math-reference.md) is the main one). No code was taken or ported from any other program. Other programs were used only to compare results. A few methods have no journal paper (the PSF-signal frame weight, local normalization, the hot-pixel map, the Bayer drizzle); they follow the derivations in that reference, and the References section says which. One formula was derived for this crate itself, the tail series of the ESD test's t quantile (under Rejection). The 0.3.0 rewrite of the ESD critical values and of the linear-fit line is written up in [docs/methods-0.3.0.md](docs/methods-0.3.0.md): the methods, the measurements against the earlier routines and the literature searched.

## The `starloom` command

The `cli` feature builds a program, `starloom`, that calibrates, measures, registers, normalizes and stacks FITS and XISF frames from raw files, with no catalog and no application around it. On the same frames, masters and config it writes the same bytes as Athenaeum's own run, stage by stage (checked on two real sets, one mono and one OSC). It is a do-it-yourself tool: each stage is a command, and you decide what to run and what to clean between them.

### Install

Prebuilt binaries are on the [GitHub release page](https://github.com/eg013ra1n/starloom/releases) of each version: one archive per target, `starloom-<version>-<target>`, and a `.sha256` file beside it.

| Target | Archive | Needs |
| ---- | ---- | ---- |
| `aarch64-apple-darwin` (Apple silicon) | `.tar.gz` | macOS 11 or newer |
| `x86_64-unknown-linux-gnu` | `.tar.gz` | glibc 2.35 or newer (Ubuntu 22.04, Debian 12, Fedora 36 and newer) |
| `x86_64-pc-windows-msvc` | `.zip` | Windows 10 or newer; no runtime to install (the Visual C++ runtime is linked into the binary; the Universal CRT is part of Windows) |

Each archive holds the `starloom` binary, `LICENSE`, `README.md` and `CHANGELOG.md`. Check the download against its checksum, unpack it and put `starloom` on your `PATH`:

```
shasum -a 256 -c starloom-0.3.0-aarch64-apple-darwin.tar.gz.sha256    # macOS; `sha256sum -c` on Linux
tar -xzf starloom-0.3.0-aarch64-apple-darwin.tar.gz
```

On Windows, `certutil -hashfile starloom-0.3.0-x86_64-pc-windows-msvc.zip SHA256` prints the hash to compare with the `.sha256` file, and the archive unpacks with Explorer or `tar -xf`.

The macOS binary is not signed, so macOS marks it as downloaded from the internet and refuses to start it. Clear the mark once:

```
xattr -d com.apple.quarantine ./starloom
```

To build it yourself, `cargo install starloom --features cli --locked` installs it from crates.io. The binaries and that install are built with the release profile (`lto = "thin"`, `codegen-units = 4`, set in `Cargo.toml`) and the default target CPU: it is Athenaeum's release profile, and equality with Athenaeum is claimed for that profile only. Building and installing need nothing more; to run the tests of the crates.io tarball (`cargo test` in the unpacked crate), add `--features test-support`, because the self dev-dependency that enables it in a checkout is stripped when the crate is published. `starloom --version` and `starloom <command> --help` describe everything below in full.

As a library, `starloom = "0.3"` takes the default layers (`stack` and `ts`); name the layers you use, for example `starloom = { version = "0.3", default-features = false, features = ["engine"] }`, with the features of the table above.

### Commands

| Command | What it does | Main products |
| ---- | ---- | ---- |
| `facts FILES` | prints the header facts of frames, one JSON object per line with `--json` | stdout only |
| `master <bias\|dark\|flat> FILES` | integrates raw frames into a master (`--precal` or `--synthetic-bias` for flats, `--recipe`, `-o`) | `masters/<kind>.fits` |
| `calibrate [LIGHTS]` | calibrates raw lights with `--dark`, `--flat`, `--bias` (a master file, or raw frames, a folder or a glob) or a `--plan` file; hot pixels, debayer of an OSC light | `calibrated/c_<stem>.fits` |
| `measure [FRAMES]` | measures the stars of calibrated frames, one star list per frame, and weighs them (`--gain`, `--stars`) | `measure/measure.json`, `measure.csv`, `measure/fits/*.athf` |
| `register [FRAMES]` | registers every frame onto one reference (`--reference <file>\|auto`, `--write-registered`), then reweighs | `register/transforms.json`, `register/weights.json` |
| `normalize [FRAMES]` | builds the local normalization of every frame, when the config asks for it | `ln/normalize.json`, `ln/*.athln` |
| `stack [FRAMES]` | integrates the frames with rejection, weights and local normalization (`--rejection METHOD|JSON`: a method by name takes its default parameters, `--rejection linearFitClip` is 5/3.5; `--weights`, `--drizzle`, `--format`, `-o`) | `stack/master.fits`, rejection maps, drizzle, `stack/weights.json` |
| `run [LIGHTS]` | every stage in one go: calibrate, measure, register, normalize, stack | all of the above |
| `config show` | prints the effective config (preset, file, `--set`) as JSON | stdout only |

Global flags: `-w/--work DIR` (the working folder, `starloom-work` by default), `--preset default|fast-preview|maximum-quality`, `--config FILE` (`.toml` or `.json`; an Athenaeum stacking config works, and the keys the command does not read are named on stderr), `--set path=value` (one config value by dotted camelCase path, JSON when it parses as JSON, repeatable; `--set integration.minWeight=0.01`), `--threads N` (the one thread pool; default rayon's, which honours `RAYON_NUM_THREADS`), `--memory SIZE` and `-v`/`-vv` (more on stderr). The short flags (`--weights`, `--rejection`, `--drizzle`, `--no-debayer`, `--no-hot-pixels`) are each one `--set`. A glob must be quoted (`--dark 'darks/*.fits'`), so the command expands it the same way on every platform; an unquoted one is expanded by the shell, and `calibrate` would take the other files for lights (it refuses a light whose `IMAGETYP` is Dark, Flat or Bias, and says so).

### The working folder

```
starloom-work/
  starloom.json          the manifest: what each command made, with its config hash and versions, and the history
  masters/               master bias, dark, flat
  calibrated/            c_<stem>.fits (c_<stem>_d.fits after a debayer; c_<stem>.fits, the mosaic Measure reads, stays beside it)
  measure/               measure.json, measure.csv, fits/<stem>.p<plane>.athf, stars/ (with --stars)
  register/              transforms.json, weights.json, and the resampled frames with --write-registered
  ln/                    normalize.json, <stem>.athln
  stack/                 master.fits (or .xisf), master_rejlow.fits, master_rejhigh.fits, master_drizzle<s>x.fits, weights.json
  logs/                  <UTC stamp>-<command>.jsonl
  .tmp/                  scratch; the next writing command clears it
```

A stage builds each product beside its destination and renames it into place, and writes its manifest entry last, so an interrupted stage leaves no entry and nothing named like a finished product. One command runs in a working folder at a time: nothing locks it.

**Frames from the previous stage.** A command given no frames takes them from the manifest, in their recorded order: `measure` takes `calibrate`'s products, and `register`, `normalize` and `stack` take `measure`'s frames. Frames given on the command line win. `--measure FILE`, `--transforms FILE` and `--ln DIR` name the products to read instead of the ones in the working folder; a product named so is read together with its own folder (`--measure X` reads the star fits from the `fits/` folder beside X, and takes X's frames when given none; `--ln DIR` reads the `.athln` files from DIR), so a stage can run in a fresh working folder.

**Manual mode.** The stages are not linked. The command never compares one stage's products with another's and never refuses a product as stale: if you change the config after `measure`, you decide whether to run `measure` again, and what to delete. A missing input (a frame with no measurement, transform or `.athln`) is an ordinary error that names the frame and the command that makes it. The manifest is a journal for you to read, and nothing checks it.

**Logs and history.** Every command except `facts` and `config show` writes `logs/<UTC stamp>-<command>.jsonl` (when it is refused, exit 2, before it wrote anything into a working folder that does not exist yet, it makes no folder, log or history row, and says the refusal on stderr alone): debug-level JSON from `starloom`, `astroimage` and `solvemyastro`, whatever `-v` says, including every `error:`, `note:` and `warning:` line with its reason and the effective config. It also appends a `history` row to the manifest (when it fails or is refused too) and ends with one line on stderr: `starloom <command>: <N> frames (<k> excluded) in <elapsed>; wrote <main product>; log <file>`. stdout carries products only. Logs are never pruned; they are your files. Exit codes: 0 done, 1 an internal or I/O failure, 2 an input you must change (a usage error, which leaves no log and no history row; a bad `--set` or config; a frame with no transform; a calibration that does not fit; fewer than three frames). There is no Ctrl-C handler: a killed command leaves only `.tmp/` and part files.

**What Athenaeum's scanner does with these files.** The command writes two classes of file. The intermediates carry `SLM_PLV` and neither `SLM_REC` nor `SLM_MSV`: the rejection maps, the drizzle weight map, the calibrated lights, the registered copies and the local-normalization references. Athenaeum's scanner skips them, so a working folder inside a scanned folder does not fill the catalog with frames that are not yours. The masters carry `SLM_REC` (the calibration masters) or `SLM_MSV` (the master light and the drizzled master), and the scanner catalogs them.

### Formats and versions

Each file the working folder holds is tagged with its version and refused when another version wrote it: the manifest `starloom.json` (`MANIFEST_VERSION` 1), `measure.json` (`MEASURE_REPORT_VERSION` 5), `transforms.json` (`TRANSFORMS_VERSION` 1), `weights.json` (`WEIGHTS_VERSION` 1) and `ln/normalize.json` (`NORMALIZE_REPORT_VERSION` 3; it also reads the older versions), besides the `.athf` star fits (`FITS_ARTIFACT_VERSION` 4) and the `.athln` grids (`LN_GRID_VERSION` 1) that Athenaeum writes too. A non-finite float is stored as `null`. Every manifest entry and report records all the version constants of the build by their own names (`PIPELINE_VERSION` and the stage versions below), for you to read.

### The cards

Every FITS or XISF file the command writes carries `SLM_VER` (the crate version), `SLM_CFG` (the hash of the whole algorithm config) and `SLM_PLV` (`PIPELINE_VERSION`), and never an `ATH_*` card. Masters carry `SLM_REC` (the recipe, as Athenaeum's `ATH_REJ` states it) and a flat `SLM_FNRM`, `SLM_FNR`, `SLM_FNG`, `SLM_FNB`, and all of them `SLM_FULL` (the stored number that stands for 1.0). Frames of different formats within a master, and a flat's pre-calibration master, are combined in the first frame's unit; a float dark or bias that states no scale and reads as the unit range is taken as 16-bit counts when it would otherwise scatter more than the frame it is subtracted from. A master flat's constants are read back from those cards, and a flat without them is recomputed from its pixels. Calibrated lights carry an `SLM_` twin of every card Athenaeum writes there (`SLM_CDRK`, `SLM_CFLT` and `SLM_CBIA` hold the master's file name; `SLM_CSCL` the full scale of the light's counts (255, 65535 or 4294967295; a float light is brought to 16-bit counts); `SLM_CEIL` the camera's ceiling, when the light shows one; `EGAIN` as the camera wrote it, and `SLM_GAIN`, e- per 1.0 of the file's own values, when the raw light states a gain; `SLM_LCV`; `SLM_CHPX` when the hot-pixel pass ran; `SLM_CDBM` after a debayer). Master lights carry `SLM_REF` (the registration reference) and `SLM_MSV`, `SLM_MV`, `SLM_ALV`, `SLM_LNV`, `SLM_INV` (the measure-stage, rustafits measure, align, LN-model and integrate versions); drizzle outputs add `SLM_DRZ`, `SLM_DRZP`, `SLM_DRZK` and `SLM_DZV`. The gain a measurement uses is `--gain`, else `SLM_GAIN`, else `EGAIN` times `SLM_CSCL`, else none (the SNR then has no shot term, and one warning names the frames and `--gain`).

### Compressed raw input

`facts`, `master`, `calibrate` and `run` take `.fz`, `.fits.gz` (`.fit.gz`, `.fts.gz`) and FITS with extension HDUs, besides plain FITS and XISF, by their logical header. The products are plain FITS, or XISF with `--format xisf`. Reading a gzip file's header inflates the whole file, which takes seconds per frame, and a gzip light is inflated more than once. `measure`, `register`, `normalize` and `stack` read plain FITS only, as Athenaeum's run does, and refuse an XISF or compressed frame with the reason.

### The star measurement

`measure` makes one star list per frame in one pass: every star is fitted once, and every figure of a frame (its FWHM, eccentricity, SNR, the weights, the local normalization's seeds, the registration's stars) is read from that list. There is no PSF-model option: `--psf` and the `measurement.psfModel` choice are gone (`--psf` exits 2 as an unknown argument), and so is the group beta of the old two-pass `auto`. A frame with fewer than ten voting stars gets no shape figures: it is not measured, `measure.json` and the CSV say so with empty cells, and the weight selection no longer leaves it out for that: under the PSF-family weights it is weighed by the fits it kept and judged by its weight (a frame with no fitted star weighs 0 and leaves with "weight 0: no PSF signal"; the 5 % floor judges the rest), while a set FWHM, eccentricity or elongation cap never passes its absent figure ("not measured"). A colour frame that `calibrate` debayered is measured on the calibrated mosaic it kept (a one-plane file with a Bayer pattern on its own green sites); the file decides, never its name.

`measurement.maxStars` is the stacking star limit, counted in voting stars (default 9000, from 10 to 1 000 000; `--set` refuses a value outside the range, a stored config is clamped with a warning), and `measurement.detectionThreshold` is the detection threshold in sigma (default 6, clamped to 2..20). A stored config that still has `psfModel`, `seedSource`, `seedDetector`, `seedThreshold`, `seedPrefilter`, `fitStars` or `detectionSigma` loads, and the keys are dropped (a `seedThreshold` becomes the detection threshold when the file has none); `--set` of one of them is refused as an unknown key.

### Where it differs from Athenaeum

On the pixel path the command mirrors Athenaeum's run step for step. It differs on purpose here:

- one reference for every frame: a calibrated FITS you name (`--reference FILE`, inside or outside the frames) or `auto`, the best-weighted frame at register time. There is no two-pass reference pick, no plate-solve seed, no project grid and no `registration.geometry`; a frame Athenaeum rescues with the plate-solve seed can fail here, and `register` runs no star detection of its own: every frame's stars are read from its `measure` star list (a missing list is an error), and a reference outside the frames is measured on the fly with the stack's Measure options, its list written nowhere;
- with fewer than three included frames `measure` and `register` warn and go on, where Athenaeum skips the group; `stack` still refuses to integrate fewer than three;
- an exact tie when the normalization anchor is picked breaks on the frame index, not the catalog id; so does an exact weight tie in local normalization's seed-calibration frame selection (another sample can mean another scale);
- a Bayer drizzle needs the calibrated mosaics, which `calibrate` always keeps beside each debayered frame (`--keep-mosaic` is accepted and says it is implied), and is refused without them; no drizzle coverage map is written;
- frames are ordered by DATE-OBS, then by input position; frame paths are compared as `Path`s on Linux and macOS, and on Windows without regard to letter case (the drive letter included) or to `/` against `\`: `D:\Lights\L_01.FITS` typed at one stage and `d:/lights/l_01.fits` at the next are one frame, and the manifest and the reports keep the spelling first recorded;
- `run --reference FILE` needs the file to exist before calibration: give a calibrated frame, or use `auto`;
- no cache, no staleness checks, no artifact reuse, no crop, no normalized-frame files, and no user-configured header rules.

### Examples

One `run` over a plan file. `plan.toml` (relative paths and globs resolve against the plan's own folder; a group's `dark`, `flat` and `bias` are one master file, or a folder or glob of raw frames, or a list of those; `flat_precal` is a master file or a number of DN):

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

The same thing as a chain, where every command after `calibrate` is given no frames and finds them in the working folder:

```
starloom master dark 'darks/*.fits' -w work
starloom master flat 'flats/*.fits' --synthetic-bias 500 -w work
starloom calibrate lights --dark work/masters/dark.fits --flat work/masters/flat.fits -w work
starloom measure -w work
starloom register --reference auto -w work
starloom normalize -w work
starloom stack --drizzle -w work
```

## Repository

- **CI** (`.github/workflows/ci.yml`): Linux runs `cargo test --locked` for every layer (none, `engine`, `stack`, `ts`, `cli`, which holds `pipeline`, and the default `stack` + `ts`), prints the stage golden rows of its platform and installs the binary and starts it; macOS and Windows run `cargo test --locked --features cli` and print their rows; Windows builds with the release binary's runtime (the Visual C++ runtime linked in, the Universal CRT from the system), so CI tests the binary that ships. `Cargo.lock` is committed, and the stage goldens are valid for the rustafits it locks.
- **Releases** come from `main` only: `CHANGELOG.md` gets a section covering every commit since the last tag, `Cargo.toml` the version, and the tag `vX.Y.Z` must equal it. The release workflow checks that and takes the notes from the changelog.
- **crates.io:** every dependency resolves from crates.io (rustafits and solvemyastro by version), so the crate publishes: the release workflow runs `cargo publish --locked`, and the CI job `publish-dry-run` runs `cargo publish --dry-run --locked` on every push.
- **Athenaeum** builds starloom in its own workspace and patches rustafits and solvemyastro back to its own submodules, so it builds one copy of each.
- **Citations.** Comments cite "spec §N", "math reference §N", ruling IDs (`R-…`), plans and tasks, and modules such as `stacking::run`: those are Athenaeum's design documents, its core and its history, where this crate was written. The two most cited: [the extraction spec](https://github.com/eg013ra1n/athenaeum/blob/ff25561c/docs/superpowers/specs/2026-11-22-starloom-extraction-design.md) and [the stacking math reference](https://github.com/eg013ra1n/athenaeum/blob/ff25561c/docs/superpowers/research/2026-09-08-stacking-math-reference.md). The papers behind the methods are under [References](#references).

## Versions

A stage version is a public constant. A change to a stage's output bits bumps that stage's version in the same change. The stage versions below are the ones the dependent application's tripwire test asserts (the working-folder format versions are not pinned there; the `pipeline` golden row is keyed on `PIPELINE_VERSION`); the ones marked "hash" enter a stage hash or a file header, so a bump invalidates the matching cached results.

| Constant | Value | Layer | Enters |
| ---- | ---- | ---- | ---- |
| `ALIGN_VERSION` (`stacking/register/align.rs`) | 3 | `stack` | the registration stage hash, and the key of a host's reference pick (Athenaeum's two-pass pick) |
| `LN_MODEL_VERSION` (`stacking/ln/mod.rs`) | 10 | `stack` | the normalization stage hash (hash) |
| `SNR_GAIN_VERSION` (`stacking/integrate.rs`) | 4 | `stack` | the group statistics and the run summary |
| `DRIZZLE_KERNEL_VERSION` (`stacking/config.rs`) | 2 | `stack` | the run-level config hash (hash) |
| `LN_GRID_VERSION` (`stacking/ln/grid.rs`, the `.athln` `VERSION`) | 1 | `stack` | the `.athln` sidecar header |
| `FITS_ARTIFACT_VERSION` (`stacking/fits_artifact.rs`, the `.athf` version) | 5 | `stack` | the `.athf` file header and the measurement stage hash (`fitsArtifactVersion`) (hash) |
| `LIGHT_CAL_VERSION` (`calibration_library/mod.rs`) | 2 | base | nothing inside starloom; the caller marks its calibrated lights with it |
| `MEASURE_STAGE_VERSION` (`stacking/measure.rs`) | 10 | `stack` | the measurement, registration and normalization hashes when not 1 (hash). A bump also re-points two asserts in the application's `stacking/config.rs` tests ("the shipped helper is the versioned one…" and "the shipped measurement helper is the fits-versioned one…") |
| `INTEGRATE_VERSION` (`stacking/integrate.rs`) | 4 | `stack` | signal: enters no hash |
| `ENGINE_VERSION` (`integration/engine.rs`) | 2 | `engine` | signal: enters no hash |
| `PIPELINE_VERSION` (`pipeline/mod.rs`) | 1 | `pipeline` | `SLM_PLV` on every file the command writes, and the manifest |
| `MANIFEST_VERSION`, `MEASURE_REPORT_VERSION`, `TRANSFORMS_VERSION`, `WEIGHTS_VERSION`, `NORMALIZE_REPORT_VERSION` (`pipeline/formats/`) | 1, 5, 1, 1, 4 | `pipeline` | the tag of the working-folder file each names; a file by another version is refused (`measure.json` of version 1 to 4 too; `normalize.json` also reads the older versions) |
| `MEASURE_VERSION` | 16 | lives in `rustafits` | star measurement; unchanged by starloom |

A change that moves a stage's bytes bumps the stage's version in the same change; the stage goldens below are what notices when it does not.

## Stage goldens

`tests/stage_goldens.rs` runs every stage (measure, register, warp, normalization model, `.athln` and `.athf` formats, integrate, SNR gain, drizzle, master bias, master flat, the linear-fit and ESD masters (each with a second stack: a line whose minimiser is not unique, a 78-frame ESD), light calibration, cosmetic correction, and with the `pipeline` feature the whole `run` chain with its drizzle) on a fixed synthetic input on a 2-thread pool and checksums its output. A change that moves a stage's bytes while its version stays is red, and so is a version bump with no new row.

- **A row is keyed by** the stage name, the platform and the versions it was recorded at: the stage's own version first, then the upstream versions its hash folds (for example the registration row also carries `MEASURE_STAGE_VERSION` and rustafits' `MEASURE_VERSION`).
- **The platform key** is `<arch>-<os>`, because `exp` and `powf` round one ulp differently from one system math library to the next. Float rows exist for `aarch64-macos`, `x86_64-linux` and `x86_64-windows`; the OS image and the rustafits version each set was recorded with are in the comment above it. A platform outside those three checks determinism only (two runs agree) and prints the rows it would record. The one float-free stage, the `.athln` format, has the platform `"*"` and holds everywhere. A red float row when neither starloom nor rustafits changed points at the system math library first.
- **The build profile.** The float rows hold for the dev profile at opt-level 2, Athenaeum's (its root `Cargo.toml`) and this crate's own standalone (`[profile.dev]` here). At opt-level 0 one measured FWHM rounds one ulp apart and the measure rows go red; never re-record rows from an opt-level 0 build.
- **How a row is recorded.** Nothing writes the table. Run `cargo test -p starloom --features cli --test stage_goldens -- --nocapture` (the `cli` feature also computes the `pipeline` row), copy the literal the failure message prints into the table by hand, and do it in the same change as the version bump. A change that moves no number records its row with the reason in its commit message. The rows of another platform come from its CI log: the `Stage golden rows of this platform` step of the Linux `cli`, macOS and Windows jobs runs the test with `--nocapture`, so the literals of a platform with no rows are in that step's output (copy them from there, never from another machine).
- **The rustafits note.** A row is valid for the rustafits revision `Cargo.lock` locks (Athenaeum's workspace lock inside Athenaeum): the measure, register, normalization and integrate stages run rustafits' star fit. A red row right after a rustafits bump means rustafits moved numbers; if its `MEASURE_VERSION` rose, record new rows, and if not, stop the bump.

## Writers

Every writer family that reaches the XISF `CreatorApplication` has plain forms with defaults, which write the default creator `starloom <version>`, and one `_full` form that takes every parameter, the creator string last (`write_image_f32_full`, `write_xisf_f32_full`, `write_xisf_f32_to_full`).

## References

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

The PSF-signal frame weight and the PSF SNR (the star flux and its mean over the fitted stars, against the frame's noise and sky level) have no paper; they follow math reference §1, and the weight reads each frame's flux against one anchor frame (`src/stacking/common_set.rs`), by the methods of the next table.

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

Local normalization (a per-pixel scale and offset on a coarse grid, a robust background model per frame, and the relative scale from the matched stars' flux ratios) has no paper. It follows the derivation in math reference §4 and uses the thin-plate spline and the robust Chauvenet location listed here.

### Rejection

| What it gives us | Paper |
| ---- | ---- |
| ESD rejection: Rosner's statistic and critical values, with a stop of starloom's own (below) | Rosner, B. (1983). Percentage Points for a Generalized ESD Many-Outlier Procedure. Technometrics 25, 165. [doi:10.1080/00401706.1983.10487848](https://doi.org/10.1080/00401706.1983.10487848) |
| Robust Chauvenet rejection, and the robust location used for the flux ratios of local normalization | Maples, M. P., Reichart, D. E., Konz, N. C., Berger, T. A., Trotter, A. S., Martin, J. R., Dutton, D. A., Paggen, M. L., Joyner, R. E., Salemi, C. P. (2018). Robust Chauvenet Outlier Rejection. The Astrophysical Journal Supplement Series 238, 2. [doi:10.3847/1538-4365/aad23d](https://doi.org/10.3847/1538-4365/aad23d), [arXiv:1807.05276](https://arxiv.org/abs/1807.05276) |
| Winsorizing (clamping the tails to a cut-off) in the winsorized sigma clip | Huber, P. J. (1981). Robust Statistics. Wiley. [doi:10.1002/0471725250](https://doi.org/10.1002/0471725250) |
| The inverse error function behind the Chauvenet quantiles | Giles, M. (2012). Approximating the erfinv Function. In: GPU Computing Gems Jade Edition, 109. Elsevier. [doi:10.1016/B978-0-12-385963-1.00010-1](https://doi.org/10.1016/B978-0-12-385963-1.00010-1) |
| The Student's t density in the angle form behind the ESD critical values (26.7.1), the normal quantile (26.2.23) and the Cornish–Fisher terms (26.7.5) that start their root search | Abramowitz, M., Stegun, I. A. (eds.) (1964). Handbook of Mathematical Functions with Formulas, Graphs, and Mathematical Tables. National Bureau of Standards, Applied Mathematics Series 55 |
| The ratio of two gamma functions half an integer apart (the t density's normaliser above ν = 64) | NIST Digital Library of Mathematical Functions, §5.11, Asymptotic Expansions. [dlmf.nist.gov/5.11](https://dlmf.nist.gov/5.11) |
| The best line through one point of the least-absolute-deviation fit (a weighted median of the slopes from it) | Karst, O. J. (1958). Linear Curve Fitting Using Least Deviations. Journal of the American Statistical Association 53, 118. [doi:10.1080/01621459.1958.10501430](https://doi.org/10.1080/01621459.1958.10501430) |
| The descent from one such line to the next | Wesolowsky, G. O. (1981). A new descent algorithm for the least absolute value regression problem. Communications in Statistics – Simulation and Computation 10, 479. [doi:10.1080/03610918108812224](https://doi.org/10.1080/03610918108812224) |
| Both, and the exact methods of least absolute deviations in general | Bloomfield, P., Steiger, W. L. (1983). Algorithms for LAD. In: Least Absolute Deviations: Theory, Applications, and Algorithms. Birkhäuser. [doi:10.1007/978-1-4684-8574-5_7](https://doi.org/10.1007/978-1-4684-8574-5_7) |

**ESD is not Rosner's generalized ESD.** It stops at the first test that fails; the paper takes the largest test that passes. What the stop buys: on long stacks the star cores of the sharpest frames stay whole (on 92 mono frames the median core peak is 1.00 of the unrejected stack; Rosner's rule 0.80, the linear fit 0.94). On 24 colour frames of mixed seeing it cuts a few more cores than the linear fit does. What it costs: equal outliers mask each other. They are removed up to about one frame in ten to twelve (2 of 24, 3 of 30, 8 of 92, 13 of 160) and stay above that, where the linear fit still removes most of 13 of 92, so a hot pixel that falls on one spot in many undithered frames stays. `--rejection auto` picks percentile clipping under 8 frames, Winsorized 4/3 from 8 to 19 and this ESD from 20; `linearFitClip` stays a choice.

The ESD critical value is read from the sine of the t quantile's angle, `λ = (m−1)·sin θ/√m`, so it needs no cap on `t`, and the t tail is the series `S = (2/ν)·₂F₁(1−ν/2, 1; ν/2+1; −w)`, `w = (1 − sin θ)/(1 + sin θ)`: finite and positive for even `ν`, free of cancellation in both tails. That series was derived for this crate; we did not find it in the literature we searched (which is not a claim that it is new; the search is listed in [docs/methods-0.3.0.md](docs/methods-0.3.0.md)). The quantile is the root of the series by Halley's method in `ln t`. The least-absolute-deviation line of the linear-fit clip is a standard exact method (the two papers above); our own parts are its integer first-order test at a vertex with more than two points on the line, and the rule that picks one canonical line (the midpoint of the optimal slopes, then of the optimal intercepts) when the minimum is not unique, so the answer does not depend on where the search starts.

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
