//! The config levels and the hashes recorded from them.
//!
//! A command's effective config is built in three levels, each over the one before: a built-in preset, a config file,
//! then `--set` overrides. Athenaeum's algorithm resolution ([`resolve_algorithm`]: the clamps, the LN scale-mode
//! rule and the scale snap) runs last, so a value runs and hashes as it would in Athenaeum. The hashes
//! ([`stage_hash`], [`config_hash`]) are written into the manifest and the `SLM_CFG` card for the user to read;
//! nothing compares them.

use std::path::Path;

use anyhow::{anyhow, bail, Context, Result};
use serde_json::Value;

use crate::integration::stats::RejectionNormalization;
use crate::pipeline::Stage;
use crate::stacking::config::{
    algorithm_preset, calibration_subtree, check_star_limit, measurement_subtree, normalization_subtree, registration_subtree,
    resolve_algorithm, AlgorithmConfig, StackingPreset,
};

/// The seven sections of an [`AlgorithmConfig`]: the only top-level keys a config file contributes.
const SECTIONS: [&str; 7] = [
    "calibration",
    "measurement",
    "selection",
    "registration",
    "normalization",
    "integration",
    "drizzle",
];

/// Keys the config no longer has but still reads from a stored document under their old name (`seedThreshold` is the
/// detection threshold that ran), so a file holding them is not told they were ignored: `(the section's path, the key)`.
const READ_UNDER_AN_OLD_NAME: [(&str, &str); 1] = [("measurement", "seedThreshold")];

/// Keys that exist but are left out of the serialized config while unset, so a `--set` may still name them and a
/// file may hold them without their being reported as ignored: `(the section's path, the key)`.
const ABSENT_WHILE_UNSET: [(&str, &str); 0] = [];

fn read_under_an_old_name(at: &str, key: &str) -> bool {
    READ_UNDER_AN_OLD_NAME.iter().any(|(section, old)| *section == at && *old == key)
}

fn xxh3_hex(bytes: &[u8]) -> String {
    format!("{:016x}", xxhash_rust::xxh3::xxh3_64(bytes))
}

/// The hash of one stage's config subtree: xxh3-64 of `serde_json::to_string` of the subtree the moved builders
/// ([`calibration_subtree`], [`measurement_subtree`], [`registration_subtree`], [`normalization_subtree`]) write, as
/// 16 lowercase hex digits. Athenaeum pins the same value per preset, so a stage hash here changes exactly when
/// Athenaeum's subtree does. (Athenaeum's stored stage hashes also fold upstream hashes and sources; the two are
/// never compared, only their subtrees.) A manifest entry records it; nothing compares it.
///
/// [`Stage::Stack`] has no Athenaeum subtree of its own: its hash covers what the stack stage reads and no other stage
/// does, the `integration`, `drizzle` and `selection` sections and the weight settings.
pub fn stage_hash(stage: Stage, cfg: &AlgorithmConfig) -> String {
    let subtree = match stage {
        Stage::Calibrate => calibration_subtree(cfg),
        Stage::Measure => measurement_subtree(cfg),
        Stage::Register => registration_subtree(cfg),
        Stage::Normalize => normalization_subtree(cfg),
        Stage::Stack => serde_json::json!({
            "integration": cfg.integration,
            "drizzle": cfg.drizzle,
            "selection": cfg.selection,
            "weightMode": cfg.measurement.weight_mode,
            "formula": cfg.measurement.formula,
            "keyword": cfg.measurement.keyword,
        }),
    };
    xxh3_hex(serde_json::to_string(&subtree).expect("a subtree serializes").as_bytes())
}

/// The hash of the whole [`AlgorithmConfig`]: xxh3-64 of its canonical JSON, as 16 lowercase hex digits. Canonical is
/// Athenaeum's key order: the config goes through `serde_json::to_value`, whose maps sort their keys at every level
/// (serde_json without `preserve_order`), so a field reorder in a config type never moves the hash. It is what the
/// `SLM_CFG` card and each manifest entry record.
pub fn config_hash(cfg: &AlgorithmConfig) -> String {
    let value = serde_json::to_value(cfg).expect("an AlgorithmConfig serializes");
    xxh3_hex(serde_json::to_string(&value).expect("a serde_json::Value serializes").as_bytes())
}

/// Whether local normalization runs under `cfg`, as Athenaeum's run decides (core `stacking/plan.rs`,
/// `local_normalization_active`, and `run/output.rs`, `ln_active`): when `normalization.local` is enabled, or when the
/// rejection normalization is `local`. `normalize` runs exactly then, and `stack` then needs a frame's `.athln`.
pub fn ln_runs(cfg: &AlgorithmConfig) -> bool {
    cfg.normalization.local.enabled || cfg.normalization.rejection == RejectionNormalization::Local
}

/// Reads a config file as a JSON value: TOML for `.toml`, JSON for `.json`.
fn read_config_file(path: &Path) -> Result<Value> {
    let text = std::fs::read_to_string(path).with_context(|| format!("cannot read config {}", path.display()))?;
    let ext = path.extension().and_then(std::ffi::OsStr::to_str).map(str::to_ascii_lowercase);
    match ext.as_deref() {
        Some("toml") => toml::from_str(&text).with_context(|| format!("config {} is not valid TOML", path.display())),
        Some("json") => serde_json::from_str(&text).with_context(|| format!("config {} is not valid JSON", path.display())),
        _ => bail!("config {} must be a .toml or .json file", path.display()),
    }
}

/// `--set`'s value: JSON when it parses as JSON (`0.2`, `true`, `{"moffat":8}`), else the text itself as a string
/// (`moffat4`).
fn parse_set_value(raw: &str) -> Value {
    serde_json::from_str(raw).unwrap_or_else(|_| Value::String(raw.to_string()))
}

fn absent_while_unset(at: &str, key: &str) -> bool {
    ABSENT_WHILE_UNSET.iter().any(|(p, k)| *p == at && *k == key)
}

fn valid_keys(at: &str, obj: &serde_json::Map<String, Value>) -> String {
    let mut keys: std::collections::BTreeSet<&str> = obj.keys().map(String::as_str).collect();
    keys.extend(ABSENT_WHILE_UNSET.iter().filter(|(p, _)| *p == at).map(|(_, k)| *k));
    keys.into_iter().collect::<Vec<_>>().join(", ")
}

/// Sets the value at the dotted camelCase `path` of the whole config `root`. A key the config does not have is an
/// error that lists the keys valid at that level.
fn set_path(root: &mut Value, path: &str, value: Value) -> Result<()> {
    let segments: Vec<&str> = path.split('.').collect();
    if segments.iter().any(|s| s.is_empty()) {
        bail!("`{path}` is not a dotted path of keys");
    }
    let mut node = root;
    let mut at = String::new();
    for (i, key) in segments.iter().enumerate() {
        let last = i + 1 == segments.len();
        let level = if at.is_empty() { "the top level".to_string() } else { format!("`{at}`") };
        let obj = node.as_object_mut().ok_or_else(|| {
            anyhow!("cannot set `{path}`: `{at}` is a value, not a section with keys")
        })?;
        if !obj.contains_key(*key) && !absent_while_unset(&at, key) {
            bail!("unknown key `{key}` at {level}; valid keys: {}", valid_keys(&at, obj));
        }
        if last {
            obj.insert((*key).to_string(), value);
            return Ok(());
        }
        node = obj.entry((*key).to_string()).or_insert(Value::Null);
        if !at.is_empty() {
            at.push('.');
        }
        at.push_str(key);
    }
    unreachable!("a path has at least one segment")
}

/// The dotted camelCase paths of the file document `doc` that the config did not read: `norm` is the same document
/// after it went through the config types and back, so a key `norm` lacks was dropped. A key whose value is `null`
/// (an option left unset) or that is absent while unset is not reported. Objects recurse, arrays of objects recurse
/// per index (`a[0].b`); any other value counts as read whole (an enum written as `{"moffat4": null}` reads as
/// `"moffat4"`).
fn unread_paths(doc: &Value, norm: &Value, at: &str, out: &mut Vec<String>) {
    match (doc, norm) {
        (Value::Object(d), Value::Object(n)) => {
            for (key, value) in d {
                let path = if at.is_empty() { key.clone() } else { format!("{at}.{key}") };
                match n.get(key) {
                    Some(read) => unread_paths(value, read, &path, out),
                    None if value.is_null() || absent_while_unset(at, key) || read_under_an_old_name(at, key) => {}
                    None => out.push(path),
                }
            }
        }
        (Value::Array(d), Value::Array(n)) => {
            for (i, (value, read)) in d.iter().zip(n).enumerate() {
                unread_paths(value, read, &format!("{at}[{i}]"), out);
            }
        }
        _ => {}
    }
}

/// The effective config of a command, and the dotted paths of its file that the config does not read.
///
/// 1. `preset` (the default preset when `None`);
/// 2. `file`, a JSON or TOML document (by extension). It may be a whole Athenaeum stacking config: only the seven
///    algorithm sections are read, and each **replaces** the preset's section whole, as Athenaeum's whole-config rule
///    has a stored config replace the default (a section the file leaves out keeps the preset's; a field a section
///    leaves out takes the field's default, not the preset's). Every key the config does not read is returned as a
///    sorted dotted camelCase path (`grouping`, `integration.minWeigth`, …), for the command to name on stderr (a key the
///    config still reads under its old name, `measurement.seedThreshold`, is not one of them);
/// 3. `sets`: `(dotted camelCase path, value)` pairs, applied in order to the whole config (so a key the file's section
///    left out can be set, and a key the file misspelt cannot). A value that parses as JSON is that value (`0.2`,
///    `true`, `{"moffat":8}`); a bare word is a JSON string (`moffat4`). A path naming no key is an error that lists
///    the keys valid at that level;
/// 4. [`resolve_algorithm`], Athenaeum's resolution of the algorithm sections.
pub fn effective_config(
    preset: Option<StackingPreset>,
    file: Option<&Path>,
    sets: &[(String, String)],
) -> Result<(AlgorithmConfig, Vec<String>)> {
    let base = algorithm_preset(preset.unwrap_or(StackingPreset::Default));
    let mut value = serde_json::to_value(&base).expect("an AlgorithmConfig serializes");
    let mut ignored = Vec::new();
    if let Some(path) = file {
        let doc = read_config_file(path)?;
        let Value::Object(sections) = &doc else {
            bail!("config {} must hold a table of sections at its top level", path.display());
        };
        let target = value.as_object_mut().expect("an AlgorithmConfig is an object");
        for (key, section) in sections {
            if SECTIONS.contains(&key.as_str()) {
                target.insert(key.clone(), section.clone());
            }
        }
        // The merged document as the config reads it: every field present, every key it does not know dropped.
        let read: AlgorithmConfig = serde_json::from_value(value)
            .with_context(|| format!("config {} is not a valid config", path.display()))?;
        value = serde_json::to_value(&read).expect("an AlgorithmConfig serializes");
        unread_paths(&doc, &value, "", &mut ignored);
        ignored.sort();
    }
    for (path, raw) in sets {
        let parsed = parse_set_value(raw);
        // A star limit a user types is input, not a stored document: outside its range it is refused with its error
        // (a stored document's limit is clamped when the config decodes). Anything that is not a whole number is left to
        // the decode, which logs and refuses it.
        if path == "measurement.maxStars" {
            if let Some(n) = parsed.as_u64().and_then(|n| usize::try_from(n).ok()) {
                check_star_limit(n).map_err(anyhow::Error::from).with_context(|| format!("--set {path}={raw}"))?;
            }
        }
        set_path(&mut value, path, parsed).with_context(|| format!("--set {path}={raw}"))?;
    }
    let mut cfg: AlgorithmConfig =
        serde_json::from_value(value).context("the effective config is not a valid config")?;
    resolve_algorithm(&mut cfg);
    tracing::debug!(
        preset = ?preset,
        file = file.map(|p| p.display().to_string()).as_deref().unwrap_or(""),
        sets = sets.len(),
        ignored = ignored.len(),
        "effective config built"
    );
    Ok((cfg, ignored))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn every_preset() -> [(&'static str, StackingPreset); 3] {
        [
            ("Default", StackingPreset::Default),
            ("FastPreview", StackingPreset::FastPreview),
            ("MaximumQuality", StackingPreset::MaximumQuality),
        ]
    }

    /// Task 6's pins (`every_preset_stage_subtree_is_pinned` in Athenaeum's core), copied: calibration, measurement,
    /// registration, normalization. A change to a subtree moves Athenaeum's hashes, so it moves these too (the
    /// normalization pins moved with `LN_MODEL_VERSION` 4 → 5 again 5 → 6 (Task 14) and again 7 → 8 (issue #50) and 8 → 9 (issue #77) and 9 → 10, with `starSelection.saturation` gone (issue #80), which the subtree folds; the registration pins with
    /// `ALIGN_VERSION` 1 → 2, issue #4; every pin moved with `MEASURE_STAGE_VERSION` 2, and the measurement pin again with
    /// the one yardstick's measurement section: the six removed fields leave the subtree, the key is `detectionThreshold` and
    /// defaults to 6, Task 11b, fix round 11bx; the measurement, registration and normalization pins again with rustafits'
    /// `MEASURE_VERSION` 11, issue #35, and again with `MEASURE_STAGE_VERSION` 3, issue #35: all three; the registration pins alone with `ALIGN_VERSION` 2 → 3, issue #37: the measurement and normalization pins stand, the block's floor key is absent at N 9000 and B 2000; and again with `MEASURE_STAGE_VERSION` 4, issue #37 round F1: the measurement, registration and normalization pins all move, the calibration one stands; and again with the floor at every positive budget, issue #37 round F2: the block's floor key is folded at N 9000 and B 2000 too, so the measurement and normalization pins move, the registration and calibration ones stand; and again with `MEASURE_STAGE_VERSION` 5, issue #29: the measurement, registration and normalization pins all move with the version they fold, the calibration one stands, and no subtree reads `selection`, whose gross bars are hashed only where selection is: the stack stage hash and the config hash); and again with `MEASURE_STAGE_VERSION` 6, issue #29 part 2: the measurement, registration and normalization pins all move with the version they fold (was b0403ceaaec1c22a / 22e899b241314f2f / f69d82df6ccde941 for the Default measurement, registration, normalization), the calibration one stands, and `selection` (now with `maxElongationPx`) is still read by no subtree; and again with `MEASURE_STAGE_VERSION` 7 and rustafits' `MEASURE_VERSION` 12, issue #42: the measurement, registration and normalization pins all move with the versions they fold (was db821530fa485015 / 0d18507e484b55b5 / a0f38633d4822815 for the Default measurement, registration, normalization), the calibration one stands; and again with `MEASURE_STAGE_VERSION` 9, `MEASURE_VERSION` 14 and `LIGHT_CAL_VERSION` 2, Athenaeum issue #70: all four move, the calibration one too (was 0f3177998fbce0da / d7948798bcdb0089 / cfa3d9943cf439a2 / 9c38abbb6423d20e for Default); and the normalization pins alone with `LN_MODEL_VERSION` 7, Athenaeum issue #72 (was fba554322f18752c for Default). With rustafits' `MEASURE_VERSION` 15, Athenaeum issue #57: the measurement, registration and normalization pins all move with the version they fold (was 476aa49cba1a9808 / 6c46b130a9f867aa / 4d311ea7f901adf7 for Default), the calibration one stands.
    /// Issue #83, `MEASURE_VERSION` 16: the measurement, registration and normalization pins move with the version they
    /// fold; the calibration one stands. Issue #82, `MEASURE_STAGE_VERSION` 10 and `.athf` 5: the same three move.
    /// Issue #86, `MEASURE_STAGE_VERSION` 11 and `ALIGN_VERSION` 4, and `maxEccentricity` out of `registration.detection` and
    /// of the block's key: the same three move, the calibration one stands.
    /// Issue #129, `LN_MODEL_VERSION` 11: the normalization pins move alone.
    /// Issue #139, `MEASURE_VERSION` 17: the measurement, registration and normalization pins move with the version they
    /// fold; the calibration one stands.
    /// Issue #143, `MEASURE_VERSION` 18 and `MEASURE_STAGE_VERSION` 12: the same three move, the calibration one stands.
    /// Issue #146, `LN_MODEL_VERSION` 12: the normalization pins move alone.
    /// Issue #161, `MEASURE_STAGE_VERSION` 13: the measurement, registration and normalization pins move, the calibration one
    /// stands.
    /// Issue #175, `ALIGN_VERSION` 5 and `LN_MODEL_VERSION` 13: the registration and normalization pins move alone.
    #[test]
    fn the_stage_hash_of_every_preset_equals_the_pinned_subtree() {
        let expected = [
            ("Default", "f4aaa9659b9f1dc9", "dd1b165ea1e288cb", "dcbd595ac72da0d1", "9dc6343099125e25"),
            ("FastPreview", "f4aaa9659b9f1dc9", "dd1b165ea1e288cb", "405a4c752a169215", "48f6f67271fa7065"),
            ("MaximumQuality", "f4aaa9659b9f1dc9", "dd1b165ea1e288cb", "76c72b4ec32597b5", "2a2c4cab42614f4c"),
        ];
        for ((name, p), (pinned_name, cal, mea, reg, nrm)) in every_preset().into_iter().zip(expected) {
            assert_eq!(name, pinned_name);
            let cfg = algorithm_preset(p);
            assert_eq!(stage_hash(Stage::Calibrate, &cfg), cal, "{name}: calibration subtree moved");
            assert_eq!(stage_hash(Stage::Measure, &cfg), mea, "{name}: measurement subtree moved");
            assert_eq!(stage_hash(Stage::Register, &cfg), reg, "{name}: registration subtree moved");
            assert_eq!(stage_hash(Stage::Normalize, &cfg), nrm, "{name}: normalization subtree moved");
        }
    }

    #[test]
    fn the_stack_hash_follows_the_stack_sections_and_the_config_hash_follows_everything() {
        let cfg = algorithm_preset(StackingPreset::Default);
        let mut other = cfg.clone();
        other.integration.min_weight += 0.05;
        assert_ne!(stage_hash(Stage::Stack, &cfg), stage_hash(Stage::Stack, &other));
        assert_eq!(stage_hash(Stage::Measure, &cfg), stage_hash(Stage::Measure, &other));
        assert_ne!(config_hash(&cfg), config_hash(&other));
        assert_eq!(config_hash(&cfg), config_hash(&cfg.clone()));
        assert_eq!(config_hash(&cfg).len(), 16);
        assert_ne!(config_hash(&cfg), config_hash(&algorithm_preset(StackingPreset::MaximumQuality)));
    }

    /// The hash is of the key-sorted text Athenaeum's `config_hash` canonicalises through, never of the field
    /// declaration order, so the same config written with its keys in any order hashes the same.
    #[test]
    fn the_config_hash_is_in_canonical_key_order() {
        let cfg = algorithm_preset(StackingPreset::MaximumQuality);
        let canonical = serde_json::to_string(&serde_json::to_value(&cfg).unwrap()).unwrap();
        assert_eq!(config_hash(&cfg), xxh3_hex(canonical.as_bytes()));
        let declared = serde_json::to_string(&cfg).unwrap();
        assert_ne!(canonical, declared, "the declaration order is not sorted, so the two texts differ");
        let order = |text: &str, keys: &[&str]| keys.iter().map(|k| text.find(&format!("\"{k}\":{{")).unwrap()).collect::<Vec<_>>();
        let sections = ["calibration", "drizzle", "integration", "measurement", "normalization", "registration", "selection"];
        let at = order(&canonical, &sections);
        assert!(at.windows(2).all(|w| w[0] < w[1]), "sections in sorted order: {at:?}");

        // The same config with its sections and fields written in reverse order: an equal config, the same hash.
        let reversed = |v: &Value| -> String {
            fn write(v: &Value, out: &mut String) {
                match v {
                    Value::Object(m) => {
                        out.push('{');
                        for (i, (k, x)) in m.iter().rev().enumerate() {
                            if i > 0 {
                                out.push(',');
                            }
                            out.push_str(&serde_json::to_string(k).unwrap());
                            out.push(':');
                            write(x, out);
                        }
                        out.push('}');
                    }
                    other => out.push_str(&serde_json::to_string(other).unwrap()),
                }
            }
            let mut out = String::new();
            write(v, &mut out);
            out
        };
        let text = reversed(&serde_json::to_value(&cfg).unwrap());
        assert_ne!(text, canonical);
        let back: AlgorithmConfig = serde_json::from_str(&text).unwrap();
        assert_eq!(config_hash(&back), config_hash(&cfg));
    }

    #[test]
    fn ln_runs_when_local_is_enabled_or_the_rejection_normalization_is_local() {
        let mut cfg = algorithm_preset(StackingPreset::Default);
        for (enabled, rejection, runs) in [
            (false, RejectionNormalization::Local, true),
            (true, RejectionNormalization::Local, true),
            (true, RejectionNormalization::ScaleZeroOffset, true),
            (false, RejectionNormalization::ScaleZeroOffset, false),
        ] {
            cfg.normalization.local.enabled = enabled;
            cfg.normalization.rejection = rejection;
            assert_eq!(ln_runs(&cfg), runs, "enabled {enabled}, rejection {rejection:?}");
        }
        assert!(ln_runs(&algorithm_preset(StackingPreset::MaximumQuality)));
        assert!(!ln_runs(&algorithm_preset(StackingPreset::FastPreview)));
    }

    #[test]
    fn effective_config_applies_preset_file_and_sets_in_that_order() {
        let dir = tempfile::tempdir().unwrap();
        // No file and no sets: the preset, exactly (every preset is already resolved).
        for (name, p) in every_preset() {
            let (cfg, ignored) = effective_config(Some(p), None, &[]).unwrap();
            assert_eq!(cfg, algorithm_preset(p), "{name}");
            assert!(ignored.is_empty());
        }
        let (cfg, _) = effective_config(None, None, &[]).unwrap();
        assert_eq!(cfg, AlgorithmConfig::default());

        // A TOML file over a preset: the file's sections replace the preset's, the others stay.
        let toml_path = dir.path().join("my_config.toml");
        std::fs::write(
            &toml_path,
            "version = 3\n\n[grouping]\nkey = 1\n\n[integration]\nminWeight = 0.1\n\n[drizzle]\nenabled = true\nscale = 3\n",
        )
        .unwrap();
        let (cfg, ignored) = effective_config(Some(StackingPreset::FastPreview), Some(&toml_path), &[]).unwrap();
        assert_eq!(ignored, ["grouping", "version"]);
        assert_eq!(cfg.integration.min_weight, 0.1);
        assert!(cfg.drizzle.enabled && cfg.drizzle.scale == 3);
        // The integration section came from the file whole: the preset's sigma clip is gone, the field default is back.
        assert_eq!(cfg.integration.rejection, AlgorithmConfig::default().integration.rejection);
        // A section the file leaves out keeps the preset's.
        assert_eq!(cfg.registration, algorithm_preset(StackingPreset::FastPreview).registration);

        // A set wins over the file; a bare word is a string, anything else is JSON.
        let sets = vec![
            ("integration.minWeight".to_string(), "0.2".to_string()),
            ("measurement.weightMode".to_string(), "psfSnr".to_string()),
            ("normalization.local.enabled".to_string(), "true".to_string()),
        ];
        let (cfg, _) = effective_config(Some(StackingPreset::FastPreview), Some(&toml_path), &sets).unwrap();
        assert_eq!(cfg.integration.min_weight, 0.2);
        assert_eq!(cfg.measurement.weight_mode, crate::stacking::weights::WeightMode::PsfSnr);
        assert!(cfg.normalization.local.enabled);
        let (cfg, _) = effective_config(
            None,
            None,
            &[("measurement.maxStars".to_string(), "5000".to_string())],
        )
        .unwrap();
        assert_eq!(cfg.measurement.max_stars, 5000);
        // A star limit outside 10 to 1 000 000 is refused with its error, never clamped.
        let err = format!(
            "{:#}",
            effective_config(None, None, &[("measurement.maxStars".to_string(), "9".to_string())]).unwrap_err()
        );
        assert!(err.contains("maxStars 9") && err.contains("10 to 1000000"), "{err}");
        let err = format!(
            "{:#}",
            effective_config(None, None, &[("measurement.maxStars".to_string(), "2000000".to_string())]).unwrap_err()
        );
        assert!(err.contains("maxStars 2000000") && err.contains("10 to 1000000"), "{err}");

        // A stored config file is not input: its star limit clamps with a warning, whole, and decodes.
        let stored = dir.path().join("stored.json");
        std::fs::write(&stored, "{\"measurement\":{\"maxStars\":5,\"detectionSigma\":20,\"seedThreshold\":4.5}}").unwrap();
        let (cfg, ignored) = effective_config(None, Some(&stored), &[]).unwrap();
        assert_eq!((cfg.measurement.max_stars, cfg.measurement.detection_threshold), (10, 4.5));
        // `seedThreshold` is read (it is the threshold that ran), so the file is not told it was ignored; the removed peak
        // level is.
        assert_eq!(ignored, ["measurement.detectionSigma"]);
        // The removed peak level is no key to set any more.
        let err = format!(
            "{:#}",
            effective_config(None, None, &[("measurement.detectionSigma".to_string(), "20".to_string())]).unwrap_err()
        );
        assert!(err.contains("unknown key `detectionSigma`") && err.contains("detectionThreshold"), "{err}");

        // Registration's cut on a star's shape is gone (Athenaeum issue #86): a stored file that holds it reads as one that
        // does not and is told so, whatever the value, and it is no key to set; the selection's own cap is another key.
        let (plain, _) = effective_config(None, None, &[]).unwrap();
        let shaped = dir.path().join("shaped.json");
        for cut in ["0.8", "0.5"] {
            std::fs::write(&shaped, format!("{{\"registration\":{{\"detection\":{{\"minSnr\":10,\"maxEccentricity\":{cut}}}}}}}")).unwrap();
            let (cfg, ignored) = effective_config(None, Some(&shaped), &[]).unwrap();
            assert_eq!(cfg, plain, "{cut}");
            assert_eq!(config_hash(&cfg), config_hash(&plain), "{cut}");
            assert_eq!(ignored, ["registration.detection.maxEccentricity"]);
        }
        let set = |path: &str| effective_config(None, None, &[(path.to_string(), "0.9".to_string())]);
        let err = format!("{:#}", set("registration.detection.maxEccentricity").unwrap_err());
        assert!(err.contains("unknown key `maxEccentricity`") && err.contains("minSnr"), "{err}");
        assert_eq!(set("selection.maxEccentricity").unwrap().0.selection.max_eccentricity, Some(0.9));

        // A JSON file works the same.
        let json_path = dir.path().join("c.json");
        std::fs::write(&json_path, "{\"integration\":{\"minWeight\":0.1},\"reference\":{}}").unwrap();
        let (cfg, ignored) = effective_config(None, Some(&json_path), &[]).unwrap();
        assert_eq!(cfg.integration.min_weight, 0.1);
        assert_eq!(ignored, ["reference"]);
    }

    /// I4: a set is checked against the whole config, not against the keys the file's section happens to hold.
    #[test]
    fn a_set_reaches_a_key_the_file_section_left_out_and_not_a_key_it_misspelt() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("c.toml");
        std::fs::write(&path, "[integration]\nminWeight = 0.1\nminWeigth = 0.3\n").unwrap();
        let set = |k: &str, v: &str| vec![(k.to_string(), v.to_string())];
        let (cfg, ignored) = effective_config(None, Some(&path), &set("integration.writeRejectionMaps", "true")).unwrap();
        assert!(cfg.integration.write_rejection_maps && cfg.integration.min_weight == 0.1);
        assert_eq!(ignored, ["integration.minWeigth"]);
        let err = format!("{:#}", effective_config(None, Some(&path), &set("integration.minWeigth", "0.2")).unwrap_err());
        assert!(err.contains("unknown key `minWeigth`") && err.contains("writeRejectionMaps"), "{err}");
    }

    /// I3: Athenaeum's resolution runs after the sets, so a value runs and hashes as Athenaeum would make it.
    #[test]
    fn a_set_value_is_resolved_as_athenaeum_resolves_it() {
        let set = |k: &str, v: &str| vec![(k.to_string(), v.to_string())];
        // The detection threshold is brought into the matched filter's range (2 to 20).
        let (cfg, _) = effective_config(None, None, &set("measurement.detectionThreshold", "50")).unwrap();
        assert_eq!(cfg.measurement.detection_threshold, crate::stacking::config::MAX_DETECTION_THRESHOLD);
        // A fixed LN scale snaps to a supported size; a clamp brings a value into its range.
        let (cfg, _) = effective_config(
            None,
            None,
            &[
                ("normalization.local.scaleMode".to_string(), "fixed".to_string()),
                ("normalization.local.scale".to_string(), "700".to_string()),
                ("registration.tpsSmoothing".to_string(), "50".to_string()),
            ],
        )
        .unwrap();
        assert_eq!(cfg.normalization.local.scale, 768);
        assert_eq!(cfg.registration.tps_smoothing, crate::stacking::config::MAX_TPS_SMOOTHING);
        // Athenaeum #29 part 2, review r1: the selection's ranges, as every Athenaeum entry point resolves them.
        let (cfg, _) = effective_config(None, None, &set("selection.maxElongationPx", "0")).unwrap();
        assert_eq!(cfg.selection.max_elongation_px, Some(crate::stacking::config::ELONGATION_PX_RANGE.0));
    }

    /// Recommendation A: every key the config does not read is named, as a dotted path; a whole Athenaeum config
    /// written by the current Athenaeum reports only its app sections.
    #[test]
    fn effective_config_names_every_key_it_does_not_read() {
        let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests").join("fixtures").join("stacking-config-default.json");
        let (cfg, ignored) = effective_config(None, Some(&fixture), &[]).unwrap();
        assert_eq!(ignored, ["grouping", "output", "paths", "reference", "version"]);
        assert_eq!(cfg, AlgorithmConfig::default());

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("c.json");
        std::fs::write(
            &path,
            "{\"measurement\":{\"fitStars\":4000,\"seedSource\":\"peak\",\"psfModel\":{\"moffat4\":null},\"nope\":{\"deep\":1}},\
              \"integration\":{\"minWeigth\":0.1}}",
        )
        .unwrap();
        let (cfg, ignored) = effective_config(None, Some(&path), &[]).unwrap();
        // A config written before the one yardstick still loads: the removed keys are read as keys the config does not
        // read (and reported as such), not refused.
        assert_eq!(
            ignored,
            ["integration.minWeigth", "measurement.fitStars", "measurement.nope", "measurement.psfModel", "measurement.seedSource"]
        );
        assert_eq!(cfg.measurement, crate::stacking::config::MeasurementConfig::default());
    }

    #[test]
    fn a_set_naming_no_key_lists_the_keys_valid_at_that_level() {
        let err = format!(
            "{:#}",
            effective_config(None, None, &[("integration.nope".to_string(), "1".to_string())]).unwrap_err()
        );
        assert!(err.contains("integration.nope=1") && err.contains("unknown key `nope`"), "{err}");
        assert!(err.contains("minWeight"), "{err}");
        let err = format!("{:#}", effective_config(None, None, &[("nope.x".to_string(), "1".to_string())]).unwrap_err());
        assert!(err.contains("integration") && err.contains("drizzle"), "{err}");
        // Through a value, and a value of the wrong type.
        let err = format!(
            "{:#}",
            effective_config(None, None, &[("integration.minWeight.x".to_string(), "1".to_string())]).unwrap_err()
        );
        assert!(err.contains("not a section"), "{err}");
        let err = format!(
            "{:#}",
            effective_config(None, None, &[("integration.minWeight".to_string(), "[1]".to_string())]).unwrap_err()
        );
        assert!(err.contains("not a valid config"), "{err}");
        let err = format!("{:#}", effective_config(None, None, &[("integration..x".to_string(), "1".to_string())]).unwrap_err());
        assert!(err.contains("dotted path"), "{err}");
    }

    #[test]
    fn a_config_file_must_be_a_toml_or_json_table() {
        let dir = tempfile::tempdir().unwrap();
        let bad_ext = dir.path().join("c.yaml");
        std::fs::write(&bad_ext, "").unwrap();
        assert!(format!("{:#}", effective_config(None, Some(&bad_ext), &[]).unwrap_err()).contains(".toml or .json"));
        let array = dir.path().join("c.json");
        std::fs::write(&array, "[1]").unwrap();
        assert!(format!("{:#}", effective_config(None, Some(&array), &[]).unwrap_err()).contains("table of sections"));
        let missing = dir.path().join("absent.json");
        assert!(effective_config(None, Some(&missing), &[]).is_err());
        let wrong_type = dir.path().join("w.json");
        std::fs::write(&wrong_type, "{\"integration\":{\"minWeight\":\"heavy\"}}").unwrap();
        let err = format!("{:#}", effective_config(None, Some(&wrong_type), &[]).unwrap_err());
        assert!(err.contains("w.json") && err.contains("not a valid config"), "{err}");
    }
}
