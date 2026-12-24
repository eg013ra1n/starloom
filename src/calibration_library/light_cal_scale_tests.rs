//! Athenaeum issue #70: a light, dark or bias of any sample format enters the calibration by its own scale.

use super::*;
use crate::fits_writer::{write_image_f32, OutputFormat, XisfBounds};
use crate::integration::banded::{unit_card, ScaleFeed};
use astroimage::stored::Layout;
use astroimage::BayerPattern;
use std::sync::atomic::AtomicBool;

const W: usize = 16;
const H: usize = 16;

/// A plain FITS plane of the given `bitpix` and `BZERO`, the samples as stored.
fn write_fits(path: &Path, bitpix: i32, bzero: f64, data: Vec<u8>, extra: &[(&str, &str)]) {
    let mut cards = vec![
        format!("{:<8}= {:>20}", "SIMPLE", "T"),
        format!("{:<8}= {:>20}", "BITPIX", bitpix),
        format!("{:<8}= {:>20}", "NAXIS", 2),
        format!("{:<8}= {:>20}", "NAXIS1", W),
        format!("{:<8}= {:>20}", "NAXIS2", H),
        format!("{:<8}= {:>20}", "BZERO", bzero),
    ];
    cards.extend(extra.iter().map(|(k, v)| format!("{k:<8}= {v:>20}")));
    cards.push("END".into());
    let mut bytes: Vec<u8> = cards.iter().flat_map(|c| format!("{c:<80}").into_bytes()).collect();
    bytes.resize(bytes.len().div_ceil(2880) * 2880, b' ');
    bytes.extend(data);
    bytes.resize(bytes.len().div_ceil(2880) * 2880, 0);
    std::fs::write(path, bytes).unwrap();
}

/// The formats of a frame, each written from the same physical level in 16-bit counts.
#[derive(Clone, Copy, Debug)]
enum Format {
    U8,
    I16,
    I32Counts,
    I32Full,
    FloatCounts,
    FloatUnit,
    Xisf,
}

fn write_frame(dir: &Path, name: &str, format: Format, counts: &[f64], extra: &[(&str, &str)]) -> PathBuf {
    let path = dir.join(match format {
        Format::Xisf => format!("{name}.xisf"),
        _ => format!("{name}.fits"),
    });
    let floats = |k: f64| counts.iter().map(|&c| (c / k) as f32).collect::<Vec<f32>>();
    let be = |v: Vec<f32>| v.iter().flat_map(|x| x.to_be_bytes()).collect::<Vec<u8>>();
    match format {
        Format::U8 => write_fits(&path, 8, 0.0, counts.iter().map(|&c| (c / 257.0).round() as u8).collect(), extra),
        Format::I16 => {
            let data = counts.iter().flat_map(|&c| ((c - 32768.0) as i16).to_be_bytes()).collect();
            write_fits(&path, 16, 32768.0, data, extra)
        }
        Format::I32Counts | Format::I32Full => {
            let k = if matches!(format, Format::I32Full) { 65537.0 } else { 1.0 };
            let data = counts.iter().flat_map(|&c| ((c * k) as i32).to_be_bytes()).collect();
            write_fits(&path, 32, 0.0, data, extra)
        }
        Format::FloatCounts => write_fits(&path, -32, 0.0, be(floats(1.0)), extra),
        Format::FloatUnit => write_fits(&path, -32, 0.0, be(floats(65535.0)), extra),
        Format::Xisf => {
            write_image_f32(&path, W, H, 1, &floats(65535.0), &[], OutputFormat::Xisf, XisfBounds::Unit).unwrap()
        }
    }
    path
}

fn inputs(dir: &Path, light: &Path, dark: &Path) -> LightCalInputs {
    LightCalInputs {
        light_path: light.to_path_buf(),
        dark_path: Some(dark.to_path_buf()),
        bias_path: None,
        flat_path: None,
        flat_norm: true,
        flat_norm_mode: FlatNormMode::CentralThird,
        cfa_geometry: None,
        params: LightCalParams::default(),
        output_path: dir.join("out.fits"),
        cards: Vec::new(),
        scratch_dir: dir.to_path_buf(),
    }
}

fn run(dir: &Path, light: &Path, dark: &Path) -> Result<(CalibratedFrame, LightCalOutcome), IntegrationError> {
    calibrate_light_compute(&inputs(dir, light, dark), &AtomicBool::new(false))
}

/// The light's levels in 16-bit counts: multiples of 257, so that an 8-bit file holds them exactly.
fn light_counts() -> Vec<f64> {
    (0..W * H).map(|i| 257.0 * (20 + i % 40) as f64).collect()
}

/// The dark's: around 1000 counts.
fn dark_counts() -> Vec<f64> {
    (0..W * H).map(|i| 1000.0 + (i % 7) as f64).collect()
}

#[test]
fn every_light_and_dark_format_gives_the_same_calibrated_frame() {
    use Format::*;
    let dir = tempfile::tempdir().unwrap();
    let (l, d) = (light_counts(), dark_counts());
    for light in [U8, I16, I32Counts, I32Full, FloatCounts, FloatUnit, Xisf] {
        let light_path = write_frame(dir.path(), "light", light, &l, &[]);
        for dark in [I16, FloatCounts, FloatUnit, Xisf] {
            let dark_path = write_frame(dir.path(), "dark", dark, &d, &[]);
            let (frame, outcome) = run(dir.path(), &light_path, &dark_path).unwrap();
            let expected_divisor = match light {
                U8 => 255.0,
                I32Full => 4294967295.0,
                _ => 65535.0,
            };
            assert_eq!(outcome.scale_divisor, expected_divisor, "{light:?} {dark:?}");
            for (i, &v) in frame.data.iter().enumerate() {
                let want = ((l[i] - d[i]) / 65535.0) as f32;
                assert!((v - want).abs() < 1e-6, "{light:?} light, {dark:?} dark, pixel {i}: {v} != {want}");
            }
        }
    }
}

#[test]
fn units_that_agree_keep_the_stored_arithmetic_bit_for_bit() {
    let dir = tempfile::tempdir().unwrap();
    let (l, d) = (light_counts(), dark_counts());
    let light = write_frame(dir.path(), "light", Format::I16, &l, &[]);
    let dark = write_frame(dir.path(), "dark", Format::FloatCounts, &d, &[]);
    let (frame, _) = run(dir.path(), &light, &dark).unwrap();
    for (i, &v) in frame.data.iter().enumerate() {
        assert_eq!(v.to_bits(), (((l[i] - d[i]) / 65535.0) as f32).to_bits(), "pixel {i}");
    }
}

/// A light, a flat and a dark stated `BZERO = 0` (stored less 32768) calibrate to the bytes of their `BZERO` 32768
/// twins, and so does a `BZERO` 0 master beside a `BZERO` 32768 light.
#[test]
fn a_stated_bzero_0_calibrates_as_bzero_32768() {
    let dir = tempfile::tempdir().unwrap();
    let write = |name: &str, zero: f64, counts: &[f64]| {
        let path = dir.path().join(format!("{name}.fits"));
        let data = counts.iter().flat_map(|&c| ((c - 32768.0) as i16).to_be_bytes()).collect();
        write_fits(&path, 16, zero, data, &[]);
        path
    };
    let flat: Vec<f64> = (0..W * H).map(|i| 25000.0 + 10.0 * (i % 9) as f64).collect();
    let calibrate = |zeros: [f64; 3]| {
        let light = write("light", zeros[0], &light_counts());
        let dark = write("dark", zeros[1], &dark_counts());
        let mut inputs = inputs(dir.path(), &light, &dark);
        inputs.flat_path = Some(write("flat", zeros[2], &flat));
        let (frame, outcome) = calibrate_light_compute(&inputs, &AtomicBool::new(false)).unwrap();
        let bytes: Vec<u32> = frame.data.iter().map(|v| v.to_bits()).collect();
        (bytes, outcome.scale_divisor, outcome.gain_factor)
    };
    let twins = calibrate([32768.0; 3]);
    assert_eq!(calibrate([0.0; 3]), twins);
    assert_eq!(calibrate([32768.0, 0.0, 0.0]), twins);
}

/// A bias-subtracted float dark sits around 0, where the pixel rule reads counts as the unit range.
#[test]
fn a_dark_near_zero_is_never_applied_65535_times_too_strong() {
    let dir = tempfile::tempdir().unwrap();
    let l = light_counts();
    let light = write_frame(dir.path(), "light", Format::I16, &l, &[]);
    // noise of counts around 0: half a count each way
    let noise: Vec<f64> = (0..W * H).map(|i| ((i % 5) as f64 - 2.0) * 0.4).collect();
    let max_error = |frame: &CalibratedFrame| {
        frame.data.iter().enumerate().map(|(i, &v)| (f64::from(v) * 65535.0 - l[i]).abs()).fold(0.0, f64::max)
    };
    for format in [Format::FloatCounts, Format::FloatUnit] {
        let dark = write_frame(dir.path(), "dark", format, &noise, &[]);
        let (frame, _) = run(dir.path(), &light, &dark).unwrap();
        assert!(max_error(&frame) < 1.0, "{format:?}: {}", max_error(&frame));
    }
    // a stated unit is taken as stated
    let card = unit_card(65535.0).unwrap();
    let dark = dir.path().join("carded.fits");
    let data: Vec<f32> = noise.iter().map(|&v| v as f32).collect();
    write_image_f32(&dark, W, H, 1, &data, &[card], OutputFormat::Fits, XisfBounds::Unit).unwrap();
    assert!(max_error(&run(dir.path(), &light, &dark).unwrap().0) < 1.0);
    // a scatter the old two thresholds refused is under the light's own here: the unit range, as written
    let wide: Vec<f64> = (0..W * H).map(|i| ((i % 3) as f64 - 1.0) * 0.015 * 65535.0).collect();
    let bright: Vec<f64> = (0..W * H).map(|i| 4000.0 + 1000.0 * (i % 40) as f64).collect();
    let light = write_frame(dir.path(), "bright", Format::I16, &bright, &[]);
    let dark = write_frame(dir.path(), "wide", Format::FloatUnit, &wide, &[]);
    let (frame, _) = run(dir.path(), &light, &dark).unwrap();
    for (i, &v) in frame.data.iter().enumerate() {
        assert!((f64::from(v) * 65535.0 - (bright[i] - wide[i])).abs() < 1.0, "pixel {i}: {v}");
    }
}

/// An 8-bit light beside a float dark in counts that states no scale is calibrated, not refused.
#[test]
fn an_8_bit_light_takes_an_uncarded_float_dark_in_counts() {
    let dir = tempfile::tempdir().unwrap();
    let light = write_frame(dir.path(), "light", Format::U8, &light_counts(), &[]);
    let d = vec![200.0; W * H];
    let dark = write_frame(dir.path(), "dark", Format::FloatCounts, &d, &[]);
    let (frame, _) = run(dir.path(), &light, &dark).unwrap();
    for (i, &v) in frame.data.iter().enumerate() {
        let want = (light_counts()[i] - d[i]) / 65535.0;
        assert!((f64::from(v) - want).abs() < 1e-6, "pixel {i}: {v} != {want}");
    }
}

#[test]
fn a_frame_with_no_scale_is_refused_by_name() {
    let dir = tempfile::tempdir().unwrap();
    let light = write_frame(dir.path(), "light", Format::I16, &light_counts(), &[]);
    let nan: Vec<u8> = (0..W * H).flat_map(|_| f32::NAN.to_be_bytes()).collect();
    let dark = dir.path().join("empty.fits");
    write_fits(&dark, -32, 0.0, nan, &[]);
    let err = run(dir.path(), &light, &dark).err().expect("refused");
    assert!(err.to_string().contains("empty.fits") && err.to_string().contains("no finite pixel"), "{err}");
}

/// A shifted light keeps the camera's `EGAIN` and states its own gain beside it; a 14-bit unshifted clip is stated as
/// the ceiling.
#[test]
fn the_outcome_states_the_gain_and_the_ceiling_of_the_light() {
    let dir = tempfile::tempdir().unwrap();
    let d: Vec<f64> = vec![160.0; W * H];
    let dark = write_frame(dir.path(), "dark", Format::I16, &d, &[]);
    let cards = |outcome: &LightCalOutcome| {
        let mut cards = vec![Card::new("EGAIN", CardValue::Real(4.0)).unwrap()];
        outcome.apply_to_cards(&mut cards).unwrap();
        assert_eq!(cards[0].value, Some(CardValue::Real(4.0)), "EGAIN is the camera's");
        cards
    };

    // 14 bits shifted into 16: e- per file ADU is EGAIN / 4, and 65535 of them make 1.0
    let shifted: Vec<f64> = (0..W * H).map(|i| 4.0 * (300 + i % 51) as f64).collect();
    let light = write_frame(dir.path(), "shifted", Format::I16, &shifted, &[]);
    let (_, outcome) = run(dir.path(), &light, &dark).unwrap();
    assert_eq!((outcome.gain_factor, outcome.ceiling), (Some(65535.0 / 4.0), None));
    let written = cards(&outcome);
    assert_eq!((written[1].keyword.as_str(), written[1].value.clone()), (GAIN_CARD, Some(CardValue::Real(65535.0))));

    let mut clipped: Vec<f64> = (0..W * H).map(|i| (3000 + i) as f64).collect();
    clipped[..8].fill(16383.0);
    let light = write_frame(dir.path(), "clipped", Format::I16, &clipped, &[]);
    let (_, outcome) = run(dir.path(), &light, &dark).unwrap();
    assert_eq!(outcome.gain_factor, Some(65535.0));
    assert_eq!(outcome.ceiling, Some((16383.0 - 160.0) / 65535.0));
    assert_eq!(cards(&outcome)[2].keyword, CEILING_CARD);

    // a flat applied as stored leaves no unit to state a gain in
    let flat = write_frame(dir.path(), "flat", Format::FloatUnit, &vec![65535.0; W * H], &[]);
    let mut as_stored = inputs(dir.path(), &light, &dark);
    (as_stored.flat_path, as_stored.flat_norm) = (Some(flat), false);
    let (_, outcome) = calibrate_light_compute(&as_stored, &AtomicBool::new(false)).unwrap();
    assert_eq!(cards(&outcome).len(), 1);
}

/// The record fed from a ZIP entry's header bytes and its samples is the one the file gives.
#[test]
fn a_zip_entry_and_its_file_give_one_record() {
    let dir = tempfile::tempdir().unwrap();
    let path = write_frame(dir.path(), "light", Format::I16, &light_counts(), &[]);
    let bytes = std::fs::read(&path).unwrap();
    let layout = Layout::read(&mut &bytes[..]).unwrap();
    let plane = preload_master_plane(&path, dir.path(), &AtomicBool::new(false)).unwrap();
    let mut entry = ScaleFeed::fits(&layout, BayerPattern::None, false, None);
    for (k, block) in plane.data.chunks(W * 3).enumerate() {
        entry.push(k * W * 3, block);
    }
    assert_eq!(entry.finish(), plane.scale);
}

/// A UInt32 XISF is refused by its sample format, by name, as light, dark or flat (Codex: 1000-count pixels and one of
/// 65536 passed for zeros and a one).
#[test]
fn a_32_bit_integer_xisf_is_refused_by_name() {
    let dir = tempfile::tempdir().unwrap();
    // the format is the file's own, whatever its name says
    let wide = dir.path().join("wide.fits");
    let mut data = vec![1000u32; W * H];
    data[0] = 65536;
    let data: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
    for format in ["UInt32", "Int32"] {
        let xml = |at: usize| {
            format!(
                r#"<?xml version="1.0" encoding="UTF-8"?><xisf version="1.0"><Image geometry="{W}:{H}:1" sampleFormat="{format}" colorSpace="Gray" location="attachment:{at:08}:{}"/></xisf>"#,
                data.len()
            )
        };
        let xml = xml(16 + xml(0).len());
        let mut bytes = b"XISF0100".to_vec();
        bytes.extend((xml.len() as u32).to_le_bytes());
        bytes.extend([0u8; 4]);
        bytes.extend(xml.as_bytes());
        bytes.extend(&data);
        std::fs::write(&wide, bytes).unwrap();

        let good = write_frame(dir.path(), "good", Format::I16, &light_counts(), &[]);
        let never = AtomicBool::new(false);
        let mut with_flat = inputs(dir.path(), &good, &good);
        with_flat.flat_path = Some(wide.clone());
        for result in [
            run(dir.path(), &wide, &good).map(drop),
            run(dir.path(), &good, &wide).map(drop),
            calibrate_light_compute(&with_flat, &never).map(drop),
            crate::integration::engine::frame_scale(&wide, dir.path(), &never).map(drop),
        ] {
            let why = result.expect_err("refused").to_string();
            assert!(why.contains("wide.fits") && why.contains(&format[format.len() - 2..]), "{why}");
        }
    }
}

/// Unsigned 32-bit counts (BZERO 2^31) keep their value: the offset is applied before the f32 (Codex: 1000 and 65535
/// arrived as 1024 and 65536, and the clipped pixels made the whole frame a full-range 32-bit one).
#[test]
fn unsigned_32_bit_counts_are_calibrated_as_their_16_bit_twin() {
    let dir = tempfile::tempdir().unwrap();
    let mut l: Vec<f64> = (0..W * H).map(|i| (1000 + i) as f64).collect();
    l[..4].fill(65535.0);
    let d = vec![200.0; W * H];
    let dark = write_frame(dir.path(), "dark", Format::I16, &d, &[]);
    let twin = run(dir.path(), &write_frame(dir.path(), "i16", Format::I16, &l, &[]), &dark).unwrap().0;
    let wide = dir.path().join("u32.fits");
    let data = l.iter().flat_map(|&c| ((c as i64 - (1 << 31)) as i32).to_be_bytes()).collect();
    write_fits(&wide, 32, 2147483648.0, data, &[]);
    assert_eq!(run(dir.path(), &wide, &dark).unwrap().0.data, twin.data);
}

/// An 8-bit light with no scatter cannot tell the unit of a float dark that states none: the dark is refused by name. One
/// that states its scale calibrates.
#[test]
fn a_light_with_no_scatter_refuses_a_dark_of_unstated_scale() {
    let dir = tempfile::tempdir().unwrap();
    let mut l = vec![20.0 * 257.0; W * H];
    l[0] = 30.0 * 257.0;
    let light = write_frame(dir.path(), "light", Format::U8, &l, &[]);
    let d: Vec<f64> = (0..W * H).map(|i| (1000 + i % 11) as f64).collect();
    let dark = write_frame(dir.path(), "dark", Format::FloatUnit, &d, &[]);
    let why = run(dir.path(), &light, &dark).map(drop).expect_err("refused").to_string();
    assert!(why.contains("dark.fits") && why.contains("no noise"), "{why}");
    let stated = write_frame(dir.path(), "stated", Format::FloatUnit, &d, &[("SLM_FULL", "1.0")]);
    let (frame, _) = run(dir.path(), &light, &stated).unwrap();
    for (i, &v) in frame.data.iter().enumerate() {
        assert!((f64::from(v) - (l[i] - d[i]) / 65535.0).abs() < 1e-6, "pixel {i}: {v}");
    }
}

/// The file's own value that stands for 1.0 is the stored one, not the reader's: an XISF bounded 0 to 65535 is in counts.
#[test]
fn an_xisf_in_counts_states_its_own_full_scale() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("counts.xisf");
    let counts: Vec<f32> = light_counts().iter().map(|&c| c as f32).collect();
    write_image_f32(&path, W, H, 1, &counts, &[], OutputFormat::Xisf, XisfBounds::UpTo(65535.0)).unwrap();
    let file_full = |p: &Path| ScaleFeed::open(p).unwrap().finish().unwrap().file_full;
    assert_eq!(file_full(&path), Some(65535.0));
    assert_eq!(file_full(&write_frame(dir.path(), "unit", Format::Xisf, &light_counts(), &[])), Some(1.0));
}

/// A synthetic bias is stated in ADU: flats that hold their 16-bit counts as floats, in counts or in the unit range,
/// give the master the same flats give as integers (Athenaeum issue #73).
#[test]
fn a_synthetic_bias_is_taken_off_in_adu_whatever_unit_the_flats_hold() {
    let dir = tempfile::tempdir().unwrap();
    let counts: Vec<f64> = (0..W * H).map(|i| 20000.0 + (i % 11) as f64 * 10.0).collect();
    let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build().unwrap();
    let master = |format: Format, tag: &str| {
        let paths = [
            write_frame(dir.path(), &format!("{tag}a"), format, &counts, &[]),
            write_frame(dir.path(), &format!("{tag}b"), format, &counts, &[]),
        ];
        let out = crate::integration::engine::integrate_flat(
            &paths,
            &crate::integration::engine::FlatPrecal::SyntheticBias(500.0),
            crate::integration::combine::IntegrationRecipe::average(crate::integration::combine::Rejection::None),
            &pool,
            dir.path(),
            &AtomicBool::new(false),
            crate::integration::engine::EngineProgress { on_band: &|_, _, _, _| {}, on_combine: &|_, _, _, _| {} },
            crate::integration::io_policy::IoPolicy {
                band_budget_bytes: 1 << 20,
                read_concurrency: 1,
                storage: crate::storage_class::StorageClass::Local,
                prefetch_local: false,
            },
        )
        .unwrap();
        let full = crate::integration::engine::frame_scale(&paths[0], dir.path(), &AtomicBool::new(false)).unwrap().full;
        out.data.iter().map(|&v| f64::from(v) / full).collect::<Vec<_>>()
    };
    let integers = master(Format::I16, "i");
    for (format, tag) in [(Format::FloatCounts, "c"), (Format::FloatUnit, "u"), (Format::Xisf, "x")] {
        for (i, (a, b)) in integers.iter().zip(&master(format, tag)).enumerate() {
            assert!((a - b).abs() < 1e-6, "{tag} pixel {i}: {a} vs {b}");
        }
    }
}
