//! The stored-value readers, pinned bit for bit over one table of small generated files (Athenaeum issue #73):
//! `ImageConverter::read_raw`, `BandSource`, `PlaneReader`, the frame's scale record and a calibrated light, and the
//! refusals with their messages. `READER_PINS_PRINT=1` prints the table as it is read now.
#![cfg(feature = "engine")]

use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;

use astroimage::{ImageConverter, PixelData};
use starloom::calibration_library::light_cal::{calibrate_light_compute, FlatNormMode, LightCalInputs, LightCalParams};
use starloom::integration::banded::{BandPlanes, BandSource};
use starloom::integration::engine::frame_scale;
use starloom::integration::plane_reader::PlaneReader;

const W: usize = 6;
const H: usize = 4;

/// FITS cards, END and padding; `filler` COMMENT cards go before END.
fn header(cards: &[(&str, String)], filler: usize) -> Vec<u8> {
    let mut text: Vec<String> = cards.iter().map(|(k, v)| format!("{k:<8}= {v:>20}")).collect();
    text.extend((0..filler).map(|_| "COMMENT filler".to_string()));
    text.push("END".to_string());
    let mut bytes: Vec<u8> = text.iter().flat_map(|c| format!("{c:<80}").into_bytes()).collect();
    bytes.resize(bytes.len().div_ceil(2880) * 2880, b' ');
    bytes
}

fn pad(mut bytes: Vec<u8>) -> Vec<u8> {
    bytes.resize(bytes.len().div_ceil(2880) * 2880, 0);
    bytes
}

fn image_cards(bitpix: i32, planes: usize, extra: &[(&str, &str)]) -> Vec<(&'static str, String)> {
    let mut cards = vec![
        ("SIMPLE", "T".to_string()),
        ("BITPIX", bitpix.to_string()),
        ("NAXIS", if planes == 1 { "2" } else { "3" }.to_string()),
        ("NAXIS1", W.to_string()),
        ("NAXIS2", H.to_string()),
    ];
    if planes > 1 {
        cards.push(("NAXIS3", planes.to_string()));
    }
    for (k, v) in extra {
        let k: &'static str = Box::leak(k.to_string().into_boxed_str());
        cards.push((k, v.to_string()));
    }
    cards
}

fn fits(bitpix: i32, planes: usize, extra: &[(&str, &str)], filler: usize, data: &[u8]) -> Vec<u8> {
    let mut bytes = header(&image_cards(bitpix, planes, extra), filler);
    bytes.extend_from_slice(data);
    pad(bytes)
}

/// The sample levels, in the stored type's own terms.
fn level(i: usize) -> i64 {
    1000 + 137 * i as i64 + (i % 5) as i64
}
fn u8s(n: usize) -> Vec<u8> {
    (0..n).map(|i| (7 + 11 * i % 240) as u8).collect()
}
fn i16s(n: usize) -> Vec<u8> {
    (0..n).flat_map(|i| ((level(i) - 2000) as i16).to_be_bytes()).collect()
}
fn i32s(n: usize) -> Vec<u8> {
    (0..n).flat_map(|i| ((level(i) * 9 - 3000) as i32).to_be_bytes()).collect()
}
fn f32_value(i: usize) -> f32 {
    (level(i) as f32 - 1100.0) / 65535.0
}
fn f32s(n: usize) -> Vec<u8> {
    (0..n).flat_map(|i| f32_value(i).to_be_bytes()).collect()
}
fn f64s(n: usize) -> Vec<u8> {
    (0..n).flat_map(|i| ((level(i) as f64 - 1100.0) / 65535.0).to_be_bytes()).collect()
}

fn xisf(format: &str, planes: usize, bounds: Option<&str>, zlib: bool, data: Vec<u8>) -> Vec<u8> {
    let (stored, compression) = if zlib {
        let mut e = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::default());
        e.write_all(&data).unwrap();
        (e.finish().unwrap(), format!(r#" compression="zlib:{}""#, data.len()))
    } else {
        (data, String::new())
    };
    let bounds = bounds.map_or(String::new(), |b| format!(r#" bounds="{b}""#));
    let space = if planes == 3 { "RGB" } else { "Gray" };
    let xml = |at: usize| {
        format!(
            r#"<?xml version="1.0" encoding="UTF-8"?><xisf version="1.0"><Image geometry="{W}:{H}:{planes}" sampleFormat="{format}" colorSpace="{space}"{bounds}{compression} location="attachment:{at:08}:{}"/></xisf>"#,
            stored.len()
        )
    };
    let at = 16 + xml(0).len();
    let mut bytes = b"XISF0100".to_vec();
    bytes.extend((xml(at).len() as u32).to_le_bytes());
    bytes.extend([0u8; 4]);
    bytes.extend(xml(at).into_bytes());
    bytes.extend(stored);
    bytes
}

fn gzip(bytes: &[u8]) -> Vec<u8> {
    let mut e = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
    e.write_all(bytes).unwrap();
    e.finish().unwrap()
}

fn table() -> Vec<(&'static str, &'static str, Vec<u8>)> {
    let n = W * H;
    let bz: &[(&str, &str)] = &[("BZERO", "32768")];
    let scaled: &[(&str, &str)] = &[("BSCALE", "0.3"), ("BZERO", "10.1")];
    let le16 = || (0..n).flat_map(|i| (level(i) as u16).to_le_bytes()).collect::<Vec<u8>>();
    let le32f = || (0..n).flat_map(|i| f32_value(i).to_le_bytes()).collect::<Vec<u8>>();
    let le32c = || (0..n).flat_map(|i| (level(i) as f32 + 0.3).to_le_bytes()).collect::<Vec<u8>>();
    let le64 = || (0..n).flat_map(|i| ((level(i) as f64 - 1100.0) / 65535.0).to_le_bytes()).collect::<Vec<u8>>();
    let extension = {
        let mut bytes = header(&[("SIMPLE", "T".into()), ("BITPIX", "8".into()), ("NAXIS", "0".into())], 0);
        let mut cards = image_cards(16, 1, bz);
        cards[0] = ("XTENSION", "'IMAGE   '".into());
        bytes.extend(header(&cards, 0));
        bytes.extend(i16s(n));
        pad(bytes)
    };
    // 36 cards a block: 6 cards and END leave 29 comments in the first.
    let blocks = |count: usize| fits(16, 1, bz, 36 * count - 7, &i16s(n));
    let mut truncated = fits(16, 1, bz, 0, &i16s(n));
    truncated.truncate(2880 + n);
    vec![
        ("u8", "fits", fits(8, 1, &[], 0, &u8s(n))),
        ("i16_bzero32768", "fits", fits(16, 1, bz, 0, &i16s(n))),
        ("i16_bzero0", "fits", fits(16, 1, &[("BZERO", "0")], 0, &i16s(n))),
        ("i16_nobzero", "fits", fits(16, 1, &[], 0, &i16s(n))),
        ("i16_bzero100", "fits", fits(16, 1, &[("BZERO", "100")], 0, &i16s(n))),
        ("i16_bscale", "fits", fits(16, 1, &[("BSCALE", "0.5"), ("BZERO", "32768")], 0, &i16s(n))),
        ("i32", "fits", fits(32, 1, &[], 0, &i32s(n))),
        ("f32", "fits", fits(-32, 1, &[], 0, &f32s(n))),
        ("f32_bscale", "fits", fits(-32, 1, scaled, 0, &f32s(n))),
        ("f64_bscale", "fits", fits(-64, 1, scaled, 0, &f64s(n))),
        ("i16_rgb", "fits", fits(16, 3, bz, 0, &i16s(3 * n))),
        ("f32_rgb", "fits", fits(-32, 3, &[], 0, &f32s(3 * n))),
        ("xisf_u8", "xisf", xisf("UInt8", 1, None, false, u8s(n))),
        ("xisf_u16", "xisf", xisf("UInt16", 1, None, false, le16())),
        ("xisf_u16_zlib", "xisf", xisf("UInt16", 1, None, true, le16())),
        ("xisf_u16_rgb", "xisf", xisf("UInt16", 3, None, false, [le16(), le16(), le16()].concat())),
        ("xisf_f32_unit", "xisf", xisf("Float32", 1, Some("0:1"), false, le32f())),
        ("xisf_f32_nobounds", "xisf", xisf("Float32", 1, None, false, le32f())),
        ("xisf_f32_counts", "xisf", xisf("Float32", 1, Some("0:65535"), false, le32c())),
        ("xisf_f32_signed", "xisf", xisf("Float32", 1, Some("-1:1"), false, le32f())),
        ("xisf_f64_unit", "xisf", xisf("Float64", 1, Some("0:1"), false, le64())),
        ("extension", "fits", extension),
        ("blocks64", "fits", blocks(64)),
        ("blocks65", "fits", blocks(65)),
        ("blocks66", "fits", blocks(66)),
        ("truncated", "fits", truncated),
        ("gz_u8", "fits", gzip(&fits(8, 1, &[], 0, &u8s(n)))),
        ("gz_i16_bzero100", "fits", gzip(&fits(16, 1, &[("BZERO", "100")], 0, &i16s(n)))),
    ]
}

/// The bits of a plane, short.
fn bits(data: &[f32]) -> String {
    let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_bits().to_le_bytes()).collect();
    format!("{}x{:016x}", data.len(), xxhash_rust::xxh3::xxh3_64(&bytes))
}

fn read_raw(p: &Path) -> Result<String, String> {
    let (_, pixels) = ImageConverter::read_raw(p).map_err(|e| format!("{e:#}"))?;
    Ok(match pixels {
        PixelData::Uint16(v) => format!("u16 {}", bits(&v.into_iter().map(f32::from).collect::<Vec<_>>())),
        PixelData::Float32(v) => format!("f32 {}", bits(&v)),
    })
}

fn band(p: &Path, dir: &Path) -> Result<String, String> {
    let src = BandSource::open(&[p.to_path_buf()], dir, 1).map_err(|e| e.to_string())?;
    let mut planes = BandPlanes::new(&src);
    let (w, h) = (src.width(), src.height());
    let mut out = vec![0f32; w * h];
    src.read_band(0, h, &mut planes, 1).map_err(|e| e.to_string())?;
    planes.decode_frame_into(0, &mut out);
    let each: Vec<f32> = (0..w * h).map(|i| planes.sample(0, i)).collect();
    assert_eq!(bits(&each), bits(&out), "sample and decode_frame_into");
    src.read_band(1, 2, &mut planes, 1).map_err(|e| e.to_string())?;
    let mut row = vec![0f32; w];
    planes.decode_row_into(1, &mut row);
    assert_eq!(bits(&row), bits(&out[2 * w..3 * w]), "a row of a band");
    Ok(bits(&out))
}

fn plane(p: &Path) -> Result<String, String> {
    let reader = PlaneReader::open(p).map_err(|e| e.to_string())?;
    let mut all = Vec::new();
    for c in 0..reader.channels() {
        all.extend(reader.read_plane(c).map_err(|e| e.to_string())?);
    }
    Ok(bits(&all))
}

fn scale(p: &Path, dir: &Path) -> Result<String, String> {
    let s = frame_scale(p, dir, &AtomicBool::new(false)).map_err(|e| e.to_string())?;
    Ok(format!(
        "full={} reader={} file={:?} counts={} {:?} shift={} ceiling={:?}",
        s.full, s.reader_full, s.file_full, s.counts, s.told, s.shift, s.ceiling
    ))
}

fn calibrated(light: &Path, dark: &Path, dir: &Path) -> Result<String, String> {
    let inputs = LightCalInputs {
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
    };
    let (frame, _) = calibrate_light_compute(&inputs, &AtomicBool::new(false)).map_err(|e| e.to_string())?;
    Ok(bits(&frame.data))
}

fn read_all() -> Vec<String> {
    let dir = tempfile::tempdir().unwrap();
    let dark: PathBuf = dir.path().join("dark.fits");
    let counts: Vec<u8> = (0..W * H).flat_map(|i| ((500 + (i % 7) as i32 - 32768) as i16).to_be_bytes()).collect();
    std::fs::write(&dark, fits(16, 1, &[("BZERO", "32768")], 0, &counts)).unwrap();
    let mut lines = Vec::new();
    for (name, ext, bytes) in table() {
        let p = dir.path().join(format!("{name}.{ext}"));
        std::fs::write(&p, bytes).unwrap();
        let readers: [(&str, Result<String, String>); 5] = [
            ("read_raw", read_raw(&p)),
            ("band", band(&p, dir.path())),
            ("plane", plane(&p)),
            ("scale", scale(&p, dir.path())),
            ("calibrated", calibrated(&p, &dark, dir.path())),
        ];
        for (reader, result) in readers {
            let text = result.unwrap_or_else(|e| format!("refused: {e}"));
            let text = text.replace(p.to_str().unwrap(), "<file>");
            lines.push(format!("{name} {reader}: {text}"));
        }
    }
    lines
}

#[test]
fn every_reader_gives_the_pinned_values() {
    let now = read_all().join("\n");
    if std::env::var_os("READER_PINS_PRINT").is_some() {
        println!("{now}");
    }
    assert_eq!(now, include_str!("reader_pins.txt").trim_end().replace('\r', ""), "a reader's values moved");
}
