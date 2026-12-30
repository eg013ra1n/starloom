//! Lights saved as whole numbers, at the door of the stages: a frame another program calibrated and wrote in 8, 16 or 32
//! bits is brought to 0 to 1 once, by `measure`, into a 32-bit float copy that every later step reads.
//!
//! The steps after `calibrate` read values from 0 to 1: local normalization leaves out what stands above 0.85 of full
//! scale, and the master's star figures and SNR gain are read on that scale. None of them converts a unit. The scale is
//! told by the rule `calibrate` reads a raw light by ([`ScaleFeed`]: the file's integer container, and for 32 bits
//! whether it holds 16-bit counts), and the copy's cards state it as a calibrated light's do (`SLM_CSCL`, `SLM_GAIN`,
//! `SLM_CEIL`). A frame whose header does not tell its scale is refused before any pixel is read.

use std::path::{Path, PathBuf};

use anyhow::{anyhow, Context, Result};
use astroimage::stored::SampleKind;

use crate::calibration_library::flat_cards::SLM_CSCL;
use crate::calibration_library::light_cal::{scale_cards, CEILING_CARD, GAIN_CARD};
use crate::fits_writer::{write_fits_f32, Card, CardValue};
use crate::integration::banded::ScaleFeed;
use crate::integration::plane_reader::PlaneReader;
use crate::pipeline::calibrate::{encode_ident, file_name_of};
use crate::pipeline::cards::{common_cards, SLM_CSRN};
use crate::pipeline::drizzle::mosaic_of;
use crate::pipeline::measure::is_debayered;
use crate::pipeline::register::{header_cards, is_foreign_stamp, is_structural};

/// The folder of the float copies, under the working folder.
pub const FLOAT_DIR: &str = "float";

/// The folder of the float copies: `<work>/float`.
pub fn float_dir(work_dir: &Path) -> PathBuf {
    work_dir.join(FLOAT_DIR)
}

/// The `BSCALE` of a file of whole numbers; `None` for a float file.
fn whole_numbers(kind: SampleKind) -> Option<f64> {
    match kind {
        SampleKind::U8 { bscale, .. } | SampleKind::I16Be { bscale, .. } => Some(f64::from(bscale)),
        SampleKind::I32Be { bscale, .. } => Some(bscale),
        SampleKind::F32Be { .. } | SampleKind::F64Be { .. } | SampleKind::F32Le => None,
    }
}

/// Whether `frame`, open in `reader`, holds whole numbers and needs a float copy. Refused, from the headers: a frame
/// whose `BSCALE` makes its numbers something else than its container's, and one `calibrate` debayered that was saved
/// again as whole numbers, itself or its mosaic (its stars are measured on the mosaic beside it, which a copy leaves
/// behind).
pub(crate) fn needs_a_copy(frame: &Path, reader: &PlaneReader) -> Result<bool> {
    let bscale = whole_numbers(reader.kind());
    if let Some(b) = bscale.filter(|b| *b != 1.0) {
        refuse!(
            "{}: its whole numbers are scaled by BSCALE = {b}, so its header does not say which one is full brightness; \
             save it as 32-bit float from 0 to 1 and give that file to measure",
            frame.display()
        );
    }
    if reader.channels() > 1 && is_debayered(frame) {
        let mosaic = mosaic_of(frame).filter(|m| m.is_file()).and_then(|m| PlaneReader::open(&m).ok());
        if bscale.is_some() || mosaic.is_some_and(|m| whole_numbers(m.kind()).is_some()) {
            refuse!(
                "{}: `starloom calibrate` debayered this frame, and it or its mosaic was saved again as whole numbers; \
                 give measure the files calibrate wrote, or run `starloom calibrate` again",
                frame.display()
            );
        }
    }
    Ok(bscale.is_some())
}

/// Writes `source`, a frame of whole numbers, to `dest` as 32-bit float from 0 to 1, with its own cards and the ones that
/// state the scale. Returns the number of the file that stands for 1.0.
pub(crate) fn write_float_copy(source: &Path, dest: &Path, cfg_hash: &str) -> Result<f64> {
    let reader = PlaneReader::open(source)?;
    let (w, h, channels) = (reader.width(), reader.height(), reader.channels());
    let mut feed = ScaleFeed::open(source)?;
    let mut data = vec![0f32; w * h * channels];
    for (plane, out) in data.chunks_exact_mut(w * h).enumerate() {
        reader.read_rows(plane, 0, h, out)?;
        feed.push(plane * w * h, out);
    }
    let scale = feed.finish().map_err(|why| anyhow!("{}: {why}", source.display()))?;
    for v in &mut data {
        *v = (f64::from(*v) / scale.full) as f32;
    }

    let own = header_cards(source)?;
    let number = |keyword: &str| {
        own.iter().find(|c| c.keyword == keyword).and_then(|c| match c.value {
            Some(CardValue::Real(v)) => Some(v),
            Some(CardValue::Integer(v)) => Some(v as f64),
            _ => None,
        })
    };
    // The unit goes with the numbers it described.
    let mut cards: Vec<Card> = own
        .iter()
        .filter(|c| !is_structural(&c.keyword) && !is_foreign_stamp(&c.keyword) && c.keyword != "BUNIT")
        .cloned()
        .collect();
    cards.extend(common_cards(cfg_hash)?);
    if !own.iter().any(|c| c.keyword == SLM_CSRN) {
        cards.push(Card::new(SLM_CSRN, CardValue::Str(encode_ident(&file_name_of(source))))?);
    }
    // A light of `calibrate` saved again states its scale already, per 1.0 of the float file it was.
    let gain = if number(SLM_CSCL).is_some() || number(GAIN_CARD).is_some() {
        None
    } else {
        cards.push(Card::new(SLM_CSCL, CardValue::Real(scale.full))?.with_comment("numeric-scale divisor applied"));
        number("EGAIN").map(|egain| egain * scale.gain_factor())
    };
    let ceiling = number(CEILING_CARD).or_else(|| scale.stated_ceiling().map(|c| c / scale.full));
    cards.extend(scale_cards(gain, ceiling)?);

    if let Some(parent) = dest.parent() {
        std::fs::create_dir_all(parent).with_context(|| format!("cannot create {}", parent.display()))?;
    }
    write_fits_f32(dest, w, h, channels, &data, &cards).with_context(|| format!("cannot write {}", dest.display()))?;
    tracing::debug!(path = %source.display(), full = scale.full, "whole-number light brought to 0 to 1");
    Ok(scale.full)
}
