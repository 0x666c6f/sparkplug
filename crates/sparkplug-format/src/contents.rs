//! What an artifact must hold (WEIGHT_FORMAT.md §4.1): the tensors its own parameters and recipe call
//! for, as the converter lays them out, and no others. The engine reads the structure of the model
//! from the tensors it finds, so one that is missing does not fail there: it makes a smaller model.
use std::collections::HashSet;
use std::fmt::Debug;

use sparkplug_core::weights::{MetaKind, TensorDesc, TensorFormat, TensorRole};
use sparkplug_core::RecipeId;

use crate::convert::inventory::{drafter, tensors, Dims, Planned, SecKey};
use crate::convert::vision;
use crate::header::{FLAG_HAS_MTP, FLAG_HAS_Q2_SCREEN, FLAG_HAS_TOKTAB, FLAG_HAS_VISION};
use crate::reader::Artifact;
use crate::FormatError;

/// What [`check`] learned about an artifact that holds what it must.
#[derive(Debug, Clone)]
pub struct Contents {
    pub dims: Dims,
    /// Tensors of roles this build does not know. A reader ignores them (§3.1).
    pub unknown: Vec<String>,
}

/// The converter's rules on its sources, applied to what an artifact holds: what is a source mismatch
/// there (exit 7) is an invalid artifact here (exit 3).
pub(crate) fn own(e: FormatError) -> FormatError {
    match e {
        FormatError::Inventory(m) => FormatError::Invalid(m),
        e => e,
    }
}

/// Compares the tensor table with the inventory that `params` (`META_PARAMS`), the recipe and the
/// header flags call for, in both directions. Reads no payload.
pub fn check(art: &Artifact, params: &[u8]) -> Result<Contents, FormatError> {
    let dims = Dims::from_params(params).map_err(own)?;
    if dims.arch != art.arch() {
        return invalid(format!("the header names architecture {} and META_PARAMS {}", art.arch().name(), dims.arch.name()));
    }
    let recipe = art.recipe();
    if RecipeId::from_name(recipe.name()) != Some(recipe) {
        return invalid(format!("unknown recipe {}", recipe.0));
    }

    // Two pairs are the converter's to leave out: the draft head and its shortlist (no
    // `--shortlist`), and the Q2 screen (`--no-q2-screen`). Half a pair is a missing tensor.
    let held = |role: TensorRole, layer: u16| art.find(role, Some(layer));
    let ml = dims.mtp_layer();
    let shortlist = held(TensorRole::MtpShortlistIds, ml).or(held(TensorRole::MtpDraftHead, ml)).map(|t| t.shape[0] as u64);
    let mut planned = tensors(&dims, recipe, shortlist, None).map_err(own)?;
    let is_screen = |p: &Planned| matches!(p.role, TensorRole::HeadQ2Codes | TensorRole::HeadQ2Params);
    let screen = planned.iter().any(|p| is_screen(p) && held(p.role, p.layer).is_some());
    planned.retain(|p| screen || !is_screen(p));
    // Another pair is a graft's to add: an EAGLE-3 drafter replaces the MTP block's tensors in place and
    // brings its fusion of three taps and the list of them (ADR-013 §2.4).
    let fusion = held(TensorRole::MtpFc3Tap, ml);
    if dims.is_hybrid() && dims.has_mtp && fusion.or(held(TensorRole::MtpTaps, ml)).is_some() {
        planned.extend(drafter(&dims, fusion.and_then(|t| t.format())).map_err(own)?);
    }

    // The image encoder is a section to leave out or to have whole.
    if art.tensors.iter().any(|t| t.role().is_some_and(TensorRole::is_vision)) {
        planned.extend(vision::wanted(params, None).map_err(own)?);
    }

    let mut missing = Vec::new();
    for p in &planned {
        match held(p.role, p.layer) {
            None => missing.push(p.name.as_str()),
            Some(t) => {
                if let Some(d) = difference(art, t, p) {
                    return invalid(format!("{}: {d}", p.name));
                }
            }
        }
    }
    if !missing.is_empty() {
        let more = if missing.len() > 4 { format!(" and {} more", missing.len() - 4) } else { String::new() };
        return invalid(format!("tensors missing: {}{more}", missing[..missing.len().min(4)].join(", ")));
    }

    let expected: HashSet<(u16, u16)> = planned.iter().map(|p| (p.role as u16, p.layer)).collect();
    let mut unknown = Vec::new();
    for t in &art.tensors {
        match t.role() {
            None => unknown.push(t.name.clone()),
            Some(r) if !expected.contains(&(t.role, t.layer)) => {
                return invalid(format!("{}: META_PARAMS and the recipe call for no {r:?} in layer {}", t.name, t.layer));
            }
            Some(_) => {}
        }
    }

    // A flag is all that is left of a pair that was dropped whole.
    let flags = [
        ("HAS_MTP", FLAG_HAS_MTP, planned.iter().any(|p| p.section == SecKey::Mtp)),
        ("HAS_Q2_SCREEN", FLAG_HAS_Q2_SCREEN, planned.iter().any(is_screen)),
        ("HAS_TOKTAB", FLAG_HAS_TOKTAB, art.meta_section(MetaKind::TokTab).is_some()),
        ("HAS_VISION", FLAG_HAS_VISION, planned.iter().any(|p| p.section == SecKey::Vision)),
    ];
    for (name, bit, content) in flags {
        if (art.header.flags & bit != 0) != content {
            return invalid(format!("the header flag {name} is {}, the content says {}", u8::from(!content), u8::from(content)));
        }
    }
    Ok(Contents { dims, unknown })
}

fn invalid<T>(m: String) -> Result<T, FormatError> {
    Err(FormatError::Invalid(m))
}

/// The first field in which a stored tensor is not the planned one. The plan does not cover the
/// offset, the CRC32C and the `LOSSLESS_FROM_SOURCE` flag.
fn difference(art: &Artifact, t: &TensorDesc, p: &Planned) -> Option<String> {
    fn field<T: PartialEq + Debug>(what: &str, stored: T, planned: T) -> Option<String> {
        (stored != planned).then(|| format!("{what} is {stored:?}, not {planned:?}"))
    }
    let s = &art.sections[t.section_index as usize];
    let (kind, index) = p.section.kind_and_index();
    // The one scale of an n-gram table comes from the checkpoint; the reader has seen that it is one.
    let aux = if p.format == TensorFormat::RawE4M3 { t.aux } else { p.aux };
    field("name", t.name.as_str(), p.name.as_str())
        .or_else(|| field("format", t.format, p.format as u16))
        .or_else(|| field("shape", t.dims(), &p.shape))
        .or_else(|| field("section (kind, index)", (s.kind, s.index), (kind as u32, index)))
        .or_else(|| field("size in bytes", t.bytes, p.bytes))
        .or_else(|| field("stride", t.stride_bytes, p.stride))
        .or_else(|| field("sub-offsets", t.sub_offsets, p.sub_offsets))
        .or_else(|| field("group", t.group, p.group))
        .or_else(|| field("tile height", t.tile_rows, p.tile_rows))
        .or_else(|| field("aux", t.aux, aux))
}
