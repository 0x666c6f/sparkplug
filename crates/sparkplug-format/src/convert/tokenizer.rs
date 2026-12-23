//! The tokenizer file a checkpoint converts with (WEIGHT_FORMAT.md §8.1), and whether it is the
//! model's.
use serde_json::Value;

use super::inventory::Dims;
use super::safetensors::Checkpoint;
use crate::tekken::Tekken;
use crate::toktab::{IdLayout, TokTab};
use crate::FormatError;

/// Reads the model's tokenizer: the file as it is, and its table.
///
/// The model says which file: `tokenizer.json` for Muse-Glimmer, which has no other; the same under
/// `tokenizer-compat/` for Qwen4 MoE, whose own `tiktoken.model` has no added tokens in it; `tekken.json`
/// for every other model converted here. A plain dense checkpoint with a `tokenizer.json` alone is refused:
/// its artifact would speak Mistral's chat format, with control tokens that vocabulary does not have.
pub fn read(ckpt: &Checkpoint, dims: &Dims, params: &[u8]) -> Result<(Vec<u8>, TokTab), FormatError> {
    let (file, whose) = match (&dims.dense, &dims.qwen4) {
        (Some(d), _) if d.block.is_some() => ("tokenizer.json", "a Muse-Glimmer checkpoint converts with its tokenizer.json"),
        (Some(_), _) => {
            ("tekken.json", "a dense checkpoint converts with its Tekken tokenizer, tekken.json (a tokenizer.json has no tokens for Mistral's chat format)")
        }
        (_, Some(_)) => ("tokenizer-compat/tokenizer.json", "a Qwen4 MoE checkpoint converts with its tokenizer-compat/tokenizer.json"),
        _ => ("tekken.json", ""),
    };
    let json = ckpt.file(file).map_err(|e| if whose.is_empty() { e } else { FormatError::Inventory(format!("{whose}: {e}")) })?;
    let tab = TokTab::from_json(&json)?;
    if let Some(why) = misfit(&tab, dims, params) {
        return Err(FormatError::Inventory(format!("{file} is not this model's tokenizer: {why}")));
    }
    // What a runtime makes of the table when it loads the artifact. A pattern that does not compile and a byte that
    // is no token were found there alone, in an artifact that had verified.
    if let Err(e) = Tekken::from_toktab(tab.clone()) {
        let why = match e {
            FormatError::Invalid(why) => why,
            other => other.to_string(),
        };
        return Err(FormatError::Inventory(format!("{file}: {why}")));
    }
    Ok((json, tab))
}

/// Why `tab` cannot be the tokenizer of the model with these parameters.
///
/// The model needs a row for every token. Tekken's vocabulary is its model's exactly; a `tokenizer.json`
/// leaves out the ids that only round the model's up. And the tokens that begin and end a text for the
/// model must be control tokens: ids taken from the wrong file are pieces of text, and a model that ends
/// its turns with one never stops where it should.
pub fn misfit(tab: &TokTab, dims: &Dims, params: &[u8]) -> Option<String> {
    let size = tab.vocab_size() as u64;
    if size == 0 {
        return Some("it has no tokens".into());
    }
    let fits = match tab.layout {
        IdLayout::SpecialsFirst => size == dims.vocab,
        IdLayout::RegularFirst => size <= dims.vocab,
    };
    if !fits {
        return Some(format!("it has {} + {} tokens, ids up to {}, and the model's vocab_size is {}", tab.n_regular(), tab.n_special(), size - 1, dims.vocab));
    }
    let p: Value = serde_json::from_slice(params).unwrap_or_default();
    let ends = p["eos_token_ids"].as_array().into_iter().flatten().map(|v| ("eos_token_ids", v));
    let mut named = std::iter::once(("bos_token_id", &p["bos_token_id"])).chain(ends).filter_map(|(key, v)| Some((key, v.as_u64()?)));
    let control = |id: u64| tab.specials.iter().any(|s| s.id as u64 == id && s.is_control);
    let (key, id) = named.find(|&(_, id)| !control(id))?;
    Some(format!("the model's {key} {id} is not a control token of it"))
}
