//! A Hugging Face `tokenizer.json` as a [`TokTab`] (WEIGHT_FORMAT.md §5.3).
//!
//! One family of these files is read: byte-level BPE behind a split pattern, which is what
//! Muse-Glimmer-1.5-30B and Qwen4-35B-A3B ship. The table has no place for anything else that would
//! change an id — a normalizer, an unknown token, a merge order of its own — so every setting of the
//! file is either one of those the runtime implements or refused by name.
//!
//! **Merging by rank.** The file lists pairs of tokens to merge, first pair first, and `tokenizers`
//! merges only those. The runtime ([`Tekken`](crate::Tekken)) knows no list: it merges the
//! neighbours that join to the token of the lowest id, as tiktoken does. The two agree on every text if
//!
//! 1. the list is in the order of the ids it makes, and
//! 2. merging the bytes of a token by rank, one token after the other, either gets stuck at three
//!    parts or more, or passes through two parts that are a listed pair.
//!
//! Take two neighbours, at any moment of merging any text, that join to a token `t`. No merge has
//! crossed their outer boundaries, for merges are never undone; and which merge comes next between two
//! boundaries depends on nothing outside them. So they are the two parts that the bytes of `t` alone
//! pass through, and by 2 the pair is on the list. The two rules therefore see the same candidates, by
//! 1 in the same order, and make the same merge; and so on to the end.
//!
//! [`read`] checks both for every token. A file that fails is not converted: its merges would have to be
//! stored, and no model wanted here needs them. Nothing is lost by asking for 2, since the bytes of a
//! token that fails it are a text, or the start of one, on which the rules differ; a list that fails 1
//! may still give the same tokens, and is refused all the same.
use std::collections::{HashMap, HashSet};

use serde::de::IgnoredAny;
use serde::Deserialize;
use serde_json::Value;

use crate::tekken::{merge, Parts};
use crate::toktab::{IdLayout, Special, TokTab, SPECIAL_TEXT_MAX, TOKEN_ID_MAX};
use crate::FormatError;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct File {
    #[serde(rename = "version")]
    _version: Option<IgnoredAny>,
    /// `transformers` sets these two anew for every call; they are no part of what a text's ids are.
    #[serde(rename = "truncation")]
    _truncation: Option<IgnoredAny>,
    #[serde(rename = "padding")]
    _padding: Option<IgnoredAny>,
    #[serde(default)]
    added_tokens: Vec<AddedToken>,
    #[serde(default)]
    normalizer: Value,
    #[serde(default)]
    pre_tokenizer: Value,
    #[serde(default)]
    post_processor: Value,
    #[serde(default)]
    decoder: Value,
    model: Model,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct AddedToken {
    id: u32,
    content: String,
    #[serde(default)]
    single_word: bool,
    #[serde(default)]
    lstrip: bool,
    #[serde(default)]
    rstrip: bool,
    /// Whether the token is looked for in the normalized text: the same text, without a normalizer.
    #[serde(default, rename = "normalized")]
    _normalized: bool,
    #[serde(default)]
    special: bool,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Model {
    #[serde(rename = "type")]
    _type: Option<IgnoredAny>,
    dropout: Option<f64>,
    unk_token: Option<String>,
    continuing_subword_prefix: Option<String>,
    end_of_word_suffix: Option<String>,
    /// Joins neighbouring unknown tokens; there are none.
    #[serde(default, rename = "fuse_unk")]
    _fuse_unk: bool,
    #[serde(default)]
    byte_fallback: bool,
    /// A piece that is a token is that token, however its bytes would merge.
    #[serde(default)]
    ignore_merges: bool,
    vocab: HashMap<String, u32>,
    merges: Vec<Pair>,
}

/// A merge, in either of the two spellings: `["a", "b"]` or `"a b"`.
#[derive(Deserialize)]
#[serde(untagged)]
enum Pair {
    Tokens(String, String),
    Line(String),
}

fn refuse<T>(why: impl std::fmt::Display) -> Result<T, FormatError> {
    Err(FormatError::Inventory(format!("tokenizer.json: {why}")))
}

/// The byte each character of a byte-level token stands for: GPT-2's `bytes_to_unicode`, backwards.
/// Printable Latin-1 stands for itself, the other bytes for the characters from U+0100 on.
fn alphabet() -> HashMap<char, u8> {
    let itself = |b: u8| matches!(b, 0x21..=0x7E | 0xA1..=0xAC | 0xAE..=0xFF);
    let others = (0..=255u8).filter(|&b| !itself(b)).zip(0x100u32..).map(|(b, c)| (char::from_u32(c).expect("below U+0144"), b));
    (0..=255u8).filter(|&b| itself(b)).map(|b| (char::from(b), b)).chain(others).collect()
}

/// Reads a `tokenizer.json`.
pub fn read(json: &[u8]) -> Result<TokTab, FormatError> {
    // The kind of model first: another kind has other fields, and would be refused for one of them.
    #[derive(Deserialize)]
    struct Kind {
        model: KindOfModel,
    }
    #[derive(Deserialize)]
    struct KindOfModel {
        r#type: Option<String>,
    }
    let malformed = |e: serde_json::Error| FormatError::Inventory(format!("tokenizer.json: {e}"));
    let kind: Kind = serde_json::from_slice(json).map_err(malformed)?;
    if let Some(t) = kind.model.r#type.filter(|t| t != "BPE") {
        return refuse(format!("a {t} model (byte-level BPE is what is read)"));
    }
    let file: File = serde_json::from_slice(json).map_err(malformed)?;

    if !file.normalizer.is_null() {
        return refuse(format!("a normalizer, {}: the runtime splits a text as it is", brief(&file.normalizer)));
    }
    let pattern = split_pattern(&file.pre_tokenizer)?;
    check_post_processor(&file.post_processor)?;
    if file.decoder["type"] != "ByteLevel" {
        return refuse(format!("the decoder is {} (ByteLevel is what is read)", brief(&file.decoder)));
    }
    let m = &file.model;
    let unsupported = [
        ("dropout", m.dropout.filter(|p| *p != 0.0).map(|p| p.to_string())),
        ("unk_token", m.unk_token.clone()),
        ("continuing_subword_prefix", m.continuing_subword_prefix.clone().filter(|s| !s.is_empty())),
        ("end_of_word_suffix", m.end_of_word_suffix.clone().filter(|s| !s.is_empty())),
        ("byte_fallback", m.byte_fallback.then(|| "true".into())),
    ];
    if let Some((name, value)) = unsupported.into_iter().find_map(|(n, v)| v.map(|v| (n, v))) {
        return refuse(format!("model.{name} is {value:?}, which the runtime does not implement"));
    }

    let specials = specials(&file.added_tokens)?;
    let regular = regular_tokens(&m.vocab, &specials)?;
    if let Some(s) = specials.first().filter(|s| (s.id as usize) < regular.len()) {
        return refuse(format!("the added token {:?} has the id {} of a regular token", s.text, s.id));
    }
    check_merges(&regular, &m.merges, m.ignore_merges)?;

    let mut tab = TokTab { layout: IdLayout::RegularFirst, offsets: vec![0], bytes: Vec::new(), specials, pattern };
    for t in &regular {
        tab.bytes.extend_from_slice(t);
        tab.offsets.push(tab.bytes.len() as u32);
    }
    Ok(tab)
}

/// A part of the file, short enough for a message.
fn brief(v: &Value) -> String {
    let text = v["type"].as_str().map_or_else(|| v.to_string(), str::to_string);
    match text.char_indices().nth(80) {
        Some((at, _)) => format!("{}…", &text[..at]),
        None => text,
    }
}

/// Refuses an object with a key besides `known`, or with another value for a key of `fixed`. A key
/// that is missing has the value `fixed` gives it.
fn settings(v: &Value, what: &str, known: &[&str], fixed: &[(&str, Value)]) -> Result<(), FormatError> {
    let Some(o) = v.as_object() else { return refuse(format!("{what} is {}", brief(v))) };
    if let Some(k) = o.keys().find(|k| !known.contains(&k.as_str()) && fixed.iter().all(|(f, _)| f != k)) {
        return refuse(format!("{what} has a setting that is not known here, `{k}`"));
    }
    match fixed.iter().find(|(k, want)| o.get(*k).is_some_and(|got| got != want)) {
        Some((k, want)) => refuse(format!("{what} has {k} {} ({want} is what the runtime implements)", brief(&o[*k]))),
        None => Ok(()),
    }
}

/// The pattern of `[Split(pattern), ByteLevel]`: every match is a piece, its bytes merged alone.
fn split_pattern(v: &Value) -> Result<String, FormatError> {
    let steps = match v["type"].as_str() {
        Some("Sequence") => v["pretokenizers"].as_array().map_or(&[][..], |a| a),
        _ => std::slice::from_ref(v),
    };
    let [split, bytes] = steps else {
        return refuse(format!("{} pre-tokenizers (a Split by a pattern, then ByteLevel, is what is read)", steps.len()));
    };
    if split["type"] != "Split" || bytes["type"] != "ByteLevel" {
        return refuse(format!("the pre-tokenizers are {} and {} (Split and ByteLevel are what is read)", brief(split), brief(bytes)));
    }
    settings(split, "the Split pre-tokenizer", &["type", "pattern"], &[("behavior", "Isolated".into()), ("invert", false.into())])?;
    // `trim_offsets` moves the offsets a token is reported at. `use_regex` would split again, by GPT-2's
    // pattern, and is on where it is missing.
    settings(bytes, "the ByteLevel pre-tokenizer", &["type", "trim_offsets"], &[("add_prefix_space", false.into()), ("use_regex", false.into())])?;
    for k in ["add_prefix_space", "use_regex"] {
        if bytes.get(k).is_none() {
            return refuse(format!("the ByteLevel pre-tokenizer does not say {k}, which is true by default"));
        }
    }
    let Some(pattern) = split["pattern"]["Regex"].as_str() else {
        return refuse(format!("the Split pre-tokenizer has the pattern {} (a Regex is what is read)", split["pattern"]));
    };
    if let Err(e) = fancy_regex::Regex::new(pattern) {
        return refuse(format!("the split pattern does not compile: {e}"));
    }
    Ok(pattern.to_string())
}

/// What is added around a text is the chat template's to say, or the caller's, not the table's; so the
/// post-processor is only checked to be one of the kinds that add tokens and do nothing to the text's own.
fn check_post_processor(v: &Value) -> Result<(), FormatError> {
    match v["type"].as_str() {
        None if v.is_null() => Ok(()),
        Some("ByteLevel" | "TemplateProcessing") => Ok(()),
        Some("Sequence") => v["processors"].as_array().into_iter().flatten().try_for_each(check_post_processor),
        _ => refuse(format!("the post-processor is {} (ByteLevel and TemplateProcessing are what is read)", brief(v))),
    }
}

/// The added tokens, by id.
fn specials(added: &[AddedToken]) -> Result<Vec<Special>, FormatError> {
    let mut seen = HashSet::new();
    let mut list = Vec::with_capacity(added.len());
    for a in added {
        let name = &a.content;
        // They say how the token takes the blanks around it out of a text it is found in. A prompt is put
        // together from ids and texts here, and nothing looks for tokens in a text.
        if let Some((k, _)) = [("single_word", a.single_word), ("lstrip", a.lstrip), ("rstrip", a.rstrip)].into_iter().find(|(_, on)| *on) {
            return refuse(format!("the added token {name:?} has {k}, which the runtime does not implement"));
        }
        if name.is_empty() || name.len() > SPECIAL_TEXT_MAX {
            return refuse(format!("the added token {name:?} is {} bytes long (1 to {SPECIAL_TEXT_MAX})", name.len()));
        }
        if !seen.insert(name) {
            return refuse(format!("the added token {name:?} is there twice"));
        }
        if a.id > TOKEN_ID_MAX {
            return refuse(format!("the added token {name:?} has the id {}, and {TOKEN_ID_MAX} is the highest a token may have", a.id));
        }
        list.push(Special { id: a.id, is_control: a.special, is_text: !a.special, text: name.clone() });
    }
    list.sort_by_key(|s| s.id);
    match list.windows(2).find(|w| w[0].id == w[1].id) {
        Some(w) => refuse(format!("the added tokens {:?} and {:?} have the same id, {}", w[0].text, w[1].text, w[0].id)),
        None => Ok(list),
    }
}

/// The bytes of the regular tokens, by id. An added token may be in the vocabulary too.
fn regular_tokens(vocab: &HashMap<String, u32>, specials: &[Special]) -> Result<Vec<Vec<u8>>, FormatError> {
    let bytes = alphabet();
    let added: HashMap<&str, u32> = specials.iter().map(|s| (s.text.as_str(), s.id)).collect();
    let mut by_id: Vec<(u32, &str)> = vocab.iter().map(|(t, &id)| (id, t.as_str())).collect();
    by_id.sort_unstable();
    let mut regular = Vec::with_capacity(by_id.len());
    for (id, text) in by_id {
        match added.get(text) {
            Some(&a) if a == id => continue,
            Some(a) => return refuse(format!("{text:?} has the id {id} in the vocabulary and {a} as an added token")),
            None => {}
        }
        if id as usize != regular.len() {
            return refuse(format!("the regular tokens' ids are not 0, 1, 2 and so on: {text:?} has {id} and comes after {} others", regular.len()));
        }
        match text.chars().map(|c| bytes.get(&c).copied()).collect::<Option<Vec<u8>>>().filter(|t| !t.is_empty()) {
            Some(token) => regular.push(token),
            None => return refuse(format!("the token {text:?} (id {id}) is not written in the byte-level alphabet")),
        }
    }
    let single: HashSet<u8> = regular.iter().filter(|t: &&Vec<u8>| t.len() == 1).map(|t| t[0]).collect();
    match (0..=255u8).find(|b| !single.contains(b)) {
        Some(b) => refuse(format!("no token for the byte {b:#04x}")),
        None => Ok(regular),
    }
}

/// Checks that merging by rank is what the file's list of merges does (see the module's text).
fn check_merges(regular: &[Vec<u8>], merges: &[Pair], ignore_merges: bool) -> Result<(), FormatError> {
    let ranks: HashMap<&[u8], u32> = regular.iter().zip(0u32..).map(|(t, r)| (t.as_slice(), r)).collect();
    let show = |t: &[u8]| format!("{:?}", String::from_utf8_lossy(t));
    let alphabet = alphabet();
    let token = |text: &str| text.chars().map(|c| alphabet.get(&c).copied()).collect::<Option<Vec<u8>>>().filter(|t| ranks.contains_key(t.as_slice()));
    // The bytes of the merged token, and where the pair divides them.
    let mut listed: HashSet<(u32, usize)> = HashSet::with_capacity(merges.len());
    let mut last = 0;
    for (i, m) in merges.iter().enumerate() {
        let (a, b) = match m {
            Pair::Tokens(a, b) => (a.as_str(), b.as_str()),
            Pair::Line(l) => l.split_once(' ').unwrap_or((l, "")),
        };
        let (Some(left), Some(right)) = (token(a), token(b)) else {
            return refuse(format!("merge {i}, {a:?} with {b:?}, is not of two regular tokens"));
        };
        let joined = [left.as_slice(), &right].concat();
        let Some(&id) = ranks.get(joined.as_slice()) else {
            return refuse(format!("merge {i}, {a:?} with {b:?}, does not make a regular token"));
        };
        if id < last {
            return refuse(format!("merge {i} makes token {id} after token {last}: the merges are not in the order of the ids, by which the runtime merges"));
        }
        last = id;
        listed.insert((id, left.len()));
    }
    let mut memory = Parts::default();
    for (t, id) in regular.iter().zip(0u32..).filter(|(t, _)| t.len() > 1) {
        let bounds = merge(t, |b| ranks.get(b).copied(), 2, &mut memory);
        match bounds[..] {
            [_, at, _] if !listed.contains(&(id, at)) => {
                return refuse(format!(
                    "the runtime would merge {} and {} to token {id}, and the file does not list that merge",
                    show(&t[..at]),
                    show(&t[at..])
                ));
            }
            [_, _, _] => {}
            // A piece of its own is this token all the same, unless the file goes by the merges alone.
            _ if ignore_merges => {}
            _ => return refuse(format!("no merges make token {id}, {}, and `ignore_merges` is off: the runtime would encode a piece as it", show(t))),
        }
    }
    Ok(())
}
