//! `META_TOKTAB` (§5.3): the tokenizer pre-parsed once by the converter, from a `tekken.json` or a
//! Hugging Face `tokenizer.json` ([`crate::tokenizer_json`]).
use std::collections::HashMap;

use base64::Engine as _;
use serde::de::IgnoredAny;
use serde::Deserialize;

use crate::checksum::crc32c;
use crate::{tokenizer_json, FormatError};

pub const MAGIC: [u8; 8] = *b"SPTOKTAB";
pub const HEADER_BYTES: usize = 64;
pub const SPECIAL_RECORD_BYTES: usize = 64;
pub const SPECIAL_TEXT_MAX: usize = 56;
/// The highest id a token may have: [`TokTab::vocab_size`] is one more, and has to be a `u32` too.
pub const TOKEN_ID_MAX: u32 = u32::MAX - 1;

/// Where the special tokens have their ids: the one thing the two versions of the table differ in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IdLayout {
    /// `tekken.json`'s (version 1): the special tokens have the ids from 0 on, the regular token of
    /// rank `r` has `n_special + r`.
    SpecialsFirst,
    /// `tokenizer.json`'s (version 2): the regular token of rank `r` has the id `r`, each special
    /// token one of its own above them all. Ids may be left without a token.
    RegularFirst,
}

impl IdLayout {
    /// The version of a table with these ids.
    pub fn version(self) -> u32 {
        match self {
            IdLayout::SpecialsFirst => 1,
            IdLayout::RegularFirst => 2,
        }
    }

    fn of_version(v: u32) -> Option<IdLayout> {
        [IdLayout::SpecialsFirst, IdLayout::RegularFirst].into_iter().find(|l| l.version() == v)
    }
}

/// A token that encoding a text never makes: only a chat template puts one into a prompt.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Special {
    pub id: u32,
    pub is_control: bool,
    /// Decodes to its text, as a regular token does (`special: false` in a `tokenizer.json`). The
    /// others decode to nothing, Tekken's `[THINK]` too, which that file does not call a control token.
    pub is_text: bool,
    pub text: String,
}

/// Regular tokens by rank, the special tokens by id, and the split pattern.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TokTab {
    pub layout: IdLayout,
    /// Prefix offsets into `bytes`, `n_regular + 1` entries.
    pub offsets: Vec<u32>,
    pub bytes: Vec<u8>,
    pub specials: Vec<Special>,
    pub pattern: String,
}

#[derive(Deserialize)]
struct TekkenJson {
    config: TekkenConfig,
    vocab: Vec<TekkenVocab>,
    special_tokens: Vec<TekkenSpecial>,
}

#[derive(Deserialize)]
struct TekkenConfig {
    pattern: String,
    default_vocab_size: u32,
    default_num_special_tokens: u32,
}

#[derive(Deserialize)]
struct TekkenVocab {
    rank: u32,
    token_bytes: String,
}

#[derive(Deserialize)]
struct TekkenSpecial {
    rank: u32,
    token_str: String,
    is_control: bool,
}

fn u32_at(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes(b[o..o + 4].try_into().unwrap())
}
fn u64_at(b: &[u8], o: usize) -> u64 {
    u64::from_le_bytes(b[o..o + 8].try_into().unwrap())
}

impl TokTab {
    pub fn n_regular(&self) -> u32 {
        (self.offsets.len() - 1) as u32
    }

    pub fn n_special(&self) -> u32 {
        self.specials.len() as u32
    }

    /// The id of the regular token of rank 0.
    pub fn first_regular(&self) -> u32 {
        match self.layout {
            IdLayout::SpecialsFirst => self.n_special(),
            IdLayout::RegularFirst => 0,
        }
    }

    /// One more than the highest id of a token. A model's vocabulary may be larger. No table that was read
    /// has an id above [`TOKEN_ID_MAX`]; for one that was put together with such an id, this is `u32::MAX`.
    pub fn vocab_size(&self) -> u32 {
        let regular = self.first_regular().saturating_add(self.n_regular());
        self.specials.last().map_or(regular, |s| regular.max(s.id.saturating_add(1)))
    }

    /// The table of a tokenizer file, whichever of the two it is: a `tekken.json` has a `config`, a
    /// `tokenizer.json` has a `model`.
    pub fn from_json(json: &[u8]) -> Result<TokTab, FormatError> {
        #[derive(Deserialize)]
        struct Kind {
            config: Option<IgnoredAny>,
            model: Option<IgnoredAny>,
        }
        let k: Kind = serde_json::from_slice(json).map_err(|e| FormatError::Inventory(format!("the tokenizer file: {e}")))?;
        match (k.config, k.model) {
            (Some(_), None) => TokTab::from_tekken_json(json),
            (None, Some(_)) => tokenizer_json::read(json),
            _ => Err(FormatError::Inventory("the tokenizer file is neither a tekken.json nor a tokenizer.json".into())),
        }
    }

    /// The bytes of the regular token of rank `r`.
    pub fn token(&self, rank: u32) -> &[u8] {
        &self.bytes[self.offsets[rank as usize] as usize..self.offsets[rank as usize + 1] as usize]
    }

    pub fn max_token_bytes(&self) -> u32 {
        self.offsets.windows(2).map(|w| w[1] - w[0]).max().unwrap_or(0)
    }

    /// Parses `tekken.json`: the first `default_vocab_size − default_num_special_tokens` vocab
    /// entries are the regular tokens (mistral_common truncates the vocabulary the same way). Two tokens that are
    /// the same are refused: an encoder has to take one of the two ids, and the model was trained with the other.
    pub fn from_tekken_json(json: &[u8]) -> Result<TokTab, FormatError> {
        let tk: TekkenJson = serde_json::from_slice(json).map_err(|e| FormatError::Inventory(format!("tekken.json: {e}")))?;
        let cfg = &tk.config;
        if tk.special_tokens.len() as u32 != cfg.default_num_special_tokens {
            return Err(FormatError::Inventory(format!(
                "tekken.json: {} special tokens listed, config says {}",
                tk.special_tokens.len(),
                cfg.default_num_special_tokens
            )));
        }
        let n_regular = cfg
            .default_vocab_size
            .checked_sub(cfg.default_num_special_tokens)
            .filter(|&n| n as usize <= tk.vocab.len())
            .ok_or_else(|| FormatError::Inventory("tekken.json: vocabulary smaller than default_vocab_size".into()))?;
        let mut offsets = Vec::with_capacity(n_regular as usize + 1);
        let mut bytes = Vec::new();
        offsets.push(0u32);
        let mut ranks: HashMap<Vec<u8>, usize> = HashMap::with_capacity(n_regular as usize);
        let b64 = base64::engine::general_purpose::STANDARD;
        for (i, v) in tk.vocab.iter().take(n_regular as usize).enumerate() {
            if v.rank as usize != i {
                return Err(FormatError::Inventory(format!("tekken.json: vocab entry {i} has rank {}", v.rank)));
            }
            let tb = b64.decode(&v.token_bytes).map_err(|e| FormatError::Inventory(format!("tekken.json: vocab {i}: {e}")))?;
            bytes.extend_from_slice(&tb);
            offsets.push(u32::try_from(bytes.len()).map_err(|_| FormatError::Inventory("tekken.json: 4 GB of tokens".into()))?);
            if let Some(first) = ranks.insert(tb, i) {
                return Err(FormatError::Inventory(format!("tekken.json: vocab entries {first} and {i} are the same token")));
            }
        }
        let mut specials = Vec::with_capacity(tk.special_tokens.len());
        for (i, s) in tk.special_tokens.iter().enumerate() {
            if s.rank as usize != i {
                return Err(FormatError::Inventory(format!("tekken.json: special token {i} has rank {}", s.rank)));
            }
            if s.token_str.len() > SPECIAL_TEXT_MAX {
                return Err(FormatError::Inventory(format!("tekken.json: special token {i} longer than {SPECIAL_TEXT_MAX} bytes")));
            }
            if let Some(first) = tk.special_tokens[..i].iter().position(|t| t.token_str == s.token_str) {
                return Err(FormatError::Inventory(format!("tekken.json: special tokens {first} and {i} are both {:?}", s.token_str)));
            }
            specials.push(Special { id: s.rank, is_control: s.is_control, is_text: false, text: s.token_str.clone() });
        }
        Ok(TokTab { layout: IdLayout::SpecialsFirst, offsets, bytes, specials, pattern: tk.config.pattern })
    }

    /// `64 + 4·(n_regular + 1) + Σ token bytes + 64·n_special + pattern bytes`.
    pub fn encoded_len(&self) -> usize {
        HEADER_BYTES + 4 * self.offsets.len() + self.bytes.len() + SPECIAL_RECORD_BYTES * self.specials.len() + self.pattern.len()
    }

    pub fn encode(&self) -> Vec<u8> {
        let offsets_off = HEADER_BYTES;
        let bytes_off = offsets_off + 4 * self.offsets.len();
        let specials_off = bytes_off + self.bytes.len();
        let pattern_off = specials_off + SPECIAL_RECORD_BYTES * self.specials.len();
        let mut b = vec![0u8; self.encoded_len()];
        b[0..8].copy_from_slice(&MAGIC);
        b[8..12].copy_from_slice(&self.layout.version().to_le_bytes());
        b[12..16].copy_from_slice(&self.n_regular().to_le_bytes());
        b[16..20].copy_from_slice(&self.n_special().to_le_bytes());
        b[20..24].copy_from_slice(&self.max_token_bytes().to_le_bytes());
        b[24..32].copy_from_slice(&(offsets_off as u64).to_le_bytes());
        b[32..40].copy_from_slice(&(bytes_off as u64).to_le_bytes());
        b[40..48].copy_from_slice(&(specials_off as u64).to_le_bytes());
        b[48..56].copy_from_slice(&(pattern_off as u64).to_le_bytes());
        b[56..60].copy_from_slice(&(self.pattern.len() as u32).to_le_bytes());
        for (i, o) in self.offsets.iter().enumerate() {
            b[offsets_off + 4 * i..offsets_off + 4 * i + 4].copy_from_slice(&o.to_le_bytes());
        }
        b[bytes_off..specials_off].copy_from_slice(&self.bytes);
        for (i, s) in self.specials.iter().enumerate() {
            let r = &mut b[specials_off + SPECIAL_RECORD_BYTES * i..specials_off + SPECIAL_RECORD_BYTES * (i + 1)];
            r[0..4].copy_from_slice(&s.id.to_le_bytes());
            r[4..6].copy_from_slice(&(s.is_control as u16 | (s.is_text as u16) << 1).to_le_bytes());
            r[6..8].copy_from_slice(&(s.text.len() as u16).to_le_bytes());
            r[8..8 + s.text.len()].copy_from_slice(s.text.as_bytes());
        }
        b[pattern_off..].copy_from_slice(self.pattern.as_bytes());
        let crc = crc32c(&b[HEADER_BYTES..]);
        b[60..64].copy_from_slice(&crc.to_le_bytes());
        b
    }

    pub fn decode(b: &[u8]) -> Result<TokTab, FormatError> {
        let bad = |m: &str| FormatError::Invalid(format!("META_TOKTAB: {m}"));
        if b.len() < HEADER_BYTES || b[0..8] != MAGIC {
            return Err(bad("bad magic"));
        }
        let Some(layout) = IdLayout::of_version(u32_at(b, 8)) else { return Err(bad("unsupported version")) };
        if crc32c(&b[HEADER_BYTES..]) != u32_at(b, 60) {
            return Err(FormatError::Checksum("META_TOKTAB toktab_crc32c".into()));
        }
        let n_regular = u32_at(b, 12) as usize;
        let n_special = u32_at(b, 16) as usize;
        let (oo, bo, so, po) = (u64_at(b, 24) as usize, u64_at(b, 32) as usize, u64_at(b, 40) as usize, u64_at(b, 48) as usize);
        let pattern_bytes = u32_at(b, 56) as usize;
        // `so` is any number the file likes: nothing may be added to it before it is known to lie in the table.
        if oo != HEADER_BYTES
            || bo != oo + 4 * (n_regular + 1)
            || !(bo..=b.len()).contains(&so)
            || po != so + SPECIAL_RECORD_BYTES * n_special
            || po + pattern_bytes != b.len()
        {
            return Err(bad("inconsistent offsets"));
        }
        let offsets: Vec<u32> = (0..=n_regular).map(|i| u32_at(b, oo + 4 * i)).collect();
        if offsets[0] != 0 || offsets.windows(2).any(|w| w[0] > w[1]) || offsets[n_regular] as usize != so - bo {
            return Err(bad("token offsets not monotone"));
        }
        let mut specials = Vec::with_capacity(n_special);
        for i in 0..n_special {
            let r = &b[so + SPECIAL_RECORD_BYTES * i..so + SPECIAL_RECORD_BYTES * (i + 1)];
            let len = u16::from_le_bytes([r[6], r[7]]) as usize;
            if len > SPECIAL_TEXT_MAX {
                return Err(bad("special token text too long"));
            }
            let text = std::str::from_utf8(&r[8..8 + len]).map_err(|_| bad("special token is not UTF-8"))?;
            let flags = u16::from_le_bytes([r[4], r[5]]);
            if flags > if layout == IdLayout::SpecialsFirst { 1 } else { 2 } {
                return Err(bad("unknown flags of a special token"));
            }
            specials.push(Special { id: u32_at(r, 0), is_control: flags & 1 != 0, is_text: flags & 2 != 0, text: text.to_string() });
        }
        // In either layout, no id is above `TOKEN_ID_MAX`: `vocab_size` counts on it.
        let placed = match layout {
            IdLayout::SpecialsFirst => specials.iter().enumerate().all(|(i, s)| s.id as usize == i) && n_special + n_regular <= u32::MAX as usize,
            IdLayout::RegularFirst => {
                specials.first().is_none_or(|s| s.id as usize >= n_regular)
                    && specials.windows(2).all(|w| w[0].id < w[1].id)
                    && specials.last().is_none_or(|s| s.id <= TOKEN_ID_MAX)
            }
        };
        if !placed {
            return Err(bad("special token ids out of place"));
        }
        let pattern = std::str::from_utf8(&b[po..]).map_err(|_| bad("pattern is not UTF-8"))?.to_string();
        Ok(TokTab { layout, offsets, bytes: b[bo..so].to_vec(), specials, pattern })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn small_json() -> String {
        let b64 = base64::engine::general_purpose::STANDARD;
        let vocab: Vec<String> = [b"a".as_slice(), b"b", b"ab", "é".as_bytes()]
            .iter()
            .enumerate()
            .map(|(i, t)| format!(r#"{{"rank":{i},"token_bytes":"{}","token_str":null}}"#, b64.encode(t)))
            .collect();
        format!(
            r#"{{"config":{{"pattern":"\\p{{L}}+|\\s+","num_vocab_tokens":5,"default_vocab_size":5,"default_num_special_tokens":2,"version":"v15"}},
               "vocab":[{}],"special_tokens":[{{"rank":0,"token_str":"<unk>","is_control":true}},{{"rank":1,"token_str":"<s>","is_control":true}}],
               "image":{{}}}}"#,
            vocab.join(",")
        )
    }

    #[test]
    fn parses_tekken_json_and_truncates_the_vocabulary() {
        let t = TokTab::from_tekken_json(small_json().as_bytes()).unwrap();
        // default_vocab_size 5 − 2 specials = 3 regular tokens; the 4th vocab entry is dropped.
        assert_eq!(t.n_regular(), 3);
        assert_eq!(t.token(2), b"ab");
        assert_eq!(t.specials[1].text, "<s>");
        assert_eq!(t.pattern, r"\p{L}+|\s+");
    }

    /// Neither can be told from its twin in a prompt: one id of the two would never be used, or the wrong one always.
    #[test]
    fn a_token_that_is_there_twice_is_refused() {
        let refusal = |from: &str, to: &str| {
            let json = small_json();
            assert_eq!(json.matches(from).count(), 1, "{from}");
            TokTab::from_tekken_json(json.replace(from, to).as_bytes()).map(|t| t.n_regular())
        };
        let twice = |m: &str| Err(FormatError::Inventory(format!("tekken.json: {m}")));
        // "YWI=" is "ab" and "Yg==" is "b".
        assert_eq!(refusal("YWI=", "Yg=="), twice("vocab entries 1 and 2 are the same token"));
        assert_eq!(refusal("<s>", "<unk>"), twice("special tokens 0 and 1 are both \"<unk>\""));
        // The fourth entry is none of the model's tokens.
        assert_eq!(refusal("w6k=", "Yg=="), Ok(3));
    }

    #[test]
    fn binary_layout_and_round_trip() {
        let t = TokTab::from_tekken_json(small_json().as_bytes()).unwrap();
        let b = t.encode();
        // 64 + 4·4 + 4 token bytes + 64·2 + 10 pattern bytes.
        assert_eq!(b.len(), 64 + 16 + 4 + 128 + 10);
        assert_eq!(&b[0..8], b"SPTOKTAB");
        assert_eq!(u32::from_le_bytes(b[12..16].try_into().unwrap()), 3);
        assert_eq!(u32::from_le_bytes(b[20..24].try_into().unwrap()), 2, "longest token");
        assert_eq!(&b[80..84], b"abab");
        assert_eq!(TokTab::decode(&b).unwrap(), t);
        let mut bad = b.clone();
        bad[81] ^= 1;
        assert!(matches!(TokTab::decode(&bad), Err(FormatError::Checksum(_))));
        assert_eq!((t.layout, t.first_regular(), t.vocab_size()), (IdLayout::SpecialsFirst, 2, 5));
    }

    /// The table of a `tokenizer.json`: the version says that ids are ranks, and the special tokens'
    /// records which ids they have.
    #[test]
    fn version_2_has_the_regular_tokens_first() {
        let special = |id, is_text: bool, text: &str| Special { id, is_control: !is_text, is_text, text: text.into() };
        let t = TokTab {
            layout: IdLayout::RegularFirst,
            specials: vec![special(3, false, "<|end|>"), special(7, true, "<|sep|>")],
            ..TokTab::from_tekken_json(small_json().as_bytes()).unwrap()
        };
        assert_eq!((t.first_regular(), t.n_regular(), t.vocab_size()), (0, 3, 8), "ids 4 to 6 have no token");
        let b = t.encode();
        assert_eq!((u32_at(&b, 8), &b[84 + 4..84 + 6], &b[84 + 64 + 4..84 + 64 + 6]), (2, &[1u8, 0][..], &[2u8, 0][..]));
        assert_eq!(TokTab::decode(&b).unwrap(), t);

        // The reasons a table is refused, each with a right checksum.
        let refusal = |change: &dyn Fn(&mut Vec<u8>)| {
            let mut b = b.clone();
            change(&mut b);
            let crc = crc32c(&b[HEADER_BYTES..]);
            b[60..64].copy_from_slice(&crc.to_le_bytes());
            TokTab::decode(&b).unwrap_err().to_string()
        };
        assert!(refusal(&|b| b[8] = 3).contains("unsupported version"));
        assert!(refusal(&|b| b[8] = 1).contains("flags"), "version 1 has no tokens that decode to their text");
        assert!(refusal(&|b| b[84 + 4] = 4).contains("flags"));
        assert!(refusal(&|b| b[84] = 2).contains("out of place"), "the id of a regular token");
        assert!(refusal(&|b| b[84 + 64] = 3).contains("out of place"), "the same id twice");
    }

    #[test]
    fn real_tekken_json_if_present() {
        let p = std::path::PathBuf::from(std::env::var("SPARKPLUG_TEKKEN_JSON").unwrap_or_else(|_| "/path/to/nemochonk-nano/tekken.json".to_owned()));
        if !p.exists() {
            eprintln!("skipped: {} not present", p.display());
            return;
        }
        let t = TokTab::from_tekken_json(&std::fs::read(p).unwrap()).unwrap();
        // Figures of WEIGHT_FORMAT.md §5.3 [CKPT via TOOL].
        assert_eq!((t.n_regular(), t.n_special()), (261_144, 1_000));
        assert_eq!(t.bytes.len(), 2_127_923);
        assert_eq!(t.max_token_bytes(), 1_024);
        assert_eq!(t.pattern.len(), 253);
        assert_eq!(t.encoded_len(), 3_236_820);
        assert_eq!(t.specials[1].text, "<s>");
        assert_eq!(TokTab::decode(&t.encode()).unwrap(), t);
    }
}
