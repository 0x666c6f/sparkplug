//! `META_TOKTAB` (§5.3): the tokenizer pre-parsed once by the converter.
use base64::Engine as _;
use serde::Deserialize;

use crate::checksum::crc32c;
use crate::FormatError;

pub const MAGIC: [u8; 8] = *b"SPTOKTAB";
pub const VERSION: u32 = 1;
pub const HEADER_BYTES: usize = 64;
pub const SPECIAL_RECORD_BYTES: usize = 64;
pub const SPECIAL_TEXT_MAX: usize = 56;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Special {
    pub id: u32,
    pub is_control: bool,
    pub text: String,
}

/// Regular tokens by rank (id = rank + n_special), the special tokens and the split pattern.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TokTab {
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

    /// The bytes of the regular token of rank `r`.
    pub fn token(&self, rank: u32) -> &[u8] {
        &self.bytes[self.offsets[rank as usize] as usize..self.offsets[rank as usize + 1] as usize]
    }

    pub fn max_token_bytes(&self) -> u32 {
        self.offsets.windows(2).map(|w| w[1] - w[0]).max().unwrap_or(0)
    }

    /// Parses `tekken.json`: the first `default_vocab_size − default_num_special_tokens` vocab
    /// entries are the regular tokens (mistral_common truncates the vocabulary the same way).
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
        let b64 = base64::engine::general_purpose::STANDARD;
        for (i, v) in tk.vocab.iter().take(n_regular as usize).enumerate() {
            if v.rank as usize != i {
                return Err(FormatError::Inventory(format!("tekken.json: vocab entry {i} has rank {}", v.rank)));
            }
            let tb = b64.decode(&v.token_bytes).map_err(|e| FormatError::Inventory(format!("tekken.json: vocab {i}: {e}")))?;
            bytes.extend_from_slice(&tb);
            offsets.push(bytes.len() as u32);
        }
        let mut specials = Vec::with_capacity(tk.special_tokens.len());
        for (i, s) in tk.special_tokens.iter().enumerate() {
            if s.rank as usize != i {
                return Err(FormatError::Inventory(format!("tekken.json: special token {i} has rank {}", s.rank)));
            }
            if s.token_str.len() > SPECIAL_TEXT_MAX {
                return Err(FormatError::Inventory(format!("tekken.json: special token {i} longer than {SPECIAL_TEXT_MAX} bytes")));
            }
            specials.push(Special { id: s.rank, is_control: s.is_control, text: s.token_str.clone() });
        }
        Ok(TokTab { offsets, bytes, specials, pattern: tk.config.pattern })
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
        b[8..12].copy_from_slice(&VERSION.to_le_bytes());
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
            r[4..6].copy_from_slice(&(s.is_control as u16).to_le_bytes());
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
        if u32_at(b, 8) != VERSION {
            return Err(bad("unsupported version"));
        }
        if crc32c(&b[HEADER_BYTES..]) != u32_at(b, 60) {
            return Err(FormatError::Checksum("META_TOKTAB toktab_crc32c".into()));
        }
        let n_regular = u32_at(b, 12) as usize;
        let n_special = u32_at(b, 16) as usize;
        let (oo, bo, so, po) = (u64_at(b, 24) as usize, u64_at(b, 32) as usize, u64_at(b, 40) as usize, u64_at(b, 48) as usize);
        let pattern_bytes = u32_at(b, 56) as usize;
        if oo != HEADER_BYTES || bo != oo + 4 * (n_regular + 1) || so < bo || po != so + SPECIAL_RECORD_BYTES * n_special || po + pattern_bytes != b.len() {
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
            specials.push(Special { id: u32_at(r, 0), is_control: r[4] & 1 == 1, text: text.to_string() });
        }
        let pattern = std::str::from_utf8(&b[po..]).map_err(|_| bad("pattern is not UTF-8"))?.to_string();
        Ok(TokTab { offsets, bytes: b[bo..so].to_vec(), specials, pattern })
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
    }

    #[test]
    fn real_tekken_json_if_present() {
        let p = std::path::Path::new("/path/to/nemochonk-nano/tekken.json");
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
