//! The Tekken tokenizer over `META_TOKTAB`: regex split, then byte-level BPE by rank
//! (tiktoken's merge rule). Regular id = rank + n_special.
use std::collections::HashMap;
use std::sync::Arc;

use sparkplug_core::tokenizer::{StreamDecoder, Tokenizer, Utf8Accumulator};
use sparkplug_core::weights::{MetaKind, WeightStore};
use sparkplug_core::TokenId;

use crate::toktab::TokTab;
use crate::FormatError;

struct Inner {
    tab: TokTab,
    n_special: u32,
    ranks: HashMap<Vec<u8>, u32>,
    regex: fancy_regex::Regex,
    specials: HashMap<String, u32>,
}

#[derive(Clone)]
pub struct Tekken {
    inner: Arc<Inner>,
}

impl std::fmt::Debug for Tekken {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Tekken").field("n_regular", &self.inner.tab.n_regular()).field("n_special", &self.inner.n_special).finish()
    }
}

impl Tekken {
    pub fn from_toktab(tab: TokTab) -> Result<Tekken, FormatError> {
        let regex = fancy_regex::Regex::new(&tab.pattern).map_err(|e| FormatError::Invalid(format!("tokenizer pattern: {e}")))?;
        let mut ranks = HashMap::with_capacity(tab.n_regular() as usize);
        for r in 0..tab.n_regular() {
            ranks.entry(tab.token(r).to_vec()).or_insert(r);
        }
        for b in 0..=255u8 {
            if !ranks.contains_key(&[b][..]) {
                return Err(FormatError::Invalid(format!("tokenizer has no token for byte {b:#04x}")));
            }
        }
        let specials = tab.specials.iter().map(|s| (s.text.clone(), s.id)).collect();
        let n_special = tab.n_special();
        Ok(Tekken { inner: Arc::new(Inner { tab, n_special, ranks, regex, specials }) })
    }

    /// The tokenizer of an artifact (`META_TOKTAB`).
    pub fn from_store(store: &dyn WeightStore) -> Result<Tekken, FormatError> {
        let b = store.metadata(MetaKind::TokTab).ok_or_else(|| FormatError::Invalid("artifact has no META_TOKTAB".into()))?;
        Tekken::from_toktab(TokTab::decode(b)?)
    }

    pub fn toktab(&self) -> &TokTab {
        &self.inner.tab
    }

    fn bpe(&self, piece: &[u8], out: &mut Vec<TokenId>) {
        let inner = &*self.inner;
        if let Some(&r) = inner.ranks.get(piece) {
            out.push(r + inner.n_special);
            return;
        }
        // tiktoken `_byte_pair_merge`: boundaries with the rank of the pair starting at each.
        let rank_of = |b: &[usize], i: usize| -> u32 {
            if i + 2 < b.len() {
                inner.ranks.get(&piece[b[i]..b[i + 2]]).copied().unwrap_or(u32::MAX)
            } else {
                u32::MAX
            }
        };
        let mut bounds: Vec<usize> = (0..=piece.len()).collect();
        let mut pr: Vec<u32> = (0..bounds.len()).map(|i| rank_of(&bounds, i)).collect();
        loop {
            let (mut best, mut bi) = (u32::MAX, usize::MAX);
            for (i, &r) in pr.iter().enumerate().take(bounds.len().saturating_sub(2)) {
                if r < best {
                    best = r;
                    bi = i;
                }
            }
            if best == u32::MAX {
                break;
            }
            bounds.remove(bi + 1);
            pr.remove(bi + 1);
            pr[bi] = rank_of(&bounds, bi);
            if bi > 0 {
                pr[bi - 1] = rank_of(&bounds, bi - 1);
            }
        }
        for w in bounds.windows(2) {
            out.push(inner.ranks[&piece[w[0]..w[1]]] + inner.n_special);
        }
    }
}

struct TekkenDecoder {
    inner: Arc<Inner>,
    acc: Utf8Accumulator,
}

impl StreamDecoder for TekkenDecoder {
    fn push(&mut self, id: TokenId) -> String {
        if id < self.inner.n_special || id >= self.inner.n_special + self.inner.tab.n_regular() {
            return String::new();
        }
        let bytes = self.inner.tab.token(id - self.inner.n_special).to_vec();
        self.acc.push_bytes(&bytes)
    }
    fn finish(&mut self) -> String {
        self.acc.finish()
    }
}

impl Tokenizer for Tekken {
    fn encode(&self, text: &str, out: &mut Vec<TokenId>) {
        let mut pos = 0;
        for m in self.inner.regex.find_iter(text) {
            match m {
                Ok(m) => {
                    if m.start() > pos {
                        self.bpe(&text.as_bytes()[pos..m.start()], out);
                    }
                    self.bpe(m.as_str().as_bytes(), out);
                    pos = m.end();
                }
                // Backtracking limit: encode the rest as one piece rather than lose text.
                Err(_) => break,
            }
        }
        if pos < text.len() {
            self.bpe(&text.as_bytes()[pos..], out);
        }
    }

    fn special(&self, name: &str) -> Option<TokenId> {
        self.inner.specials.get(name).copied()
    }

    fn decode_stream(&self) -> Box<dyn StreamDecoder> {
        Box::new(TekkenDecoder { inner: self.inner.clone(), acc: Utf8Accumulator::default() })
    }

    fn is_special(&self, id: TokenId) -> bool {
        id < self.inner.n_special
    }

    fn vocab_size(&self) -> u32 {
        self.inner.n_special + self.inner.tab.n_regular()
    }

    fn token_bytes(&self, id: TokenId) -> Vec<u8> {
        if self.is_special(id) || id >= self.vocab_size() {
            return Vec::new();
        }
        self.inner.tab.token(id - self.inner.n_special).to_vec()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::toktab::Special;

    /// 256 byte tokens then the merges "ab" (256), "bc" (257), "abc" (258), "cd" (259); 2 specials.
    fn tiny() -> Tekken {
        let mut offsets = vec![0u32];
        let mut bytes = Vec::new();
        let mut push = |t: &[u8]| {
            bytes.extend_from_slice(t);
            offsets.push(bytes.len() as u32);
        };
        for b in 0..=255u8 {
            push(&[b]);
        }
        for t in [b"ab".as_slice(), b"bc", b"abc", b"cd"] {
            push(t);
        }
        let specials = vec![Special { id: 0, is_control: true, text: "<unk>".into() }, Special { id: 1, is_control: true, text: "<s>".into() }];
        Tekken::from_toktab(TokTab { offsets, bytes, specials, pattern: r"[a-z]+|\s+(?!\S)|\s+|[^a-z\s]+".into() }).unwrap()
    }

    fn enc(t: &Tekken, s: &str) -> Vec<u32> {
        let mut v = Vec::new();
        t.encode(s, &mut v);
        v
    }

    #[test]
    fn bpe_merges_by_rank() {
        let t = tiny();
        // ids are rank + 2.
        assert_eq!(enc(&t, "abc"), vec![258 + 2], "ab (256) merges first, then abc (258)");
        // "bcd": bc (257) beats cd (259) → [bc, d].
        assert_eq!(enc(&t, "bcd"), vec![257 + 2, b'd' as u32 + 2]);
        // "abcd": ab → abc → [abc, d]; cd never forms because c is consumed.
        assert_eq!(enc(&t, "abcd"), vec![260, b'd' as u32 + 2]);
        // The split keeps pieces apart: "ab cd" → [ab][ ][cd].
        assert_eq!(enc(&t, "ab cd"), vec![258, b' ' as u32 + 2, 261]);
        assert_eq!(t.special("<s>"), Some(1));
        assert!(t.is_special(1) && !t.is_special(2));
        assert_eq!(t.vocab_size(), 262);
    }

    #[test]
    fn stream_decoding_holds_back_partial_utf8() {
        let t = tiny();
        let ids = enc(&t, "é!");
        assert_eq!(ids.len(), 3, "é is two byte tokens");
        let mut d = t.decode_stream();
        assert_eq!(d.push(ids[0]), "");
        assert_eq!(d.push(ids[1]), "é");
        assert_eq!(d.push(1), "", "specials decode to nothing");
        assert_eq!(d.push(ids[2]), "!");
        assert_eq!(d.finish(), "");
    }

    #[test]
    fn real_tokenizer_round_trips_if_present() {
        let p = std::path::Path::new("/path/to/nemochonk-nano/tekken.json");
        if !p.exists() {
            eprintln!("skipped: {} not present", p.display());
            return;
        }
        let t = Tekken::from_toktab(TokTab::from_tekken_json(&std::fs::read(p).unwrap()).unwrap()).unwrap();
        assert_eq!(t.vocab_size(), 262_144);
        assert_eq!((t.special("<unk>"), t.special("<s>"), t.special("</s>"), t.special("[INST]")), (Some(0), Some(1), Some(2), Some(3)));
        for s in ["Hello, world!", "  leading spaces and\nnewlines\n\n", "Ünïcödé — 日本語のテキスト 🚀", "x = f(3.14159) // 42"] {
            let ids = enc(&t, s);
            assert!(ids.iter().all(|i| (1000..262_144).contains(i)));
            assert!(ids.len() < s.len(), "BPE compresses {s:?}");
            let mut d = t.decode_stream();
            let mut out: String = ids.iter().map(|&i| d.push(i)).collect();
            out.push_str(&d.finish());
            assert_eq!(out, s);
        }
        // Single bytes are ranks 0..256: "\x01" encodes to rank 1 → id 1001.
        assert_eq!(enc(&t, "\u{1}"), vec![1001]);
    }
}
