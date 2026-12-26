//! `Tokenizer` and its trivial adapter `ByteTokenizer` (ARCHITECTURE.md §3.7).
use crate::ids::TokenId;

/// Turns ids back into text, holding back incomplete UTF-8.
pub trait StreamDecoder: Send {
    /// Feeds one token; returns the text that became complete.
    fn push(&mut self, id: TokenId) -> String;
    /// Flushes what is left (invalid bytes become U+FFFD).
    fn finish(&mut self) -> String;
}

pub trait Tokenizer: Send + Sync {
    /// Whether independent calls to `encode` and `special` may run out of order, with fresh output
    /// vectors, and give the same result when concatenated in prompt order.
    fn independent_segments(&self) -> bool {
        false
    }

    /// Ordinary text only; never produces special tokens.
    fn encode(&self, text: &str, out: &mut Vec<TokenId>);
    fn special(&self, name: &str) -> Option<TokenId>;
    fn decode_stream(&self) -> Box<dyn StreamDecoder>;
    fn is_special(&self, id: TokenId) -> bool;
    fn vocab_size(&self) -> u32;
    /// The bytes of a regular token (empty for specials).
    fn token_bytes(&self, id: TokenId) -> Vec<u8>;
}

/// A UTF-8 accumulator shared by stream decoders.
#[derive(Debug, Default)]
pub struct Utf8Accumulator {
    pending: Vec<u8>,
}

impl Utf8Accumulator {
    pub fn push_bytes(&mut self, bytes: &[u8]) -> String {
        self.pending.extend_from_slice(bytes);
        let mut out = String::new();
        loop {
            match std::str::from_utf8(&self.pending) {
                Ok(s) => {
                    out.push_str(s);
                    self.pending.clear();
                    return out;
                }
                Err(e) => {
                    let good = e.valid_up_to();
                    out.push_str(std::str::from_utf8(&self.pending[..good]).unwrap());
                    match e.error_len() {
                        // Incomplete sequence at the end: hold it back.
                        None => {
                            self.pending.drain(..good);
                            return out;
                        }
                        Some(bad) => {
                            out.push('\u{FFFD}');
                            self.pending.drain(..good + bad);
                        }
                    }
                }
            }
        }
    }

    pub fn finish(&mut self) -> String {
        let s = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        s
    }
}

/// Bytes are tokens: ids `n_special + b`. Specials are `<unk>`, `<s>`, `</s>` and padding.
#[derive(Debug, Clone)]
pub struct ByteTokenizer {
    pub n_special: u32,
    pub specials: Vec<String>,
}

impl Default for ByteTokenizer {
    fn default() -> Self {
        ByteTokenizer { n_special: 3, specials: vec!["<unk>".into(), "<s>".into(), "</s>".into()] }
    }
}

struct ByteDecoder {
    n_special: u32,
    acc: Utf8Accumulator,
}

impl StreamDecoder for ByteDecoder {
    fn push(&mut self, id: TokenId) -> String {
        if id < self.n_special || id >= self.n_special + 256 {
            return String::new();
        }
        self.acc.push_bytes(&[(id - self.n_special) as u8])
    }
    fn finish(&mut self) -> String {
        self.acc.finish()
    }
}

impl Tokenizer for ByteTokenizer {
    fn encode(&self, text: &str, out: &mut Vec<TokenId>) {
        out.extend(text.bytes().map(|b| self.n_special + b as u32));
    }
    fn special(&self, name: &str) -> Option<TokenId> {
        self.specials.iter().position(|s| s == name).map(|i| i as TokenId)
    }
    fn decode_stream(&self) -> Box<dyn StreamDecoder> {
        Box::new(ByteDecoder { n_special: self.n_special, acc: Utf8Accumulator::default() })
    }
    fn is_special(&self, id: TokenId) -> bool {
        id < self.n_special
    }
    fn vocab_size(&self) -> u32 {
        self.n_special + 256
    }
    fn token_bytes(&self, id: TokenId) -> Vec<u8> {
        if self.is_special(id) || id >= self.vocab_size() {
            vec![]
        } else {
            vec![(id - self.n_special) as u8]
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn byte_tokenizer_round_trips_multibyte_text_in_a_stream() {
        let t = ByteTokenizer::default();
        let mut ids = vec![];
        t.encode("héllo €", &mut ids);
        assert_eq!(ids.len(), "héllo €".len());
        let mut d = t.decode_stream();
        let mut out = String::new();
        for (i, &id) in ids.iter().enumerate() {
            let piece = d.push(id);
            // The second byte of 'é' completes it; the first alone yields nothing.
            if i == 1 {
                assert_eq!(piece, "");
            }
            out.push_str(&piece);
        }
        out.push_str(&d.finish());
        assert_eq!(out, "héllo €");
        assert_eq!(t.special("</s>"), Some(2));
        assert!(t.is_special(1) && !t.is_special(3));
    }

    #[test]
    fn invalid_bytes_become_replacement_characters() {
        let mut a = Utf8Accumulator::default();
        assert_eq!(a.push_bytes(&[b'a', 0xFF, b'b']), "a\u{FFFD}b");
        assert_eq!(a.push_bytes(&[0xE2, 0x82]), "");
        assert_eq!(a.finish(), "\u{FFFD}");
    }
}
