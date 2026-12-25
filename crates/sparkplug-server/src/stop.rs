//! Stop strings (API_AND_CLI.md §6.1, §6.3): matched on content text as it is generated. The
//! match itself is not returned, and text is held back only while it could still begin a match —
//! at most `longest stop − 1` bytes.
use std::sync::Arc;

#[derive(Debug, Clone, Default)]
pub struct StopMatcher {
    /// Those of the request: all of its answers have the same.
    stops: Arc<[String]>,
    /// How far the text has matched each stop string.
    prefixes: Vec<Prefix>,
    /// The text not yet released is the longest such prefix.
    longest: usize,
    /// Which of them matched, once one has.
    matched: Option<usize>,
}

/// KMP matching for one stop string. Only build the fallback table as far as
/// the text has matched, and only on a mismatch. A short answer need never read a long stop.
#[derive(Debug, Clone, Default)]
struct Prefix {
    len: usize,
    /// For each matched byte, the longest shorter prefix ending there.
    back: Vec<usize>,
}

impl Prefix {
    fn next(&self, stop: &[u8], mut len: usize, byte: u8) -> usize {
        while len > 0 && stop[len] != byte {
            len = self.back[len - 1];
        }
        len + usize::from(stop[len] == byte)
    }

    /// The end of the first match, in bytes of the new text.
    fn push(&mut self, stop: &str, text: &str) -> Option<usize> {
        let stop = stop.as_bytes();
        if self.len == 0 && !text.as_bytes().contains(&stop[0]) {
            return None;
        }
        for (i, byte) in text.bytes().enumerate() {
            if stop[self.len] != byte && self.len > 0 {
                // No shorter prefix can end in a byte it never contained. This scan either
                // discards the whole match or happens just once, before building the table.
                if self.back.is_empty() && !stop[..self.len].contains(&byte) {
                    self.len = 0;
                    continue;
                }
                while self.back.len() < self.len {
                    let j = self.back.len();
                    let shorter = if j == 0 { 0 } else { self.next(stop, self.back[j - 1], stop[j]) };
                    self.back.push(shorter);
                }
            }
            self.len = self.next(stop, self.len, byte);
            if self.len == stop.len() {
                return Some(i + 1);
            }
        }
        None
    }
}

impl StopMatcher {
    /// None of `stops` is empty: that would match before anything is said.
    pub fn new(stops: Arc<[String]>) -> StopMatcher {
        debug_assert!(stops.iter().all(|s| !s.is_empty()));
        StopMatcher { prefixes: vec![Prefix::default(); stops.len()], stops, longest: 0, matched: None }
    }

    pub fn is_empty(&self) -> bool {
        self.stops.is_empty()
    }

    /// Feeds content text. Returns the text to release and whether a stop string matched; after a
    /// match the rest is dropped and the generation ends.
    pub fn push(&mut self, text: &str) -> (String, bool) {
        if self.stops.is_empty() {
            return (text.to_owned(), false);
        }
        let previous = self.longest;
        let held = self.prefixes[previous].len;
        // The earliest start wins. At the same start take the first stop in request order.
        let found = self.stops.iter().zip(&mut self.prefixes).enumerate().filter_map(|(which, (stop, prefix))| {
            let end = prefix.push(stop, text)?;
            Some((held + end - stop.len(), which))
        });
        let (release, hit) = if let Some((at, which)) = found.min() {
            self.matched = Some(which);
            self.reset();
            (at, true)
        } else {
            self.longest = (0..self.prefixes.len()).max_by_key(|&i| self.prefixes[i].len).unwrap();
            (held + text.len() - self.prefixes[self.longest].len, false)
        };
        // The old tail is already in the stop string. Copy only what is released. A match starts
        // with a UTF-8 leading byte, so the split, even for a partial match, is a character boundary.
        let mut out = String::with_capacity(release);
        out.push_str(&self.stops[previous][..held.min(release)]);
        out.push_str(&text[..release.saturating_sub(held)]);
        (out, hit)
    }

    fn reset(&mut self) {
        for prefix in &mut self.prefixes {
            prefix.len = 0;
        }
    }

    fn held(&self) -> &str {
        self.stops.get(self.longest).map_or("", |s| &s[..self.prefixes[self.longest].len])
    }

    /// The stop string that matched, if one has.
    pub fn matched(&self) -> Option<&str> {
        self.matched.map(|which| self.stops[which].as_str())
    }

    /// The content ended (another state, or the end of generation) without a match: what was held
    /// back is content after all.
    pub fn flush(&mut self) -> String {
        let held = self.held().to_owned();
        self.reset();
        held
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn matcher(stops: &[&str]) -> StopMatcher {
        StopMatcher::new(stops.iter().map(|s| s.to_string()).collect())
    }

    /// Feeds `chunks`; returns what was released, and whether (and after which chunk) it matched.
    fn run(stops: &[&str], chunks: &[&str]) -> (String, Option<usize>) {
        let mut m = matcher(stops);
        let mut out = String::new();
        for (i, c) in chunks.iter().enumerate() {
            let (text, hit) = m.push(c);
            out.push_str(&text);
            if hit {
                return (out, Some(i));
            }
        }
        out.push_str(&m.flush());
        (out, None)
    }

    #[test]
    fn without_stop_strings_everything_passes() {
        let mut m = matcher(&[]);
        assert!(m.is_empty());
        assert_eq!(m.push("abc"), ("abc".into(), false));
        assert_eq!(m.flush(), "");
    }

    #[test]
    fn the_match_and_what_follows_are_not_returned() {
        assert_eq!(run(&["END"], &["Hello END and more"]), ("Hello ".into(), Some(0)));
        assert_eq!(run(&["\n\n"], &["line one\n", "\nline two"]), ("line one".into(), Some(1)));
        assert_eq!(run(&["END"], &["no stop here"]), ("no stop here".into(), None));
        // A match at the very start releases nothing.
        assert_eq!(run(&["x"], &["xyz"]), (String::new(), Some(0)));
    }

    #[test]
    fn a_match_across_chunks_is_found_and_only_a_possible_beginning_is_held_back() {
        let mut m = matcher(&["STOP"]);
        assert_eq!(m.push("abcS"), ("abc".into(), false), "'S' could begin the stop string");
        assert_eq!(m.push("T"), (String::new(), false));
        assert_eq!(m.push("Ox"), ("STOx".into(), false), "not a match after all: released in order");
        assert_eq!(m.push("yzST"), ("yz".into(), false));
        assert_eq!(m.push("OP tail"), (String::new(), true));
        // Never more than the longest stop string minus one byte.
        let mut m = matcher(&["abcd", "xy"]);
        for chunk in ["a", "ab", "zabc", "x", "abca", "bcx"] {
            let (_, hit) = m.push(chunk);
            assert!(!hit && m.held().len() <= 3, "{chunk}: held {:?}", m.held());
        }
    }

    #[test]
    fn held_text_is_released_when_the_content_ends() {
        assert_eq!(run(&["STOP"], &["abcST"]), ("abcST".into(), None));
        let mut m = matcher(&["STOP"]);
        assert_eq!(m.push("xST"), ("x".into(), false));
        assert_eq!(m.flush(), "ST");
        assert_eq!(m.flush(), "");
    }

    #[test]
    fn the_earliest_of_several_stop_strings_wins() {
        assert_eq!(run(&["world", "lo"], &["hello world"]), ("hel".into(), Some(0)));
        assert_eq!(run(&["b", "ab"], &["xab"]), ("x".into(), Some(0)));
        // One stop string is a prefix of another: the shorter one matches first.
        assert_eq!(run(&["abc", "ab"], &["zab", "c"]), ("z".into(), Some(0)));
        assert_eq!(run(&["ab", "abc"], &["za", "bc"]), ("z".into(), Some(1)));
        // Overlapping beginnings: "aab" in "aaab".
        assert_eq!(run(&["aab"], &["a", "a", "a", "b", "c"]), ("a".into(), Some(3)));
    }

    #[test]
    fn the_stop_string_that_matched_is_known() {
        let mut m = matcher(&["END", "STOP", "ST"]);
        assert_eq!(m.matched(), None);
        assert_eq!(m.push("abcS"), ("abc".into(), false));
        assert_eq!(m.matched(), None, "held back is not matched");
        assert_eq!(m.push("TOP and END"), (String::new(), true));
        assert_eq!(m.matched(), Some("STOP"), "of two that begin at one place, the one named first");
        let mut m = matcher(&["ST", "STOP"]);
        assert_eq!(m.push("a STOP"), ("a ".into(), true));
        assert_eq!(m.matched(), Some("ST"));
        let mut m = matcher(&["world", "lo"]);
        assert_eq!(m.push("hello world"), ("hel".into(), true));
        assert_eq!(m.matched(), Some("lo"), "the earliest, wherever the request names it");
        assert_eq!(matcher(&[]).matched(), None);
    }

    #[test]
    fn multibyte_text_is_cut_at_character_boundaries() {
        assert_eq!(run(&["—fin"], &["un — deux —", "fin trois"]), ("un — deux ".into(), Some(1)));
        assert_eq!(run(&["é!"], &["café", "?", "é", "!"]), ("café?".into(), Some(3)));
        let mut m = matcher(&["😀x"]);
        assert_eq!(m.push("a😀"), ("a".into(), false));
        assert_eq!(m.push("y"), ("😀y".into(), false));
    }

    /// Text is compared with a stop string only as far as there is text: one of some megabytes would
    /// otherwise take milliseconds from every token, on a thread that serves other streams too.
    #[test]
    fn a_long_stop_string_takes_no_time_from_the_tokens() {
        let long = "s".repeat(8 << 20);
        let mut m = matcher(&[&long, "END"]);
        let since = std::time::Instant::now();
        for _ in 0..2_000 {
            assert_eq!(m.push("x"), ("x".into(), false));
        }
        assert!(since.elapsed() < std::time::Duration::from_secs(4), "{:?} for 2,000 tokens", since.elapsed());
        assert_eq!(m.push("sss"), (String::new(), false), "it could begin here");
        assert_eq!(m.push("END"), ("sss".into(), true));
        // As long as the text: all of it is the match.
        let mut m = matcher(&["abc"]);
        assert_eq!(m.push("abc"), (String::new(), true));
    }

    #[test]
    fn a_long_partial_match_can_overlap_itself_and_another_stop() {
        let run = "éあ".repeat(4096);
        let stop = format!("{run}!");
        let mut m = matcher(&["あ?", &stop, "éあ!"]);
        assert_eq!(m.push(&run), (String::new(), false));
        assert_eq!(m.push("éあ"), ("éあ".into(), false));
        assert_eq!(m.push("!"), (String::new(), true));
        assert_eq!(m.matched(), Some(stop.as_str()));
        assert!(m.flush().is_empty());

        let mut m = matcher(&[&stop, "éあ?"]);
        assert_eq!(m.push(&run), (String::new(), false));
        assert_eq!(m.push("?"), ("éあ".repeat(4095), true));
        assert_eq!(m.matched(), Some("éあ?"));
    }

    #[test]
    fn the_result_does_not_depend_on_chunking() {
        let text = "alpha beta gamma STO STOP delta";
        let stops = ["STOP", "mma S!"];
        let whole = run(&stops, &[text]).0;
        assert_eq!(whole, "alpha beta gamma STO ");
        for size in 1..=6 {
            let chunks: Vec<String> = text.chars().collect::<Vec<_>>().chunks(size).map(|c| c.iter().collect()).collect();
            let refs: Vec<&str> = chunks.iter().map(String::as_str).collect();
            assert_eq!(run(&stops, &refs).0, whole, "chunks of {size}");
        }
    }
}
