//! Stop strings (API_AND_CLI.md §6.1, §6.3): matched on content text as it is generated. The
//! match itself is not returned, and text is held back only while it could still begin a match —
//! at most `longest stop − 1` bytes.
use std::sync::Arc;

#[derive(Debug, Clone, Default)]
pub struct StopMatcher {
    /// Those of the request: all of its answers have the same.
    stops: Arc<[String]>,
    /// Text not yet released: a proper prefix of at least one stop string.
    held: String,
    /// Which of them matched, once one has.
    matched: Option<usize>,
}

impl StopMatcher {
    /// None of `stops` is empty: that would match before anything is said.
    pub fn new(stops: Arc<[String]>) -> StopMatcher {
        debug_assert!(stops.iter().all(|s| !s.is_empty()));
        StopMatcher { stops, held: String::new(), matched: None }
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
        let mut buf = std::mem::take(&mut self.held);
        buf.push_str(text);
        // The earliest match wins: it decides what the client sees. A stop string that is longer than the
        // text is not looked for: a search begins by reading all of what it looks for.
        // Of two that begin at the same place, the one the request names first.
        let found = |(which, s): (usize, &String)| Some((buf.find(s.as_str())?, which));
        if let Some((at, which)) = self.stops.iter().enumerate().filter(|(_, s)| s.len() <= buf.len()).filter_map(found).min() {
            buf.truncate(at);
            self.matched = Some(which);
            return (buf, true);
        }
        // Keep the longest tail that begins a stop string.
        let keep = buf.char_indices().map(|(i, _)| i).find(|&i| self.stops.iter().any(|s| s.starts_with(&buf[i..]))).unwrap_or(buf.len());
        self.held = buf.split_off(keep);
        (buf, false)
    }

    /// The stop string that matched, if one has.
    pub fn matched(&self) -> Option<&str> {
        self.matched.map(|which| self.stops[which].as_str())
    }

    /// The content ended (another state, or the end of generation) without a match: what was held
    /// back is content after all.
    pub fn flush(&mut self) -> String {
        std::mem::take(&mut self.held)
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
            assert!(!hit && m.held.len() <= 3, "{chunk}: held {:?}", m.held);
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
