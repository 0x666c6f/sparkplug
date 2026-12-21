//! Stop strings (API_AND_CLI.md §6.1, §6.3): matched on content text as it is generated. The
//! match itself is not returned, and text is held back only while it could still begin a match —
//! at most `longest stop − 1` bytes.

#[derive(Debug, Clone, Default)]
pub struct StopMatcher {
    stops: Vec<String>,
    /// Text not yet released: a proper prefix of at least one stop string.
    held: String,
}

impl StopMatcher {
    pub fn new(stops: &[String]) -> StopMatcher {
        StopMatcher { stops: stops.iter().filter(|s| !s.is_empty()).cloned().collect(), held: String::new() }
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
        // The earliest match wins: it decides what the client sees.
        if let Some(at) = self.stops.iter().filter_map(|s| buf.find(s.as_str())).min() {
            buf.truncate(at);
            return (buf, true);
        }
        // Keep the longest tail that begins a stop string.
        let keep = buf.char_indices().map(|(i, _)| i).find(|&i| self.stops.iter().any(|s| s.starts_with(&buf[i..]))).unwrap_or(buf.len());
        self.held = buf.split_off(keep);
        (buf, false)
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
        StopMatcher::new(&stops.iter().map(|s| s.to_string()).collect::<Vec<_>>())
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
    fn multibyte_text_is_cut_at_character_boundaries() {
        assert_eq!(run(&["—fin"], &["un — deux —", "fin trois"]), ("un — deux ".into(), Some(1)));
        assert_eq!(run(&["é!"], &["café", "?", "é", "!"]), ("café?".into(), Some(3)));
        let mut m = matcher(&["😀x"]);
        assert_eq!(m.push("a😀"), ("a".into(), false));
        assert_eq!(m.push("y"), ("😀y".into(), false));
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
