//! The token watch: whether an answer goes in circles.
//!
//! It runs in the task that writes a stream, sees the ids and the text of that one stream, and tells a verdict and nothing else. Tables
//! and long lists go in circles as well, so a verdict is a hint.
use std::sync::atomic::{AtomicU8, Ordering::Relaxed};
use std::sync::{Arc, Mutex, PoisonError};

pub(crate) const REPEATS: u8 = 1;
pub(crate) const COLLAPSED: u8 = 2;
pub(crate) const UNREADABLE: u8 = 4;

/// Ids that are kept, and how many of them a judgement looks at.
const KEPT: usize = 256;
const JUDGED: usize = 128;
/// The longest loop, and how often a loop goes round before it counts as one.
const PERIODS: usize = 64;
const ROUNDS: u32 = 4;
/// Fewer different tokens than this among [`JUDGED`] are a collapse.
const DIFFERENT: usize = 8;
/// Of the last 256 characters: more than 5 %.
const CHARACTERS: u32 = 256;
const REPLACED: u32 = 13;

type Verdict = Arc<AtomicU8>;

/// The verdicts on the streams of now.
#[derive(Debug, Clone, Default)]
pub(crate) struct Verdicts(Arc<Mutex<Vec<(u64, Verdict)>>>);

impl Verdicts {
    fn all(&self) -> std::sync::MutexGuard<'_, Vec<(u64, Verdict)>> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    pub fn watch(&self, request: u64) -> TokenWatch {
        let verdict = Verdict::default();
        self.all().push((request, verdict.clone()));
        TokenWatch { request, verdict, all: self.clone(), ids: [0; KEPT], seen: 0, runs: [0; PERIODS], replaced: [0; 4], characters: 0 }
    }

    /// The requests that have a verdict.
    pub fn of_now(&self, out: &mut Vec<(u64, u8)>) {
        out.clear();
        out.extend(self.all().iter().map(|(id, v)| (*id, v.load(Relaxed))).filter(|(_, v)| *v != 0));
    }
}

/// Watches one stream for as long as it exists. The ids stay in here.
pub struct TokenWatch {
    request: u64,
    verdict: Verdict,
    all: Verdicts,
    ids: [u32; KEPT],
    seen: usize,
    /// For each period `p`: how many ids in a row, up to the last one, equal the id `p` places before them.
    runs: [u32; PERIODS],
    /// The last 256 characters, a bit each: whether it is U+FFFD.
    replaced: [u64; 4],
    characters: u32,
}

impl TokenWatch {
    /// The ids that the stream has got.
    pub fn tokens(&mut self, ids: &[u32]) {
        for &id in ids {
            for (i, run) in self.runs.iter_mut().enumerate().take(self.seen) {
                let before = self.ids[(self.seen - i - 1) % KEPT];
                *run = if before == id { run.saturating_add(1) } else { 0 };
            }
            self.ids[self.seen % KEPT] = id;
            self.seen += 1;
        }
        // A loop of p tokens that has a run of n covers n + p tokens.
        let round = |(i, run): (usize, &u32)| *run > 0 && run.saturating_add(i as u32 + 1) >= (JUDGED as u32).max(ROUNDS * (i as u32 + 1));
        self.tell(REPEATS, self.runs.iter().enumerate().any(round));
        self.tell(COLLAPSED, self.seen >= JUDGED && !self.different());
    }

    /// Whether the ids that are judged hold [`DIFFERENT`] ones.
    fn different(&self) -> bool {
        let (mut found, mut n) = ([0u32; DIFFERENT], 0);
        for i in 1..=JUDGED {
            let id = self.ids[(self.seen - i) % KEPT];
            if !found[..n].contains(&id) {
                found[n] = id;
                n += 1;
                if n == DIFFERENT {
                    return true;
                }
            }
        }
        false
    }

    /// The text that the stream has got.
    pub fn text(&mut self, piece: &str) {
        for c in piece.chars() {
            let [a, b, c_, d] = self.replaced;
            self.replaced = [a << 1 | (c == char::REPLACEMENT_CHARACTER) as u64, b << 1 | a >> 63, c_ << 1 | b >> 63, d << 1 | c_ >> 63];
            self.characters = self.characters.saturating_add(1);
        }
        let replaced: u32 = self.replaced.iter().map(|w| w.count_ones()).sum();
        self.tell(UNREADABLE, self.characters >= CHARACTERS && replaced >= REPLACED);
    }

    fn tell(&self, what: u8, is: bool) {
        // This task alone writes, and nearly always there is nothing to write.
        let old = self.verdict.load(Relaxed);
        let new = if is { old | what } else { old & !what };
        if new != old {
            self.verdict.store(new, Relaxed);
        }
    }
}

/// Without the ids: they are the answer.
impl std::fmt::Debug for TokenWatch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TokenWatch").field("request", &self.request).field("verdict", &self.verdict).finish_non_exhaustive()
    }
}

impl Drop for TokenWatch {
    fn drop(&mut self) {
        self.all.all().retain(|(id, v)| *id != self.request || !Arc::ptr_eq(v, &self.verdict));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const PROSE: &str = "The harbour was quiet when the first boat came in. Two people stood on the quay, one of them with a lamp, and \
        neither spoke until the rope was fast. Later they would tell the story in different ways: that the sea had been flat, that it had \
        not; that the captain had waved, or only lifted a hand against the light. What nobody disputed was the cargo. There were forty \
        crates of oranges, nine of lemons, a piano without its lid, and a letter for the schoolteacher, who had stopped expecting one. \
        \"You will want to read it alone,\" said the captain. The teacher did not. The letter was opened there, under the lamp, and read \
        aloud from the first line to the last, and by the end of it half the town had come down to listen. It was not good news, exactly. \
        It was the kind of news that makes people move closer to each other and then find, a little later, that they are hungry. So the \
        crates were opened too, and the piano was carried up the hill by eleven people and a dog, which mostly ran ahead. By morning the \
        boat had gone, and the tide had taken the peel. For years afterwards the children of the town could play one tune each, always the \
        same one, badly, and would say that it came from the sea.";

    /// Words, marks and white space, each with an id of its own: about as long as the tokens of a real tokenizer.
    fn ids(text: &str) -> Vec<u32> {
        let mut out = vec![];
        let mut rest = text;
        while let Some(first) = rest.chars().next() {
            let class = |c: char| {
                if c.is_alphanumeric() || c == '_' {
                    0
                } else if c.is_whitespace() {
                    1
                } else {
                    2
                }
            };
            let same = |(i, c): &(usize, char)| class(*c) != class(first) || class(first) == 2 && *i > 0 || *i >= 8;
            let end = rest.char_indices().find(same).map_or(rest.len(), |(i, _)| i);
            out.push(rest[..end].bytes().fold(7, |h: u32, b| h.wrapping_mul(16_777_619) ^ b as u32));
            rest = &rest[end..];
        }
        out
    }

    /// The verdicts that a stream has had at any time.
    fn verdicts(ids: &[u32]) -> u8 {
        let all = Verdicts::default();
        let mut w = all.watch(1);
        ids.iter().fold(0, |seen, &id| {
            w.tokens(&[id]);
            seen | w.verdict.load(Relaxed)
        })
    }

    #[test]
    fn prose_and_code_get_no_verdict() {
        assert!(ids(PROSE).len() > 400);
        let code = [
            include_str!("watch.rs"),
            include_str!("requests.rs"),
            include_str!("schema.rs"),
            include_str!("gpu.rs"),
            include_str!("../tests/data/frame.json"),
        ];
        for text in code.into_iter().chain([PROSE]) {
            assert_eq!(verdicts(&ids(text)), 0, "{}", &text[..60]);
        }
    }

    #[test]
    fn loops_of_1_7_and_64_tokens_are_seen_once_they_have_gone_on() {
        for period in [1usize, 7, 64] {
            let all = Verdicts::default();
            let mut w = all.watch(9);
            w.tokens(&ids(PROSE)[..200]);
            let looped = |i: usize| 1_000_000 + (i % period) as u32;
            let needs = 128.max(4 * period);
            for i in 0..needs {
                assert_eq!(w.verdict.load(Relaxed) & REPEATS, 0, "{period}, after {i}");
                w.tokens(&[looped(i)]);
            }
            assert_eq!(w.verdict.load(Relaxed) & REPEATS, REPEATS, "{period}");
            assert_eq!(w.verdict.load(Relaxed) & COLLAPSED != 0, period < 8, "{period}");
            let mut told = vec![];
            all.of_now(&mut told);
            assert_eq!(told, [(9, w.verdict.load(Relaxed))]);
            w.tokens(&[5]);
            assert_eq!(w.verdict.load(Relaxed) & REPEATS, 0, "the loop has ended");
            drop(w);
            all.of_now(&mut told);
            assert_eq!((told.len(), all.all().len()), (0, 0), "the stream has ended");
        }
    }

    /// Every verdict against its definition, whatever follows whatever and however many tokens come at once.
    #[test]
    fn the_verdicts_are_those_of_a_look_at_the_whole_answer() {
        let mut dice = crate::testing::Dice(0x2545_F491_4F6C_DD1D);
        let mut seen = [0; 4];
        for _ in 0..40 {
            let (all, mut ids, mut text) = (Verdicts::default(), vec![], vec![]);
            let mut w = all.watch(1);
            while ids.len() < 1_200 {
                let mut some = |n: u64, different: u64| (0..n).map(|_| dice.roll(different) as u32).collect::<Vec<_>>();
                // Tokens in no order, few or many different ones, or a loop that breaks off somewhere.
                let part = match some(1, 4)[0] {
                    0 => some(150, 7),
                    1 => some(150, 9),
                    2 => some(40, 5_000),
                    _ => {
                        let longest = [7, 70][some(1, 2)[0] as usize];
                        let period = 1 + some(1, longest)[0] as usize;
                        let round = some(period as u64, 5_000);
                        let long = some(1, 5 * period as u64 + 200)[0] as usize;
                        round.into_iter().cycle().take(long).collect()
                    }
                };
                for piece in part.chunks(1 + dice.roll(40) as usize) {
                    w.tokens(piece);
                    ids.extend_from_slice(piece);
                    let last = |n: usize| ids.len().checked_sub(n).map(|from| &ids[from..]);
                    let repeats = (1..=64).any(|p| last((4 * p).max(128)).is_some_and(|t| t.iter().zip(&t[p..]).all(|(a, b)| a == b)));
                    let collapsed = last(128).is_some_and(|t| t.iter().collect::<std::collections::BTreeSet<_>>().len() < 8);
                    let verdict = w.verdict.load(Relaxed);
                    assert_eq!((verdict & REPEATS != 0, verdict & COLLAPSED != 0), (repeats, collapsed), "after {} tokens", ids.len());
                    seen[(verdict & 3) as usize] += 1;
                }
                // Text with more or fewer characters that cannot be shown.
                let one_in = 2 + dice.roll(40);
                let piece: String = (0..dice.roll(200)).map(|_| if dice.roll(one_in) == 0 { '\u{fffd}' } else { 'é' }).collect();
                w.text(&piece);
                text.extend(piece.chars());
                let bad = text.iter().rev().take(256).filter(|c| **c == '\u{fffd}').count();
                assert_eq!(w.verdict.load(Relaxed) & UNREADABLE != 0, text.len() >= 256 && bad * 20 > 256, "{bad} of the last 256");
            }
        }
        assert!(seen.iter().all(|n| *n > 50), "each verdict came often: {seen:?}");
    }

    #[test]
    fn a_loop_without_end_does_not_wrap() {
        let mut w = Verdicts::default().watch(9);
        w.tokens(&[7; 200]);
        w.runs = [u32::MAX - 1; PERIODS];
        for _ in 0..3 {
            w.tokens(&[7]);
            assert_eq!(w.verdict.load(Relaxed) & REPEATS, REPEATS);
        }
    }

    #[test]
    fn a_watch_that_is_printed_says_nothing_about_the_answer() {
        let mut w = Verdicts::default().watch(9);
        w.tokens(&[777_777; 200]);
        assert_eq!(format!("{w:?}"), "TokenWatch { request: 9, verdict: 3, .. }");
    }

    #[test]
    fn few_different_tokens_are_a_collapse_without_a_loop() {
        // xorshift: seven tokens, or eight, in no order.
        let mix = |different: u64| {
            let mut s = 88_172_645_463_325_252u64;
            let mut next = || {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                (s % different) as u32
            };
            (0..600).map(|_| next()).collect::<Vec<_>>()
        };
        assert_eq!((verdicts(&mix(7)), verdicts(&mix(8)[..]) & REPEATS), (COLLAPSED, 0));
        assert_eq!(verdicts(&mix(40)), 0);
        assert_eq!(verdicts(&[3; 127]), 0, "too short to say");
    }

    #[test]
    fn text_with_more_than_a_twentieth_of_replaced_characters_is_unreadable() {
        let unreadable = |text: &str| {
            let all = Verdicts::default();
            let mut w = all.watch(1);
            text.chars().for_each(|c| w.text(c.encode_utf8(&mut [0; 4])));
            w.verdict.load(Relaxed) == UNREADABLE
        };
        let every = |n: usize, len: usize| (0..len).map(|i| if i % n == 0 { '\u{fffd}' } else { 'é' }).collect::<String>();
        assert!(!unreadable(PROSE) && !unreadable(&every(2, 255)));
        assert!(unreadable(&every(19, 256)), "14 of 256");
        assert!(!unreadable(&every(22, 256)), "12 of 256");
        assert!(!unreadable(&(every(2, 300) + &"a".repeat(260))), "it is over");
    }
}
