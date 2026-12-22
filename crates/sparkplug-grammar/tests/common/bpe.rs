//! A vocabulary like those that byte-pair encoding learns from text and code, made up from a fixed
//! seed, and a tokenizer for it.
#![allow(dead_code)]

use super::Rng;
use std::collections::{HashMap, HashSet};

/// Control tokens at the beginning, as Tekken has them: they have no bytes.
pub const CONTROL: usize = 1000;

/// `size` tokens. The pieces are what the usual splitting rules let grow together: a run of
/// letters with at most one other character before it, up to three digits, a run of punctuation
/// with a space before it and line ends after it, and whitespace.
pub fn vocabulary(size: usize) -> Vec<Vec<u8>> {
    let mut rng = Rng(131_072);
    let mut vocab: Vec<Vec<u8>> = vec![vec![]; CONTROL];
    let mut known: HashSet<Vec<u8>> = HashSet::new();
    let mut add = |vocab: &mut Vec<Vec<u8>>, token: Vec<u8>| {
        if vocab.len() < size && known.insert(token.clone()) {
            vocab.push(token);
        }
    };
    (0..=255).for_each(|b| add(&mut vocab, vec![b]));
    whitespace(|t| add(&mut vocab, t.into()));
    for n in 0..1000 {
        for text in [format!("{n}"), format!("{n:02}"), format!("{n:03}")] {
            add(&mut vocab, text.into());
        }
    }
    for text in JSON_LIKE {
        for before in ["", " "] {
            for after in ["", "\n", "\n\n"] {
                add(&mut vocab, format!("{before}{text}{after}").into());
            }
        }
    }
    let share = |of_a_thousand: usize| size * of_a_thousand / 1000;
    let until = size.min(vocab.len() + share(40));
    while vocab.len() < until {
        add(&mut vocab, punctuation(&mut rng).into());
    }
    let until = size.min(vocab.len() + share(250));
    while vocab.len() < until {
        add(&mut vocab, foreign(&mut rng));
    }
    for word in ENGLISH.iter().flat_map(|line| line.split(' ')) {
        for text in [word.to_string(), format!(" {word}"), capital(word), format!(" {}", capital(word)), format!("\"{word}"), format!("_{word}")] {
            add(&mut vocab, text.into());
        }
    }
    while vocab.len() < size {
        let word = word(&mut rng);
        for _ in 0..1 + rng.below(3) {
            let text = match rng.below(24) {
                0..=10 => format!(" {word}"),
                11..=14 => word.clone(),
                15 | 16 => format!(" {}", capital(&word)),
                17 | 18 => capital(&word),
                19 => word.to_uppercase(),
                20 => format!("_{word}"),
                _ => format!("{}{word}", *rng.pick(&['.', '"', '(', '-', '/', ':', '\t', '\'', '{', '[', '<', '=', '@', '#', '$', '\\', '*', '>'])),
            };
            add(&mut vocab, text.into());
        }
    }
    vocab
}

fn whitespace(mut add: impl FnMut(String)) {
    for n in (2..=64).chain([72, 80, 96, 128]) {
        add(" ".repeat(n));
    }
    for tabs in 2..=16 {
        add("\t".repeat(tabs));
    }
    for lines in 1..=6 {
        for spaces in 0..=24 {
            add(format!("{}{}", "\n".repeat(lines), " ".repeat(spaces)));
        }
        for tabs in 1..=8 {
            add(format!("{}{}", "\n".repeat(lines), "\t".repeat(tabs)));
        }
        add("\r\n".repeat(lines));
        add(format!(" {}", "\n".repeat(lines)));
    }
}

/// Runs of punctuation that JSON and code are full of.
const JSON_LIKE: [&str; 72] = [
    "{\"",
    "\":",
    "\",",
    "\"}",
    "\"]",
    "},",
    "}}",
    "}]",
    "]}",
    "],",
    "[{",
    "{}",
    "[]",
    "\"\"",
    "\":\"",
    "\",\"",
    "\":{\"",
    "\":[\"",
    "\":[{\"",
    "\"},{\"",
    "\"},\"",
    "\"],\"",
    "\"}}",
    "\"}]",
    "\"]}",
    "\"}}}",
    "}},",
    "}],",
    "]},",
    "],\"",
    "},{\"",
    "},\"",
    "{{",
    "[[",
    "]]",
    "[\"",
    "[\"\"",
    "\"\",",
    "\"\"}",
    "\":\"\",\"",
    "\":\"\"",
    "\":-",
    "\":[],\"",
    "\":{},\"",
    "\":[",
    "\":{",
    "\":\"/",
    "\":\"\\",
    "\\\"",
    "\\\",",
    "\\\":",
    "\\\":\\\"",
    "\\\",\\\"",
    "\\\\",
    "\\n",
    "\\n\\n",
    "\\t",
    "\\u",
    "\\\\\"",
    "...\"",
    ".\"",
    "?\"",
    "!\"",
    ",\"",
    ":\"",
    ")\"",
    ".\",",
    ".\"}",
    "=\"",
    "('",
    "('\"",
    "\");",
];

fn punctuation(rng: &mut Rng) -> String {
    let marks = b"\"\"\"\"''(()))[[]]{{}}<>::::;,,,,....!?--==++**//\\\\||&%$#@~`_^";
    let mut text = String::new();
    if rng.one_in(4) {
        text.push(' ');
    }
    let len = 2 + rng.below(3) + rng.below(3) * rng.below(2);
    let one = *rng.pick(marks) as char;
    for _ in 0..len {
        // Often the same one again, as in a line of dashes.
        text.push(if rng.one_in(3) { one } else { *rng.pick(marks) as char });
    }
    text += *rng.pick(&["", "", "", "", "\n", "\n\n"]);
    text
}

fn word(rng: &mut Rng) -> String {
    let begin =
        ["", "b", "c", "d", "f", "g", "h", "j", "k", "l", "m", "n", "p", "r", "s", "t", "v", "w", "st", "tr", "pr", "ch", "sh", "th", "cl", "pl", "gr", "qu"];
    let middle = ["a", "e", "i", "o", "u", "ea", "io", "ou", "ai", "ee", "y"];
    let end = ["", "", "n", "r", "s", "t", "l", "m", "d", "ng", "nt", "st", "ck", "ss", "ct", "x"];
    let syllables = 1 + rng.below(3) + rng.below(2);
    (0..syllables).map(|_| format!("{}{}{}", rng.pick(&begin), rng.pick(&middle), rng.pick(&end))).collect()
}

fn capital(word: &str) -> String {
    let mut chars = word.chars();
    chars.next().map_or(String::new(), |c| c.to_uppercase().chain(chars).collect())
}

/// Text in other alphabets, and now and then a piece of a character.
fn foreign(rng: &mut Rng) -> Vec<u8> {
    let from = |rng: &mut Rng, lo: u32, hi: u32| char::from_u32(lo + rng.below((hi - lo) as usize) as u32).unwrap();
    let (lo, hi, most) = *rng.pick(&[
        (0xe0, 0x100, 0),
        (0x3b1, 0x3ca, 7),
        (0x430, 0x450, 9),
        (0x430, 0x450, 9),
        (0x627, 0x64b, 6),
        (0x905, 0x940, 4),
        (0xe01, 0xe31, 4),
        (0x3041, 0x3097, 4),
        (0x4e00, 0x9fa5, 3),
        (0x4e00, 0x9fa5, 3),
        (0xac00, 0xd7a4, 3),
        (0x1f300, 0x1f650, 1),
    ]);
    let mut text = if rng.one_in(2) { String::from(" ") } else { String::new() };
    if most == 0 {
        // A word with an accent in it.
        let word = word(rng);
        let at = rng.below(word.len());
        text += &word[..at];
        text.push(from(rng, lo, hi));
        text += &word[at..];
    } else {
        (0..1 + rng.below(most)).for_each(|_| text.push(from(rng, lo, hi)));
    }
    let mut bytes = text.into_bytes();
    if rng.one_in(20) {
        // The bytes of a character need not all have grown together.
        bytes.pop();
        if rng.one_in(2) && bytes.len() > 1 {
            bytes.remove(0);
        }
    }
    bytes
}

/// Words of the documents that are measured, so that they are tokens as they would be.
const ENGLISH: [&str; 12] = [
    "the of and to in is that for it as was with be by on not he his but at are this have from or had an they which one you were her all she there would their",
    "we him been has when who will more no if out so said what up its about into than them can only other new some could time these two may then do first any my now",
    "such like our over man me even most made after also did many before must through back years where much your way well down should because each just those people",
    "location city state country unit celsius fahrenheit temperature weather forecast name title description address street postal code email phone date start end",
    "query search result results filter limit offset order sort type value values items tags status active pending closed open priority high low medium normal",
    "user users account id created updated deleted price currency amount total quantity customer product products category brand rating reviews comment comments",
    "San Francisco Paris London Berlin Tokyo New York California France Germany Japan Europe America hotel flight airport train station restaurant museum",
    "file path content line lines number string integer boolean object array null true false function return class import export default const let var public private",
    "please find attached report quarterly revenue growth increased compared previous quarter driven strong demand cloud services margins remained stable despite",
    "higher costs outlook next year remains positive although uncertainty persists several markets management expects further investment research development team",
    "message subject body sender recipient reply forward meeting agenda schedule calendar event reminder notes summary action owner deadline project task",
    "quick brown fox jumps lazy dog lorem ipsum dolor sit amet hello world example test sample data model language system prompt response answer question",
];

/// Cuts text into tokens, each the longest that fits.
pub struct Tokenizer {
    ids: HashMap<Vec<u8>, u32>,
    longest: usize,
}

impl Tokenizer {
    pub fn new(vocab: &[Vec<u8>]) -> Tokenizer {
        let ids = vocab.iter().enumerate().filter(|(_, t)| !t.is_empty()).map(|(id, t)| (t.clone(), id as u32)).collect();
        Tokenizer { ids, longest: vocab.iter().map(Vec::len).max().unwrap_or(0) }
    }

    /// # Panics
    /// If a byte of the text is no token.
    pub fn encode(&self, mut text: &[u8]) -> Vec<u32> {
        let mut out = vec![];
        while !text.is_empty() {
            let fits = (1..=self.longest.min(text.len())).rev().find_map(|n| self.ids.get(&text[..n]).map(|id| (*id, n)));
            let (id, n) = fits.expect("every byte is a token");
            out.push(id);
            text = &text[n..];
        }
        out
    }
}
