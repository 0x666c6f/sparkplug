//! The tokenizer against one written here from its description: the pattern goes through the regex engine, and each
//! piece is merged by looking at every pair before every merge. The vocabularies are random, so ranks say nothing about
//! lengths, and tokens are halves of characters, no text at all, or beyond the reach of any merge.
//!
//! `TOKENIZER_FUZZ=n` tries n times as many texts, and `TOKENIZER_SEED` others.
use std::collections::HashMap;
use std::time::Duration;

use sparkplug_core::tokenizer::Tokenizer;
use sparkplug_format::fixture::Rng;
use sparkplug_format::tekken::TEKKEN_PATTERN;
use sparkplug_format::toktab::{IdLayout, Special, TokTab};
use sparkplug_format::Tekken;

fn setting(name: &str, otherwise: u64) -> u64 {
    std::env::var(name).ok().map_or(otherwise, |v| v.parse().unwrap_or_else(|_| panic!("{name} is a number")))
}

fn below(rng: &mut Rng, n: usize) -> usize {
    (rng.next_u64() % n as u64) as usize
}

// Not `of: &'a [T]`: where a `&str` is wanted, rustc 1.85 then looks for a `[str]`.
fn pick<'a, T>(rng: &mut Rng, of: &'a (impl AsRef<[T]> + ?Sized)) -> &'a T {
    let of = of.as_ref();
    &of[below(rng, of.len())]
}

const SPECIALS: [&str; 4] = ["<unk>", "<s>", "</s>", "[INST]"];

/// What texts and tokens are made of: letters of each case and none, marks, numerals of three kinds, blanks of every
/// kind, line ends, characters of two to four bytes, the ends of contractions, and names of control tokens.
const PARTS: [&str; 56] = [
    "a",
    "b",
    "ab",
    "the",
    "ing",
    "X",
    "Qu",
    "s",
    "'s",
    "'LL",
    "'",
    "’s",
    "1",
    "23",
    "456",
    "٣",
    "Ⅷ",
    "½",
    " ",
    "  ",
    "\t",
    "\n",
    "\r\n",
    "\r",
    "\u{b}",
    "\u{85}",
    "\u{a0}",
    "\u{2028}",
    "\u{3000}",
    "\u{200b}",
    ".",
    "!!",
    "/",
    "_",
    "-",
    "{\"",
    "\": ",
    "é",
    "e\u{301}",
    "\u{301}",
    "ß",
    "ǅ",
    "ı",
    "中",
    "文字",
    "한",
    "ก็",
    "😀",
    "👩\u{200d}👧",
    "\u{10ffff}",
    "\0",
    "\u{7f}",
    "[INST]",
    "</s>",
    "<s>",
    "[TOOL_CALLS]",
];

fn text(rng: &mut Rng, parts: usize) -> String {
    // Few different parts in some texts, so that merges abound and equal ranks meet.
    let few: Vec<&str> = (0..1 + below(rng, 5)).map(|_| *pick(rng, &PARTS)).collect();
    let narrow = below(rng, 3) == 0;
    (0..parts).map(|_| if narrow { *pick(rng, &few) } else { *pick(rng, &PARTS) }).collect()
}

/// One word of 200 to 500 bytes. The merges of a long piece go another way than those of a short one.
fn long_word(rng: &mut Rng) -> String {
    let few: Vec<&str> = (0..1 + below(rng, 4)).map(|_| *pick(rng, &["a", "b", "ab", "the", "ing", "X", "é", "ß", "中", "文字", "한", "ı"])).collect();
    let bytes = 200 + below(rng, 300);
    let mut out = String::new();
    while out.len() < bytes {
        out.push_str(pick(rng, &few));
    }
    out
}

fn vocabulary(rng: &mut Rng) -> Vec<Vec<u8>> {
    let mut tokens: Vec<Vec<u8>> = (0..=255u8).map(|b| vec![b]).collect();
    for _ in 0..200 + below(rng, 600) {
        let token = match below(rng, 10) {
            // Two that are there already, as training makes them.
            0..=6 => {
                let two = [pick(rng, &tokens).clone(), pick(rng, &tokens).clone()];
                two.concat()
            }
            7 | 8 => pick(rng, &PARTS).as_bytes().to_vec(),
            // One that no merge may come to.
            _ if below(rng, 4) == 0 => long_word(rng).into_bytes(),
            _ => {
                let parts = 1 + below(rng, 120);
                text(rng, parts).into_bytes()
            }
        };
        if token.len() < 700 && !tokens.contains(&token) {
            tokens.push(token);
        }
    }
    for i in (1..tokens.len()).rev() {
        tokens.swap(i, below(rng, i + 1));
    }
    tokens
}

fn tokenizer(tokens: &[Vec<u8>]) -> Tekken {
    let mut offsets = vec![0];
    let mut bytes = vec![];
    for t in tokens {
        bytes.extend(t);
        offsets.push(bytes.len() as u32);
    }
    let special = |(id, text): (u32, &&str)| Special { id, is_control: true, is_text: false, text: text.to_string() };
    let specials = (0..).zip(&SPECIALS).map(special).collect();
    let tab = TokTab { layout: IdLayout::SpecialsFirst, offsets, bytes, specials, pattern: TEKKEN_PATTERN.into() };
    assert_eq!(TokTab::decode(&tab.encode()).unwrap(), tab);
    Tekken::from_toktab(tab).unwrap()
}

/// Byte pair encoding by its description: of all neighbours the two whose join has the lowest rank, the first of
/// equals, become one, until no join is a token.
fn merged(ranks: &HashMap<&[u8], u32>, piece: &[u8]) -> Vec<u32> {
    if let Some(rank) = ranks.get(piece) {
        return vec![*rank];
    }
    let mut ends: Vec<usize> = (0..=piece.len()).collect();
    loop {
        let joins = ends.windows(3).enumerate().filter_map(|(i, w)| Some((*ranks.get(&piece[w[0]..w[2]])?, i)));
        let Some((_, i)) = joins.min() else { break };
        ends.remove(i + 1);
    }
    ends.windows(2).map(|w| ranks[&piece[w[0]..w[1]]]).collect()
}

fn encode(t: &Tekken, text: &str) -> Vec<u32> {
    let mut out = vec![];
    t.encode(text, &mut out);
    out
}

/// What a stream of these ids shows, and that it never shows half a character before the other half may still come.
fn streamed(t: &Tekken, ids: &[u32]) -> String {
    let mut d = t.decode_stream();
    let mut out: String = ids.iter().map(|&i| d.push(i)).collect();
    out.push_str(&d.finish());
    out
}

#[test]
fn a_text_has_the_tokens_of_the_description_and_they_are_the_text() {
    let mut rng = Rng::new(1 + 1000 * setting("TOKENIZER_SEED", 0));
    let (mut texts, mut tokens_seen, mut long) = (0u64, 0usize, 0usize);
    for _ in 0..24 * setting("TOKENIZER_FUZZ", 1) {
        let tokens = vocabulary(&mut rng);
        let ranks: HashMap<&[u8], u32> = tokens.iter().zip(0..).map(|(t, rank)| (t.as_slice(), rank)).collect();
        let t = tokenizer(&tokens);
        let first = t.toktab().first_regular();
        let engine = fancy_regex::Regex::new(TEKKEN_PATTERN).unwrap();
        for i in 0..60 {
            let parts = if i % 20 == 0 { 600 } else { 1 + below(&mut rng, 40) };
            let mut text = text(&mut rng, parts);
            // Some are one of the tokens that merges do not come to.
            if i % 7 == 0 {
                if let Ok(token) = std::str::from_utf8(pick(&mut rng, &tokens)) {
                    text = token.to_owned();
                }
            }
            if i % 15 == 1 {
                let long: Vec<&str> = tokens.iter().filter(|t| t.len() >= 256).filter_map(|t| std::str::from_utf8(t).ok()).collect();
                // A long token as it is, a long token and more, or a word that is none.
                text = match below(&mut rng, 4) {
                    0 if !long.is_empty() => pick(&mut rng, &long).to_string(),
                    1 if !long.is_empty() => format!("{}{}", pick(&mut rng, &long), pick(&mut rng, &["a", "ing", " ", "."])),
                    _ => long_word(&mut rng),
                };
            }
            let mut want = vec![];
            let mut at = 0;
            for m in engine.find_iter(&text) {
                let m = m.unwrap();
                assert_eq!(m.start(), at, "the pattern leaves nothing out");
                want.extend(merged(&ranks, m.as_str().as_bytes()).iter().map(|r| r + first));
                long += (m.as_str().len() >= 256) as usize;
                at = m.end();
            }
            assert_eq!(at, text.len());
            let got = encode(&t, &text);
            assert_eq!(got, want, "{text:?}");
            assert!(got.iter().all(|&id| !t.is_special(id)), "a control token out of {text:?}");
            assert_eq!(streamed(&t, &got), text);
            assert_eq!(got.iter().flat_map(|&id| t.token_bytes(id)).collect::<Vec<u8>>(), text.as_bytes());
            texts += 1;
            tokens_seen += got.len();
        }
        // Any ids at all, control tokens and ids beyond the vocabulary among them: the text that their bytes are.
        for _ in 0..40 {
            let ids: Vec<u32> = (0..below(&mut rng, 30)).map(|_| below(&mut rng, t.vocab_size() as usize + 3) as u32).collect();
            let bytes: Vec<u8> = ids.iter().filter(|&&id| id < t.vocab_size()).flat_map(|&id| t.token_bytes(id)).collect();
            assert_eq!(streamed(&t, &ids), String::from_utf8_lossy(&bytes), "{ids:?}");
        }
    }
    println!("{texts} texts, {tokens_seen} tokens, {long} pieces of 256 bytes or more");
    assert!(tokens_seen > 10_000 && long > 20, "too few of something: {tokens_seen} tokens, {long} long pieces");
}

/// The processor time of this thread, which other programs do not take part in.
fn processor_time() -> Duration {
    let stat = std::fs::read_to_string("/proc/thread-self/schedstat").expect("Linux says how long a thread has run");
    Duration::from_nanos(stat.split(' ').next().unwrap().parse().unwrap())
}

/// Texts of one part again and again, in which every place may be the beginning of a long run: a splitter that looks
/// ahead at each of them, or a merge that looks at all pairs, takes hours for these.
#[test]
fn the_time_for_a_text_grows_with_its_length_and_not_faster() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../tests/golden/ttok/tekken_mini.json");
    let tab = TokTab::from_tekken_json(&std::fs::read(path).unwrap()).unwrap();
    let mut slowest = (Duration::ZERO, String::new());
    let t = Tekken::from_toktab(tab).unwrap();
    for (a, b) in PARTS.iter().flat_map(|a| ["", " ", "\n", "x", "1", "\u{301}"].iter().map(move |b| (*a, *b))) {
        let unit = format!("{a}{b}");
        let text = unit.repeat((128 << 10) / unit.len()) + "z";
        let before = processor_time();
        let ids = encode(&t, &text);
        let took = processor_time() - before;
        assert!(!ids.is_empty());
        if took > slowest.0 {
            slowest = (took, format!("{unit:?}"));
        }
        assert!(took < Duration::from_secs(4), "{took:?} for 128 KiB of {unit:?}");
    }
    println!("at most {:?} for 128 KiB, of {}", slowest.0, slowest.1);
}
