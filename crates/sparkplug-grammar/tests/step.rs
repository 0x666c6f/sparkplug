//! The masks of a step are those of decoders that went there one by one, whatever was made ahead and
//! in which order. And an engine that uses them writes what a plain decoder writes.
#[path = "common/bpe.rs"]
mod bpe;
mod common;
#[path = "common/tagged.rs"]
mod tagged;

use common::*;
use serde_json::Value as Schema;
use sparkplug_core::sampler::{sample_candidates, Sampled};
use sparkplug_grammar::*;
use std::sync::Arc;
use std::time::Duration;
use tagged::*;

/// `GRAMMAR_FUZZ=n` tries n times as much, and `GRAMMAR_SEED` other things.
fn setting(name: &str, default: usize) -> usize {
    std::env::var(name).map_or(default, |v| v.parse().expect("a number"))
}

fn seed(of: u64) -> Rng {
    Rng(of + 1000 * setting("GRAMMAR_SEED", 0) as u64)
}

/// Control tokens of the vocabulary that end a text.
const TERMINATORS: [u32; 2] = [2, 9];
/// More time than any step takes.
const LONG: Duration = Duration::from_secs(3600);

fn grammar(rng: &mut Rng) -> (Schema, Arc<Grammar>) {
    loop {
        let schema = document(rng);
        let options = if rng.one_in(3) { GrammarOptions::complete() } else { GrammarOptions::canonical() };
        let (text, options) = (schema.to_string(), GrammarOptions { max_depth: 5, ..options });
        let tags = rng.one_in(4).then(|| *rng.pick(&[Tags::Qwen4, Tags::Muse]));
        let grammar = tags.map_or_else(|| Grammar::json_schema(&text, &options), |tags| Grammar::tagged_arguments(&text, &options, tags));
        if let Ok(grammar) = grammar {
            return (schema, Arc::new(grammar));
        }
    }
}

/// One stream of an engine: its session, and what it has written.
struct Stream {
    schema: Schema,
    grammar: Arc<Grammar>,
    session: SpecGrammarSession,
    text: Vec<u32>,
}

impl Stream {
    fn new(rng: &mut Rng, index: &Arc<VocabMaskIndex>) -> Stream {
        let (schema, grammar) = grammar(rng);
        let session = SpecGrammarSession::new(&grammar, index, &TERMINATORS);
        Stream { schema, grammar, session, text: vec![] }
    }

    /// The mask after some more tokens, by a decoder that starts at the beginning. None if they do
    /// not follow, or if there is nothing after them.
    fn plainly(&self, drafts: &[u32]) -> Option<(Vec<u64>, Allowed)> {
        let mut fresh = SpecGrammarSession::new(&self.grammar, self.session.index(), &TERMINATORS);
        if !self.text.iter().chain(drafts).all(|t| fresh.commit(&[*t])) || fresh.is_ended() {
            return None;
        }
        let mut mask = vec![u64::MAX; fresh.index().words()];
        let allowed = fresh.mask(&mut mask);
        Some((mask, allowed))
    }

    /// Drafts of which most can follow.
    fn drafts(&self, rng: &mut Rng, most: usize) -> Vec<u32> {
        let mut drafts = vec![];
        for _ in 0..rng.below(most + 1) {
            let can: Vec<u32> = self.plainly(&drafts).map_or(vec![], |(mask, _)| mask_tokens(&mask).collect());
            drafts.push(match rng.below(12) {
                0 => rng.below(self.session.index().tokens()) as u32,
                1 => *rng.pick(&TERMINATORS),
                _ if can.is_empty() => 5000,
                _ => *rng.pick(&can),
            });
        }
        drafts
    }
}

#[test]
fn a_row_of_a_step_has_the_mask_of_a_decoder_that_went_there() {
    let mut rng = seed(51);
    let index = Arc::new(VocabMaskIndex::new(&bpe::vocabulary(6000)));
    let rows = 8;
    let mut masks = StepMasks::new(&index, MAX_STREAMS, rows);
    let (mut there, mut not_there, mut whole, mut part) = (0, 0, 0, 0);
    for _ in 0..200 * setting("GRAMMAR_FUZZ", 1) {
        let mut streams: Vec<Stream> = (0..1 + rng.below(MAX_STREAMS)).map(|_| Stream::new(&mut rng, &index)).collect();
        // Which row of the memory a stream has does not matter, as long as it is its own.
        let mut place: Vec<usize> = (0..MAX_STREAMS).collect();
        rng.shuffle(&mut place);
        for _ in 0..4 {
            let drafts: Vec<Vec<u32>> = streams.iter().map(|s| s.drafts(&mut rng, rows - 1)).collect();
            let budget = *rng.pick(&[LONG, LONG, Duration::ZERO, Duration::from_micros(30), Duration::from_micros(200)]);
            // Now and then nothing is prepared, or not all.
            let left_out = *rng.pick(&[0, 0, 3, 1]);
            let mut windows: Vec<StepWindow> = streams
                .iter_mut()
                .enumerate()
                .filter(|(i, _)| left_out == 0 || i % left_out != 0)
                .map(|(i, s)| StepWindow { stream: place[i], session: &mut s.session, drafts: &drafts[i] })
                .collect();
            rng.shuffle(&mut windows);
            let is_empty = windows.is_empty();
            let prepared: Vec<usize> = windows.iter().map(|w| w.stream).collect();
            let all = masks.prepare(windows, budget);
            assert!(all || budget < LONG, "there was time enough");
            assert!(!all || is_empty || budget > Duration::ZERO, "there was no time");
            whole += all as usize;
            part += !all as usize;
            // The rows in any order, and some of them again.
            for _ in 0..3 * streams.len() {
                let i = rng.below(streams.len());
                let before = &drafts[i][..rng.below(drafts[i].len() + 1)];
                let expected = streams[i].plainly(before);
                let late = masks.late();
                let got = masks.row(place[i], &mut streams[i].session, before);
                assert_eq!(got.map(|(mask, allowed)| (mask.to_vec(), allowed)), expected, "after {before:?} for {}", streams[i].schema);
                if prepared.contains(&place[i]) {
                    let is_late = masks.late() > late;
                    assert!(!(all && is_late), "it was to be made ahead");
                    assert!(is_late || budget > Duration::ZERO, "it cannot have been made ahead");
                }
                *(if expected.is_some() { &mut there } else { &mut not_there }) += 1;
            }
            // Some go on, with a draft or something else, and the others wait.
            for s in &mut streams {
                let can: Vec<u32> = s.plainly(&[]).map_or(vec![], |(mask, _)| mask_tokens(&mask).collect());
                if !can.is_empty() && !rng.one_in(4) {
                    let token = *rng.pick(&can);
                    assert!(s.session.commit(&[token]));
                    s.text.push(token);
                }
            }
        }
    }
    println!("{there} rows with a mask, {not_there} without; {whole} steps prepared, {part} in part");
    assert!(there > 2000 && not_there > 300 && whole > 60 && part > 20, "{there} {not_there} {whole} {part}");
}

/// A model whose logits depend on all tokens before and on nothing else, and which likes what
/// brings a text to its end.
struct Model {
    likes: Vec<f32>,
}

impl Model {
    fn new(vocab: &[Vec<u8>]) -> Model {
        let likes = |t: &Vec<u8>| {
            let ends = t.iter().filter(|b| b"\"}]:,0123456789".contains(b)).count() as f32 / t.len().max(1) as f32;
            6.0 * ends - 4.0 * t.iter().any(|b| b"[{ \t\n\r".contains(b)) as u8 as f32
        };
        let mut likes: Vec<f32> = vocab.iter().map(likes).collect();
        TERMINATORS.iter().for_each(|t| likes[*t as usize] = 12.0);
        Model { likes }
    }

    fn logits(&self, before: &[u32]) -> Vec<f32> {
        let mut rng = Rng(before.iter().fold(1, |h, t| Rng(h ^ *t as u64).next()));
        self.likes.iter().map(|l| l + (rng.next() >> 40) as f32 * (12.0 / (1u32 << 24) as f32)).collect()
    }
}

#[derive(Debug, Clone, Copy)]
struct Params {
    temperature: f32,
    top_p: f32,
    min_p: f32,
    seed: u64,
}

fn sample(of: &[(u32, f32)], p: Params, position: usize) -> Sampled {
    sample_candidates(of, p.temperature, 0, p.top_p, p.min_p, p.seed, position as u64)
}

/// Decodes one token per step, from all that are allowed.
fn plainly(model: &Model, stream: &mut Stream, p: Params, most: usize) {
    while stream.text.len() < most {
        let Some((mask, allowed)) = stream.plainly(&stream.text[..0]) else { break };
        if allowed.is_dead_end() {
            break;
        }
        let logits = model.logits(&stream.text);
        let of: Vec<(u32, f32)> = mask_tokens(&mask).map(|t| (t, logits[t as usize])).collect();
        let token = sample(&of, p, stream.text.len()).token;
        assert!(stream.session.commit(&[token]));
        stream.text.push(token);
    }
}

#[test]
fn an_engine_writes_the_same_whatever_its_windows_and_batches_are() {
    let mut rng = seed(52);
    let vocab = bpe::vocabulary(3000);
    let index = Arc::new(VocabMaskIndex::new(&vocab));
    let model = Model::new(&vocab);
    let (mut ended, mut accepted, mut steps) = (0, 0, 0);
    for _ in 0..80 * setting("GRAMMAR_FUZZ", 1) {
        let n = 1 + rng.below(MAX_STREAMS);
        let params: Vec<Params> = (0..n)
            .map(|_| {
                let (temperature, min_p) = *rng.pick(&[(0.0, 0.0), (0.7, 0.01), (1.0, 0.005), (1.4, 0.0)]);
                Params { temperature, top_p: *rng.pick(&[1.0, 0.9]), min_p, seed: rng.next() }
            })
            .collect();
        let most = 40;
        let mut truth: Vec<Stream> = (0..n).map(|_| Stream::new(&mut rng, &index)).collect();
        let mut streams: Vec<Stream> =
            truth.iter().map(|s| Stream { schema: s.schema.clone(), grammar: s.grammar.clone(), session: s.session.fork(), text: vec![] }).collect();
        for (stream, p) in truth.iter_mut().zip(&params) {
            plainly(&model, stream, *p, most);
            let end = stream.text.last().is_some_and(|t| TERMINATORS.contains(t));
            let text: Vec<u8> = stream.text.iter().flat_map(|t| index.bytes(*t)).copied().collect();
            let form = FORMS.into_iter().find(|form| Some(form.tags) == stream.grammar.tags());
            let conforms = match form {
                Some(form) => should_accept_call(form, &stream.grammar, &stream.schema, &text).0,
                None => should_accept(&stream.schema, &text) != Some(false),
            };
            assert!(!end || conforms, "{} for {}", text.escape_ascii(), stream.schema);
            ended += end as usize;
        }

        let k = rng.below(8);
        let mut masks = StepMasks::new(&index, n, k + 1);
        let mut found = Candidates::new();
        while streams.iter().zip(&truth).any(|(s, t)| s.text.len() < t.text.len()) {
            // The step is launched with these drafts.
            let drafts: Vec<Vec<u32>> = streams
                .iter()
                .zip(&truth)
                .map(|(s, t)| {
                    let draft = |i: usize| t.text.get(s.text.len() + i).copied().filter(|_| !rng.one_in(5)).unwrap_or(1000 + rng.below(2000) as u32);
                    (0..k).map(draft).collect()
                })
                .collect();
            // While the device works.
            let windows = streams.iter_mut().zip(&drafts).enumerate();
            masks.prepare(windows.map(|(stream, (s, drafts))| StepWindow { stream, session: &mut s.session, drafts }), *rng.pick(&[LONG, Duration::ZERO]));
            // The logits are there.
            for (i, s) in streams.iter_mut().enumerate() {
                let at = s.text.len();
                for row in 0..=k {
                    if s.text.len() == truth[i].text.len() {
                        break;
                    }
                    let Some((mask, _)) = masks.row(i, &mut s.session, &drafts[i][..row]) else { break };
                    let logits = model.logits(&s.text);
                    assert!(found.find(&logits, mask, params[i].temperature, params[i].min_p));
                    let token = sample(&found.iter().collect::<Vec<_>>(), params[i], s.text.len()).token;
                    s.text.push(token);
                    if drafts[i].get(row) != Some(&token) {
                        break;
                    }
                    accepted += 1;
                }
                assert!(s.session.commit(&s.text[at..]), "what a mask allows can follow");
            }
            steps += 1;
        }
        for (s, t) in streams.iter().zip(&truth) {
            assert_eq!(s.text, t.text, "for {}", s.schema);
        }
    }
    println!("{ended} texts ended, {accepted} drafts accepted in {steps} steps");
    assert!(ended > 40 && accepted > 500, "{ended} texts ended, {accepted} drafts accepted in {steps} steps");
}

#[test]
fn a_mask_made_for_another_place_is_not_used() {
    let words = ["[", "1", "2", ",", "]", "</s>"];
    let vocab: Vec<Vec<u8>> = words.iter().map(|w| if *w == "</s>" { vec![] } else { w.as_bytes().to_vec() }).collect();
    let index = Arc::new(VocabMaskIndex::new(&vocab));
    let schema = r#"{"type": "array", "items": {"enum": [1, 2]}, "minItems": 1}"#;
    let grammar = Arc::new(Grammar::json_schema(schema, &GrammarOptions { whitespace: Whitespace::Compact, ..GrammarOptions::canonical() }).unwrap());
    let mut session = SpecGrammarSession::new(&grammar, &index, &[5]);
    let mut masks = StepMasks::new(&index, 1, 3);
    let row = |masks: &mut StepMasks, session: &mut SpecGrammarSession, drafts: &[u32]| masks.row(0, session, drafts).map(|(mask, _)| mask[0]);

    assert!(masks.prepare([StepWindow { stream: 0, session: &mut session, drafts: &[0, 1] }], LONG));
    assert_eq!([0, 1, 2].map(|n| row(&mut masks, &mut session, &[0, 1][..n])), [Some(0b1), Some(0b110), Some(0b11000)]);
    assert_eq!(row(&mut masks, &mut session, &[0, 2]), Some(0b11000), "other drafts");
    assert_eq!(row(&mut masks, &mut session, &[1]), None, "drafts that do not follow");

    // The same drafts after a commit, and a fork that stays where the session was.
    assert!(masks.prepare([StepWindow { stream: 0, session: &mut session, drafts: &[0, 1] }], LONG));
    let mut fork = session.fork();
    assert!(session.commit(&[0, 1]));
    assert_eq!(row(&mut masks, &mut session, &[]), Some(0b11000));
    assert_eq!(row(&mut masks, &mut fork, &[]), Some(0b1));
    assert_eq!(row(&mut masks, &mut session, &[3]), Some(0b110));

    // At the end of the text there is a row, and none after it.
    assert_eq!(masks.row(0, &mut session, &[4]), Some((&[0b100000][..], Allowed { tokens: 1, end: true })));
    assert_eq!(row(&mut masks, &mut session, &[4, 5]), None);
    assert!(session.commit(&[4, 5]));
    assert_eq!(row(&mut masks, &mut session, &[]), None);
}

#[test]
#[should_panic(expected = "a stream comes once")]
fn two_windows_of_one_stream_are_refused() {
    let index = Arc::new(VocabMaskIndex::new(&[b"1".to_vec()]));
    let grammar = Arc::new(Grammar::json_object(&GrammarOptions::canonical()));
    let mut one = SpecGrammarSession::new(&grammar, &index, &[]);
    let mut two = one.fork();
    let window = |session| StepWindow { stream: 0, session, drafts: &[] };
    StepMasks::new(&index, 2, 1).prepare([window(&mut one), window(&mut two)], LONG);
}
