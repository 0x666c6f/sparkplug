//! Going back, branching and speculating change nothing: every state and every mask is that of a
//! decoder that never did.
#[path = "common/bpe.rs"]
mod bpe;
mod common;
#[path = "common/wide.rs"]
mod wide;

use common::*;
use serde_json::{json, Value as Schema};
use sparkplug_grammar::*;
use std::sync::Arc;
use wide::wide;

/// `GRAMMAR_FUZZ=n` tries n times as much, and `GRAMMAR_SEED` other things.
fn setting(name: &str, default: usize) -> usize {
    std::env::var(name).map_or(default, |v| v.parse().expect("a number"))
}

fn seed(of: u64) -> Rng {
    Rng(of + 1000 * setting("GRAMMAR_SEED", 0) as u64)
}

fn grammar(rng: &mut Rng) -> (Schema, Arc<Grammar>) {
    loop {
        let schema = if rng.one_in(6) { wide(rng) } else { document(rng) };
        let options = match rng.below(3) {
            0 => GrammarOptions::complete(),
            1 => GrammarOptions { max_depth: 5, ..GrammarOptions::canonical() },
            _ => GrammarOptions { whitespace: Whitespace::AtMost(1), max_depth: 5, ..GrammarOptions::complete() },
        };
        // Now and then it is for the arguments of a call that stand between tags.
        let text = schema.to_string();
        let tags = rng.one_in(4).then(|| *rng.pick(&[Tags::Qwen4, Tags::Muse]));
        let grammar = tags.map_or_else(|| Grammar::json_schema(&text, &options), |tags| Grammar::tagged_arguments(&text, &options, tags));
        if let Ok(grammar) = grammar {
            return (schema, Arc::new(grammar));
        }
    }
}

/// Everything that can be asked of a state: the bytes that may follow, and whether it may end.
fn view(state: &mut GrammarState) -> (Vec<u8>, bool) {
    let here = state.checkpoint();
    let follows = |b: &u8| {
        let follows = state.advance(&[*b]);
        state.rollback(&here);
        follows
    };
    ((0..=255).filter(follows).collect(), state.can_end())
}

#[test]
fn a_state_is_what_its_text_makes_it_whatever_happened_before() {
    let mut rng = seed(21);
    let (mut rollbacks, mut commits, mut forks) = (0, 0, 0);
    for _ in 0..400 * setting("GRAMMAR_FUZZ", 1) {
        let (schema, grammar) = grammar(&mut rng);
        let mut state = GrammarState::new(&grammar);
        let mut spare = GrammarState::new(&grammar);
        // The text of the state, and the checkpoints with the length of the text at each.
        let mut text = vec![];
        let mut marks: Vec<(Checkpoint, usize)> = vec![];
        for _ in 0..60 {
            match rng.below(12) {
                0..=6 => {
                    let mut piece = vec![];
                    for _ in 0..1 + rng.below(8) {
                        let (next, _) = view(&mut state);
                        let telling: Vec<u8> = next.iter().copied().filter(|b| b"\"{}[],:".contains(b)).collect();
                        let Some(byte) =
                            (if telling.is_empty() || rng.one_in(2) { &next } else { &telling }).get(rng.below(next.len().max(1)) % next.len().max(1))
                        else {
                            break;
                        };
                        assert!(state.advance(&[*byte]));
                        piece.push(*byte);
                    }
                    text.extend(piece);
                }
                7 => {
                    // What cannot follow changes nothing, however much of it could.
                    let (next, _) = view(&mut state);
                    let mut piece: Vec<u8> = next.first().into_iter().copied().collect();
                    piece.push(0xff);
                    assert!(!state.advance(&piece));
                }
                8 | 9 => marks.push((state.checkpoint(), text.len())),
                10 if !marks.is_empty() => {
                    let i = rng.below(marks.len());
                    marks.truncate(i + 1);
                    state.rollback(&marks[i].0);
                    text.truncate(marks[i].1);
                    rollbacks += 1;
                }
                10 => {
                    state.commit();
                    commits += 1;
                }
                _ => {
                    // The fork goes on and the old state goes its own way.
                    if rng.one_in(2) {
                        state.fork_into(&mut spare);
                    } else {
                        spare = state.fork();
                    }
                    let _ = state.advance(b"[") || state.advance(b"\"a") || state.advance(b",");
                    std::mem::swap(&mut state, &mut spare);
                    marks.clear();
                    forks += 1;
                }
            }
            if rng.one_in(20) {
                state.commit();
                marks.clear();
                commits += 1;
            }
        }
        let mut fresh = GrammarState::new(&grammar);
        assert!(fresh.advance(&text));
        assert_eq!(view(&mut state), view(&mut fresh), "after {}\nfor {schema}", text.escape_ascii());
        // Also from there on.
        for piece in cut(&mut rng, br#"{"a": [1, {"b": "x"}], "ab": null}"#) {
            assert_eq!(state.advance(piece), fresh.advance(piece));
            assert_eq!(view(&mut state), view(&mut fresh));
        }
    }
    println!("{rollbacks} rollbacks, {commits} commits, {forks} forks");
    assert!(rollbacks > 300 && commits > 300 && forks > 300, "{rollbacks} rollbacks, {commits} commits, {forks} forks");
}

/// A commit writes a state anew once there is much that it no longer needs. Here that is so at every byte:
/// each comes after many items, and none of the states has made a commit before.
#[test]
fn a_commit_changes_nothing_wherever_it_comes() {
    let mut rng = seed(26);
    let mut places = 0;
    for round in 0..120 * setting("GRAMMAR_FUZZ", 1) {
        let mut item = if round % 2 == 0 { wide(&mut rng) } else { document(&mut rng) };
        let definitions = item.as_object_mut().and_then(|item| item.remove("definitions")).unwrap_or(json!({}));
        let schema = json!({"type": "array", "items": item, "definitions": definitions});
        let Ok(grammar) = Grammar::json_schema(&schema.to_string(), &GrammarOptions::complete()) else { continue };
        let next = |rng: &mut Rng| {
            let doc = value(rng, &schema, &schema["items"], 6);
            let mut text = vec![];
            write(rng, &doc, &mut text);
            text.push(b',');
            text
        };
        let mut items = GrammarState::new(&Arc::new(grammar));
        assert!(items.advance(b"["));
        if (0..120).filter(|_| items.advance(&next(&mut rng))).count() < 60 {
            continue;
        }
        for _ in 0..4 {
            let (mut state, text) = (items.fork(), next(&mut rng));
            for (i, b) in text.iter().enumerate() {
                if !state.advance(&[*b]) {
                    break;
                }
                let mut committed = state.fork();
                committed.commit();
                assert_eq!(view(&mut committed), view(&mut state), "after {}\nfor {schema}", text[..=i].escape_ascii());
                places += 1;
            }
        }
    }
    println!("{places} places");
    assert!(places > 1000, "{places} places");
}

#[test]
fn a_commit_keeps_the_memory_small() {
    let mut state = GrammarState::new(&Arc::new(Grammar::json_object(&GrammarOptions::complete())));
    let mut fresh = state.fork();
    assert!(state.advance(b"{\"list\": [") && fresh.advance(b"{\"list\": ["));
    for i in 0..20_000 {
        let item = format!("{{\"a\": {i}, \"b\": [[{i}]]}},");
        assert!(state.advance(item.as_bytes()));
        state.commit();
    }
    assert!(fresh.advance(b"0,"));
    assert_eq!(view(&mut state), view(&mut fresh));
    let size = format!("{state:?}").len();
    assert!(size < 200_000, "{size} bytes to print");
    // The names of an object are kept, for they must not come again.
    assert!(state.advance(b"0], \"other\": {"));
    for i in 0..2000 {
        assert!(state.advance(format!("\"name{i}\": 0,").as_bytes()));
        state.commit();
    }
    for i in [0, 1, 999, 1999] {
        assert!(!state.advance(format!("\"name{i}\"").as_bytes()), "name{i} is taken");
    }
    assert!(!state.fork().advance(b"\"name2000\": 0}, \"list\""));
    assert!(state.advance(b"\"name2000\": 0}, \"name0\": 0}") && state.end());
}

#[test]
#[should_panic(expected = "a checkpoint that is still good")]
fn a_checkpoint_after_the_one_returned_to_is_void() {
    let mut state = GrammarState::new(&Arc::new(Grammar::json_object(&GrammarOptions::complete())));
    let first = state.checkpoint();
    assert!(state.advance(b"{"));
    let second = state.checkpoint();
    state.rollback(&first);
    state.rollback(&second);
}

#[test]
#[should_panic(expected = "a checkpoint that is still good")]
fn a_checkpoint_before_a_commit_is_void() {
    let mut state = GrammarState::new(&Arc::new(Grammar::json_object(&GrammarOptions::complete())));
    let mark = state.checkpoint();
    state.commit();
    state.rollback(&mark);
}

#[test]
#[should_panic(expected = "a checkpoint of another state")]
fn a_checkpoint_of_the_original_is_not_one_of_the_fork() {
    let mut state = GrammarState::new(&Arc::new(Grammar::json_object(&GrammarOptions::complete())));
    let mark = state.checkpoint();
    let mut fork = state.fork();
    fork.checkpoint();
    fork.rollback(&mark);
}

/// Control tokens of the vocabulary that end a text.
const TERMINATORS: [u32; 2] = [2, 9];

/// A model that has no idea what it says: the scores of the next token depend on all tokens before
/// it and on nothing else. It likes what brings a text to its end.
struct Model {
    likes: Vec<f32>,
}

impl Model {
    fn new(vocab: &[Vec<u8>]) -> Model {
        let likes = |t: &Vec<u8>| {
            let telling = t.iter().filter(|b| b"\"}]:,0123456789".contains(b)).count() as f32;
            (telling / t.len().max(1) as f32) * 1.5 - if t.iter().any(|b| b"[{ \t\n\r".contains(b)) { 1.0 } else { 0.0 }
        };
        let mut likes: Vec<f32> = vocab.iter().map(likes).collect();
        TERMINATORS.iter().for_each(|t| likes[*t as usize] = 3.0);
        Model { likes }
    }

    /// What is sampled after `before` with a mask. As in the engine it is a function of the scores,
    /// the seed and the position.
    fn sample(&self, before: &[u32], mask: &[u64], seed: u64) -> u32 {
        let context = before.iter().fold(1u64, |h, t| Rng(h ^ *t as u64).next());
        let mut best = (f32::MIN, None);
        for t in mask_tokens(mask) {
            let score = Rng(context ^ (t as u64) << 32).next() as f32 / u64::MAX as f32 * 2.0;
            let chance = Rng(seed ^ (before.len() as u64) << 40 ^ t as u64).next() as f32 / u64::MAX as f32;
            let score = score + self.likes[t as usize] + chance;
            if score > best.0 {
                best = (score, Some(t));
            }
        }
        best.1.expect("a token that may follow")
    }
}

/// Decodes one token per step.
fn plainly(model: &Model, session: &mut SpecGrammarSession, seed: u64, most: usize) -> Vec<u32> {
    let mut out = vec![];
    let mut mask = vec![0; session.index().words()];
    while out.len() < most && !session.is_ended() {
        if session.mask(&mut mask).is_dead_end() {
            break;
        }
        out.push(model.sample(&out, &mask, seed));
        assert!(session.commit(&out[out.len() - 1..]));
    }
    out
}

/// Drafts for the place after `out`: often what will come, sometimes not, sometimes nonsense.
fn draft(rng: &mut Rng, truth: &[u32], at: usize, tokens: usize) -> u32 {
    match truth.get(at) {
        Some(t) if !rng.one_in(4) => *t,
        _ if rng.one_in(3) => *rng.pick(&TERMINATORS),
        _ => 1000 + rng.below(tokens - 1000) as u32,
    }
}

#[test]
fn speculation_changes_no_token() {
    let mut rng = seed(31);
    let vocab = bpe::vocabulary(6000);
    let index = Arc::new(VocabMaskIndex::new(&vocab));
    let words = index.words();
    let model = Model::new(&vocab);
    let (mut ended, mut accepted, mut steps, mut dead) = (0, 0, 0, 0);
    for round in 0..250 * setting("GRAMMAR_FUZZ", 1) {
        let (schema, grammar) = grammar(&mut rng);
        let start = SpecGrammarSession::new(&grammar, &index, &TERMINATORS);
        let (seed, most) = (rng.next(), 60);
        let truth = plainly(&model, &mut start.fork(), seed, most);
        ended += truth.last().is_some_and(|t| TERMINATORS.contains(t)) as usize;

        // Chains.
        let mut session = start.fork();
        let mut out: Vec<u32> = vec![];
        let mut masks = vec![u64::MAX; 9 * words];
        while out.len() < truth.len() {
            let mut drafts: Vec<u32> = (0..rng.below(9)).map(|i| draft(&mut rng, &truth, out.len() + i, vocab.len())).collect();
            if rng.one_in(3) {
                // The grammar drafts as well.
                let len = drafts.len();
                drafts.resize(8, 0);
                let len = session.fast_forward(&mut drafts, len);
                drafts.truncate(len);
            }
            let masks = &mut masks[..(drafts.len() + 1) * words];
            let live = session.mask_chain(&drafts, masks);
            assert_eq!(session.check_chain(&drafts), live);
            dead += drafts.len() - live;
            let from = out.len();
            for row in 0.. {
                out.push(model.sample(&out, &masks[row * words..][..words], seed));
                let last = out.len() - 1;
                if TERMINATORS.contains(&out[last]) || out.len() == truth.len() || drafts.get(row) != Some(&out[last]) {
                    break;
                }
                assert!(row < live, "a draft that was sampled follows the grammar");
                accepted += 1;
            }
            assert!(session.commit(&out[from..]));
            steps += 1;
        }
        assert_eq!(out, truth, "for {schema}");

        // Trees, in any order that has parents before their children.
        let mut session = start.fork();
        let mut out: Vec<u32> = vec![];
        while out.len() < truth.len() {
            let rows = 1 + rng.below(if round % 10 == 0 { MAX_ROWS } else { 12 });
            let (mut tokens, mut parents, mut depth) = (vec![0u32], vec![u8::MAX], vec![0]);
            for row in 1..rows {
                let parent = if rng.one_in(2) { row - 1 } else { rng.below(row) };
                tokens.push(draft(&mut rng, &truth, out.len() + depth[parent], vocab.len()));
                parents.push(parent as u8);
                depth.push(depth[parent] + 1);
            }
            let mut masks = vec![u64::MAX; rows * words];
            let live = session.mask_tree(&tokens, &parents, &mut masks);
            assert_eq!(session.check_tree(&tokens, &parents), live);
            let from = out.len();
            let mut row = 0;
            loop {
                out.push(model.sample(&out, &masks[row * words..][..words], seed));
                let last = out[out.len() - 1];
                let child = (row + 1..rows).find(|r| parents[*r] as usize == row && tokens[*r] == last);
                match child {
                    Some(child) if !TERMINATORS.contains(&last) && out.len() < truth.len() => {
                        assert!(live >> child & 1 != 0, "a draft that was sampled follows the grammar");
                        row = child;
                        accepted += 1;
                    }
                    _ => break,
                }
            }
            assert!(session.commit(&out[from..]));
            steps += 1;
        }
        assert_eq!(out, truth, "for {schema}");
    }
    println!("{ended} texts ended, {accepted} drafts accepted in {steps} steps, {dead} against the grammar");
    assert!(ended > 100 && accepted > 5000 && dead > 1000, "{ended} texts ended, {accepted} drafts accepted in {steps} steps, {dead} against the grammar");
}

#[test]
fn the_mask_of_a_row_is_that_of_a_decoder_that_went_there() {
    let mut rng = seed(41);
    let vocab = bpe::vocabulary(6000);
    let index = Arc::new(VocabMaskIndex::new(&vocab));
    let words = index.words();
    let (mut live_rows, mut rows_seen) = (0, 0);
    for _ in 0..150 * setting("GRAMMAR_FUZZ", 1) {
        let (schema, grammar) = grammar(&mut rng);
        let mut session = SpecGrammarSession::new(&grammar, &index, &TERMINATORS);
        let mut committed: Vec<u32> = vec![];
        for _ in 0..8 {
            let rows = 1 + rng.below(16);
            let (mut tokens, mut parents) = (vec![u32::MAX], vec![u32::MAX]);
            let mut masks = vec![u64::MAX; rows * words];
            for row in 1..rows {
                // Mostly tokens that can follow.
                let parent = rng.below(row);
                let live = session.mask_tree(&tokens, &parents, &mut masks[..row * words]);
                let can: Vec<u32> = mask_tokens(&masks[parent * words..][..words]).collect();
                assert_eq!(live >> parent & 1 == 0, can.is_empty() && live >> parent & 1 == 0);
                tokens.push(if can.is_empty() || rng.one_in(5) { rng.below(vocab.len()) as u32 } else { *rng.pick(&can) });
                parents.push(parent as u32);
            }
            let live = session.mask_tree(&tokens, &parents, &mut masks);
            for row in 0..rows {
                let mut path = vec![];
                let mut at = row;
                while at > 0 {
                    path.push(tokens[at]);
                    at = parents[at] as usize;
                }
                path.reverse();
                let mut fresh = SpecGrammarSession::new(&grammar, &index, &TERMINATORS);
                let follows = committed.iter().chain(&path).all(|t| fresh.commit(&[*t]));
                assert_eq!(live >> row & 1 != 0, follows, "row {row} for {schema}");
                let mut mask = vec![0; words];
                if follows {
                    let allowed = fresh.mask(&mut mask);
                    assert_eq!(allowed.tokens, mask_tokens(&mask).count());
                    assert_eq!(allowed.end, TERMINATORS.iter().all(|t| mask_has(&mask, *t)));
                }
                assert_eq!(mask, masks[row * words..][..words], "row {row} for {schema}");
                live_rows += follows as usize;
                rows_seen += 1;
            }
            // Goes on from one of the rows.
            let can: Vec<u32> = mask_tokens(&masks[..words]).filter(|t| !TERMINATORS.contains(t)).collect();
            if can.is_empty() {
                break;
            }
            committed.push(*rng.pick(&can));
            assert!(session.commit(&committed[committed.len() - 1..]));
        }
    }
    println!("{live_rows} of {rows_seen} rows follow the grammar");
    assert!(live_rows > 3000 && live_rows < rows_seen - 500, "{live_rows} of {rows_seen} rows follow the grammar");
}

#[test]
fn a_session_ends_with_a_terminator_and_only_when_the_text_is_complete() {
    let words = ["{\"a\": ", "1", "2", "}", "</s>", "[TOOL]", ", "];
    // The first terminator has bytes of its own, which do not matter.
    let vocab: Vec<Vec<u8>> = words.iter().map(|w| if *w == "[TOOL]" { vec![] } else { w.as_bytes().to_vec() }).collect();
    let index = Arc::new(VocabMaskIndex::new(&vocab));
    let schema = json!({"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"]});
    let grammar = Arc::new(Grammar::tool_arguments(&schema.to_string(), &GrammarOptions::canonical()).unwrap());
    let mut session = SpecGrammarSession::new(&grammar, &index, &[4, 5]);
    let mut masks = [0; 6];
    // {"a": 1 } </s> and a draft that comes after the end.
    assert_eq!(session.mask_chain(&[0, 1, 3, 4, 1], &mut masks), 4);
    assert_eq!(masks, [0b1, 0b110, 0b1110, 0b110000, 0, 0]);
    assert_eq!(session.mask_chain(&[0, 4, 3], &mut masks[..4]), 1, "not in the middle of the text");
    assert_eq!(masks[..4], [0b1, 0b110, 0, 0]);
    assert!(!session.commit(&[0, 4]) && !session.commit(&[3]) && !session.commit(&[7]) && !session.is_ended());
    assert!(session.commit(&[]) && session.commit(&[0, 1]));
    assert_eq!(session.mask(&mut masks[..1]), Allowed { tokens: 3, end: false });
    assert!(session.commit(&[3]));
    assert_eq!(session.mask(&mut masks[..1]), Allowed { tokens: 2, end: true });
    let mut other = session.fork();
    assert!(session.commit(&[5]) && session.is_ended() && !other.is_ended());
    assert_eq!(session.mask(&mut masks[..1]), Allowed { tokens: 0, end: false });
    assert!(!session.commit(&[5]) && !session.commit(&[1]));
    assert!(other.commit(&[4]) && other.is_ended());
}

#[test]
fn the_grammar_drafts_after_other_drafts() {
    let words = ["{\"", "city", "\": \"", "Par", "is", "\"", "\", \"", "unit", "c", "elsius", "\"}", "x"];
    let vocab: Vec<Vec<u8>> = words.iter().map(|w| w.as_bytes().to_vec()).collect();
    let index = Arc::new(VocabMaskIndex::new(&vocab));
    let schema = r#"{"type": "object", "properties": {"city": {"type": "string"}, "unit": {"enum": ["celsius", "fahrenheit"]}}, "required": ["city", "unit"]}"#;
    let grammar = Arc::new(Grammar::tool_arguments(schema, &GrammarOptions::canonical()).unwrap());
    let mut session = SpecGrammarSession::new(&grammar, &index, &[]);
    let mut drafts = [0; 8];
    let len = session.fast_forward(&mut drafts, 0);
    assert_eq!(drafts[..len], [0, 1, 2]);
    // The model drafts "Paris", and the end of the string; the grammar what comes then.
    drafts[3..7].copy_from_slice(&[3, 4, 6, 7]);
    assert_eq!(session.fast_forward(&mut drafts, 6), 8);
    assert_eq!(drafts, [0, 1, 2, 3, 4, 6, 7, 2]);
    assert!(session.commit(&drafts));
    drafts[0] = 8;
    assert_eq!(session.fast_forward(&mut drafts, 1), 3);
    assert_eq!(drafts[..3], [8, 9, 10]);
    drafts[0] = 11;
    assert_eq!(session.fast_forward(&mut drafts, 1), 1, "nothing comes after what cannot be");
    assert!(session.commit(&[8, 9, 10]) && session.state().fork().can_end());
}

// Requests share these across threads. Type checking this closure is enough.
const _: fn() = || {
    fn shared<T: Send + Sync>() {}
    shared::<Grammar>();
    shared::<VocabMaskIndex>();
    shared::<GrammarState>();
    shared::<SpecGrammarSession>();
};
