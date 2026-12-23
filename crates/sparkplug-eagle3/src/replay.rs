//! What a drafter's drafts are worth, from a text that the model wrote and the trunk's taps for it (ADR-013
//! §2.7): without a GPU, and without a run of the engine for every drafter.
//!
//! An export ([`crate::export`]) holds all that a drafter reads of the trunk. And the engine keeps a draft
//! if it is the token that the trunk gives at its position, be it the likeliest or drawn with the request's
//! seed: the token that the text has there. So [`replay`] drafts behind every row of the text with the
//! engine's drafter ([`crate::forward`]), and [`walk`] takes the steps that the engine would have taken with
//! any number of drafts. `tests/engine.rs` compares them with those it does take.
//!
//! One export serves every drafter of its trunk: the plain MTP head, which reads the last tap alone, and
//! 3-tap drafters in any format. They are all judged by the same text, so [`Walk::gain`] compares them block
//! by block of it and knows its own error.
use rayon::prelude::*;
use sparkplug_core::numerics::bf16_to_f32;

use crate::export::{TapConfig, TapSequence};
use crate::forward::{chain, enter, trunk_hidden, DrafterWeights, Entered, KvRow, Taps, TrunkRow};
use crate::splug::DrafterError;

/// The candidates of the draft head that are told apart, as `sparkplug-spec`'s census does.
pub const RANKS: usize = 8;

/// Tokens of text that count as one observation where an [`Estimate`] has an error.
pub const BLOCK: usize = 64;

/// A text whose every row a drafter has drafted behind.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Replay {
    /// The most drafts behind a row.
    k: usize,
    /// For every row that the engine could draft behind, the prompt's last one first: which candidate of the
    /// draft head each token was, up to the first that was not the draft. 1 is the draft itself, and 0 none
    /// of the first [`RANKS`].
    windows: Vec<Vec<u8>>,
}

/// Whether a shard has what the drafter reads: the taps of its trunk, as the trunk left them.
pub fn check(w: &DrafterWeights, shard: &TapConfig) -> Result<(), DrafterError> {
    let a = &w.arch;
    let trunk = (shard.hidden_size as usize, shard.vocab_size as usize);
    if trunk != (a.d_model, a.vocab) {
        return Err(DrafterError::Shape(format!(
            "the shard is of a trunk with (dim, vocabulary) {trunk:?}, the drafter of one with {:?}",
            (a.d_model, a.vocab)
        )));
    }
    if shard.unit_rms {
        return Err(DrafterError::Taps("the shard has normed taps, and the drafter adds the readout as the trunk left it: export raw taps".into()));
    }
    let (reads, fits) = match w.fc_3tap {
        Some(_) => (format!("{:?}", a.taps), shard.layers == a.taps),
        None => (format!("the last one, {}", a.n_layers - 1), shard.layers[2] + 1 == a.n_layers),
    };
    if !fits {
        return Err(DrafterError::Taps(format!("the shard has layers {:?}, the drafter reads {reads}", shard.layers)));
    }
    Ok(())
}

/// The length of the prompt, for a text that was written greedily by somebody who did not note it: every
/// token behind it is the teacher's first choice. A prompt that ends in first choices itself comes out
/// shorter by those. `None` if the text's last token is not one.
pub fn greedy_prompt(seq: &TapSequence) -> Option<usize> {
    let n = seq.token_ids.len();
    let top_k = seq.top_k_ids.len().checked_div(n).filter(|k| *k > 0)?;
    // The teacher of a row speaks of the token behind it.
    let own = (1..n).rev().take_while(|&i| seq.token_ids[i] == seq.top_k_ids[(i - 1) * top_k]).count();
    (own > 0).then(|| n - own)
}

/// Which candidate of the draft head `token` is, by these logits. Of two that score alike the first is
/// ahead, as in the head's argmax.
fn rank(head_ids: Option<&[u32]>, logits: &[f32], token: u32) -> u8 {
    let Some(row) = head_ids.map_or(Some(token as usize), |ids| ids.iter().position(|&id| id == token)) else { return 0 };
    let ahead = logits.iter().enumerate().filter(|&(i, l)| *l > logits[row] || (*l == logits[row] && i < row)).count();
    if ahead < RANKS {
        ahead as u8 + 1
    } else {
        0
    }
}

/// Drafts up to `k` tokens behind every row of `seq` that the engine could have drafted from. Of the text,
/// `prompt` tokens are the prompt and the model wrote the others.
pub fn replay(w: &DrafterWeights, shard: &TapConfig, seq: &TapSequence, prompt: usize, k: usize) -> Result<Replay, DrafterError> {
    check(w, shard)?;
    seq.validate(*shard).map_err(|e| DrafterError::Shape(e.to_string()))?;
    let (ids, d) = (&seq.token_ids, w.arch.d_model);
    if prompt == 0 || prompt > ids.len() {
        return Err(DrafterError::Shape(format!("a prompt of {prompt} tokens in a text of {}", ids.len())));
    }
    // A row is paired with the token behind it, and what is drafted behind that has to be in the text: the
    // last two rows have nothing to draft.
    let rows: Vec<Entered> = (0..ids.len().saturating_sub(2))
        .into_par_iter()
        .map(|p| {
            let [xa0, xa1, fin] = [0, 1, 2].map(|t| seq.taps[(3 * p + t) * d..][..d].iter().map(|&b| bf16_to_f32(b)).collect::<Vec<f32>>());
            let taps = Taps::capture(&xa0, &xa1, &fin, w.arch.eps);
            enter(w, ids[p + 1], &trunk_hidden(w, &TrunkRow { token: ids[p + 1], fin: &fin, taps: Some(&taps) }))
        })
        .collect();
    let context: Vec<&KvRow> = rows.iter().map(|r| &r.kv).collect();
    let windows = (prompt - 1..rows.len())
        .into_par_iter()
        .map(|p| {
            let mut ranks = vec![];
            // The engine never drafts the last token that it may emit: the trunk gives that one anyway.
            for (&token, out) in ids[p + 2..ids.len() - 1].iter().take(k).zip(chain(w, &rows[p], &context[..=p])) {
                ranks.push(rank(w.head_ids.as_deref(), &out.logits, token));
                if ranks.last() != Some(&1) {
                    break;
                }
            }
            ranks
        })
        .collect();
    Ok(Replay { k, windows })
}

/// How many drafts of a window hold.
fn held(ranks: &[u8]) -> usize {
    ranks.iter().take_while(|&&r| r == 1).count()
}

impl Replay {
    /// The tokens that the engine's steps emit for this text: all that the model wrote but the first, which
    /// comes with the prompt.
    pub fn tokens(&self) -> usize {
        self.windows.len()
    }

    /// The steps of the engine with `k` drafts in every window that has room for them: the token that each
    /// begins behind, its drafts, and the ranks that are known of them.
    fn steps(&self, k: usize) -> impl Iterator<Item = (usize, usize, &[u8])> {
        assert!(k <= self.k, "a replay with {} drafts says nothing of {k}", self.k);
        let mut next = 0;
        std::iter::from_fn(move || {
            let (at, ranks) = (next, self.windows.get(next)?);
            let drafts = k.min(self.windows.len() - 1 - at);
            let ranks = &ranks[..ranks.len().min(drafts)];
            next += 1 + held(ranks);
            Some((at, drafts, ranks))
        })
    }

    /// What a census reads of those steps (`{"ranks": […]}`, docs/V2_SPEC_TREE.md §7.8): the ranks in every
    /// window that has a draft.
    pub fn ranks(&self, k: usize) -> impl Iterator<Item = &[u8]> {
        self.steps(k).filter(|s| s.1 > 0).map(|s| s.2)
    }
}

/// The engine's steps through texts.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Walk {
    pub steps: u64,
    /// What the steps emit ([`Replay::tokens`]).
    pub tokens: u64,
    /// By position in the window: the steps that had a draft there, and those that kept it. The engine
    /// counts the same (`sparkplug_mtp_drafted_total`, `sparkplug_mtp_accepted_total`) for a text that ends
    /// at the request's limit. One that ends with a stop token has the same steps, but the engine does not
    /// see the end coming, and also counts the drafts beyond it.
    pub drafted: Vec<u64>,
    pub accepted: Vec<u64>,
    /// Of every [`BLOCK`] of text, its tokens and the steps that begin in it.
    blocks: Vec<(f64, f64)>,
}

/// Goes through `texts` as the engine does with `k` drafts to a window. Each has to have been replayed with
/// as many, or more.
pub fn walk(texts: &[Replay], k: usize) -> Walk {
    let mut w = Walk { drafted: vec![0; k], accepted: vec![0; k], ..Default::default() };
    for text in texts {
        let first = w.blocks.len();
        w.blocks.extend(text.windows.chunks(BLOCK).map(|b| (b.len() as f64, 0.0)));
        w.tokens += text.tokens() as u64;
        for (at, drafts, ranks) in text.steps(k) {
            w.steps += 1;
            w.blocks[first + at / BLOCK].1 += 1.0;
            w.drafted[..drafts].iter_mut().for_each(|n| *n += 1);
            w.accepted[..held(ranks)].iter_mut().for_each(|n| *n += 1);
        }
    }
    w
}

/// A number and its standard error.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Estimate {
    pub value: f64,
    /// Infinite if there is but one block to go by.
    pub error: f64,
}

/// `Σx / Σy` over blocks of text. The error takes the blocks for independent of one another, so it is too
/// small for texts that stay easy or hard for much longer than a block.
fn ratio(blocks: &[(f64, f64)]) -> Estimate {
    let (n, x, y) = blocks.iter().fold((0.0, 0.0, 0.0), |s, b| (s.0 + 1.0, s.1 + b.0, s.2 + b.1));
    let value = x / y;
    let squares: f64 = blocks.iter().map(|(x, y)| (x - value * y).powi(2)).sum();
    Estimate { value, error: if n > 1.0 { (squares * n / (n - 1.0)).sqrt() / y } else { f64::INFINITY } }
}

impl Walk {
    /// Tokens to a step, ADR-013's `E[L]`.
    pub fn per_step(&self) -> Estimate {
        ratio(&self.blocks)
    }

    /// By how much the tokens to a step exceed `base`'s, as a share of those. The two are walks through the
    /// same texts, so what makes a block hard for both is not in the error.
    pub fn gain(&self, base: &Walk) -> Estimate {
        let same = self.blocks.iter().map(|b| b.0).eq(base.blocks.iter().map(|b| b.0));
        assert!(same, "walks through different texts");
        // The tokens are the same, so it is the steps that differ.
        let steps: Vec<(f64, f64)> = base.blocks.iter().zip(&self.blocks).map(|(b, s)| (b.1, s.1)).collect();
        let r = ratio(&steps);
        Estimate { value: r.value - 1.0, ..r }
    }
}

#[cfg(test)]
mod tests {
    use std::slice::from_ref;

    use sparkplug_core::numerics::f32_to_bf16;
    use sparkplug_core::ArchId;
    use sparkplug_format::fixture::Rng;
    use sparkplug_format::MemStore;

    use super::*;
    use crate::export::LogitDtype;
    use crate::forward::{draft, DraftKv, Mat};
    use crate::{fixture, load};

    /// A drafter of the tiny trunk with random weights, and a shard's header for it.
    fn drafter(three_tap: bool) -> (DrafterWeights, TapConfig) {
        let mut a = fixture::tiny();
        a.taps = [1, 3, 5];
        let mut w = load(&MemStore::from_bytes(&fixture::base_artifact(&a, ArchId::TINY_FIXTURE, 7)).unwrap(), &a).unwrap();
        let mut rng = Rng::new(8);
        let fc = (0..3 * a.d_model * a.d_model).map(|_| 0.1 * rng.normal()).collect();
        w.fc_3tap = three_tap.then(|| Mat::dense(a.d_model, 3 * a.d_model, fc));
        let (hidden_size, vocab_size) = (a.d_model as u32, a.vocab as u32);
        (w, TapConfig { layers: a.taps, hidden_size, top_k: 1, vocab_size, unit_rms: false, logit_dtype: LogitDtype::Bf16 })
    }

    /// A row's readout and its taps.
    fn row(w: &DrafterWeights, seq: &TapSequence, row: usize) -> (Vec<f32>, Taps) {
        let d = w.arch.d_model;
        let of = |t: usize| seq.taps[(3 * row + t) * d..][..d].iter().map(|&b| bf16_to_f32(b)).collect::<Vec<f32>>();
        (of(2), Taps::capture(&of(0), &of(1), &of(2), w.arch.eps))
    }

    /// A text of `n` tokens over random taps, made of the drafter's own chains: up to three drafts behind a
    /// row, then the second choice for the next one or any token, and on from there.
    fn text(w: &DrafterWeights, shard: &TapConfig, n: usize, seed: u64) -> TapSequence {
        let mut rng = Rng::new(seed);
        let any = |rng: &mut Rng| rng.next_u64() as u32 % shard.vocab_size;
        let taps = (0..n * 3 * w.arch.d_model).map(|_| f32_to_bf16(rng.normal())).collect();
        let mut seq = TapSequence { token_ids: vec![any(&mut rng), any(&mut rng)], taps, top_k_ids: vec![0; n], top_k_logits: vec![0; n] };
        let mut kv = DraftKv::default();
        while seq.token_ids.len() < n {
            let read: Vec<_> = (kv.len()..seq.token_ids.len() - 1).map(|p| (seq.token_ids[p + 1], row(w, &seq, p))).collect();
            let rows: Vec<TrunkRow> = read.iter().map(|(token, (fin, taps))| TrunkRow { token: *token, fin, taps: Some(taps) }).collect();
            let drafts = draft(w, &mut kv, &rows, 4);
            let right = rng.next_u64() as usize % 4;
            seq.token_ids.extend(drafts[..right].iter().map(|o| o.token));
            let (logits, head) = (&drafts[right].logits, w.head_ids.as_ref().unwrap());
            let mut order: Vec<usize> = (0..logits.len()).collect();
            order.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));
            seq.token_ids.push(if rng.next_u64() % 2 == 0 { head[order[1]] } else { any(&mut rng) });
        }
        seq.token_ids.truncate(n);
        seq
    }

    #[test]
    fn a_replay_drafts_as_a_step_does_behind_every_row() {
        for three_tap in [false, true] {
            let (w, shard) = drafter(three_tap);
            // Longer than the rows a draft attends to, so the indexer has to choose.
            let (n, prompt, k) = (60, 5, 4);
            let seq = text(&w, &shard, n, 3);
            let r = replay(&w, &shard, &seq, prompt, k).unwrap();
            assert_eq!(r.tokens(), n - prompt - 1);
            let mut kv = DraftKv::default();
            for p in 0..n - 2 {
                let (fin, taps) = row(&w, &seq, p);
                let drafts = draft(&w, &mut kv, &[TrunkRow { token: seq.token_ids[p + 1], fin: &fin, taps: Some(&taps) }], k);
                let Some(ranks) = (p + 1).checked_sub(prompt).map(|i| &r.windows[i]) else { continue };
                // The text's last token is never a draft.
                let there = &seq.token_ids[p + 2..n - 1];
                let right = drafts.iter().zip(there).take_while(|(d, t)| d.token == **t).count();
                assert_eq!(held(ranks), right, "behind row {p}");
                assert_eq!(ranks.len(), (right + 1).min(k).min(there.len()), "known up to the first wrong one, behind row {p}");
            }
            // The text has something to say: chains that hold, and second choices behind them.
            let seen = |of: &dyn Fn(&[u8]) -> bool| r.windows.iter().filter(|w| of(w)).count();
            assert!(seen(&|w| held(w) > 1) > 5 && seen(&|w| w.len() > 1 && w.ends_with(&[2])) > 3, "{:?}", r.windows);
        }
    }

    #[test]
    fn fewer_drafts_are_the_first_ones_of_more() {
        let (w, shard) = drafter(true);
        let seq = text(&w, &shard, 40, 4);
        let most = replay(&w, &shard, &seq, 3, 7).unwrap();
        for k in 0..7 {
            let r = replay(&w, &shard, &seq, 3, k).unwrap();
            assert_eq!(walk(from_ref(&most), k), walk(from_ref(&r), k));
        }
    }

    #[test]
    fn a_text_with_nothing_to_draft_has_no_drafts() {
        let (w, shard) = drafter(true);
        // By how much the model wrote: the first token comes with the prompt, and the last is not drafted.
        for (written, steps, drafts) in [(0, 0, 0), (1, 0, 0), (2, 1, 0), (3, 2, 1)] {
            let n = 4 + written;
            let mut seq = text(&w, &shard, n, 5);
            // What the one draft that there may be would have to be, and is not.
            seq.token_ids[n - 2] = (0..shard.vocab_size).find(|id| !w.head_ids.as_ref().unwrap().contains(id)).unwrap();
            let r = replay(&w, &shard, &seq, 4, 3).unwrap();
            let walk = walk(from_ref(&r), 3);
            assert_eq!((walk.steps, walk.drafted[0], walk.accepted[0]), (steps, drafts, 0), "{written} tokens");
            assert_eq!(r.ranks(3).count() as u64, drafts, "a window without a draft is not in a census");
        }
        // The least that there is: one token, or two.
        for n in [1, 2] {
            let mut seq = text(&w, &shard, 2, 6);
            seq.token_ids.truncate(n);
            seq.taps.truncate(n * 3 * w.arch.d_model);
            (seq.top_k_ids, seq.top_k_logits) = (vec![0; n], vec![0; n]);
            assert_eq!(replay(&w, &shard, &seq, 1, 3).unwrap().tokens(), 0);
        }
    }

    #[test]
    fn a_shard_that_is_not_the_drafter_s_is_refused() {
        let (three, shard) = drafter(true);
        let (plain, _) = drafter(false);
        let seq = text(&three, &shard, 8, 1);
        let refused = |w: &DrafterWeights, shard: TapConfig, seq: &TapSequence, prompt: usize| replay(w, &shard, seq, prompt, 2).unwrap_err().to_string();
        for w in [&three, &plain] {
            assert!(refused(w, TapConfig { unit_rms: true, ..shard }, &seq, 4).contains("export raw taps"));
            assert!(refused(w, TapConfig { hidden_size: 32, ..shard }, &seq, 4).contains("(32, 512)"));
            assert!(refused(w, TapConfig { vocab_size: 1024, ..shard }, &seq, 4).contains("(64, 1024)"));
            assert!(refused(w, TapConfig { layers: [1, 3, 4], ..shard }, &seq, 4).contains("[1, 3, 4]"), "the readout is not among them");
            for prompt in [0, 9] {
                assert!(refused(w, shard, &seq, prompt).contains("a text of 8"));
            }
        }
        // The taps of other blocks are nothing to a drafter that reads the readout alone.
        let other = TapConfig { layers: [0, 2, 5], ..shard };
        assert!(refused(&three, other, &seq, 4).contains("the drafter reads [1, 3, 5]"));
        assert_eq!(replay(&plain, &other, &seq, 4, 2), replay(&plain, &shard, &seq, 4, 2));
        // A sequence made by hand is checked as a shard's is.
        let bad = TapSequence { token_ids: vec![512; 8], taps: seq.taps.clone(), top_k_ids: vec![0; 8], top_k_logits: vec![0; 8] };
        assert!(refused(&three, shard, &bad, 4).contains("outside vocabulary"));
        let bad = TapSequence { token_ids: seq.token_ids.clone(), taps: seq.taps[1..].to_vec(), top_k_ids: vec![0; 8], top_k_logits: vec![0; 8] };
        assert!(refused(&three, shard, &bad, 4).contains("shapes"));
    }

    #[test]
    fn a_rank_counts_the_candidates_ahead() {
        let logits = [1.0, 4.0, 3.0, 4.0, -1.0, 0.5, 0.4, 0.3, 0.2, 0.1];
        let ids: Vec<u32> = (0..10).map(|i| 10 * i).collect();
        let ranks = |of: &[u32]| of.iter().map(|&t| rank(Some(&ids), &logits, t)).collect::<Vec<_>>();
        assert_eq!(ranks(&[10, 30, 20, 0]), [1, 2, 3, 4], "of two alike the lower row is ahead, as in the argmax");
        assert_eq!(ranks(&[50, 60, 70, 80, 90, 40]), [5, 6, 7, 8, 0, 0], "beyond the eighth it is none of them");
        assert_eq!(ranks(&[7]), [0], "nor is a token that the shortlist does not have");
        assert_eq!(rank(None, &logits, 2), 3, "a head over the vocabulary has a row for every token");
    }

    #[test]
    fn a_greedy_text_shows_where_its_prompt_ends() {
        // What the teacher says behind each row, and its second choices.
        let seq = |ids: &[u32], first: &[u32]| TapSequence {
            token_ids: ids.to_vec(),
            top_k_ids: first.iter().flat_map(|&f| [f, 99]).collect(),
            top_k_logits: vec![0; 2 * ids.len()],
            taps: vec![],
        };
        assert_eq!(greedy_prompt(&seq(&[1, 2, 3, 4, 5], &[9, 9, 4, 5, 6])), Some(3));
        assert_eq!(greedy_prompt(&seq(&[1, 2, 3, 4, 5], &[2, 3, 9, 5, 6])), Some(4), "what is right before a wrong one is the prompt's");
        assert_eq!(greedy_prompt(&seq(&[1, 2, 3], &[2, 3, 4])), Some(1), "the first token is always the prompt's");
        assert_eq!(greedy_prompt(&seq(&[1, 2, 3], &[2, 9, 3])), None, "the last row speaks of a token that is not there");
        assert_eq!(greedy_prompt(&seq(&[1, 2, 3], &[9, 99, 9])), None);
        assert_eq!((greedy_prompt(&seq(&[1], &[1])), greedy_prompt(&TapSequence::default())), (None, None));
    }

    /// A replay with 3 drafts that knows these ranks.
    fn known(windows: &[&[u8]]) -> Replay {
        Replay { k: 3, windows: windows.iter().map(|w| w.to_vec()).collect() }
    }

    #[test]
    fn a_walk_goes_on_behind_what_it_accepts() {
        let r = known(&[&[1, 1, 3], &[1, 1, 1], &[0], &[2], &[1, 0], &[1, 1], &[1], &[]]);
        let of = |k| {
            let w = walk(from_ref(&r), k);
            (w.steps, w.drafted, w.accepted)
        };
        assert_eq!(of(0), (8, vec![], vec![]), "without drafts a step for every token");
        // From 0 with one accepted to 2, 3, 4, and with one to 6, and with one to the end.
        assert_eq!(of(1), (5, vec![5], vec![3]));
        // From 0 with two accepted to 3, 4, 6 and the end. There is room for one draft at 6.
        assert_eq!(of(2), (4, vec![4, 3], vec![3, 1]));
        assert_eq!(of(3), (4, vec![4, 3, 3], vec![3, 1, 0]));
        assert_eq!(r.ranks(2).collect::<Vec<_>>(), [&[1, 1][..], &[2], &[1, 0], &[1]]);
        assert_eq!(r.ranks(3).collect::<Vec<_>>(), [&[1, 1, 3][..], &[2], &[1, 0], &[1]]);
        // Texts add up, and each of them ends its last block.
        let two = walk(&[r.clone(), r.clone()], 2);
        assert_eq!((two.steps, two.tokens, two.drafted, two.accepted), (8, 16, vec![8, 6], vec![6, 2]));
        assert_eq!(two.blocks, [(8.0, 4.0), (8.0, 4.0)]);
    }

    #[test]
    #[should_panic(expected = "a replay with 3 drafts says nothing of 4")]
    fn a_walk_with_more_drafts_than_were_replayed_is_a_mistake() {
        walk(&[known(&[&[1, 1, 1], &[1, 1], &[1], &[]])], 4);
    }

    #[test]
    fn a_walk_emits_every_token_once() {
        let mut rng = Rng::new(9);
        for n in [1, 2, 63, 64, 65, 500] {
            // Any drafts at all, most of them right.
            let window = |i: usize, rng: &mut Rng| {
                let mut ranks = vec![];
                while ranks.len() < 3.min(n - 1 - i) && ranks.last().is_none_or(|&r| r == 1) {
                    ranks.push(if rng.next_u64() % 3 > 0 { 1 } else { rng.next_u64() as u8 % 9 });
                }
                ranks
            };
            let r = Replay { k: 3, windows: (0..n).map(|i| window(i, &mut rng)).collect() };
            for k in 0..=3 {
                let w = walk(from_ref(&r), k);
                assert_eq!(w.steps + w.accepted.iter().sum::<u64>(), n as u64);
                assert_eq!((w.tokens, w.blocks.iter().map(|b| b.0).sum::<f64>()), (n as u64, n as f64));
                assert_eq!(w.blocks.iter().map(|b| b.1).sum::<f64>(), w.steps as f64);
                assert_eq!(w.blocks.len(), n.div_ceil(BLOCK));
                assert_eq!(w.per_step().value, n as f64 / w.steps as f64);
            }
        }
    }

    #[test]
    fn an_estimate_has_the_error_of_its_blocks() {
        // 12 / 6, off by 0, 1 and −1 in the blocks: √(2 · 3 / 2) / 6.
        let r = ratio(&[(4.0, 2.0), (5.0, 2.0), (3.0, 2.0)]);
        assert!((r.value - 2.0).abs() < 1e-12 && (r.error - 3f64.sqrt() / 6.0).abs() < 1e-12, "{r:?}");
        assert_eq!(ratio(&[(5.0, 2.0)]), Estimate { value: 2.5, error: f64::INFINITY });

        let with = |steps: &[f64]| Walk { blocks: steps.iter().map(|&s| (64.0, s)).collect(), ..Default::default() };
        let (base, same, better) = (with(&[40.0, 20.0, 30.0]), with(&[40.0, 20.0, 30.0]), with(&[32.0, 16.0, 24.0]));
        assert_eq!(same.gain(&base), Estimate { value: 0.0, error: 0.0 });
        // A quarter more in hard blocks and easy ones: certain, although neither walk alone is.
        let gain = better.gain(&base);
        assert!((gain.value - 0.25).abs() < 1e-12 && gain.error < 1e-12, "{gain:?}");
        assert!(better.per_step().error > 0.2, "{:?}", better.per_step());
        assert!((base.gain(&better).value + 0.2).abs() < 1e-12);
    }

    #[test]
    #[should_panic(expected = "walks through different texts")]
    fn walks_through_different_texts_do_not_compare() {
        walk(&[known(&[&[]])], 1).gain(&walk(&[known(&[&[1], &[]])], 1));
    }
}
