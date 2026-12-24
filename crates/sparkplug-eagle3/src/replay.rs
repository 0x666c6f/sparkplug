//! What a drafter's drafts are worth, from a text that the model wrote and the trunk's taps for it (ADR-013
//! §2.7): without a GPU, and without a run of the engine for every drafter.
//!
//! An export ([`crate::export`]) holds all that a drafter reads of the trunk. And the engine keeps a draft
//! if it is the token that the trunk gives at its position, be it the likeliest or drawn with the request's
//! seed: the token that the text has there. So [`replay`] drafts behind every row of the text with the
//! engine's drafter ([`crate::forward`]), and [`walk`] takes the steps that the engine would have taken with
//! any number of drafts to a window, [`walk_priced`] those that it takes if it picks the number itself and
//! drafts without the screen (`--no-draft-screen`): with it the engine also goes by how sure the drafter is of
//! each draft. `tests/engine.rs` compares them with those it does take.
//!
//! One export serves every drafter of its trunk: the plain MTP head, which reads the last tap alone, and
//! 3-tap drafters in any format. They are all judged by the same text, so [`Walk::gain`] compares them block
//! by block of it and knows its own error.
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

use rayon::prelude::*;
use sparkplug_core::arch::Drafter;
use sparkplug_core::backend::{SPK_FULL_K_ENTRIES, SPK_STEP_ROWS};
use sparkplug_core::engine::batch::{plan_steps, StepClass, StepEntry};
use sparkplug_core::engine::k::{KRule, Need, MAX_DRAFTS};
use sparkplug_core::engine::window::Drafting;
use sparkplug_core::engine::StepCosts;
use sparkplug_core::ids::RequestId;
use sparkplug_core::numerics::bf16_to_f32;

use crate::export::{TapConfig, TapSequence};
use crate::forward::{argmax, chains, enter_trunk, DrafterWeights, Entered, KvRow, Taps, TrunkRow, LANES};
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
    /// Rows that the drafter had no numbers for ([`Replay::not_finite`]).
    not_finite: usize,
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
        None => (format!("the last one of {}", a.n_layers), shard.layers[2].checked_add(1) == Some(a.n_layers)),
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

/// Which candidate of the draft head `token` is, by these logits: 1 if and only if it is the draft, the head's
/// argmax. Of two that score alike the first is ahead, and one without a score, or without a row, is none.
fn rank(head_ids: Option<&[u32]>, logits: &[f32], token: u32) -> u8 {
    let row = head_ids.map_or(Some(token as usize), |ids| ids.iter().position(|&id| id == token));
    let Some(row) = row.filter(|&row| row < logits.len()) else { return 0 };
    let draft = argmax(logits);
    if row == draft {
        return 1;
    }
    let ahead = logits.iter().enumerate().filter(|&(i, l)| i == draft || *l > logits[row] || (*l == logits[row] && i < row)).count();
    if ahead < RANKS && !logits[row].is_nan() {
        ahead as u8 + 1
    } else {
        0
    }
}

/// The rows of a text that are held at once with all that the block makes of them, some 0.36 GB at NemoChonk-Nano's
/// widths. Of the rows before them there is what a context keeps, a seventeenth of it.
const ROWS: usize = 8_192;

/// Drafts up to `k` tokens behind every row of `seq` that the engine could have drafted from. Of the text,
/// `prompt` tokens are the prompt and the model wrote the others.
pub fn replay(w: &DrafterWeights, shard: &TapConfig, seq: &TapSequence, prompt: usize, k: usize) -> Result<Replay, DrafterError> {
    check(w, shard)?;
    seq.validate(*shard).map_err(|e| DrafterError::Format(e.to_string()))?;
    let n = seq.token_ids.len();
    if prompt == 0 || prompt > n {
        return Err(DrafterError::Shape(format!("a prompt of {prompt} tokens in a text of {n}")));
    }
    Ok(replay_by(ROWS, w, seq, prompt, k))
}

/// [`replay`] of a text that fits the drafter, `most` rows at a time.
fn replay_by(most: usize, w: &DrafterWeights, seq: &TapSequence, prompt: usize, k: usize) -> Replay {
    let ids = &seq.token_ids;
    // The engine never drafts the last token that it may emit: the trunk gives that one anyway.
    let drafted = |p: usize| &ids[p + 2..ids.len() - 1][..k.min(ids.len() - 3 - p)];
    let (mut windows, mut not_finite, mut kv) = (vec![], 0, Vec::<KvRow>::new());
    // A row is paired with the token behind it, and what is drafted behind that has to be in the text: the
    // last two rows have nothing to draft.
    let all: Vec<usize> = (0..ids.len().saturating_sub(2)).collect();
    for block in all.chunks(most) {
        let (begin, end) = (block[0], block[0] + block.len());
        let rows: Vec<Entered> = block.par_chunks(LANES).flat_map_iter(|rows| read(w, seq, rows)).collect();
        kv.extend(rows.iter().map(|row| row.kv.clone()));
        let context: Vec<&KvRow> = kv.iter().collect();
        // Every thread takes the next row that there is something to draft behind when one of its chains has ended.
        let first = begin.max(prompt - 1);
        let next = AtomicUsize::new(first);
        let ended: Vec<(usize, Vec<u8>, bool)> = (0..rayon::current_num_threads())
            .into_par_iter()
            .flat_map_iter(|_| {
                let free = std::iter::from_fn(|| Some(next.fetch_add(1, Relaxed)).filter(|&p| p < end && !drafted(p).is_empty()));
                chains(w, free.map(|p| ((p, vec![], true), &rows[p - begin], &context[..=p])), |(p, ranks, finite), out| {
                    *finite &= out.logits.iter().all(|l| l.is_finite());
                    ranks.push(rank(w.head_ids.as_deref(), &out.logits, drafted(*p)[ranks.len()]));
                    ranks.last() == Some(&1) && ranks.len() < drafted(*p).len()
                })
            })
            .collect();
        let at = windows.len();
        windows.resize(at + end.saturating_sub(first), vec![]);
        for (p, ranks, finite) in ended {
            windows[at + p - first] = ranks;
            not_finite += usize::from(!finite);
        }
    }
    Replay { k, windows, not_finite }
}

/// `rows` of a text, as they enter the drafter's block.
fn read(w: &DrafterWeights, seq: &TapSequence, rows: &[usize]) -> Vec<Entered> {
    let d = w.arch.d_model;
    let of = |p: usize| {
        let [xa0, xa1, fin] = [0, 1, 2].map(|t| seq.taps[(3 * p + t) * d..][..d].iter().map(|&b| bf16_to_f32(b)).collect::<Vec<f32>>());
        // A plain drafter does without the taps.
        let taps = w.fc_3tap.is_some().then(|| Taps::capture(&xa0, &xa1, &fin, w.arch.eps));
        (seq.token_ids[p + 1], fin, taps)
    };
    let read: Vec<(u32, Vec<f32>, Option<Taps>)> = rows.iter().map(|&p| of(p)).collect();
    enter_trunk(w, &read.iter().map(|(token, fin, taps)| TrunkRow { token: *token, fin, taps: taps.as_ref() }).collect::<Vec<_>>())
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

    /// Of those tokens, the ones behind which the draft head scored a candidate with an infinity or a NaN.
    /// The engine takes such a drafter as it is and rejects its drafts, so its walks are right. But they are
    /// of weights that overflow, and not of what was trained.
    pub fn not_finite(&self) -> usize {
        self.not_finite
    }

    fn covers(&self, k: usize) {
        assert!(k <= self.k, "a replay with {} drafts says nothing of {k}", self.k);
    }

    /// The steps of the engine with `k` drafts in every window that has room for them: the token that each
    /// begins behind, its drafts, and the ranks that are known of them.
    fn steps(&self, k: usize) -> impl Iterator<Item = (usize, usize, &[u8])> {
        self.covers(k);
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

    /// The steps of the engine with as many drafts as `rule` has it, up to `most`: the token that each begins
    /// behind, its drafts, and those that hold. It is the engine's loop over one request (`engine/step.rs`),
    /// with its own [`Drafting`] and its own plan, and the text in the model's place.
    fn priced(&self, most: usize, rule: &mut KRule) -> Vec<(usize, usize, usize)> {
        self.covers(most);
        let class = StepClass { host: false, screened: true, speculates: most > 0, room: true };
        let mut drafting = Drafting::new(most as u8, 0, None);
        let (mut steps, mut at, mut left) = (vec![], None, 1 + self.tokens() as u32);
        loop {
            let (windows, next) = drafting.look(left, true, at.is_none());
            let plan = plan_steps(&[StepEntry { id: RequestId(0), class, windows, next, fixed: false, stepped: 0 }], 1, rule).remove(0);
            rule.programs += 1;
            let drafts = usize::from(plan.drafts[0]);
            // The first program reads the prompt's last row and has no drafts. The token that it emits is not a step's.
            let kept = at.map_or(0, |at: usize| held(&self.windows[at][..drafts.min(self.windows[at].len())]));
            steps.extend(at.map(|at| (at, drafts, kept)));
            // Of the tokens it matters only which drafts are among them: a 0 is one that is right.
            drafting.observe(drafts, kept, false, &[0; MAX_DRAFTS + 1][..=kept]);
            left -= 1 + kept as u32;
            if left == 0 {
                return steps;
            }
            // A program that made no drafts is asked for some once more, by what has become of its window.
            let made = match plan.drafter {
                Drafter::Track => {
                    let (windows, right) = drafting.behind(left, true);
                    rule.make(&[Need::behind(&windows, right, false)], false)
                }
                made => made.drafts(),
            };
            let behind = at.map_or(0, |at| at + 1 + kept);
            let ranks = &self.windows[behind];
            drafting.leave(&std::array::from_fn(|i| u32::from(i > 0 && ranks.get(i - 1) != Some(&1))), made);
            at = Some(behind);
        }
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
    let mut w = Walk::of(k);
    for text in texts {
        w.add(text, text.steps(k).map(|(at, drafts, ranks)| (at, drafts, held(ranks))));
    }
    w
}

/// Goes through `texts` as the engine does if nobody names a K (`KPolicy::Priced`): with up to `most` drafts to
/// a window, as many as pay by `costs` and by what became of the text's drafts so far. Each text has to have
/// been replayed with `most`, or more.
///
/// The number depends on who shares the program. Here it is nobody: the texts are requests to an engine that
/// was just opened, one after the other, each in a slot with room for it and without drafts from the host. A
/// text that ends with a stop token may have other windows close to its end, for the engine does not see that
/// coming.
pub fn walk_priced(texts: &[Replay], most: usize, costs: StepCosts) -> Walk {
    assert!(most <= MAX_DRAFTS, "a window has {MAX_DRAFTS} drafts at the most, not {most}");
    let mut rule = KRule { full: SPK_FULL_K_ENTRIES as usize, rows: SPK_STEP_ROWS as usize, costs, programs: 0 };
    let mut w = Walk::of(most);
    for text in texts {
        w.add(text, text.priced(most, &mut rule));
    }
    w
}

/// A number and its standard error.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Estimate {
    /// NaN if there is nothing to go by: texts without a step.
    pub value: f64,
    /// Infinite if there is but one block to go by, or none.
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
    /// One that has not begun, with windows of up to `most` drafts.
    fn of(most: usize) -> Walk {
        Walk { drafted: vec![0; most], accepted: vec![0; most], ..Default::default() }
    }

    /// Goes on through another text, by these steps: the token that each begins behind, its drafts, and those it
    /// keeps.
    fn add(&mut self, text: &Replay, steps: impl IntoIterator<Item = (usize, usize, usize)>) {
        let first = self.blocks.len();
        self.blocks.extend(text.windows.chunks(BLOCK).map(|b| (b.len() as f64, 0.0)));
        self.tokens += text.tokens() as u64;
        for (at, drafts, kept) in steps {
            self.steps += 1;
            self.blocks[first + at / BLOCK].1 += 1.0;
            self.drafted[..drafts].iter_mut().for_each(|n| *n += 1);
            self.accepted[..kept].iter_mut().for_each(|n| *n += 1);
        }
    }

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
            assert_eq!((r.tokens(), r.not_finite()), (n - prompt - 1, 0));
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
            for last in [4, 6, u16::MAX] {
                assert!(refused(w, TapConfig { layers: [1, 3, last], ..shard }, &seq, 4).contains(&format!("[1, 3, {last}]")), "the readout is not among them");
            }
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
        for beyond in [10, u32::MAX] {
            assert_eq!(rank(None, &logits, beyond), 0, "and none for what is not in it");
        }
    }

    /// The engine drafts on whatever the head gives: its argmax begins with the first row and moves on to what is
    /// larger, which a NaN never is, and beside which nothing is.
    #[test]
    fn a_rank_is_that_of_the_engine_s_draft_whatever_the_logits_are() {
        let (nan, inf) = (f32::NAN, f32::INFINITY);
        let ranks = |logits: &[f32]| (0..logits.len() as u32).map(|t| rank(None, logits, t)).collect::<Vec<_>>();
        assert_eq!(ranks(&[1.0, nan, 3.0, nan]), [2, 0, 1, 0], "a NaN is never drafted");
        assert_eq!(ranks(&[nan, 1.0, 3.0, nan]), [1, 3, 2, 0], "but in the first row");
        assert_eq!(ranks(&[nan; 3]), [1, 0, 0]);
        assert_eq!(ranks(&[-inf, inf, 0.0, inf]), [4, 1, 3, 2]);
        assert_eq!(ranks(&[0.0, -0.0, 0.0]), [1, 2, 3], "zeros are alike");
    }

    #[test]
    fn a_drafter_that_gives_no_numbers_does_not_pass_for_one_that_is_always_right() {
        for three_tap in [false, true] {
            let (mut w, shard) = drafter(three_tap);
            let (n, prompt, k) = (60, 5, 4);
            let seq = text(&w, &shard, n, 3);
            w.block.out_norm.fill(f32::NAN);
            let r = replay(&w, &shard, &seq, prompt, k).unwrap();
            // Its drafts are the token of the head's first row, all of them.
            let first = w.head_ids.as_ref().unwrap()[0];
            for (at, ranks) in r.windows.iter().enumerate() {
                let there = &seq.token_ids[prompt + at + 1..n - 1];
                assert_eq!(held(ranks), there.iter().take(k).take_while(|&&t| t == first).count(), "window {at}");
            }
            assert!(walk(from_ref(&r), k).accepted[0] < 5);
            // The last window has no room for a draft.
            assert_eq!(r.not_finite(), r.tokens() - 1);
        }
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
        Replay { k: 3, windows: windows.iter().map(|w| w.to_vec()).collect(), not_finite: 0 }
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
    #[should_panic(expected = "a replay with 3 drafts says nothing of 4")]
    fn nor_does_the_engine_pick_more_than_were_replayed() {
        walk_priced(&[known(&[&[1, 1, 1], &[1, 1], &[1], &[]])], 4, StepCosts::default());
    }

    #[test]
    #[should_panic(expected = "a window has 7 drafts at the most, not 8")]
    fn nor_more_than_a_window_has() {
        walk_priced(&[Replay { k: 9, ..known(&[&[]]) }], 8, StepCosts::default());
    }

    /// A text of `n` tokens behind the first one, replayed with 7 drafts: of three drafts `right` hold.
    fn drafted(n: usize, right: u64, rng: &mut Rng) -> Replay {
        let mut window = |i: usize| {
            let mut ranks = vec![];
            while ranks.len() < 7.min(n - 1 - i) && ranks.last().is_none_or(|&r| r == 1) {
                ranks.push(if rng.next_u64() % 3 < right { 1 } else { [0, 2, 3, 8][rng.next_u64() as usize % 4] });
            }
            ranks
        };
        Replay { k: 7, windows: (0..n).map(&mut window).collect(), not_finite: 0 }
    }

    #[test]
    fn a_walk_emits_every_token_once() {
        let mut rng = Rng::new(9);
        for n in [1, 2, 63, 64, 65, 500] {
            for right in 0..=3 {
                let r = drafted(n, right, &mut rng);
                for k in 0..=7 {
                    for w in [walk(from_ref(&r), k), walk_priced(from_ref(&r), k, StepCosts::default())] {
                        assert_eq!(w.steps + w.accepted.iter().sum::<u64>(), n as u64);
                        assert_eq!((w.tokens, w.blocks.iter().map(|b| b.0).sum::<f64>()), (n as u64, n as f64));
                        assert_eq!(w.blocks.iter().map(|b| b.1).sum::<f64>(), w.steps as f64);
                        assert_eq!(w.blocks.len(), n.div_ceil(BLOCK));
                        assert_eq!(w.per_step().value, n as f64 / w.steps as f64);
                        assert_eq!((w.drafted.len(), w.accepted.len()), (k, k));
                        // A draft is there if the one before it is, and kept if that one is.
                        assert!(w.drafted.iter().zip(&w.accepted).all(|(drafted, kept)| kept <= drafted) && w.drafted.is_sorted_by(|a, b| a >= b));
                    }
                }
            }
        }
    }

    /// What the engine knows of a drafter it has from the text's own steps, so the same drafter gets as many drafts
    /// as it is good for.
    #[test]
    fn a_drafter_is_given_the_drafts_that_it_is_worth() {
        let mut rng = Rng::new(10);
        let steps = |right: u64, rng: &mut Rng| {
            let r = drafted(2_000, right, rng);
            let (fixed, priced) = (walk(from_ref(&r), 7), walk_priced(from_ref(&r), 7, StepCosts::default()));
            assert_eq!(walk_priced(from_ref(&r), 0, StepCosts::default()), walk(from_ref(&r), 0), "no drafts leave nothing to pick");
            assert!(priced.steps >= fixed.steps && priced.steps <= 2_000);
            (priced.drafted[0] as f64 / priced.steps as f64, priced.drafted[6] as f64 / priced.steps as f64)
        };
        // Always right: full windows once that is known. Two of three: a draft in every step, and hardly ever seven.
        let [never, often, always] = [0, 2, 3].map(|right| steps(right, &mut rng));
        assert!(always.0 > 0.99 && always.1 > 0.9, "{always:?}");
        assert!(often.0 > 0.99 && often.1 < 0.1, "{often:?}");
        // Never right: one draft now and then, to see whether it still is not.
        assert!(never.0 > 0.0 && never.0 < 0.2 && never.1 == 0.0, "{never:?}");
    }

    /// The engine counts its programs from the first request on, and one in 17 tries a draft more.
    #[test]
    fn texts_follow_one_another_in_one_engine() {
        let mut rng = Rng::new(11);
        let texts: Vec<Replay> = (0..20).map(|_| drafted(100, 1, &mut rng)).collect();
        let together = walk_priced(&texts, 7, StepCosts::default());
        let alone: Vec<Walk> = texts.iter().map(|t| walk_priced(from_ref(t), 7, StepCosts::default())).collect();
        assert_eq!((together.tokens, together.blocks.len()), (2_000, 40));
        assert_eq!(walk_priced(&texts[..1], 7, StepCosts::default()), alone[0]);
        // Each text has a drafter's average to begin with, whatever the last one was like, but not the first count.
        assert_ne!(together.drafted, (0..7).map(|p| alone.iter().map(|w| w.drafted[p]).sum()).collect::<Vec<u64>>());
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

    /// A shard may hold nothing but texts of a prompt and one token.
    #[test]
    fn texts_without_a_step_have_no_estimate() {
        for texts in [&[][..], &[known(&[])], &[known(&[]), known(&[])]] {
            for w in [walk(texts, 3), walk_priced(texts, 3, StepCosts::default())] {
                assert_eq!((w.steps, w.tokens, &w.drafted, &w.accepted), (0, 0, &vec![0; 3], &vec![0; 3]));
                for e in [w.per_step(), w.gain(&w)] {
                    assert!(e.value.is_nan() && e.error == f64::INFINITY, "{e:?}");
                }
            }
        }
    }

    /// The rows of a text go through the drafter in blocks, and where a block ends is nothing to a draft.
    #[test]
    fn a_text_is_replayed_the_same_in_blocks_of_any_size() {
        for three_tap in [false, true] {
            let (w, shard) = drafter(three_tap);
            let seq = text(&w, &shard, 60, 12);
            for prompt in [1, 5, 40, 58, 59, 60] {
                let whole = replay(&w, &shard, &seq, prompt, 4).unwrap();
                assert_eq!(whole.tokens(), 59_usize.saturating_sub(prompt));
                for most in [1, 2, LANES, LANES + 1, 39, 57, 58, 59] {
                    assert_eq!(replay_by(most, &w, &seq, prompt, 4), whole, "{most} rows at a time, a prompt of {prompt}");
                }
            }
        }
    }

    #[test]
    #[should_panic(expected = "walks through different texts")]
    fn walks_through_different_texts_do_not_compare() {
        walk(&[known(&[&[]])], 1).gain(&walk(&[known(&[&[1], &[]])], 1));
    }
}
