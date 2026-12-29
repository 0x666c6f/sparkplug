//! Sampled drafts and the residual rule (docs/V2_SPEC_TREE.md §5.2, §5.3; `--draft-rule residual`).
//!
//! The draft head draws a draft `d` from a distribution `q` instead of taking its best token, and
//! K14 samples the row that verifies it from the trunk's distribution `p` by rejection against `q`:
//! with probability `min(1, p(d) ÷ q(d))` the row's token is `d`, otherwise it is drawn from
//! `max(p − q, 0)`. Whatever `q` is, the token is distributed as `p`, and it is `d` as often as any
//! rule can make it (`Σ min(p, q)`). A rejected row never emits its draft, since the residual has
//! nothing there, so K14's verification is unchanged: it keeps the leading rows whose token is
//! their draft.
//!
//! `q` is what `min_p` keeps of the draft head's candidates at the drafter's temperature. The draft
//! head stores it, ids and weights, in the slot's [draft records](Records); K14 reads it there. Both
//! sides of the rule so use the same numbers, which is all its exactness asks of `q`.
//!
//! One definition for every site: the reference backend's K13 and K14, the engine's host sampler
//! (which samples a step again from the full logits when a screen overflowed), and — operation for
//! operation — the device kernels (`l1_draft_screen.cu`, `k14_sample.cu`). The arithmetic of the
//! accept test and of the residual draw is that of `sparkplug_spec::Verifier` under
//! `Rule::Residual` with one sampled child, variates included.
use crate::backend::{Dev, SpkStepCtl};
use crate::error::BackendError;
use crate::ids::{Position, TokenId};
use crate::numerics::philox4x32_10;
use crate::sampler::{best_of, draw, kept_candidates, weight, Kept, RowSampler, SamplingParams, SCREEN_MIN_P};

/// How the MTP drafts of a request are made and verified (`--draft-rule`).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum DraftRule {
    /// The draft head's best token, kept where the trunk samples the same one. The tokens are those of
    /// K = 0 at the same seed (invariant I8).
    #[default]
    Greedy,
    /// At a temperature above 0: a draft drawn at `scale` times the sampler's temperature, kept by the
    /// residual rule. The distribution of the text is that of K = 0; its tokens at a given seed are not.
    Residual { scale: f32 },
}

impl DraftRule {
    /// The scale of `--draft-rule residual` without `--draft-temp-scale`.
    pub const DEFAULT_SCALE: f32 = 0.8;
}

/// The sampled drafts of the window a request's step runs, for the host's samples of its rows.
#[derive(Debug, Clone, Default)]
pub struct Coupled {
    /// The position of row 0's token.
    first: Position,
    rows: Vec<Option<Draft>>,
}

impl Coupled {
    /// What `records` vouch for in the window of `ctl`, the control block as its step found it.
    pub fn of(records: &Records, ctl: &SpkStepCtl) -> Coupled {
        Coupled { first: ctl.position + 1, rows: (0..ctl.k_drafts as usize).map(|r| records.vouched(ctl, r).cloned()).collect() }
    }

    /// The draft that the token of `position` is sampled against, if it is one of these.
    pub fn at(&self, position: Position) -> Option<&Draft> {
        self.rows.get(position.checked_sub(self.first)? as usize)?.as_ref()
    }

    pub fn clear(&mut self) {
        self.rows.clear();
    }
}

/// The drafts a generation of records has a place for: `window_ids[1..=7]`.
pub const DRAFTS: usize = 7;
/// The most tokens of a draft's distribution: the cap of the draft head's screen.
pub const KEEP: usize = 512;
/// Bytes before the first draft of a generation: the position, and eight reserved.
pub const HEADER_BYTES: usize = 16;
/// Bytes of one draft: its token, the size of its distribution, the ids and the weights.
pub const DRAFT_BYTES: usize = 8 + 8 * KEEP;
/// Bytes of one generation of a slot's records, rounded up to whole cache lines.
pub const GEN_BYTES: usize = 28_800;
/// Bytes of a slot's records: two generations.
pub const SLOT_BYTES: u64 = 2 * GEN_BYTES as u64;

const _: () = assert!(HEADER_BYTES + DRAFTS * DRAFT_BYTES <= GEN_BYTES && GEN_BYTES % 64 == 0);

/// The Philox streams of the rule's variates (counter word 2; K14's plain draw is stream 0).
pub const STREAM_ACCEPT: u32 = 1;
pub const STREAM_RESIDUAL: u32 = 2;
pub const STREAM_DRAFT: u32 = 3;

/// A variate in `[0, 1)` with 53 bits, for a request seed, a position and a stream.
pub fn uniform53(seed: u64, position: Position, stream: u32) -> f64 {
    let b = philox4x32_10([position as u32, (position >> 32) as u32, stream, 0], [seed as u32, (seed >> 32) as u32]);
    ((((b[0] as u64) << 32) | b[1] as u64) >> 11) as f64 * (1.0 / 9_007_199_254_740_992.0)
}

/// A token of a draft's distribution and its weight (any scale).
pub type Weighted = (TokenId, f32);

/// The distribution a draft is drawn from: what `min_p` (0.005 at least) keeps of `cands` at the
/// drafter's temperature `td > 0`, by logit descending and id ascending, each with K14's weight
/// rounded to single precision. Empty if `cands` is, or if it holds no number.
pub fn draft_dist(cands: impl Iterator<Item = (TokenId, f32)> + Clone, td: f32, min_p: f32) -> Vec<Weighted> {
    let floor = min_p.max(SCREEN_MIN_P);
    let kept = kept_candidates(cands, td, floor);
    // `kept_candidates` keeps the best token whatever it weighs; a list whose best token does not pass
    // (no number, or a `min_p` above 1) is no distribution.
    if kept.iter().any(|k| k.2.is_nan() || k.2 < floor as f64) {
        return vec![];
    }
    kept.into_iter().map(|(id, _, w)| (id, w as f32)).collect()
}

/// The draft for the token at `position`, drawn from `dist` (not empty) with the variate of
/// [`STREAM_DRAFT`]: the inverse-CDF draw over the weights in order, summed in double precision.
pub fn draw_draft(dist: &[Weighted], seed: u64, position: Position) -> TokenId {
    let total = dist.iter().fold(0.0f64, |z, d| z + d.1 as f64);
    let u = uniform53(seed, position, STREAM_DRAFT) * total;
    let mut cum = 0.0f64;
    for d in dist {
        cum += d.1 as f64;
        if u < cum {
            return d.0;
        }
    }
    dist[dist.len() - 1].0
}

/// How many of the kept weights `top_k` and `top_p` leave, and their sum: `sampler::draw`'s.
fn truncated(kept: &[Kept], top_k: u32, top_p: f32) -> (usize, f64) {
    let sum = |n: usize| kept[..n].iter().fold(0.0f64, |z, k| z + k.2);
    let mut keep = if top_k > 0 { kept.len().min(top_k as usize) } else { kept.len() };
    if top_p < 1.0 {
        let bound = top_p as f64 * sum(keep);
        let (mut cum, mut n) = (0.0f64, 0);
        for k in &kept[..keep] {
            n += 1;
            cum += k.2;
            if cum >= bound {
                break;
            }
        }
        keep = n.max(1);
    }
    (keep, sum(keep))
}

/// Finds tokens in a distribution without a look at all of it: a row can keep thousands, and a draft's list has up to
/// [`KEEP`].
struct Places<'a> {
    dist: &'a [Weighted],
    /// Twice as many as tokens at least, a power of two. A token's place in `dist` is in the slot of its last bits, or
    /// in the first free one behind it.
    slots: Vec<u32>,
}

impl<'a> Places<'a> {
    const FREE: u32 = u32::MAX;

    fn of(dist: &'a [Weighted]) -> Places<'a> {
        let mut places = Places { dist, slots: vec![Self::FREE; (2 * dist.len()).next_power_of_two()] };
        for (i, d) in dist.iter().enumerate() {
            let slot = places.slot(d.0);
            // Of a token that is listed twice, the first counts.
            if places.slots[slot] == Self::FREE {
                places.slots[slot] = i as u32;
            }
        }
        places
    }

    /// The slot that has `token`, or the free one it would have.
    fn slot(&self, token: TokenId) -> usize {
        let last = self.slots.len() - 1;
        let mut slot = token as usize & last;
        while self.slots[slot] != Self::FREE && self.dist[self.slots[slot] as usize].0 != token {
            slot = (slot + 1) & last;
        }
        slot
    }

    fn find(&self, token: TokenId) -> Option<&'a Weighted> {
        self.dist.get(self.slots[self.slot(token)] as usize)
    }
}

/// The token of a row under the residual rule, and whether it is the draft.
///
/// `kept`: what `min_p` kept of the trunk's row, in `sampler::kept_candidates`' order (not empty).
/// `draft` was drawn from `dist`. `None` if `dist` does not hold `draft` with a weight above 0: such a
/// record vouches for nothing, and the row is sampled plainly.
///
/// With `p` the kept weights `top_k` and `top_p` leave over their sum, and `q` the weights of `dist`
/// over theirs: the draft if `p(d) ≥ q(d)` or `u_accept < p(d) ÷ q(d)`; otherwise the inverse-CDF
/// draw with `u_residual` over `max(p − q, 0)` in the order of `kept`, divided by its sum. Every sum
/// runs front to back in double precision.
pub fn coupled_draw(kept: &[Kept], top_k: u32, top_p: f32, seed: u64, position: Position, draft: TokenId, dist: &[Weighted]) -> Option<(TokenId, bool)> {
    let all = dist.iter().fold(0.0f64, |z, d| z + d.1 as f64);
    let q_draft = dist.iter().find(|d| d.0 == draft).map_or(0.0, |d| d.1 as f64 / all);
    if !(all > 0.0 && q_draft > 0.0) {
        return None;
    }
    let (keep, z) = truncated(kept, top_k, top_p);
    let target = kept[..keep].iter().find(|k| k.0 == draft).map_or(0.0, |k| k.2 / z);
    if target >= q_draft || uniform53(seed, position, STREAM_ACCEPT) < target / q_draft {
        return Some((draft, true));
    }
    let places = Places::of(dist);
    let residual = |k: &Kept| {
        let left = k.2 / z - places.find(k.0).map_or(0.0, |d| d.1 as f64 / all);
        if left > 0.0 {
            left
        } else {
            0.0
        }
    };
    let r: Vec<f64> = kept[..keep].iter().map(residual).collect();
    let left = r.iter().fold(0.0f64, |z, v| z + v);
    if left <= 0.0 {
        // Only rounding leads here: a rejection means the target had mass elsewhere.
        return Some(if target > 0.0 { (draft, true) } else { (kept[0].0, false) });
    }
    let u = uniform53(seed, position, STREAM_RESIDUAL);
    let (mut cum, mut pick) = (0.0f64, 0);
    for (i, v) in r.iter().enumerate() {
        let v = v / left;
        if v > 0.0 {
            pick = i;
            cum += v;
            if u < cum {
                break;
            }
        }
    }
    Some((kept[pick].0, kept[pick].0 == draft))
}

/// K14's coupled sample of the row at `position` against `draft`, with the parameters of the control
/// block (a temperature above 0): `sampler::sample_bounded` with [`coupled_draw`] in the place of the
/// plain draw. A row that keeps more than `keep_max` tokens takes the greedy token, and `false`.
pub fn coupled_bounded(
    cands: impl Iterator<Item = (TokenId, f32)> + Clone,
    ctl: &SpkStepCtl,
    position: Position,
    keep_max: u32,
    draft: &Draft,
) -> (TokenId, bool) {
    let kept = kept_candidates(cands, ctl.temperature, ctl.min_p);
    if kept.len() > keep_max as usize {
        return (kept[0].0, false);
    }
    (coupled_kept(&kept, ctl.top_k, ctl.top_p, ctl.request_seed, position, draft), true)
}

fn coupled_kept(kept: &[Kept], top_k: u32, top_p: f32, seed: u64, position: Position, draft: &Draft) -> TokenId {
    match coupled_draw(kept, top_k, top_p, seed, position, draft.token, &draft.dist) {
        Some((token, _)) => token,
        None => draw(kept, top_k, top_p, seed, position).token,
    }
}

/// The same token from a full row of logits, for a request K14 samples (`0 < temperature ≤ 1`,
/// `min_p ≥ 0.005`, no bias and no penalties): what the host emits for a row when it samples a step
/// in K14's place. `rows` is only the memory it is done in.
pub fn coupled_token(rows: &mut RowSampler, logits: &[f32], p: &SamplingParams, position: Position, draft: &Draft) -> TokenId {
    let kept = rows.kept(logits, p);
    if kept.is_empty() {
        // No weight is a number, so nothing can be drawn. K14 takes the best token then, whatever the draft is.
        return best_of(logits.iter().enumerate().map(|(i, &l)| (i as TokenId, l))).expect("no logits to sample from").0;
    }
    coupled_kept(kept, p.top_k, p.top_p, p.seed, position, draft)
}

/// The weights K14 gives a draft's candidates at the drafter's temperature, for tests that hold a
/// device to them.
pub fn draft_weight(logit: f32, td: f32, best: f32) -> f32 {
    weight(logit, td, best / td) as f32
}

/// One draft of a slot's records: the token drawn and what it was drawn from. An empty distribution:
/// the draft is the head's best token, and no row is coupled to it.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Draft {
    pub token: TokenId,
    pub dist: Vec<Weighted>,
}

/// One generation of a slot's draft records, as the draft head leaves it in device memory:
///
/// ```text
///   0  u64  position: `ctl.position` when the drafts were made; draft j is for the token of position + 1 + j
///   8  u64  reserved
///  16  draft 0 … draft 6, DRAFT_BYTES each:
///        u32 token   u32 n   u32 ids[KEEP]   f32 weights[KEEP]
/// ```
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Records {
    pub position: Position,
    pub drafts: Vec<Draft>,
}

impl Records {
    /// The address of the generation the drafts of `ctl`'s window are in; `None` for a request
    /// without sampled drafts.
    pub fn current(ctl: &SpkStepCtl) -> Option<Dev> {
        (ctl.draft_records != 0 && ctl.draft_temperature > 0.0).then(|| ctl.draft_records + (ctl.draft_gen & 1) as u64 * GEN_BYTES as u64)
    }

    /// Reads the first `drafts` drafts of the generation at `at` through `read`.
    pub fn read(at: Dev, drafts: usize, mut read: impl FnMut(Dev, &mut [u8]) -> Result<(), BackendError>) -> Result<Records, BackendError> {
        let drafts = drafts.min(DRAFTS);
        let mut bytes = vec![0u8; HEADER_BYTES + drafts * DRAFT_BYTES];
        read(at, &mut bytes)?;
        let u32_at = |i: usize| u32::from_le_bytes([bytes[i], bytes[i + 1], bytes[i + 2], bytes[i + 3]]);
        let position = u32_at(0) as u64 | (u32_at(4) as u64) << 32;
        let draft = |j: usize| {
            let base = HEADER_BYTES + j * DRAFT_BYTES;
            let n = (u32_at(base + 4) as usize).min(KEEP);
            let dist = (0..n).map(|i| (u32_at(base + 8 + 4 * i), f32::from_bits(u32_at(base + 8 + 4 * (KEEP + i))))).collect();
            Draft { token: u32_at(base), dist }
        };
        Ok(Records { position, drafts: (0..drafts).map(draft).collect() })
    }

    /// The draft these records vouch for at row `r` of the window of `ctl`, the control block as its
    /// step found it: they were made behind the window's position, the window's drafts up to this row
    /// are theirs, and the row's draft was drawn. Whether a row is coupled never depends on anything
    /// else, so every site that samples the row decides alike.
    pub fn vouched(&self, ctl: &SpkStepCtl, r: usize) -> Option<&Draft> {
        let fits = ctl.temperature > 0.0 && self.position == ctl.position && r < (ctl.k_drafts as usize).min(self.drafts.len()).min(DRAFTS);
        let same = fits && (0..=r).all(|j| self.drafts[j].token == ctl.window_ids[1 + j]);
        self.drafts.get(r).filter(|d| same && !d.dist.is_empty())
    }

    /// The bytes of draft `j`, as the draft head writes them at `HEADER_BYTES + j · DRAFT_BYTES`.
    pub fn draft_bytes(draft: &Draft) -> Vec<u8> {
        let n = draft.dist.len().min(KEEP);
        let mut out = vec![0u8; 8 + 8 * KEEP];
        out[..4].copy_from_slice(&draft.token.to_le_bytes());
        out[4..8].copy_from_slice(&(n as u32).to_le_bytes());
        for (i, d) in draft.dist[..n].iter().enumerate() {
            out[8 + 4 * i..12 + 4 * i].copy_from_slice(&d.0.to_le_bytes());
            out[8 + 4 * (KEEP + i)..12 + 4 * (KEEP + i)].copy_from_slice(&d.1.to_bits().to_le_bytes());
        }
        out
    }
}

/// The draft head's write of draft `j` of an entry with records: draft 0 begins the other generation
/// (its position, no later drafts) and makes it the current one in `ctl`. `write` stores bytes at a
/// device address.
pub fn store_draft(ctl: &mut SpkStepCtl, j: usize, draft: &Draft, mut write: impl FnMut(Dev, &[u8]) -> Result<(), BackendError>) -> Result<(), BackendError> {
    if j == 0 {
        ctl.draft_gen = (ctl.draft_gen ^ 1) & 1;
    }
    let at = ctl.draft_records + (ctl.draft_gen & 1) as u64 * GEN_BYTES as u64;
    if j == 0 {
        let mut header = [0u8; HEADER_BYTES];
        header[..8].copy_from_slice(&ctl.position.to_le_bytes());
        write(at, &header)?;
        for later in 1..DRAFTS {
            write(at + (HEADER_BYTES + later * DRAFT_BYTES + 4) as u64, &0u32.to_le_bytes())?;
        }
    }
    write(at + (HEADER_BYTES + j * DRAFT_BYTES) as u64, &Records::draft_bytes(draft))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::numerics::uniform_at;

    /// A small generator for test rows.
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }
        fn unit(&mut self) -> f32 {
            (self.next() >> 40) as f32 / (1u64 << 24) as f32
        }
    }

    fn row(r: &mut Rng, n: usize, spread: f32) -> Vec<(TokenId, f32)> {
        (0..n).map(|i| (i as TokenId, (r.unit() - 0.5) * spread)).collect()
    }

    /// The chi-square statistic of `counts` against the probabilities `p` over `n` draws, with the cells
    /// that expect fewer than five pooled, and its degrees of freedom.
    fn chi_square(counts: &[u64], p: &[f64], n: u64) -> (f64, usize) {
        let (mut stat, mut cells, mut pooled) = (0.0, 0usize, (0.0f64, 0.0f64));
        for (&c, &p) in counts.iter().zip(p) {
            let e = p * n as f64;
            if e < 5.0 {
                pooled = (pooled.0 + c as f64, pooled.1 + e);
            } else {
                stat += (c as f64 - e).powi(2) / e;
                cells += 1;
            }
        }
        if pooled.1 >= 5.0 {
            stat += (pooled.0 - pooled.1).powi(2) / pooled.1;
            cells += 1;
        } else {
            assert!(pooled.0 <= 40.0, "draws where next to none are expected: {pooled:?}");
        }
        (stat, cells.saturating_sub(1))
    }

    /// The 99.99 % point of the chi-square distribution with `k` degrees of freedom, from the
    /// Wilson–Hilferty approximation (z = 3.719).
    fn chi_limit(k: usize) -> f64 {
        let k = k.max(1) as f64;
        k * (1.0 - 2.0 / (9.0 * k) + 3.719 * (2.0 / (9.0 * k)).sqrt()).powi(3)
    }

    #[test]
    fn the_streams_are_the_plain_draws_generator_with_other_counters() {
        // Stream 0 would be `uniform_at`'s block: the first 24 bits of the same word.
        let (seed, position) = (0x1234_5678_9abc_def0, 77);
        let plain = philox4x32_10([position as u32, 0, 0, 0], [seed as u32, (seed >> 32) as u32]);
        assert_eq!(uniform_at(seed, position), (plain[0] >> 8) as f32 / 16_777_216.0);
        let all = [STREAM_ACCEPT, STREAM_RESIDUAL, STREAM_DRAFT].map(|s| uniform53(seed, position, s));
        assert!(all.iter().all(|u| (0.0..1.0).contains(u)));
        assert!(all[0] != all[1] && all[1] != all[2] && all[0] != all[2]);
        assert_eq!(uniform53(seed, position, STREAM_DRAFT), uniform53(seed, position, STREAM_DRAFT));
        assert_ne!(uniform53(seed, position, STREAM_DRAFT), uniform53(seed, position + 1, STREAM_DRAFT));
    }

    #[test]
    fn a_draft_distribution_is_what_min_p_keeps_in_rank_order() {
        let cands = [(9, 1.0f32), (4, 3.0), (7, 3.0), (2, -9.0), (5, 2.5)];
        let dist = draft_dist(cands.iter().copied(), 0.8, 0.005);
        assert_eq!(dist.iter().map(|d| d.0).collect::<Vec<_>>(), [4, 7, 5, 9]);
        assert_eq!(dist[0].1, 1.0);
        assert_eq!(dist[2].1, draft_weight(2.5, 0.8, 3.0));
        // The floor of `min_p` is K14's.
        assert_eq!(draft_dist(cands.iter().copied(), 0.8, 0.0), dist);
        assert!(draft_dist(std::iter::empty(), 0.8, 0.005).is_empty());
        assert!(draft_dist([(1, f32::NAN)].into_iter(), 0.8, 0.005).is_empty());
    }

    #[test]
    fn the_coupled_token_has_the_trunks_distribution_whatever_the_drafter_says() {
        // Rows that agree, rows that do not, a drafter that knows only some of the trunk's tokens (the
        // screen's cut), one that puts mass where the trunk has none, and truncations of the trunk.
        let mut r = Rng(258);
        let draws = 200_000u64;
        let cases: [(usize, usize, f32, f32, u32, f32, f32); 6] = [
            (12, 12, 4.0, 4.0, 0, 1.0, 1.0),
            (24, 6, 6.0, 3.0, 0, 1.0, 0.8),
            (16, 16, 5.0, 9.0, 0, 1.0, 0.8),
            (40, 9, 7.0, 5.0, 5, 1.0, 1.0),
            (40, 30, 7.0, 5.0, 0, 0.7, 0.8),
            (8, 3, 2.0, 2.0, 0, 1.0, 0.5),
        ];
        for (case, &(n, known, spread, draft_spread, top_k, top_p, scale)) in cases.iter().enumerate() {
            let trunk = row(&mut r, n, spread);
            // The drafter sees a noisy copy of some of the trunk's tokens, and two of its own.
            let mut drafter: Vec<(TokenId, f32)> = trunk.iter().take(known).map(|&(id, l)| (id, l + (r.unit() - 0.5) * draft_spread)).collect();
            drafter.extend([(1000, 1.0), (1001, 0.5)]);
            let (t, min_p) = (0.9f32, 0.005f32);
            let kept = kept_candidates(trunk.iter().copied(), t, min_p);
            let (keep, z) = truncated(&kept, top_k, top_p);
            let p: Vec<f64> = kept[..keep].iter().map(|k| k.2 / z).collect();
            let dist = draft_dist(drafter.iter().copied(), t * scale, min_p);
            let all: f64 = dist.iter().map(|d| d.1 as f64).sum();
            let mut counts = vec![0u64; keep];
            let (mut accepted, mut drafted) = (0u64, vec![0u64; dist.len()]);
            for seed in 0..draws {
                let seed = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ case as u64;
                let d = draw_draft(&dist, seed, 40);
                drafted[dist.iter().position(|x| x.0 == d).unwrap()] += 1;
                let (token, was_draft) = coupled_draw(&kept, top_k, top_p, seed, 40, d, &dist).expect("the draft is of its distribution");
                assert_eq!(was_draft, token == d);
                accepted += was_draft as u64;
                counts[kept[..keep].iter().position(|k| k.0 == token).expect("a token the trunk rules out")] += 1;
            }
            let (stat, df) = chi_square(&counts, &p, draws);
            assert!(stat < chi_limit(df), "case {case}: the emitted tokens are not the trunk's: chi² {stat:.1} over {df} degrees");
            // The drafts are the drafter's.
            let q: Vec<f64> = dist.iter().map(|d| d.1 as f64 / all).collect();
            let (stat, df) = chi_square(&drafted, &q, draws);
            assert!(stat < chi_limit(df), "case {case}: the drafts are not the drafter's: chi² {stat:.1} over {df} degrees");
            // And kept as often as any rule can keep them: Σ min(p, q).
            let overlap: f64 = kept[..keep].iter().zip(&p).map(|(k, &p)| p.min(dist.iter().find(|d| d.0 == k.0).map_or(0.0, |d| d.1 as f64 / all))).sum();
            let rate = accepted as f64 / draws as f64;
            let sd = (overlap * (1.0 - overlap) / draws as f64).sqrt();
            assert!((rate - overlap).abs() < 4.5 * sd + 1e-9, "case {case}: {rate} of the drafts kept, Σ min(p, q) = {overlap}");
        }
    }

    #[test]
    fn a_test_of_the_distribution_notices_the_equality_rule_taken_for_the_residual_one() {
        // The control of the test above: a rule that is not exact fails it. Here a sampled draft is kept
        // with probability p(d)/q(d) and the plain draw taken otherwise, without the residual.
        let mut r = Rng(9);
        let trunk = row(&mut r, 12, 4.0);
        let drafter: Vec<(TokenId, f32)> = trunk.iter().map(|&(id, l)| (id, l + (r.unit() - 0.5) * 6.0)).collect();
        let kept = kept_candidates(trunk.iter().copied(), 0.9, 0.005);
        let z: f64 = kept.iter().map(|k| k.2).sum();
        let p: Vec<f64> = kept.iter().map(|k| k.2 / z).collect();
        let dist = draft_dist(drafter.iter().copied(), 0.9, 0.005);
        let all: f64 = dist.iter().map(|d| d.1 as f64).sum();
        let mut counts = vec![0u64; kept.len()];
        let draws = 200_000u64;
        for seed in 0..draws {
            let d = draw_draft(&dist, seed, 40);
            let q = dist.iter().find(|x| x.0 == d).unwrap().1 as f64 / all;
            let at = kept.iter().position(|k| k.0 == d);
            let token = match at {
                Some(i) if uniform53(seed, 40, STREAM_ACCEPT) < p[i] / q => d,
                _ => draw(&kept, 0, 1.0, seed, 40).token,
            };
            counts[kept.iter().position(|k| k.0 == token).unwrap()] += 1;
        }
        let (stat, df) = chi_square(&counts, &p, draws);
        assert!(stat > chi_limit(df), "a biased rule passed: chi² {stat:.1} over {df} degrees");
    }

    #[test]
    fn a_rejected_row_never_emits_its_draft_and_a_draft_the_trunk_rules_out_is_never_emitted() {
        let mut r = Rng(4);
        for case in 0..2_000u64 {
            let trunk = row(&mut r, 20, 8.0);
            let drafter = row(&mut r, 26, 8.0);
            let kept = kept_candidates(trunk.iter().copied(), 1.0, 0.005);
            let dist = draft_dist(drafter.iter().copied(), 0.8, 0.005);
            let d = draw_draft(&dist, case, 9);
            let (token, was_draft) = coupled_draw(&kept, 0, 1.0, case, 9, d, &dist).unwrap();
            assert!(kept.iter().any(|k| k.0 == token), "case {case}");
            assert_eq!(was_draft, token == d, "case {case}");
        }
    }

    #[test]
    fn a_record_that_does_not_hold_the_draft_vouches_for_nothing() {
        let kept = kept_candidates([(1, 2.0f32), (2, 1.0)].into_iter(), 1.0, 0.005);
        assert_eq!(coupled_draw(&kept, 0, 1.0, 1, 1, 7, &[(1, 1.0), (2, 0.5)]), None);
        assert_eq!(coupled_draw(&kept, 0, 1.0, 1, 1, 1, &[]), None);
        assert_eq!(coupled_draw(&kept, 0, 1.0, 1, 1, 1, &[(1, 0.0), (2, 0.5)]), None);
        // The plain draw then.
        let draft = Draft { token: 7, dist: vec![(1, 1.0)] };
        assert_eq!(coupled_kept(&kept, 0, 1.0, 5, 3, &draft), draw(&kept, 0, 1.0, 5, 3).token);
    }

    #[test]
    fn the_host_finds_k14s_coupled_token_in_a_full_row() {
        let (mut r, mut rows) = (Rng(31), RowSampler::default());
        for case in 0..300u64 {
            let mut logits: Vec<f32> = (0..4_000).map(|_| (r.unit() - 0.5) * 30.0).collect();
            logits[(case as usize * 13) % 4_000] += 12.0;
            let p = SamplingParams {
                temperature: if case % 2 == 0 { 1.0 } else { 0.6 },
                min_p: 0.005,
                seed: case,
                top_k: (case % 3) as u32 * 4,
                ..Default::default()
            };
            let near: Vec<(TokenId, f32)> =
                logits.iter().enumerate().filter(|(_, l)| **l > 0.0).map(|(i, &l)| (i as TokenId, l + (r.unit() - 0.5) * 3.0)).collect();
            let dist = draft_dist(near.iter().copied(), p.temperature * 0.8, p.min_p);
            let draft = Draft { token: draw_draft(&dist, p.seed, 50), dist };
            let ctl = SpkStepCtl { temperature: p.temperature, min_p: p.min_p, top_k: p.top_k, top_p: p.top_p, request_seed: p.seed, ..Default::default() };
            let all = logits.iter().enumerate().map(|(i, &l)| (i as TokenId, l));
            assert_eq!(coupled_token(&mut rows, &logits, &p, 50, &draft), coupled_bounded(all, &ctl, 50, u32::MAX, &draft).0, "case {case}");
        }
    }

    /// A temperature that sends the best logit to infinity leaves no weight that is a number, and K14 takes the best
    /// token, ties to the lower id. The host used to take token 0 there. Right at the border both draw as ever.
    #[test]
    fn at_a_vanishing_temperature_the_host_takes_k14s_token() {
        let long: Vec<f32> = (0..1_000).map(|i| if i == 777 || i == 901 { 40.0 } else { (i % 80) as f32 * -0.25 }).collect();
        let sound = [vec![-3.0f32, 9.0, 40.0, 7.0], vec![1.0, 40.0, 3.0, 40.0, 40.0], vec![-9.0, -2.0, -5.0, -2.0], vec![-3.0, 0.0, -1.0, -0.0], long];
        let none = [vec![f32::NAN; 3], vec![f32::NEG_INFINITY; 3], vec![1.0, f32::INFINITY, 2.0]];
        let (mut rows, mut infinite, mut finite) = (RowSampler::default(), 0, 0);
        for logits in sound.iter().chain(&none) {
            let all = logits.iter().enumerate().map(|(i, &l)| (i as TokenId, l));
            let best = all.clone().reduce(|b, c| if c.1 > b.1 { c } else { b }).unwrap();
            // The largest temperature that still overflows is one of the five about this one.
            let border = (best.1.abs() / f32::MAX).to_bits();
            let near = (border.saturating_sub(2)..=border.saturating_add(2)).map(f32::from_bits);
            for t in near.chain([1e-45, 1e-39, 1e-38, 1e-37, 1e-36, 0.6]).filter(|t| *t > 0.0 && *t <= 1.0) {
                for (case, (top_k, top_p, min_p)) in [(0, 1.0, 0.005), (1, 1.0, 0.005), (3, 0.5, 0.02), (0, 0.9, 1.0)].into_iter().enumerate() {
                    let p = SamplingParams { temperature: t, top_k, top_p, min_p, seed: case as u64, ..Default::default() };
                    let ctl = SpkStepCtl { temperature: t, min_p, top_k, top_p, request_seed: p.seed, ..Default::default() };
                    for token in (0..logits.len().min(5) as TokenId).chain([777, 901, 5_000]) {
                        for dist in [vec![(token, 1.0f32), (token + 1, 0.5)], vec![(token + 1, 0.5)]] {
                            let draft = Draft { token, dist };
                            let got = coupled_token(&mut rows, logits, &p, 50, &draft);
                            assert_eq!(got, coupled_bounded(all.clone(), &ctl, 50, u32::MAX, &draft).0, "T {t:e}, best {best:?}, {p:?}, {draft:?}");
                            if (best.1 / t).is_finite() {
                                finite += 1;
                            } else {
                                assert_eq!(got, best.0, "T {t:e}");
                                infinite += 1;
                            }
                        }
                    }
                }
            }
        }
        assert!(infinite > 1_000 && finite > 1_000, "{infinite} and {finite} draws on the two sides of the border");
    }

    #[test]
    fn a_token_is_found_where_a_look_from_the_front_finds_it() {
        let mut r = Rng(80);
        // Ids that all have the same last bits, and lists that have one twice.
        for (n, step) in [(0u32, 1), (1, 1), (7, 1), (40, 1024), (512, 1), (512, 4096)] {
            let dist: Vec<Weighted> = (0..n).map(|_| (r.next() as u32 % (2 * n) * step, r.unit())).collect();
            let places = Places::of(&dist);
            for token in (0..2 * n + 2).map(|i| i * step).chain([u32::MAX]) {
                assert_eq!(places.find(token), dist.iter().find(|d| d.0 == token), "{token} among {n}");
            }
        }
    }

    #[test]
    fn records_go_through_their_bytes_and_vouch_for_the_drafts_of_their_window_only() {
        let memory = std::cell::RefCell::new(vec![0u8; SLOT_BYTES as usize]);
        let base = 0x1000u64;
        let mut ctl = SpkStepCtl { draft_records: base, draft_temperature: 0.8, temperature: 1.0, position: 41, ..Default::default() };
        let drafts = [Draft { token: 5, dist: vec![(5, 1.0), (9, 0.25)] }, Draft { token: 9, dist: vec![(9, 1.0)] }, Draft { token: 3, dist: vec![] }];
        for (j, d) in drafts.iter().enumerate() {
            store_draft(&mut ctl, j, d, |at, bytes| {
                memory.borrow_mut()[(at - base) as usize..][..bytes.len()].copy_from_slice(bytes);
                Ok(())
            })
            .unwrap();
        }
        // Draft 0 began the other generation.
        assert_eq!(ctl.draft_gen, 1);
        let at = Records::current(&ctl).unwrap();
        assert_eq!(at, base + GEN_BYTES as u64);
        let read = |drafts| {
            Records::read(at, drafts, |at, out| {
                out.copy_from_slice(&memory.borrow()[(at - base) as usize..][..out.len()]);
                Ok(())
            })
            .unwrap()
        };
        let rec = read(3);
        assert_eq!((rec.position, &rec.drafts[..]), (41, &drafts[..]));
        assert_eq!(read(1).drafts.len(), 1);

        (ctl.k_drafts, ctl.window_ids) = (3, [1, 5, 9, 3, 0, 0, 0, 0]);
        assert_eq!(rec.vouched(&ctl, 0), Some(&drafts[0]));
        assert_eq!(rec.vouched(&ctl, 1), Some(&drafts[1]));
        // The head's best token is nobody's sample, and a row without a draft has none.
        assert_eq!(rec.vouched(&ctl, 2), None);
        assert_eq!(rec.vouched(&ctl, 3), None);
        // Fewer drafts verified than made.
        assert_eq!(rec.vouched(&SpkStepCtl { k_drafts: 1, ..ctl }, 1), None);
        // Another window: another position, another draft before the row's, temperature 0.
        assert_eq!(rec.vouched(&SpkStepCtl { position: 42, ..ctl }, 0), None);
        let mut other = ctl;
        other.window_ids[1] = 6;
        assert_eq!((rec.vouched(&other, 0), rec.vouched(&other, 1)), (None, None));
        other.window_ids = [1, 5, 8, 3, 0, 0, 0, 0];
        assert_eq!((rec.vouched(&other, 0), rec.vouched(&other, 1)), (Some(&drafts[0]), None));
        assert_eq!(rec.vouched(&SpkStepCtl { temperature: 0.0, ..ctl }, 0), None);
        // No records, no generation.
        assert_eq!(Records::current(&SpkStepCtl { draft_records: 0, ..ctl }), None);
        assert_eq!(Records::current(&SpkStepCtl { draft_temperature: 0.0, ..ctl }), None);

        // The next drafts go to the first generation again, and forget the later drafts of the one before.
        let mut next = SpkStepCtl { position: 43, ..ctl };
        store_draft(&mut next, 0, &drafts[1], |at, bytes| {
            memory.borrow_mut()[(at - base) as usize..][..bytes.len()].copy_from_slice(bytes);
            Ok(())
        })
        .unwrap();
        assert_eq!((next.draft_gen, Records::current(&next)), (0, Some(base)));
        // What the step began with is still there.
        assert_eq!(read(3), rec);
    }
}
