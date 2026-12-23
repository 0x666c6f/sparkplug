//! Hit rates and bytes of a run of steps (docs/V2_SHORTLIST_QUANT.md §2.8).
use sparkplug_core::ids::TokenId;

use crate::head::TILE_ROWS;
use crate::verify::{Decision, Proof};

/// Counts over the decisions of one screen on one stream of contexts.
#[derive(Debug, Clone, PartialEq)]
pub struct Tally {
    ladder: Vec<usize>,
    pub steps: u64,
    /// Steps certified with `ladder[i]` candidates, or with fewer that no rung before holds: those of a small
    /// vocabulary, and those behind a probe.
    pub certified: Vec<u64>,
    /// Steps the full-vocabulary pass decided.
    pub fallbacks: u64,
    pub top1: u64,
    pub set: u64,
    pub draw: u64,
    /// Rows and 16-row tiles rescored, summed over the steps; a step that falls back has rescored the last rung
    /// first, or a probe that told it not to.
    pub rows: u64,
    pub tiles: u64,
    /// Decisions whose token is not the reference token. Not zero means a bound is wrong.
    pub mismatches: u64,
    needed: Vec<u32>,
    enough: Vec<u32>,
}

/// What the bytes of a step are counted with.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ByteModel {
    pub vocab: usize,
    pub dim: usize,
    /// Bytes the screen streams per step.
    pub screen_bytes: u64,
    /// Stored bits per weight of the exact head: 16 for FP16, 4.625 for INT4-g32.
    pub exact_bits: f64,
    /// Whether a rescored candidate costs its whole 16-row tile, as in `head_int4_rescore`, or its row alone.
    pub tile_reads: bool,
}

/// Mean bytes one step streams.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StepBytes {
    pub screen: f64,
    pub rescore: f64,
    /// The full-vocabulary pass times the share of steps that need it.
    pub fallback: f64,
    /// The full-vocabulary pass on every step: what the two stages replace.
    pub full: f64,
}

impl StepBytes {
    pub fn total(&self) -> f64 {
        self.screen + self.rescore + self.fallback
    }

    /// How many times fewer bytes than the full-vocabulary pass.
    pub fn reduction(&self) -> f64 {
        self.full / self.total()
    }

    /// Bytes of a step whose certificate fails: both stages and the full pass.
    pub fn worst(&self, last_rung_rescore: f64) -> f64 {
        self.screen + last_rung_rescore + self.full
    }
}

impl ByteModel {
    /// Bytes of the full-vocabulary pass.
    pub fn full(&self) -> f64 {
        // The product of the sides as doubles: the same bits as that of the counts wherever that is a count.
        self.vocab as f64 * self.dim as f64 * self.exact_bits / 8.0
    }

    /// Bytes of rescoring `rows` candidates that lie in `tiles` tiles.
    pub fn rescore(&self, rows: f64, tiles: f64) -> f64 {
        let read = if self.tile_reads { tiles * TILE_ROWS as f64 } else { rows };
        read * self.dim as f64 * self.exact_bits / 8.0
    }
}

fn quantile(values: &[u32], q: f64) -> usize {
    if values.is_empty() {
        return 0;
    }
    let mut sorted = values.to_vec();
    sorted.sort_unstable();
    sorted[((sorted.len() - 1) as f64 * q.clamp(0.0, 1.0)).round() as usize] as usize
}

impl Tally {
    pub fn new(ladder: &[usize]) -> Self {
        Tally {
            ladder: ladder.to_vec(),
            steps: 0,
            certified: vec![0; ladder.len()],
            fallbacks: 0,
            top1: 0,
            set: 0,
            draw: 0,
            rows: 0,
            tiles: 0,
            mismatches: 0,
            needed: Vec::new(),
            enough: Vec::new(),
        }
    }

    /// Adds one decision. `needed` and `enough` are [`crate::verify::Screened::needed`] and
    /// [`crate::verify::Screened::enough`] of its step, `reference` the token of the reference
    /// sampler on the exact logits.
    pub fn record(&mut self, decision: &Decision, needed: usize, enough: usize, reference: TokenId) {
        self.steps += 1;
        self.rows += decision.rescored as u64;
        self.tiles += decision.tiles as u64;
        self.mismatches += (decision.token != reference) as u64;
        self.needed.push(needed.min(u32::MAX as usize) as u32);
        self.enough.push(enough.min(u32::MAX as usize) as u32);
        match decision.proof {
            None => self.fallbacks += 1,
            Some(proof) => {
                // The first rung that holds the candidates. Without a ladder there is none to count for.
                let rung = self.ladder.iter().position(|&m| m >= decision.rescored).unwrap_or(self.ladder.len().saturating_sub(1));
                if let Some(steps) = self.certified.get_mut(rung) {
                    *steps += 1;
                }
                match proof {
                    Proof::Top1 => self.top1 += 1,
                    Proof::Set => self.set += 1,
                    Proof::Draw => self.draw += 1,
                }
            }
        }
    }

    fn share(&self, count: u64) -> f64 {
        if self.steps == 0 {
            0.0
        } else {
            count as f64 / self.steps as f64
        }
    }

    pub fn ladder(&self) -> &[usize] {
        &self.ladder
    }

    /// The hit rate: the share of steps a certificate decided.
    pub fn certified_rate(&self) -> f64 {
        1.0 - self.fallback_rate()
    }

    /// Share of steps certified with at most `ladder[rung]` candidates; past the last rung, of all that were.
    pub fn certified_by(&self, rung: usize) -> f64 {
        self.share(self.certified.iter().take(rung.saturating_add(1)).sum())
    }

    pub fn fallback_rate(&self) -> f64 {
        self.share(self.fallbacks)
    }

    /// Share of steps whose kept set was proven, among all steps.
    pub fn set_rate(&self) -> f64 {
        self.share(self.set)
    }

    pub fn mean_rows(&self) -> f64 {
        self.share(self.rows)
    }

    pub fn mean_tiles(&self) -> f64 {
        self.share(self.tiles)
    }

    /// Quantile `q`, over the steps, of the candidates the screen alone asks for to be sure of the argmax.
    pub fn needed_quantile(&self, q: f64) -> usize {
        quantile(&self.needed, q)
    }

    /// Quantile `q`, over the steps, of the fewest candidates whose rescore proves the argmax.
    pub fn enough_quantile(&self, q: f64) -> usize {
        quantile(&self.enough, q)
    }

    /// Mean bytes per step under `model`.
    pub fn bytes(&self, model: &ByteModel) -> StepBytes {
        StepBytes {
            screen: model.screen_bytes as f64,
            rescore: model.rescore(self.mean_rows(), self.mean_tiles()),
            fallback: self.fallback_rate() * model.full(),
            full: model.full(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn decision(proof: Option<Proof>, rescored: usize, tiles: usize, token: TokenId) -> Decision {
        Decision { token, logprob: (0.0, 0.0), proof, kept: (1, 1), rescored, tiles, theta: 0.0, best: 1.0 }
    }

    #[test]
    fn a_tally_turns_decisions_into_rates_and_bytes() {
        let mut tally = Tally::new(&[256, 1024, 4096]);
        assert_eq!((tally.certified_rate(), tally.mean_rows(), tally.needed_quantile(0.5), tally.enough_quantile(0.5)), (1.0, 0.0, 0, 0));
        for _ in 0..6 {
            tally.record(&decision(Some(Proof::Top1), 256, 200, 7), 12, 3, 7);
        }
        tally.record(&decision(Some(Proof::Set), 1024, 700, 7), 300, 290, 7);
        tally.record(&decision(Some(Proof::Draw), 4096, 2_000, 7), 2_000, 1_500, 7);
        tally.record(&decision(None, 4096, 2_100, 7), 9_000, 4_200, 7);
        tally.record(&decision(None, 4096, 2_100, 8), 50_000, 31_000, 7);
        assert_eq!((tally.steps, tally.certified.clone(), tally.fallbacks, tally.mismatches), (10, vec![6, 1, 1], 2, 1));
        assert_eq!((tally.top1, tally.set, tally.draw), (6, 1, 1));
        assert_eq!((tally.certified_rate(), tally.fallback_rate(), tally.set_rate()), (0.8, 0.2, 0.1));
        assert_eq!((tally.certified_by(0), tally.certified_by(1), tally.certified_by(2)), (0.6, 0.7, 0.8));
        assert_eq!(tally.mean_rows(), (6.0 * 256.0 + 1024.0 + 3.0 * 4096.0) / 10.0);
        assert_eq!((tally.needed_quantile(0.0), tally.needed_quantile(0.5), tally.needed_quantile(1.0)), (12, 12, 50_000));
        assert_eq!((tally.enough_quantile(0.0), tally.enough_quantile(0.8), tally.enough_quantile(1.0)), (3, 1_500, 31_000));
        assert_eq!(tally.ladder(), [256, 1024, 4096]);

        // FP16 head of [131072, 3072]; a 4-bit screen with a scale and a radius per row.
        let model = ByteModel { vocab: 131_072, dim: 3_072, screen_bytes: 131_072 * (1_536 + 6), exact_bits: 16.0, tile_reads: false };
        assert_eq!(model.full(), 805_306_368.0);
        let bytes = tally.bytes(&model);
        assert_eq!(bytes.screen, 202_113_024.0);
        assert_eq!(bytes.rescore, tally.mean_rows() * 6_144.0);
        assert_eq!(bytes.fallback, 0.2 * 805_306_368.0);
        assert!((bytes.reduction() - 805_306_368.0 / bytes.total()).abs() < 1e-12 && bytes.reduction() > 2.1 && bytes.reduction() < 2.2);
        assert_eq!(bytes.worst(4_096.0 * 6_144.0), 202_113_024.0 + 25_165_824.0 + 805_306_368.0);
        // By tiles a candidate costs sixteen rows.
        let by_tile = ByteModel { tile_reads: true, ..model };
        assert_eq!(tally.bytes(&by_tile).rescore, tally.mean_tiles() * 16.0 * 6_144.0);
        // INT4-g32 as the exact head: a tile is the 28,416 bytes of WEIGHT_FORMAT.md.
        assert_eq!(ByteModel { exact_bits: 4.625, ..by_tile }.rescore(1.0, 1.0), 28_416.0);
    }

    #[test]
    fn a_head_of_any_size_has_its_bytes() {
        // The sides are any numbers a caller writes: their product is taken where it cannot leave the range.
        let model = |vocab: usize, dim: usize| ByteModel { vocab, dim, screen_bytes: 0, exact_bits: 16.0, tile_reads: false };
        assert_eq!(model(usize::MAX, 2).full(), usize::MAX as f64 * 4.0);
        assert_eq!(model(1 << 40, 1 << 40).full(), 2f64.powi(81));
        // As long as the product is a count, it is the product of the counts, bit for bit.
        for (vocab, dim) in [(262_144, 3_072), (131_072, 3_072), (94_906_267, 94_906_265), (1, 1), (0, 7)] {
            assert_eq!(model(vocab, dim).full().to_bits(), ((vocab * dim) as f64 * 16.0 / 8.0).to_bits(), "[{vocab}, {dim}]");
        }
    }

    #[test]
    fn a_small_vocabulary_counts_for_the_first_rung_that_holds_it() {
        let mut tally = Tally::new(&[256, 1024]);
        tally.record(&decision(Some(Proof::Top1), 40, 3, 1), 1, 1, 1);
        tally.record(&decision(Some(Proof::Top1), 5_000, 3, 1), 1, 1, 1);
        assert_eq!(tally.certified, [1, 1]);
        // As do the candidates behind a probe, which are any number.
        tally.record(&decision(Some(Proof::Top1), 257, 3, 1), 1, 1, 1);
        assert_eq!(tally.certified, [1, 2]);
        assert_eq!((tally.certified_by(1), tally.certified_by(2), tally.certified_by(usize::MAX)), (1.0, 1.0, 1.0));
        // A tally without a ladder counts the steps and their proofs all the same.
        let mut tally = Tally::new(&[]);
        tally.record(&decision(Some(Proof::Set), 12, 3, 1), 1, 1, 1);
        tally.record(&decision(None, 12, 3, 1), 1, 1, 1);
        assert_eq!((tally.steps, tally.set, tally.fallback_rate(), tally.certified_by(0)), (2, 1, 0.5, 0.0));
    }
}
