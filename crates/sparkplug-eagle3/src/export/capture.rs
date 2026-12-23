//! Reduce each prefill row before requesting the next full vocabulary of teacher logits.
use std::io;

use sparkplug_core::numerics::{bf16_to_f32, f32_to_bf16, f32_to_f16};

use super::{invalid, LogitDtype, TapConfig, TapSequence};
use crate::forward::unit_rms_bf16;

/// The logits that are looked at together. Hardly any of a vocabulary's are among the best, and that a block has none of
/// those is seen about as fast as that a single logit is not one.
const BLOCK: usize = 64;

/// Select in FP32 before rounding. Equal scores (including signed zeros) prefer lower IDs.
/// Infinities keep their usual order. NaNs are treated and stored as negative infinity.
/// K is clamped to the vocabulary, which must fit in a u32.
pub fn extract_top_k_logits(logits: &[f32], k: usize, dtype: LogitDtype) -> (Vec<u32>, Vec<u16>) {
    let vocab = u32::try_from(logits.len()).expect("vocabulary must fit in a u32");
    let best_first = |a: &(u32, f32), b: &(u32, f32)| b.1.partial_cmp(&a.1).unwrap().then(a.0.cmp(&b.0));
    let cut = |best: &mut Vec<(u32, f32)>| {
        if k < best.len() {
            best.select_nth_unstable_by(k, best_first);
            best.truncate(k);
        }
    };
    // The best so far and some more, which are cut to K when there are too many. From then on a score has to be above
    // the least of them: one that is as good has a higher ID.
    let (mut best, mut least) = (Vec::new(), None);
    let many = k.saturating_mul(4).max(1024);
    for (first, block) in (0..vocab).step_by(BLOCK).zip(logits.chunks(BLOCK)) {
        if least.is_some_and(|least| !block.iter().fold(false, |any, v| any | (*v > least))) {
            continue;
        }
        let scores = block.iter().map(|v| if v.is_nan() { f32::NEG_INFINITY } else { *v });
        best.extend((first..).zip(scores).filter(|(_, score)| least.is_none_or(|least| *score > least)));
        if best.len() >= many {
            cut(&mut best);
            least = best.iter().map(|b| b.1).reduce(f32::min);
        }
    }
    cut(&mut best);
    best.sort_unstable_by(best_first);
    let encode = match dtype {
        LogitDtype::Bf16 => f32_to_bf16,
        LogitDtype::F16 => f32_to_f16,
    };
    best.into_iter().map(|(id, score)| (id, encode(score))).unzip()
}

/// Receives the raw taps and full logits of a single position.
pub type TapRowSink<'a> = dyn FnMut(&[u16], &[f32]) -> io::Result<()> + 'a;

/// Prefill one independent sequence. Call `emit` once per input token in order, propagating
/// its errors. Each row supplies three raw BF16 vectors in layer order (the two mixer inputs
/// and final readout of ADR-013 §2.1) and the full next-token logits in token ID order.
pub trait TapPrefillProvider {
    fn prefill(&mut self, tokens: &[u32], layers: [u16; 3], emit: &mut TapRowSink<'_>) -> io::Result<()>;
}

/// Pack one sequence, optionally applying the same per-vector RMS normalization as the drafter.
pub fn capture_sequence(provider: &mut dyn TapPrefillProvider, token_ids: Vec<u32>, config: TapConfig, eps: f32) -> io::Result<TapSequence> {
    config.validate()?;
    if token_ids.is_empty() || token_ids.len() > u32::MAX as usize || token_ids.iter().any(|&id| id >= config.vocab_size) {
        return Err(invalid("invalid prefill tokens"));
    }
    if config.unit_rms && (!eps.is_finite() || eps <= 0.0) {
        return Err(invalid("invalid RMS epsilon"));
    }
    let mut seq = TapSequence { token_ids, ..Default::default() };
    let mut rows = 0;
    provider.prefill(&seq.token_ids, config.layers, &mut |raw, logits| {
        if rows >= seq.token_ids.len() || raw.len() as u64 != config.tap_width() || logits.len() != config.vocab_size as usize {
            return Err(invalid("wrong prefill row count or tap/logit dimensions"));
        }
        // As the trunk left them: the norm makes a NaN of an infinity, and zeros of all that is beside it.
        config.check_finite(rows, raw)?;
        if config.unit_rms {
            for tap in raw.chunks_exact(config.hidden_size as usize) {
                let x: Vec<_> = tap.iter().copied().map(bf16_to_f32).collect();
                seq.taps.extend(unit_rms_bf16(&x, eps).into_iter().map(f32_to_bf16));
            }
        } else {
            seq.taps.extend_from_slice(raw);
        }
        let (ids, bits) = extract_top_k_logits(logits, config.top_k as usize, config.logit_dtype);
        seq.top_k_ids.extend(ids);
        seq.top_k_logits.extend(bits);
        rows += 1;
        Ok(())
    })?;
    if rows != seq.token_ids.len() {
        return Err(invalid("missing prefill rows"));
    }
    Ok(seq)
}
