//! The candidates of a row are for the sampler what the whole row is: it draws the same token, with
//! the same probability, bit for bit.
#[path = "common/bpe.rs"]
mod bpe;
#[path = "common/documents.rs"]
mod documents;
#[path = "common/logits.rs"]
mod logits;
#[path = "common/rng.rs"]
mod rng;

use documents::*;
use rng::Rng;
use sparkplug_core::sampler::{kept_candidates, sample_candidates, weight, Kept, Sampled};
use sparkplug_grammar::*;
use std::sync::Arc;

/// `GRAMMAR_FUZZ=n` tries n times as much, and `GRAMMAR_SEED` other things.
fn setting(name: &str, default: usize) -> usize {
    std::env::var(name).map_or(default, |v| v.parse().expect("a number"))
}

fn seed(of: u64) -> Rng {
    Rng(of + 1000 * setting("GRAMMAR_SEED", 0) as u64)
}

#[derive(Debug, Clone, Copy)]
struct Params {
    temperature: f32,
    top_k: u32,
    top_p: f32,
    min_p: f32,
}

fn params(rng: &mut Rng) -> Params {
    let unit = (rng.next() >> 40) as f32 / (1u32 << 24) as f32;
    Params {
        temperature: *rng.pick(&[0.0, 1e-38, 1e-30, 1e-4, 0.01, 0.3, 0.7, 1.0, 1.0 + unit, 1.2, 2.0, 100.0, 1e30]),
        top_k: *rng.pick(&[0, 0, 1, 2, 40, 100_000]),
        top_p: *rng.pick(&[1.0, 1.0, 0.95, 0.5, 1e-6, 1.0 - unit]),
        min_p: *rng.pick(&[0.0, 0.0, 1e-30, 1e-9, 0.005, 0.01, 0.05, 0.5, unit, 1.0]),
    }
}

/// A row, with many logits right at the border of what `min_p` keeps.
fn row(rng: &mut Rng, tokens: usize, p: Params) -> Vec<f32> {
    let mut row = vec![0.0; tokens];
    match rng.below(5) {
        0 => logits::fill(&mut row, rng, Some(0)),
        1 => logits::fill(&mut row, rng, None),
        // Few values, so many tokens are as good as each other.
        2 => row.iter_mut().for_each(|l| *l = [-0.0, 0.0, 1.0, 1.5, -3.0][rng.below(5)]),
        // Far from zero, where neighbours are far apart.
        3 => row.iter_mut().for_each(|l| *l = -3e4 + rng.below(1000) as f32 * 0.01),
        _ => row.iter_mut().for_each(|l| *l = f32::from_bits(rng.next() as u32)),
    }
    for l in &mut row {
        if l.is_nan() {
            *l = f32::NEG_INFINITY;
        } else if l.is_infinite() {
            *l = 0.0;
        }
    }
    let best = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let border = best as f64 + p.temperature as f64 * (p.min_p as f64).max(1e-17).ln();
    for _ in 0..tokens / 4 {
        let steps = rng.below(41) as i32 - 20;
        let near = f32::from_bits((border as f32).to_bits().wrapping_add_signed(steps));
        if near.is_finite() && near <= best {
            row[rng.below(tokens)] = near;
        }
    }
    row
}

/// A mask that allows some of the tokens, and in most cases one at least.
fn mask(rng: &mut Rng, tokens: usize) -> Vec<u64> {
    let mut mask = vec![0; tokens.div_ceil(64)];
    let one_in = *rng.pick(&[1, 1, 2, 10, 1000]);
    for t in 0..tokens {
        mask[t / 64] |= (rng.one_in(one_in) as u64) << (t % 64);
    }
    // Some words are empty and some full.
    for word in &mut mask {
        *word = [*word, *word, 0, u64::MAX][rng.below(4)];
    }
    if tokens % 64 != 0 {
        *mask.last_mut().unwrap() &= (1 << (tokens % 64)) - 1;
    }
    mask
}

fn allowed(row: &[f32], mask: &[u64]) -> Vec<(u32, f32)> {
    mask_tokens(mask).map(|t| (t, row[t as usize])).collect()
}

fn sample(of: &[(u32, f32)], p: Params, seed: u64, position: u64) -> Sampled {
    sample_candidates(of, p.temperature, p.top_k, p.top_p, p.min_p, seed, position)
}

/// The best token of all, the first of those as good.
fn best(of: &[(u32, f32)]) -> (u32, f32) {
    of.iter().copied().reduce(|a, b| if b.1 > a.1 { b } else { a }).unwrap()
}

fn bits(kept: &[Kept]) -> Vec<(u32, u32, u64)> {
    kept.iter().map(|k| (k.0, k.1.to_bits(), k.2.to_bits())).collect()
}

/// Checks the candidates of one row against the whole row. Returns how many there are.
fn check(found: &mut Candidates, row: &[f32], mask: &[u64], p: Params, seed: u64) -> usize {
    let all = allowed(row, mask);
    let any = all.iter().any(|(_, l)| *l > f32::NEG_INFINITY);
    assert_eq!(found.find(row, mask, p.temperature, p.min_p), any);
    assert_eq!((found.is_empty(), found.len()), (!any, found.tokens().len()));
    if !any {
        return 0;
    }
    let some: Vec<(u32, f32)> = found.iter().collect();
    assert!(some.windows(2).all(|two| two[0].0 < two[1].0), "in order");
    assert!(some.iter().all(|(t, l)| mask_has(mask, *t) && row[*t as usize].to_bits() == l.to_bits()), "of the row and the mask");
    assert_eq!(found.logits().iter().map(|l| l.to_bits()).collect::<Vec<_>>(), some.iter().map(|c| c.1.to_bits()).collect::<Vec<_>>());

    let (t, best) = (p.temperature, best(&all));
    assert!(some.contains(&best), "the best token");
    if t == 0.0 || !(best.1 / t).is_finite() {
        // The quotients say nothing any more, and the best token is the only sensible draw.
        assert_eq!(some, [best]);
        assert_eq!(sample(&some, p, seed, 3).token, best.0);
        return 1;
    }
    let least = (p.min_p as f64).max(0.5f64.powi(54));
    for (token, logit) in all.iter().filter(|(token, _)| found.tokens().binary_search(token).is_err()) {
        let w = weight(*logit, t, best.1 / t);
        assert!(w < least, "token {token} weighs {w} and is left out, at {p:?}");
    }
    let (kept, of_all) = (kept_candidates(some.iter().copied(), t, p.min_p), kept_candidates(all.iter().copied(), t, p.min_p));
    assert_eq!(bits(&kept), bits(&of_all[..kept.len()]), "what min_p keeps, and in which order");
    assert!(kept.len() == of_all.len() || p.min_p as f64 <= 0.5f64.powi(54));
    for position in [0, 1, 77, u64::MAX] {
        let (one, other) = (sample(&some, p, seed, position), sample(&all, p, seed, position));
        assert_eq!((one.token, one.logprob.to_bits()), (other.token, other.logprob.to_bits()), "at {p:?}");
    }
    some.len()
}

#[test]
fn the_sampler_draws_the_same_from_the_candidates_as_from_all_allowed_tokens() {
    let mut rng = seed(31);
    let mut found = Candidates::new();
    let (mut none, mut less, mut whole) = (0, 0, 0);
    for case in 0..6_000 * setting("GRAMMAR_FUZZ", 1) as u64 {
        let tokens = *rng.pick(&[1, 2, 63, 64, 65, 127, 128, 500, 513, 1000]);
        let p = params(&mut rng);
        let (row, mask) = (row(&mut rng, tokens, p), mask(&mut rng, tokens));
        let n = check(&mut found, &row, &mask, p, case);
        let of = allowed(&row, &mask).len();
        none += (n == 0) as usize;
        less += (n > 0 && n < of) as usize;
        whole += (n > 0 && n == of) as usize;
    }
    assert!(none > 100 && less > 1000 && whole > 1000, "{none} without any, {less} with less, {whole} with all");
}

#[test]
fn the_same_under_the_masks_of_a_grammar() {
    let vocab = bpe::vocabulary(20_000);
    let tokenizer = bpe::Tokenizer::new(&vocab);
    let index = Arc::new(VocabMaskIndex::new(&vocab));
    let mut rng = seed(32);
    let (mut found, mut mask, mut row) = (Candidates::new(), vec![0; index.words()], vec![0.0; index.tokens()]);
    let mut many = 0;
    for (schema, document) in [(WEATHER_TOOL, WEATHER), (SEARCH_TOOL, SEARCH), (REPORT_SCHEMA, REPORT)] {
        let grammar = Arc::new(Grammar::json_schema(schema, &GrammarOptions::canonical()).unwrap());
        let mut state = GrammarState::new(&grammar);
        for token in tokenizer.encode(document.as_bytes()) {
            index.mask(&mut state, &mut mask);
            let is_sure = rng.one_in(2);
            logits::fill(&mut row, &mut rng, is_sure.then_some(token));
            for (temperature, min_p) in [(0.0, 0.0), (0.7, 0.01), (1.0, 0.005)] {
                many += check(&mut found, &row, &mask, Params { temperature, top_k: 0, top_p: 0.95, min_p }, 5);
            }
            assert!(state.advance(index.bytes(token)));
            state.commit();
        }
    }
    assert!(many > 10_000, "{many} candidates");
}

#[test]
fn of_tokens_as_good_the_first_one_is_the_best() {
    let mut found = Candidates::new();
    let mut row = vec![1.0; 200];
    for t in [70, 71, 150] {
        row[t] = 2.0;
    }
    // Better, but not allowed.
    row[3] = 9.0;
    let mut mask = vec![u64::MAX, u64::MAX, u64::MAX, 0xff];
    mask[0] &= !(1 << 3);
    for (temperature, min_p) in [(0.0, 0.0), (1e-39, 0.0), (1.0, f32::NAN)] {
        assert!(found.find(&row, &mask, temperature, min_p));
        assert_eq!(found.iter().collect::<Vec<_>>(), [(70, 2.0)]);
    }
    mask[1] &= !(1 << 6);
    assert!(found.find(&row, &mask, 0.0, 0.0));
    assert_eq!(found.tokens(), [71]);
    // Zero has two signs and one value.
    assert!(found.find(&[-1.0, -0.0, 0.0], &[0b111], 0.0, 0.0));
    assert_eq!(found.tokens(), [1]);
    // At the smallest temperature there is no number between the floor and the best.
    assert!(found.find(&[-1.0, 0.0], &[0b11], f32::from_bits(1), 1.0));
    assert_eq!(found.tokens(), [1]);
}

#[test]
fn a_row_may_have_no_candidates() {
    let mut found = Candidates::new();
    assert!(found.find(&[1.0; 100], &[u64::MAX, 0xf], 1.0, 0.0));
    assert!(!found.find(&[1.0; 100], &[0, 0], 1.0, 0.0), "nothing is allowed");
    assert!(found.is_empty());
    let mut row = [f32::NAN; 100];
    row[1..50].fill(f32::NEG_INFINITY);
    assert!(!found.find(&row, &[u64::MAX, 0xf], 1.0, 0.0), "nothing can be drawn");
    // One number is enough, whatever the others are, and bits without a logit say nothing.
    row[70] = -50.0;
    for (temperature, min_p) in [(0.0, 0.0), (1.0, 0.1), (1.0, 0.0)] {
        assert!(found.find(&row, &[u64::MAX, u64::MAX], temperature, min_p));
        assert_eq!(found.iter().collect::<Vec<_>>(), [(70, -50.0)]);
    }
}

/// The probabilities by the definition: those of the model, divided by the temperature, among the
/// allowed tokens; then `min_p`, `top_k` and `top_p`, each of what the one before left.
fn probabilities(row: &[f32], mask: &[u64], p: Params) -> Vec<f64> {
    let mut of: Vec<(usize, f64)> = mask_tokens(mask).map(|t| (t as usize, (row[t as usize] as f64 / p.temperature as f64).exp())).collect();
    of.sort_by(|a, b| b.1.total_cmp(&a.1));
    let most = of[0].1;
    of.retain(|(_, w)| *w >= p.min_p as f64 * most);
    of.truncate(if p.top_k == 0 { of.len() } else { p.top_k as usize });
    let sum: f64 = of.iter().map(|(_, w)| w).sum();
    let mut cumulated = 0.0;
    of.retain(|(_, w)| {
        let is_in = cumulated < p.top_p as f64 * sum;
        cumulated += w;
        is_in
    });
    let sum: f64 = of.iter().map(|(_, w)| w).sum();
    let mut probabilities = vec![0.0; row.len()];
    of.iter().for_each(|(t, w)| probabilities[*t] = w / sum);
    probabilities
}

#[test]
fn tokens_come_as_often_as_the_model_and_the_mask_say() {
    const DRAWS: u64 = 60_000;
    let mut rng = seed(33);
    let mut found = Candidates::new();
    for (i, (temperature, top_k, top_p, min_p)) in
        [(1.0, 0, 1.0, 0.0), (0.7, 0, 1.0, 0.01), (1.3, 0, 0.9, 0.0), (1.0, 12, 1.0, 0.0), (0.9, 20, 0.8, 0.02)].into_iter().enumerate()
    {
        let p = Params { temperature, top_k, top_p, min_p };
        let mut row: Vec<f32> = (0..300).map(|_| 1.5 * logits::gauss(&mut rng).0).collect();
        let mut mask = vec![0; 5];
        (0..60).for_each(|_| mask[rng.below(4)] |= 1 << rng.below(64));
        // The model would rather have something else.
        for t in (0..300).filter(|t| !mask_has(&mask, *t)).step_by(3) {
            row[t as usize] += 6.0;
        }
        let expected = probabilities(&row, &mask, p);
        let mut counts = vec![0u64; row.len()];
        assert!(found.find(&row, &mask, temperature, min_p));
        let some: Vec<_> = found.iter().collect();
        for position in 0..DRAWS {
            let drawn = sample(&some, p, i as u64, position);
            counts[drawn.token as usize] += 1;
            assert!((drawn.logprob as f64 - expected[drawn.token as usize].ln()).abs() < 1e-5, "its probability");
        }
        // Pearson's test, with tokens that hardly ever come taken together.
        let (mut chi, mut classes, mut rare) = (0.0, 0, (0.0, 0));
        for (expected, count) in expected.iter().map(|p| p * DRAWS as f64).zip(&counts) {
            assert!(expected > 0.0 || *count == 0, "a token that cannot come");
            if expected >= 10.0 {
                chi += (*count as f64 - expected).powi(2) / expected;
                classes += 1;
            } else {
                rare = (rare.0 + expected, rare.1 + count);
            }
        }
        if rare.0 > 0.0 {
            chi += (rare.1 as f64 - rare.0).powi(2) / rare.0.max(1.0);
            classes += 1;
        }
        let freedom = classes as f64 - 1.0;
        assert!(classes > 5 && chi < freedom + 4.0 * (2.0 * freedom).sqrt(), "chi² {chi:.1} for {freedom} degrees of freedom at {p:?}");
    }
}

#[test]
#[should_panic(expected = "words of a mask")]
fn a_mask_for_another_vocabulary_is_refused() {
    let _ = Candidates::new().find(&[0.0; 128], &[1], 0.0, 0.0);
}
