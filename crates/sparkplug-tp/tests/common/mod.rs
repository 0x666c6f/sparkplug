//! The tiny fixture for the tests of its decode step: the generations that were recorded from the
//! engine, and what it takes to run them.
#![allow(dead_code)]
use sparkplug_tp::fixture::{size::*, Fixture, SEED};
use sparkplug_tp::rankview::{Geometry, MoeSplit, Plan};
use sparkplug_tp::step::{mailboxes, Decoder, Generated, Sums};
use sparkplug_tp::{Fabric, Link, TpError};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::Duration;

pub const WAIT: Duration = Duration::from_secs(60);
/// Tokens of a recorded generation.
pub const TOKENS: usize = 256;

/// FNV-1a over 32-bit words, little-endian.
pub fn digest(words: impl IntoIterator<Item = u32>) -> u64 {
    digest_on(0xcbf2_9ce4_8422_2325, words)
}

pub fn digest_on(start: u64, words: impl IntoIterator<Item = u32>) -> u64 {
    words.into_iter().flat_map(u32::to_le_bytes).fold(start, |hash, b| (hash ^ b as u64).wrapping_mul(0x0000_0100_0000_01b3))
}

pub fn bits(values: &[f32]) -> impl Iterator<Item = u32> + '_ {
    values.iter().map(|v| v.to_bits())
}

/// One generation of the golden file.
pub struct Run {
    /// The drafts are [`scripted`].
    pub scripted: bool,
    pub drafts: usize,
    pub prompt: usize,
    /// Digests of the tokens, of all logits of the head, of all drafts the drafter made.
    pub tokens: u64,
    pub logits: u64,
    pub drafted: u64,
    pub first: Vec<u32>,
}

pub struct Golden {
    /// The digest of [`math`] on the machine that wrote the file.
    pub math: u64,
    /// Bytes and digest of the values, by name.
    pub tensors: BTreeMap<&'static str, (u64, u64)>,
    pub prompt: Vec<u32>,
    /// The generations of each prompt; the first is the one without drafts.
    pub runs: Vec<Vec<Run>>,
}

pub fn golden() -> &'static Golden {
    static GOLDEN: OnceLock<Golden> = OnceLock::new();
    GOLDEN.get_or_init(|| {
        let mut g = Golden { math: 0, tensors: BTreeMap::new(), prompt: Vec::new(), runs: Vec::new() };
        let hex = |s: &str| u64::from_str_radix(s, 16).expect("a digest");
        let ids = |s: &[&str]| s.iter().map(|id| id.parse().expect("a token id")).collect::<Vec<u32>>();
        for line in include_str!("../data/fixture_golden.txt").lines().filter(|l| !l.starts_with('#')) {
            match line.split(' ').collect::<Vec<_>>()[..] {
                ["math", value] => g.math = hex(value),
                ["tensor", name, bytes, value] => assert!(g.tensors.insert(name, (bytes.parse().unwrap(), hex(value))).is_none()),
                ["prompt", ref tokens @ ..] => g.prompt = ids(tokens),
                [kind @ ("run" | "scripted"), drafts, prompt, tokens, logits, drafted, ref first @ ..] => {
                    let run = Run {
                        scripted: kind == "scripted",
                        drafts: drafts.parse().unwrap(),
                        prompt: prompt.parse().unwrap(),
                        tokens: hex(tokens),
                        logits: hex(logits),
                        drafted: hex(drafted),
                        first: ids(first),
                    };
                    match g.runs.last_mut() {
                        Some(runs) if runs[0].prompt == run.prompt => runs.push(run),
                        _ => g.runs.push(vec![run]),
                    }
                }
                _ => panic!("a line of the golden file: {line}"),
            }
        }
        assert_eq!((g.tensors.len(), g.prompt.len(), g.runs.len()), (51, 715, 32));
        assert!(g.runs.iter().enumerate().all(|(i, runs)| runs[0].prompt == 2 + 23 * i && runs[0].drafts == 0 && !runs[0].scripted));
        g
    })
}

/// The functions of `libm` that the step calls, as the golden file has them. On a machine where they
/// round otherwise, the last bits of the logits may differ from the file with nothing wrong.
pub fn math() -> u64 {
    let x = |i: u32| (i as f32 - 2_048.0) / 128.0;
    digest((0..4_096).flat_map(|i| [x(i).exp(), x(i).tanh(), x(i).exp().ln_1p()].map(f32::to_bits)))
}

pub fn fixture() -> &'static Arc<Fixture> {
    static FIXTURE: OnceLock<Arc<Fixture>> = OnceLock::new();
    FIXTURE.get_or_init(|| Arc::new(Fixture::new(SEED)))
}

pub fn plan() -> &'static Plan {
    static PLAN: OnceLock<Plan> = OnceLock::new();
    PLAN.get_or_init(|| Plan::new(Geometry::TINY_FIXTURE, MoeSplit::Hidden).as_run())
}

/// `work` on every item, on four threads.
pub fn on_threads<T: Sync>(items: &[T], work: impl Fn(&T) + Sync) {
    let next = AtomicUsize::new(0);
    std::thread::scope(|scope| {
        for _ in 0..4 {
            scope.spawn(|| {
                while let Some(item) = items.get(next.fetch_add(1, Ordering::Relaxed)) {
                    work(item);
                }
            });
        }
    });
}

/// What a scripted draft is: the token that follows, except at these places.
pub fn scripted(truth: &[u32], index: usize) -> Option<u32> {
    let token = *truth.get(index)?;
    Some(if index % 5 == 0 || index % 7 == 3 { (token + 1) % VOCAB as u32 } else { token })
}

/// Runs `run` on `decoder`, for `tokens` tokens. `truth` is the prompt with the tokens after it, for
/// scripted drafts.
pub fn play(decoder: &mut Decoder<'_>, run: &Run, truth: &[u32], tokens: usize) -> Result<Generated, TpError> {
    let script = if run.scripted { truth.to_vec() } else { Vec::new() };
    decoder.rewrite_drafts(move |index, draft| scripted(&script, index).unwrap_or(draft));
    decoder.generate(&golden().prompt[..run.prompt], tokens, run.drafts)
}

/// The prompt of `runs` with the tokens after it.
pub fn truth(runs: &[Run]) -> Vec<u32> {
    let tokens = play(&mut Decoder::one(fixture(), plan(), Sums::AsBuilt), &runs[0], &[], TOKENS).unwrap().tokens;
    [&golden().prompt[..runs[0].prompt], &tokens[..]].concat()
}

pub fn fabric(plan: &Plan) -> Arc<Fabric> {
    let sizes = mailboxes(plan);
    Fabric::new(2, sizes.len(), *sizes.iter().max().unwrap(), Link { latency: Duration::ZERO })
}
