//! `bench --suite exactness` — gate G-X1 (SPEC.md §10): at temperature 0 with the full head, K = 2
//! and K = 0 emit identical tokens on 32 prompts × 256 tokens.
//!
//! Speculation is tested for exactness, not tolerance (SPEC.md §9.4). One engine generates every
//! prompt twice from a cold slot — the drafter off, then K drafts per step — and the token ids are
//! compared. A window of 1 + K rows that rounds a row differently from the same row alone shows up
//! here as a first differing token, which is how the device's kernels are held to "a row of a
//! window is bit for bit the row alone".
use std::time::Instant;

use serde_json::json;
use sparkplug_core::engine::{Event, GenerateRequest};
use sparkplug_core::ids::TokenId;
use sparkplug_core::state::CachePolicy;

use super::report::{Cmp, Criterion, Gate, Section, Table, Why};
use super::target;
use crate::cli::BenchArgs;
use crate::fail::{Fail, Result, DEVICE_FAULT, IO, USAGE};
use crate::model::{self, Loaded, PoolArgs};

/// The protocol of G-X1.
const GATE_PROMPTS: usize = 32;
const GATE_MAX_TOKENS: u32 = 256;
const GATE_K: u8 = 2;

/// The built-in prompt set: prose, lists, code, arithmetic, dialogue and languages other than
/// English — texts whose continuations have confident stretches (where drafts are accepted) and
/// open ones (where they are not).
const PROMPTS: [&str; GATE_PROMPTS] = [
    "Write a detailed, step-by-step explanation of how a hybrid state-space and attention language model generates text one token at a time, including what is cached between steps and why.",
    "Write a Python function that parses a CSV file with a header row and returns a list of dictionaries, handling quoted fields and embedded commas. Include a short docstring and an example of use.",
    "Summarize the causes and consequences of the French Revolution in about three paragraphs.",
    "A train leaves a station at 9:15 travelling at 80 km/h. A second train leaves the same station at 10:00 travelling at 110 km/h on a parallel track. At what time does the second train catch up with the first? Show the steps.",
    "List ten practical tips for writing clear technical documentation, each with one sentence of explanation.",
    "Explain the difference between a mutex and a semaphore, with a small example in C for each.",
    "Translate the following sentence into French, German and Spanish, then explain any idiomatic differences: \"It is raining cats and dogs, so we had better stay home tonight.\"",
    "Describe how photosynthesis works, from light absorption to sugar production, for a high-school audience.",
    "Write a short story of about 300 words about a lighthouse keeper who discovers a message in a bottle.",
    "Explain what a B-tree is, why databases use it, and walk through inserting the keys 10, 20, 5, 6, 12, 30, 7, 17 into a B-tree of minimum degree 2.",
    "Give me a seven-day meal plan for a vegetarian athlete, with approximate calories and protein per meal.",
    "Write a Rust function that merges two sorted vectors of i32 into one sorted vector without using sort, and add unit tests.",
    "What are the main differences between TCP and UDP? When would you choose each? Answer with a table and then a paragraph.",
    "Compose a formal email to a landlord requesting the repair of a broken heating system, mentioning the relevant dates and a polite deadline.",
    "Prove that the square root of 2 is irrational, then explain the proof in plain language.",
    "Explain the rules of chess to a complete beginner, including how each piece moves and what checkmate means.",
    "Write a SQL query that returns the top five customers by total order value in 2023 from tables customers(id, name) and orders(id, customer_id, total, created_at), and explain each clause.",
    "Summarize the plot of Romeo and Juliet act by act, then discuss its two main themes.",
    "Describe the water cycle and explain how climate change is expected to affect it. Use numbered sections.",
    "Rédige une lettre de motivation d'une page pour un poste d'ingénieur logiciel dans une entreprise de robotique, en français.",
    "Erkläre in einfachen Worten, wie ein Verbrennungsmotor funktioniert, und vergleiche ihn anschließend mit einem Elektromotor.",
    "Count from 1 to 60, writing each number as a word, separated by commas.",
    "Write the lyrics of a cheerful children's song about the days of the week, with a chorus repeated after every verse.",
    "Explain how public-key cryptography works and why factoring large numbers matters for RSA. Include a toy example with small primes.",
    "Write a bash script that finds all files larger than 100 MB under a directory given as its argument, sorts them by size and prints a human-readable table.",
    "Compare the economic systems of capitalism and socialism in a balanced way, giving two strengths and two weaknesses of each.",
    "You are a tour guide. Describe a one-day walking itinerary through the historic centre of Rome, with times and short descriptions of each stop.",
    "Explain the Monty Hall problem, give the correct strategy, and justify it with a table of all possible outcomes.",
    "Write a JSON document describing a library catalogue with five books; each book has a title, an author, a year, a list of genres and an availability flag.",
    "Describe the life cycle of a star like the Sun, from the collapse of a gas cloud to the white dwarf stage.",
    "Write a dialogue between a customer and a support agent about a delayed parcel; the agent stays polite and resolves the issue.",
    "Explain what overfitting is in machine learning, how to detect it, and list five techniques that reduce it.",
];

/// One generation: the tokens, tokens ÷ wall time, and the mean tokens committed per step.
struct Run {
    ids: Vec<TokenId>,
    tok_s: f64,
    mean_a: f64,
}

fn generate(m: &Loaded, prompt: &[TokenId], max_tokens: u32, k: u8) -> Result<Run> {
    let req = GenerateRequest { k: Some(k), cache: CachePolicy::Bypass, ignore_eos: true, ..GenerateRequest::greedy(prompt.to_vec(), max_tokens) };
    let t0 = Instant::now();
    let mut g = m.engine.submit(req).map_err(|e| Fail::new(USAGE, e.to_string()))?;
    let (mut ids, mut mean_a) = (vec![], 0.0);
    while let Some(ev) = g.next_blocking() {
        match ev {
            Event::Tokens { ids: new, .. } => ids.extend(new.iter().copied()),
            Event::Finished { timings, .. } => mean_a = timings.mean_a,
            Event::Failed(e) => return Err(Fail::new(DEVICE_FAULT, e.to_string())),
            _ => {}
        }
    }
    let tok_s = ids.len() as f64 / t0.elapsed().as_secs_f64().max(1e-9);
    Ok(Run { ids, tok_s, mean_a })
}

/// The prompts of a run: `--prompt`, the non-empty lines of `--prompt-file`, or the built-in set.
fn prompts(a: &BenchArgs) -> Result<(Vec<String>, String)> {
    match (&a.prompt, &a.prompt_file) {
        (Some(p), _) => Ok((vec![p.clone()], "flag".into())),
        (None, Some(f)) => {
            let text = std::fs::read_to_string(f).map_err(|e| Fail::new(IO, format!("--prompt-file {}: {e}", f.display())))?;
            let lines: Vec<String> = text.lines().map(str::trim).filter(|l| !l.is_empty()).map(String::from).collect();
            if lines.is_empty() {
                return Err(Fail::new(USAGE, format!("--prompt-file {}: no prompt (one per line)", f.display())));
            }
            Ok((lines, format!("file:{}", f.display())))
        }
        (None, None) => Ok((PROMPTS.iter().map(|p| p.to_string()).collect(), "builtin".into())),
    }
}

/// The verdict of G-X1 from what ran: a difference fails it whatever the protocol; identical
/// tokens establish it only as the gate's protocol on a judged backend.
fn gate(differing: usize, k: u8, prompts: usize, max_tokens: u32, short: usize, unjudged: Option<Why>) -> Gate {
    let protocol = if k == 0 {
        Some(Why::Protocol("this artifact and backend run K = 0: there is no speculation to compare".into()))
    } else if k != GATE_K || prompts != GATE_PROMPTS || max_tokens != GATE_MAX_TOKENS || short > 0 {
        Some(Why::Protocol(format!(
            "the gate is K = {GATE_K} on {GATE_PROMPTS} prompts × {GATE_MAX_TOKENS} tokens; this run: K = {k}, {prompts} prompts, max_tokens {max_tokens}, {short} generations stopped early"
        )))
    } else {
        None
    };
    let c = Criterion::new("prompts whose tokens differ from K = 0", differing as f64, Cmp::AtMost, 0.0, "").withheld_if_held(unjudged.or(protocol));
    Gate::new("G-X1", "temperature 0, full head: K = 2 and K = 0 emit identical tokens on 32 prompts × 256 tokens", vec![c])
}

pub fn run(a: &BenchArgs) -> Result<Section> {
    let artifact = a.artifact.as_deref().ok_or_else(|| Fail::new(USAGE, "bench --suite exactness needs an artifact: it compares two runs of one engine"))?;
    let (texts, source) = prompts(a)?;
    let m = model::open_ready(artifact, &a.engine, &PoolArgs::single())?;
    let info = target::local_info(&m, artifact);
    let k = m.engine.info().effective_k(if a.engine.mtp_k == 0 { GATE_K } else { a.engine.mtp_k });
    let mut s = Section { name: "exactness".into(), target: info.clone(), mode: "speculative".into(), k: Some(k), ..Section::default() };
    s.headline = format!(
        "sparkplug bench · suite exactness · {} · K = {k} against K = 0 · temperature 0 · full head · {} prompts × {} tokens",
        info.describe(),
        texts.len(),
        a.max_tokens
    );
    let mut t = Table::new("", &["prompt", "prompt_tokens", "tokens", "k0_tok_s", "k_tok_s", "mean_a", "identical", "first_difference"]);
    let (mut differing, mut short, mut rows, mut tokens, mut steps) = (0usize, 0usize, vec![], 0u64, 0.0f64);
    for (i, text) in texts.iter().enumerate() {
        let prompt = crate::chat::render(&m.tokenizer, None, text, None);
        let exact = generate(&m, &prompt, a.max_tokens, 0).map_err(|f| Fail::new(f.code, format!("prompt {i} at K = 0: {}", f.message)))?;
        let spec = generate(&m, &prompt, a.max_tokens, k).map_err(|f| Fail::new(f.code, format!("prompt {i} at K = {k}: {}", f.message)))?;
        let first =
            exact.ids.iter().zip(&spec.ids).position(|(x, y)| x != y).or((exact.ids.len() != spec.ids.len()).then_some(exact.ids.len().min(spec.ids.len())));
        differing += first.is_some() as usize;
        short += (exact.ids.len() != a.max_tokens as usize) as usize;
        tokens += spec.ids.len() as u64;
        if spec.mean_a > 0.0 {
            steps += spec.ids.len() as f64 / spec.mean_a;
        }
        t.push(vec![
            i.to_string(),
            prompt.len().to_string(),
            exact.ids.len().to_string(),
            format!("{:.1}", exact.tok_s),
            format!("{:.1}", spec.tok_s),
            format!("{:.2}", spec.mean_a),
            if first.is_none() { "yes".into() } else { "NO".into() },
            first.map_or("—".to_string(), |p| p.to_string()),
        ]);
        rows.push(json!({
            "prompt": i, "prompt_blake3_16": target::fingerprint(text), "prompt_tokens": prompt.len(), "tokens": exact.ids.len(),
            "k0_tok_s": exact.tok_s, "k_tok_s": spec.tok_s, "mean_a": spec.mean_a, "identical": first.is_none(), "first_difference": first,
        }));
    }
    s.tables.push(t);
    let mean_a = if steps > 0.0 { tokens as f64 / steps } else { 0.0 };
    s.notes.push(format!(
        "{} of {} prompts identical · {} tokens compared · {:.3} tokens per step at K = {k}",
        texts.len() - differing,
        texts.len(),
        tokens,
        mean_a
    ));
    s.gates = vec![gate(differing, k, texts.len(), a.max_tokens, short, info.unjudged())];
    let b = &mut s.body;
    b.insert("prompt_source".into(), json!(source));
    b.insert("prompts".into(), json!(rows));
    b.insert("max_tokens".into(), json!(a.max_tokens));
    b.insert("k".into(), json!(k));
    b.insert("differing_prompts".into(), json!(differing));
    b.insert("tokens_compared".into(), json!(tokens));
    b.insert("mean_a".into(), json!(mean_a));
    s.metric("differing_prompts", differing as f64);
    s.metric("mean_a", mean_a);
    Ok(s)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bench::report::Verdict;

    #[test]
    fn a_difference_fails_the_gate_whatever_ran_and_identity_needs_the_protocol() {
        let v = |differing, k, prompts, max_tokens, short, unjudged| gate(differing, k, prompts, max_tokens, short, unjudged).verdict();
        assert_eq!(v(0, 2, 32, 256, 0, None), Verdict::Pass);
        assert_eq!(v(1, 2, 32, 256, 0, None), Verdict::Fail);
        // Fewer prompts, fewer tokens, another K, a generation that stopped early, the reference
        // backend: identical tokens are reported, the gate is not established.
        assert_eq!(v(0, 2, 3, 256, 0, None), Verdict::NotJudged);
        assert_eq!(v(0, 2, 32, 64, 0, None), Verdict::NotJudged);
        assert_eq!(v(0, 1, 32, 256, 0, None), Verdict::NotJudged);
        assert_eq!(v(0, 2, 32, 256, 1, None), Verdict::NotJudged);
        assert_eq!(v(0, 2, 32, 256, 0, Some(Why::Backend)), Verdict::NotJudged);
        assert_eq!(v(0, 0, 32, 256, 0, None), Verdict::NotJudged, "no drafter: nothing was compared");
        // A difference is a defect on any backend and at any size.
        assert_eq!(v(2, 2, 3, 64, 0, Some(Why::Backend)), Verdict::Fail);
    }

    #[test]
    fn the_builtin_set_is_the_gates_and_has_no_duplicate() {
        let mut p: Vec<&str> = PROMPTS.to_vec();
        p.sort_unstable();
        p.dedup();
        assert_eq!(p.len(), GATE_PROMPTS);
    }
}
