//! `bench --suite exactness` — gate G-X1 (SPEC.md §10): at temperature 0 with the full head, K = 2
//! (or the K the engine chooses) and K = 0 emit identical tokens on 32 prompts × 256 tokens.
//!
//! The full head is the LM head, which every emitted token comes from. The drafter reads its own head
//! through its Q2 screen, as it does for a user: a draft is a proposal, so that screen may change what
//! is drafted and never what is emitted, and that is part of what the gate holds. The suite asks for
//! these two heads itself ([`with_the_gates_heads`]), whatever the head flags say, and reports the two
//! that ran.
//!
//! Speculation is tested for exactness, not tolerance (SPEC.md §9.4). One engine generates every
//! prompt twice from a cold slot — the drafter off, then K drafts per step — and the token ids are
//! compared. A window of 1 + K rows that rounds a row differently from the same row alone shows up
//! here as a first differing token, which is how the device's kernels are held to "a row of a
//! window is bit for bit the row alone".
use std::fmt;
use std::path::Path;
use std::time::Instant;

use serde_json::{json, Value};
use sparkplug_core::engine::{Event, GenerateRequest};
use sparkplug_core::ids::TokenId;
use sparkplug_core::state::CachePolicy;
use sparkplug_core::weights::TensorRole;
use sparkplug_format::reader::Artifact;

use super::k::{self, K};
use super::off_default;
use super::report::{Cmp, Criterion, Gate, Section, Table, Why};
use super::room::Room;
use super::target;
use crate::cli::{BenchArgs, EngineArgs};
use crate::fail::{Fail, Result, IO, USAGE};
use crate::model::{next_event, Loaded, PoolArgs};
use crate::run::failed;

mod drift;
pub(super) use drift::{check_digest_args, compare_digests, digest_summary, FIELD as DIGEST_FIELD};

/// The protocol of G-X1.
const GATE_PROMPTS: usize = 32;
const GATE_MAX_TOKENS: u32 = 256;

/// The built-in prompt set, and the gate's: prose, lists, code, arithmetic, dialogue and languages
/// other than English — texts whose continuations have confident stretches (where drafts are
/// accepted) and open ones (where they are not). Any 32 lines of a file would not be: 32 times the
/// same line is one prompt.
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

/// The engine of the gate: `e` with the LM head in full and the draft head on its screen, as every
/// user's engine has it. `--no-head-screen` takes the screen off both, so it is not passed on.
/// `--no-draft-screen` stays as asked, and the gate is then not judged.
fn with_the_gates_heads(e: &EngineArgs) -> EngineArgs {
    EngineArgs { full_lm_head: true, no_head_screen: false, ..e.clone() }
}

/// Which heads read through a Q2 screen: the LM head (K13's screen) and the draft head (lever L1's).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Screens {
    lm_head: bool,
    draft_head: bool,
}

impl Screens {
    const GATE: Screens = Screens { lm_head: false, draft_head: true };

    /// The heads `m` ran with. The engine counts its steps by LM head; without telemetry its
    /// configuration has to do. Nothing counts the draft head: its screen runs where the engine was asked
    /// for it, drafts, and has the LM head's Q2 copy to gather the draft head's from.
    fn of(m: &Loaded, artifact: &Path) -> Result<Screens> {
        let (index, _) = Artifact::open(artifact)?;
        let q2 = [TensorRole::HeadQ2Codes, TensorRole::HeadQ2Params].iter().all(|role| index.find(*role, None).is_some());
        let (asked, tel) = (&m.engine.config().head, m.engine.telemetry());
        let (screened, full) = (tel.head_steps(true), tel.head_steps(false));
        Ok(Screens {
            lm_head: if screened + full > 0 { screened > 0 } else { asked.screen && q2 },
            draft_head: asked.draft_screen && q2 && m.engine.info().max_k > 0,
        })
    }

    fn json(self) -> Value {
        json!({"lm_head": self.lm_head, "draft_head": self.draft_head})
    }
}

impl fmt::Display for Screens {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        let how = |screened: bool| if screened { "screened" } else { "in full" };
        write!(f, "LM head {}, draft head {}", how(self.lm_head), how(self.draft_head))
    }
}

/// One generation: the tokens, tokens ÷ wall time, and the mean tokens committed per step.
struct Run {
    ids: Vec<TokenId>,
    tok_s: f64,
    mean_a: f64,
    mode: String,
}

fn generate(m: &Loaded, prompt: &[TokenId], max_tokens: u32, k: K) -> Result<Run> {
    let req = GenerateRequest { k: k.field(), cache: CachePolicy::Bypass, ignore_eos: true, ..GenerateRequest::greedy(prompt.to_vec(), max_tokens) };
    let t0 = Instant::now();
    let mut g = m.engine.submit(req)?;
    let mut ids = vec![];
    let (mean_a, mode) = loop {
        match next_event(g.next_blocking()) {
            Event::Tokens { ids: new, .. } => ids.extend(new.iter().copied()),
            Event::Finished { timings, .. } => break (timings.mean_a, timings.mode.name().to_string()),
            Event::Failed(e) => return Err(failed(&e)),
            Event::Started { .. } => {}
        }
    };
    let tok_s = ids.len() as f64 / t0.elapsed().as_secs_f64().max(1e-9);
    Ok(Run { ids, tok_s, mean_a, mode })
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

fn first_difference(exact: &[TokenId], spec: &[TokenId]) -> Option<usize> {
    exact.iter().zip(spec).position(|(x, y)| x != y).or((exact.len() != spec.len()).then_some(exact.len().min(spec.len())))
}

fn prompt_row(i: usize, text: &str, prompt: &[TokenId], exact: &Run, spec: &Run, first: Option<usize>) -> Value {
    json!({
        "prompt": i, "prompt_blake3_16": target::fingerprint(text), "prompt_tokens": prompt.len(), "tokens": exact.ids.len(),
        "k0_tok_s": exact.tok_s, "k_tok_s": spec.tok_s, "mean_a": spec.mean_a, "identical": first.is_none(), "first_difference": first,
    })
}

/// What G-X1 is judged from.
#[derive(Clone, Copy)]
struct Compared {
    /// Prompts whose tokens differ.
    differing: usize,
    k: K,
    prompts: usize,
    /// They are the built-in set.
    builtin: bool,
    max_tokens: u32,
    /// Generations that stopped before `max_tokens`.
    short: usize,
    screens: Screens,
}

/// The verdict of G-X1 from what ran: a difference fails it whatever the protocol; identical
/// tokens establish it only as the gate's protocol on a judged backend.
fn gate(c: Compared, unjudged: Option<Why>) -> Gate {
    let gated = if c.k.is_gated() { c.k } else { k::GATE_K };
    let protocol = if c.k == K::Fixed(0) {
        Some(Why::Protocol("this artifact and backend run K = 0: there is no speculation to compare".into()))
    } else if c.k != gated || !c.builtin || c.max_tokens != GATE_MAX_TOKENS || c.short > 0 || c.screens != Screens::GATE {
        Some(Why::Protocol(format!(
            "the gate is K = {gated}, {}, on the {GATE_PROMPTS} built-in prompts × {GATE_MAX_TOKENS} tokens; this run: K = {}, {}, {} {} prompts, max_tokens {}, {} generations stopped early",
            Screens::GATE,
            c.k,
            c.screens,
            c.prompts,
            if c.builtin { "built-in" } else { "other" },
            c.max_tokens,
            c.short
        )))
    } else {
        None
    };
    let c = Criterion::new("prompts whose tokens differ from K = 0", c.differing as f64, Cmp::AtMost, 0.0, "").withheld_if_held(unjudged.or(protocol));
    let title = format!("temperature 0, full LM head: K = {gated} and K = 0 emit identical tokens on 32 prompts × 256 tokens");
    Gate::new("G-X1", title, vec![c])
}

pub fn run(a: &BenchArgs, room: &mut Room) -> Result<Section> {
    let artifact = a.artifact.as_deref().ok_or_else(|| Fail::new(USAGE, "bench --suite exactness needs an artifact: it compares two runs of one engine"))?;
    let (texts, source) = prompts(a)?;
    let mut m = room.open(artifact, &with_the_gates_heads(&a.engine), &PoolArgs::single())?;
    let info = target::local_info(&m, artifact);
    // `--mtp-k 0` names what every K is held against, so the gate's is held against it.
    let k = Some(K::of(&a.engine)).filter(|k| *k != K::Fixed(0)).unwrap_or(k::GATE_K).on(m.engine.info().max_k);
    let builtin = texts.iter().map(String::as_str).eq(PROMPTS);
    let digests = drift::capture_payload(a, &source, builtin)
        .map(|payload| drift::provenance(payload, &m.store().artifact().header, &info, m.engine.config().max_context, m.engine.info().max_k));
    let capture_digests = matches!(digests.as_ref(), Some(Ok(_)));
    let mut s = Section { name: "exactness".into(), target: info.clone(), k: Some(k), ..Section::default() };
    let mut t = Table::new("", &["prompt", "prompt_tokens", "tokens", "k0_tok_s", "k_tok_s", "mean_a", "identical", "first_difference"]);
    let (mut differing, mut short, mut rows, mut tokens, mut steps) = (0usize, 0usize, vec![], 0u64, 0.0f64);
    let mut modes: Vec<String> = vec![];
    for (i, text) in texts.iter().enumerate() {
        let prompt = crate::chat::render(&m.tokenizer, None, text, None);
        let exact = generate(&m, &prompt, a.max_tokens, K::Fixed(0)).map_err(|f| Fail::new(f.code, format!("prompt {i} at K = 0: {}", f.message)))?;
        let spec = generate(&m, &prompt, a.max_tokens, k).map_err(|f| Fail::new(f.code, format!("prompt {i} at K = {k}: {}", f.message)))?;
        let first = first_difference(&exact.ids, &spec.ids);
        differing += first.is_some() as usize;
        short += (exact.ids.len() != a.max_tokens as usize) as usize;
        tokens += spec.ids.len() as u64;
        if !modes.contains(&spec.mode) {
            modes.push(spec.mode.clone());
        }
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
        let mut row = prompt_row(i, text, &prompt, &exact, &spec, first);
        // Both elapsed times have already been computed. Use the same IDs the direct gate saw.
        if capture_digests {
            drift::record(&mut row, &prompt, &exact.ids);
        }
        rows.push(row);
    }
    s.tables.push(t);
    // Of the runs at K: a router that prunes more makes them lossy, and an artifact without a drafter exact.
    s.mode = target::mode_of(&modes);
    s.lost = m.finish_trace().err();
    let screens = Screens::of(&m, artifact)?;
    s.headline = format!(
        "sparkplug bench · suite exactness · {} · K = {k} against K = 0 · temperature 0 · {screens} · {} prompts × {} tokens",
        info.describe(),
        texts.len(),
        a.max_tokens
    );
    let mean_a = if steps > 0.0 { tokens as f64 / steps } else { 0.0 };
    s.notes.push(format!(
        "{} of {} prompts identical · {} tokens compared · {:.3} tokens per step at K = {k}",
        texts.len() - differing,
        texts.len(),
        tokens,
        mean_a
    ));
    // `--no-head-screen` changes nothing here.
    let unjudged = info.withheld_in_either_recipe(off_default(&a.engine, &["--mtp-k", "--no-head-screen"], &[]).into_iter().collect());
    s.gates = vec![gate(Compared { differing, k, prompts: texts.len(), builtin, max_tokens: a.max_tokens, short, screens }, unjudged)];
    if let Some(digests) = digests {
        let value = digests.unwrap_or_else(|reason| {
            s.notes.push(format!("G-X1 cross-build token digests unavailable ({reason})"));
            json!({"schema": drift::SCHEMA, "unavailable": reason})
        });
        s.body.insert(DIGEST_FIELD.into(), value);
    }
    let b = &mut s.body;
    b.insert("full_head".into(), json!(!screens.lm_head));
    b.insert("screens".into(), screens.json());
    b.insert("prompt_source".into(), json!(source));
    b.insert("prompts".into(), json!(rows));
    b.insert("max_tokens".into(), json!(a.max_tokens));
    b.insert("k".into(), k.json());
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
        let protocol = Compared { differing: 0, k: k::GATE_K, prompts: 32, builtin: true, max_tokens: 256, short: 0, screens: Screens::GATE };
        assert_eq!(gate(protocol, None).verdict(), Verdict::Pass);
        assert_eq!(gate(Compared { differing: 1, ..protocol }, None).verdict(), Verdict::Fail);
        let chosen = gate(Compared { k: K::Auto, ..protocol }, None);
        assert!(chosen.verdict() == Verdict::Pass && chosen.title.contains("K = auto and K = 0 emit identical tokens"), "{}", chosen.line());
        // Identical tokens off the protocol are reported; the gate is not established.
        for (off, says) in [
            (Compared { prompts: 3, builtin: false, ..protocol }, "3 other prompts"),
            (Compared { builtin: false, ..protocol }, "32 other prompts"),
            (Compared { max_tokens: 64, ..protocol }, "max_tokens 64"),
            (
                Compared { k: K::Fixed(1), ..protocol },
                "the gate is K = 2, LM head in full, draft head screened, on the 32 built-in prompts × 256 tokens; this run: K = 1, LM head in full, draft head screened, 32",
            ),
            (Compared { short: 1, ..protocol }, "1 generations stopped early"),
            (Compared { screens: Screens { lm_head: true, ..Screens::GATE }, ..protocol }, "this run: K = 2, LM head screened, draft head screened"),
            (Compared { screens: Screens { draft_head: false, ..Screens::GATE }, ..protocol }, "this run: K = 2, LM head in full, draft head in full"),
            (Compared { k: K::Fixed(0), ..protocol }, "there is no speculation to compare"),
        ] {
            let g = gate(off, None);
            assert!(g.verdict() == Verdict::NotJudged && g.line().contains(says), "{}", g.line());
        }
        assert_eq!(gate(protocol, Some(Why::Backend)).why(), Some(Why::Backend));
        // A difference is a defect on any backend and at any size.
        let small = Compared { differing: 2, prompts: 3, builtin: false, max_tokens: 64, ..protocol };
        assert_eq!(gate(small, Some(Why::Backend)).verdict(), Verdict::Fail);
    }

    #[test]
    fn the_builtin_set_is_the_gates_and_has_no_duplicate() {
        let mut p: Vec<&str> = PROMPTS.to_vec();
        p.sort_unstable();
        p.dedup();
        assert_eq!(p.len(), GATE_PROMPTS);
        assert_eq!(target::fingerprint(&PROMPTS.join("\n")), "200b51c892e94487", "another set is another gate: its results do not compare with M2_NOTES.md §1");
    }
}
