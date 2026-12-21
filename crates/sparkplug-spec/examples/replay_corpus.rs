//! Lookup acceptance on the repository's own text (docs/V2_LOOKUP_ACCEPTANCE.md): the files of
//! `crates/**/*.rs` and `docs/**/*.md` at a git revision, the edits of its history, and chat and
//! code turns built from them, replayed through the lookup drafter the engine runs.
//!
//! ```text
//! cargo run --release -p sparkplug-spec --example replay_corpus
//! cargo run --release -p sparkplug-spec --example replay_corpus -- --rev d2b5e97 --tekken path/to/tekken.json
//! ```
//!
//! Every sequence is teacher-forced: the text after its prompt stands for what the model emits,
//! and a draft is accepted exactly when it is the next token of that text — the equality rule of
//! verification, exact for any model that would emit this text. The acceptance is measured on
//! these sequences; the tokens per second come from the step model of docs/V2_SPEC_TREE.md §2 and
//! are an estimate. No model and no device are involved.
//!
//! Four policies run over each scenario: fixed chains of up to `--k` drafts and of up to 3 (a
//! batch of two), and the economic policy against a plain step and against an MTP step
//! ([`LookupDrafter::economic_over`], what the engine should run beside MTP). Each is one drafter
//! over the scenario's sequences in turn, as an engine slot serves its requests.
//!
//! Tokenizers: `pieces` interns each piece of the Tekken v15 split pattern as one token (no piece
//! is ever two tokens, as in a vocabulary that holds every piece); `tiny` is the 512-token BPE of
//! the tiny fixture over the same pattern (most pieces are several tokens); `--tekken PATH` adds a
//! `tekken.json` of the real vocabulary.
use std::collections::HashMap;
use std::process::{Command, ExitCode};

use sparkplug_core::tokenizer::Tokenizer;
use sparkplug_format::tekken::TEKKEN_PATTERN;
use sparkplug_format::{Tekken, TokTab};
use sparkplug_spec::lookup::{LookupConfig, LEN_BUCKETS};
use sparkplug_spec::replay::{next_token_hits, replay_with, ReplayConfig, ReplayReport};
use sparkplug_spec::rng::SplitMix64;
use sparkplug_spec::{LookupDrafter, TokenId, MAX_ROWS};

const USAGE: &str = "usage: replay_corpus [--rev REV] [--tekken PATH] [--k 1..7] [--only SCENARIO] [--conversations N]";

/// The MTP drafter of version 1, live: 2.054 tokens per step of 19.31 ms (SPEC.md §4.3).
const MTP_TOKENS: f64 = 2.054;
const MTP_STEP_MS: f64 = 19.31;

struct Args {
    rev: String,
    tekken: Option<String>,
    k: usize,
    only: Option<String>,
    conversations: usize,
}

fn parse(mut args: impl Iterator<Item = String>) -> Result<Args, String> {
    let mut a = Args { rev: "HEAD".into(), tekken: None, k: 7, only: None, conversations: 64 };
    while let Some(arg) = args.next() {
        let mut value = |flag: &str| args.next().ok_or(format!("{flag} takes a value"));
        match arg.as_str() {
            "--rev" => a.rev = value("--rev")?,
            "--tekken" => a.tekken = Some(value("--tekken")?),
            "--only" => a.only = Some(value("--only")?),
            "--k" => a.k = value("--k")?.parse().map_err(|_| "--k takes a number")?,
            "--conversations" => a.conversations = value("--conversations")?.parse().map_err(|_| "--conversations takes a number")?,
            "-h" | "--help" => return Err(String::new()),
            other => return Err(format!("unknown argument {other}")),
        }
    }
    if a.k == 0 || a.k > 7 {
        return Err("--k is 1 to 7: the drafts of one window".into());
    }
    Ok(a)
}

fn git(args: &[&str]) -> Result<Vec<u8>, String> {
    let out = Command::new("git").args(args).output().map_err(|e| format!("git: {e}"))?;
    if !out.status.success() {
        return Err(format!("git {}: {}", args.join(" "), String::from_utf8_lossy(&out.stderr).trim()));
    }
    Ok(out.stdout)
}

fn git_text(args: &[&str]) -> Result<String, String> {
    String::from_utf8(git(args)?).map_err(|_| format!("git {}: not UTF-8", args.join(" ")))
}

/// A file of the corpus.
struct File {
    path: String,
    text: String,
}

/// An edit of the history: a file before and after a commit.
struct Edit {
    path: String,
    subject: String,
    old: String,
    new: String,
    /// The hunks of its diff with 3 lines of context: `(before, after)`.
    hunks: Vec<(String, String)>,
}

/// The hunks of a unified diff: `(before, after)`, context lines in both.
fn hunks(diff: &str) -> Vec<(String, String)> {
    let mut out: Vec<(String, String)> = vec![];
    let mut in_hunk = false;
    for line in diff.lines() {
        if line.starts_with("@@") {
            out.push((String::new(), String::new()));
            in_hunk = true;
            continue;
        }
        let Some(h) = out.last_mut().filter(|_| in_hunk) else { continue };
        let (side, body) = line.split_at(line.len().min(1));
        match side {
            " " => {
                h.0.push_str(body);
                h.0.push('\n');
                h.1.push_str(body);
                h.1.push('\n');
            }
            "-" => {
                h.0.push_str(body);
                h.0.push('\n');
            }
            "+" => {
                h.1.push_str(body);
                h.1.push('\n');
            }
            _ => {}
        }
    }
    out
}

struct Corpus {
    rev: String,
    rs: Vec<File>,
    md: Vec<File>,
    edits: Vec<Edit>,
}

fn wanted(path: &str) -> Option<bool> {
    if path.starts_with("crates/") && path.ends_with(".rs") {
        Some(true)
    } else if path.starts_with("docs/") && path.ends_with(".md") {
        Some(false)
    } else {
        None
    }
}

fn load(rev: &str) -> Result<Corpus, String> {
    let rev = git_text(&["rev-parse", "--short=12", rev])?.trim().to_string();
    let (mut rs, mut md) = (vec![], vec![]);
    for path in git_text(&["ls-tree", "-r", "--name-only", &rev, "--", "crates", "docs"])?.lines() {
        let Some(is_rs) = wanted(path) else { continue };
        let Ok(text) = git_text(&["show", &format!("{rev}:{path}")]) else { continue };
        let f = File { path: path.to_string(), text };
        if is_rs {
            rs.push(f);
        } else {
            md.push(f);
        }
    }
    let mut edits = vec![];
    for commit in git_text(&["log", "--no-merges", "--format=%H", &rev])?.lines() {
        let Ok(changed) = git_text(&["diff", "--name-status", &format!("{commit}^"), commit]) else { continue };
        let subject = git_text(&["log", "-1", "--format=%s", commit])?.trim().to_string();
        for line in changed.lines() {
            let mut cols = line.split('\t');
            let (Some("M"), Some(path)) = (cols.next(), cols.next()) else { continue };
            if wanted(path).is_none() {
                continue;
            }
            let (Ok(old), Ok(new)) = (git_text(&["show", &format!("{commit}^:{path}")]), git_text(&["show", &format!("{commit}:{path}")])) else { continue };
            if old != new {
                let diff = git_text(&["diff", "-U3", "--no-color", &format!("{commit}^"), commit, "--", path])?;
                edits.push(Edit { path: path.to_string(), subject: subject.clone(), old, new, hunks: hunks(&diff) });
            }
        }
    }
    Ok(Corpus { rev, rs, md, edits })
}

enum Tok {
    /// Each piece of the split pattern is one token.
    Pieces {
        split: fancy_regex::Regex,
        ids: HashMap<String, TokenId>,
    },
    Bpe {
        name: &'static str,
        tekken: Tekken,
    },
}

impl Tok {
    fn name(&self) -> &'static str {
        match self {
            Tok::Pieces { .. } => "pieces",
            Tok::Bpe { name, .. } => name,
        }
    }

    fn encode(&mut self, text: &str) -> Vec<TokenId> {
        let mut out = vec![];
        match self {
            Tok::Pieces { split, ids } => {
                for m in split.find_iter(text) {
                    let piece = m.expect("the split pattern runs on any text").as_str();
                    let next = ids.len() as TokenId;
                    out.push(*ids.entry(piece.to_string()).or_insert(next));
                }
            }
            Tok::Bpe { tekken, .. } => tekken.encode(text, &mut out),
        }
        out
    }
}

/// One sequence: a prompt and what the model emits after it.
struct Seq {
    tokens: Vec<TokenId>,
    prompt: usize,
    /// Bytes of the text the tokens encode.
    bytes: usize,
}

fn seq(tok: &mut Tok, prompt: &str, answer: &str) -> Seq {
    let mut tokens = tok.encode(prompt);
    let prompt_tokens = tokens.len();
    tokens.extend(tok.encode(answer));
    Seq { tokens, prompt: prompt_tokens, bytes: prompt.len() + answer.len() }
}

/// Each file after its first quarter, from that quarter: what a model writing the file emits.
fn continuation(files: &[File], tok: &mut Tok) -> Vec<Seq> {
    files
        .iter()
        .filter_map(|f| {
            let tokens = tok.encode(&f.text);
            (tokens.len() >= 64).then(|| Seq { prompt: (tokens.len() / 4).max(16), tokens, bytes: f.text.len() })
        })
        .collect()
}

/// [`continuation`] with the other files of each file's directory before it in the prompt, as an
/// agent that has read them writes it: at most 48 KiB of them, nearest in name first.
fn continuation_in_dir(files: &[File], tok: &mut Tok) -> Vec<Seq> {
    let dir = |p: &str| p.rsplit_once('/').map_or("", |(d, _)| d).to_string();
    files
        .iter()
        .filter_map(|f| {
            let mut context = String::new();
            for g in files.iter().filter(|g| g.path != f.path && dir(&g.path) == dir(&f.path)) {
                if context.len() + g.text.len() > 48 << 10 {
                    continue;
                }
                context.push_str(&format!("// {}\n{}\n", g.path, g.text));
            }
            let text = format!("// {}\n{}", f.path, f.text);
            let mut tokens = tok.encode(&context);
            let file = tok.encode(&text);
            if file.len() < 64 {
                return None;
            }
            let prompt = tokens.len() + (file.len() / 4).max(16);
            tokens.extend(file);
            Some(Seq { tokens, prompt, bytes: context.len() + text.len() })
        })
        .collect()
}

/// Each edit of the history as a rewrite of the whole file, with the file before it in the
/// prompt and the commit's subject as the instruction.
fn rewrites(edits: &[Edit], rs: bool, tok: &mut Tok) -> Vec<Seq> {
    edits
        .iter()
        .filter(|e| e.path.ends_with(".rs") == rs)
        .map(|e| seq(tok, &format!("[INST] {}:\n\n{}\n\n{} [/INST]", e.path, e.old, e.subject), &e.new))
        .collect()
}

/// Each edit of the history as the search and replace blocks of its hunks, the way agents that
/// edit in place write them: the lines before (copied from the file in the prompt), then after.
fn blocks(edits: &[Edit], rs: bool, tok: &mut Tok) -> Vec<Seq> {
    edits
        .iter()
        .filter(|e| e.path.ends_with(".rs") == rs && !e.hunks.is_empty())
        .map(|e| {
            let mut answer = String::new();
            for (before, after) in &e.hunks {
                answer.push_str(&format!("{}\n<<<<<<< SEARCH\n{before}=======\n{after}>>>>>>> REPLACE\n\n", e.path));
            }
            seq(tok, &format!("[INST] {}:\n\n{}\n\n{} [/INST]", e.path, e.old, e.subject), &answer)
        })
        .collect()
}

/// Paragraphs of the documents: `(document, paragraph)`.
fn paragraphs(md: &[File]) -> Vec<(usize, &str)> {
    md.iter().enumerate().flat_map(|(d, f)| f.text.split("\n\n").filter(|p| p.len() >= 200).map(move |p| (d, p))).collect()
}

/// The last character boundary of `text` at or before byte `i`.
fn floor_char(text: &str, i: usize) -> usize {
    let mut i = i.min(text.len());
    while !text.is_char_boundary(i) {
        i -= 1;
    }
    i
}

/// A slice of `text` of about `len` bytes from about `at`, cut at word boundaries.
fn span(text: &str, at: usize, len: usize) -> &str {
    let start = text[..floor_char(text, at)].rfind(' ').map_or(0, |i| i + 1);
    let cut = floor_char(text, start + len);
    let end = text[cut..].find(' ').map_or(text.len(), |i| cut + i);
    &text[start..end]
}

fn pick<'a, T>(rng: &mut SplitMix64, items: &'a [T]) -> &'a T {
    &items[rng.below(items.len() as u64) as usize]
}

/// An answer that quotes the documents of its prompt: six paragraphs of two or three documents
/// in the prompt; in the answer four quotes of 120 to 500 bytes from them, each after a sentence
/// from a document that is not in the prompt.
fn quoting(md: &[File], n: usize, tok: &mut Tok) -> Vec<Seq> {
    let paras = paragraphs(md);
    let mut rng = SplitMix64(0x5eed_0001);
    (0..n)
        .map(|_| {
            let docs: Vec<usize> = (0..3).map(|_| rng.below(md.len() as u64) as usize).collect();
            let context: Vec<&str> = (0..6)
                .map(|_| loop {
                    let (d, p) = *pick(&mut rng, &paras);
                    if docs.contains(&d) {
                        break p;
                    }
                })
                .collect();
            let mut answer = String::new();
            for _ in 0..4 {
                let novel = loop {
                    let (d, p) = *pick(&mut rng, &paras);
                    if !docs.contains(&d) {
                        break p.split(". ").next().unwrap_or(p);
                    }
                };
                let source = pick(&mut rng, &context);
                let len = 120 + rng.below(380) as usize;
                let quote = span(source, rng.below(source.len() as u64) as usize, len);
                answer.push_str(&format!("{novel}. As the documentation puts it:\n\n> {quote}\n\n"));
            }
            let prompt = format!("[INST] {}\n\nAnswer from the documents above and quote them. [/INST]", context.join("\n\n"));
            seq(tok, &prompt, &answer)
        })
        .collect()
}

/// 30 to 120 consecutive lines of a source file, from a line that starts an item where there is one.
fn chunk<'a>(rng: &mut SplitMix64, rs: &'a [File]) -> (&'a str, String) {
    loop {
        let f = pick(rng, rs);
        let lines: Vec<&str> = f.text.lines().collect();
        if lines.len() < 40 {
            continue;
        }
        let mut start = rng.below((lines.len() - 30) as u64) as usize;
        if let Some(i) = lines[start..].iter().position(|l| l.trim_start().starts_with("pub fn ") || l.trim_start().starts_with("fn ")) {
            start += i;
        }
        let len = 30 + rng.below(90) as usize;
        let end = (start + len).min(lines.len());
        if end - start >= 20 {
            return (f.path.as_str(), lines[start..end].join("\n"));
        }
    }
}

fn identifiers(code: &str) -> Vec<(String, usize)> {
    let mut counts: HashMap<&str, usize> = HashMap::new();
    for word in code.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_')) {
        let keyword =
            ["self", "impl", "return", "where", "match", "loop", "while", "const", "struct", "enum", "true", "false", "static", "unsafe", "crate", "super"];
        if word.len() >= 4 && word.starts_with(|c: char| c.is_ascii_lowercase()) && !keyword.contains(&word) {
            *counts.entry(word).or_default() += 1;
        }
    }
    let mut v: Vec<(String, usize)> = counts.into_iter().map(|(w, n)| (w.to_string(), n)).collect();
    v.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    v
}

/// `code` with every whole-word `from` replaced by `to`.
fn rename(code: &str, from: &str, to: &str) -> String {
    let mut out = String::with_capacity(code.len());
    let mut rest = code;
    while let Some(i) = rest.find(from) {
        let before = rest[..i].chars().next_back();
        let after = rest[i + from.len()..].chars().next();
        let word = |c: Option<char>| c.is_some_and(|c| c.is_ascii_alphanumeric() || c == '_');
        out.push_str(&rest[..i]);
        out.push_str(if word(before) || word(after) { from } else { to });
        rest = &rest[i + from.len()..];
    }
    out.push_str(rest);
    out
}

/// A code edit asked for in a chat: a chunk of a source file in the prompt, the chunk with one of
/// its identifiers (one that occurs at least three times) renamed in the answer.
fn renaming(rs: &[File], n: usize, tok: &mut Tok) -> Vec<Seq> {
    let mut rng = SplitMix64(0x5eed_0002);
    let mut out = vec![];
    while out.len() < n {
        let (path, code) = chunk(&mut rng, rs);
        let ids = identifiers(&code);
        let frequent: Vec<&(String, usize)> = ids.iter().filter(|(_, c)| *c >= 3).collect();
        if frequent.is_empty() {
            continue;
        }
        let from = &pick(&mut rng, &frequent).0;
        let to = format!("{from}_next");
        let prompt = format!("[INST] In this part of {path}, rename `{from}` to `{to}` and show the result.\n\n```rust\n{code}\n```\n[/INST]");
        let answer = format!("Here is the code with `{from}` renamed:\n\n```rust\n{}\n```\n\nNothing else changed.\n", rename(&code, from, &to));
        out.push(seq(tok, &prompt, &answer));
    }
    out
}

/// A second turn that revises the first answer: the first turn shows a chunk of a source file, the
/// second makes its functions public and gives each a doc comment.
fn follow_up(rs: &[File], n: usize, tok: &mut Tok) -> Vec<Seq> {
    let mut rng = SplitMix64(0x5eed_0003);
    (0..n)
        .map(|_| {
            let (path, code) = chunk(&mut rng, rs);
            let mut revised = String::new();
            for line in code.lines() {
                let body = line.trim_start();
                let indent = &line[..line.len() - body.len()];
                if let Some(rest) = body.strip_prefix("fn ") {
                    let name = rest.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_')).next().unwrap_or(rest);
                    revised.push_str(&format!("{indent}/// {}.\n{indent}pub fn {rest}\n", name.replace('_', " ")));
                } else {
                    revised.push_str(line);
                    revised.push('\n');
                }
            }
            let prompt = format!(
                "[INST] Show me a part of {path}. [/INST]Here it is:\n\n```rust\n{code}\n```\n[INST] Make its functions public and give each a doc comment. [/INST]"
            );
            seq(tok, &prompt, &format!("Done:\n\n```rust\n{revised}```\n"))
        })
        .collect()
}

/// Code generated from a template: a unit test for each function of a chunk of a source file.
fn tests_for(rs: &[File], n: usize, tok: &mut Tok) -> Vec<Seq> {
    let mut rng = SplitMix64(0x5eed_0004);
    let mut out = vec![];
    while out.len() < n {
        let (path, code) = chunk(&mut rng, rs);
        let names: Vec<&str> =
            code.split("fn ").skip(1).filter_map(|s| s.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_')).next()).filter(|s| !s.is_empty()).collect();
        if names.len() < 2 {
            continue;
        }
        let mut answer = String::from("```rust\n#[cfg(test)]\nmod tests {\n    use super::*;\n");
        for name in &names {
            answer.push_str(&format!(
                "\n    #[test]\n    fn {name}_returns_what_it_should() {{\n        let got = {name}(Default::default());\n        assert_eq!(got, Default::default());\n    }}\n"
            ));
        }
        answer.push_str("}\n```\n");
        out.push(seq(tok, &format!("[INST] Write a unit test for each function of this part of {path}.\n\n```rust\n{code}\n```\n[/INST]"), &answer));
    }
    out
}

/// Replays of one scenario, added up.
struct Totals {
    seqs: usize,
    prompt: u64,
    /// Up to `--k` drafts whenever there is a match.
    fixed: ReplayReport,
    /// Up to 3: the bound of a batch of two.
    k3: ReplayReport,
    /// The economic policy against a plain step.
    economic: ReplayReport,
    /// The economic policy against an MTP step: the drafter the engine runs beside MTP.
    over_mtp: ReplayReport,
    /// `(matched, right, positions)` of the first draft, position by position.
    hits: (u64, u64, u64),
    /// Tokens per step of each sequence under `fixed`, sorted.
    mean_a: Vec<f64>,
    /// Bytes and tokens of the sequences, prompts included.
    bytes: u64,
    tokens: u64,
}

fn add(a: &mut ReplayReport, b: &ReplayReport) {
    a.emitted += b.emitted;
    a.steps += b.steps;
    a.draft_steps += b.draft_steps;
    a.draft_tokens += b.draft_tokens;
    a.draft_ms += b.draft_ms;
    a.plain_ms += b.plain_ms;
    a.resumes += b.resumes;
    a.drafted += b.drafted;
    a.accepted += b.accepted;
    a.rows += b.rows;
    for d in 0..MAX_ROWS {
        a.drafted_by_depth[d] += b.drafted_by_depth[d];
        a.accepted_by_depth[d] += b.accepted_by_depth[d];
    }
    for (x, y) in a.by_match_len.iter_mut().zip(&b.by_match_len) {
        x.0 += y.0;
        x.1 += y.1;
    }
}

fn empty() -> ReplayReport {
    ReplayReport {
        emitted: 0,
        steps: 0,
        draft_steps: 0,
        draft_tokens: 0,
        draft_ms: 0.0,
        plain_ms: 0.0,
        resumes: 0,
        drafted: 0,
        accepted: 0,
        rows: 0,
        drafted_by_depth: [0; MAX_ROWS],
        accepted_by_depth: [0; MAX_ROWS],
        by_match_len: [(0, 0); LEN_BUCKETS],
    }
}

/// The MTP drafter's rate, the floor a lookup chain has to beat beside it `[ESTIMATE]`.
fn mtp_tok_s() -> f64 {
    MTP_TOKENS * 1e3 / MTP_STEP_MS
}

/// Each policy runs one drafter over the scenario's sequences in turn, as one engine slot serves
/// its requests: the index starts afresh with each prompt, the calibration carries over.
fn measure(seqs: &[Seq], k: usize) -> Result<Totals, String> {
    let e = |e: sparkplug_spec::SpecError| e.to_string();
    let lookup = LookupConfig::default();
    let model = ReplayConfig { max_drafts: k, lookup, ..ReplayConfig::new(1) };
    let plain: Vec<f64> = (0..=k).map(|n| model.step_ms(n)).collect();
    // Beside MTP a step with lookup drafts also keeps the MTP block's KV rows.
    let beside: Vec<f64> = (0..=k).map(|n| model.step_ms(n) + if n > 0 { model.draft_step_ms() } else { 0.0 }).collect();
    let mut fixed = LookupDrafter::new(lookup, k).map_err(e)?;
    let mut k3 = LookupDrafter::new(lookup, k.min(3)).map_err(e)?;
    let mut economic = LookupDrafter::new(lookup, k).map_err(e)?.economic(&plain).map_err(e)?;
    let mut over_mtp = LookupDrafter::new(lookup, k).map_err(e)?.economic_over(&beside, mtp_tok_s()).map_err(e)?;
    let mut t =
        Totals { seqs: 0, prompt: 0, fixed: empty(), k3: empty(), economic: empty(), over_mtp: empty(), hits: (0, 0, 0), mean_a: vec![], bytes: 0, tokens: 0 };
    for s in seqs.iter().filter(|s| s.tokens.len() > s.prompt && s.prompt > 0) {
        let cfg = ReplayConfig { prompt_tokens: s.prompt, ..model };
        let run = |d: &mut LookupDrafter, into: &mut ReplayReport| -> Result<ReplayReport, String> {
            d.begin(&s.tokens[..s.prompt]);
            let r = replay_with(d, &s.tokens, &cfg).map_err(e)?;
            add(into, &r);
            Ok(r)
        };
        let f = run(&mut fixed, &mut t.fixed)?;
        run(&mut k3, &mut t.k3)?;
        run(&mut economic, &mut t.economic)?;
        run(&mut over_mtp, &mut t.over_mtp)?;
        let (m, r, p) = next_token_hits(&s.tokens, s.prompt, lookup).map_err(e)?;
        t.seqs += 1;
        t.prompt += s.prompt as u64;
        t.bytes += s.bytes as u64;
        t.tokens += s.tokens.len() as u64;
        t.mean_a.push(f.mean_a());
        t.hits = (t.hits.0 + m, t.hits.1 + r, t.hits.2 + p);
    }
    t.mean_a.sort_by(f64::total_cmp);
    Ok(t)
}

fn quantile(v: &[f64], q: f64) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    v[((v.len() - 1) as f64 * q).round() as usize]
}

const SCENARIOS: [(&str, &str); 11] = [
    ("file-rs", "every `crates/**/*.rs` of at least 64 tokens, from its first quarter"),
    ("file-rs-dir", "the same, with the other `.rs` files of its directory before it in the prompt (at most 48 KiB)"),
    ("file-md", "every `docs/**/*.md` of at least 64 tokens, from its first quarter"),
    ("edit-rs", "every edit of a `.rs` file in the history, the file before it in the prompt, rewritten whole"),
    ("edit-md", "every edit of a `.md` file in the history, the same way"),
    ("blocks-rs", "every edit of a `.rs` file as search and replace blocks of its hunks (3 lines of context)"),
    ("blocks-md", "every edit of a `.md` file the same way"),
    ("chat-quote", "an answer quoting four spans of the documents in its prompt, between sentences of others"),
    ("chat-rename", "a chunk of code with one identifier renamed"),
    ("chat-follow-up", "a second turn that revises the first: its functions made public, with doc comments"),
    ("code-tests", "a unit test for each function of a chunk of code, from a template"),
];

fn build(name: &str, c: &Corpus, n: usize, tok: &mut Tok) -> Vec<Seq> {
    match name {
        "file-rs" => continuation(&c.rs, tok),
        "file-rs-dir" => continuation_in_dir(&c.rs, tok),
        "file-md" => continuation(&c.md, tok),
        "edit-rs" => rewrites(&c.edits, true, tok),
        "edit-md" => rewrites(&c.edits, false, tok),
        "blocks-rs" => blocks(&c.edits, true, tok),
        "blocks-md" => blocks(&c.edits, false, tok),
        "chat-quote" => quoting(&c.md, n, tok),
        "chat-rename" => renaming(&c.rs, n, tok),
        "chat-follow-up" => follow_up(&c.rs, n, tok),
        "code-tests" => tests_for(&c.rs, n, tok),
        _ => unreachable!(),
    }
}

fn pct(a: u64, b: u64) -> String {
    format!("{:.1} %", 100.0 * a as f64 / b.max(1) as f64)
}

fn run(a: &Args) -> Result<(), String> {
    let corpus = load(&a.rev)?;
    let bytes = |fs: &[File]| fs.iter().map(|f| f.text.len()).sum::<usize>();
    println!(
        "Corpus: revision `{}`, {} `.rs` files ({} bytes), {} `.md` files ({} bytes), {} edits of such files in its history.\n",
        corpus.rev,
        corpus.rs.len(),
        bytes(&corpus.rs),
        corpus.md.len(),
        bytes(&corpus.md),
        corpus.edits.len()
    );
    let tiny = TokTab::from_tekken_json(sparkplug_format::fixture::tekken_json().as_bytes()).map_err(|e| e.to_string())?;
    let mut toks = vec![
        Tok::Pieces { split: fancy_regex::Regex::new(TEKKEN_PATTERN).map_err(|e| e.to_string())?, ids: HashMap::new() },
        Tok::Bpe { name: "tiny", tekken: Tekken::from_toktab(tiny).map_err(|e| e.to_string())? },
    ];
    if let Some(path) = &a.tekken {
        let json = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
        let tab = TokTab::from_tekken_json(&json).map_err(|e| e.to_string())?;
        toks.push(Tok::Bpe { name: "tekken", tekken: Tekken::from_toktab(tab).map_err(|e| e.to_string())? });
    }
    let lookup = LookupConfig::default();
    let model = ReplayConfig::new(1);
    println!(
        "Lookup index of {} tokens, orders {:?}; at most {} drafts per step (K ≤ 3: the bound of a batch of two). Step model [ESTIMATE]: {:.2} ms at K = 0, {:.1} tok/s; {:.2} ms at K = {}; {:.2} ms for the MTP block to keep its KV rows in a step it does not draft. MTP drafter (SPEC.md §4.3, live): {MTP_TOKENS} tokens per {MTP_STEP_MS} ms step, {:.1} tok/s.\n",
        lookup.capacity,
        lookup.orders,
        a.k,
        model.step_ms(0),
        1e3 / model.step_ms(0),
        model.step_ms(a.k),
        a.k,
        model.draft_step_ms(),
        mtp_tok_s(),
    );
    let scenarios: Vec<&(&str, &str)> = SCENARIOS.iter().filter(|(n, _)| a.only.as_deref().is_none_or(|o| o == *n)).collect();
    if scenarios.is_empty() {
        let names: Vec<&str> = SCENARIOS.iter().map(|(n, _)| *n).collect();
        return Err(format!("--only takes one of {}", names.join(", ")));
    }
    for tok in &mut toks {
        let mut measured = vec![];
        for (name, _) in &scenarios {
            let seqs = build(name, &corpus, a.conversations, tok);
            measured.push((*name, measure(&seqs, a.k)?));
        }
        println!("## Tokenizer `{}`: acceptance [MEASURED]\n", tok.name());
        println!("| scenario | seqs | bytes per token | prompt tokens | emitted | next token: matched | right when matched | K ≤ {}: coverage | acceptance | mean_a | p10 / p50 / p90 | K ≤ 3: mean_a |", a.k);
        println!("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|");
        for (name, t) in &measured {
            let f = &t.fixed;
            println!(
                "| {name} | {} | {:.2} | {} | {} | {} | {} | {:.1} % | {:.3} | {:.3} | {:.2} / {:.2} / {:.2} | {:.3} |",
                t.seqs,
                t.bytes as f64 / t.tokens.max(1) as f64,
                t.prompt,
                f.emitted,
                pct(t.hits.0, t.hits.2),
                pct(t.hits.1, t.hits.0),
                100.0 * f.coverage(),
                f.acceptance_rate(),
                f.mean_a(),
                quantile(&t.mean_a, 0.1),
                quantile(&t.mean_a, 0.5),
                quantile(&t.mean_a, 0.9),
                t.k3.mean_a(),
            );
        }
        println!("\n## Tokenizer `{}`: tokens per second [ESTIMATE] (step model; acceptance as measured)\n", tok.name());
        println!("| scenario | lookup alone, fixed | lookup alone, economic | fixed lookup + MTP | lookup over MTP + MTP: coverage | tokens per lookup step | tok/s | Δ against MTP alone | as built: resumes per lookup step | tok/s | Δ |");
        println!("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|");
        let upkeep = model.draft_step_ms();
        // A step that resumes MTP: no drafts, and the two draft steps for the next one.
        let resume_ms = model.step_ms(0) + 2.0 * model.draft_step_ms();
        for (name, t) in &measured {
            let o = &t.over_mtp;
            let blended = o.blended_tok_s(MTP_STEP_MS, MTP_TOKENS, upkeep);
            let built = o.blended_tok_s_as_built(MTP_STEP_MS, MTP_TOKENS, upkeep, resume_ms);
            println!(
                "| {name} | {:.1} | {:.1} | {:.1} | {:.1} % | {:.2} | {:.1} | {:+.1} % | {:.2} | {:.1} | {:+.1} % |",
                t.fixed.tok_s(),
                t.economic.tok_s(),
                t.fixed.blended_tok_s(MTP_STEP_MS, MTP_TOKENS, upkeep),
                100.0 * o.coverage(),
                o.draft_tokens as f64 / o.draft_steps.max(1) as f64,
                blended,
                100.0 * (blended / mtp_tok_s() - 1.0),
                o.resumes as f64 / o.draft_steps.max(1) as f64,
                built,
                100.0 * (built / mtp_tok_s() - 1.0),
            );
        }
        println!("\n## Tokenizer `{}`: acceptance by depth and by match length, K ≤ {} [MEASURED]\n", tok.name(), a.k);
        let depths: Vec<String> = (1..=a.k).map(|d| format!("depth {d}")).collect();
        println!("| scenario | {} | match 2 | 3–4 | 5–8 | 9–16 | 17–32 | 33+ |", depths.join(" | "));
        println!("|---|{}---:|---:|---:|---:|---:|---:|", "---:|".repeat(a.k));
        for (name, t) in &measured {
            let f = &t.fixed;
            let by_depth: Vec<String> = (0..a.k)
                .map(|d| if f.drafted_by_depth[d] > 0 { format!("{:.2}", f.accepted_by_depth[d] as f64 / f.drafted_by_depth[d] as f64) } else { "–".into() })
                .collect();
            // The smallest order is 2: no match is shorter.
            let by_len: Vec<String> =
                f.by_match_len[1..].iter().map(|&(acc, ver)| if ver > 0 { format!("{:.2} ({ver})", acc as f64 / ver as f64) } else { "–".into() }).collect();
            println!("| {name} | {} | {} |", by_depth.join(" | "), by_len.join(" | "));
        }
        println!();
    }
    println!("Scenarios:\n");
    for (name, what) in scenarios {
        println!("- `{name}`: {what}");
    }
    Ok(())
}

fn main() -> ExitCode {
    let a = match parse(std::env::args().skip(1)) {
        Ok(a) => a,
        Err(e) => {
            if !e.is_empty() {
                eprintln!("{e}");
            }
            eprintln!("{USAGE}");
            return ExitCode::from(2);
        }
    };
    match run(&a) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("{e}");
            ExitCode::FAILURE
        }
    }
}
