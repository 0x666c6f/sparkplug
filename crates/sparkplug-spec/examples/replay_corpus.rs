//! Lookup acceptance on the repository's own text (docs/V2_LOOKUP_ACCEPTANCE.md): code, JSON,
//! answers grounded in documents, and prose, made of the files of `crates/**/*.rs` and
//! `docs/**/*.md` at a git revision and of its history, replayed through the drafters the engine
//! runs.
//!
//! ```text
//! cargo run --release -p sparkplug-spec --example replay_corpus
//! cargo run --release -p sparkplug-spec --example replay_corpus -- --rev d2bea75 --tekken path/to/tekken.json
//! ```
//!
//! Every sequence is teacher-forced: the text after its prompt stands for what the model emits,
//! and a draft is accepted exactly when it is the next token of that text — the equality rule of
//! verification, exact for any model that would emit this text. No model and no device are
//! involved, which sets what the numbers are:
//!
//! - `[MEASURED-CPU-REPLAY]`: what the text accepts of lookup drafts. Counted, not modelled.
//! - `[ESTIMATE]`: everything in ms or tokens per second (the step model of docs/V2_SPEC_TREE.md
//!   §2), and everything that depends on the MTP drafter, which only the model can run:
//!   [`SimulatedMtp`] stands in for it at the acceptance `--mtp A1,A2` gives: `A1` of the first
//!   drafts, and `A2` of the second drafts behind a first one that is right. A rate counted over
//!   every second draft made is `A1 × A2`. What the hybrid drafter gains is against the MTP
//!   drafter alone over the same draws, so that the luck of the draws is in neither. `--seed N`
//!   makes other draws.
//!
//! Two bounds on a window run over each scenario: `--k` drafts, and at most 3 of them, which is what
//! the device's kernels compute exactly today and what a batch of two leaves a slot. Each drafter
//! serves the scenario's sequences in turn, as an engine slot serves its requests.
//!
//! Tokenizers: `pieces` interns each piece of the Tekken v15 split pattern as one token (no piece
//! is ever two tokens, as in a vocabulary that holds every piece); `tiny` is the 512-token BPE of
//! the tiny fixture over the same pattern (most pieces are several tokens); `--tekken PATH` runs a
//! `tekken.json` of the real vocabulary instead of both.
use std::collections::HashMap;
use std::process::{Command, ExitCode};

use sparkplug_core::tokenizer::Tokenizer;
use sparkplug_format::tekken::TEKKEN_PATTERN;
use sparkplug_format::{Tekken, TokTab};
use sparkplug_spec::lookup::{LookupConfig, LEN_BUCKETS};
use sparkplug_spec::replay::{next_token_hits, replay_hybrid, replay_mtp, replay_with, HybridReport, ReplayConfig, ReplayReport, SimulatedMtp};
use sparkplug_spec::rng::SplitMix64;
use sparkplug_spec::{HybridConfig, HybridDrafter, LookupDrafter, StepCosts, TokenId, MAX_ROWS};

const USAGE: &str = "usage: replay_corpus [--rev REV] [--tekken PATH] [--k 1..7] [--mtp A1,A2] [--seed N] [--only SCENARIO] [--conversations N]";

/// The windows the device's kernels compute exactly today, and those of a batch of two.
const K_DEVICE: usize = 3;
/// The most text a prompt takes from a directory or a diff.
const CONTEXT_BYTES: usize = 48 << 10;

/// The device's bound beside a bound of `k` drafts.
fn on_device(k: usize) -> usize {
    k.min(K_DEVICE)
}

struct Args {
    rev: String,
    tekken: Option<String>,
    k: usize,
    mtp: SimulatedMtp,
    only: Option<String>,
    conversations: usize,
}

fn parse(mut args: impl Iterator<Item = String>) -> Result<Args, String> {
    let mut a = Args { rev: "HEAD".into(), tekken: None, k: 7, mtp: SimulatedMtp::LIVE, only: None, conversations: 64 };
    while let Some(arg) = args.next() {
        let mut value = |flag: &str| args.next().ok_or(format!("{flag} takes a value"));
        match arg.as_str() {
            "--rev" => a.rev = value("--rev")?,
            "--tekken" => a.tekken = Some(value("--tekken")?),
            "--only" => a.only = Some(value("--only")?),
            "--k" => a.k = value("--k")?.parse().map_err(|_| "--k takes a number")?,
            "--mtp" => {
                let v = value("--mtp")?;
                let rates: Option<Vec<f32>> = v.split(',').map(|a| a.parse().ok().filter(|a| (0.0..=1.0).contains(a))).collect();
                a.mtp.acceptance = rates
                    .and_then(|r| r.try_into().ok())
                    .ok_or("--mtp takes the acceptance of the first draft, and of the second where the first is right: 0.65,0.62")?;
            }
            "--seed" => a.mtp.seed = value("--seed")?.parse::<u32>().map_err(|_| "--seed takes a number")?.into(),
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

/// A commit of the history: what it says, and what it does to every file.
struct Commit {
    hash: String,
    /// Subject and body, without trailers.
    message: String,
    diff: String,
    /// `(lines added, lines deleted, path)`.
    files: Vec<(u64, u64, String)>,
}

struct Corpus {
    rev: String,
    rs: Vec<File>,
    md: Vec<File>,
    edits: Vec<Edit>,
    commits: Vec<Commit>,
}

fn commit(hash: &str) -> Result<Commit, String> {
    let show = |args: &[&str]| git(&[&["show", "--no-color"], args, &[hash]].concat()).map(|b| String::from_utf8_lossy(&b).into_owned());
    let message = show(&["-s", "--format=%B"])?;
    let message: Vec<&str> = message.lines().filter(|l| !l.starts_with(concat!("Co-Authored", "-By:")) && !l.starts_with("Signed-off-by:")).collect();
    let files = show(&["--format=", "--numstat"])?
        .lines()
        .filter_map(|l| {
            let mut cols = l.split('\t');
            // A binary file has no counts.
            Some((cols.next()?.parse().ok()?, cols.next()?.parse().ok()?, cols.next()?.to_string()))
        })
        .collect();
    Ok(Commit { hash: hash[..12].to_string(), message: message.join("\n").trim().to_string(), diff: show(&["--format="])?, files })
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
    let (mut edits, mut commits) = (vec![], vec![]);
    for hash in git_text(&["log", "--no-merges", "--format=%H", &rev])?.lines() {
        commits.push(commit(hash)?);
        let subject = commits.last().and_then(|c: &Commit| c.message.lines().next()).unwrap_or("").to_string();
        let Ok(changed) = git_text(&["diff", "--name-status", &format!("{hash}^"), hash]) else { continue };
        for line in changed.lines() {
            let mut cols = line.split('\t');
            let (Some("M"), Some(path)) = (cols.next(), cols.next()) else { continue };
            if wanted(path).is_none() {
                continue;
            }
            let (Ok(old), Ok(new)) = (git_text(&["show", &format!("{hash}^:{path}")]), git_text(&["show", &format!("{hash}:{path}")])) else { continue };
            if old != new {
                let diff = git_text(&["diff", "-U3", "--no-color", &format!("{hash}^"), hash, "--", path])?;
                edits.push(Edit { path: path.to_string(), subject: subject.clone(), old, new, hunks: hunks(&diff) });
            }
        }
    }
    Ok(Corpus { rev, rs, md, edits, commits })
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
                if context.len() + g.text.len() > CONTEXT_BYTES {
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

/// `text` as a JSON string.
fn json_string(text: &str) -> String {
    let mut out = String::from("\"");
    for c in text.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// The cells of a line of a Markdown table.
fn cells(line: &str) -> Vec<&str> {
    line.trim().trim_start_matches('|').trim_end_matches('|').split('|').map(str::trim).collect()
}

/// Every table of the documents with at least 3 columns and 4 rows as a JSON array: the table in
/// the prompt, one object per row in the answer, as an extraction asks for it.
fn json_tables(md: &[File], tok: &mut Tok) -> Vec<Seq> {
    let mut out = vec![];
    for f in md {
        let lines: Vec<&str> = f.text.lines().collect();
        let mut i = 0;
        while i + 1 < lines.len() {
            let rule = lines[i + 1].starts_with('|') && lines[i + 1].contains("--") && lines[i + 1].chars().all(|c| "|-: ".contains(c));
            if !lines[i].starts_with('|') || !rule {
                i += 1;
                continue;
            }
            let end = i + lines[i..].iter().take_while(|l| l.starts_with('|')).count();
            let header: Vec<String> =
                cells(lines[i]).iter().enumerate().map(|(c, h)| if h.is_empty() { format!("column {}", c + 1) } else { h.to_string() }).collect();
            let rows: Vec<Vec<&str>> = lines[i + 2..end].iter().map(|l| cells(l)).collect();
            if header.len() >= 3 && rows.len() >= 4 && rows.iter().all(|r| r.len() == header.len()) {
                let objects: Vec<String> = rows
                    .iter()
                    .map(|r| {
                        let fields: Vec<String> = header.iter().zip(r).map(|(h, c)| format!("    {}: {}", json_string(h), json_string(c))).collect();
                        format!("  {{\n{}\n  }}", fields.join(",\n"))
                    })
                    .collect();
                let prompt = format!("[INST] {}\n\nGive this table as a JSON array with one object per row. [/INST]", lines[i..end].join("\n"));
                out.push(seq(tok, &prompt, &format!("[\n{}\n]\n", objects.join(",\n"))));
            }
            i = end;
        }
    }
    out
}

/// Records out of plain text: eight commits at a time, as `git log --numstat` prints them, and the
/// JSON a tool would make of them.
fn json_records(commits: &[Commit], tok: &mut Tok) -> Vec<Seq> {
    commits
        .chunks(8)
        .map(|group| {
            let (mut log, mut records) = (String::new(), vec![]);
            for c in group {
                let subject = c.message.lines().next().unwrap_or("");
                log.push_str(&format!("{} {subject}\n", c.hash));
                let mut files = vec![];
                for (added, deleted, path) in c.files.iter().take(20) {
                    log.push_str(&format!("{added}\t{deleted}\t{path}\n"));
                    files.push(format!("      {{ \"path\": {}, \"added\": {added}, \"deleted\": {deleted} }}", json_string(path)));
                }
                log.push('\n');
                let (hash, subject) = (json_string(&c.hash), json_string(subject));
                records.push(format!("  {{\n    \"commit\": {hash},\n    \"subject\": {subject},\n    \"files\": [\n{}\n    ]\n  }}", files.join(",\n")));
            }
            let prompt = format!("[INST] {log}Give these commits as JSON: commit, subject, and files with path, added and deleted lines. [/INST]");
            seq(tok, &prompt, &format!("[\n{}\n]\n", records.join(",\n")))
        })
        .collect()
}

/// Each edit of the history as the arguments of an agent's edit tool: its hunks as pairs of JSON
/// strings, in which the lines of the prompt come back escaped.
fn json_edits(edits: &[Edit], tok: &mut Tok) -> Vec<Seq> {
    edits
        .iter()
        .filter(|e| !e.hunks.is_empty())
        .map(|e| {
            let pairs: Vec<String> = e
                .hunks
                .iter()
                .map(|(before, after)| format!("    {{\n      \"old_string\": {},\n      \"new_string\": {}\n    }}", json_string(before), json_string(after)))
                .collect();
            let answer = format!("{{\n  \"path\": {},\n  \"edits\": [\n{}\n  ]\n}}\n", json_string(&e.path), pairs.join(",\n"));
            seq(tok, &format!("[INST] {}:\n\n{}\n\n{} [/INST]", e.path, e.old, e.subject), &answer)
        })
        .collect()
}

/// A document and the summary its authors gave it: its section "Summary", or what a decision
/// record says before its first section.
fn split_summary(f: &File) -> Option<(String, String)> {
    let lines: Vec<&str> = f.text.lines().collect();
    let sections: Vec<usize> = (0..lines.len()).filter(|&i| lines[i].starts_with("## ")).collect();
    let titled = sections.iter().position(|&i| lines[i].ends_with("Summary"));
    let (from, to) = match titled {
        Some(s) => (sections[s] + 1, sections.get(s + 1).copied().unwrap_or(lines.len())),
        None if f.path.contains("/ADRs/") => (1, *sections.first()?),
        None => return None,
    };
    let rest = [&lines[..titled.map_or(from, |s| sections[s])], &lines[to..]].concat().join("\n");
    Some((rest, lines[from..to].join("\n").trim().to_string())).filter(|(_, summary)| summary.len() >= 200)
}

/// A summary of the document in the prompt, as its authors wrote it: grounded in the text, seldom
/// quoting it.
fn summaries(md: &[File], tok: &mut Tok) -> Vec<Seq> {
    let pairs = md.iter().filter_map(split_summary);
    pairs.map(|(rest, summary)| seq(tok, &format!("[INST] {rest}\n\nSummarise this document. [/INST]"), &format!("{summary}\n"))).collect()
}

/// A description of the diff in the prompt (at most 48 KiB of it): the message of each commit with
/// at least 400 bytes of one.
fn messages(commits: &[Commit], tok: &mut Tok) -> Vec<Seq> {
    commits
        .iter()
        .filter(|c| c.message.len() >= 400)
        .map(|c| {
            let cut = floor_char(&c.diff, CONTEXT_BYTES);
            let diff = &c.diff[..if cut < c.diff.len() { c.diff[..cut].rfind('\n').unwrap_or(cut) } else { cut }];
            seq(tok, &format!("[INST] {diff}\n\nWrite the commit message for this change. [/INST]"), &format!("{}\n", c.message))
        })
        .collect()
}

/// The running text of each document, from its first quarter: its paragraphs of at least 80 bytes,
/// without headings, tables, lists, quotes and code.
fn prose(md: &[File], tok: &mut Tok) -> Vec<Seq> {
    let files: Vec<File> = md
        .iter()
        .map(|f| {
            // Every second part between fences is code.
            let text: String = f.text.split("```").step_by(2).collect();
            let marked = |l: &str| l.starts_with(['|', '#', '>', '-', '*', '+', ' ', '\t']) || l.starts_with(|c: char| c.is_ascii_digit());
            let paragraphs: Vec<&str> = text.split("\n\n").map(|p| p.trim_matches('\n')).filter(|p| p.len() >= 80 && !p.lines().any(marked)).collect();
            File { path: f.path.clone(), text: paragraphs.join("\n\n") }
        })
        .collect();
    continuation(&files, tok)
}

/// Replays of one scenario under one bound on the lookup drafts of a window.
struct Bounded {
    /// Drafts whenever there is a match, as many as the window holds.
    every_match: ReplayReport,
    /// The hybrid drafter without MTP: windows as deep as they pay against plain steps.
    alone: HybridReport,
    /// The hybrid drafter beside the simulated MTP drafter.
    beside: HybridReport,
    /// What ran before it: the lookup drafter, drafting only where it beats an MTP step.
    gate: ReplayReport,
}

/// Replays of one scenario, added up.
struct Totals {
    seqs: usize,
    prompt: u64,
    device: Bounded,
    full: Bounded,
    /// The simulated MTP drafter alone, over the draws the hybrid drafter had beside it.
    mtp: HybridReport,
    /// `(matched, right, positions)` of the first draft, position by position.
    hits: (u64, u64, u64),
    /// Tokens per step of each sequence, drafting at every match with full windows, sorted.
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

/// The stock MTP drafter alone, at K = 2, under the step model `[ESTIMATE]`.
#[derive(Clone, Copy)]
struct MtpAlone {
    tokens: f64,
    step_ms: f64,
}

impl MtpAlone {
    fn of(mtp: &SimulatedMtp) -> MtpAlone {
        let ([a, b], cfg) = (mtp.acceptance.map(f64::from), ReplayConfig::new(1));
        MtpAlone { tokens: 1.0 + a + a * b, step_ms: cfg.step_ms(2) + 2.0 * cfg.draft_step_ms() }
    }

    fn tok_s(&self) -> f64 {
        self.tokens * 1e3 / self.step_ms
    }
}

/// Each drafter runs over the scenario's sequences in turn, as one engine slot serves its requests:
/// the index starts afresh with each prompt, what was learned of acceptance carries over.
fn bounded(seqs: &[Seq], k: usize, mtp: &SimulatedMtp) -> Result<Bounded, String> {
    let e = |e: sparkplug_spec::SpecError| e.to_string();
    let model = ReplayConfig { max_drafts: k, ..ReplayConfig::new(1) };
    // Beside MTP a step with lookup drafts also keeps the MTP block's KV rows.
    let beside: Vec<f64> = (0..=k).map(|n| model.step_ms(n) + if n > 0 { model.draft_step_ms() } else { 0.0 }).collect();
    let mut every_match = LookupDrafter::new(model.lookup, k).map_err(e)?;
    let mut gate = LookupDrafter::new(model.lookup, k).map_err(e)?.economic_over(&beside, MtpAlone::of(mtp).tok_s()).map_err(e)?;
    let hybrid = || HybridDrafter::new(HybridConfig { max_drafts: k, ..HybridConfig::default() }).map_err(e);
    let (mut alone, mut both) = (hybrid()?, hybrid()?);
    let mut b = Bounded { every_match: empty(), alone: HybridReport::default(), beside: HybridReport::default(), gate: empty() };
    for (i, s) in seqs.iter().enumerate() {
        let (prompt, cfg) = (&s.tokens[..s.prompt], ReplayConfig { prompt_tokens: s.prompt, ..model });
        for (d, into) in [(&mut every_match, &mut b.every_match), (&mut gate, &mut b.gate)] {
            d.begin(prompt);
            add(into, &replay_with(d, &s.tokens, &cfg).map_err(e)?);
        }
        let mtp = drafts_of(mtp, i);
        for (d, mtp, into) in [(&mut alone, None, &mut b.alone), (&mut both, Some(mtp), &mut b.beside)] {
            d.begin(prompt);
            replay_hybrid(d, &s.tokens, s.prompt, mtp, into).map_err(e)?;
        }
    }
    Ok(b)
}

/// The simulated drafts of sequence `i`: every sequence has its own, and every `--seed`.
fn drafts_of(mtp: &SimulatedMtp, i: usize) -> SimulatedMtp {
    SimulatedMtp { seed: (mtp.seed << 32) | i as u64, ..*mtp }
}

fn measure(mut seqs: Vec<Seq>, k: usize, mtp: &SimulatedMtp) -> Result<Totals, String> {
    let e = |e: sparkplug_spec::SpecError| e.to_string();
    seqs.retain(|s| s.tokens.len() > s.prompt && s.prompt > 0);
    let (device, full) = (bounded(&seqs, on_device(k), mtp)?, bounded(&seqs, k, mtp)?);
    let mut t = Totals { seqs: seqs.len(), prompt: 0, device, full, mtp: HybridReport::default(), hits: (0, 0, 0), mean_a: vec![], bytes: 0, tokens: 0 };
    let cfg = ReplayConfig { max_drafts: k, ..ReplayConfig::new(1) };
    let mut every_match = LookupDrafter::new(cfg.lookup, k).map_err(e)?;
    for (i, s) in seqs.iter().enumerate() {
        replay_mtp(&s.tokens, s.prompt, drafts_of(mtp, i), &StepCosts::default(), &mut t.mtp).map_err(e)?;
        every_match.begin(&s.tokens[..s.prompt]);
        t.mean_a.push(replay_with(&mut every_match, &s.tokens, &ReplayConfig { prompt_tokens: s.prompt, ..cfg }).map_err(e)?.mean_a());
        let (m, r, p) = next_token_hits(&s.tokens, s.prompt, cfg.lookup).map_err(e)?;
        t.hits = (t.hits.0 + m, t.hits.1 + r, t.hits.2 + p);
        t.prompt += s.prompt as u64;
        t.bytes += s.bytes as u64;
        t.tokens += s.tokens.len() as u64;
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

/// The scenarios: name, kind of text, and what a sequence is.
const SCENARIOS: [(&str, &str, &str); 17] = [
    ("file-rs", "code", "every `crates/**/*.rs` of at least 64 tokens, from its first quarter"),
    ("file-rs-dir", "code", "the same, with the other `.rs` files of its directory before it in the prompt (at most 48 KiB)"),
    ("edit-rs", "code", "every edit of a `.rs` file in the history, the file before it in the prompt, rewritten whole"),
    ("blocks-rs", "code", "every edit of a `.rs` file as search and replace blocks of its hunks (3 lines of context)"),
    ("chat-rename", "code", "a chunk of code with one identifier renamed"),
    ("chat-follow-up", "code", "a second turn that revises the first: its functions made public, with doc comments"),
    ("code-tests", "code", "a unit test for each function of a chunk of code, from a template"),
    ("json-table", "JSON", "every table of the documents (3 columns and 4 rows or more) as a JSON array of objects"),
    ("json-records", "JSON", "eight commits of `git log --numstat` as JSON records"),
    ("json-edits", "JSON", "every edit in the history as the arguments of an edit tool: hunks as escaped JSON strings"),
    ("chat-quote", "RAG", "an answer quoting four spans of the documents in its prompt, between sentences of others"),
    ("doc-summary", "RAG", "a document's own summary, from the rest of the document"),
    ("commit-message", "RAG", "the message of every commit (400 bytes or more), from its diff (at most 48 KiB)"),
    ("prose-md", "prose", "the running text of every `docs/**/*.md`, from its first quarter"),
    ("file-md", "prose", "every `docs/**/*.md` of at least 64 tokens whole, tables and code included, from its first quarter"),
    ("edit-md", "prose edited", "every edit of a `.md` file in the history, the file before it in the prompt, rewritten whole"),
    ("blocks-md", "prose edited", "every edit of a `.md` file as search and replace blocks of its hunks"),
];

fn build(name: &str, c: &Corpus, n: usize, tok: &mut Tok) -> Vec<Seq> {
    match name {
        "file-rs" => continuation(&c.rs, tok),
        "file-rs-dir" => continuation_in_dir(&c.rs, tok),
        "file-md" => continuation(&c.md, tok),
        "prose-md" => prose(&c.md, tok),
        "edit-rs" => rewrites(&c.edits, true, tok),
        "edit-md" => rewrites(&c.edits, false, tok),
        "blocks-rs" => blocks(&c.edits, true, tok),
        "blocks-md" => blocks(&c.edits, false, tok),
        "chat-quote" => quoting(&c.md, n, tok),
        "chat-rename" => renaming(&c.rs, n, tok),
        "chat-follow-up" => follow_up(&c.rs, n, tok),
        "code-tests" => tests_for(&c.rs, n, tok),
        "json-table" => json_tables(&c.md, tok),
        "json-records" => json_records(&c.commits, tok),
        "json-edits" => json_edits(&c.edits, tok),
        "doc-summary" => summaries(&c.md, tok),
        "commit-message" => messages(&c.commits, tok),
        _ => unreachable!(),
    }
}

/// `a` of `b` in percent.
fn pct(a: u64, b: u64) -> String {
    format!("{:.1} %", 100.0 * a as f64 / b.max(1) as f64)
}

/// The least and the largest of `v`.
fn range(v: impl Iterator<Item = f64> + Clone, digits: usize) -> String {
    let (lo, hi) = (v.clone().fold(f64::INFINITY, f64::min), v.fold(f64::NEG_INFINITY, f64::max));
    format!("{lo:.digits$} to {hi:.digits$}")
}

fn geomean(v: impl Iterator<Item = f64>) -> f64 {
    let (sum, n) = v.fold((0.0, 0), |(s, n), x| (s + x.ln(), n + 1));
    (sum / n.max(1) as f64).exp()
}

type Measured<'a> = Vec<(&'a str, &'a str, Totals)>;

/// What the text accepts of lookup drafts: at every match, then in the hybrid drafter's windows.
fn print_acceptance(measured: &Measured<'_>, tok: &str, k: usize) {
    println!("## Tokenizer `{tok}`: lookup drafts at every match [MEASURED-CPU-REPLAY]\n");
    println!("Tokens per step count the accepted drafts and the token the trunk adds.\n");
    println!("| kind | scenario | seqs | bytes per token | prompt tokens | emitted | next token: matched | right when matched | K ≤ {}: tokens per step | K ≤ {k}: tokens per step | p10 / p50 / p90 by sequence | coverage | accepted ÷ drafted |", on_device(k));
    println!("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|");
    for (name, kind, t) in measured {
        let f = &t.full.every_match;
        println!(
            "| {kind} | `{name}` | {} | {:.2} | {} | {} | {} | {} | {:.3} | {:.3} | {:.2} / {:.2} / {:.2} | {} | {:.3} |",
            t.seqs,
            t.bytes as f64 / t.tokens.max(1) as f64,
            t.prompt,
            f.emitted,
            pct(t.hits.0, t.hits.2),
            pct(t.hits.1, t.hits.0),
            t.device.every_match.mean_a(),
            f.mean_a(),
            quantile(&t.mean_a, 0.1),
            quantile(&t.mean_a, 0.5),
            quantile(&t.mean_a, 0.9),
            pct(f.draft_steps, f.steps),
            f.acceptance_rate(),
        );
    }
    println!("\n## Tokenizer `{tok}`: the hybrid drafter's windows, without MTP [MEASURED-CPU-REPLAY]\n");
    println!("Which windows it opens, and how deep, follows the step model's prices; what they accept is the text's.\n");
    let columns = |k| format!("K ≤ {k}: tokens per step | steps with drafts | drafts per window | accepted ÷ drafted");
    println!("| kind | scenario | {} | {} |", columns(on_device(k)), columns(k));
    println!("|---|---|{}", "---:|".repeat(8));
    for (name, kind, t) in measured {
        let side = |r: &HybridReport| {
            let drafts = r.lookup.drafted as f64 / r.lookup.steps.max(1) as f64;
            format!("{:.3} | {} | {drafts:.2} | {:.3}", r.tokens_per_step(), pct(r.lookup.steps, r.steps()), r.lookup.acceptance_rate())
        };
        println!("| {kind} | `{name}` | {} | {} |", side(&t.device.alone), side(&t.full.alone));
    }
}

/// The hybrid drafter beside the simulated MTP drafter.
fn print_estimates(measured: &Measured<'_>, tok: &str, k: usize, mtp: &MtpAlone) {
    let (alone, cfg) = (mtp.tok_s(), ReplayConfig::new(1));
    println!("\n## Tokenizer `{tok}`: the hybrid drafter beside a simulated MTP drafter [ESTIMATE]\n");
    println!("Δ is against the MTP drafter alone over the same draws: {alone:.1} tok/s but for their luck. \"Gate\" is the drafter before it, `LookupDrafter::economic_over`, in an engine that makes no MTP drafts on demand; \"every match\" drafts whenever there is one. Both take the MTP drafter at its mean.\n");
    let columns = |k| format!("K ≤ {k}: lookup steps | tokens per lookup step | tokens per step | tok/s | Δ | gate, tok/s");
    println!("| kind | scenario | MTP alone, tok/s | {} | {} | every match, tok/s |", columns(on_device(k)), columns(k));
    println!("|---|---|{}", "---:|".repeat(14));
    // A step that resumes MTP: no drafts, and the two draft steps for the next one.
    let (upkeep, resume_ms) = (cfg.draft_step_ms(), cfg.step_ms(0) + 2.0 * cfg.draft_step_ms());
    let gate = |b: &Bounded| b.gate.blended_tok_s_without_on_demand(mtp.step_ms, mtp.tokens, upkeep, resume_ms);
    for (name, kind, t) in measured {
        let side = |b: &Bounded| {
            let r = &b.beside;
            let (share, rate) = (pct(r.lookup.steps, r.steps()), r.tok_s());
            let delta = 100.0 * (rate / t.mtp.tok_s() - 1.0);
            format!("{share} | {:.2} | {:.3} | {rate:.1} | {delta:+.1} % | {:.1}", r.lookup.tokens_per_step(), r.tokens_per_step(), gate(b))
        };
        let every = t.full.every_match.blended_tok_s_without_on_demand(mtp.step_ms, mtp.tokens, upkeep, resume_ms);
        println!("| {kind} | `{name}` | {:.1} | {} | {} | {every:.1} |", t.mtp.tok_s(), side(&t.device), side(&t.full));
    }
    println!("\n## Tokenizer `{tok}`: by kind of text\n");
    let measure = |k| format!("K ≤ {k}: tokens per step at every match [MEASURED-CPU-REPLAY] | with MTP, tokens per step [ESTIMATE] | tok/s [ESTIMATE]");
    println!("| kind | scenarios | {} | {} |", measure(on_device(k)), measure(k));
    println!("|---|---:|{}", "---:|".repeat(6));
    let mut kinds: Vec<&str> = measured.iter().map(|m| m.1).collect();
    kinds.dedup();
    for kind in kinds {
        let of: Vec<&Totals> = measured.iter().filter(|m| m.1 == kind).map(|m| &m.2).collect();
        let side = |pick: fn(&Totals) -> &Bounded| {
            let b = of.iter().map(|t| pick(t));
            let (steps, both, rate) = (b.clone().map(|b| b.every_match.mean_a()), b.clone().map(|b| b.beside.tokens_per_step()), b.map(|b| b.beside.tok_s()));
            format!("{} | {} | {}", range(steps, 2), range(both, 2), range(rate, 1))
        };
        println!("| {kind} | {} | {} | {} |", of.len(), side(|t| &t.device), side(|t| &t.full));
    }
    let mean = |f: &dyn Fn(&Totals) -> f64| geomean(measured.iter().map(|m| f(&m.2)));
    println!(
        "\nGeometric mean over the {} scenarios, tok/s [ESTIMATE]: K ≤ {} {:.1} (gate {:.1}), K ≤ {k} {:.1} (gate {:.1}), MTP alone {:.1}.",
        measured.len(),
        on_device(k),
        mean(&|t| t.device.beside.tok_s()),
        mean(&|t| gate(&t.device)),
        mean(&|t| t.full.beside.tok_s()),
        mean(&|t| gate(&t.full)),
        mean(&|t| t.mtp.tok_s()),
    );
}

fn print_depths(measured: &Measured<'_>, tok: &str, k: usize) {
    println!("\n## Tokenizer `{tok}`: acceptance by depth and by match length, at every match, K ≤ {k} [MEASURED-CPU-REPLAY]\n");
    let depths: Vec<String> = (1..=k).map(|d| format!("depth {d}")).collect();
    println!("| scenario | {} | match 2 | 3–4 | 5–8 | 9–16 | 17–32 | 33+ |", depths.join(" | "));
    println!("|---|{}---:|---:|---:|---:|---:|---:|", "---:|".repeat(k));
    for (name, _, t) in measured {
        let f = &t.full.every_match;
        let by_depth: Vec<String> = (0..k)
            .map(|d| if f.drafted_by_depth[d] > 0 { format!("{:.2}", f.accepted_by_depth[d] as f64 / f.drafted_by_depth[d] as f64) } else { "–".into() })
            .collect();
        // The smallest order is 2: no match is shorter.
        let by_len: Vec<String> =
            f.by_match_len[1..].iter().map(|&(acc, ver)| if ver > 0 { format!("{:.2} ({ver})", acc as f64 / ver as f64) } else { "–".into() }).collect();
        println!("| `{name}` | {} | {} |", by_depth.join(" | "), by_len.join(" | "));
    }
    println!();
}

fn tokenizers(tekken: Option<&str>) -> Result<Vec<Tok>, String> {
    let bpe = |name, json: &[u8]| -> Result<Tok, String> {
        let tab = TokTab::from_tekken_json(json).map_err(|e| e.to_string())?;
        Ok(Tok::Bpe { name, tekken: Tekken::from_toktab(tab).map_err(|e| e.to_string())? })
    };
    Ok(match tekken {
        Some(path) => vec![bpe("tekken", &std::fs::read(path).map_err(|e| format!("{path}: {e}"))?)?],
        None => vec![
            Tok::Pieces { split: fancy_regex::Regex::new(TEKKEN_PATTERN).map_err(|e| e.to_string())?, ids: HashMap::new() },
            bpe("tiny", sparkplug_format::fixture::tekken_json().as_bytes())?,
        ],
    })
}

fn run(a: &Args) -> Result<(), String> {
    let scenarios: Vec<_> = SCENARIOS.iter().filter(|(n, ..)| a.only.as_deref().is_none_or(|o| o == *n)).collect();
    if scenarios.is_empty() {
        return Err(format!("--only takes one of {}", SCENARIOS.map(|s| s.0).join(", ")));
    }
    let mut toks = tokenizers(a.tekken.as_deref())?;
    let corpus = load(&a.rev)?;
    let bytes = |fs: &[File]| fs.iter().map(|f| f.text.len()).sum::<usize>();
    println!(
        "Corpus: revision `{}`, {} `.rs` files ({} bytes), {} `.md` files ({} bytes), {} edits of such files in its {} non-merge commits.\n",
        corpus.rev,
        corpus.rs.len(),
        bytes(&corpus.rs),
        corpus.md.len(),
        bytes(&corpus.md),
        corpus.edits.len(),
        corpus.commits.len(),
    );
    let (lookup, model, alone) = (LookupConfig::default(), ReplayConfig::new(1), MtpAlone::of(&a.mtp));
    println!(
        "Lookup index of {} tokens, orders {:?}. Step model [ESTIMATE]: {:.2} ms at K = 0, {:.2} ms at K = {K_DEVICE}, {:.2} ms at K = {}, and {:.2} ms for an MTP draft or the MTP block's upkeep. MTP drafter simulated at {:.1} % and {:.1} %: alone {:.3} tokens per {:.2} ms step, {:.1} tok/s [ESTIMATE].\n",
        lookup.capacity,
        lookup.orders,
        model.step_ms(0),
        model.step_ms(K_DEVICE),
        model.step_ms(a.k),
        a.k,
        model.draft_step_ms(),
        100.0 * a.mtp.acceptance[0],
        100.0 * a.mtp.acceptance[1],
        alone.tokens,
        alone.step_ms,
        alone.tok_s(),
    );
    for tok in &mut toks {
        let mut measured = vec![];
        for (name, kind, _) in &scenarios {
            measured.push((*name, *kind, measure(build(name, &corpus, a.conversations, tok), a.k, &a.mtp)?));
        }
        print_acceptance(&measured, tok.name(), a.k);
        print_estimates(&measured, tok.name(), a.k, &alone);
        print_depths(&measured, tok.name(), a.k);
    }
    println!("Scenarios:\n");
    for (name, kind, what) in scenarios {
        println!("- `{name}` ({kind}): {what}");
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
