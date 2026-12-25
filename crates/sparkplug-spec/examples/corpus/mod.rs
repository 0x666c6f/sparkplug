//! The corpus of the replays (docs/V2_LOOKUP_ACCEPTANCE.md §2): the repository's own text at a git
//! revision — the files of `crates/**/*.rs` and `docs/**/*.md` and the history of their edits —
//! made into prompts and the answers a model would give to them, in the vocabulary of a tokenizer.
//! Or, in its place, what the model itself wrote ([`texts`]). Each example uses its part of it.
#![allow(dead_code)]
use std::collections::HashMap;
use std::process::{Command, ExitCode};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

use sparkplug_core::tokenizer::Tokenizer;
use sparkplug_format::tekken::TEKKEN_PATTERN;
use sparkplug_format::{Tekken, TokTab};
use sparkplug_spec::replay::Request;
use sparkplug_spec::rng::SplitMix64;
use sparkplug_spec::TokenId;

pub mod texts;
use texts::Texts;

/// The most text a prompt takes from a directory or a diff.
const CONTEXT_BYTES: usize = 48 << 10;

fn git(args: &[&str]) -> Result<Vec<u8>, String> {
    // How far git abbreviates the hashes in a diff goes by the size of the repository, which grows.
    let out = Command::new("git").args(["-c", "core.abbrev=7"]).args(args).output().map_err(|e| format!("git: {e}"))?;
    if !out.status.success() {
        return Err(format!("git {}: {}", args.join(" "), String::from_utf8_lossy(&out.stderr).trim()));
    }
    Ok(out.stdout)
}

fn git_text(args: &[&str]) -> Result<String, String> {
    String::from_utf8(git(args)?).map_err(|_| format!("git {}: not UTF-8", args.join(" ")))
}

/// A file of the corpus.
pub struct File {
    pub path: String,
    pub text: String,
}

/// An edit of the history: a file before and after a commit.
pub struct Edit {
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
pub struct Commit {
    hash: String,
    /// Subject and body, without trailers.
    message: String,
    diff: String,
    /// `(lines added, lines deleted, path)`.
    files: Vec<(u64, u64, String)>,
}

pub struct Corpus {
    pub rev: String,
    pub rs: Vec<File>,
    pub md: Vec<File>,
    pub edits: Vec<Edit>,
    pub commits: Vec<Commit>,
}

/// Whether a line of a commit message is a trailer such as `Signed-off-by: …`.
fn names_a_person(line: &str) -> bool {
    line.split_once(": ").is_some_and(|(key, _)| !key.contains(' ') && key.to_ascii_lowercase().ends_with("-by"))
}

fn commit(hash: &str) -> Result<Commit, String> {
    let show = |args: &[&str]| git(&[&["show", "--no-color"], args, &[hash]].concat()).map(|b| String::from_utf8_lossy(&b).into_owned());
    let message = show(&["-s", "--format=%B"])?;
    let message: Vec<&str> = message.lines().filter(|l| !names_a_person(l)).collect();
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

pub enum Tok {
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
    pub fn name(&self) -> &'static str {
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
pub struct Seq {
    pub tokens: Vec<TokenId>,
    pub prompt: usize,
    /// Bytes of the text the tokens encode.
    pub bytes: usize,
    /// What a client may have expected the answer to be, where it has something to go by.
    pub prediction: Vec<TokenId>,
}

fn seq(tok: &mut Tok, prompt: &str, answer: &str) -> Seq {
    let mut tokens = tok.encode(prompt);
    let prompt_tokens = tokens.len();
    tokens.extend(tok.encode(answer));
    Seq { tokens, prompt: prompt_tokens, bytes: prompt.len() + answer.len(), prediction: vec![] }
}

/// [`seq`] with the answer the client expects.
fn predicted(tok: &mut Tok, prompt: &str, answer: &str, prediction: &str) -> Seq {
    Seq { prediction: tok.encode(prediction), ..seq(tok, prompt, answer) }
}

impl Seq {
    /// Its tokens to where it has emitted `budget` of them.
    pub fn cut(&self, budget: usize) -> &[TokenId] {
        &self.tokens[..self.tokens.len().min(self.prompt.saturating_add(budget))]
    }
}

/// Each file after its first quarter, from that quarter: what a model writing the file emits.
fn continuation(files: &[File], tok: &mut Tok) -> Vec<Seq> {
    files
        .iter()
        .filter_map(|f| {
            let tokens = tok.encode(&f.text);
            (tokens.len() >= 64).then(|| Seq { prompt: (tokens.len() / 4).max(16), tokens, bytes: f.text.len(), prediction: vec![] })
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
            Some(Seq { tokens, prompt, bytes: context.len() + text.len(), prediction: vec![] })
        })
        .collect()
}

/// Each edit of the history as a rewrite of the whole file, with the file before it in the
/// prompt and the commit's subject as the instruction. The client expects the file as it was.
fn rewrites(edits: &[Edit], rs: bool, tok: &mut Tok) -> Vec<Seq> {
    edits
        .iter()
        .filter(|e| e.path.ends_with(".rs") == rs)
        .map(|e| predicted(tok, &format!("[INST] {}:\n\n{}\n\n{} [/INST]", e.path, e.old, e.subject), &e.new, &e.old))
        .collect()
}

/// [`rewrites`] without the file in the prompt: a text that is generated again, whose last version only
/// the client has.
fn regenerated(edits: &[Edit], rs: bool, tok: &mut Tok) -> Vec<Seq> {
    edits
        .iter()
        .filter(|e| e.path.ends_with(".rs") == rs)
        .map(|e| predicted(tok, &format!("[INST] Write {} for a repository of which you know the rest. {} [/INST]", e.path, e.subject), &e.new, &e.old))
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
        out.push(predicted(tok, &prompt, &answer, &code));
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
            predicted(tok, &prompt, &format!("Done:\n\n```rust\n{revised}```\n"), &code)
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

/// The scenarios: name, kind of text, and what a sequence is.
pub const SCENARIOS: [(&str, &str, &str); 17] = [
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

/// The scenarios in which a client may know most of the answer beforehand: name, kind of text, and what it
/// goes by.
pub const PREDICTED: [(&str, &str, &str); 8] = [
    ("edit-rs", "code", "a `.rs` file rewritten whole: the file before, which is in the prompt too"),
    ("edit-md", "prose edited", "a `.md` file rewritten whole, likewise"),
    ("chat-rename", "code", "a chunk of code with one identifier renamed: the chunk, which is in the prompt too"),
    ("chat-follow-up", "code", "a second turn that revises the first: the code of the first"),
    ("again-rs", "code", "a `.rs` file generated again: its last version, which the prompt does not have"),
    ("again-md", "prose edited", "a `.md` file generated again, likewise"),
    ("again-task", "JSON", "a task of a quality run: what the model answered in an earlier run"),
    ("again-math", "math", "a question of GSM8K, likewise"),
];

fn build(name: &str, c: &Corpus, n: usize, tok: &mut Tok) -> Vec<Seq> {
    match name {
        "file-rs" => continuation(&c.rs, tok),
        "file-rs-dir" => continuation_in_dir(&c.rs, tok),
        "file-md" => continuation(&c.md, tok),
        "prose-md" => prose(&c.md, tok),
        "edit-rs" => rewrites(&c.edits, true, tok),
        "edit-md" => rewrites(&c.edits, false, tok),
        "again-rs" => regenerated(&c.edits, true, tok),
        "again-md" => regenerated(&c.edits, false, tok),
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

/// The sequences of one scenario.
pub struct Scenario {
    pub name: &'static str,
    pub kind: &'static str,
    pub seqs: Vec<Seq>,
}

impl Scenario {
    pub fn tokens(&self) -> usize {
        self.seqs.iter().map(|q| q.tokens.len()).sum()
    }
}

/// What is replayed: `--rev REV` of the repository, or the texts of `--text`.
pub enum Source {
    Repository(Corpus),
    Written(Texts),
}

impl Source {
    /// Every scenario in the vocabulary of `tok`, without the sequences that lack a prompt or an
    /// answer, and the scenarios that have none left. `n` is the number of conversations made for the
    /// `chat` scenarios.
    pub fn scenarios(&self, n: usize, tok: &mut Tok) -> Vec<Scenario> {
        let mut all = match self {
            Source::Repository(c) => SCENARIOS.iter().map(|&(name, kind, _)| Scenario { name, kind, seqs: build(name, c, n, tok) }).collect(),
            Source::Written(texts) => texts.scenarios(tok),
        };
        for s in &mut all {
            s.seqs.retain(|q| q.prompt > 0 && q.prompt < q.tokens.len());
        }
        all.retain(|s| !s.seqs.is_empty());
        all
    }

    /// Those of [`PREDICTED`] that it has, every sequence with a prediction.
    pub fn predicted(&self, n: usize, tok: &mut Tok) -> Vec<Scenario> {
        let of = |&(name, kind, _): &(&'static str, &'static str, &str)| {
            let seqs = match self {
                Source::Repository(_) if matches!(name, "again-task" | "again-math") => vec![],
                Source::Repository(c) => build(name, c, n, tok),
                Source::Written(texts) => texts.twice(name, tok),
            };
            Scenario { name, kind, seqs }
        };
        let mut all: Vec<Scenario> = PREDICTED.iter().map(of).collect();
        all.iter_mut().for_each(|s| s.seqs.retain(|q| q.prompt < q.tokens.len() && !q.prediction.is_empty()));
        all.retain(|s| !s.seqs.is_empty());
        all
    }

    /// What a sequence of a scenario is.
    pub fn what(&self, scenario: &str) -> &'static str {
        let of: &[(&str, &str, &'static str)] = if matches!(self, Source::Repository(_)) { &SCENARIOS } else { &texts::SCENARIOS };
        of.iter().find(|s| s.0 == scenario).map_or("", |s| s.2)
    }
}

impl std::fmt::Display for Source {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Source::Repository(c) => {
                let bytes = |fs: &[File]| fs.iter().map(|f| f.text.len()).sum::<usize>();
                let (rs, md, edits, commits) = (c.rs.len(), c.md.len(), c.edits.len(), c.commits.len());
                write!(f, "revision `{}`, {rs} `.rs` files ({} bytes), {md} `.md` files ({} bytes), ", c.rev, bytes(&c.rs), bytes(&c.md))?;
                write!(f, "{edits} edits of such files in its {commits} non-merge commits")
            }
            Source::Written(t) => {
                write!(f, "{} texts the model wrote; left out: {} that end in a loop, {} that start as another does", t.of.len(), t.looping, t.again)
            }
        }
    }
}

/// What every example takes from its command line.
pub struct Input {
    rev: String,
    texts: Vec<String>,
    prompts: Option<String>,
    tekken: Option<String>,
    pub threads: usize,
}

impl Default for Input {
    fn default() -> Self {
        Input { rev: "HEAD".into(), texts: vec![], prompts: None, tekken: None, threads: 8 }
    }
}

impl Input {
    pub const USAGE: &str = "[--rev REV | --text [KIND=]PATH ... [--prompts DIR]] [--tekken PATH] [--threads N]";

    /// Whether `flag` is one of these; then `value` is taken for it.
    pub fn take(&mut self, flag: &str, value: &mut dyn FnMut() -> Result<String, String>) -> Result<bool, String> {
        match flag {
            "--rev" => self.rev = value()?,
            "--text" => self.texts.push(value()?),
            "--prompts" => self.prompts = Some(value()?),
            "--tekken" => self.tekken = Some(value()?),
            "--threads" => self.threads = value()?.parse().map_err(|_| "--threads takes a number")?,
            _ => return Ok(false),
        }
        Ok(true)
    }

    pub fn load(&self) -> Result<(Vec<Tok>, Source), String> {
        let source =
            if self.texts.is_empty() { Source::Repository(load(&self.rev)?) } else { Source::Written(texts::read(&self.texts, self.prompts.as_deref())?) };
        Ok((tokenizers(self.tekken.as_deref())?, source))
    }
}

/// What the steps of a replay on the engine take: its own table, or another.
#[cfg(feature = "engine")]
#[derive(Default)]
pub struct Costs {
    pub of: sparkplug_core::engine::StepCosts,
}

#[cfg(feature = "engine")]
impl Costs {
    pub const USAGE: &str = "[--line | --step-costs FILE]";

    /// Whether `flag` is one of these; then `value` is taken for it, if it has one.
    pub fn take(&mut self, flag: &str, value: &mut dyn FnMut() -> Result<String, String>) -> Result<bool, String> {
        self.of = match flag {
            "--line" => sparkplug_core::engine::CostLine::default().costs()?,
            "--step-costs" => {
                let path = value()?;
                let file = std::fs::read_to_string(&path).map_err(|e| format!("{path}: {e}"))?;
                sparkplug_spec::engine::step_costs(&file).map_err(|e| format!("{path}: {e}"))?
            }
            _ => return Ok(false),
        };
        Ok(true)
    }
}

/// `f` of every one of `of` on `threads` threads, those of the most `work` first, in their order.
pub fn each<T: Sync, R: Send>(of: &[T], threads: usize, work: impl Fn(&T) -> usize, f: impl Fn(&T) -> R + Sync) -> Vec<R> {
    let mut largest_first: Vec<usize> = (0..of.len()).collect();
    largest_first.sort_by_key(|&i| std::cmp::Reverse(work(&of[i])));
    let next = AtomicUsize::new(0);
    let done: Vec<Mutex<Option<R>>> = of.iter().map(|_| Mutex::new(None)).collect();
    std::thread::scope(|sc| {
        for _ in 0..threads.max(1) {
            sc.spawn(|| {
                while let Some(&i) = largest_first.get(next.fetch_add(1, Ordering::Relaxed)) {
                    let r = f(&of[i]);
                    *done[i].lock().expect("no thread panicked with it") = Some(r);
                }
            });
        }
    });
    done.into_iter().map(|r| r.into_inner().expect("as above").expect("each of them ran")).collect()
}

/// The requests of a batch: one of every scenario of `of` in turn, at least `n` of them, cut where they
/// have emitted `budget` tokens.
pub fn traffic<'a>(of: &[&'a Scenario], n: usize, budget: usize) -> Vec<Request<'a>> {
    let mut out = vec![];
    for i in 0.. {
        if out.len() >= n || of.is_empty() {
            break;
        }
        for s in of {
            // A stride that shares no factor with the number of sequences goes through all of them.
            let q = &s.seqs[i * 7_919 % s.seqs.len()];
            out.push(Request::new(q.cut(budget), q.prompt));
        }
    }
    out
}

/// The heading of a table and its rule: the first column is text, the others are numbers.
pub fn table(title: &str, columns: &[&str]) {
    println!("\n## {title}\n\n| {} |", columns.join(" | "));
    println!("|---|{}", "---:|".repeat(columns.len() - 1));
}

pub fn geomean(v: impl IntoIterator<Item = f64>) -> f64 {
    let (sum, n) = v.into_iter().fold((0.0, 0), |(s, n), x| (s + x.ln(), n + 1));
    (sum / n.max(1) as f64).exp()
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

#[cfg(not(feature = "engine"))]
pub fn run(_: impl Iterator<Item = String>) -> Result<(), String> {
    Err("the engine picks the windows: run it with `--features engine`".into())
}

pub fn finish(result: Result<(), String>) -> ExitCode {
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("{e}");
            ExitCode::FAILURE
        }
    }
}
