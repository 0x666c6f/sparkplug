//! Text that the model itself wrote, as benches and quality runs left it (docs/V2_LOOKUP_ACCEPTANCE.md
//! §2.4): files of JSON or of JSON lines. Every object in them that has one of these members is a text:
//!
//! - `reasoning_content` and `raw_response`: a task of a quality run, the thinking and the answer.
//!   `verifier_type` says what kind of task it is;
//! - `texts`: what a pass answered to a set of prompts, text `i` to `s{i mod 8}.txt` of `--prompts`;
//! - `content` or `output`: an answer, of the kind the command line gives the file.
//!
//! Where nobody kept the prompt, the first token stands for it. Lookup finds less there than it does
//! behind a question, so what is counted is a lower bound.
//!
//! An answer to a question that another file has answered before it is one that a client could have
//! predicted ([`Texts::twice`]). `task_id` and `idx` say which question it is.
use std::collections::HashMap;

use sparkplug_spec::json::Json;

use super::{predicted, seq, Scenario, Seq, Tok};

/// The scenarios: name, kind of text, and what a sequence is.
pub const SCENARIOS: [(&str, &str, &str); 8] = [
    ("think-code", "code", "thinking and answer of a task that is checked by running code"),
    ("answer-code", "code", "an answer, without its question"),
    ("think-prose", "prose", "the thinking of the tasks that are neither code nor numbers"),
    ("long-prompt", "prose", "what comes first behind a long prompt"),
    ("answer-prose", "prose", "an answer, without its question"),
    ("answer-json", "JSON", "the answer to such a task, with the thinking before it"),
    ("think-math", "math", "thinking and answer of a task that asks for numbers"),
    ("answer-math", "math", "an answer, without its question"),
];

/// A text, and what is known to have come before it.
#[derive(Clone)]
pub struct Text {
    scenario: &'static str,
    before: String,
    said: String,
}

/// What was read, and what of it was left out.
#[derive(Default)]
pub struct Texts {
    pub of: Vec<Text>,
    pub looping: usize,
    pub again: usize,
    /// Answers to questions that had been answered in an earlier file, with the scenario of
    /// [`PREDICTED`](super::PREDICTED) and what was answered there, alike or not.
    twice: Vec<(&'static str, Text, String)>,
}

/// An answer to a question: which one, and what is known to have come before the answer.
struct Answer {
    scenario: &'static str,
    question: String,
    text: Text,
}

/// The texts of `files`, each `PATH` or `KIND=PATH`.
pub fn read(files: &[String], prompts: Option<&str>) -> Result<Texts, String> {
    let file = |path: &str| std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"));
    let mut out = Texts::default();
    let mut answered = HashMap::new();
    for arg in files {
        let (kind, path) = match arg.split_once('=') {
            Some((kind, path)) => (SCENARIOS.iter().find(|s| s.1 == kind).ok_or(format!("{kind}: a kind of text is code, prose, JSON or math"))?.1, path),
            None => ("prose", arg.as_str()),
        };
        let text = file(path)?;
        let values = Json::parse(&text).map(|v| vec![v]).or_else(|whole| {
            let lines: Result<Vec<Json>, _> = text.lines().filter(|l| !l.trim().is_empty()).map(Json::parse).collect();
            lines.map_err(|_| format!("{path}: {whole}"))
        })?;
        let (mut found, mut answers) = (vec![], vec![]);
        for v in &values {
            collect(v, kind, &mut found, &mut answers);
        }
        for Answer { scenario, question, text } in answers.into_iter().filter(|a| !ends_in_a_loop(&a.text.said)) {
            if let Some(before) = answered.insert((scenario, question), text.said.clone()) {
                out.twice.push((scenario, text, before));
            }
        }
        for (mut t, prompt) in found {
            if let (Some(i), Some(dir)) = (prompt, prompts) {
                t.before = file(&format!("{dir}/s{}.txt", i % 8))?;
            }
            out.add(t);
        }
    }
    Ok(out)
}

impl Texts {
    fn add(&mut self, t: Text) {
        // A greedy model answers a prompt it had before the same way for as long as nothing differs.
        let common = |a: &str, b: &str| a.bytes().zip(b.bytes()).take_while(|(a, b)| a == b).count();
        let again = |k: &&Text| k.scenario == t.scenario && 4 * common(&k.said, &t.said) >= k.said.len().min(t.said.len());
        if ends_in_a_loop(&t.said) {
            self.looping += 1;
        } else if self.of.iter().find(again).is_some() {
            self.again += 1;
        } else if !t.said.is_empty() {
            self.of.push(t);
        }
    }

    pub fn scenarios(&self, tok: &mut Tok) -> Vec<Scenario> {
        let of = |&(name, kind, _): &(&'static str, &'static str, &str)| {
            let texts = self.of.iter().filter(|t| t.scenario == name);
            let mut seqs: Vec<_> = texts.map(|t| seq(tok, &t.before, &t.said)).collect();
            seqs.iter_mut().for_each(|q| q.prompt = q.prompt.max(1));
            Scenario { name, kind, seqs }
        };
        SCENARIOS.iter().map(of).collect()
    }

    /// The answers of a scenario that were given before, each with the earlier one as its prediction. A
    /// line that has nothing to do with it stands for a question that nobody kept.
    pub fn twice(&self, scenario: &str, tok: &mut Tok) -> Vec<Seq> {
        const NOT_KEPT: &str = "[INST] Nobody kept this question, nor what the model thought about it before it gave the answer. [/INST]";
        let of = self.twice.iter().filter(|(name, ..)| *name == scenario);
        of.map(|(_, t, before)| predicted(tok, if t.before.is_empty() { NOT_KEPT } else { &t.before }, &t.said, before)).collect()
    }
}

/// Whether a text ends as a model does that repeats itself without an end: the last 200 bytes are the
/// ones before them again, 200 back at most. Lookup would be right about all of it.
fn ends_in_a_loop(text: &str) -> bool {
    const TAIL: usize = 200;
    let b = text.as_bytes();
    b.len() >= 2 * TAIL && (1..=TAIL).any(|period| b[b.len() - TAIL..] == b[b.len() - TAIL - period..b.len() - period])
}

/// The texts of a value, for each the number of its prompt, and the answers to questions with a name.
fn collect(v: &Json, kind: &'static str, out: &mut Vec<(Text, Option<usize>)>, answers: &mut Vec<Answer>) {
    let member = |name| v.get(name).and_then(Json::str).filter(|t| !t.is_empty());
    let mut add = |scenario, before: &str, said: String, prompt| out.push((Text { scenario, before: before.into(), said }, prompt));
    let mut answer = |scenario, question: Option<String>, before: &str, said: &str| {
        if let Some(question) = question.filter(|_| !said.is_empty()) {
            answers.push(Answer { scenario, question, text: Text { scenario, before: before.into(), said: said.into() } });
        }
    };
    match v {
        Json::Array(items) => items.iter().for_each(|i| collect(i, kind, out, answers)),
        Json::Object(members) => {
            if let Some(thinking) = member("reasoning_content") {
                let said = member("raw_response").unwrap_or("");
                answer("again-task", member("task_id").map(String::from), thinking, said);
                match member("verifier_type") {
                    Some("python-exec") => add("think-code", "", format!("{thinking}{said}"), None),
                    Some("json-numeric") => add("think-math", "", format!("{thinking}{said}"), None),
                    _ => {
                        add("think-prose", "", thinking.into(), None);
                        add("answer-json", thinking, said.into(), None);
                    }
                }
            } else if let Some(texts) = v.get("texts").and_then(Json::array) {
                for (i, t) in texts.iter().enumerate() {
                    add("long-prompt", "", t.str().unwrap_or("").into(), Some(i));
                }
            } else if let Some(said) = member("content").or(member("output")) {
                let name = SCENARIOS.iter().find(|s| s.1 == kind && s.0.starts_with("answer-")).expect("every kind has its answers").0;
                if kind == "math" {
                    answer("again-math", v.get("idx").and_then(Json::number).map(|i| i.to_string()), "", said);
                }
                add(name, "", said.into(), None);
            } else {
                members.iter().for_each(|(_, m)| collect(m, kind, out, answers));
            }
        }
        _ => {}
    }
}
