//! Chats in the formats of Muse-Glimmer and Qwen4, from an artifact to the engine and back: the tokens of
//! a request, the message that an answer's tokens are, and what the released models' own code makes of both
//! (`tests/data/chat/generate.py`).
#![allow(dead_code)]

use std::path::{Path, PathBuf};
use std::sync::Arc;

use serde_json::{json, Value};
use sparkplug_core::engine::{finish_reason, FinishReason, GenerateRequest};
use sparkplug_core::ids::{Position, RecipeId, TokenId};
use sparkplug_core::tokenizer::Tokenizer;
use sparkplug_core::weights::{MetaKind, WeightStore};
use sparkplug_core::StatePool;
use sparkplug_format::chat::json::Json;
use sparkplug_format::chat::{ChatError, ChatFormat, Request};
use sparkplug_format::convert::qwen4::NgramHash;
use sparkplug_format::convert::safetensors::{self, Checkpoint};
use sparkplug_format::convert::{convert, ConvertOptions};
use sparkplug_format::{MemStore, Tekken};

use crate::common::dense::same_bits;
use crate::common::slots::{apart, Seen, Slots};

/// The directory of a released model's files in the Hugging Face cache, if it has them. (No weights.)
pub fn release(format: ChatFormat) -> Option<PathBuf> {
    let (repo, tokenizer) = match format {
        ChatFormat::MuseGlimmer => ("meta-models--Muse-Glimmer-1.5-30B", "tokenizer.json"),
        ChatFormat::Qwen4 => ("Qwen--Qwen4-35B-A3B", "tokenizer-compat/tokenizer.json"),
    };
    let cache = std::env::var_os("HF_HUB_CACHE").map(PathBuf::from);
    let cache = cache.or_else(|| Some(Path::new(&std::env::var_os("HOME")?).join(".cache/huggingface/hub")))?;
    let snapshots = std::fs::read_dir(cache.join(format!("models--{repo}/snapshots"))).ok();
    let found = snapshots.and_then(|dirs| dirs.filter_map(|e| Some(e.ok()?.path())).find(|dir| dir.join(tokenizer).exists()));
    match &found {
        Some(dir) => eprintln!("read: {}", dir.display()),
        None => eprintln!("skipped: no {repo} in the Hugging Face cache"),
    }
    found
}

/// What a chat needs to know of a model, all of it from its artifact.
pub struct Speaker {
    pub format: ChatFormat,
    pub tokenizer: Tekken,
    /// The tokens that end a turn or a text. The engine stops at the first by itself; whoever serves a chat
    /// gives it the others.
    pub ends: Vec<TokenId>,
}

/// A message of the assistant.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Said {
    pub reasoning: String,
    pub content: String,
    pub calls: Vec<(String, Json)>,
}

/// A conversation, and what the release of one of the models makes of it.
pub struct Conversation {
    pub name: String,
    pub request: Json,
    release: Json,
}

/// A prompt, and the tokens that the assistant's message is after it. The last ends the turn.
#[derive(Debug, Clone, PartialEq)]
pub struct Turn {
    pub prompt: Vec<TokenId>,
    pub answer: Vec<TokenId>,
}

/// The two tokenizers of the goldens.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Which {
    Mini,
    Released,
}

fn list<'a>(v: &'a Json, key: &str) -> &'a [Json] {
    match v.get(key) {
        Some(Json::List(l)) => l,
        other => panic!("`{key}` is {other:?}"),
    }
}

/// The conversations with what the release of `format`'s model makes of them. `SPARKPLUG_CHATS` names
/// another file that the script wrote, with more of them.
pub fn conversations(format: ChatFormat) -> Vec<Conversation> {
    let file = std::env::var_os("SPARKPLUG_CHATS").map(PathBuf::from);
    let file = file.unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/chat/conversations.json"));
    let doc = Json::parse(&std::fs::read_to_string(file).unwrap()).unwrap();
    let kind = if format == ChatFormat::Qwen4 { "qwen4" } else { "muse" };
    let of = |c: &Json| {
        let get = |key: &str| c.get(key).unwrap().clone();
        Conversation { name: format!("{kind}, {}", get("name").text()), request: get("request"), release: get(kind) }
    };
    list(&doc, "conversations").iter().map(of).collect()
}

/// The number of ids and a hash of them, FNV-1a, as the script writes them.
fn fold(ids: &[TokenId]) -> Json {
    let h = ids.iter().flat_map(|i| i.to_le_bytes()).fold(0xcbf2_9ce4_8422_2325u64, |h, b| (h ^ b as u64).wrapping_mul(0x100_0000_01b3));
    Json::List(vec![Json::Int(ids.len().to_string()), Json::Str(format!("{h:016x}"))])
}

impl Conversation {
    /// The message that the release's own parser reads in the answer of turn `n`.
    pub fn read(&self, n: usize) -> Said {
        said(&list(&self.release, "turns")[n])
    }
}

fn place(turn: &Json) -> usize {
    turn.get("at").unwrap().text().parse().unwrap()
}

fn said(turn: &Json) -> Said {
    let read = turn.get("read").unwrap();
    let calls = list(read, "calls").iter().map(|c| match c {
        Json::List(c) => (c[0].text(), c[1].clone()),
        _ => panic!("{c:?}"),
    });
    Said { reasoning: read.get("reasoning").unwrap().text(), content: read.get("content").unwrap().text(), calls: calls.collect() }
}

impl Speaker {
    pub fn of(store: &dyn WeightStore) -> Speaker {
        let p: Value = serde_json::from_slice(store.metadata(MetaKind::Params).unwrap()).unwrap();
        let ends = p["eos_token_ids"].as_array().unwrap().iter().map(|t| t.as_u64().unwrap() as TokenId).collect();
        Speaker { format: ChatFormat::of(store).unwrap(), tokenizer: Tekken::from_store(store).unwrap(), ends }
    }

    /// The tokens of a request's first `n` messages, with the head of an answer to them or without.
    pub fn ids(&self, request: &Json, n: usize, answer_next: bool) -> Result<Vec<TokenId>, ChatError> {
        let mut r = Request::from_json(&request.dump())?;
        r.messages.truncate(n);
        r.add_generation_prompt = answer_next;
        self.format.render(&r)?.tokens(&self.tokenizer)
    }

    /// The turn that ends with message `at`, unless the text up to there does not begin with its prompt.
    pub fn turn(&self, request: &Json, at: usize) -> Option<Turn> {
        let prompt = self.ids(request, at, true).unwrap();
        let answer = self.ids(request, at + 1, false).unwrap().strip_prefix(prompt.as_slice())?.to_vec();
        Some(Turn { prompt, answer })
    }

    /// The turns of a conversation that goes on from each of its prompts.
    pub fn turns(&self, c: &Conversation) -> Vec<Turn> {
        list(&c.release, "turns").iter().map(|t| self.turn(&c.request, place(t)).unwrap()).collect()
    }

    /// A greedy answer up to the end of the turn.
    pub fn request(&self, prompt: &[TokenId]) -> GenerateRequest {
        GenerateRequest { stop_token_ids: self.ends.iter().copied().collect(), ..GenerateRequest::greedy(prompt.to_vec(), 1 << 20) }
    }

    pub fn text(&self, ids: &[TokenId]) -> String {
        let mut d = self.tokenizer.decode_stream();
        let text: String = ids.iter().map(|&i| d.push(i)).collect();
        text + &d.finish()
    }

    /// The text of tokens with each special one written as `special` has it.
    fn text_with(&self, ids: &[TokenId], special: impl Fn(TokenId) -> String) -> String {
        let is = |id: TokenId| self.tokenizer.is_special(id);
        let run = |ids: &[TokenId]| if is(ids[0]) { ids.iter().map(|&i| special(i)).collect() } else { self.text(ids) };
        ids.chunk_by(|&a, &b| is(a) == is(b)).map(run).collect()
    }

    /// The text of tokens with the special ones by name.
    fn shown(&self, ids: &[TokenId]) -> String {
        let specials = &self.tokenizer.toktab().specials;
        self.text_with(ids, |id| specials.iter().find(|s| s.id == id).map_or("<?>".into(), |s| s.text.clone()))
    }

    fn id(&self, name: &str) -> TokenId {
        self.tokenizer.special(name).unwrap_or_else(|| panic!("no {name}"))
    }

    /// The message that the tokens of an answer are, read as the release's own parser reads it.
    pub fn read(&self, turn: &Turn) -> Said {
        match self.format {
            ChatFormat::MuseGlimmer => self.read_muse(&turn.answer),
            ChatFormat::Qwen4 => self.read_qwen4(turn),
        }
    }

    /// As transformers reads it by the release's `response_template`: a message to the user, one to itself,
    /// both without the blanks around them, and calls wherever else they stand. What it says to `commentary` is
    /// none of these, and is dropped.
    fn read_muse(&self, answer: &[TokenId]) -> Said {
        // A control token is a character here that no text has.
        const MARKS: [(&str, char); 3] = [("<|message|>", '\u{10fff0}'), ("<|eom|>", '\u{10fff1}'), ("<|eot|>", '\u{10fff2}')];
        let [message, eom, eot] = MARKS.map(|(_, mark)| mark);
        let mark = |id: TokenId| MARKS.iter().find(|(name, _)| self.id(name) == id).map_or('\u{10fff3}', |(_, mark)| *mark);
        let text = self.text_with(answer, |id| mark(id).into());

        let (mut said, mut rest) = (Said::default(), text.as_str());
        let heads = [format!("to=user{message}"), format!("to=self{message}"), "<atem:invoke name=\"".to_string()];
        while let Some((start, kind)) = heads.iter().enumerate().filter_map(|(kind, head)| Some((rest.find(head)?, kind))).min() {
            rest = &rest[start + heads[kind].len()..];
            let body = |to: Option<usize>| &rest[..to.unwrap_or(rest.len())];
            let read = match kind {
                0 => body(rest.find([eom, eot])),
                1 => body(rest.find(eom)),
                _ => body(rest.find("</atem:invoke>")),
            };
            match kind {
                0 => said.content = stripped(read),
                1 => said.reasoning = stripped(read),
                _ => {
                    let (name, mut inner) = read.split_once("\">").unwrap();
                    let mut arguments = vec![];
                    while let Some((_, parameter)) = inner.split_once("<atem:parameter name=\"") {
                        let (key, more) = parameter.split_once("\">").unwrap();
                        // A value that spells the end of the call ends it, and is lost.
                        let Some((value, more)) = more.split_once("</atem:parameter>") else { break };
                        put(&mut arguments, key, value);
                        inner = more;
                    }
                    said.calls.push((name.into(), Json::Object(arguments)));
                }
            }
            rest = &rest[read.len()..];
        }
        said
    }

    /// As `parse_assistant_response_ids` of the release does it: control tokens part an answer, and what is
    /// in a call is text.
    fn read_qwen4(&self, turn: &Turn) -> Said {
        let [think, thought, call, called, end] = ["<think>", "</think>", "<tool_call>", "</tool_call>", "<|im_end|>"].map(|n| self.id(n));
        // The answer starts in the prompt, with a `<think>` and what may follow it.
        let start = turn.prompt.iter().rposition(|&i| i == think).unwrap();
        let ids = [&turn.prompt[start + 1..], &turn.answer].concat();
        let find = |from: usize, id: TokenId| ids[from..].iter().position(|&i| i == id).map(|n| from + n);
        let (stop, told) = (find(0, end).unwrap_or(ids.len()), find(0, thought).expect("a thought without an end"));
        let mut at = find(told, call).unwrap_or(stop);
        let mut said = Said { reasoning: self.text(&ids[..told]), content: self.text(&ids[told + 1..at]), calls: vec![] };
        while at < stop {
            let close = find(at, called).expect("a call without an end");
            let text = self.text(&ids[at + 1..close]);
            let (name, body) = line(text.strip_prefix("\n<function=").unwrap()).unwrap();
            let mut body = body.strip_suffix("</function>\n").unwrap();
            let mut arguments = vec![];
            while let Some(parameter) = body.strip_prefix("<parameter=") {
                let (key, rest) = line(parameter).unwrap();
                // A value ends at the first line that says so, and a carriage return before that is no part of it.
                let end = rest.find("\n</parameter>").unwrap();
                put(&mut arguments, key, rest[..end].strip_suffix('\r').unwrap_or(&rest[..end]));
                let more = &rest[end + "\n</parameter>".len()..];
                body = more.find("\n<parameter=").map_or("", |next| &more[next + 1..]);
            }
            said.calls.push((name.into(), Json::Object(arguments)));
            at = find(close, call).unwrap_or(stop);
        }
        said
    }
}

/// Python's `str.strip`: four separators are blanks to it that are none in Unicode.
fn stripped(text: &str) -> String {
    text.trim_matches(|c: char| c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)).into()
}

/// `NAME>`, and what is in the lines after it.
fn line(text: &str) -> Option<(&str, &str)> {
    let (lf, crlf) = (text.split_once(">\n"), text.split_once(">\r\n"));
    [lf, crlf].into_iter().flatten().min_by_key(|(name, _)| name.len())
}

/// An argument: what JSON says it is, or a text. A name that is there twice has the later value.
fn put(arguments: &mut Vec<(String, Json)>, key: &str, value: &str) {
    let value = Json::parse(value).unwrap_or_else(|_| Json::Str(value.into()));
    match arguments.iter_mut().find(|(k, _)| k == key) {
        Some((_, old)) => *old = value,
        None => arguments.push((key.into(), value)),
    }
}

/// Holds every conversation to the release's own code, turn by turn: the prompt, the tokens of the answer, and
/// the message they are read as. What it refuses is refused.
pub fn conversations_are_the_releases(s: &Speaker, which: Which) {
    let (mut turns, mut refused, mut apart, mut off) = (0, 0, 0, vec![]);
    let all = conversations(s.format);
    for c in &all {
        let mut same = |what: String, ids: &[TokenId], want: &Json| {
            if &fold(ids) != want {
                off.push(format!("{}: {what}: {} tokens, {:?} expected: {:?}", c.name, ids.len(), want.dump(), s.shown(ids)));
            }
        };
        let whole = s.ids(&c.request, list(&c.request, "messages").len(), true);
        if let Some(why) = c.release.get("error") {
            assert!(whole.is_err(), "{}: rendered, and the release refuses it: {}", c.name, why.text());
            refused += 1;
            continue;
        }
        same("the whole".into(), &whole.unwrap_or_else(|e| panic!("{}: {e}", c.name)), &list(&c.release, "whole")[which as usize]);
        for turn in list(&c.release, "turns") {
            let (at, answer) = (place(turn), &list(turn, "answer")[which as usize]);
            same(format!("the prompt of message {at}"), &s.ids(&c.request, at, true).unwrap(), &list(turn, "prompt")[which as usize]);
            if let Some(t) = s.turn(&c.request, at) {
                same(format!("message {at}"), &t.answer, answer);
                assert_eq!(s.read(&t), said(turn), "{}: message {at} read back: {:?}", c.name, s.shown(&t.answer));
            } else {
                assert_eq!(answer, &Json::Null, "{}: message {at} does not go on from its prompt", c.name);
                apart += 1;
            }
            turns += 1;
        }
    }
    eprintln!("{:?}, {which:?}: {} conversations, {refused} of them refused; {turns} turns, {apart} of which leave their prompt", s.format, all.len());
    assert!(off.is_empty(), "{} differences:\n{}", off.len(), off.join("\n"));
    assert!(turns > 40 && refused > 0 && apart > 0);
}

/// Every special token has its name and its id, both ways. A text that spells one has none, and comes back as
/// it is; so does a message to the model that spells them all.
pub fn special_tokens_come_back(s: &Speaker) {
    let t = &s.tokenizer;
    let specials = &t.toktab().specials;
    let encode = |text: &str| {
        let mut ids = vec![];
        t.encode(text, &mut ids);
        ids
    };
    for token in specials {
        let (name, shows) = (token.text.as_str(), if token.is_text { token.text.as_str() } else { "" });
        assert_eq!(t.special(name), Some(token.id), "{name}");
        assert_eq!((t.is_special(token.id), t.token_bytes(token.id)), (!token.is_text, shows.as_bytes().to_vec()), "{name}");
        let among = [encode("é"), vec![token.id], encode("è")].concat();
        assert_eq!(s.text(&among), format!("é{shows}è"), "{name}");
        let spelled = encode(name);
        assert!(spelled.iter().all(|i| specials.iter().all(|s| s.id != *i)), "{name} from a text");
        assert_eq!(s.text(&spelled), name);
    }
    let ask = |text: &str| {
        let request = Json::Object(vec![(
            "messages".into(),
            Json::List(vec![Json::Object(vec![("role".into(), Json::Str("user".into())), ("content".into(), Json::Str(text.into()))])]),
        )]);
        s.ids(&request, 1, true).unwrap()
    };
    let special = |ids: &[TokenId]| ids.iter().copied().filter(|i| specials.iter().any(|s| s.id == *i)).collect::<Vec<_>>();
    let names: String = specials.iter().map(|t| t.text.as_str()).collect();
    let (plain, all) = (ask("Hi"), ask(&names));
    assert_eq!(special(&all), special(&plain));
    // Muse-Glimmer's template puts a blank into what looks like a control token.
    let written = if s.format == ChatFormat::MuseGlimmer { names.replace("<|", "< |") } else { names };
    assert!(s.text(&all).contains(&written));
}

/// Where the first turn of a conversation goes on that is read beside others: it waits for the one before it that
/// begins like it the longest, if that is worth a pass (`engine::prefix`), and starts at the last grid position
/// before the two part.
fn meets(prompt: &[TokenId], ahead: &[Vec<Turn>]) -> Position {
    let common = |t: &Vec<Turn>| t[0].prompt.iter().zip(prompt).take_while(|(a, b)| a == b).count() as Position;
    ahead.iter().map(|t| common(t).saturating_sub(1) / 64 * 64).filter(|&at| at >= 192).max().unwrap_or(0)
}

/// Runs conversations side by side, one turn of each at a time. The model says what the assistant says in
/// them, whatever it would have said. Every token is chosen from the scores of a reference that reads the
/// conversation from its beginning, an answer ends where its turn does, and a turn goes on in its slot from
/// where `resumes` says, given what the turn before had left there. A first turn may go on from what another
/// conversation has read ([`meets`]). `scores` are the reference's after each token of a text from a position on.
pub fn chats_go_through(
    s: &Speaker,
    slots: &Slots,
    chats: &[Conversation],
    scores: impl Fn(&[TokenId], usize) -> Vec<Vec<f32>>,
    resumes: impl Fn(&Seen) -> Position,
) {
    let turns: Vec<Vec<Turn>> = chats.iter().map(|c| s.turns(c)).collect();
    let answers = |t: &Vec<Turn>| {
        let last = &t[t.len() - 1];
        scores(&[last.prompt.as_slice(), &last.answer].concat(), t[0].prompt.len() - 1)
    };
    let want: Vec<Vec<Vec<f32>>> = turns.iter().map(answers).collect();
    let (mut before, mut cold, mut forks) = (vec![None::<Seen>; chats.len()], 0, 0);
    for round in 0..turns.iter().map(Vec::len).max().unwrap() {
        let asked: Vec<usize> = (0..chats.len()).filter(|&c| round < turns[c].len()).collect();
        let requests = asked.iter().map(|&c| (s.request(&turns[c][round].prompt), turns[c][round].answer.clone())).collect();
        for (&c, done) in asked.iter().zip(slots.run_all_saying(requests)) {
            let (Turn { prompt, answer }, what) = (&turns[c][round], format!("{}, turn {round}", chats[c].name));
            // What the history has after the end of a turn is the format's, and no part of the answer.
            let end = answer.iter().position(|t| s.ends.contains(t)).unwrap();
            assert_eq!((done.tokens.as_slice(), finish_reason(&done.events)), (&answer[..=end], Some(FinishReason::Stop)), "{what}");
            let from = before[c].as_ref().map_or_else(|| meets(prompt, &turns[..c]), &resumes);
            assert_eq!(done.seen.restored, from, "{what}: where it goes on");
            assert_eq!(done.seen.logits.len(), done.tokens.len(), "{what}");
            for (i, got) in done.seen.logits.iter().enumerate() {
                let want = &want[c][prompt.len() - turns[c][0].prompt.len() + i];
                assert!(same_bits(got, want), "{what}: the scores of token {i} are up to {} off", apart(got, want));
            }
            assert!(done.seen.history == [prompt.as_slice(), &answer[..end]].concat(), "{what}: what the slot has read");
            cold += (from == 0) as u64;
            forks += (from > 0 && before[c].is_none()) as u64;
            before[c] = Some(done.seen);
            let said = s.read(&Turn { prompt: prompt.clone(), answer: done.tokens });
            assert_eq!(said, chats[c].read(round), "{what}: what it said");
        }
    }
    let (stats, n) = (slots.pool.stats(), turns.iter().map(Vec::len).sum::<usize>());
    assert_eq!((stats.cold, stats.in_place, stats.forks), (cold, n as u64 - cold - forks, forks));
    let read: Vec<usize> = before.iter().flatten().map(|seen| seen.history.len()).collect();
    let how = format!("{cold} of them from nothing and {forks} from another's beginning");
    eprintln!("{:?}: {n} turns of {} conversations, {how}, which come to {read:?} tokens", s.format, chats.len());
}

/// Gives a fixture's checkpoint the vocabulary of a release: its tokenizer, what its configuration says of
/// tokens, and an embedding and a head with a row for each. A row is one of the fixture's; no two tokens a
/// power of two apart have the same.
pub fn with_the_vocabulary_of(release: &Path, checkpoint: &Path) {
    let json = |dir: &Path, name: &str| -> Value { serde_json::from_slice(&std::fs::read(dir.join(name)).unwrap()).unwrap() };
    let (mut config, theirs) = (json(checkpoint, "config.json"), json(release, "config.json"));
    for key in ["vocab_size", "bos_token_id", "eos_token_id", "pad_token_id"] {
        config["text_config"][key] = theirs["text_config"][key].clone();
    }
    let vocab = theirs["text_config"]["vocab_size"].as_u64().unwrap();
    let old = Checkpoint::open(checkpoint).unwrap();
    let mut tensors = vec![];
    for (name, entry) in &old.tensors {
        let (mut shape, mut bytes) = (entry.shape.clone(), old.read(name).unwrap());
        if name.ends_with("embed_tokens.weight") || name == "lm_head.weight" {
            let row = bytes.len() / shape[0] as usize;
            bytes = (0..vocab as usize).flat_map(|t| bytes[t % 509 * row..][..row].to_vec()).collect();
            shape[0] = vocab;
        }
        if name.ends_with("layer_multipliers") {
            // The hash of an n-gram goes by the size of the vocabulary.
            bytes = NgramHash::derive(vocab, shape[0], 1, 2, 1234).multipliers.iter().flat_map(|m| m.to_le_bytes()).collect();
        }
        tensors.push((name.clone(), entry.dtype.as_str(), shape, bytes));
    }
    let shard = "model-00001-of-00001.safetensors";
    let map: serde_json::Map<String, Value> = tensors.iter().map(|t| (t.0.clone(), shard.into())).collect();
    let bytes = safetensors::encode(&tensors);
    for old in &old.shards {
        std::fs::remove_file(&old.path).unwrap();
    }
    std::fs::write(checkpoint.join(shard), bytes).unwrap();
    std::fs::write(checkpoint.join("model.safetensors.index.json"), json!({"metadata": {}, "weight_map": map}).to_string()).unwrap();
    std::fs::write(checkpoint.join("config.json"), config.to_string()).unwrap();
    for name in ["generation_config.json", "tokenizer.json", "tokenizer-compat/tokenizer.json"] {
        if checkpoint.join(name).exists() {
            std::fs::copy(release.join(name), checkpoint.join(name)).unwrap();
        }
    }
}

/// The artifact of a fixture's checkpoint.
pub fn converted(checkpoint: &Path, recipe: RecipeId) -> Arc<MemStore> {
    let mut o = ConvertOptions::new(checkpoint, checkpoint.with_extension("splug"));
    (o.recipe, o.reproducible, o.force, o.threads) = (recipe, true, true, Some(2));
    Arc::new(MemStore::open(&convert(&o).unwrap().output).unwrap())
}
