//! The known answers of `serve --self-check`: the file they are in, and `--self-check-record`, which makes it.
//! The server asks for them ([`sparkplug_server::selfcheck`]).
//!
//! An answer is what the model continues a prompt with when it always takes the likeliest token. Two healthy
//! engines agree on it only as far as the choice is clear: the logits of a batch are not those of a request that
//! runs alone, to the last bit. So the recorder ends an answer before the first token that has a rival within
//! [`MARGIN`], and then asks for all answers again, at once and one by one, the way the server will.
//!
//! The answers belong to one artifact and one setting of the router, and the file says which.
use std::path::{Path, PathBuf};

use serde_json::{json, Value};
use sparkplug_core::engine::{Event, GenerateRequest};
use sparkplug_core::ids::TokenId;
use sparkplug_core::state::CachePolicy;
use sparkplug_core::Tokenizer;
use sparkplug_server::{Checked, Guard, KnownAnswer};

use crate::cli::serve::guard::SelfCheckArg;
use crate::cli::{EngineArgs, ServeArgs};
use crate::fail::{message_of, print, Fail, Result, DEVICE_FAULT, IO, OK, UNCLASSIFIED};
use crate::files;
use crate::memory;
use crate::model::{self, next_event, Loaded, PoolArgs};

/// The version of the file's layout.
const VERSION: u64 = 1;

/// The file beside an artifact has the artifact's name with this in the place of `.splug`.
const SUFFIX: &str = "selfcheck.json";

/// Tokens of an answer, if it stays clear for so long. The fewest that make one.
const WANTED: u32 = 48;
const LEAST: usize = 8;

/// The likeliest token has to be this much likelier than the next one, in nats: a factor of 1.6.
const MARGIN: f32 = 0.5;

/// What the engine is asked if nobody says otherwise. Each has one way to go on that is far likelier than any
/// other. They are short, but for the last: its prefill has a pass of its own size, and many experts to visit.
fn prompts() -> Vec<(String, String)> {
    const SHORT: [(&str, &str); 5] = [
        ("counting", "1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12,"),
        ("alphabet", "A is for Alpha, B is for Bravo, C is for Charlie, D is for Delta, E is for Echo,"),
        ("table", "7 x 1 = 7\n7 x 2 = 14\n7 x 3 = 21\n7 x 4 = 28\n"),
        (
            "quotation",
            "We hold these truths to be self-evident, that all men are created equal, that they are endowed by their Creator with certain",
        ),
        (
            "code",
            "class Stack:\n    def __init__(self):\n        self.items = []\n\n    def push(self, item):\n        self.items.append(item)\n\n    def pop(self):\n",
        ),
    ];
    let mut all: Vec<(String, String)> = SHORT.map(|(name, text)| (name.into(), text.into())).into();
    // The text once, and its beginning again: whoever has read it knows how that goes on.
    all.push(("copy".into(), format!("{COPIED}\n\nThe same text once more.\n\n{}", &COPIED[..COPIED_START])));
    all
}

/// Where the second reading of [`COPIED`] breaks off: after its first words.
const COPIED_START: usize = "The harbour master kept two books.".len();

/// A page of everything: prose, figures, a recipe, code, law, other languages.
const COPIED: &str = "\
The harbour master kept two books. In the first he wrote the name of every ship, the day it came in, and the depth \
of the water at the pier; in the second he wrote what the captains told him, which was seldom the same. On 14 March \
1887 the first book has the barque Eleonora, 412 tons, from Bergen with salted cod, 3.6 metres at low tide. The \
second has a storm off the Dogger Bank, a mate who could not swim, and a cat that slept through all of it.

To make bread for four, take 500 g of flour, 325 g of water, 10 g of salt and 3 g of dry yeast. Mix, wait an hour, \
fold, wait again until the dough has doubled, and bake at 230 degrees for 35 minutes. If the crust is pale, give it \
five more. The water is 65 per cent of the flour, which is why bakers can talk about dough without scales.

def median(values):
    ordered = sorted(values)
    middle = len(ordered) // 2
    if len(ordered) % 2 == 1:
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle]) / 2

Le chemin de fer arriva dans la vallée en 1864. Avant, il fallait deux jours pour porter le lait à la ville, et \
l'été il tournait en route. Après, les fermiers se levaient plus tôt encore, parce que le train de cinq heures \
n'attendait personne. Der Bahnhof steht noch, aber die Uhr geht seit Jahren nach, und niemand stellt sie. En la \
plaza, los domingos, una banda toca siempre las mismas tres canciones, y nadie se queja.

Article 4. The tenant shall return the premises in the condition in which they were received, fair wear and tear \
excepted. Article 5. Notice under this agreement is given in writing, and takes effect on the third working day \
after it was sent. Article 6. If one of these articles is void, the others stay in force.

Water boils at 100 degrees at sea level and at 71 degrees on the summit of Everest, because the air there presses \
with a third of the force. Light needs 8 minutes and 19 seconds from the sun to the earth, and 1.3 seconds from the \
moon. The half-life of carbon-14 is 5,730 years, so a beam from a Viking ship has lost about an eighth of its own. \
SELECT ship, COUNT(*) FROM arrivals WHERE year = 1887 GROUP BY ship ORDER BY 2 DESC; returns forty-one rows, and the \
Eleonora is in the ninth.";

/// Prompts with their answers, and what they were recorded with.
#[derive(Debug, Clone, PartialEq)]
pub struct KnownAnswers {
    uuid: String,
    settings: Value,
    /// The build and the backend that gave the answers, for whoever reads the file.
    recorded_with: Value,
    answers: Vec<Answer>,
}

#[derive(Debug, Clone, PartialEq)]
struct Answer {
    text: String,
    known: KnownAnswer,
}

/// The settings that decide which tokens are the likeliest. All others leave them as they are.
fn settings(e: &EngineArgs) -> Value {
    // By its shortest digits, as it was typed: 0.9, and not 0.8999999761581421.
    let cum_mass: f64 = e.router_cum_mass.to_string().parse().unwrap_or(f64::from(e.router_cum_mass));
    let mut settings = json!({
        "router_min_k": e.router_min_k, "router_cum_mass": cum_mass,
        "router_unpruned_blocks": e.router_unpruned_blocks, "router_pruning": !e.no_router_pruning,
    });
    // Only where it is on: the files from before the flag are of runs without it.
    if !e.prefill_fp8.is_empty() {
        settings["prefill_fp8"] = json!(e.prefill_fp8.to_string());
    }
    settings
}

/// The file that `--self-check auto` looks for.
pub fn beside(artifact: &Path) -> PathBuf {
    artifact.with_extension(SUFFIX)
}

/// The file that the flag means, be it there or not.
pub fn file(arg: &SelfCheckArg, artifact: &Path) -> Option<PathBuf> {
    match arg {
        SelfCheckArg::Off => None,
        SelfCheckArg::File(path) => Some(path.clone()),
        SelfCheckArg::Auto => Some(beside(artifact)),
    }
}

/// The file that the flag means, if it means one that is there, and what it says.
pub fn find(arg: &SelfCheckArg, artifact: &Path) -> Result<Option<(PathBuf, KnownAnswers)>> {
    match file(arg, artifact) {
        Some(path) if *arg != SelfCheckArg::Auto || path.exists() => KnownAnswers::read(&path).map(|known| Some((path, known))),
        _ => Ok(None),
    }
}

impl KnownAnswers {
    fn read(path: &Path) -> Result<KnownAnswers> {
        let text = std::fs::read_to_string(path).map_err(|e| Fail::new(IO, format!("--self-check {}: {e}", path.display())))?;
        KnownAnswers::parse(&text).map_err(|e| Fail::usage(format!("--self-check {}: {e}", path.display())))
    }

    fn parse(text: &str) -> std::result::Result<KnownAnswers, String> {
        let v: Value = serde_json::from_str(text).map_err(|e| format!("not JSON: {e}"))?;
        match v["sparkplug_self_check"].as_u64() {
            Some(VERSION) => {}
            Some(other) => return Err(format!("its layout is version {other}, and this build reads version {VERSION}")),
            None => return Err("not a file of known answers".into()),
        }
        let list = v["prompts"].as_array().filter(|list| !list.is_empty()).ok_or("it has no prompts")?;
        let answers: Vec<Answer> = list
            .iter()
            .enumerate()
            .map(|(i, p)| {
                let text = |key: &str| p[key].as_str().map(str::to_owned).ok_or(format!("prompt {i} has no {key:?}"));
                let ids = |key: &str| {
                    let ids: Option<Vec<TokenId>> = p[key].as_array().and_then(|ids| ids.iter().map(|id| id.as_u64()?.try_into().ok()).collect());
                    ids.filter(|ids| !ids.is_empty()).ok_or(format!("prompt {i} has no token ids in {key:?}"))
                };
                Ok(Answer { text: text("text")?, known: KnownAnswer { name: text("name")?, prompt: ids("prompt")?, tokens: ids("tokens")? } })
            })
            .collect::<std::result::Result<_, String>>()?;
        let uuid = v["artifact_uuid"].as_str().ok_or("it does not say which artifact it is for")?.to_owned();
        Ok(KnownAnswers { uuid, settings: v["settings"].clone(), recorded_with: v["recorded_with"].clone(), answers })
    }

    fn to_json(&self, tokenizer: &dyn Tokenizer) -> Value {
        let say = |ids: &[TokenId]| String::from_utf8_lossy(&ids.iter().flat_map(|&id| tokenizer.token_bytes(id)).collect::<Vec<u8>>()).into_owned();
        let prompts: Vec<Value> = self
            .answers
            .iter()
            .map(|a| json!({"name": a.known.name, "text": a.text, "answer": say(&a.known.tokens), "prompt": a.known.prompt, "tokens": a.known.tokens}))
            .collect();
        json!({
            "sparkplug_self_check": VERSION, "artifact_uuid": self.uuid, "settings": self.settings,
            "recorded_with": self.recorded_with, "prompts": prompts,
        })
    }

    /// Writes the file whole or not at all.
    fn write(&self, path: &Path, tokenizer: &dyn Tokenizer) -> std::io::Result<()> {
        files::replace(path, &format!("{:#}\n", self.to_json(tokenizer)))
    }

    pub fn prompts(&self) -> usize {
        self.answers.len()
    }

    /// Whether they are the answers of the artifact with this UUID when it runs with these flags; if not, why.
    pub fn meant_for(&self, uuid: &str, e: &EngineArgs) -> std::result::Result<(), String> {
        if self.uuid != uuid {
            return Err(format!("the answers are those of artifact {}, and this is {uuid}", self.uuid));
        }
        if self.settings != settings(e) {
            return Err(format!("the answers were recorded with other settings: {}, and these are {}", self.settings, settings(e)));
        }
        Ok(())
    }

    /// The prompts that a model with this vocabulary is asked: those that a slot of `max_context` tokens has room for.
    /// Why it is asked none, if so.
    pub fn that_fit(&self, vocab_size: u32, max_context: u32) -> std::result::Result<KnownAnswers, String> {
        let mut answers = vec![];
        for a in &self.answers {
            let KnownAnswer { name, prompt, tokens } = &a.known;
            if let Some(id) = prompt.iter().chain(tokens).find(|&&id| id >= vocab_size) {
                return Err(format!("the prompt {name:?} has the token {id}, and the vocabulary ends at {vocab_size}"));
            }
            if has_room(max_context, prompt, tokens.len()) {
                answers.push(a.clone());
            } else {
                tracing::warn!("self-check: the prompt {name:?} is left out, it does not fit into --max-context {max_context}");
            }
        }
        if answers.is_empty() {
            return Err(format!("no prompt fits into --max-context {max_context}"));
        }
        Ok(KnownAnswers { answers, ..self.clone() })
    }

    /// The answers to ask `m` for.
    fn for_engine(self, m: &Loaded) -> std::result::Result<Vec<KnownAnswer>, String> {
        let info = m.engine.info();
        let KnownAnswers { answers, .. } = self.that_fit(info.vocab_size, info.max_context)?;
        for Answer { text, known } in &answers {
            if known.prompt != encode(m, text) {
                tracing::warn!("self-check: this build splits the text of the prompt {:?} into other tokens than the one that recorded it", known.name);
            }
        }
        Ok(answers.into_iter().map(|a| a.known).collect())
    }
}

/// Whether a slot of `max_context` tokens holds `prompt` and an answer of `tokens` tokens.
fn has_room(max_context: u32, prompt: &[TokenId], tokens: usize) -> bool {
    prompt.len() + tokens <= max_context as usize
}

/// The known answers that the server checks itself with; none without a file that is for this artifact and these
/// flags. That is an error only if the file was asked for by its name.
pub fn answers_for(m: &Loaded, a: &ServeArgs, found: Option<(PathBuf, KnownAnswers)>) -> Result<Vec<KnownAnswer>> {
    let Some((path, known)) = found else {
        if a.guard.self_check == SelfCheckArg::Auto {
            tracing::info!("self-check: there are no known answers; --self-check-record makes a file of them");
        }
        return Ok(vec![]);
    };
    match known.meant_for(&m.uuid_hex, &a.engine).and_then(|()| known.for_engine(m)) {
        Ok(answers) => {
            tracing::info!("self-check: {} prompts with known answers in {}", answers.len(), path.display());
            Ok(answers)
        }
        Err(why) if a.guard.self_check == SelfCheckArg::Auto => {
            tracing::warn!("self-check: not done with {}: {why}", path.display());
            Ok(vec![])
        }
        Err(why) => Err(Fail::usage(format!("--self-check {}: {why}", path.display()))),
    }
}

/// `text` as the engine gets it.
fn encode(m: &Loaded, text: &str) -> Vec<TokenId> {
    let mut ids = vec![m.engine.info().bos];
    m.tokenizer.encode(text, &mut ids);
    ids
}

/// The first tokens of the answer to `prompt`, as long as each is clearly the likeliest, computed the plain way:
/// alone, without drafts, from the whole head.
fn clear_answer(m: &Loaded, prompt: &[TokenId], margin: f32) -> Result<Vec<TokenId>> {
    let greedy = GenerateRequest::greedy(prompt.to_vec(), WANTED);
    let request = GenerateRequest { k: Some(0), logprobs: Some(2), cache: CachePolicy::Bypass, ignore_eos: true, ..greedy };
    let mut answer = m.engine.submit(request).map_err(|e| Fail::from(e).of("--self-check-record:"))?;
    let mut tokens = vec![];
    loop {
        match next_event(answer.next_blocking()) {
            Event::Tokens { logprobs, .. } => {
                for t in logprobs.unwrap_or_default() {
                    if let [first, second, ..] = t.top[..] {
                        if first.1 - second.1 < margin {
                            return Ok(tokens);
                        }
                    }
                    tokens.push(t.token);
                }
            }
            Event::Failed(e) => return Err(Fail::new(DEVICE_FAULT, format!("--self-check-record: {}", message_of(&e)))),
            Event::Finished { .. } => return Ok(tokens),
            Event::Started { .. } => {}
        }
    }
}

fn unwritten(path: &Path, e: std::io::Error) -> Fail {
    Fail::new(IO, format!("--self-check-record {}: {e}", path.display()))
}

/// What `--self-check-record` knows before it opens the artifact: the file it is to write, and the prompts, each with
/// its name.
pub fn to_record(a: &ServeArgs, artifact: &Path) -> Result<(PathBuf, Vec<(String, String)>)> {
    let path = file(&a.guard.self_check, artifact).ok_or_else(|| Fail::usage("--self-check-record: --self-check off names no file to write"))?;
    files::spares(&path, [("the artifact", artifact)]).map_err(|f| f.of("--self-check-record"))?;
    files::replaceable(&path).map_err(|e| unwritten(&path, e))?;
    // A file that is there may have prompts of its own, and one that is something else is not to be lost.
    let texts = if path.exists() { KnownAnswers::read(&path)?.answers.into_iter().map(|a| (a.known.name, a.text)).collect() } else { prompts() };
    Ok((path, texts))
}

/// `--self-check-record`: opens the model as `serve` would, asks for the answers, and writes the file.
pub fn record(a: &ServeArgs, pool: &PoolArgs, reserve: u64) -> Result<u8> {
    let artifact = a.artifact.as_deref().expect("clap requires it of serve");
    // Every checksum of the artifact and all of the answers come before the file. Whether it can be written is known now.
    let (path, texts) = to_record(a, artifact)?;
    // The answers are worth as much as the weights that gave them.
    let mut m = model::open(artifact, &a.engine, &PoolArgs { verify_payload: true, ..pool.clone() }, &mut |plan| memory::check(plan, reserve))?;
    m.ready(0.0);
    // The weights of a fixture are random: nothing it says is clear, and the reference backend, which is all it
    // runs on, computes the same bits however it is asked.
    let margin = if m.engine.info().arch.is_test_fixture() { 0.0 } else { MARGIN };
    let mut answers = vec![];
    for (name, text) in texts {
        let prompt = encode(&m, &text);
        if !has_room(m.engine.info().max_context, &prompt, WANTED as usize) {
            tracing::warn!("--self-check-record: the prompt {name:?} is left out, it does not fit into --max-context {}", m.engine.info().max_context);
            continue;
        }
        let tokens = clear_answer(&m, &prompt, margin)?;
        if tokens.len() < LEAST {
            tracing::warn!("--self-check-record: the prompt {name:?} is left out, its answer is clear for {} tokens only", tokens.len());
            continue;
        }
        tracing::info!("--self-check-record: {name:?}, {} tokens and an answer of {}", prompt.len(), tokens.len());
        answers.push(Answer { text, known: KnownAnswer { name, prompt, tokens } });
    }
    if answers.is_empty() {
        return Err(Fail::usage("--self-check-record: no prompt has a clear answer that fits"));
    }
    verify(&m, answers.iter().map(|a| a.known.clone()).collect(), a.max_concurrency as usize)?;
    let info = m.engine.info();
    let recorded_with = json!({"version": env!("CARGO_PKG_VERSION"), "git_sha": env!("SPARKPLUG_GIT_SHA"), "backend": info.backend});
    let known = KnownAnswers { uuid: m.uuid_hex.clone(), settings: settings(&a.engine), recorded_with, answers };
    known.write(&path, &m.tokenizer).map_err(|e| unwritten(&path, e))?;
    let tokens: usize = known.answers.iter().map(|a| a.known.tokens.len()).sum();
    print(format_args!("{}: {} prompts, {tokens} tokens\n", path.display(), known.prompts()))?;
    m.finish_trace()?;
    Ok(OK)
}

/// Asks for the answers as the server does: with its drafts and its batches.
fn verify(m: &Loaded, known: Vec<KnownAnswer>, at_once: usize) -> Result<()> {
    let guard = Guard::new(m.engine.clone()).with_known_answers(known, || None);
    let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().map_err(|e| Fail::new(UNCLASSIFIED, format!("tokio runtime: {e}")))?;
    for at_once in [at_once, 1] {
        match rt.block_on(guard.self_check(at_once)) {
            Checked::Passed { .. } => {}
            Checked::Wrong(how) => return Err(Fail::new(DEVICE_FAULT, format!("--self-check-record: asked for a second time, {how}"))),
            Checked::NotRun => return Err(Fail::new(DEVICE_FAULT, "--self-check-record: the engine did not get to the end of the answers")),
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn known() -> Value {
        json!({
            "sparkplug_self_check": 1, "artifact_uuid": "00ff", "settings": settings(&engine(&[])), "recorded_with": {"backend": "one"},
            "prompts": [
                {"name": "counting", "text": "1, 2,", "answer": " 3", "prompt": [1, 5, 6], "tokens": [7, 8]},
                {"name": "mine", "text": "x", "answer": "", "prompt": [1, 9], "tokens": [3]},
            ],
        })
    }

    fn engine(flags: &[&str]) -> EngineArgs {
        use clap::Parser;
        #[derive(Parser)]
        struct Line {
            #[command(flatten)]
            engine: EngineArgs,
        }
        Line::parse_from([&["x"], flags].concat()).engine
    }

    #[test]
    fn a_file_is_read_as_it_was_written() {
        let read = KnownAnswers::parse(&known().to_string()).unwrap();
        assert_eq!((read.prompts(), read.uuid.as_str()), (2, "00ff"));
        assert_eq!(read.answers[0].known, KnownAnswer { name: "counting".into(), prompt: vec![1, 5, 6], tokens: vec![7, 8] });
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("a.selfcheck.json");
        read.write(&path, &sparkplug_core::ByteTokenizer::default()).unwrap();
        assert_eq!(KnownAnswers::read(&path).unwrap(), read);
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 1, "nothing else is left there");
    }

    #[test]
    fn what_is_not_such_a_file_is_refused_with_the_reason() {
        let with = |change: &dyn Fn(&mut Value)| {
            let mut v = known();
            change(&mut v);
            KnownAnswers::parse(&v.to_string()).unwrap_err()
        };
        assert!(KnownAnswers::parse("{").unwrap_err().starts_with("not JSON: "));
        assert_eq!(KnownAnswers::parse("{}").unwrap_err(), "not a file of known answers");
        assert_eq!(with(&|v| v["sparkplug_self_check"] = json!(2)), "its layout is version 2, and this build reads version 1");
        assert_eq!(with(&|v| v["prompts"] = json!([])), "it has no prompts");
        assert_eq!(with(&|v| v["artifact_uuid"] = Value::Null), "it does not say which artifact it is for");
        assert_eq!(with(&|v| v["prompts"][1]["name"] = Value::Null), "prompt 1 has no \"name\"");
        for tokens in [json!([]), json!([-1]), json!([1u64 << 32]), json!("7"), Value::Null] {
            assert_eq!(with(&|v| v["prompts"][0]["tokens"] = tokens.clone()), "prompt 0 has no token ids in \"tokens\"");
        }
    }

    /// Fewer experts are another model: what one says is not wrong because the other says something else.
    #[test]
    fn answers_belong_to_an_artifact_and_a_router() {
        let read = KnownAnswers::parse(&known().to_string()).unwrap();
        assert_eq!(read.meant_for("00ff", &engine(&[])), Ok(()));
        assert_eq!(read.meant_for("00ff", &engine(&["--mtp-k", "0", "--step-batch", "2"])), Ok(()), "that changes the steps and not the tokens");
        assert_eq!(read.meant_for("0100", &engine(&[])).unwrap_err(), "the answers are those of artifact 00ff, and this is 0100");
        for flags in [&["--router-min-k", "2"][..], &["--router-cum-mass", "0.5"], &["--no-router-pruning"]] {
            let why = read.meant_for("00ff", &engine(flags)).unwrap_err();
            assert!(why.starts_with("the answers were recorded with other settings: "), "{flags:?}: {why}");
        }
        // Prefill that rounds its activations may choose other tokens, so its answers are its own.
        let fp8 = engine(&["--prefill-fp8", "all"]);
        assert!(read.meant_for("00ff", &fp8).unwrap_err().contains("\"prefill_fp8\""));
        let of_fp8 = KnownAnswers { settings: settings(&fp8), ..read };
        assert_eq!(of_fp8.meant_for("00ff", &fp8), Ok(()));
        assert!(of_fp8.meant_for("00ff", &engine(&[])).is_err() && of_fp8.meant_for("00ff", &engine(&["--prefill-fp8", "mlp.w2"])).is_err());
    }

    #[test]
    fn the_file_lies_beside_the_artifact() {
        assert_eq!(beside(Path::new("/m/nano-1.2.splug")), Path::new("/m/nano-1.2.selfcheck.json"));
        assert!(find(&SelfCheckArg::Auto, Path::new("/no/such.splug")).unwrap().is_none(), "nobody has to have one");
        assert!(find(&SelfCheckArg::Off, Path::new("/no/such.splug")).unwrap().is_none());
        let f = find(&SelfCheckArg::File("/no/such.json".into()), Path::new("/no/such.splug")).unwrap_err();
        assert!(f.code == IO && f.message.starts_with("--self-check /no/such.json: "), "{}", f.message);
    }

    #[test]
    fn the_prompts_have_names_of_their_own() {
        let all = prompts();
        let names: std::collections::BTreeSet<_> = all.iter().map(|(name, _)| name).collect();
        assert_eq!(names.len(), all.len());
        let copy = &all.last().unwrap().1;
        assert!(copy.ends_with("once more.\n\nThe harbour master kept two books."), "{copy}");
    }
}
