//! A server whose model says what a file tells it to: the real HTTP, chat template, tool parser and streaming code,
//! with nothing behind them. It is for trying a real client, such as a coding agent, without a model.
//!
//! ```text
//! cargo run -p sparkplug-server --example scripted -- PLAY.json [--port 18001] [--key KEY] [--context 131072] [--log FILE] [--vision]
//! ```
//!
//! `PLAY.json` is a list of answers. A request gets the first whose texts are all in its prompt, so the last turn of a
//! conversation comes first in the file, and one without `when` is for everything else:
//!
//! ```json
//! [{"when": ["def add"], "say": [["It is"], [" done.", "</s>"]]},
//!  {"say": [["[THINK]", "I look.", "[/THINK]", "[TOOL_CALLS]", "Read", "[ARGS]", "{\"file_path\": \"/tmp/x/add.py\"}", "</s>"]]}]
//! ```
//!
//! Each inner list is a step of the model; the name of a control token is that token. An answer without `</s>` is cut
//! short, as if the context had ended. `SPARKPLUG_TEKKEN_JSON` names the tokenizer; without it the tiny one of the tests
//! counts some five times as many tokens. `--log` gets a line for each prompt: how long it is, how much of it an
//! earlier one had already, and where the two part. That is what a prefix cache without limits could have read.
//! `--vision`: pictures are taken as with `sparkplug serve --vision`, but no side is longer than 64 pixels. The log has the size of each.
//!
//! It is an example and shares the rig of the tests: no program that is built for use has any of it.
#[path = "../tests/common/mod.rs"]
mod common;

use std::io::Write;
use std::sync::{Arc, Mutex};

use serde_json::{json, Value};
use sparkplug_core::engine::{Engine, EngineConfig, EngineParts, GenerateRequest, Generation, HeadConfig, RouterConfig};
use sparkplug_core::ids::{ArchId, BlockIdx, RecipeId, TokenId};
use sparkplug_core::reference::ReferenceBackend;
use sparkplug_core::weights::{HostRegion, MetaKind, Residency, TensorDesc, TensorRole, TensorView, WeightStore};
use sparkplug_core::{HostStatePool, ModelArch, PoolConfig, Rejected, Tokenizer, WeightError};
use sparkplug_format::toktab::TokTab;
use sparkplug_format::{MemStore, Tekken};
use sparkplug_server::prompt::text_of;
use sparkplug_server::{AppState, ServerConfig, TokenSource};

/// The tiny artifact for a longer context than its 4,096 tokens: an agent's first prompt has more.
struct Longer(Arc<MemStore>, Vec<u8>);

impl WeightStore for Longer {
    fn arch_id(&self) -> ArchId {
        self.0.arch_id()
    }
    fn recipe(&self) -> RecipeId {
        self.0.recipe()
    }
    fn tensor(&self, role: TensorRole, layer: Option<BlockIdx>) -> Result<TensorView<'_>, WeightError> {
        self.0.tensor(role, layer)
    }
    fn tensors(&self) -> &[TensorDesc] {
        self.0.tensors()
    }
    fn metadata(&self, kind: MetaKind) -> Option<&[u8]> {
        if kind == MetaKind::Params {
            Some(&self.1)
        } else {
            self.0.metadata(kind)
        }
    }
    fn residency(&self) -> Residency {
        self.0.residency()
    }
    fn total_bytes(&self) -> u64 {
        self.0.total_bytes()
    }
    fn payload_region(&self) -> HostRegion {
        self.0.payload_region()
    }
}

fn artifact(vision: bool) -> &'static [u8] {
    if vision {
        common::artifact_with_vision()
    } else {
        common::artifact()
    }
}

/// An engine that is never asked for a token: the server reports its health and its limits.
fn engine(context: u32, vision: bool) -> Engine {
    let store = Arc::new(MemStore::from_bytes(artifact(vision)).unwrap());
    let mut backend = ReferenceBackend::new();
    if vision {
        common::open_pictures(&store, &mut backend, 256);
    }
    let mut params: Value = serde_json::from_slice(store.metadata(MetaKind::Params).unwrap()).unwrap();
    params["max_position_embeddings"] = json!(context);
    let store = Arc::new(Longer(store, params.to_string().into_bytes()));
    let arch = sparkplug_models::arch_from_store(store.as_ref(), &RouterConfig::default()).unwrap();
    let pool = PoolConfig { slots: 1, capacity_tokens: context as u64, checkpoint_budget: 8 << 20, turn_keep: 4 };
    let pool = HostStatePool::new(arch.state_geometry(), pool, &mut backend).unwrap();
    let cfg = EngineConfig { max_context: context, max_concurrency: 1, head: HeadConfig { screen: false, ..Default::default() }, ..Default::default() };
    Engine::open(cfg, EngineParts { arch, weights: store, backend: Box::new(backend), pool: Box::new(pool) }).unwrap()
}

struct Answer {
    when: Vec<String>,
    say: Vec<Vec<String>>,
}

/// The texts of a list.
fn texts(list: &Value) -> Vec<String> {
    list.as_array().into_iter().flatten().map(|text| text.as_str().expect("a text").to_owned()).collect()
}

struct Play {
    answers: Vec<Answer>,
    tok: Arc<Tekken>,
    source: common::Scripted,
    /// What each request has read and written.
    heard: Mutex<Vec<Vec<TokenId>>>,
    log: Option<Mutex<std::fs::File>>,
}

impl Play {
    fn ids(&self, step: &[String]) -> Vec<TokenId> {
        let mut ids = vec![];
        for item in step {
            match self.tok.special(item) {
                Some(id) => ids.push(id),
                None => self.tok.encode(item, &mut ids),
            }
        }
        ids
    }
}

impl TokenSource for Play {
    fn submit(&self, req: GenerateRequest) -> Result<Generation, Rejected> {
        let prompt = text_of(self.tok.as_ref(), &req.prompt);
        let (at, answer) =
            self.answers.iter().enumerate().find(|(_, a)| a.when.iter().all(|text| prompt.contains(text))).expect("an answer for everything else");
        let steps: Vec<Vec<TokenId>> = answer.say.iter().map(|step| self.ids(step)).collect();
        let mut heard = self.heard.lock().unwrap();
        let shared = |other: &Vec<TokenId>| other.iter().zip(&req.prompt).take_while(|(a, b)| a == b).count();
        let (like, cached) = heard.iter().enumerate().map(|(i, other)| (i, shared(other))).max_by_key(|(_, n)| *n).unwrap_or((0, 0));
        if let Some(log) = &self.log {
            let around = |ids: &[TokenId]| text_of(self.tok.as_ref(), &ids[cached.saturating_sub(12).min(ids.len())..(cached + 24).min(ids.len())]);
            let line = json!({"request": heard.len(), "answer": at, "prompt_tokens": req.prompt.len(), "shared": cached, "with": like,
                "had": heard.get(like).map(|ids| around(ids)), "has": around(&req.prompt), "max_new_tokens": req.max_new_tokens,
                "retention": format!("{:?}", req.retention), "prompt": prompt,
                "pictures": req.pictures.iter().map(|p| json!({"at": p.at, "width": p.image.width(), "height": p.image.height()})).collect::<Vec<_>>()});
            writeln!(log.lock().unwrap(), "{line}").expect("the log can be written");
        }
        // Under the lock, so that nobody else takes the script. One token of a prompt is always computed.
        self.source.script_cached(steps.clone(), cached.min(req.prompt.len() - 1) as u32);
        heard.push(req.prompt.iter().copied().chain(steps.into_iter().flatten()).collect());
        self.source.submit(req)
    }
}

#[tokio::main]
async fn main() {
    // The context is that of `sparkplug serve` without `--max-context`.
    let (mut play, mut port, mut key, mut context, mut log, mut vision) = (None, 18_001u16, None, 131_072, None, false);
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        let mut value = || args.next().unwrap_or_else(|| panic!("{arg} needs a value"));
        match arg.as_str() {
            "--port" => port = value().parse().expect("a port"),
            "--key" => key = Some(value()),
            "--context" => context = value().parse().expect("a number of tokens"),
            "--log" => log = Some(Mutex::new(std::fs::File::create(value()).expect("the log can be created"))),
            "--vision" => vision = true,
            _ => play = Some(arg),
        }
    }
    let play = std::fs::read_to_string(play.expect("usage: scripted PLAY.json [--port N] [--key KEY] [--context N] [--log FILE] [--vision]"))
        .expect("the play can be read");
    let play: Value = serde_json::from_str(&play).expect("the play is JSON");
    let answers = play.as_array().expect("a list of answers").iter();
    let answers = answers.map(|a| Answer { when: texts(&a["when"]), say: a["say"].as_array().expect("`say`").iter().map(texts).collect() }).collect();

    let tok = Arc::new(match std::env::var("SPARKPLUG_TEKKEN_JSON") {
        Ok(path) => Tekken::from_toktab(TokTab::from_tekken_json(&std::fs::read(path).expect("tekken.json")).expect("a tekken.json")).expect("a tokenizer"),
        Err(_) => Tekken::from_store(&MemStore::from_bytes(artifact(vision)).unwrap()).unwrap(),
    });
    let source = common::Scripted::new(tok.special("</s>").expect("an end token"), tok.vocab_size());
    let source = Arc::new(Play { answers, tok: tok.clone(), source, heard: Mutex::default(), log });
    let cfg = ServerConfig { served_model_names: vec!["nemochonk-nano".into()], api_key: key, ..Default::default() };
    cfg.validate().unwrap();
    let state = AppState::with_source(Arc::new(engine(context, vision)), source, tok, cfg);
    let listener = tokio::net::TcpListener::bind(("127.0.0.1", port)).await.expect("the port is free");
    println!("scripted answers on http://{}", listener.local_addr().unwrap());
    sparkplug_server::serve(listener, state, std::future::pending()).await.unwrap();
}
