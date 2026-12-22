//! Runtime profiles at seam S1 (ADR-011): `auto` resolves from the artifact's tensor table, an
//! explicit profile is honoured or refused, and the profile an engine runs labels its telemetry.
mod common;

use std::sync::Arc;

use common::*;
use serde_json::Value;
use sparkplug_core::engine::{emitted_tokens, Engine, EngineConfig, EngineParts, GenerateRequest, HeadConfig, RouterConfig};
use sparkplug_core::ids::{RecipeId, TokenId};
use sparkplug_core::reference::ReferenceBackend;
use sparkplug_core::telemetry::FlightRecorder;
use sparkplug_core::{EngineError, HostStatePool, ModelArch, PoolConfig, ProfileEvidence, ResolvedProfile, RuntimeProfile, WeightStore};
use sparkplug_format::MemStore;
use sparkplug_models::{arch_from_store, FfnKind};

/// The tiny fixture under a requested profile and router; the start-up error if it is refused.
fn open(runtime_profile: RuntimeProfile, router: RouterConfig) -> Result<Engine, EngineError> {
    let store = Arc::new(MemStore::from_bytes(artifact(RecipeId::W25_INT4_MXFP8)).unwrap());
    let arch = arch_from_store(store.as_ref(), &router).unwrap();
    let mut backend = ReferenceBackend::new();
    let pool_cfg = PoolConfig { slots: 1, capacity_tokens: 1024, checkpoint_budget: 1 << 20, turn_keep: 4 };
    let pool = HostStatePool::new(arch.state_geometry(), pool_cfg, &mut backend).unwrap();
    // K = 0 and the full head, as the rig runs: the profile is the only thing a test here changes.
    let cfg = EngineConfig {
        max_context: 1024,
        default_k: 0,
        head: HeadConfig { screen: false, ..Default::default() },
        router,
        runtime_profile,
        ..Default::default()
    };
    Engine::open(cfg, EngineParts { arch, weights: store, backend: Box::new(backend), pool: Box::new(pool) })
}

/// The request records a flight recorder writes while `run` generates.
fn request_records(e: &Engine, run: impl FnOnce()) -> (Value, Vec<Value>) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("trace.jsonl");
    let rec = FlightRecorder::start(e.telemetry().clone(), &path).unwrap();
    run();
    rec.finish().unwrap();
    let mut lines: Vec<Value> =
        std::fs::read_to_string(&path).unwrap().lines().map(|l| serde_json::from_str(l).unwrap_or_else(|e| panic!("{e}: {l}"))).collect();
    let meta = lines.remove(0);
    (meta, lines.into_iter().filter(|x| x["type"] == "request").collect())
}

fn refusal(r: Result<Engine, EngineError>) -> String {
    match r {
        Err(EngineError::Config(m)) => m,
        Err(e) => panic!("expected a configuration error, got {e:?}"),
        Ok(_) => panic!("the engine opened"),
    }
}

fn greedy(e: &Engine, prompt: &[TokenId], n: u32) -> Vec<TokenId> {
    emitted_tokens(&e.submit(GenerateRequest::greedy(prompt.to_vec(), n)).unwrap().collect_blocking())
}

fn metrics(e: &Engine) -> String {
    let mut s = String::new();
    e.telemetry().render_prometheus(&mut s);
    s
}

/// `auto` is the default and follows the artifact: the fixture's block 1 and its MTP block route,
/// block 0 is a dense MLP. The inference reads the table the adapter builds its block plan from.
#[test]
fn auto_resolves_from_the_tensor_table() {
    for recipe in [RecipeId::W25_INT4_MXFP8, RecipeId::MXFP4] {
        let r = rig_with(RigOptions { recipe, ..Default::default() });
        let p = r.engine.info().runtime_profile;
        assert_eq!(r.engine.config().runtime_profile, RuntimeProfile::Auto, "the configuration keeps what was asked for");
        assert_eq!((p.requested, p.resolved), (RuntimeProfile::Auto, ResolvedProfile::Moe));
        assert!(!p.is_explicit() && !p.overrides_inference());
        assert_eq!(p.evidence, ProfileEvidence { routed_blocks: 2, dense_blocks: 1 }, "{recipe:?}");

        let store = MemStore::from_bytes(artifact(recipe)).unwrap();
        assert_eq!(ProfileEvidence::from_tensors(store.tensors()), p.evidence);
        let arch = arch_from_store(&store, &RouterConfig::default()).unwrap();
        let trunk = |k: FfnKind| arch.blocks.iter().filter(|b| b.ffn == k).count() as u32;
        assert_eq!((trunk(FfnKind::Moe), trunk(FfnKind::Dense)), (1, 1));
        assert_eq!(p.evidence.routed_blocks, trunk(FfnKind::Moe) + 1, "the trunk's MoE block and the MTP block");
        assert_eq!(p.evidence.dense_blocks, trunk(FfnKind::Dense));
    }
}

/// Naming the profile the artifact resolves to changes the label and nothing else: same tokens.
#[test]
fn an_explicit_moe_profile_is_the_same_engine() {
    let auto = rig();
    let prompt = auto.prompt("The quick brown fox jumps over the lazy dog");
    let named = open(RuntimeProfile::Moe, RouterConfig::default()).unwrap_or_else(|e| panic!("{e:?}"));
    let p = named.info().runtime_profile;
    assert_eq!((p.requested, p.resolved), (RuntimeProfile::Moe, ResolvedProfile::Moe));
    assert!(p.is_explicit() && !p.overrides_inference());
    let want = auto.greedy(&prompt, 12);
    assert_eq!(want.len(), 12);
    assert_eq!(greedy(&named, &prompt, 12), want);
}

/// The dense step program has no router and no expert kernel: `dense` on routed experts is
/// refused at start-up as a configuration error, whatever the router settings.
#[test]
fn dense_is_refused_on_routed_experts() {
    let m = refusal(open(RuntimeProfile::Dense, RouterConfig::default()));
    assert!(m.contains("dense runtime profile cannot serve this artifact") && m.contains("2 block(s)"), "{m}");
    let m = refusal(open(RuntimeProfile::Dense, RouterConfig { pruning: false, ..Default::default() }));
    assert!(m.contains("cannot serve this artifact"), "the artifact is the first reason: {m}");
    // Router settings stay the caller's wherever a router runs.
    let tuned = open(RuntimeProfile::Auto, RouterConfig { min_k: 4, ..Default::default() }).unwrap_or_else(|e| panic!("{e:?}"));
    assert_eq!(tuned.info().runtime_profile.resolved, ResolvedProfile::Moe);
}

/// The profile is on every surface a number can be read from: the engine's info, each request
/// record, the flight recorder's header line and a Prometheus series.
#[test]
fn the_profile_labels_requests_metrics_and_the_flight_record() {
    let auto = rig();
    let prompt = auto.prompt("label me");
    let e = open(RuntimeProfile::Moe, RouterConfig::default()).unwrap_or_else(|e| panic!("{e:?}"));
    let (meta, req) = request_records(&e, || assert_eq!(greedy(&e, &prompt, 3).len(), 3));
    assert_eq!((meta["type"].as_str(), meta["version"].as_u64()), (Some("meta"), Some(1)));
    assert_eq!((meta["runtime_profile"].as_str(), meta["runtime_profile_requested"].as_str()), (Some("moe"), Some("moe")));
    assert_eq!(req.len(), 1);
    assert_eq!((req[0]["runtime_profile"].as_str(), req[0]["mode"].as_str()), (Some("moe"), Some("lossless_k0")));

    let named = metrics(&e);
    assert!(named.contains("sparkplug_runtime_profile{runtime_profile=\"moe\",requested=\"moe\"} 1\n"), "{named}");
    assert!(named.contains("sparkplug_runtime_profile{runtime_profile=\"dense\",requested=\"moe\"} 0\n"), "{named}");
    let inferred = metrics(&auto.engine);
    assert!(inferred.contains("sparkplug_runtime_profile{runtime_profile=\"moe\",requested=\"auto\"} 1\n"), "{inferred}");
    assert_eq!(auto.engine.telemetry().runtime_profile(), Some(auto.engine.info().runtime_profile));
}

/// The profile and the mode tag are two labels: an engine that verifies drafts is the same `moe`
/// engine, and its request record says both.
#[test]
fn the_profile_and_the_mode_tag_are_independent() {
    let r = rig_with(RigOptions { default_k: 2, ..Default::default() });
    let (_, req) = request_records(&r.engine, || assert_eq!(r.greedy(&r.prompt("label me too"), 6).len(), 6));
    assert_eq!(req.len(), 1);
    assert_eq!((req[0]["runtime_profile"].as_str(), req[0]["mode"].as_str()), (Some("moe"), Some("speculative")));
    assert_eq!(r.engine.info().runtime_profile.resolved, ResolvedProfile::Moe);
}

/// The profile is a label, not a measurement: `--no-telemetry` does not hide it.
#[test]
fn the_profile_label_survives_disabled_telemetry() {
    let r = rig_with(RigOptions { telemetry: false, ..Default::default() });
    r.greedy(&r.prompt("quiet"), 2);
    let m = metrics(&r.engine);
    assert!(m.contains("sparkplug_telemetry_enabled 0\n"), "{m}");
    assert!(m.contains("sparkplug_runtime_profile{runtime_profile=\"moe\",requested=\"auto\"} 1\n"), "{m}");
    assert_eq!(r.engine.telemetry().ring.written(), 0);
}
