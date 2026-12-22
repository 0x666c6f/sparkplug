//! W-1…W-6: the rows of a window against the rows a backend computes exactly
//! (`Backend::max_window_rows`; finding P1-6 of the version 1 review), and the rows of a step program
//! against those its kernels take (`Backend::max_program_rows`).
//!
//! The reference backend computes every row on its own, so it hides what the CUDA kernels do with
//! a window of 5 to 8 rows: K13's screens refuse the call, and K03, K06 and K12 hand it to kernels
//! that round or sum in another order. [`RowLimited`] is the reference backend with a device's
//! limits: a decode launch with more rows of an entry than it computes exactly, or more in all than
//! it takes, is an error, whatever its family. An engine on it has to keep every window inside the
//! limits, the MTP drafter's and the host's, and to emit the tokens of K = 0.
mod common;

use std::collections::BTreeSet;
use std::sync::{Arc, Mutex};

use common::*;
use sparkplug_core::arch::{ControlAddrs, Drafter, HeadMode, Limits, ModelArch, ScratchMap, StepPart, StepShape, WindowLimits};
use sparkplug_core::backend::*;
use sparkplug_core::engine::{
    emitted_tokens, finish_reason, Engine, EngineConfig, EngineParts, Event, FinishReason, HeadConfig, HostDrafter, HostDrafterFactory, RouterConfig,
};
use sparkplug_core::error::BackendError;
use sparkplug_core::ids::{RecipeId, TokenId};
use sparkplug_core::testing::SharedBackend;
use sparkplug_core::weights::HostRegion;
use sparkplug_core::{HostStatePool, PoolConfig, WeightStore};
use sparkplug_format::MemStore;
use sparkplug_models::arch_with_window;

/// The reference backend with window kernels for `exact` rows of an entry and a device's
/// [`SPK_STEP_ROWS`] in all.
struct RowLimited {
    inner: SharedBackend,
    exact: u32,
    /// What it says of itself; `None` leaves the trait's default, as the CUDA backend does. What it
    /// says of whole programs is the default always.
    claims: Option<u32>,
    windows: Windows,
}

/// The windows of the step programs that ran, or tried to: their entries and the rows of each.
#[derive(Clone, Default)]
struct Windows(Arc<Mutex<BTreeSet<(u32, u32)>>>);

impl Windows {
    fn all(&self) -> Vec<(u32, u32)> {
        self.0.lock().unwrap().iter().copied().collect()
    }
    /// The most rows a window had.
    fn widest(&self) -> u32 {
        self.all().iter().map(|w| w.1).max().unwrap_or(0)
    }
}

/// Rows of a launch of the window kernels, and of one entry's window if the call names entries;
/// `None` for the launches of a prefill pass.
fn window_rows(call: &KernelCall<'_>) -> Option<(u32, u32)> {
    let (rows, entry_rows) = match call {
        KernelCall::EmbedGather(a) if a.ids == 0 => (a.rows, a.entry_rows),
        KernelCall::GdpDecode(a) => (a.rows, a.entry_rows),
        KernelCall::DsaIndex(a) if a.from_ctl != 0 => (a.rows, a.entry_rows),
        KernelCall::HeadScreen(a) => (a.rows, a.entry_rows),
        KernelCall::SampleVerify(a) => (a.rows, a.entry_rows),
        // These see the rows of every entry alike.
        KernelCall::LinearDecode(a) => (a.rows, 1),
        KernelCall::W25Decode(a) => (a.rows, 1),
        _ => return None,
    };
    Some((rows, if entry_rows == 0 { rows } else { entry_rows }))
}

impl Backend for RowLimited {
    fn launch(&mut self, call: &KernelCall<'_>) -> Result<(), BackendError> {
        if let Some((rows, window)) = window_rows(call) {
            if matches!(call, KernelCall::SampleVerify(_)) {
                self.windows.0.lock().unwrap().insert((rows / window, window));
            }
            if window > self.exact || rows > SPK_STEP_ROWS {
                self.windows.0.lock().unwrap().insert((rows / window, window));
                let limits = (self.exact, SPK_STEP_ROWS);
                return Err(BackendError::Unsupported(format!("{}: {rows} rows, {window} an entry; the limits are {limits:?}", call.family())));
            }
        }
        self.inner.launch(call)
    }
    fn max_window_rows(&self) -> u32 {
        self.claims.unwrap_or(EXACT_WINDOW_ROWS)
    }
    /// Launch by launch, so that every launch is seen.
    fn begin_graph(&mut self) -> Result<(), BackendError> {
        Err(BackendError::Unsupported("no capture".into()))
    }
    fn end_graph(&mut self) -> Result<GraphId, BackendError> {
        self.inner.end_graph()
    }
    fn run_graph(&mut self, g: GraphId) -> Result<(), BackendError> {
        self.inner.run_graph(g)
    }
    fn caps(&self) -> &DeviceCaps {
        self.inner.caps()
    }
    fn alloc(&mut self, bytes: u64, class: MemClass) -> Result<Buf, BackendError> {
        self.inner.alloc(bytes, class)
    }
    fn free(&mut self, buf: Buf) {
        self.inner.free(buf)
    }
    fn adopt(&mut self, region: HostRegion, read_only: bool) -> Result<Dev, BackendError> {
        self.inner.adopt(region, read_only)
    }
    fn copy(&mut self, dst: BufSlice, src: BufSlice) -> Result<(), BackendError> {
        self.inner.copy(dst, src)
    }
    fn sync(&mut self) -> Result<(), BackendError> {
        self.inner.sync()
    }
    fn write(&mut self, dst: Dev, data: &[u8]) -> Result<(), BackendError> {
        self.inner.write(dst, data)
    }
    fn read(&mut self, src: Dev, out: &mut [u8]) -> Result<(), BackendError> {
        self.inner.read(src, out)
    }
}

/// Drafts the tokens K = 0 emits, as many as the window has room for: every window is as long as
/// the engine lets it be, and commits every row.
struct AllRight {
    /// A prompt and its answer for each request; the one at work is that of the last prompt.
    truths: Arc<Vec<Vec<TokenId>>>,
    which: usize,
    at: usize,
}

impl HostDrafter for AllRight {
    fn begin(&mut self, prompt: &[TokenId]) {
        self.which = self.truths.iter().position(|t| t.starts_with(prompt)).expect("a prompt with a known answer");
        self.at = prompt.len();
    }
    fn extend(&mut self, emitted: &[TokenId]) {
        self.at += emitted.len();
    }
    fn propose(&mut self, out: &mut [TokenId]) -> usize {
        let truth = &self.truths[self.which];
        let left = &truth[self.at.min(truth.len())..];
        let n = out.len().min(left.len());
        out[..n].copy_from_slice(&left[..n]);
        n
    }
    fn observe(&mut self, drafted: usize, accepted: usize, refused: bool) {
        assert!(accepted == drafted && !refused, "every draft was the token K = 0 emits");
    }
}

struct Setup {
    recipe: RecipeId,
    exact: u32,
    claims: Option<u32>,
    default_k: u8,
    head: HeadConfig,
    slots: u32,
    /// The tokens of each prompt and of K = 0's answer to it, for the host drafter; none without one.
    truths: Vec<Vec<TokenId>>,
}

/// An engine whose architecture and configuration allow 7 drafts, on a backend that computes
/// `exact` rows of an entry; the windows it ran; and the memory behind the backend, whose lock holds
/// the engine up.
fn open(s: Setup) -> (Engine, Windows, SharedBackend) {
    let store = Arc::new(MemStore::from_bytes(artifact(s.recipe)).unwrap());
    let arch = arch_with_window(store.as_ref(), &RouterConfig::default(), WindowLimits::for_k(7).unwrap()).unwrap();
    let mut shared = SharedBackend::new();
    let pool_cfg = PoolConfig { slots: s.slots, capacity_tokens: 1024, checkpoint_budget: 64 << 20, turn_keep: 8 };
    let pool = HostStatePool::new(arch.state_geometry(), pool_cfg, &mut shared).unwrap();
    let windows = Windows::default();
    let backend = RowLimited { inner: shared.clone(), exact: s.exact, claims: s.claims, windows: windows.clone() };
    let cfg = EngineConfig { max_context: 1024, default_k: s.default_k, head: s.head, ..Default::default() };
    assert_eq!(cfg.host_drafts.max_k, 7, "the default asks for windows of 8 rows");
    let truths = Arc::new(s.truths);
    let host = (!truths.is_empty())
        .then(|| Arc::new(move || Box::new(AllRight { truths: truths.clone(), which: 0, at: 0 }) as Box<dyn HostDrafter>) as HostDrafterFactory);
    let parts = EngineParts { arch, weights: store, backend: Box::new(backend), pool: Box::new(pool) };
    (Engine::open_with_drafter(cfg, parts, host).unwrap(), windows, shared)
}

fn run(e: &Engine, prompt: &[TokenId], n: u32) -> Vec<Event> {
    e.submit(fixed(prompt, n)).unwrap().collect_blocking()
}

/// Tokens of each program: the first token, then the steps.
fn token_events(ev: &[Event]) -> Vec<usize> {
    ev.iter().filter_map(|e| if let Event::Tokens { ids, .. } = e { Some(ids.len()) } else { None }).collect()
}

fn screen(on: bool) -> HeadConfig {
    HeadConfig { screen: on, ..Default::default() }
}

/// W-1: on kernels that are exact up to 4 rows, an engine asked for 7 host drafts runs windows of
/// 4 rows, screened or not, for both recipes, alone and beside the MTP drafter; every launch stays
/// inside the limit and the tokens are those of K = 0.
#[test]
fn w1_host_windows_stay_inside_the_rows_the_backend_computes_exactly() {
    for recipe in [RecipeId::W25_INT4_MXFP8, RecipeId::MXFP4] {
        let base = rig_with(RigOptions { recipe, ..Default::default() });
        let prompt = long_prompt(&base, 40);
        let want = emitted_tokens(&base.run(fixed(&prompt, 41)));
        let truth = [prompt.clone(), want.clone()].concat();
        for (screened, default_k) in [(false, 0), (true, 0), (false, 2), (true, 2)] {
            let at = format!("recipe {recipe:?}, screen {screened}, K = {default_k}");
            let (e, windows, _) = open(Setup { recipe, exact: 4, claims: Some(4), default_k, head: screen(screened), slots: 1, truths: vec![truth.clone()] });
            assert_eq!((e.info().max_k, e.info().max_host_k), (2, 3), "{at}: what the engine says it runs");
            let ev = run(&e, &prompt, 41);
            assert_eq!(finish_reason(&ev), Some(FinishReason::Length), "{at}: {:?}", ev.last());
            assert_eq!(emitted_tokens(&ev), want, "{at}");
            // The first token, then ten windows that commit all four rows.
            let steps = token_events(&ev);
            assert_eq!(steps, [vec![1], vec![4; 10]].concat(), "{at}");
            assert_eq!(windows.all(), [(1, 1), (1, 4)], "{at}");
        }
    }
}

/// W-2: what the limit prevents. The same kernels behind a backend that claims 8 rows: the first
/// host window is wider than they take, and the engine fails.
#[test]
fn w2_without_the_limit_the_first_wide_window_fails_the_engine() {
    let base = rig();
    let prompt = long_prompt(&base, 40);
    let want = emitted_tokens(&base.run(fixed(&prompt, 41)));
    let truth = [prompt.clone(), want].concat();
    let (e, windows, _) =
        open(Setup { recipe: RecipeId::W25_INT4_MXFP8, exact: 4, claims: Some(8), default_k: 0, head: screen(true), slots: 1, truths: vec![truth] });
    assert_eq!(e.info().max_host_k, 7);
    let ev = run(&e, &prompt, 41);
    assert!(matches!(ev.last(), Some(Event::Failed(_))), "{:?}", ev.last());
    assert_eq!((token_events(&ev), windows.all()), (vec![1], vec![(1, 1), (1, 8)]), "the first token, then a window of 8 rows");
}

/// W-3: a backend that does not say how many rows its kernels compute exactly — the CUDA backend
/// is one — is held to the four its window kernels were written for.
#[test]
fn w3_a_backend_that_says_nothing_gets_four_rows() {
    let base = rig();
    let prompt = long_prompt(&base, 21);
    let want = emitted_tokens(&base.run(fixed(&prompt, 30)));
    let truth = [prompt.clone(), want.clone()].concat();
    let (e, windows, _) =
        open(Setup { recipe: RecipeId::W25_INT4_MXFP8, exact: 4, claims: None, default_k: 2, head: screen(true), slots: 1, truths: vec![truth] });
    assert_eq!((e.info().max_k, e.info().max_host_k), (2, 3));
    assert_eq!(emitted_tokens(&run(&e, &prompt, 30)), want);
    assert_eq!(windows.widest(), 4);
}

/// W-4: the limit holds for the MTP drafter's windows as for the host's, and a limit of one row
/// turns speculation off: no host drafter is asked, and no request is refused.
#[test]
fn w4_the_limit_bounds_the_mtp_drafter_too() {
    let base = rig();
    let prompt = long_prompt(&base, 33);
    let want = emitted_tokens(&base.run(fixed(&prompt, 40)));
    let truth = [prompt.clone(), want.clone()].concat();
    for (rows, max_k, max_host_k) in [(1, 0, 0), (2, 1, 1), (3, 2, 2)] {
        for truths in [vec![], vec![truth.clone()]] {
            let host = !truths.is_empty();
            let setup = Setup { recipe: RecipeId::W25_INT4_MXFP8, exact: rows, claims: Some(rows), default_k: 2, head: screen(true), slots: 1, truths };
            let (e, windows, _) = open(setup);
            let at = format!("{rows} rows, host drafter {host}");
            assert_eq!((e.info().max_k, e.info().max_host_k), (max_k, if host { max_host_k } else { 0 }), "{at}");
            let ev = run(&e, &prompt, 40);
            assert_eq!(finish_reason(&ev), Some(FinishReason::Length), "{at}: {:?}", ev.last());
            assert_eq!(emitted_tokens(&ev), want, "{at}");
            assert_eq!(windows.widest(), rows, "{at}: windows as long as the limit allows");
        }
    }
}

/// W-5: the guard below the clamp. A program bound with scratch for 4 rows refuses a window of 5
/// before it launches anything, so a window the clamp missed is an error, never other tokens.
#[test]
fn w5_the_program_refuses_a_window_it_has_no_scratch_for() {
    let store = MemStore::from_bytes(artifact(RecipeId::W25_INT4_MXFP8)).unwrap();
    let arch = arch_with_window(&store, &RouterConfig::default(), WindowLimits::for_k(7).unwrap()).unwrap();
    let mut backend = SharedBackend::new();
    let limits = Limits { max_prefill_rows: 64, max_step_rows: EXACT_WINDOW_ROWS, max_step_entries: 1, max_context: 1024 };
    let mut scratch = ScratchMap { control: ControlAddrs::default(), ..Default::default() };
    for (name, bytes) in arch.scratch_plan(&limits).buffers {
        scratch.buffers.insert(name, backend.alloc(bytes, MemClass::Scratch).unwrap());
    }
    let bound = arch.bind(&store, &scratch, store.recipe()).unwrap();
    for k in 4..=7 {
        for drafter in [Drafter::Off, Drafter::Track] {
            let shape = StepShape { entries: 1, k, head: HeadMode::Full, part: StepPart::Whole, drafter };
            assert!(bound.emit_step(shape, &mut backend).is_err(), "K = {k}");
        }
    }
    assert!(backend.0.lock().unwrap().launch_counts().is_empty(), "nothing was launched");
}

/// W-6: the slots of a program share its rows. While N streams decode with host windows of up to
/// `exact` rows, each has `min(exact, ⌊24 ÷ N⌋)`; no program has more rows than the kernels take, and
/// every stream gets the tokens of K = 0 — beside the MTP drafter too, whose windows run between.
#[test]
fn w6_the_slots_of_a_program_share_its_rows() {
    let base = rig();
    let prompts: Vec<Vec<TokenId>> = (0..8).map(|i| base.prompt(&format!("{i}: the quick brown fox number {i} jumps over the lazy dog"))).collect();
    let answers: Vec<Vec<TokenId>> = prompts.iter().map(|p| emitted_tokens(&base.run(fixed(p, 120)))).collect();
    let truths: Vec<Vec<TokenId>> = prompts.iter().zip(&answers).map(|(p, a)| [&p[..], a].concat()).collect();
    for (exact, streams, rows) in [(8, 1, 8), (8, 2, 8), (8, 3, 8), (8, 4, 6), (8, 5, 4), (8, 8, 3), (4, 3, 4), (4, 6, 4), (4, 8, 3)] {
        for default_k in [0, 2] {
            let at = format!("{streams} streams, windows of {exact} rows at most, K = {default_k}");
            let setup = Setup { recipe: RecipeId::W25_INT4_MXFP8, exact, claims: Some(exact), default_k, head: screen(true), slots: 8, truths: truths.clone() };
            let (e, windows, memory) = open(setup);
            // The engine admits all of them before its first program.
            let held = memory.0.lock().unwrap();
            let gs: Vec<_> = prompts[..streams as usize].iter().map(|p| e.submit(fixed(p, 120)).unwrap()).collect();
            drop(held);
            for (g, want) in gs.into_iter().zip(&answers) {
                assert_eq!(&emitted_tokens(&g.collect_blocking()), want, "{at}");
            }
            let ran = windows.all();
            assert!(ran.iter().all(|&(entries, window)| window <= exact && entries * window <= SPK_STEP_ROWS), "{at}: {ran:?}");
            assert!(ran.contains(&(streams, rows)), "{at}: {ran:?}");
            assert!(!ran.iter().any(|w| w.0 == streams && w.1 > rows), "{at}: {ran:?}");
        }
    }
}

/// The rows of a program the engine plans with are those the device's runtime is built for.
#[test]
fn the_rows_of_a_program_are_the_device_runtime_s() {
    let header = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../sparkplug-cuda/shim/rt_internal.h");
    let text = std::fs::read_to_string(header).unwrap();
    let define = text.lines().find_map(|l| l.strip_prefix("#define SPK_STEP_ROWS ")).expect("the runtime's bound");
    assert_eq!(define.trim().parse(), Ok(SPK_STEP_ROWS));
}

/// The limit the engine assumes against the kernels as they are written: every bound on the rows
/// of a window they name is at least the trait's default. A kernel that takes fewer rows has to
/// lower it; kernels that take more leave this test passing until the backend claims them.
#[test]
fn the_default_is_within_the_bounds_the_cuda_kernels_name() {
    let cuda = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../sparkplug-cuda");
    let bounds = [
        ("include/sparkplug_m2.h", "SPK_M2_SCREEN_ROWS = "),
        ("kernels/k03_linear.cu", "kU4MaxRows = "),
        ("kernels/k06_experts.cu", "kLineRows = "),
        ("kernels/k11_dsa.cu", "kSmqaDecodeRows = "),
    ];
    let mut found = 0;
    for (file, name) in bounds {
        let Ok(text) = std::fs::read_to_string(cuda.join(file)) else { continue };
        let Some(at) = text.find(name) else { continue };
        let digits: String = text[at + name.len()..].chars().take_while(char::is_ascii_digit).collect();
        let rows: u32 = digits.parse().unwrap_or_else(|_| panic!("{file}: {name}{digits:?}"));
        assert!(rows >= EXACT_WINDOW_ROWS, "{file}: {name}{rows}, below the default of {EXACT_WINDOW_ROWS} rows");
        found += 1;
    }
    assert!(found > 0, "none of the bounds is where it was: check EXACT_WINDOW_ROWS against the kernels");
}
