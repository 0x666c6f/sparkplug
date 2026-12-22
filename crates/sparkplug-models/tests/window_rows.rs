//! W-1, W-2 and W-5: the rows of a window, and of a step program, against the rows a backend computes
//! exactly (finding P1-6 of the version 1 review).
//!
//! The reference backend computes every row on its own, so it hides what the CUDA kernels do with more
//! than they were written for: K13's screens refuse the call, and K03, K06 and K12 hand it to kernels
//! that round or sum in another order. Here a decode launch that is too wide is an error, whatever its
//! family. An engine has to keep every window and every program inside the bounds, the MTP drafter's and
//! the host's, and to emit the tokens of K = 0.
mod common;

use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::Arc;

use common::*;
use sparkplug_core::arch::{ControlAddrs, Drafter, HeadMode, Limits, ModelArch, ScratchMap, StepPart, StepShape};
use sparkplug_core::backend::{Backend, KernelCall, MemClass, SPK_MAX_ENTRIES};
use sparkplug_core::engine::{emitted_tokens, Event, GenerateRequest, HeadConfig, RouterConfig, EXACT_WINDOW_ROWS};
use sparkplug_core::ids::RecipeId;
use sparkplug_core::testing::{CallFilter, SharedBackend};
use sparkplug_core::WeightStore;
use sparkplug_format::MemStore;
use sparkplug_models::arch_from_store;

/// Rows of a step program that K03's batch kernels and K13 take: `SPK_STEP_ROWS` of the CUDA backend.
const STEP_ROWS: u32 = 24;

/// Rows of each entry, as far as the call says, and of all entries of a launch of the decode kernels;
/// `None` for the launches of a prefill pass.
fn decode_rows(call: &KernelCall<'_>) -> Option<(u32, u32)> {
    let (own, all) = match call {
        KernelCall::EmbedGather(a) if a.ids == 0 => (a.entry_rows, a.rows),
        KernelCall::LinearDecode(a) => (1, a.rows),
        KernelCall::W25Decode(a) => (1, a.rows),
        KernelCall::GdpDecode(a) => (a.entry_rows, a.rows),
        KernelCall::DsaIndex(a) if a.from_ctl != 0 => (a.entry_rows, a.rows),
        KernelCall::HeadScreen(a) => (a.entry_rows, a.rows),
        KernelCall::SampleVerify(a) => (a.entry_rows, a.rows),
        _ => return None,
    };
    // 0: all rows are one entry's.
    Some((if own == 0 { all } else { own }, all))
}

/// The widest decode launch so far: rows of an entry, and of all.
#[derive(Clone, Default)]
struct Widest(Arc<[AtomicU32; 2]>);

impl Widest {
    /// Fails launches of windows of more than `own` rows and of programs of more than `all`.
    fn limit(&self, own: u32, all: u32) -> CallFilter {
        let seen = self.0.clone();
        Box::new(move |c: &KernelCall<'_>| {
            let Some(rows) = decode_rows(c) else { return false };
            seen[0].fetch_max(rows.0, Ordering::SeqCst);
            seen[1].fetch_max(rows.1, Ordering::SeqCst);
            rows.0 > own || rows.1 > all
        })
    }
    fn rows(&self) -> (u32, u32) {
        (self.0[0].load(Ordering::SeqCst), self.0[1].load(Ordering::SeqCst))
    }
}

/// W-1: an engine asked for 7 host drafts runs windows and programs that the kernels compute exactly,
/// screened or not, for both recipes, alone and beside the MTP drafter, for one slot and for eight; and
/// the tokens are those of K = 0.
#[test]
fn w1_windows_and_programs_stay_inside_the_rows_the_backend_computes_exactly() {
    for recipe in [RecipeId::W25_INT4_MXFP8, RecipeId::MXFP4] {
        let base = rig_with(RigOptions { recipe, ..Default::default() });
        let prompts = (0..8).map(|i| base.prompt(&format!("{i}: conversation number {i}")));
        let requests: Vec<GenerateRequest> = prompts.map(|p| fixed(&p, 28)).collect();
        let want: Vec<_> = requests.iter().map(|q| emitted_tokens(&base.run(q.clone()))).collect();
        let whole: Vec<_> = requests.iter().zip(&want).map(|(q, w)| [q.prompt.clone(), w.clone()].concat()).collect();
        for (screened, default_k) in [(false, 0), (true, 0), (false, 2), (true, 2)] {
            for slots in [1, 8] {
                let at = format!("recipe {recipe:?}, screen {screened}, K = {default_k}, {slots} slots");
                let (widest, on) = (Widest::default(), Arc::new(AtomicBool::new(true)));
                let (host, log) = directed(&whole, proposals(&[(7, 7)]));
                let r = rig_with(RigOptions {
                    recipe,
                    slots,
                    default_k,
                    head: HeadConfig { screen: screened, ..Default::default() },
                    pause_on: Some(armed(&on, prefill_start())),
                    fail_on: Some(widest.limit(EXACT_WINDOW_ROWS, STEP_ROWS)),
                    host: Some(host),
                    ..Default::default()
                });
                assert_eq!(r.engine.config().host_drafts.max_k, 7, "the default asks for windows of 8 rows");
                let window = 1 + r.engine.info().max_host_k as u32;
                assert!(window <= EXACT_WINDOW_ROWS, "{at}: {window} rows, says the engine");
                for (i, g) in start_together(&r, &on, &requests[..slots as usize]).into_iter().enumerate() {
                    let ev = g.collect_blocking();
                    assert_eq!(emitted_tokens(&ev), want[i], "{at}: {:?}", ev.last());
                    // The first token, then nine windows that commit all three rows.
                    assert_eq!(token_events(&ev), [vec![1], vec![3; 9]].concat(), "{at}");
                }
                assert_eq!(widest.rows(), (window, window * slots), "{at}: the widest launch");
                assert!(log.observed().0 > 0);
            }
        }
    }
}

/// W-2: what the bounds prevent. On kernels that take a row less, the first window of three rows, or the
/// first program of eight of them, fails the engine.
#[test]
fn w2_a_window_or_a_program_that_is_too_wide_fails_the_engine() {
    let base = rig();
    let requests: Vec<GenerateRequest> = (0..8).map(|i| fixed(&base.prompt(&format!("{i}: conversation number {i}")), 28)).collect();
    for (slots, own, all) in [(1, 2, STEP_ROWS), (8, EXACT_WINDOW_ROWS, STEP_ROWS - 1)] {
        let (widest, on) = (Widest::default(), Arc::new(AtomicBool::new(true)));
        let r = rig_with(RigOptions {
            slots,
            default_k: 2,
            pause_on: Some(armed(&on, prefill_start())),
            fail_on: Some(widest.limit(own, all)),
            ..Default::default()
        });
        for g in start_together(&r, &on, &requests[..slots as usize]) {
            let ev = g.collect_blocking();
            assert!(matches!(ev.last(), Some(Event::Failed(_))), "{slots} slots: {:?}", ev.last());
        }
        assert_eq!(widest.rows(), (3, 3 * slots), "{slots} slots: windows of three rows");
    }
}

/// W-5: the guard below the engine's bounds. A program bound with scratch for two entries of three rows
/// refuses more before it launches anything, and so it does a window whose rows the state ring cannot
/// hold: what the engine missed is an error, never other tokens.
#[test]
fn w5_the_program_refuses_rows_it_has_no_scratch_for() {
    let store = MemStore::from_bytes(artifact(RecipeId::W25_INT4_MXFP8)).unwrap();
    let arch = arch_from_store(&store, &RouterConfig::default()).unwrap();
    let mut backend = SharedBackend::new();
    let limits = Limits { max_prefill_rows: 64, max_step_rows: 3, max_step_entries: 2, max_context: 1024 };
    let mut scratch = ScratchMap { control: ControlAddrs::default(), ..Default::default() };
    for (name, bytes) in arch.scratch_plan(&limits).buffers {
        scratch.buffers.insert(name, backend.alloc(bytes, MemClass::Scratch).unwrap());
    }
    let bound = arch.bind(&store, &scratch, store.recipe()).unwrap();
    for (entries, k) in [(3, 2), (4, 1), (7, 0), (1, 3), (1, 7), (0, 0)] {
        for drafter in [Drafter::Off, Drafter::Track] {
            let shape = StepShape { entries, k, head: HeadMode::Full, part: StepPart::Whole, drafter };
            assert!(bound.emit_step(shape, &mut backend).is_err(), "{entries} entries at K = {k}");
        }
    }
    assert!(backend.0.lock().unwrap().launch_counts().is_empty(), "nothing was launched");
}

/// The bounds the engine keeps to, against the kernels as they are written: every bound on the rows of a
/// window or of a program that they name is at least what the engine makes. A kernel that takes fewer has
/// to lower the engine's bound; kernels that take more leave this test passing until the engine uses it.
#[test]
fn the_default_is_within_the_bounds_the_cuda_kernels_name() {
    let cuda = Path::new(env!("CARGO_MANIFEST_DIR")).join("../sparkplug-cuda");
    let program = SPK_MAX_ENTRIES * 3;
    assert_eq!(program, STEP_ROWS, "eight windows at K = 2");
    let bounds = [
        ("include/sparkplug_m2.h", "SPK_M2_SCREEN_ROWS = ", EXACT_WINDOW_ROWS),
        ("kernels/k03_linear.cu", "kU4MaxRows = ", EXACT_WINDOW_ROWS),
        ("kernels/k06_experts.cu", "kLineRows = ", EXACT_WINDOW_ROWS),
        ("kernels/k11_dsa.cu", "kSmqaDecodeRows = ", EXACT_WINDOW_ROWS),
        ("kernels/k09_decode.cu", "kMaxRows = ", EXACT_WINDOW_ROWS),
        // K09 stores the state after a window's first row, and of the rows behind it only what changed.
        // The next step replays these up to the last row kept: a window has as many as rows, less one.
        ("kernels/k09_decode.cu", "kMaxChain = ", EXACT_WINDOW_ROWS - 1),
        ("shim/rt_internal.h", "#define SPK_STEP_ROWS ", program),
        ("kernels/k06_experts.cu", "kStepRows = ", program),
    ];
    for (file, name, least) in bounds {
        let text = std::fs::read_to_string(cuda.join(file)).unwrap_or_else(|e| panic!("{file}: {e}"));
        let at = text.find(name).unwrap_or_else(|| panic!("{file} has no {name:?} any more: check what bounds the rows there"));
        let digits: String = text[at + name.len()..].chars().take_while(char::is_ascii_digit).collect();
        let rows: u32 = digits.parse().unwrap_or_else(|_| panic!("{file}: {name}{digits:?}"));
        assert!(rows >= least, "{file}: {name}{rows}, and the engine makes {least}");
    }
}
