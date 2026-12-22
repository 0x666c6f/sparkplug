//! W-1, W-2 and W-4…W-6: the rows of a window, and of a step program, against the rows a backend computes
//! exactly (finding P1-6 of the version 1 review).
//!
//! The reference backend computes every row on its own, so it hides what the CUDA kernels do with more
//! than they were written for: refuse the call, or hand it to kernels that round or sum in another order.
//! Here a decode launch that is too wide is an error, whatever its family. An engine has to keep every
//! window and every program inside the bounds, the MTP drafter's and the host's, and to emit the tokens of
//! K = 0.
mod common;

use std::collections::BTreeSet;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex};

use common::*;
use sparkplug_core::arch::{ControlAddrs, Drafter, HeadMode, Limits, ModelArch, ScratchMap, StepPart, StepShape, WindowLimits};
use sparkplug_core::backend::{smqa_parts_floats, Backend, KernelCall, MemClass, EXACT_WINDOW_ROWS, SPK_STEP_ROWS};
use sparkplug_core::engine::{drafts_for_rows, emitted_tokens, Event, GenerateRequest, HeadConfig, RouterConfig};
use sparkplug_core::ids::RecipeId;
use sparkplug_core::testing::{CallFilter, SharedBackend};
use sparkplug_core::WeightStore;
use sparkplug_format::MemStore;
use sparkplug_models::arch_from_store;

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
/// the tokens are those of K = 0. A window ends where the first of three bounds does: the state ring,
/// which for version 1's windows has four entries, the rows the backend says it computes exactly, and the
/// rows of a program.
#[test]
fn w1_windows_and_programs_stay_inside_the_rows_the_backend_computes_exactly() {
    let ring = |entries: u8| WindowLimits::for_k(entries - 2).unwrap();
    for (recipe, window, window_rows, longest) in [
        (RecipeId::W25_INT4_MXFP8, WindowLimits::V1, None, 3),
        (RecipeId::MXFP4, WindowLimits::V1, None, 3),
        // A backend that does not say how many rows it takes, and one that takes them all.
        (RecipeId::W25_INT4_MXFP8, ring(9), Some(EXACT_WINDOW_ROWS), EXACT_WINDOW_ROWS),
        (RecipeId::MXFP4, ring(9), None, WindowLimits::MAX_ROWS),
    ] {
        let base = rig_with(RigOptions { recipe, ..Default::default() });
        let prompts = (0..8).map(|i| base.prompt(&format!("{i}: conversation number {i}")));
        let requests: Vec<GenerateRequest> = prompts.map(|p| fixed(&p, 28)).collect();
        let want: Vec<_> = requests.iter().map(|q| emitted_tokens(&base.run(q.clone()))).collect();
        let whole: Vec<_> = requests.iter().zip(&want).map(|(q, w)| [q.prompt.clone(), w.clone()].concat()).collect();
        for (screened, default_k) in [(false, 0), (true, 0), (false, 2), (true, 2)] {
            for slots in [1, 8] {
                let at = format!("recipe {recipe:?}, {window:?}, {window_rows:?} rows, screen {screened}, K = {default_k}, {slots} slots");
                let (widest, on) = (Widest::default(), Arc::new(AtomicBool::new(true)));
                let (host, log) = directed(&whole, proposals(&[(7, 7)]));
                let r = rig_with(RigOptions {
                    recipe,
                    slots,
                    default_k,
                    head: HeadConfig { screen: screened, ..Default::default() },
                    pause_on: Some(armed(&on, prefill_start())),
                    fail_on: Some(widest.limit(longest, SPK_STEP_ROWS)),
                    host: Some(host),
                    window,
                    window_rows,
                    program_rows: Some(SPK_STEP_ROWS),
                    ..Default::default()
                });
                assert_eq!(r.engine.config().host_drafts.max_k, 7, "the default asks for windows of 8 rows");
                let (max_k, max_host_k) = (r.engine.info().max_k as u32, r.engine.info().max_host_k as u32);
                assert_eq!((max_k, 1 + max_host_k), ((longest - 1).min(window.max_k as u32), longest), "{at}: says the engine");
                // What a window has in a program over all the slots. One that runs a round ahead of the others
                // is alone at first, and may have more.
                let rows = longest.min(1 + drafts_for_rows(slots as usize, SPK_STEP_ROWS as usize) as u32);
                for (i, g) in start_together(&r, &on, &requests[..slots as usize]).into_iter().enumerate() {
                    let ev = g.collect_blocking();
                    assert_eq!(emitted_tokens(&ev), want[i], "{at}: {:?}", ev.last());
                    // The first token, then windows that commit all their rows, and one of what is left.
                    let windows = token_events(&ev)[1..].to_vec();
                    let full = windows.iter().rev().skip(1).all(|&n| (rows..=longest).contains(&(n as u32)));
                    assert!(full && windows.len() <= 27usize.div_ceil(rows as usize), "{at}: {windows:?}");
                }
                let (own, all) = widest.rows();
                assert!((rows..=longest).contains(&own) && all == rows * slots, "{at}: the widest launch has {own} rows of a slot and {all} in all");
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
    for (slots, own, all) in [(1, 2, SPK_STEP_ROWS), (8, EXACT_WINDOW_ROWS, 8 * 3 - 1)] {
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

/// W-4: a backend that computes fewer rows exactly than version 1's windows have bounds the MTP drafter's
/// as it does the host's. With one row nobody drafts, and a request that asks for drafts still runs.
#[test]
fn w4_the_rows_of_the_backend_bound_the_mtp_drafter_too() {
    let base = rig();
    let request = GenerateRequest { k: Some(2), ..fixed(&long_prompt(&base, 33), 40) };
    let want = emitted_tokens(&base.run(GenerateRequest { k: Some(0), ..request.clone() }));
    let whole = [request.prompt.clone(), want.clone()].concat();
    for rows in 1..=3 {
        for by_host in [false, true] {
            let at = format!("{rows} rows, host drafts: {by_host}");
            let widest = Widest::default();
            let (host, log) = directed(std::slice::from_ref(&whole), proposals(&[(7, 7)]));
            let r = rig_with(RigOptions {
                default_k: 2,
                fail_on: Some(widest.limit(rows, rows)),
                host: by_host.then_some(host),
                window_rows: Some(rows),
                ..Default::default()
            });
            let (max_k, max_host_k) = (r.engine.info().max_k as u32, r.engine.info().max_host_k as u32);
            assert_eq!((max_k, max_host_k), (rows - 1, rows - 1), "{at}: says the engine");
            let ev = r.run(request.clone());
            assert_eq!(emitted_tokens(&ev), want, "{at}: {:?}", ev.last());
            assert_eq!(widest.rows(), (rows, rows), "{at}: windows as long as the backend allows");
            assert_eq!(log.observed().0 > 0, by_host && rows > 1, "{at}");
        }
    }
}

#[test]
fn scratch_covers_trunk_rows_and_one_draft_row_per_entry() {
    let store = MemStore::from_bytes(artifact(RecipeId::W25_INT4_MXFP8)).unwrap();
    let arch = arch_from_store(&store, &RouterConfig::default()).unwrap();
    let d = &arch.dims;
    for entries in [1, 8, 9, 16] {
        for window in [1, 2, 3, 8] {
            let limits = Limits { max_prefill_rows: 1, max_step_entries: entries, max_step_rows: window, max_program_rows: SPK_STEP_ROWS, max_context: 1024 };
            let buffers: std::collections::HashMap<_, _> = arch.scratch_plan(&limits).buffers.into_iter().collect();
            let rows = (entries * window).min(32);
            assert_eq!(buffers["logits"], u64::from(rows * d.vocab) * 4);
            assert_eq!(buffers["approx"], buffers["logits"]);
            assert_eq!(buffers["attn_parts"], 4 * smqa_parts_floats(rows.max(8), d.idx_topk.div_ceil(32), d.attn_heads, d.head_dim));
            assert_eq!(buffers["mtp_row"], u64::from(entries * 5 * d.d_model) * 2);
            assert_eq!(buffers["mtp_approx"], u64::from(entries * (arch.mtp.unwrap().shortlist + 64)) * 4);
        }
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
    let limits = Limits { max_prefill_rows: 64, max_step_rows: 3, max_step_entries: 2, max_program_rows: SPK_STEP_ROWS, max_context: 1024 };
    let mut scratch = ScratchMap { control: ControlAddrs::default(), ..Default::default() };
    for (name, bytes) in arch.scratch_plan(&limits).buffers {
        scratch.buffers.insert(name, backend.alloc(bytes, MemClass::Scratch).unwrap());
    }
    let bound = arch.bind(&store, &scratch, store.recipe()).unwrap();
    for (entries, k) in [(3, 0), (3, 2), (4, 1), (7, 0), (1, 3), (1, 7), (0, 0)] {
        for drafter in [Drafter::Off, Drafter::Track] {
            let shape = StepShape { entries, k, head: HeadMode::Full, part: StepPart::Whole, drafter };
            assert!(bound.emit_step(shape, &mut backend).is_err(), "{entries} entries at K = {k}");
        }
    }
    assert!(backend.0.lock().unwrap().launch_counts().is_empty(), "nothing was launched");
}

/// W-6: the slots of a program share its rows. While N streams decode with host windows of up to `exact`
/// rows, each has as many as `exact` and the 32 rows of a program over N slots allow, and every stream gets
/// the tokens of K = 0.
#[test]
fn w6_the_slots_of_a_program_share_its_rows() {
    let base = rig();
    let requests: Vec<GenerateRequest> = (0..8).map(|i| fixed(&base.prompt(&format!("{i}: conversation number {i}")), 60)).collect();
    let want: Vec<_> = requests.iter().map(|q| emitted_tokens(&base.run(q.clone()))).collect();
    let whole: Vec<_> = requests.iter().zip(&want).map(|(q, w)| [q.prompt.clone(), w.clone()].concat()).collect();
    for (exact, streams, rows) in [(8, 2, 8), (8, 3, 8), (8, 4, 8), (8, 5, 6), (8, 7, 4), (4, 3, 4), (4, 6, 4), (4, 8, 4)] {
        let at = format!("{streams} streams, windows of {exact} rows at most");
        let (ran, on) = (Arc::new(Mutex::new(BTreeSet::new())), Arc::new(AtomicBool::new(true)));
        let (seen, mut too_wide) = (ran.clone(), Widest::default().limit(exact, SPK_STEP_ROWS));
        let fail_on: CallFilter = Box::new(move |c| {
            if matches!(c, KernelCall::SampleVerify(_)) {
                let (own, all) = decode_rows(c).unwrap();
                seen.lock().unwrap().insert((all / own, own));
            }
            too_wide(c)
        });
        let (host, _) = directed(&whole, proposals(&[(7, 7)]));
        let r = rig_with(RigOptions {
            slots: streams,
            default_k: 2,
            pause_on: Some(armed(&on, prefill_start())),
            fail_on: Some(fail_on),
            host: Some(host),
            window: WindowLimits::for_k(7).unwrap(),
            window_rows: Some(exact),
            program_rows: Some(SPK_STEP_ROWS),
            ..Default::default()
        });
        for (g, want) in start_together(&r, &on, &requests[..streams as usize]).into_iter().zip(&want) {
            let ev = g.collect_blocking();
            assert_eq!(emitted_tokens(&ev), *want, "{at}: {:?}", ev.last());
        }
        let ran = ran.lock().unwrap();
        // A program over fewer of them, before all have begun or once some have ended, has room for more.
        assert_eq!(ran.iter().filter(|p| p.0 == streams).map(|p| p.1).max(), Some(rows), "{at}: {ran:?}");
    }
}

/// A number a source file of the CUDA backend gives a name, there or in its header: `kRows = 4;`,
/// `kRows = SPK_STEP_ROWS;` or `kRows = kMore - 1;`.
fn named(file: &str, name: &str) -> u32 {
    let of = |file: &str| {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../sparkplug-cuda").join(file);
        let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{file}: {e}"));
        let from = text.find(&format!("{name} = "))? + name.len() + 3;
        Some(text[from..].split([';', ',', '}', '\n']).next().unwrap_or_default().trim().to_owned())
    };
    let value = of(file).or_else(|| of("include/sparkplug_cuda.h"));
    let value = value.unwrap_or_else(|| panic!("{file} has no {name:?} any more: check what bounds the rows there"));
    let (what, less) = value.split_once(" - ").unwrap_or((&value, "0"));
    let number = |s: &str| s.trim_end_matches('u').parse::<u32>().ok();
    let less = number(less).unwrap_or_else(|| panic!("{file}: {name} = {value:?}"));
    number(what).unwrap_or_else(|| named(file, what)) - less
}

/// The bounds the engine keeps to, against the kernels as they are written: every bound on the rows of a
/// window or of a program that they name is at least what the engine makes. A kernel that takes fewer has
/// to lower the engine's bound; kernels that take more leave this test passing until the engine uses it.
#[test]
fn the_bounds_of_a_window_are_within_those_the_cuda_kernels_name() {
    // What the CUDA backend says it computes exactly (`Backend::max_window_rows`): a whole control block.
    let lib = std::fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("../sparkplug-cuda/src/lib.rs")).unwrap();
    let says = lib.split("fn max_window_rows(&self) -> u32 {").nth(1).and_then(|body| body.split('}').next()).map(str::trim);
    let device = match says {
        None => EXACT_WINDOW_ROWS,
        Some("sparkplug_core::arch::WindowLimits::MAX_ROWS") => WindowLimits::MAX_ROWS,
        Some(other) => panic!("the CUDA backend says it takes windows of {other:?} rows: tell this test how many these are"),
    };
    assert!(device >= EXACT_WINDOW_ROWS, "fewer than the engine makes for a backend that says nothing");
    let bounds = [
        // The kernels that take the rows of a window in one launch, which is what a backend that says
        // nothing is held to. More rows go to their batch kernels.
        ("include/sparkplug_m2.h", "SPK_M2_SCREEN_ROWS", EXACT_WINDOW_ROWS),
        ("kernels/k03_linear.cu", "kU4MaxRows", EXACT_WINDOW_ROWS),
        ("kernels/k06_experts.cu", "kLineRows", EXACT_WINDOW_ROWS),
        ("kernels/k11_dsa.cu", "kSmqaDecodeRows", device),
        ("kernels/k09_decode.cu", "kMaxRows", device),
        // K09 stores the state after a window's first row, and of the rows behind it only what changed.
        // The next step replays these up to the last row kept: a window has as many as rows, less one.
        ("kernels/k09_decode.cu", "kMaxChain", device - 1),
        ("include/sparkplug_cuda.h", "SPK_STEP_ROWS", SPK_STEP_ROWS),
        ("kernels/k03_batch.cu", "kBatchRows", SPK_STEP_ROWS),
        ("kernels/k06_experts.cu", "kStepRows", SPK_STEP_ROWS),
        ("kernels/k13_screen.cu", "kMaxRows", SPK_STEP_ROWS),
    ];
    for (file, name, least) in bounds {
        let rows = named(file, name);
        assert!(rows >= least, "{file}: {name} is {rows}, and the engine makes {least}");
    }
}
