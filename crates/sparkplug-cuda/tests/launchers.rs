//! The launchers without a device and without nvcc: what they launch, and the calls they refuse.
//!
//! A launcher is host code in a kernel file. [`host_code`] takes the device code out of the files; the host's C++
//! compiler builds the rest, with the real `shim/rt.cpp`, against a stand-in for CUDA (`launchers/cuda_runtime.h`),
//! which writes a launch down instead of running it. `tools/kernel_lab/test_limits.py` holds the grids of launchers
//! that nvcc built against its model of them.
use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::mem::offset_of;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;

use sparkplug_core::backend::*;
use sparkplug_core::layouts::ExpertGeom;
use sparkplug_core::weights::TensorFormat::{self, *};
use sparkplug_cuda::levers::{SPK_M2_FMT_MXFP4_W2T, SPK_M2_HEAD_DRAFT};
use sparkplug_cuda::step_graph::glue::SpkSgArgs;
use sparkplug_cuda::vision::*;

#[path = "launchers/source.rs"]
mod source;
use source::{body, without_comments};

/// A kernel file as the host compiler takes it, every line where it was: a kernel only says its name, any other
/// function of the device is only declared, and `k<<<grid, …>>>(…)` is `launch(k, grid, …)(…)`.
fn host_code(file: &str) -> String {
    let text = without_comments(file);
    let (mut out, mut rest) = (String::new(), text.as_str());
    while let Some(at) = ["__global__ ", "__device__ "].iter().filter_map(|mark| rest.find(mark)).min() {
        let line = rest[..at].rfind('\n').map_or(0, |end| end + 1);
        let host = rest[line..].starts_with('#') || rest[line..at].contains("__host__");
        let (before, function) = rest.split_at(at);
        out += before;
        let Some(body) = body(function).filter(|_| !host) else {
            out += &function[..1];
            rest = &function[1..];
            continue;
        };
        let declaration = &function[..body.start];
        out += declaration;
        if function.starts_with("__global__") {
            let name = declaration.split(|c: char| !c.is_alphanumeric() && c != '_').find(|word| word.starts_with("k_"));
            // A kernel of K10's prefill also says the record layout in its argument.
            let layout = if declaration.contains("(GdpP p)") { " laid_out(p.rech, p.voff);" } else { "" };
            // A kernel of K03 that takes nothing else also says its window.
            let layout = if declaration.contains("(LinP p)") { " windowed(p.x, p.y, p.m);" } else { layout };
            out += &format!("{{ ran(\"{}\");{layout} }}", name.unwrap_or_else(|| panic!("a kernel without a name: {declaration}")));
        } else {
            out.push(';');
        }
        out.extend(function[body.clone()].chars().filter(|&c| c == '\n'));
        rest = &function[body.end..];
    }
    out += rest;
    while let Some(open) = out.find("<<<") {
        let kernel = out[..open].rfind(char::is_whitespace).map_or(0, |space| space + 1);
        let close = open + out[open..].find(">>>").expect("the end of a launch");
        out.replace_range(close..close + 3, ")");
        let launch = format!("launch({}, ", &out[kernel..open]);
        out.replace_range(kernel..open + 3, &launch);
    }
    out
}

unsafe extern "C" {
    fn dlopen(file: *const c_char, mode: c_int) -> *mut c_void;
    fn dlsym(library: *mut c_void, name: *const c_char) -> *mut c_void;
}

/// All launchers and the runtime in a shared library, built and loaded once.
fn library() -> usize {
    static LIBRARY: OnceLock<usize> = OnceLock::new();
    *LIBRARY.get_or_init(|| {
        let (krate, dir) = (Path::new(env!("CARGO_MANIFEST_DIR")), tempfile::tempdir().unwrap());
        let mut sources = vec![krate.join("tests/launchers/shim.cpp")];
        for file in std::fs::read_dir(krate.join("kernels")).unwrap() {
            let (from, to) = (file.as_ref().unwrap().path(), dir.path().join(file.unwrap().file_name()));
            std::fs::write(&to, host_code(&std::fs::read_to_string(&from).unwrap())).unwrap();
            if to.extension().is_some_and(|x| x == "cu") {
                sources.push(to);
            }
        }
        let compiler = || {
            let mut c = Command::new(std::env::var_os("CXX").unwrap_or_else(|| "c++".into()));
            c.current_dir(krate).args(["-std=c++17", "-O0", "-w", "-fPIC", "-Itests/launchers", "-Iinclude", "-Ishim", "-Ikernels"]);
            c
        };
        let run = |c: &mut Command| {
            let out = c.output().unwrap_or_else(|e| panic!("these tests need a host C++17 compiler: {c:?}: {e}"));
            assert!(out.status.success(), "{c:?}\n{}", String::from_utf8_lossy(&out.stderr));
        };
        let object = |source: &PathBuf| dir.path().join(source.file_name().unwrap()).with_extension("o");
        std::thread::scope(|s| {
            for source in &sources {
                s.spawn(move || run(compiler().args(["-x", "c++", "-c"]).arg(source).arg("-o").arg(object(source))));
            }
        });
        let file = dir.path().join("launchers.so");
        run(compiler().arg("-shared").args(sources.iter().map(object)).arg("-o").arg(&file));
        let file = CString::new(file.to_str().unwrap()).unwrap();
        // SAFETY: the library just built; what it runs when it is loaded are the constructors of a map and a mutex.
        let library = unsafe { dlopen(file.as_ptr(), 2) }; // RTLD_NOW
        assert!(!library.is_null(), "{file:?} does not load");
        library as usize
    })
}

/// A function of the library as the function pointer `F`.
fn function<F: Copy>(name: &str) -> F {
    let symbol = CString::new(name).unwrap();
    // SAFETY: the library is never closed, and `F` is a function pointer: an address, like the symbol.
    unsafe {
        let at = dlsym(library() as *mut c_void, symbol.as_ptr());
        assert!(!at.is_null(), "{name} is not in the library");
        std::mem::transmute_copy(&at)
    }
}

/// What a launcher made of a call.
#[derive(Debug, PartialEq)]
struct Outcome {
    status: i32,
    error: String,
    kernels: Vec<&'static str>,
}

/// The words of an argument struct.
fn words<A: Copy>(args: &A) -> Vec<u64> {
    assert_eq!((size_of::<A>() % 8, align_of::<A>()), (0, 8));
    // SAFETY: as many words as the struct has, all of them initialized: it is #[repr(C)], and its padding has names.
    unsafe { std::slice::from_raw_parts(std::ptr::from_ref(args).cast(), size_of::<A>() / 8) }.to_vec()
}

/// Calls a launcher as the backend does, on a runtime of its own.
fn call(launcher: &str, args: &[u64]) -> Outcome {
    call_with(launcher, args, None)
}

/// [`call`] on a runtime that has been handed `scratch` (an address and its bytes) for K04's FP8 path first.
fn call_with(launcher: &str, args: &[u64], scratch: Option<(Dev, u64)>) -> Outcome {
    type Rt = *mut c_void;
    let fp8: unsafe extern "C" fn(Rt, *mut c_void, u64) -> i32 = function("spk_rt_linear_fp8");
    let create: unsafe extern "C" fn(u32, *mut Rt) -> i32 = function("spk_rt_create");
    let destroy: unsafe extern "C" fn(Rt) = function("spk_rt_destroy");
    let last_error: unsafe extern "C" fn(Rt) -> *const c_char = function("spk_rt_last_error");
    let launch: unsafe extern "C" fn(Rt, *const u64) -> i32 = function(launcher);
    let next_launch: unsafe extern "C" fn() -> *const c_char = function("next_launch");
    let (mut rt, mut kernels) = (std::ptr::null_mut(), vec![]);
    // SAFETY: the C interface as src/ffi.rs declares it, on a live runtime of this thread. A launcher reads its
    // arguments and no buffer. A kernel's name is a constant of the library, and null when there is none left.
    unsafe {
        assert_eq!(create(0, &mut rt), SPK_OK);
        if let Some((at, bytes)) = scratch {
            assert_eq!(fp8(rt, at as *mut c_void, bytes), SPK_OK);
        }
        let status = launch(rt, args.as_ptr());
        let error = CStr::from_ptr(last_error(rt)).to_str().unwrap().to_owned();
        while let Some(kernel) = next_launch().as_ref() {
            kernels.push(CStr::from_ptr(kernel).to_str().unwrap());
        }
        destroy(rt);
        Outcome { status, error, kernels }
    }
}

/// `call` launches these kernels.
#[track_caller]
fn launches<A: Copy>(launcher: &str, args: &A, kernels: &[&str]) {
    let got = call(launcher, &words(args));
    assert_eq!((got.status, got.kernels), (SPK_OK, kernels.to_vec()), "{launcher}: {}", got.error);
}

/// `call` is refused with this status, for a reason in these words, before anything is launched.
#[track_caller]
fn refused<A: Copy>(launcher: &str, args: &A, status: i32, reason: &str) {
    let got = call(launcher, &words(args));
    assert!(got.status == status && got.error.contains(reason) && got.kernels.is_empty(), "{launcher}: {got:?}, not {status} for {reason:?}");
}

/// The upper half of every address of [`mem`]: no other word of an argument struct looks like one.
const BUFFER: u64 = 0x77 << 48;

/// A buffer of its own, on a page boundary. No launcher reads one.
fn mem() -> Dev {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    BUFFER | NEXT.fetch_add(1, Ordering::Relaxed) << 32
}

/// The weight, so many bytes further on.
fn moved(w: SpkWeight, bytes: u64) -> SpkWeight {
    SpkWeight { dev: w.dev + bytes, ..w }
}

fn weight(format: TensorFormat, n: u32, k: u32) -> SpkWeight {
    let (codes, stride) = (n as u64 * k as u64, |group: u32| (k / 32 * group).next_multiple_of(128) as u64);
    let (stride_bytes, bytes) = match format {
        Int4G32T16 => (stride(296), n as u64 / 16 * stride(296)),
        Mxfp8T16 => (stride(528), n as u64 / 16 * stride(528)),
        Q2G64Codes => (0, codes / 4),
        Q2G64Params => (0, codes / 16),
        _ => (2 * k as u64, 2 * codes),
    };
    SpkWeight { dev: mem(), bytes, format: format as u32, n, k, stride_bytes, ..Default::default() }
}

// Calls of the model's geometry, as its programs make them, with the buffers they cannot do without.

fn embed() -> SpkEmbedGatherArgs {
    SpkEmbedGatherArgs { ids: mem(), table: weight(RawBf16, 1024, 3072), streams: mem(), rows: 3, d_model: 3072, ..Default::default() }
}

fn norm() -> SpkResidNormArgs {
    SpkResidNormArgs { plain_in: mem(), out_a: mem(), weight_a: mem(), ops: SPK_RN_PLAIN, rows: 3, d_model: 3072, ..Default::default() }
}

fn linear(w: SpkWeight, rows: u32) -> SpkLinearArgs {
    SpkLinearArgs { w, x: mem(), y: mem(), rows, ..Default::default() }
}

fn fusion(format: TensorFormat) -> SpkLinearArgs {
    SpkLinearArgs { add: mem(), epilogue: SPK_EPI_ADD_ROUNDED_BF16, ..linear(weight(format, 1024, 3072), 3) }
}

fn router(rows: u32) -> SpkRouterArgs {
    let gate = weight(RawBf16, 512, 3072);
    SpkRouterArgs { ctl: mem(), gate, bias: mem(), x: mem(), logits: mem(), ids: mem(), weights: mem(), groups: mem(), top_k: 10, rows, ..Default::default() }
}

fn experts(format: TensorFormat, rows: u32) -> SpkExpertArgs {
    let (n, k) = (4096u32, 768u32);
    let geom = ExpertGeom { n_mid: n as usize, k_lat: k as usize };
    let (stride_bytes, aux) = match format {
        W25Q2 => (geom.w25_sub_offsets().1, 0),
        Mxfp4 => (geom.mxfp4_sub_offsets().1, 0),
        _ => (geom.mxfp4_s2_offsets().end.next_multiple_of(4096), geom.mxfp4_sub_offsets().1),
    };
    SpkExpertArgs {
        experts: SpkWeight { bytes: 512 * stride_bytes, stride_bytes, aux, ..weight(format, n, k) },
        a: mem(),
        groups: mem(),
        h: mem(),
        y: mem(),
        out: mem(),
        latent_norm_weight: mem(),
        rows,
        chunk_rows: rows,
        top_k: 10,
        ..Default::default()
    }
}

/// MXFP4 experts whose W2 is stored by column.
fn by_column(rows: u32) -> SpkExpertArgs {
    let e = experts(Mxfp4, rows);
    SpkExpertArgs { experts: SpkWeight { aux: SPK_AUX_W2_COLUMNS, ..e.experts }, ..e }
}

fn sparse_w2() -> SpkExpertArgs {
    let stride_bytes = 4096 * 768 / 2 + 4096 / 32 * 768;
    let e = experts(Mxfp4, 3);
    SpkExpertArgs { experts: SpkWeight { format: SPK_M2_FMT_MXFP4_W2T, stride_bytes, bytes: 512 * stride_bytes, ..e.experts }, a: 0, ..e }
}

fn mixer() -> SpkGdpDecodeArgs {
    SpkGdpDecodeArgs {
        u: mem(),
        x: mem(),
        out: mem(),
        decay_beta: mem(),
        conv: mem(),
        decay_params: mem(),
        o_norm_weight: mem(),
        ctl: mem(),
        slot: mem(),
        records: mem(),
        rows: 3,
        heads: 24,
        key_dim: 128,
        value_dim: 64,
        householder: 3,
        d_model: 3072,
        ..Default::default()
    }
}

fn mixer_pass(rows: u32) -> SpkGdpPrefillArgs {
    let SpkGdpDecodeArgs { u, x, out, decay_beta, conv, decay_params, o_norm_weight, slot, records, heads, key_dim, value_dim, householder, d_model, .. } =
        mixer();
    SpkGdpPrefillArgs {
        u,
        x,
        out,
        records,
        decay_beta,
        conv,
        decay_params,
        o_norm_weight,
        slot,
        rows,
        heads,
        key_dim,
        value_dim,
        householder,
        d_model,
        ..Default::default()
    }
}

/// The selection for a prefill pass of `rows` rows, from position 4,096 on, 256 rows a group. The host knows the
/// positions: there is no control block to read.
fn index_pass(rows: u32) -> SpkDsaIndexArgs {
    SpkDsaIndexArgs { rows, start_position: 4096, from_ctl: 0, ctl: 0, scores_rows: rows.min(256), ..index(SPK_DSA_TOPK) }
}

/// The indexer: the buffers of the append, or those of the top-k.
fn index(ops: u32) -> SpkDsaIndexArgs {
    let only = |op: u32| if ops & op != 0 { mem() } else { 0 };
    let wk_wp = if ops & SPK_DSA_APPEND != 0 { weight(RawBf16, 132, 3072) } else { SpkWeight::default() };
    SpkDsaIndexArgs {
        qkv: only(SPK_DSA_APPEND),
        x: only(SPK_DSA_APPEND),
        q_idx: only(SPK_DSA_TOPK),
        wk_wp,
        q_norm: only(SPK_DSA_APPEND),
        k_norm: only(SPK_DSA_APPEND),
        head_w: mem(),
        x_ln: only(SPK_DSA_APPEND),
        sel: only(SPK_DSA_TOPK),
        ctl: mem(),
        slot: mem(),
        ops,
        rows: 3,
        topk: 2048,
        from_ctl: 1,
        q_heads: 16,
        head_dim: 256,
        idx_heads: 4,
        idx_dim: 128,
        scores: mem(),
        scores_stride: 262_144,
        scores_rows: 8,
        ..Default::default()
    }
}

fn attend() -> SpkSmqaArgs {
    SpkSmqaArgs {
        qkv: mem(),
        sel: mem(),
        out: mem(),
        slot: mem(),
        rows: 3,
        heads: 16,
        head_dim: 256,
        topk: 2048,
        parts: mem(),
        parts_floats: 1 << 20,
        ..Default::default()
    }
}

fn screen(v: u32) -> SpkHeadArgs {
    SpkHeadArgs {
        head: weight(Int4G32T16, v, 3072),
        q2_codes: weight(Q2G64Codes, v, 3072),
        q2_params: weight(Q2G64Params, v, 3072),
        x: mem(),
        approx: mem(),
        cand_ids: mem(),
        cand_logits: mem(),
        ctl: mem(),
        margin: 1.0,
        ops: SPK_HEAD_SCREEN | SPK_HEAD_RESCORE,
        rows: 3,
        cap: 512,
        min_rank: 16,
        ..Default::default()
    }
}

fn draft_screen() -> SpkHeadArgs {
    let a = screen(44_800);
    SpkHeadArgs { ops: a.ops | SPK_HEAD_ARGMAX, argmax_out: mem(), ctl: 0, cap: 256, reserved: SPK_M2_HEAD_DRAFT, ..a }
}

fn full_head() -> SpkHeadArgs {
    SpkHeadArgs { head: weight(Int4G32T16, 262_144, 3072), x: mem(), logits: mem(), ops: SPK_HEAD_FULL, rows: 3, ..Default::default() }
}

fn sample() -> SpkSampleArgs {
    let ops = SPK_SV_SAMPLE | SPK_SV_VERIFY;
    SpkSampleArgs { ctl: mem(), logits: mem(), sampled: mem(), ops, rows: 3, vocab: 262_144, ring_entries: 4, ..Default::default() }
}

fn glue() -> SpkSgArgs {
    SpkSgArgs { ctls: mem(), batch: mem(), entries: 4, k: 2, ..Default::default() }
}

/// The queries of the largest picture, 110 by 110 patches, or that product with another epilogue.
fn vision_product(epilogue: u32) -> SpkVisLinearArgs {
    let with = |other| if epilogue == other { mem() } else { 0 };
    let (w2, rope) = (with(SPK_VIS_GATE), with(SPK_VIS_ROPE));
    SpkVisLinearArgs { w: mem(), w2, x: mem(), y: mem(), rope, rows: 12_100, n: 2048, k: 2048, epilogue, cols: 110, head_dim: 128, positions: 110, reserved: 0 }
}

fn vision_attention() -> SpkVisAttendArgs {
    SpkVisAttendArgs { q: mem(), k: mem(), v: mem(), out: mem(), rows: 12_100, heads: 16, head_dim: 128, scale: 128f32.powf(-0.5) }
}

fn patches() -> SpkVisUnfoldArgs {
    SpkVisUnfoldArgs { x: mem(), y: mem(), rows: 110, cols: 110, side: 14, channels: 3, stride: 592, interleaved: 0 }
}

/// Calls of every launcher: its name, the arguments, and the kernels it launches.
fn calls() -> Vec<(&'static str, Vec<u64>, Vec<&'static str>)> {
    let update = SpkResidNormArgs { streams: mem(), update: mem(), out_b: mem(), weight_b: mem(), ..norm() };
    let tiles = |format| weight(format, 4096, 3072);
    vec![
        ("spk_k_embed_gather", words(&embed()), vec!["k_embed_gather"]),
        ("spk_k_resid_norm", words(&norm()), vec!["k_resid_norm"]),
        ("spk_k_resid_norm", words(&SpkResidNormArgs { ops: SPK_RN_WRITE | SPK_RN_READ_A | SPK_RN_READ_B | SPK_RN_SUM, ..update }), vec!["k_resid_norm"]),
        ("spk_k_eagle3_tap", words(&SpkResidNormArgs { ops: SPK_RN_TAP, weight_a: 0, ..norm() }), vec!["k_tap"]),
        ("spk_k_eagle3_fuse", words(&fusion(RawBf16)), vec!["k_fc_bf16"]),
        ("spk_k_eagle3_fuse", words(&fusion(Int4G32T16)), vec!["k_fc_group"]),
        ("spk_k_linear_decode", words(&linear(tiles(Int4G32T16), 1)), vec!["k_linear_u4"]),
        ("spk_k_linear_decode", words(&linear(tiles(Int4G32T16), 3)), vec!["k_linear_u4_rows"]),
        ("spk_k_linear_decode", words(&linear(tiles(Int4G32T16), 12)), vec!["k_linear_u4_batch", "k_linear_parts"]),
        ("spk_k_linear_decode", words(&linear(tiles(Mxfp8T16), 3)), vec!["k_linear_decode"]),
        ("spk_k_linear_decode", words(&linear(tiles(RawBf16), 3)), vec!["k_linear_decode_bf16"]),
        ("spk_k_linear_prefill", words(&linear(tiles(Int4G32T16), 256)), vec!["k_linear_gemm"]),
        ("spk_k_linear_prefill", words(&linear(tiles(RawBf16), 256)), vec!["k_linear_gemm"]),
        ("spk_k_router_topk", words(&router(3)), vec!["k_router_gate", "k_router_select"]),
        ("spk_k_router_topk", words(&SpkRouterArgs { ctl: 0, ..router(256) }), vec!["k_linear_gemm", "k_router_select", "k_router_fill"]),
        ("spk_k_w25_decode", words(&experts(W25Q2, 3)), vec!["k_expert_line", "k_expert_line", "k_expert_reduce"]),
        ("spk_k_w25_decode", words(&experts(W25Q2, 12)), vec!["k_expert_batch_w1", "k_expert_batch_w2", "k_expert_reduce"]),
        ("spk_k_w25_prefill", words(&experts(W25Q2, 256)), vec!["k_expert_gemm", "k_expert_gemm", "k_expert_reduce"]),
        ("spk_k_mxfp4_moe", words(&experts(Mxfp4, 3)), vec!["k_expert_batch_mxfp4", "k_expert_line", "k_expert_reduce"]),
        ("spk_k_mxfp4_moe", words(&experts(Mxfp4, 256)), vec!["k_expert_mxfp4_gemm", "k_expert_mxfp4_gemm", "k_expert_reduce"]),
        ("spk_k_mxfp4_moe", words(&by_column(1)), vec!["k_expert_line", "k_w2_columns", "k_expert_reduce"]),
        ("spk_k_mxfp4_moe", words(&by_column(3)), vec!["k_expert_batch_mxfp4", "k_w2_columns", "k_expert_reduce"]),
        ("spk_k_mxfp4_moe", words(&by_column(256)), vec!["k_expert_mxfp4_gemm", "k_w2_columns", "k_expert_reduce"]),
        ("spk_k_mxfp4_moe", words(&by_column(1024)), vec!["k_expert_mxfp4_gemm", "k_w2_columns_gemm", "k_expert_reduce"]),
        ("spk_k_mxfp4_moe", words(&experts(Mxfp4S2, 3)), vec!["k_s2_line", "k_s2_line", "k_expert_reduce"]),
        ("spk_m2_mxfp4_w2_sparse", words(&sparse_w2()), vec!["k_w2_sparse", "k_expert_reduce"]),
        ("spk_k_gdp_decode", words(&mixer()), vec!["k_gdp_step"]),
        ("spk_k_gdp_prefill", words(&mixer_pass(8)), vec!["k_gdp_prep", "k_gdp_scan"]),
        ("spk_k_gdp_prefill", words(&mixer_pass(256)), vec!["k_gdp_gates", "k_gdp_prep_scan", "k_gdp_norm"]),
        ("spk_k_dsa_index", words(&index(SPK_DSA_APPEND)), vec!["k_dsa_dots", "k_dsa_append"]),
        ("spk_k_dsa_index", words(&index(SPK_DSA_TOPK)), vec!["k_dsa_scan_step", "k_dsa_select_step"]),
        ("spk_k_dsa_index", words(&index_pass(256)), vec!["k_dsa_scan_rows", "k_dsa_select"]),
        ("spk_k_smqa_attend", words(&attend()), vec!["k_smqa_tc", "k_smqa_merge"]),
        ("spk_k_head_screen", words(&screen(262_144)), vec!["k_head_screen", "k_head_collect", "k_head_order", "k_rescore_u4"]),
        ("spk_k_head_screen", words(&draft_screen()), vec!["k_q2_screen", "k_q2_select", "k_rescore_u4", "k_pick"]),
        ("spk_k_head_screen", words(&full_head()), vec!["k_linear_u4_rows"]),
        ("spk_k_sample_verify", words(&sample()), vec!["k_pick_parts", "k_sample_verify"]),
        ("spk_sg_begin", words(&SpkSgArgs { entry_slots: mem(), ..glue() }), vec!["k_sg_begin"]),
        ("spk_sg_end", words(&glue()), vec!["k_sg_end"]),
        ("spk_v_linear", words(&vision_product(SPK_VIS_NONE)), vec!["k_vis_linear"]),
        ("spk_v_linear", words(&vision_product(SPK_VIS_ADD)), vec!["k_vis_linear"]),
        ("spk_v_linear", words(&vision_product(SPK_VIS_ROPE)), vec!["k_vis_linear"]),
        ("spk_v_linear", words(&vision_product(SPK_VIS_GATE)), vec!["k_vis_linear"]),
        ("spk_v_linear", words(&vision_product(SPK_VIS_GELU_TANH)), vec!["k_vis_linear"]),
        ("spk_v_linear", words(&vision_product(SPK_VIS_GELU_ERF)), vec!["k_vis_linear"]),
        (
            "spk_v_norm",
            words(&SpkVisNormArgs { weight: mem(), x: mem(), y: mem(), rows: 12_100, d: 2048, eps: 1e-5, ..Default::default() }),
            vec!["k_vis_norm"],
        ),
        ("spk_v_attend", words(&vision_attention()), vec!["k_vis_attend"]),
        ("spk_v_unfold", words(&patches()), vec!["k_vis_unfold"]),
    ]
}

#[test]
fn every_launcher_launches_its_kernels() {
    for (launcher, args, kernels) in calls() {
        assert_eq!(call(launcher, &args), Outcome { status: SPK_OK, error: String::new(), kernels }, "{launcher}");
    }
}

/// Whatever the number of rows, a launcher refuses a call itself or launches what CUDA takes (`launch_kernel` of
/// launchers/cuda_runtime.h): no empty grid, and no more threads or shared memory than a block of the kernel may have.
#[test]
fn no_number_of_rows_makes_a_launch_that_cuda_refuses() {
    let (int4, mxfp8, gate) = (weight(Int4G32T16, 12_288, 3072), weight(Mxfp8T16, 4608, 3072), weight(RawBf16, 512, 3072));
    let mut launched = 0;
    for rows in (1..=40).chain([255, 256, 2049, 8192]) {
        for entry_rows in [0, 1, 2, 3, 8].into_iter().filter(|&e| e == 0 || rows % e == 0) {
            let calls = [
                ("spk_k_embed_gather", words(&SpkEmbedGatherArgs { rows, entry_rows, ..embed() })),
                ("spk_k_resid_norm", words(&SpkResidNormArgs { rows, ..norm() })),
                ("spk_k_eagle3_fuse", words(&SpkLinearArgs { rows, ..fusion(Mxfp8T16) })),
                ("spk_k_linear_decode", words(&linear(int4, rows))),
                ("spk_k_linear_decode", words(&linear(mxfp8, rows))),
                ("spk_k_linear_prefill", words(&linear(int4, rows))),
                ("spk_k_linear_prefill", words(&linear(mxfp8, rows))),
                ("spk_k_linear_prefill", words(&linear(gate, rows))),
                ("spk_k_router_topk", words(&SpkRouterArgs { entry_rows, ..router(rows) })),
                ("spk_k_w25_decode", words(&experts(W25Q2, rows))),
                ("spk_k_w25_prefill", words(&experts(W25Q2, rows))),
                ("spk_k_w25_prefill", words(&SpkExpertArgs { chunk_rows: 231, ..experts(W25Q2, rows) })),
                ("spk_k_mxfp4_moe", words(&experts(Mxfp4, rows))),
                ("spk_k_mxfp4_moe", words(&experts(Mxfp4S2, rows))),
                ("spk_m2_mxfp4_w2_sparse", words(&SpkExpertArgs { rows, ..sparse_w2() })),
                ("spk_k_gdp_decode", words(&SpkGdpDecodeArgs { rows, entry_rows, flags: SPK_GDP_FACTOR_COMMIT, ..mixer() })),
                ("spk_k_gdp_prefill", words(&mixer_pass(rows))),
                ("spk_k_dsa_index", words(&SpkDsaIndexArgs { rows, entry_rows, ..index(SPK_DSA_APPEND) })),
                ("spk_k_dsa_index", words(&SpkDsaIndexArgs { rows, entry_rows, ..index(SPK_DSA_TOPK) })),
                ("spk_k_smqa_attend", words(&SpkSmqaArgs { rows, entry_rows, ..attend() })),
                ("spk_k_head_screen", words(&SpkHeadArgs { rows, entry_rows, ..screen(262_144) })),
                ("spk_k_head_screen", words(&SpkHeadArgs { rows, entry_rows, ..draft_screen() })),
                ("spk_k_sample_verify", words(&SpkSampleArgs { rows, ..sample() })),
            ];
            for (launcher, args) in calls {
                let got = call(launcher, &args);
                assert_ne!(got.status, SPK_E_CUDA, "{launcher}, {rows} rows, {entry_rows} an entry: {}", got.error);
                launched += got.kernels.len();
            }
        }
    }
    assert!(launched > 3000, "{launched} launches: most calls were refused");
}

#[test]
fn without_one_of_its_buffers_a_call_launches_nothing() {
    // Three can be left out: K05 then writes no record of the groups, or takes the rows for a prefill's, and K12 gives a
    // row one block.
    let optional = [
        ("spk_k_router_topk", offset_of!(SpkRouterArgs, groups) / 8),
        ("spk_k_router_topk", offset_of!(SpkRouterArgs, ctl) / 8),
        ("spk_k_smqa_attend", offset_of!(SpkSmqaArgs, parts) / 8),
    ];
    for (launcher, args, _) in calls() {
        for at in (0..args.len()).filter(|&at| args[at] >> 48 == BUFFER >> 48 && !optional.contains(&(launcher, at))) {
            let mut args = args.clone();
            args[at] = 0;
            let got = call(launcher, &args);
            assert!(got.kernels.is_empty(), "{launcher} without word {at}: {got:?}");
        }
    }
}

/// A launch that CUDA refuses ends the call, and is reported as CUDA's.
#[test]
fn nothing_is_launched_behind_a_launch_that_failed() {
    let fail_launch_in: unsafe extern "C" fn(c_int) = function("fail_launch_in");
    for (launcher, args, kernels) in calls() {
        for at in 0..kernels.len() {
            // SAFETY: a counter of this thread.
            unsafe { fail_launch_in(at as c_int + 1) };
            let got = call(launcher, &args);
            assert_eq!((got.status, &got.kernels[..]), (SPK_E_CUDA, &kernels[..at]), "{launcher}: {}", got.error);
        }
    }
}

/// K01 copies eight columns at a time where the width is a multiple of eight.
#[test]
fn embeddings_off_a_16_byte_boundary_are_refused() {
    let a = embed();
    let table = moved(a.table, 8);
    for bad in [SpkEmbedGatherArgs { table, ..a }, SpkEmbedGatherArgs { streams: a.streams + 8, ..a }, SpkEmbedGatherArgs { plain: a.streams + 8, ..a }] {
        refused("spk_k_embed_gather", &bad, SPK_E_INVALID, "must be 16-byte aligned");
    }
    let table = moved(weight(RawBf16, 1024, 60), 2);
    launches("spk_k_embed_gather", &SpkEmbedGatherArgs { table, d_model: 60, streams: a.streams + 2, ..a }, &["k_embed_gather"]);
}

/// The kernels that walk tiles load codes by eight bytes, and activations, addends and results by pairs.
#[test]
fn tiles_and_rows_off_their_boundary_are_refused() {
    let cases = [
        ("spk_k_linear_decode", Int4G32T16, 1),
        ("spk_k_linear_decode", Int4G32T16, 12),
        ("spk_k_linear_decode", Mxfp8T16, 3),
        ("spk_k_linear_prefill", Int4G32T16, 256),
        ("spk_k_linear_prefill", Mxfp8T16, 256),
        ("spk_k_linear_prefill", RawBf16, 256),
    ];
    for (launcher, format, rows) in cases {
        let a = linear(weight(format, 4096, 3072), rows);
        let add = SpkLinearArgs { add: mem() + 2, epilogue: SPK_EPI_ADD_BF16, ..a };
        let floats = SpkLinearArgs { epilogue: SPK_EPI_F32, y: a.y + 4, ..a };
        for bad in [SpkLinearArgs { w: moved(a.w, 4), ..a }, SpkLinearArgs { x: a.x + 2, ..a }, SpkLinearArgs { y: a.y + 2, ..a }, add, floats] {
            refused(launcher, &bad, SPK_E_INVALID, "a tile must be 8-byte aligned");
        }
        assert_eq!(call(launcher, &words(&SpkLinearArgs { y: a.y + 4, ..a })).status, SPK_OK, "{launcher}: a pair of BF16");
    }
    let a = fusion(Int4G32T16);
    refused("spk_k_eagle3_fuse", &SpkLinearArgs { w: moved(a.w, 4), ..a }, SPK_E_INVALID, "invalid tiled matrix");
}

/// The expert kernels load the input and `h` by pairs of BF16, and add up `y` by pairs of floats.
#[test]
fn expert_buffers_off_their_boundary_are_refused() {
    let cases = [
        ("spk_k_w25_decode", W25Q2, 3),
        ("spk_k_w25_decode", W25Q2, 12),
        ("spk_k_w25_prefill", W25Q2, 256),
        ("spk_k_mxfp4_moe", Mxfp4, 3),
        ("spk_k_mxfp4_moe", Mxfp4, 256),
        ("spk_k_mxfp4_moe", Mxfp4S2, 3),
    ];
    for (launcher, format, rows) in cases {
        let e = experts(format, rows);
        for bad in [SpkExpertArgs { a: e.a + 2, ..e }, SpkExpertArgs { h: e.h + 2, ..e }, SpkExpertArgs { y: e.y + 4, ..e }] {
            refused(launcher, &bad, SPK_E_UNSUPPORTED, "the input and h must be 4-byte aligned, y 8-byte aligned");
        }
    }
}

/// K07's GEMM writes `h` and `y` by 16 bytes: other buffers take the kernel that writes them value by value.
#[test]
fn expert_buffers_off_a_16_byte_boundary_take_the_plain_kernel() {
    let e = experts(W25Q2, 256);
    for other in [SpkExpertArgs { h: e.h + 8, ..e }, SpkExpertArgs { y: e.y + 8, ..e }] {
        launches("spk_k_w25_prefill", &other, &["k_expert", "k_expert", "k_expert_reduce"]);
    }
}

/// K08's GEMM of a prefill pass is for whole records of the model's geometry that move by 16 bytes, from a row more
/// than a step can have on: any other call has `k_expert`, which gives the same bits.
#[test]
fn a_k08_pass_that_the_gemm_does_not_take_has_the_plain_kernel() {
    let e = experts(Mxfp4, 256);
    let half = ExpertGeom { n_mid: 2048, k_lat: 768 }.mxfp4_sub_offsets().1;
    let small = SpkWeight { n: 2048, stride_bytes: half, bytes: 512 * half, ..e.experts };
    for other in [
        SpkExpertArgs { experts: moved(e.experts, 8), ..e },
        SpkExpertArgs { h: e.h + 8, ..e },
        SpkExpertArgs { y: e.y + 8, ..e },
        SpkExpertArgs { experts: small, ..e },
    ] {
        launches("spk_k_mxfp4_moe", &other, &["k_expert", "k_expert", "k_expert_reduce"]);
    }
    for rows in [256, 1024] {
        let e = by_column(rows);
        launches("spk_k_mxfp4_moe", &SpkExpertArgs { y: e.y + 8, ..e }, &["k_expert", "k_w2_columns", "k_expert_reduce"]);
    }
    let most = SPK_STEP_ROWS;
    launches("spk_k_mxfp4_moe", &experts(Mxfp4, most), &["k_expert_batch_mxfp4", "k_expert_line", "k_expert_reduce"]);
    launches("spk_k_mxfp4_moe", &experts(Mxfp4, most + 1), &["k_expert_mxfp4_gemm", "k_expert_mxfp4_gemm", "k_expert_reduce"]);
}

/// W1 of a step's MXFP4 experts is read once for eight routes from two rows on, in the model's geometry. A few rows of
/// a prefill, records off a line and other geometries have the kernels they had.
#[test]
fn k08_reads_w1_once_for_the_rows_of_a_step() {
    for rows in 1..=SPK_STEP_ROWS {
        let w1 = if rows < 2 { "k_expert_line" } else { "k_expert_batch_mxfp4" };
        launches("spk_k_mxfp4_moe", &experts(Mxfp4, rows), &[w1, "k_expert_line", "k_expert_reduce"]);
        launches("spk_k_mxfp4_moe", &by_column(rows), &[w1, "k_w2_columns", "k_expert_reduce"]);
    }
    let e = experts(Mxfp4, 24);
    launches("spk_k_mxfp4_moe", &SpkExpertArgs { flags: SPK_EXPERT_PREFILL, ..e }, &["k_expert", "k_expert", "k_expert_reduce"]);
    launches("spk_k_mxfp4_moe", &SpkExpertArgs { experts: moved(e.experts, 64), ..e }, &["k_expert", "k_expert", "k_expert_reduce"]);
    let half = ExpertGeom { n_mid: 2048, k_lat: 768 }.mxfp4_sub_offsets().1;
    let small = SpkWeight { n: 2048, stride_bytes: half, bytes: 512 * half, ..e.experts };
    launches("spk_k_mxfp4_moe", &SpkExpertArgs { experts: small, ..e }, &["k_expert_line", "k_expert_line", "k_expert_reduce"]);
}

/// K11's scan by tiles is for 32 rows or more of one entry whose positions the host knows, at the model's index
/// geometry; the rows left over at the end of a pass have the scan by rows. A step's have a scan and a select of their own,
/// the scan at that geometry too.
#[test]
fn a_scan_that_the_tiles_do_not_take_goes_by_rows() {
    let a = index_pass(256);
    launches("spk_k_dsa_index", &a, &["k_dsa_scan_rows", "k_dsa_select"]);
    launches("spk_k_dsa_index", &SpkDsaIndexArgs { rows: 256 + 31, ..a }, &["k_dsa_scan_rows", "k_dsa_select", "k_dsa_scan", "k_dsa_select"]);
    for other in [
        SpkDsaIndexArgs { from_ctl: 1, ctl: mem(), ..a },
        SpkDsaIndexArgs { rows: 64, entry_rows: 32, from_ctl: 1, ctl: mem(), ..a },
        SpkDsaIndexArgs { idx_heads: 2, ..a },
        SpkDsaIndexArgs { idx_dim: 64, ..a },
        SpkDsaIndexArgs { q_idx: a.q_idx + 2, ..a },
    ] {
        let own = other.from_ctl == 1;
        launches("spk_k_dsa_index", &other, &[if own { "k_dsa_scan_step" } else { "k_dsa_scan" }, if own { "k_dsa_select_step" } else { "k_dsa_select" }]);
    }
    let step = index(SPK_DSA_TOPK);
    for other in [SpkDsaIndexArgs { idx_heads: 2, ..step }, SpkDsaIndexArgs { idx_dim: 64, ..step }] {
        launches("spk_k_dsa_index", &other, &["k_dsa_scan", "k_dsa_select_step"]);
    }
    // Rows that see at most topk positions need no scan.
    launches("spk_k_dsa_index", &SpkDsaIndexArgs { start_position: 0, ..a }, &["k_dsa_select"]);
}

/// Select by the last visible position of each actual group, including a partial final group.
#[test]
fn k11_prefill_switches_only_beyond_4608_visible_positions() {
    let launcher = "spk_k_dsa_index";
    let plain = "k_dsa_select";
    let long = "k_dsa_select_prefill";
    let tile = "k_dsa_scan_rows";
    for (visible, select) in [(4607, plain), (4608, plain), (4609, long)] {
        let pass = SpkDsaIndexArgs { start_position: visible - 256, ..index_pass(256) };
        launches(launcher, &pass, &[tile, select]);
        // Three groups of 256, 256 and 1. Neither the pass end nor the scratch capacity decides for all three.
        let tail = SpkDsaIndexArgs { start_position: visible - 513, ..index_pass(513) };
        launches(launcher, &tail, &[tile, plain, tile, plain, "k_dsa_scan", select]);
    }
}

/// A step never borrows the prefill selector. Each selector has its own last top-k that fits in 48 KiB.
#[test]
fn k11_long_prefill_and_step_keep_their_own_fallbacks() {
    let launcher = "spk_k_dsa_index";
    let pass = SpkDsaIndexArgs { start_position: 8192 - 256, ..index_pass(256) };
    for (topk, select) in [(7900, "k_dsa_select_prefill"), (7901, "k_dsa_select")] {
        launches(launcher, &SpkDsaIndexArgs { topk, ..pass }, &["k_dsa_scan_rows", select]);
    }
    // A long group may still fit whole, in which case it must not read scores.
    launches(launcher, &SpkDsaIndexArgs { start_position: 4609 - 256, topk: 4609, ..pass }, &["k_dsa_select_prefill"]);
    for (topk, select) in [(3804, "k_dsa_select_step"), (3805, "k_dsa_select")] {
        let step = SpkDsaIndexArgs { rows: 3, topk, ctl: mem(), ..pass };
        for call in [SpkDsaIndexArgs { from_ctl: 1, ..step }, SpkDsaIndexArgs { row_sel: SPK_ROWS_COMMIT, ..step }] {
            launches(launcher, &call, &["k_dsa_scan_step", select]);
        }
    }
}

/// A draft pass that reuses a selection is one launch with a row per entry, and the call has no other operation.
#[test]
fn a_reused_selection_is_a_call_of_its_own() {
    let a = SpkDsaIndexArgs { qkv: mem(), x: mem(), q_idx: 0, head_w: 0, scores: 0, rows: 1, window: 3, ops: SPK_DSA_EXTEND, ..index(SPK_DSA_TOPK) };
    launches("spk_k_dsa_index", &a, &["k_dsa_extend"]);
    launches("spk_k_dsa_index", &SpkDsaIndexArgs { rows: 4, entry_rows: 1, start_position: 5, ..a }, &["k_dsa_extend"]);
    for bad in [
        SpkDsaIndexArgs { ops: SPK_DSA_EXTEND | SPK_DSA_TOPK, ..a },
        SpkDsaIndexArgs { rows: 3, ..a },
        SpkDsaIndexArgs { rows: 4, entry_rows: 2, ..a },
        SpkDsaIndexArgs { window: 0, ..a },
        SpkDsaIndexArgs { from_ctl: 0, ..a },
        SpkDsaIndexArgs { start_position: SPK_DSA_EXTRA as u64, ..a },
    ] {
        refused("spk_k_dsa_index", &bad, SPK_E_INVALID, "extend takes a row per entry");
    }
    refused("spk_k_dsa_index", &SpkDsaIndexArgs { x: 0, ..a }, SPK_E_INVALID, "extend: null buffer");
}

/// K10's prep and scan in one kernel are for the geometry of the model: another one has its vectors in the records, between two kernels.
#[test]
fn a_window_of_another_geometry_goes_through_the_records() {
    let a = mixer_pass(256);
    for other in [SpkGdpPrefillArgs { householder: 2, ..a }, SpkGdpPrefillArgs { key_dim: 64, ..a }, SpkGdpPrefillArgs { value_dim: 48, ..a }] {
        launches("spk_k_gdp_prefill", &other, &["k_gdp_gates", "k_gdp_prep_rows", "k_gdp_scan_rows", "k_gdp_norm"]);
    }
}

/// K10's kernels for a window load records by 16 bytes and gates by 4: other buffers take the scan that loads by words.
#[test]
fn records_off_a_16_byte_boundary_take_the_plain_scan() {
    let a = mixer_pass(256);
    for other in [SpkGdpPrefillArgs { records: a.records + 4, ..a }, SpkGdpPrefillArgs { records: a.records + 8, ..a }, SpkGdpPrefillArgs { u: a.u + 2, ..a }] {
        launches("spk_k_gdp_prefill", &other, &["k_gdp_gates", "k_gdp_prep_rows", "k_gdp_scan"]);
    }
}

/// Every kernel of K10's prefill is handed the layout of full records, on either side of the 16 rows from which a window
/// has gates of its own. It is read from the argument that a kernel got: a launch that hands over another layout has the
/// same kernels and the same status, and shows here, whichever launch of the call it is.
#[test]
fn every_kernel_of_a_window_is_handed_the_layout_of_full_records() {
    let next_layout: unsafe extern "C" fn(*mut u32, *mut u32) -> c_int = function("next_layout");
    let hand_bad_layout_in: unsafe extern "C" fn(c_int) = function("hand_bad_layout_in");
    let layouts = || {
        let (mut floats, mut y, mut all) = (0, 0, vec![]);
        // SAFETY: it writes the two numbers.
        while unsafe { next_layout(&mut floats, &mut y) } != 0 {
            all.push((floats, y));
        }
        all
    };
    let fused: &[&str] = &["k_gdp_gates", "k_gdp_prep_scan", "k_gdp_norm"];
    let by_rows: &[&str] = &["k_gdp_gates", "k_gdp_prep_rows", "k_gdp_scan_rows", "k_gdp_norm"];
    let plain: &[&str] = &["k_gdp_gates", "k_gdp_prep_rows", "k_gdp_scan"];
    let short: &[&str] = &["k_gdp_prep", "k_gdp_scan"];
    for rows in [15, 16, 17] {
        let a = mixer_pass(rows);
        // The floats of a record and where v_0 is in it, and the kernels from 16 rows on.
        for (args, layout, kernels) in [
            (a, (708, 388), fused),
            (SpkGdpPrefillArgs { value_dim: 32, ..a }, (612, 388), fused),
            (SpkGdpPrefillArgs { heads: 7, ..a }, (708, 388), fused),
            (SpkGdpPrefillArgs { householder: 2, ..a }, (516, 260), by_rows),
            (SpkGdpPrefillArgs { key_dim: 64, ..a }, (452, 196), by_rows),
            (SpkGdpPrefillArgs { value_dim: 48, ..a }, (660, 388), by_rows),
            (SpkGdpPrefillArgs { records: a.records + 4, ..a }, (708, 388), plain),
            (SpkGdpPrefillArgs { u: a.u + 2, ..a }, (708, 388), plain),
        ] {
            let kernels = if rows < 16 { short } else { kernels };
            layouts(); // Those of another test on this thread.
            launches("spk_k_gdp_prefill", &args, kernels);
            let full = vec![layout; kernels.len()];
            assert_eq!(layouts(), full, "{rows} rows: {kernels:?}");
            for at in 0..kernels.len() {
                // SAFETY: a counter of this thread.
                unsafe { hand_bad_layout_in(at as c_int + 1) };
                launches("spk_k_gdp_prefill", &args, kernels);
                let mut bad = full.clone();
                bad[at] = (4 + args.value_dim, 4);
                assert_eq!(layouts(), bad, "{rows} rows, a bad layout for {}", kernels[at]);
            }
        }
    }
}

#[test]
fn rows_of_the_attention_off_their_boundary_are_refused() {
    let i = index(SPK_DSA_APPEND);
    for bad in [SpkDsaIndexArgs { x: i.x + 2, ..i }, SpkDsaIndexArgs { wk_wp: moved(i.wk_wp, 2), ..i }] {
        refused("spk_k_dsa_index", &bad, SPK_E_INVALID, "x and wk_wp must be 4-byte aligned");
    }
    let a = attend();
    for bad in [SpkSmqaArgs { qkv: a.qkv + 4, ..a }, SpkSmqaArgs { parts: a.parts + 4, ..a }, SpkSmqaArgs { out: a.out + 2, ..a }] {
        refused("spk_k_smqa_attend", &bad, SPK_E_INVALID, "qkv and parts must be 8-byte aligned, out 4-byte aligned");
    }
}

/// A slot has pointers to the KV rows of 16 layers; the kernels index them by the layer.
#[test]
fn a_kv_layer_that_a_slot_does_not_have_is_refused() {
    let (i, a) = (index(SPK_DSA_TOPK), attend());
    launches("spk_k_dsa_index", &SpkDsaIndexArgs { kv_layer: 15, ..i }, &["k_dsa_scan_step", "k_dsa_select_step"]);
    launches("spk_k_smqa_attend", &SpkSmqaArgs { kv_layer: 15, ..a }, &["k_smqa_tc", "k_smqa_merge"]);
    for kv_layer in [16, u32::MAX] {
        refused("spk_k_dsa_index", &SpkDsaIndexArgs { kv_layer, ..i }, SPK_E_INVALID, "a slot has 16");
        refused("spk_k_smqa_attend", &SpkSmqaArgs { kv_layer, ..a }, SPK_E_INVALID, "a slot has 16");
    }
}

/// The width and the heads of the indexer add up to 0 in 32 bits.
#[test]
fn an_indexer_whose_size_wraps_is_refused() {
    let i = SpkDsaIndexArgs { idx_heads: 4, idx_dim: 4u32.wrapping_neg(), ..index(SPK_DSA_TOPK) };
    refused("spk_k_dsa_index", &i, SPK_E_UNSUPPORTED, "is outside what the kernel handles");
}

/// K05 without a control block gives one Nano row its own BF16 tile kernel; direct K04 prefill keeps the GEMM.
#[test]
fn the_single_row_router_gate_is_isolated_and_checked() {
    let a = SpkRouterArgs { ctl: 0, ..router(1) };
    for dx in [0, 4, 8, 12] {
        launches("spk_k_router_topk", &SpkRouterArgs { x: a.x + dx, ..a }, &["k_linear_gate_bf16", "k_router_select"]);
    }
    for gemm in [
        SpkRouterArgs { gate: moved(a.gate, 8), ..a },
        SpkRouterArgs { rows: 2, ..a },
        SpkRouterArgs { gate: weight(RawBf16, 256, 3072), ..a },
        SpkRouterArgs { gate: weight(RawBf16, 512, 2048), ..a },
    ] {
        launches("spk_k_router_topk", &gemm, &["k_linear_gemm", "k_router_select"]);
    }
    launches("spk_k_router_topk", &SpkRouterArgs { gate: weight(RawBf16, 504, 3072), ..a }, &["k_linear_decode_bf16", "k_router_select"]);
    launches("spk_k_router_topk", &router(1), &["k_router_gate", "k_router_select"]);
    for bad in [SpkRouterArgs { gate: moved(a.gate, 4), ..a }, SpkRouterArgs { x: a.x + 2, ..a }, SpkRouterArgs { logits: a.logits + 4, ..a }] {
        refused("spk_k_router_topk", &bad, SPK_E_INVALID, "a tile must be 8-byte aligned");
    }
    let direct = SpkLinearArgs { epilogue: SPK_EPI_F32, ..linear(weight(RawBf16, 512, 3072), 1) };
    launches("spk_k_linear_prefill", &direct, &["k_linear_gemm"]);
    launches("spk_k_linear_decode", &direct, &["k_linear_decode_bf16"]);
}

/// The full head of a batch: every row is read from where its entry's own call reads it and written where that writes it,
/// four rows to a launch across the entries, and then one check of all of them.
#[test]
fn the_full_head_of_a_batch_is_one_window_over_its_entries_rows() {
    let next_window: unsafe extern "C" fn(*mut u64) -> c_int = function("next_window");
    // The rows of the launches since the last call, as (x, y), and how many launches they were.
    let rows_of = || {
        let (mut window, mut rows, mut launches) = ([0u64; 3], vec![], 0);
        // SAFETY: it writes three words.
        while unsafe { next_window(window.as_mut_ptr()) } != 0 {
            launches += 1;
            rows.extend((0..window[2]).map(|r| (window[0] + r * 3072 * 2, window[1] + r * 262_144 * 4)));
        }
        (rows, launches)
    };
    let mut legal = 0;
    for (n, e) in (1..=SPK_MAX_ENTRIES).flat_map(|n| (1..=8).map(move |e| (n, e))).filter(|(n, e)| n * e <= SPK_STEP_ROWS) {
        legal += 1;
        let a = SpkHeadArgs { ctl: mem(), rows: n * e, entry_rows: e, ..full_head() };
        rows_of();
        let got = call("spk_k_head_screen", &words(&a));
        assert_eq!(got.status, SPK_OK, "{n} entries of {e}: {}", got.error);
        let check = if n > 1 { "k_head_check" } else { "k_head_post" };
        assert_eq!(got.kernels.iter().filter(|&&k| k == check).count(), 1, "{got:?}");
        assert_eq!(got.kernels.last(), Some(&check));
        let (shared, reads) = rows_of();
        for own in KernelCall::HeadScreen(&a).split_entries().unwrap().unwrap() {
            let OwnedCall::HeadScreen(own) = own else { panic!("expected a head") };
            assert_eq!(call("spk_k_head_screen", &words(&own)).status, SPK_OK);
        }
        let (split, split_reads) = rows_of();
        assert_eq!(shared, split, "{n} entries of {e}");
        assert_eq!((reads, split_reads), ((n * e).div_ceil(4), n * e.div_ceil(4)), "{n} entries of {e}");
        assert_eq!(got.kernels.len() as u32, reads + 1, "{got:?}");
    }
    assert_eq!(legal, 69);
}

/// Every other head with FULL has one control block to write: of several entries it launches nothing.
#[test]
fn only_the_bare_full_head_takes_a_batch() {
    let a = SpkHeadArgs { ctl: mem(), rows: 16, entry_rows: 2, ..full_head() };
    let audit = SpkHeadArgs { logits: mem(), ops: SPK_HEAD_FULL | SPK_HEAD_SCREEN | SPK_HEAD_RESCORE, rows: 16, entry_rows: 2, ..screen(262_144) };
    for other in [
        audit,
        SpkHeadArgs { ops: SPK_HEAD_FULL | SPK_HEAD_ARGMAX, argmax_out: mem(), ..a },
        SpkHeadArgs { ctl: 0, ..a },
        SpkHeadArgs { row_sel: SPK_ROWS_COMMIT, ..a },
        SpkHeadArgs { rows: 15, ..a },
        SpkHeadArgs { rows: 34, ..a },
        SpkHeadArgs { rows: 17, entry_rows: 1, ..a },
    ] {
        refused("spk_k_head_screen", &other, SPK_E_INVALID, "not a full head that entries can share");
    }
}

/// K13 loads the Q2 parameters by 16 bytes, like the codes.
#[test]
fn q2_parameters_off_a_16_byte_boundary_are_refused() {
    let a = screen(262_144);
    for bytes in [4, 8] {
        refused("spk_k_head_screen", &SpkHeadArgs { q2_params: moved(a.q2_params, bytes), ..a }, SPK_E_UNSUPPORTED, "must be 16-byte aligned");
    }
}

/// L2 ends in the reduction of K08, which keeps the routes of a row as the bits of a word.
#[test]
fn a_row_of_sparse_w2_has_at_most_32_routes() {
    let e = sparse_w2();
    launches("spk_m2_mxfp4_w2_sparse", &SpkExpertArgs { top_k: 32, ..e }, &["k_w2_sparse", "k_expert_reduce"]);
    refused("spk_m2_mxfp4_w2_sparse", &SpkExpertArgs { top_k: 33, ..e }, SPK_E_INVALID, "1..=32 routes");
}

/// K04's FP8 path (`--prefill-fp8`, k04_fp8.cu). A call takes it if it asks for it (`SPK_LINEAR_FP8`) and the rule holds
/// for it, which is one rule in two places: `spk_linear_fp8_takes` in the launcher and `SpkLinearArgs::takes_fp8`, by
/// which the reference computes. Every other call launches what it launches without the bit, K03's calls among them.
#[test]
fn the_fp8_path_takes_the_calls_of_its_rule_and_no_others() {
    const FP8: [&str; 2] = ["k_fp8_quant", "k_fp8_gemm"];
    let (mut taken, mut left) = (0, 0);
    for format in [Int4G32T16, Mxfp8T16, RawBf16] {
        for (n, k) in [(4096u32, 3072u32), (1024, 64), (1008, 3072), (512, 3072), (3072, 96), (1024, 3104), (3072, 12_288)] {
            let w = weight(format, n, k);
            // A whole buffer of operands for the most rows, as the engine plans it.
            let scratch = (mem(), SpkLinearArgs::fp8_operand_bytes(8192, k));
            for rows in [1u32, 8, 9, 143, 144, 145, 2049, 8192] {
                for (epilogue, clamp) in [
                    (SPK_EPI_NONE, 0.0f32),
                    (SPK_EPI_CLAMPED_RELU2_BF16, 0.0),
                    (SPK_EPI_CLAMPED_RELU2_BF16, 0.5),
                    (SPK_EPI_CLAMPED_RELU2_BF16, 256.0),
                    (SPK_EPI_CLAMPED_RELU2_BF16, 10.0),
                    (SPK_EPI_CLAMPED_RELU2_BF16, 512.0),
                    (SPK_EPI_ADD_BF16, 0.0),
                    (SPK_EPI_F32, 0.0),
                    (SPK_EPI_HALF, 0.0),
                    (SPK_EPI_WHT64_HALF, 0.0),
                ] {
                    for y_off in [0u64, 4] {
                        let plain = SpkLinearArgs { add: if epilogue == SPK_EPI_ADD_BF16 { mem() } else { 0 }, epilogue, clamp, ..linear(w, rows) };
                        let plain = SpkLinearArgs { y: plain.y + y_off, ..plain };
                        let asks = SpkLinearArgs { reserved: SPK_LINEAR_FP8, ..plain };
                        assert!(!plain.takes_fp8());
                        for launcher in ["spk_k_linear_prefill", "spk_k_linear_decode"] {
                            let what = format!("{launcher} {format:?} [{n}x{k}] {rows} rows, epilogue {epilogue}, clamp {clamp}, y + {y_off}");
                            let without = call_with(launcher, &words(&plain), Some(scratch));
                            let with = call_with(launcher, &words(&asks), Some(scratch));
                            assert!(without.kernels.iter().all(|k| !k.starts_with("k_fp8")), "{what}: {without:?}");
                            if launcher == "spk_k_linear_prefill" && asks.takes_fp8() {
                                assert_eq!((with.status, with.kernels.as_slice()), (SPK_OK, &FP8[..]), "{what}: {}", with.error);
                                assert_eq!(without.status, SPK_OK, "{what}: the path took a call that K04 refuses");
                                taken += 1;
                            } else {
                                assert_eq!(with, without, "{what}");
                                left += 1;
                            }
                        }
                    }
                }
            }
        }
    }
    // Two formats, three shapes, eight row counts, five epilogues with a clamp it takes, one alignment.
    assert_eq!(taken, 2 * 3 * 8 * 5);
    assert_eq!(left, 3 * 7 * 8 * 10 * 2 * 2 - taken);
}

/// The rule in words, on the model's largest matrix: any number of rows, 1,024 output rows or more, the three
/// epilogues of a trunk's prefill, and never a decode step.
#[test]
fn the_fp8_rule_is_the_one_the_documents_state() {
    let asks = |w: SpkWeight, rows: u32| SpkLinearArgs { reserved: SPK_LINEAR_FP8, ..linear(w, rows) };
    let wqkv = weight(Int4G32T16, 18_432, 3072);
    assert!([1, 8, 9, 5960].iter().all(|&rows| asks(wqkv, rows).takes_fp8()));
    assert!(asks(weight(Mxfp8T16, 1024, 3072), 9).takes_fp8() && !asks(weight(Mxfp8T16, 1008, 3072), 9).takes_fp8());
    assert!(!asks(weight(Mxfp8T16, 768, 3072), 5960).takes_fp8(), "moe.latent_down");
    assert!(!asks(weight(RawBf16, 4096, 3072), 5960).takes_fp8() && !asks(weight(W25Q2, 4096, 768), 5960).takes_fp8());
    assert!(!SpkLinearArgs { row_sel: SPK_ROWS_COMMIT, ctl: mem(), ..asks(wqkv, 9) }.takes_fp8());
    assert_eq!((SPK_LINEAR_FP8, SPK_FP8_MIN_N, SpkLinearArgs::fp8_operand_bytes(5960, 3072)), (1, 1024, 5960 * 3088));
    // A decode step with the bit is the step without it.
    let step = asks(wqkv, 12);
    assert_eq!(
        call_with("spk_k_linear_decode", &words(&step), Some((mem(), 1 << 30))),
        call("spk_k_linear_decode", &words(&SpkLinearArgs { reserved: 0, ..step }))
    );
}

/// A call of the path without operand scratch, or with less than its rows need, is refused before anything is launched,
/// and so is scratch that the copies of 16 bytes cannot read.
#[test]
fn the_fp8_path_without_room_for_its_operands_is_refused() {
    let a = SpkLinearArgs { reserved: SPK_LINEAR_FP8, ..linear(weight(Int4G32T16, 4096, 3072), 256) };
    let need = SpkLinearArgs::fp8_operand_bytes(256, 3072);
    for scratch in [None, Some((mem(), need - 1)), Some((mem(), 0)), Some((0, 0))] {
        let got = call_with("spk_k_linear_prefill", &words(&a), scratch);
        assert!(got.status == SPK_E_INVALID && got.error.contains("bytes of operands") && got.kernels.is_empty(), "{scratch:?}: {got:?}");
    }
    assert_eq!(call_with("spk_k_linear_prefill", &words(&a), Some((mem(), need))).kernels, ["k_fp8_quant", "k_fp8_gemm"]);

    type Rt = *mut c_void;
    let create: unsafe extern "C" fn(u32, *mut Rt) -> i32 = function("spk_rt_create");
    let destroy: unsafe extern "C" fn(Rt) = function("spk_rt_destroy");
    let fp8: unsafe extern "C" fn(Rt, *mut c_void, u64) -> i32 = function("spk_rt_linear_fp8");
    let mut rt = std::ptr::null_mut();
    // SAFETY: the C interface as src/ffi.rs declares it, on a live runtime; the function keeps an address and reads nothing.
    unsafe {
        assert_eq!(create(0, &mut rt), SPK_OK);
        assert_eq!(fp8(rt, (mem() + 8) as *mut c_void, 4096), SPK_E_INVALID);
        assert_eq!(fp8(rt, std::ptr::null_mut(), 4096), SPK_E_INVALID);
        assert_eq!((fp8(rt, mem() as *mut c_void, 4096), fp8(rt, std::ptr::null_mut(), 0)), (SPK_OK, SPK_OK));
        assert_eq!(fp8(std::ptr::null_mut(), mem() as *mut c_void, 4096), SPK_E_INVALID);
        destroy(rt);
    }
}

/// The encoder's launchers say what they do not take. A grid they do launch is one CUDA takes, up to the largest picture.
#[test]
fn vision_calls_that_the_kernels_do_not_take_are_refused() {
    let (p, a, u) = (vision_product(SPK_VIS_ROPE), vision_attention(), patches());
    let off = "off a 16-byte boundary";
    for bad in [SpkVisLinearArgs { w: p.w + 8, ..p }, SpkVisLinearArgs { x: p.x + 8, ..p }] {
        refused("spk_v_linear", &bad, SPK_E_INVALID, off);
    }
    refused("spk_v_linear", &SpkVisLinearArgs { k: 588, ..p }, SPK_E_INVALID, "a weight [2048, 588]");
    refused("spk_v_linear", &SpkVisLinearArgs { epilogue: SPK_VIS_GATE, w2: 0, ..p }, SPK_E_INVALID, "a gate without its second weight");
    refused("spk_v_linear", &SpkVisLinearArgs { epilogue: 6, ..p }, SPK_E_INVALID, "unknown epilogue 6");
    for bad in [
        SpkVisLinearArgs { rope: 0, ..p },
        SpkVisLinearArgs { positions: 109, ..p },
        SpkVisLinearArgs { rows: 110 * 110 + 1, ..p },
        SpkVisLinearArgs { cols: 0, ..p },
        SpkVisLinearArgs { head_dim: 96, ..p },
    ] {
        refused("spk_v_linear", &bad, SPK_E_INVALID, "RoPE over");
    }
    refused("spk_v_attend", &SpkVisAttendArgs { k: a.k + 4, ..a }, SPK_E_INVALID, off);
    refused("spk_v_attend", &SpkVisAttendArgs { out: a.q, ..a }, SPK_E_INVALID, "takes the place of an input");
    for head_dim in [0, 4, 136] {
        refused("spk_v_attend", &SpkVisAttendArgs { head_dim, ..a }, SPK_E_INVALID, "heads of");
    }
    refused("spk_v_unfold", &SpkVisUnfoldArgs { stride: 587, ..u }, SPK_E_INVALID, "rows of 587");
    refused("spk_v_unfold", &SpkVisUnfoldArgs { y: u.x, ..u }, SPK_E_INVALID, "nothing to gather");
    refused("spk_v_norm", &SpkVisNormArgs { weight: mem(), x: mem(), y: mem(), rows: 0, d: 2048, ..Default::default() }, SPK_E_INVALID, "0 rows");

    for rows in (1..=40).chain([255, 256, 2049, 12_100]) {
        for epilogue in SPK_VIS_NONE..=SPK_VIS_GELU_ERF {
            assert_eq!(call("spk_v_linear", &words(&SpkVisLinearArgs { rows, ..vision_product(epilogue) })).status, SPK_OK, "{rows} rows");
        }
        assert_eq!(call("spk_v_attend", &words(&SpkVisAttendArgs { rows, ..a })).status, SPK_OK, "{rows} rows");
    }
}
