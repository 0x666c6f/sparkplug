//! `EngineConfig::prefill_fp8` at seam S1: which calls of a request ask K04 for the FP8 tensor core
//! (`SPK_LINEAR_FP8`), and that nothing else of a request changes. The kernels are the device's
//! (sparkplug-cuda `tests/prefill.rs`); the reference computes a call the path takes by the path's arithmetic
//! (`reference::fp8`), and every other call as without the bit.
mod common;

use std::collections::BTreeSet;
use std::sync::{Arc, Mutex};

use common::*;
use sparkplug_core::arch::{Fp8Class, PrefillFp8};
use sparkplug_core::backend::*;
use sparkplug_core::ids::{RecipeId, TokenId};
use sparkplug_core::layouts::{int4_decode, int4_stride, mxfp8_decode, mxfp8_stride};
use sparkplug_core::numerics::{bf16_slice_to_f32, clamped_relu2_bf16, f32_to_bf16_bytes, round_bf16};
use sparkplug_core::reference::{fp8, ReferenceBackend};
use sparkplug_core::testing::CallFilter;
use sparkplug_core::weights::{TensorFormat, TensorRole, WeightStore};
use sparkplug_format::formats::{int4, mxfp8};
use sparkplug_format::MemStore;

/// A dense call of a request: prefill or step, the matrix by its shape and its place among the weights (the runs
/// of a test load the same artifact, each into memory of its own), its rows, whether it asks for the path, and
/// whether K04 takes it that way.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Call {
    prefill: bool,
    matrix: (u32, u32, u64),
    rows: u32,
    asks: bool,
    takes: bool,
}

/// The tokens of a request with `--prefill-fp8 classes`, and its dense calls.
fn run(classes: PrefillFp8, prompt: &[TokenId], max_prefill_rows: u32) -> (Vec<TokenId>, Vec<Call>) {
    let calls = Arc::new(Mutex::new(Vec::<(Call, u64)>::new()));
    let seen = calls.clone();
    let watch: CallFilter = Box::new(move |c: &KernelCall<'_>| {
        if let KernelCall::LinearDecode(a) | KernelCall::LinearPrefill(a) = *c {
            let prefill = matches!(c, KernelCall::LinearPrefill(_));
            let call = Call { prefill, matrix: (a.w.n, a.w.k, 0), rows: a.rows, asks: a.reserved & SPK_LINEAR_FP8 != 0, takes: prefill && a.takes_fp8() };
            seen.lock().unwrap().push((call, a.w.dev));
            assert_eq!(a.reserved & !SPK_LINEAR_FP8, 0);
        }
        false
    });
    let r = rig_with(RigOptions {
        recipe: RecipeId::W25_INT4_MXFP8,
        prefill_fp8: classes,
        default_k: 2,
        max_prefill_rows,
        pause_on: Some(watch),
        ..Default::default()
    });
    let tokens = r.greedy(prompt, 20);
    let calls = calls.lock().unwrap().clone();
    // The weights lie in one order in every run: an address becomes its rank.
    let places: BTreeSet<u64> = calls.iter().map(|c| c.1).collect();
    let rank = |dev: u64| places.iter().position(|&p| p == dev).unwrap() as u64;
    (tokens, calls.iter().map(|&(c, dev)| Call { matrix: (c.matrix.0, c.matrix.1, rank(dev)), ..c }).collect())
}

/// The matrices of the tiny artifact's trunk that are of `class`, by their addresses in a run's calls: the
/// calls of a prefill pass come block by block in the order of the program, so a class is found by its tensors'
/// roles in the artifact.
fn roles_of(class: Fp8Class) -> &'static [TensorRole] {
    match class {
        Fp8Class::GdpWqkvGate => &[TensorRole::GdpWqkvGate],
        Fp8Class::GdpOProj => &[TensorRole::GdpOproj],
        Fp8Class::MlpW1 => &[TensorRole::MlpW1],
        Fp8Class::MlpW2 => &[TensorRole::MlpW2],
        Fp8Class::DsaQkvProj => &[TensorRole::DsaQkv],
        Fp8Class::DsaOProj => &[TensorRole::DsaOproj],
        Fp8Class::MoeLatentUp => &[TensorRole::MoeLatentUp],
        Fp8Class::MoeSharedW1 => &[TensorRole::MoeSharedW1],
        Fp8Class::MoeSharedW2 => &[TensorRole::MoeSharedW2],
    }
}

/// How many tensors of the trunk each class has in the tiny artifact; the drafter's layer comes after the trunk's.
fn trunk_tensors(class: Fp8Class) -> usize {
    let store = MemStore::from_bytes(artifact(RecipeId::W25_INT4_MXFP8)).unwrap();
    let blocks = store.tensors().iter().filter(|t| t.role() == Some(TensorRole::MoeGate)).map(|t| t.layer).max().unwrap();
    store.tensors().iter().filter(|t| t.role().is_some_and(|r| roles_of(class).contains(&r)) && t.layer < blocks).count()
}

/// Off, which is the default, no call carries the bit; and a run with the bit on calls that K04 does not take
/// that way is the run without it, token for token.
#[test]
fn off_no_call_asks_and_a_call_that_is_not_taken_changes_nothing() {
    let prompt = long_prompt(&rig(), 70);
    let (want, plain) = run(PrefillFp8::NONE, &prompt, 32);
    assert!(plain.iter().all(|c| !c.asks && !c.takes));
    assert!(plain.iter().any(|c| c.prefill && c.rows == 32) && plain.iter().any(|c| !c.prefill));

    let (got, calls) = run(PrefillFp8::all(), &prompt, 32);
    // The same calls in the same order, but for the bit.
    let bare = |calls: &[Call]| calls.iter().map(|c| (c.prefill, c.matrix, c.rows)).collect::<Vec<_>>();
    assert_eq!(bare(&calls), bare(&plain));
    assert!(calls.iter().any(|c| c.asks));
    // The tiny model has no matrix of SPK_FP8_MIN_N rows, so K04 takes none of them: nothing is computed otherwise.
    let store = MemStore::from_bytes(artifact(RecipeId::W25_INT4_MXFP8)).unwrap();
    assert!(store.tensors().iter().filter(|t| t.dims().len() == 2).all(|t| t.dims()[0] < SPK_FP8_MIN_N));
    assert!(calls.iter().all(|c| !c.takes));
    assert_eq!(got, want);
}

/// Only prefill calls ask, never a step's and never the drafter's; and only for the matrices of the classes
/// that are on. A class has as many matrices as the trunk has tensors of its roles.
#[test]
fn only_prefill_calls_of_the_classes_that_are_on_ask() {
    let prompt = long_prompt(&rig(), 70);
    let asking = |classes: PrefillFp8| {
        let (_, calls) = run(classes, &prompt, 32);
        assert!(calls.iter().all(|c| c.prefill || !c.asks), "a step asks: {calls:?}");
        // A matrix asks in every pass or in none.
        let of = |asks: bool| calls.iter().filter(|c| c.prefill && c.asks == asks).map(|c| c.matrix).collect::<BTreeSet<_>>();
        let (yes, no) = (of(true), of(false));
        assert!(yes.is_disjoint(&no));
        yes
    };
    let all = asking(PrefillFp8::all());
    assert_eq!(all.len(), Fp8Class::ALL.iter().map(|&c| trunk_tensors(c)).sum::<usize>());
    let mut union = BTreeSet::new();
    for class in Fp8Class::ALL {
        let one = asking(PrefillFp8::of(&[class]));
        assert_eq!(one.len(), trunk_tensors(class), "{}", class.name());
        assert!(one.is_subset(&all) && one.is_disjoint(&union), "{}", class.name());
        union.extend(one);
    }
    assert_eq!(union, all);
    assert_eq!(asking(PrefillFp8::copy_free()).len(), Fp8Class::COPY_FREE.iter().map(|&c| trunk_tensors(c)).sum::<usize>());
}

/// The names of `--prefill-fp8`.
#[test]
fn the_flag_reads_classes_and_the_two_sets() {
    let parse = |s: &str| s.parse::<PrefillFp8>();
    assert_eq!((parse("off"), parse(""), parse(" off ")), (Ok(PrefillFp8::NONE), Ok(PrefillFp8::NONE), Ok(PrefillFp8::NONE)));
    assert_eq!(parse("all"), Ok(PrefillFp8::all()));
    assert_eq!(parse("copy-free"), Ok(PrefillFp8::of(&[Fp8Class::DsaQkvProj, Fp8Class::DsaOProj, Fp8Class::MoeLatentUp])));
    assert_eq!(parse("mlp.w2, gdp.wqkv_gate"), Ok(PrefillFp8::of(&[Fp8Class::GdpWqkvGate, Fp8Class::MlpW2])));
    assert_eq!(parse("copy-free,gdp.o_proj").unwrap().to_string(), "gdp.o_proj,dsa.qkv_proj,dsa.o_proj,moe.latent_up");
    assert_eq!((PrefillFp8::NONE.to_string(), PrefillFp8::all().classes().count()), ("off".to_string(), 9));
    for class in Fp8Class::ALL {
        assert_eq!(parse(class.name()), Ok(PrefillFp8::of(&[class])));
        assert_eq!(parse(&PrefillFp8::of(&[class]).to_string()), Ok(PrefillFp8::of(&[class])));
    }
    // The two matrices the path loses on are no classes, and neither is a misspelt one.
    for bad in ["moe.latent_down", "dsa.wq_b", "ALL", "all,", "gdp.wqkv"] {
        assert!(parse(bad).unwrap_err().contains("is no class of matrices"), "{bad}");
    }
}

fn noise(i: usize) -> f32 {
    ((i.wrapping_mul(2654435761) >> 7) % 20001) as f32 / 10000.0 - 1.0
}

/// What the reference makes of a call K04 takes on the FP8 path: for every row the exact product of the stored
/// weights with the row's activations as E4M3 operands, times the row's scale, through the epilogue. That is
/// another result than K04's, a few percent of a row away. A call the rule does not hold for (8 rows, a step,
/// a call that does not ask) is K04's, bit for bit.
#[test]
fn the_reference_rounds_the_activations_of_a_call_the_path_takes_and_of_no_other() {
    let (n, k, rows) = (1024usize, 128usize, 12usize);
    let w: Vec<f32> = (0..n * k).map(|i| noise(i) * 0.05 * (1.0 + (i / k % 7) as f32) * (1.0 + (i % k / 32 % 3) as f32)).collect();
    let x: Vec<f32> =
        bf16_slice_to_f32(&f32_to_bf16_bytes(&(0..rows * k).map(|i| noise(i + 7 * n) * if i % 97 == 3 { 40.0 } else { 1.0 }).collect::<Vec<f32>>()));
    let add: Vec<f32> = bf16_slice_to_f32(&f32_to_bf16_bytes(&(0..rows * n).map(|i| noise(i + 99) * 3.0).collect::<Vec<f32>>()));
    let tiled = [
        (TensorFormat::Int4G32T16, int4::pack(&int4::quantize(&w, n, k)), int4_stride(k as u64), int4::sub_offsets(k as u64)),
        (TensorFormat::Mxfp8T16, mxfp8::pack(&mxfp8::online(&w, n, k)), mxfp8_stride(k as u64), mxfp8::sub_offsets(k as u64)),
    ];
    for (format, bytes, stride_bytes, sub_offsets) in tiled {
        let matrix = if format == TensorFormat::Int4G32T16 { int4_decode(&bytes, n, k) } else { mxfp8_decode(&bytes, n, k) };
        let mut b = ReferenceBackend::new();
        assert!(b.prefill_fp8(0, 0).unwrap());
        let mut put = |bytes: &[u8]| {
            let buf = b.alloc(bytes.len() as u64, MemClass::Scratch).unwrap();
            b.write(buf.dev, bytes).unwrap();
            buf.dev
        };
        let dev = put(&bytes);
        let w = SpkWeight {
            dev,
            bytes: bytes.len() as u64,
            format: format as u32,
            n: n as u32,
            k: k as u32,
            group: 32,
            tile_rows: 16,
            stride_bytes,
            sub_offsets,
            ..Default::default()
        };
        let a = SpkLinearArgs {
            w,
            x: put(&f32_to_bf16_bytes(&x)),
            y: put(&vec![0; rows * n * 2]),
            add: put(&f32_to_bf16_bytes(&add)),
            rows: rows as u32,
            ..Default::default()
        };
        let mut run = |a: SpkLinearArgs, prefill: bool| {
            b.launch(&if prefill { KernelCall::LinearPrefill(&a) } else { KernelCall::LinearDecode(&a) }).unwrap();
            let mut out = vec![0u8; a.rows as usize * n * 2];
            b.read(a.y, &mut out).unwrap();
            out
        };
        for epilogue in [SPK_EPI_NONE, SPK_EPI_CLAMPED_RELU2_BF16, SPK_EPI_ADD_BF16] {
            let plain = SpkLinearArgs { epilogue, ..a };
            let asks = SpkLinearArgs { reserved: SPK_LINEAR_FP8, ..plain };
            assert!(asks.takes_fp8() && !plain.takes_fp8());
            let (exact, got) = (run(plain, true), run(asks, true));
            // By hand.
            let mut want = vec![];
            for r in 0..rows {
                let (codes, scale) = fp8::operands(&x[r * k..(r + 1) * k]);
                let mut y = vec![0.0f32; n];
                matrix.matvec(&codes, &mut y);
                y.iter_mut().for_each(|v| *v *= scale);
                match epilogue {
                    SPK_EPI_CLAMPED_RELU2_BF16 => y.iter_mut().for_each(|v| *v = clamped_relu2_bf16(round_bf16(*v), 16.0)),
                    SPK_EPI_ADD_BF16 => y.iter_mut().zip(&add[r * n..]).for_each(|(v, a)| *v += a),
                    _ => {}
                }
                want.extend(f32_to_bf16_bytes(&y));
            }
            assert!(got == want, "{format:?}, epilogue {epilogue}: not the product over the rounded activations");
            let (y, e) = (bf16_slice_to_f32(&got), bf16_slice_to_f32(&exact));
            let rel = (y.iter().zip(&e).map(|(a, b)| (*a as f64 - *b as f64).powi(2)).sum::<f64>() / e.iter().map(|b| (*b as f64).powi(2)).sum::<f64>()).sqrt();
            assert!(rel > 2e-3 && rel < 0.1, "{format:?}, epilogue {epilogue}: {rel:.3e} from K04");
            // Not a call of the path: a step, and a pass of 8 rows.
            assert!(run(asks, false) == run(plain, false), "{format:?}, epilogue {epilogue}: a step with the bit");
            let (eight, eight_plain) = (SpkLinearArgs { rows: 8, ..asks }, SpkLinearArgs { rows: 8, ..plain });
            assert!(!eight.takes_fp8() && run(eight, true) == run(eight_plain, true), "{format:?}, epilogue {epilogue}: 8 rows with the bit");
        }
    }
}
