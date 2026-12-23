//! Exercise the hybrid program through the same K02/K03/K04 arguments the
//! device records. Replay the fusion on distinct, nonzero mixer reads.
use std::sync::{Arc, Mutex};

use sparkplug_core::arch::*;
use sparkplug_core::backend::*;
use sparkplug_core::numerics::{f32_to_bf16_bytes, round_bf16};
use sparkplug_core::reference::ReferenceBackend;
use sparkplug_core::testing::InterposedBackend;
use sparkplug_core::weights::{TensorFormat, TensorRole, WeightStore};
use sparkplug_core::ArchId;
use sparkplug_eagle3::{fixture, forward, load, Taps};
use sparkplug_format::fixture::parts::Parts;
use sparkplug_format::MemStore;
use sparkplug_models::{HybridArch, Routing};

const FC: &str = "mtp.eagle3.fc_3tap";
const TAPS: &str = "mtp.eagle3.taps";
const LIMITS: Limits = Limits { max_prefill_rows: 5, max_step_entries: 2, max_step_rows: 4, max_program_rows: 8, max_context: 32 };

fn base() -> Parts {
    Parts::of(&fixture::base_artifact(&fixture::tiny(), ArchId::TINY_FIXTURE, 13)).unwrap()
}

fn store(p: &Parts) -> MemStore {
    MemStore::from_bytes(&p.seal().unwrap()).unwrap()
}

fn arch(s: &MemStore) -> HybridArch {
    HybridArch::from_store(s, Routing::unpruned()).unwrap().with_window(WindowLimits::for_k(3).unwrap())
}

#[test]
fn the_pair_is_validated_at_open_and_again_at_bind() {
    let bad = |p: Parts, role: &str| {
        let s = store(&p);
        let error = HybridArch::from_store(&s, Routing::unpruned()).unwrap_err();
        assert!(error.to_string().contains(role), "{error}");
        // What the engine does not run, the reference does not draft with.
        assert!(load(&s, &fixture::tiny()).is_err(), "the loader has nothing against it: {error}");
    };
    let p = base();
    let graft = |t| p.clone().with_three_taps(TensorFormat::RawBf16, t);
    let valid = graft([1, 3, 5]);
    bad(valid.clone().without(&[TAPS]), "MtpTaps");
    bad(valid.clone().without(&[FC]), "MtpFc3Tap");
    for taps in [[3, 1, 5], [1, 1, 5], [0, 5, 5], [0, 2, 4], [1, 3, 65541], [0, u32::MAX, 5]] {
        bad(graft(taps), "MtpTaps");
    }
    let mut wrong = valid.clone();
    wrong.tensor(FC).0.shape.swap(0, 1);
    bad(wrong, "MtpFc3Tap");
    let mut wrong = valid.clone();
    wrong.tensor(TAPS).0.format = TensorFormat::RawF32 as u16;
    bad(wrong, "MtpTaps");
    let mut wrong = valid.clone();
    let t = &mut wrong.tensor(TAPS).0;
    t.rank = 2;
    t.shape[1] = 1;
    bad(wrong, "MtpTaps");
    let s = store(&valid);
    let other = store(&graft([0, 2, 5]));
    assert!(matches!(arch(&s).bind(&other, &ScratchMap::default(), s.recipe()), Err(sparkplug_core::error::ArchError::BadShape(m)) if m.contains("MtpTaps")));
}

fn bind(s: &MemStore, be: &mut ReferenceBackend) -> (Box<dyn BoundArch>, ScratchMap) {
    be.adopt(s.payload_region(), true).unwrap();
    let a = arch(s);
    let mut scratch = ScratchMap::default();
    for (name, bytes) in a.scratch_plan(&LIMITS).buffers {
        scratch.buffers.insert(name, be.alloc(bytes, MemClass::Scratch).unwrap());
    }
    (a.bind(s, &scratch, s.recipe()).unwrap(), scratch)
}

fn calls(emit: impl FnOnce(&mut dyn Backend)) -> Vec<OwnedCall> {
    let log = Arc::new(Mutex::new(Vec::new()));
    let out = log.clone();
    let mut recorder = ReferenceBackend::new();
    recorder.begin_graph().unwrap();
    let mut be = InterposedBackend::new(recorder).after(Box::new(move |c, _| out.lock().unwrap().push(OwnedCall::of(c))));
    emit(&mut be);
    be.inner.end_graph().unwrap();
    drop(be);
    Arc::try_unwrap(log).unwrap().into_inner().unwrap()
}

fn step(drafter: Drafter, k: u8, part: StepPart) -> StepShape {
    StepShape { entries: 2, k, head: HeadMode::Full, part, drafter }
}

fn fusion(c: &OwnedCall) -> bool {
    matches!(c, OwnedCall::ResidNorm(a) if a.ops == SPK_RN_TAP)
        || matches!(c, OwnedCall::LinearDecode(a) | OwnedCall::LinearPrefill(a) if a.epilogue == SPK_EPI_ADD_ROUNDED_BF16)
}

#[test]
fn only_trunk_pairs_take_the_fusion_in_whole_and_split_programs() {
    let p = base();
    let plain = store(&p);
    let s = store(&p.with_three_taps(TensorFormat::RawBf16, [1, 3, 5]));
    let d = fixture::tiny().d_model as u64;
    for m in [5, 11] {
        let limits = Limits { max_prefill_rows: m, ..LIMITS };
        let mut plan = arch(&plain).scratch_plan(&limits);
        assert!(plan.buffers.iter().all(|(name, _)| !matches!(name.as_str(), "mtp_hcat" | "mtp_fused")));
        let bytes = u64::from(m.max(8)) * d * 2;
        plan.buffers.extend([("mtp_hcat".into(), 3 * bytes), ("mtp_fused".into(), bytes)]);
        assert_eq!(arch(&s).scratch_plan(&limits), plan);
    }
    let (b, _) = bind(&plain, &mut ReferenceBackend::new());
    let whole = step(Drafter::Draft(3), 3, StepPart::Whole);
    assert!(!calls(|be| b.emit_step(whole, be).unwrap()).iter().any(fusion));
    let (mut b, scratch) = bind(&s, &mut ReferenceBackend::new());
    b.enable_dual_stream();
    let prefill = |mtp| PrefillRows { start: 0, len: 5, checkpoints: GridBitmap::default(), ring_in: 0, ring_out: 1, mtp };
    assert!(!calls(|be| b.emit_prefill(prefill(false), be).unwrap()).iter().any(fusion));
    assert!(!calls(|be| b.emit_step(step(Drafter::Off, 0, StepPart::Whole), be).unwrap()).iter().any(fusion));
    let split = calls(|be| {
        b.emit_step(StepShape { part: StepPart::TargetOnly, ..whole }, be).unwrap();
        b.emit_step(StepShape { part: StepPart::HeadOnly, ..whole }, be).unwrap();
        b.emit_step(StepShape { part: StepPart::DraftOnly, ..whole }, be).unwrap();
    });
    let norms = s.tensor(TensorRole::MtpNorms, Some(6)).unwrap().device_addr;
    for (program, rows, pairs) in [
        (calls(|be| b.emit_prefill(prefill(true), be).unwrap()), 5, 1),
        (calls(|be| b.emit_step(step(Drafter::Draft(3), 0, StepPart::Whole), be).unwrap()), 2, 3),
        (calls(|be| b.emit_step(step(Drafter::Track, 2, StepPart::Whole), be).unwrap()), 6, 1),
        (calls(|be| b.emit_step(whole, be).unwrap()), 8, 3),
        (split, 8, 3),
    ] {
        assert_eq!(program.iter().filter(|c| fusion(c)).count(), 4);
        let mut inputs = vec![];
        let mut slots = 0;
        for (i, c) in program.iter().enumerate() {
            match c {
                OwnedCall::ResidNorm(a) if a.ops == SPK_RN_TAP => {
                    let source = if slots < 2 {
                        let block = [2, 4][slots];
                        let weight = s.tensor(TensorRole::ResidMixerNorm, Some(block)).unwrap().device_addr;
                        assert!(matches!(program[i-1], OwnedCall::ResidNorm(prev) if prev.weight_a == weight && prev.out_a == a.plain_in));
                        "xa"
                    } else {
                        "fin"
                    };
                    assert_eq!((a.plain_in, a.rows), (scratch.get(source).unwrap(), rows));
                    assert_eq!(a.out_a, scratch.get("mtp_hcat").unwrap() + slots as u64 * 2 * d);
                    slots += 1;
                }
                OwnedCall::LinearDecode(a) | OwnedCall::LinearPrefill(a) if fusion(c) => {
                    assert_eq!((slots, a.rows, a.row_sel), (3, rows, SPK_ROWS_ALL));
                    assert_eq!((a.x, a.add, a.y), (scratch.get("mtp_hcat").unwrap(), scratch.get("fin").unwrap(), scratch.get("mtp_fused").unwrap()));
                }
                OwnedCall::ResidNorm(a) if a.ops & SPK_RN_PAIR != 0 && a.weight_a == norms => inputs.push(a.update),
                OwnedCall::HeadScreen(a) if a.shortlist == 0 => assert_eq!(a.x, scratch.get("fin").unwrap()),
                _ => (),
            }
        }
        assert_eq!(inputs.len(), pairs);
        assert_eq!(inputs[0], scratch.get("mtp_fused").unwrap());
        assert!(inputs[1..].iter().all(|&x| x == scratch.get("xa").unwrap()));
    }
}

#[test]
fn captured_fusion_matches_forward_for_every_row_and_format() {
    let a = fixture::tiny();
    let p = base();
    for (format, zero) in [(TensorFormat::RawBf16, true), (TensorFormat::RawBf16, false), (TensorFormat::Int4G32T16, false), (TensorFormat::Mxfp8T16, false)] {
        let mut graft = p.clone().with_three_taps(format, a.taps.map(u32::from));
        if zero {
            graft.tensor(FC).1.fill(0);
        }
        let s = store(&graft);
        let fc = load(&s, &a).unwrap().fc_3tap.unwrap();
        let mut be = ReferenceBackend::new();
        let (b, scratch) = bind(&s, &mut be);
        let program = calls(|be| b.emit_step(step(Drafter::Draft(3), 3, StepPart::Whole), be).unwrap());
        let inputs = ["xa", "xb", "fin"].map(|name| scratch.get(name).unwrap());
        be.begin_graph().unwrap();
        for (i, call) in program.iter().filter(|c| fusion(c)).enumerate() {
            // Use separate sources for the two successive values of xa in this isolated replay.
            if let OwnedCall::ResidNorm(r) = call {
                be.launch(&KernelCall::ResidNorm(&SpkResidNormArgs { plain_in: inputs[i], ..*r })).unwrap();
            } else {
                be.launch(&call.as_call()).unwrap();
            }
        }
        let graph = be.end_graph().unwrap();
        for seed in [4, 17] {
            let mut rng = sparkplug_format::fixture::Rng::new(seed);
            let mut expected = Vec::new();
            let mut cat = Vec::new();
            for r in 0..8 {
                let [x, y, fin] = inputs.map(|addr| {
                    let v: Vec<_> = (0..a.d_model).map(|_| round_bf16(rng.normal())).collect();
                    be.mem_mut().put_bf16(addr + (r * a.d_model * 2) as u64, &v).unwrap();
                    v
                });
                let taps = Taps::capture(&x, &y, &fin, a.eps);
                cat.extend(taps.hcat(a.eps));
                expected.extend(forward::fuse(&fc, &taps, &fin, a.eps));
            }
            be.run_graph(graph).unwrap();
            let bytes = |name| be.mem().read(scratch.get(name).unwrap(), scratch.buffers[name].bytes as usize).unwrap();
            assert_eq!(bytes("mtp_hcat"), f32_to_bf16_bytes(&cat));
            assert_eq!(bytes("mtp_fused"), f32_to_bf16_bytes(&expected));
            assert_eq!(bytes("mtp_fused") == bytes("fin"), zero);
        }
    }
}
