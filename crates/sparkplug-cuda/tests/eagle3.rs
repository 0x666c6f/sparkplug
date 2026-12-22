//! CPU capture through the CUDA graph table, including launch rewrites.
use sparkplug_core::arch::{HeadMode, Limits, ModelArch, ScratchMap, StepPart, WindowLimits};
use sparkplug_core::backend::{Backend, MemClass, SPK_EPI_ADD_ROUNDED_BF16, SPK_RN_TAP};
use sparkplug_core::weights::{TensorFormat, TensorRole, WeightStore};
use sparkplug_core::RecipeId;
use sparkplug_cuda::levers::Levers;
use sparkplug_cuda::step_graph::{GraphKey, GraphPolicy, GraphState, Launch, OwnedCall, PerEntry, RefM2, StepControl, StepGraphs};
use sparkplug_format::fixture::{parts::Parts, wide};
use sparkplug_format::MemStore;
use sparkplug_models::{HybridArch, Routing};

#[test]
fn stock_taps_survive_graph_capture_and_launch_rewrites() {
    // Keep the 40 layer indices, shrink the matrices.
    let mut params = wide::nemochonk(&("M".repeat(39) + "*E"));
    params["dim"] = 64.into();
    params["gdp"]["n_qk_heads"] = 2.into();
    params["gdp"]["n_v_heads"] = 2.into();
    params["moe"]["expert_hidden_dim"] = 128.into();
    params["moe"]["expert_latent_dim"] = 64.into();
    let base = wide::artifact(&params, RecipeId::MXFP4, 7).unwrap();
    let graft = Parts::of(&base).unwrap().with_three_taps(TensorFormat::Int4G32T16, [2, 20, 39]);
    let store = MemStore::from_bytes(&graft.seal().unwrap()).unwrap();
    let arch = HybridArch::from_store(&store, Routing::unpruned()).unwrap().with_window(WindowLimits::for_k(3).unwrap());
    let mut be = RefM2::new();
    be.adopt(store.payload_region(), true).unwrap();
    let control = StepControl::new(&mut be, 1, 0).unwrap();
    let mut scratch = ScratchMap::default();
    scratch.control = control.map().entry(0, &scratch.control);
    let limits = Limits { max_prefill_rows: 1, max_step_entries: 1, max_step_rows: 4, max_program_rows: 4, max_context: 32 };
    for (name, bytes) in arch.scratch_plan(&limits).buffers {
        scratch.buffers.insert(name, be.alloc(bytes, MemClass::Scratch).unwrap());
    }
    let program = PerEntry::new(vec![arch.bind(&store, &scratch, store.recipe()).unwrap()]);
    let policy = GraphPolicy { k: 3, head: HeadMode::Full, levers: Levers::ALL, ..Default::default() };
    let mut graphs = StepGraphs::new(policy, control.map());
    for (part, taps, projections) in [(StepPart::Whole, 3, 1), (StepPart::TargetOnly, 2, 0), (StepPart::HeadOnly, 0, 0), (StepPart::DraftOnly, 1, 1)] {
        let key = GraphKey::fast(3, 3, HeadMode::Full).with_part(part);
        let GraphState::Captured(id) = graphs.capture(&mut be, &program, key).unwrap() else { panic!("failed to capture {part:?}") };
        let list = be.graph(*id).unwrap();
        let (mut count, mut fused) = (0, 0);
        for (i, launch) in list.iter().enumerate() {
            match launch {
                Launch::Kernel(OwnedCall::ResidNorm(a)) if a.ops == SPK_RN_TAP => {
                    let slot = if part == StepPart::DraftOnly { 2 } else { count };
                    if slot < 2 {
                        let weight = store.tensor(TensorRole::ResidMixerNorm, Some([3, 21][slot])).unwrap();
                        assert!(matches!(list[i-1], Launch::Kernel(OwnedCall::ResidNorm(prev)) if prev.weight_a == weight.device_addr));
                    }
                    assert_eq!(a.out_a, scratch.get("mtp_hcat").unwrap() + slot as u64 * 128);
                    count += 1;
                }
                Launch::Kernel(OwnedCall::LinearDecode(a)) if a.epilogue == SPK_EPI_ADD_ROUNDED_BF16 => {
                    assert_eq!((a.rows, a.x, a.add), (4, scratch.get("mtp_hcat").unwrap(), scratch.get("fin").unwrap()));
                    fused += 1;
                }
                _ => (),
            }
        }
        assert_eq!((count, fused), (taps, projections), "{part:?}");
    }
}

/// G-TAP2, isolated from the upstream trunk's rounding. Compare the actual
/// graph's BF16 buffers against the CPU kernels on identical inputs.
#[cfg(feature = "cuda")]
#[test]
fn device_graph_matches_the_ordered_reference() {
    use sparkplug_core::backend::{KernelCall, SpkLinearArgs, SpkResidNormArgs};
    use sparkplug_core::numerics::f32_to_bf16_bytes;
    use sparkplug_core::reference::ReferenceBackend;
    use sparkplug_cuda::CudaBackend;
    use sparkplug_format::fixture::Rng;
    use sparkplug_models::hybrid::spk_weight;

    let mut params = wide::nemochonk("MM*E");
    params["dim"] = 256.into();
    params["moe"]["expert_hidden_dim"] = 128.into();
    params["moe"]["expert_latent_dim"] = 64.into();
    let base = Parts::of(&wide::artifact(&params, RecipeId::MXFP4, 9).unwrap()).unwrap();
    for format in [TensorFormat::RawBf16, TensorFormat::Int4G32T16, TensorFormat::Mxfp8T16] {
        let graft = base.clone().with_three_taps(format, [0, 1, 2]);
        let store = MemStore::from_bytes(&graft.seal().unwrap()).unwrap();
        let fc = store.tensor(TensorRole::MtpFc3Tap, Some(3)).unwrap();
        let run = |be: &mut dyn Backend| {
            let mut w = spk_weight(&fc);
            w.dev = be.alloc(w.bytes, MemClass::Scratch).unwrap().dev;
            be.write(w.dev, fc.host).unwrap();
            let rows = 4;
            let bytes = u64::from(rows * w.n * 2);
            let mut alloc = |n| be.alloc(n, MemClass::Scratch).unwrap().dev;
            let (inputs, x, y) = (alloc(3 * bytes), alloc(3 * bytes), alloc(bytes));
            be.begin_graph().unwrap();
            for slot in 0..3 {
                let tap = SpkResidNormArgs {
                    plain_in: inputs + slot * bytes,
                    out_a: x + slot * u64::from(w.n) * 2,
                    eps: 1e-5,
                    ops: SPK_RN_TAP,
                    d_model: w.n,
                    rows,
                    ..Default::default()
                };
                be.launch(&KernelCall::ResidNorm(&tap)).unwrap();
            }
            let args = SpkLinearArgs { w, x, y, add: inputs + 2 * bytes, epilogue: SPK_EPI_ADD_ROUNDED_BF16, rows, ..Default::default() };
            be.launch(&KernelCall::LinearDecode(&args)).unwrap();
            let graph = be.end_graph().unwrap();
            let mut rng = Rng::new(73);
            let mut results = Vec::new();
            for _ in 0..2 {
                let values: Vec<_> = (0..3 * bytes / 2).map(|_| rng.normal()).collect();
                be.write(inputs, &f32_to_bf16_bytes(&values)).unwrap();
                be.run_graph(graph).unwrap();
                let mut out = vec![0; 4 * bytes as usize];
                let (cat, fused) = out.split_at_mut(3 * bytes as usize);
                be.read(x, cat).unwrap();
                be.read(y, fused).unwrap();
                results.push(out);
            }
            results
        };
        assert_eq!(run(&mut CudaBackend::new().unwrap()), run(&mut ReferenceBackend::new()), "{format:?}");
    }
}
