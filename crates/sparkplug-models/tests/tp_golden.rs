//! Records what `sparkplug_tp::fixture` and `sparkplug_tp::step` are held to: the tiny fixture's
//! tensors and what the engine computes with them on the reference backend, as digests in
//! `crates/sparkplug-tp/tests/data/fixture_golden.txt`.
//!
//! That crate depends on `libc` alone, so it carries its own copy of the fixture's step to run as one
//! rank of two (gate G-T2 on a CPU) and compares it with this file. This test compares the file
//! with the engine. If it fails, the engine's arithmetic, its draft policy or the fixture has changed, and the
//! port has to follow: `SPARKPLUG_TP_GOLDEN=write cargo test -p sparkplug-models --test tp_golden`
//! writes the new values, and `cargo test -p sparkplug-tp --test fixture_step` says what no longer agrees.
mod common;

use common::{artifact, fixed, long_prompt, rig, rig_with, RigOptions};
use sparkplug_core::backend::{Backend, KernelCall, SpkStepCtl, SPK_HEAD_FULL};
use sparkplug_core::engine::emitted_tokens;
use sparkplug_core::ids::RecipeId;
use sparkplug_core::layouts::{bf16_decode, int4_decode, mxfp4_expert_decode, mxfp8_decode, w25_expert_decode, ExpertGeom, GroupMatrix};
use sparkplug_core::weights::{TensorDesc, TensorFormat, WeightStore};
use sparkplug_format::fixture::{EXPERTS, EXPERT_HIDDEN, EXPERT_LATENT, VOCAB};
use sparkplug_format::MemStore;
use std::fmt::Write;
use std::sync::{Arc, Mutex};

const FILE: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../sparkplug-tp/tests/data/fixture_golden.txt");

/// FNV-1a over 32-bit words, little-endian.
struct Digest(u64);

impl Digest {
    fn new() -> Digest {
        Digest(0xcbf2_9ce4_8422_2325)
    }
    fn add(&mut self, words: impl IntoIterator<Item = u32>) {
        for b in words.into_iter().flat_map(u32::to_le_bytes) {
            self.0 = (self.0 ^ b as u64).wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    fn of(words: impl IntoIterator<Item = u32>) -> u64 {
        let mut d = Digest::new();
        d.add(words);
        d.0
    }
}

/// The functions of the machine's `libm` that the kernels call: two machines on which this differs
/// may differ in the last bits of the logits.
fn math() -> u64 {
    let x = |i: u32| (i as f32 - 2_048.0) / 128.0;
    Digest::of((0..4_096).flat_map(|i| [x(i).exp(), x(i).tanh(), x(i).exp().ln_1p()].map(f32::to_bits)))
}

/// What a tensor decodes to, row by row: the weights of a quantised one, then its scales.
fn decoded(bytes: &[u8], t: &TensorDesc) -> Vec<f32> {
    let (n, k) = (t.shape[0] as usize, t.shape[1] as usize);
    let words = || bytes.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap()));
    let geom = ExpertGeom { n_mid: EXPERT_HIDDEN, k_lat: EXPERT_LATENT };
    let records = || bytes.chunks(bytes.len() / EXPERTS);
    let both = |(w1, w2): (Vec<f32>, Vec<f32>)| [w1, w2].concat();
    let grouped = |m: GroupMatrix| [m.q, m.scale].concat();
    match t.format().unwrap() {
        TensorFormat::Int4G32T16 => grouped(int4_decode(bytes, n, k)),
        TensorFormat::Mxfp8T16 => grouped(mxfp8_decode(bytes, n, k)),
        TensorFormat::RawBf16 => bf16_decode(bytes),
        TensorFormat::RawF32 => words().map(f32::from_bits).collect(),
        TensorFormat::RawU32 => words().map(|v| v as f32).collect(),
        TensorFormat::W25Q2 => records().flat_map(|r| both(w25_expert_decode(r, geom))).collect(),
        TensorFormat::Mxfp4 => records().flat_map(|r| both(mxfp4_expert_decode(r, geom))).collect(),
        other => panic!("{other:?}"),
    }
}

/// What the drafts of a scripted run are: the token that follows, except at these places.
fn scripted(truth: &[u32], index: usize) -> Option<u32> {
    let token = *truth.get(index)?;
    Some(if index % 5 == 0 || index % 7 == 3 { (token + 1) % VOCAB as u32 } else { token })
}

/// The tokens after `prompt`, and digests of the logits of every launch of the head and of every
/// token the drafter came up with. `truth` scripts the drafts that the engine goes on with.
fn run(prompt: &[u32], k: u8, truth: Option<Vec<u32>>) -> (Vec<u32>, u64, u64) {
    struct Seen {
        logits: Digest,
        drafts: Digest,
        /// The address of the step control block.
        ctl: u64,
    }
    let seen = Arc::new(Mutex::new(Seen { logits: Digest::new(), drafts: Digest::new(), ctl: 0 }));
    let tap = seen.clone();
    let after = Box::new(move |call: &KernelCall<'_>, backend: &mut dyn Backend| {
        let mut seen = tap.lock().unwrap();
        let read = |backend: &mut dyn Backend, at, n: usize| {
            let mut bytes = vec![0u8; n * 4];
            backend.read(at, &mut bytes).unwrap();
            bytes.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect::<Vec<u32>>()
        };
        match call {
            KernelCall::SampleVerify(a) => seen.ctl = a.ctl,
            KernelCall::HeadScreen(a) if a.shortlist == 0 => {
                assert!(a.ops & SPK_HEAD_FULL != 0 && a.logits != 0, "the full head is not in use");
                seen.logits.add(read(backend, a.logits, a.rows as usize * VOCAB));
            }
            KernelCall::HeadScreen(a) => {
                seen.drafts.add(read(backend, a.argmax_out, 1));
                let mut ctl = [0u8; SpkStepCtl::BYTES];
                backend.read(seen.ctl, &mut ctl).unwrap();
                // K14 has moved on: draft j is the token at `position + 1 + j`.
                let j = (a.argmax_out - seen.ctl - SpkStepCtl::window_id_offset(1)) / 4;
                let index = (SpkStepCtl::from_bytes(&ctl).position + 1 + j) as usize;
                if let Some(token) = truth.as_ref().and_then(|t| scripted(t, index)) {
                    backend.write(a.argmax_out, &token.to_le_bytes()).unwrap();
                }
            }
            _ => {}
        }
    });
    let r = rig_with(RigOptions { default_k: k, after: Some(after), ..Default::default() });
    let events = r.run(fixed(prompt, 256));
    drop(r);
    let seen = seen.lock().unwrap();
    (emitted_tokens(&events), seen.logits.0, seen.drafts.0)
}

fn golden() -> String {
    let mut out = String::from(
        "# What the engine's reference backend computes on the tiny fixture (seed 7, recipe w25-int4-mxfp8).\n\
         # Written by crates/sparkplug-models/tests/tp_golden.rs, read by tests/fixture_step.rs. Digests: FNV-1a over 32-bit words.\n\
         # math: exp, tanh and ln_1p of the machine that wrote it. tensor: name, bytes, digest of the decoded values.\n\
         # run: drafts per step, prompt length, digests of the 256 tokens, of all logits of the head, of all drafts; the first tokens.\n",
    );
    writeln!(out, "math {:016x}", math()).unwrap();
    let store = MemStore::from_bytes(artifact(RecipeId::W25_INT4_MXFP8)).unwrap();
    for t in store.tensors().iter().filter(|t| !t.name.starts_with("head.q2")) {
        let values = decoded(&store.bytes()[t.offset as usize..][..t.bytes as usize], t);
        writeln!(out, "tensor {} {} {:016x}", t.name, t.bytes, Digest::of(values.iter().map(|v| v.to_bits()))).unwrap();
    }
    let r = rig();
    let prompt = long_prompt(&r, 715);
    drop(r);
    writeln!(out, "prompt {}", prompt.iter().map(u32::to_string).collect::<Vec<_>>().join(" ")).unwrap();
    // The 32 prompts of gate G-X1 (tests/speculation.rs, X-15), and scripted drafts on some of them.
    let lines: Vec<String> = std::thread::scope(|s| {
        let threads: Vec<_> = (0..4usize)
            .map(|t| {
                let prompt = &prompt;
                s.spawn(move || {
                    let mut lines = Vec::new();
                    for i in (t..32).step_by(4) {
                        let prompt = &prompt[..2 + 23 * i];
                        let line = |kind: &str, (tokens, logits, drafts): &(Vec<u32>, u64, u64)| {
                            assert_eq!(tokens.len(), 256);
                            let first = tokens[..8].iter().map(u32::to_string).collect::<Vec<_>>().join(" ");
                            format!("{kind} {} {:016x} {logits:016x} {drafts:016x} {first}", prompt.len(), Digest::of(tokens.iter().copied()))
                        };
                        let plain = run(prompt, 0, None);
                        lines.push((i, line("run 0", &plain)));
                        lines.push((i, line("run 2", &run(prompt, 2, None))));
                        if i % 4 == 1 {
                            let truth = [prompt, &plain.0].concat();
                            lines.push((i, line("scripted 1", &run(prompt, 1, Some(truth.clone())))));
                            lines.push((i, line("scripted 2", &run(prompt, 2, Some(truth)))));
                        }
                    }
                    lines
                })
            })
            .collect();
        let mut lines: Vec<(usize, String)> = threads.into_iter().flat_map(|t| t.join().unwrap()).collect();
        lines.sort_by_key(|l| l.0);
        lines.into_iter().map(|l| l.1).collect()
    });
    out + &lines.join("\n") + "\n"
}

#[test]
fn the_golden_file_of_the_tp_step_is_what_the_engine_computes() {
    let now = golden();
    if std::env::var("SPARKPLUG_TP_GOLDEN").is_ok_and(|v| v == "write") {
        std::fs::write(FILE, &now).unwrap();
        return;
    }
    let file = std::fs::read_to_string(FILE).unwrap_or_else(|e| panic!("{FILE}: {e}"));
    let math = |text: &str| text.lines().find(|l| l.starts_with("math ")).map(str::to_string);
    if math(&file) != math(&now) {
        // Tensors do not depend on libm; the logits may, in their last bits.
        eprintln!("tp_golden: this machine's exp, tanh or ln_1p differ from the ones the file was written with: ONLY THE TENSORS WERE COMPARED");
        let tensors = |text: &str| text.lines().filter(|l| l.starts_with("tensor ") || l.starts_with("prompt ")).map(str::to_string).collect::<Vec<_>>();
        assert_eq!(tensors(&file), tensors(&now));
        return;
    }
    for (file, now) in file.lines().zip(now.lines()) {
        assert_eq!(file, now, "the engine no longer computes what the port in sparkplug-tp is held to");
    }
    assert_eq!(file.lines().count(), now.lines().count());
}
