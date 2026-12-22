//! NVIDIA's NVFP4 release of Qwen4-35B-A3B: what its `config.json` declares, what its codes say, and the
//! records they go into, on a small checkpoint of the same form. And a tool that settles on the real
//! files which half of a byte comes first ([`the_released_codes`]). (`qwen4.rs` checks the release's
//! names and shapes, against its own index, with those of the other two.)
use std::path::Path;

use serde_json::{json, Value};
use sparkplug_core::layouts::{fp8_matrix_decode, ExpertGeom};
use sparkplug_core::numerics::{e4m3_to_f32, f32_bytes, f32_slice};
use sparkplug_core::weights::TensorFormat;
use sparkplug_core::RecipeId;
use sparkplug_format::convert::qwen4::{convertible, declared, Form, Source};
use sparkplug_format::convert::safetensors::Checkpoint;
use sparkplug_format::fixture::{parts::Parts, qwen4 as fx};
use sparkplug_format::formats::nvfp4::{assemble, stride};
use sparkplug_format::FormatError;

const SEED: u64 = 7;

fn hex(v: &Value) -> Vec<u8> {
    let s = v.as_str().unwrap();
    (0..s.len()).step_by(2).map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap()).collect()
}

/// FP32 numbers written as the hexadecimal digits of their bits.
fn bits(v: &Value) -> Vec<u32> {
    hex(v).chunks_exact(4).map(|b| u32::from_be_bytes(b.try_into().unwrap())).collect()
}

/// To the bit what ModelOpt's own steps give in PyTorch (`data/nvfp4_ref.py`).
#[test]
fn a_code_says_what_modelopt_reads_in_it() {
    let r: Value = serde_json::from_str(include_str!("data/nvfp4_ref.json")).unwrap();
    let (codes, scales) = (hex(&r["codes"]), hex(&r["scales"]));
    for case in r["cases"].as_array().unwrap() {
        let got = ExpertGeom::nvfp4_matrix_decode(&codes, &scales, f32::from_bits(bits(&case["scale_2"])[0]));
        let want = bits(&case["values"]);
        assert_eq!((got.len(), want.len()), (1024, 1024));
        for (i, (g, w)) in got.iter().zip(want).enumerate() {
            // PyTorch's table has one zero, and the code 8 is another: nothing times −1.
            assert!(g.to_bits() == w || *g == 0.0 && w << 1 == 0, "element {i}: {g}, not {}", f32::from_bits(w));
        }
    }
}

/// The three released `config.json`s as they are, and edits of NVIDIA's that make another model.
#[test]
fn the_release_declares_its_form() {
    let all: Value = serde_json::from_str(include_str!("data/qwen4_35b_a3b.json")).unwrap();
    let form = |c: &Value| declared(c.to_string().as_bytes(), None).map(|(_, form)| form).map_err(|e| e.to_string());
    let released = |repo: &str| all[repo]["config"].clone();
    assert_eq!(form(&released("Qwen/Qwen4-35B-A3B")), Ok(Form::Bf16));
    assert_eq!(form(&released("Qwen/Qwen4-35B-A3B-FP8")), Ok(Form::Fp8));
    let nvidia = released("nvidia/Qwen4-35B-A3B-NVFP4");
    assert_eq!(form(&nvidia), Ok(Form::Nvfp4));

    let edited = |edit: &dyn Fn(&mut Value)| {
        let mut c = nvidia.clone();
        edit(&mut c["quantization_config"]);
        form(&c).unwrap_err()
    };
    let experts = "model.language_model.layers.7.mlp.experts";
    let table = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding";
    for (edit, why) in [
        (&(|q: &mut Value| q["quantized_layers"][experts] = json!({"quant_algo": "FP8"})) as &dyn Fn(&mut Value), "in FP8 (NVFP4 in groups of 16 is read)"),
        (&|q| q["quantized_layers"][experts]["group_size"] = json!(32), "in NVFP4 in groups of 32 (NVFP4 in groups of 16 is read)"),
        (&|q| q["quantized_layers"][table] = json!({"quant_algo": "NVFP4", "group_size": 16}), "ngram_embedding in NVFP4 in groups of 16 (FP8 is read)"),
        (&|q| drop(q["quantized_layers"].as_object_mut().unwrap().remove(experts)), "layers.7.mlp.experts is not in NVFP4 in groups of 16"),
        (&|q| q["quantized_layers"] = json!({}), "layers.0.mlp.experts is not in NVFP4"),
        (&|q| q["quantized_layers"]["lm_head"] = json!({"quant_algo": "NVFP4", "group_size": 16}), "lm_head in NVFP4 in groups of 16 (only the routed experts"),
        (&|q| q["quantized_layers"][experts]["block"] = json!([4, 4]), "`block` is not known"),
        (&|q| q["kv_cache_scheme"] = json!({"num_bits": 8}), "`kv_cache_scheme` is not known"),
    ] {
        let said = edited(edit);
        assert!(said.contains(why), "{said}");
    }
}

/// Every parameter but the experts of the blocks is what the BF16 form has. Those are their codes'.
#[test]
fn a_checkpoint_in_nvfp4_is_read() {
    let dir = tempfile::tempdir().unwrap();
    let [plain, nvfp4] = [Form::Bf16, Form::Nvfp4].map(|f| Source::open(&fx::write_checkpoint(dir.path(), SEED, f).unwrap()).unwrap());
    assert_eq!((nvfp4.form, nvfp4.left_out.as_ref().unwrap().tensors, &nvfp4.config), (Form::Nvfp4, fx::VISION_TENSORS, &plain.config));
    for name in ["embed", "head", "blocks.2.sparse_attention.input", "blocks.0.delta_net.decay", "blocks.4.moe.router", "draft.embed_proj"] {
        assert_eq!(nvfp4.read(name).unwrap(), plain.read(name).unwrap(), "{name}");
    }
    let rows = [0, 223, 224, 895];
    assert_eq!(nvfp4.ngram_rows(&rows).unwrap(), plain.ngram_rows(&rows).unwrap());
    // The draft layer's experts were left alone: two tensors for all of them.
    let draft = "draft.blocks.0.moe.experts.7.out";
    assert_eq!(nvfp4.read(draft).unwrap(), plain.read(draft).unwrap());
    assert_eq!(nvfp4.tensors_of(draft).unwrap(), ["mtp.layers.0.mlp.experts.down_proj"]);

    let ck = Checkpoint::open(&dir.path().join("tiny-qwen4-nvfp4")).unwrap();
    let up = "model.language_model.layers.4.mlp.experts.6.up_proj.weight";
    assert_eq!(
        nvfp4.tensors_of("blocks.4.moe.experts.6.in").unwrap()[2..],
        ["gate_proj.weight_scale", "gate_proj.weight_scale_2", "up_proj.weight_scale", "up_proj.weight_scale_2"]
            .map(|t| format!("model.language_model.layers.4.mlp.experts.6.{t}"))
    );
    let (codes, scales, scale_2) = (ck.read(up).unwrap(), ck.read(&format!("{up}_scale")).unwrap(), ck.read_f32(&format!("{up}_scale_2")).unwrap()[0]);
    let (expert, before) = (nvfp4.read("blocks.4.moe.experts.6.in").unwrap(), plain.read("blocks.4.moe.experts.6.in").unwrap());
    const MAGNITUDES: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    for (row, col) in [(0, 0), (0, 1), (0, 15), (0, 16), (77, 100), (143, 190), (143, 191)] {
        let code = codes[(row * fx::D + col) / 2] >> (4 * (col % 2)) & 15;
        let scale = e4m3_to_f32(scales[row * (fx::D / 16) + col / 16]) * scale_2;
        let want = MAGNITUDES[code as usize & 7] * scale * if code > 7 { -1.0 } else { 1.0 };
        let i = (fx::HIDDEN + row) * fx::D + col;
        assert_eq!(expert[i], want, "row {row}, column {col}");
        // The nearest code: codes are a scale apart at most below 2, two scales at 4 to 6.
        assert!((want - before[i]).abs() <= scale * 1.07, "row {row}, column {col}: {want} for {}", before[i]);
    }
    assert_eq!(convertible(&ck).unwrap(), nvfp4.config);
}

/// The record of an expert has every byte of its twelve tensors, and says what they say. An artifact has
/// these records, and the draft layer's experts in the BF16 of the release.
#[test]
fn a_record_keeps_what_the_release_has() {
    let dir = tempfile::tempdir().unwrap();
    let ck = fx::write_checkpoint(dir.path(), SEED, Form::Nvfp4).unwrap();
    let (ck, source) = (Checkpoint::open(&ck).unwrap(), Source::open(&ck).unwrap());
    let g = ExpertGeom { n_mid: fx::HIDDEN, k_lat: fx::D };
    let tensor = |part: &str| ck.read_finite(&format!("model.language_model.layers.3.mlp.experts.5.{part}"));
    let record = assemble(g, tensor).unwrap();
    // 27,648 and 3,456 bytes for the gate and the up projection, 13,824 and 1,728 for the way back.
    let ([w1, s1, w2, s2], size) = g.nvfp4_sub_offsets();
    assert_eq!(([w1, s1, w2, s2], size, stride(g), record.len()), ([0, 27_648, 31_104, 44_928], 46_720 + 24, 49_152, 49_152));
    let part = |at: u64, len: usize| record[at as usize..][..len].to_vec();
    let mut used = 0;
    for (i, (matrix, codes, scales)) in [("gate_proj", w1, s1), ("up_proj", w1 + 13_824, s1 + 1_728), ("down_proj", w2, s2)].into_iter().enumerate() {
        for (name, at) in [("weight", codes), ("weight_scale", scales), ("weight_scale_2", size - 24 + 4 * i as u64), ("input_scale", size - 12 + 4 * i as u64)]
        {
            let b = tensor(&format!("{matrix}.{name}")).unwrap();
            assert_eq!(part(at, b.len()), b, "{matrix}.{name}");
            used += b.len();
        }
    }
    // The rest is zeros: a few to a multiple of 128 bytes, and those to a whole page.
    assert_eq!((used, record.iter().rev().take_while(|b| **b == 0).count() >= 49_152 - size as usize), (3 * (13_824 + 1_728 + 8), true));
    let (up, down) = g.nvfp4_expert_decode(&record);
    assert_eq!((up, down), (source.read("blocks.3.moe.experts.5.in").unwrap(), source.read("blocks.3.moe.experts.5.out").unwrap()));

    let output = fx::build_artifact(dir.path(), SEED, RecipeId::NVFP4).unwrap().1.output;
    let mut artifact = Parts::of(&std::fs::read(output).unwrap()).unwrap();
    for l in 0..fx::LAYERS {
        let of = |e: usize| assemble(g, |part| ck.read_finite(&format!("model.language_model.layers.{l}.mlp.experts.{e}.{part}"))).unwrap();
        let (t, bytes) = artifact.tensor(&format!("blk.{l}.moe.experts"));
        assert_eq!((t.format, t.stride_bytes, t.dims()), (TensorFormat::Nvfp4 as u16, stride(g), &[8, 144, 192][..]));
        assert!(*bytes == (0..fx::EXPERTS).flat_map(of).collect::<Vec<u8>>(), "block {l}");
    }
    let whole = |part: &str| ck.read(&format!("mtp.layers.0.mlp.experts.{part}")).unwrap();
    let (up, down) = (whole("gate_up_proj"), whole("down_proj"));
    let (t, bytes) = artifact.tensor("mtp.moe.experts");
    assert_eq!((t.format(), t.dims()), (Some(TensorFormat::RawBf16), &[8, 3 * 144, 192][..]));
    let want = up.chunks(up.len() / fx::EXPERTS).zip(down.chunks(down.len() / fx::EXPERTS)).flat_map(|(up, down)| [up, down].concat());
    assert!(*bytes == want.collect::<Vec<u8>>());
}

/// A scale that is no number would make a whole block, or a whole matrix, something else than weights.
#[test]
fn a_damaged_expert_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let ck = Checkpoint::open(&fx::write_checkpoint(dir.path(), SEED, Form::Nvfp4).unwrap()).unwrap();
    let g = ExpertGeom { n_mid: fx::HIDDEN, k_lat: fx::D };
    let with = |name: &str, bytes: &dyn Fn(Vec<u8>) -> Vec<u8>| {
        let read = |part: &str| ck.read_finite(&format!("model.language_model.layers.3.mlp.experts.5.{part}")).map(|b| if part == name { bytes(b) } else { b });
        assemble(g, read).unwrap_err().to_string()
    };
    for (scale, said) in [(0.0, "0"), (-1.0, "-1"), (f32::NAN, "NaN"), (f32::INFINITY, "inf"), (1e36, "1000000000000000000000000000000000000")] {
        for name in ["up_proj.weight_scale_2", "down_proj.input_scale"] {
            let why = with(name, &|_| f32_bytes(&[scale]));
            assert!(why.contains(&format!("{name} is {said}: a scale is a positive number")), "{why}");
        }
    }
    let why = with("gate_proj.weight", &|b| b[1..].to_vec());
    assert!(why.contains("gate_proj.weight: 13823 bytes, expected 13824"), "{why}");
}

/// Pearson's correlation of two matrices, and what `a` is of `b` by least squares.
fn agreement(a: &[f32], b: &[f32]) -> [f64; 2] {
    assert_eq!(a.len(), b.len());
    let n = a.len() as f64;
    let mean = |v: &[f32]| v.iter().map(|&x| x as f64).sum::<f64>() / n;
    let (ma, mb) = (mean(a), mean(b));
    let (mut ab, mut aa, mut bb) = (0.0, 0.0, 0.0);
    for (&x, &y) in a.iter().zip(b) {
        let (x, y) = (x as f64 - ma, y as f64 - mb);
        (ab, aa, bb) = (ab + x * y, aa + x * x, bb + y * y);
    }
    [ab / (aa * bb).sqrt(), ab / bb]
}

/// A matrix of the NVFP4 release against the same one of the FP8 release, read with the low half of a
/// byte as the even column, and with the high half.
fn both_orders(nvfp4: &Checkpoint, fp8: &Checkpoint, name: &str) -> Result<[[f64; 2]; 2], FormatError> {
    let shape = &fp8.entry(name)?.shape;
    let want = fp8_matrix_decode(&fp8.read_finite(name)?, &fp8.read_finite(&format!("{name}_scale_inv"))?, shape[0] as usize, shape[1] as usize);
    let (codes, scales) = (nvfp4.read(name)?, nvfp4.read_finite(&format!("{name}_scale"))?);
    let scale_2 = f32_slice(&nvfp4.read_finite(&format!("{name}_scale_2"))?)[0];
    let read = |codes: &[u8]| agreement(&ExpertGeom::nvfp4_matrix_decode(codes, &scales, scale_2), &want);
    Ok([read(&codes), read(&codes.iter().map(|c| c.rotate_left(4)).collect::<Vec<_>>())])
}

/// Compares experts that both checkpoints have, and demands that one order alone reads the weights the
/// FP8 release has: the low half first. Returns how many matrices it compared.
fn settle(nvfp4: &Path, fp8: &Path, experts: &[usize], blocks_at_most: usize) -> usize {
    let (nvfp4, fp8) = (Checkpoint::open(nvfp4).unwrap(), Checkpoint::open(fp8).unwrap());
    let name = |b: usize, e: usize, m: &str| format!("model.language_model.layers.{b}.mlp.experts.{e}.{m}.weight");
    let matrices = ["gate_proj", "up_proj", "down_proj"];
    let both = |b: usize| experts.iter().all(|&e| matrices.iter().all(|m| [&nvfp4, &fp8].iter().all(|c| c.tensors.contains_key(&name(b, e, m)))));
    let blocks: Vec<usize> = (0..40).filter(|&b| both(b)).collect();
    // The first and the last there are, and some between them.
    let step = blocks.len().div_ceil(blocks_at_most).max(1);
    let mut compared = 0;
    eprintln!("{:<58} {:>10} {:>8}   {:>10} {:>8}", "against the FP8 release", "low first", "of it", "high first", "of it");
    for &b in blocks.iter().step_by(step) {
        for (e, m) in experts.iter().flat_map(|e| matrices.map(|m| (*e, m))) {
            let name = name(b, e, m);
            let [low, high] = both_orders(&nvfp4, &fp8, &name).unwrap();
            eprintln!("{:<58} {:>10.4} {:>8.4}   {:>10.4} {:>8.4}", &name["model.language_model.".len()..], low[0], low[1], high[0], high[1]);
            assert!(low[0] > 0.95 && (low[1] - 1.0).abs() < 0.05, "{name}: the low half first does not read the FP8 release's weights");
            assert!(high[0].abs() < 0.5, "{name}: the high half first reads them as well");
            compared += 1;
        }
    }
    compared
}

/// The tool on the small checkpoints, whose order is known.
#[test]
fn only_one_order_of_codes_reads_the_weights() {
    let dir = tempfile::tempdir().unwrap();
    let [nvfp4, fp8] = [Form::Nvfp4, Form::Fp8].map(|f| fx::write_checkpoint(dir.path(), SEED, f).unwrap());
    assert_eq!(settle(&nvfp4, &fp8, &[0, 5], 3), 3 * 2 * 3);
}

/// The tool on the real files. It reads 18 matrices of each release, from the shards that are there; one
/// of either is enough if they have a block in common.
///
/// ```text
/// QWEN4_NVFP4=<directory of nvidia/Qwen4-35B-A3B-NVFP4> QWEN4_FP8=<directory of Qwen/Qwen4-35B-A3B-FP8> \
///     cargo test --release -p sparkplug-format --test nvfp4 --locked -- --ignored --nocapture the_released_codes
/// ```
#[test]
#[ignore = "needs shards of both releases, in the directories QWEN4_NVFP4 and QWEN4_FP8"]
fn the_released_codes() {
    let dir = |name: &str| std::env::var_os(name).unwrap_or_else(|| panic!("set {name} to the directory of that release"));
    let compared = settle(Path::new(&dir("QWEN4_NVFP4")), Path::new(&dir("QWEN4_FP8")), &[0, 255], 3);
    assert!(compared > 0, "the shards in the two directories have no expert in common");
    eprintln!("{compared} matrices agree: of a byte's two codes the low half is the even column");
}
