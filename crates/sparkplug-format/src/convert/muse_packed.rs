//! Muse-Glimmer's INT4 release (docs/MUSE_W7.md §2): a quantized module `<m>` has three tensors in the
//! place of `<m>.weight`, and an artifact holds what they say, unchanged.
//!
//! ```text
//! <m>.weight_packed  U8   [n, k / 2]     two 4-bit codes to a byte, the even column in the low half
//! <m>.weight_scale   F16  [n, k / 256]
//! <m>.weight_offset  F16  [n, k / 256]   a zero point that need not be a whole number
//!
//! weight = bf16((code + offset) · scale)
//! ```
//!
//! The release says so itself, in `packed_quant_config.json`, and this reader holds it to that: codes that
//! made their weights by another formula, or lay in another order, would convert to an artifact that is
//! whole in every checksum and another model.
use serde_json::{json, Value};
use sparkplug_core::layouts::packed_int4::RUN;
use sparkplug_core::numerics::{f16_to_f32, round_bf16};

use super::keys::Keys;
use super::safetensors::Checkpoint;
use crate::finite::check_source;
use crate::formats::packed_int4::Rows;
use crate::FormatError;

/// Where the INT4 releases of the model and of its drafter are.
pub const RELEASE: &str = "meta-models/Muse-Glimmer-1.5-30B-INT4";
pub const DRAFTER_RELEASE: &str = "meta-models/Muse-Glimmer-1.5-30B-INT4-assistant";

/// The file that says how the codes make a weight.
pub const LAYOUT_FILE: &str = "packed_quant_config.json";

/// Its formula, in PyTorch's words: what `sparkplug_core::layouts::packed_int4::values` computes.
pub const DEQUANT: &str =
    "((q.float().view(N, K // 256, 256) + weight_offset.float()[..., None]) * weight_scale.float()[..., None]).view(N, K).to(torch.bfloat16)";

/// The tensors of a quantized module.
pub fn tensors_of(module: &str) -> [String; 3] {
    ["weight_packed", "weight_scale", "weight_offset"].map(|part| format!("{module}.{part}"))
}

/// Whether a `config.json` says that its weights are packed INT4 codes. Any other quantization is
/// refused.
pub fn declared(c: &Keys) -> Result<bool, FormatError> {
    let Some(q) = c.object("quantization_config")? else { return Ok(false) };
    // The vision tower's, which is left out, and the name of the file with the rest.
    q.only(&[&["quant_method", "format", "bits", "group_size", "vision_encoder", "packed_layout"]])?;
    for (key, want) in [("quant_method", "fractional_q4"), ("format", "packed")] {
        if q.str(key)? != Some(want) {
            return q.refuse(format!("{key} {}: the quantized release that converts is {want}, {RELEASE}", q.get(key).unwrap_or(&Value::Null)));
        }
    }
    let (bits, group) = (q.need_int("bits")?, q.need_int("group_size")?);
    if (bits, group) != (4, RUN as u64) {
        return q.refuse(format!("{bits} bits in groups of {group}: the release has 4 bits in groups of {RUN}"));
    }
    Ok(true)
}

/// Checks [`LAYOUT_FILE`] of a checkpoint: that its object `part`, or the whole file, says of the codes what
/// the kernels do with them. `modules` is the number of quantized modules that the artifact takes from it.
pub fn check_layout(ck: &Checkpoint, part: Option<&str>, modules: u64) -> Result<(), FormatError> {
    let json = ck.file(LAYOUT_FILE)?;
    let v: Value = serde_json::from_slice(&json).map_err(|e| FormatError::Inventory(format!("{LAYOUT_FILE}: {e}")))?;
    let file = Keys::of(&v, LAYOUT_FILE)?;
    let said = match part {
        Some(part) => match file.object(part)? {
            Some(o) => o,
            None => return file.refuse(format!("it has no `{part}`, which says how the codes make a weight")),
        },
        None => file,
    };
    for (key, want) in [
        ("dequant", json!(DEQUANT)),
        ("packing_order", json!("low_nibble_even_col")),
        ("group_size", json!(RUN)),
        ("quant_axis", json!(-1)),
        ("code_dtype", json!("uint4")),
        ("code_range", json!([0, 15])),
    ] {
        match said.get(key) {
            Some(v) if *v == want => {}
            v => return said.refuse(format!("`{key}` is {}, and the kernels take the codes for {want}", v.unwrap_or(&Value::Null))),
        }
    }
    // The rows of q and k cannot be told from their numbers either.
    if !said.str("row_order")?.is_some_and(|o| o.contains("rotate_half")) {
        return said.refuse("`row_order` does not say that the rows of q and k are in rotate_half order, as an artifact has them");
    }
    match said.int("num_modules")? {
        Some(n) if n != modules => said.shape_error(format!("num_modules is {n}, and this model has {modules}")),
        _ => Ok(()),
    }
}

/// Checks the three tensors of a module `[n, k]`: that they are there, their types and their shapes.
pub fn expect(ck: &Checkpoint, module: &str, n: u64, k: u64) -> Result<(), FormatError> {
    let [codes, scales, offsets] = tensors_of(module);
    ck.expect(&codes, &[n, k / 2], "U8")?;
    ck.expect(&scales, &[n, k / RUN as u64], "F16")?;
    ck.expect(&offsets, &[n, k / RUN as u64], "F16")?;
    Ok(())
}

/// Rows `[first, first + rows)` of the modules `parts`, stacked in their order. A scale or an offset that
/// is not finite is refused by the name of its tensor.
pub fn read(ck: &Checkpoint, parts: &[String], first: u64, rows: u64) -> Result<Rows, FormatError> {
    let (mut out, mut base) = (None, 0);
    for module in parts {
        let names = tensors_of(module);
        let shape = &ck.entry(&names[0])?.shape;
        let (n, k) = (shape[0], 2 * shape[1] as usize);
        let (from, to) = (first.clamp(base, base + n) - base, (first + rows).clamp(base, base + n) - base);
        base += n;
        if from == to {
            continue;
        }
        let m = out.get_or_insert_with(|| Rows::new(k));
        for (name, into) in names.iter().zip([&mut m.codes, &mut m.scales, &mut m.offsets]) {
            let (e, bytes) = (ck.entry(name)?, ck.read_rows(name, from, to - from)?);
            check_source(name, &e.dtype, &e.shape, from, &bytes)?;
            into.extend(bytes);
        }
    }
    match out {
        Some(m) if m.n() as u64 == rows => Ok(m),
        _ => Err(FormatError::Invalid(format!("rows {first} to {} of {}, which have {base}", first + rows, parts.join(", ")))),
    }
}

/// The weights of `m`, by [`DEQUANT`] as it is written: every code by itself, from the bytes of the
/// release. The kernels go through a table of 16 weights a run instead, and are held to this.
pub fn dequantize(m: &Rows) -> Vec<f32> {
    let half = |b: &[u8], i: usize| f16_to_f32(u16::from_le_bytes([b[2 * i], b[2 * i + 1]]));
    let mut w = Vec::with_capacity(2 * m.codes.len());
    for (i, byte) in m.codes.iter().enumerate() {
        let run = 2 * i / RUN;
        for code in [byte & 0x0F, byte >> 4] {
            let sum = code as f32 + half(&m.offsets, run);
            w.push(round_bf16(sum * half(&m.scales, run)));
        }
    }
    w
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::convert::safetensors::encode;
    use crate::formats::packed_int4::{pack_rows, pack_tiles};
    use sparkplug_core::layouts::packed_int4::{decode, decode_row, row_stride};
    use sparkplug_core::numerics::f32_to_f16;

    /// What the public release says of its language model.
    fn released() -> Value {
        json!({
            "scheme": "fractional_q4 (quantization-aware-trained)", "num_modules": 418, "code_dtype": "uint4", "code_range": [0, 15],
            "packing_order": "low_nibble_even_col", "group_size": 256, "quant_axis": -1,
            "unpack": "q_even = weight_packed & 0x0F; q_odd = weight_packed >> 4; q = stack([q_even, q_odd], -1).reshape(N, K)",
            "dequant": DEQUANT,
            "row_order": "q_proj and k_proj rows, including their weight_scale and weight_offset rows, are in Hugging Face half-split (rotate_half) order",
            "exactness": "every module dequantizes bit for bit to the trained bfloat16 values",
        })
    }

    /// A checkpoint of the modules `(name, n, k)`, with codes and parameters of its own in each.
    fn checkpoint(dir: &std::path::Path, modules: &[(&str, usize, usize)], layout: Option<&Value>) -> Checkpoint {
        let mut list = vec![];
        for (salt, &(name, n, k)) in modules.iter().enumerate() {
            let runs = n * k / RUN;
            let halves = |at: f32| (0..runs).flat_map(|i| f32_to_f16(at + (i + 7 * salt) as f32 / 64.0).to_le_bytes()).collect::<Vec<u8>>();
            let codes = (0..n * k / 2).map(|i| (i * 89 + i / 251 + salt) as u8).collect();
            let [packed, scale, offset] = tensors_of(name);
            list.push((packed, "U8", vec![n as u64, k as u64 / 2], codes));
            list.push((scale, "F16", vec![n as u64, (k / RUN) as u64], halves(0.01)));
            list.push((offset, "F16", vec![n as u64, (k / RUN) as u64], halves(-7.75)));
        }
        std::fs::write(dir.join("model.safetensors"), encode(&list)).unwrap();
        if let Some(v) = layout {
            std::fs::write(dir.join(LAYOUT_FILE), v.to_string()).unwrap();
        }
        Checkpoint::open(dir).unwrap()
    }

    #[test]
    fn the_release_is_taken_at_its_word_and_any_other_is_refused() {
        let dir = tempfile::tempdir().unwrap();
        let said = |v: &Value, part: Option<&str>| check_layout(&checkpoint(dir.path(), &[("a", 16, 256)], Some(v)), part, 418);
        said(&released(), None).unwrap();
        said(&json!({"language_model": released(), "vision_encoder": {"group_size": 32}}), Some("language_model")).unwrap();
        for (key, value, says) in [
            ("dequant", json!("((q.float() - weight_offset.float()[..., None]) * weight_scale.float()[..., None])"), "`dequant` is"),
            ("dequant", Value::Null, "`dequant` is null"),
            ("packing_order", json!("high_nibble_even_col"), "`packing_order` is \"high_nibble_even_col\""),
            ("group_size", json!(128), "`group_size` is 128"),
            ("quant_axis", json!(0), "`quant_axis` is 0"),
            ("code_dtype", json!("int4"), "`code_dtype` is \"int4\""),
            ("code_range", json!([-8, 7]), "`code_range` is [-8,7]"),
            ("row_order", json!("interleaved"), "`row_order`"),
            ("num_modules", json!(417), "num_modules is 417, and this model has 418"),
        ] {
            let mut v = released();
            v[key] = value;
            let m = said(&v, None).unwrap_err().to_string();
            assert!(m.contains(says) && m.contains(LAYOUT_FILE), "{says}: {m}");
        }
        assert!(said(&released(), Some("language_model")).unwrap_err().to_string().contains("no `language_model`"));
        std::fs::remove_file(dir.path().join(LAYOUT_FILE)).unwrap();
        let m = check_layout(&Checkpoint::open(dir.path()).unwrap(), None, 1).unwrap_err().to_string();
        assert!(m.contains(LAYOUT_FILE) && m.contains("No such file"), "{m}");
    }

    #[test]
    fn another_quantization_is_refused_by_name() {
        let read = |v: Value| declared(&Keys::of(&json!({ "quantization_config": v }), "config.json").unwrap());
        let release = json!({"quant_method": "fractional_q4", "format": "packed", "bits": 4, "group_size": 256,
            "vision_encoder": "int4_affine gs=32 + int8_symmetric gs=32", "packed_layout": "see packed_quant_config.json"});
        assert_eq!((read(release.clone()).unwrap(), read(Value::Null).unwrap()), (true, false));
        for (key, value, says) in [
            ("quant_method", json!("fp8"), "quant_method \"fp8\""),
            ("format", Value::Null, "format null"),
            ("bits", json!(8), "8 bits in groups of 256"),
            ("group_size", json!(32), "4 bits in groups of 32"),
            ("activation_bits", json!(8), "`activation_bits` is not known"),
        ] {
            let mut v = release.clone();
            v[key] = value;
            let m = read(v).unwrap_err().to_string();
            assert!(m.contains(says), "{says}: {m}");
        }
    }

    /// The formula word for word, and what a kernel computes from the artifact's order of the same bytes.
    #[test]
    fn every_module_dequantizes_to_the_bits_of_the_formula() {
        let dir = tempfile::tempdir().unwrap();
        let ck = checkpoint(dir.path(), &[("q", 32, 512), ("k", 16, 512), ("gate", 48, 512)], None);
        let parts = ["q", "k", "gate"].map(String::from);
        let all = read(&ck, &parts, 0, 96).unwrap();
        let w = dequantize(&all);
        assert_eq!(decode(&pack_tiles(&all), 96, 512), w);
        let table = pack_rows(&all, 1e-5);
        let rows: Vec<f32> = table.chunks(row_stride(512) as usize).flat_map(|r| decode_row(r, 512)).collect();
        assert_eq!(rows, w);
        // One weight by hand: row 33, column 301 is in the second run of row 1 of `k`, the high half of byte 150.
        let i = 256 + 150;
        let (code, run) = (((i * 89 + i / 251 + 1) as u8) >> 4, 3 + 7);
        let (scale, offset) = (f16_to_f32(f32_to_f16(0.01 + run as f32 / 64.0)), f16_to_f32(f32_to_f16(-7.75 + run as f32 / 64.0)));
        assert_eq!(w[33 * 512 + 301], round_bf16((code as f32 + offset) * scale));
        // Rows across two modules, and rows that are not there.
        let some = read(&ck, &parts, 30, 20).unwrap();
        assert_eq!((some.n(), dequantize(&some)), (20, w[30 * 512..50 * 512].to_vec()));
        assert!(read(&ck, &parts, 90, 16).unwrap_err().to_string().contains("rows 90 to 106 of q, k, gate, which have 96"));
    }

    #[test]
    fn a_module_that_is_not_whole_is_refused_by_name() {
        let dir = tempfile::tempdir().unwrap();
        let ck = checkpoint(dir.path(), &[("a", 16, 512)], None);
        expect(&ck, "a", 16, 512).unwrap();
        for (module, n, k, says) in [
            ("b", 16, 512, "no tensor b.weight_packed"),
            ("a", 32, 512, "a.weight_packed: expected U8 [32, 256], checkpoint has U8 [16, 256]"),
            ("a", 16, 256, "a.weight_packed: expected U8 [16, 128]"),
        ] {
            let m = expect(&ck, module, n, k).unwrap_err().to_string();
            assert!(m.contains(says), "{says}: {m}");
        }
        // Infinity and NaN, as FP16 has them.
        for (part, bits, says) in
            [(1, 0x7C00u16, "a.weight_scale: non-finite values: 1 of 32, the first inf at [5, 1]"), (2, 0x7E00, "a.weight_offset: non-finite")]
        {
            let name = &tensors_of("a")[part];
            let mut list: Vec<_> = tensors_of("a").iter().map(|n| (n.clone(), ck.entry(n).unwrap().clone(), ck.read(n).unwrap())).collect();
            list.iter_mut().find(|t| t.0 == *name).unwrap().2[2 * 11..][..2].copy_from_slice(&bits.to_le_bytes());
            let list: Vec<_> = list.iter().map(|(n, e, b)| (n.clone(), if e.dtype == "U8" { "U8" } else { "F16" }, e.shape.clone(), b.clone())).collect();
            let other = tempfile::tempdir().unwrap();
            std::fs::write(other.path().join("model.safetensors"), encode(&list)).unwrap();
            let bad = Checkpoint::open(other.path()).unwrap();
            let m = read(&bad, &["a".into()], 0, 16).unwrap_err().to_string();
            assert!(m.contains(says), "{says}: {m}");
            read(&bad, &["a".into()], 6, 10).unwrap();
        }
    }
}
