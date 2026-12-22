//! RoPE parameters from a checkpoint's own file to the artifact's table (WEIGHT_FORMAT.md §4.4).
//!
//! The tables of `data/rope_tables.json` come from an independent evaluation of the published
//! formulae in decimal arithmetic (`data/rope_tables.py`). The converter has to reproduce them bit
//! for bit from every spelling a checkpoint may use: transformers 4's, transformers 5's, Mistral's.
use serde_json::{json, Value};
use sparkplug_format::convert::dense::{canonical_from_consolidated, canonical_from_hf, parse};
use sparkplug_format::convert::keys::Keys;
use sparkplug_format::convert::rope::Rope;
use sparkplug_format::FormatError;

fn cases() -> Vec<Value> {
    serde_json::from_str(include_str!("data/rope_tables.json")).unwrap()
}

fn bits(v: &Value) -> Vec<u32> {
    v.as_array().unwrap().iter().map(|x| u32::from_str_radix(x.as_str().unwrap(), 16).unwrap()).collect()
}

/// A Llama `config.json` with `extra` keys.
fn hf(case: &Value, extra: Value) -> Value {
    let mut c = json!({"model_type": "llama", "hidden_size": 4096, "num_hidden_layers": 2, "head_dim": case["head_dim"], "intermediate_size": 64,
        "num_attention_heads": 4, "num_key_value_heads": 2, "rms_norm_eps": 1e-5, "vocab_size": 512, "hidden_act": "silu",
        "max_position_embeddings": case["max_position_embeddings"]});
    c.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
    c
}

/// The same model as a consolidated `params.json`.
fn native(case: &Value, extra: Value) -> Value {
    let mut p = json!({"dim": 4096, "n_layers": 2, "head_dim": case["head_dim"], "hidden_dim": 64, "n_heads": 4, "n_kv_heads": 2,
        "norm_eps": 1e-5, "vocab_size": 512, "max_position_embeddings": case["max_position_embeddings"]});
    p.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
    p
}

fn from_hf(c: &Value) -> Result<Value, FormatError> {
    canonical_from_hf(&serde_json::to_vec(c).unwrap()).map(|b| serde_json::from_slice(&b).unwrap())
}

fn from_native(p: &Value) -> Result<Value, FormatError> {
    canonical_from_consolidated(p).map(|b| serde_json::from_slice(&b).unwrap())
}

fn refusal(r: Result<Value, FormatError>) -> String {
    match r {
        Err(e) => e.to_string(),
        Ok(v) => panic!("accepted: {}", v["rope_scaling"]),
    }
}

/// `rope_parameters` in transformers 4's spelling: the base outside, the rest in `rope_scaling`.
fn v4(p: &Value) -> Value {
    let mut scaling = p.as_object().unwrap().clone();
    let theta = scaling.remove("rope_theta").unwrap();
    let scaling = if scaling["rope_type"] == "default" { Value::Null } else { Value::Object(scaling) };
    json!({"rope_theta": theta, "rope_scaling": scaling})
}

/// `rope_parameters` in Mistral's spelling, when it has one for them.
fn mistral(p: &Value) -> Option<Value> {
    if p["rope_type"] == "default" {
        return Some(json!({"rope_theta": p["rope_theta"]}));
    }
    let plain = p["rope_type"] == "yarn" && p["factor"].is_number() && p["original_max_position_embeddings"].is_number();
    if !plain || p["truncate"] == false || !p["attention_factor"].is_null() {
        return None;
    }
    let apply_scale = match (p["mscale"].as_f64(), p["mscale_all_dim"].as_f64()) {
        (None, _) | (_, None | Some(0.0)) => true,
        (Some(a), Some(b)) if a == b => false,
        _ => return None,
    };
    let mut y = json!({"factor": p["factor"], "original_max_position_embeddings": p["original_max_position_embeddings"], "apply_scale": apply_scale});
    for (theirs, ours) in [("beta", "beta_fast"), ("alpha", "beta_slow")] {
        if p[ours].is_number() {
            y[theirs] = p[ours].clone();
        }
    }
    Some(json!({"rope_theta": p["rope_theta"], "yarn": y}))
}

#[test]
fn tables_are_the_reference_bit_for_bit_in_every_spelling() {
    let (mut spelled, mut worst) = ([0; 3], 0);
    for case in cases() {
        let (name, p, hd) = (case["name"].as_str().unwrap(), &case["rope_parameters"], case["head_dim"].as_u64().unwrap());
        let mut forms = vec![(0, from_hf(&hf(&case, json!({"rope_parameters": p})))), (1, from_hf(&hf(&case, v4(p))))];
        if let Some(m) = mistral(p) {
            forms.push((2, from_native(&native(&case, m))));
        }
        let first = forms[0].1.clone().unwrap_or_else(|e| panic!("{name}: {e}"));
        for (spelling, form) in forms {
            let c = form.unwrap_or_else(|e| panic!("{name}, spelling {spelling}: {e}"));
            assert_eq!(c, first, "{name}: one model, one canonical form");
            // Through the canonical parameters: what the artifact stores is enough to rebuild it.
            let rope = parse(&c).unwrap().4.rope;
            let table: Vec<u32> = rope.inv_freq(hd).iter().map(|f| f.to_bits()).collect();
            assert_eq!(table, bits(&case["inv_freq"]), "{name}, spelling {spelling}");
            let want = u32::from_str_radix(case["attention_factor"].as_str().unwrap(), 16).unwrap();
            assert_eq!((rope.attention_factor() as f32).to_bits(), want, "{name}: attention factor");
            spelled[spelling] += 1;
            // transformers evaluates the same formula in f32: a few units in the last place away.
            let f32s = bits(&case["inv_freq_f32"]);
            worst = table.iter().zip(&f32s).map(|(a, b)| a.abs_diff(*b)).fold(worst, u32::max);
        }
    }
    assert_eq!(spelled[0], spelled[1]);
    assert!(spelled[0] >= 18 && spelled[2] >= 8, "{spelled:?}");
    assert!(worst <= 5, "{worst} ulp from the table PyTorch computes in f32");
}

/// The RoPE parameters of public checkpoints that ship both files: Devstral 2 123B scales by its
/// attention factor, Ministral 3 8B does not (and adds Llama-4 attention scaling, refused below).
#[test]
fn both_files_of_a_published_model_describe_one_rotation() {
    let read = |params: &Value, config: &Value| {
        let (p, c) = (Keys::of(params, "params.json").unwrap(), Keys::of(config, "config.json").unwrap());
        (Rope::from_consolidated(&p, 262_144).unwrap(), Rope::from_hf(&c, 262_144).unwrap())
    };
    let (a, b) = read(
        &json!({"rope_theta": 1000000.0, "yarn": {"original_max_position_embeddings": 4096, "factor": 64, "apply_scale": true, "beta": 4, "alpha": 1}}),
        &json!({"rope_parameters": {"beta_fast": 4.0, "beta_slow": 1.0, "factor": 64.0, "mscale": 1.0, "mscale_all_dim": 0.0,
            "original_max_position_embeddings": 4096, "llama_4_scaling_beta": 0.0, "rope_theta": 1000000.0, "rope_type": "yarn", "type": "yarn"}}),
    );
    assert_eq!(a, b);
    assert_eq!(a.attention_factor(), 0.1 * 64f64.ln() + 1.0);
    let (a, b) = read(
        &json!({"rope_theta": 1000000.0, "yarn": {"original_max_position_embeddings": 16384, "factor": 16, "apply_scale": false, "beta": 32, "alpha": 1}}),
        &json!({"rope_parameters": {"beta_fast": 32.0, "beta_slow": 1.0, "factor": 16.0, "mscale": 1.0, "mscale_all_dim": 1.0,
            "original_max_position_embeddings": 16384, "llama_4_scaling_beta": 0.0, "rope_theta": 1000000.0, "rope_type": "yarn"}}),
    );
    assert_eq!(a, b);
    assert_eq!(a.attention_factor(), 1.0);
}

/// Two places for one parameter agree, or the file is refused: readers differ in which one wins.
#[test]
fn a_file_that_contradicts_itself_is_refused() {
    let case = &cases()[0];
    let yarn = json!({"rope_type": "yarn", "rope_theta": 1e6, "factor": 4.0, "original_max_position_embeddings": 8192});
    let linear = json!({"rope_type": "linear", "rope_theta": 1e6, "factor": 4.0});
    // Said twice, the same: one rotation.
    let once = from_hf(&hf(case, json!({"rope_parameters": yarn}))).unwrap();
    let twice = json!({"rope_parameters": yarn, "rope_scaling": yarn, "rope_theta": 1e6, "original_max_position_embeddings": 8192});
    assert_eq!(from_hf(&hf(case, twice)).unwrap(), once);
    for (extra, says) in [
        (json!({"rope_parameters": yarn, "rope_theta": 1e4}), "`rope_theta` is 10000 at the top level and 1000000 inside"),
        (json!({"rope_parameters": yarn, "original_max_position_embeddings": 4096}), "`original_max_position_embeddings`"),
        (json!({"rope_parameters": yarn, "rope_scaling": linear}), "describe different rotations"),
        (json!({"rope_scaling": {"rope_type": "yarn", "type": "linear", "factor": 4.0}}), "rope_type \"yarn\" and type \"linear\""),
    ] {
        let m = refusal(from_hf(&hf(case, extra)));
        assert!(m.contains(says), "{says}: {m}");
    }
    let both = json!({"yarn": {"factor": 4, "original_max_position_embeddings": 8192}, "rope_scaling": linear});
    assert!(refusal(from_native(&native(case, both))).contains("both `yarn` and `rope_scaling`"));
}

/// transformers 5 may nest the parameters by layer type. The dense program has one table.
#[test]
fn parameters_per_layer_type_have_to_agree() {
    let case = &cases()[0];
    let one = json!({"rope_type": "default", "rope_theta": 1e6});
    let nested = |a: &Value, b: &Value| hf(case, json!({"rope_parameters": {"full_attention": a, "sliding_attention": b}}));
    assert_eq!(from_hf(&nested(&one, &one)).unwrap()["rope_theta"], 1e6);
    let m = refusal(from_hf(&nested(&one, &json!({"rope_type": "default", "rope_theta": 1e4}))));
    assert!(m.contains("rotate differently"), "{m}");
    let m = refusal(from_hf(&nested(&one, &Value::Null)));
    assert!(m.contains("`sliding_attention` has no RoPE parameters"), "{m}");
}

/// What the formulae here do not cover is refused with its name, not approximated.
#[test]
fn other_rotations_are_refused_by_name() {
    let case = &cases()[0];
    let yarn = |extra: Value| {
        let mut y = json!({"rope_type": "yarn", "factor": 4.0, "original_max_position_embeddings": 8192});
        y.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
        y
    };
    let scalings = [
        (json!({"rope_type": "dynamic", "factor": 4.0}), "\"dynamic\""),
        (json!({"type": "su", "short_factor": [1.0], "long_factor": [1.0]}), "\"su\""),
        (json!({"rope_type": "longrope", "short_factor": [1.0], "long_factor": [1.0]}), "\"longrope\""),
        (json!({"type": "mrope", "mrope_section": [16, 24, 24]}), "\"mrope\""),
        (json!({"rope_type": "linear"}), "missing number factor"),
        (json!({"rope_type": "linear", "factor": 0.5}), "factor 0.5"),
        (json!({"rope_type": "default", "factor": 4.0}), "`factor` is not known"),
        (json!({"rope_type": "llama3", "factor": 8.0, "low_freq_factor": 4.0, "high_freq_factor": 1.0}), "frequency factors 4 and 1"),
        (yarn(json!({"extrapolation": "ntk"})), "`extrapolation` is not known"),
        (yarn(json!({"llama_4_scaling_beta": 0.1})), "llama_4_scaling_beta"),
        (yarn(json!({"finetuned": false})), "finetuned"),
        (yarn(json!({"beta_fast": 1.0, "beta_slow": 32.0})), "betas 1 and 32"),
        (yarn(json!({"attention_factor": -1.0})), "attention factor -1"),
        (yarn(json!({"partial_rotary_factor": 0.5})), "partial_rotary_factor 0.5"),
        (yarn(json!({"factor": "4"})), "`factor` is \"4\""),
    ];
    for (scaling, says) in scalings {
        for key in ["rope_scaling", "rope_parameters"] {
            let m = refusal(from_hf(&hf(case, json!({key: scaling}))));
            assert!(m.contains(says), "{key} {scaling}: {m}");
        }
    }
    assert!(refusal(from_hf(&hf(case, json!({"partial_rotary_factor": 0.25})))).contains("partial_rotary_factor 0.25"));
    assert!(refusal(from_hf(&hf(case, json!({"rope_theta": 0.0})))).contains("rope_theta 0"));
    // Older YaRN checkpoints mark that they were trained with it, which is what is implemented.
    from_hf(&hf(case, json!({"rope_scaling": yarn(json!({"finetuned": true}))}))).unwrap();
    // Mistral's object has names of its own, and no others.
    for (y, says) in [
        (json!({"factor": 4, "original_max_position_embeddings": 8192, "beta_fast": 32}), "`beta_fast` is not known"),
        (json!({"factor": 4}), "missing number original_max_position_embeddings"),
        (json!({"original_max_position_embeddings": 8192}), "missing number factor"),
    ] {
        let m = refusal(from_native(&native(case, json!({"yarn": y}))));
        assert!(m.contains(says), "{y}: {m}");
    }
}
