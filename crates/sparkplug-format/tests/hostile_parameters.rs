//! Numbers that no model has, in the files with which a checkpoint describes itself: each is an error that names
//! it, and comes at once. None ends in a panic, in a search without an end, or in gigabytes for a list that nobody
//! can need. (`reader_hardening.rs` has the numbers that an artifact gives of itself.) CPU only, tiny fixtures.
use std::path::{Path, PathBuf};

use serde_json::{json, Value};
use sparkplug_core::RecipeId;
use sparkplug_format::convert::inventory::{parse_pattern, tensors, Dims};
use sparkplug_format::convert::qwen4::{Config, Form};
use sparkplug_format::convert::{dense as dense_params, muse as muse_params};
use sparkplug_format::fixture::{self, dense, muse, muse_packed, qwen4, wide};
use sparkplug_format::formats::w25::{W25Entry, W25File, W25Header};
use sparkplug_format::{dry_run, ConvertOptions, FormatError, Plan};

/// The message of a refusal: the file does not describe a model, or describes one that is not converted.
fn refusal<T>(what: &str, r: Result<T, FormatError>) -> String {
    match r {
        Err(FormatError::Inventory(m) | FormatError::Unsupported(m)) => m,
        Err(e) => panic!("{what}: {e:?}"),
        Ok(_) => panic!("{what}: accepted"),
    }
}

/// `v` with other values at these JSON pointers. Null removes a key, which a null in the file would not.
fn with(v: &Value, edits: &[(&str, Value)]) -> Value {
    let mut v = v.clone();
    for (at, value) in edits {
        let (object, key) = at.rsplit_once('/').unwrap();
        let object = v.pointer_mut(object).unwrap_or_else(|| panic!("no {at}")).as_object_mut().unwrap();
        match value {
            Value::Null => drop(object.remove(key)),
            value => drop(object.insert(key.into(), value.clone())),
        }
    }
    v
}

fn options(checkpoint: &Path, recipe: RecipeId) -> ConvertOptions {
    let mut o = ConvertOptions::new(checkpoint, checkpoint.with_extension("splug"));
    o.recipe = recipe;
    o
}

fn read(path: &Path) -> Value {
    serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
}

fn qwen4_config(edits: &[(&str, Value)]) -> Result<Config, FormatError> {
    Config::read(with(&qwen4::config_json(Form::Bf16), edits).to_string().as_bytes(), None)
}

// ---------------------------------------------------------------- one number at a time

/// A list per layer that the file leaves out has as many entries as the file says there are layers.
#[test]
fn more_layers_than_a_tensor_table_numbers_are_refused_before_they_are_listed() {
    let muse_config: Value = serde_json::from_str(&muse::config_json(muse::Variant::default())).unwrap();
    for layers in [65_535u64, 1 << 48, u64::MAX] {
        let edits =
            [("/text_config/num_hidden_layers", json!(layers)), ("/text_config/layer_types", Value::Null), ("/text_config/layer_rope_theta", Value::Null)];
        let m = refusal("qwen4", qwen4_config(&edits[..2]));
        assert!(m.contains(&format!("{layers} layers")), "{m}");
        let m = refusal("muse", muse_params::canonical_from_config(with(&muse_config, &edits).to_string().as_bytes(), None));
        assert!(m.contains(&format!("{layers} layers")), "{m}");
    }
}

/// An artifact without a drafter is a valid one, so that a number the reader could not make out went unnoticed: it
/// counted as none.
#[test]
fn a_number_of_draft_layers_that_is_none_is_refused() {
    let params = serde_json::from_str(&fixture::params_json()).unwrap();
    let read = |value: Value| Dims::from_params(with(&params, &[("/mtp/n_layers", value)]).to_string().as_bytes());
    for (value, drafts) in [(Value::Null, false), (json!(0), false), (json!(1), true)] {
        assert_eq!(read(value.clone()).unwrap().has_mtp, drafts, "{value}");
    }
    for value in [json!("1"), json!(true), json!(1.0), json!(-1), json!([1])] {
        let m = refusal("a hybrid", read(value.clone()));
        assert!(m.contains("mtp.n_layers"), "{value}: {m}");
    }
}

/// The number of a block has 16 bits in the tensor table, and the highest one means that a tensor is of no block.
/// Those after it were given the numbers of the first ones.
#[test]
fn a_pattern_with_more_blocks_than_the_tensor_table_numbers_is_refused() {
    let most = 65_534;
    let blocks = parse_pattern(&"M".repeat(most)).unwrap();
    assert_eq!((blocks.len(), blocks[most - 1].index as usize), (most, most - 1));
    for more in [1, 2, 10] {
        let m = refusal("a pattern", parse_pattern(&"M".repeat(most + more)));
        assert!(m.contains("65534"), "{m}");
    }
    // With the MTP block after the last one, whose number is none of a block's.
    let params =
        with(&serde_json::from_str(&fixture::params_json()).unwrap(), &[("/hybrid_layer_pattern", json!("M".repeat(most))), ("/n_layers", json!(most))]);
    let dims = Dims::from_params(params.to_string().as_bytes()).unwrap();
    assert!(dims.has_mtp && dims.mtp_layer() == 65_534);
}

/// The reference derives the n-gram table's constants from three numbers: a row count for each head, which is a
/// prime, from a base on. That is a search, as long as the numbers say.
#[test]
fn an_ngram_table_that_no_tensor_holds_is_refused_before_its_primes_are_searched() {
    let at = |key: &str| format!("/text_config/{key}");
    for (edits, says) in [
        // Heads: (ngram_size - 1) × heads_per_ngram, of which both products come round to a small number in 64 bits.
        (vec![("ngram_size", json!((1u64 << 32) + 1)), ("heads_per_ngram", json!(1u64 << 32))], "heads"),
        (vec![("ngram_size", json!((1u64 << 63) + 2)), ("heads_per_ngram", json!(2))], "heads"),
        (vec![("ngram_size", json!(1u64 << 40)), ("heads_per_ngram", json!(1)), ("ple_embed_dim", json!((1u64 << 40) - 1))], "heads"),
        (vec![("heads_per_ngram", json!(1u64 << 20)), ("ple_embed_dim", json!(1u64 << 21))], "heads"),
        // Rows, from the base on.
        (vec![("ngram_vocab_size_base", json!(u64::MAX))], "rows"),
        (vec![("ngram_vocab_size_base", json!(1u64 << 62))], "rows"),
        (vec![("ngram_vocab_size_base", json!(1u64 << 30))], "rows"),
        (vec![("make_ngram_vocab_size_divisible_by", json!(1u64 << 63))], "rows"),
    ] {
        let edits: Vec<(String, Value)> = edits.into_iter().map(|(key, v)| (at(key), v)).collect();
        let edits: Vec<(&str, Value)> = edits.iter().map(|(key, v)| (key.as_str(), v.clone())).collect();
        let m = refusal(says, qwen4_config(&edits));
        assert!(m.contains("n-gram") && m.contains(says), "{edits:?}: {m}");
    }
    // Four heads of 2²⁹ rows and more fit.
    let large = qwen4_config(&[("/text_config/ngram_vocab_size_base", json!(1u64 << 29))]).unwrap().ngram.unwrap();
    assert!(large.hash.head_rows.len() == 4 && large.hash.head_rows.iter().all(|n| *n > 1 << 29) && large.table_rows > 1 << 31);
}

/// Every expert has tensors of its own, and the list of their names was made before one was looked up.
#[test]
fn more_experts_than_the_checkpoint_has_tensors_are_refused_before_they_are_named() {
    let dir = tempfile::tempdir().unwrap();
    for form in [Form::Fp8, Form::Nvfp4] {
        let ck = qwen4::write_checkpoint(dir.path(), 7, form).unwrap();
        let config = read(&ck.join("config.json"));
        for experts in [1u64 << 31, u32::MAX as u64, u64::MAX] {
            std::fs::write(ck.join("config.json"), with(&config, &[("/text_config/num_experts", json!(experts))]).to_string()).unwrap();
            let m = refusal("experts", dry_run(&options(&ck, if form == Form::Fp8 { RecipeId::FP8 } else { RecipeId::NVFP4 })));
            assert!(m.contains(&experts.to_string()) && m.contains("experts"), "{form:?}: {m}");
        }
        // The parts of the n-gram table are such a list too.
        let parts = [("/text_config/split_ngram_parts", json!(1u64 << 31)), ("/text_config/make_ngram_vocab_size_divisible_by", json!(1u64 << 31))];
        std::fs::write(ck.join("config.json"), with(&config, &parts).to_string()).unwrap();
        let m = refusal("parts", dry_run(&options(&ck, if form == Form::Fp8 { RecipeId::FP8 } else { RecipeId::NVFP4 })));
        assert!(m.contains("2147483648 parts"), "{form:?}: {m}");
    }
}

/// The last layer of the model is no layer that a drafter reads, and neither is one after it. The number after
/// 2⁶⁴ - 1 is 0, which is before the last.
#[test]
fn a_drafter_that_reads_a_layer_that_is_not_there_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let ck = muse_packed::write_checkpoint(dir.path(), 7, muse_packed::Favourites::None, muse_packed::Form::Int4).unwrap();
    let drafter = muse_packed::write_drafter(dir.path(), 7, muse_packed::Form::Int4).unwrap();
    let config = read(&drafter.join("config.json"));
    let mut o = options(&ck, RecipeId::PACKED_INT4);
    o.drafter = Some(drafter.clone());
    dry_run(&o).unwrap();
    for tap in [4, 5, 1 << 32, u64::MAX - 1, u64::MAX] {
        std::fs::write(drafter.join("config.json"), with(&config, &[("/dflash_config/target_layer_ids", json!([0, 1, tap]))]).to_string()).unwrap();
        let m = refusal("taps", dry_run(&o));
        assert!(m.contains(&format!("target layers [0, 1, {tap}] of a model of 5 layers")), "{m}");
    }
}

/// YaRN's attention factor multiplies the q and the k rows. One that is no number, or that is none in FP32, would
/// make them zeros or infinities, and `null` in the artifact's parameters, which reads as another factor.
#[test]
fn an_attention_factor_that_fp32_does_not_hold_is_refused() {
    let hf: Value = serde_json::from_str(&dense::config_json(dense::Variant::HF)).unwrap();
    let yarn = |more: Value| {
        let mut y = json!({"rope_type": "yarn", "rope_theta": 10000.0, "factor": 16.0, "original_max_position_embeddings": 256});
        y.as_object_mut().unwrap().extend(more.as_object().unwrap().clone());
        let v = with(&hf, &[("/rope_scaling", Value::Null), ("/rope_theta", Value::Null), ("/rope_parameters", y)]);
        dense_params::canonical_from_hf(v.to_string().as_bytes())
    };
    yarn(json!({})).unwrap();
    yarn(json!({"mscale": 1.0, "mscale_all_dim": 0.707})).unwrap();
    yarn(json!({"attention_factor": 1e-30})).unwrap();
    // 1 + 0.1 · m · ln 16 is 0 for this m, or as good as.
    let none = -10.0 / 16f64.ln();
    for more in [
        json!({"attention_factor": 1e39}),
        json!({"attention_factor": 1e-50}),
        json!({"attention_factor": -1.0}),
        json!({"mscale": 1e300, "mscale_all_dim": 1.0}),
        json!({"mscale": none, "mscale_all_dim": 1.0}),
        json!({"mscale": 1.0, "mscale_all_dim": none}),
        json!({"mscale": none, "mscale_all_dim": none}),
    ] {
        let m = refusal(&more.to_string(), yarn(more.clone()));
        assert!(m.contains("attention factor"), "{more}: {m}");
    }
}

/// The formula of YaRN has the logarithm of a quotient in it. That may be infinite where neither number is, and then no
/// frequency is a number: it was found when the table was written, or by the verification, or not at all.
#[test]
fn a_rotation_whose_frequencies_are_no_numbers_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let ck = dense::write_checkpoint(dir.path(), 7, dense::Variant::HF).unwrap();
    let (file, o) = (ck.join("config.json"), options(&ck, RecipeId::INT4));
    let good = read(&file);
    for (original, beta, fits) in [(256.0, 1.0, true), (1e308, 1.0, true), (1e308, 1e-5, false)] {
        let yarn = json!({
            "rope_type": "yarn", "rope_theta": 1e4, "factor": 16.0, "original_max_position_embeddings": original, "beta_fast": beta, "beta_slow": beta,
        });
        let v = with(&good, &[("/rope_scaling", Value::Null), ("/rope_theta", Value::Null), ("/rope_parameters", yarn)]);
        std::fs::write(&file, v.to_string()).unwrap();
        match dry_run(&o) {
            Ok(_) => assert!(fits, "{original} and {beta}"),
            Err(FormatError::Inventory(m)) => assert!(!fits && m.starts_with("rope.inv_freq: frequency 0 would be NaN"), "{original} and {beta}: {m}"),
            Err(e) => panic!("{original} and {beta}: {e:?}"),
        }
    }
}

/// The table of a rotation has an entry for each pair of a head's elements. It is made with the list of tensors, so that
/// an artifact with one head of 2³¹ elements took 4 GB and a minute to open.
#[test]
fn heads_wider_than_any_are_refused_before_their_table_is_made() {
    let dense: Value = serde_json::from_slice(&dense_params::canonical_from_hf(dense::config_json(dense::Variant::HF).as_bytes()).unwrap()).unwrap();
    let dense = with(&dense, &[("/n_heads", json!(1)), ("/n_kv_heads", json!(1))]);
    for (which, params, at) in
        [("dense", dense, "/head_dim"), ("qwen4", wide::qwen4(), "/sparse_attention/head_dim"), ("qwen4", wide::qwen4(), "/sparse_attention/index/dim")]
    {
        let read = |elements: u64| Dims::from_params(with(&params, &[(at, json!(elements))]).to_string().as_bytes());
        read(65_536).unwrap_or_else(|e| panic!("{which}, {at}: {e}"));
        for elements in [65_538u64, 1 << 24, 1 << 27] {
            let m = refusal(at, read(elements));
            assert!(m.contains(&format!("heads of {elements} elements, and at most 65536 are read")), "{which}, {at}: {m}");
        }
    }
}

/// The list of a drafter's tensors multiplies these, some of them before anything has looked at the sides.
#[test]
fn products_of_a_drafters_numbers_that_64_bits_do_not_hold_are_refused_by_name() {
    let two = with(
        &wide::muse_with_drafter(),
        &[("/n_layers", json!(3)), ("/block/layer_windows", json!([16, 16, 16])), ("/block/layer_rotary", json!([true, true, true]))],
    );
    let two = with(&two, &[("/drafter/target_layers", json!([0, 1])), ("/drafter/conv_groups", json!(1))]);
    Dims::from_params(two.to_string().as_bytes()).unwrap();
    for (edits, says) in [
        (&[("/drafter/n_heads", 1u64 << 40), ("/drafter/n_kv_heads", 1 << 39), ("/drafter/head_dim", 1 << 40)][..], "n_heads × head_dim"),
        // No q heads are a multiple of any number of KV heads.
        (&[("/drafter/n_heads", 0), ("/drafter/n_kv_heads", 1 << 40), ("/drafter/head_dim", 1 << 40)], "n_kv_heads × head_dim"),
        (&[("/dim", 1 << 31), ("/drafter/conv_groups", 1 << 31), ("/drafter/conv_taps", 1 << 31)], "the rows of the kernels"),
        (&[("/dim", 1 << 63)], "target layers × the model's columns"),
    ] {
        let edits: Vec<(&str, Value)> = edits.iter().map(|(at, value)| (*at, json!(value))).collect();
        let m = refusal(says, Dims::from_params(with(&two, &edits).to_string().as_bytes()));
        assert!(m.contains("`drafter`") && m.contains(says) && m.contains("overflow"), "{edits:?}: {m}");
    }
}

/// The file with a hybrid's experts has to have the sizes of the parameters, which are then multiplied. A file that
/// agrees with parameters that no model has is refused for them.
#[test]
fn sizes_that_no_model_has_are_refused_though_the_w25_file_agrees() {
    let dir = tempfile::tempdir().unwrap();
    let paths = fixture::write_checkpoint(dir.path(), 7).unwrap();
    let params = paths.checkpoint.join("params.json");
    let size = 1u32 << 31;
    let sizes = ["/moe/num_experts", "/moe/expert_hidden_dim", "/moe/expert_latent_dim"].map(|at| (at, json!(size)));
    std::fs::write(&params, with(&read(&params), &sizes).to_string()).unwrap();
    let w25 = W25File::open(&paths.w25).unwrap();
    let mut file = W25Header { num_experts: size, n_mid: size, k_lat: size, ..w25.header.clone() }.encode().to_vec();
    file.extend(w25.entries.iter().flat_map(|e| W25Entry { num_experts: size, ..e.clone() }.encode()));
    std::fs::write(&paths.w25, file).unwrap();
    let mut o = options(&paths.checkpoint, RecipeId::W25_INT4_MXFP8);
    o.w25 = Some(paths.w25);
    let m = refusal("sizes", dry_run(&o));
    assert!(!m.contains("W25"), "{m}");
}

/// A W25 file that ends before its header or its directory does is whole on the disk, and is no W25 file. Read all
/// the same, its end came back as a failure to read it.
#[test]
fn a_w25_file_that_ends_before_its_directory_is_no_failure_to_read() {
    let dir = tempfile::tempdir().unwrap();
    let paths = fixture::write_checkpoint(dir.path(), 7).unwrap();
    let whole = std::fs::read(&paths.w25).unwrap();
    let layers = W25File::open(&paths.w25).unwrap().header.num_layers as usize;
    let directory = 64 + 64 * layers;
    let mut o = options(&paths.checkpoint, RecipeId::W25_INT4_MXFP8);
    (o.w25, o.shortlist) = (Some(paths.w25.clone()), Some(paths.shortlist));
    dry_run(&o).unwrap();
    let of_layers = format!("the directory of its {layers} layers takes {directory}");
    for (len, says) in [(0, "its header takes 64"), (10, "its header takes 64"), (63, "its header takes 64"), (64, &of_layers), (directory - 1, &of_layers)] {
        std::fs::write(&paths.w25, &whole[..len]).unwrap();
        let e = W25File::open(&paths.w25).map(|_| ()).unwrap_err();
        assert!(matches!(&e, FormatError::Inventory(m) if m.contains(&format!("{len} bytes")) && m.contains(says)), "{len} bytes: {e:?}");
        assert_eq!(dry_run(&o).map(|_| ()), Err(e), "{len} bytes");
    }
    // The header and the directory alone are read, and then do not agree with the size of the file.
    std::fs::write(&paths.w25, &whole[..directory]).unwrap();
    W25File::open(&paths.w25).unwrap();
    let m = refusal("without its records", dry_run(&o));
    assert!(m.contains(&format!("file is {directory} bytes")), "{m}");
    // A file that is not there is one that cannot be read.
    std::fs::remove_file(&paths.w25).unwrap();
    assert!(matches!(W25File::open(&paths.w25).map(|_| ()), Err(FormatError::Io(_))));
}

/// A W25 record has one scale for 64 columns of a row, and room for whole groups alone. With a side that is no
/// multiple of 64 the last columns had no scale: the file and the parameters agreed on a record without them.
#[test]
fn w25_experts_with_a_side_that_is_no_multiple_of_64_are_refused() {
    let params: Value = serde_json::from_str(&fixture::params_json()).unwrap();
    let list = |edits: &[(&str, Value)], recipe| {
        let dims = Dims::from_params(with(&params, edits).to_string().as_bytes()).unwrap();
        tensors(&dims, recipe, Some(256), None).map(|t| t.len())
    };
    for edits in [[("/moe/expert_hidden_dim", json!(96))], [("/moe/expert_latent_dim", json!(96))], [("/moe/expert_latent_dim", json!(32))]] {
        let r = list(&edits, RecipeId::W25_INT4_MXFP8);
        assert!(matches!(&r, Err(FormatError::Inventory(m)) if m.contains("W25 experts of") && m.contains("a scale covers 64 columns")), "{edits:?}: {r:?}");
    }
    // The sides as they are, and other multiples.
    list(&[], RecipeId::W25_INT4_MXFP8).unwrap();
    list(&[("/moe/expert_hidden_dim", json!(192)), ("/moe/expert_latent_dim", json!(128))], RecipeId::W25_INT4_MXFP8).unwrap();
}

/// The numbers of the Muse-Glimmer block and the norm epsilon of a drafter were held positive as the file writes
/// them, in 64 bits. A kernel has them in FP32, where 1e-60 is 0 and 1e39 is infinite: the other epsilons were held
/// to that already.
#[test]
fn a_number_of_muse_glimmer_or_of_its_drafter_that_is_none_in_fp32_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let ck = muse_packed::write_checkpoint(dir.path(), 7, muse_packed::Favourites::None, muse_packed::Form::Int4).unwrap();
    let drafter = muse_packed::write_drafter(dir.path(), 7, muse_packed::Form::Int4).unwrap();
    let mut o = options(&ck, RecipeId::PACKED_INT4);
    o.drafter = Some(drafter.clone());
    let cases = [
        (ck.join("config.json"), "/text_config/post_norm_eps", "the post-norm epsilon is "),
        (ck.join("config.json"), "/text_config/qk_scale_factor", "the query scale is "),
        (ck.join("config.json"), "/text_config/output_multiplier", "the output multiplier is "),
        (ck.join("config.json"), "/text_config/final_logit_softcapping", "the logit softcap is "),
        (drafter.join("config.json"), "/rms_norm_eps", "a norm epsilon of "),
    ];
    for (file, at, says) in cases {
        let good = read(&file);
        dry_run(&o).unwrap_or_else(|e| panic!("{at}: {e}"));
        for value in [json!(0), json!(-1e-5), json!(1e-60), json!(1e39), json!(1e300)] {
            std::fs::write(&file, with(&good, &[(at, value.clone())]).to_string()).unwrap();
            let m = refusal(&format!("{at} = {value}"), dry_run(&o));
            assert!(m.contains(says), "{at} = {value}: {m}");
        }
        // The least and the most that FP32 has are numbers.
        for value in [json!(1e-45), json!(3e38)] {
            std::fs::write(&file, with(&good, &[(at, value.clone())]).to_string()).unwrap();
            dry_run(&o).unwrap_or_else(|e| panic!("{at} = {value}: {e}"));
        }
        std::fs::write(&file, good.to_string()).unwrap();
    }
}

/// The numbers that no tensor has for a side, which only the engine reads. An artifact with one of these converted and
/// verified, and then did not start, or ran with a number of the engine's own instead.
#[test]
fn numbers_that_only_the_engine_reads_are_refused_before_a_conversion() {
    let dir = tempfile::tempdir().unwrap();
    let hybrid = fixture::write_checkpoint(dir.path(), 7).unwrap().checkpoint;
    let native = dense::write_checkpoint(dir.path(), 7, dense::Variant::NATIVE).unwrap();
    let hf = dense::write_checkpoint(dir.path(), 7, dense::Variant::HF).unwrap();
    let muse = muse::write_checkpoint(dir.path(), 7, muse::Variant::default()).unwrap();
    let qwen4 = qwen4::write_checkpoint(dir.path(), 7, Form::Fp8).unwrap();
    // Zero and less, and what is zero or infinite in FP32; for a hybrid, whose file is stored as it is, a text as well.
    let factors =
        |at: &'static str| [json!(0), json!(-1e-5), json!(1e-60), json!(1e39), json!("1e-5")].map(|v| (at, v, at.rsplit_once('/').unwrap().1)).to_vec();
    let context = |at: &'static str| vec![(at, json!(0), "a context of 0 tokens"), (at, json!("4096"), "max_position_embeddings")];
    let own = vec![
        ("/dsa/topk", Value::Null, "missing integer topk"),
        ("/dsa/topk", json!(0), "0 positions of the index"),
        ("/moe/num_experts_per_tok", Value::Null, "missing integer num_experts_per_tok"),
        ("/moe/num_experts_per_tok", json!(0), "0 of 8 experts"),
        ("/moe/num_experts_per_tok", json!(9), "9 of 8 experts"),
        ("/gdp/n_v_heads", json!(2), "4 q and k heads with 2 v heads"),
        ("/n_kv_heads", json!(2), "2 KV heads"),
        ("/mtp/n_layers", json!(2), "2 draft layers"),
    ];
    let hybrids = [factors("/norm_eps"), factors("/squared_relu_tanh_clamp_scale"), factors("/moe/routed_scale"), context("/max_position_embeddings"), own];
    let families = [
        ("hybrid", hybrid, "params.json", RecipeId::MXFP4, hybrids.concat()),
        ("native", native, "params.json", RecipeId::INT4, [factors("/norm_eps"), context("/max_position_embeddings")].concat()),
        ("hf", hf, "config.json", RecipeId::INT4, [factors("/rms_norm_eps"), context("/max_position_embeddings")].concat()),
        ("muse", muse, "config.json", RecipeId::INT4, [factors("/text_config/rms_norm_eps"), context("/text_config/max_position_embeddings")].concat()),
        ("qwen4", qwen4, "config.json", RecipeId::FP8, factors("/text_config/rms_norm_eps")),
    ];
    for (family, ck, file, recipe, cases) in families {
        let (o, file) = (options(&ck, recipe), ck.join(file));
        let good = read(&file);
        dry_run(&o).unwrap_or_else(|e| panic!("{family}: {e}"));
        for (at, value, says) in cases {
            std::fs::write(&file, with(&good, &[(at, value.clone())]).to_string()).unwrap();
            let m = refusal(&format!("{family}, {at} = {value}"), dry_run(&o));
            assert!(m.contains(says), "{family}, {at} = {value}: {m}");
        }
        std::fs::write(&file, good.to_string()).unwrap();
        dry_run(&o).unwrap_or_else(|e| panic!("{family}, as it was: {e}"));
    }
}

/// The parameters that an artifact of a dense model has beside its shapes: other values than a converter writes there
/// say that another program wrote them, for a model that this one does not run.
#[test]
fn an_artifact_with_other_rows_or_ends_than_a_converter_writes_is_refused() {
    let params: Value = serde_json::from_slice(&dense_params::canonical_from_hf(dense::config_json(dense::Variant::HF).as_bytes()).unwrap()).unwrap();
    let read = |edits: &[(&str, Value)]| Dims::from_params(with(&params, edits).to_string().as_bytes());
    read(&[]).unwrap();
    read(&[("/bos_token_id", json!(1)), ("/eos_token_ids", json!([2, 3]))]).unwrap();
    for (at, value, says) in [
        ("/rope_layout", json!("interleaved"), "rope_layout \"interleaved\""),
        ("/rope_layout", json!(1), "`rope_layout` is 1"),
        ("/bos_token_id", json!("<s>"), "`bos_token_id` is"),
        ("/eos_token_ids", json!(2), "`eos_token_ids` is 2"),
        ("/eos_token_ids", json!([2, -3]), "`eos_token_ids` holds -3"),
        ("/eos_token_ids", json!([2.5]), "`eos_token_ids` holds 2.5"),
    ] {
        let m = refusal(at, read(&[(at, value)]));
        assert!(m.contains(says), "{at}: {m}");
    }
}

// ---------------------------------------------------------------- every number of every file

/// The whole numbers in `v`, by JSON pointer.
fn numbers(v: &Value, at: &str, out: &mut Vec<String>) {
    match v {
        Value::Object(o) => o.iter().for_each(|(k, v)| numbers(v, &format!("{at}/{k}"), out)),
        Value::Array(a) => a.iter().enumerate().for_each(|(i, v)| numbers(v, &format!("{at}/{i}"), out)),
        Value::Number(n) if n.is_u64() => out.push(at.to_string()),
        _ => {}
    }
}

/// The plan of a conversion with every whole number of `file`, one after the other, as large as they get or 0: there
/// is an error of the inventory, or a plan with something in every tensor. These tests run with overflow checks, so
/// that a sum or a product that nobody looks at panics here; and what is searched or listed for as long as a number
/// says does not end.
fn sweep(which: &str, file: &Path, o: &ConvertOptions) {
    const EXTREME: [u64; 9] = [u64::MAX, u64::MAX - 1, 1 << 63, (1 << 62) + 64, 1 << 48, 1 << 32, u32::MAX as u64, 1 << 31, 0];
    let good = read(file);
    let plan = |v: &Value| -> Result<Plan, FormatError> {
        std::fs::write(file, v.to_string()).unwrap();
        dry_run(o)
    };
    plan(&good).unwrap_or_else(|e| panic!("{which}: {e}"));
    let mut names = vec![];
    numbers(&good, "", &mut names);
    let (mut refused, mut planned) = (0, 0);
    for at in &names {
        for value in EXTREME {
            let mut v = good.clone();
            *v.pointer_mut(at).unwrap() = json!(value);
            match plan(&v) {
                Err(FormatError::Inventory(_) | FormatError::Unsupported(_)) => refused += 1,
                Err(e) => panic!("{which}, {at} = {value}: {e:?}"),
                Ok(p) => {
                    planned += 1;
                    assert!(p.tensors.iter().all(|t| t.bytes > 0 && !t.shape.contains(&0)), "{which}, {at} = {value}");
                }
            }
        }
    }
    // Some numbers say nothing about a tensor, and a plan with another one is a plan. Most say something.
    assert!(names.len() >= 8 && refused > 2 * names.len() && planned > 0, "{which}: {} numbers, {refused} refused, {planned} planned", names.len());
}

#[test]
fn no_number_of_a_dense_or_a_hybrid_checkpoint_is_more_than_an_error() {
    let dir = tempfile::tempdir().unwrap();
    let hybrid = fixture::write_checkpoint(dir.path(), 7).unwrap();
    let mut o = options(&hybrid.checkpoint, RecipeId::W25_INT4_MXFP8);
    (o.w25, o.shortlist) = (Some(hybrid.w25), Some(hybrid.shortlist));
    sweep("hybrid", &hybrid.checkpoint.join("params.json"), &o);
    for (variant, file) in [(dense::Variant::NATIVE, "params.json"), (dense::Variant::HF, "config.json")] {
        let ck = dense::write_checkpoint(dir.path(), 7, variant).unwrap();
        sweep(&variant.tag(), &ck.join(file), &options(&ck, RecipeId::INT4));
    }
}

#[test]
fn no_number_of_a_muse_glimmer_checkpoint_or_of_its_drafters_is_more_than_an_error() {
    let dir = tempfile::tempdir().unwrap();
    let ck = muse::write_checkpoint(dir.path(), 7, muse::Variant { implied_layers: true, ..Default::default() }).unwrap();
    sweep("muse", &ck.join("config.json"), &options(&ck, RecipeId::INT4));
    let ck = muse_packed::write_checkpoint(dir.path(), 7, muse_packed::Favourites::None, muse_packed::Form::Int4).unwrap();
    let mut o = options(&ck, RecipeId::PACKED_INT4);
    o.drafter = Some(muse_packed::write_drafter(dir.path(), 7, muse_packed::Form::Int4).unwrap());
    sweep("muse in INT4", &ck.join("config.json"), &o);
    let drafter: PathBuf = o.drafter.clone().unwrap();
    sweep("the drafter", &drafter.join("config.json"), &o);
}

#[test]
fn no_number_of_a_qwen4_checkpoint_is_more_than_an_error() {
    let dir = tempfile::tempdir().unwrap();
    for (form, recipe) in [(Form::Fp8, RecipeId::FP8), (Form::Fp8, RecipeId::INT4_FP8), (Form::Nvfp4, RecipeId::NVFP4)] {
        let ck = qwen4::write_checkpoint(dir.path(), 7, form).unwrap();
        // The part for images is not read, whatever it says.
        let config = read(&ck.join("config.json"));
        std::fs::write(ck.join("config.json"), with(&config, &[("/vision_config", Value::Null)]).to_string()).unwrap();
        sweep(recipe.name(), &ck.join("config.json"), &options(&ck, recipe));
    }
}
