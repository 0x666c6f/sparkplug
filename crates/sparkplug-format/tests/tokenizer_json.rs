//! The `tokenizer.json` reader against Hugging Face's `tokenizers` (WEIGHT_FORMAT.md §5.3).
//!
//! `tests/data/tokenizer_json/generate.py` made the two small files here, with every setting of
//! Muse-Glimmer-1.5-30B's and Qwen4-35B-A3B's, and the ids `golden.json` holds for them. It also ran
//! on the two released files. Those are not part of the repository: the test that reads them is
//! skipped unless the Hugging Face cache has them.
use std::path::{Path, PathBuf};

use serde_json::{json, Value};
use sparkplug_core::tokenizer::Tokenizer;
use sparkplug_format::tekken::{MUSE_GLIMMER_PATTERN, QWEN4_PATTERN};
use sparkplug_format::tokenizer_json;
use sparkplug_format::toktab::{IdLayout, TokTab};
use sparkplug_format::Tekken;

fn data(name: &str) -> Vec<u8> {
    std::fs::read(Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/tokenizer_json")).join(name)).unwrap()
}

fn golden() -> Value {
    serde_json::from_slice(&data("golden.json")).unwrap()
}

fn ids(v: &Value) -> Vec<u32> {
    v.as_array().unwrap().iter().map(|i| i.as_u64().unwrap() as u32).collect()
}

fn strings(v: &Value) -> Vec<&str> {
    v.as_array().unwrap().iter().map(|s| s.as_str().unwrap()).collect()
}

fn encode(t: &Tekken, text: &str) -> Vec<u32> {
    let mut out = Vec::new();
    t.encode(text, &mut out);
    out
}

fn decode(t: &Tekken, ids: &[u32]) -> String {
    let mut d = t.decode_stream();
    let mut out: String = ids.iter().map(|&i| d.push(i)).collect();
    out.push_str(&d.finish());
    out
}

/// The file's table, and the tokenizer over what an artifact stores of it.
fn read(file: &[u8]) -> (TokTab, Tekken) {
    let tab = tokenizer_json::read(file).unwrap();
    let stored = TokTab::decode(&tab.encode()).unwrap();
    assert_eq!(stored, tab);
    (tab, Tekken::from_toktab(stored).unwrap())
}

/// Every text of the corpus gives the ids of `tokenizers` and comes back from them; every added token
/// has its id and no text makes one; and what is decoded is what `tokenizers` shows.
fn is_the_reference(kind: &str, file: &[u8], want: &Value) {
    let doc = golden();
    let (tab, t) = read(file);
    assert_eq!(tab.layout, IdLayout::RegularFirst);
    assert_eq!(tab.n_regular() as u64, want["n_regular"].as_u64().unwrap());

    let texts: Vec<&str> = strings(&doc["texts"]).into_iter().chain(strings(&doc["spelled"][kind])).collect();
    let all = want["ids"].as_array().unwrap();
    assert_eq!(texts.len(), all.len());
    for (text, want) in texts.iter().zip(all) {
        let got = encode(&t, text);
        assert_eq!(got, ids(want), "{kind}: {text:?}");
        assert!(got.iter().all(|&i| i < tab.n_regular()), "{kind}: a text made an added token: {text:?}");
        assert_eq!(decode(&t, &got), *text, "{kind}");
    }

    for (name, id) in want["added"].as_object().unwrap() {
        let id = id.as_u64().unwrap() as u32;
        assert_eq!(t.special(name), Some(id), "{kind}: {name}");
        assert!(encode(&t, name).len() > 1, "{kind}: the text {name} is a text like any other");
    }
    assert_eq!(decode(&t, &ids(&want["decoded"]["ids"])), want["decoded"]["text"].as_str().unwrap(), "{kind}");
}

#[test]
fn a_file_like_muse_glimmers_encodes_as_the_reference_does() {
    let file = data("muse_mini.json");
    is_the_reference("muse", &file, &golden()["muse_mini"]);
    let (tab, t) = read(&file);
    assert_eq!(tab.pattern, MUSE_GLIMMER_PATTERN, "the runtime knows the pattern");
    assert_eq!((tab.n_regular(), tab.n_special(), t.vocab_size()), (496, 16, 512));
    assert!(tab.specials.iter().all(|s| s.is_control && !s.is_text));
    // The post-processor puts <|begin_of_text|> before a text; here that is the chat template's to do.
    assert!(encode(&t, "").is_empty());
    assert!(!encode(&t, "Hello").contains(&496));
}

#[test]
fn a_file_like_qwen4s_encodes_as_the_reference_does() {
    let file = data("qwen4_mini.json");
    is_the_reference("qwen4", &file, &golden()["qwen4_mini"]);
    let (tab, t) = read(&file);
    assert_eq!(tab.pattern, QWEN4_PATTERN, "the runtime knows the pattern");
    // Three tokens that no merge makes: a piece that is one becomes it, and no other piece has it.
    let token = |text: &str| (0..tab.n_regular()).find(|&r| tab.token(r) == text.as_bytes()).unwrap();
    for text in ["俱乐部", " lists", "linked"] {
        assert_eq!(encode(&t, text), [token(text)]);
    }
    assert!(!encode(&t, "我去俱乐部").contains(&token("俱乐部")));
}

/// What a token shows of itself: a control token nothing, one that the file does not call special its
/// text, an id without a token nothing.
#[test]
fn an_added_token_that_is_not_special_decodes_to_its_text() {
    let (tab, t) = read(&data("qwen4_mini.json"));
    let id = |name: &str| t.special(name).unwrap();
    let (end, fim) = (id("<|im_end|>"), id("<|fim_middle|>"));
    assert!(t.is_special(end) && !t.is_special(fim));
    assert_eq!((t.token_bytes(end), t.token_bytes(fim)), (vec![], b"<|fim_middle|>".to_vec()));
    assert_eq!(decode(&t, &[end, fim, end]), "<|fim_middle|>");
    let text: Vec<&str> = tab.specials.iter().filter(|s| s.is_text).map(|s| s.text.as_str()).collect();
    assert_eq!(text, ["<|fim_prefix|>", "<|fim_middle|>", "<|fim_suffix|>"]);
    // A model's vocabulary is padded: Qwen4's head has 243 rows more than there are tokens.
    let beyond = t.vocab_size() + 5;
    assert!(t.is_special(beyond) && t.token_bytes(beyond).is_empty());
    assert_eq!(decode(&t, &[beyond]), "");
}

/// A character whose bytes are in several tokens comes out once it is whole.
#[test]
fn decoding_a_stream_holds_back_the_bytes_of_an_unfinished_character() {
    let (_, t) = read(&data("qwen4_mini.json"));
    let ids = encode(&t, "👩\u{200d}💻");
    let mut d = t.decode_stream();
    let parts: Vec<String> = ids.iter().map(|&i| d.push(i)).collect();
    assert_eq!(parts.concat() + &d.finish(), "👩\u{200d}💻");
    assert!(parts.len() > 3 && parts[0].is_empty(), "{parts:?}");
    assert!(parts.iter().all(|p| !p.contains('\u{fffd}')));
}

/// The settings that would change an id, or what the runtime would have to do for one: each is refused,
/// and the message names it.
#[test]
fn what_the_runtime_does_not_do_is_refused_by_name() {
    type Change = fn(&mut Value);
    let refused = |file: &Value| match tokenizer_json::read(&serde_json::to_vec(file).unwrap()) {
        Err(e) => e.to_string(),
        Ok(_) => panic!("read"),
    };
    let muse: Value = serde_json::from_slice(&data("muse_mini.json")).unwrap();
    let cases: [(&str, Change); 34] = [
        ("a WordPiece model", |f| f["model"] = json!({"type": "WordPiece", "unk_token": "[UNK]", "vocab": {}})),
        ("a normalizer, NFC", |f| f["normalizer"] = json!({"type": "NFC"})),
        ("1 pre-tokenizers", |f| f["pre_tokenizer"] = f["pre_tokenizer"]["pretokenizers"][1].clone()),
        ("Metaspace", |f| f["pre_tokenizer"]["pretokenizers"][1] = json!({"type": "Metaspace"})),
        ("behavior \"MergedWithNext\"", |f| f["pre_tokenizer"]["pretokenizers"][0]["behavior"] = "MergedWithNext".into()),
        ("invert true", |f| f["pre_tokenizer"]["pretokenizers"][0]["invert"] = true.into()),
        ("a Regex is what is read", |f| f["pre_tokenizer"]["pretokenizers"][0]["pattern"] = json!({"String": " "})),
        ("does not compile", |f| f["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"] = "(".into()),
        ("`limit`", |f| f["pre_tokenizer"]["pretokenizers"][0]["limit"] = 3.into()),
        ("add_prefix_space true", |f| f["pre_tokenizer"]["pretokenizers"][1]["add_prefix_space"] = true.into()),
        ("use_regex true", |f| f["pre_tokenizer"]["pretokenizers"][1]["use_regex"] = true.into()),
        ("does not say use_regex", |f| drop(f["pre_tokenizer"]["pretokenizers"][1].as_object_mut().unwrap().remove("use_regex"))),
        ("the post-processor is BertProcessing", |f| f["post_processor"] = json!({"type": "BertProcessing"})),
        ("the post-processor is BertProcessing", |f| {
            f["post_processor"] = json!({"type": "Sequence", "processors": [f["post_processor"], {"type": "BertProcessing"}]})
        }),
        ("the decoder is null", |f| f["decoder"] = Value::Null),
        ("the decoder is WordPiece", |f| f["decoder"] = json!({"type": "WordPiece"})),
        ("model.dropout is \"0.1\"", |f| f["model"]["dropout"] = 0.1.into()),
        ("model.unk_token is \"!\"", |f| f["model"]["unk_token"] = "!".into()),
        ("model.continuing_subword_prefix is \"##\"", |f| f["model"]["continuing_subword_prefix"] = "##".into()),
        ("model.end_of_word_suffix is \"</w>\"", |f| f["model"]["end_of_word_suffix"] = "</w>".into()),
        ("model.byte_fallback", |f| f["model"]["byte_fallback"] = true.into()),
        ("unknown field `cache`", |f| f["model"]["cache"] = 1.into()),
        ("unknown field `prefix`", |f| f["prefix"] = "x".into()),
        ("\"<|eom|>\" has single_word", |f| f["added_tokens"][2]["single_word"] = true.into()),
        ("\"<|eom|>\" has lstrip", |f| f["added_tokens"][2]["lstrip"] = true.into()),
        ("\"<|eom|>\" has rstrip", |f| f["added_tokens"][2]["rstrip"] = true.into()),
        ("57 bytes long", |f| f["added_tokens"][2]["content"] = "x".repeat(57).into()),
        ("0 bytes long", |f| f["added_tokens"][2]["content"] = "".into()),
        ("\"<|eot|>\" is there twice", |f| f["added_tokens"][2]["content"] = "<|eot|>".into()),
        ("\"<|eot|>\" have the same id, 499", |f| f["added_tokens"][2]["id"] = 499.into()),
        ("\"<|eom|>\" has the id 495 of a regular token", |f| f["added_tokens"][2]["id"] = 495.into()),
        ("\"a b\" (id 496) is not written in the byte-level alphabet", |f| {
            f["added_tokens"] = json!([]);
            f["model"]["vocab"]["a b"] = 496.into();
        }),
        ("\"zzz\" has 497 and comes after 496 others", |f| f["model"]["vocab"]["zzz"] = 497.into()),
        ("\"<|eom|>\" has the id 496 in the vocabulary and 498 as an added token", |f| f["model"]["vocab"]["<|eom|>"] = 496.into()),
    ];
    for (want, change) in cases {
        let mut file = muse.clone();
        change(&mut file);
        let e = refused(&file);
        assert!(e.contains("tokenizer.json: ") && e.contains(want), "{want}: {e}");
    }
    // Every byte needs its token: "!" is the byte 0x21's, and the ids stay without a gap.
    let mut file = muse.clone();
    let id = file["model"]["vocab"]["!"].take();
    file["model"]["vocab"].as_object_mut().unwrap().remove("!");
    file["model"]["vocab"]["!!!!!!!"] = id;
    assert!(refused(&file).contains("no token for the byte 0x21"), "{}", refused(&file));
    assert!(tokenizer_json::read(b"{").unwrap_err().to_string().contains("tokenizer.json: "));
}

/// What says nothing about the ids of a text is not looked at, and a setting that is off may be missing.
#[test]
fn settings_that_change_no_id_are_read_past() {
    let file: Value = serde_json::from_slice(&data("muse_mini.json")).unwrap();
    let want = tokenizer_json::read(&data("muse_mini.json")).unwrap();
    type Change = fn(&mut Value);
    let cases: [Change; 7] = [
        |f| f["truncation"] = json!({"direction": "Right", "max_length": 512, "strategy": "LongestFirst", "stride": 0}),
        |f| f["padding"] = json!({"strategy": "BatchLongest", "direction": "Right", "pad_id": 500, "pad_type_id": 0, "pad_token": "<|finetune_right_pad|>"}),
        |f| f["post_processor"] = Value::Null,
        |f| f["pre_tokenizer"]["pretokenizers"][1]["trim_offsets"] = false.into(),
        |f| {
            for k in ["dropout", "unk_token", "continuing_subword_prefix", "end_of_word_suffix", "fuse_unk", "byte_fallback", "type"] {
                f["model"].as_object_mut().unwrap().remove(k);
            }
        },
        |f| f["model"]["dropout"] = 0.0.into(),
        // The added tokens in the vocabulary too, as older files have them; and in another order.
        |f| {
            f["added_tokens"].as_array_mut().unwrap().reverse();
            for a in f["added_tokens"].clone().as_array().unwrap() {
                f["model"]["vocab"][a["content"].as_str().unwrap()] = a["id"].clone();
            }
        },
    ];
    for (i, change) in cases.into_iter().enumerate() {
        let mut f = file.clone();
        change(&mut f);
        assert!(f != file, "case {i} changes the file");
        assert_eq!(tokenizer_json::read(&serde_json::to_vec(&f).unwrap()).unwrap(), want, "case {i}");
    }
}

/// The runtime has no list of merges. A file is read only if it can do without its own, and 200 small
/// vocabularies say that this is judged rightly: whenever one is read, `tokenizers` going by the list and
/// `tiktoken` going by rank agree on every short text; and one that is refused for a merge the list lacks
/// has a text on which they do not.
#[test]
fn a_file_is_read_only_if_merging_by_rank_is_what_its_merges_do() {
    let muse: Value = serde_json::from_slice(&data("muse_mini.json")).unwrap();
    let bytes: Vec<(String, Value)> =
        muse["model"]["vocab"].as_object().unwrap().iter().filter(|(k, _)| k.chars().count() == 1).map(|(k, v)| (k.clone(), v.clone())).collect();
    assert_eq!(bytes.len(), 256);
    let (mut read, mut unlisted, mut order) = (0, 0, 0);
    for case in golden()["random"].as_array().unwrap() {
        let mut file = muse.clone();
        file["added_tokens"] = json!([]);
        let made = strings(&case["made"]);
        let vocab: serde_json::Map<String, Value> = bytes.iter().cloned().chain(made.iter().zip(256u32..).map(|(t, id)| (t.to_string(), id.into()))).collect();
        file["model"]["vocab"] = vocab.into();
        file["model"]["merges"] = case["merges"].clone();
        file["model"]["ignore_merges"] = case["ignore_merges"].clone();
        let differ = case["differ"].as_str();
        match tokenizer_json::read(&serde_json::to_vec(&file).unwrap()).map_err(|e| e.to_string()) {
            Ok(_) => {
                assert_eq!(differ, None, "read, but the merges give other tokens: {case}");
                read += 1;
            }
            // The order is asked for as it is: some files out of order would encode the same.
            Err(e) if e.contains("not in the order of the ids") => order += 1,
            Err(e) if e.contains("does not list that merge") || e.contains("`ignore_merges` is off") => {
                assert!(differ.is_some(), "refused ({e}), but every text gives the same tokens: {case}");
                unlisted += 1;
            }
            Err(e) => panic!("{e}: {case}"),
        }
    }
    assert!(read > 80 && unlisted > 20 && order > 10, "{read} read, {unlisted} without a merge, {order} out of order");
}

#[test]
fn a_merge_that_is_none_is_refused() {
    let refused = |change: &dyn Fn(&mut Value)| {
        let mut file: Value = serde_json::from_slice(&data("qwen4_mini.json")).unwrap();
        change(&mut file);
        tokenizer_json::read(&serde_json::to_vec(&file).unwrap()).unwrap_err().to_string()
    };
    assert!(refused(&|f| f["model"]["merges"][0] = "a <|im_end|>".into()).contains("merge 0, \"a\" with \"<|im_end|>\", is not of two regular tokens"));
    assert!(refused(&|f| f["model"]["merges"][0] = "ab".into()).contains("merge 0, \"ab\" with \"\", is not of two regular tokens"));
    assert!(refused(&|f| f["model"]["merges"][1] = json!(["z", "q"])).contains("merge 1, \"z\" with \"q\", does not make a regular token"));
    // The three tokens without a merge need the setting that makes a piece the token it is.
    assert!(refused(&|f| f["model"]["ignore_merges"] = false.into()).contains("`ignore_merges` is off"));
}

#[test]
fn the_two_tokenizer_files_are_told_apart() {
    assert_eq!(TokTab::from_json(&data("qwen4_mini.json")).unwrap(), tokenizer_json::read(&data("qwen4_mini.json")).unwrap());
    let tekken = std::fs::read(concat!(env!("CARGO_MANIFEST_DIR"), "/../../tests/golden/ttok/tekken_mini.json")).unwrap();
    assert_eq!(TokTab::from_json(&tekken).unwrap(), TokTab::from_tekken_json(&tekken).unwrap());
    for neither in [&b"{}"[..], br#"{"model": {}, "config": {}}"#, b"[]", b""] {
        assert!(TokTab::from_json(neither).unwrap_err().to_string().contains("tokenizer file"));
    }
}

/// The released files, from the Hugging Face cache (CPU only, read-only): the same comparison.
#[test]
fn the_released_tokenizers_encode_as_the_reference_does_if_present() {
    let snapshot = |repo: &str, file: &str| -> Option<PathBuf> {
        let hub = std::env::var_os("HF_HUB_CACHE").map(PathBuf::from).or_else(|| Some(Path::new(&std::env::var_os("HOME")?).join(".cache/huggingface/hub")))?;
        std::fs::read_dir(hub.join(format!("models--{repo}/snapshots"))).ok()?.filter_map(|e| Some(e.ok()?.path().join(file))).find(|p| p.exists())
    };
    let doc = golden();
    // The ids and the bytes of the table (WEIGHT_FORMAT.md §5.3).
    let released = [
        ("muse", "meta-models--Muse-Glimmer-1.5-30B", "tokenizer.json", 202_048, 2_344_060),
        ("qwen4", "Qwen--Qwen4-35B-A3B", "tokenizer-compat/tokenizer.json", 248_077, 2_837_523),
    ];
    for (kind, repo, name, vocab, bytes) in released {
        let Some(path) = snapshot(repo, name) else {
            eprintln!("skipped: no {repo} in the Hugging Face cache");
            continue;
        };
        let file = std::fs::read(&path).unwrap();
        is_the_reference(kind, &file, &doc[kind]);
        let tab = tokenizer_json::read(&file).unwrap();
        assert_eq!((tab.vocab_size(), tab.encoded_len()), (vocab, bytes), "{kind}");
        eprintln!("compared: {}", path.display());
    }
}
