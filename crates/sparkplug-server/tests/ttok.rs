//! T-TOK (SPEC §9.3): "rendered token ids equal `mistral_common`'s for every case".
//!
//! The golden corpus in `tests/golden/ttok/` is written by `generate.py` from `mistral_common`
//! itself (see the README next to it). Each chat case holds a request and either what the
//! reference rendered — the prompt as control tokens and separately encoded texts, and its token
//! ids under two tokenizers — or the exception it raised.
//!
//! Three levels, the first two hermetic:
//!
//! 1. the layout and the rejections ([`MistralV15::render`]) for every case, no tokenizer involved;
//! 2. exact token ids with `tekken_mini.json`, a small tokenizer with the model's split pattern,
//!    control tokens and settings builder, through sparkplug's own `Tekken`;
//! 3. exact token ids with the model's `tekken.json`, which is not part of the repository:
//!    `SPARKPLUG_TEKKEN_JSON` names the file. `SPARKPLUG_TTOK_REQUIRE_MODEL=1` turns its absence
//!    into a failure, which is what gate G-A1 wants.
use std::collections::HashSet;
use std::path::PathBuf;

use serde_json::Value as Json;
use sparkplug_core::tokenizer::Tokenizer;
use sparkplug_format::tekken::Tekken;
use sparkplug_format::toktab::TokTab;
use sparkplug_server::template::pyjson::{self, Value};
use sparkplug_server::template::{ChatRequest, ErrorKind, MistralV15, Rendered, Segment, SettingsBuilder};

const MODEL_TEKKEN: &str = "/path/to/nemochonk-nano/tekken.json";

fn golden(name: &str) -> PathBuf {
    PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/../../tests/golden/ttok")).join(name)
}

fn read(name: &str) -> String {
    let path = golden(name);
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

/// What the reference did with a request.
enum Golden {
    /// Control tokens (`true`) and texts (`false`), in order.
    Rendered {
        segments: Vec<(bool, String)>,
        model: Vec<u32>,
        mini: Vec<u32>,
    },
    Rejected {
        exception: String,
        message: String,
    },
}

struct Case {
    id: String,
    category: String,
    /// Read with the renderer's own JSON reader: numbers and key order as written.
    request: Value,
    golden: Golden,
}

fn ids(v: &Json) -> Vec<u32> {
    v.as_array().expect("a list of token ids").iter().map(|t| u32::try_from(t.as_u64().expect("a token id")).unwrap()).collect()
}

fn chat_cases() -> Vec<Case> {
    let mut cases = Vec::new();
    for line in read("corpus.jsonl").lines() {
        // The expectations are read with serde_json, the request with the reader under test.
        let record: Json = serde_json::from_str(line).expect("corpus.jsonl line");
        let id = record["id"].as_str().expect("id").to_owned();
        let whole = pyjson::parse(line).unwrap_or_else(|e| panic!("{id}: {e}"));
        let request = whole.get("request").unwrap_or_else(|| panic!("{id}: no request")).clone();
        let golden = match record.get("error") {
            Some(error) => Golden::Rejected { exception: error["type"].as_str().unwrap().to_owned(), message: error["message"].as_str().unwrap().to_owned() },
            None => {
                let segments = record["segments"].as_array().expect("segments").iter();
                let segments = segments.map(|s| match (s.get("special"), s.get("text")) {
                    (Some(name), None) => (true, name.as_str().unwrap().to_owned()),
                    (None, Some(text)) => (false, text.as_str().unwrap().to_owned()),
                    _ => panic!("{id}: a segment is either special or text"),
                });
                Golden::Rendered { segments: segments.collect(), model: ids(&record["tokens"]["real"]), mini: ids(&record["tokens"]["mini"]) }
            }
        };
        cases.push(Case { id, category: record["category"].as_str().expect("category").to_owned(), request, golden });
    }
    cases
}

struct TokenizerCase {
    id: String,
    text: String,
    model: Vec<u32>,
    mini: Vec<u32>,
}

fn tokenizer_cases() -> Vec<TokenizerCase> {
    let mut cases = Vec::new();
    for line in read("tokenizer.jsonl").lines() {
        let record: Json = serde_json::from_str(line).expect("tokenizer.jsonl line");
        cases.push(TokenizerCase {
            id: record["id"].as_str().expect("id").to_owned(),
            text: record["text"].as_str().expect("text").to_owned(),
            model: ids(&record["tokens"]["real"]),
            mini: ids(&record["tokens"]["mini"]),
        });
    }
    cases
}

/// The template as the reference renders it for NemoChonk-Nano.
fn template() -> MistralV15 {
    MistralV15::reference(SettingsBuilder::nemochonk())
}

/// The exception classes of `mistral_common` and pydantic, as the renderer's error kinds.
fn kind_of(exception: &str) -> ErrorKind {
    match exception {
        "ValidationError" | "ValueError" => ErrorKind::Malformed,
        "InvalidRequestException" => ErrorKind::InvalidRequest,
        "InvalidMessageStructureException" => ErrorKind::InvalidMessageStructure,
        "InvalidSystemPromptException" => ErrorKind::InvalidSystemPrompt,
        "InvalidAssistantMessageException" => ErrorKind::InvalidAssistantMessage,
        "InvalidToolMessageException" => ErrorKind::InvalidToolMessage,
        "InvalidFunctionCallException" => ErrorKind::InvalidFunctionCall,
        "InvalidToolException" => ErrorKind::InvalidTool,
        "InvalidToolSchemaException" => ErrorKind::InvalidToolSchema,
        other => panic!("exception {other} has no error kind: add it to kind_of"),
    }
}

fn render(case: &Case) -> Result<Rendered, sparkplug_server::template::TemplateError> {
    template().render(&ChatRequest::from_value(&case.request)?)
}

fn layout(rendered: &Rendered) -> Vec<(bool, String)> {
    let pair = |s: &Segment| match s {
        Segment::Special(name) => (true, (*name).to_owned()),
        Segment::Text(text) => (false, text.clone()),
        Segment::Picture(_) => panic!("a picture in a corpus of texts"),
    };
    rendered.segments.iter().map(pair).collect()
}

fn show(segments: &[(bool, String)]) -> String {
    let piece = |(special, s): &(bool, String)| if *special { s.clone() } else { format!("{s:?}") };
    segments.iter().map(piece).collect::<Vec<_>>().join(" ")
}

fn first_difference(got: &[u32], want: &[u32]) -> String {
    let at = got.iter().zip(want).position(|(a, b)| a != b).unwrap_or(got.len().min(want.len()));
    let window = |v: &[u32]| format!("{:?}", &v[at.saturating_sub(3).min(v.len())..(at + 5).min(v.len())]);
    format!("{} ids, expected {}; first difference at {at}: got {} expected {}", got.len(), want.len(), window(got), window(want))
}

fn report(what: &str, checked: usize, failures: &[String]) {
    assert!(checked > 0, "{what}: nothing was checked");
    if !failures.is_empty() {
        let shown = failures.iter().take(25).map(String::as_str).collect::<Vec<_>>().join("\n");
        panic!("{what}: {} of {checked} cases differ from the golden corpus\n{shown}", failures.len());
    }
}

fn load(json: &[u8]) -> Tekken {
    Tekken::from_toktab(TokTab::from_tekken_json(json).expect("a tekken.json")).expect("a usable tokenizer")
}

/// The model's tokenizer, if its file is here.
fn model_tokenizer() -> Option<(PathBuf, Vec<u8>)> {
    let path = PathBuf::from(std::env::var("SPARKPLUG_TEKKEN_JSON").unwrap_or_else(|_| MODEL_TEKKEN.to_owned()));
    match std::fs::read(&path) {
        Ok(bytes) => Some((path, bytes)),
        Err(e) => {
            let required = std::env::var("SPARKPLUG_TTOK_REQUIRE_MODEL").is_ok_and(|v| v == "1");
            assert!(!required, "SPARKPLUG_TTOK_REQUIRE_MODEL=1 but {}: {e}", path.display());
            eprintln!("SKIPPED: {} is not readable ({e}); the token ids of the model's tokenizer were not compared", path.display());
            None
        }
    }
}

/// Renders every case and encodes every tokenizer text, comparing ids with the chosen golden set.
fn compare_ids(tokenizer: &Tekken, which: &str) {
    let pick = |model: &[u32], mini: &[u32]| if which == "model" { model.to_vec() } else { mini.to_vec() };
    let (mut failures, mut checked, mut total) = (Vec::new(), 0, 0);
    for case in chat_cases() {
        let Golden::Rendered { model, mini, .. } = &case.golden else { continue };
        let want = pick(model, mini);
        checked += 1;
        total += want.len();
        match render(&case).and_then(|r| r.tokens(tokenizer)) {
            Ok(got) if got == want => {}
            Ok(got) => failures.push(format!("  {}: {}", case.id, first_difference(&got, &want))),
            Err(e) => failures.push(format!("  {}: not rendered: {e}", case.id)),
        }
    }
    for case in tokenizer_cases() {
        let want = pick(&case.model, &case.mini);
        checked += 1;
        total += want.len();
        let mut got = Vec::new();
        tokenizer.encode(&case.text, &mut got);
        if got != want {
            failures.push(format!("  tokenizer {}: {}", case.id, first_difference(&got, &want)));
        }
    }
    report(&format!("token ids ({which} tokenizer)"), checked, &failures);
    eprintln!("T-TOK {which} tokenizer: {checked} cases, {total} token ids, all equal to mistral_common's");
}

/// CRC-32 (IEEE, as zlib computes it) of token ids written as little-endian `u32`.
fn crc32(ids: &[u32]) -> u32 {
    let mut table = [0u32; 256];
    for (byte, slot) in table.iter_mut().enumerate() {
        *slot = (0..8).fold(byte as u32, |c, _| if c & 1 == 1 { 0xEDB8_8320 ^ (c >> 1) } else { c >> 1 });
    }
    let bytes = ids.iter().flat_map(|id| id.to_le_bytes());
    !bytes.fold(!0u32, |crc, byte| table[((crc ^ u32::from(byte)) & 0xff) as usize] ^ (crc >> 8))
}

/// `long.jsonl`: texts of up to 3 MB given as (string, repetitions) parts, with a digest of the
/// ids `mistral_common` produces. Returns how many texts and token ids were compared.
fn compare_long_texts(tokenizer: &Tekken, which: &str) -> (usize, usize) {
    let (mut failures, mut checked, mut total) = (Vec::new(), 0, 0);
    for line in read("long.jsonl").lines() {
        let record: Json = serde_json::from_str(line).expect("long.jsonl line");
        let id = record["id"].as_str().expect("id");
        let parts = record["parts"].as_array().expect("parts").iter();
        let text: String = parts.map(|part| part[0].as_str().expect("a string").repeat(part[1].as_u64().expect("a count") as usize)).collect();
        assert_eq!(record["bytes"].as_u64(), Some(text.len() as u64), "{id}");
        let mut got = Vec::new();
        tokenizer.encode(&text, &mut got);
        checked += 1;
        total += got.len();
        let Some(tokens) = record.get("tokens") else {
            // The reference cannot encode this text (its regex engine gives up on the run). sparkplug splits it as
            // the pattern says; all that can be checked here is that nothing is lost.
            assert_eq!(record["error"]["type"], "ValueError", "{id}");
            let mut decoder = tokenizer.decode_stream();
            let mut back: String = got.iter().map(|&t| decoder.push(t)).collect();
            back.push_str(&decoder.finish());
            assert!(back == text, "{id}: the ids do not decode to the text");
            continue;
        };
        let want = &tokens[if which == "model" { "real" } else { "mini" }];
        let (head, tail) = (ids(&want["head"]), ids(&want["tail"]));
        let same_ends = got.len() >= head.len() && got[..head.len()] == head[..] && got[got.len() - tail.len()..] == tail[..];
        if want["count"].as_u64() != Some(got.len() as u64) || !same_ends || want["crc32"].as_u64() != Some(u64::from(crc32(&got))) {
            let ends = |v: &[u32]| format!("{:?}…{:?}", &v[..v.len().min(8)], &v[v.len().saturating_sub(8)..]);
            failures.push(format!(
                "  {id}: {} ids {} crc {}, expected {} ids {head:?}…{tail:?} crc {}",
                got.len(),
                ends(&got),
                crc32(&got),
                want["count"],
                want["crc32"]
            ));
        }
    }
    report(&format!("long texts ({which} tokenizer)"), checked, &failures);
    (checked, total)
}

#[test]
fn the_corpus_is_the_one_the_manifest_describes() {
    let manifest: Json = serde_json::from_str(&read("manifest.json")).expect("manifest.json");
    let cases = chat_cases();
    let rejected = cases.iter().filter(|c| matches!(c.golden, Golden::Rejected { .. })).count();
    let counts = &manifest["counts"];
    assert_eq!(counts["chat"].as_u64(), Some(cases.len() as u64));
    assert_eq!(counts["chat_rejected"].as_u64(), Some(rejected as u64));
    assert_eq!(counts["chat_rendered"].as_u64(), Some((cases.len() - rejected) as u64));
    assert_eq!(counts["tokenizer"].as_u64(), Some(tokenizer_cases().len() as u64));
    assert_eq!(manifest["tokenizer_version"], "v15");

    let unique: HashSet<&str> = cases.iter().map(|c| c.id.as_str()).collect();
    assert_eq!(unique.len(), cases.len(), "case ids are unique");
    for case in &cases {
        assert_eq!(case.id.ends_with("-rejected"), matches!(case.golden, Golden::Rejected { .. }), "{}: the id says whether the case is rejected", case.id);
    }
    // What the mission asks the corpus to cover.
    let categories: HashSet<&str> = cases.iter().map(|c| c.category.as_str()).collect();
    for category in
        ["single", "multi", "system", "reasoning", "tools", "toolcall", "toolresult", "toolchoice", "unicode", "prefix", "settings", "parts", "args", "long"]
    {
        assert!(categories.contains(category), "no {category} case");
        assert_eq!(counts["by_category"][category].as_u64(), Some(cases.iter().filter(|c| c.category == category).count() as u64), "{category}");
    }
    assert!(cases.len() >= 400 && rejected >= 50);
}

#[test]
fn the_settings_builder_is_the_models() {
    // `generate.py` refuses to run unless the model's tekken.json carries exactly this builder.
    let manifest = pyjson::parse(&read("manifest.json")).expect("manifest.json");
    assert_eq!(SettingsBuilder::from_value(manifest.get("model_settings_builder")).unwrap(), SettingsBuilder::nemochonk());
    let mini = pyjson::parse(&read("tekken_mini.json")).expect("tekken_mini.json");
    assert_eq!(SettingsBuilder::from_value(mini.get("model_settings_builder")).unwrap(), SettingsBuilder::nemochonk());
}

#[test]
fn layout_and_rejections_equal_mistral_common() {
    let (mut failures, mut checked) = (Vec::new(), 0);
    for case in chat_cases() {
        checked += 1;
        match (&case.golden, render(&case)) {
            (Golden::Rendered { segments, .. }, Ok(rendered)) => {
                let got = layout(&rendered);
                if &got != segments {
                    failures.push(format!("  {}:\n    got      {}\n    expected {}", case.id, show(&got), show(segments)));
                }
            }
            (Golden::Rendered { segments, .. }, Err(e)) => {
                failures.push(format!("  {}: refused ({:?}: {e}) but the reference renders {}", case.id, e.kind, show(segments)))
            }
            (Golden::Rejected { exception, message }, Ok(rendered)) => {
                failures.push(format!("  {}: rendered as {} but the reference raises {exception}: {message}", case.id, show(&layout(&rendered))))
            }
            (Golden::Rejected { exception, message }, Err(e)) => {
                if e.kind != kind_of(exception) {
                    failures.push(format!("  {}: refused as {:?} ({e}) but the reference raises {exception}: {message}", case.id, e.kind));
                }
            }
        }
    }
    report("layout and rejections", checked, &failures);
}

#[test]
fn rendering_does_not_depend_on_how_the_request_was_read() {
    // The same request as text, through `from_json`, renders the same.
    for case in chat_cases() {
        let from_text = ChatRequest::from_json(&pyjson::dumps(&case.request));
        let from_value = ChatRequest::from_value(&case.request);
        match (from_text, from_value) {
            (Ok(a), Ok(b)) => assert_eq!(a, b, "{}", case.id),
            (Err(a), Err(b)) => assert_eq!(a, b, "{}", case.id),
            _ => panic!("{}: from_json and from_value disagree", case.id),
        }
    }
    assert_eq!(ChatRequest::from_json("{\"messages\": [").unwrap_err().kind, ErrorKind::Malformed);
    assert_eq!(ChatRequest::from_json("[]").unwrap_err().kind, ErrorKind::Malformed);
    assert_eq!(ChatRequest::from_json("{}").unwrap_err().kind, ErrorKind::Malformed);
}

#[test]
fn token_ids_equal_mistral_common_with_the_mini_tokenizer() {
    compare_ids(&load(read("tekken_mini.json").as_bytes()), "mini");
}

/// T-TOK at the lengths of M3 item 5: megabytes of text, and the runs on which a tokenizer's cost
/// or its regex engine's limits show.
#[test]
fn long_texts_equal_mistral_common_with_the_mini_tokenizer() {
    assert_eq!(crc32(&[]), 0);
    assert_eq!(crc32(&[0x3332_3130, 0x3736_3534]), 0x2D80_3AF5, "CRC-32 of \"01234567\"");
    let started = std::time::Instant::now();
    let (texts, ids) = compare_long_texts(&load(read("tekken_mini.json").as_bytes()), "mini");
    eprintln!("T-TOK long texts, mini tokenizer: {texts} texts, {ids} token ids, {:.1?}", started.elapsed());
}

#[test]
fn long_texts_equal_mistral_common_with_the_model_tokenizer() {
    let Some((_, bytes)) = model_tokenizer() else { return };
    let model = load(&bytes);
    let started = std::time::Instant::now();
    let (texts, ids) = compare_long_texts(&model, "model");
    eprintln!("T-TOK long texts, model tokenizer: {texts} texts, {ids} token ids, {:.1?}", started.elapsed());
}

#[test]
fn token_ids_equal_mistral_common_with_the_model_tokenizer() {
    let Some((path, bytes)) = model_tokenizer() else { return };
    let manifest: Json = serde_json::from_str(&read("manifest.json")).expect("manifest.json");
    assert_eq!(
        manifest["model_tekken"]["bytes"].as_u64(),
        Some(bytes.len() as u64),
        "{} is not the file the corpus was generated with: regenerate it (tests/golden/ttok/README.md)",
        path.display()
    );
    let model = load(&bytes);
    // The mini tokenizer stands in for the model's only if it splits text and names control tokens the same way.
    let mini = load(read("tekken_mini.json").as_bytes());
    assert_eq!(mini.toktab().pattern, model.toktab().pattern);
    assert_eq!(mini.toktab().specials, model.toktab().specials);
    compare_ids(&model, "model");
}

/// The renderer reads requests with its own JSON reader (Python's number and key-order rules).
/// On the fixtures it must see what serde_json sees.
#[test]
fn the_json_reader_agrees_with_serde_json_on_the_fixtures() {
    // serde_json's default number parser is fast, not exact: it reads 123456789.12345679 as the
    // neighbouring double 123456789.1234568 (its `float_roundtrip` feature is off in this workspace).
    // Python reads the exact one, and so must the renderer, hence its own reader; here a few units
    // in the last place are tolerated.
    fn close(a: f64, b: f64) -> bool {
        a == b || (a - b).abs() <= 4.0 * f64::EPSILON * a.abs().max(b.abs())
    }
    fn same(a: &Value, b: &Json, path: &str) {
        match (a, b) {
            (Value::Null, Json::Null) => {}
            (Value::Bool(x), Json::Bool(y)) => assert_eq!(x, y, "{path}"),
            (Value::Str(x), Json::String(y)) => assert_eq!(x, y, "{path}"),
            (Value::Int(x), Json::Number(y)) => assert!(close(x.parse::<f64>().unwrap(), y.as_f64().unwrap()), "{path}: {x} and {y}"),
            (Value::Float(x), Json::Number(y)) => assert!(close(*x, y.as_f64().unwrap()), "{path}: {x} and {y}"),
            (Value::Array(x), Json::Array(y)) => {
                assert_eq!(x.len(), y.len(), "{path}");
                for (i, (x, y)) in x.iter().zip(y).enumerate() {
                    same(x, y, &format!("{path}[{i}]"));
                }
            }
            (Value::Object(x), Json::Object(y)) => {
                assert_eq!(x.len(), y.len(), "{path}: the fixtures have no duplicate keys");
                for (key, x) in x {
                    same(x, y.get(key).unwrap_or_else(|| panic!("{path}: no key {key:?}")), &format!("{path}.{key}"));
                }
            }
            _ => panic!("{path}: {} here, {b} for serde_json", a.type_name()),
        }
    }
    let mut lines = 0;
    for name in ["corpus.jsonl", "tokenizer.jsonl"] {
        for (at, line) in read(name).lines().enumerate() {
            let ours = pyjson::parse(line).unwrap_or_else(|e| panic!("{name}:{}: {e}", at + 1));
            same(&ours, &serde_json::from_str(line).unwrap(), &format!("{name}:{}", at + 1));
            // Written back and read again, nothing moves.
            assert_eq!(pyjson::parse(&pyjson::dumps(&ours)).unwrap(), ours, "{name}:{}", at + 1);
            lines += 1;
        }
    }
    assert!(lines > 600, "{lines} lines");
}

/// Tool-call arguments are parsed and written back by Python's `json`; `numbers.jsonl` holds what
/// that does to number literals of every shape: shortest digits, the switch to exponent notation,
/// integers of any size, values beyond the range of a double.
#[test]
fn numbers_are_written_as_python_writes_them() {
    let (mut failures, mut checked) = (Vec::new(), 0);
    for line in read("numbers.jsonl").lines() {
        let record: Json = serde_json::from_str(line).expect("numbers.jsonl line");
        let (literal, want) = (record["literal"].as_str().unwrap(), record["dumped"].as_str().unwrap());
        checked += 1;
        match pyjson::parse(literal) {
            Ok(value) => {
                let got = pyjson::dumps(&value);
                let kind = if matches!(value, Value::Int(_)) { "int" } else { "float" };
                if got != want || record["kind"] != kind {
                    failures.push(format!("  {literal}: written as {got} ({kind}), Python writes {want} ({})", record["kind"]));
                }
            }
            Err(e) => failures.push(format!("  {literal}: {e}")),
        }
    }
    report("numbers", checked, &failures);
    assert!(checked > 1500, "{checked} literals");
}
