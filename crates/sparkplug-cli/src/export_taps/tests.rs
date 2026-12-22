use std::{fs, io};

use clap::Parser;
use sparkplug_core::numerics::{f32_to_bf16, f32_to_f16};
use sparkplug_core::{ArchId, ByteTokenizer};
use sparkplug_eagle3::{fixture, LogitDtype, TapRowSink, TapShardReader};

use super::*;
use crate::cli::{Cli, Command};
use crate::fail::USAGE;

fn parse(extra: &[&str]) -> std::result::Result<ExportTapsArgs, clap::Error> {
    let base = ["sparkplug", "export-taps", "--model", "model.splug", "--input", "input.jsonl", "--output", "out"];
    let Command::ExportTaps(args) = Cli::try_parse_from(base.iter().chain(extra))?.command else { unreachable!() };
    Ok(args)
}

#[test]
fn defaults_and_overrides() {
    let args = parse(&[]).unwrap();
    assert_eq!((args.top_k.get(), args.shard_tokens.get()), (64, 262144));
    assert_eq!(args.taps, [2, 20, 39]);
    assert_eq!(args.logit_dtype, LogitDtype::Bf16);
    assert!(!args.raw_taps && args.max_sequences.is_none());

    let args = parse(&["--top-k", "3", "--shard-tokens", "10", "--taps", "0,2,4", "--logit-dtype", "f16", "--raw-taps", "--max-sequences", "2"]).unwrap();
    assert_eq!((args.top_k.get(), args.shard_tokens.get()), (3, 10));
    assert_eq!(args.taps, [0, 2, 4]);
    assert_eq!(args.logit_dtype, LogitDtype::F16);
    assert!(args.raw_taps);
    assert_eq!(args.max_sequences.unwrap().get(), 2);
}

#[test]
fn invalid_options_fail_during_parsing() {
    assert!(Cli::try_parse_from(["sparkplug", "export-taps"]).is_err());
    for flags in [
        ["--top-k", "0"],
        ["--shard-tokens", "0"],
        ["--max-sequences", "0"],
        ["--logit-dtype", "f32"],
        ["--taps", "2,20"],
        ["--taps", "1,2,3,4"],
        ["--taps", "a,2,3"],
        ["--taps", "2,2,3"],
        ["--taps", "3,2,4"],
        ["--taps", "1,2,65536"],
    ] {
        assert!(parse(&flags).is_err(), "{flags:?}");
    }
}

#[test]
fn jsonl_fields_types_bounds_and_tokenizer() {
    let mut teacher = Teacher {
        config: TapConfig { layers: [1, 3, 5], hidden_size: 2, top_k: 2, vocab_size: 256, unit_rms: true, logit_dtype: LogitDtype::Bf16 },
        eps: 1e-5,
        max_context: 3,
        tokenizer: None,
    };
    for field in ["token_ids", "tokens"] {
        assert_eq!(teacher.parse(&format!(r#"{{"{field}":[0,1,255]}}"#)).unwrap(), [0, 1, 255]);
    }
    for bad in [
        "{",
        "null",
        "[]",
        "{}",
        r#"{"tokens":[]}"#,
        r#"{"tokens":[-1]}"#,
        r#"{"tokens":[256]}"#,
        r#"{"tokens":[1,2,3,4]}"#,
        r#"{"token_ids":[1.2]}"#,
        r#"{"tokens":[4294967296]}"#,
        r#"{"text":1}"#,
        r#"{"tokens":[1],"prompt":"a"}"#,
    ] {
        assert!(teacher.parse(bad).is_err(), "{bad}");
    }
    assert!(teacher.parse(r#"{"text":"a"}"#).unwrap_err().contains("no tokenizer"));
    let tok = ByteTokenizer::default();
    teacher.tokenizer = Some(&tok);
    for line in [r#"{"text":"hi"}"#, r#"{"prompt":"hi"}"#] {
        assert_eq!(teacher.parse(line).unwrap(), crate::chat::raw(&tok, "hi"));
    }
}

struct Mock;

impl TapPrefillProvider for Mock {
    fn prefill(&mut self, tokens: &[u32], layers: [u16; 3], emit: &mut TapRowSink<'_>) -> io::Result<()> {
        let arch = fixture::tiny();
        assert_eq!(layers, arch.taps);
        let taps: Vec<_> = [2.0, -3.0, 4.0].into_iter().flat_map(|x| vec![f32_to_bf16(x); arch.d_model]).collect();
        for &id in tokens {
            let mut scores = vec![-5.0; arch.vocab];
            scores[id as usize] = 2.5;
            emit(&taps, &scores)?;
        }
        Ok(())
    }
}

#[test]
fn model_and_input_are_checked_before_the_hook_and_mock_exports_every_row() {
    let dir = tempfile::tempdir().unwrap();
    let mut args = parse(&["--taps", "1,3,5", "--top-k", "2", "--shard-tokens", "3", "--logit-dtype", "f16"]).unwrap();
    args.model = dir.path().join("model.splug");
    args.input = dir.path().join("input.jsonl");
    args.output = dir.path().join("out");
    let arch = fixture::tiny();
    fs::write(&args.model, b"broken").unwrap();
    assert_eq!(run_with_provider(&args, None).unwrap_err().code, INVALID_ARTIFACT);
    fs::write(&args.model, fixture::base_artifact(&arch, ArchId::TINY_FIXTURE, 1)).unwrap();
    args.taps = [1, 3, 6];
    assert!(run_with_provider(&args, None).unwrap_err().message.contains("final trunk layer"));
    args.taps = arch.taps;
    fs::write(&args.input, "\n   \n").unwrap();
    assert_eq!(run_with_provider(&args, None).unwrap_err().code, USAGE);
    fs::write(&args.input, "{\"prompt\":\"hi\"}\n\n{bad").unwrap();
    let fail = run_with_provider(&args, None).unwrap_err();
    assert!(fail.message.contains("line 3") && fail.message.contains("invalid JSON"), "{fail:?}");
    fs::write(&args.input, "{\"tokens\":[1,2]}\n \n{\"token_ids\":[3]}\n{\"tokens\":[4,5]}\n{bad").unwrap();
    args.max_sequences = std::num::NonZeroUsize::new(3);
    let fail = run_with_provider(&args, None).unwrap_err();
    assert_eq!(fail.code, DEVICE_UNSUPPORTED);
    assert!(fail.message.contains("GPU prefill tap capture hook"));
    assert!(!args.output.exists());

    for raw in [false, true] {
        args.raw_taps = raw;
        args.output = dir.path().join(if raw { "raw" } else { "normalized" });
        let shards = run_with_provider(&args, Some(&mut Mock)).unwrap();
        assert_eq!(shards.len(), 2);
        let vectors = if raw { [2.0, -3.0, 4.0] } else { [1.0, -1.0, 1.0] };
        let row: Vec<_> = vectors.into_iter().flat_map(|v| vec![f32_to_bf16(v); arch.d_model]).collect();
        for (i, records) in [vec![vec![1, 2], vec![3]], vec![vec![4, 5]]].into_iter().enumerate() {
            let mut reader = TapShardReader::open(args.output.join(format!("shard_{i:06}.spk3taps"))).unwrap();
            assert_eq!(reader.header(), &shards[i]);
            assert_eq!(reader.header().config.unit_rms, !raw);
            assert_eq!(reader.header().config.logit_dtype, LogitDtype::F16);
            for ids in records {
                let seq = reader.read_sequence().unwrap().unwrap();
                assert_eq!(seq.token_ids, ids);
                assert_eq!(seq.taps, row.repeat(ids.len()));
                assert_eq!(seq.top_k_ids, ids.iter().flat_map(|&id| [id, 0]).collect::<Vec<_>>());
                assert_eq!(seq.top_k_logits, [2.5, -5.0].map(f32_to_f16).repeat(ids.len()));
            }
            assert!(reader.read_sequence().unwrap().is_none());
        }
    }
}
