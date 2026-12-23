//! `sparkplug export-taps`. Model inspection and JSONL validation need no backend.
use std::fs::File;
use std::io::{BufRead, BufReader};

use serde_json::Value;
use sparkplug_core::tokenizer::Tokenizer;
use sparkplug_core::weights::{MetaKind, WeightStore};
use sparkplug_eagle3::{capture_sequence, RotatingTapShardWriter, TapConfig, TapPrefillProvider, TapShardHeader};
use sparkplug_format::reader::{MmapStore, OpenOptions};
use sparkplug_format::Tekken;

use crate::cli::ExportTapsArgs;
use crate::fail::{print, Fail, Result, DEVICE_FAULT, DEVICE_UNSUPPORTED, INVALID_ARTIFACT, IO, OK};

pub fn run(args: ExportTapsArgs) -> Result<u8> {
    // Attach the GPU provider here when the trunk exposes its prefill captures.
    let shards = run_with_provider(&args, None)?;
    for (i, header) in shards.iter().enumerate() {
        print(format_args!("shard_{i:06}.spk3taps  {} sequences  {} tokens\n", header.num_sequences, header.total_tokens))?;
    }
    Ok(OK)
}

fn run_with_provider(args: &ExportTapsArgs, provider: Option<&mut dyn TapPrefillProvider>) -> Result<Vec<TapShardHeader>> {
    // Check the index and inventory without paging the weights in or starting a device.
    let (store, _) = MmapStore::prepare(&args.model, &OpenOptions::default())?;
    let arch = sparkplug_models::arch_from_store(&store, &Default::default())?;
    let dims = &arch.dims;
    if usize::from(args.taps[2]) + 1 != arch.blocks.len() {
        return Err(Fail::usage(format!("--taps must end at the final trunk layer ({})", arch.blocks.len() - 1)));
    }
    if dims.d_model == 0 || dims.vocab == 0 || !dims.eps.is_finite() || dims.eps <= 0.0 {
        return Err(Fail::new(INVALID_ARTIFACT, "invalid teacher dimensions or norm_eps"));
    }
    let tokenizer = store.metadata(MetaKind::TokTab).map(|_| Tekken::from_store(&store)).transpose()?;
    let teacher = Teacher {
        config: TapConfig {
            layers: args.taps,
            hidden_size: dims.d_model,
            top_k: args.top_k.get().min(dims.vocab as usize) as u32,
            vocab_size: dims.vocab,
            unit_rms: !args.raw_taps,
            logit_dtype: args.logit_dtype,
        },
        eps: dims.eps,
        max_context: dims.max_context,
        tokenizer: tokenizer.as_ref().map(|t| t as &dyn Tokenizer),
    };
    let input = File::open(&args.input).map_err(|e| Fail::new(IO, format!("--input {}: {e}", args.input.display())))?;
    export(args, BufReader::new(input), teacher, provider)
}

struct Teacher<'a> {
    config: TapConfig,
    eps: f32,
    max_context: u32,
    tokenizer: Option<&'a dyn Tokenizer>,
}

impl Teacher<'_> {
    fn parse(&self, line: &str) -> std::result::Result<Vec<u32>, String> {
        let mut value: Value = serde_json::from_str(line).map_err(|e| format!("invalid JSON: {e}"))?;
        let mut fields = ["token_ids", "tokens", "prompt", "text"].into_iter().filter(|key| value.get(key).is_some());
        let (Some(key), None) = (fields.next(), fields.next()) else {
            return Err("expected exactly one of token_ids, tokens, prompt or text".into());
        };
        let data = value[key].take();
        let ids = match key {
            "token_ids" | "tokens" => serde_json::from_value::<Vec<u32>>(data).map_err(|e| format!("{key} must be an array of u32 IDs: {e}"))?,
            _ => {
                let text = data.as_str().ok_or_else(|| format!("{key} must be a string"))?;
                let tokenizer = self.tokenizer.ok_or("no tokenizer loaded for prompt/text, supply token_ids or tokens instead")?;
                crate::chat::raw(tokenizer, text)
            }
        };
        if ids.is_empty() || ids.len() > self.max_context as usize {
            return Err(format!("expected 1 to {} tokens, got {}", self.max_context, ids.len()));
        }
        if let Some(id) = ids.iter().find(|&&id| id >= self.config.vocab_size) {
            return Err(format!("token ID {id} outside vocabulary of {}", self.config.vocab_size));
        }
        Ok(ids)
    }
}

/// With no provider, validate the entire requested input before reporting the missing hook.
/// The rotating writer creates its first file only after a successful capture.
fn export(args: &ExportTapsArgs, input: impl BufRead, teacher: Teacher<'_>, mut provider: Option<&mut dyn TapPrefillProvider>) -> Result<Vec<TapShardHeader>> {
    if args.output.exists() && !args.output.is_dir() {
        return Err(Fail::usage("--output must be a directory"));
    }
    let output_error = |e| Fail::new(IO, format!("--output {}: {e}", args.output.display()));
    let mut writer = RotatingTapShardWriter::new(&args.output, teacher.config, args.shard_tokens.get()).map_err(output_error)?;
    let mut sequences = 0;
    for (index, line) in input.lines().enumerate() {
        let number = index + 1;
        let line = line.map_err(|e| Fail::new(IO, format!("--input line {number}: {e}")))?;
        if line.trim().is_empty() {
            continue;
        }
        let ids = teacher.parse(&line).map_err(|e| Fail::usage(format!("--input line {number}: {e}")))?;
        if let Some(p) = provider.as_deref_mut() {
            let seq = capture_sequence(p, ids, teacher.config, teacher.eps).map_err(|e| Fail::new(DEVICE_FAULT, format!("prefill at line {number}: {e}")))?;
            writer.write_sequence(&seq).map_err(output_error)?;
        }
        sequences += 1;
        if args.max_sequences.is_some_and(|n| sequences == n.get()) {
            break;
        }
    }
    if sequences == 0 {
        return Err(Fail::usage("--input has no sequences"));
    }
    if provider.is_none() {
        return Err(Fail::new(
            DEVICE_UNSUPPORTED,
            format!(
                "model and input validated ({sequences} records). The GPU prefill tap capture hook is not yet attached. \
             Use a build with a TapPrefillProvider for the hybrid trunk (ADR-013 §8.4)."
            ),
        ));
    }
    writer.finish().map_err(output_error)
}

#[cfg(test)]
mod tests;
