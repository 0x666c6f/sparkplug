//! `sparkplug export-taps`: what a 3-tap EAGLE-3 drafter is trained on (ADR-013 §2.1), in SPK3TAPS shards. The model and
//! the whole input are checked before a backend is made; then the engine reads sequence after sequence on a backend
//! that hands out its taps ([`trunk`]).
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

use serde_json::Value;
use sparkplug_core::telemetry::MemInfo;
use sparkplug_core::tokenizer::Tokenizer;
use sparkplug_core::weights::{MetaKind, WeightStore};
use sparkplug_eagle3::{capture_sequence, RotatingTapShardWriter, TapConfig, TapPrefillProvider, TapShardHeader};
use sparkplug_format::reader::{MmapStore, OpenOptions};
use sparkplug_format::Tekken;

use crate::cli::ExportTapsArgs;
use crate::fail::{print, say, Fail, Result, DEVICE_FAULT, INVALID_ARTIFACT, IO, OK};
use crate::files;
use crate::memory;
use crate::model::{self, Loaded, ParityHandle, PoolArgs};

mod streams;
mod trunk;

use trunk::Trunk;

pub fn run(args: ExportTapsArgs) -> Result<u8> {
    let shards = export_with(&args, &PoolArgs::single())?;
    let (mut sequences, mut tokens) = (0, 0);
    for (i, header) in shards.iter().enumerate() {
        print(format_args!("shard_{i:06}.spk3taps  {} sequences  {} tokens\n", header.num_sequences, header.total_tokens))?;
        sequences += header.num_sequences;
        tokens += header.total_tokens;
    }
    print(format_args!("{} shards  {sequences} sequences  {tokens} tokens  in {}\n", shards.len(), args.output.display()))?;
    Ok(OK)
}

/// The command, with the engine of `pool`: everything that can be wrong with the model, the input and the output is
/// said before the weights are loaded.
fn export_with(args: &ExportTapsArgs, pool: &PoolArgs) -> Result<Vec<TapShardHeader>> {
    let (config, eps, sequences) = checked(args)?;
    model::check_trace(&args.engine, [("--model", Some(args.model.as_path())), ("--input", Some(args.input.as_path()))])?;
    let made = place_for_shards(&args.output)?;
    let unmade = |f| {
        if made {
            let _ = std::fs::remove_dir(&args.output);
        }
        f
    };
    // `checked` has seen that the third tap is the last layer.
    let streams = streams::place(args, args.taps[2]).map_err(unmade)?;
    let written = open(args, pool, streams).and_then(|(mut loaded, mut trunk)| {
        let shards = export(args, sequences, config, eps, &mut trunk, &mut || compared(&loaded.parity));
        // The engine goes before its record is closed.
        drop(trunk);
        // What `--backend shadow` compared, whether it ended the export or not.
        if let Some(parity) = compared(&loaded.parity) {
            parity.say();
        }
        loaded.finish_trace()?;
        shards
    });
    if written.is_err() && made {
        // Only if nothing is in it: a shard that was finished stays.
        let _ = std::fs::remove_dir(&args.output);
    }
    written
}

/// A sequence of the input, with the line it is on.
type Sequence = (usize, Vec<u32>);

/// What `--backend shadow` has compared so far, as an export judges it. The shadow backend counts a comparison that is
/// out of tolerance and goes on with the device's result, so an export that does not look here writes that result into
/// a shard and ends with 0.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct Parity {
    /// Launches that the shadow backend has seen.
    pub launches: u64,
    /// Comparisons out of tolerance, and the first of them in words.
    pub failed: u64,
    pub failures: Vec<String>,
    /// Kernel families that the device does not run: what they wrote is the reference backend's.
    pub reference_only: Vec<&'static str>,
    /// The table of `bench --suite parity`.
    pub table: String,
}

impl Parity {
    /// Refuses what the device computed out of tolerance, and what it did not compute at all.
    fn held(&self) -> Result<()> {
        self.verdict("these are no taps of the device")
    }

    /// [`Parity::held`] for any command: `so` is what follows from a kernel family that the device does not run.
    pub(crate) fn verdict(&self, so: &str) -> Result<()> {
        if self.failed > 0 {
            let first = self.failures.first().map_or_else(String::new, |f| format!(", the first: {f}"));
            return Err(Fail::new(DEVICE_FAULT, format!("kernel parity: {} comparisons out of tolerance{first}", self.failed)));
        }
        if !self.reference_only.is_empty() {
            let families = self.reference_only.join(", ");
            return Err(Fail::new(DEVICE_FAULT, format!("kernel parity: the device does not run {families}, so {so}")));
        }
        Ok(())
    }

    /// The table and the verdict, on stderr: stdout has what the command was asked for.
    pub(crate) fn say(&self) {
        say(self.table.trim_end());
        self.failures.iter().for_each(|f| say(format_args!("FAIL {f}")));
        say(format_args!(
            "kernel parity (CUDA_KERNELS.md §6.1): {} · {} launches · {} comparisons out of tolerance · families on the reference only: {:?}",
            if self.held().is_ok() { "PASS" } else { "FAIL" },
            self.launches,
            self.failed,
            self.reference_only
        ));
    }
}

/// The report of the shadow backend that the engine runs on, and `None` on every other backend.
#[cfg(feature = "cuda")]
pub(crate) fn compared(shadow: &Option<ParityHandle>) -> Option<Parity> {
    let report = shadow.as_ref()?.snapshot();
    Some(Parity {
        launches: report.families.values().map(|f| f.launches).sum(),
        failed: report.failed,
        reference_only: report.reference_only(),
        table: report.table(),
        failures: report.failures,
    })
}

/// A build without the kernels has no shadow backend.
#[cfg(not(feature = "cuda"))]
pub(crate) fn compared(_: &Option<ParityHandle>) -> Option<Parity> {
    None
}

/// What the artifact and the input say without a backend: the layout of the shards, the epsilon of the model's norms,
/// and the sequences that are asked for.
fn checked(args: &ExportTapsArgs) -> Result<(TapConfig, f32, Vec<Sequence>)> {
    let id = model::declared_arch(&args.model)?;
    if id.is_dense() || id.is_qwen4() {
        return Err(Fail::usage(format!("--model {}: {} has no taps; the drafter that is trained on them is the hybrid's", args.model.display(), id.name())));
    }
    // The index and the inventory, without paging the weights in or starting a device.
    let (store, _) = MmapStore::prepare(&args.model, &OpenOptions::default())?;
    let arch = sparkplug_models::arch_from_store(&store, &Default::default())?;
    let dims = &arch.dims;
    if usize::from(args.taps[2]) + 1 != arch.blocks.len() {
        return Err(Fail::usage(format!("--taps must end at the final trunk layer ({})", arch.blocks.len() - 1)));
    }
    if dims.d_model == 0 || dims.vocab == 0 || !dims.eps.is_finite() || dims.eps <= 0.0 {
        return Err(Fail::new(INVALID_ARTIFACT, "invalid teacher dimensions or norm_eps"));
    }
    // As the engine will have it, which keeps room for one token of an answer.
    let (.., max_context) = model::architecture(&store, &args.engine, 0)?;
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
        max_tokens: max_context.saturating_sub(1),
        tokenizer: tokenizer.as_ref().map(|t| t as &dyn Tokenizer),
    };
    let input = File::open(&args.input).map_err(|e| Fail::new(IO, format!("--input {}: {e}", args.input.display())))?;
    Ok((teacher.config, dims.eps, teacher.read(BufReader::new(input), args.max_sequences.map(|n| n.get()))?))
}

struct Teacher<'a> {
    config: TapConfig,
    /// The tokens of a sequence at most.
    max_tokens: u32,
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
        if ids.is_empty() || ids.len() > self.max_tokens as usize {
            return Err(format!("expected 1 to {} tokens, got {}", self.max_tokens, ids.len()));
        }
        if let Some(id) = ids.iter().find(|&&id| id >= self.config.vocab_size) {
            return Err(format!("token ID {id} outside vocabulary of {}", self.config.vocab_size));
        }
        Ok(ids)
    }

    /// The first `most` sequences of the input, or all of them. A line that is wrong is named, and so is an input
    /// without a sequence.
    fn read(&self, input: impl BufRead, most: Option<usize>) -> Result<Vec<Sequence>> {
        let mut sequences = Vec::new();
        for (index, line) in input.lines().enumerate() {
            if most.is_some_and(|n| sequences.len() == n) {
                break;
            }
            let number = index + 1;
            let line = line.map_err(|e| Fail::new(IO, format!("--input line {number}: {e}")))?;
            if line.trim().is_empty() {
                continue;
            }
            sequences.push((number, self.parse(&line).map_err(|e| Fail::usage(format!("--input line {number}: {e}")))?));
        }
        if sequences.is_empty() {
            return Err(Fail::usage("--input has no sequences"));
        }
        Ok(sequences)
    }
}

/// Makes sure of the directory for the shards before the minutes that the weights take: it is there or made now (and
/// that is what is returned), and holds no shard yet. A shard is never replaced, and a number that is taken would
/// end the export when it gets there.
fn place_for_shards(dir: &Path) -> Result<bool> {
    let unusable = |e: std::io::Error| Fail::new(IO, format!("--output {}: {e}", dir.display()));
    if dir.exists() && !dir.is_dir() {
        return Err(Fail::usage("--output must be a directory"));
    }
    let made = !dir.exists();
    std::fs::create_dir_all(dir).map_err(unusable)?;
    let mut first = None;
    for entry in std::fs::read_dir(dir).map_err(unusable)? {
        let name = entry.map_err(unusable)?.file_name().to_string_lossy().into_owned();
        if name.starts_with("shard_") && name.ends_with(".spk3taps") && first.as_ref().is_none_or(|first| name < *first) {
            first = Some(name);
        }
    }
    if let Some(name) = first {
        return Err(Fail::new(IO, format!("--output {}: {name} already exists, and no shard is replaced", dir.display())));
    }
    // Whether a file can be made there is known now, too.
    files::writable(&dir.join("shard_000000.spk3taps")).map_err(unusable)?;
    Ok(made)
}

/// The engine that the flags ask for, on a backend that captures the taps of `args`.
fn open(args: &ExportTapsArgs, pool: &PoolArgs, mut streams: Option<streams::Files>) -> Result<(Loaded, Trunk)> {
    let reserve = memory::reserve(None, MemInfo::read().map_or(0, |machine| machine.total));
    let mut taps = None;
    let mut loaded = model::open_with(&args.model, &args.engine, pool, &mut |plan| memory::check(plan, reserve), &mut |backend, store| {
        let (backend, handle) = trunk::tap(backend, store, args.taps, streams.take())?;
        taps = Some(handle);
        Ok(Box::new(backend))
    })?;
    loaded.ready(0.0);
    let trunk = Trunk::new(loaded.engine.clone(), taps.expect("an engine is opened on its backend"));
    Ok((loaded, trunk))
}

/// Writes the shards of `sequences` as `provider` reads them. The rotating writer makes a file only for a sequence that
/// was captured whole, and publishes it when it is full: what a failure leaves are finished shards.
///
/// `parity` is what a shadow backend has compared up to now. It is asked after every sequence, before the sequence is
/// written: one with a launch out of tolerance ends the export as a capture that fails does, and is in no shard.
fn export(
    args: &ExportTapsArgs,
    sequences: Vec<Sequence>,
    config: TapConfig,
    eps: f32,
    provider: &mut dyn TapPrefillProvider,
    parity: &mut dyn FnMut() -> Option<Parity>,
) -> Result<Vec<TapShardHeader>> {
    let output_error = |e| Fail::new(IO, format!("--output {}: {e}", args.output.display()));
    let mut writer = RotatingTapShardWriter::new(&args.output, config, args.shard_tokens.get()).map_err(output_error)?;
    let (all, mut tokens) = (sequences.len(), 0);
    for (done, (number, ids)) in sequences.into_iter().enumerate() {
        tokens += ids.len();
        let seq = capture_sequence(provider, ids, config, eps).map_err(|e| Fail::new(DEVICE_FAULT, format!("prefill at line {number}: {e}")))?;
        if let Some(parity) = parity() {
            parity.held().map_err(|f| Fail::new(f.code, format!("prefill at line {number}: {}", f.message)))?;
        }
        writer.write_sequence(&seq).map_err(output_error)?;
        tracing::debug!(sequence = done + 1, of = all, tokens, "captured");
    }
    writer.finish().map_err(output_error)
}

#[cfg(test)]
mod tests;
