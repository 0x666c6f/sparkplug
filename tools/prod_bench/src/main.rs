//! `prod-bench`: the command line of the harness (tools/prod_bench/README.md).
//!
//! Exit codes: 0 success; 1 a run failed (server unreachable, a request failed, a file could not
//! be written); 2 usage; with `--gate`, 8 when a judged gate failed and 4 when a gate of what ran
//! could not be judged (and none failed). `diff --gate`: 8 when something got worse, 4 when nothing
//! did but not everything could be compared. `matrix` says the same of its reference, without a flag:
//! it is what the command is for. So does `load` of its limits: 8 when no rate it tried keeps them.
//!
//! A run is hours of a server's time, so what it measured outlives what goes wrong with it: a file that
//! could not be written makes the exit code 1, and the other files, the report on stdout and the gates
//! are there all the same.
use std::io::{ErrorKind, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Duration;

use clap::builder::RangedU64ValueParser;
use clap::{Args, Parser, Subcommand, ValueEnum};
use serde_json::{json, Map, Value};

use prod_bench::decode::{self, DecodeConfig, ExpectTokens, PromptSet, Sweep};
use prod_bench::diff::{self, Diff};
use prod_bench::gsm8k::{self, GsmConfig};
use prod_bench::http::Endpoint;
use prod_bench::k::K;
use prod_bench::load::{self, Limits, LoadConfig, Mix};
use prod_bench::long::{self, LongConfig};
use prod_bench::matrix;
use prod_bench::mock::{Flavor, MockConfig, MockServer};
use prod_bench::needle::{self, NeedleConfig};
use prod_bench::openai::{self, Target};
use prod_bench::prompts;
use prod_bench::real_bench::{self, RealBenchConfig};
use prod_bench::report::{self, Control, Gate, Run, Verdict};

mod matrix_paths;

const FAILURE: u8 = 1;
const USAGE: u8 = 2;
const NOT_JUDGED: u8 = 4;
const GATE_FAILED: u8 = 8;

/// A count of which there has to be one: none of it would measure nothing, or wait for ever.
fn at_least_1<T: TryFrom<u64>>() -> RangedU64ValueParser<T> {
    RangedU64ValueParser::new().range(1..)
}

#[derive(Parser)]
#[command(
    name = "prod-bench",
    version = concat!(env!("CARGO_PKG_VERSION"), " (git ", env!("PROD_BENCH_GIT_SHA"), ")"),
    about = "Apples-to-apples benchmark and quality gates for OpenAI-compatible servers (sparkplug serve, vLLM), by the protocol of the baseline study (vLLM fork at commit f3884eb)"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Decode throughput: c1/c4/c8 on the cached 5,633-token bench prompt, 256 tokens, ignore_eos (gates G-D1, G-D2);
    /// with --prompts suite, c4/c8/c16 on a prompt of its own for each stream (gates G-B4, G-B8, G-B16, G-I1);
    /// with --prompts kinds, one stream on each of five kinds of text.
    Decode(DecodeArgs),
    /// c1, c2, c4, c8 and c16 at K = 0, 1, 2 (and auto), held against the result kept in the repository. Exits 8 if anything
    /// got slower, twice in a row, or otherwise worse; 4 if something could not be compared.
    Matrix(MatrixArgs),
    /// Check matrix reference coverage offline, without measuring any setting.
    MatrixCoverage(MatrixCoverageArgs),
    /// GSM8K-300 as the baseline's harness ran it, paired against a baseline's per-item rows (gate G-Q1).
    Gsm8k(Gsm8kArgs),
    /// Needle at 32K: depths 0.1, 0.5 and 0.9 (gate G-A2).
    Needle(NeedleArgs),
    /// Needle and decode at 131,072, 524,288 or 1,048,576 tokens (G-L128, G-L512, G-L1024).
    Long(LongArgs),
    /// Requests that arrive at random, so many a second, whether the server keeps up or not: TTFT, time between tokens, what
    /// was served and what was refused. With two limits, the highest rate that keeps them; exits 8 if none does.
    Load(LoadArgs),
    /// spark-real-bench, 30 tasks run by its own harness, against three runs of the baseline (gate G-Q2).
    RealBench(RealBenchArgs),
    /// Decode, a batch sweep, Needle and GSM8K in sequence, every result and a report in one directory.
    Suite(SuiteArgs),
    /// Render saved results as Markdown and judge their gates.
    Report(ReportArgs),
    /// Compare a candidate's results with a control's measured the same way.
    Compare(CompareArgs),
    /// What got worse between two results of a server: before and after a change.
    Diff(DiffArgs),
    /// Print a protocol prompt (the bench prompt by default).
    Prompt(PromptArgs),
    /// Serve the CPU-only mock server (dry runs of the harness; no model, no GPU).
    MockServe(MockArgs),
}

#[derive(Args, Clone)]
struct TargetArgs {
    /// Base URL of the OpenAI-compatible server, e.g. http://127.0.0.1:8000 (plain HTTP).
    #[arg(long, env = "PROD_BENCH_URL")]
    url: String,
    /// The model to request; by default the first one /v1/models lists.
    #[arg(long)]
    model: Option<String>,
    /// Bearer token, if the server wants one (never written to a report).
    #[arg(long, env = "PROD_BENCH_API_KEY", hide_env_values = true)]
    api_key: Option<String>,
    /// This side's name in reports; by default <server>-<model>.
    #[arg(long)]
    label: Option<String>,
    /// Seconds a request may stay silent before it fails.
    #[arg(long, default_value_t = 900, value_name = "SECS", value_parser = at_least_1::<u64>())]
    request_timeout: u64,
    /// A JSON object added to every request body, e.g. '{"top_p":1.0,"min_p":0.005}'. It cannot name a field the
    /// protocol sets, and the gates are not judged with fields that change what they measure.
    #[arg(long, value_name = "JSON")]
    extra_body: Option<String>,
}

#[derive(Clone, Copy, ValueEnum)]
enum PromptsArg {
    /// Every stream sends the bench prompt (or --prompt-file).
    Same,
    /// Stream i sends suite prompt i, one of 16: the study's sweep up to c8, and the gates of a batch.
    Suite,
    /// One stream, on each of five kinds of text: a whole-file edit, JSON, a quoted answer, new prose, new code.
    Kinds,
}

/// What the passes of `decode` and of `matrix` have in common.
#[derive(Args, Clone)]
struct PassOpts {
    /// Concurrencies to measure. Default: 1,4,8; with --prompts suite 4,8,16; in the matrix 1,2,4,8,16.
    #[arg(long, value_delimiter = ',', value_name = "LIST")]
    concurrency: Option<Vec<usize>>,
    /// K, the drafts a step may verify, each measured in every setting: 0, 1, 2, or auto for the engine's own choice.
    /// sparkplug only. Default: what the server runs a request at that names none; in the matrix 0,1,2, and auto where
    /// the engine chooses.
    #[arg(long, value_delimiter = ',', value_name = "LIST")]
    k: Vec<K>,
    /// Discarded passes per setting before the measured ones (they fill the prefix cache).
    #[arg(long, default_value_t = 1)]
    warmup_passes: usize,
    /// Measured passes per setting.
    #[arg(long, default_value_t = 5)]
    warm_passes: usize,
    /// One seed per warm pass, in order; the warm-up passes use the first.
    #[arg(long, value_delimiter = ',', default_value = "42,43,44,45,46", value_name = "LIST")]
    seeds: Vec<u64>,
    #[arg(long, default_value_t = 256)]
    max_tokens: u64,
    /// Leave `ignore_eos` out of the requests (for a server that rejects unknown fields).
    #[arg(long)]
    no_ignore_eos: bool,
    /// Do not scrape /metrics around each pass (no MTP acceptance, no mode tag).
    #[arg(long)]
    no_metrics: bool,
}

#[derive(Args, Clone)]
struct DecodeOpts {
    #[command(flatten)]
    passes: PassOpts,
    /// Temperatures to measure (the study reports 0.6 next to the gated 0).
    #[arg(long, value_delimiter = ',', default_value = "0", value_name = "LIST")]
    temperatures: Vec<f64>,
    /// Which prompt each stream sends.
    #[arg(long, value_enum, default_value = "same")]
    prompts: PromptsArg,
    /// A prompt file instead of the bench prompt (with --prompts same).
    #[arg(long, value_name = "FILE")]
    prompt_file: Option<PathBuf>,
    /// usage.prompt_tokens every stream must report; 0 turns the check off. Default: what its built-in prompt counts as
    /// (the bench prompt: 5633).
    #[arg(long, value_name = "N")]
    expect_prompt_tokens: Option<u64>,
}

#[derive(Args)]
struct Outputs {
    /// Write the result as JSON.
    #[arg(long, value_name = "FILE.json")]
    out: Option<PathBuf>,
    /// Write the result as Markdown.
    #[arg(long, value_name = "FILE.md")]
    out_md: Option<PathBuf>,
    /// Exit 8 if a gate fails, 4 if a gate cannot be judged.
    #[arg(long)]
    gate: bool,
}

#[derive(Args)]
struct DecodeArgs {
    #[command(flatten)]
    target: TargetArgs,
    #[command(flatten)]
    opts: DecodeOpts,
    #[command(flatten)]
    outputs: Outputs,
}

#[derive(Args)]
struct MatrixArgs {
    #[command(flatten)]
    target: TargetArgs,
    #[command(flatten)]
    passes: PassOpts,
    /// The result to hold it against, instead of the one built in from tools/prod_bench/matrix.json. With --concurrency or
    /// --k, only the settings of this run are.
    #[arg(long, value_name = "FILE.json")]
    reference: Option<PathBuf>,
    /// Keep a reference for this machine and recipe. Name the machine with --label.
    /// A regression still exits 8. Invalid measurements exit 4 without writing a file.
    #[arg(long, value_name = "FILE.json")]
    write_reference: Option<PathBuf>,
    /// Write the whole result as JSON: a decode result like any other.
    #[arg(long, value_name = "FILE.json")]
    out: Option<PathBuf>,
    #[arg(long, value_name = "FILE.md")]
    out_md: Option<PathBuf>,
}

#[derive(Args)]
struct MatrixCoverageArgs {
    #[command(flatten)]
    passes: PassOpts,
    /// The reference to inspect, instead of the bundled one.
    #[arg(long, value_name = "FILE.json")]
    reference: Option<PathBuf>,
    /// A JSON object added to each planned request, as in matrix.
    #[arg(long, value_name = "JSON")]
    extra_body: Option<String>,
}

/// GSM8K options; prefixed so that `suite` can take them next to the decode options.
#[derive(Args, Clone)]
struct GsmOpts {
    /// Concurrent requests (G-Q1 is judged at 1, G-Q1@c8 at 8; the baseline's run used 16).
    #[arg(long, default_value_t = 1, value_parser = at_least_1::<usize>())]
    gsm8k_concurrency: usize,
    /// Items: the first N rows of the dataset (a dataset with fewer rows is refused).
    #[arg(long, default_value_t = 300, value_parser = at_least_1::<usize>())]
    gsm8k_limit: usize,
    #[arg(long, default_value_t = 1024, value_parser = at_least_1::<u64>())]
    gsm8k_max_tokens: u64,
    /// Per-item rows to pair with: gsm.jsonl, a GSM8K result, or a directory with exactly one GSM8K result.
    #[arg(long, value_name = "FILE")]
    gsm8k_baseline: Option<PathBuf>,
}

#[derive(Args)]
struct Gsm8kArgs {
    #[command(flatten)]
    target: TargetArgs,
    /// The GSM8K test set as JSONL (`question` plus `gold` or `answer` per row).
    #[arg(long, value_name = "FILE.jsonl")]
    dataset: PathBuf,
    #[command(flatten)]
    opts: GsmOpts,
    /// Write the per-item rows (the baseline harness's schema) as they finish.
    #[arg(long, value_name = "FILE.jsonl")]
    out_jsonl: Option<PathBuf>,
    #[command(flatten)]
    outputs: Outputs,
}

#[derive(Args)]
struct NeedleArgs {
    #[command(flatten)]
    target: TargetArgs,
    #[arg(long, default_value_t = 256, value_parser = at_least_1::<u64>())]
    max_tokens: u64,
    #[command(flatten)]
    outputs: Outputs,
}

#[derive(Args)]
struct LongArgs {
    #[command(flatten)]
    target: TargetArgs,
    /// The context to fill, 131072, 524288 or 1048576 tokens. For 1048576 use --request-timeout 1800
    /// and serve with --max-context 1048576 --kv-pool 1048576 or a larger pool.
    #[arg(long, default_value_t = 524_288, value_name = "TOKENS")]
    context: u64,
    /// Decode passes of 256 tokens on the same archives, after the three questions.
    #[arg(long, default_value_t = 3)]
    decode_passes: usize,
    /// Leave `ignore_eos` out of the decode passes (for a server that rejects unknown fields).
    #[arg(long)]
    no_ignore_eos: bool,
    /// Do not scrape /metrics around the decode passes.
    #[arg(long)]
    no_metrics: bool,
    #[command(flatten)]
    outputs: Outputs,
}

#[derive(Args)]
struct LoadArgs {
    #[command(flatten)]
    target: TargetArgs,
    /// Requests a second, on average. Each rate is measured in turn.
    #[arg(long, value_delimiter = ',', default_value = "1", value_name = "LIST")]
    rate: Vec<f64>,
    /// Requests that count at each rate.
    #[arg(long, default_value_t = 100, value_name = "N")]
    requests: usize,
    /// Requests sent before those that count, and as many again after them, so that the server is as busy for the first and
    /// the last of them as for the others.
    #[arg(long, default_value_t = 10, value_name = "N")]
    edge_requests: usize,
    /// The lengths of the prompts in tokens, each with its weight. The tokens are about right; the report has the server's count.
    #[arg(long, default_value = "256:4,1024:3,4096:2,8192:1", value_name = "MIX")]
    prompt_tokens: Mix,
    /// The lengths of the answers: one, or a mix like that of the prompts.
    #[arg(long, default_value = "128", value_name = "MIX")]
    max_tokens: Mix,
    /// Percent of the requests that begin with a text others begin with too. It comes on top of their own.
    #[arg(long, default_value_t = 50.0, value_name = "PERCENT")]
    shared: f64,
    /// How many such texts there are.
    #[arg(long, default_value_t = 4, value_name = "N")]
    prefixes: usize,
    /// Tokens of each.
    #[arg(long, default_value_t = 2048, value_name = "N")]
    prefix_tokens: u64,
    /// The longest TTFT to accept. With both limits, the highest rate that keeps them is looked for: from the given rates on,
    /// up or down by a factor of two, then between the two rates that enclose it until they are within 10 %.
    #[arg(long, requires = "limit_itl_ms", value_name = "MS")]
    limit_ttft_ms: Option<f64>,
    /// The longest time between tokens to accept.
    #[arg(long, requires = "limit_ttft_ms", value_name = "MS")]
    limit_itl_ms: Option<f64>,
    /// The percentile that has to keep the limits.
    #[arg(long, default_value_t = 95.0, value_name = "P")]
    limit_at: f64,
    /// Measure the given rates and no others.
    #[arg(long)]
    no_search: bool,
    #[arg(long, default_value_t = 0.0)]
    temperature: f64,
    /// What is sent and when. The same seed is the same requests: ask a server that has seen them with another.
    #[arg(long, default_value_t = 42)]
    seed: u64,
    /// Leave `ignore_eos` out of the requests (for a server that rejects unknown fields).
    #[arg(long)]
    no_ignore_eos: bool,
    /// Write the result as JSON.
    #[arg(long, value_name = "FILE.json")]
    out: Option<PathBuf>,
    /// Write the result as Markdown.
    #[arg(long, value_name = "FILE.md")]
    out_md: Option<PathBuf>,
}

#[derive(Args)]
struct RealBenchArgs {
    #[command(flatten)]
    target: TargetArgs,
    /// The checkout of spark-real-bench: the directory that holds the spark_real_bench package.
    #[arg(long, env = "PROD_BENCH_REAL_BENCH", value_name = "DIR")]
    harness: PathBuf,
    /// The Python that runs it.
    #[arg(long, default_value = "python3", value_name = "BIN")]
    python: PathBuf,
    /// Runs, one after the other: the baseline needs 3, a candidate 1.
    #[arg(long, default_value_t = 1, value_parser = at_least_1::<usize>())]
    runs: usize,
    #[arg(long, default_value_t = real_bench::GATE_MAX_TOKENS, value_parser = at_least_1::<u64>())]
    max_tokens: u64,
    /// The baseline's three runs (files or directories): prod-bench results, or the harness's own run files.
    #[arg(long, num_args = 1.., value_name = "PATH")]
    baseline: Vec<PathBuf>,
    /// Where each run's real-bench-N.json and the harness's own real-bench-N.run.json go, N counting on from what is there.
    #[arg(long, value_name = "DIR")]
    out_dir: PathBuf,
    /// Exit 8 if G-Q2 fails, 4 if it cannot be judged.
    #[arg(long)]
    gate: bool,
}

#[derive(Args)]
struct SuiteArgs {
    #[command(flatten)]
    target: TargetArgs,
    #[command(flatten)]
    opts: DecodeOpts,
    /// Where decode.json, batch.json, needle.json, gsm8k.json, gsm8k.jsonl and report.md go.
    #[arg(long, value_name = "DIR")]
    out_dir: PathBuf,
    /// The GSM8K test set; without it the suite skips GSM8K, which --gate accepts only with --skip-gsm8k.
    #[arg(long, value_name = "FILE.jsonl", conflicts_with = "skip_gsm8k")]
    gsm8k_dataset: Option<PathBuf>,
    #[command(flatten)]
    gsm: GsmOpts,
    /// Concurrencies of the batch sweep (as `decode --prompts suite`, at temperature 0). Default: 4,8,16.
    #[arg(long, value_delimiter = ',', value_name = "LIST")]
    batch_concurrency: Option<Vec<usize>>,
    #[arg(long)]
    skip_decode: bool,
    #[arg(long)]
    skip_batch: bool,
    #[arg(long)]
    skip_needle: bool,
    #[arg(long)]
    skip_gsm8k: bool,
    /// Exit 8 if a gate fails, 4 if a gate cannot be judged.
    #[arg(long)]
    gate: bool,
}

#[derive(Args)]
struct ReportArgs {
    /// Result files or directories (a .jsonl file is read as GSM8K per-item rows).
    #[arg(required = true)]
    paths: Vec<PathBuf>,
    #[arg(long, value_name = "FILE.md")]
    out_md: Option<PathBuf>,
    /// Exit 8 if a gate fails, 4 if a gate cannot be judged.
    #[arg(long)]
    gate: bool,
}

#[derive(Args)]
struct CompareArgs {
    /// The control's results (files or directories), e.g. a vLLM baseline.
    #[arg(long, num_args = 1.., required = true, value_name = "PATH")]
    baseline: Vec<PathBuf>,
    /// The candidate's results (files or directories), e.g. sparkplug serve.
    #[arg(long, num_args = 1.., required = true, value_name = "PATH")]
    candidate: Vec<PathBuf>,
    #[arg(long, value_name = "FILE.md")]
    out_md: Option<PathBuf>,
    #[arg(long, value_name = "FILE.json")]
    out_json: Option<PathBuf>,
    /// Exit 8 if a gate of the candidate fails, 4 if one cannot be judged.
    #[arg(long)]
    gate: bool,
}

#[derive(Args)]
struct DiffArgs {
    /// The earlier results (files or directories).
    #[arg(long, num_args = 1.., required = true, value_name = "PATH")]
    before: Vec<PathBuf>,
    /// The later results (files or directories), measured the same way.
    #[arg(long, num_args = 1.., required = true, value_name = "PATH")]
    after: Vec<PathBuf>,
    #[arg(long, value_name = "FILE.md")]
    out_md: Option<PathBuf>,
    #[arg(long, value_name = "FILE.json")]
    out_json: Option<PathBuf>,
    /// Exit 8 if anything got worse, 4 if something that was measured before cannot be compared, or nothing can.
    #[arg(long)]
    gate: bool,
}

#[derive(Args)]
struct PromptArgs {
    /// Suite prompt 0–15 instead of the bench prompt (suite prompt 2); the study had 0–7.
    #[arg(long, conflicts_with_all = ["needle", "kind"], value_name = "N")]
    suite: Option<usize>,
    /// Needle case 0–2 (depths 0.1, 0.5, 0.9).
    #[arg(long, conflicts_with = "kind", value_name = "N")]
    needle: Option<usize>,
    /// The prompt of a kind of text: edit, json, quote, prose or code.
    #[arg(long, value_parser = prompts::kind, value_name = "NAME")]
    kind: Option<&'static prompts::Kind>,
    /// Print the prompt's size and fingerprint instead of its text.
    #[arg(long)]
    info: bool,
}

#[derive(Clone, Copy, ValueEnum)]
enum FlavorArg {
    Sparkplug,
    Vllm,
}

#[derive(Args)]
struct MockArgs {
    /// Port on 127.0.0.1 (0: any free port); the URL is printed on stdout.
    #[arg(long, default_value_t = 0)]
    port: u16,
    #[arg(long, value_enum, default_value = "sparkplug")]
    flavor: FlavorArg,
    #[arg(long, default_value = "mock-model")]
    model: String,
    /// Requests it runs at once; the others wait. By default all run.
    #[arg(long, value_name = "N", value_parser = at_least_1::<usize>())]
    slots: Option<usize>,
    /// Requests that may wait for a slot, beyond which it answers 429. By default any number.
    #[arg(long, requires = "slots", value_name = "N")]
    queue: Option<usize>,
    #[arg(long, default_value_t = 5)]
    first_token_ms: u64,
    /// Prompt tokens it reads a second, on top of --first-token-ms. By default a prompt costs no time.
    #[arg(long, value_name = "N", value_parser = at_least_1::<u64>())]
    prefill_tok_s: Option<u64>,
    #[arg(long, default_value_t = 2)]
    chunk_ms: u64,
    /// At most 1 + K of the request.
    #[arg(long, default_value_t = 1)]
    tokens_per_chunk: u64,
    /// The K of a request that names none: 0, 1, 2, or auto (two drafts for up to four streams, one for more).
    #[arg(long, default_value = "2", value_name = "K")]
    mtp_k: K,
    /// Ignore `ignore_eos`: streams stop after --natural-tokens.
    #[arg(long)]
    no_ignore_eos: bool,
    #[arg(long, default_value_t = 64)]
    natural_tokens: u64,
    /// What the server says it runs at once, and the context it says it takes.
    #[arg(long, default_value_t = 16)]
    max_concurrency: u64,
    #[arg(long, default_value_t = 524_288)]
    max_model_len: u64,
    #[arg(long, env = "PROD_BENCH_MOCK_API_KEY", hide_env_values = true)]
    api_key: Option<String>,
}

/// A failure and its exit code.
struct Fail(u8, String);

type Result<T> = std::result::Result<T, Fail>;

fn usage(m: impl Into<String>) -> Fail {
    Fail(USAGE, m.into())
}

fn failure(m: impl Into<String>) -> Fail {
    Fail(FAILURE, m.into())
}

/// A line of progress. That nobody reads it any more is no reason to end a run.
fn log(line: String) {
    let _ = writeln!(std::io::stderr(), "prod-bench: {line}");
}

/// Prints a result. A reader that has seen enough of it (`| head`) is no failure; a full disk behind `>` is.
fn print(text: &str) -> Result<()> {
    let mut out = std::io::stdout().lock();
    match out.write_all(text.as_bytes()).and_then(|()| out.flush()) {
        Err(e) if e.kind() != ErrorKind::BrokenPipe => Err(failure(format!("stdout: {e}"))),
        _ => Ok(()),
    }
}

/// The failures among things that were all tried, as one.
fn all_tried(tried: Vec<Result<()>>) -> Result<()> {
    let failed: Vec<String> = tried.into_iter().filter_map(|r| r.err()).map(|Fail(_, why)| why).collect();
    if failed.is_empty() {
        Ok(())
    } else {
        Err(failure(failed.join("; ")))
    }
}

fn extra_body(a: &TargetArgs) -> Result<Map<String, Value>> {
    parse_extra_body(a.extra_body.as_deref())
}

fn parse_extra_body(text: Option<&str>) -> Result<Map<String, Value>> {
    match text {
        None => Ok(Map::new()),
        Some(text) => match serde_json::from_str::<Value>(text) {
            Ok(Value::Object(m)) => openai::check_extra_body(&m).map(|()| m).map_err(|e| usage(format!("--extra-body: {e}"))),
            Ok(_) => Err(usage("--extra-body must be a JSON object")),
            Err(e) => Err(usage(format!("--extra-body: not JSON: {e}"))),
        },
    }
}

fn connect(a: &TargetArgs) -> Result<Target> {
    // What is wrong with the URL or the key no server can mend: that is the command's fault.
    Endpoint::parse(&a.url, a.api_key.clone()).map_err(usage)?;
    let t = Target::connect(&a.url, a.api_key.clone(), a.model.as_deref(), Duration::from_secs(a.request_timeout)).map_err(failure)?;
    log(format!("target {} · model {} · server {}{}", t.ep.url(), t.model, t.kind.name(), t.mtp_k().map(|k| format!(" (mtp_k {k})")).unwrap_or_default()));
    Ok(t)
}

fn label(a: &TargetArgs, t: &Target) -> String {
    a.label.clone().unwrap_or_else(|| format!("{}-{}", t.kind.name(), t.model))
}

/// The directory of a file that is to be written.
fn make_parent(path: &Path) -> Result<()> {
    match path.parent().filter(|d| !d.as_os_str().is_empty()) {
        Some(dir) => std::fs::create_dir_all(dir).map_err(|e| failure(format!("{}: {e}", dir.display()))),
        None => Ok(()),
    }
}

/// Whether the results of a run will have a place, asked before its first request: afterwards the answer would cost the run.
fn make_room(files: &[Option<&Path>]) -> Result<()> {
    for path in files.iter().copied().flatten() {
        make_parent(path)?;
        let mut open = std::fs::OpenOptions::new();
        let tried = if path.is_dir() || path.is_file() {
            // What is there has to take what is written to it, and keeps what it holds until then.
            open.append(true).open(path).map(drop)
        } else if path.symlink_metadata().is_err() {
            // Where nothing is, a file has to be possible. It is gone again at once: an empty one is no result.
            open.write(true).create_new(true).open(path).and_then(|_| std::fs::remove_file(path))
        } else {
            // A pipe or a device is not opened to see whether it can be.
            Ok(())
        };
        tried.map_err(|e| failure(format!("{}: {e}", path.display())))?;
    }
    Ok(())
}

fn write_file(path: &Path, text: &str) -> Result<()> {
    make_parent(path)?;
    std::fs::write(path, text).map_err(|e| failure(format!("{}: {e}", path.display())))
}

fn write_json(path: &Path, v: &Value) -> Result<()> {
    write_file(path, &(serde_json::to_string_pretty(v).unwrap_or_default() + "\n"))
}

impl Outputs {
    fn make_room(&self) -> Result<()> {
        make_room(&[self.out.as_deref(), self.out_md.as_deref()])
    }
}

/// Writes what `--out` and `--out-md` ask for, prints the Markdown and judges the gates. All of it is tried, whatever fails
/// of it, or has failed before (`tried`).
fn emit(results: &[Value], out: &Outputs, mut tried: Vec<Result<()>>) -> Result<u8> {
    let md = report::markdown(results);
    if let (Some(path), [one]) = (&out.out, results) {
        tried.push(write_json(path, one));
    }
    if let Some(path) = &out.out_md {
        tried.push(write_file(path, &md));
    }
    tried.push(print(&format!("{md}\n")));
    let code = gate_code(&report::all_gates(results), out.gate);
    all_tried(tried).map(|()| code)
}

/// Logs every gate and returns the exit code of `--gate` over them.
fn gate_code(gates: &[Gate], gate: bool) -> u8 {
    for g in gates {
        log(g.line());
    }
    if !gate {
        return 0;
    }
    if gates.is_empty() {
        log("no gate applies to these results (G-D1 and G-D2 need c1 on the bench prompt at temperature 0 and 0.6, the batch gates --prompts suite at c4, c8 and c16)".into());
        return NOT_JUDGED;
    }
    if gates.iter().any(|g| g.verdict == Verdict::Fail) {
        GATE_FAILED
    } else if gates.iter().any(|g| g.verdict == Verdict::NotJudged) {
        NOT_JUDGED
    } else {
        0
    }
}

/// The concurrencies the batch gates are defined on.
fn batches() -> Vec<usize> {
    report::G_B.map(|(_, c, _)| c).to_vec()
}

/// Refuses a list with a value in it twice: two settings of one name, of which a gate and a diff see the first.
fn distinct<T: PartialEq>(flag: &str, what: &str, values: &[T]) -> Result<()> {
    if values.iter().enumerate().any(|(i, v)| values[..i].contains(v)) {
        return Err(usage(format!("{flag}: each {what} once")));
    }
    Ok(())
}

/// The passes of `prompts` at temperature 0; `concurrency` is the command's default.
fn pass_config(o: &PassOpts, prompts: PromptSet, concurrency: Vec<usize>, extra: Map<String, Value>) -> Result<DecodeConfig> {
    let concurrency = o.concurrency.clone().unwrap_or(concurrency);
    if concurrency.is_empty() || concurrency.contains(&0) {
        return Err(usage("--concurrency: one or more concurrencies of at least 1"));
    }
    distinct("--concurrency", "concurrency", &concurrency)?;
    distinct("--k", "K", &o.k)?;
    if o.seeds.is_empty() || o.warm_passes == 0 {
        return Err(usage("decode needs at least one warm pass and one seed"));
    }
    if o.max_tokens < 2 {
        return Err(usage("--max-tokens: at least 2, so that a stream has a decode window"));
    }
    if o.seeds.len() < o.warm_passes {
        log(format!("{} warm passes on {} seeds: the seeds repeat", o.warm_passes, o.seeds.len()));
    }
    Ok(DecodeConfig {
        concurrency,
        k: o.k.clone(),
        warmup_passes: o.warmup_passes,
        warm_passes: o.warm_passes,
        seeds: o.seeds.clone(),
        max_tokens: o.max_tokens,
        ignore_eos: !o.no_ignore_eos,
        prompts,
        extra_body: extra,
        scrape_metrics: !o.no_metrics,
        ..DecodeConfig::protocol()
    })
}

fn decode_config(o: &DecodeOpts, extra: Map<String, Value>) -> Result<DecodeConfig> {
    let (prompts, concurrency) = match o.prompts {
        PromptsArg::Same => (PromptSet::Same, vec![1, 4, 8]),
        PromptsArg::Suite => (PromptSet::Suite, batches()),
        PromptsArg::Kinds => (PromptSet::Kinds, vec![1]),
    };
    let passes = pass_config(&o.passes, prompts, concurrency, extra)?;
    if passes.prompts == PromptSet::Kinds && passes.concurrency != [1] {
        return Err(usage("--prompts kinds is measured at c1 only"));
    }
    if o.temperatures.is_empty() || o.temperatures.iter().any(|t| !t.is_finite() || *t < 0.0) {
        return Err(usage("--temperatures: one or more temperatures of at least 0"));
    }
    distinct("--temperatures", "temperature", &o.temperatures)?;
    let prompt_text = match &o.prompt_file {
        Some(f) => Some((std::fs::read_to_string(f).map_err(|e| usage(format!("--prompt-file {}: {e}", f.display())))?, format!("file:{}", f.display()))),
        None => None,
    };
    if prompt_text.is_some() && passes.prompts != PromptSet::Same {
        return Err(usage("--prompt-file goes with --prompts same"));
    }
    let expect_tokens = match o.expect_prompt_tokens {
        Some(0) => ExpectTokens::Unchecked,
        Some(n) => ExpectTokens::Exactly(n),
        None => ExpectTokens::Protocol,
    };
    // A zero added makes 0 of −0, which would be a setting of another name.
    let temperatures = o.temperatures.iter().map(|t| t + 0.0).collect();
    Ok(DecodeConfig { temperatures, prompt_text, expect_tokens, ..passes })
}

/// Whether the server takes the K of a sweep, asked before the first request.
fn check_k(t: &Target, cfg: &DecodeConfig) -> Result<()> {
    if !cfg.k.is_empty() && cfg.extra_body.contains_key("x_mtp_k") {
        return Err(usage("--extra-body names an `x_mtp_k`, and each setting asks for a K of its own (--k)"));
    }
    t.takes(&cfg.k).map_err(|e| usage(format!("--k: {e}")))
}

/// Runs what gives a sweep, and makes its result of it.
fn sweep_envelope<'a>(t: &'a Target, label: &'a str, cfg: &'a DecodeConfig) -> impl Fn(&Sweep) -> Value + 'a {
    let run = Run::start();
    move |sweep| run.envelope("decode", label, t.describe(), cfg.json(), sweep.json(cfg))
}

fn run_decode(t: &Target, label: &str, cfg: &DecodeConfig) -> Result<Value> {
    let envelope = sweep_envelope(t, label, cfg);
    Ok(envelope(&decode::run(t, cfg, &mut log).map_err(failure)?))
}

/// The exit code of a difference: something worse, something not compared, or neither.
fn diff_code(d: &Diff) -> u8 {
    log(format!("diff: {}", d.summary));
    if d.worse > 0 {
        GATE_FAILED
    } else if d.not_compared > 0 || d.compared == 0 {
        NOT_JUDGED
    } else {
        0
    }
}

fn run_matrix(a: MatrixArgs) -> Result<u8> {
    matrix_paths::check(&a)?;
    let mut cfg = pass_config(&a.passes, PromptSet::Suite, matrix::CONCURRENCY.to_vec(), extra_body(&a.target)?)?;
    let mut reference = a.reference.as_deref().map(matrix::load).transpose().map_err(usage)?.unwrap_or_else(matrix::built_in);
    let t = connect(&a.target)?;
    let whole = a.passes.concurrency.is_none() && cfg.k.is_empty();
    if cfg.k.is_empty() {
        cfg.k = matrix::columns(&t);
    }
    check_k(&t, &cfg)?;
    matrix::check(&t, &cfg, &reference).map_err(usage)?;
    if a.write_reference.is_some() {
        matrix::check_kept(&t, &cfg).map_err(|why| usage(format!("--write-reference: this run cannot become a reference: {why}")))?;
    }
    if !whole {
        matrix::narrow(&mut reference, &cfg);
    }
    make_room(&[a.out.as_deref(), a.out_md.as_deref(), a.write_reference.as_deref()])?;

    let name = label(&a.target, &t);
    let (e, d) = matrix::run(&t, &cfg, &reference, &sweep_envelope(&t, &name, &cfg), &mut log).map_err(failure)?;
    emit_matrix(&a, &reference, &e, &d)
}

fn emit_matrix(a: &MatrixArgs, reference: &Value, e: &Value, d: &Diff) -> Result<u8> {
    let md = matrix::markdown(reference, e, d);
    let mut tried = vec![];
    if let Some(p) = &a.out {
        tried.push(write_json(p, e));
    }
    if let Some(p) = &a.out_md {
        tried.push(write_file(p, &md));
    }
    tried.push(print(&format!("{md}\n")));
    let mut code = diff_code(d);
    if let Some(p) = &a.write_reference {
        code = match matrix::reference_of(e) {
            Ok(r) => {
                let written = write_file(p, &matrix::text(&r));
                if written.is_ok() {
                    log(format!("{} is the reference of later runs now", p.display()));
                }
                tried.push(written);
                if code == GATE_FAILED {
                    code
                } else {
                    0
                }
            }
            Err(why) => {
                log(format!("{} not written, this run is no reference: {why}", p.display()));
                code.max(NOT_JUDGED)
            }
        };
    } else if !d.after_only.is_empty() {
        log(format!("no reference for {}: record one with --write-reference", matrix::without_reference(d).join(", ")));
        code = code.max(NOT_JUDGED);
    }
    all_tried(tried).map(|()| code)
}

fn run_matrix_coverage(a: MatrixCoverageArgs) -> Result<u8> {
    let extra = parse_extra_body(a.extra_body.as_deref())?;
    let cfg = pass_config(&a.passes, PromptSet::Suite, matrix::CONCURRENCY.to_vec(), extra)?;
    if cfg.extra_body.contains_key("x_mtp_k") {
        return Err(usage("--extra-body names an `x_mtp_k`, and each matrix setting asks for a K of its own"));
    }
    let reference = a.reference.as_deref().map(matrix::load).transpose().map_err(usage)?.unwrap_or_else(matrix::built_in);
    let subset = a.passes.concurrency.is_some() || !cfg.k.is_empty();
    let coverage = matrix::coverage(&cfg, &reference, subset);
    print(&format!("{coverage:#}\n"))?;
    Ok(0)
}

fn run_needle(t: &Target, label: &str, cfg: &NeedleConfig) -> Value {
    let run = Run::start();
    let cases = needle::run(t, cfg, &mut log);
    run.envelope("needle", label, t.describe(), cfg.json(), json!({"cases": cases}))
}

/// The control a GSM8K run pairs with.
fn gsm8k_control(path: &Path) -> Result<Control> {
    let loaded = report::load(&[path.to_path_buf()]).map_err(usage)?;
    let e = report::one_gsm8k_control(&loaded)
        .and_then(|e| e.ok_or_else(|| "no GSM8K result in it".into()))
        .map_err(|e| usage(format!("--gsm8k-baseline {}: {e}", path.display())))?;
    Ok(Control::of(e))
}

/// A GSM8K run checked before its first request: the items, and the control it pairs with.
struct GsmPlan {
    dataset: PathBuf,
    dataset_blake3_16: String,
    items: Vec<gsm8k::Item>,
    baseline: Option<Control>,
    opts: GsmOpts,
}

fn plan_gsm8k(dataset: &Path, o: &GsmOpts) -> Result<GsmPlan> {
    let items = gsm8k::load_dataset(dataset, o.gsm8k_limit).map_err(usage)?;
    let bytes = std::fs::read(dataset).map_err(|e| usage(format!("{}: {e}", dataset.display())))?;
    let baseline = o.gsm8k_baseline.as_deref().map(gsm8k_control).transpose()?;
    if let Some(control) = &baseline {
        // The same test set or nothing: checked on the gold of every shared idx before the first request.
        let planned: Vec<Value> = items.iter().map(|i| json!({"idx": i.idx, "gold": i.gold, "correct": false})).collect();
        let p = gsm8k::pair(&control.rows, &planned).map_err(|e| usage(format!("--gsm8k-baseline: {e}")))?;
        if p.items == 0 {
            return Err(usage("--gsm8k-baseline shares no answered item with the dataset"));
        }
        if !p.control_failed.is_empty() {
            log(format!("gsm8k: {} baseline request(s) failed (idx {:?}): G-Q1 cannot be judged against it", p.control_failed.len(), p.control_failed));
        }
        if !p.only_control.is_empty() || !p.only_candidate.is_empty() {
            log(format!(
                "gsm8k: {} baseline item(s) are not in this run, {} item(s) of this run not in the baseline",
                p.only_control.len(),
                p.only_candidate.len()
            ));
        }
    }
    let dataset_blake3_16 = blake3::hash(&bytes).to_hex()[..16].to_string();
    Ok(GsmPlan { dataset: dataset.to_path_buf(), dataset_blake3_16, items, baseline, opts: o.clone() })
}

/// The result of a GSM8K run, and whether all of its rows are in `out_jsonl`.
fn run_gsm8k(t: &Target, label: &str, plan: &GsmPlan, extra: Map<String, Value>, out_jsonl: Option<&Path>) -> Result<(Value, Result<()>)> {
    let (items, o) = (&plan.items, &plan.opts);
    let cfg = GsmConfig { concurrency: o.gsm8k_concurrency.max(1), max_tokens: o.gsm8k_max_tokens, extra_body: extra };
    let mut file = match out_jsonl {
        Some(p) => {
            make_parent(p)?;
            Some(std::fs::File::create(p).map_err(|e| failure(format!("{}: {e}", p.display())))?)
        }
        None => None,
    };
    let started = Run::start();
    log(format!("gsm8k: {} items, concurrency {}, max_tokens {}", items.len(), cfg.concurrency, cfg.max_tokens));
    let mut logger = log;
    let (rows, wall_s, written) = gsm8k::run(t, items, &cfg, file.as_mut().map(|f| f as &mut (dyn Write + Send)), &mut logger);
    let written = written.map_err(|e| failure(format!("{}: {e}", out_jsonl.unwrap_or(Path::new("the rows")).display())));
    let mut run = json!({"results": {"summary": gsm8k::summary(&rows, Some(wall_s)), "rows": gsm8k::compact(&rows)}});
    if let Some(control) = &plan.baseline {
        // Checked before the run, so this does not fail; if it did, the rows are still worth keeping.
        if let Err(e) = report::attach_pairing(&mut run, control) {
            log(format!("gsm8k: not paired with the baseline: {e}"));
        }
    }
    let config = json!({
        "dataset": plan.dataset.display().to_string(), "dataset_blake3_16": plan.dataset_blake3_16, "limit": o.gsm8k_limit,
        "concurrency": cfg.concurrency, "max_tokens": cfg.max_tokens, "temperature": 0.0, "instruction": gsm8k::INSTRUCTION,
        "baseline": o.gsm8k_baseline.as_ref().map(|p| p.display().to_string()), "extra_body": cfg.extra_body,
    });
    Ok((started.envelope("gsm8k", label, t.describe(), config, run["results"].take()), written))
}

fn run(cli: Cli) -> Result<u8> {
    match cli.command {
        Command::Decode(a) => {
            let cfg = decode_config(&a.opts, extra_body(&a.target)?)?;
            let t = connect(&a.target)?;
            check_k(&t, &cfg)?;
            a.outputs.make_room()?;
            let e = run_decode(&t, &label(&a.target, &t), &cfg)?;
            emit(&[e], &a.outputs, vec![])
        }
        Command::Matrix(a) => run_matrix(a),
        Command::MatrixCoverage(a) => run_matrix_coverage(a),
        Command::Gsm8k(a) => {
            let extra = extra_body(&a.target)?;
            let plan = plan_gsm8k(&a.dataset, &a.opts)?;
            let t = connect(&a.target)?;
            a.outputs.make_room()?;
            let (e, written) = run_gsm8k(&t, &label(&a.target, &t), &plan, extra, a.out_jsonl.as_deref())?;
            emit(&[e], &a.outputs, vec![written])
        }
        Command::Needle(a) => {
            let cfg = NeedleConfig { max_tokens: a.max_tokens, extra_body: extra_body(&a.target)?, ..NeedleConfig::protocol() };
            let t = connect(&a.target)?;
            a.outputs.make_room()?;
            let e = run_needle(&t, &label(&a.target, &t), &cfg);
            emit(&[e], &a.outputs, vec![])
        }
        Command::Long(a) => {
            let windows = prompts::LONG.map(|l| l.window);
            let Some(long) = prompts::LONG.iter().find(|l| l.window == a.context) else {
                return Err(usage(format!("--context {}: one of {windows:?}", a.context)));
            };
            let cfg = LongConfig {
                long,
                decode_passes: a.decode_passes,
                ignore_eos: !a.no_ignore_eos,
                extra_body: extra_body(&a.target)?,
                scrape_metrics: !a.no_metrics,
            };
            let t = connect(&a.target)?;
            if let Some(max) = t.entry["max_model_len"].as_u64().filter(|max| *max < long.window) {
                let pool = if long.window == prompts::NATIVE_WINDOW { " --kv-pool 1048576" } else { "" };
                return Err(usage(format!("--context {}: the server takes {max} tokens (sparkplug serve --max-context {}{pool})", long.window, long.window)));
            }
            a.outputs.make_room()?;
            let run = Run::start();
            let results = long::run(&t, &cfg, &mut log);
            let e = run.envelope("long", &label(&a.target, &t), t.describe(), cfg.json(), results);
            emit(&[e], &a.outputs, vec![])
        }
        Command::Load(a) => {
            let cfg = LoadConfig {
                rates: a.rate,
                requests: a.requests,
                edge: a.edge_requests,
                prompts: a.prompt_tokens,
                answers: a.max_tokens,
                shared: a.shared / 100.0,
                prefixes: a.prefixes,
                prefix_tokens: a.prefix_tokens,
                temperature: a.temperature,
                seed: a.seed,
                ignore_eos: !a.no_ignore_eos,
                limits: a.limit_ttft_ms.zip(a.limit_itl_ms).map(|(ttft_ms, itl_ms)| Limits { ttft_ms, itl_ms, at: a.limit_at }),
                search: !a.no_search,
                extra_body: extra_body(&a.target)?,
            };
            cfg.check().map_err(usage)?;
            let t = connect(&a.target)?;
            if let Some(max) = t.entry["max_model_len"].as_u64().filter(|max| *max < cfg.longest()) {
                return Err(usage(format!("the longest request has {} tokens with its answer, and the server takes {max}", cfg.longest())));
            }
            let outputs = Outputs { out: a.out, out_md: a.out_md, gate: false };
            outputs.make_room()?;
            // Asked first: a server that dies under the load can't say afterwards what it was.
            let target = t.describe();
            let run = Run::start();
            let results = load::run(&t, &cfg, &mut log).map_err(|e| failure(format!("load: {e}")))?;
            let e = run.envelope("load", &label(&a.target, &t), target, cfg.json(), results);
            let (none, cut_short) = (cfg.limits.is_some() && load::highest(&e).is_none(), load::cut_short(&e));
            emit(&[e], &outputs, vec![])?;
            match cut_short {
                Some(why) => Err(failure(format!("load: {why}"))),
                None => Ok(if none { GATE_FAILED } else { 0 }),
            }
        }
        Command::RealBench(a) => {
            let cfg = RealBenchConfig { harness: a.harness, python: a.python, max_tokens: a.max_tokens, extra_body: extra_body(&a.target)? };
            if !cfg.harness.join("spark_real_bench").is_dir() {
                return Err(usage(format!("--harness {}: no spark_real_bench package in it", cfg.harness.display())));
            }
            let loaded = if a.baseline.is_empty() { vec![] } else { report::load(&a.baseline).map_err(usage)? };
            let baseline: Vec<&Value> = loaded.iter().filter(|e| e["kind"] == "real-bench").collect();
            if baseline.is_empty() && !a.baseline.is_empty() {
                return Err(usage("--baseline: no spark-real-bench result in it"));
            }
            let t = connect(&a.target)?;
            let name = label(&a.target, &t);
            // Half an hour of GPU time is never overwritten.
            let files = |n: usize| [format!("real-bench-{n}.json"), format!("real-bench-{n}.run.json")].map(|f| a.out_dir.join(f));
            let free = || (1..).find(|n| files(*n).iter().all(|f| !f.exists())).unwrap_or(1);
            make_room(&files(free()).each_ref().map(|f| Some(f.as_path())))?;
            let (mut results, mut tried) = (vec![], vec![]);
            for _ in 0..a.runs {
                let n = free();
                let [file, run_file] = files(n);
                log(format!("spark-real-bench: run {n} of {name}, max_tokens {}", cfg.max_tokens));
                let started = Run::start();
                let run = real_bench::run(&t, &cfg, &name, a.target.api_key.as_deref(), &run_file).map_err(failure)?;
                let (config, res) = real_bench::from_run_file(&run);
                let mut e = started.envelope("real-bench", &name, t.describe(), config, res);
                if !baseline.is_empty() {
                    real_bench::attach_baseline(&mut e, &baseline);
                }
                tried.push(write_json(&file, &e));
                results.push(e);
            }
            tried.push(print(&format!("{}\n", report::markdown(&results))));
            log(format!("results in {}", a.out_dir.display()));
            let code = gate_code(&report::all_gates(&results), a.gate);
            all_tried(tried).map(|()| code)
        }
        Command::Suite(a) => {
            let extra = extra_body(&a.target)?;
            let cfg = decode_config(&a.opts, extra.clone())?;
            // The gates of a batch, unless the decode sweep is already that.
            let batch = DecodeConfig {
                concurrency: a.batch_concurrency.clone().unwrap_or_else(batches),
                temperatures: vec![0.0],
                prompts: PromptSet::Suite,
                prompt_text: None,
                expect_tokens: ExpectTokens::Protocol,
                ..cfg.clone()
            };
            let skip_batch = a.skip_batch || (cfg.prompts == PromptSet::Suite && !a.skip_decode);
            if batch.concurrency.is_empty() || batch.concurrency.contains(&0) {
                return Err(usage("--batch-concurrency: one or more concurrencies of at least 1"));
            }
            distinct("--batch-concurrency", "concurrency", &batch.concurrency)?;
            if a.gate && a.gsm8k_dataset.is_none() && !a.skip_gsm8k {
                return Err(usage("--gate judges G-Q1 too: give --gsm8k-dataset, or leave it out with --skip-gsm8k"));
            }
            if a.skip_decode && skip_batch && a.skip_needle && a.gsm8k_dataset.is_none() {
                return Err(usage("the suite has nothing left to run: what is not skipped is GSM8K, and that needs --gsm8k-dataset"));
            }
            // Every input is checked before the first request, not after the decode sweep.
            let plan = a.gsm8k_dataset.as_deref().map(|ds| plan_gsm8k(ds, &a.gsm)).transpose()?;
            let t = connect(&a.target)?;
            check_k(&t, &cfg)?;
            let name = label(&a.target, &t);
            let dir = &a.out_dir;
            let files = [
                (!a.skip_decode, "decode.json"),
                (!skip_batch, "batch.json"),
                (!a.skip_needle, "needle.json"),
                (plan.is_some(), "gsm8k.jsonl"),
                (plan.is_some(), "gsm8k.json"),
                (true, "report.md"),
            ];
            make_room(&files.map(|(written, file)| written.then(|| dir.join(file))).each_ref().map(Option::as_deref))?;
            let (mut results, mut tried) = (vec![], vec![]);
            let mut keep = |file: &str, e: Value| {
                tried.push(write_json(&dir.join(file), &e));
                results.push(e);
            };
            if !a.skip_decode {
                keep("decode.json", run_decode(&t, &name, &cfg)?);
            }
            if !skip_batch {
                keep("batch.json", run_decode(&t, &name, &batch)?);
            }
            if !a.skip_needle {
                keep("needle.json", run_needle(&t, &name, &NeedleConfig { extra_body: extra.clone(), ..NeedleConfig::protocol() }));
            }
            match &plan {
                Some(plan) => {
                    let (e, written) = run_gsm8k(&t, &name, plan, extra, Some(&dir.join("gsm8k.jsonl")))?;
                    keep("gsm8k.json", e);
                    tried.push(written);
                }
                None if a.skip_gsm8k => {}
                None => log("gsm8k skipped: no --gsm8k-dataset".into()),
            }
            let md = report::markdown(&results);
            tried.push(write_file(&dir.join("report.md"), &md));
            tried.push(print(&format!("{md}\n")));
            log(format!("results in {}", dir.display()));
            let code = gate_code(&report::all_gates(&results), a.gate);
            all_tried(tried).map(|()| code)
        }
        Command::Report(a) => {
            let results = report::load(&a.paths).map_err(usage)?;
            let md = report::markdown(&results);
            if let Some(p) = &a.out_md {
                write_file(p, &md)?;
            }
            print(&format!("{md}\n"))?;
            Ok(gate_code(&report::all_gates(&results), a.gate))
        }
        Command::Compare(a) => {
            let (control, candidate) = (report::load(&a.baseline).map_err(usage)?, report::load(&a.candidate).map_err(usage)?);
            let c = report::compare(&control, &candidate);
            if let Some(p) = &a.out_md {
                write_file(p, &c.markdown)?;
            }
            if let Some(p) = &a.out_json {
                write_json(p, &c.json)?;
            }
            print(&format!("{}\n", c.markdown))?;
            Ok(gate_code(&c.gates, a.gate))
        }
        Command::Diff(a) => {
            let (before, after) = (report::load(&a.before).map_err(usage)?, report::load(&a.after).map_err(usage)?);
            let d = diff::diff(&before, &after);
            if let Some(p) = &a.out_md {
                write_file(p, &d.markdown)?;
            }
            if let Some(p) = &a.out_json {
                write_json(p, &d.json)?;
            }
            print(&format!("{}\n", d.markdown))?;
            let code = diff_code(&d);
            Ok(if a.gate { code } else { 0 })
        }
        Command::Prompt(a) => {
            let text = match (a.suite, a.needle, a.kind) {
                (Some(i), ..) if i < prompts::SUITE_PROMPTS => prompts::suite_prompt(i),
                (Some(i), ..) => return Err(usage(format!("--suite {i}: there are {} suite prompts", prompts::SUITE_PROMPTS))),
                (_, Some(i), _) if i < prompts::NEEDLE_DEPTHS.len() => prompts::needle_case(i).text,
                (_, Some(i), _) => return Err(usage(format!("--needle {i}: there are {} needle cases", prompts::NEEDLE_DEPTHS.len()))),
                (.., Some(kind)) => kind.prompt().into(),
                (None, None, None) => prompts::bench_prompt(),
            };
            if a.info {
                let (pin, start) = match a.kind {
                    Some(k) => (k.blake3_16.to_string(), format!(" · with the answer begun: {:?}", k.start)),
                    None => (prompts::fingerprint(&text), String::new()),
                };
                let (bytes, chars, lines) = (text.len(), text.chars().count(), text.lines().count());
                print(&format!("bytes {bytes} · chars {chars} · lines {lines} · blake3-16 {pin}{start}\n"))?;
            } else {
                print(&text)?;
            }
            Ok(0)
        }
        Command::MockServe(a) => {
            let cfg = MockConfig {
                flavor: match a.flavor {
                    FlavorArg::Sparkplug => Flavor::Sparkplug,
                    FlavorArg::Vllm => Flavor::Vllm,
                },
                model: a.model,
                slots: a.slots,
                queue: a.queue,
                first_token_ms: a.first_token_ms,
                prefill_tok_s: a.prefill_tok_s,
                chunk_ms: a.chunk_ms,
                tokens_per_chunk: a.tokens_per_chunk,
                mtp_k: a.mtp_k,
                honor_ignore_eos: !a.no_ignore_eos,
                natural_tokens: a.natural_tokens,
                max_concurrency: a.max_concurrency,
                max_model_len: a.max_model_len,
                api_key: a.api_key,
                ..MockConfig::default()
            };
            let m = MockServer::start(cfg, a.port).map_err(|e| failure(format!("mock-serve: {e}")))?;
            print(&format!("{}\n", m.url()))?;
            log(format!("mock server on {} (CPU only, no model); stop it with Ctrl-C", m.url()));
            loop {
                std::thread::park();
            }
        }
    }
}

fn main() -> ExitCode {
    match run(Cli::parse()) {
        Ok(code) => ExitCode::from(code),
        Err(Fail(code, message)) => {
            log(format!("error: {message}"));
            ExitCode::from(code)
        }
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use clap::{CommandFactory, Parser};

    use super::{Cli, Command};

    #[test]
    fn the_command_line_is_well_formed() {
        // clap checks argument ids only in debug builds: a clash would misparse a release build.
        Cli::command().debug_assert();
    }

    #[test]
    fn matrix_first_recording_needs_no_coverage_check() {
        let cli = Cli::try_parse_from(["prod-bench", "matrix", "--url", "http://localhost:8000", "--write-reference", "first.json"]).unwrap();
        let Command::Matrix(a) = cli.command else { panic!("expected matrix") };
        assert!(a.reference.is_none());
        assert_eq!(a.write_reference.as_deref(), Some(Path::new("first.json")));
    }
}
