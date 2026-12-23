//! `sparkplug-prune`: analyse, repack and verify dead hidden units of MoE experts, and calibrate how
//! many of them a router reads. CPU only; the sources are opened read-only.

// `println!` and `eprintln!` panic if they cannot write, and with them goes the work: `print` and `log`.
#![deny(clippy::print_stdout, clippy::print_stderr)]

use std::io::Write;
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use clap::{Args, Parser, Subcommand};

use sparkplug_prune::analyze::{analyze, pool, AnalyzeOptions};
use sparkplug_prune::fixture::{route_trace, write_checkpoint, LayerFixture};
use sparkplug_prune::mask::PackView;
use sparkplug_prune::mmap::MappedPack;
use sparkplug_prune::payload::{FfnGeom, PayloadKind};
use sparkplug_prune::pipeline::{describe_pack, prove_parity, repack, repack_to, verify_parity, MaskSource, ParityOptions, RepackOptions};
use sparkplug_prune::policy::{Granularity, Policy};
use sparkplug_prune::routes::{Goal, Replay, RouteTrace, Thresholds, VisitBytes, L6_MEAN_ACTIVE};
use sparkplug_prune::savings::{bandwidth_rows, project, rows_markdown, StepModel};
use sparkplug_prune::source::{self, small_geom, FixtureSource};
use sparkplug_prune::{PruneError, Result};

#[derive(Parser)]
#[command(
    name = "sparkplug-prune",
    version,
    about = "Lossless dead-neuron pruning of MoE experts: census, prune packs, bit-exact parity; calibration of the router's pruning (CPU only)"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Count the dead hidden units of every expert and project the bytes a GB10 stops streaming
    Analyze(AnalyzeArgs),
    /// Compact the experts of a source into a prune pack
    Repack(RepackArgs),
    /// Check a prune pack: checksums and layout, and bit-exact parity against its source
    Verify(VerifyArgs),
    /// Prune sampled experts of a source in memory and check bit-exact parity, writing nothing
    Prove(ProveArgs),
    /// Print the header and the layers of a prune pack
    Inspect(InspectArgs),
    /// Print the GB10 step-model tables for a number of bytes saved per step, or for fewer routes a row
    Project(ProjectArgs),
    /// Find the router thresholds that keep fewer routes at the least divergence, from recorded routes (lever L6)
    Calibrate(CalibrateArgs),
    /// Write a synthetic SafeTensors checkpoint with planted dead units
    Fixture(FixtureArgs),
    /// Analyse, repack and verify synthetic experts of every payload kind
    Selftest(SelftestArgs),
}

fn parse_kind(s: &str) -> std::result::Result<PayloadKind, String> {
    PayloadKind::parse(s).ok_or_else(|| format!("unknown payload kind `{s}` (w25, mxfp4, int4, f16, bf16, f32)"))
}

fn parse_thresholds(s: &str) -> std::result::Result<Thresholds, String> {
    Thresholds::parse(s).map_err(|e| e.to_string())
}

fn parse_granularity(s: &str) -> std::result::Result<Granularity, String> {
    Granularity::parse(s).ok_or_else(|| format!("unknown granularity `{s}` (unit, aligned)"))
}

#[derive(Args)]
struct AnalyzeArgs {
    /// A SafeTensors checkpoint (directory or shard) or a .splug artifact; opened read-only
    source: PathBuf,
    /// Experts read per layer, evenly spaced (64 of 512 are the ids of tools/dead_units.py); all if absent
    #[arg(long, value_name = "N")]
    per_layer: Option<u32>,
    /// Call a column dead when no weight exceeds this magnitude (lossy above 0); exact zero if absent
    #[arg(long, value_name = "E")]
    epsilon: Option<f32>,
    /// Also read up_proj / gate_proj and count their all-zero rows (doubles the reads)
    #[arg(long)]
    companions: bool,
    /// Only these layer ids
    #[arg(long, value_delimiter = ',', value_name = "ID,…")]
    layers: Option<Vec<u32>>,
    /// Worker threads; keep it low on a machine that is serving
    #[arg(long, default_value_t = 4)]
    threads: usize,
    /// Also price the dead units in these payload kinds, e.g. w25 for an artifact converted from this checkpoint
    #[arg(long = "target", value_delimiter = ',', value_parser = parse_kind, value_name = "KIND,…")]
    targets: Vec<PayloadKind>,
    /// Write the full report and the projections as JSON
    #[arg(long, value_name = "FILE")]
    json: Option<PathBuf>,
}

#[derive(Args)]
struct RepackArgs {
    /// A SafeTensors checkpoint (directory or shard) or a .splug artifact; opened read-only
    source: PathBuf,
    /// The prune pack to write; it takes the place of an earlier pack, and of no other file
    #[arg(short, long, value_name = "FILE")]
    output: PathBuf,
    /// Write masks and index tables only, no compacted records
    #[arg(long)]
    masks_only: bool,
    /// unit: every dead unit goes, its row and (raw, MXFP4) its column; aligned: only whole dead scale groups
    #[arg(long, default_value = "unit", value_parser = parse_granularity)]
    granularity: Granularity,
    /// Leave an expert dense unless a visit then streams at least this many bytes fewer
    #[arg(long, default_value_t = 1, value_name = "BYTES")]
    min_gain: usize,
    /// Record every dead unit whatever it saves: masks to hand to another repack with --masks-from
    #[arg(long, requires = "masks_only", conflicts_with = "min_gain")]
    census: bool,
    /// Call a column dead when no weight exceeds this magnitude (needs --allow-lossy above 0)
    #[arg(long, value_name = "E", conflicts_with = "masks_from")]
    epsilon: Option<f32>,
    /// Take the dead units from this prune pack instead of scanning the records (matched by layer id and expert)
    #[arg(long, value_name = "PACK")]
    masks_from: Option<PathBuf>,
    /// Accept masks that change what an expert computes; the pack is then not flagged lossless
    #[arg(long)]
    allow_lossy: bool,
    /// Only these layer ids
    #[arg(long, value_delimiter = ',', value_name = "ID,…")]
    layers: Option<Vec<u32>>,
    #[arg(long, default_value_t = 4)]
    threads: usize,
    /// Alignment of every record: a power of two from 128 to 2097152
    #[arg(long, default_value_t = 128, value_name = "BYTES")]
    align_record: u32,
    /// After writing, evaluate this many experts per layer against the source, bit for bit
    #[arg(long, default_value_t = 2, value_name = "N")]
    verify: u32,
}

#[derive(Args)]
struct VerifyArgs {
    /// The prune pack
    pack: PathBuf,
    /// The source the pack was made from: enables the parity check
    #[arg(long, value_name = "PATH")]
    source: Option<PathBuf>,
    /// Experts evaluated per layer, evenly spaced; 0 evaluates all of them
    #[arg(long, default_value_t = 4, value_name = "N")]
    per_layer: u32,
    /// Random inputs per expert
    #[arg(long, default_value_t = 4)]
    inputs: usize,
    /// Experts routed together in the multi-expert check of each layer
    #[arg(long, default_value_t = 4)]
    routes: usize,
    #[arg(long, default_value_t = 0x5EED)]
    seed: u64,
    #[arg(long, default_value_t = 4)]
    threads: usize,
    /// Skip the hash of the records region
    #[arg(long)]
    index_only: bool,
}

#[derive(Args)]
struct ProveArgs {
    /// A SafeTensors checkpoint (directory or shard) or a .splug artifact; opened read-only
    source: PathBuf,
    /// Experts pruned and evaluated per layer, evenly spaced; 0 takes all of them
    #[arg(long, default_value_t = 4, value_name = "N")]
    per_layer: u32,
    /// unit or aligned, as for repack
    #[arg(long, default_value = "unit", value_parser = parse_granularity)]
    granularity: Granularity,
    /// Leave an expert dense unless a visit then streams at least this many bytes fewer
    #[arg(long, default_value_t = 1, value_name = "BYTES")]
    min_gain: usize,
    /// Only these layer ids
    #[arg(long, value_delimiter = ',', value_name = "ID,…")]
    layers: Option<Vec<u32>>,
    /// Random inputs per expert
    #[arg(long, default_value_t = 4)]
    inputs: usize,
    /// Experts routed together in the multi-expert check of each layer
    #[arg(long, default_value_t = 4)]
    routes: usize,
    #[arg(long, default_value_t = 0x5EED)]
    seed: u64,
    #[arg(long, default_value_t = 4)]
    threads: usize,
}

#[derive(Args)]
struct InspectArgs {
    /// The prune pack
    pack: PathBuf,
    /// Also print one expert: its entry, mask words and index table, as LAYER_ID:EXPERT
    #[arg(long, value_name = "LAYER:EXPERT")]
    expert: Option<String>,
}

#[derive(Args)]
struct ProjectArgs {
    /// Megabytes (10^6 bytes) a decode step stops streaming
    #[arg(long, value_name = "MB", conflicts_with_all = ["routed_share", "mean_active"])]
    saved_mb: Option<f64>,
    /// Or: the share of the routed-expert bytes removed, in percent
    #[arg(long, value_name = "PERCENT", conflicts_with = "mean_active")]
    routed_share: Option<f64>,
    /// Or: the routes a row keeps on average, 8.46 today; lever L6 has 7
    #[arg(long, value_name = "K")]
    mean_active: Option<f64>,
    /// Megabytes a step streams before; the reference point of SPEC.md §4.2 if absent
    #[arg(long, value_name = "MB")]
    step_mb: Option<f64>,
}

#[derive(Args)]
struct CalibrateArgs {
    /// Routes of a run before pruning, as JSON Lines: {"block": 3, "experts": [[17, …], …], "weights": [[0.93, …], …]}
    trace: PathBuf,
    /// The mean active k to come down to, with the least divergence; 7 if there is no --max-kl either
    #[arg(long, value_name = "K")]
    target_k: Option<f64>,
    /// The most that the route weights may diverge on average, in nats; without --target-k, the fewest routes within that
    #[arg(long, value_name = "NATS")]
    max_kl: Option<f64>,
    /// Look for nothing and score this setting, for example on texts that it was not calibrated on
    #[arg(long, value_name = "MIN_K:CUM_MASS", value_parser = parse_thresholds, conflicts_with_all = ["target_k", "max_kl"])]
    setting: Option<Thresholds>,
    /// Blocks whose routes are not pruned, as in the engine's --router-unpruned-blocks
    #[arg(long, value_delimiter = ',', default_value = "27", value_name = "ID,…")]
    unpruned_blocks: Vec<u32>,
    /// Also add up the bytes that the windows of the trace read of this prune pack
    #[arg(long, value_name = "PACK")]
    pack: Option<PathBuf>,
    /// Write the calibration and the comparison as JSON
    #[arg(long, value_name = "FILE")]
    json: Option<PathBuf>,
}

#[derive(Args)]
struct FixtureArgs {
    /// Directory to create
    dir: PathBuf,
    /// mxfp4 (packed, as the reference checkpoint), f16, bf16 or f32
    #[arg(long, default_value = "mxfp4", value_parser = parse_kind)]
    kind: PayloadKind,
    /// Routed layers
    #[arg(long, default_value_t = 2)]
    layers: u32,
    #[arg(long, default_value_t = 8)]
    experts: u32,
    #[arg(long, default_value_t = 256)]
    hidden: usize,
    #[arg(long, default_value_t = 64)]
    d_in: usize,
    #[arg(long, default_value_t = 64)]
    d_out: usize,
    /// Give the experts a gate_proj (raw kinds only)
    #[arg(long)]
    gated: bool,
    /// Also write a drafter layer, `mtp_layers.0`
    #[arg(long)]
    mtp: bool,
    /// Share of the hidden units to kill in a typical expert
    #[arg(long, default_value_t = 0.1)]
    dead: f32,
    /// Also write a synthetic route trace over the routed layers: 64 windows of 3 rows in each, a row with 10 routes or, of fewer experts, all
    #[arg(long, value_name = "FILE")]
    routes: Option<PathBuf>,
    #[arg(long, default_value_t = 1)]
    seed: u64,
}

#[derive(Args)]
struct SelftestArgs {
    /// Also run one layer of the reference expert shape (4096 × 768 → 768) in W25 and MXFP4
    #[arg(long)]
    reference_shape: bool,
    #[arg(long, default_value_t = 4)]
    threads: usize,
}

fn write_file(path: &Path, bytes: &[u8]) -> Result<()> {
    std::fs::write(path, bytes).map_err(|e| PruneError::io(path.display(), e))
}

/// Writes to standard output what a command has to say. One that takes no more, such as a file on a full
/// disk, is an error like any other. A reader that has seen enough (`| head`) is none: the command goes
/// on, and ends with the status of what it found.
fn print(text: &str) -> Result<()> {
    let mut out = std::io::stdout().lock();
    match out.write_all(text.as_bytes()).and_then(|()| out.flush()) {
        Err(e) if e.kind() != std::io::ErrorKind::BrokenPipe => Err(PruneError::io("stdout", e)),
        _ => Ok(()),
    }
}

/// Writes one line to standard error. If nobody takes it, there is nobody to tell.
fn log(line: impl std::fmt::Display) {
    let _ = writeln!(std::io::stderr(), "{line}");
}

/// The end of a command that has a report for people and, if a file is named for it, one for programs.
/// Both are tried: that one of them cannot be written does not cost the other, which took as long.
fn write_reports(text: &str, json: Option<&Path>, doc: impl FnOnce() -> serde_json::Value) -> Result<()> {
    let written = json.map_or(Ok(()), |path| -> Result<()> {
        write_file(path, serde_json::to_string_pretty(&doc()).expect("JSON values serialise").as_bytes())?;
        log(format_args!("wrote {}", path.display()));
        Ok(())
    });
    match (written, print(text)) {
        (Err(json), Err(stdout)) => Err(json.within(stdout)),
        (written, printed) => written.and(printed),
    }
}

/// Whether two names lead to one file. A detour, a symlink and a hard link do.
fn same_file(a: &Path, b: &Path) -> bool {
    let file = |p: &Path| std::fs::metadata(p).ok().map(|m| (m.dev(), m.ino()));
    file(a).is_some_and(|there| file(b) == Some(there))
}

/// Refuses an output that is one of the files this command reads. To be called before the work, at the end
/// of which that file would be gone.
fn keep_inputs(output: &Path, inputs: &[PathBuf]) -> Result<()> {
    match inputs.iter().find(|p| same_file(output, p)) {
        Some(input) => {
            Err(PruneError::invalid(format!("{} is an input of this command ({}): give the output another name", output.display(), input.display())))
        }
        None => Ok(()),
    }
}

fn cmd_analyze(a: AnalyzeArgs) -> Result<ExitCode> {
    let src = source::open(&a.source)?;
    log(src.describe());
    if let Some(json) = &a.json {
        keep_inputs(json, &src.files())?;
    }
    let opts = AnalyzeOptions {
        epsilon: a.epsilon,
        companions: a.companions,
        per_layer: a.per_layer,
        layers: a.layers,
        threads: a.threads,
        targets: a.targets,
        keep_masks: false,
    };
    let report = analyze(src.as_ref(), &opts)?;
    let mut text = report.to_markdown();
    let model = StepModel::C1_K2;
    let mut projections = Vec::new();
    // Routed experts in their own kind first (what a scan of these bytes proves), then in every
    // other kind that was asked for (a mask carried over to an artifact of that kind).
    let own: Vec<PayloadKind> = report.layers.iter().filter(|l| !l.is_drafter()).map(|l| l.kind).collect();
    let mut routed: Vec<Option<PayloadKind>> = vec![None];
    routed.extend(report.targets().into_iter().filter(|t| !own.contains(t)).map(Some));
    for target in routed {
        for granularity in Granularity::ALL {
            let p = project(&report, target, granularity, &model);
            text += &format!("\n{}\n", p.to_markdown(&model));
            projections.push(p.to_json());
        }
    }
    text += "Every projection assumes the experts of a layer are visited uniformly; a route census (ADR-012 E-M3) would replace that assumption.\n";
    write_reports(&text, a.json.as_deref(), || serde_json::json!({"analysis": report.to_json(), "projections": projections}))?;
    Ok(ExitCode::SUCCESS)
}

fn cmd_repack(a: RepackArgs) -> Result<ExitCode> {
    let src = source::open(&a.source)?;
    log(src.describe());
    let inputs: Vec<PathBuf> = src.files().into_iter().chain(a.masks_from.clone()).collect();
    keep_inputs(&a.output, &inputs)?;
    let opts = RepackOptions {
        policy: Policy { granularity: a.granularity, min_gain_bytes: a.min_gain, census: a.census },
        masks_only: a.masks_only,
        allow_lossy: a.allow_lossy,
        layers: a.layers.clone(),
        threads: a.threads,
        align_record: a.align_record,
    };
    let external = a.masks_from.as_deref().map(MappedPack::open).transpose()?;
    let external_view = external.as_ref().map(|m| m.view()).transpose()?;
    if let Some(v) = &external_view {
        v.verify_index()?;
    }
    let masks = match &external_view {
        Some(v) => MaskSource::Pack(v),
        None => MaskSource::Scan { epsilon: a.epsilon },
    };
    let report = repack(src.as_ref(), masks, &a.output, &opts)?;
    print(&format!("{}wrote {}\n", report.to_markdown(), a.output.display()))?;
    if a.verify == 0 {
        return Ok(ExitCode::SUCCESS);
    }
    let mapped = MappedPack::open(&a.output)?;
    let view = mapped.view()?;
    pool(a.threads)?.install(|| view.verify())?;
    let parity =
        verify_parity(src.as_ref(), &view, &ParityOptions { per_layer: Some(a.verify), threads: a.threads, layers: a.layers, ..ParityOptions::default() })?;
    print(&format!("\n{}", parity.to_markdown()))?;
    Ok(if parity.holds() { ExitCode::SUCCESS } else { ExitCode::from(2) })
}

fn cmd_verify(a: VerifyArgs) -> Result<ExitCode> {
    // `--index-only` without `--source` starts no pool, and takes 0 for no threads all the same.
    if a.threads == 0 {
        return Err(PruneError::invalid("0 threads do no work"));
    }
    let mapped = MappedPack::open(&a.pack)?;
    let view = mapped.view()?;
    view.verify_index()?;
    print("index: header, footer, tables, masks and index tables are consistent\n")?;
    if a.index_only {
        print("records: not hashed (--index-only)\n")?;
    } else {
        pool(a.threads)?.install(|| view.verify_records())?;
        print("records: BLAKE3, every record CRC32C and the zero padding hold\n")?;
    }
    let Some(path) = a.source else { return Ok(ExitCode::SUCCESS) };
    let src = source::open(&path)?;
    log(src.describe());
    let opts = ParityOptions {
        per_layer: (a.per_layer > 0).then_some(a.per_layer),
        inputs: a.inputs,
        routes: a.routes,
        seed: a.seed,
        threads: a.threads,
        layers: None,
    };
    let parity = verify_parity(src.as_ref(), &view, &opts)?;
    print(&parity.to_markdown())?;
    Ok(if parity.holds() { ExitCode::SUCCESS } else { ExitCode::from(2) })
}

fn cmd_prove(a: ProveArgs) -> Result<ExitCode> {
    let src = source::open(&a.source)?;
    log(src.describe());
    let policy = Policy { granularity: a.granularity, min_gain_bytes: a.min_gain, census: false };
    let opts = ParityOptions {
        per_layer: (a.per_layer > 0).then_some(a.per_layer),
        inputs: a.inputs,
        routes: a.routes,
        seed: a.seed,
        threads: a.threads,
        layers: a.layers,
    };
    let parity = prove_parity(src.as_ref(), &policy, &opts)?;
    let granularity = a.granularity.name();
    print(&format!("exactly-zero down_proj columns, {granularity} granularity, every plan checked lossless against its record\n{}", parity.to_markdown()))?;
    Ok(if parity.holds() { ExitCode::SUCCESS } else { ExitCode::from(2) })
}

fn cmd_inspect(a: InspectArgs) -> Result<ExitCode> {
    let mapped = MappedPack::open(&a.pack)?;
    let view = mapped.view()?;
    print(&describe_pack(&view)?)?;
    if let Some(spec) = a.expert {
        let parsed = spec.split_once(':').and_then(|(l, e)| Some((l.parse::<u32>().ok()?, e.parse::<u32>().ok()?)));
        let (layer_id, expert) = parsed.ok_or_else(|| PruneError::invalid(format!("`{spec}` is not LAYER_ID:EXPERT")))?;
        let layer = view.find_layer(layer_id).ok_or_else(|| PruneError::invalid(format!("the pack has no layer {layer_id}")))?;
        let x = layer.expert(expert)?;
        let e = x.entry;
        let mut text = format!(
            "\nlayer {layer_id} expert {expert}: {} live rows, {} stored columns in {} scale groups, flags {:#x}{}{}{}, record {} bytes at +{} (CRC32C {:08x}), source record CRC32C {:08x}\n",
            e.n_live,
            x.plan()?.n_cols(),
            e.n_groups,
            e.flags,
            if e.is_dense() { " dense" } else { "" },
            if e.is_empty() { " empty" } else { "" },
            if e.is_aligned() { " aligned" } else { "" },
            e.record_bytes,
            e.record_offset,
            e.record_crc32c,
            e.source_crc32c
        );
        text += "| block | units | mask word (bit i = unit 64·block + i is live) | row_base | group_base |\n|---:|---|---|---:|---:|\n";
        let ait = x.ait();
        for (b, w) in x.mask_words().iter().enumerate() {
            text += &format!("| {b} | {}..{} | {w:#018x} | {} | {} |\n", b * 64, b * 64 + 64, ait[b].row_base, ait[b].group_base);
        }
        let last = ait.last().expect("an index table has a totals entry");
        text += &format!("| total | | | {} | {} |\n", last.row_base, last.group_base);
        print(&text)?;
    }
    Ok(ExitCode::SUCCESS)
}

fn cmd_project(a: ProjectArgs) -> Result<ExitCode> {
    let mut model = StepModel::C1_K2;
    if let Some(mb) = a.step_mb {
        model.step_bytes = mb * 1e6;
        if !(model.step_bytes.is_finite() && model.step_bytes > 0.0) {
            return Err(PruneError::invalid(format!("a step streams {mb} MB: that is no step to project")));
        }
    }
    let mut text = String::new();
    let saved = match (a.saved_mb, a.routed_share, a.mean_active) {
        (Some(mb), ..) => mb * 1e6,
        (_, Some(percent), _) if !(0.0..=100.0).contains(&percent) => {
            return Err(PruneError::invalid(format!("{percent} % of the routed-expert bytes: a share is 0 to 100 %")));
        }
        (_, Some(percent), _) => percent / 100.0 * model.routed_bytes,
        (.., Some(k)) => {
            let now = model.mean_active;
            if !(1.0..=now).contains(&k) {
                return Err(PruneError::invalid(format!("a mean active k of {k}: it is {now} today, and a row keeps at least 1 route")));
            }
            let fewer = model.with_mean_active(k);
            text = format!(
                "mean active k {now} → {k}: {:.1} → {:.1} routed-expert records a step by the occupancy model\n\n",
                model.routed_records(),
                fewer.routed_records()
            );
            model.step_bytes - fewer.step_bytes
        }
        _ => return Err(PruneError::invalid("give --saved-mb, --routed-share or --mean-active")),
    };
    if !(0.0..=model.step_bytes).contains(&saved) {
        return Err(PruneError::invalid(format!("{:.1} MB saved of a step of {:.1} MB", saved / 1e6, model.step_bytes / 1e6)));
    }
    text += &format!(
        "GB10 projection, c1, K = {:.0}: a step of {:.1} MB that stops streaming {:.2} MB ({:.3}% of the step, {:.3}% of the {:.1} MB of routed experts)\n\n",
        model.draft_tokens,
        model.step_bytes / 1e6,
        saved / 1e6,
        100.0 * saved / model.step_bytes,
        100.0 * saved / model.routed_bytes,
        model.routed_bytes / 1e6
    );
    text += &rows_markdown(&model, &bandwidth_rows(&model, model.step_bytes, model.step_bytes - saved));
    print(&text)?;
    Ok(ExitCode::SUCCESS)
}

fn cmd_calibrate(a: CalibrateArgs) -> Result<ExitCode> {
    if let Some(json) = &a.json {
        let inputs: Vec<PathBuf> = a.pack.iter().chain([&a.trace]).cloned().collect();
        keep_inputs(json, &inputs)?;
    }
    let trace = RouteTrace::open(&a.trace)?;
    log(trace.describe());
    let replay = Replay::new(&trace, &a.unpruned_blocks)?;
    let visits = match &a.pack {
        Some(path) => {
            let mapped = MappedPack::open(path)?;
            let view = mapped.view()?;
            view.verify_index()?;
            Some(VisitBytes::of_pack(&view)?)
        }
        None => None,
    };
    let calibration = match a.setting {
        Some(_) => None,
        None => {
            let mean_active = a.target_k.or(a.max_kl.is_none().then_some(L6_MEAN_ACTIVE));
            Some(replay.calibrate(Goal { mean_active, max_kl: a.max_kl })?)
        }
    };
    let setting = a.setting.or(calibration.as_ref().map(|c| c.best.thresholds)).expect("a setting is given or looked for");
    let comparison = replay.compare(setting, visits.as_ref())?;
    let model = StepModel::C1_K2;
    let mut text = calibration.as_ref().map_or_else(String::new, |c| c.to_markdown() + "\n");
    text += &comparison.to_markdown(&model);
    let doc = || serde_json::json!({"calibration": calibration.as_ref().map(|c| c.to_json()), "comparison": comparison.to_json(&model)});
    write_reports(&text, a.json.as_deref(), doc)?;
    Ok(if calibration.is_some_and(|c| c.misses_target()) { ExitCode::from(2) } else { ExitCode::SUCCESS })
}

fn cmd_fixture(a: FixtureArgs) -> Result<ExitCode> {
    let geom = FfnGeom { hidden: a.hidden, d_in: a.d_in, d_out: a.d_out, gated: a.gated };
    geom.validate(a.kind)?;
    if a.layers == 0 || a.experts == 0 {
        return Err(PruneError::invalid("a fixture needs at least one layer and one expert"));
    }
    if !(0.0..=1.0).contains(&a.dead) {
        return Err(PruneError::invalid(format!("--dead {}: a share of the units is 0 to 1", a.dead)));
    }
    let mut layers: Vec<(String, LayerFixture)> =
        (0..a.layers).map(|i| (format!("layers.{i}"), LayerFixture::generate(i, a.kind, geom, a.experts as usize, a.seed, a.dead))).collect();
    if a.mtp {
        layers.push(("mtp_layers.0".to_string(), LayerFixture::generate(a.layers, a.kind, geom, a.experts as usize, a.seed ^ 0x4D54, a.dead)));
    }
    let shard = write_checkpoint(&a.dir, &layers)?;
    let dead: usize = layers.iter().map(|(_, l)| l.dead_units()).sum();
    print(&format!("wrote {}: {} layers × {} experts of {} {geom:?}, {dead} dead units planted\n", shard.display(), layers.len(), a.experts, a.kind))?;
    if let Some(path) = a.routes {
        if same_file(&path, &shard) {
            return Err(PruneError::invalid(format!("{} is the checkpoint that was just written: give the trace another name", path.display())));
        }
        // Three rows are a step with two drafts, and ten routes what the reference model has. The
        // drafter's layer is left out: its routes are never pruned.
        let blocks: Vec<u32> = (0..a.layers).collect();
        let trace = route_trace(&blocks, 64, 3, a.experts as usize, 10, a.seed)?;
        let mut text = Vec::new();
        trace.write(&mut text).map_err(|e| PruneError::io(path.display(), e))?;
        write_file(&path, &text)?;
        print(&format!("wrote {}: {}\n", path.display(), trace.describe()))?;
    }
    Ok(ExitCode::SUCCESS)
}

/// One self-test case: a synthetic layer set, repacked in memory and verified.
fn selftest_case(name: &str, src: &FixtureSource, opts: &RepackOptions, parity: &ParityOptions) -> Result<bool> {
    let planted: usize = src.fixtures().iter().map(|l| l.dead_units()).sum();
    let found = analyze(src, &AnalyzeOptions { threads: opts.threads, ..AnalyzeOptions::default() })?;
    let counted = found.dead_units_scaled() as usize;
    let (blob, report) = repack_to(src, MaskSource::Scan { epsilon: None }, std::io::Cursor::new(Vec::new()), opts)?;
    let blob = blob.into_inner();
    let view = PackView::parse(&blob)?;
    view.verify()?;
    let p = verify_parity(src, &view, parity)?;
    let ok =
        counted == planted && view.header().is_lossless() && p.holds() && p.reference_vs_pruned.is_bit_exact() && p.layer_reference_vs_pruned.is_bit_exact();
    print(&format!(
        "| {name} | {counted} of {planted} | {} → {} | {} | {} | {} |\n",
        report.dense_bytes(),
        report.compact_bytes(),
        if p.reference_vs_pruned.is_bit_exact() { format!("0 ULP over {}", p.reference_vs_pruned.outputs) } else { p.reference_vs_pruned.to_string() },
        if p.layer_reference_vs_pruned.is_bit_exact() {
            format!("0 ULP over {}", p.layer_reference_vs_pruned.outputs)
        } else {
            p.layer_reference_vs_pruned.to_string()
        },
        if ok { "PASS" } else { "FAIL" }
    ))?;
    Ok(ok)
}

fn cmd_selftest(a: SelftestArgs) -> Result<ExitCode> {
    print("| case | dead units found of planted | record bytes | pruned vs unpruned reference | routed slot sums | result |\n|---|---:|---:|---|---|---|\n")?;
    let mut ok = true;
    let parity = ParityOptions { per_layer: None, inputs: 4, routes: 6, threads: a.threads, ..ParityOptions::default() };
    for kind in PayloadKind::ALL {
        for gated in [false, true] {
            if gated && !kind.supports_gate() {
                continue;
            }
            for granularity in Granularity::ALL {
                for masks_only in [false, true] {
                    let geom = small_geom(kind, gated);
                    let src =
                        FixtureSource::new((0..2).map(|i| (format!("layers.{i}"), LayerFixture::generate(i, kind, geom, 6, 7 + i as u64, 0.3))).collect());
                    let opts =
                        RepackOptions { policy: Policy { granularity, ..Policy::default() }, masks_only, threads: a.threads, ..RepackOptions::default() };
                    let name = format!("{kind}{}, {}{}", if gated { " gated" } else { "" }, granularity.name(), if masks_only { ", masks only" } else { "" });
                    ok &= selftest_case(&name, &src, &opts, &parity)?;
                }
            }
        }
    }
    if a.reference_shape {
        for kind in [PayloadKind::W25Q2, PayloadKind::Mxfp4] {
            let src = FixtureSource::new(vec![("layers.5".to_string(), LayerFixture::generate(3, kind, FfnGeom::NEMOCHONK_EXPERT, 3, 11, 0.05))]);
            let opts = RepackOptions { threads: a.threads, ..RepackOptions::default() };
            let parity = ParityOptions { per_layer: None, inputs: 2, routes: 3, threads: a.threads, ..ParityOptions::default() };
            ok &= selftest_case(&format!("{kind}, 4096 × 768 → 768"), &src, &opts, &parity)?;
        }
    }
    print(if ok { "\nselftest: PASS\n" } else { "\nselftest: FAIL\n" })?;
    Ok(if ok { ExitCode::SUCCESS } else { ExitCode::from(2) })
}

fn main() -> ExitCode {
    let result = match Cli::parse().command {
        Command::Analyze(a) => cmd_analyze(a),
        Command::Repack(a) => cmd_repack(a),
        Command::Verify(a) => cmd_verify(a),
        Command::Prove(a) => cmd_prove(a),
        Command::Inspect(a) => cmd_inspect(a),
        Command::Project(a) => cmd_project(a),
        Command::Calibrate(a) => cmd_calibrate(a),
        Command::Fixture(a) => cmd_fixture(a),
        Command::Selftest(a) => cmd_selftest(a),
    };
    match result {
        Ok(code) => code,
        Err(e) => {
            log(format_args!("error: {e}"));
            ExitCode::FAILURE
        }
    }
}
