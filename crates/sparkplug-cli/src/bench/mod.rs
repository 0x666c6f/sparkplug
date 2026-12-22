//! `sparkplug bench` (API_AND_CLI.md §4): the suites that measure the gates of SPEC.md §10, each
//! handing back a [`report::Section`]; this module runs the ones asked for, prints them, writes
//! the JSON and Markdown reports, compares against a saved report and turns the gates into the
//! exit code of `--gate`.
//!
//! `decode`, `prefill` and `soak` run through the in-process engine or, with `--url`, over HTTP
//! against any OpenAI-compatible server. `cold-start` spawns `sparkplug serve`. `exactness` (G-X1)
//! compares two runs of one in-process engine. `kernels`, `parity` and `residency` measure the
//! device itself and exist in builds with the CUDA backend.
//!
//! `--k 0,1,2,auto` runs the decode suite once for each K ([`k`]).
//!
//! `--gate` exits 0 only when at least one gate was judged and all of them passed. A run no gate
//! applies to, or one that left the protocol of its gate, establishes nothing and exits 8.
mod coldstart;
mod decode;
#[cfg(feature = "cuda")]
mod device;
mod exactness;
pub mod http;
pub mod k;
mod prefill;
#[cfg(test)]
mod remote_tests;
pub mod report;
mod soak;
/// The stub server the `--url` tests run against, shared with `tests/`.
#[cfg(test)]
#[path = "../../tests/common/stub.rs"]
mod stub;
mod target;

use clap::ValueEnum;
use serde_json::{json, Value};
use sparkplug_core::cpu_affinity::CpuAffinity;

use crate::cli::{BenchArgs, EngineArgs, PrecaptureArg, Suite};
use crate::cpu_affinity;
use crate::fail::{Fail, Result, DEVICE_UNSUPPORTED, GATE_FAILED, IO, OK, UNCLASSIFIED, USAGE};
use k::K;
use report::{GateOutcome, Section};
use target::Remote;

/// Common words, each likely a single token to any tokenizer: the text of never-seen prompts.
pub(crate) const WORDS: [&str; 64] = [
    "the", "of", "and", "to", "in", "is", "that", "for", "it", "as", "was", "with", "be", "by", "on", "not", "he", "this", "are", "or", "his", "from", "at",
    "which", "but", "have", "an", "had", "they", "you", "were", "their", "one", "all", "we", "can", "her", "has", "there", "been", "if", "more", "when",
    "will", "would", "who", "so", "no", "out", "up", "said", "what", "its", "about", "than", "into", "them", "only", "other", "time", "new", "some", "could",
    "these",
];

/// SplitMix64: a deterministic stream for prompts and schedules.
pub(crate) struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Rng {
        Rng(seed)
    }

    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// A number in `0..n`.
    pub fn below(&mut self, n: u64) -> u64 {
        self.next() % n.max(1)
    }

    pub fn shuffle<T>(&mut self, v: &mut [T]) {
        for i in (1..v.len()).rev() {
            v.swap(i, self.below(i as u64 + 1) as usize);
        }
    }
}

/// `(min, median, max)`; the median of an even count is the mean of the middle two.
pub(crate) fn min_median_max(v: &[f64]) -> Option<(f64, f64, f64)> {
    let mut s: Vec<f64> = v.iter().copied().filter(|x| x.is_finite()).collect();
    s.sort_by(f64::total_cmp);
    let n = s.len();
    (n > 0).then(|| (s[0], if n % 2 == 1 { s[n / 2] } else { (s[n / 2 - 1] + s[n / 2]) / 2.0 }, s[n - 1]))
}

fn name_of<T: ValueEnum>(v: &T) -> String {
    v.to_possible_value().map(|p| p.get_name().to_string()).unwrap_or_default()
}

/// Every flag that shaped the run — never the API key — and the axis of K, if it had one.
fn config(a: &BenchArgs, axis: &[K]) -> Value {
    let e = &a.engine;
    let prompt = match (&a.prompt, &a.prompt_file) {
        (Some(_), _) => "flag".to_string(),
        (None, Some(f)) => format!("file:{}", f.display()),
        (None, None) => "builtin".into(),
    };
    json!({
        "suite": name_of(&a.suite), "url": a.url, "model": a.model, "gate": a.gate, "prompt": prompt,
        "max_tokens": a.max_tokens, "warm_passes": a.warm_passes, "seeds": a.seeds, "temperature": a.temperature,
        "prefill_tokens": a.prefill_tokens, "duration_s": a.duration, "max_concurrency": a.max_concurrency,
        "checkpoint_budget": a.checkpoint_budget, "no_cold_disk": a.no_cold_disk, "serve_args": a.serve_args,
        "k": (!axis.is_empty()).then(|| axis.iter().map(|k| k.json()).collect::<Vec<_>>()),
        "engine": {
            "backend": name_of(&e.backend), "profile": e.runtime_profile.name(), "max_context": e.max_context, "mtp_k": e.mtp_k,
            "residency": e.residency.name(), "mlock": name_of(&e.mlock), "expert_ring": e.expert_ring,
            "serial_start": e.serial_start, "router_min_k": e.router_min_k, "router_cum_mass": e.router_cum_mass,
            "router_unpruned_blocks": e.router_unpruned_blocks, "no_router_pruning": e.no_router_pruning, "no_head_screen": e.no_head_screen, "no_draft_screen": e.no_draft_screen, "no_dual_stream": e.no_dual_stream, "step_batch": e.step_batch, "mtp_full_batch": e.mtp_full_batch,
            "drafts": e.drafts.argv(),
            "head_audit": e.head_audit, "no_telemetry": e.no_telemetry, "precapture": name_of(&e.precapture),
            "packed_scales": e.packed_scales, "cpu_affinity": e.cpu_affinity.to_string(),
        },
    })
}

/// `--checkpoint-budget` and `--max-concurrency` as `serve` and `bench` default them.
const DEFAULT_CHECKPOINT_BUDGET: u64 = 4 << 30;
const DEFAULT_CONCURRENCY: u32 = 8;

/// What an in-process run changed of the default configuration, which SPEC.md §10 measures its gates
/// on "unless stated". Each of these flags has an environment variable too, and that one changes a
/// run without showing in its command. `own` are the flags the gate's protocol sets itself, `more`
/// the further flags that shape the suite. Where the weights are kept (`--residency`, `--mlock`) and
/// how the process starts is the machine's to choose.
fn off_default(e: &EngineArgs, own: &[&str], more: &[(&'static str, bool)]) -> Option<String> {
    let engine = [
        ("--max-context", e.max_context != 131_072),
        ("--mtp-k", !K::of(e).is_gated()),
        ("--router-min-k", e.router_min_k != 6),
        ("--router-cum-mass", e.router_cum_mass != 0.90),
        ("--router-unpruned-blocks", e.router_unpruned_blocks != [27]),
        ("--no-router-pruning", e.no_router_pruning),
        ("--packed-scales", e.packed_scales),
        ("--no-head-screen", e.no_head_screen),
        ("--no-draft-screen", e.no_draft_screen),
        ("--no-dual-stream", e.no_dual_stream),
        ("--step-batch", e.step_batch != sparkplug_core::engine::DEFAULT_STEP_BATCH),
        ("--mtp-full-batch", e.mtp_full_batch != 3),
        ("--head-audit", e.head_audit != sparkplug_core::engine::HeadConfig::default().audit_every),
        ("--precapture", e.precapture == PrecaptureArg::None),
        ("--expert-ring", e.expert_ring),
        ("--no-telemetry", e.no_telemetry),
        ("--cpu-affinity", e.cpu_affinity != CpuAffinity::Off),
    ];
    let drafts = e.drafts.changed();
    let changed: Vec<&str> = engine.iter().chain(&drafts).chain(more).filter(|(flag, changed)| *changed && !own.contains(flag)).map(|x| x.0).collect();
    (!changed.is_empty()).then(|| format!("the gate is measured at the default configuration, and this run changed {}", changed.join(", ")))
}

#[cfg(feature = "cuda")]
fn device_suite(a: BenchArgs) -> Result<u8> {
    let gate = a.gate;
    let judged = match a.suite {
        // Judges G-C0 itself.
        Suite::Residency => return crate::residency::run(a),
        Suite::Parity => device::parity(a)?,
        _ => device::kernels(a)?,
    };
    if gate {
        gate_exit(&[Section { gates: vec![judged], ..Section::default() }])
    } else {
        Ok(OK)
    }
}

#[cfg(not(feature = "cuda"))]
fn device_suite(a: BenchArgs) -> Result<u8> {
    Err(Fail::new(DEVICE_UNSUPPORTED, format!("bench --suite {} measures the CUDA backend: build with --features cuda", name_of(&a.suite))))
}

/// What `--gate` makes of a run.
fn gate_exit(sections: &[Section]) -> Result<u8> {
    match report::gate_outcome(sections) {
        GateOutcome::Passed(n) => {
            eprintln!("bench --gate: {n} gate(s) judged, all passed");
            Ok(OK)
        }
        GateOutcome::NoGates => Err(Fail::new(GATE_FAILED, "bench --gate: no gate applies to what was run, so none was judged")),
        GateOutcome::Failed(lines) => Err(Fail::new(GATE_FAILED, format!("bench --gate: {}", lines.join("\n")))),
        GateOutcome::Backend(lines) => {
            Err(Fail::new(DEVICE_UNSUPPORTED, format!("bench --gate: the gates of SPEC.md §10 are judged on the CUDA backend only\n{}", lines.join("\n"))))
        }
        GateOutcome::NotEstablished(lines) => Err(Fail::new(GATE_FAILED, format!("bench --gate: not established by this run\n{}", lines.join("\n")))),
    }
}

/// Refuses, before anything runs, an axis this suite or its target has no use for.
fn check_axis(a: &BenchArgs, axis: &[K]) -> Result<()> {
    if axis.is_empty() {
        return Ok(());
    }
    if !matches!(a.suite, Suite::Decode | Suite::All) {
        return Err(Fail::usage(format!("{} is the axis of the decode suite: it goes with --suite decode or all, not {}", k::AXIS, name_of(&a.suite))));
    }
    if a.url.is_some() {
        let server = Remote::connect(a)?;
        axis.iter().try_for_each(|k| server.takes(*k))
    } else {
        axis.iter().try_for_each(|k| k.configure(&mut a.engine.clone()))
    }
}

/// The decode suite once for each K of the axis, or once at the target's own K. In process each K gets
/// an engine of its own, which makes its section what `--mtp-k` alone would give; a server is asked for
/// it in every request.
fn decode_over(a: &mut BenchArgs, axis: &[K], temperature: f32, name: &str, emit: &mut dyn FnMut(Section)) -> Result<()> {
    if axis.is_empty() {
        emit(decode::run(a, None, temperature, name)?);
    }
    let (own, gated, mut side_by_side) = (a.engine.clone(), k::gated_of(axis), vec![]);
    for k in axis {
        if a.url.is_none() {
            // The engine's choice goes up to the command's own `--mtp-k`, not to the K before it.
            a.engine.mtp_k = own.mtp_k;
            k.configure(&mut a.engine)?;
        }
        let mut s = decode::run(a, Some(*k), temperature, &format!("{name}-k{k}"))?;
        // One K carries the gate, the one its users get. The others are there to be held against it, and
        // would leave every `--gate` open: no run follows the protocols of K = 0 and of K = 2 at once.
        if let Some(gated) = gated.filter(|g| g != k && !s.gates.is_empty()) {
            s.gates.clear();
            s.notes.push(format!("measured next to K = {gated}, which carries the gate"));
        }
        let rate = |of: &str| s.metrics.iter().find(|(name, _)| name.ends_with(of)).map_or("—".into(), |(_, v)| format!("{v:.1}"));
        side_by_side.push(format!("K = {k}: {} ({} decode)", rate("warm.tok_s_incl_ttft"), rate("warm.decode_tok_s")));
        emit(s);
        a.engine.trace_out = None;
    }
    if !side_by_side.is_empty() {
        println!("suite {name} over K, warm tok/s incl. TTFT: {}\n", side_by_side.join(" · "));
    }
    // One trace file holds one engine's run: the first.
    a.engine = EngineArgs { trace_out: None, ..own };
    Ok(())
}

/// The exactness suite within `--suite all`: its gate has its own prompts, whatever the other suites
/// were given.
fn exactness_of_all(a: &mut BenchArgs) -> Result<Section> {
    let (prompt, file) = (a.prompt.take(), a.prompt_file.take());
    let s = exactness::run(a);
    (a.prompt, a.prompt_file) = (prompt, file);
    s
}

pub fn run(mut a: BenchArgs) -> Result<u8> {
    if a.seeds.is_empty() {
        return Err(Fail::new(USAGE, "--seeds needs at least one seed"));
    }
    if let Some(dir) = &a.ref_dir {
        return Err(Fail::new(
            UNCLASSIFIED,
            format!("--ref-dir {}: model parity against reference logits is owed (CUDA_KERNELS.md §6.2); `--suite parity` runs the kernel half", dir.display()),
        ));
    }
    if matches!(a.suite, Suite::Kernels | Suite::Parity | Suite::Residency) {
        if a.url.is_some() {
            return Err(Fail::new(USAGE, format!("bench --suite {} is local only: it measures the device, not a server", name_of(&a.suite))));
        }
        return device_suite(a);
    }
    let axis = k::axis(&a.k)?;
    check_axis(&a, &axis)?;
    let started = report::Started::now();
    let config = config(&a, &axis);
    let mut sections: Vec<Section> = vec![];
    let mut emit = |s: Section| {
        println!("{}", s.text());
        sections.push(s);
    };
    let temperature = a.temperature;
    match a.suite {
        Suite::Decode => decode_over(&mut a, &axis, temperature, "decode", &mut emit)?,
        Suite::Prefill => emit(prefill::run(&a)?),
        Suite::ColdStart => emit(coldstart::run(&a)?),
        Suite::Soak => emit(soak::run(&a)?),
        Suite::Exactness => {
            if a.url.is_some() {
                return Err(Fail::new(USAGE, "bench --suite exactness is local only: it compares K = 0 and K = 2 on one engine"));
            }
            emit(exactness::run(&a)?)
        }
        _ => {
            decode_over(&mut a, &axis, temperature, "decode", &mut emit)?;
            if (temperature - 0.6).abs() > 1e-6 {
                decode_over(&mut a, &axis, 0.6, "decode-t0.6", &mut emit)?;
            }
            emit(prefill::run(&a)?);
            if a.url.is_none() {
                emit(coldstart::run(&a)?);
                emit(exactness_of_all(&mut a)?);
            }
            emit(soak::run(&a)?);
            println!(
                "suite all ran decode (temperature {} and 0.6), prefill, {}soak; kernels, parity and residency profile, shadow or reload the device and are run on their own{}\n",
                a.temperature,
                if a.url.is_none() { "cold-start, exactness, " } else { "" },
                if a.url.is_none() { "" } else { ", and cold-start and exactness need the artifact" }
            );
        }
    }
    // The report names the CPUs of the host, and not what `--cpu-affinity` left this thread of them.
    cpu_affinity::give_back();
    let run = report::Run { suite: &name_of(&a.suite), config, stamp: started.stamp() };
    let mut json = report::build(&run, &sections);
    let comparison = match &a.compare {
        Some(path) => {
            let text = std::fs::read_to_string(path).map_err(|e| Fail::new(IO, format!("--compare {}: {e}", path.display())))?;
            let old: Value = serde_json::from_str(&text).map_err(|e| Fail::new(USAGE, format!("--compare {}: not a bench report: {e}", path.display())))?;
            let c = report::compare(&old, &json, &path.display().to_string());
            println!("{}", c.text());
            json["compare"] = c.json.clone();
            Some(c)
        }
        None => None,
    };
    if let Some(path) = &a.report {
        std::fs::write(path, serde_json::to_string_pretty(&json).unwrap_or_default())
            .map_err(|e| Fail::new(IO, format!("--report {}: {e}", path.display())))?;
    }
    if let Some(path) = &a.report_md {
        std::fs::write(path, report::markdown(&json, &sections, comparison.as_ref()))
            .map_err(|e| Fail::new(IO, format!("--report-md {}: {e}", path.display())))?;
    }
    if a.gate {
        gate_exit(&sections)
    } else {
        Ok(OK)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_stream_is_deterministic_and_a_shuffle_keeps_every_element() {
        let (mut a, mut b) = (Rng::new(7), Rng::new(7));
        assert_eq!((0..8).map(|_| a.next()).collect::<Vec<_>>(), (0..8).map(|_| b.next()).collect::<Vec<_>>());
        assert_ne!(Rng::new(7).next(), Rng::new(8).next());
        assert!((0..1000).all(|_| a.below(10) < 10));
        let mut v: Vec<u32> = (0..100).collect();
        a.shuffle(&mut v);
        assert_ne!(v, (0..100).collect::<Vec<_>>());
        v.sort_unstable();
        assert_eq!(v, (0..100).collect::<Vec<_>>());
    }

    #[test]
    fn the_median_of_five_is_the_third() {
        assert_eq!(min_median_max(&[1.9, 1.7, 2.6, 1.8, 1.85]), Some((1.7, 1.85, 2.6)));
        assert_eq!(min_median_max(&[4.0, 1.0, 3.0, 2.0]), Some((1.0, 2.5, 4.0)));
        assert_eq!(min_median_max(&[f64::NAN, 2.0]), Some((2.0, 2.0, 2.0)));
        assert_eq!(min_median_max(&[]), None);
    }

    #[test]
    fn a_changed_flag_is_named_unless_the_gate_sets_it() {
        use clap::Parser;
        let off = |extra: &[&str], own: &[&str]| {
            let argv = ["sparkplug", "bench", "x.splug", "--suite", "decode"].iter().chain(extra);
            let crate::cli::Command::Bench(a) = crate::cli::Cli::parse_from(argv).command else { unreachable!() };
            assert_eq!((a.checkpoint_budget, a.max_concurrency), (DEFAULT_CHECKPOINT_BUDGET, DEFAULT_CONCURRENCY));
            off_default(&a.engine, own, &[])
        };
        assert_eq!(off(&[], &[]), None, "the flags' own defaults are the default configuration");
        assert_eq!(off(&["--step-batch", "16"], &[]), None);
        assert!(off(&["--step-batch", "9"], &[]).is_some());
        // What the machine chooses, and what only says where to write, changes nothing.
        assert_eq!(off(&["--residency", "pinned", "--mlock", "off", "--backend", "reference", "--trace-out", "t.jsonl", "--precapture", "all"], &[]), None);
        for flag in [
            &["--max-context", "4096"][..],
            &["--mtp-k", "0"],
            &["--router-min-k", "4"],
            &["--router-cum-mass", "0.8"],
            &["--router-unpruned-blocks", "3,27"],
            &["--no-router-pruning"],
            &["--no-head-screen"],
            &["--no-draft-screen"],
            &["--no-dual-stream"],
            &["--packed-scales"],
            &["--step-batch", "1"],
            &["--mtp-full-batch", "8"],
            &["--head-audit", "64"],
            &["--precapture", "none"],
            &["--expert-ring"],
            &["--no-telemetry"],
            &["--cpu-affinity", "auto"],
        ] {
            assert_eq!(off(flag, &[]), Some(format!("the gate is measured at the default configuration, and this run changed {}", flag[0])));
            assert_eq!(off(flag, &[flag[0]]), None, "the gate's own setting");
        }
        let two = off(&["--no-telemetry", "--mtp-k", "0", "--max-context", "64"], &["--mtp-k"]).unwrap();
        assert!(two.ends_with("changed --max-context, --no-telemetry"), "{two}");
        assert_eq!(off_default(&engine_defaults(), &[], &[("--serve-arg", true), ("--max-concurrency", false)]).unwrap().matches("--").count(), 1);
    }

    fn engine_defaults() -> EngineArgs {
        use clap::Parser;
        let crate::cli::Command::Bench(a) = crate::cli::Cli::parse_from(["sparkplug", "bench", "x.splug", "--suite", "soak"]).command else { unreachable!() };
        a.engine
    }

    #[test]
    fn the_configuration_names_every_flag_but_the_key() {
        use clap::Parser;
        let argv = [
            "sparkplug",
            "bench",
            "--url",
            "http://x:1",
            "--api-key",
            "sekrit",
            "--suite",
            "cold-start",
            "--seeds",
            "1,2",
            "--prefill-tokens",
            "64",
            "--mlock",
            "off",
        ];
        let crate::cli::Command::Bench(a) = crate::cli::Cli::parse_from(argv).command else { unreachable!() };
        let c = config(&a, &[]);
        assert_eq!((&c["k"], &config(&a, &[K::Fixed(0), K::Auto])["k"]), (&Value::Null, &json!([0, "auto"])));
        assert_eq!((c["suite"].as_str(), c["seeds"].to_string(), c["prefill_tokens"].to_string()), (Some("cold-start"), "[1,2]".into(), "[64]".into()));
        assert_eq!((c["engine"]["mlock"].as_str(), c["engine"]["backend"].as_str(), c["prompt"].as_str()), (Some("off"), Some("auto"), Some("builtin")));
        assert_eq!(c["engine"]["cpu_affinity"], "off");
        assert!(!c.to_string().contains("sekrit"));
    }

    #[test]
    fn the_configuration_names_the_runtime_profile_asked_for() {
        use clap::Parser;
        let asked = |extra: &[&str]| {
            let argv = ["sparkplug", "bench", "x.splug", "--suite", "decode"];
            let crate::cli::Command::Bench(a) = crate::cli::Cli::parse_from(argv.iter().chain(extra)).command else { unreachable!() };
            config(&a, &[])["engine"]["profile"].as_str().map(str::to_string)
        };
        assert_eq!(asked(&[]), Some("auto".into()), "what was asked for, not what the artifact resolved it to");
        assert_eq!(asked(&["--profile", "dense"]), Some("dense".into()));
    }
}
