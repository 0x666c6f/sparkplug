//! `sparkplug bench` (API_AND_CLI.md §4): the suites that measure the gates of SPEC.md §10, each
//! handing back a [`report::Section`]; this module runs the ones asked for, prints them, writes
//! the JSON and Markdown reports, compares against a saved report and turns the gates into the
//! exit code.
//!
//! `decode`, `prefill` and `soak` run through the in-process engine or, with `--url`, over HTTP
//! against any OpenAI-compatible server. `smoothness` is always the second kind, and judges no gate. `cold-start` spawns `sparkplug serve`. `exactness` (G-X1)
//! compares two runs of one in-process engine. `kernels`, `parity` and `residency` measure the
//! device itself and exist in builds with the CUDA backend.
//!
//! `--k 0,1,2,auto` runs the decode suite once for each K ([`k`]).
//!
//! A gate that was judged and failed ends the command with exit code 8, whatever it was asked for: a
//! caller that reads nothing but the exit code must not take FAIL for a success ([`verdict`]). `--gate`
//! asks for more, and exits 0 only when at least one gate was judged and all of them passed. A run no
//! gate applies to, or one that left the protocol of its gate, establishes nothing and exits 8 with it.
//!
//! What was measured is kept whatever fails after it. Where several things did, the exit code is that of
//! the gravest: a suite, then a gate, then a file that could not be written ([`outputs`]).
//!
//! Every engine that a run opens in this process is held against the memory of the machine first ([`room`]):
//! a run that has none left for the next one ends there, with exit code 5.
mod coldstart;
mod decode;
#[cfg(feature = "cuda")]
mod device;
mod exactness;
pub mod http;
pub mod k;
mod outputs;
mod prefill;
#[cfg(test)]
mod reasoning_tests;
#[cfg(test)]
mod remote_tests;
pub mod report;
mod room;
mod smoothness;
mod soak;
/// The stub server the `--url` tests run against, shared with `tests/`.
#[cfg(test)]
#[path = "../../tests/common/stub.rs"]
mod stub;
mod target;

use std::io::Write;

use clap::ValueEnum;
use serde_json::{json, Value};
use sparkplug_core::cpu_affinity::CpuAffinity;

use crate::cli::{BenchArgs, EngineArgs, PrecaptureArg, Suite};
use crate::cpu_affinity;
use crate::fail::{say, Fail, Result, DEVICE_UNSUPPORTED, GATE_FAILED, OK, OUT_OF_MEMORY, UNCLASSIFIED, USAGE};
use k::K;
use outputs::Results;
use report::{GateOutcome, Section};
use room::Room;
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
    let mut config = json!({
        "suite": name_of(&a.suite), "url": a.url, "model": a.model, "gate": a.gate, "prompt": prompt,
        "max_tokens": a.max_tokens, "warm_passes": a.warm_passes, "seeds": a.seeds, "temperature": a.temperature,
        "prefill_tokens": a.prefill_tokens, "duration_s": a.duration, "max_concurrency": a.max_concurrency,
        "checkpoint_budget": a.checkpoint_budget, "no_cold_disk": a.no_cold_disk, "serve_args": a.serve_args,
        "k": (!axis.is_empty()).then(|| axis.iter().map(|k| k.json()).collect::<Vec<_>>()),
        "engine": {
            "backend": name_of(&e.backend), "profile": e.runtime_profile.name(), "max_context": e.max_context, "mtp_k": e.mtp_k,
            "residency": e.residency.name(), "mlock": name_of(&e.mlock), "expert_ring": e.expert_ring,
            "serial_start": e.serial_start, "router_min_k": e.router_min_k, "router_cum_mass": e.router_cum_mass,
            "router_unpruned_blocks": e.router_unpruned_blocks, "no_router_pruning": e.no_router_pruning, "no_head_screen": e.no_head_screen, "no_draft_screen": e.no_draft_screen, "no_dual_stream": e.no_dual_stream, "mtp_reuse_selection": e.mtp_reuse_selection, "step_batch": e.step_batch, "mtp_full_batch": e.mtp_full_batch,
            "drafts": e.drafts.argv(),
            "head_audit": e.head_audit, "no_telemetry": e.no_telemetry, "precapture": name_of(&e.precapture),
            "packed_scales": e.packed_scales, "cpu_affinity": e.cpu_affinity.to_string(),
        },
    });
    config["streams"] = json!(a.streams);
    if a.record_decode_evidence {
        config["record_decode_evidence"] = json!(true);
    }
    // Null where they are off, as in a report from before they were named. (One more key is too many for `json!`.)
    let dir = &e.ssd_cache.dir;
    config["engine"]["ram_tier"] = json!((e.ram_tier > 0).then_some(e.ram_tier));
    config["engine"]["ssd_cache"] = json!(dir);
    config["engine"]["ssd_cache_budget"] = json!(dir.as_ref().map(|_| e.ssd_cache.budget));
    config["engine"]["on_demand_kv"] = json!(e.on_demand_kv);
    config["engine"]["vision"] = json!(e.vision.vision);
    config["engine"]["vision_cache_next_use"] = json!(e.vision.vision_cache_next_use.then_some(true));
    config["engine"]["vision_repetition_penalty"] = json!(e.vision.vision_repetition_penalty.then_some(true));
    config["engine"]["no_w2_columns"] = json!(e.no_w2_columns);
    config["engine"]["prefill_fp8"] = json!((!e.prefill_fp8.is_empty()).then(|| e.prefill_fp8.to_string()));
    config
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
        ("--no-w2-columns", e.no_w2_columns),
        ("--no-head-screen", e.no_head_screen),
        ("--no-draft-screen", e.no_draft_screen),
        ("--no-dual-stream", e.no_dual_stream),
        ("--mtp-reuse-selection", e.mtp_reuse_selection),
        ("--step-batch", e.step_batch != sparkplug_core::engine::DEFAULT_STEP_BATCH),
        ("--mtp-full-batch", e.mtp_full_batch != 3),
        ("--head-audit", e.head_audit != sparkplug_core::engine::HeadConfig::default().audit_every),
        ("--precapture", e.precapture == PrecaptureArg::None),
        ("--expert-ring", e.expert_ring),
        ("--on-demand-kv", e.on_demand_kv),
        ("--prefill-fp8", !e.prefill_fp8.is_empty()),
        ("--no-telemetry", e.no_telemetry),
        ("--cpu-affinity", e.cpu_affinity != CpuAffinity::Off),
        ("--ram-tier", e.ram_tier > 0),
        ("--ssd-cache", e.ssd_cache.dir.is_some()),
        ("--vision", e.vision.vision),
    ];
    let drafts = e.drafts.changed();
    let changed: Vec<&str> = engine.iter().chain(&drafts).chain(more).filter(|(flag, changed)| *changed && !own.contains(flag)).map(|x| x.0).collect();
    (!changed.is_empty()).then(|| format!("the gate is measured at the default configuration, and this run changed {}", changed.join(", ")))
}

#[cfg(feature = "cuda")]
fn device_suite(a: BenchArgs, room: &mut Room) -> Result<u8> {
    let demanded = a.gate;
    let judged = match a.suite {
        Suite::Residency => crate::residency::run(a)?,
        Suite::Parity => device::parity(a, room)?,
        _ => device::kernels(a, room)?,
    };
    verdict(&[Section { gates: vec![judged], ..Section::default() }], demanded).map(|()| OK)
}

#[cfg(not(feature = "cuda"))]
fn device_suite(a: BenchArgs, _: &mut Room) -> Result<u8> {
    Err(Fail::new(DEVICE_UNSUPPORTED, format!("bench --suite {} measures the CUDA backend: build with --features cuda", name_of(&a.suite))))
}

/// What the gates make of a run. One that failed fails the command, asked for or not. With `--gate` they are
/// `demanded`: then so does a run that established none.
fn verdict(sections: &[Section], demanded: bool) -> Result<()> {
    match report::gate_outcome(sections) {
        GateOutcome::Failed(lines) => Err(Fail::new(GATE_FAILED, format!("bench: {}", lines.join("\n")))),
        _ if !demanded => Ok(()),
        GateOutcome::Passed(n) => {
            say(format_args!("bench --gate: {n} gate(s) judged, all passed"));
            Ok(())
        }
        GateOutcome::NoGates => Err(Fail::new(GATE_FAILED, "bench --gate: no gate applies to what was run, so none was judged")),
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
/// it in every request. Those before one that fails, or that there is no memory for, are in `results`.
fn decode_over(a: &mut BenchArgs, axis: &[K], temperature: f32, name: &str, room: &mut Room, results: &mut Results) -> Result<()> {
    if axis.is_empty() {
        results.add(decode::run(a, None, temperature, name, room)?)?;
    }
    let (own, gated, mut side_by_side) = (a.engine.clone(), k::gated_of(axis), vec![]);
    let ended = axis.iter().enumerate().try_for_each(|(i, k)| -> Result<()> {
        if a.url.is_none() {
            // The engine's choice goes up to the command's own `--mtp-k`, not to the K before it.
            a.engine.mtp_k = own.mtp_k;
            k.configure(&mut a.engine)?;
        }
        let mut s = decode::run(a, Some(*k), temperature, &format!("{name}-k{k}"), room).map_err(|f| {
            let mut f = during(&format!("K = {k}"))(f);
            if f.code == OUT_OF_MEMORY && room.is_used() {
                let left = axis[i..].iter().map(K::to_string).collect::<Vec<_>>().join(",");
                f.message += &format!("; --suite decode --temperature {temperature} {} {left} measures the rest of the axis in a process of its own", k::AXIS);
            }
            f
        })?;
        // One K carries the gate, the one its users get. The others are there to be held against it, and
        // would leave every `--gate` open: no run follows the protocols of K = 0 and of K = 2 at once.
        if let Some(gated) = gated.filter(|g| g != k && !s.gates.is_empty()) {
            s.gates.clear();
            s.notes.push(format!("measured next to K = {gated}, which carries the gate"));
        }
        let rate = |of: &str| s.metrics.iter().find(|(name, _)| name.ends_with(of)).map_or("—".into(), |(_, v)| format!("{v:.1}"));
        side_by_side.push(format!("K = {k}: {} ({} decode)", rate("warm.tok_s_incl_ttft"), rate("warm.decode_tok_s")));
        results.add(s)?;
        a.engine.trace_out = None;
        Ok(())
    });
    // Whatever ended the axis, those that ran can be compared.
    let printed =
        if side_by_side.is_empty() { Ok(()) } else { results.print(&format!("suite {name} over K, warm tok/s incl. TTFT: {}\n", side_by_side.join(" · "))) };
    // One trace file holds one engine's run: the first.
    a.engine = EngineArgs { trace_out: None, ..own };
    ended.and(printed)
}

/// The exactness suite within `--suite all`: its gate has its own prompts, whatever the other suites
/// were given.
fn exactness_of_all(a: &mut BenchArgs, room: &mut Room) -> Result<Section> {
    let (prompt, file) = (a.prompt.take(), a.prompt_file.take());
    let s = exactness::run(a, room);
    (a.prompt, a.prompt_file) = (prompt, file);
    s
}

/// Says of a failure which part of the run it ended.
fn during(part: &str) -> impl FnOnce(Fail) -> Fail + '_ {
    move |f| Fail::new(f.code, format!("{part}: {}", f.message))
}

/// Runs what `--suite` asks for. When a suite fails, those before it are in `results`.
fn suites(a: &mut BenchArgs, axis: &[K], room: &mut Room, results: &mut Results) -> Result<()> {
    let temperature = a.temperature;
    match a.suite {
        Suite::Decode => decode_over(a, axis, temperature, "decode", room, results),
        Suite::Prefill => results.add(prefill::run(a, room)?),
        Suite::ColdStart => results.add(coldstart::run(a)?),
        Suite::Soak => results.add(soak::run(a, room)?),
        Suite::Smoothness => results.add(smoothness::run(a)?),
        Suite::Exactness if a.url.is_some() => Err(Fail::usage("bench --suite exactness is local only: it compares K = 0 and K = 2 on one engine")),
        Suite::Exactness => results.add(exactness::run(a, room)?),
        _ => {
            decode_over(a, axis, temperature, "decode", room, results).map_err(during("decode"))?;
            if (temperature - 0.6).abs() > 1e-6 {
                decode_over(a, axis, 0.6, "decode-t0.6", room, results).map_err(during("decode-t0.6"))?;
            }
            results.add(prefill::run(a, room).map_err(during("prefill"))?)?;
            if a.url.is_none() {
                results.add(coldstart::run(a).map_err(during("cold-start"))?)?;
                results.add(exactness_of_all(a, room).map_err(during("exactness"))?)?;
            }
            results.add(soak::run(a, room).map_err(during("soak"))?)?;
            results.print(&format!(
                "suite all ran decode (temperature {} and 0.6), prefill, {}soak; kernels, parity and residency profile, shadow or reload the device and are run on their own, as is smoothness{}\n",
                a.temperature,
                if a.url.is_none() { "cold-start, exactness, " } else { "" },
                if a.url.is_none() { "" } else { ", and cold-start and exactness need the artifact" }
            ))
        }
    }
}

/// The end of a run in which more than one thing may have failed, the gravest first: every failure is said, and the
/// exit code is that of the first.
fn conclude(failures: impl IntoIterator<Item = Fail>) -> Result<u8> {
    let failures: Vec<Fail> = failures.into_iter().collect();
    match failures.first() {
        Some(first) => Err(Fail::new(first.code, failures.iter().map(|f| f.message.as_str()).collect::<Vec<_>>().join("\n"))),
        None => Ok(OK),
    }
}

pub fn run(a: BenchArgs) -> Result<u8> {
    run_on(a, &mut Room::new(), &mut std::io::stdout())
}

/// [`run`], with this room for its engines and its text to `stdout`.
fn run_on(mut a: BenchArgs, room: &mut Room, stdout: &mut dyn Write) -> Result<u8> {
    exactness::check_digest_args(&a)?;
    if a.record_decode_evidence && (!matches!(a.suite, Suite::Decode) || a.temperature != 0.0 || a.k.len() > 1) {
        return Err(Fail::new(USAGE, "--record-decode-evidence requires one local greedy decode configuration"));
    }
    if a.seeds.is_empty() {
        return Err(Fail::new(USAGE, "--seeds needs at least one seed"));
    }
    if let Some(dir) = &a.ref_dir {
        return Err(Fail::new(
            UNCLASSIFIED,
            format!("--ref-dir {}: model parity against reference logits is owed (CUDA_KERNELS.md §6.2); `--suite parity` runs the kernel half", dir.display()),
        ));
    }
    let of_the_device = matches!(a.suite, Suite::Kernels | Suite::Parity | Suite::Residency);
    if of_the_device && a.url.is_some() {
        return Err(Fail::new(USAGE, format!("bench --suite {} is local only: it measures the device, not a server", name_of(&a.suite))));
    }
    let saved = outputs::check(&a)?;
    if of_the_device {
        return device_suite(a, room);
    }
    let axis = k::axis(&a.k)?;
    check_axis(&a, &axis)?;
    let started = report::Started::now();
    let config = config(&a, &axis);
    let mut results = Results::new(&a, stdout);
    let mut ended = suites(&mut a, &axis, room, &mut results);
    // The report names the CPUs of the host, and not what `--cpu-affinity` left this thread of them.
    cpu_affinity::give_back();
    let run = report::Run { suite: &name_of(&a.suite), config, stamp: started.stamp(), incomplete: ended.as_ref().err() };
    let written = results.report(&a, &run, saved.as_ref());
    if let (Err(f), false) = (&mut ended, written.is_empty()) {
        let measured: Vec<&str> = results.sections.iter().map(|s| s.name.as_str()).collect();
        f.message += &format!("\nmeasured before that, and in {}: {}", written.join(" and "), measured.join(", "));
    }
    // A run that ended early has not established what `--gate` asks for, and says why it ended.
    let gates = verdict(&results.sections, a.gate && ended.is_ok()).err();
    conclude(ended.err().into_iter().chain(gates).chain(results.lost))
}

#[cfg(test)]
mod tests {
    use super::room::tests::{machine, GIB};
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
    fn every_failure_is_said_and_the_gravest_has_the_exit_code() {
        assert!(matches!(conclude([]), Ok(OK)));
        let late = Fail::new(6, "--report r.json: No space left on device");
        let e = conclude([during("soak")(Fail::new(9, "the device is gone")), late.clone()]).unwrap_err();
        assert_eq!((e.code, e.message.as_str()), (9, "soak: the device is gone\n--report r.json: No space left on device"));
        assert_eq!(conclude([late]).unwrap_err().code, 6);
    }

    /// Each suite judges its gates in its own way, and all of them come to their exit code here: those of
    /// the device by [`device_suite`], the others by [`run_on`].
    #[test]
    fn a_failed_gate_of_any_suite_is_exit_code_8_with_and_without_the_flag() {
        use report::{Cmp, Criterion, Gate, Why};
        let gate = |id: &'static str, value: f64, why: Option<Why>| {
            Gate::new(id, "a bound", vec![Criterion::new("what it bounds", value, Cmp::AtMost, 1.0, "").withheld(why)])
        };
        let of = |name: &str, gates: Vec<Gate>| Section { name: name.into(), gates, ..Section::default() };
        let code = |sections: &[Section], demanded: bool| verdict(sections, demanded).map_or_else(|f| (f.code, f.message), |()| (OK, String::new()));
        for suite in Suite::value_variants() {
            let ids: &[&'static str] = match suite {
                Suite::Decode => &["G-D0", "G-D1", "G-D2"],
                Suite::Prefill => &["G-P1", "G-P2"],
                Suite::ColdStart => &["G-C3"],
                Suite::Kernels => &["G-D0"],
                Suite::Parity => &["G-N1"],
                Suite::Residency => &["G-C0"],
                Suite::Soak => &["G-S1"],
                Suite::Exactness => &["G-X1"],
                // It has figures only, and no gate.
                Suite::Smoothness => continue,
                Suite::All => &["G-D1", "G-D2", "G-P1", "G-P2", "G-C3", "G-X1", "G-S1"],
            };
            let name = name_of(suite);
            for failed in ids {
                // Among others that passed, or that nobody could judge.
                for (others, why) in [(0.0, None), (0.0, Some(Why::Backend)), (0.0, Some(Why::Protocol("too short".into())))] {
                    let sections: Vec<Section> =
                        ids.iter().map(|id| of(&name, vec![if id == failed { gate(id, 2.0, None) } else { gate(id, others, why.clone()) }])).collect();
                    for demanded in [false, true] {
                        let (exit, says) = code(&sections, demanded);
                        assert_eq!(exit, GATE_FAILED, "--suite {name}, --gate {demanded}: {says}");
                        assert!(says.starts_with(&format!("bench: gate {failed} (a bound): FAIL")) && says.matches("gate G-").count() == 1, "{says}");
                    }
                }
            }
            // What did not fail is only held against a run that was asked to establish it.
            for (gates, demanded) in [
                (vec![gate(ids[0], 0.0, None)], OK),
                (vec![gate(ids[0], 2.0, Some(Why::Protocol("too short".into())))], GATE_FAILED),
                (vec![gate(ids[0], 2.0, Some(Why::Backend))], DEVICE_UNSUPPORTED),
                (vec![], GATE_FAILED),
            ] {
                let sections = [of(&name, gates)];
                assert_eq!((code(&sections, false).0, code(&sections, true).0), (OK, demanded), "--suite {name}: {:?}", sections[0].gates);
            }
        }
    }

    /// What became of a run on a machine with this much memory available before each of its engines.
    struct Ended {
        run: std::result::Result<u8, (u8, String)>,
        text: String,
        /// `--report` and `--report-md`, if they were written.
        report: Option<Value>,
        markdown: Option<String>,
        files: [String; 2],
    }

    /// Real engines of the tiny artifact on the reference backend. That one gives its memory back, so the machine only says
    /// that it is gone.
    fn run_of(suite: &str, available: &[u64], flags: &[&str]) -> Ended {
        use clap::Parser;
        let dir = tempfile::tempdir().unwrap();
        let (_, made) = sparkplug_format::fixture::build_artifact(&dir.path().join("checkpoint"), 7, sparkplug_core::RecipeId::W25_INT4_MXFP8).unwrap();
        let files = ["r.json", "r.md"].map(|name| dir.path().join(name).display().to_string());
        let artifact = made.output.display().to_string();
        let mut argv = vec!["sparkplug", "bench", &artifact, "--suite", suite, "--report", &files[0], "--report-md", &files[1]];
        argv.extend(["--backend", "reference", "--max-context", "1024", "--max-tokens", "4", "--passes", "1", "--prompt", "One two"]);
        let crate::cli::Command::Bench(a) = crate::cli::Cli::parse_from(argv.iter().chain(flags)).command else { unreachable!() };
        let mut text = vec![];
        let run = run_on(a, &mut Room::on(machine(available)), &mut text).map_err(|f| (f.code, f.message));
        let [report, markdown] = files.each_ref().map(|path| std::fs::read_to_string(path).ok());
        Ended { run, text: String::from_utf8(text).unwrap(), report: report.map(|r| serde_json::from_str(&r).unwrap()), markdown, files }
    }

    fn measured(e: &Ended) -> Vec<&str> {
        e.report.as_ref().unwrap()["suites"].as_object().unwrap().keys().map(String::as_str).collect()
    }

    #[test]
    fn a_sweep_ends_before_the_k_there_is_no_memory_for_and_keeps_the_others() {
        let e = run_of("decode", &[50 * GIB, 30 * GIB, 4 * GIB], &["--k", "0,1,2,auto"]);
        let why = "K = 2: not enough memory for another engine: 6.00 GiB have to stay free, and 4.00 GiB are available; it was 50.00 GiB before the first \
                   engine of this run, and what its engines took may be held until the process ends; --suite decode --temperature 0 --k 2,auto measures the \
                   rest of the axis in a process of its own";
        let kept = format!("\nmeasured before that, and in {} and {}: decode-k0, decode-k1", e.files[0], e.files[1]);
        assert_eq!(e.run, Err((OUT_OF_MEMORY, format!("{why}{kept}"))));
        // Both reports have the two that ran, and say what ended the run.
        let r = e.report.as_ref().unwrap();
        assert_eq!((measured(&e), &r["incomplete"]), (vec!["decode-k0", "decode-k1"], &json!({"exit_code": 5, "why": why})));
        assert_eq!((r["verdict"].as_str(), r["config"]["k"].to_string()), (Some("not_judged"), r#"[0,1,2,"auto"]"#.into()), "and what was asked for");
        for k in ["k0", "k1"] {
            assert!(r["metrics"][format!("decode-{k}.warm.tok_s_incl_ttft")].as_f64().unwrap() > 0.0, "{}", r["metrics"]);
        }
        let markdown = e.markdown.as_ref().unwrap();
        assert!(markdown.contains(&format!("\n| incomplete | {why} (exit code 5) |\n")), "{markdown}");
        assert!(markdown.contains("## Suite `decode-k1`") && !markdown.contains("## Suite `decode-k2`"), "{markdown}");
        // So does stdout, with the two side by side.
        let last = e.text.trim_end().lines().last().unwrap();
        assert!(last.starts_with("suite decode over K, warm tok/s incl. TTFT: K = 0: ") && last.contains(" · K = 1: "), "{}", e.text);
        assert!(!last.contains("K = 2"), "{last}");
    }

    #[test]
    fn a_single_explicit_k_keeps_the_section_name_on_gates_and_metrics() {
        let e = run_of("decode", &[6 * GIB], &["--k", "2", "--record-decode-evidence"]);
        assert_eq!(e.run, Ok(OK));
        let r = e.report.unwrap();
        assert_eq!(r["suite"], "decode");
        assert_eq!(r["config"]["k"], json!([2]));
        assert!(r.get("suites").is_none());
        assert_eq!(r["gates"][0]["suite"], "decode-k2");
        assert!(r["metrics"]["decode-k2.warm.tok_s_incl_ttft"].is_number());
        assert!(r["passes"][1]["timed_ids"].is_array());
    }

    #[test]
    fn a_sweep_with_the_memory_for_every_engine_is_whole() {
        let e = run_of("decode", &[6 * GIB; 3], &["--k", "0,1,2"]);
        assert_eq!((&e.run, measured(&e)), (&Ok(OK), vec!["decode-k0", "decode-k1", "decode-k2"]));
        assert!(e.report.as_ref().unwrap().get("incomplete").is_none() && e.text.contains(" · K = 2: "), "{}", e.text);
    }

    /// Nothing was measured, so nothing is written. Another process would find no more memory than this one.
    #[test]
    fn a_machine_that_is_full_from_the_start_gets_no_engine() {
        for (flags, at) in [(&["--k", "0,1"][..], "K = 0: "), (&[], "")] {
            let e = run_of("decode", &[4 * GIB], flags);
            let why = "not enough memory for an engine: 6.00 GiB have to stay free, and 4.00 GiB are available; stop what else uses the memory \
                       (nvidia-smi lists other model servers)";
            assert_eq!(e.run, Err((OUT_OF_MEMORY, format!("{at}{why}"))));
            assert!(e.text.is_empty() && e.report.is_none() && e.markdown.is_none(), "{}", e.text);
        }
    }

    /// The engines of all suites are in one process. What an axis is told goes on where it was, at its own temperature.
    #[test]
    fn every_suite_looks_at_the_memory_that_those_before_it_left() {
        let all = ["--prefill-tokens", "64", "--k", "0,1"];
        let ended = |available: &[u64]| {
            let e = run_of("all", available, &all);
            let (code, says) = e.run.clone().unwrap_err();
            assert_eq!((code, e.report.as_ref().unwrap()["incomplete"]["exit_code"].as_u64()), (OUT_OF_MEMORY, Some(5)), "{says}");
            (says, measured(&e).join(" "))
        };
        let (says, kept) = ended(&[50 * GIB, 30 * GIB, 4 * GIB]);
        assert!(says.starts_with("decode-t0.6: K = 0: not enough memory for another engine: ") && kept == "decode-k0 decode-k1", "{says}: {kept}");
        assert!(says.contains("; --suite decode --temperature 0.6 --k 0,1 measures the rest of the axis in a process of its own\n"), "{says}");
        let (says, kept) = ended(&[50 * GIB, 30 * GIB, 20 * GIB, 10 * GIB, 4 * GIB]);
        assert!(says.starts_with("prefill: not enough memory for another engine: ") && !says.contains("--k "), "{says}");
        assert_eq!(kept, "decode-k0 decode-k1 decode-t0.6-k0 decode-t0.6-k1");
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
            &["--mtp-reuse-selection"],
            &["--packed-scales"],
            &["--step-batch", "1"],
            &["--mtp-full-batch", "8"],
            &["--head-audit", "64"],
            &["--precapture", "none"],
            &["--expert-ring"],
            &["--prefill-fp8", "all"],
            &["--no-telemetry"],
            &["--cpu-affinity", "auto"],
            &["--ram-tier", "1GiB"],
            &["--ssd-cache", "/a/cache"],
            &["--vision"],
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
        assert_eq!(c["engine"]["vision"], false);
        assert!(["ram_tier", "ssd_cache", "ssd_cache_budget"].iter().all(|key| c["engine"][key].is_null()), "{c}");
        let tiers = ["--ram-tier", "1MiB", "--ssd-cache", "/a/cache", "--ssd-cache-budget", "2MiB"];
        let crate::cli::Command::Bench(a) = crate::cli::Cli::parse_from(argv.iter().chain(&tiers)).command else { unreachable!() };
        let e = &config(&a, &[])["engine"];
        assert_eq!((&e["ram_tier"], &e["ssd_cache"], &e["ssd_cache_budget"]), (&json!(1 << 20), &json!("/a/cache"), &json!(2 << 20)));
        assert!(!c.to_string().contains("sekrit"));
    }

    #[test]
    fn picture_cache_policy_is_compared_to_default_and_older_reports() {
        use clap::Parser;
        let saved = |extra: &[&str]| {
            let argv = ["sparkplug", "bench", "x.splug", "--suite", "cold-start", "--vision"];
            let crate::cli::Command::Bench(a) = crate::cli::Cli::parse_from(argv.iter().chain(extra)).command else { unreachable!() };
            let run = report::Run {
                suite: "cold-start",
                config: config(&a, &[]),
                stamp: report::Stamp { started_unix: 0, elapsed_s: 0.0, host_load: [Value::Null, Value::Null] },
                incomplete: None,
            };
            report::build(&run, &[])
        };
        let off = saved(&[]);
        let on = saved(&["--vision-cache-next-use"]);
        let key = "vision_cache_next_use";
        assert_eq!(off["config"]["engine"].get(key), Some(&Value::Null));
        assert_eq!(on["config"]["engine"][key], true);
        assert!(report::markdown(&off, &[], None).contains("| vision cache next use (requested) | off |"));
        assert!(report::markdown(&on, &[], None).contains("| vision cache next use (requested) | on |"));

        let mut old = off.clone();
        old["config"]["engine"].as_object_mut().unwrap().remove(key).unwrap();
        let compare = |saved: &Value, current: &Value| report::compare(saved, current, "saved.json").differences;
        assert!(compare(&old, &off).is_empty());
        assert_eq!(compare(&off, &on), ["config.engine.vision_cache_next_use: — → true"]);
        assert_eq!(compare(&old, &on), compare(&off, &on));
        assert_eq!(compare(&on, &off), ["config.engine.vision_cache_next_use: true → —"]);
    }

    #[test]
    fn reports_distinguish_all_four_vision_settings() {
        use clap::Parser;
        const EVICTION: &str = "vision_cache_next_use";
        const REPETITION: &str = "vision_repetition_penalty";
        let settings = [(false, false), (true, false), (false, true), (true, true)];
        let reports = settings.map(|(next_use, repetition)| {
            let mut argv = vec!["sparkplug", "bench", "x.splug", "--suite", "cold-start", "--vision"];
            argv.extend(next_use.then_some("--vision-cache-next-use"));
            argv.extend(repetition.then_some("--vision-repetition-penalty"));
            let crate::cli::Command::Bench(a) = crate::cli::Cli::parse_from(argv).command else { unreachable!() };
            let run = report::Run {
                suite: "cold-start",
                config: config(&a, &[]),
                stamp: report::Stamp { started_unix: 0, elapsed_s: 0.0, host_load: [Value::Null, Value::Null] },
                incomplete: None,
            };
            let saved = report::build(&run, &[]);
            let engine = &saved["config"]["engine"];
            assert_eq!(engine.get(EVICTION), Some(&json!(next_use.then_some(true))));
            assert_eq!(engine.get(REPETITION), Some(&json!(repetition.then_some(true))));
            let mode = if repetition { "on" } else { "off" };
            assert!(report::markdown(&saved, &[], None).contains(&format!("| vision repetition penalty (requested) | {mode} |")));
            saved
        });
        let compare = |a: &Value, b: &Value| report::compare(a, b, "saved.json").differences;
        let mut legacy = reports[0].clone();
        let engine = legacy["config"]["engine"].as_object_mut().unwrap();
        engine.remove(EVICTION);
        engine.remove(REPETITION);
        assert!(compare(&legacy, &reports[0]).is_empty());
        let display = |enabled| if enabled { "true" } else { "—" };
        for (i, &(old_e, old_r)) in settings.iter().enumerate() {
            for (j, &(new_e, new_r)) in settings.iter().enumerate().skip(i + 1) {
                let expected: Vec<_> = [(EVICTION, old_e, new_e), (REPETITION, old_r, new_r)]
                    .into_iter()
                    .filter(|&(_, old, new)| old != new)
                    .map(|(key, old, new)| format!("config.engine.{key}: {} → {}", display(old), display(new)))
                    .collect();
                assert_eq!(compare(&reports[i], &reports[j]), expected);
            }
        }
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
