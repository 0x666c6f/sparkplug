//! The memory a start takes, and whether the machine has it.
//!
//! A server that starts on a machine whose memory something else has filled may come up and answer nonsense
//! (docs/M2_NOTES.md §11, item 5). So `serve` holds its plan against what is available before it takes any of
//! it, and `doctor` says the same without starting. `bench` looks before each of its engines (`bench::room`).
use sparkplug_core::backend::ExpertRing;
use sparkplug_core::engine::{control_bytes, EngineConfig};
use sparkplug_core::profile::ResolvedProfile;
use sparkplug_core::speculation::{program_rows, Operands};
use sparkplug_core::state::MAX_PASS_CHECKPOINTS;
use sparkplug_core::telemetry::{MemInfo, Telemetry};
use sparkplug_core::{Limits, ModelArch};
use sparkplug_format::reader::MmapStore;

use crate::cli::EngineArgs;
use crate::fail::{Fail, Result, OUT_OF_MEMORY};
use crate::model::PoolArgs;

/// `29.61 GiB`, `3.2 MiB`.
pub fn size(bytes: u64) -> String {
    match bytes as f64 / (1u64 << 20) as f64 {
        mib if mib >= 1024.0 => format!("{:.2} GiB", mib / 1024.0),
        mib => format!("{mib:.1} MiB"),
    }
}

/// The memory `serve` takes before its first request, by the formulas of `HostStatePool::new` and of
/// the engine's start. Left out: the draft head's screen (some 40 MiB) and what CUDA keeps for itself.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Plan {
    /// A copy in device memory, or the pages of the file.
    pub weights: u64,
    /// KV rows, indexer keys and recurrent rings of the slots.
    pub slots: u64,
    pub checkpoints: u64,
    /// The budget of `--ram-tier`. It is taken whole at start-up, less what makes no whole frame.
    pub ram_tier: u64,
    pub scratch: u64,
    /// The machine gives the memory when it is written to, and not at the start: so it is on the reference
    /// backend, whose weights are pages of the file besides.
    pub comes_with_use: bool,
}

/// Why a start does not fit into the memory of a machine.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Shortage {
    /// `41.00 GiB are needed (weights 30.00 GiB, …) and 2.00 GiB have to stay free`.
    pub wanted: String,
    /// `40.00 GiB are available`, or `the machine has 13.00 GiB` if waiting would not help.
    pub room: String,
}

/// The entries and the rows of a step program at most, on a backend that takes `entries` and `rows`.
pub fn step_size(arch: &dyn ModelArch, profile: ResolvedProfile, entries: u32, rows: u32) -> (u32, u32) {
    let rows = program_rows(profile, rows, Operands::One);
    (entries.min(arch.max_step_entries()).min(rows), rows)
}

impl Plan {
    /// Of the weights in `store`, run by `arch` in step programs of [`step_size`] `step`, in slots of
    /// `max_context` tokens, on a device whose kernels have `ring` for the experts of a prefill pass
    /// (`Backend::expert_ring`).
    pub fn new(store: &MmapStore, arch: &dyn ModelArch, step: (u32, u32), ring: Option<ExpertRing>, e: &EngineArgs, p: &PoolArgs, max_context: u32) -> Plan {
        let (geometry, spec) = (arch.state_geometry(), arch.spec());
        let (slots, record) = (p.slots.max(1), geometry.recurrent_bytes.max(1));
        let kv = geometry.kv_layers as u64 * max_context as u64 * (geometry.kv_row_bytes + geometry.index_key_bytes) as u64;
        // The records of the budget, those a prefill pass writes, and the empty one.
        let records = (p.checkpoint_budget / record).max(4) + MAX_PASS_CHECKPOINTS as u64 + 1;
        let (entries, max_program_rows) = step;
        let active_slots = p.max_concurrency.min(slots).max(1);
        let entries = e.step_batch.min(entries).clamp(1, active_slots);
        // The largest window: the MTP drafter's or the host's.
        let mut cfg = EngineConfig::default();
        e.drafts.configure(&mut cfg, p.k_policy);
        let k = spec.max_k.max(cfg.host_drafts.max_k.min(spec.max_window_k));
        let limits = Limits { max_prefill_rows: p.max_prefill_rows, max_step_rows: 1 + k as u32, max_step_entries: entries, max_program_rows, max_context };
        let control = control_bytes(active_slots, entries, p.max_prefill_rows);
        // As the engine plans it: with `--expert-ring` the ring stands where the hidden activations of every route of
        // a pass would.
        let mut scratch = arch.scratch_plan(&limits);
        if let Some(ring) = ring.filter(|_| e.expert_ring) {
            arch.plan_for_ring(&mut scratch, &limits, ring);
        }
        Plan {
            weights: store.artifact().payload_span(),
            slots: slots as u64 * (kv + geometry.ring_entries.max(1) as u64 * record),
            checkpoints: if geometry.recurrent_bytes > 0 { records * record } else { 0 },
            ram_tier: e.ram_tier,
            scratch: scratch.total() + control,
            comes_with_use: false,
        }
    }

    /// Its parts, by the name `/metrics` has for them.
    fn parts(&self) -> [(&'static str, u64); 5] {
        [("weights", self.weights), ("slots", self.slots), ("checkpoints", self.checkpoints), ("ram_tier", self.ram_tier), ("scratch", self.scratch)]
    }

    pub fn total(&self) -> u64 {
        self.parts().iter().fold(0, |sum, (_, bytes)| sum.saturating_add(*bytes))
    }

    /// `sparkplug_memory_plan_bytes`: what the memory of a server that has run for a while is held against.
    pub fn publish(&self, telemetry: &Telemetry) {
        const HELP: &str = "Memory that a start takes for all requests to come, by what it is for.";
        for (part, bytes) in self.parts() {
            telemetry.set_gauge("memory_plan_bytes", HELP, &format!("{{part=\"{part}\"}}"), bytes as f64);
        }
    }

    /// What a machine with `total` bytes of memory, of which `available` are free, lacks for this start: `reserve`
    /// bytes have to be left when it has taken what it needs. What comes with use only has to fit into the machine; who
    /// has the rest of it now may be gone when it is wanted.
    pub fn shortage(&self, total: u64, available: u64, reserve: u64) -> Option<Shortage> {
        let late = Plan { weights: 0, ..*self };
        let (needed, room) = match self.comes_with_use {
            true if late.total().saturating_add(reserve) > total => (Some(late), format!("the machine has {}", size(total))),
            true if reserve > available => (None, format!("{} are available", size(available))),
            false if self.total().saturating_add(reserve) > available => (Some(*self), format!("{} are available", size(available))),
            _ => return None,
        };
        let needed = needed.map_or(String::new(), |plan| {
            let parts: Vec<String> = plan.parts().iter().filter(|(_, bytes)| *bytes > 0).map(|(part, bytes)| format!("{part} {}", size(*bytes))).collect();
            format!("{} are needed ({}) and ", size(plan.total()), parts.join(", ").replace('_', " "))
        });
        Some(Shortage { wanted: format!("{needed}{} have to stay free", size(reserve)), room })
    }

    /// Whether the server may start there. Until what comes with use can be had, requests are refused.
    pub fn fits(&self, total: u64, available: u64, reserve: u64) -> Result<()> {
        let Some(Shortage { wanted, room }) = self.shortage(total, available, reserve) else { return Ok(()) };
        Err(Fail::new(
            OUT_OF_MEMORY,
            format!("not enough memory: {wanted} (--memory-reserve), and {room}; `sparkplug doctor` with the same flags names values that fit"),
        ))
    }
}

/// What `serve` leaves of a machine's memory if `--memory-reserve` does not say.
const RESERVE: u64 = 2 << 30;

/// The share of a small machine that is as good as [`RESERVE`] of a large one: one part in so many.
const RESERVE_SHARE: u64 = 32;

/// The bytes that have to stay free on a machine with `total` bytes of memory.
pub fn reserve(asked: Option<u64>, total: u64) -> u64 {
    asked.unwrap_or(RESERVE.min(total / RESERVE_SHARE))
}

/// What a machine with `total` bytes of memory should have left beside a [`Plan`], by a rule of thumb: CUDA, the program
/// itself and everything else on the machine live on it.
pub fn spare(total: u64) -> u64 {
    total / 20
}

/// [`Plan::fits`] on this machine, now. Where the kernel does not say what is available, it does.
pub fn check(plan: &Plan, reserve: u64) -> Result<()> {
    MemInfo::read().map_or(Ok(()), |info| plan.fits(info.total, info.available, reserve))
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: u64 = 1 << 30;

    #[test]
    fn a_start_leaves_the_reserve() {
        let plan = Plan { weights: 30 * GIB, slots: 6 * GIB, checkpoints: 4 * GIB, ram_tier: 0, scratch: GIB, comes_with_use: false };
        assert_eq!(plan.total(), 41 * GIB);
        let spark = 121 * GIB;
        assert!(plan.fits(spark, 43 * GIB, 2 * GIB).is_ok());
        let f = plan.fits(spark, 43 * GIB - 1, 2 * GIB).unwrap_err();
        assert_eq!(f.code, OUT_OF_MEMORY);
        assert_eq!(
            f.message,
            "not enough memory: 41.00 GiB are needed (weights 30.00 GiB, slots 6.00 GiB, checkpoints 4.00 GiB, scratch 1.00 GiB) and 2.00 GiB have to \
             stay free (--memory-reserve), and 43.00 GiB are available; `sparkplug doctor` with the same flags names values that fit"
        );
        assert!(plan.fits(spark, 41 * GIB, 0).is_ok(), "0 asks for nothing beyond the plan");
        assert!(plan.fits(spark, spark, u64::MAX).is_err(), "and too much is not taken for little");
    }

    /// The start takes none of it. But what no machine of this size can ever give is not waited for: the pool would
    /// try to make it.
    #[test]
    fn what_comes_with_use_has_to_fit_into_the_machine() {
        let late = Plan { weights: 30 * GIB, slots: 6 * GIB, checkpoints: 4 * GIB, ram_tier: 0, scratch: GIB, comes_with_use: true };
        assert!(late.fits(13 * GIB, 3 * GIB, 2 * GIB).is_ok(), "the weights are pages of the file");
        let f = late.fits(121 * GIB, GIB, 2 * GIB).unwrap_err();
        assert!(f.code == OUT_OF_MEMORY && f.message.starts_with("not enough memory: 2.00 GiB have to stay free"), "{}", f.message);
        let f = late.fits(13 * GIB - 1, 13 * GIB - 1, 2 * GIB).unwrap_err();
        let why = "not enough memory: 11.00 GiB are needed (slots 6.00 GiB, checkpoints 4.00 GiB, scratch 1.00 GiB) and 2.00 GiB have to stay free \
                   (--memory-reserve), and the machine has 13.00 GiB; ";
        assert!(f.code == OUT_OF_MEMORY && f.message.starts_with(why), "{}", f.message);
        assert!(Plan { checkpoints: u64::MAX, ..late }.fits(121 * GIB, 121 * GIB, 1).is_err(), "and too much is not taken for little");
    }

    /// `--expert-ring` is asked for because it takes less memory. The plan used to count the scratch without it, and
    /// refused a start that fits: 622 MiB too much for the model this is made for.
    #[test]
    fn the_plan_has_the_scratch_of_the_expert_ring() {
        use clap::Parser;
        use sparkplug_core::weights::{TensorFormat, TensorRole, WeightStore};
        use sparkplug_core::RecipeId;
        use sparkplug_format::reader::OpenOptions;

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("w25.splug");
        let params = serde_json::from_str(&sparkplug_format::fixture::params_json()).unwrap();
        std::fs::write(&path, sparkplug_format::fixture::wide::artifact(&params, RecipeId::W25_INT4_MXFP8, 7).unwrap()).unwrap();
        let (store, _) = MmapStore::prepare(&path, &OpenOptions::default()).unwrap();
        let engine = |flags: &[&str]| match crate::cli::Cli::try_parse_from(["sparkplug", "run", "m.splug", "-p", "x"].iter().chain(flags)).unwrap().command {
            crate::cli::Command::Run(a) => a.engine,
            other => panic!("{other:?}"),
        };
        let (arch, .., max_context) = crate::model::architecture(&store, &engine(&[])).unwrap();
        let experts = store.tensors().iter().find(|t| t.role() == Some(TensorRole::MoeExperts) && t.format() == Some(TensorFormat::W25Q2)).unwrap();
        // A ring for the experts of this artifact, with room for the routes of 16 rows, which is more than a step has;
        // and one for other experts.
        let top_k = sparkplug_format::fixture::TOP_K as u32;
        let ring = ExpertRing { n_mid: experts.dims()[1], k_lat: experts.dims()[2], slots: 16 * top_k };
        let other = ExpertRing { n_mid: ring.n_mid * 2, ..ring };
        let pool = PoolArgs { max_prefill_rows: 1024, ..PoolArgs::single() };
        let plan = |ring, flags: &[&str]| Plan::new(&store, arch.as_ref(), (1, 32), ring, &engine(flags), &pool, max_context);
        let whole = plan(None, &[]);
        assert_eq!(plan(Some(ring), &[]), whole, "a ring that nobody asked for");
        assert_eq!(plan(None, &["--expert-ring"]), whole, "a backend without a ring");
        assert_eq!(plan(Some(other), &["--expert-ring"]), whole, "a ring for other experts");
        let with_ring = plan(Some(ring), &["--expert-ring"]);
        // The hidden activations of every route, two bytes a value: of 1,024 rows without the ring, of 16 with it.
        let route = (top_k * ring.n_mid * 2) as u64;
        assert_eq!(whole.scratch - with_ring.scratch, (1024 - 16) * route);
        assert_eq!(Plan { scratch: whole.scratch, ..with_ring }, whole, "and nothing else of the plan changes");
    }

    #[test]
    fn a_small_machine_keeps_less_free() {
        assert_eq!(reserve(None, 121 * GIB), 2 * GIB);
        assert_eq!(reserve(None, 16 * GIB), GIB / 2);
        assert_eq!(reserve(Some(7), 121 * GIB), 7);
        assert_eq!(reserve(Some(0), 121 * GIB), 0);
        // The rule of thumb asks for more than that on any machine.
        for total in [0, 1, 512 << 20, 16 * GIB, 64 * GIB, 121 * GIB, 1024 * GIB] {
            assert!(spare(total) >= reserve(None, total), "{total}");
        }
        assert_eq!(spare(120 * GIB), 6 * GIB);
    }

    /// The words of a shortage are for whoever asks: only `serve` has a flag for what stays free.
    #[test]
    fn a_shortage_names_no_flag() {
        let plan = Plan { weights: 30 * GIB, slots: 6 * GIB, checkpoints: 0, ram_tier: GIB, scratch: GIB, comes_with_use: false };
        assert_eq!(plan.shortage(121 * GIB, 40 * GIB, 2 * GIB), None);
        let wanted = "38.00 GiB are needed (weights 30.00 GiB, slots 6.00 GiB, ram tier 1.00 GiB, scratch 1.00 GiB) and 2.00 GiB have to stay free";
        let room = "39.00 GiB are available";
        assert_eq!(plan.shortage(121 * GIB, 39 * GIB, 2 * GIB), Some(Shortage { wanted: wanted.into(), room: room.into() }));
        let late = Plan { comes_with_use: true, ..plan };
        assert_eq!(
            late.shortage(121 * GIB, GIB, 2 * GIB),
            Some(Shortage { wanted: "2.00 GiB have to stay free".into(), room: "1.00 GiB are available".into() })
        );
    }

    #[test]
    fn every_part_is_on_the_page() {
        let t = Telemetry::default();
        Plan { weights: 5, slots: 4, checkpoints: 3, ram_tier: 2, scratch: 1, comes_with_use: true }.publish(&t);
        let mut page = String::new();
        t.render_prometheus(&mut page);
        for line in ["{part=\"weights\"} 5\n", "{part=\"slots\"} 4\n", "{part=\"checkpoints\"} 3\n", "{part=\"ram_tier\"} 2\n", "{part=\"scratch\"} 1\n"] {
            assert!(page.contains(&format!("sparkplug_memory_plan_bytes{line}")), "{line} in {page}");
        }
    }
}
