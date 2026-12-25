//! The memory a start takes, and whether the machine has it.
//!
//! A server that starts on a machine whose memory something else has filled may come up and answer nonsense
//! (docs/M2_NOTES.md §11, item 5). So `serve` holds its plan against what is available before it takes any of
//! it, and `doctor` says the same without starting. `bench` looks before each of its engines (`bench::room`).
use sparkplug_core::arch::StateGeometry;
use sparkplug_core::backend::ExpertRing;
use sparkplug_core::engine::{control_bytes, EngineConfig};
use sparkplug_core::profile::ResolvedProfile;
use sparkplug_core::speculation::{program_rows, Operands};
use sparkplug_core::state::{KvPoolConfig, MAX_PASS_CHECKPOINTS};
use sparkplug_core::telemetry::{MemInfo, Telemetry};
use sparkplug_core::{Limits, ModelArch};
use sparkplug_format::reader::MmapStore;

use crate::cli::EngineArgs;
use crate::fail::{Fail, Result, OUT_OF_MEMORY};
use crate::model::PoolArgs;
use crate::wire::cache::ssd_buffers;

/// `29.61 GiB`, `3.2 MiB`.
pub fn size(bytes: u64) -> String {
    match bytes as f64 / (1u64 << 20) as f64 {
        mib if mib >= 1024.0 => format!("{:.2} GiB", mib / 1024.0),
        mib => format!("{mib:.1} MiB"),
    }
}

/// The memory `serve` takes before its first request, by the formulas of `HostStatePool::new` and of
/// the engine's start. Left out: the draft head's screen (some 40 MiB), what CUDA keeps for itself, and 4 MiB of host
/// memory in the pool, for the fingerprints of lost prefixes (`LostPrefixes`).
///
/// With `--on-demand-kv` it is two figures: what the start reserves ([`Plan::total`]) and what it takes
/// ([`Plan::committed`]). The difference has addresses and no memory until requests reach it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Plan {
    /// A copy in device memory, or the pages of the file.
    pub weights: u64,
    /// KV rows, indexer keys and recurrent rings of the slots, or the pool of `--kv-pool` and the rings.
    pub slots: u64,
    /// Of `slots`: the KV rows and indexer keys that have their addresses at the start and their memory when a
    /// request reaches them (`--on-demand-kv`). 0 where the start takes all of it.
    pub on_demand: u64,
    pub checkpoints: u64,
    /// The budget of `--ram-tier`. It is taken whole at start-up, less what makes no whole frame.
    pub ram_tier: u64,
    /// The buffers of `--ssd-cache`, in host memory: what is written, what a restore reads, the staging between them and
    /// a slot, and the fingerprints of what the drive gave up. Its index is not in it, whose size is that of what is on
    /// the drive (ADR-008, "Memory").
    pub ssd_cache: u64,
    pub scratch: u64,
    /// The image encoder of `--vision`: its weights, which are a copy, its scratch, and the rows of a picture on their way
    /// into the prompt. With it the budgets for the rows that are kept (`--vision-cache-budget`) and for the pictures that
    /// requests hold (`--vision-request-budget`), which take their memory as pictures come. 0 without it.
    pub vision: u64,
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

/// A start that fits, and reserves more than there is: `--on-demand-kv` lets it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Overcommit {
    /// `60.00 GiB are reserved (35.00 GiB at the start, 25.00 GiB of KV on demand)`.
    pub reserved: String,
    /// `40.00 GiB are available`, or `the machine has 48.00 GiB` if no wait would bring all of it.
    pub room: String,
    /// Reserved bytes, with what has to stay free, beyond what is available.
    pub beyond: u64,
}

/// The chunk the device gives memory on demand in where nothing has asked it yet (`doctor`): 2 MiB.
pub const DEMAND_CHUNK: u64 = 2 << 20;

/// The bytes of `slots` slots of `max_context` tokens that come on demand in chunks of `chunk` bytes: every KV
/// layer's rows and keys are a range of their own, and one smaller than a chunk is allocated whole.
pub fn on_demand_bytes(geometry: &StateGeometry, slots: u32, max_context: u32, chunk: u64) -> u64 {
    let range = |width: u32| Some(max_context as u64 * width as u64).filter(|bytes| chunk > 0 && *bytes >= chunk).unwrap_or(0);
    slots.max(1) as u64 * geometry.kv_layers as u64 * (range(geometry.kv_row_bytes) + range(geometry.index_key_bytes))
}

/// The entries and the rows of a step program at most, on a backend that takes `entries` and `rows`.
pub fn step_size(arch: &dyn ModelArch, profile: ResolvedProfile, entries: u32, rows: u32) -> (u32, u32) {
    let rows = program_rows(profile, rows, Operands::One);
    (entries.min(arch.max_step_entries()).min(rows), rows)
}

/// What the engine sizes its scratch memory by, for `arch` in step programs of [`step_size`] `step`, in slots of
/// `max_context` tokens.
pub fn limits(arch: &dyn ModelArch, step: (u32, u32), e: &EngineArgs, p: &PoolArgs, max_context: u32) -> Limits {
    let (entries, max_program_rows) = step;
    let active_slots = p.max_concurrency.min(p.slots.max(1)).max(1);
    let entries = e.step_batch.min(entries).clamp(1, active_slots);
    // The largest window: the MTP drafter's or the host's.
    let mut cfg = EngineConfig::default();
    e.drafts.configure(&mut cfg, p.k_policy);
    let k = arch.spec().max_k.max(cfg.host_drafts.max_k.min(arch.spec().max_window_k));
    Limits { max_prefill_rows: p.max_prefill_rows, max_step_rows: 1 + k as u32, max_step_entries: entries, max_program_rows, max_context }
}

impl Plan {
    /// Of the weights in `store`, run by `arch` in step programs of [`step_size`] `step`, in slots of
    /// `max_context` tokens, on a device whose kernels have `ring` for the experts of a prefill pass
    /// (`Backend::expert_ring`).
    pub fn new(store: &MmapStore, arch: &dyn ModelArch, step: (u32, u32), ring: Option<ExpertRing>, e: &EngineArgs, p: &PoolArgs, max_context: u32) -> Plan {
        let geometry = arch.state_geometry();
        let (slots, record) = (p.slots.max(1), geometry.recurrent_bytes.max(1));
        let kv = match p.kv_pool {
            0 => slots as u64 * geometry.kv_layers as u64 * max_context as u64 * (geometry.kv_row_bytes + geometry.index_key_bytes) as u64,
            // Every slot has a page table, and no memory of its own.
            positions => KvPoolConfig::of(positions).bytes(&geometry) + KvPoolConfig::table_bytes(slots, max_context as u64),
        };
        // The records of the budget, those a prefill pass writes, and the empty one.
        let records = (p.checkpoint_budget / record).max(4) + MAX_PASS_CHECKPOINTS as u64 + 1;
        let limits = limits(arch, step, e, p, max_context);
        let control = control_bytes(p.max_concurrency.min(slots).max(1), limits.max_step_entries, p.max_prefill_rows);
        // As the engine plans it: with `--expert-ring` the ring stands where the hidden activations of every route of
        // a pass would.
        let mut scratch = arch.scratch_plan(&limits);
        if let Some(ring) = ring.filter(|_| e.expert_ring) {
            arch.plan_for_ring(&mut scratch, &limits, ring);
        }
        // And with `--prefill-fp8` the operands of the FP8 path, whatever the backend makes of them.
        if !e.prefill_fp8.is_empty() {
            arch.plan_for_fp8(&mut scratch, &limits, e.prefill_fp8);
        }
        Plan {
            weights: store.artifact().payload_span(),
            slots: kv + slots as u64 * geometry.ring_entries.max(1) as u64 * record,
            on_demand: 0,
            checkpoints: if geometry.recurrent_bytes > 0 { records * record } else { 0 },
            ram_tier: e.ram_tier,
            ssd_cache: ssd_buffers(e, &geometry),
            scratch: scratch.total() + control,
            vision: e.vision.memory(store).map_or(0, |(encoder, pictures)| encoder.saturating_add(pictures.total())),
            comes_with_use: false,
        }
    }

    /// Its parts, by the name `/metrics` has for them.
    fn parts(&self) -> [(&'static str, u64); 7] {
        [
            ("weights", self.weights),
            ("slots", self.slots),
            ("checkpoints", self.checkpoints),
            ("ram_tier", self.ram_tier),
            ("ssd_cache", self.ssd_cache),
            ("scratch", self.scratch),
            ("vision", self.vision),
        ]
    }

    /// What the start reserves: all of it has addresses, and without `--on-demand-kv` memory too.
    pub fn total(&self) -> u64 {
        self.parts().iter().fold(0, |sum, (_, bytes)| sum.saturating_add(*bytes))
    }

    /// What the start takes of the machine's memory: [`Plan::total`] less what comes on demand.
    pub fn committed(&self) -> u64 {
        self.total().saturating_sub(self.on_demand)
    }

    /// The plan of what the start takes: the slots without what comes on demand.
    fn at_start(&self) -> Plan {
        Plan { slots: self.slots.saturating_sub(self.on_demand), on_demand: 0, ..*self }
    }

    /// `weights 30.00 GiB, slots 6.00 GiB, …`: the parts that are not empty.
    fn named(&self) -> String {
        let parts: Vec<String> = self.parts().iter().filter(|(_, bytes)| *bytes > 0).map(|(part, bytes)| format!("{part} {}", size(*bytes))).collect();
        parts.join(", ").replace('_', " ")
    }

    /// `41.00 GiB`, or with memory on demand `41.00 GiB reserved, 35.00 GiB at the start (6.00 GiB of KV on demand)`.
    pub fn sizes(&self) -> String {
        match self.on_demand {
            0 => size(self.total()),
            late => format!("{} reserved, {} at the start ({} of KV on demand)", size(self.total()), size(self.committed()), size(late)),
        }
    }

    /// `sparkplug_memory_plan_bytes`: what the memory of a server that has run for a while is held against.
    pub fn publish(&self, telemetry: &Telemetry) {
        const HELP: &str = "Memory that a start takes for all requests to come, by what it is for.";
        // A server without the encoder has no part for it.
        for (part, bytes) in self.parts().into_iter().filter(|(part, bytes)| *part != "vision" || *bytes > 0) {
            telemetry.set_gauge("memory_plan_bytes", HELP, &format!("{{part=\"{part}\"}}"), bytes as f64);
        }
        const LATE: &str = "Of the slots in the memory plan: KV rows and indexer keys that are reserved at the start and get their memory on demand.";
        telemetry.set_gauge("memory_plan_on_demand_bytes", LATE, "", self.on_demand as f64);
    }

    /// What a machine with `total` bytes of memory, of which `available` are free, lacks for this start: `reserve`
    /// bytes have to be left when it has taken what it needs. What comes with use only has to fit into the machine; who
    /// has the rest of it now may be gone when it is wanted. What comes on demand is not asked for here: the start
    /// takes none of it, and [`Plan::overcommit`] says how much of it there may never be.
    pub fn shortage(&self, total: u64, available: u64, reserve: u64) -> Option<Shortage> {
        let start = self.at_start();
        let late = Plan { weights: 0, ..start };
        let (needed, room) = match self.comes_with_use {
            true if late.total().saturating_add(reserve) > total => (Some(late), format!("the machine has {}", size(total))),
            true if reserve > available => (None, format!("{} are available", size(available))),
            false if start.total().saturating_add(reserve) > available => (Some(start), format!("{} are available", size(available))),
            _ => return None,
        };
        let on_demand = match self.on_demand {
            0 => String::new(),
            bytes => format!("; {} more of KV are reserved and come on demand", size(bytes)),
        };
        let needed = needed.map_or(String::new(), |plan| {
            let when = if self.on_demand > 0 { " at the start" } else { "" };
            format!("{} are needed{when} ({}{on_demand}) and ", size(plan.total()), plan.named())
        });
        Some(Shortage { wanted: format!("{needed}{} have to stay free", size(reserve)), room })
    }

    /// Whether this start reserves more than the machine can give while `reserve` bytes stay free: more than is
    /// `available` now, or more than its `total`. Only a plan with memory on demand can, and it may start all the same;
    /// a request that then finds no memory for its state fails alone.
    pub fn overcommit(&self, total: u64, available: u64, reserve: u64) -> Option<Overcommit> {
        let wanted = self.total().saturating_add(reserve);
        if self.on_demand == 0 || wanted <= available {
            return None;
        }
        let room = if wanted > total { format!("the machine has {}", size(total)) } else { format!("{} are available", size(available)) };
        let reserved = format!("{} are reserved ({} at the start, {} of KV on demand)", size(self.total()), size(self.committed()), size(self.on_demand));
        Some(Overcommit { reserved, room, beyond: wanted - available })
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

/// [`Plan::fits`] on this machine, now. Where the kernel does not say what is available, it does. A start that fits
/// and reserves more than there is says so and goes on.
pub fn check(plan: &Plan, reserve: u64) -> Result<()> {
    let Some(info) = MemInfo::read() else { return Ok(()) };
    plan.fits(info.total, info.available, reserve)?;
    if let Some(over) = plan.overcommit(info.total, info.available, reserve) {
        tracing::warn!(
            "--on-demand-kv: {}, and {}: {} of it may never be there, and a request that finds no memory for its state fails alone",
            over.reserved,
            over.room,
            size(over.beyond)
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: u64 = 1 << 30;

    #[test]
    fn a_start_leaves_the_reserve() {
        let plan = Plan {
            weights: 30 * GIB,
            slots: 6 * GIB,
            checkpoints: 4 * GIB,
            ram_tier: 0,
            ssd_cache: 0,
            scratch: GIB,
            vision: 0,
            comes_with_use: false,
            on_demand: 0,
        };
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
        let late = Plan {
            weights: 30 * GIB,
            slots: 6 * GIB,
            checkpoints: 4 * GIB,
            ram_tier: 0,
            ssd_cache: 0,
            scratch: GIB,
            vision: 0,
            comes_with_use: true,
            on_demand: 0,
        };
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
        let (arch, .., max_context) = crate::model::architecture(&store, &engine(&[]), 0).unwrap();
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
        let plan = Plan {
            weights: 30 * GIB,
            slots: 6 * GIB,
            checkpoints: 0,
            ram_tier: GIB,
            ssd_cache: 0,
            scratch: GIB,
            vision: 0,
            comes_with_use: false,
            on_demand: 0,
        };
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
        Plan { weights: 6, slots: 5, checkpoints: 4, ram_tier: 3, ssd_cache: 2, scratch: 1, vision: 0, comes_with_use: true, on_demand: 3 }.publish(&t);
        let mut page = String::new();
        t.render_prometheus(&mut page);
        for (part, bytes) in [("weights", 6), ("slots", 5), ("checkpoints", 4), ("ram_tier", 3), ("ssd_cache", 2), ("scratch", 1)] {
            let line = format!("sparkplug_memory_plan_bytes{{part=\"{part}\"}} {bytes}\n");
            assert!(page.contains(&line), "{line} in {page}");
        }
        // The parts are what is reserved; what of the slots waits for its memory is a figure of its own.
        assert!(page.contains("sparkplug_memory_plan_on_demand_bytes 3\n"), "{page}");
    }

    /// 8 slots of a model whose KV is 3 GiB a slot, and 1 GiB of rings in all.
    const ON_DEMAND: Plan = Plan {
        weights: 30 * GIB,
        slots: 25 * GIB,
        on_demand: 24 * GIB,
        checkpoints: 4 * GIB,
        ram_tier: 0,
        ssd_cache: 0,
        scratch: GIB,
        vision: 0,
        comes_with_use: false,
    };

    #[test]
    fn memory_on_demand_is_reserved_and_not_taken() {
        let whole = Plan { on_demand: 0, ..ON_DEMAND };
        assert_eq!((whole.total(), whole.committed(), whole.sizes()), (60 * GIB, 60 * GIB, "60.00 GiB".to_string()));
        assert_eq!((ON_DEMAND.total(), ON_DEMAND.committed()), (60 * GIB, 36 * GIB));
        assert_eq!(ON_DEMAND.sizes(), "60.00 GiB reserved, 36.00 GiB at the start (24.00 GiB of KV on demand)");
        // The start is held to what it takes. Whole, the same plan does not get in.
        let spark = 121 * GIB;
        assert!(whole.fits(spark, 40 * GIB, 2 * GIB).is_err());
        assert!(ON_DEMAND.fits(spark, 38 * GIB, 2 * GIB).is_ok());
        let f = ON_DEMAND.fits(spark, 38 * GIB - 1, 2 * GIB).unwrap_err();
        assert_eq!(f.code, OUT_OF_MEMORY);
        assert_eq!(
            f.message,
            "not enough memory: 36.00 GiB are needed at the start (weights 30.00 GiB, slots 1.00 GiB, checkpoints 4.00 GiB, scratch 1.00 GiB; 24.00 GiB more \
             of KV are reserved and come on demand) and 2.00 GiB have to stay free (--memory-reserve), and 38.00 GiB are available; `sparkplug doctor` with \
             the same flags names values that fit"
        );
    }

    #[test]
    fn a_start_that_reserves_more_than_there_is_says_so() {
        let spark = 121 * GIB;
        assert_eq!(ON_DEMAND.overcommit(spark, 62 * GIB, 2 * GIB), None, "all of it could be had at once");
        let reserved = "60.00 GiB are reserved (36.00 GiB at the start, 24.00 GiB of KV on demand)".to_string();
        assert_eq!(
            ON_DEMAND.overcommit(spark, 40 * GIB, 2 * GIB),
            Some(Overcommit { reserved: reserved.clone(), room: "40.00 GiB are available".into(), beyond: 22 * GIB })
        );
        // No wait brings what the machine does not have.
        assert_eq!(
            ON_DEMAND.overcommit(48 * GIB, 40 * GIB, 2 * GIB),
            Some(Overcommit { reserved, room: "the machine has 48.00 GiB".into(), beyond: 22 * GIB })
        );
        // Without memory on demand there is no such start: it is refused.
        let whole = Plan { on_demand: 0, ..ON_DEMAND };
        assert_eq!(whole.overcommit(spark, 40 * GIB, 2 * GIB), None);
        assert!(whole.shortage(spark, 40 * GIB, 2 * GIB).is_some());
    }

    /// Rows and keys of a KV layer are a range each, and one under a chunk is memory from the start.
    #[test]
    fn only_ranges_of_a_chunk_or_more_come_on_demand() {
        let g = StateGeometry { kv_layers: 3, kv_row_bytes: 4096, index_key_bytes: 16, recurrent_bytes: 0, checkpoint_grid: 64, ring_entries: 0 };
        let chunk = DEMAND_CHUNK;
        // 131,072 positions: rows of 512 MiB and keys of 2 MiB, to the byte one chunk.
        assert_eq!(on_demand_bytes(&g, 2, 131_072, chunk), 2 * 3 * (131_072 * 4096 + 131_072 * 16));
        // One position fewer, and the keys are allocated whole.
        assert_eq!(on_demand_bytes(&g, 2, 131_071, chunk), 2 * 3 * (131_071 * 4096));
        assert_eq!(on_demand_bytes(&g, 0, 131_072, chunk), on_demand_bytes(&g, 1, 131_072, chunk), "a pool has a slot");
        assert_eq!(on_demand_bytes(&g, 2, 256, chunk), 0, "the tiny fixture: all of it is there");
        assert_eq!(on_demand_bytes(&g, 2, 131_072, 0), 0, "a backend without chunks has no memory on demand");
    }
}
