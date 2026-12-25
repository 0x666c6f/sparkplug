//! The ledger: a row for everything the server holds, and whether it grows.
//!
//! What the engine takes it takes once, before its first request, by the formulas that `sparkplug doctor` plans with. After that only
//! the use of those rows moves, and the memory of the process.
use std::collections::{BTreeMap, VecDeque};
use std::ops::Range;
use std::path::PathBuf;
use std::sync::Arc;

use serde::Serialize;
use sparkplug_core::backend::{SpkSlotView, SpkStepCtl, SPK_STAGING_BYTES};
use sparkplug_core::state::{KvPoolConfig, MAX_PASS_CHECKPOINTS};
use sparkplug_core::{Limits, ModelArch, StateGeometry};

use crate::host::{Machine, Process};
use crate::prom::Page;
use crate::rates::SECOND;
use crate::schema::{EngineFacts, Memory, MemoryRow, Place, SlotUse, Vram, Weights, SCHEMA};

/// What the CUDA shim allocates beside the engine's buffers.
const SHIM_BYTES: u64 = 8_131_088;
const MIB: f64 = (1 << 20) as f64;

/// A part of a file that is read through the page cache: `artifact_cache`, or a table that stays in its file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FileRow {
    pub id: String,
    pub path: PathBuf,
    pub range: Range<u64>,
}

/// What the process may hold for pictures with `--vision`. It takes the memory as pictures come. What the encoder has from the
/// start is [`MemoryPlan::image_encoder`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PictureBudgets {
    /// The most that the rows that are kept may take (`--vision-cache-budget`).
    pub kept: u64,
    /// The most that requests may hold for their pictures (`--vision-request-budget`), and the pixels of the one that the
    /// encoder takes out of its file.
    pub requests: u64,
}

impl PictureBudgets {
    pub fn total(&self) -> u64 {
        self.kept.saturating_add(self.requests)
    }
}

/// What the engine allocates at its start. The RAM tier is not in here: `/metrics` names its budget.
#[derive(Clone)]
pub struct MemoryPlan {
    arch: Arc<dyn ModelArch>,
    payload_span: u64,
    on_device: bool,
    slots: u32,
    checkpoint_budget: u64,
    limits: Limits,
    /// What the image encoder allocates beside the text model's (`--vision`): 0 without it.
    pub image_encoder: u64,
    /// `None` without `--vision`.
    pub pictures: Option<PictureBudgets>,
    /// Positions of the KV pool that the slots share (`--kv-pool`); 0 where each has memory of its own.
    pub kv_pool: u64,
    /// `MemAvailable` before the first allocation. Without it nobody can say what else took memory since.
    pub available_before: Option<u64>,
    /// How much of them is in memory is only counted with `profile_mem`.
    pub files: Vec<FileRow>,
}

/// The rows of a plan in bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Parts {
    weights: u64,
    kv: u64,
    rings: u64,
    checkpoints: u64,
    pass_records: u64,
    scratch: Vec<(String, u64)>,
    control: u64,
    image_encoder: u64,
}

impl Parts {
    fn scratch(&self) -> u64 {
        self.scratch.iter().map(|b| b.1).sum()
    }

    fn total(&self) -> u64 {
        self.weights + self.kv + self.rings + self.checkpoints + self.pass_records + self.scratch() + self.control + self.image_encoder
    }
}

impl MemoryPlan {
    /// `payload_span` is that of the artifact, `limits` are those the engine sizes its scratch by. `on_device` says that the engine runs
    /// on the GPU with a copy of the weights; the reference backend has its rows in the process and reads the weights from the file.
    pub fn new(arch: Arc<dyn ModelArch>, payload_span: u64, on_device: bool, slots: u32, checkpoint_budget: u64, limits: Limits) -> MemoryPlan {
        MemoryPlan {
            arch,
            payload_span,
            on_device,
            slots,
            checkpoint_budget,
            limits,
            image_encoder: 0,
            pictures: None,
            kv_pool: 0,
            available_before: None,
            files: vec![],
        }
    }

    pub(crate) fn geometry(&self) -> StateGeometry {
        self.arch.state_geometry()
    }

    pub(crate) fn on_device(&self) -> bool {
        self.on_device
    }

    fn parts(&self, slots: u32, max_context: u32) -> Parts {
        let g = self.arch.state_geometry();
        let (n, record) = (slots.max(1) as u64, g.recurrent_bytes.max(1));
        let records = |n: u64| if g.recurrent_bytes > 0 { n * record } else { 0 };
        let entries = self.limits.max_step_entries.clamp(1, slots.max(1));
        let limits = Limits { max_step_entries: entries, max_context, ..self.limits };
        Parts {
            weights: self.payload_span,
            kv: match self.kv_pool {
                0 => n * g.kv_layers as u64 * max_context as u64 * (g.kv_row_bytes + g.index_key_bytes) as u64,
                // Every slot has a page table, and no memory of its own.
                positions => KvPoolConfig::of(positions).bytes(&g) + KvPoolConfig::table_bytes(slots.max(1), max_context as u64),
            },
            rings: n * g.ring_entries.max(1) as u64 * record,
            checkpoints: records((self.checkpoint_budget / record).max(4)),
            // Those that a pass over a prompt writes, and the empty one.
            pass_records: records(MAX_PASS_CHECKPOINTS as u64 + 1),
            scratch: self.arch.scratch_plan(&limits).buffers,
            control: entries as u64 * (SpkStepCtl::BYTES + SpkSlotView::BYTES) as u64 + (limits.max_prefill_rows as u64 + 1) * 4 + 16,
            image_encoder: self.image_encoder,
        }
    }
}

/// What the rows are filled from.
pub(crate) struct Readings<'a> {
    /// Whether the engine records anything (`--no-telemetry`): what its slots and checkpoints hold is not known otherwise.
    pub records: bool,
    pub machine: Machine,
    pub process: Process,
    pub vram: Option<Vram>,
    pub page: &'a Page,
    /// Bytes of the checkpoints that the pool keeps.
    pub checkpoints: u64,
    pub leased: u32,
    pub slots: Vec<SlotUse>,
    /// Bytes in memory of each of the plan's files, where that was counted.
    pub cached: &'a [Option<u64>],
}

impl Readings<'_> {
    /// With all file descriptors in use nothing of `/proc` can be read. That is not a machine or a process without memory.
    fn know_the_memory(&self) -> bool {
        self.machine.total > 0 && self.process != Process::default()
    }
}

pub(crate) struct Ledger {
    plan: MemoryPlan,
    parts: Parts,
    /// Bytes of the tensors, which are less than the span they lie in.
    tensors: u64,
    ring_per_slot: u64,
    trend: Trend,
    next_minute: u64,
    worked: bool,
}

impl Ledger {
    pub fn new(mut plan: MemoryPlan, facts: &EngineFacts, weights: &Weights) -> Ledger {
        if plan.on_device {
            plan.payload_span = plan.payload_span.saturating_sub(weights.in_file());
        }
        let (parts, tensors) = (plan.parts(plan.slots, plan.limits.max_context), weights.bytes.saturating_sub(weights.in_file() + weights.encoder()));
        Ledger { plan, parts, tensors, ring_per_slot: facts.ring_bytes_per_slot, trend: Trend::default(), next_minute: 0, worked: false }
    }

    /// What there may be of pictures in the process, all together.
    fn pictures(&self) -> u64 {
        self.plan.pictures.map_or(0, |p| p.total())
    }

    /// Bytes that the engine reserved outside the process, the pinned buffer and the budget of the RAM tier included.
    fn reserved(&self, ram_tier: u64) -> u64 {
        if self.plan.on_device {
            self.parts.total() + ram_tier + SHIM_BYTES + SPK_STAGING_BYTES
        } else {
            0
        }
    }

    fn rows(&self, r: &Readings) -> Vec<MemoryRow> {
        let p = &self.parts;
        let place = if self.plan.on_device { Place::Device } else { Place::Host };
        let row = |id: &str, place, reserved_bytes, used_bytes| MemoryRow { id: id.into(), place, reserved_bytes, used_bytes };
        let all = |id: &str, place, bytes| row(id, place, bytes, Some(bytes));
        let recorded = |bytes: u64| r.records.then_some(bytes);
        let kv = match self.plan.kv_pool {
            0 => recorded(r.slots.iter().map(|s| s.kv_bytes).sum()),
            // What several conversations have in common is there once, and what none of the slots has may still be kept.
            _ => r.page.get(KV_POOL_USED).map(|pages| bytes(pages).saturating_mul(KvPoolConfig::of(KvPoolConfig::PAGE).bytes(&self.plan.geometry()))),
        };
        let mut out = vec![
            if self.plan.on_device { row("weights", place, p.weights, Some(self.tensors)) } else { row("weights", Place::PageCache, p.weights, None) },
            row("kv", place, p.kv, kv),
            row("rings", place, p.rings, Some(r.leased as u64 * self.ring_per_slot)),
            row("checkpoints", place, p.checkpoints, recorded(r.checkpoints)),
            all("pass_records", place, p.pass_records),
            all("scratch", place, p.scratch()),
            all("control", place, p.control),
        ];
        if p.image_encoder > 0 {
            out.push(all("image_encoder", place, p.image_encoder));
        }
        if self.plan.on_device {
            out.extend([all("shim", Place::Device, SHIM_BYTES), all("staging", Place::Host, SPK_STAGING_BYTES)]);
        }
        // Pictures lie in the memory of the process. Each byte is in one row, so its own has the rest.
        let mut host = r.process.anonymous;
        if let Some(p) = &self.plan.pictures {
            for ((id, used), most) in PICTURE_ROWS.into_iter().zip(PICTURES).zip([p.kept, p.requests]) {
                let used = r.page.get(used).map(bytes);
                host = host.saturating_sub(used.unwrap_or(0));
                out.push(row(id, Place::Host, most, used));
            }
        }
        // The captured step graphs lie there, too.
        if let Some(used) = r.page.get(STEP_GRAPHS).map(bytes).filter(|b| *b > 0) {
            host = host.saturating_sub(used);
            out.push(row("step_graphs", Place::Host, 0, Some(used)));
        }
        out.push(row("host_anon", Place::Host, 0, (r.process != Process::default()).then_some(host)));
        for (id, place, [budget, used]) in [("prefix_ram", place, RAM_TIER), ("prefix_ssd", Place::Ssd, SSD_TIER)] {
            if let Some(budget) = r.page.get(budget).filter(|b| *b > 0.0) {
                out.push(row(id, place, bytes(budget), r.page.get(used).map(bytes)));
            }
        }
        for (i, f) in self.plan.files.iter().enumerate() {
            out.push(row(&f.id, Place::PageCache, f.range.end.saturating_sub(f.range.start), r.cached.get(i).copied().flatten()));
        }
        out
    }

    /// The fall of `MemAvailable` since before the first allocation that no row explains: what CUDA and its graphs took, the driver,
    /// and every other program on the machine.
    fn unexplained(&self, r: &Readings) -> Option<i64> {
        if !r.know_the_memory() {
            return None;
        }
        let reserved = self.reserved(ram_tier(r.page));
        // A GPU with memory of its own holds the engine's rows there.
        let device = if r.vram.is_some() { SPK_STAGING_BYTES.min(reserved) } else { reserved };
        let signed = |bytes: u64| i64::try_from(bytes).unwrap_or(i64::MAX);
        let explained = [r.machine.available, device, r.process.anonymous].into_iter().map(signed).fold(0, i64::saturating_add);
        Some(signed(self.plan.available_before?).saturating_sub(explained))
    }

    pub fn memory(&self, mut r: Readings) -> Memory {
        if self.plan.kv_pool > 0 {
            // What is kept of a conversation that has ended is the pool's, and may have been given up since.
            r.slots.iter_mut().filter(|s| !s.active).for_each(|s| *s = SlotUse::default());
        }
        Memory {
            total_bytes: r.machine.total,
            available_bytes: r.machine.available,
            page_cache_bytes: r.machine.page_cache,
            dirty_bytes: r.machine.dirty,
            swap_free_bytes: r.machine.swap_free,
            pressure_avg10: r.machine.pressure,
            rows: self.rows(&r),
            unexplained_bytes: self.unexplained(&r),
            host_trend_bytes_per_h: self.trend.per_hour(),
            vram: r.vram,
            slots: r.slots,
        }
    }

    /// Takes down one value a minute for the trend. `worked` says that requests have come. The memory of the reference backend lies in
    /// the process and grows as it is first used, which is no leak: nothing is taken down for it.
    pub fn second(&mut self, now: u64, r: &Readings, worked: bool) {
        let first = worked && !self.worked;
        if !self.plan.on_device || self.next_minute > now && !first || !r.know_the_memory() {
            return;
        }
        (self.worked, self.next_minute) = (worked, now + 60 * SECOND);
        // The rows of pictures that are kept come with use, up to a budget, and so does what requests hold of pictures: they
        // are no growth either. Nor is the graph of a step whose shape had not run before: there are only so many shapes.
        let known = PICTURES.iter().chain([&STEP_GRAPHS]).filter_map(|used| r.page.get(used)).map(bytes).fold(0, u64::saturating_add);
        let host = r.process.anonymous.saturating_sub(known);
        self.trend.push(host as f64, self.unexplained(r).map(|b| b as f64), worked);
    }

    pub fn leak(&self) -> Leak {
        self.trend.leak()
    }

    /// Whether the start left the machine less than a twentieth of its memory: the memory that was free, and what it took.
    pub fn tight_start(&self, total: u64, page: &Page) -> Option<(u64, u64)> {
        let needed = self.parts.total() + self.pictures() + ram_tier(page) + total / 20;
        self.plan.available_before.map(|free| (free, needed)).filter(|(free, needed)| free < needed)
    }

    /// `/debug/memory`: the rows, the scratch by buffer, and what other settings would leave room for.
    pub fn json(&self, memory: &Memory, mappings: &[(String, u64)]) -> String {
        #[derive(Serialize)]
        struct Fits {
            /// At the context of now, and at the slots of now.
            slots: Option<u32>,
            max_context: Option<u32>,
        }
        #[derive(Serialize)]
        struct Page<'a> {
            schema: u32,
            memory: &'a Memory,
            planned_bytes: u64,
            available_before_bytes: Option<u64>,
            one_more_slot_bytes: u64,
            fits: Fits,
            scratch: BTreeMap<&'a str, u64>,
            mappings: BTreeMap<&'a str, u64>,
        }
        let (slots, context) = (self.plan.slots, self.plan.limits.max_context);
        let tier = memory.rows.iter().find(|r| r.id == "prefix_ram").map_or(0, |r| r.reserved_bytes);
        // What a new start would find: what is available now, and what this one would give back. On a GPU with memory of its own that
        // is all but the pinned buffer.
        let held = self.reserved(tier);
        // Pictures lie in the process: what it has of them now would come back too, and a card has none of it.
        let of_pictures = memory.rows.iter().filter(|r| PICTURE_ROWS.contains(&r.id.as_str())).filter_map(|r| r.used_bytes).fold(0, u64::saturating_add);
        let (total, free, pictures) = match memory.vram {
            Some(card) => (card.total_bytes, card.free_bytes.saturating_add(held.saturating_sub(SPK_STAGING_BYTES)), 0),
            None => (memory.total_bytes, memory.available_bytes.saturating_add(held).saturating_add(of_pictures), self.pictures()),
        };
        let fits = |slots, context| self.plan.parts(slots, context).total() + pictures + tier + total / 20 <= free;
        // One conversation has at most the whole pool.
        let limit = sparkplug_core::engine::context_limit(self.plan.kv_pool);
        let longest = self.plan.arch.spec().max_context.min(limit) / 1024;
        let of_slots = |n: u32| {
            let p = self.plan.parts(n, context);
            p.kv + p.rings
        };
        let page = Page {
            schema: SCHEMA,
            memory,
            planned_bytes: self.parts.total() + self.pictures() + tier,
            available_before_bytes: self.plan.available_before,
            one_more_slot_bytes: of_slots(slots.max(1) + 1) - of_slots(slots.max(1)),
            fits: Fits { slots: (1..=64).rev().find(|&n| fits(n, context)), max_context: (1..=longest).rev().map(|k| k * 1024).find(|&c| fits(slots, c)) },
            scratch: self.parts.scratch.iter().map(|(name, bytes)| (name.as_str(), *bytes)).collect(),
            mappings: mappings.iter().map(|(name, bytes)| (name.as_str(), *bytes)).collect(),
        };
        serde_json::to_string(&page).unwrap_or_default()
    }
}

/// What each tier of the prefix cache may hold, and what it holds.
const RAM_TIER: [&str; 2] = ["sparkplug_ram_tier_budget_bytes", "sparkplug_ram_tier_used_bytes"];
const SSD_TIER: [&str; 2] = ["sparkplug_ssd_prefix_cache_budget_bytes", "sparkplug_ssd_prefix_cache_live_bytes"];

/// What pictures take of the process's memory: the rows that are kept, and what requests have.
const PICTURES: [&str; 2] = ["sparkplug_picture_cache_bytes", "sparkplug_picture_request_bytes"];
/// The rows of the plan for them.
const PICTURE_ROWS: [&str; 2] = ["picture_rows", "picture_requests"];

/// What the captured step graphs take of the process's memory, by the engine's estimate.
const STEP_GRAPHS: &str = "sparkplug_step_graph_host_bytes";

/// Pages of the pool of `--kv-pool` that hold something.
const KV_POOL_USED: &str = "sparkplug_kv_pool_pages_used";

/// The budget of the RAM tier. The pool takes all of it at the start, where it has its slots: on a device it is in no figure of the
/// process, and what the tier holds of it does not count as growth.
fn ram_tier(page: &Page) -> u64 {
    page.get(RAM_TIER[0]).map_or(0, bytes)
}

/// Bytes as `/metrics` has them: at most as many as its numbers count one by one, so that a sum with them does not wrap.
fn bytes(v: f64) -> u64 {
    v.min((1u64 << 53) as f64) as u64
}

/// The memory of the process, as the leak rule sees it.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(crate) struct Leak {
    /// Growth in half an hour by the median slope, and whether four of five pairs of minutes rise.
    pub half_hour: Option<(f64, bool)>,
    /// Growth since the first request.
    pub since_first: Option<f64>,
    /// The same of what no row explains, while four of five pairs rise: another program that starts takes its memory once.
    pub machine: Option<f64>,
}

impl Leak {
    /// The limits of the soak test, so that both judge alike.
    pub const HALF_HOUR: f64 = 64.0 * MIB;
    pub const SINCE_FIRST: f64 = 256.0 * MIB;
    pub const MACHINE: f64 = 512.0 * MIB;
}

/// One value a minute over half an hour.
#[derive(Debug, Default)]
struct Series {
    minutes: VecDeque<f64>,
    /// As it was when the first request came.
    first: Option<f64>,
    last: f64,
    /// The median of the slopes of all pairs, and the share of pairs that rise.
    slope: Option<(f64, f64)>,
}

impl Series {
    const MINUTES: usize = 30;
    /// Fewer values give no trend.
    const ENOUGH: usize = 10;

    fn push(&mut self, v: f64, working: bool) {
        if working && self.first.is_none() {
            self.first = Some(self.minutes.back().copied().unwrap_or(v));
        }
        if self.minutes.len() > Self::MINUTES {
            self.minutes.pop_front();
        }
        self.minutes.push_back(v);
        self.last = v;
        self.slope = (self.minutes.len() >= Self::ENOUGH).then(|| {
            let m = &self.minutes;
            let mut all: Vec<f64> = (0..m.len()).flat_map(|b| (0..b).map(move |a| (m[b] - m[a]) / (b - a) as f64)).collect();
            all.sort_by(f64::total_cmp);
            let rising = all.iter().filter(|s| **s > 0.0).count();
            ((all[(all.len() - 1) / 2] + all[all.len() / 2]) / 2.0, rising as f64 / all.len() as f64)
        });
    }

    fn rises(&self) -> bool {
        self.minutes.len() > Self::MINUTES && self.slope.is_some_and(|(_, rising)| rising >= 0.8)
    }

    fn since_first(&self) -> Option<f64> {
        Some(self.last - self.first?)
    }
}

#[derive(Debug, Default)]
struct Trend {
    host: Series,
    machine: Series,
}

impl Trend {
    fn push(&mut self, host: f64, unexplained: Option<f64>, working: bool) {
        self.host.push(host, working);
        if let Some(bytes) = unexplained {
            self.machine.push(bytes, working);
        }
    }

    fn per_hour(&self) -> Option<f64> {
        self.host.slope.map(|(per_minute, _)| 60.0 * per_minute)
    }

    fn leak(&self) -> Leak {
        let half_hour = self.host.slope.filter(|_| self.host.minutes.len() > Series::MINUTES);
        Leak {
            half_hour: half_hour.map(|(per_minute, _)| (per_minute * Series::MINUTES as f64, self.host.rises())),
            since_first: self.host.since_first(),
            machine: self.machine.since_first().filter(|_| self.machine.rises()),
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::model::tests::{facts, nemochonk, weights, GEOMETRY, PAYLOAD_SPAN};
    use serde_json::Value;
    use sparkplug_core::backend::SPK_MAX_ENTRIES;
    use sparkplug_core::weights::{TensorDesc, WeightStore};
    use sparkplug_core::{ArchError, ArchId, ArchSpec, BoundArch, RecipeId, ScratchMap, ScratchPlan, TensorReq};

    /// NemoChonk-Nano as far as its memory goes. Its scratch is made up, but grows with the same settings as the real one.
    struct Nano(ArchSpec);

    fn nano() -> Arc<dyn ModelArch> {
        let spec = crate::testing::arch().spec().clone();
        Arc::new(Nano(ArchSpec { max_context: 131_072, n_blocks: 40, max_k: 2, ..spec }))
    }

    impl ModelArch for Nano {
        fn id(&self) -> ArchId {
            ArchId::NEMOCHONK_NANO
        }
        fn spec(&self) -> &ArchSpec {
            &self.0
        }
        fn required_tensors(&self, _: RecipeId) -> Vec<TensorReq> {
            vec![]
        }
        fn state_geometry(&self) -> StateGeometry {
            GEOMETRY
        }
        fn scratch_plan(&self, l: &Limits) -> ScratchPlan {
            let rows = l.max_prefill_rows.max(l.max_step_entries * l.max_step_rows) as u64;
            ScratchPlan { buffers: vec![("streams".into(), rows * 300_000), ("idx_scores".into(), 256 * l.max_context as u64)] }
        }
        fn bind(&self, _: &dyn WeightStore, _: &ScratchMap, _: RecipeId) -> Result<Box<dyn BoundArch>, ArchError> {
            unreachable!("nothing runs")
        }
    }

    /// The flags of `serve` that its memory depends on.
    #[derive(Clone, Copy)]
    struct Flags {
        slots: u32,
        max_concurrency: u32,
        step_batch: u32,
        max_context: u32,
        checkpoint_budget: u64,
        max_prefill_rows: u32,
    }
    const DEFAULTS: Flags = Flags { slots: 8, max_concurrency: 8, step_batch: 8, max_context: 131_072, checkpoint_budget: 4 << 30, max_prefill_rows: 8_192 };

    /// `Plan::new` of the doctor (`crates/sparkplug-cli/src/doctor.rs` on feat/w6-cli), word for word but for the names of its
    /// arguments: weights, slots, checkpoints, scratch.
    fn doctor(arch: &dyn ModelArch, payload_span: u64, a: &Flags) -> [u64; 4] {
        let (geometry, spec) = (arch.state_geometry(), arch.spec());
        let (slots, record) = (a.slots.max(1), geometry.recurrent_bytes.max(1));
        let kv = geometry.kv_layers as u64 * a.max_context as u64 * (geometry.kv_row_bytes + geometry.index_key_bytes) as u64;
        // The records of the budget, those a prefill pass writes, and the empty one.
        let records = (a.checkpoint_budget / record).max(4) + MAX_PASS_CHECKPOINTS as u64 + 1;
        let entries = a.step_batch.min(SPK_MAX_ENTRIES).clamp(1, a.max_concurrency.min(slots).max(1));
        let limits = crate::testing::limits(a.max_prefill_rows, spec, entries, a.max_context);
        let control = entries as u64 * (SpkStepCtl::BYTES + SpkSlotView::BYTES) as u64 + (a.max_prefill_rows as u64 + 1) * 4 + 16;
        [
            payload_span,
            slots as u64 * (kv + geometry.ring_entries.max(1) as u64 * record),
            if geometry.recurrent_bytes > 0 { records * record } else { 0 },
            arch.scratch_plan(&limits).total() + control,
        ]
    }

    fn plan(arch: Arc<dyn ModelArch>, payload_span: u64, a: &Flags) -> MemoryPlan {
        let entries = a.step_batch.min(SPK_MAX_ENTRIES).clamp(1, a.max_concurrency.min(a.slots).max(1));
        let limits = crate::testing::limits(a.max_prefill_rows, arch.spec(), entries, a.max_context);
        MemoryPlan::new(arch, payload_span, true, a.slots, a.checkpoint_budget, limits)
    }

    /// The plan of NemoChonk-Nano with so many slots, made when 120 GiB were free.
    pub(crate) fn nano_plan(slots: u32) -> MemoryPlan {
        MemoryPlan { available_before: Some(120 << 30), ..plan(nano(), PAYLOAD_SPAN, &Flags { slots, ..DEFAULTS }) }
    }

    fn ledger(plan: MemoryPlan) -> Ledger {
        Ledger::new(plan, &facts(), &weights())
    }

    fn readings(page: &Page) -> Readings<'_> {
        Readings {
            records: true,
            machine: Machine { total: 128 << 30, available: 70 << 30, ..Default::default() },
            process: Process { anonymous: 400 << 20, ..Default::default() },
            vram: None,
            page,
            checkpoints: 28_409_856 * 3,
            leased: 2,
            slots: vec![SlotUse { request: Some(1), active: true, kv_bytes: 5_940 * 100 }, SlotUse::default()],
            cached: &[],
        }
    }

    #[test]
    fn the_device_rows_are_the_doctors_plan_to_the_byte() {
        let small = Flags { slots: 3, max_concurrency: 2, step_batch: 8, max_context: 16_384, checkpoint_budget: 1 << 20, max_prefill_rows: 512 };
        let wide = Flags { slots: 16, max_concurrency: 16, step_batch: 4, checkpoint_budget: 9_000_000_000, max_prefill_rows: 4_096, ..DEFAULTS };
        for arch in [nano(), crate::testing::arch()] {
            for flags in [DEFAULTS, small, wide] {
                let page = Page::default();
                let rows = ledger(plan(arch.clone(), PAYLOAD_SPAN, &flags)).rows(&readings(&page));
                let of = |ids: &[&str]| rows.iter().filter(|r| ids.contains(&r.id.as_str())).map(|r| r.reserved_bytes).sum::<u64>();
                let got = [of(&["weights"]), of(&["kv", "rings"]), of(&["checkpoints", "pass_records"]), of(&["scratch", "control"])];
                let want = doctor(arch.as_ref(), PAYLOAD_SPAN, &flags);
                assert_eq!(got, want);
                let device: u64 = rows.iter().filter(|r| r.place == Place::Device).map(|r| r.reserved_bytes).sum();
                assert_eq!(device, want.iter().sum::<u64>() + SHIM_BYTES);
            }
        }
    }

    /// The figures of the design for NemoChonk-Nano as `w25-int4-mxfp8` with the default flags.
    #[test]
    fn nemochonk_has_the_rows_of_the_design() {
        let mut page = Page::default();
        page.read("sparkplug_ram_tier_budget_bytes 8e9\nsparkplug_ram_tier_used_bytes 5e8\nsparkplug_ssd_prefix_cache_budget_bytes 0\n");
        let mut plan = plan(nano(), PAYLOAD_SPAN, &DEFAULTS);
        plan.files.push(FileRow { id: "artifact_cache".into(), path: "/none".into(), range: 0..31_794_925_568 });
        plan.available_before = Some(120 << 30);
        let l = ledger(plan);
        let m = l.memory(readings(&page));
        let row = |id: &str| m.rows.iter().find(|r| r.id == id).map(|r| (r.place, r.reserved_bytes, r.used_bytes)).unwrap();
        assert_eq!(row("weights"), (Place::Device, 31_757_172_736, Some(31_754_837_438)));
        assert_eq!(row("kv"), (Place::Device, 6_228_541_440, Some(594_000)));
        assert_eq!(row("rings"), (Place::Device, 909_115_392, Some(227_278_848)));
        assert_eq!(row("checkpoints"), (Place::Device, 4_289_888_256, Some(85_229_568)));
        assert_eq!(row("pass_records"), (Place::Device, 142_049_280, Some(142_049_280)));
        assert_eq!(row("control"), (Place::Device, 39_252, Some(39_252)));
        assert_eq!((row("shim").1, row("staging")), (8_131_088, (Place::Host, 16_777_216, Some(16_777_216))));
        assert_eq!(row("host_anon"), (Place::Host, 0, Some(400 << 20)));
        assert_eq!(row("prefix_ram"), (Place::Device, 8_000_000_000, Some(500_000_000)));
        assert_eq!(row("artifact_cache"), (Place::PageCache, 31_794_925_568, None));
        assert!(m.rows.iter().all(|r| r.id != "prefix_ssd"), "a tier without a budget is off");
        let device: u64 = m.rows.iter().filter(|r| r.place == Place::Device || r.id == "staging").map(|r| r.reserved_bytes).sum();
        assert_eq!(m.unexplained_bytes, Some((50i64 << 30) - device as i64 - (400 << 20)));

        let needed = |flags: &Flags| doctor(nano().as_ref(), PAYLOAD_SPAN, flags).iter().sum::<u64>() + 8_000_000_000;
        let v: Value = serde_json::from_str(&l.json(&m, &[("Rss".into(), 5)])).unwrap();
        assert_eq!(v["planned_bytes"], needed(&DEFAULTS));
        assert_eq!((&v["one_more_slot_bytes"], &v["mappings"]["Rss"], &v["schema"]), (&892_207_104u64.into(), &5.into(), &1.into()));
        assert_eq!(v["scratch"]["idx_scores"], 256 * 131_072);
        // 70 GiB are free, and a start would give the plan back: the search is the doctor's, on those figures.
        let fits = |slots, max_context| needed(&Flags { slots, max_context, ..DEFAULTS }) + (128 << 30) / 20 <= (70 << 30) + l.reserved(8_000_000_000);
        let slots = v["fits"]["slots"].as_u64().unwrap() as u32;
        assert!(fits(slots, 131_072) && (slots == 64 || !fits(slots + 1, 131_072)) && slots > 8, "{slots}");
        assert_eq!(v["fits"]["max_context"], 131_072);
    }

    #[test]
    fn the_longest_window_that_fits_also_has_to_be_servable() {
        let longest = |kv_pool| {
            let arch = Arc::new(Nano(ArchSpec { max_context: 1_048_576, ..nano().spec().clone() }));
            let l = ledger(MemoryPlan { kv_pool, ..plan(arch, PAYLOAD_SPAN, &DEFAULTS) });
            let m = l.memory(readings(&Page::default()));
            let v: Value = serde_json::from_str(&l.json(&m, &[])).unwrap();
            v["fits"]["max_context"].as_u64().unwrap()
        };
        assert_eq!([0, 524_288, 1_048_575].map(longest), [524_288, 524_288, 1_048_576]);
    }

    /// `--kv-pool 524288`: 2,048 pages of 256 positions and a page table for each of the eight slots.
    #[test]
    fn slots_that_share_a_pool_have_its_pages_and_none_of_their_own() {
        const PAGE: u64 = 1_520_640;
        let pool = || MemoryPlan { kv_pool: 524_288, available_before: Some(120 << 30), ..plan(nano(), PAYLOAD_SPAN, &DEFAULTS) };
        let l = ledger(pool());
        let read = |text: &str| {
            let mut page = Page::default();
            page.read(text);
            page
        };
        // Two slots go on from the same 512 positions, and a third has ended: its conversation is the pool's now.
        let slots =
            |of: &[(Option<u64>, bool, u64)]| of.iter().map(|&(request, active, n)| SlotUse { request, active, kv_bytes: n * 5_940 }).collect::<Vec<_>>();
        let page = read("sparkplug_kv_pool_pages 2048\nsparkplug_kv_pool_pages_free 2042\nsparkplug_kv_pool_pages_used 6\n");
        let three = [(Some(1), true, 600), (Some(2), true, 700), (Some(3), false, 9_000)];
        let m = l.memory(Readings { slots: slots(&three), ..readings(&page) });
        let kv = |m: &Memory| m.rows.iter().find(|r| r.id == "kv").map(|r| (r.place, r.reserved_bytes, r.used_bytes)).unwrap();
        assert_eq!(kv(&m), (Place::Device, 2_048 * PAGE + 8 * 512 * 4, Some(6 * PAGE)));
        assert_eq!(m.slots, slots(&[(Some(1), true, 600), (Some(2), true, 700), (None, false, 0)]));
        // The engine counts its pages without telemetry too. Nobody knows of them before the page was read.
        assert_eq!(kv(&l.memory(Readings { records: false, ..readings(&page) })).2, Some(6 * PAGE));
        let unread = Page::default();
        assert_eq!(kv(&l.memory(readings(&unread))).2, None);

        // One more slot has its ring and its table. The longest context is the pool's length, if that is less than the model's.
        let json = |l: &Ledger| serde_json::from_str::<Value>(&l.json(&l.memory(readings(&page)), &[])).unwrap();
        let v = json(&l);
        assert_eq!((&v["one_more_slot_bytes"], &v["fits"]["max_context"]), (&(113_639_424u64 + 512 * 4).into(), &131_072.into()));
        assert_eq!(json(&ledger(MemoryPlan { kv_pool: 65_536, ..pool() }))["fits"]["max_context"], 65_536);
        // With memory of its own each slot counts for what it holds, whatever the page says.
        let own = ledger(plan(nano(), PAYLOAD_SPAN, &DEFAULTS));
        let m = own.memory(Readings { slots: slots(&three), ..readings(&page) });
        assert_eq!((kv(&m).1, kv(&m).2, m.slots), (6_228_541_440, Some(10_300 * 5_940), slots(&three)));
    }

    #[test]
    fn the_rows_of_the_reference_backend_are_in_the_process() {
        let page = with_ram_tier(0);
        let l = ledger(MemoryPlan { on_device: false, available_before: Some(71 << 30), ..plan(nano(), PAYLOAD_SPAN, &DEFAULTS) });
        let m = l.memory(readings(&page));
        assert!(m.rows.iter().all(|r| r.place != Place::Device && r.id != "shim" && r.id != "staging"));
        assert_eq!(m.rows[0], MemoryRow { id: "weights".into(), place: Place::PageCache, reserved_bytes: PAYLOAD_SPAN, used_bytes: None });
        assert_eq!(m.unexplained_bytes, Some((1i64 << 30) - (400 << 20)));
    }

    /// The n-gram table of a Qwen4 is part of the payload, and no machine copies it.
    #[test]
    fn what_stays_in_the_file_takes_no_memory_of_the_device() {
        const TABLE: u64 = 20_480_458_752;
        let mut tensors = nemochonk();
        tensors.push(TensorDesc { role: 0xAC, layer: 1, bytes: TABLE, ..tensors[0].clone() });
        let (w, page) = (Weights::of(&tensors, 40, 0), Page::default());
        let row = |on_device| {
            let plan = MemoryPlan { on_device, ..plan(nano(), PAYLOAD_SPAN + TABLE, &DEFAULTS) };
            Ledger::new(plan, &facts(), &w).rows(&readings(&page)).swap_remove(0)
        };
        assert_eq!((row(true).reserved_bytes, row(true).used_bytes), (PAYLOAD_SPAN, Some(31_754_837_438)));
        assert_eq!((row(false).reserved_bytes, row(false).used_bytes), (PAYLOAD_SPAN + TABLE, None));
    }

    #[test]
    fn a_gpu_with_memory_of_its_own_holds_the_rows_there() {
        let page = Page::default();
        let l = ledger(MemoryPlan { available_before: Some(71 << 30), ..plan(nano(), PAYLOAD_SPAN, &DEFAULTS) });
        let vram = Some(Vram { total_bytes: 80 << 30, used_bytes: 45 << 30, free_bytes: 35 << 30 });
        let m = l.memory(Readings { vram, ..readings(&page) });
        assert_eq!((m.vram, m.unexplained_bytes), (vram, Some((1i64 << 30) - (16 << 20) - (400 << 20))));
    }

    /// 24 GB on the card and 512 GB in the machine: what else would fit has to fit on the card.
    #[test]
    fn what_fits_is_asked_of_the_memory_that_holds_the_rows() {
        let small = Flags { slots: 2, max_concurrency: 2, max_context: 8_192, checkpoint_budget: 1 << 30, ..DEFAULTS };
        let span = 12 << 30;
        let l = ledger(plan(nano(), span, &small));
        let page = Page::default();
        let machine = Machine { total: 512 << 30, available: 400 << 30, ..Default::default() };
        let (total, held) = (24u64 << 30, l.reserved(0) - SPK_STAGING_BYTES);
        let vram = Some(Vram { total_bytes: total, used_bytes: held, free_bytes: total - held });
        let m = l.memory(Readings { machine, vram, ..readings(&page) });
        let v: Value = serde_json::from_str(&l.json(&m, &[])).unwrap();
        let needed = |flags: &Flags| doctor(nano().as_ref(), span - weights().in_file(), flags).iter().sum::<u64>();
        let fits = |slots, max_context| needed(&Flags { slots, max_context, ..small }) + total / 20 <= total;
        let slots = v["fits"]["slots"].as_u64().unwrap() as u32;
        assert!(fits(slots, 8_192) && !fits(slots + 1, 8_192) && (3..64).contains(&slots), "{slots}");
        let context = v["fits"]["max_context"].as_u64().unwrap() as u32;
        assert!(fits(2, context) && (context == 131_072 || !fits(2, context + 1024)), "{context}");
    }

    /// `/proc` and the driver may say anything: no sum with their figures wraps.
    #[test]
    fn a_memory_beyond_all_measure_has_room_for_everything() {
        let (page, l) = (with_ram_tier(0), ledger(nano_plan(8)));
        for bytes in [u64::MAX, 1 << 63] {
            let machine = Machine { total: bytes, available: bytes, ..Default::default() };
            let process = Process { anonymous: bytes, ..Default::default() };
            for vram in [None, Some(Vram { total_bytes: bytes, used_bytes: 0, free_bytes: bytes })] {
                let m = l.memory(Readings { machine, process, vram, ..readings(&page) });
                assert!(m.unexplained_bytes.is_some_and(|b| b < -(1 << 62)), "{:?}", m.unexplained_bytes);
                let v: Value = serde_json::from_str(&l.json(&m, &[])).unwrap();
                assert_eq!((v["fits"]["slots"].as_u64(), v["fits"]["max_context"].as_u64()), (Some(64), Some(131_072)));
            }
        }
    }

    /// With all file descriptors in use nothing of `/proc` can be read. That is no memory of zero bytes.
    #[test]
    fn a_proc_that_cannot_be_read_is_unknown_and_leaves_no_trace_in_the_trend() {
        let page = Page::default();
        let fine = || readings(&page);
        let no_process = || Readings { process: Process::default(), ..fine() };
        let no_machine = || Readings { machine: Machine::default(), ..fine() };
        let mut l = ledger(nano_plan(8));
        for unread in [no_process(), no_machine()] {
            assert_eq!(l.memory(unread).unexplained_bytes, None);
        }
        let anon = |m: Memory| m.rows.iter().find(|r| r.id == "host_anon").unwrap().used_bytes;
        assert_eq!((anon(l.memory(fine())), anon(l.memory(no_process()))), (Some(400 << 20), None));
        // The first request comes in just such a second.
        l.second(0, &no_process(), true);
        l.second(SECOND, &no_machine(), true);
        (2..40).for_each(|i| l.second(i * 60 * SECOND, &fine(), true));
        assert_eq!(l.leak(), Leak { half_hour: Some((0.0, false)), since_first: Some(0.0), machine: None });
        // And one later costs a second, not a minute.
        l.second(40 * 60 * SECOND, &no_process(), true);
        let before = l.trend.host.minutes.len();
        l.second(40 * 60 * SECOND + SECOND, &Readings { process: Process { anonymous: 900 << 20, ..Default::default() }, ..fine() }, true);
        assert_eq!((l.trend.host.minutes.len(), l.trend.host.last), (before, 900.0 * MIB));
    }

    /// A page of `/metrics` with a RAM tier of 8 GB that holds so many bytes.
    fn with_ram_tier(used: u64) -> Page {
        let mut page = Page::default();
        page.read(&format!("sparkplug_ram_tier_budget_bytes 8000000000\nsparkplug_ram_tier_used_bytes {used}\n"));
        page
    }

    #[test]
    fn a_ram_tier_that_fills_is_no_memory_that_grows() {
        let mut l = ledger(nano_plan(8));
        let without = l.memory(readings(&Page::default())).unexplained_bytes.unwrap();
        for minute in 0..40 {
            // It fills within a quarter of an hour, and is empty again at the end.
            let page = with_ram_tier(if minute < 35 { 500_000_000 * minute.min(16) } else { 0 });
            assert_eq!(l.memory(readings(&page)).unexplained_bytes, Some(without - 8_000_000_000), "it is taken before it is used");
            l.second(minute * 60 * SECOND, &readings(&page), true);
            assert_eq!(l.trend.per_hour().unwrap_or(0.0), 0.0);
        }
        assert_eq!(l.leak(), Leak { half_hour: Some((0.0, false)), since_first: Some(0.0), machine: None });
    }

    /// `--vision` allocates its encoder beside what the text model needs.
    #[test]
    fn the_image_encoder_is_in_the_plan() {
        const ENCODER: u64 = 4 << 30;
        let page = Page::default();
        let with = |encoder: u64| ledger(MemoryPlan { image_encoder: encoder, ..nano_plan(8) });
        let (without, l) = (with(0), with(ENCODER));
        let row = |l: &Ledger| l.rows(&readings(&page)).into_iter().find(|r| r.id == "image_encoder").map(|r| (r.place, r.reserved_bytes, r.used_bytes));
        assert_eq!((row(&without), row(&l)), (None, Some((Place::Device, ENCODER, Some(ENCODER)))));
        // It is not what other programs took.
        let unexplained = |l: &Ledger| l.memory(readings(&page)).unexplained_bytes.unwrap();
        assert_eq!(unexplained(&without) - unexplained(&l), ENCODER as i64);
        let json = |l: &Ledger| serde_json::from_str::<Value>(&l.json(&l.memory(readings(&page)), &[])).unwrap();
        let (before, after) = (json(&without), json(&l));
        assert_eq!(after["planned_bytes"].as_u64().unwrap() - before["planned_bytes"].as_u64().unwrap(), ENCODER);
        // A new start gives it back and takes it again.
        assert_eq!(after["fits"], before["fits"]);
        // The same start, with less left over.
        let needed = |l: Ledger| Ledger { plan: MemoryPlan { available_before: Some(0), ..l.plan.clone() }, ..l }.tight_start(128 << 30, &page).unwrap().1;
        assert_eq!(needed(l) - needed(without), ENCODER);
    }

    /// The rows of pictures lie in the memory of the process, up to `--vision-cache-budget`.
    #[test]
    fn a_picture_cache_that_fills_is_no_leak() {
        let mut l = ledger(nano_plan(8));
        let explained = l.memory(readings(&Page::default())).unexplained_bytes.unwrap();
        // It fills with 16 MiB a minute up to its 512 MiB. From the 40th minute on something else grows.
        for minute in 0..75u64 {
            let (kept, leaked) = ((minute * 16).min(512) << 20, (minute.saturating_sub(40) * 8) << 20);
            let mut page = Page::default();
            page.read(&format!("sparkplug_picture_cache_bytes {kept}\n"));
            let taken = kept + leaked;
            let now = || Readings {
                machine: Machine { available: (70 << 30) - taken, ..readings(&page).machine },
                process: Process { anonymous: (400 << 20) + taken, ..Default::default() },
                ..readings(&page)
            };
            assert_eq!(l.memory(now()).unexplained_bytes, Some(explained), "the process has it");
            l.second(minute * 60 * SECOND, &now(), true);
            let leak = l.leak();
            if minute <= 40 {
                assert!(leak.half_hour.is_none_or(|(bytes, _)| bytes == 0.0) && leak.since_first == Some(0.0), "minute {minute}: {leak:?}");
            }
        }
        assert_eq!(l.leak().since_first, Some(34.0 * 8.0 * MIB), "what is no picture still counts");
    }

    /// What there may be of pictures is in the plan beside the encoder, and each of the three is there once.
    #[test]
    fn what_there_may_be_of_pictures_has_rows_and_is_in_every_sum() {
        const ENCODER: u64 = 3 << 30;
        const BUDGETS: PictureBudgets = PictureBudgets { kept: 256 << 20, requests: 525 << 20 };
        let mut page = Page::default();
        page.read("sparkplug_picture_cache_bytes 8411136\nsparkplug_picture_request_bytes 40000\n");
        let blind = MemoryPlan { available_before: Some(0), ..nano_plan(8) };
        let sees = MemoryPlan { image_encoder: ENCODER, pictures: Some(BUDGETS), ..blind.clone() };
        for (on_device, place) in [(true, Place::Device), (false, Place::Host)] {
            let [without, l] = [&blind, &sees].map(|plan| ledger(MemoryPlan { on_device, ..plan.clone() }));
            let [before, m] = [&without, &l].map(|l| l.memory(readings(&page)));
            let more: Vec<_> = m.rows.iter().filter(|r| before.rows.iter().all(|b| b.id != r.id)).cloned().collect();
            let row = |id: &str, place, reserved_bytes, used| MemoryRow { id: id.into(), place, reserved_bytes, used_bytes: Some(used) };
            let kept = row("picture_rows", Place::Host, BUDGETS.kept, 8_411_136);
            assert_eq!(more, [row("image_encoder", place, ENCODER, ENCODER), kept, row("picture_requests", Place::Host, BUDGETS.requests, 40_000)]);
            // The memory of the process is in three rows now, and each byte in one of them.
            let ids = [PICTURE_ROWS[0], PICTURE_ROWS[1], "host_anon"];
            let host = |m: &Memory| m.rows.iter().filter(|r| ids.contains(&r.id.as_str())).filter_map(|r| r.used_bytes).sum::<u64>();
            assert_eq!((host(&m), host(&before)), (400 << 20, 400 << 20));
            // What there is of them lies in the process, which is counted. The encoder does not, unless the engine does.
            let encoder = if on_device { ENCODER as i64 } else { 0 };
            assert_eq!(m.unexplained_bytes, before.unexplained_bytes.map(|b| b - encoder));
            let planned = |l: &Ledger, m: &Memory| serde_json::from_str::<Value>(&l.json(m, &[])).unwrap()["planned_bytes"].as_u64().unwrap();
            assert_eq!(planned(&l, &m) - planned(&without, &before), ENCODER + BUDGETS.total());
            // A start needs room for all of it.
            let needed = |l: &Ledger| l.tight_start(128 << 30, &page).unwrap().1;
            assert_eq!(needed(&l) - needed(&without), ENCODER + BUDGETS.total());
        }
    }

    /// What else would fit does not depend on how much of the budgets is taken now: a new start gives it back.
    #[test]
    fn pictures_that_are_held_now_are_not_counted_a_second_time() {
        const HELD: u64 = 700 << 20;
        let budgets = PictureBudgets { kept: 256 << 20, requests: 525 << 20 };
        let fits = |pictures: Option<PictureBudgets>, vram: Option<Vram>, available: u64, held: u64| {
            let l = ledger(MemoryPlan { pictures, ..nano_plan(8) });
            let kept = held.min(budgets.kept);
            let mut page = Page::default();
            page.read(&format!("sparkplug_picture_cache_bytes {kept}\nsparkplug_picture_request_bytes {}\n", held - kept));
            let m = l.memory(Readings { machine: Machine { available, ..readings(&page).machine }, vram, ..readings(&page) });
            let v: Value = serde_json::from_str(&l.json(&m, &[])).unwrap();
            [&v["fits"]["slots"], &v["fits"]["max_context"]].map(|v| v.as_u64())
        };
        // Steps that are smaller than what is held, over more than a slot.
        let steps: Vec<_> = (0..12).map(|step| (10 << 30) + step * (100 << 20)).collect();
        let empty: Vec<_> = steps.iter().map(|&available| fits(Some(budgets), None, available, 0)).collect();
        let full: Vec<_> = steps.iter().map(|&available| fits(Some(budgets), None, available - HELD, HELD)).collect();
        assert_eq!(full, empty);
        assert_ne!(empty[0], empty[11], "a step that is counted twice shows");
        // The budgets need room in the machine, and none on a card.
        let blind: Vec<_> = steps.iter().map(|&available| fits(None, None, available, 0)).collect();
        assert_ne!(blind, empty);
        for &free_bytes in &steps {
            let card = Some(Vram { total_bytes: 128 << 30, used_bytes: (128 << 30) - free_bytes, free_bytes });
            assert_eq!(fits(Some(budgets), card, 60 << 30, HELD), fits(None, card, 60 << 30, 0));
        }
    }

    /// Sessions that bring more pictures from turn to turn have requests hold more and more, up to a budget.
    #[test]
    fn what_requests_hold_of_pictures_is_no_leak() {
        let run = |leak: u64| {
            let mut l = ledger(nano_plan(8));
            for minute in 0..40 {
                let (kept, requests) = (100 << 20, (minute * 12) << 20);
                let mut page = Page::default();
                page.read(&format!("sparkplug_picture_cache_bytes {kept}\nsparkplug_picture_request_bytes {requests}\n"));
                let anonymous = (400 << 20) + kept + requests + minute * leak;
                l.second(minute * 60 * SECOND, &Readings { process: Process { anonymous, ..Default::default() }, ..readings(&page) }, true);
            }
            l.leak()
        };
        assert_eq!(run(0), Leak { half_hour: Some((0.0, false)), since_first: Some(0.0), machine: None });
        assert_eq!(run(3 << 20).half_hour, Some((90.0 * MIB, true)));
    }

    /// The graphs of steps lie in the memory of the process, have a row of their own, and come as new shapes run.
    #[test]
    fn step_graphs_have_a_row_and_are_no_leak() {
        let mut l = ledger(nano_plan(8));
        let used = |m: &Memory, id: &str| m.rows.iter().find(|r| r.id == id).map(|r| (r.place, r.reserved_bytes, r.used_bytes));
        let none = l.memory(readings(&Page::default()));
        assert_eq!(used(&none, "step_graphs"), None, "a server that says nothing of them, or has none yet");
        for minute in 0..75u64 {
            let (graphs, leaked) = ((minute * 7) << 20, (minute.saturating_sub(40) * 8) << 20);
            let mut page = Page::default();
            page.read(&format!("sparkplug_step_graphs {minute}\nsparkplug_step_graph_host_bytes {graphs}\n"));
            let now = || Readings {
                machine: Machine { available: (70 << 30) - graphs - leaked, ..readings(&page).machine },
                process: Process { anonymous: (400 << 20) + graphs + leaked, ..Default::default() },
                ..readings(&page)
            };
            let m = l.memory(now());
            assert_eq!(used(&m, "step_graphs"), (graphs > 0).then_some((Place::Host, 0, Some(graphs))), "minute {minute}");
            assert_eq!(used(&m, "host_anon"), Some((Place::Host, 0, Some((400 << 20) + leaked))), "each byte is in one row");
            assert_eq!(m.unexplained_bytes, none.unexplained_bytes, "the process has them");
            l.second(minute * 60 * SECOND, &now(), true);
            assert!(minute > 40 || l.leak().since_first == Some(0.0), "minute {minute}: {:?}", l.leak());
        }
        assert_eq!(l.leak().since_first, Some(34.0 * 8.0 * MIB), "what is no graph still counts");
    }

    #[test]
    fn a_start_with_little_memory_left_is_tight() {
        let start = |before: u64| ledger(MemoryPlan { available_before: Some(before), ..plan(nano(), PAYLOAD_SPAN, &DEFAULTS) });
        let total = 128u64 << 30;
        let needed = doctor(nano().as_ref(), PAYLOAD_SPAN, &DEFAULTS).iter().sum::<u64>() + total / 20;
        let none = Page::default();
        assert_eq!(start(needed).tight_start(total, &none), None);
        assert_eq!(start(needed - 1).tight_start(total, &none), Some((needed - 1, needed)));
        assert_eq!(start(needed).tight_start(total, &with_ram_tier(0)), Some((needed, needed + 8_000_000_000)));
        assert_eq!(ledger(plan(nano(), PAYLOAD_SPAN, &DEFAULTS)).tight_start(total, &none), None, "nobody looked");
    }

    /// Minutes of `at(minute)` MiB, all with requests.
    fn trend(minutes: usize, host: impl Fn(usize) -> f64, machine: impl Fn(usize) -> f64) -> Trend {
        let mut t = Trend::default();
        (0..minutes).for_each(|i| t.push(MIB * host(i), Some(MIB * machine(i)), true));
        t
    }

    #[test]
    fn the_trend_is_the_median_of_all_slopes() {
        assert_eq!(trend(9, |i| i as f64, |_| 0.0).per_hour(), None);
        // Two MiB a minute, with one minute far off: a mean would follow it.
        let t = trend(31, |i| if i == 20 { 9_000.0 } else { 2.0 * i as f64 }, |_| 0.0);
        assert_eq!(t.per_hour(), Some(120.0 * MIB));
        assert_eq!(t.leak(), Leak { half_hour: Some((60.0 * MIB, true)), since_first: Some(60.0 * MIB), machine: None });
    }

    #[test]
    fn memory_that_goes_up_and_down_does_not_rise() {
        let t = trend(200, |i| 100.0 + 50.0 * (i % 3) as f64, |i| [0.0, 4_000.0][(i > 180) as usize]);
        let l = t.leak();
        assert!(!l.half_hour.unwrap().1);
        assert_eq!(l.machine, None, "a program that starts takes its memory once");
        assert_eq!(trend(31, |_| 0.0, |i| 20.0 * i as f64).leak().machine, Some(600.0 * MIB));
    }

    #[test]
    fn growth_counts_from_the_first_request() {
        let mut t = Trend::default();
        for (mib, working) in [(100.0, false), (400.0, false), (450.0, true), (700.0, true)] {
            t.push(MIB * mib, None, working);
        }
        assert_eq!(t.leak(), Leak { half_hour: None, since_first: Some(300.0 * MIB), machine: None });
    }
}
