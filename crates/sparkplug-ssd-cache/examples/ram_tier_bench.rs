//! What the RAM tier saves in simulated chat traffic, and what it costs: the figures of ADR-006.
//!
//! `cargo run --release -p sparkplug-ssd-cache --example ram_tier_bench`
//!
//! The state pool is the real one, at the sizes of NemoChonk-Nano. The device behind it has no memory and
//! counts what it is told to copy. The traffic is made up, since no log of real use exists yet:
//! conversations begin with one of three system prompts or with none, go on after the answer, and now
//! and then ask for the last answer again or change an earlier message.
//!
//! It prints the columns "Without a tier" and "1/8" of the ADR's table, and the time and the copies of an
//! `acquire`. For the other columns change `GOING_BACK` in `sparkplug-core/src/state/tier.rs`; for LRU,
//! make `worth` there the time of the last use, `used as f64`.
//!
//! No GPU is involved: nobody has timed the copies yet.
use std::time::Instant;

use sparkplug_core::arch::StateGeometry;
use sparkplug_core::backend::{Backend, Buf, BufSlice, Dev, DeviceCaps, GraphId, KernelCall, MemClass};
use sparkplug_core::error::BackendError;
use sparkplug_core::ids::{floor64, Position, TokenId};
use sparkplug_core::state::{CachePolicy, CheckpointKind, HostStatePool, Outcome, PoolConfig, SlotLease, StatePool};
use sparkplug_core::weights::HostRegion;

/// Histories that go through one pool, one after the other.
const HISTORIES: u64 = 3;
const REQUESTS: usize = 4_000;
/// The first requests of a history find little to resume from and are not counted.
const WARM_UP: usize = 200;
/// Budgets of the RAM tier, in GiB.
const TIERS: [u64; 6] = [0, 1, 2, 4, 8, 16];
/// Rows of a prefill pass.
const PASS: u32 = 8_192;

struct Traffic {
    name: &'static str,
    /// Conversations at a time.
    conversations: usize,
    /// The next request belongs to the `k`-th most recently used one with a weight of `1 / k^recency`.
    recency: f64,
    /// The share of requests that ask for the last answer again, and that change an earlier message.
    repeats: f64,
    edits: f64,
    /// Median tokens of a message and of an answer.
    message: f64,
    answer: f64,
}

const CHAT: Traffic = Traffic { name: "24 conversations", conversations: 24, recency: 1.0, repeats: 0.06, edits: 0.05, message: 150.0, answer: 250.0 };

const TRAFFIC: [Traffic; 4] = [
    CHAT,
    Traffic { name: "60 conversations", conversations: 60, recency: 0.7, ..CHAT },
    Traffic { name: "25 % edits, 15 % repeats", edits: 0.25, repeats: 0.15, ..CHAT },
    Traffic { name: "Agents with long tool outputs", conversations: 30, message: 1_200.0, answer: 120.0, ..CHAT },
];

struct Conversation {
    /// Everything said so far.
    text: Vec<TokenId>,
    /// Where its prompts ended.
    prompts: Vec<usize>,
    /// Requests until it is over.
    left: u64,
}

/// Makes the requests up. No token is said twice, so prompts share only what one took from another.
struct Users<'a> {
    kind: &'a Traffic,
    random: u64,
    said: std::ops::RangeFrom<TokenId>,
    systems: Vec<Vec<TokenId>>,
    /// The most recently used first.
    conversations: Vec<Conversation>,
}

impl<'a> Users<'a> {
    fn new(kind: &'a Traffic, history: u64) -> Self {
        let mut said = (history as TokenId) << 30..;
        let systems = [600, 2_500, 7_000].map(|n| said.by_ref().take(n).collect()).to_vec();
        Users { kind, random: history * 7919 + 17, said, systems, conversations: vec![] }
    }

    /// Evenly between 0 and 1.
    fn unit(&mut self) -> f64 {
        self.random = self.random.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        (((self.random >> 33) % (1 << 30)) as f64 + 0.5) / (1u64 << 30) as f64
    }

    /// A length with this median, log-normal: most are short, and a few are very long.
    fn length(&mut self, median: f64, sigma: f64, most: u64) -> u64 {
        let normal = (-2.0 * self.unit().ln()).sqrt() * (std::f64::consts::TAU * self.unit()).cos();
        ((median.ln() + sigma * normal).exp() as u64).clamp(1, most)
    }

    fn say(&mut self, tokens: u64) -> Vec<TokenId> {
        self.said.by_ref().take(tokens as usize).collect()
    }

    /// The next request: its conversation, which leaves the list, and the prompt.
    fn ask(&mut self) -> (Conversation, Vec<TokenId>) {
        let begins = self.conversations.len() < self.kind.conversations && self.unit() < 0.5 || self.conversations.is_empty();
        if begins {
            let system = (self.unit() * self.unit() * self.systems.len() as f64) as usize;
            let text = if self.unit() < 0.15 { vec![] } else { self.systems[system].clone() };
            let left = 1 + self.length(8.0, 0.9, 80);
            self.conversations.insert(0, Conversation { text, prompts: vec![], left });
        }
        let weights: Vec<f64> = (1..=self.conversations.len()).map(|k| 1.0 / (k as f64).powf(self.kind.recency)).collect();
        let mut x = self.unit() * weights.iter().sum::<f64>();
        let mut k = 0;
        while k + 1 < weights.len() && x > weights[k] {
            x -= weights[k];
            k += 1;
        }
        let mut c = self.conversations.remove(if begins { 0 } else { k });

        let what = self.unit();
        if let (true, Some(&last)) = (what < self.kind.repeats, c.prompts.last()) {
            let prompt = c.text[..last].to_vec();
            return (c, prompt);
        }
        if what < self.kind.repeats + self.kind.edits && c.prompts.len() > 1 {
            // Back to about where the message of an earlier prompt began. A recent one is the likeliest.
            let back = 1 + (self.unit() * self.unit() * (c.prompts.len() - 1) as f64) as usize;
            let at = c.prompts.len() - back;
            c.text.truncate((c.prompts[at - 1] + c.prompts[at]) / 2);
            c.prompts.truncate(at);
        }
        let message = self.length(self.kind.message, 1.3, 12_000);
        let prompt = [&c.text[..], &self.say(message)].concat();
        (c, prompt)
    }

    /// The conversation goes on after this answer, unless that was its last.
    fn answered(&mut self, mut c: Conversation, prompt: usize, text: Vec<TokenId>) {
        c.text = text;
        if c.prompts.last() != Some(&prompt) {
            c.prompts.push(prompt);
        }
        c.left -= 1;
        if c.left > 0 {
            self.conversations.insert(0, c);
        }
    }
}

/// A device without memory: it hands out addresses and counts what is copied.
struct Device {
    caps: DeviceCaps,
    next: Dev,
    copies: u64,
    bytes: u64,
}

impl Backend for Device {
    fn caps(&self) -> &DeviceCaps {
        &self.caps
    }
    fn alloc(&mut self, bytes: u64, class: MemClass) -> Result<Buf, BackendError> {
        let dev = self.next;
        self.next += bytes.next_multiple_of(4096) + 4096;
        Ok(Buf { dev, bytes, class })
    }
    fn free(&mut self, _: Buf) {}
    fn adopt(&mut self, _: HostRegion, _: bool) -> Result<Dev, BackendError> {
        unreachable!()
    }
    fn copy(&mut self, dst: BufSlice, _: BufSlice) -> Result<(), BackendError> {
        self.copies += 1;
        self.bytes += dst.bytes;
        Ok(())
    }
    fn launch(&mut self, _: &KernelCall<'_>) -> Result<(), BackendError> {
        Ok(())
    }
    fn begin_graph(&mut self) -> Result<(), BackendError> {
        Ok(())
    }
    fn end_graph(&mut self) -> Result<GraphId, BackendError> {
        unreachable!()
    }
    fn run_graph(&mut self, _: GraphId) -> Result<(), BackendError> {
        Ok(())
    }
    fn sync(&mut self) -> Result<(), BackendError> {
        Ok(())
    }
    fn write(&mut self, _: Dev, _: &[u8]) -> Result<(), BackendError> {
        Ok(())
    }
    fn read(&mut self, _: Dev, _: &mut [u8]) -> Result<(), BackendError> {
        Ok(())
    }
}

/// Runs a request the way the engine does, from its `acquire` on: prefill up to the last token of the
/// prompt, which has `prompt` tokens, and then the answer. `text` is both.
fn run(pool: &mut HostStatePool, device: &mut Device, mut lease: SlotLease, text: &[TokenId], prompt: usize) {
    let (mut at, end, last) = (lease.restored_to, prompt as Position - 1, text.len() as Position);
    while at < end {
        let rows = pool.prefill_pass_rows(&lease, at, PASS.min((end - at) as u32));
        let wanted = pool.wanted_checkpoints(&lease, at, rows).positions(at);
        pool.absorb_checkpoints(&mut lease, &wanted, device).unwrap();
        let upto = at + rows as Position;
        pool.commit(&mut lease, &text[at as usize..upto as usize], upto);
        at = upto;
    }
    if lease.restored_to < end {
        pool.store_checkpoint(&mut lease, end, CheckpointKind::Turn, 0, device).unwrap();
    }
    while at < last {
        let upto = floor64(at + 64).min(last);
        pool.commit(&mut lease, &text[at as usize..upto as usize], upto);
        if upto == floor64(upto) {
            pool.store_checkpoint(&mut lease, upto, CheckpointKind::Tail, 0, device).unwrap();
        }
        at = upto;
    }
    pool.release(lease, Outcome::Ok);
}

/// What the requests cost, each list sorted.
#[derive(Default)]
struct Cost {
    /// Prompt tokens computed again, summed over the requests: all but those that are new.
    again: u64,
    acquire_ns: Vec<u64>,
    copies: Vec<u64>,
    bytes: Vec<u64>,
}

impl Cost {
    fn again(&self) -> f64 {
        self.again as f64 / self.copies.len() as f64
    }
}

fn simulate(kind: &Traffic, gib: u64) -> Cost {
    let g = StateGeometry { kv_layers: 9, kv_row_bytes: 528, index_key_bytes: 132, recurrent_bytes: 28_409_856, checkpoint_grid: 64, ring_entries: 4 };
    let caps = DeviceCaps {
        name: "no memory".into(),
        is_reference: true,
        sm_count: 0,
        in_graph_stochastic: true,
        mtp_drafter: true,
        head_screen: true,
        step_entries: 1,
    };
    let mut device = Device { caps, next: 4096, copies: 0, bytes: 0 };
    let cfg = PoolConfig::default();
    let mut pool = HostStatePool::new(g, cfg, &mut device).unwrap().with_ram_tier(gib << 30, &mut device).unwrap();
    let mut cost = Cost::default();
    for history in 0..HISTORIES {
        let mut users = Users::new(kind, history);
        for i in 0..REQUESTS {
            let (c, prompt) = users.ask();
            let answer = users.length(kind.answer, 0.9, 3_000);
            if prompt.len() as u64 + answer + 64 > cfg.capacity_tokens {
                // Too long to go on: the conversation is over.
                continue;
            }
            (device.copies, device.bytes) = (0, 0);
            let t = Instant::now();
            let lease = pool.acquire(&prompt, CachePolicy::UseAndStore, &mut device).unwrap();
            let took = t.elapsed();
            if i > WARM_UP {
                // Without its last token, which the first decode step computes in any case.
                let known = c.text.iter().zip(&prompt[..prompt.len() - 1]).take_while(|(said, asked)| said == asked).count();
                cost.again += known as u64 - lease.restored_to;
                cost.acquire_ns.push(took.as_nanos() as u64);
                cost.copies.push(device.copies);
                cost.bytes.push(device.bytes);
            }
            let text = [&prompt[..], &users.say(answer)].concat();
            run(&mut pool, &mut device, lease, &text, prompt.len());
            users.answered(c, prompt.len(), text);
        }
    }
    assert_eq!(pool.stats().checkpoints_refused, 0, "a state was not whole");
    for list in [&mut cost.acquire_ns, &mut cost.copies, &mut cost.bytes] {
        list.sort_unstable();
    }
    cost
}

fn main() {
    println!("load average: {}", std::fs::read_to_string("/proc/loadavg").unwrap_or_default().trim());
    let kinds = std::thread::scope(|s| {
        let kinds = TRAFFIC.each_ref().map(|kind| s.spawn(move || TIERS.map(|gib| simulate(kind, gib))));
        kinds.map(|k| k.join().unwrap())
    });
    println!("| Traffic | RAM tier | Prompt tokens computed again | `acquire`, ms: p50, p99, most | Copies: p50, p99, most | MiB: p50, p99, most |");
    println!("|---|---:|---:|---:|---:|---:|");
    for (kind, costs) in TRAFFIC.iter().zip(&kinds) {
        for (gib, cost) in TIERS.iter().zip(costs) {
            let at = |list: &[u64], unit: f64, digits: usize| {
                [0.5, 0.99, 1.0].map(|share| format!("{:.digits$}", list[((list.len() - 1) as f64 * share) as usize] as f64 / unit)).join(", ")
            };
            let (ms, copies, mib) = (at(&cost.acquire_ns, 1e6, 3), at(&cost.copies, 1.0, 0), at(&cost.bytes, (1u64 << 20) as f64, 0));
            println!("| {} | {gib} GiB | {:.0} | {ms} | {copies} | {mib} |", kind.name, cost.again());
        }
        assert!(costs.windows(2).all(|w| w[0].again() > w[1].again()), "{}: a larger tier has to save more", kind.name);
    }
}
