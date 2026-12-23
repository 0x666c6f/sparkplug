//! What the CPU reference costs at NemoChonk-Nano's widths, and what an export costs beside the trunk:
//! `cargo bench -p sparkplug-eagle3 --bench hot_path -- [FILTER]...`. A CPU benchmark on one thread; nothing here
//! touches a device. Each line is the median and the best of seven timings in milliseconds, and a digest of the bits
//! that were computed. `forward` has to stay the engine's drafter to the bit, so a change that makes a line faster
//! leaves its digest as it was.
//!
//! The milliseconds are those that the process had a core, so what else runs on the machine counts only for the
//! caches and the memory it takes. The cores of a DGX Spark are of two kinds: pin it to one (`taskset -c 5`).
//!
//! The weights are made up. The drafter has the widths of the real one, but 1,024 tokens in place of 262,144 and
//! 16 experts in place of 512, which a draft does not notice: it reads one embedding and ten experts either way.
//! It takes 1.5 GB instead of 17.
use std::cell::LazyCell;
use std::hint::black_box;

use sparkplug_core::layouts::GroupMatrix;
use sparkplug_core::numerics::{bf16_to_f32, f32_to_bf16, round_bf16};
use sparkplug_core::ArchId;
use sparkplug_eagle3::export::{extract_top_k_logits, LogitDtype, TapConfig, TapSequence, TapShardReader, TapShardWriter};
use sparkplug_eagle3::forward::{chain, enter, fuse, leave, BlockOut, BlockWeights, Entered, Expert, Indexer, KvRow, Mat};
use sparkplug_eagle3::{draft, fixture, load, replay, DraftKv, DrafterWeights, Eagle3Arch, Replay, Taps, TrunkRow};
use sparkplug_format::fixture::Rng;
use sparkplug_format::MemStore;

const TIMINGS: usize = 7;
const TOKENS: usize = 1_024;
const EXPERTS: usize = 16;
/// The rows that the indexer selects at the most, and the context of the serving benchmark, where it has to.
const SELECTED: usize = 2_048;
const CONTEXT: usize = 5_633;

/// The bits of what a workload computed.
#[derive(Default)]
struct Digest(blake3::Hasher);

impl Digest {
    fn bytes(&mut self, v: &[u8]) {
        self.0.update(v);
    }
    fn f32s(&mut self, v: &[f32]) {
        v.iter().for_each(|x| self.bytes(&x.to_bits().to_le_bytes()));
    }
    fn u32s(&mut self, v: &[u32]) {
        v.iter().for_each(|x| self.bytes(&x.to_le_bytes()));
    }
    fn u16s(&mut self, v: &[u16]) {
        v.iter().for_each(|x| self.bytes(&x.to_le_bytes()));
    }
    fn row(&mut self, r: &KvRow) {
        [&r.k, &r.v, &r.key].into_iter().for_each(|v| self.f32s(v));
    }
    fn out(&mut self, o: &BlockOut) {
        self.f32s(&o.normed);
        self.f32s(&o.logits);
        self.u32s(&[o.token]);
    }
}

/// How long this process has had a core, in milliseconds.
fn cpu_ms() -> f64 {
    let mut t = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    // SAFETY: `clock_gettime` writes the struct that it is given, and nothing else.
    assert_eq!(unsafe { libc::clock_gettime(libc::CLOCK_PROCESS_CPUTIME_ID, &mut t) }, 0);
    t.tv_sec as f64 * 1e3 + t.tv_nsec as f64 / 1e6
}

/// The workloads that the command line asks for: those with one of its words in their name, or all.
struct Bench {
    filters: Vec<String>,
}

impl Bench {
    fn wants(&self, name: &str) -> bool {
        self.filters.is_empty() || self.filters.iter().any(|f| name.contains(f.as_str()))
    }

    /// Times `f` after a first call that is not counted, and prints a line.
    fn time<T>(&self, name: &str, mut f: impl FnMut() -> T, digest: impl Fn(&mut Digest, &T)) {
        if !self.wants(name) {
            return;
        }
        let mut last = f();
        let mut ms = [0.0f64; TIMINGS];
        for t in &mut ms {
            let start = cpu_ms();
            last = black_box(f());
            *t = cpu_ms() - start;
        }
        ms.sort_by(f64::total_cmp);
        let mut d = Digest::default();
        digest(&mut d, &last);
        println!("{name:<58} {:>10.3} {:>10.3}  {}", ms[TIMINGS / 2], ms[0], &d.0.finalize().to_hex()[..16]);
    }
}

fn normals(rng: &mut Rng, n: usize, mean: f32, std: f32) -> Vec<f32> {
    (0..n).map(|_| round_bf16(mean + std * rng.normal())).collect()
}

/// A matrix as INT4 decodes, whose product with a vector of unit variance has about unit variance.
fn grouped(rng: &mut Rng, n: usize, k: usize) -> Mat {
    let codes = |rng: &mut Rng| rng.next_u64().to_le_bytes().map(|b| f32::from(b & 15) - 8.0);
    let q = (0..n * k / 8).flat_map(|_| codes(rng)).collect();
    let unit = 0.2 / (k as f32).sqrt();
    let scale = (0..n * k / 32).map(|_| round_bf16(unit * (1.0 + 0.1 * rng.normal()))).collect();
    Mat::Group(GroupMatrix { n, k, q, scale })
}

fn dense(rng: &mut Rng, n: usize, k: usize) -> Mat {
    let w = normals(rng, n * k, 0.0, 1.0 / (k as f32).sqrt());
    Mat::dense(n, k, w)
}

/// A 3-tap drafter with the widths of NemoChonk-Nano's.
fn nano(rng: &mut Rng) -> DrafterWeights {
    let arch = Eagle3Arch { vocab: TOKENS, ..Eagle3Arch::nemochonk_nano() };
    let (d, q, hd, lat, mid) = (arch.d_model, arch.dsa_q(), arch.head_dim, arch.expert.k_lat, arch.expert.n_mid);
    let (heads, dim) = (arch.idx_heads, arch.idx_dim);
    let norm = |rng: &mut Rng, n| normals(rng, n, 1.0, 0.1);
    let expert = |rng: &mut Rng| Expert { w1: normals(rng, mid * lat, 0.0, 0.04), w2: normals(rng, lat * mid, 0.0, 0.02) };
    let block = BlockWeights {
        norm_e: norm(rng, d),
        norm_h: norm(rng, d),
        attn_norm: norm(rng, d),
        ffn_norm: norm(rng, d),
        shortcut_norm: norm(rng, d),
        out_norm: norm(rng, d),
        eagle: grouped(rng, d, 2 * d),
        qkv: grouped(rng, q + 2 * hd, d),
        indexer: Indexer {
            wq: grouped(rng, heads * dim, d),
            wk_wp: normals(rng, (dim + heads) * d, 0.0, 1.0 / (d as f32).sqrt()),
            q_norm: [norm(rng, d), normals(rng, d, 0.0, 0.1)],
            k_norm: [norm(rng, dim), normals(rng, dim, 0.0, 0.1)],
        },
        o_proj: grouped(rng, d, q),
        gate: dense(rng, arch.experts, d),
        // The router's choice is among the experts that there are: a sigmoid makes up for no bias of −2.
        router_bias: (0..arch.experts).map(|e| if e < EXPERTS { 0.0 } else { -2.0 }).collect(),
        latent_down: grouped(rng, lat, d),
        latent_norm: norm(rng, lat),
        latent_up: grouped(rng, d, lat),
        experts: (0..EXPERTS).map(|_| expert(rng)).collect(),
        shared_w1: grouped(rng, arch.shared_hidden, d),
        shared_w2: grouped(rng, d, arch.shared_hidden),
    };
    DrafterWeights {
        fc_3tap: Some(grouped(rng, d, 3 * d)),
        block,
        embed: normals(rng, TOKENS * d, 0.0, 1.0),
        head: grouped(rng, arch.shortlist, d),
        head_ids: Some((0..arch.shortlist).map(|row| (row % TOKENS) as u32).collect()),
        arch,
    }
}

/// Rows of a context as long as the longest here, in FP8 or close to it.
fn context(rng: &mut Rng, a: &Eagle3Arch) -> Vec<KvRow> {
    let mut row = || KvRow { k: normals(rng, a.head_dim, 0.0, 1.0), v: normals(rng, a.head_dim, 0.0, 1.0), key: normals(rng, a.idx_dim, 0.0, 1.0) };
    (0..CONTEXT).map(|_| row()).collect()
}

/// A text of random taps, and a shard's header for it.
fn text(a: &Eagle3Arch, token_ids: Vec<u32>, taps: Vec<u16>) -> (TapConfig, TapSequence) {
    let (hidden_size, vocab_size) = (a.d_model as u32, a.vocab as u32);
    let shard = TapConfig { layers: a.taps, hidden_size, top_k: 1, vocab_size, unit_rms: false, logit_dtype: LogitDtype::Bf16 };
    let n = token_ids.len();
    (shard, TapSequence { token_ids, taps, top_k_ids: vec![0; n], top_k_logits: vec![0; n] })
}

fn the_reference_at_full_width(b: &Bench) {
    // Made when the first workload asks for them.
    let w = LazyCell::new(|| nano(&mut Rng::new(1)));
    let rows = LazyCell::new(|| context(&mut Rng::new(2), &w.arch));
    let a = Eagle3Arch::nemochonk_nano();
    let mut rng = Rng::new(3);
    let mut hidden = || normals(&mut rng, a.d_model, 0.0, 2.0);
    let prompt: Vec<(Vec<f32>, Taps)> = (0..32)
        .map(|_| {
            let (xa0, xa1, fin) = (hidden(), hidden(), hidden());
            let taps = Taps::capture(&xa0, &xa1, &fin, a.eps);
            (fin, taps)
        })
        .collect();
    let (fin, taps) = &prompt[0];
    let row = LazyCell::new(|| enter(&w, 7, fin));
    let f32s = |d: &mut Digest, v: &Vec<f32>| d.f32s(v);

    b.time("matvec: head INT4 [44800, 3072]", || w.head.matvec(fin), f32s);
    b.time("matvec: router BF16 [512, 3072]", || w.block.gate.matvec(fin), f32s);
    b.time("fuse: three taps through INT4 [3072, 9216]", || fuse(w.fc_3tap.as_ref().unwrap(), taps, fin, a.eps), f32s);
    let entered = |d: &mut Digest, e: &Entered| {
        [&e.x, &e.q, &e.x_ln, &e.head_w].into_iter().for_each(|v| d.f32s(v));
        d.row(&e.kv);
    };
    b.time("enter: a row of the prompt", || enter(&w, 7, fin), entered);
    for n in [1, SELECTED, CONTEXT] {
        let kv = LazyCell::new(|| rows[..n - 1].iter().chain([&row.kv]).collect::<Vec<&KvRow>>());
        b.time(&format!("leave: a draft, context of {n}"), || leave(&w, &row, &kv), Digest::out);
        if n == CONTEXT {
            let three = || chain(&w, &row, &kv).take(3).collect::<Vec<_>>();
            b.time("draft: a window of 3 behind a row, context of 5633", three, |d, all| all.iter().for_each(|o| d.out(o)));
        }
    }
    let read: Vec<TrunkRow> = prompt.iter().zip(0..).map(|((fin, taps), token)| TrunkRow { token, fin, taps: Some(taps) }).collect();
    let join = || {
        let mut kv = DraftKv::default();
        draft(&w, &mut kv, &read, 0);
        kv
    };
    b.time("prompt: 32 rows join the context", join, |d, kv| kv.rows.iter().for_each(|r| d.row(r)));
    let n = 34;
    let taps = (0..3 * n).flat_map(|_| hidden()).map(f32_to_bf16).collect();
    let (shard, seq) = text(&Eagle3Arch { vocab: TOKENS, ..a.clone() }, (0..n as u32).collect(), taps);
    let ranks = |d: &mut Digest, r: &Replay| r.ranks(3).for_each(|ranks| d.bytes(ranks));
    b.time("replay: 34 tokens, 3072 dimensions, K = 3", || replay(&w, &shard, &seq, 1, 3).unwrap(), ranks);
}

/// What there is beside the products: a drafter of 64 dimensions, where they cost next to nothing.
fn a_replay_of_a_long_text(b: &Bench) {
    let a = fixture::tiny();
    let w = load(&MemStore::from_bytes(&fixture::base_artifact(&a, ArchId::TINY_FIXTURE, 7)).unwrap(), &a).unwrap();
    for n in [256, 2_048] {
        let mut rng = Rng::new(2);
        let taps: Vec<u16> = (0..n * 3 * a.d_model).map(|_| f32_to_bf16(rng.normal())).collect();
        // Every token is the drafter's first draft behind the row before it, so that every window is a full one.
        let (mut kv, mut ids) = (DraftKv::default(), vec![1u32, 2]);
        while ids.len() < n {
            let p = ids.len() - 2;
            let fin: Vec<f32> = taps[(3 * p + 2) * a.d_model..][..a.d_model].iter().map(|&b| bf16_to_f32(b)).collect();
            ids.push(draft(&w, &mut kv, &[TrunkRow { token: ids[p + 1], fin: &fin, taps: None }], 1)[0].token);
        }
        let (shard, seq) = text(&a, ids, taps);
        let ranks = |d: &mut Digest, r: &Replay| r.ranks(3).for_each(|ranks| d.bytes(ranks));
        b.time(&format!("replay: {n} tokens, 64 dimensions, K = 3"), || replay(&w, &shard, &seq, 1, 3).unwrap(), ranks);
    }
}

/// A row of the real trunk: 18 KB of taps, and the best 64 of 262,144 logits.
fn an_export(b: &Bench) {
    let mut rng = Rng::new(3);
    let config = TapConfig { layers: [2, 20, 39], hidden_size: 3_072, top_k: 64, vocab_size: 262_144, unit_rms: false, logit_dtype: LogitDtype::Bf16 };
    let logits: Vec<f32> = (0..config.vocab_size).map(|_| 3.0 * rng.normal()).collect();
    let row = |d: &mut Digest, (ids, bits): &(Vec<u32>, Vec<u16>)| {
        d.u32s(ids);
        d.u16s(bits);
    };
    b.time("export: the best 64 of 262144 logits", || extract_top_k_logits(&logits, 64, LogitDtype::Bf16), row);

    let n = 256;
    let (ids, bits) = extract_top_k_logits(&logits, 64, LogitDtype::Bf16);
    let seq = TapSequence {
        token_ids: (0..n as u32).collect(),
        taps: (0..n * 3 * 3_072).map(|_| f32_to_bf16(rng.normal())).collect(),
        top_k_ids: ids.repeat(n),
        top_k_logits: bits.repeat(n),
    };
    let dir = tempfile::tempdir().unwrap();
    let mut shard = 0;
    let mut write = || {
        shard += 1;
        let path = dir.path().join(format!("{shard}.spk3taps"));
        let mut out = TapShardWriter::create(&path, config).unwrap();
        out.write_sequence(&seq).unwrap();
        out.finish().unwrap();
        path
    };
    let path = write();
    b.time("export: a shard of 256 rows written", write, |d, path| d.bytes(&std::fs::read(path).unwrap()));
    let read = || TapShardReader::open(&path).unwrap().read_sequence().unwrap().unwrap();
    b.time("export: a shard of 256 rows read", read, |d, s| {
        d.u32s(&s.token_ids);
        d.u16s(&s.taps);
        d.u32s(&s.top_k_ids);
        d.u16s(&s.top_k_logits);
    });
}

fn main() {
    // `cargo bench` passes `--bench`.
    let b = Bench { filters: std::env::args().skip(1).filter(|a| !a.starts_with('-')).collect() };
    // One thread, also where `replay` would take all there are.
    rayon::ThreadPoolBuilder::new().num_threads(1).use_current_thread().build_global().unwrap();
    println!("{:<58} {:>10} {:>10}  digest", "", "median ms", "best ms");
    the_reference_at_full_width(&b);
    a_replay_of_a_long_text(&b);
    an_export(&b);
}
