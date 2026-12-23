//! L2 hints for streamed loads on `sm_121a` (ADR-013 §5): which hint an access pattern should
//! carry, and the PTX that carries it. The kernels take that PTX from
//! `crates/sparkplug-cuda/kernels/spk_l2hint.cuh`, which the tests here hold to the generator.
//!
//! A global load has two independent L2 hints:
//!
//! - a **prefetch size**, `.L2::64B`, `.L2::128B` or `.L2::256B`: on a miss, L2 fetches the
//!   aligned block of that size around the access instead of only the 32-byte sectors it touches.
//!   A contiguous stream uses every byte of every block, so the hint costs no bytes and makes fewer,
//!   larger DRAM requests. A gather of short runs pays for the bytes around each run.
//! - an **eviction priority**. A load of up to 128 bits takes it as a 64-bit policy
//!   (`createpolicy.fractional.L2::evict_first.b64`) passed with `.L2::cache_hint`. Only a 256-bit
//!   load (`.v8.b32`) accepts `.L2::evict_first` / `.L2::evict_last` directly: ptxas rejects them on
//!   `.v4.u32` ("requires '.v8.b32/.v4.b64' type"). A stream that passes through L2 once is
//!   evict-first, so L2 keeps the small data the next kernels re-read (activations, routes, the
//!   control block).
//!
//! Beside its hints a load has an [`Order`]: weights go through `ld.global.nc`, unless a load has to
//! stay on its side of the launch's wait. One of bytes that a kernel writes ([`Access::written`]) always
//! has to: in front of the wait the kernel before may still be writing them, and what is read there is stale.
//!
//! What ptxas 13.0.88 makes of each form on `sm_121a`. This was read from the cuobjdump output, on
//! CPU only; `ptxas_accepts_every_generated_form` re-checks it when `SPARKPLUG_CUDA_BIN` names a
//! CUDA `bin` directory:
//!
//! | PTX | SASS |
//! |---|---|
//! | `ld.global.nc.L1::no_allocate.L2::256B.v4.u32` | `LDG.E.NA.LTC256B.128.CONSTANT` (`LTC128B`, `LTC64B` likewise; `.64` for `.b64`, no width for `.b32`) |
//! | `createpolicy.fractional.L2::evict_first.b64` + `… .L2::cache_hint.L2::256B.v4.u32` | `UMOV URn+1, 0x120` … `LDG.E.NA.LTC256B.128.CONSTANT R, desc[URn][…]` (`0x140` for evict-last) |
//! | `ld.global.nc.L1::no_allocate.L2::evict_first.L2::256B.v8.b32` | `LDG.E.NA.EFL2.LTC256B.256.CONSTANT` (`ELL2` evict-last, `ENL2` plain) |
//! | any of them without `.nc` | the same without `.CONSTANT` |
//!
//! 256-byte blocks with evict-first made a K = 2 step 1.6% faster on the tiles and the experts: 96.96 tok/s
//! against 95.39. In another comparison it was 97.20 with both hints, 97.08 with the prefetch size alone and
//! 95.86 with neither (M2_NOTES.md §9) `[MEASURED]`. The Q2 screen took them later (§14 there). On the
//! router gate and the KV rows they are `[UNVERIFIED]`, and evict-last and 256-bit loads are in no kernel.
//! The hints remove no bytes from a stream. At best they move it from the practical 225 GB/s toward the
//! measured 233. That is the same gap a second stream closes (ADR-013 §3), so the two gains do not add.

/// The L2 fetch granularity a load asks for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Prefetch {
    /// No hint: the 32-byte sectors touched.
    None,
    B64,
    B128,
    B256,
}

impl Prefetch {
    pub const ALL: [Prefetch; 4] = [Prefetch::None, Prefetch::B64, Prefetch::B128, Prefetch::B256];

    pub const fn bytes(self) -> u64 {
        match self {
            Prefetch::None => 32,
            Prefetch::B64 => 64,
            Prefetch::B128 => 128,
            Prefetch::B256 => 256,
        }
    }

    pub const fn qualifier(self) -> &'static str {
        match self {
            Prefetch::None => "",
            Prefetch::B64 => ".L2::64B",
            Prefetch::B128 => ".L2::128B",
            Prefetch::B256 => ".L2::256B",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Evict {
    Normal,
    First,
    Last,
}

impl Evict {
    pub const ALL: [Evict; 3] = [Evict::Normal, Evict::First, Evict::Last];

    pub const fn name(self) -> &'static str {
        match self {
            Evict::Normal => "normal",
            Evict::First => "first",
            Evict::Last => "last",
        }
    }
}

/// Bits per load instruction. The address must be a multiple of the width.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Width {
    /// `.b32`: a thread's word of a tile or an expert record, its part of an MMA operand.
    B32,
    /// `.b64`: the same in MXFP8 tiles.
    B64,
    /// `.v4.u32`: the router gate, the Q2 screen, the KV rows.
    B128,
    /// `.v8.b32`. No kernel uses it yet.
    B256,
}

impl Width {
    pub const ALL: [Width; 4] = [Width::B32, Width::B64, Width::B128, Width::B256];

    /// The output operands of the load.
    pub const fn regs(self) -> usize {
        match self {
            Width::B32 | Width::B64 => 1,
            Width::B128 => 4,
            Width::B256 => 8,
        }
    }

    /// What one load reads, and what its address is a multiple of.
    pub const fn bytes(self) -> u64 {
        match self {
            Width::B32 => 4,
            Width::B64 => 8,
            Width::B128 => 16,
            Width::B256 => 32,
        }
    }

    const fn ptx_type(self) -> &'static str {
        match self {
            Width::B32 => ".b32",
            Width::B64 => ".b64",
            Width::B128 => ".v4.u32",
            Width::B256 => ".v8.b32",
        }
    }
}

/// Whether a load stays on its side of the launch's wait (`griddepcontrol.wait`; `ACQBULK` in SASS).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Order {
    /// `ld.global.nc`: weights. The PTX memory model leaves non-coherent loads out, and ptxas takes
    /// them over the wait where it finds both in one basic block, `asm volatile` or not: mostly behind
    /// it, but in front of it beside a load whose value is used there.
    Free,
    /// `ld.global`: state that an earlier launch wrote, which is there only behind the wait, and
    /// weights that a kernel wants on their way in front of it.
    Kept,
}

impl Order {
    pub const ALL: [Order; 2] = [Order::Free, Order::Kept];

    /// The statement that such a load has to be in. The compiler before ptxas takes a plain `asm` for a function of its
    /// operands: it may move it over the wait, and it makes one load of two from the same address, whatever is in between.
    /// Volatile statements it keeps in their order, and `spk_pdl_wait()` is one.
    pub const fn asm_keyword(self) -> &'static str {
        match self {
            Order::Free => "asm",
            Order::Kept => "asm volatile",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Hint {
    pub prefetch: Prefetch,
    pub evict: Evict,
}

impl Hint {
    pub const NONE: Hint = Hint { prefetch: Prefetch::None, evict: Evict::Normal };
}

/// A load of width `w` with hint `h` takes a policy operand (made by [`policy_ptx`]).
pub fn takes_policy(h: Hint, w: Width) -> bool {
    w != Width::B256 && h.evict != Evict::Normal
}

/// The `createpolicy` that makes the policy of a hinted load; its result is `%0` (`"=l"`).
pub fn policy_ptx(e: Evict) -> Option<String> {
    (e != Evict::Normal).then(|| format!("createpolicy.fractional.L2::evict_{}.b64 %0, 1.0;", e.name()))
}

/// The load, as inline-asm text: outputs `%0 … %{n−1}` (`"=r"`, for 64 bits `"=l"`), the address
/// `%n` (`"l"`), then the policy `%{n+1}` (`"l"`) when [`takes_policy`].
pub fn load_ptx(h: Hint, w: Width, o: Order) -> String {
    let n = w.regs();
    let outs = (0..n).map(|i| format!("%{i}")).collect::<Vec<_>>().join(", ");
    let outs = if n == 1 { outs } else { format!("{{{outs}}}") };
    let nc = if o == Order::Free { ".nc" } else { "" };
    let (evict, policy) = match (h.evict, takes_policy(h, w)) {
        (Evict::Normal, _) => ("", String::new()),
        (_, true) => (".L2::cache_hint", format!(", %{}", n + 1)),
        (Evict::First, false) => (".L2::evict_first", String::new()),
        (Evict::Last, false) => (".L2::evict_last", String::new()),
    };
    format!("ld.global{nc}.L1::no_allocate{evict}{}{} {outs}, [%{n}]{policy};", h.prefetch.qualifier(), w.ptx_type())
}

/// How a kernel reads one tensor in a step.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Access {
    pub name: &'static str,
    /// Contiguous bytes read at a time: the whole tensor for a stream, a row for a gather.
    pub run: u64,
    /// Every run starts at a multiple of this.
    pub align: u64,
    /// Bytes of the tensor a step reads, each counted once.
    pub step_bytes: u64,
    /// Read again later in the same step.
    pub reread: bool,
    /// State or activations, which another kernel writes: a load has to stay behind the wait for that kernel.
    pub written: bool,
}

impl Access {
    /// The order that every load of these bytes needs. A kernel's first weights may be [`Order::Kept`] as well, so that
    /// they are on their way before the wait.
    pub const fn order(&self) -> Order {
        if self.written {
            Order::Kept
        } else {
            Order::Free
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Rules {
    /// The most extra DRAM traffic a prefetch size may add over 32-byte sectors (a fraction). A negative number, or
    /// none at all (NaN), allows no extra traffic. Less than 1e-12 of the bytes used counts as none: the ratios are that good.
    pub max_extra: f64,
    /// A read-once stream at least this large in a step is evict-first.
    pub evict_first_from: u64,
    /// L2 capacity: 24 MiB on GB10 (CUDA_KERNELS.md).
    pub l2_bytes: u64,
    /// Let small re-read tensors be evict-last: together at most a quarter of L2 ([`plan`]). Off by default: whether a PTX
    /// evict-last line needs the persisting-L2 carve-out (`cudaLimitPersistingL2CacheSize`) to stay longer is
    /// `[UNVERIFIED]` on GB10, and lines kept that way must later be released. `spk_l2hint.cuh` has two loads for it, which no
    /// kernel uses: `spk_ld_keep16` is [`Order::Free`], for weights alone, and what a kernel of the step wrote takes
    /// `spk_ld_keep16_ordered`, which is [`Order::Kept`].
    pub evict_last: bool,
}

impl Rules {
    /// The bytes that may be evict-last at a time.
    const fn kept_bytes(&self) -> u64 {
        self.l2_bytes / 4
    }
}

impl Default for Rules {
    fn default() -> Rules {
        Rules { max_extra: 0.03, evict_first_from: 4 << 20, l2_bytes: 24 << 20, evict_last: false }
    }
}

const fn gcd(a: u64, b: u64) -> u64 {
    if b == 0 {
        a
    } else {
        gcd(b, a % b)
    }
}

/// The bytes fetched for a run of `a` at `p`'s granularity: the mean over the run starts `align` allows,
/// which modulo the granularity are the multiples of `gcd(align, granularity)`, equally often.
///
/// In steps of that size, a run of n lies in (n + m − 1) ÷ m blocks of m on average. Those are n + m − 1 steps.
fn fetched(a: &Access, p: Prefetch) -> u128 {
    let step = gcd(a.align.max(1), p.bytes());
    // A run may be all of an address space.
    (a.run as u128).next_multiple_of(step as u128) + (p.bytes() - step) as u128
}

/// DRAM bytes fetched per byte used when runs of `a` are fetched at `p`'s granularity. 1 for an access without
/// bytes, which fetches none in vain.
pub fn fetched_per_used(a: &Access, p: Prefetch) -> f64 {
    if a.run == 0 {
        return 1.0;
    }
    fetched(a, p) as f64 / a.run as f64
}

/// How much of L2 the bytes that a step reads of `a` take up, fetched at `p`'s granularity: whole sectors or blocks, and so
/// more than the bytes themselves if the runs are short. At most `u64::MAX`.
pub fn footprint(a: &Access, p: Prefetch) -> u64 {
    if a.run == 0 {
        return 0;
    }
    let bytes = (a.step_bytes as u128).saturating_mul(fetched(a, p)).div_ceil(a.run as u128);
    bytes.min(u64::MAX as u128) as u64
}

/// The extra traffic `p` adds over 32-byte sectors, as a fraction of the bytes used.
pub fn extra(a: &Access, p: Prefetch) -> f64 {
    fetched_per_used(a, p) - fetched_per_used(a, Prefetch::None)
}

/// The widest load of which whole ones make up every run of `a`: one at a multiple of its size and up to the last byte.
/// `None` if a 32-bit load would already start in between two multiples, which faults, or read past the end of a run.
pub fn widest(a: &Access) -> Option<Width> {
    Width::ALL.into_iter().rev().find(|w| a.align.max(1) % w.bytes() == 0 && a.run % w.bytes() == 0)
}

/// The largest prefetch size within `max_extra`; evict-first for large read-once streams. No hint for an access
/// without bytes.
///
/// This goes by one tensor alone. What several of them may ask L2 to keep is [`plan`]'s to say.
pub fn choose(a: &Access, r: &Rules) -> Hint {
    if a.run == 0 {
        return Hint::NONE;
    }
    // `max` takes the 0 beside a NaN.
    let allowed = r.max_extra.max(0.0) + 1e-12;
    let prefetch = [Prefetch::B256, Prefetch::B128, Prefetch::B64].into_iter().find(|&p| extra(a, p) <= allowed).unwrap_or(Prefetch::None);
    let evict = match (a.reread, a.step_bytes) {
        (true, _) if r.evict_last && footprint(a, prefetch) <= r.kept_bytes() => Evict::Last,
        (true, _) => Evict::Normal,
        (false, b) if b >= r.evict_first_from => Evict::First,
        (false, _) => Evict::Normal,
    };
    Hint { prefetch, evict }
}

/// The hints of all the accesses of a step: for each what [`choose`] says, as long as those that are evict-last fit
/// together into the quarter of L2 that is for them, with all that is fetched for them ([`footprint`]). The smallest go in
/// first, which keeps the most tensors. The others are left to the normal policy.
pub fn plan(step: &[Access], r: &Rules) -> Vec<Hint> {
    let mut hints: Vec<Hint> = step.iter().map(|a| choose(a, r)).collect();
    let kept = hints.iter().zip(step).enumerate().filter(|(_, (h, _))| h.evict == Evict::Last);
    let mut kept: Vec<(u64, usize)> = kept.map(|(i, (h, a))| (footprint(a, h.prefetch), i)).collect();
    kept.sort_unstable();
    let mut room = r.kept_bytes();
    for (bytes, i) in kept {
        match room.checked_sub(bytes) {
            Some(left) => room = left,
            None => hints[i].evict = Evict::Normal,
        }
    }
    hints
}

/// The reads of a decode step at K = 2 (3 rows), with sizes from WEIGHT_FORMAT.md and the step
/// model (SPEC §4.5). Tensors start 4 KiB-aligned; experts start 64 KiB-aligned (a W25 record is
/// 27 × 64 KiB).
pub const DECODE_K2: [Access; 11] = [
    Access { name: "K03 weight tiles (INT4G32_T16, MXFP8_T16)", run: 2_433_024, align: 4096, step_bytes: 2_086_600_000, reread: false, written: false },
    Access { name: "routed experts (W25Q2 records)", run: 1_769_472, align: 65_536, step_bytes: 1_098_918_045, reread: false, written: false },
    Access {
        name: "routed experts (MXFP4-S2, shortest streamed run: the S2 bases)",
        run: 768,
        align: 256,
        step_bytes: 1_989_722_125,
        reread: false,
        written: false,
    },
    Access { name: "router gate (RAW_BF16 [512, 3072])", run: 3_145_728, align: 4096, step_bytes: 88_080_384, reread: false, written: false },
    Access { name: "head Q2 screen (codes, params)", run: 50_331_648, align: 4096, step_bytes: 251_658_240, reread: false, written: false },
    Access { name: "head rescore tiles (INT4 T16, 16 rows)", run: 28_416, align: 28_416, step_bytes: 3 * 40 * 28_416, reread: false, written: false },
    Access { name: "DSA KV rows (FP8, 528 B)", run: 528, align: 528, step_bytes: 28 * 2048 * 528, reread: false, written: true },
    Access { name: "DSA index keys (132 B, scanned)", run: 5633 * 132, align: 4096, step_bytes: 10 * 5633 * 132, reread: false, written: true },
    Access { name: "GDP recurrent state (one mixer)", run: 786_432, align: 4096, step_bytes: 25_165_824, reread: false, written: true },
    Access { name: "embedding rows (BF16, 6,144 B)", run: 6144, align: 6144, step_bytes: 3 * 6144, reread: false, written: false },
    Access { name: "activations (xa, xb, upd, lat_up, …)", run: 3 * 6144, align: 256, step_bytes: 3 * 6144, reread: true, written: true },
];

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::{Path, PathBuf};
    use std::process::Command;

    #[test]
    fn the_forms_ptxas_accepts_are_the_forms_generated() {
        let h = |prefetch, evict| Hint { prefetch, evict };
        let weight = |hint, w| load_ptx(hint, w, Order::Free);
        assert_eq!(weight(h(Prefetch::B256, Evict::Normal), Width::B128), "ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4];");
        assert_eq!(
            weight(h(Prefetch::B256, Evict::First), Width::B128),
            "ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4], %5;"
        );
        assert_eq!(weight(h(Prefetch::B256, Evict::First), Width::B32), "ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.b32 %0, [%1], %2;");
        assert_eq!(weight(h(Prefetch::B256, Evict::Normal), Width::B64), "ld.global.nc.L1::no_allocate.L2::256B.b64 %0, [%1];");
        assert_eq!(
            weight(h(Prefetch::B256, Evict::First), Width::B256),
            "ld.global.nc.L1::no_allocate.L2::evict_first.L2::256B.v8.b32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
        );
        // The KV rows, which K11 appends to: behind the wait, and no block size.
        assert_eq!(
            load_ptx(h(Prefetch::None, Evict::First), Width::B128, Order::Kept),
            "ld.global.L1::no_allocate.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;"
        );
        assert_eq!(policy_ptx(Evict::First).unwrap(), "createpolicy.fractional.L2::evict_first.b64 %0, 1.0;");
        assert_eq!(policy_ptx(Evict::Normal), None);
        // The direct eviction qualifier reaches only the 256-bit load, a policy only the others.
        for (hint, w, o) in forms() {
            let s = load_ptx(hint, w, o);
            assert_eq!(s.contains("evict_"), w == Width::B256 && hint.evict != Evict::Normal, "{s}");
            assert_eq!(s.contains("cache_hint"), takes_policy(hint, w), "{s}");
            assert_eq!(s.contains(".nc."), o == Order::Free, "{s}");
        }
    }

    /// Every load the generator can make.
    fn forms() -> Vec<(Hint, Width, Order)> {
        let mut all = vec![];
        for w in Width::ALL {
            for evict in Evict::ALL {
                for prefetch in Prefetch::ALL {
                    all.extend(Order::ALL.map(|o| (Hint { prefetch, evict }, w, o)));
                }
            }
        }
        all
    }

    fn access(run: u64, align: u64) -> Access {
        Access { name: "", run, align, step_bytes: run, reread: false, written: false }
    }

    #[test]
    fn over_fetch_is_exact_for_aligned_runs_and_counted_for_gathers() {
        let a = access;
        // Aligned runs of whole blocks fetch nothing extra at any size.
        for p in Prefetch::ALL {
            assert_eq!(fetched_per_used(&a(28_416, 28_416), p), 1.0);
            assert_eq!(fetched_per_used(&a(768, 256), p), 1.0);
        }
        // A 528-byte KV row at a 528-byte stride: 544 B in sectors, 576 B in 64-byte blocks,
        // 640 B in 128-byte blocks, always 768 B in 256-byte blocks.
        let kv = a(528, 528);
        assert!((fetched_per_used(&kv, Prefetch::None) - 544.0 / 528.0).abs() < 1e-12);
        assert!((fetched_per_used(&kv, Prefetch::B64) - 576.0 / 528.0).abs() < 1e-12);
        assert!((fetched_per_used(&kv, Prefetch::B128) - 640.0 / 528.0).abs() < 1e-12);
        assert!((fetched_per_used(&kv, Prefetch::B256) - 768.0 / 528.0).abs() < 1e-12);
        assert!((extra(&kv, Prefetch::B64) - 32.0 / 528.0).abs() < 1e-12);
        // A 132-byte index key gathered alone would double its traffic at 256 B.
        assert!(extra(&a(132, 132), Prefetch::B256) > 0.9);
    }

    #[test]
    fn the_decode_step_gets_256_byte_blocks_except_the_kv_gather() {
        let r = Rules::default();
        let got: Vec<Hint> = DECODE_K2.iter().map(|a| choose(a, &r)).collect();
        let (p256, first, normal) = (Prefetch::B256, Evict::First, Evict::Normal);
        let want = [
            (p256, first),           // K03
            (p256, first),           // W25 experts
            (p256, first),           // MXFP4-S2 experts
            (p256, first),           // router gate
            (p256, first),           // Q2 screen
            (p256, normal),          // rescore tiles: 3.4 MB a step
            (Prefetch::None, first), // KV rows: 64-byte blocks would add 6.1 %
            (p256, first),           // index keys: 7.4 MB a step
            (p256, first),           // GDP state
            (p256, normal),          // embedding rows
            (p256, normal),          // activations: re-read
        ];
        for ((a, g), (p, e)) in DECODE_K2.iter().zip(&got).zip(want) {
            assert_eq!(*g, Hint { prefetch: p, evict: e }, "{}", a.name);
        }
        assert_eq!(plan(&DECODE_K2, &r), got);
        // With evict-last allowed, re-read activations ask L2 to keep them.
        let keep = Rules { evict_last: true, ..r };
        assert_eq!(choose(&DECODE_K2[10], &keep).evict, Evict::Last);
        assert_eq!(plan(&DECODE_K2, &keep)[..10], got[..10]);
        assert_eq!(plan(&DECODE_K2, &keep)[10], choose(&DECODE_K2[10], &keep));
    }

    /// The mean over the starts, counted block by block over a whole period of them.
    #[test]
    fn over_fetch_is_what_the_touched_blocks_add_up_to() {
        for run in [1, 2, 15, 16, 31, 32, 33, 63, 64, 100, 132, 255, 256, 257, 528, 768, 1000, 4097] {
            for align in [1, 2, 3, 4, 8, 12, 16, 24, 32, 48, 64, 96, 100, 128, 132, 256, 300, 512, 528] {
                let a = access(run, align);
                for p in Prefetch::ALL {
                    let g = p.bytes();
                    let touched: u64 = (0..g).map(|i| (i * align + run - 1) / g - i * align / g + 1).sum();
                    let mean = (touched * g) as f64 / (g * run) as f64;
                    assert!((fetched_per_used(&a, p) - mean).abs() < 1e-12 * mean, "{run} bytes at multiples of {align}, {p:?}");
                    // `g` starts, and blocks of `g` bytes. A step reads one run here.
                    assert_eq!(footprint(&a, p), touched, "{run} bytes at multiples of {align}, {p:?}");
                    assert!(extra(&a, p) > -1e-12, "a sector is in a block of any size");
                }
                // The largest size that is let through, whatever is.
                for max_extra in [0.0, 0.01, 0.03, 0.1, 1.0, 1e9] {
                    let got = choose(&a, &Rules { max_extra, ..Rules::default() }).prefetch;
                    let fits = |p: &Prefetch| *p == Prefetch::None || extra(&a, *p) <= max_extra + 1e-12;
                    assert_eq!(Some(got), Prefetch::ALL.into_iter().rev().find(fits));
                }
            }
        }
    }

    /// No bytes at all used to give an infinite ratio and an extra that is no number, and a run near the end of the
    /// address space one of nothing.
    #[test]
    fn a_run_of_any_length_has_a_ratio() {
        for align in [0, 1, 3, 132, 1 << 63, u64::MAX] {
            for p in Prefetch::ALL {
                assert_eq!((fetched_per_used(&access(0, align), p), extra(&access(0, align), p)), (1.0, 0.0));
                for run in [1 << 58, 1 << 60, u64::MAX - 255, u64::MAX] {
                    let ratio = fetched_per_used(&access(run, align), p);
                    assert!((1.0..1.0 + 1e-12).contains(&ratio), "{run} bytes at multiples of {align}, {p:?}: {ratio}");
                }
            }
            assert_eq!(choose(&access(0, align), &Rules::default()), Hint::NONE);
            assert_eq!(choose(&access(u64::MAX, align), &Rules::default()), Hint { prefetch: Prefetch::B256, evict: Evict::First });
        }
        // A start at any byte is what an alignment of nothing means.
        assert_eq!(fetched_per_used(&access(100, 0), Prefetch::B64), fetched_per_used(&access(100, 1), Prefetch::B64));
    }

    #[test]
    fn a_limit_that_is_no_number_allows_no_extra_traffic() {
        for max_extra in [f64::NAN, -1.0, f64::NEG_INFINITY, 0.0] {
            let r = Rules { max_extra, ..Rules::default() };
            // Whole blocks add none, and a KV row adds some at every size.
            assert_eq!(choose(&access(4096, 4096), &r).prefetch, Prefetch::B256);
            assert_eq!(choose(&access(528, 528), &r).prefetch, Prefetch::None);
        }
        assert_eq!(choose(&access(1, 1), &Rules { max_extra: f64::INFINITY, ..Rules::default() }).prefetch, Prefetch::B256);
        // A stream of a petabyte from any byte brings part of a block along at either end. That is traffic, and none to speak
        // of: a limit of nothing lets through what is less than a millionth of a millionth.
        let none = Rules { max_extra: 0.0, ..Rules::default() };
        for (run, prefetch) in [(1 << 50, Prefetch::B256), (1 << 47, Prefetch::B128), (1 << 45, Prefetch::B64), (1 << 44, Prefetch::None)] {
            assert!(extra(&access(run, 1), Prefetch::B64) > 0.0);
            assert_eq!(choose(&access(run, 1), &none).prefetch, prefetch, "{run} bytes");
        }
    }

    /// A 256-bit load at a multiple of 16 faults, and one that starts in the last bytes of a tensor reads what is behind it.
    #[test]
    fn a_load_is_no_wider_than_the_runs_are_aligned_and_long() {
        assert_eq!(Width::ALL.map(Width::bytes), [4, 8, 16, 32]);
        let [b32, b64, b128, b256] = Width::ALL.map(Some);
        let of = |run, align| widest(&access(run, align));
        assert_eq!([of(64, 32), of(64, 16), of(64, 8), of(64, 4), of(64, 2), of(64, 0)], [b256, b128, b64, b32, None, None]);
        assert_eq!([of(64, 64), of(48, 64), of(40, 64), of(36, 64), of(34, 64), of(0, 64)], [b256, b128, b64, b32, None, b256]);
        for a in &DECODE_K2 {
            let want = match a.name.split(' ').nth(1) {
                // 528 bytes are 33 loads of 16.
                Some("KV") => b128,
                // The last of 5,633 keys ends 4 bytes into a load of 8 or 16.
                Some("index") => b32,
                _ => b256,
            };
            assert_eq!(widest(a), want, "{}", a.name);
        }
    }

    /// One tensor at a time, each of these would be kept, and together they are more than all of L2.
    #[test]
    fn what_is_to_stay_in_l2_fits_there_together() {
        let r = Rules { evict_last: true, ..Rules::default() };
        let mib = |n: u64| Access { step_bytes: n << 20, reread: true, written: true, ..access(4096, 4096) };
        let evict = |step: &[Access]| plan(step, &r).into_iter().map(|h| h.evict).collect::<Vec<_>>();
        let (last, normal, first) = (Evict::Last, Evict::Normal, Evict::First);
        assert!([5, 6].into_iter().all(|n| choose(&mib(n), &r).evict == last) && choose(&mib(7), &r).evict == normal);
        assert_eq!(evict(&[mib(5); 5]), [last, normal, normal, normal, normal]);
        // The smallest first, wherever they are; to the last byte, and what is read once has no part in it.
        let once = Access { reread: false, ..mib(5) };
        assert_eq!(evict(&[mib(4), once, mib(3), mib(1), mib(2)]), [normal, first, last, last, last]);
        assert_eq!(evict(&[mib(6), Access { step_bytes: 0, ..mib(0) }]), [last, last]);
        assert_eq!(evict(&[mib(6), Access { step_bytes: 1, ..mib(0) }]), [normal, last]);
        assert_eq!(evict(&[]), []);
        // From 4 MiB on, what is read once leaves first.
        let of = |step_bytes| choose(&Access { step_bytes, ..access(4096, 4096) }, &r).evict;
        assert_eq!([of((4 << 20) - 1), of(4 << 20)], [normal, first]);
        // Nothing that is kept is let go for the prefetch size, or the other way round.
        let step = [mib(4), once, mib(3), Access { run: 528, align: 528, ..mib(2) }];
        assert!(plan(&step, &r).iter().zip(&step).all(|(h, a)| h.prefetch == choose(a, &r).prefetch));
    }

    /// A run of 4 bytes brings a sector of 32 with it. By the bytes that a step uses, 40 MiB of an L2 of 24 were to stay.
    #[test]
    fn what_is_to_stay_in_l2_counts_with_all_that_is_fetched_for_it() {
        let r = Rules { evict_last: true, ..Rules::default() };
        let (last, normal) = (Evict::Last, Evict::Normal);
        let words = |step_bytes| Access { step_bytes, reread: true, written: true, ..access(4, 32) };
        let blocks = |step_bytes| Access { run: 4096, align: 4096, ..words(step_bytes) };
        assert_eq!([footprint(&words(5 << 20), Prefetch::None), footprint(&blocks(5 << 20), Prefetch::B256)], [40 << 20, 5 << 20]);
        // To the last byte of the 6 MiB.
        let evict = |a: Access| choose(&a, &r).evict;
        assert_eq!([evict(words(5 << 20)), evict(words((768 << 10) + 1)), evict(words(768 << 10))], [normal, normal, last]);
        let all = |step: &[Access]| plan(step, &r).into_iter().map(|h| h.evict).collect::<Vec<_>>();
        assert_eq!(all(&[words(512 << 10), words(256 << 10)]), [last, last]);
        assert_eq!(all(&[words(512 << 10), words(256 << 10), words(4)]), [normal, last, last]);
        // The words are the fewest bytes, and take the most room: 5.5 MiB, beside which there is none for either of the others.
        assert_eq!(all(&[words(704 << 10), blocks(1 << 20), blocks(2 << 20)]), [normal, last, last]);
        // Whatever the runs, what is kept fits.
        for run in [1, 4, 31, 132, 528, 4096] {
            for align in [1, 4, 32, 132, 256] {
                let step: Vec<Access> = (0..9).map(|i| Access { run, align, ..words(20_000 << i) }).collect();
                let kept: u64 = plan(&step, &r).iter().zip(&step).filter(|(h, _)| h.evict == last).map(|(h, a)| footprint(a, h.prefetch)).sum();
                assert!(kept > 0 && kept <= 6 << 20, "{run} bytes at multiples of {align}: {kept}");
            }
        }
        // No bytes take no room, and more than there can be is the most.
        assert_eq!(footprint(&Access { run: 0, ..words(1 << 20) }, Prefetch::B256), 0);
        assert_eq!([Prefetch::None, Prefetch::B256].map(|p| footprint(&words(u64::MAX), p)), [u64::MAX; 2]);
        assert_eq!(footprint(&blocks(u64::MAX), Prefetch::B256), u64::MAX);
        // All of an address space in one run from any byte, and a step that reads as much: the product is more than twice as many
        // bits hold. One that wraps would leave a few bytes of it, which L2 would then be asked to keep.
        let everything = Access { reread: true, ..access(u64::MAX, 1) };
        assert_eq!(Prefetch::ALL.map(|p| footprint(&everything, p)), [u64::MAX; 4]);
        assert_eq!(choose(&everything, &r), Hint { prefetch: Prefetch::B256, evict: normal });
        // What is kept counts at the block size that it is fetched in. Runs of 256 bytes from any sector take 480 in blocks of
        // 256: two tensors of 2 MiB are 4 MiB by the sector, and 7.5 MiB as they are fetched.
        let wide = Rules { max_extra: 1.0, ..r };
        let runs = Access { run: 256, ..words(2 << 20) };
        assert_eq!(choose(&runs, &wide), Hint { prefetch: Prefetch::B256, evict: last });
        assert_eq!([Prefetch::None, Prefetch::B256].map(|p| footprint(&runs, p)), [2 << 20, 15 << 18]);
        assert_eq!(plan(&[runs; 2], &wide), [Hint { prefetch: Prefetch::B256, evict: last }, Hint { prefetch: Prefetch::B256, evict: normal }]);
    }

    /// ADR-013 §8's blueprint, now a header of the kernels.
    fn blueprint() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../sparkplug-cuda/kernels/spk_l2hint.cuh")
    }

    const STREAM: Hint = Hint { prefetch: Prefetch::B256, evict: Evict::First };
    const BLOCK: Hint = Hint { prefetch: Prefetch::B256, evict: Evict::Normal };

    /// The helpers of the header, and the load in each.
    const HELPERS: [(&str, Hint, Width, Order); 11] = [
        ("spk_ld_stream4", STREAM, Width::B32, Order::Free),
        ("spk_ld_stream8", STREAM, Width::B64, Order::Free),
        ("spk_ld_stream16", STREAM, Width::B128, Order::Free),
        ("spk_ld_stream16_early", STREAM, Width::B128, Order::Kept),
        ("spk_ld_stream32", STREAM, Width::B256, Order::Free),
        ("spk_ld_gather16", Hint { prefetch: Prefetch::None, evict: Evict::First }, Width::B128, Order::Kept),
        ("spk_ld_block4", BLOCK, Width::B32, Order::Free),
        ("spk_ld_block8", BLOCK, Width::B64, Order::Free),
        ("spk_ld_block16", BLOCK, Width::B128, Order::Free),
        ("spk_ld_block16_early", BLOCK, Width::B128, Order::Kept),
        ("spk_ld_keep16", KEEP, Width::B128, Order::Free),
    ];

    const KEEP: Hint = Hint { prefetch: Prefetch::B256, evict: Evict::Last };

    /// The helpers of the header that are another one under a name of their own: the name, the helper that it calls, and the
    /// load that this is with the policy the name stands for.
    const ALIASES: [(&str, &str, Hint, Width, Order); 1] = [("spk_ld_keep16_ordered", "spk_ld_stream16_early", KEEP, Width::B128, Order::Kept)];

    /// The helper of the header that loads `w` with `hint` in order `o`, one with a statement of its own before another's name
    /// for it.
    fn helper(hint: Hint, w: Width, o: Order) -> Option<&'static str> {
        let own = HELPERS.iter().find(|x| (x.1, x.2, x.3) == (hint, w, o)).map(|x| x.0);
        own.or_else(|| ALIASES.iter().find(|x| (x.2, x.3, x.4) == (hint, w, o)).map(|x| x.0))
    }

    #[test]
    fn the_blueprint_header_carries_the_generated_strings() {
        let h = std::fs::read_to_string(blueprint()).unwrap();
        for (name, hint, w, o) in HELPERS {
            let at = h.find(&format!(" {name}(")).unwrap_or_else(|| panic!("{name} missing"));
            let body = &h[at..at + h[at..].find("\n}\n").unwrap()];
            let load = format!(" {}(\"{}\"", o.asm_keyword(), load_ptx(hint, w, o));
            assert!(body.contains(&load), "{name}:{load}");
        }
        for e in [Evict::First, Evict::Last] {
            assert!(h.contains(&format!("\"{}\"", policy_ptx(e).unwrap())));
        }
        let statements = h.matches("asm(\"").count() + h.matches("asm volatile(\"").count();
        assert_eq!(statements, HELPERS.len() + 2, "a load or a policy that the generator did not make");
        // A helper without a statement hands its arguments to one that has the same load. Up to 128 bits the eviction is in the
        // policy and not in the text, so the two may differ in it, and in nothing else.
        for (name, calls, hint, w, o) in ALIASES {
            let at = h.find(&format!(" {name}(")).unwrap_or_else(|| panic!("{name} missing"));
            let body = &h[at..at + h[at..].find('\n').unwrap()];
            assert!(body.ends_with(&format!("{{ return {calls}(ptr, policy); }}")), "{name}: {body}");
            let (_, called, cw, co) = HELPERS.into_iter().find(|x| x.0 == calls).unwrap_or_else(|| panic!("{name} calls {calls}"));
            assert_eq!((load_ptx(hint, w, o), w, o), (load_ptx(called, cw, co), cw, co), "{name}");
            assert!(takes_policy(hint, w) && takes_policy(called, cw), "{name} takes a policy, and {calls} has a use for it");
        }
        // No other function of the header loads anything.
        let helpers = h.matches("\n__device__ __forceinline__ ").count();
        assert_eq!(helpers, HELPERS.len() + ALIASES.len() + 2, "a helper that this list does not have");
        // Every hint the decode step needs has a helper.
        for a in &DECODE_K2 {
            let c = choose(a, &Rules::default());
            assert!(HELPERS.iter().any(|(_, hint, ..)| *hint == c), "{}", a.name);
        }
    }

    /// Each access of the decode step has a 128-bit helper with its hint, and one that stays behind the wait if a kernel writes
    /// the bytes. `_early` names what a kernel loads in front of the wait, and that is the same load.
    #[test]
    fn every_access_has_a_helper_that_the_compiler_leaves_where_it_has_to_be() {
        let helpers = |r: &Rules| {
            let with = |(a, h): (&Access, Hint)| helper(h, Width::B128, a.order());
            DECODE_K2.iter().zip(plan(&DECODE_K2, r)).map(with).collect::<Vec<_>>()
        };
        let (stream, block, gather) = (Some("spk_ld_stream16"), Some("spk_ld_block16"), Some("spk_ld_gather16"));
        let (state, activations) = (Some("spk_ld_stream16_early"), Some("spk_ld_block16_early"));
        let want = [stream, stream, stream, stream, stream, block, gather, state, state, block, activations];
        assert_eq!(helpers(&Rules::default()), want);
        // `spk_ld_keep16` has the hint that activations get if evict-last is allowed. But it is a load for weights: a second one
        // of the same address, behind the wait, is what was read in front of it. Theirs is the one that stays there.
        let mut keep = want;
        keep[10] = Some("spk_ld_keep16_ordered");
        assert_eq!(helpers(&Rules { evict_last: true, ..Rules::default() }), keep);
        assert_eq!(helper(KEEP, Width::B128, Order::Free), Some("spk_ld_keep16"));
        // What K09 and K11 write, and what every kernel does.
        let written: Vec<&str> = DECODE_K2.iter().filter(|a| a.written).map(|a| a.name.split(" (").next().unwrap()).collect();
        assert_eq!(written, ["DSA KV rows", "DSA index keys", "GDP recurrent state", "activations"]);
        assert_eq!(Order::ALL.map(Order::asm_keyword), ["asm", "asm volatile"]);
    }

    fn cuda_bin() -> Option<PathBuf> {
        std::env::var_os("SPARKPLUG_CUDA_BIN").map(PathBuf::from)
    }

    /// A directory for the files of a test. It goes when the test ends, and also when that fails.
    struct Scratch(PathBuf);

    impl Scratch {
        fn new(tag: &str) -> Scratch {
            let d = std::env::temp_dir().join(format!("sparkplug-l2hint-{tag}-{}", std::process::id()));
            std::fs::create_dir_all(&d).unwrap();
            Scratch(d)
        }
    }

    impl Drop for Scratch {
        fn drop(&mut self) {
            std::fs::remove_dir_all(&self.0).ok();
        }
    }

    /// A uniform register loaded with a policy constant (`0x120` evict-first, `0x140` evict-last
    /// in ptxas 13.0's encoding), whichever register it is.
    fn policy_in(sass: &str, word: &str) -> bool {
        sass.lines().any(|l| l.contains("UMOV UR") && l.contains(&format!(", {word} ;")))
    }

    /// The instruction ptxas makes of a load.
    fn ldg_name(h: Hint, w: Width, o: Order) -> String {
        let evict = match (w, h.evict) {
            (Width::B256, Evict::Normal) => ".ENL2",
            (Width::B256, Evict::First) => ".EFL2",
            (Width::B256, Evict::Last) => ".ELL2",
            _ => "",
        };
        let block = if h.prefetch == Prefetch::None { String::new() } else { format!(".LTC{}B", h.prefetch.bytes()) };
        let width = match w {
            Width::B32 => "",
            Width::B64 => ".64",
            Width::B128 => ".128",
            Width::B256 => ".256",
        };
        let nc = if o == Order::Free { ".CONSTANT" } else { "" };
        format!("LDG.E.NA{evict}{block}{width}{nc}")
    }

    fn sass(bin: &Path, cubin: &Path) -> String {
        let out = Command::new(bin.join("cuobjdump")).arg("-sass").arg(cubin).output().unwrap();
        assert!(out.status.success());
        String::from_utf8(out.stdout).unwrap()
    }

    /// One kernel per generated form, every output used. CPU only: ptxas and cuobjdump, no device.
    #[test]
    fn ptxas_accepts_every_generated_form() {
        let Some(bin) = cuda_bin() else {
            eprintln!("skipped: SPARKPLUG_CUDA_BIN is not set, so the generated PTX was not assembled");
            return;
        };
        let mut ptx = String::from(".version 9.0\n.target sm_121a\n.address_size 64\n");
        let mut kernels = vec![];
        for (h, w, o) in forms() {
            let name = format!("k_{w:?}_{:?}_{:?}_{o:?}", h.evict, h.prefetch);
            let n = w.regs();
            let mut ld = load_ptx(h, w, o);
            // Operands, highest first so `%1` does not match inside `%10`.
            if takes_policy(h, w) {
                ld = ld.replace(&format!("%{}", n + 1), "%rd5");
            }
            ld = ld.replace(&format!("%{n}"), "%rd3");
            let out = if w == Width::B64 { "%rd" } else { "%r" };
            for i in (0..n).rev() {
                ld = ld.replace(&format!("%{i}"), &format!("{out}{i}"));
            }
            let policy = if takes_policy(h, w) { policy_ptx(h.evict).unwrap().replace("%0", "%rd5") } else { String::new() };
            let sum: String = (1..n).map(|i| format!("    add.u32 %r0, %r0, %r{i};\n")).collect();
            ptx += &format!(
                ".visible .entry {name}(.param .u64 a, .param .u64 b)\n{{\n    .reg .b64 %rd<8>;\n    .reg .b32 %r<12>;\n    ld.param.u64 %rd1, [a];\n    ld.param.u64 %rd2, [b];\n    cvta.to.global.u64 %rd3, %rd1;\n    cvta.to.global.u64 %rd4, %rd2;\n    {policy}\n    {ld}\n{sum}    st.global{} [%rd4], {out}0;\n    ret;\n}}\n",
                if w == Width::B64 { ".b64" } else { ".b32" }
            );
            kernels.push((name, h, w, o));
        }
        let dir = Scratch::new("ptx");
        let (src, cubin) = (dir.0.join("forms.ptx"), dir.0.join("forms.cubin"));
        std::fs::write(&src, ptx).unwrap();
        let out = Command::new(bin.join("ptxas")).args(["-arch=sm_121a", "-o"]).arg(&cubin).arg(&src).output().unwrap();
        assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
        let text = sass(&bin, &cubin);
        for (name, h, w, o) in kernels {
            let at = text.find(&format!("Function : {name}\n")).unwrap_or_else(|| panic!("{name}"));
            let end = text[at + 1..].find("Function : ").map_or(text.len(), |e| at + 1 + e);
            let body = &text[at..end];
            let ldg = body.lines().find(|l| l.contains("LDG")).unwrap_or_else(|| panic!("{name}: no LDG"));
            assert_eq!(ldg.split_whitespace().find(|x| x.starts_with("LDG")), Some(ldg_name(h, w, o).as_str()), "{name}: {ldg}");
            // The policy becomes the load's descriptor: `desc[URn]` instead of the default.
            for (e, word) in [(Evict::First, "0x120"), (Evict::Last, "0x140")] {
                assert_eq!(policy_in(body, word), takes_policy(h, w) && h.evict == e, "{name}");
            }
        }
    }

    /// The header compiles for sm_121a, each helper keeps its hint in SASS, and those that are [`Order::Kept`] stay on their side
    /// of the wait.
    #[test]
    fn nvcc_compiles_the_blueprint_header() {
        let Some(bin) = cuda_bin() else {
            eprintln!("skipped: SPARKPLUG_CUDA_BIN is not set, so spk_l2hint.cuh was not compiled");
            return;
        };
        let dir = Scratch::new("cuh");
        let (src, cubin) = (dir.0.join("use.cu"), dir.0.join("use.cubin"));
        // Two kernels per helper: one load, and the same address in front of a wait and behind it.
        let mut cu = format!("#include \"{}\"\n", blueprint().canonicalize().unwrap().display());
        // The other names too: each is the load that its name stands for, with the policy of that name.
        let loads: Vec<_> = HELPERS.into_iter().chain(ALIASES.map(|(name, _, h, w, o)| (name, h, w, o))).collect();
        for &(name, h, w, _) in &loads {
            let policy = match (takes_policy(h, w), h.evict) {
                (false, _) => "",
                (true, Evict::Last) => ", spk_l2_policy_evict_last()",
                (true, _) => ", spk_l2_policy_evict_first()",
            };
            let load = format!("{name}(w{policy})");
            cu += &format!("extern \"C\" __global__ void use_{name}(const uint8_t* w, void* out) {{ *(decltype({load})*)out = {load}; }}\n");
            cu += &format!("extern \"C\" __global__ void twice_{name}(const uint8_t* w, void* out) {{\n  auto* o = (decltype({load})*)out;\n");
            cu += &format!("  o[0] = {load};\n  asm volatile(\"griddepcontrol.wait;\" ::: \"memory\");\n  o[1] = {load};\n}}\n");
        }
        std::fs::write(&src, cu).unwrap();
        let out = Command::new(bin.join("nvcc")).args(["-arch=sm_121a", "-cubin", "-O3", "-o"]).arg(&cubin).arg(&src).output().unwrap();
        assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
        let text = sass(&bin, &cubin);
        for (name, h, w, o) in loads {
            let body =
                |kernel: &str| text.split("Function : ").find(|f| f.starts_with(&format!("{kernel}_{name}\n"))).unwrap_or_else(|| panic!("{kernel}_{name}"));
            let load = format!(" {} ", ldg_name(h, w, o));
            // Behind the wait only a load that is kept reads again. That is one load less for a weight, and stale for anything else.
            let (before, behind) = body("twice").split_once("ACQBULK").unwrap();
            let loads = [before, behind].map(|side| side.matches(&load).count());
            assert_eq!(loads, [1, (o == Order::Kept) as usize], "{name}\n{before}ACQBULK{behind}");
            let body = body("use");
            assert_eq!(body.matches(&load).count(), 1, "{name}:{load}\n{body}");
            for (e, word) in [(Evict::First, "0x120"), (Evict::Last, "0x140")] {
                assert_eq!(policy_in(body, word), takes_policy(h, w) && h.evict == e, "{name}\n{body}");
            }
        }
    }
}
