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
//! stay on its side of the launch's wait.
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
//! 256-byte blocks with evict-first made a K = 2 step 1.6% faster on the tiles and the experts
//! (M2_NOTES.md §9). On the router gate and the KV rows they are `[UNVERIFIED]`. The hints remove no
//! bytes from a stream. At best they move it from the practical 225 GB/s toward the measured 233.
//! That is the same gap a second stream closes (ADR-013 §3), so the two gains do not add.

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
    /// `ld.global.nc`: weights. The PTX memory model leaves non-coherent loads out, and ptxas puts
    /// them behind the wait where it finds both in one basic block, `asm volatile` or not.
    Free,
    /// `ld.global`: state that an earlier launch wrote, which is there only behind the wait, and
    /// weights that a kernel wants on their way in front of it.
    Kept,
}

impl Order {
    pub const ALL: [Order; 2] = [Order::Free, Order::Kept];
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Hint {
    pub prefetch: Prefetch,
    pub evict: Evict,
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
    /// Bytes of the tensor a step reads.
    pub step_bytes: u64,
    /// Read again later in the same step.
    pub reread: bool,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Rules {
    /// The most extra DRAM traffic a prefetch size may add over 32-byte sectors (a fraction).
    pub max_extra: f64,
    /// A read-once stream at least this large in a step is evict-first.
    pub evict_first_from: u64,
    /// L2 capacity: 24 MiB on GB10 (CUDA_KERNELS.md).
    pub l2_bytes: u64,
    /// Let small re-read tensors be evict-last. Off by default: whether a PTX evict-last line
    /// needs the persisting-L2 carve-out (`cudaLimitPersistingL2CacheSize`) to stay longer is
    /// `[UNVERIFIED]` on GB10, and lines kept that way must later be released.
    pub evict_last: bool,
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

/// DRAM bytes fetched per byte used when runs of `a` are fetched at `p`'s granularity: the mean over
/// the run starts `align` allows, which modulo the granularity are the multiples of
/// `gcd(align, granularity)`, equally often.
pub fn fetched_per_used(a: &Access, p: Prefetch) -> f64 {
    let g = p.bytes();
    let step = gcd(a.align.max(1), g);
    let starts = g / step;
    let fetched: u64 = (0..starts).map(|i| (i * step + a.run).div_ceil(g) * g).sum();
    fetched as f64 / (starts * a.run) as f64
}

/// The extra traffic `p` adds over 32-byte sectors, as a fraction of the bytes used.
pub fn extra(a: &Access, p: Prefetch) -> f64 {
    fetched_per_used(a, p) - fetched_per_used(a, Prefetch::None)
}

/// The largest prefetch size within `max_extra`; evict-first for large read-once streams.
pub fn choose(a: &Access, r: &Rules) -> Hint {
    let prefetch = [Prefetch::B256, Prefetch::B128, Prefetch::B64].into_iter().find(|&p| extra(a, p) <= r.max_extra + 1e-12).unwrap_or(Prefetch::None);
    let evict = match (a.reread, a.step_bytes) {
        (true, b) if r.evict_last && b <= r.l2_bytes / 4 => Evict::Last,
        (true, _) => Evict::Normal,
        (false, b) if b >= r.evict_first_from => Evict::First,
        (false, _) => Evict::Normal,
    };
    Hint { prefetch, evict }
}

/// The reads of a decode step at K = 2 (3 rows), with sizes from WEIGHT_FORMAT.md and the step
/// model (SPEC §4.5). Tensors start 4 KiB-aligned; experts start 64 KiB-aligned (a W25 record is
/// 27 × 64 KiB).
pub const DECODE_K2: [Access; 11] = [
    Access { name: "K03 weight tiles (INT4G32_T16, MXFP8_T16)", run: 2_433_024, align: 4096, step_bytes: 2_086_600_000, reread: false },
    Access { name: "routed experts (W25Q2 records)", run: 1_769_472, align: 65_536, step_bytes: 1_098_918_045, reread: false },
    Access { name: "routed experts (MXFP4-S2, shortest streamed run: the S2 bases)", run: 768, align: 256, step_bytes: 1_989_722_125, reread: false },
    Access { name: "router gate (RAW_BF16 [512, 3072])", run: 3_145_728, align: 4096, step_bytes: 88_080_384, reread: false },
    Access { name: "head Q2 screen (codes, params)", run: 50_331_648, align: 4096, step_bytes: 251_658_240, reread: false },
    Access { name: "head rescore tiles (INT4 T16, 16 rows)", run: 28_416, align: 28_416, step_bytes: 3 * 40 * 28_416, reread: false },
    Access { name: "DSA KV rows (FP8, 528 B)", run: 528, align: 528, step_bytes: 28 * 2048 * 528, reread: false },
    Access { name: "DSA index keys (132 B, scanned)", run: 5633 * 132, align: 4096, step_bytes: 10 * 5633 * 132, reread: false },
    Access { name: "GDP recurrent state (one mixer)", run: 786_432, align: 4096, step_bytes: 25_165_824, reread: false },
    Access { name: "embedding rows (BF16, 6,144 B)", run: 6144, align: 6144, step_bytes: 3 * 6144, reread: false },
    Access { name: "activations (xa, xb, upd, lat_up, …)", run: 3 * 6144, align: 256, step_bytes: 3 * 6144, reread: true },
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

    #[test]
    fn over_fetch_is_exact_for_aligned_runs_and_counted_for_gathers() {
        let a = |run, align| Access { name: "", run, align, step_bytes: 0, reread: false };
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
        // With evict-last allowed, re-read activations ask L2 to keep them.
        let keep = Rules { evict_last: true, ..r };
        assert_eq!(choose(&DECODE_K2[10], &keep).evict, Evict::Last);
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
        ("spk_ld_keep16", Hint { prefetch: Prefetch::B256, evict: Evict::Last }, Width::B128, Order::Free),
    ];

    #[test]
    fn the_blueprint_header_carries_the_generated_strings() {
        let h = std::fs::read_to_string(blueprint()).unwrap();
        for (name, hint, w, o) in HELPERS {
            let at = h.find(&format!(" {name}(")).unwrap_or_else(|| panic!("{name} missing"));
            let body = &h[at..at + h[at..].find("\n}\n").unwrap()];
            // `volatile` is for the compiler before ptxas, which would move the asm otherwise.
            let asm = if o == Order::Kept { "asm volatile" } else { "asm" };
            let load = format!(" {asm}(\"{}\"", load_ptx(hint, w, o));
            assert!(body.contains(&load), "{name}:{load}");
        }
        for e in [Evict::First, Evict::Last] {
            assert!(h.contains(&format!("\"{}\"", policy_ptx(e).unwrap())));
        }
        let statements = h.matches("asm(\"").count() + h.matches("asm volatile(\"").count();
        assert_eq!(statements, HELPERS.len() + 2, "a load or a policy that the generator did not make");
        // Every hint the decode step needs has a helper.
        for a in &DECODE_K2 {
            let c = choose(a, &Rules::default());
            assert!(HELPERS.iter().any(|(_, hint, ..)| *hint == c), "{}", a.name);
        }
    }

    fn cuda_bin() -> Option<PathBuf> {
        std::env::var_os("SPARKPLUG_CUDA_BIN").map(PathBuf::from)
    }

    fn scratch(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("sparkplug-l2hint-{tag}-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        d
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
        let dir = scratch("ptx");
        let (src, cubin) = (dir.join("forms.ptx"), dir.join("forms.cubin"));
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
        std::fs::remove_dir_all(dir).ok();
    }

    /// The header compiles for sm_121a, and each helper keeps its hint in SASS.
    #[test]
    fn nvcc_compiles_the_blueprint_header() {
        let Some(bin) = cuda_bin() else {
            eprintln!("skipped: SPARKPLUG_CUDA_BIN is not set, so spk_l2hint.cuh was not compiled");
            return;
        };
        let dir = scratch("cuh");
        let (src, cubin) = (dir.join("use.cu"), dir.join("use.cubin"));
        // One kernel per helper.
        let mut cu = format!("#include \"{}\"\n", blueprint().canonicalize().unwrap().display());
        for (name, h, w, _) in HELPERS {
            let policy = match (takes_policy(h, w), h.evict) {
                (false, _) => "",
                (true, Evict::Last) => ", spk_l2_policy_evict_last()",
                (true, _) => ", spk_l2_policy_evict_first()",
            };
            cu += &format!(
                "extern \"C\" __global__ void use_{name}(const uint8_t* w, void* out) {{ *(decltype({name}(w{policy}))*)out = {name}(w{policy}); }}\n"
            );
        }
        std::fs::write(&src, cu).unwrap();
        let out = Command::new(bin.join("nvcc")).args(["-arch=sm_121a", "-cubin", "-O3", "-o"]).arg(&cubin).arg(&src).output().unwrap();
        assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
        let text = sass(&bin, &cubin);
        for (name, h, w, o) in HELPERS {
            let body = text.split("Function : ").find(|f| f.starts_with(&format!("use_{name}\n"))).unwrap_or_else(|| panic!("{name}"));
            let load = format!(" {} ", ldg_name(h, w, o));
            assert_eq!(body.matches(&load).count(), 1, "{name}:{load}\n{body}");
            for (e, word) in [(Evict::First, "0x120"), (Evict::Last, "0x140")] {
                assert_eq!(policy_in(body, word), takes_policy(h, w) && h.evict == e, "{name}\n{body}");
            }
        }
        std::fs::remove_dir_all(dir).ok();
    }
}
