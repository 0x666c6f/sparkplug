//! `sparkplug doctor`: what would stop or slow `sparkplug serve` with the same flags on this machine,
//! found without starting it. No weight is loaded and no GPU is needed. Every check says what it
//! found; one that found something to act on adds one line of advice.
//!
//! The checks come in the order in which `serve` meets what they look at, and the exit code is that
//! of the first one that fails: the code `serve` would end with (API_AND_CLI.md §1.3).
//!
//! With `--bundle` it looks at a file that a server has written, on whatever machine that was.
use std::net::TcpListener;
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use serde_json::{json, Value};
use sparkplug_core::backend::{Backend, ExpertRing, SPK_MAX_ENTRIES, SPK_STEP_ROWS};
use sparkplug_core::engine::{resolve_runtime_profile, RouterConfig};
use sparkplug_core::ids::ArchId;
use sparkplug_core::reference::ReferenceBackend;
use sparkplug_core::telemetry::MemInfo;
use sparkplug_core::{ModelArch, WeightStore};
use sparkplug_format::reader::{MmapStore, OpenOptions, ResidencyPolicy};
use sparkplug_format::tables::SECTION_HOT;
use sparkplug_format::Tekken;
use sparkplug_ssd_cache::os::OsVfs;
use sparkplug_ssd_cache::vfs::Vfs;

use crate::cli::serve::guard::SelfCheckArg;
use crate::cli::{BackendChoice, DoctorArgs, EngineArgs, Mlock, ServeArgs};
use crate::fail::{print, Fail, Result, DEVICE_UNSUPPORTED, INVALID_ARTIFACT, IO, OK, USAGE};
use crate::files::access;
use crate::memory::{self, size, step_size, Plan};
use crate::model::{self, PoolArgs};
use crate::selfcheck::{self, KnownAnswers};
use crate::wire::cache::{kv_pool, short_ram_tier, short_ssd_budget};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Status {
    Ok,
    /// `serve` starts, but slower or less safely than it could.
    Warn,
    /// `serve` ends with this exit code.
    Fail(u8),
    /// There is nothing to look at, or no way to.
    Skipped,
}

impl Status {
    fn name(self) -> &'static str {
        match self {
            Status::Ok => "ok",
            Status::Warn => "warn",
            Status::Fail(_) => "fail",
            Status::Skipped => "skipped",
        }
    }
}

#[derive(Debug)]
struct Check {
    name: &'static str,
    status: Status,
    detail: String,
    /// What to do about it, on one line.
    advice: Option<String>,
    /// The figures behind `detail`, for `--json`.
    data: Value,
}

impl Check {
    fn new(name: &'static str, status: Status, detail: impl Into<String>) -> Check {
        Check { name, status, detail: detail.into(), advice: None, data: json!({}) }
    }
    fn advise(mut self, advice: impl Into<String>) -> Check {
        self.advice = Some(advice.into());
        self
    }
    fn data(mut self, data: Value) -> Check {
        self.data = data;
        self
    }
}

/// The machine the checks look at: this one, or one that a test made up.
struct Machine {
    /// What `/proc`, `/sys` and `/dev` are found under.
    root: PathBuf,
    /// The soft `RLIMIT_MEMLOCK`; `None` is no limit.
    memlock: Option<u64>,
    /// Whether this build of sparkplug has the CUDA backend.
    cuda: bool,
}

impl Machine {
    fn this() -> Machine {
        let mut rl = libc::rlimit { rlim_cur: 0, rlim_max: 0 };
        // SAFETY: `rl` is a valid out-pointer for the duration of the call.
        let rc = unsafe { libc::getrlimit(libc::RLIMIT_MEMLOCK, &mut rl) };
        let memlock = (rc == 0 && rl.rlim_cur != libc::RLIM_INFINITY).then_some(rl.rlim_cur);
        Machine { root: "/".into(), memlock, cuda: sparkplug_cuda::compiled_with_cuda() }
    }

    fn read(&self, path: &str) -> Option<String> {
        std::fs::read_to_string(self.root.join(path)).ok()
    }

    /// Whether this process may lock memory beyond the limit (`CAP_IPC_LOCK`, bit 14).
    fn locks_freely(&self) -> bool {
        let status = self.read("proc/self/status").unwrap_or_default();
        let effective = status.lines().find_map(|l| u64::from_str_radix(l.strip_prefix("CapEff:")?.trim(), 16).ok());
        effective.unwrap_or(0) >> 14 & 1 == 1
    }
}

/// The artifact as `serve` has it before there is a backend: checked and mapped, not read.
struct Model {
    path: PathBuf,
    store: MmapStore,
    id: ArchId,
    arch: Arc<dyn ModelArch>,
    max_context: u32,
    /// The entries and the rows of a step program at most, on the backend that `serve` would take.
    step: (u32, u32),
    /// The ring that this backend has for the experts of a prefill pass, which `--expert-ring` asks for.
    ring: Option<ExpertRing>,
}

impl Model {
    fn open(path: &Path, a: &ServeArgs) -> Result<Model> {
        let id = model::declared_arch(path)?;
        let opts = OpenOptions { verify_payload: verifies(a), ..OpenOptions::default() };
        let (store, _) = MmapStore::prepare(path, &opts)?;
        if a.engine.vision.vision {
            a.engine.vision.check(&store, &Tekken::from_store(&store)?)?;
        }
        let (arch, router, profile, max_context) = model::architecture(&store, &a.engine, a.kv_pool)?;
        let profile = resolve_runtime_profile(profile, &router, store.tensors()).map_err(|e| Fail::usage(e.to_string()))?;
        model::warn_of_forced(&profile);
        let (entries, rows, ring) = match model::choose_backend(&a.engine, id) {
            BackendChoice::Reference => {
                let backend = ReferenceBackend::new();
                (backend.caps().step_entries, backend.max_program_rows(), backend.expert_ring())
            }
            _ => (SPK_MAX_ENTRIES, SPK_STEP_ROWS, Some(sparkplug_cuda::EXPERT_RING)),
        };
        let step = step_size(arch.as_ref(), profile.resolved, entries, rows);
        Ok(Model { path: path.into(), store, id, arch, max_context, step, ring })
    }

    /// The mapped bytes of the weights.
    fn payload(&self) -> &[u8] {
        let art = self.store.artifact();
        &self.store.bytes()[art.header.payload_offset as usize..][..art.payload_span() as usize]
    }

    /// The bytes of the weights that the kernels read where the file is mapped, and not from a copy.
    fn read_in_place(&self, e: &EngineArgs) -> u64 {
        let on_device = model::choose_backend(e, self.id) != BackendChoice::Reference;
        let weights = self.store.artifact().sections.iter().filter(|s| s.kind().is_some_and(|k| !k.is_meta()));
        let in_place = weights.filter(|s| match model::residency_policy(e) {
            ResidencyPolicy::Auto => !on_device,
            ResidencyPolicy::Hybrid => s.flags & SECTION_HOT == 0,
            ResidencyPolicy::Device | ResidencyPolicy::Pinned => false,
            ResidencyPolicy::Registered | ResidencyPolicy::Pageable | ResidencyPolicy::Host => true,
        });
        in_place.map(|s| s.bytes).sum()
    }
}

/// Whether `serve` reads every byte of the weights before it does anything with them.
fn verifies(a: &ServeArgs) -> bool {
    a.verify_payload || a.guard.self_check_record
}

/// Whether nothing is wrong with an artifact but the flags it was opened with.
fn opens_by_default(path: &Path) -> bool {
    let prepared = MmapStore::prepare(path, &OpenOptions::default());
    prepared.is_ok_and(|(store, _)| sparkplug_models::model_from_store(&store, &RouterConfig::default()).is_ok())
}

fn artifact(a: &ServeArgs) -> (Check, Option<Model>) {
    let Some(path) = &a.artifact else {
        let none = Check::new("artifact", Status::Skipped, "none was named, so neither it nor the memory it needs is checked");
        return (none.advise("sparkplug doctor ARTIFACT.splug, with the flags `serve` is to get"), None);
    };
    let shown = path.display();
    let m = match Model::open(path, a) {
        Ok(m) => m,
        Err(f) => {
            let vision = f.message.starts_with("--vision:");
            let detail = if f.message.contains(&*path.to_string_lossy()) { f.message } else { format!("{shown}: {}", f.message) };
            let advice = match f.code {
                IO => "check the path, and that the user `serve` runs as may read the file",
                INVALID_ARTIFACT if vision => "leave --vision out or convert with --vision using a matching encoder and tokenizer",
                INVALID_ARTIFACT => "the file is damaged, no artifact, or of another version: copy it again, or write it again with `sparkplug convert`",
                _ if opens_by_default(path) => "leave --profile and the --router flags out: `serve` takes this artifact with their defaults",
                _ => "this build cannot run this artifact: build sparkplug from the sources that converted it, or convert it again",
            };
            return (Check::new("artifact", Status::Fail(f.code), detail).advise(advice).data(json!({"path": path})), None);
        }
    };
    let art = m.store.artifact();
    let (arch, recipe, payload) = (art.arch().name(), art.recipe().name(), art.payload_span());
    let checked = if verifies(a) { ", every checksum right" } else { "" };
    let detail = format!("{shown}: {arch}, {recipe}, {} of weights{checked}", size(payload));
    let three_tap = art.tensors.iter().any(|t| t.role() == Some(sparkplug_core::weights::TensorRole::MtpTaps));
    let detail = if three_tap { format!("{detail}, 3-tap EAGLE-3 drafter") } else { detail };
    let mut check = Check::new("artifact", Status::Ok, detail);
    let uuid = sparkplug_format::checksum::hex(&art.header.uuid);
    let mut data = json!({"path": path, "arch": arch, "recipe": recipe, "uuid": uuid, "weights_bytes": payload, "three_tap": three_tap});
    if matches!(m.id, ArchId::NEMOCHONK_NANO | ArchId::TINY_FIXTURE) {
        use sparkplug_core::weights::TensorRole;
        let (asked, max) = (a.engine.mtp_k, m.arch.spec().max_k);
        data["requested_mtp_k"] = asked.into();
        data["max_mtp_k"] = max.into();
        check.detail += &format!(", requested MTP K = {asked}, maximum K = {max}");
        let has = |role| art.tensors.iter().any(|t| t.role() == Some(role));
        if asked > 0 && max == 0 && has(TensorRole::MtpNorms) && !has(TensorRole::MtpDraftHead) {
            check.status = Status::Warn;
            check = check.advise("missing draft head. Convert again with --shortlist-first N or --shortlist FILE.json, or serve with --mtp-k 0");
        }
    }
    (check.data(data), Some(m))
}

/// The device files the driver's user-space library opens.
const DEVICE_NODES: [&str; 3] = ["dev/nvidiactl", "dev/nvidia0", "dev/nvidia-uvm"];

/// The NVIDIA driver, if what `serve` would run needs one: `declared` is what the artifact's header
/// says it is, and `None` when no artifact was named. The driver is then judged as NemoChonk-Nano
/// needs it.
fn driver(machine: &Machine, e: &EngineArgs, declared: Option<&Result<ArchId>>) -> Check {
    let fail = |detail: String| Check::new("driver", Status::Fail(DEVICE_UNSUPPORTED), detail);
    let id = match declared {
        // `serve` ends here, before it asks for a device.
        Some(Err(_)) => return Check::new("driver", Status::Skipped, "whether the artifact needs one is not known"),
        Some(Ok(id)) => Some(*id),
        None => None,
    };
    let choice = model::choose_backend(e, id.unwrap_or(ArchId::NEMOCHONK_NANO));
    if let Some(why) = id.and_then(|id| model::no_kernels_for(choice, id)) {
        return fail(why).advise("leave --backend out: `auto` runs this model on the reference backend");
    }
    let policy = model::residency_policy(e);
    if choice == BackendChoice::Reference {
        if !policy.is_host() {
            return fail(Fail::from(policy.needs_device()).message).advise("leave --residency out: the reference backend has one tier, the mapped file");
        }
        return match id {
            Some(id) if !id.is_test_fixture() => {
                Check::new("driver", Status::Warn, "not used: the reference backend is a CPU oracle and takes seconds per token on this artifact").advise(
                    match model::host_only_kernels(id) {
                        Some(kernels) => format!("nothing to set: {kernels} have no CUDA build yet"),
                        None => "leave --backend out to run on the GPU".into(),
                    },
                )
            }
            _ => Check::new("driver", Status::Skipped, "not needed: the reference backend computes on the CPU"),
        };
    }
    // "NVRM version: NVIDIA UNIX Open Kernel Module for aarch64  580.95.05  Release Build …"
    let loaded = machine.read("proc/driver/nvidia/version");
    let is_version = |w: &&str| w.contains('.') && w.split('.').all(|n| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()));
    let version = loaded.as_deref().map(|text| text.split_whitespace().find(is_version).unwrap_or("of an unknown version").to_string());
    let data = json!({"version": version, "cuda_build": machine.cuda});
    let found = version.map_or("no NVIDIA driver is loaded".into(), |v| format!("NVIDIA driver {v}"));
    if !machine.cuda {
        return fail(format!("this build of sparkplug has no CUDA backend ({found})"))
            .advise("build it on the machine that has the GPU: cargo build --release -p sparkplug-cli --features cuda")
            .data(data);
    }
    if choice == BackendChoice::Shadow && !matches!(policy, ResidencyPolicy::Auto | ResidencyPolicy::Registered) {
        return Check::new("driver", Status::Fail(USAGE), "--backend shadow needs --residency registered (both backends read the same memory)")
            .advise("leave --residency out: with --backend shadow it is `registered`")
            .data(data);
    }
    if choice == BackendChoice::Shadow && e.vision.vision {
        return fail("--vision: --backend shadow has no image encoder".into()).advise("leave --vision out or use --backend cuda").data(data);
    }
    if loaded.is_none() {
        return fail(found).advise("install the driver or load it (sudo modprobe nvidia); nvidia-smi then lists the GPU").data(data);
    }
    for node in DEVICE_NODES {
        let path = machine.root.join(node);
        if !path.exists() {
            return fail(format!("{found}, but /{node} is missing")).advise("create the device files: sudo nvidia-modprobe -u -c=0").data(data);
        }
        if access(&path, libc::R_OK | libc::W_OK).is_err() {
            return fail(format!("{found}, but this user may not open /{node}"))
                .advise(format!("give the user `serve` runs as access to it: ls -l /{node} shows its mode and group"))
                .data(data);
        }
    }
    match device() {
        Ok(device) => Check::new("driver", Status::Ok, format!("{found}{device}")).data(data),
        Err(e) => fail(format!("{found}, but CUDA does not start: {e}"))
            .advise("nvidia-smi must list the GPU, and CUDA_VISIBLE_DEVICES must not hide it from this user")
            .data(data),
    }
}

/// The GPU as CUDA sees it, asked for its attributes only: no context, no memory.
fn device() -> std::result::Result<String, sparkplug_core::error::BackendError> {
    let info = sparkplug_cuda::CudaBackend::probe()?;
    let name = String::from_utf8_lossy(&info.name);
    Ok(format!(", {}, compute capability {}.{}", name.trim_end_matches('\0'), info.cc_major, info.cc_minor))
}

/// Bytes of `map`, which starts on a page, that the page cache holds. Asking reads none of them.
fn cached(map: &[u8]) -> std::io::Result<u64> {
    // SAFETY: sysconf only reads its argument.
    let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as usize;
    let mut state = vec![0u8; (1 << 30) / page];
    let mut pages = 0;
    for part in map.chunks(1 << 30) {
        // SAFETY: `part` is mapped and starts on a page, and `state` has a byte for each of its pages.
        if unsafe { libc::mincore(part.as_ptr() as *mut libc::c_void, part.len(), state.as_mut_ptr()) } != 0 {
            return Err(std::io::Error::last_os_error());
        }
        pages += state[..part.len().div_ceil(page)].iter().filter(|s| **s & 1 == 1).count();
    }
    Ok(((pages * page) as u64).min(map.len() as u64))
}

/// Whether the kernel tells this process what of the file is cached: it does for the file's owner
/// and for who may write it, and says "everything" to anyone else.
fn cache_is_visible(path: &Path) -> bool {
    // SAFETY: geteuid takes nothing and cannot fail.
    let me = unsafe { libc::geteuid() };
    me == 0 || std::fs::metadata(path).is_ok_and(|m| m.uid() == me) || access(path, libc::W_OK).is_ok()
}

/// How much of the weights a start finds in memory. `None`: the kernel does not tell.
fn page_cache(cached: Option<u64>, total: u64) -> Check {
    let data = json!({"cached_bytes": cached, "weights_bytes": total});
    match cached {
        None => Check::new("page_cache", Status::Skipped, "the kernel tells what is cached of a file only to its owner")
            .advise("run doctor as the user that owns the artifact"),
        // A few pages come and go.
        Some(c) if c >= total - total / 100 => Check::new("page_cache", Status::Ok, format!("the weights are cached, all {}", size(total))),
        Some(c) => {
            Check::new("page_cache", Status::Warn, format!("{} of the {} of weights are cached: the next start reads the rest from disk", size(c), size(total)))
                .advise("let one start of `serve` read it; `cat` or `cp` would cache it in small pages, which load slower at every start")
        }
    }
    .data(data)
}

/// 2 MiB, the size of the kernel's huge pages.
const HUGE: usize = 2 << 20;

/// Pieces of [`HUGE`] bytes that [`sample_huge_pages`] looks at.
const PIECES: usize = 64;

/// `(bytes, of them mapped as huge pages)` over the cached ones among 64 pieces spread over the
/// weights. Weights of fewer pieces load at once in pages of any size: nothing is sampled.
fn sample_huge_pages(m: &Model) -> (u64, u64) {
    let pieces = m.payload().chunks_exact(HUGE);
    if pieces.len() < PIECES {
        return (0, 0);
    }
    let every = pieces.len().div_ceil(PIECES);
    let before = m.store.pmd_mapped_bytes();
    let mut sampled = 0;
    for piece in pieces.step_by(every).filter(|p| cached(p).is_ok_and(|c| c == HUGE as u64)) {
        const MADV_POPULATE_READ: libc::c_int = 22;
        // SAFETY: the range is a part of our own mapping; populating it changes no byte.
        if unsafe { libc::madvise(piece.as_ptr() as *mut libc::c_void, HUGE, MADV_POPULATE_READ) } == 0 {
            sampled += HUGE as u64;
        }
    }
    (sampled, m.store.pmd_mapped_bytes().saturating_sub(before))
}

/// Whether the loader gets the 2 MiB pages it asks for (`MADV_HUGEPAGE`), and whether the cached
/// artifact sits in such pages: one that was copied or read with `read()` does not until its cache is
/// dropped once (OPS_DEPLOY.md §3). `sample` is that of [`sample_huge_pages`], with the file's path. If the weights are
/// `copied` into device memory, small pages cost a start nothing.
fn huge_pages(machine: &Machine, sample: Option<(&Path, u64, u64)>, copied: bool) -> Check {
    const NAME: &str = "huge_pages";
    // "always [madvise] never"
    let modes = machine.read("sys/kernel/mm/transparent_hugepage/enabled").unwrap_or_default();
    let mode = modes.split_whitespace().find_map(|w| w.strip_prefix('[')?.strip_suffix(']')).unwrap_or("not supported by this kernel").to_string();
    let data = json!({"mode": mode, "sampled_bytes": sample.map(|s| s.1), "huge_bytes": sample.map(|s| s.2)});
    let on = matches!(mode.as_str(), "always" | "madvise");
    match sample {
        _ if !on => Check::new(NAME, Status::Warn, format!("transparent huge pages: {mode}; the weights are mapped in small pages and load slower"))
            .advise("echo madvise | sudo tee /sys/kernel/mm/transparent_hugepage/enabled"),
        Some((path, sampled, huge)) if huge < sampled / 2 && !copied => {
            let share = 100 * huge / sampled;
            let file = path.display();
            Check::new(NAME, Status::Warn, format!("{mode}, but {share} % of the cached weights sit in 2 MiB pages: every start is slower for it"))
                .advise(format!("drop the file's cache once, and the next start reads it back in 2 MiB pages: sync {file}; dd if={file} iflag=nocache count=0"))
        }
        Some((_, sampled, huge)) if sampled > 0 => {
            Check::new(NAME, Status::Ok, format!("{mode}; {} % of the cached weights sit in 2 MiB pages", 100 * huge / sampled))
        }
        _ => Check::new(NAME, Status::Ok, mode),
    }
    .data(data)
}

/// Whether `--mlock` may lock the `wanted` bytes the kernels read from the page cache.
fn memlock(machine: &Machine, policy: Mlock, on_device: bool, wanted: Option<u64>) -> Check {
    let limit = machine.memlock;
    let shown = limit.map_or("unlimited".to_string(), size);
    // `auto` leaves the CPU oracle's mapping alone, and does not ask for more than the limit.
    let locks = policy == Mlock::On || (policy == Mlock::Auto && on_device);
    let wanted = wanted.map(|w| if locks { w } else { 0 });
    let data = json!({"limit_bytes": limit, "wanted_bytes": wanted});
    let short = limit.zip(wanted).filter(|(l, w)| l < w);
    match short {
        Some((_, w)) if policy != Mlock::On || !machine.locks_freely() => {
            let what = format!("the limit is {shown}, and {} are read from the page cache", size(w));
            let (status, then) = match policy {
                Mlock::On => (Status::Fail(IO), "--mlock on cannot lock them"),
                _ => (Status::Warn, "--mlock auto leaves them unlocked, so memory pressure can evict them"),
            };
            Check::new("memlock", status, format!("{what}: {then}"))
                .advise("raise it: `ulimit -l unlimited` in a shell, LimitMEMLOCK=infinity in a systemd unit")
        }
        _ => Check::new("memlock", Status::Ok, format!("the limit is {shown}{}", if wanted == Some(0) { "; there is nothing to lock" } else { "" })),
    }
    .data(data)
}

/// The memory that `serve` takes with these flags, but for the slots and what each of them holds. With
/// `--on-demand-kv` on a device that gives memory in chunks of `chunk` bytes, the KV of the slots is reserved and
/// not taken: nothing here asks the device whether it has such memory, and `serve` says so at its start if it has
/// not.
fn plan_in(m: &Model, a: &ServeArgs, slots: u32, max_context: u32, kv_pool: u64, chunk: u64) -> Plan {
    let max_context = max_context.min(sparkplug_core::engine::context_limit(kv_pool));
    let pool = PoolArgs { slots, kv_pool, ..crate::serve::pool_args(a) };
    let backend = model::choose_backend(&a.engine, m.id);
    let on_demand = match a.engine.on_demand_kv && backend == BackendChoice::Cuda {
        true => memory::on_demand_bytes(&m.arch.state_geometry(), slots, max_context, chunk),
        false => 0,
    };
    Plan {
        comes_with_use: backend == BackendChoice::Reference,
        on_demand,
        ..Plan::new(&m.store, m.arch.as_ref(), m.step, m.ring, &a.engine, &pool, max_context)
    }
}

/// What `plan` needs, in words. With memory on demand: what it takes at the start and what it reserves, and of
/// the slots how much of each is KV that comes later.
fn needs(plan: &Plan, slots: u32, max_context: u32, kv_pool: u64, reserve: u64, available: u64) -> String {
    let each = if kv_pool > 0 { format!("of up to {max_context} tokens in one pool of {kv_pool}") } else { format!("of {max_context} tokens") };
    let ram_tier = if plan.ram_tier > 0 { format!(", RAM tier {}", size(plan.ram_tier)) } else { String::new() };
    let ssd_cache = if plan.ssd_cache > 0 { format!(", buffers of the SSD cache {}", size(plan.ssd_cache)) } else { String::new() };
    let vision = if plan.vision > 0 { format!(", image encoder {}", size(plan.vision)) } else { String::new() };
    let (at_start, on_demand) = match plan.on_demand {
        0 => (String::new(), String::new()),
        late => (
            format!(" at the start and {} reserved", size(plan.total())),
            format!(" reserved and {} committed: {} of KV come on demand, of which the start takes 0 B", size(plan.slots - late), size(late)),
        ),
    };
    format!(
        "{} needed{at_start} (weights {}, {slots} slots {each} {}{on_demand}, checkpoints {}{ram_tier}{ssd_cache}, scratch {}{vision}) and {} to stay free, {} available",
        size(plan.committed()),
        size(plan.weights),
        size(plan.slots),
        size(plan.checkpoints),
        size(plan.scratch),
        size(reserve),
        size(available)
    )
}

/// `serve`'s memory against what the machine has available, of which `--memory-reserve` stays free. The page
/// cache counts as available, the file's own pages with it: what a start copies or maps is counted once, in
/// the plan.
fn memory(machine: &Machine, a: &ServeArgs, m: Option<&Model>) -> Check {
    memory_in(machine, a, m, memory::DEMAND_CHUNK)
}

/// [`memory`] for a device that gives memory on demand in chunks of `chunk` bytes.
fn memory_in(machine: &Machine, a: &ServeArgs, m: Option<&Model>, chunk: u64) -> Check {
    const NAME: &str = "memory";
    let Some(info) = machine.read("proc/meminfo").map(|text| MemInfo::parse(&text)) else {
        return Check::new(NAME, Status::Skipped, "/proc/meminfo cannot be read");
    };
    let available = info.available;
    let Some(m) = m else {
        let detail = format!("{} of {} are available; what is needed depends on the artifact", size(available), size(info.total));
        return Check::new(NAME, Status::Skipped, detail).data(json!({"available_bytes": available, "total_bytes": info.total}));
    };
    let slots = a.slots.unwrap_or(a.max_concurrency).max(1);
    if let Err(f) = kv_pool(a.kv_pool, &a.engine, m.arch.as_ref()) {
        return Check::new(NAME, Status::Fail(f.code), f.message).advise("leave --kv-pool out, or what does not go with it");
    }
    let plan = plan_in(m, a, slots, m.max_context, a.kv_pool, chunk);
    // What the start takes. With `--on-demand-kv` that is less than it reserves, and both are said.
    let (needed, reserved) = (plan.committed(), plan.total());
    let reserve = memory::reserve(a.guard.memory_reserve, info.total);
    let detail = needs(&plan, slots, m.max_context, a.kv_pool, reserve, available);
    // The rule of thumb of this check: with less than this left beside the plan, it has something to say.
    let spare = reserve.max(memory::spare(info.total));
    let mut data = json!({
        "needed_bytes": needed, "available_bytes": available, "total_bytes": info.total, "slots": slots, "max_context": m.max_context,
        "weights_bytes": plan.weights, "slots_bytes": plan.slots, "checkpoints_bytes": plan.checkpoints,
        "ram_tier_bytes": plan.ram_tier, "ssd_cache_bytes": plan.ssd_cache, "scratch_bytes": plan.scratch, "vision_bytes": plan.vision, "reserve_bytes": reserve,
        "reserved_bytes": reserved, "committed_bytes": needed, "on_demand_kv": plan.on_demand > 0,
        "kv_on_demand_bytes": plan.on_demand, "kv_committed_bytes": 0, "kv_pool_positions": a.kv_pool,
        "overcommit_bytes": plan.overcommit(info.total, available, spare).map_or(0, |over| over.beyond),
    });
    let fitted = plan.fits(info.total, available, reserve);
    if fitted.is_ok() {
        if let Some((least, why)) = short_ram_tier(&m.arch.state_geometry(), plan.ram_tier) {
            data["minimum_bytes"] = least.into();
            return Check::new(NAME, Status::Fail(USAGE), why).advise(format!("--ram-tier must be at least {least} bytes, or 0 for none")).data(data);
        }
    }
    let fits = |slots: u32, context: u32, pool: u64| plan_in(m, a, slots, context, pool, chunk).total().saturating_add(spare) <= available;
    if fits(slots, m.max_context, a.kv_pool) {
        return Check::new(NAME, Status::Ok, detail).data(data);
    }
    let fewer = (1..slots).rev().find(|&n| fits(n, m.max_context, a.kv_pool));
    let shorter = (1..=m.max_context / 1024).rev().map(|k| k * 1024).find(|&c| c < m.max_context && fits(slots, c, a.kv_pool));
    let smaller_pool = (1..=a.kv_pool / 4096).rev().map(|k| k * 4096).find(|&n| n < a.kv_pool && fits(slots, m.max_context, n));
    let flag = if a.slots.is_some() { "--slots" } else { "--max-concurrency" };
    let smaller = [smaller_pool.map(|n| format!("--kv-pool {n}")), fewer.map(|n| format!("{flag} {n}")), shorter.map(|c| format!("--max-context {c}"))];
    let smaller = smaller.into_iter().flatten().collect::<Vec<_>>().join(" or ");
    let advice = match smaller.as_str() {
        "" => "stop what else uses the memory: another model server, for one (nvidia-smi lists it)".to_string(),
        flags => format!("{flags} would fit; or stop what else uses the memory (nvidia-smi lists other model servers)"),
    };
    let (status, detail) = match fitted {
        Err(f) => (Status::Fail(f.code), detail),
        Ok(()) if needed.saturating_add(reserve) > available => (Status::Warn, format!("{detail}: requests that find no memory for their state get 429")),
        // What the start takes fits with room to spare, and what it reserves does not.
        Ok(()) if plan.on_demand > 0 && needed.saturating_add(spare) <= available => {
            let room = plan.overcommit(info.total, available, spare).map_or(String::new(), |over| format!(" by {} ({})", size(over.beyond), over.room));
            (Status::Warn, format!("{detail}: overcommitted{room}; a request that finds no memory for its state fails alone, and the server goes on"))
        }
        Ok(()) => (Status::Warn, format!("{detail}: hardly anything is left")),
    };
    Check::new(NAME, status, detail).advise(advice).data(data)
}

/// Whether there are known answers for `--self-check`, what `serve` `found` of them, and whether they are this artifact's.
fn self_check(a: &ServeArgs, m: Option<&Model>, found: Result<Option<(PathBuf, KnownAnswers)>>) -> Check {
    const NAME: &str = "self_check";
    let found = match found {
        Ok(found) => found,
        Err(f) => {
            return Check::new(NAME, Status::Fail(f.code), f.message)
                .advise("record them again with --self-check-record, or leave them out with --self-check off")
        }
    };
    let Some(m) = m else {
        return Check::new(NAME, Status::Skipped, "there is no artifact to have known answers for");
    };
    if a.guard.self_check == SelfCheckArg::Off {
        return Check::new(NAME, Status::Skipped, "--self-check off: nobody would notice an engine that computes the wrong tokens");
    }
    let Some((path, known)) = found else {
        return Check::new(NAME, Status::Skipped, "there are no known answers: nobody would notice an engine that computes the wrong tokens")
            .advise("on a machine whose answers are right: sparkplug serve ARTIFACT.splug --self-check-record");
    };
    let uuid = sparkplug_format::checksum::hex(&m.store.artifact().header.uuid);
    let not_done = |why: String| {
        let status = if a.guard.self_check == SelfCheckArg::Auto { Status::Warn } else { Status::Fail(USAGE) };
        Check::new(NAME, status, format!("{}: {why}", path.display()))
    };
    let (check, known) = match known.meant_for(&uuid, &a.engine).map(|()| known.that_fit(m.arch.spec().vocab_size, m.max_context)) {
        Err(why) => (not_done(why).advise("record them again with the flags of `serve` and --self-check-record"), known),
        Ok(Err(why)) => (not_done(why).advise("raise --max-context, or record answers to other prompts with --self-check-record"), known),
        Ok(Ok(asked)) => (Check::new(NAME, Status::Ok, format!("{} prompts with known answers in {}", asked.prompts(), path.display())), asked),
    };
    check.data(json!({"path": path, "prompts": known.prompts()}))
}

/// Whether `--self-check-record` could have its file.
fn recording(a: &ServeArgs, artifact: &Path) -> Check {
    const NAME: &str = "self_check";
    match selfcheck::to_record(a, artifact) {
        Ok((path, prompts)) => Check::new(NAME, Status::Ok, format!("the answers to {} prompts can be recorded in {}", prompts.len(), path.display()))
            .data(json!({"path": path, "prompts": prompts.len()})),
        Err(f) => Check::new(NAME, Status::Fail(f.code), f.message)
            .advise("--self-check must name a file of known answers, or a new one that the user `serve` runs as can make"),
    }
}

/// Whether the flight recorder could have its file: `serve` creates it, or empties the one that is there.
/// Doctor does neither.
fn trace_out(a: &ServeArgs) -> Option<Check> {
    let path = a.engine.trace_out.as_deref()?;
    let check = match crate::serve::check_trace(a) {
        Ok(()) => Check::new("trace_out", Status::Ok, format!("{} can be written", path.display())),
        Err(f) => Check::new("trace_out", Status::Fail(f.code), f.message).advise(match f.code {
            IO => "--trace-out must name a file that the user `serve` runs as can create or write",
            _ => "--trace-out must name a file of its own: `serve` empties it at every start",
        }),
    };
    Some(check.data(json!({"path": path})))
}

/// Whether `--ssd-cache` could use its directory: one with its marker, an empty one, or one that it can
/// make, and with room on its drive. Doctor makes nothing and takes no lock, so it does not see that another
/// server has the cache open. The model has a say before the directory is looked at, as it has in `serve`.
fn ssd_cache(e: &EngineArgs, m: Option<&Model>) -> Option<Check> {
    const NAME: &str = "ssd_cache";
    let (dir, cfg) = e.ssd_cache.config()?;
    let mut data = json!({"path": dir});
    if let Some(geometry) = m.map(|m| m.arch.state_geometry()) {
        if geometry.recurrent_bytes == 0 {
            let check = Check::new(NAME, Status::Warn, "not used, this architecture has no GDP state");
            return Some(check.advise("leave --ssd-cache out: with this artifact, only --ram-tier keeps what the slots lose").data(data));
        }
        if let Some((least, why)) = short_ssd_budget(&geometry, cfg.budget_bytes) {
            data["minimum_bytes"] = least.into();
            let check = Check::new(NAME, Status::Fail(USAGE), why);
            return Some(check.advise(format!("--ssd-cache-budget must be at least {least} bytes")).data(data));
        }
    }
    let there = dir.ancestors().find(|p| p.exists()).unwrap_or(Path::new("."));
    let stranger = || {
        if !there.is_dir() {
            return Err(std::io::Error::from_raw_os_error(libc::ENOTDIR));
        }
        access(there, libc::W_OK | libc::X_OK)?;
        if there != dir {
            return Ok(None);
        }
        let names = std::fs::read_dir(dir)?.map(|e| Ok(e?.file_name())).collect::<std::io::Result<Vec<_>>>()?;
        let marked = names.iter().any(|n| n == sparkplug_ssd_cache::format::MARKER_FILE);
        Ok(names.into_iter().find(|n| !marked && n != "lost+found" && !n.as_bytes().starts_with(b"ns-")))
    };
    let shown = dir.display();
    let (free, least) = (OsVfs.free_bytes(there).unwrap_or(u64::MAX), cfg.min_free_bytes);
    let check = match stranger() {
        Ok(None) if free < least => {
            Check::new(NAME, Status::Warn, format!("{shown} can be used, but {} are free on its drive: nothing would be saved", size(free)))
                .advise(format!("make room: the SSD prefix cache leaves {} of the drive to others, and gives up what it has for that", size(least)))
        }
        Ok(None) => Check::new(NAME, Status::Ok, format!("{shown} can be used")),
        Ok(Some(name)) => Check::new(NAME, Status::Fail(IO), format!("{shown} holds {name:?} and is not an SSD prefix cache"))
            .advise("--ssd-cache must name an empty directory, one that it has used before, or a new one"),
        Err(e) => Check::new(NAME, Status::Fail(IO), format!("{shown}: {e}"))
            .advise("--ssd-cache must name a directory that the user `serve` runs as can make or write"),
    };
    Some(check.data(data))
}

/// Whether `serve` could listen: binds the address and lets it go.
fn port(host: &str, port: u16) -> Check {
    use std::io::ErrorKind::{AddrInUse, PermissionDenied};
    let address = if host.contains(':') { format!("[{host}]:{port}") } else { format!("{host}:{port}") };
    let data = json!({"host": host, "port": port});
    match TcpListener::bind((host, port)) {
        Ok(_) => Check::new("port", Status::Ok, format!("{address} is free")),
        Err(e) => {
            let advice = match e.kind() {
                AddrInUse => format!("another process listens there (ss -ltnp 'sport = :{port}' names it): stop it, or choose another --port"),
                PermissionDenied => "ports below 1024 are not for every user: choose a higher --port".into(),
                _ => "--host must be an address of this machine: 127.0.0.1, or 0.0.0.0 for all of them".into(),
            };
            Check::new("port", Status::Fail(IO), format!("{address}: {e}")).advise(advice)
        }
    }
    .data(data)
}

fn examine(machine: &Machine, a: &ServeArgs) -> Vec<Check> {
    let declared = a.artifact.as_deref().map(model::declared_arch);
    let (artifact, model) = artifact(a);
    let m = model.as_ref();
    // `serve` reads the known answers before the artifact, and finds out whose they are when it has that. If it is to
    // record them, their file is all that matters, and it listens nowhere.
    let (first, last) = match a.artifact.as_deref() {
        Some(path) if a.guard.self_check_record => (Some(recording(a, path)), None),
        path => {
            let found = path.map_or(Ok(None), |path| selfcheck::find(&a.guard.self_check, path));
            match (found.is_err(), self_check(a, m, found)) {
                (true, check) => (Some(check), None),
                (false, check) => (None, Some(check)),
            }
        }
    };
    let mut checks = Vec::from_iter(trace_out(a));
    checks.push(match a.guard.self_check_record {
        true => Check::new("port", Status::Skipped, "not needed: --self-check-record does not serve"),
        false => port(&a.host, a.port),
    });
    checks.extend(first);
    checks.extend([driver(machine, &a.engine, declared.as_ref()), artifact]);
    let seen = m.filter(|m| cache_is_visible(&m.path));
    if let Some(m) = m {
        checks.push(page_cache(seen.and_then(|m| cached(m.payload()).ok()), m.payload().len() as u64));
    } else {
        checks.push(Check::new("page_cache", Status::Skipped, "there is no artifact to look at"));
    }
    let sample = seen.map(|m| (m.path.as_path(), sample_huge_pages(m)));
    let in_place = m.map(|m| m.read_in_place(&a.engine));
    checks.push(huge_pages(machine, sample.map(|(path, (sampled, huge))| (path, sampled, huge)), in_place == Some(0)));
    let on_device = m.is_none_or(|m| model::choose_backend(&a.engine, m.id) != BackendChoice::Reference);
    checks.push(memlock(machine, a.engine.mlock, on_device, in_place));
    checks.push(memory(machine, a, m));
    checks.extend(ssd_cache(&a.engine, m));
    checks.extend(last);
    checks
}

/// The first check that fails, with its exit code.
fn verdict(checks: &[Check]) -> Option<(&Check, u8)> {
    checks.iter().find_map(|c| match c.status {
        Status::Fail(code) => Some((c, code)),
        _ => None,
    })
}

fn text(checks: &[Check]) -> String {
    let mut out = String::new();
    for c in checks {
        out += &format!("{:<8}{:<11} {}\n", c.status.name(), c.name, c.detail);
        if let Some(advice) = &c.advice {
            out += &format!("{:<19} → {advice}\n", "");
        }
    }
    out += &match verdict(checks) {
        Some((c, code)) => format!("serve would end with exit code {code}: {}\n", c.name),
        None if checks.iter().any(|c| c.name == "artifact" && c.status == Status::Skipped) => "nothing here stops serve; name the artifact to know\n".into(),
        None => "serve would start\n".into(),
    };
    out
}

fn to_json(checks: &[Check]) -> Value {
    let code = verdict(checks).map_or(OK, |(_, code)| code);
    let checks: Vec<Value> =
        checks.iter().map(|c| json!({"check": c.name, "status": c.status.name(), "detail": c.detail, "advice": c.advice, "data": c.data})).collect();
    json!({"ok": code == OK, "exit_code": code, "version": env!("CARGO_PKG_VERSION"), "git_sha": env!("SPARKPLUG_GIT_SHA"), "checks": checks})
}

/// What a bundle says. The exit code is about the file: a server that failed is no failure to read about it.
pub fn bundle(path: &Path, as_json: bool) -> Result<u8> {
    let fail = |code, e: &dyn std::fmt::Display| Fail::new(code, format!("{}: {e}", path.display()));
    let file = std::fs::File::open(path).map_err(|e| fail(IO, &e))?;
    let bundle = sparkplug_diag::read(file).map_err(|e| match e {
        sparkplug_diag::ReadError::Io(e) => fail(IO, &e),
        e => fail(INVALID_ARTIFACT, &e),
    })?;
    let report = sparkplug_diag::Report::of(&bundle);
    let out = if as_json { format!("{}\n", report.to_json()) } else { report.to_string() };
    print(out)?;
    Ok(OK)
}

pub fn run(a: DoctorArgs) -> Result<u8> {
    // Flags that do not go together end `serve` before anything else does.
    crate::serve::server_config(&a.serve).validate().map_err(Fail::usage)?;
    crate::wire::dashboard::check(&a.serve)?;
    let checks = examine(&Machine::this(), &a.serve);
    let out = if a.json { format!("{}\n", to_json(&checks)) } else { text(&checks) };
    match (print(out), verdict(&checks)) {
        (Ok(()), verdict) => Ok(verdict.map_or(OK, |(_, code)| code)),
        // What `serve` would end with is still worth its exit code.
        (Err(unsaid), Some((_, code))) => {
            unsaid.say();
            Ok(code)
        }
        (Err(unsaid), None) => Err(unsaid),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;
    use sparkplug_core::engine::{Engine, EngineConfig, EngineParts, HeadConfig};
    use sparkplug_core::testing::SharedBackend;
    use sparkplug_core::{HostStatePool, PoolConfig};
    use sparkplug_format::fixture;

    use crate::fail::OUT_OF_MEMORY;
    use crate::wire::drafter::KPolicyArg;

    fn serve(flags: &[&str]) -> ServeArgs {
        match crate::cli::Cli::try_parse_from([&["sparkplug", "serve"], flags].concat()).unwrap().command {
            crate::cli::Command::Serve(a) => a,
            other => panic!("{other:?}"),
        }
    }

    const GIB: u64 = 1 << 30;

    /// A Spark that has everything, of which a test then takes something away.
    fn spark(dir: &Path) -> Machine {
        for (path, text) in [
            (
                "proc/driver/nvidia/version",
                "NVRM version: NVIDIA UNIX Open Kernel Module for aarch64  580.95.05  Release Build  (dvs)\nGCC version:  gcc version 13.3.0\n",
            ),
            ("proc/meminfo", "MemTotal:       134217728 kB\nMemFree:  1 kB\nMemAvailable:   125829120 kB\n"),
            ("proc/self/status", "Name:\tsparkplug\nCapEff:\t0000000000000000\n"),
            ("sys/kernel/mm/transparent_hugepage/enabled", "always [madvise] never\n"),
            ("dev/nvidiactl", ""),
            ("dev/nvidia0", ""),
            ("dev/nvidia-uvm", ""),
        ] {
            let path = dir.join(path);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, text).unwrap();
        }
        Machine { root: dir.into(), memlock: None, cuda: true }
    }

    /// The tiny artifact in `dir`, opened as `flags` say.
    fn tiny(dir: &Path, flags: &[&str]) -> (ServeArgs, Model) {
        let path = dir.join("tiny.splug");
        if !path.exists() {
            let (_, made) = fixture::build_artifact(&dir.join("checkpoint"), 7, sparkplug_core::ids::RecipeId::W25_INT4_MXFP8).unwrap();
            std::fs::copy(made.output, &path).unwrap();
        }
        let a = serve(&[&[path.to_str().unwrap()], flags].concat());
        let m = Model::open(&path, &a).unwrap();
        (a, m)
    }

    /// Every finding comes with one line of advice, and nothing else does.
    fn advised(c: &Check) -> &str {
        let finding = matches!(c.status, Status::Warn | Status::Fail(_));
        assert!(!finding || c.advice.is_some(), "{c:?}");
        assert!(c.status != Status::Ok || c.advice.is_none(), "{c:?}");
        assert!(!c.detail.contains('\n') && !c.advice.as_deref().unwrap_or("").contains('\n'), "{c:?}");
        c.advice.as_deref().unwrap_or("")
    }

    #[test]
    fn the_native_window_needs_a_pool_and_only_grows_tables_and_scores() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("native.splug");
        let mut params: Value = serde_json::from_str(&fixture::params_json()).unwrap();
        params["max_position_embeddings"] = json!(1_048_576);
        let bytes = fixture::wide::artifact(&params, sparkplug_core::RecipeId::W25_INT4_MXFP8, 7).unwrap();
        std::fs::write(&path, bytes).unwrap();
        let plan = |flags: &[&str], expected| {
            let a = serve(&[&[path.to_str().unwrap()], flags].concat());
            let m = Model::open(&path, &a).unwrap();
            assert_eq!(m.max_context, expected, "{flags:?}");
            plan_in(&m, &a, 8, m.max_context, a.kv_pool, memory::DEMAND_CHUNK)
        };
        assert_eq!(plan(&[], 131_072), plan(&["--max-context", "131072", "--kv-pool", "0"], 131_072));
        plan(&["--kv-pool", "2097152"], 131_072);
        plan(&["--max-context", "1048576"], 524_288);
        plan(&["--max-context", "1048576", "--kv-pool", "524289"], 524_544);
        plan(&["--max-context", "524415", "--kv-pool", "2097152"], 524_352);
        let half = plan(&["--max-context", "524288", "--kv-pool", "2097152"], 524_288);
        let full = plan(&["--max-context", "1048576", "--kv-pool", "2097152"], 1_048_576);
        assert_eq!(plan(&["--max-context", "1048640", "--kv-pool", "2097152"], 1_048_576), full);
        assert_eq!(full, Plan { slots: half.slots + 65_536, scratch: half.scratch + (512 << 20), ..half });
    }

    /// The plan against the allocations of the real pool and the real engine, to the byte: whoever
    /// changes what they allocate finds out here that doctor has to follow.
    #[test]
    fn the_plan_is_what_the_pool_and_the_engine_allocate() {
        let dir = tempfile::tempdir().unwrap();
        for flags in [
            &["--max-context", "4096"][..],
            &["--max-context", "64", "--max-concurrency", "1", "--checkpoint-budget", "0"],
            &["--max-context", "1000", "--slots", "3", "--step-batch", "2", "--max-prefill-rows", "100", "--checkpoint-budget", "1MiB"],
            &["--max-concurrency", "16", "--checkpoint-budget", "64MiB"],
            &["--mtp-k", "7", "--max-context", "1024"],
            &["--ram-tier", "8MiB", "--max-context", "1024"],
            &["--kv-pool", "2000", "--max-context", "4096"],
            &["--kv-pool", "8192", "--ram-tier", "8MiB", "--slots", "3", "--checkpoint-budget", "0"],
            &["--host-drafter", "hybrid", "--host-drafts", "4", "--max-context", "1024"],
            &["--mtp-k", "7", "--max-context", "1024", "--max-concurrency", "16", "--step-batch", "8", "--max-prefill-rows", "64"],
        ] {
            let (a, m) = tiny(dir.path(), flags);
            let slots = a.slots.unwrap_or(a.max_concurrency);
            let plan = plan_in(&m, &a, slots, m.max_context, a.kv_pool, memory::DEMAND_CHUNK);
            let (arch, router, _, max_context) = model::architecture(&m.store, &a.engine, a.kv_pool).unwrap();
            let shared = SharedBackend::new();
            let mut backend: Box<dyn sparkplug_core::Backend> = Box::new(shared.clone());
            let pool = PoolConfig { slots, capacity_tokens: max_context as u64, checkpoint_budget: a.checkpoint_budget, turn_keep: a.turn_keep };
            let pool = match kv_pool(a.kv_pool, &a.engine, arch.as_ref()).unwrap() {
                Some(shared) => HostStatePool::shared(arch.state_geometry(), pool, shared, backend.as_mut()).unwrap(),
                None => HostStatePool::new(arch.state_geometry(), pool, backend.as_mut()).unwrap(),
            };
            let allocated = || shared.0.lock().unwrap().mem().allocated_bytes();
            assert_eq!(allocated(), plan.slots + plan.checkpoints, "the pool, {flags:?}");
            let pool = pool.with_ram_tier(a.engine.ram_tier, backend.as_mut()).unwrap();
            // The budget also counts the token ids of its frames, and a part of a frame is none.
            let tier = allocated() - (plan.slots + plan.checkpoints);
            assert!((plan.ram_tier / 10 * 9..=plan.ram_tier).contains(&tier), "the RAM tier, {tier} bytes, {flags:?}");
            let mut cfg = EngineConfig {
                max_context,
                max_prefill_rows: a.max_prefill_rows,
                max_concurrency: a.max_concurrency,
                step_batch: a.engine.step_batch,
                head: HeadConfig { draft_screen: false, ..Default::default() },
                router,
                ..Default::default()
            };
            a.engine.drafts.configure(&mut cfg, KPolicyArg::Auto);
            let engine = Engine::open(cfg, EngineParts { arch, weights: Arc::new(m.store), backend, pool: Box::new(pool) }).unwrap();
            assert_eq!(allocated() - tier, plan.total() - plan.weights - plan.ram_tier, "the pool and the engine, {flags:?}");
            drop(engine);
        }
    }

    /// The buffers of the SSD prefix cache are the host's: no backend allocates them, so the test above says nothing of
    /// them. `sparkplug-ssd-cache` holds their size against an open cache.
    #[test]
    fn the_plan_has_the_buffers_of_the_ssd_cache() {
        let dir = tempfile::tempdir().unwrap();
        let cache = dir.path().join("cache");
        let plan = |flags: &[&str]| {
            let (a, m) = tiny(dir.path(), flags);
            plan_in(&m, &a, 8, m.max_context, a.kv_pool, memory::DEMAND_CHUNK)
        };
        let (without, with) = (plan(&[]), plan(&["--ssd-cache", cache.to_str().unwrap()]));
        assert_eq!((without.ssd_cache, Plan { ssd_cache: 0, ..with }), (0, without), "and nothing else of the plan changes");
        // Three chunks to write and two buffers to read into, of 32 MiB each, 8 MiB of staging and 4 MiB of fingerprints.
        assert_eq!((size(with.ssd_cache), with.total()), ("172.0 MiB".into(), without.total() + with.ssd_cache));
        let said = needs(&with, 8, 4096, 0, 0, GIB);
        assert!(said.contains(", buffers of the SSD cache 172.0 MiB, scratch "), "{said}");
        assert!(!needs(&without, 8, 4096, 0, 0, GIB).contains("SSD"));
    }

    /// With `--on-demand-kv` the check names what is reserved and what the start takes, and holds the start to the
    /// latter alone.
    #[test]
    fn memory_on_demand_is_named_as_reserved_and_as_taken() {
        let whole = Plan {
            weights: 30 * GIB,
            slots: 25 * GIB,
            on_demand: 0,
            checkpoints: 4 * GIB,
            ram_tier: 0,
            ssd_cache: 0,
            scratch: GIB,
            vision: 0,
            comes_with_use: false,
        };
        assert_eq!(
            needs(&whole, 8, 131_072, 0, 2 * GIB, 100 * GIB),
            "60.00 GiB needed (weights 30.00 GiB, 8 slots of 131072 tokens 25.00 GiB, checkpoints 4.00 GiB, scratch 1.00 GiB) and 2.00 GiB to stay free, \
             100.00 GiB available"
        );
        assert_eq!(
            needs(&Plan { on_demand: 24 * GIB, ..whole }, 8, 131_072, 0, 2 * GIB, 100 * GIB),
            "36.00 GiB needed at the start and 60.00 GiB reserved (weights 30.00 GiB, 8 slots of 131072 tokens 25.00 GiB reserved and 1.00 GiB \
             committed: 24.00 GiB of KV come on demand, of which the start takes 0 B, checkpoints 4.00 GiB, scratch 1.00 GiB) and 2.00 GiB to stay free, \
             100.00 GiB available"
        );

        // The tiny model, whose ranges are all under 2 MiB, on a device with chunks of 4 KiB.
        let dir = tempfile::tempdir().unwrap();
        let machine = spark(dir.path());
        let with = |available: u64| {
            let text = format!("MemTotal: 20480 kB\nMemAvailable: {} kB\n", available >> 10);
            std::fs::write(dir.path().join("proc/meminfo"), text).unwrap();
        };
        let on = |flags: &[&str]| {
            let sizes = ["--max-concurrency", "4", "--max-prefill-rows", "64", "--checkpoint-budget", "1MiB", "--memory-reserve", "64KiB"];
            let (a, m) = tiny(dir.path(), &[&sizes[..], flags].concat());
            (memory_in(&machine, &a, Some(&m), 4 << 10), memory(&machine, &a, Some(&m)))
        };
        let bytes = |c: &Check, key: &str| c.data[key].as_u64().unwrap_or_else(|| panic!("no {key} in {c:?}"));
        with(1 << 30);
        let (off, off_at_2_mib) = on(&["--backend", "cuda"]);
        assert_eq!((&off.detail, &off.data), (&off_at_2_mib.detail, &off_at_2_mib.data), "without the option a chunk is nothing");
        let reserved = bytes(&off, "needed_bytes");
        assert_eq!((bytes(&off, "reserved_bytes"), bytes(&off, "committed_bytes"), bytes(&off, "kv_on_demand_bytes")), (reserved, reserved, 0));
        assert_eq!((off.data["on_demand_kv"].as_bool(), bytes(&off, "overcommit_bytes"), off.status), (Some(false), 0, Status::Ok));
        assert!(!off.detail.contains("reserved"), "{off:?}");

        let (c, at_2_mib) = on(&["--backend", "cuda", "--on-demand-kv"]);
        // A range under a chunk is allocated whole: at 2 MiB that is all of this model's, and nothing comes on demand.
        assert_eq!(
            (bytes(&at_2_mib, "kv_on_demand_bytes"), bytes(&at_2_mib, "committed_bytes"), at_2_mib.data["on_demand_kv"].as_bool()),
            (0, reserved, Some(false))
        );
        let late = bytes(&c, "kv_on_demand_bytes");
        assert!(late > 0 && late < bytes(&c, "slots_bytes"), "the rings are no KV: {c:?}");
        assert_eq!((bytes(&c, "reserved_bytes"), bytes(&c, "committed_bytes"), bytes(&c, "needed_bytes")), (reserved, reserved - late, reserved - late));
        assert_eq!(
            (c.data["on_demand_kv"].as_bool(), bytes(&c, "kv_committed_bytes"), bytes(&c, "overcommit_bytes"), c.status),
            (Some(true), 0, 0, Status::Ok)
        );
        for said in
            [size(reserved) + " reserved", size(reserved - late) + " needed at the start", size(late) + " of KV come on demand, of which the start takes 0 B"]
        {
            assert!(c.detail.contains(&said), "{said}: {c:?}");
        }
        // The CPU oracle has no such memory, whatever the flag says.
        let (reference, _) = on(&["--backend", "reference", "--on-demand-kv"]);
        assert_eq!((bytes(&reference, "kv_on_demand_bytes"), reference.data["on_demand_kv"].as_bool()), (0, Some(false)));

        // What the start takes fits and what it reserves does not: the same flags fail without the option.
        let spare = memory::spare(20 << 20);
        assert_eq!(spare, 1 << 20);
        // The kernel counts in kB.
        let available = (reserved - late + spare + late / 2) >> 10 << 10;
        with(available);
        assert_eq!(on(&["--backend", "cuda"]).0.status, Status::Fail(OUT_OF_MEMORY));
        let (c, _) = on(&["--backend", "cuda", "--on-demand-kv"]);
        assert_eq!(c.status, Status::Warn, "{c:?}");
        assert!(c.detail.contains(": overcommitted by ") && c.detail.contains("fails alone"), "{c:?}");
        assert_eq!(bytes(&c, "overcommit_bytes"), reserved + spare - available);
        assert!(!advised(&c).is_empty());
        // And what it takes has to be there.
        with(reserved - late);
        assert_eq!(on(&["--backend", "cuda", "--on-demand-kv"]).0.status, Status::Fail(OUT_OF_MEMORY));
    }

    /// Whatever is available: the settings doctor names fit, and nothing larger does.
    #[test]
    fn what_doctor_advises_fits() {
        let dir = tempfile::tempdir().unwrap();
        let machine = spark(dir.path());
        let with = |available: u64| {
            let text = format!("MemTotal: 20480 kB\nMemAvailable: {} kB\n", available >> 10);
            std::fs::write(dir.path().join("proc/meminfo"), text).unwrap();
        };
        // Few prefill rows and few checkpoints, so that the slots are what the tiny model needs memory for.
        let on = |backend: &str, concurrency: u32, context: u32| {
            let (concurrency, context) = (concurrency.to_string(), context.to_string());
            let sizes = ["--max-concurrency", &concurrency, "--max-context", &context, "--max-prefill-rows", "64", "--checkpoint-budget", "1MiB"];
            let (a, m) = tiny(dir.path(), &[&sizes[..], &["--backend", backend, "--memory-reserve", "64KiB"]].concat());
            memory(&machine, &a, Some(&m))
        };
        let check = |concurrency, context| on("cuda", concurrency, context);
        let needed = check(16, 4096).data["needed_bytes"].as_u64().unwrap();
        with(2 * needed);
        assert_eq!((check(16, 4096).status, advised(&check(16, 4096))), (Status::Ok, ""));
        with(needed + (65 << 10));
        assert_eq!(check(16, 4096).status, Status::Warn, "it fits, and leaves next to nothing to anyone else");
        with(needed + (63 << 10));
        assert_eq!(check(16, 4096).status, Status::Fail(OUT_OF_MEMORY), "it would take of what has to stay free");
        let c = on("reference", 16, 4096);
        assert!(c.status == Status::Warn && c.detail.contains("429"), "there the start takes nothing: {c:?}");
        with(63 << 10);
        assert_eq!(on("reference", 16, 4096).status, Status::Fail(OUT_OF_MEMORY), "but the machine has less than is to stay free");
        let mut named = (0, 0);
        for twentieths in 1..20 {
            with(needed * twentieths / 20);
            let c = check(16, 4096);
            assert_eq!(c.status, Status::Fail(OUT_OF_MEMORY), "{c:?}");
            let value = |flag: &str| advised(&c).split_once(flag).map(|(_, rest)| rest.trim_start().split([' ', ';']).next().unwrap().parse::<u32>().unwrap());
            if let Some(n) = value("--max-concurrency") {
                assert_eq!((check(n, 4096).status, check(n + 1, 4096).status == Status::Ok), (Status::Ok, false), "{c:?}");
                named.0 += 1;
            }
            if let Some(n) = value("--max-context") {
                assert_eq!((check(16, n).status, check(16, n + 1024).status == Status::Ok), (Status::Ok, false), "{c:?}");
                named.1 += 1;
            }
        }
        assert!(named.0 > 3 && named.1 > 3, "{named:?}");
    }

    #[test]
    fn the_driver_is_needed_by_what_runs_on_the_gpu() {
        let dir = tempfile::tempdir().unwrap();
        let mut machine = spark(dir.path());
        let (nano, tiny) = (Some(ArchId::NEMOCHONK_NANO), Some(ArchId::TINY_FIXTURE));
        let check =
            |machine: &Machine, flags: &[&str], id: Option<ArchId>| driver(machine, &serve(&[&["m.splug"], flags].concat()).engine, id.map(Ok).as_ref());
        let unreadable = driver(&machine, &serve(&["m.splug"]).engine, Some(&Err(Fail::new(IO, "no such file"))));
        assert_eq!(unreadable.status, Status::Skipped);
        assert_eq!(check(&machine, &[], tiny).status, Status::Skipped);
        assert_eq!(check(&machine, &["--backend", "reference"], None).status, Status::Skipped);
        assert_eq!(check(&machine, &["--backend", "reference"], nano).status, Status::Warn, "seconds per token");
        for (id, kernels) in [(ArchId::DENSE_GQA, "K15"), (ArchId::QWEN4_MOE, "K17")] {
            let c = check(&machine, &[], Some(id));
            assert!(c.status == Status::Warn && advised(&c).contains(kernels), "auto is the reference backend: {c:?}");
            let c = check(&machine, &["--backend", "cuda"], Some(id));
            assert!(c.status == Status::Fail(4) && c.detail.contains(kernels) && advised(&c).contains("--backend"), "{c:?}");
        }
        let c = check(&machine, &["--residency", "registered"], tiny);
        assert!(c.status == Status::Fail(4) && c.detail.contains("Registered") && advised(&c).contains("--residency"), "{c:?}");
        let shadow = |tier: &str| check(&machine, &["--backend", "shadow", "--residency", tier], tiny);
        for tier in ["device", "pinned", "hybrid", "pageable"] {
            let c = shadow(tier);
            assert!(c.status == Status::Fail(USAGE) && c.detail.contains("shadow needs") && advised(&c).contains("--residency"), "{tier}: {c:?}");
        }
        assert!(["registered", "auto"].iter().all(|tier| !shadow(tier).detail.contains("shadow needs")));
        let vision = |tier: &str| check(&machine, &["--backend", "shadow", "--vision", "--residency", tier], tiny);
        assert_eq!(vision("device").status, Status::Fail(USAGE));
        let c = vision("registered");
        assert!(c.status == Status::Fail(DEVICE_UNSUPPORTED) && c.detail.contains("no image encoder") && advised(&c).contains("--vision"), "{c:?}");
        // The files are all there. What CUDA says of them is another matter: this test has none.
        let c = check(&machine, &[], nano);
        assert!(c.detail.starts_with("NVIDIA driver 580.95.05"), "{c:?}");
        if !sparkplug_cuda::compiled_with_cuda() {
            assert!(c.status == Status::Fail(4) && c.detail.contains("CUDA does not start"), "{c:?}");
        }
        std::fs::remove_file(dir.path().join("dev/nvidia-uvm")).unwrap();
        let c = check(&machine, &[], nano);
        assert!(c.status == Status::Fail(4) && c.detail.contains("/dev/nvidia-uvm is missing") && advised(&c).contains("nvidia-modprobe"), "{c:?}");
        std::fs::remove_file(dir.path().join("proc/driver/nvidia/version")).unwrap();
        let c = check(&machine, &["--backend", "cuda"], tiny);
        assert!(c.status == Status::Fail(4) && c.detail == "no NVIDIA driver is loaded" && advised(&c).contains("nvidia-smi"), "{c:?}");
        machine.cuda = false;
        let c = check(&machine, &[], None);
        assert!(c.status == Status::Fail(4) && c.detail.contains("no CUDA backend") && advised(&c).contains("--features cuda"), "{c:?}");
    }

    #[test]
    fn the_memlock_limit_is_held_against_what_the_tier_reads_in_place() {
        let dir = tempfile::tempdir().unwrap();
        let mut machine = spark(dir.path());
        let mut check = |limit: Option<u64>, flags: &[&str]| {
            machine.memlock = limit;
            let (a, m) = tiny(dir.path(), flags);
            let on_device = model::choose_backend(&a.engine, m.id) != BackendChoice::Reference;
            let c = memlock(&machine, a.engine.mlock, on_device, Some(m.read_in_place(&a.engine)));
            advised(&c);
            (c.status, c.data["wanted_bytes"].as_u64().unwrap())
        };
        let (cuda, small) = (["--backend", "cuda"], Some(8 << 10));
        let all = check(None, &["--mlock", "on"]).1;
        assert!(all > 100 << 10, "the reference backend reads every section where it is mapped: {all}");
        assert_eq!(check(small, &[]), (Status::Ok, 0), "auto leaves the CPU oracle's mapping alone");
        assert_eq!(check(small, &["--mlock", "on"]), (Status::Fail(6), all));
        assert_eq!(check(Some(all), &["--mlock", "on"]), (Status::Ok, all));
        assert_eq!(check(small, &cuda), (Status::Ok, 0), "auto is the device tier: it reads a copy");
        for tier in ["registered", "pageable"] {
            assert_eq!(check(small, &[&cuda[..], &["--residency", tier]].concat()), (Status::Warn, all));
            assert_eq!(check(small, &[&cuda[..], &["--residency", tier, "--mlock", "off"]].concat()), (Status::Ok, 0));
        }
        let (status, cold) = check(small, &[&cuda[..], &["--residency", "hybrid", "--mlock", "on"]].concat());
        assert!(status == Status::Fail(6) && 0 < cold && cold < all, "the hot sections are copied: {cold} of {all}");
        // CAP_IPC_LOCK: the limit does not bind.
        std::fs::write(dir.path().join("proc/self/status"), "CapEff:\t0000000000004000\n").unwrap();
        assert_eq!(check(small, &["--mlock", "on"]), (Status::Ok, all));
    }

    #[test]
    fn huge_pages_and_the_page_cache() {
        let dir = tempfile::tempdir().unwrap();
        let machine = spark(dir.path());
        let file = Path::new("/models/m.splug");
        let set = |text: &str| std::fs::write(dir.path().join("sys/kernel/mm/transparent_hugepage/enabled"), text).unwrap();
        assert_eq!(huge_pages(&machine, None, false).status, Status::Ok);
        assert_eq!(huge_pages(&machine, Some((file, 0, 0)), false).status, Status::Ok, "nothing is cached");
        assert_eq!(huge_pages(&machine, Some((file, 100, 99)), false).status, Status::Ok);
        assert_eq!(huge_pages(&machine, Some((file, 100, 3)), true).status, Status::Ok, "the pages are copied");
        let c = huge_pages(&machine, Some((file, 100, 3)), false);
        assert!(c.status == Status::Warn && c.detail.contains("3 %") && advised(&c).contains("dd if=/models/m.splug"), "{c:?}");
        set("[always] madvise never\n");
        assert_eq!(huge_pages(&machine, None, false).status, Status::Ok);
        set("always madvise [never]\n");
        let c = huge_pages(&machine, Some((file, 100, 0)), false);
        assert!(c.status == Status::Warn && advised(&c).contains("echo madvise"), "{c:?}");

        assert_eq!(page_cache(Some(1000), 1000).status, Status::Ok);
        assert_eq!(page_cache(Some(995), 1000).status, Status::Ok);
        let c = page_cache(Some(12 * GIB), 30 * GIB);
        assert!(c.status == Status::Warn && c.detail.starts_with("12.00 GiB of the 30.00 GiB") && advised(&c).contains("small pages"), "{c:?}");
        assert_eq!(page_cache(None, 1000).status, Status::Skipped);
    }

    /// The bytes `mincore` counts, on a file that was just written and on one whose cache was dropped.
    #[test]
    fn cached_counts_the_pages_in_the_page_cache() {
        let dir = tempfile::tempdir().unwrap();
        let (_, m) = tiny(dir.path(), &[]);
        assert!(cache_is_visible(&m.path));
        assert_eq!(cached(m.payload()).unwrap(), m.payload().len() as u64, "written a moment ago");
        assert_eq!(cached(&m.payload()[..5000]).unwrap(), 5000, "not more than was asked about");
    }

    #[test]
    fn a_port_that_is_taken_fails() {
        let taken = TcpListener::bind("127.0.0.1:0").unwrap();
        let n = taken.local_addr().unwrap().port();
        let c = port("127.0.0.1", n);
        assert!(c.status == Status::Fail(IO) && advised(&c).contains(&format!("sport = :{n}")), "{c:?}");
        drop(taken);
        assert_eq!(port("127.0.0.1", n).status, Status::Ok);
        let c = port("203.0.113.7", 0);
        assert!(c.status == Status::Fail(IO) && advised(&c).contains("--host"), "{c:?}");
    }

    #[test]
    fn the_first_failure_gives_the_exit_code() {
        let ok = || Check::new("artifact", Status::Ok, "fine");
        let fail = |name, code| Check::new(name, Status::Fail(code), "broken").advise("mend it");
        let checks = [ok(), Check::new("huge_pages", Status::Warn, "slow").advise("faster"), fail("memory", 5), fail("port", 6)];
        let j = to_json(&checks);
        assert_eq!((&j["ok"], &j["exit_code"], j["checks"].as_array().unwrap().len()), (&json!(false), &json!(5), 4));
        assert_eq!(j["checks"][3], json!({"check": "port", "status": "fail", "detail": "broken", "advice": "mend it", "data": {}}));
        let t = text(&checks);
        assert!(t.contains("warn    huge_pages  slow\n                    → faster\n"), "{t}");
        assert!(t.ends_with("serve would end with exit code 5: memory\n"), "{t}");
        assert_eq!(to_json(&checks[..2])["ok"], true);
        assert!(text(&checks[..2]).ends_with("serve would start\n"));
    }
}
