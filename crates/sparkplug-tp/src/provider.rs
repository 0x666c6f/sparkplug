//! Finding `libibverbs` and `libnccl` at run time, and what the engine may do with what is
//! found (ADR-009 "Decision details: providers").
//!
//! Nothing here links against either library. The probe loads them, checks that the functions
//! the data plane needs are exported, and asks rdma-core for its device list; it opens no
//! device, creates no CUDA context and sends nothing.
//!
//! A probe says what is installed, not what is fast. [`plan`] therefore never chooses NCCL's
//! GPU-initiated networking by itself: that takes a measurement of both data planes on the pair
//! ([`plan_measured`]), and none exists.
use crate::dl::Library;
use std::ffi::{c_char, c_int, c_void, CStr};
use std::path::Path;
use std::time::Duration;

/// Names tried for rdma-core's verbs library.
pub const VERBS_SONAMES: [&str; 2] = ["libibverbs.so.1", "libibverbs.so"];
/// Names tried for NCCL.
pub const NCCL_SONAMES: [&str; 2] = ["libnccl.so.2", "libnccl.so"];

/// Exported functions the RDMA WRITE data plane needs. `ibv_post_send` and `ibv_poll_cq` are
/// not in the list: rdma-core defines them inline, through the function table of the context.
pub const VERBS_SYMBOLS: [&str; 15] = [
    "ibv_get_device_list",
    "ibv_free_device_list",
    "ibv_get_device_name",
    "ibv_open_device",
    "ibv_close_device",
    "ibv_alloc_pd",
    "ibv_dealloc_pd",
    "ibv_reg_mr",
    "ibv_dereg_mr",
    "ibv_create_cq",
    "ibv_destroy_cq",
    "ibv_create_qp",
    "ibv_destroy_qp",
    "ibv_modify_qp",
    "ibv_query_gid",
];
/// Functions the data plane loads besides those of [`VERBS_SYMBOLS`], to look at an adapter before it
/// uses it. It refuses a library that lacks one, so the probe must not call that library complete.
pub(crate) const VERBS_QUERIES: [&str; 3] = ["ibv_get_device_guid", "ibv_query_device", "ibv_query_port"];
/// Registration of device memory by dma-buf, the route to GPU memory without a peer-memory module.
pub const VERBS_DMABUF_SYMBOL: &str = "ibv_reg_dmabuf_mr";
/// Host-side NCCL functions of the bootstrap and of the window registration the device API builds on.
pub const NCCL_SYMBOLS: [&str; 5] = ["ncclGetVersion", "ncclCommInitRank", "ncclCommDestroy", "ncclCommAbort", "ncclAllReduce"];
/// Present from the release that introduced the device API.
pub const NCCL_WINDOW_SYMBOL: &str = "ncclCommWindowRegister";
/// First NCCL release whose documentation lists GPU-initiated networking.
pub const NCCL_GIN_MIN: (u32, u32, u32) = (2, 28, 7);

/// PCI vendor id of Mellanox (NVIDIA networking).
pub const MELLANOX_PCI_VENDOR: u32 = 0x15b3;
/// PCI device id, and verbs `vendor_part_id`, of ConnectX-7 (4129).
pub const CONNECTX7: u32 = 0x1021;
/// Where the kernel lists RDMA devices.
const SYSFS_INFINIBAND: &str = "/sys/class/infiniband";

/// State of one provider.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Provider<T> {
    /// The library is not installed; the loader's message.
    Missing(String),
    /// The library is installed but lacks functions of the list.
    Incomplete {
        library: String,
        missing: Vec<String>,
    },
    Ready(T),
}

/// One RDMA device, as far as it can be told without opening it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RdmaDevice {
    /// As `ibv_devices` prints it (`rocep1s0f0`, …).
    pub name: String,
    /// PCI vendor and device id, from sysfs; `None` for a device without hardware (Soft-RoCE).
    pub pci: Option<(u32, u32)>,
}

impl RdmaDevice {
    fn under(sysfs: &Path, name: String) -> RdmaDevice {
        let id = |file: &str| {
            let text = std::fs::read_to_string(sysfs.join(&name).join("device").join(file)).ok()?;
            u32::from_str_radix(text.trim().trim_start_matches("0x"), 16).ok()
        };
        let pci = id("vendor").zip(id("device"));
        RdmaDevice { name, pci }
    }

    pub fn is_connectx7(&self) -> bool {
        self.pci == Some((MELLANOX_PCI_VENDOR, CONNECTX7))
    }
}

/// What rdma-core reports.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerbsInfo {
    pub library: String,
    pub devices: Vec<RdmaDevice>,
    /// Whether `ibv_reg_dmabuf_mr` is exported.
    pub dmabuf_mr: bool,
}

/// What NCCL reports.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NcclInfo {
    pub library: String,
    pub version: (u32, u32, u32),
    /// Whether the window registration of the device API is exported.
    pub window_api: bool,
}

/// The result of a probe.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Probe {
    pub verbs: Provider<VerbsInfo>,
    pub nccl: Provider<NcclInfo>,
}

/// `NCCL_VERSION_CODE` to `(major, minor, patch)`: `major · 10000 + minor · 100 + patch` (22809 is 2.28.9).
pub const fn nccl_version(code: u32) -> (u32, u32, u32) {
    (code / 10_000, code / 100 % 100, code % 100)
}

fn load(names: &[&str], symbols: &[&[&str]]) -> Result<Library, Provider<std::convert::Infallible>> {
    let library = Library::open(names).map_err(|e| Provider::Missing(e.to_string()))?;
    let missing: Vec<String> = symbols.concat().into_iter().filter(|s| !library.has(s)).map(str::to_string).collect();
    if missing.is_empty() {
        Ok(library)
    } else {
        Err(Provider::Incomplete { library: library.name().to_string(), missing })
    }
}

fn widen<T>(p: Provider<std::convert::Infallible>) -> Provider<T> {
    match p {
        Provider::Missing(m) => Provider::Missing(m),
        Provider::Incomplete { library, missing } => Provider::Incomplete { library, missing },
        Provider::Ready(never) => match never {},
    }
}

fn probe_verbs(names: &[&str]) -> Provider<VerbsInfo> {
    let library = match load(names, &[&VERBS_SYMBOLS, &VERBS_QUERIES]) {
        Ok(library) => library,
        Err(state) => return widen(state),
    };
    type GetDeviceList = unsafe extern "C" fn(*mut c_int) -> *mut *mut c_void;
    type FreeDeviceList = unsafe extern "C" fn(*mut *mut c_void);
    type GetDeviceName = unsafe extern "C" fn(*mut c_void) -> *const c_char;
    let mut devices = Vec::new();
    // SAFETY: the three symbols exist (checked by `load`) and have these signatures in every
    // rdma-core release (`verbs.h`: `struct ibv_device **ibv_get_device_list(int *)`,
    // `void ibv_free_device_list(struct ibv_device **)`, `const char *ibv_get_device_name(struct ibv_device *)`).
    // The list is NULL-terminated, holds `count` entries, and is freed once, after the names were copied.
    unsafe {
        let (Ok(get), Ok(free), Ok(name)) = (
            library.function::<GetDeviceList>("ibv_get_device_list"),
            library.function::<FreeDeviceList>("ibv_free_device_list"),
            library.function::<GetDeviceName>("ibv_get_device_name"),
        ) else {
            return Provider::Incomplete { library: library.name().to_string(), missing: vec!["ibv_get_device_list".into()] };
        };
        let mut count: c_int = 0;
        let list = get(&mut count);
        if !list.is_null() {
            for i in 0..count.max(0) as usize {
                let device = *list.add(i);
                if device.is_null() {
                    break;
                }
                let text = name(device);
                if !text.is_null() {
                    devices.push(RdmaDevice::under(Path::new(SYSFS_INFINIBAND), CStr::from_ptr(text).to_string_lossy().into_owned()));
                }
            }
            free(list);
        }
    }
    Provider::Ready(VerbsInfo { library: library.name().to_string(), devices, dmabuf_mr: library.has(VERBS_DMABUF_SYMBOL) })
}

fn probe_nccl(names: &[&str]) -> Provider<NcclInfo> {
    let library = match load(names, &[&NCCL_SYMBOLS]) {
        Ok(library) => library,
        Err(state) => return widen(state),
    };
    type GetVersion = unsafe extern "C" fn(*mut c_int) -> c_int;
    let mut code: c_int = 0;
    // SAFETY: `ncclResult_t ncclGetVersion(int *version)` (nccl.h); it writes one int and
    // touches neither a device nor a communicator.
    let status = unsafe {
        match library.function::<GetVersion>("ncclGetVersion") {
            Ok(get_version) => get_version(&mut code),
            Err(_) => -1,
        }
    };
    if status != 0 || code <= 0 {
        return Provider::Incomplete { library: library.name().to_string(), missing: vec!["ncclGetVersion (call failed)".into()] };
    }
    Provider::Ready(NcclInfo { library: library.name().to_string(), version: nccl_version(code as u32), window_api: library.has(NCCL_WINDOW_SYMBOL) })
}

/// Probes the providers under the given library names.
pub fn probe_with(verbs_names: &[&str], nccl_names: &[&str]) -> Probe {
    Probe { verbs: probe_verbs(verbs_names), nccl: probe_nccl(nccl_names) }
}

/// Probes the providers of this machine.
pub fn probe() -> Probe {
    probe_with(&VERBS_SONAMES, &NCCL_SONAMES)
}

/// Who rings the doorbell of the network adapter.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DataPlane {
    /// A device thread, through NCCL's GPU-initiated networking. Planned only on a measurement
    /// ([`plan_measured`]); the path itself is not written.
    GpuInitiated,
    /// A pinned host thread that posts the RDMA WRITE when a device kernel raises a flag: ADR-009's
    /// default, and what `verbs::Posting::Proxy` is.
    CpuProxy,
}

/// The same exchange timed through each data plane, on the pair of machines that is planned for and
/// by whoever starts the ranks. It is the evidence ADR-009 asks for before the device may ring the
/// doorbell: "only if `libnccl` ≥ 2.28.7 is found and measures faster".
///
/// Nothing produces one today. No link between two Sparks has been measured, and NCCL's path is not
/// written, so there is no second time to take: every plan of this crate is the proxy. The one
/// published pair, 16.7 µs against 18.0 µs per ping-pong round trip, is of H100s over InfiniBand
/// `[PUBLISHED: arXiv 2511.15076]` and says nothing of a GB10 with a ConnectX-7.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DataPlaneTimes {
    /// Through the host proxy.
    pub cpu_proxy: Duration,
    /// With the device ringing the doorbell.
    pub gpu_initiated: Duration,
}

/// Whether this NCCL has GPU-initiated networking at all: the first release that documents it or a
/// later one, with the window registration its device API builds on. Necessary for
/// [`DataPlane::GpuInitiated`], and not enough.
pub fn offers_gpu_initiated(nccl: &Provider<NcclInfo>) -> bool {
    matches!(nccl, Provider::Ready(n) if n.version >= NCCL_GIN_MIN && n.window_api)
}

/// Why the engine runs on one rank.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Tp1Reason {
    /// One rank was asked for.
    Requested,
    /// More than two ranks were asked for; two Sparks is the whole design.
    UnsupportedWorld(usize),
    VerbsMissing(String),
    VerbsIncomplete(Vec<String>),
    /// rdma-core is there and lists no device: no cable, no module, or the port is not enumerated.
    NoRdmaDevice,
    /// rdma-core lists only these: other adapters, or Soft-RoCE, for which the link model of
    /// ADR-009 does not hold.
    NoConnectX7(Vec<String>),
}

/// What the engine does.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Plan {
    Tp1(Tp1Reason),
    /// Over these ConnectX-7 devices, by name.
    Tp2 {
        devices: Vec<String>,
        data_plane: DataPlane,
    },
}

/// Decides between TP = 1 and TP = 2 from a probe. TP = 2 needs a ConnectX-7; other RDMA devices
/// beside one are left alone. The data plane is the host proxy, whatever NCCL the probe found: a
/// library that offers GPU-initiated networking has not thereby been measured
/// ([`plan_measured`]).
pub fn plan(requested_ranks: usize, probe: &Probe) -> Plan {
    plan_measured(requested_ranks, probe, None)
}

/// [`plan`] with the measurement that alone can change the data plane. The device rings the
/// doorbell if NCCL offers it ([`offers_gpu_initiated`]) *and* `measured` has it strictly faster
/// than the proxy; without a measurement, at equal times, or with an NCCL that cannot do it, the
/// proxy stays. The comparison is ADR-009's "measures faster" and nothing more: no margin is
/// applied, because no measurement exists from which one could be taken. Whoever measures decides
/// what its two times are of, the same for both.
pub fn plan_measured(requested_ranks: usize, probe: &Probe, measured: Option<DataPlaneTimes>) -> Plan {
    if requested_ranks <= 1 {
        return Plan::Tp1(Tp1Reason::Requested);
    }
    if requested_ranks != 2 {
        return Plan::Tp1(Tp1Reason::UnsupportedWorld(requested_ranks));
    }
    let verbs = match &probe.verbs {
        Provider::Missing(detail) => return Plan::Tp1(Tp1Reason::VerbsMissing(detail.clone())),
        Provider::Incomplete { missing, .. } => return Plan::Tp1(Tp1Reason::VerbsIncomplete(missing.clone())),
        Provider::Ready(info) => info,
    };
    if verbs.devices.is_empty() {
        return Plan::Tp1(Tp1Reason::NoRdmaDevice);
    }
    let names = |devices: &mut dyn Iterator<Item = &RdmaDevice>| devices.map(|d| d.name.clone()).collect::<Vec<_>>();
    let devices = names(&mut verbs.devices.iter().filter(|d| d.is_connectx7()));
    if devices.is_empty() {
        return Plan::Tp1(Tp1Reason::NoConnectX7(names(&mut verbs.devices.iter())));
    }
    let faster = measured.is_some_and(|times| times.gpu_initiated < times.cpu_proxy);
    let gpu_initiated = offers_gpu_initiated(&probe.nccl) && faster;
    Plan::Tp2 { devices, data_plane: if gpu_initiated { DataPlane::GpuInitiated } else { DataPlane::CpuProxy } }
}

#[cfg(test)]
mod tests {
    use super::*;

    const CX7: Option<(u32, u32)> = Some((MELLANOX_PCI_VENDOR, CONNECTX7));

    fn with_devices(devices: &[(&str, Option<(u32, u32)>)]) -> Provider<VerbsInfo> {
        let devices = devices.iter().map(|&(name, pci)| RdmaDevice { name: name.into(), pci }).collect();
        Provider::Ready(VerbsInfo { library: "libibverbs.so.1".into(), devices, dmabuf_mr: true })
    }

    /// A machine whose RDMA devices are ConnectX-7 ports.
    fn verbs(devices: &[&str]) -> Provider<VerbsInfo> {
        with_devices(&devices.iter().map(|&name| (name, CX7)).collect::<Vec<_>>())
    }

    fn nccl(version: (u32, u32, u32), window_api: bool) -> Provider<NcclInfo> {
        Provider::Ready(NcclInfo { library: "libnccl.so.2".into(), version, window_api })
    }

    #[test]
    fn version_codes_decode() {
        assert_eq!(nccl_version(22_809), (2, 28, 9));
        assert_eq!(nccl_version(22_903), (2, 29, 3));
        assert_eq!(nccl_version(23_206), (2, 32, 6));
    }

    #[test]
    fn every_missing_piece_falls_back_to_one_rank() {
        let missing = Probe { verbs: Provider::Missing("not found".into()), nccl: Provider::Missing("not found".into()) };
        assert_eq!(plan(2, &missing), Plan::Tp1(Tp1Reason::VerbsMissing("not found".into())));
        let incomplete =
            Probe { verbs: Provider::Incomplete { library: "libibverbs.so.1".into(), missing: vec!["ibv_reg_mr".into()] }, nccl: nccl((2, 32, 6), true) };
        assert_eq!(plan(2, &incomplete), Plan::Tp1(Tp1Reason::VerbsIncomplete(vec!["ibv_reg_mr".into()])));
        // Spark A on 2026-12-21: rdma-core installed, no device listed, no NCCL.
        let spark_a = Probe { verbs: verbs(&[]), nccl: Provider::Missing("libnccl.so.2: cannot open shared object file".into()) };
        assert_eq!(plan(2, &spark_a), Plan::Tp1(Tp1Reason::NoRdmaDevice));
        let ready = Probe { verbs: verbs(&["rocep1s0f0", "roceP2p1s0f0"]), nccl: nccl((2, 32, 6), true) };
        assert_eq!(plan(1, &ready), Plan::Tp1(Tp1Reason::Requested));
        assert_eq!(plan(3, &ready), Plan::Tp1(Tp1Reason::UnsupportedWorld(3)));
    }

    #[test]
    fn only_a_connectx7_is_planned_for() {
        let with = |devices: &[(&str, Option<(u32, u32)>)]| plan(2, &Probe { verbs: with_devices(devices), nccl: Provider::Missing("not found".into()) });
        let (cx6, broadcom, soft) = (Some((MELLANOX_PCI_VENDOR, 0x101d)), Some((0x14e4, 0x1021)), None);
        assert_eq!(
            with(&[("rocep2s0", cx6), ("bnxt_re0", broadcom), ("rxe0", soft)]),
            Plan::Tp1(Tp1Reason::NoConnectX7(vec!["rocep2s0".into(), "bnxt_re0".into(), "rxe0".into()]))
        );
        assert_eq!(
            with(&[("rxe0", soft), ("rocep1s0f0", CX7), ("rocep2s0", cx6)]),
            Plan::Tp2 { devices: vec!["rocep1s0f0".into()], data_plane: DataPlane::CpuProxy }
        );
    }

    #[test]
    fn the_pci_id_of_a_device_comes_from_sysfs() {
        let root = std::env::temp_dir().join(format!("sparkplug-tp-provider-{}", std::process::id()));
        let port = root.join("rocep1s0f0").join("device");
        std::fs::create_dir_all(&port).unwrap();
        std::fs::create_dir_all(root.join("rxe0")).unwrap();
        std::fs::write(port.join("vendor"), "0x15b3\n").unwrap();
        std::fs::write(port.join("device"), "0x1021\n").unwrap();
        let (hardware, soft) = (RdmaDevice::under(&root, "rocep1s0f0".into()), RdmaDevice::under(&root, "rxe0".into()));
        std::fs::remove_dir_all(&root).unwrap();
        assert!(hardware.is_connectx7() && hardware.pci == CX7, "{hardware:?}");
        assert_eq!(soft, RdmaDevice { name: "rxe0".into(), pci: None });
    }

    /// ADR-009: the host proxy is the default, and the device rings the doorbell "only if `libnccl` ≥ 2.28.7
    /// is found and measures faster". Found was enough.
    #[test]
    fn the_data_plane_is_the_proxy_unless_the_other_was_measured_faster() {
        let devices = ["rocep1s0f0", "roceP2p1s0f0"];
        let tp2 = |data_plane| Plan::Tp2 { devices: devices.iter().map(|d| (*d).to_string()).collect(), data_plane };
        let with = |n: Provider<NcclInfo>| plan(2, &Probe { verbs: verbs(&devices), nccl: n });
        for found in
            [nccl((2, 32, 6), true), nccl((2, 28, 7), true), nccl((2, 28, 3), true), nccl((2, 32, 6), false), Provider::Missing("not installed".into())]
        {
            assert_eq!(with(found.clone()), tp2(DataPlane::CpuProxy), "{found:?}: found or not, nothing was measured");
        }
        let us = Duration::from_micros;
        let measured = |n: Provider<NcclInfo>, cpu_proxy, gpu_initiated| {
            plan_measured(2, &Probe { verbs: verbs(&devices), nccl: n }, Some(DataPlaneTimes { cpu_proxy: us(cpu_proxy), gpu_initiated: us(gpu_initiated) }))
        };
        // Faster by any amount, and only faster: the times are whatever was measured, these are not.
        assert_eq!(measured(nccl((2, 32, 6), true), 20, 19), tp2(DataPlane::GpuInitiated));
        assert_eq!(measured(nccl((2, 28, 7), true), 20, 19), tp2(DataPlane::GpuInitiated), "the first release with GPU-initiated networking");
        assert_eq!(measured(nccl((2, 32, 6), true), 20, 20), tp2(DataPlane::CpuProxy), "as fast is not faster");
        assert_eq!(measured(nccl((2, 32, 6), true), 19, 20), tp2(DataPlane::CpuProxy));
        // A measurement cannot give a library what it does not have.
        assert_eq!(measured(nccl((2, 28, 3), true), 20, 1), tp2(DataPlane::CpuProxy), "older than the first release with GPU-initiated networking");
        assert_eq!(measured(nccl((2, 32, 6), false), 20, 1), tp2(DataPlane::CpuProxy), "no window registration");
        assert_eq!(measured(Provider::Missing("not installed".into()), 20, 1), tp2(DataPlane::CpuProxy), "NCCL is optional");
        assert!(offers_gpu_initiated(&nccl((2, 28, 7), true)) && !offers_gpu_initiated(&nccl((2, 28, 6), true)));
        // Nor a second rank its link.
        let spark_a = Probe { verbs: verbs(&[]), nccl: nccl((2, 32, 6), true) };
        let faster = Some(DataPlaneTimes { cpu_proxy: us(20), gpu_initiated: us(1) });
        assert_eq!(plan_measured(2, &spark_a, faster), Plan::Tp1(Tp1Reason::NoRdmaDevice));
        assert_eq!(plan_measured(1, &Probe { verbs: verbs(&devices), nccl: nccl((2, 32, 6), true) }, faster), Plan::Tp1(Tp1Reason::Requested));
    }

    #[test]
    fn libraries_that_do_not_exist_are_missing_not_fatal() {
        let p = probe_with(&["libsparkplug-no-verbs.so.1"], &["libsparkplug-no-nccl.so.2"]);
        assert!(matches!(p.verbs, Provider::Missing(_)) && matches!(p.nccl, Provider::Missing(_)));
        assert!(matches!(plan(2, &p), Plan::Tp1(Tp1Reason::VerbsMissing(_))));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn a_library_without_the_functions_is_incomplete() {
        // The C library stands in for an rdma-core that lacks every verb.
        let p = probe_with(&["libc.so.6"], &["libc.so.6"]);
        match p.verbs {
            Provider::Incomplete { missing, .. } => assert_eq!(missing, [&VERBS_SYMBOLS[..], &VERBS_QUERIES].concat()),
            other => panic!("unexpected {other:?}"),
        }
        assert!(matches!(p.nccl, Provider::Incomplete { .. }));
    }
}
