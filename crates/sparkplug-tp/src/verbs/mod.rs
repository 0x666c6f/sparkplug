//! libibverbs through `dlopen` (feature `rdma`, off by default), and the RDMA WRITE data plane of
//! ADR-009 on top of it:
//!
//! - [`ffi`]: mirrors of `<infiniband/verbs.h>`;
//! - this module: the functions, resolved at run time, and the discovery of what a machine offers
//!   the data plane, in the manner of `ibv_devinfo -v` — the PCIe functions of Mellanox adapters,
//!   the verbs devices, their attributes, ports and GIDs;
//! - [`window`]: the registered memory of a rank and what a message looks like in it;
//! - [`rail`]: one adapter port with its reliable queue pair;
//! - [`transport`]: [`RdmaTransport`], the [`crate::Transport`] over one or more rails;
//! - [`mock`]: a verbs provider inside the process. Spark A shows no adapter, so it is what the
//!   data plane has run on so far (docs/V2_RDMA_TRANSPORT.md).
//!
//! Like [`crate::provider`], nothing here links against the library: [`Verbs::load`] opens it
//! with [`crate::dl::Library`] and resolves every function by name, so a build with the feature
//! still runs, and plans TP = 1, on a machine without rdma-core; `tests/no_link_dependency.rs`
//! holds with the feature on. Unlike the provider probe, [`discover`] opens each device to query
//! it (read-only: no protection domain, no memory registration, nothing sent).
pub mod ffi;
pub mod mock;
pub mod rail;
pub mod transport;
pub mod window;

pub use rail::{Persistence, RailEnd, RailSpec};
pub use transport::{Mailbox, Posting, RdmaOptions, RdmaTransport};

use crate::dl::{DlError, Library};
use crate::provider::VERBS_SONAMES;
pub use crate::provider::{CONNECTX7, MELLANOX_PCI_VENDOR};
use std::ffi::{c_char, c_int, CStr};
use std::fmt;
use std::path::{Path, PathBuf};

/// The vendor id a Mellanox device reports to verbs: its IEEE OUI.
pub const MELLANOX_OUI: u32 = 0x02c9;

/// The adapter family of a Mellanox PCI device id (`vendor_part_id` in verbs)
/// `[PUBLISHED: pci.ids, vendor 15b3]`.
pub fn model(device_id: u32) -> Option<&'static str> {
    Some(match device_id {
        0x1013 => "ConnectX-4",
        0x1015 => "ConnectX-4 Lx",
        0x1017 => "ConnectX-5",
        0x1019 => "ConnectX-5 Ex",
        0x101b => "ConnectX-6",
        0x101d => "ConnectX-6 Dx",
        0x101f => "ConnectX-6 Lx",
        CONNECTX7 => "ConnectX-7",
        0x1023 => "ConnectX-8",
        0x101e => "ConnectX virtual function",
        0xa2d6 => "BlueField-2",
        0xa2dc => "BlueField-3",
        _ => return None,
    })
}

/// The functions of libibverbs, resolved at run time, or those of a stand-in ([`mock::verbs`]).
pub struct Verbs {
    /// Keeps the name; the library itself is never closed. `None` for a stand-in.
    library: Option<Library>,
    pub get_device_list: ffi::GetDeviceList,
    pub free_device_list: ffi::FreeDeviceList,
    pub get_device_name: ffi::GetDeviceName,
    pub get_device_guid: ffi::GetDeviceGuid,
    pub open_device: ffi::OpenDevice,
    pub close_device: ffi::CloseDevice,
    pub query_device: ffi::QueryDevice,
    pub query_port: ffi::QueryPort,
    pub query_gid: ffi::QueryGid,
    pub alloc_pd: ffi::AllocPd,
    pub dealloc_pd: ffi::DeallocPd,
    pub reg_mr: ffi::RegMr,
    pub dereg_mr: ffi::DeregMr,
    pub create_cq: ffi::CreateCq,
    pub destroy_cq: ffi::DestroyCq,
    pub create_qp: ffi::CreateQp,
    pub destroy_qp: ffi::DestroyQp,
    pub modify_qp: ffi::ModifyQp,
}

impl fmt::Debug for Verbs {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Verbs({})", self.library())
    }
}

impl Verbs {
    /// rdma-core under its usual names ([`VERBS_SONAMES`]).
    pub fn load() -> Result<Verbs, DlError> {
        Self::load_from(&VERBS_SONAMES)
    }

    /// The first of `names` that loads; every function must be exported.
    pub fn load_from(names: &[&str]) -> Result<Verbs, DlError> {
        let library = Library::open(names)?;
        // SAFETY: each type in `ffi` is the `extern "C"` signature `verbs.h` declares for the
        // exported symbol of the same name (`QueryPort` over the prefix-compatible full struct,
        // see `ffi::ibv_port_attr`).
        unsafe {
            Ok(Verbs {
                get_device_list: library.function("ibv_get_device_list")?,
                free_device_list: library.function("ibv_free_device_list")?,
                get_device_name: library.function("ibv_get_device_name")?,
                get_device_guid: library.function("ibv_get_device_guid")?,
                open_device: library.function("ibv_open_device")?,
                close_device: library.function("ibv_close_device")?,
                query_device: library.function("ibv_query_device")?,
                query_port: library.function("ibv_query_port")?,
                query_gid: library.function("ibv_query_gid")?,
                alloc_pd: library.function("ibv_alloc_pd")?,
                dealloc_pd: library.function("ibv_dealloc_pd")?,
                reg_mr: library.function("ibv_reg_mr")?,
                dereg_mr: library.function("ibv_dereg_mr")?,
                create_cq: library.function("ibv_create_cq")?,
                destroy_cq: library.function("ibv_destroy_cq")?,
                create_qp: library.function("ibv_create_qp")?,
                destroy_qp: library.function("ibv_destroy_qp")?,
                modify_qp: library.function("ibv_modify_qp")?,
                library: Some(library),
            })
        }
    }

    /// The name the library was loaded under.
    pub fn library(&self) -> &str {
        self.library.as_ref().map_or("mock", Library::name)
    }

    /// Runs `each` on every device while the device list is held.
    fn for_each_device(&self, mut each: impl FnMut(*mut ffi::ibv_device)) -> Result<(), String> {
        let mut count: c_int = 0;
        // SAFETY: `ibv_get_device_list(int *)` writes the count and returns a NULL-terminated
        // array, or NULL with errno set.
        let list = unsafe { (self.get_device_list)(&mut count) };
        if list.is_null() {
            return Err(format!("ibv_get_device_list: {}", std::io::Error::last_os_error()));
        }
        for i in 0..count.max(0) as usize {
            // SAFETY: the array holds `count` entries before its NULL terminator.
            let device = unsafe { *list.add(i) };
            if device.is_null() {
                break;
            }
            each(device);
        }
        // SAFETY: the list came from `ibv_get_device_list` and is freed once; no device pointer
        // is used after this.
        unsafe { (self.free_device_list)(list) };
        Ok(())
    }

    fn name(&self, device: *mut ffi::ibv_device) -> String {
        // SAFETY: `device` is an entry of the live device list; the name is NUL-terminated and
        // owned by the list, copied before the list is freed.
        unsafe {
            let name = (self.get_device_name)(device);
            if name.is_null() {
                String::new()
            } else {
                CStr::from_ptr(name).to_string_lossy().into_owned()
            }
        }
    }

    /// Every verbs device with its attributes and ports. A device that cannot be opened or
    /// queried is listed with the error.
    pub fn devices(&self) -> Result<Vec<DeviceInfo>, String> {
        let mut devices = Vec::new();
        self.for_each_device(|device| devices.push(self.describe(device)))?;
        Ok(devices)
    }

    /// Runs `with` on the device called `name`, on the first if several are; the error names those that
    /// are there.
    fn with_device<R>(&self, name: &str, with: impl Fn(*mut ffi::ibv_device) -> R) -> Result<R, String> {
        let (mut found, mut names) = (None, Vec::new());
        self.for_each_device(|device| {
            let this = self.name(device);
            if this == name && found.is_none() {
                found = Some(with(device));
            }
            names.push(this);
        })?;
        found.ok_or_else(|| {
            let there = if names.is_empty() { "none".to_string() } else { names.join(", ") };
            format!("no verbs device is called {name:?}; this machine has: {there}")
        })
    }

    /// The device called `name` with its attributes and ports; no other device is opened.
    pub fn device(&self, name: &str) -> Result<DeviceInfo, String> {
        self.with_device(name, |device| self.describe(device))
    }

    /// Opens the device called `name`. The context is not null.
    pub(crate) fn open(&self, name: &str) -> Result<*mut ffi::ibv_context, String> {
        self.with_device(name, |device| self.open_context(device))?
    }

    /// `errno` is read here, right after the call: whatever comes next, the release of the device
    /// list to begin with, may change it.
    fn open_context(&self, device: *mut ffi::ibv_device) -> Result<*mut ffi::ibv_context, String> {
        // SAFETY: the callers pass an entry of the live list; an open context does not need the list.
        let context = unsafe { (self.open_device)(device) };
        if context.is_null() {
            return Err(format!("ibv_open_device: {}", std::io::Error::last_os_error()));
        }
        Ok(context)
    }

    fn describe(&self, device: *mut ffi::ibv_device) -> DeviceInfo {
        // SAFETY: `device` is an entry of the live device list.
        let (guid, node_type, transport_type, ibdev_path) =
            unsafe { (u64::from_be((self.get_device_guid)(device)), (*device).node_type, (*device).transport_type, chars(&(*device).ibdev_path)) };
        let mut info = DeviceInfo {
            name: self.name(device),
            node_guid: guid,
            node_type,
            transport_type,
            ibdev_path: PathBuf::from(ibdev_path),
            board_id: None,
            attr: None,
            ports: Vec::new(),
            error: None,
        };
        info.board_id = std::fs::read_to_string(info.ibdev_path.join("board_id")).ok().map(|s| s.trim().to_string());
        // Closed below on every path.
        let context = match self.open_context(device) {
            Ok(context) => context,
            Err(e) => {
                info.error = Some(e);
                return info;
            }
        };
        // SAFETY: an all-zero `ibv_device_attr` is valid plain data, and the call fills it.
        let mut attr: ffi::ibv_device_attr = unsafe { std::mem::zeroed() };
        // SAFETY: `context` is open and `attr` is writable.
        if let Err(e) = check("ibv_query_device", unsafe { (self.query_device)(context, &mut attr) }) {
            info.error = Some(e);
        } else {
            for port in 1..=attr.phys_port_cnt {
                info.ports.push(self.port(context, port, &info.ibdev_path));
            }
            info.attr = Some(DeviceAttr::from(&attr));
        }
        // SAFETY: `context` came from `ibv_open_device` and is closed once.
        unsafe { (self.close_device)(context) };
        info
    }

    fn port(&self, context: *mut ffi::ibv_context, port: u8, ibdev_path: &Path) -> PortInfo {
        let mut attr = ffi::ibv_port_attr::default();
        // SAFETY: `context` is open; `attr` is a zeroed full struct, larger than the prefix the
        // exported function fills.
        let queried = check("ibv_query_port", unsafe { (self.query_port)(context, port, &mut attr) });
        let mut info = PortInfo { port, attr, gids: Vec::new(), error: queried.err() };
        if info.error.is_some() {
            return info;
        }
        let sysfs = ibdev_path.join("ports").join(port.to_string()).join("gid_attrs");
        for index in 0..attr.gid_tbl_len.clamp(0, 256) {
            let mut gid = ffi::ibv_gid { raw: [0; 16] };
            // SAFETY: `context` is open and `gid` is writable.
            if unsafe { (self.query_gid)(context, port, index, &mut gid) } != 0 {
                continue;
            }
            // SAFETY: every bit pattern of the union is a valid `[u8; 16]`.
            let raw = unsafe { gid.raw };
            if raw == [0; 16] {
                continue;
            }
            let attr_file =
                |dir: &str| std::fs::read_to_string(sysfs.join(dir).join(index.to_string())).ok().map(|s| s.trim().to_string()).filter(|s| !s.is_empty());
            info.gids.push(GidInfo { index: index as u32, gid: raw, kind: attr_file("types"), netdev: attr_file("ndevs") });
        }
        info
    }
}

/// What an int-returning verb says: 0, or an errno value.
fn check(what: &str, status: c_int) -> Result<(), String> {
    match status {
        0 => Ok(()),
        // Some providers return −1 and set `errno`.
        s if s < 0 => Err(format!("{what}: {}", std::io::Error::last_os_error())),
        s => Err(format!("{what}: {}", std::io::Error::from_raw_os_error(s))),
    }
}

/// A NUL-terminated `char` array of a verbs struct as text. `c_char` is `u8` on aarch64 and `i8`
/// on x86-64: the byte conversion compiles to nothing on both.
fn chars(field: &[c_char]) -> String {
    let bytes: Vec<u8> = field.iter().take_while(|&&c| c != 0).map(|&c| u8::from_ne_bytes(c.to_ne_bytes())).collect();
    String::from_utf8_lossy(&bytes).into_owned()
}

/// The device attributes `ibv_devinfo -v` prints that matter here.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceAttr {
    pub fw_ver: String,
    pub sys_image_guid: u64,
    pub vendor_id: u32,
    pub vendor_part_id: u32,
    pub hw_ver: u32,
    pub phys_port_cnt: u8,
    pub max_mr_size: u64,
    pub max_qp: i32,
    pub max_qp_wr: i32,
    pub max_sge: i32,
    pub max_cq: i32,
    pub max_cqe: i32,
    pub max_mr: i32,
    pub max_pd: i32,
    pub max_qp_rd_atom: i32,
    pub atomic_cap: i32,
}

impl From<&ffi::ibv_device_attr> for DeviceAttr {
    fn from(a: &ffi::ibv_device_attr) -> Self {
        DeviceAttr {
            fw_ver: chars(&a.fw_ver),
            sys_image_guid: u64::from_be(a.sys_image_guid),
            vendor_id: a.vendor_id,
            vendor_part_id: a.vendor_part_id,
            hw_ver: a.hw_ver,
            phys_port_cnt: a.phys_port_cnt,
            max_mr_size: a.max_mr_size,
            max_qp: a.max_qp,
            max_qp_wr: a.max_qp_wr,
            max_sge: a.max_sge,
            max_cq: a.max_cq,
            max_cqe: a.max_cqe,
            max_mr: a.max_mr,
            max_pd: a.max_pd,
            max_qp_rd_atom: a.max_qp_rd_atom,
            atomic_cap: a.atomic_cap,
        }
    }
}

/// One verbs device.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceInfo {
    /// `hca_id` in `ibv_devinfo`: `rocep1s0f0` and the like.
    pub name: String,
    pub node_guid: u64,
    pub node_type: c_int,
    pub transport_type: c_int,
    pub ibdev_path: PathBuf,
    pub board_id: Option<String>,
    /// `None` if the device could not be opened or queried (see `error`).
    pub attr: Option<DeviceAttr>,
    pub ports: Vec<PortInfo>,
    pub error: Option<String>,
}

impl DeviceInfo {
    /// The adapter family, from `vendor_part_id`, for Mellanox devices.
    pub fn model(&self) -> Option<&'static str> {
        self.attr.as_ref().filter(|a| a.vendor_id == MELLANOX_OUI).and_then(|a| model(a.vendor_part_id))
    }

    pub fn is_connectx7(&self) -> bool {
        self.attr.as_ref().is_some_and(|a| a.vendor_id == MELLANOX_OUI && a.vendor_part_id == CONNECTX7)
    }
}

/// One port of a device.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PortInfo {
    /// From 1.
    pub port: u8,
    pub attr: ffi::ibv_port_attr,
    /// The non-zero entries of the GID table.
    pub gids: Vec<GidInfo>,
    pub error: Option<String>,
}

impl PortInfo {
    /// The GID a RoCE queue pair of this port should use: a RoCE v2 entry, with an IPv4 address if
    /// there is one, else with a routable IPv6 address, else link-local.
    pub fn roce_v2_gid(&self) -> Option<&GidInfo> {
        let preference = |g: &GidInfo| {
            let ip = std::net::Ipv6Addr::from(g.gid);
            let link_local = ip.segments()[0] & 0xffc0 == 0xfe80;
            (ip.to_ipv4_mapped().is_none(), link_local, g.index)
        };
        self.gids.iter().filter(|g| g.kind.as_deref() == Some("RoCE v2")).min_by_key(|g| preference(g))
    }

    /// The port's data rate in Gb/s, from the encoded width and lane speed as `ibv_devinfo`
    /// decodes them; `None` for codes it does not know. On RoCE the driver derives both from the
    /// Ethernet link.
    pub fn rate_gbit_s(&self) -> Option<f64> {
        let lanes = match self.attr.active_width {
            1 => 1.0,
            2 => 4.0,
            4 => 8.0,
            8 => 12.0,
            16 => 2.0,
            _ => return None,
        };
        let lane = match self.attr.active_speed {
            1 => 2.5,
            2 => 5.0,
            4 | 8 => 10.0,
            16 => 14.0,
            32 => 25.0,
            64 => 50.0,
            128 => 100.0,
            _ => return None,
        };
        Some(lanes * lane)
    }
}

/// One GID table entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GidInfo {
    pub index: u32,
    pub gid: [u8; 16],
    /// `IB/RoCE v1` or `RoCE v2`, from sysfs.
    pub kind: Option<String>,
    /// The network device of a RoCE GID, from sysfs.
    pub netdev: Option<String>,
}

impl fmt::Display for GidInfo {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "GID[{:3}]: {}", self.index, std::net::Ipv6Addr::from(self.gid))?;
        if let Some(kind) = &self.kind {
            write!(f, ", {kind}")?;
        }
        if let Some(netdev) = &self.netdev {
            write!(f, ", {netdev}")?;
        }
        Ok(())
    }
}

/// A PCIe function of a Mellanox adapter, from sysfs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PciFunction {
    /// `0000:01:00.0` and the like.
    pub address: String,
    pub device_id: u32,
    pub driver: Option<String>,
    pub numa_node: Option<i32>,
    /// `32.0 GT/s PCIe` and the like.
    pub link_speed: Option<String>,
    pub link_width: Option<u32>,
    pub max_link_speed: Option<String>,
    pub max_link_width: Option<u32>,
    /// Network devices of the function (`enp1s0f0np0`).
    pub netdevs: Vec<String>,
    /// Verbs devices of the function (`rocep1s0f0`).
    pub rdma_devices: Vec<String>,
}

impl PciFunction {
    pub fn model(&self) -> Option<&'static str> {
        model(self.device_id)
    }

    /// The line rate of the negotiated link in Gb/s: transfers per second × lanes × the
    /// encoding (8b/10b below 8 GT/s, 128b/130b from there). TLP and DLLP overheads come on top:
    /// a payload stream sees less.
    pub fn link_gbit_s(&self) -> Option<f64> {
        let gt_s: f64 = self.link_speed.as_deref()?.split_whitespace().next()?.parse().ok()?;
        let encoding = if gt_s >= 8.0 { 128.0 / 130.0 } else { 0.8 };
        Some(gt_s * f64::from(self.link_width?) * encoding)
    }
}

fn read_trimmed(path: &Path) -> Option<String> {
    std::fs::read_to_string(path).ok().map(|s| s.trim().to_string()).filter(|s| !s.is_empty())
}

fn read_hex(path: &Path) -> Option<u32> {
    u32::from_str_radix(read_trimmed(path)?.trim_start_matches("0x"), 16).ok()
}

fn names_in(dir: &Path) -> Vec<String> {
    let mut names: Vec<String> =
        std::fs::read_dir(dir).map(|d| d.filter_map(|e| e.ok()).map(|e| e.file_name().to_string_lossy().into_owned()).collect()).unwrap_or_default();
    names.sort();
    names
}

/// The Mellanox functions among the PCI devices under `root` (`/sys/bus/pci/devices`).
pub fn pci_functions_under(root: &Path) -> Vec<PciFunction> {
    let mut found: Vec<PciFunction> = names_in(root)
        .into_iter()
        .filter_map(|address| {
            let dir = root.join(&address);
            if read_hex(&dir.join("vendor"))? != MELLANOX_PCI_VENDOR {
                return None;
            }
            Some(PciFunction {
                device_id: read_hex(&dir.join("device")).unwrap_or(0),
                driver: std::fs::read_link(dir.join("driver")).ok().and_then(|p| p.file_name().map(|n| n.to_string_lossy().into_owned())),
                numa_node: read_trimmed(&dir.join("numa_node")).and_then(|s| s.parse().ok()),
                link_speed: read_trimmed(&dir.join("current_link_speed")),
                link_width: read_trimmed(&dir.join("current_link_width")).and_then(|s| s.parse().ok()),
                max_link_speed: read_trimmed(&dir.join("max_link_speed")),
                max_link_width: read_trimmed(&dir.join("max_link_width")).and_then(|s| s.parse().ok()),
                netdevs: names_in(&dir.join("net")),
                rdma_devices: names_in(&dir.join("infiniband")),
                address,
            })
        })
        .collect();
    found.sort_by(|a, b| a.address.cmp(&b.address));
    found
}

/// What a machine offers to the RDMA data plane.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Discovery {
    pub pci: Vec<PciFunction>,
    /// The library loaded, or why none could be.
    pub library: Result<String, String>,
    /// The verbs devices, or why they could not be listed.
    pub devices: Result<Vec<DeviceInfo>, String>,
}

impl Discovery {
    /// The ConnectX-7 devices the data plane could use: one per rail.
    pub fn connectx7(&self) -> Vec<&DeviceInfo> {
        self.devices.as_ref().map(|d| d.iter().filter(|d| d.is_connectx7()).collect()).unwrap_or_default()
    }

    /// The rails that are up: every ConnectX-7 port that is active, is Ethernet and has a RoCE v2
    /// address, ordered by device name. With one cable between two Sparks that is one port seen
    /// through two PCIe functions, `rocep1s0f0` and `roceP2p1s0f0` (ADR-009 "Context").
    pub fn rails(&self) -> Vec<RailSpec> {
        let up = |p: &&PortInfo| p.attr.state == ffi::IBV_PORT_ACTIVE && p.attr.link_layer == ffi::IBV_LINK_LAYER_ETHERNET && p.roce_v2_gid().is_some();
        let mut rails: Vec<RailSpec> =
            self.connectx7().into_iter().flat_map(|d| d.ports.iter().filter(up).map(|p| RailSpec { port: p.port, ..RailSpec::new(&*d.name) })).collect();
        rails.sort_by(|a, b| (&a.device, a.port).cmp(&(&b.device, b.port)));
        rails
    }
}

/// Looks at sysfs and at libibverbs. Opens every device to query it; sends nothing.
pub fn discover() -> Discovery {
    let pci = pci_functions_under(Path::new("/sys/bus/pci/devices"));
    match Verbs::load() {
        Ok(verbs) => Discovery { pci, library: Ok(verbs.library().to_string()), devices: verbs.devices() },
        Err(e) => Discovery { pci, library: Err(e.to_string()), devices: Err("libibverbs did not load".into()) },
    }
}

fn guid(g: u64) -> String {
    format!("{:04x}:{:04x}:{:04x}:{:04x}", g >> 48, (g >> 32) & 0xffff, (g >> 16) & 0xffff, g & 0xffff)
}

fn port_state(state: c_int) -> &'static str {
    match state {
        ffi::IBV_PORT_NOP => "PORT_NOP",
        ffi::IBV_PORT_DOWN => "PORT_DOWN",
        ffi::IBV_PORT_INIT => "PORT_INIT",
        ffi::IBV_PORT_ARMED => "PORT_ARMED",
        ffi::IBV_PORT_ACTIVE => "PORT_ACTIVE",
        ffi::IBV_PORT_ACTIVE_DEFER => "PORT_ACTIVE_DEFER",
        _ => "invalid state",
    }
}

fn mtu(code: c_int) -> String {
    if (ffi::IBV_MTU_256..=ffi::IBV_MTU_4096).contains(&code) {
        format!("{} ({code})", 256 << (code - 1))
    } else {
        format!("invalid MTU ({code})")
    }
}

fn link_layer(code: u8) -> &'static str {
    match code {
        ffi::IBV_LINK_LAYER_INFINIBAND => "InfiniBand",
        ffi::IBV_LINK_LAYER_ETHERNET => "Ethernet",
        _ => "Unspecified",
    }
}

fn transport(code: c_int) -> &'static str {
    match code {
        ffi::IBV_TRANSPORT_IB => "InfiniBand",
        ffi::IBV_TRANSPORT_IWARP => "iWARP",
        ffi::IBV_TRANSPORT_USNIC => "usNIC",
        ffi::IBV_TRANSPORT_USNIC_UDP => "usNIC UDP",
        ffi::IBV_TRANSPORT_UNSPECIFIED => "unspecified",
        _ => "invalid transport",
    }
}

impl fmt::Display for Discovery {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(
            f,
            "PCIe functions of vendor {MELLANOX_PCI_VENDOR:#06x} (Mellanox): {}",
            if self.pci.is_empty() { "none".to_string() } else { self.pci.len().to_string() }
        )?;
        for p in &self.pci {
            let link = match (&p.link_speed, p.link_width, p.link_gbit_s()) {
                (Some(speed), Some(width), Some(gbit)) => format!("{speed} x{width} ({gbit:.1} Gb/s line rate)"),
                _ => "link unknown".into(),
            };
            let max = match (&p.max_link_speed, p.max_link_width) {
                (Some(speed), Some(width)) => format!(" of {speed} x{width}"),
                _ => String::new(),
            };
            writeln!(
                f,
                "  {}  {} ({:#06x})  driver {}  NUMA {}  {link}{max}  net [{}]  rdma [{}]",
                p.address,
                p.model().unwrap_or("unknown model"),
                p.device_id,
                p.driver.as_deref().unwrap_or("none"),
                p.numa_node.map_or("-".into(), |n| n.to_string()),
                p.netdevs.join(", "),
                p.rdma_devices.join(", ")
            )?;
        }
        match &self.library {
            Ok(name) => writeln!(f, "libibverbs: {name}")?,
            Err(why) => writeln!(f, "libibverbs: not loaded: {why}")?,
        }
        let devices = match &self.devices {
            Ok(devices) => devices,
            Err(why) => return writeln!(f, "verbs devices: {why}"),
        };
        writeln!(f, "verbs devices: {}", if devices.is_empty() { "none".to_string() } else { devices.len().to_string() })?;
        for d in devices {
            writeln!(f, "hca_id: {}{}", d.name, d.model().map_or(String::new(), |m| format!("  ({m})")))?;
            writeln!(f, "    transport:            {} ({})", transport(d.transport_type), d.transport_type)?;
            writeln!(f, "    node_guid:            {}", guid(d.node_guid))?;
            if let Some(board) = &d.board_id {
                writeln!(f, "    board_id:             {board}")?;
            }
            if let Some(a) = &d.attr {
                writeln!(f, "    fw_ver:               {}", a.fw_ver)?;
                writeln!(f, "    sys_image_guid:       {}", guid(a.sys_image_guid))?;
                writeln!(f, "    vendor_id:            {:#06x}", a.vendor_id)?;
                writeln!(f, "    vendor_part_id:       {}", a.vendor_part_id)?;
                writeln!(f, "    hw_ver:               {:#x}", a.hw_ver)?;
                writeln!(f, "    phys_port_cnt:        {}", a.phys_port_cnt)?;
                writeln!(f, "    max_mr_size:          {:#x}", a.max_mr_size)?;
                writeln!(f, "    max_qp / max_qp_wr:   {} / {}", a.max_qp, a.max_qp_wr)?;
                writeln!(f, "    max_cq / max_cqe:     {} / {}", a.max_cq, a.max_cqe)?;
                writeln!(f, "    max_mr / max_pd:      {} / {}", a.max_mr, a.max_pd)?;
                writeln!(f, "    max_sge:              {}", a.max_sge)?;
                writeln!(f, "    max_qp_rd_atom:       {}", a.max_qp_rd_atom)?;
            }
            if let Some(e) = &d.error {
                writeln!(f, "    error:                {e}")?;
            }
            for p in &d.ports {
                writeln!(f, "        port: {}", p.port)?;
                if let Some(e) = &p.error {
                    writeln!(f, "            error:        {e}")?;
                    continue;
                }
                let a = &p.attr;
                writeln!(f, "            state:        {} ({})", port_state(a.state), a.state)?;
                writeln!(f, "            max_mtu:      {}", mtu(a.max_mtu))?;
                writeln!(f, "            active_mtu:   {}", mtu(a.active_mtu))?;
                writeln!(f, "            link_layer:   {}", link_layer(a.link_layer))?;
                writeln!(f, "            port_lid:     {}", a.lid)?;
                let rate = p.rate_gbit_s().map_or("unknown".into(), |r| format!("{r} Gb/s"));
                writeln!(f, "            active rate:  {rate} (width code {}, speed code {})", a.active_width, a.active_speed)?;
                writeln!(f, "            gid_tbl_len:  {}", a.gid_tbl_len)?;
                for g in &p.gids {
                    writeln!(f, "            {g}")?;
                }
            }
        }
        let cx7 = self.connectx7();
        if cx7.is_empty() {
            return write!(f, "ConnectX-7 devices: none, so the RDMA data plane cannot start here and the plan is TP = 1");
        }
        writeln!(f, "ConnectX-7 devices: {} ({})", cx7.len(), cx7.iter().map(|d| d.name.as_str()).collect::<Vec<_>>().join(", "))?;
        let rails: Vec<String> = self.rails().iter().map(RailSpec::to_string).collect();
        write!(
            f,
            "rails that are up: {}",
            if rails.is_empty() { "none: is the cable in, and does the interface have an address?".into() } else { rails.join(", ") }
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("sparkplug-tp-verbs-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// A sysfs tree shaped like a Spark's: two ConnectX-7 functions behind Gen5 x4, one other
    /// device.
    #[test]
    fn the_pci_scan_reads_a_sparks_shape_of_sysfs() {
        let root = scratch("pci");
        let drivers = root.join("drivers").join("mlx5_core");
        fs::create_dir_all(&drivers).unwrap();
        let devices = root.join("devices");
        for (address, vendor, device, net, rdma) in [
            ("0000:01:00.0", "0x15b3", "0x1021", "enp1s0f0np0", "rocep1s0f0"),
            ("0002:01:00.0", "0x15b3", "0x1021", "enP2p1s0f0np0", "roceP2p1s0f0"),
            ("0007:01:00.0", "0x10ec", "0x8127", "enP7s7", ""),
        ] {
            let dir = devices.join(address);
            fs::create_dir_all(dir.join("net").join(net)).unwrap();
            if !rdma.is_empty() {
                fs::create_dir_all(dir.join("infiniband").join(rdma)).unwrap();
                std::os::unix::fs::symlink(&drivers, dir.join("driver")).unwrap();
            }
            for (file, value) in [
                ("vendor", vendor),
                ("device", device),
                ("numa_node", "0\n"),
                ("current_link_speed", "32.0 GT/s PCIe\n"),
                ("current_link_width", "4\n"),
                ("max_link_speed", "32.0 GT/s PCIe"),
                ("max_link_width", "4"),
            ] {
                fs::write(dir.join(file), value).unwrap();
            }
        }
        let found = pci_functions_under(&devices);
        assert_eq!(found.len(), 2, "the Realtek function is not listed");
        let first = &found[0];
        assert_eq!(
            (first.address.as_str(), first.model(), first.driver.as_deref(), first.numa_node),
            ("0000:01:00.0", Some("ConnectX-7"), Some("mlx5_core"), Some(0))
        );
        assert_eq!(
            (first.link_width, first.netdevs.as_slice(), first.rdma_devices.as_slice()),
            (Some(4), &["enp1s0f0np0".to_string()][..], &["rocep1s0f0".to_string()][..])
        );
        // Gen5 x4: 32 GT/s · 4 · 128/130 = 126.0 Gb/s before TLP overheads; ADR-009 reports
        // 92–98 Gb/s of RDMA WRITE payload per rail.
        assert!((first.link_gbit_s().unwrap() - 126.03).abs() < 0.01);
        assert_eq!(found[1].rdma_devices, ["roceP2p1s0f0"]);
        let text = Discovery { pci: found, library: Err("not loaded".into()), devices: Err("libibverbs did not load".into()) }.to_string();
        assert!(
            text.contains("0000:01:00.0  ConnectX-7 (0x1021)  driver mlx5_core  NUMA 0  32.0 GT/s PCIe x4 (126.0 Gb/s line rate) of 32.0 GT/s PCIe x4"),
            "{text}"
        );
        assert!(pci_functions_under(&root.join("no such dir")).is_empty());
        fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn models_and_rates_decode() {
        assert_eq!((model(CONNECTX7), model(0x101d), model(0x1234)), (Some("ConnectX-7"), Some("ConnectX-6 Dx"), None));
        let port = |width, speed| PortInfo {
            port: 1,
            attr: ffi::ibv_port_attr { active_width: width, active_speed: speed, ..Default::default() },
            gids: vec![],
            error: None,
        };
        // A 200 Gb/s port reads as 4X HDR (4 · 50); a 100 Gb/s one as 4X EDR.
        assert_eq!(port(2, 64).rate_gbit_s(), Some(200.0));
        assert_eq!(port(2, 32).rate_gbit_s(), Some(100.0));
        assert_eq!(port(3, 64).rate_gbit_s(), None);
        assert_eq!(guid(0xb83f_d203_0001_2345), "b83f:d203:0001:2345");
        assert_eq!((mtu(5), mtu(9)), ("4096 (5)".to_string(), "invalid MTU (9)".to_string()));
        let gid = GidInfo {
            index: 3,
            gid: std::net::Ipv6Addr::from([0, 0, 0, 0, 0, 0xffff, 0xc0a8, 0x6401]).octets(),
            kind: Some("RoCE v2".into()),
            netdev: Some("enp1s0f0np0".into()),
        };
        assert_eq!(gid.to_string(), "GID[  3]: ::ffff:192.168.100.1, RoCE v2, enp1s0f0np0");
    }

    #[test]
    fn the_gid_of_a_queue_pair_is_routable_roce_v2_if_there_is_one() {
        let entry = |index, address: &str, kind: &str| GidInfo {
            index,
            gid: address.parse::<std::net::Ipv6Addr>().unwrap().octets(),
            kind: Some(kind.into()),
            netdev: None,
        };
        // The table of an mlx5 port with one IPv4 address: each address once per RoCE version.
        let mut gids = vec![
            entry(0, "fe80::bace:f6ff:fe01:2345", "IB/RoCE v1"),
            entry(1, "fe80::bace:f6ff:fe01:2345", "RoCE v2"),
            entry(2, "::ffff:192.168.100.1", "IB/RoCE v1"),
            entry(3, "::ffff:192.168.100.1", "RoCE v2"),
            entry(4, "fd00::1", "RoCE v2"),
        ];
        let chosen = |gids: &[GidInfo]| {
            let port = PortInfo { port: 1, attr: ffi::ibv_port_attr::default(), gids: gids.to_vec(), error: None };
            port.roce_v2_gid().map(|g| g.index)
        };
        assert_eq!(chosen(&gids), Some(3));
        gids.remove(3);
        assert_eq!(chosen(&gids), Some(4), "no IPv4 address: a routable one before the link-local one");
        gids.remove(3);
        assert_eq!(chosen(&gids), Some(1));
        gids.remove(1);
        assert_eq!(chosen(&gids), None, "RoCE v1 entries are not used");
    }

    /// Calls the mock's function and leaves `errno` as a real library may: at something else.
    unsafe extern "C" fn free_device_list_and_errno(list: *mut *mut ffi::ibv_device) {
        // SAFETY: the list is the mock's; the location of this thread's errno is always writable.
        unsafe {
            (mock::verbs().free_device_list)(list);
            *libc::__errno_location() = libc::ENOENT;
        }
    }

    /// Adapters labelled `twin` all bear that one name.
    unsafe extern "C" fn get_device_name_of_twins(device: *mut ffi::ibv_device) -> *const c_char {
        // SAFETY: the device is the mock's, and its name is NUL-terminated.
        unsafe {
            let name = (mock::verbs().get_device_name)(device);
            if CStr::from_ptr(name).to_bytes().ends_with(b"_twin") {
                c"twin".as_ptr()
            } else {
                name
            }
        }
    }

    #[test]
    fn a_device_that_does_not_open_says_why_though_the_list_is_released_after_it() {
        let verbs = Verbs { free_device_list: free_device_list_and_errno, ..mock::verbs() };
        let net = mock::Net::new(mock::Delivery::Immediate);
        let name = net.adapter("shy");
        net.fail_next(mock::Call::OpenDevice, libc::EACCES);
        assert_eq!(verbs.open(&name), Err("ibv_open_device: Permission denied (os error 13)".into()));
        net.fail_next(mock::Call::OpenDevice, libc::EACCES);
        let info = verbs.device(&name).unwrap();
        assert_eq!((info.error.as_deref(), info.attr), (Some("ibv_open_device: Permission denied (os error 13)"), None));
        net.check().unwrap();
    }

    #[test]
    fn two_devices_of_one_name_open_the_first_and_leak_nothing() {
        let verbs = Verbs { get_device_name: get_device_name_of_twins, ..mock::verbs() };
        let net = mock::Net::new(mock::Delivery::Immediate);
        let _names = [net.adapter("twin"), net.adapter("twin")];
        let context = verbs.open("twin").unwrap();
        assert_eq!(net.live().contexts, 1, "the other one stays closed");
        // SAFETY: opened above and closed once.
        assert_eq!(unsafe { (verbs.close_device)(context) }, 0);
        net.check().unwrap();
    }

    /// `verbs.h` says that a failing query returns the errno value; some providers return −1 and
    /// set `errno` instead.
    #[test]
    fn a_query_that_fails_names_its_reason_either_way() {
        unsafe extern "C" fn minus_one(_: *mut ffi::ibv_context, _: u8, _: *mut ffi::ibv_port_attr) -> c_int {
            // SAFETY: the location of this thread's errno is always writable.
            unsafe { *libc::__errno_location() = libc::EIO };
            -1
        }
        unsafe extern "C" fn value(_: *mut ffi::ibv_context, _: *mut ffi::ibv_device_attr) -> c_int {
            libc::EIO
        }
        let net = mock::Net::new(mock::Delivery::Immediate);
        let name = net.adapter("broken");
        let port = Verbs { query_port: minus_one, ..mock::verbs() }.device(&name).unwrap().ports.remove(0);
        assert_eq!(port.error.as_deref(), Some("ibv_query_port: Input/output error (os error 5)"));
        let device = Verbs { query_device: value, ..mock::verbs() }.device(&name).unwrap();
        assert_eq!(device.error.as_deref(), Some("ibv_query_device: Input/output error (os error 5)"));
        net.check().unwrap();
    }

    #[test]
    fn a_library_without_verbs_is_refused_at_load() {
        assert!(matches!(Verbs::load_from(&["libsparkplug-no-verbs.so.1"]), Err(DlError::NotFound { .. })));
        assert!(matches!(Verbs::load_from(&["libc.so.6"]), Err(DlError::MissingSymbol { symbol, .. }) if symbol == "ibv_get_device_list"));
    }

    /// Otherwise the probe plans TP = 2 over a library that the data plane then refuses.
    #[test]
    fn the_probe_asks_for_the_functions_that_are_loaded_and_no_others() {
        let mut loaded: Vec<&str> = include_str!("mod.rs").split("library.function(\"").skip(1).filter_map(|rest| rest.split('"').next()).collect();
        let mut probed = [&crate::provider::VERBS_SYMBOLS[..], &crate::provider::VERBS_QUERIES].concat();
        loaded.sort_unstable();
        probed.sort_unstable();
        assert_eq!(loaded, probed);
    }

    /// This machine as it is: the device list of the provider probe and of discovery agree, and
    /// every ConnectX-7 has its ports. On Spark A on 2026-12-21: no Mellanox function, no device.
    #[test]
    fn discovery_agrees_with_the_provider_probe() {
        let found = discover();
        println!("{found}");
        match (&found.devices, crate::provider::probe().verbs) {
            (Ok(devices), crate::provider::Provider::Ready(info)) => {
                let same = devices.iter().zip(&info.devices).all(|(d, p)| d.name == p.name && d.is_connectx7() == p.is_connectx7());
                assert!(same && devices.len() == info.devices.len(), "{devices:?} against {:?}", info.devices);
                for d in found.connectx7() {
                    assert_eq!(d.ports.len(), usize::from(d.attr.as_ref().unwrap().phys_port_cnt));
                }
            }
            (Err(_), probe) => assert!(!matches!(probe, crate::provider::Provider::Ready(_)), "the probe loaded verbs, discovery did not: {probe:?}"),
            (Ok(_), probe) => panic!("discovery listed devices, the probe did not load verbs: {probe:?}"),
        }
    }
}
