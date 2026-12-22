//! The parts of rdma-core's `<infiniband/verbs.h>` that discovery and the RDMA WRITE data plane
//! use, as `#[repr(C)]` mirrors, and the types of the functions [`super::Verbs`] resolves.
//!
//! - Enumerations are plain integers, as the C ABI passes them: a value a later rdma-core adds
//!   reads as a number here, not as undefined behaviour.
//! - `__be64` fields (GUIDs, GID halves) are `u64` holding big-endian bytes; read them with
//!   `u64::from_be`.
//! - [`layout`] lists the size of every mirrored struct and the offset of its fields, computed by
//!   the compiler; `tests/verbs_layout.rs` turns it into one `_Static_assert` per number and
//!   compiles them against the installed header, with the values of [`constants`]. On Spark A
//!   (aarch64, glibc, rdma-core 50.0) all 159 numbers and all constants hold
//!   `[MEASURED: cargo test -p sparkplug-tp --features rdma --test verbs_layout]`.
//! - `ibv_post_send` and `ibv_poll_cq` are inline in `verbs.h` and call through the function table
//!   of the context; [`post_send`] and [`poll_cq`] do the same through the mirror of that table.
#![allow(non_camel_case_types)]

use std::ffi::{c_char, c_int, c_uint, c_void};
use std::mem::{offset_of, size_of};

pub const IBV_SYSFS_NAME_MAX: usize = 64;
pub const IBV_SYSFS_PATH_MAX: usize = 256;

/// Declares constants of `verbs.h` under their C names and lists them in [`constants`].
macro_rules! constants {
    ($($(#[$doc:meta])* $name:ident: $t:ty = $value:expr;)*) => {
        $($(#[$doc])* pub const $name: $t = $value;)*

        /// Every constant mirrored here with its value, for the check against the header.
        pub fn constants() -> Vec<(&'static str, i64)> {
            vec![$((stringify!($name), $name as i64)),*]
        }
    };
}

constants! {
    // enum ibv_node_type
    IBV_NODE_UNKNOWN: c_int = -1;
    IBV_NODE_CA: c_int = 1;
    IBV_NODE_SWITCH: c_int = 2;
    IBV_NODE_ROUTER: c_int = 3;
    IBV_NODE_RNIC: c_int = 4;
    IBV_NODE_USNIC: c_int = 5;
    IBV_NODE_USNIC_UDP: c_int = 6;
    IBV_NODE_UNSPECIFIED: c_int = 7;

    // enum ibv_transport_type
    IBV_TRANSPORT_UNKNOWN: c_int = -1;
    IBV_TRANSPORT_IB: c_int = 0;
    IBV_TRANSPORT_IWARP: c_int = 1;
    IBV_TRANSPORT_USNIC: c_int = 2;
    IBV_TRANSPORT_USNIC_UDP: c_int = 3;
    IBV_TRANSPORT_UNSPECIFIED: c_int = 4;

    // enum ibv_port_state
    IBV_PORT_NOP: c_int = 0;
    IBV_PORT_DOWN: c_int = 1;
    IBV_PORT_INIT: c_int = 2;
    IBV_PORT_ARMED: c_int = 3;
    IBV_PORT_ACTIVE: c_int = 4;
    IBV_PORT_ACTIVE_DEFER: c_int = 5;

    // enum ibv_mtu: 256 << (value − 1) bytes
    IBV_MTU_256: c_int = 1;
    IBV_MTU_1024: c_int = 3;
    IBV_MTU_4096: c_int = 5;

    // link layer of a port
    IBV_LINK_LAYER_UNSPECIFIED: u8 = 0;
    IBV_LINK_LAYER_INFINIBAND: u8 = 1;
    IBV_LINK_LAYER_ETHERNET: u8 = 2;

    // enum ibv_atomic_cap
    IBV_ATOMIC_NONE: c_int = 0;
    IBV_ATOMIC_HCA: c_int = 1;
    IBV_ATOMIC_GLOB: c_int = 2;

    // enum ibv_access_flags (the ones the exchange window needs)
    IBV_ACCESS_LOCAL_WRITE: c_int = 1;
    IBV_ACCESS_REMOTE_WRITE: c_int = 1 << 1;
    IBV_ACCESS_REMOTE_READ: c_int = 1 << 2;
    IBV_ACCESS_REMOTE_ATOMIC: c_int = 1 << 3;
    /// `IBV_ACCESS_OPTIONAL_FIRST`: the exported `ibv_reg_mr` must not see this or any higher bit
    /// (the inline wrapper of `verbs.h` routes such masks to `ibv_reg_mr_iova2`).
    IBV_ACCESS_RELAXED_ORDERING: c_int = 1 << 20;

    // enum ibv_qp_type
    IBV_QPT_RC: c_int = 2;
    IBV_QPT_UC: c_int = 3;
    IBV_QPT_UD: c_int = 4;

    // enum ibv_qp_state
    IBV_QPS_RESET: c_int = 0;
    IBV_QPS_INIT: c_int = 1;
    IBV_QPS_RTR: c_int = 2;
    IBV_QPS_RTS: c_int = 3;
    IBV_QPS_ERR: c_int = 6;

    // enum ibv_qp_attr_mask
    IBV_QP_STATE: c_int = 1;
    IBV_QP_ACCESS_FLAGS: c_int = 1 << 3;
    IBV_QP_PKEY_INDEX: c_int = 1 << 4;
    IBV_QP_PORT: c_int = 1 << 5;
    IBV_QP_AV: c_int = 1 << 7;
    IBV_QP_PATH_MTU: c_int = 1 << 8;
    IBV_QP_TIMEOUT: c_int = 1 << 9;
    IBV_QP_RETRY_CNT: c_int = 1 << 10;
    IBV_QP_RNR_RETRY: c_int = 1 << 11;
    IBV_QP_RQ_PSN: c_int = 1 << 12;
    IBV_QP_MAX_QP_RD_ATOMIC: c_int = 1 << 13;
    IBV_QP_MIN_RNR_TIMER: c_int = 1 << 15;
    IBV_QP_SQ_PSN: c_int = 1 << 16;
    IBV_QP_MAX_DEST_RD_ATOMIC: c_int = 1 << 17;
    IBV_QP_DEST_QPN: c_int = 1 << 20;

    // enum ibv_wr_opcode
    IBV_WR_RDMA_WRITE: c_int = 0;
    IBV_WR_RDMA_WRITE_WITH_IMM: c_int = 1;
    IBV_WR_SEND: c_int = 2;

    // enum ibv_send_flags
    IBV_SEND_FENCE: c_uint = 1;
    IBV_SEND_SIGNALED: c_uint = 1 << 1;
    IBV_SEND_SOLICITED: c_uint = 1 << 2;
    IBV_SEND_INLINE: c_uint = 1 << 3;

    // enum ibv_wc_status
    IBV_WC_SUCCESS: c_int = 0;
    IBV_WC_LOC_LEN_ERR: c_int = 1;
    IBV_WC_LOC_QP_OP_ERR: c_int = 2;
    IBV_WC_LOC_EEC_OP_ERR: c_int = 3;
    IBV_WC_LOC_PROT_ERR: c_int = 4;
    IBV_WC_WR_FLUSH_ERR: c_int = 5;
    IBV_WC_MW_BIND_ERR: c_int = 6;
    IBV_WC_BAD_RESP_ERR: c_int = 7;
    IBV_WC_LOC_ACCESS_ERR: c_int = 8;
    IBV_WC_REM_INV_REQ_ERR: c_int = 9;
    IBV_WC_REM_ACCESS_ERR: c_int = 10;
    IBV_WC_REM_OP_ERR: c_int = 11;
    IBV_WC_RETRY_EXC_ERR: c_int = 12;
    IBV_WC_RNR_RETRY_EXC_ERR: c_int = 13;
    IBV_WC_FATAL_ERR: c_int = 19;
    IBV_WC_RESP_TIMEOUT_ERR: c_int = 20;
    IBV_WC_GENERAL_ERR: c_int = 21;

    // enum ibv_wc_opcode
    IBV_WC_RDMA_WRITE: c_int = 1;
}

/// What a completion status means, for a message (`ibv_wc_status_str` is not among the resolved
/// functions).
pub fn wc_status(status: c_int) -> String {
    let (name, meaning) = match status {
        IBV_WC_SUCCESS => ("IBV_WC_SUCCESS", "success"),
        IBV_WC_LOC_LEN_ERR => ("IBV_WC_LOC_LEN_ERR", "a local buffer has the wrong length"),
        IBV_WC_LOC_QP_OP_ERR => ("IBV_WC_LOC_QP_OP_ERR", "the queue pair cannot do this operation"),
        IBV_WC_LOC_PROT_ERR => ("IBV_WC_LOC_PROT_ERR", "a local buffer is outside its registered region"),
        IBV_WC_WR_FLUSH_ERR => ("IBV_WC_WR_FLUSH_ERR", "flushed: the queue pair failed before"),
        IBV_WC_LOC_ACCESS_ERR => ("IBV_WC_LOC_ACCESS_ERR", "local access denied"),
        IBV_WC_REM_INV_REQ_ERR => ("IBV_WC_REM_INV_REQ_ERR", "the peer's adapter refused the request"),
        IBV_WC_REM_ACCESS_ERR => ("IBV_WC_REM_ACCESS_ERR", "the peer's window does not allow this write"),
        IBV_WC_REM_OP_ERR => ("IBV_WC_REM_OP_ERR", "the peer's adapter could not do the write"),
        IBV_WC_RETRY_EXC_ERR => ("IBV_WC_RETRY_EXC_ERR", "the peer's adapter stopped answering"),
        IBV_WC_RNR_RETRY_EXC_ERR => ("IBV_WC_RNR_RETRY_EXC_ERR", "the peer was not ready"),
        IBV_WC_FATAL_ERR => ("IBV_WC_FATAL_ERR", "the adapter failed"),
        IBV_WC_RESP_TIMEOUT_ERR => ("IBV_WC_RESP_TIMEOUT_ERR", "the response timed out"),
        IBV_WC_GENERAL_ERR => ("IBV_WC_GENERAL_ERR", "a general error of the adapter"),
        other => return format!("completion status {other}"),
    };
    format!("{name} ({status}): {meaning}")
}

/// `union ibv_gid`: 16 bytes, an IPv6 address for RoCE.
#[repr(C)]
#[derive(Clone, Copy)]
pub union ibv_gid {
    pub raw: [u8; 16],
    pub global: ibv_gid_global,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct ibv_gid_global {
    /// `__be64`.
    pub subnet_prefix: u64,
    /// `__be64`.
    pub interface_id: u64,
}

/// `struct _ibv_device_ops`: obsolete, never called.
#[repr(C)]
pub struct _ibv_device_ops {
    pub _dummy1: *mut c_void,
    pub _dummy2: *mut c_void,
}

#[repr(C)]
pub struct ibv_device {
    pub _ops: _ibv_device_ops,
    pub node_type: c_int,
    pub transport_type: c_int,
    /// The kernel's name of the device, `rocep1s0f0` and the like.
    pub name: [c_char; IBV_SYSFS_NAME_MAX],
    /// The uverbs device, `uverbs0` and the like.
    pub dev_name: [c_char; IBV_SYSFS_NAME_MAX],
    pub dev_path: [c_char; IBV_SYSFS_PATH_MAX],
    /// `/sys/class/infiniband/<name>`.
    pub ibdev_path: [c_char; IBV_SYSFS_PATH_MAX],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct ibv_device_attr {
    pub fw_ver: [c_char; 64],
    /// `__be64`.
    pub node_guid: u64,
    /// `__be64`.
    pub sys_image_guid: u64,
    pub max_mr_size: u64,
    pub page_size_cap: u64,
    pub vendor_id: u32,
    pub vendor_part_id: u32,
    pub hw_ver: u32,
    pub max_qp: c_int,
    pub max_qp_wr: c_int,
    pub device_cap_flags: c_uint,
    pub max_sge: c_int,
    pub max_sge_rd: c_int,
    pub max_cq: c_int,
    pub max_cqe: c_int,
    pub max_mr: c_int,
    pub max_pd: c_int,
    pub max_qp_rd_atom: c_int,
    pub max_ee_rd_atom: c_int,
    pub max_res_rd_atom: c_int,
    pub max_qp_init_rd_atom: c_int,
    pub max_ee_init_rd_atom: c_int,
    pub atomic_cap: c_int,
    pub max_ee: c_int,
    pub max_rdd: c_int,
    pub max_mw: c_int,
    pub max_raw_ipv6_qp: c_int,
    pub max_raw_ethy_qp: c_int,
    pub max_mcast_grp: c_int,
    pub max_mcast_qp_attach: c_int,
    pub max_total_mcast_qp_attach: c_int,
    pub max_ah: c_int,
    pub max_fmr: c_int,
    pub max_map_per_fmr: c_int,
    pub max_srq: c_int,
    pub max_srq_wr: c_int,
    pub max_srq_sge: c_int,
    pub max_pkeys: u16,
    pub local_ca_ack_delay: u8,
    pub phys_port_cnt: u8,
}

/// `struct ibv_port_attr` of rdma-core 50. The exported `ibv_query_port` fills the prefix up to
/// `flags` (its `_compat_ibv_port_attr`); [`super::Verbs`] passes a zeroed whole struct, as the
/// inline wrapper of `verbs.h` does, so `port_cap_flags2` and `active_speed_ex` read 0.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ibv_port_attr {
    pub state: c_int,
    pub max_mtu: c_int,
    pub active_mtu: c_int,
    pub gid_tbl_len: c_int,
    pub port_cap_flags: u32,
    pub max_msg_sz: u32,
    pub bad_pkey_cntr: u32,
    pub qkey_viol_cntr: u32,
    pub pkey_tbl_len: u16,
    pub lid: u16,
    pub sm_lid: u16,
    pub lmc: u8,
    pub max_vl_num: u8,
    pub sm_sl: u8,
    pub subnet_timeout: u8,
    pub init_type_reply: u8,
    pub active_width: u8,
    pub active_speed: u8,
    pub phys_state: u8,
    pub link_layer: u8,
    pub flags: u8,
    pub port_cap_flags2: u16,
    pub active_speed_ex: u32,
}

/// `struct ibv_context_ops`: 32 function pointers, of which the data plane calls two.
#[repr(C)]
pub struct ibv_context_ops {
    _before_poll_cq: [*mut c_void; 11],
    pub poll_cq: Option<PollCq>,
    _before_post_send: [*mut c_void; 13],
    pub post_send: Option<PostSend>,
    pub post_recv: *mut c_void,
    _after: [*mut c_void; 5],
}

#[repr(C)]
pub struct ibv_context {
    pub device: *mut ibv_device,
    pub ops: ibv_context_ops,
    pub cmd_fd: c_int,
    pub async_fd: c_int,
    pub num_comp_vectors: c_int,
    pub mutex: libc::pthread_mutex_t,
    pub abi_compat: *mut c_void,
}

#[repr(C)]
pub struct ibv_pd {
    pub context: *mut ibv_context,
    pub handle: u32,
}

#[repr(C)]
pub struct ibv_mr {
    pub context: *mut ibv_context,
    pub pd: *mut ibv_pd,
    pub addr: *mut c_void,
    pub length: usize,
    pub handle: u32,
    pub lkey: u32,
    pub rkey: u32,
}

#[repr(C)]
pub struct ibv_cq {
    pub context: *mut ibv_context,
    pub channel: *mut c_void,
    pub cq_context: *mut c_void,
    pub handle: u32,
    pub cqe: c_int,
    pub mutex: libc::pthread_mutex_t,
    pub cond: libc::pthread_cond_t,
    pub comp_events_completed: u32,
    pub async_events_completed: u32,
}

#[repr(C)]
pub struct ibv_qp {
    pub context: *mut ibv_context,
    pub qp_context: *mut c_void,
    pub pd: *mut ibv_pd,
    pub send_cq: *mut ibv_cq,
    pub recv_cq: *mut ibv_cq,
    pub srq: *mut c_void,
    pub handle: u32,
    pub qp_num: u32,
    pub state: c_int,
    pub qp_type: c_int,
    pub mutex: libc::pthread_mutex_t,
    pub cond: libc::pthread_cond_t,
    pub events_completed: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct ibv_qp_cap {
    pub max_send_wr: u32,
    pub max_recv_wr: u32,
    pub max_send_sge: u32,
    pub max_recv_sge: u32,
    pub max_inline_data: u32,
}

#[repr(C)]
pub struct ibv_qp_init_attr {
    pub qp_context: *mut c_void,
    pub send_cq: *mut ibv_cq,
    pub recv_cq: *mut ibv_cq,
    pub srq: *mut c_void,
    pub cap: ibv_qp_cap,
    pub qp_type: c_int,
    pub sq_sig_all: c_int,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct ibv_global_route {
    pub dgid: ibv_gid,
    pub flow_label: u32,
    pub sgid_index: u8,
    pub hop_limit: u8,
    pub traffic_class: u8,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct ibv_ah_attr {
    pub grh: ibv_global_route,
    pub dlid: u16,
    pub sl: u8,
    pub src_path_bits: u8,
    pub static_rate: u8,
    pub is_global: u8,
    pub port_num: u8,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct ibv_qp_attr {
    pub qp_state: c_int,
    pub cur_qp_state: c_int,
    pub path_mtu: c_int,
    pub path_mig_state: c_int,
    pub qkey: u32,
    pub rq_psn: u32,
    pub sq_psn: u32,
    pub dest_qp_num: u32,
    pub qp_access_flags: c_uint,
    pub cap: ibv_qp_cap,
    pub ah_attr: ibv_ah_attr,
    pub alt_ah_attr: ibv_ah_attr,
    pub pkey_index: u16,
    pub alt_pkey_index: u16,
    pub en_sqd_async_notify: u8,
    pub sq_draining: u8,
    pub max_rd_atomic: u8,
    pub max_dest_rd_atomic: u8,
    pub min_rnr_timer: u8,
    pub port_num: u8,
    pub timeout: u8,
    pub retry_cnt: u8,
    pub rnr_retry: u8,
    pub alt_port_num: u8,
    pub alt_timeout: u8,
    pub rate_limit: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct ibv_sge {
    pub addr: u64,
    pub length: u32,
    pub lkey: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct ibv_mw_bind_info {
    pub mr: *mut ibv_mr,
    pub addr: u64,
    pub length: u64,
    pub mw_access_flags: c_uint,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct ibv_send_wr_rdma {
    pub remote_addr: u64,
    pub rkey: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct ibv_send_wr_atomic {
    pub remote_addr: u64,
    pub compare_add: u64,
    pub swap: u64,
    pub rkey: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct ibv_send_wr_ud {
    pub ah: *mut c_void,
    pub remote_qpn: u32,
    pub remote_qkey: u32,
}

/// The `wr` union of `struct ibv_send_wr`.
#[repr(C)]
#[derive(Clone, Copy)]
pub union ibv_send_wr_wr {
    pub rdma: ibv_send_wr_rdma,
    pub atomic: ibv_send_wr_atomic,
    pub ud: ibv_send_wr_ud,
}

/// The `qp_type` union of `struct ibv_send_wr`: `xrc.remote_srqn` is its only member.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct ibv_send_wr_qp_type {
    pub xrc_remote_srqn: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct ibv_send_wr_bind_mw {
    pub mw: *mut c_void,
    pub rkey: u32,
    pub bind_info: ibv_mw_bind_info,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct ibv_send_wr_tso {
    pub hdr: *mut c_void,
    pub hdr_sz: u16,
    pub mss: u16,
}

/// The anonymous last union of `struct ibv_send_wr`.
#[repr(C)]
#[derive(Clone, Copy)]
pub union ibv_send_wr_ext {
    pub bind_mw: ibv_send_wr_bind_mw,
    pub tso: ibv_send_wr_tso,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct ibv_send_wr {
    pub wr_id: u64,
    pub next: *mut ibv_send_wr,
    pub sg_list: *mut ibv_sge,
    pub num_sge: c_int,
    pub opcode: c_int,
    pub send_flags: c_uint,
    /// `imm_data` (`__be32`) or `invalidate_rkey`: an anonymous union in C.
    pub imm_data: u32,
    pub wr: ibv_send_wr_wr,
    pub qp_type: ibv_send_wr_qp_type,
    pub ext: ibv_send_wr_ext,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct ibv_wc {
    pub wr_id: u64,
    pub status: c_int,
    pub opcode: c_int,
    pub vendor_err: u32,
    pub byte_len: u32,
    /// `imm_data` (`__be32`) or `invalidated_rkey`: an anonymous union in C.
    pub imm_data: u32,
    pub qp_num: u32,
    pub src_qp: u32,
    pub wc_flags: c_uint,
    pub pkey_index: u16,
    pub slid: u16,
    pub sl: u8,
    pub dlid_path_bits: u8,
}

pub type GetDeviceList = unsafe extern "C" fn(num_devices: *mut c_int) -> *mut *mut ibv_device;
pub type FreeDeviceList = unsafe extern "C" fn(list: *mut *mut ibv_device);
pub type GetDeviceName = unsafe extern "C" fn(device: *mut ibv_device) -> *const c_char;
/// Returns a `__be64`.
pub type GetDeviceGuid = unsafe extern "C" fn(device: *mut ibv_device) -> u64;
pub type OpenDevice = unsafe extern "C" fn(device: *mut ibv_device) -> *mut ibv_context;
pub type CloseDevice = unsafe extern "C" fn(context: *mut ibv_context) -> c_int;
/// 0, or an errno value.
pub type QueryDevice = unsafe extern "C" fn(context: *mut ibv_context, attr: *mut ibv_device_attr) -> c_int;
/// The exported symbol, declared over `_compat_ibv_port_attr`; see [`ibv_port_attr`]. 0, or an errno value.
pub type QueryPort = unsafe extern "C" fn(context: *mut ibv_context, port_num: u8, attr: *mut ibv_port_attr) -> c_int;
/// 0, or −1.
pub type QueryGid = unsafe extern "C" fn(context: *mut ibv_context, port_num: u8, index: c_int, gid: *mut ibv_gid) -> c_int;
pub type AllocPd = unsafe extern "C" fn(context: *mut ibv_context) -> *mut ibv_pd;
pub type DeallocPd = unsafe extern "C" fn(pd: *mut ibv_pd) -> c_int;
pub type RegMr = unsafe extern "C" fn(pd: *mut ibv_pd, addr: *mut c_void, length: usize, access: c_int) -> *mut ibv_mr;
pub type DeregMr = unsafe extern "C" fn(mr: *mut ibv_mr) -> c_int;
/// `channel` is a `struct ibv_comp_channel *`, null for a polled queue.
pub type CreateCq =
    unsafe extern "C" fn(context: *mut ibv_context, cqe: c_int, cq_context: *mut c_void, channel: *mut c_void, comp_vector: c_int) -> *mut ibv_cq;
pub type DestroyCq = unsafe extern "C" fn(cq: *mut ibv_cq) -> c_int;
pub type CreateQp = unsafe extern "C" fn(pd: *mut ibv_pd, init: *mut ibv_qp_init_attr) -> *mut ibv_qp;
pub type DestroyQp = unsafe extern "C" fn(qp: *mut ibv_qp) -> c_int;
pub type ModifyQp = unsafe extern "C" fn(qp: *mut ibv_qp, attr: *mut ibv_qp_attr, attr_mask: c_int) -> c_int;
pub type PostSend = unsafe extern "C" fn(qp: *mut ibv_qp, wr: *mut ibv_send_wr, bad_wr: *mut *mut ibv_send_wr) -> c_int;
pub type PollCq = unsafe extern "C" fn(cq: *mut ibv_cq, num_entries: c_int, wc: *mut ibv_wc) -> c_int;

/// `ibv_post_send` of `verbs.h`: `qp->context->ops.post_send(qp, wr, bad_wr)`.
///
/// # Safety
/// `qp` must be a live queue pair of an open context, and `wr` a valid chain of work requests
/// whose buffers are registered.
pub unsafe fn post_send(qp: *mut ibv_qp, wr: *mut ibv_send_wr, bad_wr: *mut *mut ibv_send_wr) -> c_int {
    // SAFETY: by the caller's contract `qp` and its context are live; the provider filled the table.
    match unsafe { (*(*qp).context).ops.post_send } {
        // SAFETY: as above; the arguments are the caller's.
        Some(post) => unsafe { post(qp, wr, bad_wr) },
        None => libc::ENOSYS,
    }
}

/// `ibv_poll_cq` of `verbs.h`: `cq->context->ops.poll_cq(cq, num_entries, wc)`. Completions
/// written, or a negative value on failure.
///
/// # Safety
/// `cq` must be a live completion queue of an open context and `wc` writable for `num_entries`.
pub unsafe fn poll_cq(cq: *mut ibv_cq, num_entries: c_int, wc: *mut ibv_wc) -> c_int {
    // SAFETY: by the caller's contract `cq` and its context are live; the provider filled the table.
    match unsafe { (*(*cq).context).ops.poll_cq } {
        // SAFETY: as above; the arguments are the caller's.
        Some(poll) => unsafe { poll(cq, num_entries, wc) },
        None => -libc::ENOSYS,
    }
}

/// The size of a C type and the offsets of fields in it, as the Rust mirror has them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Layout {
    /// The C type, `struct ibv_mr` and the like.
    pub c_type: &'static str,
    pub size: usize,
    /// C member designators (`wr.rdma.rkey`) and their offsets.
    pub fields: Vec<(&'static str, usize)>,
}

macro_rules! layout_of {
    ($c_type:literal, $t:ty $(, $field:literal => $offset:expr)* $(,)?) => {
        Layout { c_type: $c_type, size: size_of::<$t>(), fields: vec![$(($field, $offset)),*] }
    };
}

/// Every mirrored struct: its size and the offsets the data plane or discovery reads.
pub fn layout() -> Vec<Layout> {
    vec![
        layout_of!("union ibv_gid", ibv_gid, "global.interface_id" => offset_of!(ibv_gid_global, interface_id)),
        layout_of!("struct ibv_device", ibv_device,
            "node_type" => offset_of!(ibv_device, node_type),
            "transport_type" => offset_of!(ibv_device, transport_type),
            "name" => offset_of!(ibv_device, name),
            "dev_name" => offset_of!(ibv_device, dev_name),
            "dev_path" => offset_of!(ibv_device, dev_path),
            "ibdev_path" => offset_of!(ibv_device, ibdev_path)),
        layout_of!("struct ibv_device_attr", ibv_device_attr,
            "node_guid" => offset_of!(ibv_device_attr, node_guid),
            "sys_image_guid" => offset_of!(ibv_device_attr, sys_image_guid),
            "max_mr_size" => offset_of!(ibv_device_attr, max_mr_size),
            "vendor_id" => offset_of!(ibv_device_attr, vendor_id),
            "vendor_part_id" => offset_of!(ibv_device_attr, vendor_part_id),
            "hw_ver" => offset_of!(ibv_device_attr, hw_ver),
            "max_qp" => offset_of!(ibv_device_attr, max_qp),
            "max_qp_wr" => offset_of!(ibv_device_attr, max_qp_wr),
            "max_sge" => offset_of!(ibv_device_attr, max_sge),
            "max_cq" => offset_of!(ibv_device_attr, max_cq),
            "max_cqe" => offset_of!(ibv_device_attr, max_cqe),
            "max_mr" => offset_of!(ibv_device_attr, max_mr),
            "max_pd" => offset_of!(ibv_device_attr, max_pd),
            "max_qp_rd_atom" => offset_of!(ibv_device_attr, max_qp_rd_atom),
            "atomic_cap" => offset_of!(ibv_device_attr, atomic_cap),
            "max_srq_sge" => offset_of!(ibv_device_attr, max_srq_sge),
            "max_pkeys" => offset_of!(ibv_device_attr, max_pkeys),
            "local_ca_ack_delay" => offset_of!(ibv_device_attr, local_ca_ack_delay),
            "phys_port_cnt" => offset_of!(ibv_device_attr, phys_port_cnt)),
        layout_of!("struct ibv_port_attr", ibv_port_attr,
            "max_mtu" => offset_of!(ibv_port_attr, max_mtu),
            "active_mtu" => offset_of!(ibv_port_attr, active_mtu),
            "gid_tbl_len" => offset_of!(ibv_port_attr, gid_tbl_len),
            "port_cap_flags" => offset_of!(ibv_port_attr, port_cap_flags),
            "max_msg_sz" => offset_of!(ibv_port_attr, max_msg_sz),
            "pkey_tbl_len" => offset_of!(ibv_port_attr, pkey_tbl_len),
            "lid" => offset_of!(ibv_port_attr, lid),
            "sm_lid" => offset_of!(ibv_port_attr, sm_lid),
            "lmc" => offset_of!(ibv_port_attr, lmc),
            "active_width" => offset_of!(ibv_port_attr, active_width),
            "active_speed" => offset_of!(ibv_port_attr, active_speed),
            "phys_state" => offset_of!(ibv_port_attr, phys_state),
            "link_layer" => offset_of!(ibv_port_attr, link_layer),
            "flags" => offset_of!(ibv_port_attr, flags),
            "port_cap_flags2" => offset_of!(ibv_port_attr, port_cap_flags2),
            "active_speed_ex" => offset_of!(ibv_port_attr, active_speed_ex)),
        layout_of!("struct ibv_context_ops", ibv_context_ops,
            "poll_cq" => offset_of!(ibv_context_ops, poll_cq),
            "post_send" => offset_of!(ibv_context_ops, post_send),
            "post_recv" => offset_of!(ibv_context_ops, post_recv)),
        layout_of!("struct ibv_context", ibv_context,
            "ops" => offset_of!(ibv_context, ops),
            "ops.poll_cq" => offset_of!(ibv_context, ops) + offset_of!(ibv_context_ops, poll_cq),
            "ops.post_send" => offset_of!(ibv_context, ops) + offset_of!(ibv_context_ops, post_send),
            "cmd_fd" => offset_of!(ibv_context, cmd_fd),
            "async_fd" => offset_of!(ibv_context, async_fd),
            "num_comp_vectors" => offset_of!(ibv_context, num_comp_vectors),
            "mutex" => offset_of!(ibv_context, mutex),
            "abi_compat" => offset_of!(ibv_context, abi_compat)),
        layout_of!("struct ibv_pd", ibv_pd, "handle" => offset_of!(ibv_pd, handle)),
        layout_of!("struct ibv_mr", ibv_mr,
            "pd" => offset_of!(ibv_mr, pd),
            "addr" => offset_of!(ibv_mr, addr),
            "length" => offset_of!(ibv_mr, length),
            "handle" => offset_of!(ibv_mr, handle),
            "lkey" => offset_of!(ibv_mr, lkey),
            "rkey" => offset_of!(ibv_mr, rkey)),
        layout_of!("struct ibv_cq", ibv_cq,
            "channel" => offset_of!(ibv_cq, channel),
            "handle" => offset_of!(ibv_cq, handle),
            "cqe" => offset_of!(ibv_cq, cqe),
            "mutex" => offset_of!(ibv_cq, mutex),
            "cond" => offset_of!(ibv_cq, cond),
            "async_events_completed" => offset_of!(ibv_cq, async_events_completed)),
        layout_of!("struct ibv_qp", ibv_qp,
            "pd" => offset_of!(ibv_qp, pd),
            "send_cq" => offset_of!(ibv_qp, send_cq),
            "srq" => offset_of!(ibv_qp, srq),
            "handle" => offset_of!(ibv_qp, handle),
            "qp_num" => offset_of!(ibv_qp, qp_num),
            "state" => offset_of!(ibv_qp, state),
            "qp_type" => offset_of!(ibv_qp, qp_type),
            "mutex" => offset_of!(ibv_qp, mutex),
            "cond" => offset_of!(ibv_qp, cond),
            "events_completed" => offset_of!(ibv_qp, events_completed)),
        layout_of!("struct ibv_qp_cap", ibv_qp_cap, "max_inline_data" => offset_of!(ibv_qp_cap, max_inline_data)),
        layout_of!("struct ibv_qp_init_attr", ibv_qp_init_attr,
            "send_cq" => offset_of!(ibv_qp_init_attr, send_cq),
            "srq" => offset_of!(ibv_qp_init_attr, srq),
            "cap" => offset_of!(ibv_qp_init_attr, cap),
            "qp_type" => offset_of!(ibv_qp_init_attr, qp_type),
            "sq_sig_all" => offset_of!(ibv_qp_init_attr, sq_sig_all)),
        layout_of!("struct ibv_global_route", ibv_global_route,
            "flow_label" => offset_of!(ibv_global_route, flow_label),
            "sgid_index" => offset_of!(ibv_global_route, sgid_index),
            "hop_limit" => offset_of!(ibv_global_route, hop_limit),
            "traffic_class" => offset_of!(ibv_global_route, traffic_class)),
        layout_of!("struct ibv_ah_attr", ibv_ah_attr,
            "dlid" => offset_of!(ibv_ah_attr, dlid),
            "sl" => offset_of!(ibv_ah_attr, sl),
            "static_rate" => offset_of!(ibv_ah_attr, static_rate),
            "is_global" => offset_of!(ibv_ah_attr, is_global),
            "port_num" => offset_of!(ibv_ah_attr, port_num)),
        layout_of!("struct ibv_qp_attr", ibv_qp_attr,
            "path_mtu" => offset_of!(ibv_qp_attr, path_mtu),
            "qkey" => offset_of!(ibv_qp_attr, qkey),
            "rq_psn" => offset_of!(ibv_qp_attr, rq_psn),
            "sq_psn" => offset_of!(ibv_qp_attr, sq_psn),
            "dest_qp_num" => offset_of!(ibv_qp_attr, dest_qp_num),
            "qp_access_flags" => offset_of!(ibv_qp_attr, qp_access_flags),
            "cap" => offset_of!(ibv_qp_attr, cap),
            "ah_attr" => offset_of!(ibv_qp_attr, ah_attr),
            "alt_ah_attr" => offset_of!(ibv_qp_attr, alt_ah_attr),
            "pkey_index" => offset_of!(ibv_qp_attr, pkey_index),
            "max_rd_atomic" => offset_of!(ibv_qp_attr, max_rd_atomic),
            "max_dest_rd_atomic" => offset_of!(ibv_qp_attr, max_dest_rd_atomic),
            "min_rnr_timer" => offset_of!(ibv_qp_attr, min_rnr_timer),
            "port_num" => offset_of!(ibv_qp_attr, port_num),
            "timeout" => offset_of!(ibv_qp_attr, timeout),
            "retry_cnt" => offset_of!(ibv_qp_attr, retry_cnt),
            "rnr_retry" => offset_of!(ibv_qp_attr, rnr_retry),
            "alt_timeout" => offset_of!(ibv_qp_attr, alt_timeout),
            "rate_limit" => offset_of!(ibv_qp_attr, rate_limit)),
        layout_of!("struct ibv_sge", ibv_sge, "length" => offset_of!(ibv_sge, length), "lkey" => offset_of!(ibv_sge, lkey)),
        layout_of!("struct ibv_mw_bind_info", ibv_mw_bind_info, "mw_access_flags" => offset_of!(ibv_mw_bind_info, mw_access_flags)),
        layout_of!("struct ibv_send_wr", ibv_send_wr,
            "next" => offset_of!(ibv_send_wr, next),
            "sg_list" => offset_of!(ibv_send_wr, sg_list),
            "num_sge" => offset_of!(ibv_send_wr, num_sge),
            "opcode" => offset_of!(ibv_send_wr, opcode),
            "send_flags" => offset_of!(ibv_send_wr, send_flags),
            "imm_data" => offset_of!(ibv_send_wr, imm_data),
            "wr" => offset_of!(ibv_send_wr, wr),
            "wr.rdma.remote_addr" => offset_of!(ibv_send_wr, wr) + offset_of!(ibv_send_wr_rdma, remote_addr),
            "wr.rdma.rkey" => offset_of!(ibv_send_wr, wr) + offset_of!(ibv_send_wr_rdma, rkey),
            "wr.atomic.rkey" => offset_of!(ibv_send_wr, wr) + offset_of!(ibv_send_wr_atomic, rkey),
            "wr.ud.remote_qkey" => offset_of!(ibv_send_wr, wr) + offset_of!(ibv_send_wr_ud, remote_qkey),
            "qp_type.xrc.remote_srqn" => offset_of!(ibv_send_wr, qp_type) + offset_of!(ibv_send_wr_qp_type, xrc_remote_srqn),
            "bind_mw" => offset_of!(ibv_send_wr, ext),
            "bind_mw.bind_info" => offset_of!(ibv_send_wr, ext) + offset_of!(ibv_send_wr_bind_mw, bind_info),
            "tso.mss" => offset_of!(ibv_send_wr, ext) + offset_of!(ibv_send_wr_tso, mss)),
        layout_of!("struct ibv_wc", ibv_wc,
            "status" => offset_of!(ibv_wc, status),
            "opcode" => offset_of!(ibv_wc, opcode),
            "vendor_err" => offset_of!(ibv_wc, vendor_err),
            "byte_len" => offset_of!(ibv_wc, byte_len),
            "imm_data" => offset_of!(ibv_wc, imm_data),
            "qp_num" => offset_of!(ibv_wc, qp_num),
            "src_qp" => offset_of!(ibv_wc, src_qp),
            "wc_flags" => offset_of!(ibv_wc, wc_flags),
            "pkey_index" => offset_of!(ibv_wc, pkey_index),
            "slid" => offset_of!(ibv_wc, slid),
            "sl" => offset_of!(ibv_wc, sl),
            "dlid_path_bits" => offset_of!(ibv_wc, dlid_path_bits)),
    ]
}

#[cfg(all(test, target_arch = "aarch64", target_os = "linux", target_env = "gnu"))]
mod tests {
    use super::*;

    /// The numbers a C program printed for rdma-core 50.0 on Spark A (aarch64, glibc), pinned so
    /// that a change to a mirror is caught even where no compiler or header is installed.
    #[test]
    fn the_mirrors_have_the_layout_measured_on_spark_a() {
        let size = |c_type: &str| layout().into_iter().find(|l| l.c_type == c_type).unwrap_or_else(|| panic!("{c_type}")).size;
        let measured = [
            ("union ibv_gid", 16),
            ("struct ibv_device", 664),
            ("struct ibv_device_attr", 232),
            ("struct ibv_port_attr", 56),
            ("struct ibv_context_ops", 256),
            ("struct ibv_context", 336),
            ("struct ibv_pd", 16),
            ("struct ibv_mr", 48),
            ("struct ibv_cq", 136),
            ("struct ibv_qp", 168),
            ("struct ibv_qp_cap", 20),
            ("struct ibv_qp_init_attr", 64),
            ("struct ibv_global_route", 24),
            ("struct ibv_ah_attr", 32),
            ("struct ibv_qp_attr", 144),
            ("struct ibv_sge", 16),
            ("struct ibv_mw_bind_info", 32),
            ("struct ibv_send_wr", 128),
            ("struct ibv_wc", 48),
        ];
        for (c_type, bytes) in measured {
            assert_eq!(size(c_type), bytes, "{c_type}");
        }
        assert_eq!(layout().len(), measured.len(), "a mirror without a measured size");
        let offset = |c_type: &str, field: &str| {
            layout().into_iter().find(|l| l.c_type == c_type).and_then(|l| l.fields.into_iter().find(|f| f.0 == field)).map(|f| f.1)
        };
        assert_eq!(offset("struct ibv_context", "ops.poll_cq"), Some(96));
        assert_eq!(offset("struct ibv_context", "ops.post_send"), Some(208));
        assert_eq!(offset("struct ibv_device_attr", "vendor_part_id"), Some(100));
        assert_eq!(offset("struct ibv_device_attr", "phys_port_cnt"), Some(227));
        assert_eq!(offset("struct ibv_port_attr", "link_layer"), Some(46));
        assert_eq!(offset("struct ibv_send_wr", "wr.rdma.rkey"), Some(48));
        assert_eq!(offset("struct ibv_qp", "qp_num"), Some(52));
        assert_eq!(offset("struct ibv_mr", "rkey"), Some(40));
    }
}
