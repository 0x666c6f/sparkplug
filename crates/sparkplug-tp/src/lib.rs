//! sparkplug-tp: tensor parallelism over two DGX Sparks (ROADMAP.md §11 track 1, ADR-009) —
//! the transport seam, and everything about TP = 2 that a CPU can settle.
//!
//! Nothing in the engine depends on this crate yet, and nothing in it needs a GPU or a link:
//!
//! - [`dl`] and [`provider`]: `libibverbs` and `libnccl` are found with `dlopen` at run time.
//!   The crate links neither; a machine without them, or without an RDMA device, gets a
//!   [`provider::Plan::Tp1`] and a reason.
//! - [`transport`]: the [`Transport`] trait — put a partial result into a peer's registered
//!   memory and raise a sequence flag; spin on the own flag — with an in-process fabric that
//!   stands in for the ConnectX-7 link. The flag is an `AtomicU64` stored with `Release` and
//!   loaded with `Acquire`: the host analogue of `st.release.sys` and `ld.acquire.sys`.
//! - [`allreduce`], [`session`] and [`projection`]: the one-shot and ring all-reduce, a toy
//!   rank-split decode loop that falls back to one rank after a fault, and the step-time model
//!   behind the first figures of ADR-009.
//! - [`rankview`]: the rank views of every tensor of NemoChonk-Nano-95B-A7B — which rows,
//!   columns, experts and state each rank computes — with the bytes a rank holds and the bytes
//!   it streams per step, and the exchange points of the step graph.
//! - [`collective`]: all-reduce, reduce-scatter and all-gather of two ranks as one
//!   double-buffered state machine per exchange point, over any [`Transport`].
//! - [`seal`]: four words behind the values of a message, by which the receiver knows one that was
//!   damaged on its way and a peer that no longer computes what it does. The decode step seals all
//!   it sends; either fault ends in the fallback, as a lost link does.
//! - [`simlink`]: a two-rank loopback in virtual time, for timing that must not depend on the
//!   machine a test runs on.
//! - [`rankops`]: the CPU reference of the operations a rank view cuts, on one rank and on two.
//!   `tests/parity.rs` holds the two against each other.
//! - [`step`], [`fixture`] and [`scalar`]: the whole decode step of the engine's tiny fixture — its
//!   weights, its number formats, its drafter — on one rank or on two over any [`Transport`].
//!   `tests/fixture_step.rs` holds one rank to values recorded from the engine and two ranks to
//!   one: gate G-T2 on a CPU.
//! - [`mirror`]: the follower's half of the recurrent state on the leader, every 64 tokens. With it
//!   the leader finishes a request alone if the follower is lost in the middle of it.
//!   `tests/fixture_fallback.rs` does that at every message of a generation: gate G-T5 on a CPU.
//! - [`overlap`]: a step on one time axis — kernels at the roofline, exchanges over the link —
//!   under the blocking schedule of ADR-009 and under one that hides exchanges behind work.
//! - [`measured`]: the same on the kernel times of today's engine, measured on one Spark, with its
//!   two lanes: what a second Spark would make of the step there is.
//! - `tcp` (Linux): `TcpTransport`, the [`Transport`] between processes — loopback or LAN —
//!   with one `TCP_NODELAY` connection per pair of ranks, frames sent from the caller's buffer
//!   and received straight into the mailbox, a handshake that refuses a peer with another plan,
//!   and prompt errors when a peer dies. The CPU stand-in for the RDMA WRITE data plane.
//! - `verbs` (feature `rdma`, off by default): the RDMA WRITE data plane. `RdmaTransport` is the
//!   [`Transport`] over one reliable queue pair per rail, posted by the caller or by a pinned
//!   proxy thread that watches the doorbells a CUDA kernel can ring. Under it are the mirrors of
//!   `<infiniband/verbs.h>`, still loaded with `dlopen`, and the discovery of adapters in the
//!   manner of `ibv_devinfo`; beside it is a mock verbs provider, on which its tests run.
//! - [`bench`](mod@bench): ping-pong and all-reduce timing over any [`Transport`], every exchange checked;
//!   the `sparkplug-tp-bench` binary runs it between two processes.
//! - [`histogram`]: the distribution of any number of samples in 114 KiB, with exact counts and
//!   percentiles within 0.39%, for the 10⁹ exchanges of gate G-T0.
//!
//! What these found is in `docs/V2_TP2_NOTES.md` and `docs/V2_RDMA_TRANSPORT.md`;
//! `examples/tp2_report.rs` prints the figures of the first.
pub mod allreduce;
pub mod bench;
pub mod collective;
pub mod dl;
pub mod fixture;
pub mod histogram;
pub mod measured;
pub mod mirror;
pub mod overlap;
pub mod projection;
pub mod provider;
pub mod rankops;
pub mod rankview;
pub mod scalar;
pub mod seal;
pub mod session;
pub mod simlink;
pub mod step;
#[cfg(target_os = "linux")]
pub mod tcp;
pub mod transport;
#[cfg(all(target_os = "linux", feature = "rdma"))]
pub mod verbs;

pub use allreduce::{all_reduce, Algorithm};
pub use collective::{Collectives, Op};
pub use histogram::Histogram;
#[cfg(target_os = "linux")]
pub use tcp::{RecvMode, TcpOptions, TcpTransport};
pub use transport::{Fabric, Link, Loopback, MockEndpoint, Transport};
#[cfg(all(target_os = "linux", feature = "rdma"))]
pub use verbs::{RailSpec, RdmaOptions, RdmaTransport};

use std::fmt;
use std::time::Duration;

/// Errors of a transport, and of what it carries.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TpError {
    /// The flag of `(src, channel)` did not reach `seq` in time.
    Timeout { src: usize, channel: usize, seq: u64, waited: Duration },
    /// The sticky abort flag is up: the session has left TP = 2.
    Aborted,
    /// A sequence number or a size broke the exchange protocol.
    Protocol(String),
    /// No provider, no device or no peer.
    Unavailable(String),
    /// Message `seq` of `(src, channel)` is not what rank `src` sent, though its flag is right ([`seal`]).
    Damaged { src: usize, channel: usize, seq: u64 },
    /// Message `seq` of `(src, channel)` came as it was sent, from a rank that has computed something else
    /// than this one where both must have the same ([`seal`]).
    Diverged { src: usize, channel: usize, seq: u64 },
}

impl fmt::Display for TpError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(self, f)
    }
}
impl std::error::Error for TpError {}
