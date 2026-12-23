# V2 RDMA transport: a TCP transport, the verbs data plane and the link benchmark

Status of the transport seam of TP = 2 ([ADR-009](ADRs/ADR-009-tp2-connectx7-gpu-rdma.md), [ROADMAP.md](ROADMAP.md)
§11 track 1) as implemented in `crates/sparkplug-tp`: branch `feat/v2-rdma-transport-prep`, 2026-12-21, and the
RDMA data plane of `feat/w6-tp2-dataplane`, 2026-12-22, on top of the collectives of
[V2_TP2_NOTES.md](V2_TP2_NOTES.md). Everything ran on the CPU of Spark A. **Spark A has no RDMA device, no byte
crossed a cable, and no time below is a measurement of the ConnectX-7 link**: the times are of threads or
processes on one machine. The crate still depends on `libc` alone and links neither `libibverbs` nor
`libnccl`, with or without the `rdma` feature. Nothing in the engine depends on it.

**Tags.** As in ADR-009, with one reading that matters here:

| Tag | In this document |
|---|---|
| `[MEASURED: …]`, `[MEASURED-CPU: …]` | a run on Spark A. For a test: its name. For a time: a release build of `sparkplug-tp-bench`, run as §4.3 says. **Every time is of two processes or threads of one machine, never of the link**, and the machine is shared with other workers: medians repeat from run to run, the far tail does not (§4.4) |
| `[ESTIMATE]` | arithmetic on figures from elsewhere, said where they come from |
| `[ASSUMPTION]`, `[UNVERIFIED: …]`, `[GATE]` | as in ADR-009 |

**What was done, in short.**

- **`TcpTransport`**: the `Transport` of ADR-009 between processes, on one machine or two. There is one
  `TCP_NODELAY` connection per pair of ranks. A put is one `sendmsg` straight from the caller's buffer, and a
  receive thread `recv`s the payload straight into the mailbox. A handshake refuses a peer with another
  plan, and a dead peer ends a wait at once. The transport runs the tests of the mock fabric and the
  collectives bit for bit, in one process and between two (§2, §5).
- **`RdmaTransport`** (feature `rdma`, off by default): the RDMA WRITE data plane of ADR-009 for two ranks
  (§3.4). It registers the exchange window, connects one reliable queue pair per rail, and posts each
  exchange as a payload write followed by a flag write, from the caller or from a proxy thread that watches
  doorbells a CUDA kernel can ring. It is code that has met **no real adapter**: Spark A has none (§3.3), so
  its tests run on a mock verbs provider that is strict about the rules of `verbs.h` (§3.5).
- **The declarations under it** are `#[repr(C)]` mirrors of `<infiniband/verbs.h>`, whose 241 sizes, offsets
  and constants match the installed rdma-core 50.0 header `[MEASURED:
  "every_mirror_has_the_size_and_offsets_of_the_installed_header"]`, and a discovery of Mellanox adapters in
  the manner of `ibv_devinfo` (§3.1, §3.2).
- **`sparkplug-tp-bench`**: ping-pong and all-reduce latency and payload rate between two ranks, with every
  exchange checked bit for bit, over TCP, over RDMA, over the mock fabric and over the mock adapters (§4).
- **Loopback TCP, pinned to four X925 cores, has two settings worth knowing** `[MEASURED: §4.3]`:
  - G-T1's exchange, a 36,864 B all-reduce, takes **9.7–9.8 µs at the median with a polling receive thread**
    (p99.9 80–155 µs).
  - It takes **10.3 µs with a sleeping one** (p99 11.8 µs, p99.9 13.5 µs).
  - A message of 4 B goes one way in 3.4–3.5 µs, and 1 MiB moves at 73–75 Gb/s.
  - The mock fabric, the same protocol with no socket, takes 5.8 µs for the all-reduce.

  None of this is gate G-T1, which is an RDMA exchange inside a CUDA Graph between two machines (§4.4). The
  all-reduce figures were measured before #114, when a sample was one call on a rank; a sample is now the mean of
  the two ranks' calls (§4.1), and they have not been measured again.

## 1. What exists

| File | What it holds |
|---|---|
| `src/tcp/mod.rs` | `TcpTransport`, `TcpOptions`, `RecvMode`, `pin_current_thread`: connection set-up, receive threads, waits, faults |
| `src/tcp/wire.rs` | the hello and the frame header, byte by byte; `digest_of` |
| `src/tcp/mailbox.rs` | the receive mailbox: two slots and a reader count per (source rank, channel) |
| `src/tcp/tests.rs` | 34 tests over 127.0.0.1 inside one process (plus 11 in `wire` and `mailbox`) |
| `tests/tcp_two_process.rs` | 7 tests in which each rank is its own process |
| `src/verbs/ffi.rs` (feature `rdma`) | mirrors of 19 structs and unions of rdma-core 50.0's `verbs.h`, its constants, the function types, `post_send` and `poll_cq` through the context's function table, `layout()`, `constants()` |
| `src/verbs/mod.rs` (feature `rdma`) | `Verbs`: 18 functions resolved by name; `discover()`: PCIe functions, verbs devices, ports, GIDs, the rails that are up |
| `src/verbs/window.rs` (feature `rdma`) | `Window`, `Layout`: the registered memory of a rank and what a message looks like in it |
| `src/verbs/rail.rs` (feature `rdma`) | `RailSpec`, `RailEnd`: one adapter port, its queue pair, the write to itself, the two writes of a message |
| `src/verbs/transport.rs` (feature `rdma`) | `RdmaTransport`, `RdmaOptions`, `Posting`: start, put and get, the proxy, faults |
| `src/verbs/mock.rs` (feature `rdma`) | `Net`: a verbs provider inside the process |
| `tests/verbs_layout.rs` (feature `rdma`) | 241 `_Static_assert`s against the installed header, and a check that a wrong number fails |
| `tests/rdma_mock.rs` (feature `rdma`) | 30 tests of the data plane, two ranks on mock adapters |
| `tests/fixture_step.rs` | the decode step of the engine's tiny fixture on two ranks: over the mock fabric, over TCP in threads and in two processes, and with the feature `rdma` over the data plane on mock adapters ([V2_TP2_NOTES.md](V2_TP2_NOTES.md) §4.5) |
| `tests/fixture_fallback.rs` | the same step over the same transports, when the link is lost or brings what cannot be used ([V2_TP2_NOTES.md](V2_TP2_NOTES.md) §4.6) |
| `src/bench.rs` | `Case`, `Pattern`, `run`, `Summary`: the measurement, over any `Transport` |
| `src/histogram.rs` | `Histogram`: the samples of a run of any length in 114 KiB |
| `src/bin/sparkplug-tp-bench.rs` | the binary: one command for two processes, or `--listen` / `--connect` for two machines |
| `tests/bench_binary.rs` | 13 tests of the binary as a user runs it, 15 with the feature `rdma` |

## 2. The TCP transport

### 2.1 Connections and the handshake

- Rank `r` of `world` dials ranks `0..r` at the addresses it is given and accepts ranks `r + 1..world` on its
  listener. This gives one connection per pair, and for two ranks it is `TcpTransport::leader(&listener)` and
  `TcpTransport::follower(addr)`. Dialing retries until `connect_timeout` (10 s by default), so the ranks
  may start in any order. A connection that ends before the answer is dialed again too. It is not a refusal,
  which comes with a hello: the rank was restarted, the port was another process's for a moment, or this
  rank's hello came late `[MEASURED: "a_connection_that_ends_before_the_answer_is_dialed_again"]`. On one
  machine a rank that dials before anyone listens can be connected to itself. It hears its own hello, which is
  no answer, and dials again `[MEASURED: "a_rank_that_hears_its_own_hello_dials_again"]`.
- `connect_timeout` bounds dialing, accepting and the hellos together. An answer that comes byte by byte does not
  get more of it `[MEASURED: "an_answer_that_trickles_in_does_not_stretch_the_connect_timeout"]`.
- Each side sends a 64-byte hello (§2.2). The acceptor answers before it compares, so a dialer it refuses
  still learns what it expected.
- The hello compares the format version, the world, the mailboxes per peer, the values per mailbox, the
  payload byte order, and a 32-byte digest that the caller chooses. The digest is the place for ADR-009's
  "payload hash, engine version, kernel build, plan digest".
- Any difference refuses the connection on both sides, and the error names the first difference, e.g.
  `values per mailbox differs: 9216 here, 4 there` `[MEASURED: "mismatched_peers_do_not_connect",
  "a_peer_with_another_digest_is_refused_on_both_sides"]`. Another format version is refused as soon as the
  first six bytes are there, without waiting for the rest of a hello that may be shorter `[MEASURED:
  "another_version_of_the_format_is_refused_on_both_sides_at_once"]`.
- `wire::digest_of` hashes byte strings into a digest (four FNV-1a lanes). It checks agreement; it does not
  protect against an adversary.
- A client that connects and sends something else than a hello of this format (a port scanner) is dropped,
  and the listener keeps waiting for the real rank `[MEASURED:
  "a_stray_client_does_not_take_the_place_of_a_rank"]`. A stale benchmark is not dropped but refused: what begins
  with `SPTP` comes from a rank, and if this side cannot read it or it holds another digest, the start ends on
  both sides.
- A connection that its rank has left by the time the listener reads it is passed over. A rank that ended while
  the others are still waited for may come again, and takes its place `[MEASURED:
  "a_rank_that_has_left_does_not_take_its_place",
  "a_rank_that_comes_again_takes_the_place_of_its_dead_connection"]`.
- Accepted connections introduce themselves side by side: the listening rank reads all of them without
  blocking. One that says nothing, or stops in the middle of a hello, delays nobody. It is dropped after
  `hello_timeout` (2 s by default), and at most 64 wait at a time; beyond that the one that has been quiet
  the longest makes room `[MEASURED: "a_silent_connection_does_not_block_the_rendezvous",
  "silent_connections_do_not_block_a_mesh", "an_accepted_connection_has_its_own_time_for_its_hello",
  "a_flood_of_silent_connections_is_bounded"]`. Before 2026-12-22 the hellos were read one at a time, each
  with the whole connect timeout, and one silent client kept every rank out (review finding P2-21).
- An `accept` that fails (the connection is gone again, no descriptor is left) is retried until
  `connect_timeout`; the last such error is named if a rank does not arrive. One free descriptor per peer is
  enough `[MEASURED: "a_leader_that_runs_out_of_descriptors_accepts_when_it_has_one_again"]`.
- The wait for a rank lasts until `connect_timeout`: a connection that ends before its hello is a stray client to
  the handshake, or a rank that dials again. A caller that started the rank and saw it end can say so, and its
  reason ends the wait and is the error (`TcpTransport::establish_unless`, `leader_unless`; the test is
  `the_wait_for_a_rank_ends_when_its_caller_says_that_it_will_not_come`).
- The listener is polled without blocking and gets its own mode back at the end `[MEASURED:
  "the_listener_is_left_as_it_was_found"]`.

### 2.2 The bytes

```text
frame header (32 B)                       hello (64 B)
 0..4   "SPTP"                             0..4   "SPTP"
 4..6   format version (1)                 4..6   format version (1)
 6..8   kind: 1 data, 2 abort, 3 bye       6..8   kind: 16 hello (dialer), 17 welcome (acceptor)
 8..12  channel                            8..12  rank of the sender
12..16  values in the payload             12..16  world
16..24  sequence number (the flag)        16..20  mailboxes per peer and direction
24..32  zero                              20..24  values per mailbox
                                          24      payload byte order: 1 little, 2 big
                                          25..32  zero
                                          32..64  digest chosen by the caller
```

- Header and hello fields are little-endian.
- The payload is the sender's FP32 values as they lie in memory. The hello carries the byte order, so two
  machines that differ in it refuse each other; both Sparks are little-endian.
- The receiver checks every header before it touches a mailbox. It rejects an unknown kind, reserved bytes
  that are not zero, a control frame with fields set, a channel or size outside the geometry agreed in the
  hello, and a sequence number that does not advance the mailbox. A violation cuts the connection, and
  waits on that peer end with `TpError::Protocol`. The zero bytes of a hello are checked as well `[MEASURED:
  "a_hello_that_uses_a_reserved_byte_is_refused"]`.

### 2.3 No staging on either side

- **put** sends the header from the stack and the caller's values from where they lie: two buffers, one
  `sendmsg(MSG_NOSIGNAL)`, continued where it stopped after a partial write. Nothing is staged or
  converted in user space; the kernel copies into the socket buffer.
- **Receive.** One thread per connection plays the part of the adapter's DMA engine. It reads a header, then
  `recv`s the payload straight into the mailbox slot it names: no buffer in between. It raises the
  mailbox's flag last.
- **get** copies the slot into the caller's buffer, as `MockEndpoint::get` does.
- A message is therefore copied three times by CPUs: into the sender's socket buffer, out of the receiver's
  socket buffer into the slot, and out of the slot. On the device, an RDMA WRITE of ADR-009 is copied by no
  CPU.

### 2.4 The mailbox: two slots and a reader count

On the device a mailbox is a region that an adapter writes, then a flag. Here the writer is a thread that
receives into the region, and the readers (`get`, `peek`) are other threads, so a slot must never be read
while it is written. Each mailbox therefore has two slots:

- Message `n` goes into slot `n mod 2`, and `published` counts complete messages.
- A reader loads `published`, raises that slot's reader count and loads `published` again. If it moved, the
  reader lets go and takes the newer message.
- The writer of message `n + 2`, the next one into the same slot, first waits until the slot's reader count
  is zero.
- All of these are sequentially consistent. Of a reader's raise and the writer's last look at the count,
  one comes first, and either way no slot is read while it is written (the argument is in `mailbox.rs`)
  `[MEASURED: "readers_never_see_a_message_that_is_being_written", 60,000 messages, 3 readers]`.

A reader never waits for the writer. `peek` during a long receive returns the previous message whole
`[MEASURED: "peek_returns_the_newest_whole_message_while_messages_stream_in"]`. The cost is twice the
mock's receive memory: `(world − 1) · channels · 2 · capacity` FP32 values per rank, allocated zeroed, so
that pages are backed only where messages land.

To callers the semantics are the mock's:

- `get` waits for exactly its sequence number.
- A flag already past it is a protocol error, and so is a flag that moves during the copy (the producer
  broke the reuse rule).
- Sequence numbers start at 1 and must grow per mailbox. A `get` for number 0, which no message has, is a
  protocol error on every transport between ranks.
- The abort flag is sticky.

The collectives' two-bank protocol (V2_TP2_NOTES §3.3) runs over it unchanged `[MEASURED:
"a_loop_over_one_exchange_point_is_bit_exact_over_tcp", 3,000 rounds in each receive mode;
"the_collectives_are_bit_exact_between_processes"]`.

### 2.5 Waiting

| Setting (`TcpOptions`) | Choices | Library default | Benchmark default |
|---|---|---|---|
| `recv` | `Block`: the receive thread sleeps in `recv(MSG_WAITALL)` and costs a wake-up per message. `Spin`: it polls `recv(MSG_DONTWAIT)` and costs one core per connection (ADR-009's pinned proxy thread) | `Block` | `--recv spin` |
| `spin` | how long a `get` spins on its flag before it sleeps on a condition variable that the receive threads ring; `Duration::MAX` spins for the whole wait. A ring costs one atomic load while nobody sleeps | 200 µs | `--spin-us forever` |
| `recv_cpu` | a CPU for every receive thread of the rank; `pin_current_thread` pins the caller | none | `--pin MAIN,RECV` |

The library defaults keep tests and a CPU fallback from burning cores. The benchmark defaults are the
lowest median, and §4.3 shows they are not the tightest tail.

`Duration::MAX` means no bound in every option and every wait `[MEASURED: "waits_without_end_are_allowed"]`. A
`send_timeout` of zero would let no write block at all, and is refused before anyone is dialed.

### 2.6 Faults

| Event | What the ranks see | Test |
|---|---|---|
| `abort()` on one rank | On both ranks every wait ends with `Aborted` and every put is refused. The abort frame never waits for the send lock: a put stuck on a peer that stopped reading sends it when its own frame is out. For room in a full socket it waits 250 ms at most; then the connection is cut, which ends the peer's waits too | `an_abort_crosses_the_link_and_ends_a_wait_on_the_other_side`; `an_abort_crosses_the_process_boundary`; `an_abort_does_not_wait_for_a_put_stuck_on_a_peer_that_stopped_reading` (abort returns in under 0.5 s while a 32 MB put is blocked); `an_abort_posted_during_a_put_is_never_lost` (100 rounds); `an_abort_and_a_close_do_not_wait_for_room_in_a_full_socket` |
| The peer process dies (`SIGKILL`) | Waits on it end at once with `Unavailable("rank 1 is gone: …")`; what arrived before stays readable | `a_killed_peer_ends_the_wait_at_once` |
| `sever()`, the cable pull of the fallback tests | Both sides `Unavailable` at once; puts fail once the local send buffer is full; memory stays readable | `a_severed_link_ends_waits_at_once_on_both_sides_and_keeps_what_arrived` |
| `close(timeout)` | Bye in both directions, then `Ok` once every peer has said Bye, else an error naming the peer that did not (or why it is gone). The Bye waits for room in a full socket no longer than `timeout` | `close_is_orderly_and_a_drop_ends_the_peers_waits`, `close_after_a_lost_link_reports_the_loss_at_once`, `an_abort_and_a_close_do_not_wait_for_room_in_a_full_socket` |
| Drop | Bye, best effort, then the sockets are shut down and the threads joined | same |
| The peer stops reading but its socket stays up | A put fails after `send_timeout` (10 s): each `sendmsg` may block that long, so a frame whose start still fitted fails after at most twice that. A wait ends with `Timeout`, as with the mock | no test of its own. Run against the old, blocking abort, the stuck-put test waited 60.3 s with a `send_timeout` of 30 s: twice the timeout |
| A malformed frame | `Protocol` on that peer; the connection is cut | `wire` tests for what is refused; the cut has no test of its own |

A lost link is not an abort: the transport reports it, and the leader decides, as with the mock fabric.

Where TCP differs from the RDMA design: it **tells** the receiver that a connection is gone. A peer behind
an RDMA WRITE that dies leaves a flag that never comes, and the wait runs into its iteration budget
(ADR-009, grill question 5). The TCP transport is therefore no test of that budget; the mock fabric's
timeouts remain its test.

### 2.7 What stands in for what

| RDMA design of ADR-009 | TCP transport |
|---|---|
| one reliable connected queue pair per rail; the write of the payload precedes the write of the flag | one TCP connection per pair of ranks; in-order delivery, and the flag is raised after the payload is in |
| the adapter writes registered memory | a receive thread writes the mailbox slot |
| a proxy thread that posts the writes, pinned, spinning | `RecvMode::Spin` with `recv_cpu`: one spinning core per connection |
| queue pair numbers, rkeys and addresses exchanged out of band at bring-up | the hello: geometry and digest, nothing to register |
| a dead peer: no flag, the wait's budget runs out | a dead peer: `Unavailable` at once |

`RdmaTransport` keeps such a TCP connection beside its queue pairs, idle during a step, for the start and for
faults (§3.4).

## 3. The `rdma` feature

### 3.1 The declarations and their check

- `verbs::ffi` mirrors 19 structs and unions of rdma-core 50.0's `verbs.h`: the device, device and port
  attributes, the GID, the context and its function table, the PD, MR, CQ and QP with their attributes, the
  SGE, the send work request and the work completion. Enumerations are plain integers, so a value that a
  later rdma-core adds reads as a number, not as undefined behaviour.
- `ibv_post_send` and `ibv_poll_cq` are inline functions in the header. They call through the context's
  function table, and `ffi::post_send` and `ffi::poll_cq` do the same, at offsets 208 and 96 of `struct
  ibv_context` on aarch64.
- **The check.** `tests/verbs_layout.rs` turns `ffi::layout()` into one `_Static_assert` per size and offset
  (159 of them) and `ffi::constants()` into one per enumeration value and flag (82), and compiles them with
  `cc -fsyntax-only` against `<infiniband/verbs.h>`. A second test checks that an offset off by one fails. On
  Spark A all 241 hold `[MEASURED: cargo test -p sparkplug-tp --features rdma --test verbs_layout, rdma-core
  50.0-2ubuntu0.2]`.
  - Without a compiler or the header the test says so and passes. `SPARKPLUG_TP_REQUIRE_VERBS_H=1` makes
    that a failure.
  - The sizes are also pinned by a unit test for such machines.
  - This settles "the function-table offsets of rdma-core" on ADR-009's list of what is unverified, for the
    header of rdma-core 50.0 on aarch64. That the library agrees with its own header is the ABI promise of
    `libibverbs.so.1`, which no test here sees.
- **The verbs.** `Verbs::load` resolves 18 functions through `dl::Library`:
  - the device list, device names and GUIDs;
  - open and close;
  - the queries of device, port and GID;
  - alloc and dealloc of the PD, reg and dereg of the MR, create and destroy of the CQ and the QP, and
    modify of the QP.

  A library that lacks one is reported at load, and the provider probe asks for the same 18 `[MEASURED:
  "the_probe_asks_for_the_functions_that_are_loaded_and_no_others"]`. Nothing is linked:
  `tests/no_link_dependency.rs` passes with the feature on, and the binary's dynamic section names `libgcc_s`,
  `libm` and `libc` only `[MEASURED: "the_binary_links_no_provider", with and without the feature]`.

### 3.2 Discovery

`verbs::discover()`, printed by `sparkplug-tp-bench devinfo`, reads two sources. Opening a device to query it
is read-only: no protection domain, no registration, nothing sent.

- **sysfs.** Every PCIe function of vendor `0x15b3` under `/sys/bus/pci/devices`, with:
  - its address, its model from the device id, its driver and NUMA node;
  - its current and maximum link speed and width, and the line rate they give (GT/s × lanes × 128/130 from
    8 GT/s on);
  - the network and RDMA devices bound to it.
- **libibverbs.** Every device with:
  - its node GUID, firmware, vendor and part id, and limits (QPs, CQs, MRs, SGEs, MR size);
  - every port's state, MTU, link layer and rate;
  - every port's GID table, with the RoCE type and network device from sysfs.

`Discovery::rails()` lists the rails that are up: every ConnectX-7 port that is active, is Ethernet and has a
RoCE v2 address. The benchmark takes the first one unless told otherwise.

The provider probe of the default build decides without opening a device: it reads each device's PCI id from
sysfs, plans TP = 2 on the ConnectX-7 devices only, and otherwise says `NoConnectX7(names)`. Before 2026-12-22
any RDMA device was taken for a rail, another adapter or Soft-RoCE included (review finding P3).

A **ConnectX-7** is device id `0x1021` (vendor part id 4129) of vendor `0x15b3`, "MT2910 Family
[ConnectX-7]" `[MEASURED: /usr/share/hwdata/pci.ids on Spark A]`. Every id in the model table matches that
file.

ADR-009 expects two RDMA devices per QSFP cage, `rocep1s0f0` and `roceP2p1s0f0`, each behind its own PCIe
Gen5 x4 link `[UNVERIFIED in ADR-009]`. The unit test runs discovery over a fake sysfs tree of that shape and
gets `32.0 GT/s PCIe x4 (126.0 Gb/s line rate)` for each. That is the ceiling of one rail before PCIe
protocol overhead, next to the 92–98 Gb/s reported for `ib_write_bw` `[ESTIMATE: 32 GT/s × 4 × 128/130]`.

### 3.3 What Spark A shows

`[MEASURED: sparkplug-tp-bench devinfo, release, --features rdma, 2026-12-21]`:

```text
PCIe functions of vendor 0x15b3 (Mellanox): none
libibverbs: libibverbs.so.1
verbs devices: none
ConnectX-7 devices: none, so the RDMA data plane cannot start here and the plan is TP = 1
```

Without the feature, `devinfo` prints the provider probe: `verbs: Ready(… devices: [], dmabuf_mr: true)`,
`nccl: Missing(…)`, `plan for two ranks: Tp1(NoRdmaDevice)`. The kernel has `mlx5_core`, `mlx5_ib`,
`ib_core`, `ib_uverbs` and `rdma_cm` loaded, and `/sys/class/infiniband` is empty.

rdma-core 50.0 ships the `librxe` provider. Soft-RoCE would give a verbs device over the Realtek port
(`enP7s7`), on which the data plane could run through the kernel before a ConnectX-7 shows up. It needs root
(`rdma link add`) and was not attempted. With it, `sparkplug-tp-bench --transport rdma --rail rxe0` is the
first thing to run.

### 3.4 The data plane

`RdmaTransport` implements `Transport` for two ranks: `leader(&verbs, &listener, &options)` and
`follower(&verbs, addr, &options)`, like the TCP transport. `RdmaOptions` names the rails (at most four), the
mailboxes with the rail each one uses, who posts, the adapter's persistence, the timeouts and the digest. A
persistence outside the fields of a queue pair is refused, and so is an acknowledgement timeout of 0: to an adapter
that is a wait without end, in which no write fails.

**The exchange window** is one page-aligned, private mapping per rank. Every rail registers it whole, with
local and remote write access; the CUDA backend can register the same pages with `cudaHostRegister`. A forked
child does not inherit it (`MADV_DONTFORK`), so its pages stay this process's pages.

```text
header        one 128 B line each: abort word, self-test word, one greeting word per rail
doorbells     8 B per mailbox: the sequence number of the newest message in its send area
per mailbox   send area      [ descriptor line ][ payload, padded to a line ]
              receive area   [ descriptor line ][ payload, padded to a line ][ flag line ]
```

- The descriptor holds the sequence number and the number of FP32 values.
- A message of the decode step has four values more than its exchange, a seal of 16 B
  ([V2_TP2_NOTES.md](V2_TP2_NOTES.md) §3.1). To the transport they are values like the others. `step::mailboxes`
  makes room for them; the window sizes below do not count them.
- For the step graph's 222 mailboxes (111 exchange points, two banks) and the default deployment the window
  is 62.9 MB: 0.13% more than the plan accounts for, which counts no descriptors `[MEASURED:
  "the_window_of_the_step_graph_has_the_size_the_plan_accounts_for"]`. That is with the exchanges as ADR-009
  first had them. A step that rounds like the engine carries two sums behind every latent MoE
  ([V2_TP2_NOTES.md](V2_TP2_NOTES.md) §4.5), and the plan then accounts for 86.4 MB, or 88.3 MB when all eight
  slots draft, and 176.7 MB for the 16 slots and 32 rows that a step program takes since c533a09. The capacity of a
  mailbox is a number in `RdmaOptions`; no code depends on it.

**Sending** is three steps in the sender's own memory: payload, descriptor, then the doorbell with `Release`.
A kernel's epilogue does the same with `st.release.sys` and needs no call into the library `[MEASURED:
"a_kernel_sends_and_receives_through_the_window_alone", a host thread in the kernel's place]`. Whoever posts
then hands the adapter one chain of two writes on one reliable queue pair:

1. descriptor and payload, as one RDMA WRITE into the peer's receive area;
2. the sequence number into the peer's flag, inline in the work request, with a completion.

The queue pair delivers in order and the region is registered without relaxed ordering, so the flag publishes
the message.

**Who posts** is a choice:

- `Posting::Direct`: the thread that calls `put`. For host code and link measurements. Nobody watches the
  adapter between two calls, so a rank learns of a failed last write only by its next call or by `close`. A drop
  waits for the adapter too, at most `send_timeout`, and says nothing of what it finds.
- `Posting::Proxy { cpu }`: the pinned thread of ADR-009. It spins over the doorbells, one load per idle
  mailbox, and polls completions. It ends after an abort or a failure and gives its core back, before the
  transport is dropped. The loss of the peer is such a failure. No write tells of it while no doorbell rings, so the
  proxy looks at the control connection whenever an idle round gives its time slice away: it ends when the
  connection is lost, or when the peer has said goodbye and let go of its end. For a peer that has said goodbye
  and waits in `close` it goes on.

**Receiving.** `get` spins on the flag, then copies the message out between two looks at the descriptor. A
write lands front to back, so a payload that changed under the reader shows a changed descriptor at the second
look. A message that was overwritten, or a flag that came before its message, is a `Protocol` error and never
a wrong value. `peek` returns `None` while a newer message is landing.

**A send area is free** when the adapter has completed the message in it. `put` waits for that, and the proxy
holds back a doorbell that rings earlier. A kernel may refill the area as soon as the peer has answered: the
peer then has the message. This rests on the peer's adapter: if an acknowledgement is lost, the sender's
adapter reads the area again and repeats the packets, and the receiving side must acknowledge them as
duplicates without writing them a second time `[ASSUMPTION: how a reliable connection treats duplicates; to be
checked at bring-up]`.

**Start.**

1. Each rail checks its port (active, Ethernet), its GID (a RoCE v2 entry, with an IPv4 address if there is
   one) and the device's limits, creates its objects, and writes one word to itself through a second queue
   pair that is connected to itself. This is the proof of the function table that ADR-009 asks for, before a
   peer is involved.
2. The ranks meet over TCP. The hello compares the caller's digest; then they compare their windows
   (mailboxes, capacities, rails) and swap queue pair numbers, packet numbers, keys, addresses, MTU and GID.
   Numbers that no peer can have (over 24 bits, an unknown MTU, a window off its line or past the end of the
   address space) are refused before they are used `[MEASURED: "a_peer_with_an_impossible_end_is_refused"]`.
3. Both connect their queue pairs at the smaller MTU, and greet each other with one write per rail. A rank has
   started when the peer's greeting is here and the peer's adapter has acknowledged its own `[MEASURED:
   "a_rank_is_connected_only_when_its_own_greeting_is_acknowledged"]`. A transport that is returned has moved data
   both ways on every rail.

**Faults.**

| Event | What the ranks see | Test |
|---|---|---|
| `abort()` on one rank | A write into the peer's abort word, which its kernels watch, and an abort frame on the control connection, for when the rail is what failed; the peer copies the second into its own abort word. Waits end with `Aborted` | `an_abort_is_written_into_the_peers_window_and_ends_its_waits`, `an_abort_without_a_rail_goes_over_the_control_connection` |
| The cable is pulled | The adapter completes the write with an error after its retries (134 ms with the default persistence of 8 attempts of 16.8 ms `[ESTIMATE: 4.096 µs · 2¹² · 8; UNVERIFIED on the ConnectX-7]`). That rank cuts the control connection, so both ranks end with `Unavailable` and the reason; what arrived stays readable | `a_cut_cable_ends_the_waits_of_both_ranks_and_keeps_what_arrived` |
| The same, in the middle of a decode loop | The leader restores the follower's state from its mirror in the window, replays and goes on alone; its output does not change (the toy session of `session.rs`) | `a_session_survives_a_cut_cable_with_its_output_unchanged` |
| The peer closes, or drops its end | `Unavailable("rank 1 has closed its end …")` for waits; messages to a peer that waits in `close` still arrive until this rank has closed too | `a_peer_that_goes_away_shows_in_polls_and_in_waits`, `a_goodbye_does_not_stop_the_messages_on_their_way_to_it` |
| A rank is dropped without `close` | The drop waits until the adapter has completed what the rank put, at most `send_timeout`, and says goodbye without waiting for an answer: the peer finds every message behind the goodbye, and what the peer still sends may not arrive. A proxy of the rank that is left ends, and its next `put` is `Unavailable("… rank 1 has closed its end …")` | `a_plain_drop_delivers_what_was_put`; in `src/verbs/transport.rs`, `the_proxy_ends_when_the_peer_is_gone` and `the_proxy_stays_for_a_peer_that_waits_in_close` |
| A descriptor that cannot be right, from a kernel | The session ends with `Unavailable` on both ranks; nothing is posted | `a_doorbell_with_an_impossible_message_is_refused` |
| The last packet of a message is lost, or a bit of it flips, behind a descriptor and a flag that are right | The transport does not see it. The benchmark does, since it checks every value. In the decode step the seal of the message is wrong: `Damaged`, and rank 0 goes on alone ([V2_TP2_NOTES.md](V2_TP2_NOTES.md) §4.6) | `the_benchmark_finds_a_torn_and_a_corrupted_message`; in `tests/fixture_fallback.rs`, `a_message_that_an_adapter_damages_changes_no_bit_of_the_generation` |
| A port that is down, no GID, too few work requests, a call that fails | An error that names the rail and the call, before a peer is waited for; nothing stays allocated | `a_rail_that_cannot_work_says_why` |

After the peer is known to be gone a wait goes on for 1 ms, since its last writes may still be on their way from
the adapter to memory.

### 3.5 The mock adapters, and what they cannot show

`verbs::mock` puts adapters behind the function table that libibverbs would fill, so the data plane runs
unchanged: the same `Verbs`, the same `ibv_post_send` through the context.

- **Strict.** Queue pair states with the exact attribute masks of `ibv_modify_qp(3)`; protection domains, keys
  (the local and the remote one differ), bounds and access rights; send-queue slots that come free only when a
  completion is polled; completion-queue overruns; the order of release, and double release. A test ends with
  `Net::check()`: no rule broken, nothing left alive.
- **Packet by packet.** A write travels in packets of the path MTU and lands word by word, front to back, at the
  post, on a thread of its own, or step by step under a test's control.
- **Faults on request.** A cut cable, calls that fail, completions that are held back, a flag that overtakes its
  payload, a lost last packet, a flipped bit.

The tests were tested: of 35 deliberate faults in the data plane (flag before payload, no wait for the
completion, a wrong packet number, a missing access right, a leaked queue pair, …) 34 make at least one test
fail `[MEASURED-CPU: 2026-12-22]`. The one that does not swaps two adjacent loads, and differs only if the
thread is preempted between them for more than a millisecond. Two bugs of the data plane were found by these
tests before it was committed: a start-up exchange that reused a mailbox too early, and a `close` that took
the peer's goodbye for a loss.

**What only hardware can show:**

- that a flag written by the adapter becomes visible to a CPU's `Acquire` load and to a GPU's `ld.acquire.sys`
  after its payload (ADR-009, grill question 3). The mock's writes are ordered by construction. Should a flag come
  early, the descriptor shows it or, in the decode step, the seal of the message: a fault and not a wrong sum;
- that a completion comes before, or after, the data is visible at the far side: the mock has no such gap;
- registration of 88 MB, or 177 MB for 16 slots, under the machine's limit on locked memory, and of the same pages
  with CUDA;
- the firmware's reading of the timeouts, congestion, PCIe limits, and every latency and rate.

### 3.6 First steps with a cable

```text
sparkplug-tp-bench devinfo                                                 # both Sparks: which rails are up
sparkplug-tp-bench --transport rdma                                        # one Spark: two ranks on one adapter
sparkplug-tp-bench --transport rdma --listen 0.0.0.0:7400 --rail rocep1s0f0  # Spark A; then on Spark B:
sparkplug-tp-bench --transport rdma --connect A:7400 --rail rocep1s0f0
```

- **G-T0**: `--pattern pingpong --sizes 4 --iters 500000000` on both, once per rail, at the same time on two
  ports of the control connection. The rates of `ib_write_bw` come from perftest.
- **G-T1's host half**: `--pattern allreduce --sizes 36864 --posting proxy --idle 220`. A host-driven exchange
  contains two copies that a CUDA graph does not have, since its kernels write and read the window themselves:
  1.8 µs into the window and 1.7 µs out of it at 36,864 B `[MEASURED-CPU: p50 on one X925 core]`.

## 4. sparkplug-tp-bench

### 4.1 What it measures

- **Ping-pong.** Rank 0 puts `n` values, rank 1 gets them and puts them back, and rank 0 compares the echo bit
  for bit. A sample is half the round trip at rank 0: the one-way time of a put and its flag, the quantity
  of ADR-009's link model.
- **All-reduce.** Both ranks call `Collectives::all_reduce` at one double-buffered exchange point (the loop of
  G-T1) with values that change every iteration, and check `p0 + p1` bit for bit. A sample is the mean of what
  the two ranks' calls of one iteration took: the time an exchange costs a step whose ranks post together. The
  call of the rank that posts later is shorter by its lateness and the other's longer by it, so one rank's calls
  alone are short and long in turn. The ranks therefore meet before every call, in a mailbox of their own, and
  tell each other what their call before took. Until #114 a sample was one call on the rank, the wait for the
  peer included: the all-reduce figures of §4.3 were taken that way and have not been measured again.
- A failed check is an error, not a sample, and ends the run. The checks run outside the timed window. The
  error of a ping-pong says what kind of fault it was, in the words of G-T0: a stale read (the message
  before), a torn one (a mix of two) or a corrupted one. The payload differs in every value from those of the
  three iterations before, so a stale message cannot pass for the right one
  `[MEASURED: "a_wrong_echo_is_an_error_that_names_the_kind_of_fault",
  "the_values_change_every_iteration_and_between_ranks"]`.
- **Samples go into a histogram, not a list**, so memory does not grow with the number of iterations. Its
  buckets are log-linear: 1 ns wide up to 511 ns, and at most 1/256 of their value above. Count, mean,
  minimum and maximum are exact; a percentile is never below the exact one and at most 0.39% above it, so a
  latency gate that the printed number passes is passed by the samples too
  `[MEASURED: "percentiles_bound_the_exact_ones_from_above"]`. The results of §4.3 were taken before
  2026-12-22 with exact percentiles.
- Every case runs on a fresh connection whose digest holds the case, so two ranks given different plans
  refuse each other at the first case `[MEASURED: "ranks_with_different_plans_refuse_each_other"]`.
- **Default sizes.** First ADR-009's exchanges at c1:
  - 4 B, a flag's worth;
  - 1,536 B, the head's candidates;
  - 9,216 B, the latent sum;
  - 36,864 B, a mixer or MLP update (G-T1);
  - 40,448 B, a draft step's exchanges together, as ADR-009 first had them;
  - 147,456 B, an update at c4, K = 2.

  Then 1 MiB and 4 MiB for the payload rate.
- **Iterations.** 20,000 up to 64 KiB, about 2 GB of payload per case above that (200 at least), and a tenth of
  that to warm up, but at most 100,000. `Gb/s` is the payload of one direction over the median sample.
- **G-T0's 10⁹ checked exchanges** are one ping-pong case of 5·10⁸ iterations, since each iteration is two
  exchanges and rank 0 checks both: `--pattern pingpong --sizes 4 --iters 500000000`.
  - On the mock fabric, pinned to two X925 cores, they took 140 s without a stale or torn read: p50 0.12 µs,
    p99.9 0.16 µs. The process held 2,516 KiB of resident memory after 5 s and at the end `[MEASURED-CPU:
    2026-12-22]`.
  - At the same time a tenth of them, 10⁸, went over the RDMA data plane on mock adapters (`--transport
    rdma-mock --posting proxy --idle 220 --iters 50000000`): 125 s, none stale or torn, p50 1.20 µs, p99.9
    2.91 µs, 2,700 KiB resident from the start to the end `[MEASURED-CPU: 2026-12-22]`.
  - Both runs exercise the harness and the protocol, not a link.
  - Over loopback TCP, at the 3.4–3.5 µs one way of §4.3, they would take about an hour `[ESTIMATE]`.

### 4.2 Usage

```text
sparkplug-tp-bench                          two processes on 127.0.0.1: this one is rank 0 and starts rank 1
sparkplug-tp-bench --listen 0.0.0.0:7400    rank 0 on this machine; prints "listening on ADDR" on stderr first
sparkplug-tp-bench --connect HOST:7400      rank 1; give it the same --pattern, --sizes, --iters and --warmup
sparkplug-tp-bench --transport mock         two threads on the in-process fabric: the floor of the protocol
sparkplug-tp-bench --transport rdma ...     the RDMA data plane, in the first three ways (§3.6)
sparkplug-tp-bench --transport rdma-mock    the RDMA data plane on mock adapters: its software path
sparkplug-tp-bench devinfo                  what this machine offers to RDMA (§3.2)

options: --pattern pingpong,allreduce  --sizes BYTES,...  --iters N  --warmup N
         --pin MAIN[,SECOND]  --peer-pin MAIN[,SECOND]  --timeout-ms N  --json  --quiet
tcp:     --recv spin|block  --spin-us N|forever
rdma:    --rail DEVICE[:PORT[:GID_INDEX]]  --peer-rail ...  --posting direct|proxy  --idle N
```

- The two `rdma` transports need a build with `--features rdma`.
- The second CPU of a pin is the receive thread's (TCP) or the proxy's (`--posting proxy`).
- **An option that the run would not use is refused**, as a usage error that names the option and what it is for:
  the rows would be those of another run than the one asked for.
  - `--recv` and `--spin-us` with any transport but `tcp`;
  - `--posting` and `--idle` with `tcp` or `mock`;
  - `--rail` and `--peer-rail` with any transport but `rdma`, `rdma-mock` included;
  - `--peer-pin` and `--peer-rail` with `--listen` or `--connect`: they are for the rank that this command starts;
  - a second CPU in `--pin` or `--peer-pin` where a rank has no second thread: `mock`, and the two `rdma` transports
    without `--posting proxy`;
  - `--listen` together with `--connect`.
- **The line of the pins.** Unless `--json` or `--quiet` is given, the lines before the table have one of the form
  `pins: rank 0 unpinned, rank 1 main 18, receive 19; timeout 10000 ms`. A command that starts rank 1 names both
  ranks. One that listens or dials knows its own pin only, gives it under its own number and leaves the other to
  the other's output: `rank 1 main 3, receive -, rank 0 as its own run says`. A second thread is named only where a
  rank has one, as `receive` or `proxy`; `-` is a thread that is not pinned.
- `--rail` defaults to the first ConnectX-7 port that is up. `--idle N` adds mailboxes that carry nothing but
  that a proxy has to watch: a step graph has 222 in all.
- `--json` prints one object per case with these fields: `transport`, `pattern`, `bytes`, `warmup`,
  `iters`, `recv`, `spin_us`, `posting`, `idle`, `min_us`, `p50_us`, `p90_us`, `p99_us`, `p999_us`, `max_us`,
  `mean_us` and `gbit_s_p50`. A field that does not apply to the transport is `null`, and so is `spin_us` when a
  wait spins to its end, the default.
- Rank 1 only echoes in ping-pong, so it prints all-reduce rows only. Of the all-reduce both ranks have the samples:
  each has the mean of the two calls.
- The exit code is 0 on success, 1 when a case fails, and 2 for a usage error or when `--transport rdma` finds no
  rail that is up or the build lacks the feature: it then prints the probe and the reason. A rail that `--rail`
  names and that is not there fails the first case. So does a rank 1 that this command started and that ends
  before it has met rank 0, also after it dialed: rank 0 does not wait for it, and the error has its exit status.
- **Two Sparks.** Run `--listen` on Spark A and `--connect` on Spark B with the address of the ConnectX-7's
  network interface. `--transport tcp`, the default, measures TCP over the cable, not RDMA. Pin with `--pin` on
  each side; `--peer-pin` applies only to the rank that one command starts, and is refused here.

### 4.3 Results on Spark A, loopback

**Conditions.**

- Spark A: GB10, aarch64, 20 cores. Cortex-X925 at 3.9 GHz are CPUs 5–9 and 15–19; Cortex-A725 at 2.8 GHz
  are CPUs 0–4 and 10–14. CPUs 0–9 share one L3 and CPUs 10–19 another.
- Software: kernel 7.0.0-1027-nvidia, rustc 1.100.1, the workspace's release profile.
- TCP buffers: `tcp_rmem` 4096 131072 33554432, `tcp_wmem` 4096 16384 4194304.
- Load: the load average was 2.0–3.9, and another worker's single-threaded process held CPU 5 at 100% during
  every run.
- Builds: the final code of this branch, 2026-12-21.
- Commands:

  ```text
  cargo build --release -p sparkplug-tp --bin sparkplug-tp-bench
  B=$CARGO_TARGET_DIR/release/sparkplug-tp-bench
  $B --json --pin 16,17 --peer-pin 18,19                              # spin receive, spin wait: the defaults
  $B --json --pin 16,17 --peer-pin 18,19 --recv block --spin-us 200   # the library's defaults
  $B --json --pin 16,17 --peer-pin 18,19 --recv block --spin-us 0     # nothing spins
  $B --json                                                           # spin, unpinned
  $B --json --transport mock --pin 16 --peer-pin 18                   # no socket
  ```

- Pinning: rank 0's main thread is on CPU 16 and its receive thread on CPU 17; rank 1's are on 18 and 19.
  All four are X925 cores of the cluster that the busy process was not on.
- Where a range is given, it spans two runs of the configuration; every other column is one run. Each cell
  gives µs at p50, then p99 and p99.9.

**Ping-pong, one way (half the round trip)** `[MEASURED]`:

| Bytes | Spin, pinned | Block + 200 µs spin, pinned | Block, nothing spins, pinned | Spin, unpinned | Mock, pinned |
|---:|---|---|---|---|---|
| 4 | 3.42–3.50 · 8.4–8.7 · 10.7–12.3 | 5.16 · 5.6 · 6.1 | 8.26 · 8.9 · 13.8 | 5.89 · 7.6 · 63.8 | 0.14 · 0.2 · 0.2 |
| 1,536 | 3.86–5.00 · 8.9–9.1 · 11.6–13.4 | 5.56 · 6.0 · 6.4 | 8.80 · 9.4 · 10.6 | 7.20 · 8.8 · 63.7 | 0.34 · 0.4 · 0.4 |
| 9,216 | 4.61 · 9.7–9.8 · 12.7 | 6.44 · 7.0 · 7.4 | 9.54 · 10.2 · 10.6 | 8.93 · 10.6 · 54.9 | 1.66 · 1.7 · 2.3 |
| 36,864 | 6.78–6.81 · 10.5–12.5 · 15.0–17.2 | 8.83 · 9.4 · 9.9 | 11.74 · 12.4 · 13.0 | 10.66 · 15.3 · 66.9 | 5.09 · 5.2 · 5.9 |
| 40,448 | 7.14–7.27 · 12.6–14.7 · 16.9–17.9 | 9.14 · 9.7 · 10.2 | 12.06 · 12.8 · 13.2 | 10.95 · 14.4 · 55.2 | 5.72 · 6.2 · 6.5 |
| 147,456 | 18.96–19.08 · 26.8–84.4 · 31.3–136.9 | 19.17 · 20.4 · 29.9 | 22.45 · 24.2 · 167.2 | 26.07 · 32.0 · 86.7 | 19.50 · 20.2 · 20.5 |

**All-reduce, one call at one double-buffered exchange point** `[MEASURED]`. Measured before #114: a sample here is
one call on a rank, and not the mean of the two ranks' calls that the tool takes now (§4.1). The all-reduce rows of
the payload table below, and the all-reduce figures of the placement runs and of §4.4, are of the same runs. None
has been measured again:

| Bytes | Spin, pinned | Block + 200 µs spin, pinned | Block, nothing spins, pinned | Spin, unpinned | Mock, pinned |
|---:|---|---|---|---|---|
| 4 | 5.31–5.50 · 13.0–13.6 · 15.2–16.0 | 5.95 · 6.4 · 8.0 | 8.82 · 14.1 · 14.9 | 7.97 · 18.3 · 20.4 | 0.16 · 0.2 · 0.3 |
| 1,536 | 5.98–6.14 · 14.1–16.4 · 30.2–150.8 | 6.21 · 6.8 · 8.4 | 9.04 · 10.0 · 11.1 | 11.49 · 23.2 · 154.1 | 0.51 · 0.6 · 0.6 |
| 9,216 | 6.99–7.07 · 16.2–16.5 · 155.9–157.6 | 7.26 · 8.2 · 10.5 | 9.98 · 11.1 · 12.3 | 11.38 · 30.8 · 33.8 | 1.65 · 1.8 · 3.3 |
| **36,864** | **9.71–9.79** · 19.0–20.6 · 80.0–155.2 | **10.34** · 11.8 · **13.5** | 13.12 · 14.6 · 18.5 | 13.62 · 28.3 · 174.6 | 5.84 · 7.2 · 9.3 |
| 40,448 | 10.22–10.27 · 19.2–21.3 · 39.3–159.5 | 10.85 · 12.3 · 13.8 | 13.42 · 15.2 · 22.7 | 13.57 · 28.5 · 45.8 | 6.40 · 7.9 · 10.7 |
| 147,456 | 31.34–32.05 · 40.9–41.5 · 43.5–59.3 | 31.01 · 41.4 · 302.6 | 33.92 · 159.9 · 361.9 | 43.57 · 70.9 · 158.1 | 22.91 · 24.4 · 30.2 |

**Payload rate**: p50 in µs, then Gb/s of one direction at p50 `[MEASURED]`:

| Case | Spin, pinned | Block + 200 µs spin | Block, nothing spins | Spin, unpinned | Mock |
|---|---|---|---|---|---|
| ping-pong 1 MiB | 111.97–115.46 · 72.7–74.9 | 120.72 · 69.5 | 119.67 · 70.1 | 191.63 · 43.8 | 139.62 · 60.1 |
| ping-pong 4 MiB | 756.18–781.54 · 42.9–44.4 | 855.92 · 39.2 | 874.04 · 38.4 | 1,187.65 · 28.3 | 574.09 · 58.4 |
| all-reduce 1 MiB | 352.24–374.61 · 22.4–23.8 | 356.08 · 23.6 | 360.69 · 23.3 | 410.90 · 20.4 | 214.54 · 39.1 |
| all-reduce 4 MiB | 1,930.45–1,992.16 · 16.8–17.4 | 1,909.97 · 17.6 | 1,903.30 · 17.6 | 1,760.99 · 19.1 | 1,091.54 · 30.7 |

**Placement.** Three more runs of the spin configuration ran pinned to CPUs 6–9, the X925 cores of the
cluster that the busy process was on `[MEASURED]`:

- The medians of small messages barely moved: 4 B ping-pong 3.73–3.78 µs, the 36,864 B all-reduce 10.86–10.93
  µs.
- The payload rate fell by a quarter: ping-pong of 4 MiB took 1,042–1,062 µs (31.6–32.2 Gb/s), against
  756–782 µs on the quiet cluster.

**Block receive above 128 KiB.** Ping-pong of 262,144 B, three runs each, pinned to CPUs 16–19 `[MEASURED]`:

- Spin receive gives p50 27.9–28.3 µs and p99 35.5–36.5 µs.
- Block receive gives p50 86.2–88.9 µs, minimum 27.2–27.8 µs and p99 321.7–369.8 µs.
- On CPUs 6–9 it is 32.5–33.0 µs against 91.6–93.3 µs.

So the fast path exists in blocking mode, and in these runs most exchanges missed it. The regime belongs to
the connection, not to the size: in an earlier check (before the last change to the abort path, which the
receive path does not touch), each of three blocking configurations ran three times at 262,144 B. In each,
two runs had p50 30.8–35.5 µs and the third 88.4–102.1 µs. One blocking case of 147,456 B had p50 96.4 µs where
the others had 19–23 µs. Whether the cause is the receive window, the acknowledgements, or the wake-ups of
`MSG_WAITALL` is not investigated.

**The software path of the RDMA data plane.** On mock adapters a write is two memory copies, so what is left at
4 B is the code of `RdmaTransport` around it. Ping-pong of 4 B, one way at p50, both ranks in one process, pinned
to CPUs 16–19 on a machine with a load average of 21 `[MEASURED-CPU: 2026-12-22]`:

| Transport | p50 |
|---|---:|
| the mock fabric, no verbs at all | 0.13 µs |
| `rdma-mock`, direct posting | 0.97 µs |
| `rdma-mock`, a proxy per rank | 0.56 µs |
| `rdma-mock`, a proxy per rank that also watches 220 idle mailboxes | 0.81 µs |

- The proxy is faster than direct posting here because it polls the completion while the rank already waits for
  the answer. The mock's own checks are part of all three `rdma-mock` figures.
- The soak of §4.1 ran the last setting on CPUs 6–9 beside the other soak and had 1.20 µs. Take the table as an
  order of magnitude: the code around a post costs about a microsecond or less, next to the 8.7 µs that ADR-009
  assumes for the link and its proxy.
- Larger messages say nothing about the data plane: the mock copies word by word, and 36,864 B take it 26–29 µs.

### 4.4 What the numbers say, and what they do not

- **Medians mostly repeat; the far tail does not.** The two final runs of the spin configuration agree
  within 6.4% at p50 in 15 of 16 cases; in the 16th, the 1,536 B ping-pong, they differ by 30% (3.86 and
  5.00 µs).
  - Three earlier runs of that configuration were taken before the last change to the abort path, which the
    receive path does not touch. Two of them agree with the final runs within about 10%.
  - The third had ping-pong medians up to 36,864 B that were 40–80% higher (5.86 µs at 4 B), while its
    all-reduce medians agreed within 10%.
  - p99.9 moved by up to a factor of 5 between the two final runs (36,864 B all-reduce: 80.0 and 155.2 µs).
    On a shared machine with spinning threads, a tail is a sample of the neighbours.
- **Spin receive buys the median; block receive buys the tail.** Polling `recv` saves 0.6 µs on the G-T1
  exchange (9.7–9.8 against 10.3 µs) and 1.7 µs on a 4 B ping-pong. Up to 40 KB, sleeping in `recv` with the
  wait spinning gave the tightest distributions of all; on the G-T1 exchange its p99.9 is 13.5 µs against
  80–155 µs. Why polling widens the tail is not investigated. Up to 40 KB, `--recv block --spin-us 200`,
  which is the library's default, is the better setting on this machine. Above about 128 KiB it is not
  (§4.3).
- **Pinning matters more than either.** Unpinned, the same code takes 13.6 µs at the median for the G-T1
  exchange, with a p99.9 of 175 µs.
- **The protocol is cheap; the socket is not.** On the mock fabric (same `Collectives`, same checks, no
  socket) the G-T1 exchange takes 5.8 µs: two copies of 36 KB, the sum and the hand-off between threads.
  Loopback TCP adds 3.9–4.5 µs to that at the median. For 4 B it adds 5.2–5.8 µs: per side, one `sendmsg`,
  two `recv`s and the kernel's TCP path in between.
- **The link model.** ADR-009 gives the RDMA link with its proxy 8.7 µs one way plus 3.0 µs of rail time
  for a 36,864 B write: 11.7 µs `[ESTIMATE from ADR-009's ASSUMPTIONS]`. Loopback TCP, with no adapter, no
  wire and no PCIe, takes 6.8 µs one way for that message. A TCP fallback across the cable adds the adapter,
  the wire and the far kernel to that. Whether it stays under ADR-009's break-even, a base time of 72 to 114 µs
  for the message and its flag, is unmeasured: it needs Spark B.
- **Not G-T1.** For scale only: on loopback, block receive meets G-T1's numbers (median 10.3 µs ≤ 15,
  p99.9 13.5 µs ≤ 40), and polling receive meets the median but not the tail. The gate asks for a one-shot
  all-reduce **over RDMA, inside a CUDA Graph, between two Sparks**, with a GPU at each end. None of those took
  part here, and a host TCP path adds host round trips that ADR-009's design avoids.
- **Payload rate.** One loopback direction carries 73–75 Gb/s at 1 MiB and 43–44 Gb/s at 4 MiB. A 4 MiB
  frame is larger than the largest send buffer that `tcp_wmem` allows; that this causes the drop is not
  verified. The mock, two copies in sequence by two threads, carries 58–61 Gb/s at these sizes. Large
  all-reduces run both directions at once through one memory system and reach 17–24 Gb/s each way.

## 5. Tests

| Where | Tests | What they hold |
|---|---:|---|
| `src/tcp/tests.rs`, `wire.rs`, `mailbox.rs` | 45 | put and get in both receive modes; the protocol checks; abort, sever, close, drop; the stuck put and the lost abort; an abort and a close with a full socket; reuse of a mailbox reported, not summed; peek during streaming; 3,000 rounds of one exchange point bit for bit in each mode; reduce-scatter and all-gather; a 3-rank mesh with both algorithms; 1M-value messages; mismatched peers, another format version too; a stray client; silent connections, one, many and in a mesh; a connection that ends before the answer; a rank that hears itself, that has left, that comes again; an answer that trickles in; the listener's mode; connect timeouts; a wait for a rank that its caller ends; waits without end; a send timeout of zero; a long sleeping wait woken; thread pinning; the wire format, reserved bytes included; the slot protocol, and a reader that panics |
| `tests/tcp_two_process.rs` | 7 | each rank its own process: messages of every size on every channel with the byte counters; the collectives bit for bit; an abort across processes; a killed peer; a refused digest; reduce-scatter's half bytes; a leader without a free descriptor, which then gets one |
| `tests/bench_binary.rs` | 13 (15 with `rdma`) | the binary in both receive modes, as a table and as JSON; `--listen` / `--connect`; different plans refused; the mock; `rdma` and `devinfo`; more iterations than can be counted; usage errors, an option that the run would not use among them; whose pins a rank knows; a rank that gives up, and one that ends before it dials; no provider linked; with the feature also the mock adapters with both ways of posting, and a rail that is not there. The binary has one unit test of its own: a rank that ended after it dialed is not waited for |
| `src/bench.rs` | 7 | the summary, the values, both patterns on the mock, a wrong echo is an error that names the fault; a median of 0 ns; more iterations than can be counted; an all-reduce sample is the exchange, whichever rank is behind |
| `src/histogram.rs` | 7 | the buckets partition the range; percentiles against sorted samples of three distributions, at the ranks that rounding could move, and outside 0 to 1; a run in parts; 10⁹ samples |
| `src/verbs/*`, `tests/verbs_layout.rs` (feature `rdma`) | 24 | sizes, offsets and constants against the header; discovery over a fake sysfs tree; models, rates and the choice of the GID; a device that does not open, two of one name, a query that fails; a library without the functions; agreement with the provider probe; the window's areas, its size against the plan, a message through it, a word outside it, a child that does not inherit it; the names and ends of rails, and an end that no peer can have; the proxy gives its core back, ends when the peer is gone, and stays for a peer that waits in `close` |
| `tests/fixture_step.rs` | 8 | the engine's decode step on two ranks, 80 generations of 256 tokens over the mock fabric and four of them over TCP, between two processes and over the data plane on mock adapters, posted by the caller and by the proxy: every bit of one rank, and the engine's tokens |
| `tests/fixture_fallback.rs` | 14 (15 with `rdma`) | a generation that rank 0 finishes alone: the link cut, a message damaged or the ranks apart on the mock fabric; a replay that fails on one rank; a closed connection and a killed follower over TCP; a cut rail and a damaged message on mock adapters, with both ways of posting |
| `tests/rdma_mock.rs` (feature `rdma`) | 30 | messages of every size on every mailbox, both ways of posting; the protocol checks; waits without end; a greeting that is not acknowledged; the collectives bit for bit; thousands of rounds of one exchange point; a message packet by packet; overwritten and overtaken messages; peek against a writer that does not wait; reuse of a send area; aborts, a cut cable, a lost peer, a goodbye; a plain drop that delivers what was put; the fallback of the toy session; two rails; a kernel's use of the window; every refusal at start; MTU and GID; all 222 mailboxes in flight |

Repeated runs with no failure `[MEASURED]`, each a test binary run on its own, three at a time, one of the
three squeezed onto two A725 cores, while other workers loaded the machine (2026-12-22):

| Test binary | Runs | Load average |
|---|---:|---|
| the library, `tcp::` only | 151 | 11–16 |
| `tcp_two_process` | 1,006 | 11–16 |
| `bench_binary` | 520 | 16–23 |
| `rdma_mock` | 83 | 16–23 |

Before the last two fixes below, 162 more runs of `rdma_mock` and 7 of `fixture_step` with the feature `rdma`
(load average 40–47) had no failure either. Such runs found three faults, all fixed:

- The `close` bug of §3.5.
- A rank that the leader had dropped gave up instead of dialing again. It showed through a test that relied on
  a port staying free (2 of 178 runs).
- A leader needed a second descriptor for each peer. With only one left it admitted a rank and then reset the
  connection (1 of 774 runs; the test now frees exactly one descriptor and fails every time on the old code).

Two more bugs of the TCP transport were found while its tests were written, and fixed before the first commit:

- A `close` after a lost peer deadlocked on its own lock. The two-process test of a killed peer hung.
- An `abort` could wait the whole send timeout behind a stuck put. This was found in review; the stuck-put
  test fails on the old code after 60 s.

## 6. Not done, not verified

- **The RDMA data plane has met no adapter.** Spark A enumerates no ConnectX-7 (§3.3), and Soft-RoCE needs root
  and was not tried. §3.5 lists what the mock adapters cannot show, §3.6 what to run first.
- **No GPU has touched the window.** Registering it with `cudaHostRegister`, and the prologue and epilogue that
  read and write it, belong to the CUDA backend. The layout they need is `verbs::window::Layout`; host threads
  have played their part.
- **NCCL's GPU-initiated path** (ADR-009's other data plane) is probed for and not written. `plan` never chooses it:
  only `plan_measured` does, on a measurement of both data planes in which it is faster, and no such measurement
  exists.
- Nothing ran on two Sparks: the `--listen` / `--connect` pair has run on 127.0.0.1 only.
- **Unexplained.** Two effects of §4.3–4.4 are measured and not understood:
  - the slow regime of blocking receive above about 128 KiB;
  - the wider tail of polling receive.
- **No GPU.** The TCP path moves host memory. For TP = 2 on the GPU it would need copies between the device
  and the host at every exchange, which ADR-009's design exists to avoid. It is a test substrate and the
  shape of a CPU fallback, not a plan.
- **Out of the engine.** Nothing in the engine uses the transport. ADR-009 keeps the crate out until G-T0.
