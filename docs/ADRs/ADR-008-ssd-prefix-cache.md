# ADR-008: A crash-safe persistent SSD prefix cache — hash-chained prefix nodes in an append-only log behind an fsync'd manifest

**Status:** accepted (2026-12-21), decided on the maintainer's behalf in a non-interactive session; amended
(2026-12-22: the end of a prompt is stored too, format version 2; the store opens beside the weights;
2026-12-23: a damaged record costs what hangs from it, not the whole restore; a damaged manifest costs the frames it
hits, and a write that finds no room costs its transaction). The answers of
[Adversarial Grill-Me Q&A](#adversarial-grill-me-qa) are the decisions; overturning one means changing its
answer and the consequences listed under it. Roadmap: [ROADMAP.md](../ROADMAP.md) §11, Version 2 Track 2
(`--ssd-cache DIR`).

With `--ssd-cache DIR`, the 64-token prefix grid of finished requests is **spilled** to SSD as **prefix
nodes**: one **KV strip** (the KV rows and indexer keys of 64 consecutive positions) per grid position, plus
a GDP checkpoint at the positions the prefix cache already treats as restore points: some on the grid, and
one directly before the last token of every prompt. A node is named by a **prefix key**, a SHA-256 chained
over a **namespace** digest (artifact UUID, state geometry, backend, build, router) and the token ids, 64 at
a time; nodes therefore form a radix tree with a 64-token stride in which conversations sharing a prefix
share its nodes. Bytes are appended to **log segments** with `O_DIRECT`; an entry exists only once an
fsync'd **manifest** transaction names it; every read is checked (CRC32C, identity, BLAKE3, the token ids
themselves) before it reaches a slot. After a restart the first request of a conversation is an **SSD
restore** instead of a cold prefill, and a crash at any instant loses at most what was not yet acknowledged
— it never yields a wrong restore.

Tags as in [SPEC.md](../SPEC.md): `[MEASURED: src]`, `[TOOL]`, `[ESTIMATE: derivation]`, `[ASSUMPTION]`,
`[UNVERIFIED]`, `[GATE]`. This ADR adds no number without one.

## Context

- **The prefix cache dies with the process.** ADR-006 keeps slots in RAM. A restart — an upgrade, a
  configuration change, a device fault (`Failed` is terminal and the process exits, ARCHITECTURE.md
  §7.1), a power cut — turns every conversation into a cold prefill: 5,633 tokens cost 1.61 s at the
  prefill gate `[ESTIMATE: 5,633 ÷ 3,500 tok/s]`, a full 131,072-token context 37.4 s
  `[ESTIMATE: 131,072 ÷ 3,500]`. As measured today M1's prefill is slower than the gate: 7.9 s for 5,960
  tokens `[MEASURED: ROADMAP.md status, G-P1]`. (That was before M1's performance pass. G-P1 passes since
  5743359: [M1_NOTES.md](../M1_NOTES.md) §1.)
- **The state is two kinds of bytes** (ADR-006): positional KV rows and indexer keys, 5,940 B per token
  `[TOOL]`, valid for any continuation; and cumulative GDP state, 28,409,856 B per copy `[TOOL]`, valid at
  exactly one position. A prefix can be resumed only where a GDP checkpoint exists.
- **The drive.** One NVMe SSD holds the root filesystem, `/tmp` and everything else: model
  `ESL01TBTLCZ-27J2-TYN`, 931.5 GiB, ext4 mounted `rw,relatime` (no `discard`), 4,096 B filesystem
  blocks, 512 B logical blocks, a volatile write cache (`write back`), 337,494,028 KiB (321.9 GiB) free
  at 63 % used `[MEASURED: lsblk, /sys/block/nvme0n1/queue, findmnt, stat -f, df, 2026-12-21]`.
- **What it can do**, 1 GiB of incompressible data, one run each
  `[MEASURED: dd on Spark A, 2026-12-21]`:

  | | Throughput |
  |---|---:|
  | Sequential write, `O_DIRECT`, 16 MiB blocks, `fdatasync` at the end | **3.2 GB/s** |
  | Sequential write, buffered, 16 MiB blocks, `fdatasync` at the end | 1.7 GB/s |
  | Sequential read, `O_DIRECT`, 16 MiB / 1 MiB blocks | 6.8 / 4.2 GB/s |
  | 4 KiB append with `O_DSYNC` (the cost of one small `fdatasync`) | 0.60 ms each (64 in 38.2 ms) |

  A 1 GiB burst sits inside whatever fast write buffer the drive has; the sustained rate once that is
  exhausted is `[UNVERIFIED]`. A spill is at most a few hundred MB, separated by idle time, so the burst
  figure is the one that applies.
- **Unified memory.** The page cache competes with the GPU for the same 128 GB; Spark A Track 2 measured
  −22.06 GiB of resident page cache from dropping streamed pages (SPEC.md §13). A persistent store must
  not grow the page cache.
- **The c1 step has no slack.** 0.17 ms of a 19.48 ms step at the best measured acceptance (SPEC.md
  §4.3), and the bench metric includes TTFT. Nothing the SSD prefix cache does may sit on the step path.
- **All 20 cores implement SHA-256 and CRC32 instructions** (`sha2`, `crc32` in `/proc/cpuinfo`)
  `[MEASURED: /proc/cpuinfo, 2026-12-21]`.

## Considered options

| Option | Why not |
|---|---|
| No persistence (version 1) | Every restart is a cold prefill of every conversation. |
| Dump whole slots at shutdown, reload at start | Survives only a graceful stop; a crash mid-dump leaves a torn file; a 131,072-token slot is a 778.6 MB write `[TOOL]` every time; nothing is shared between conversations with the same system prompt; restores whole slots only. |
| Back the KV arenas with a mapped file and let the kernel persist them | The page cache becomes the KV arena (Track 2, in reverse); the kernel writes pages in no order the engine controls, so a crash leaves a mixture of old and new KV rows with nothing to detect it by; a device allocation (the measured default, ADR-002) cannot be file-backed. |
| An embedded database: SQLite, RocksDB, LMDB | Q9 below: write amplification on 28.4 MB values, a second FFI surface, no `O_DIRECT` sequential path, page-cache growth (LMDB is a mapped file). |
| One file per GDP checkpoint and per KV strip | Q9 below: up to 180,000 files per 64 GiB, three flushes per entry, no atomic multi-entry transaction. |
| A blob store addressed by the BLAKE3 of the payload | A lookup has to be answered from the token ids *before* any state exists; state bytes of different prefixes never coincide, so content addressing dedupes nothing here. |
| Keys as the literal SHA-256 of the whole token prefix, per grid position | Q1 below: quadratic in the prompt, or needs a cloned hasher midstate that no record can carry; a record could not be checked against its parent. |
| **Hash-chained prefix nodes in an append-only segmented log, an fsync'd manifest as the only source of truth, the index in RAM** | Chosen. |

## Decision details

### What is stored

- A **prefix node** at position `P` of one specific token prefix. `P` is a multiple of 64, or a **prompt
  end**: the position before the last token of a prompt, where ADR-006 keeps a checkpoint off the grid
  (amendment of 2026-12-22). With `G` the last multiple of 64 before `P`, the node holds:
  - a **KV strip** — the token ids of positions `[G, P)`, then, for every DSA mixer and the MTP drafter
    (`kv_layers`), the KV rows and the indexer keys of those positions. They are 64, or fewer at a prompt
    end, whose record has the size of any other and zeros behind its last position. 380,416 B of payload,
    380,928 B on disk `[ESTIMATE: 64 × 4 B + 64 × 5,940 B = 380,416 B; + 256 B header, padded to 93 × 4,096
    B]`: 5,952 B per token against 5,940 B in the KV arena;
  - optionally a **GDP checkpoint** — the GDP state after exactly tokens `[0, P)` (invariant I7).
    28,413,952 B on disk `[ESTIMATE: 28,409,856 B + 256 B header, padded to 6,937 × 4,096 B]`.
- Nodes form a tree: the parent of the node at `P` is the node of the same prefix at `G`. The tree
  is **prefix-closed** (a node exists only if all its ancestors do) and **checkpoint-terminated** (every
  node has a GDP checkpoint at or below it). Both are invariants of every committed state.
- A prompt end is always a leaf, and always has a GDP checkpoint. The conversation that goes on from it hangs
  its next whole strip from `G` as well, so up to 63 positions are stored twice: 0.38 MB, beside a GDP
  checkpoint of 28.4 MB. In return no strip is ever split, and a path has one shape whoever wrote it.
- A prefix is **restorable at `P`** iff the node at `P` has a GDP checkpoint; the KV rows of `[0, P)` are
  then the KV strips on the path from the root.
- GDP checkpoints are spilled only where the prefix cache keeps a restore point at the end of a request:
  the slot's **turn checkpoints** (ARCHITECTURE.md §8.2), the prompt end among them, its **anchors**, and its
  deepest GDP checkpoint (the tail checkpoint at `floor64(context_len)`, where the next turn resumes).
  A full 131,072-token conversation is 780,140,544 B of KV strips `[ESTIMATE: 2,048 × 380,928 B]` plus
  its GDP checkpoints.

### Names

```
namespace  = SHA-256("SPKS" ‖ format version ‖ artifact UUID ‖ arch id ‖ recipe id ‖ state geometry
                      ‖ stride ‖ sorted (label, value) pairs)
key(0)     = namespace
key(P)     = SHA-256("SPKN" ‖ key(G) ‖ le32(token[G]) ‖ … ‖ le32(token[P − 1]))
             where G is the last multiple of 64 before P
```

With `serve --vision`, for a strip in which a picture has a position (2026-12-24, [P6_VISION_GPU.md](../P6_VISION_GPU.md)
§6.3). Every other strip has the key above, so what is on a drive stays valid:

```
key(P)     = SHA-256("SPKP" ‖ key(G) ‖ le32(P − G) ‖ le32(id[G]) ‖ … ‖ le32(id[P − 1])
                      ‖ for each run of positions of one picture in [G, P): le32(its first position − G) ‖ digest)
```

At the positions of a picture `id` has bit 30 set and the low 30 bits of the picture's digest, so the ids in a record are
the same in every process. They tell pictures apart almost always, and the digest in the key always.

- State geometry is `kv_layers`, `kv_row_bytes`, `index_key_bytes`, `recurrent_bytes`,
  `checkpoint_grid`. The labels are everything else the bytes of a slot depend on: the backend
  (`DeviceCaps::name`), the build, the router configuration, and with `--prefill-fp8` its classes: that
  switch computes a prompt's state with another arithmetic, and what it left must not continue without it
  (no label when it is off, so the namespaces from before the switch stand). A rebuilt binary is a different
  namespace on purpose: a kernel fix changes state bytes, and nobody remembers to bump a number (Q1).
- The build is the BLAKE3 of the running executable (`pool::this_build`), not `version+git sha` as first
  decided: `SPARKPLUG_GIT_SHA` is the last commit's also for a tree with changes on top of it, and Cargo
  does not refresh it when a commit is added to the checked-out branch. (2026-12-23: it does since 690c7d6,
  whose build script watches the branch too. The first reason holds as before.)
- Every link hashes a fixed-length input, so a collision between two different (namespace, prefix) pairs
  is a SHA-256 collision at some link. The chain costs one link — five compression calls — per 64 tokens
  and a child's key follows from its parent's.
- Only the link of a prompt end is shorter, with 1 to 63 token ids. The tag, the parent's key and the ids fill
  its input exactly, so its length says how many ids there are, and a collision is one of SHA-256 again.
- A prefix without the drafter's KV rows goes by the same tokens with the top bit of `token[0]` flipped, which
  no vocabulary uses ([Consequences](#consequences)).
- The store is one directory per namespace, so two artifacts, or the tiny fixture and the real model,
  never see each other's entries and never contend for a lock.

### Files

```
DIR/
  SPARKPLUG-SSD-PREFIX-CACHE     marker; a non-empty DIR without it is refused, never adopted
  ns-<32 hex>/                   one namespace (the first 16 bytes of its digest)
    LOCK                         flock(LOCK_EX | LOCK_NB): one process per namespace
    MANIFEST-<generation>        snapshot + appended transactions; the only source of truth
    seg-<id>.log                 log segments: append-only, written with O_DIRECT
```

(2026-12-23: a `DIR` that has nothing but `ns-*` directories and `lost+found` counts as empty, and gets the marker.)

**Record** (in a log segment). Starts on a 4,096 B boundary and occupies whole 4,096 B blocks,
little-endian:

| Offset | Size | Field | Meaning |
|---:|---:|---|---|
| 0 | 8 | `magic` | `"SPKREC\r\n"` |
| 8 | 4 | `version` | 2 (1 had no prompt ends) |
| 12 | 4 | `header_bytes` | 256 |
| 16 | 4 | `kind` | 1 = KV strip, 2 = GDP checkpoint |
| 20 | 4 | `segment_id` | the log segment this record was written to (2026-12-23: the code calls it `segment`) |
| 24 | 8 | `offset` | its own offset in that segment (a record read from the wrong place fails here) |
| 32 | 8 | `stored_bytes` | header + payload + zero padding |
| 40 | 8 | `payload_bytes` | |
| 48 | 8 | `seq` | store-wide sequence number |
| 56 | 8 | `position` | `P` |
| 64 | 32 | `namespace` | |
| 96 | 32 | `key` | `key(P)` |
| 128 | 32 | `parent` | `key(G)`, `G` the last multiple of 64 before `P` |
| 160 | 32 | `payload_blake3` | BLAKE3-256 of the payload |
| 192 | 4 | `stride` | 64 |
| 196 | 56 | reserved | zero |
| 252 | 4 | `header_crc32c` | CRC32C of bytes `[0, 252)` |

The version is part of the namespace digest too. So the files of another version are a stale namespace, which
goes when its room is needed, and never an error.

**Manifest.** A 128-byte header (magic `"SPKMAN\r\n"`, version, generation, namespace, payload sizes,
the number of snapshot frames, CRC32C) followed by frames. A frame is one transaction — marker, length,
transaction number, the next free `seq` and segment id, CRC32C over all of it — holding operations: `Put`
(kind, key, parent, position, seq, segment, offset, lengths, LRU tick), `Del` (kind, key, and the
location to punch), `Touch` (key, tick). A frame is valid or it is not; there is no partially applied
transaction. The snapshot's frames are contiguous; every frame appended after them starts on a 4,096 B
boundary, after zeros, so that an append never rewrites a block holding an acknowledged frame — a drive
that tears the block it is writing when the power goes cannot take a committed transaction with it (the
crash matrix, G-K2, found this: with frames packed, a noisy tear of the shared block lost one). The
price is one block per transaction until the next rewrite. A new generation is written as
`MANIFEST-<n>.tmp` (a snapshot of the live index), `fdatasync`, `rename`, `fsync` of the directory, and
only then is the previous generation unlinked. Behind its end the file holds storage for the frames to
come, which changes neither its length nor what a reader sees ([A full filesystem](#a-full-filesystem)).

(2026-12-23: a frame of the snapshot holds 32 operations, in the order in which their records were written. A
frame is valid as a whole or not at all, so a bad block costs the few conversations that it has records of; in an
order by position it would cost nearly all of them a KV strip. Earlier builds put 4,096 operations into such a frame,
and their generations are still read whole. A snapshot of an empty index has one frame, which keeps the next free
`seq` and segment id: no record number is used twice.)

### The commit protocol

A spill is a sequence of transactions, one per restore point in ascending order; a transaction carries
the KV strips between the deepest node already present on its path and the restore point, then that
restore point's GDP checkpoint. On the writer thread, for one transaction:

1. **Make room.** If the bytes in use plus the incoming chunk exceed the budget (or would breach the
   free-space reserve): delete stale namespaces, then choose least-recently-used GDP checkpoints and the
   KV strips no surviving GDP checkpoint needs, remove them from the RAM index, append a frame of up to
   4,096 `Del`s, `fdatasync` the manifest, and only then punch their bytes out of their log segments
   (`FALLOC_FL_PUNCH_HOLE`) and unlink log segments left with no live record; then the next frame.
2. **Write.** For each chunk (up to 32 MiB of consecutive records, filled by the engine thread): compute
   every record's BLAKE3, fill in the headers, append the chunk to the active log segment with one
   `O_DIRECT` `pwrite`. A new log segment is created, `fsync`ed and its directory `fsync`ed before any
   record in it can be committed.
3. **Make the data durable.** `fdatasync` every log segment the transaction wrote to.
4. **Commit.** Check that the transaction's parent node still exists, and that no record on its path was found
   damaged and is about to go; append one frame of `Put`s to the manifest; `fdatasync` it. This is the commit
   point.
5. **Publish.** Insert the entries into the RAM index. Only now can a lookup return them: *indexed
   implies durable*.

What a crash leaves, by where it lands:

| Crash lands… | On disk | After reopening |
|---|---|---|
| in step 1, before the `Del` frame is durable | victims intact, manifest unchanged or with a torn tail | torn tail ignored; victims still indexed and intact |
| in step 1, after it is durable, before or during the punch | victims deleted in the manifest, bytes partly present | the bytes are no live record's: punched again |
| in step 1, between two frames of `Del`s | the first victims deleted, the others intact | what no longer leads to a GDP checkpoint, or has lost a strip above it, goes too |
| in step 2 or 3 | new bytes in a log segment, no manifest entry | bytes no live record covers are truncated or punched away; the spill never happened |
| in step 4, frame partly written | data durable, frame fails its CRC | frame ignored; data reclaimed as above |
| in step 4, frame written, `fdatasync` not returned | data durable, frame durable or not | the whole transaction exists or none of it |
| after step 4 | everything durable | the transaction exists |
| during a manifest rewrite | `.tmp` partial or complete; the old generation is present until the new one is durable | the highest complete generation wins; `.tmp` removed |
| in an open, before its new generation is durable | nothing reclaimed yet | the open starts over |
| in an open, after it is durable | bytes that generation does not name, partly reclaimed | reclaimed as above |
| in an open that goes on with the old generation | that generation, with or without the `Del`s of what was lost | the open starts over |

(2026-12-23, to the row of the manifest rewrite: where the snapshot of the highest generation is damaged and the
generation before it is still there, because it could not be removed, the frames of that one are replayed first, if it
is not damaged itself. It says what the snapshot has lost. It no longer takes the place of the newest.)

The writer answers each transaction with a **receipt**: durable and in the index, or not there and not
going to be. Before it says yes it looks at the path once more, because a flush can take a while, and a reader
may have come to a damaged record above it meanwhile. A transaction fails without a crash too: refused for want
of room, left without its parent by an eviction or a damaged record, stopped by a write error. The spill hears of
it and is planned once more.

Not relying on the device: if a drive acknowledged a flush it did not perform, a committed `Put` could
name bytes that never arrived. The read path (below) rejects them; the entry is dropped, and the request
resumes before it or prefills. The same path catches bit rot, a misdirected or lost write, and a file edited by
hand.

### Opening

**Opening does not wait for the drive in sequence.** An index of 64 GiB of KV strips opens in 0.15 s
([Measured](#measured-on-spark-a)). About half of that is replaying the manifest; the rest is writing the
new generation (below) and its one flush, and that took 0.005 s on a quiet drive, 0.29 s on a busy one, and
2.2 s once. The generation cannot be put off, because nothing may be reclaimed or appended before it is durable.
But nothing needs the store before the first request. So a command opens it on a thread of its own as soon
as the artifact's header is checked, which is all the namespace needs, and joins that thread when it builds
the pool. In between it loads the weights: 1.35–1.45 s `[MEASURED: M1_NOTES.md]`. The executable is read for
its digest on that thread as well.

Take the namespace lock; pick the highest manifest generation whose header validates and whose snapshot
is complete; replay frames in order while marker, length, CRC and transaction number hold, and stop at
the first that does not; drop entries whose log segment is missing or shorter than they claim; enforce
the two tree invariants; write the result as a new manifest generation, durably; and only then remove
the old one, delete log segments no live entry names, truncate each remaining one after its last live
record and punch whatever else no live record covers. If the budget was lowered, an ordinary eviction
follows. No scan of the log, no read of any payload: opening is proportional to the manifest. Records
written after opening go to a new log segment, so a torn tail is never appended to, and the process only
ever appends to a manifest it wrote itself.

(2026-12-23: the replay no longer stops at the first frame that is not valid. Every valid frame counts, wherever it
lies, in the order of its transaction number. Nothing is written behind a frame before its flush has returned, so a
crash can tear the last frame only; an invalid one before that was acknowledged and has been damaged since, or is what
a shorter frame has left of a longer torn one. What hangs from a lost frame goes with it, by the two tree invariants,
and nothing else does. With a header whose CRC fails the frames still say what is there. Where a `Del` is lost and a
later `Put` has the same name, the later record counts and the earlier one goes. A `DIR` that gets its marker is
first made durable in the directories above it, since a power cut could take a new directory with all that was saved
in it.)

Three rules, each found by a review or by the random crash histories of G-K2:

- *A `Del` removes the record it names and what hangs below it, never anything above it.* The writer
  gives every record it removes a `Del` of its own, and it keeps a node an open transaction hangs from;
  the replay knows of no open transaction.
- *An open that cannot look deletes nothing.* A manifest is skipped only if it does not exist. Any other
  error (`EIO`, `EMFILE`, `EACCES`, `ENOMEM`), also while listing the directory, fails the open.
- *Nothing is reclaimed before the new generation is durable.* What an open reads is in the page cache,
  not necessarily on the drive. Where there is no room for a new generation, the open makes the old one
  durable instead ([A full filesystem](#a-full-filesystem)).

### Reading

A restore reads the records it needs in path order, coalescing neighbours into one `O_DIRECT` `pread`
per run (the KV strips a transaction wrote are adjacent). While the records of one run are verified, the
drive reads the next run into a second buffer (2026-12-23): the restore runs on the engine thread, and
every stream waits for it. Each record must pass, in this order: header
CRC32C; magic, version, kind; namespace; key, parent, position, `seq`, segment id and offset equal to the
index's; lengths equal to the namespace's geometry; BLAKE3 of the payload (large payloads hashed in
parallel on a small dedicated pool); and, for a KV strip, the stored token ids equal to the prompt's.
A restore in progress pins its node; a pinned node is never evicted, and with it none of its ancestors.
Only damage takes one.

A record that fails is quarantined: no later lookup returns it. It is counted and logged, and the writer thread
deletes it. With a KV strip goes everything below it, because nothing else leads there. A GDP checkpoint goes
alone. Then go the KV strips that lead to no GDP checkpoint any more.

What the damage left is used (amendment of 2026-12-23, Q13):

- **The restore goes back; it does not start over.** It goes on from the deepest restore point before the lost
  record, if that one still saves `min_gain` tokens. The KV strips up to there are verified and delivered, whichever
  restore point they were read for. What is left to read is one more GDP checkpoint, about 11 ms `[ESTIMATE:
  28.4 MB ÷ 2.5 GB/s, the rate of the restores under Measured]`, and at a prompt end its short strip.
- **It tries at most four restore points** `[ASSUMPTION: a turn leaves up to three of them next to each other on
  the drive, and the fourth is another turn's]`. If they are all lost, or none is left that saves enough, the request
  prefills.
- **A read that fails is tried once more, one record at a time.** The drive does not say which record of a run it
  could not return, and the first may be the KV strip that every conversation begins with. A record that cannot be
  read on its own either is quarantined. Only `ENOMEM` quarantines nothing: the kernel had no memory for the read and
  did not ask the drive.

### Bounded size

- `--ssd-cache-budget` (default **64 GiB** `[ASSUMPTION: about 1,100 turns of history at two GDP
  checkpoints per turn; no usage data yet]`) bounds the allocated bytes of `DIR`'s log segments at every
  instant: room is made, durably, before bytes are written.
- **LRU over restore points.** Each GDP checkpoint carries the tick of its last use (written, found
  again by a later spill, or restored). The victim is the least recently used unpinned GDP checkpoint;
  removing it removes every KV strip that no remaining GDP checkpoint lies at or below. A root strip
  shared by every conversation is the last thing to go, because it is reachable from every surviving
  restore point.
- **No write amplification.** Records are immutable and block-aligned; space returns by hole punching
  and by unlinking empty log segments. Nothing is ever rewritten.
- **Stale namespaces first.** Other `ns-*` directories of `DIR` count against the budget and are deleted
  oldest first, whole, when the active namespace needs their room — never while another process holds
  their lock, and only files of this format are removed. (2026-12-23: so they are emptied. The directory and its
  `LOCK` stay, because two processes could serve one namespace if the lock file went.)
- **A free-space reserve** (default 16 GiB): no chunk is written that would leave the filesystem with
  less, and restore points are given up for it as for the budget, also by an open. `DIR` shares the root
  filesystem on Spark A, and when others fill that, the SSD prefix cache makes way.

### A full filesystem

Sooner or later somebody fills the drive. The budget and the reserve keep the store from doing it, and do not help it
then: a deletion needs room to be recorded, and an open needs room for its new generation. Until 2026-12-22 the first
ended the writing until the next restart, and the second kept the server from starting at all (Q12). The commit protocol
is as it was. What is new:

- **A deletion can be recorded.** The manifest holds storage behind its end (`fallocate` with `FALLOC_FL_KEEP_SIZE`):
  1 MiB, on top of the budget, topped up when half of it is used and again after every deletion. A frame of 4,096 `Del`s
  takes 224 KiB, and the storage of what it names goes back before the next frame is written.
- **Without that storage nothing is given up, and nothing has failed.** A manifest may hold none: a server from before
  this wrote it, or the power went before the reservation was on the drive, and the filesystem has been full since. The
  store then refuses what it is to save and evicts nothing. A record that a reader found corrupt waits for its deletion,
  out of reach of every lookup.
- **An open goes on with the old generation** if there is no room for a new one, provided its snapshot is whole. Then
  what it has read must be on the drive before anything builds on it, and the last frame may be in the page cache only:
  the process before was killed ahead of its flush, or that flush failed, and after a flush that failed Linux takes the
  pages for written. So the open reads that frame past the page cache, with direct I/O. If the drive has it, it stays
  untouched: somebody may have been told of it, and a drive can lose the block that it is writing when the power goes.
  If not, or if nobody can tell because there is no direct I/O, the open writes it once more, in place, which needs no
  room. Then it flushes the file and the directory. What it found to be lost it appends as `Del`s. (2026-12-23: a
  look past the page cache that fails says nothing about the drive. It is tried once more, and if it fails again the
  open fails and writes nothing.)
- **A rewrite that finds no room is put off** until the manifest has grown by another 1 MiB. The LRU ticks that it would
  have taken along are kept for the next frame.
- **What was refused is tried again**, by `serve` every 30 s and once more when it stops: `SsdMonitor::retry_every` and
  `retry_now`. A command that ends by itself does not wait for room.
- **An open that lacks its last few blocks** (a new directory; a loss that must be recorded where no storage is held; a
  last frame to write again on a filesystem that writes nothing in place) fails with `SsdCacheError::Full`. The program
  goes on without the SSD prefix cache, says so at level ERROR, and `/metrics` has `writes_disabled 1`.

On a filesystem that cannot hold storage for a file the first deletion that finds no room still ends the writing, as any
write or flush does that fails otherwise (Q10).

(2026-12-23: a lack of room costs the transaction that meets it, and not the writing. This is the filesystem that took
no write where the store had seen room, under a quota or because somebody else was faster.

- A chunk that finds no room is cut off again. Something is evicted for it, and it is written once more. If that was in
  vain, because a snapshot of the filesystem holds the old blocks or somebody else took what came free, the
  transaction is refused, and so are the next one, then three, then seven and so on, without an eviction, until one
  commits.
- A transaction says how long it is when it begins. One that the budget cannot hold beside the KV strips that lead to
  it, the manifest and the other namespaces in use is refused before anything is evicted.
- No manifest frame is written before there is storage for it. A commit first takes storage for its own frame and, behind
  that, for the next deletions. A deletion that finds none all the same is not recorded: its bytes stay counted, and the
  next open may find the record again.
- Deletions are recorded in frames no longer than a quarter of the storage that the manifest holds: 4,096 `Del`s with
  the default of 1 MiB, fewer with less.
- A use of a restore point that finds no storage to be recorded in waits for the next frame.

A write or a flush that fails for another reason still ends the writing.)

### How the engine meets it

The storage engine is its own crate, `sparkplug-ssd-cache`, in two parts: a **store** that knows only
keys, token ids and bytes, and `SsdStatePool`, a decorator over any `StatePool` that connects a slot's KV
arena and GDP checkpoints to the store. `sparkplug-core` does not depend on it. The one addition to a
version 1 interface is a defaulted method, `StatePool::maintain`, called by the engine thread when it
has no active request and an empty queue. A second one came with 4f92596, `StatePool::beyond_slots`: where a
prompt would resume from what the pool has besides its slots.

- **Restore (in `acquire`, state `Restoring`).** The inner pool acquires first and reports its restore
  point `R_ram`. If the prompt leaves at least `min_gain` (128) tokens to recompute beyond it, the
  decorator walks the index along the prompt and takes the deepest restorable node `R_ssd ≤ prompt
  length − 1`. If `R_ssd ≥ R_ram + min_gain`, or if `R_ssd` is `prompt length − 1` itself, it reads and
  verifies the KV strips of `(R_ram, R_ssd]`
  and the GDP checkpoint at `R_ssd`, writes them into the slot's KV arena and state ring, commits the
  token ids, registers the state as a GDP checkpoint of the slot, and returns the lease with
  `restored_to = R_ssd`. Nothing reaches the slot unverified: KV strips are read, verified and written
  run by run, and the GDP state last, into a ring entry that is not the current one. If a record is lost
  on the way, `R_ssd` is the restore point where the store ended up ([Reading](#reading)). KV rows written
  beyond it, or before a failure that leaves none, lie beyond `context_len` and are unreachable (I3). The engine
  then prefills `[R_ssd, L − 1)`, `L` the prompt's length, exactly as after a prefix hit, so the tail recompute is the
  same ≤ 63 tokens plus what is new whenever the restore point is the prompt's turn checkpoint.
- **Spill (in `maintain`, engine idle).** `release` only marks the slot. Once the engine has been idle
  for 20 ms `[ASSUMPTION: longer than an immediate follow-up request takes to arrive]`, each `maintain`
  call does one bounded unit: plan (which nodes of the slot's history are absent from the index), or
  copy ≤ 8 MiB of KV strips or one GDP checkpoint out of the slot into a chunk — one of three
  preallocated, block-aligned 32 MiB buffers — and hand full chunks to the writer. The queue is checked
  between units, so a request arriving during a spill waits for at most one unit: one GDP checkpoint
  copy, about 3 ms `[ESTIMATE: 28.4 MB ÷ 10 GB/s]`. (2026-12-23, on the GB10 `[MEASURED]`: a GDP checkpoint
  out of device memory takes 0.50 ms and 8 MiB of KV strips 0.33 ms, and a call of `maintain` that has work
  0.49 ms at p90 and 1.06 ms at p99, over 597 calls. Not every unit is that short: of 98 GDP checkpoints in
  three runs 11 took 3.4 to 29 ms, and the first copies of KV strips after a start 17 to 52 ms. 90 requests
  that arrived while a conversation of 32,010 or of 7,990 tokens was being saved waited 0.10 ms in the
  queue, 0.48 ms at most, the same as 16 that arrived with nothing to save. One request of an earlier run
  waited 64 ms.) A spill goes on
  after a request on another slot, and is planned anew if a request took its slot or evicted one of its
  GDP checkpoints. `maintain` returns how long the engine may wait for a request before it calls again;
  `None` means that everything that can be on the drive is durable. At shutdown the engine thread goes on
  until `None`, or until the shutdown's deadline: a drive that hangs must not hold the process.
  `sparkplug serve` does not leave it at that, because requests that last as long as `--shutdown-grace`
  would leave no time to save anything. It ends them itself, gives the idle engine up to 20 s to save
  (`SsdMonitor::has_work` says when nothing is left), has it checked once more, and shuts it down then. The
  check comes last because its prompts take slots, and what they evict has to be on the drive by then. A drive
  that nobody else uses needs up to 1.3 s `[ESTIMATE: 8 bench conversations of 91.9 MB at 0.58 to 3.2 GB/s]`. Beside
  several builds a stop took 9 to 18 s for 20 small restore points, 7 to 14 s of it in their 41 flushes
  `[MEASURED-CPU: strace, three stops, Spark A, 2026-12-22]`. What does not fit into the time is computed again, and
  the log says how many slots that is.
- **After a device error nothing more is written.** A slot may then hold anything, and an entry on the
  drive would outlive the doubt.
- **A device can also compute wrong things and report no error**, and then what was saved is wrong with intact
  checksums. `sparkplug serve` finds that out with its self-check, some time after the fact. So the store has
  marks: `SsdMonitor::mark` before each check, and `distrust(mark)` once a later one fails. A record's
  number says when it was written, and state is written after it was computed; so the records since the last mark
  whose check passed are exactly those in doubt. They go, with everything that hangs from them, durably, before
  the process exits, and nothing is written any more. If the drive takes no write either, the manifests are
  removed, which needs no room, and the next open finds an empty namespace. Without this the restart that a
  failed check causes would continue every conversation from the wrong state.
- **Saving has a rate.** `write_rate` bounds the bytes a second that idle work hands to the drive, so that
  others can use it too: after each unit the next one waits until the rate has caught up, and looks at the
  rate again every 100 ms. Shutting down lifts it (`SsdMonitor::set_write_rate(0)`), because what is not
  saved by the deadline is lost.
- **What never changes.** `commit`, `store_checkpoint`, `absorb_checkpoints`, `wanted_checkpoints` and
  `slot_view` pass straight through: the decode step and the prefill pass do not know the SSD prefix
  cache exists. A slot released as `Faulted` is never spilled, and neither is one that began with a copy of its
  rows (ARCHITECTURE.md §9.4). `CachePolicy::Bypass` neither looks up nor spills; `UseOnly` restores but does not
  spill.
- **Memory.** Everything is allocated when the store opens: three 32 MiB chunks, two 32 MiB read buffers, 8
  MiB of copy staging, 4 MiB for the fingerprints of what was deleted (ADR-007, "Why cached tokens were
  lost"), and the index: 365 B per KV strip, 65 MB for 64 GiB of them ([Measured](#measured-on-spark-a)). The
  memory plan of `serve` and `doctor` has the buffers, 172 MiB with these sizes
  (`SsdCacheConfig::buffer_bytes`, `sparkplug_memory_plan_bytes{part="ssd_cache"}`), and not the index.
- **Not built for.** An architecture with no recurrent state (`recurrent_bytes = 0`): the decorator
  passes through until an adapter needs it. (2026-12-23: the dense models have none. With them `--ssd-cache` is
  not used, and the log says so.)
- **The very end of the prompt is worth a restore however little it gains.** A prefill pass costs the same
  whatever its length: 73 ms of TTFT for 33 rows, against 17 ms for a request that starts with its first
  decode step `[MEASURED: ADR-006, amendment]`. So a prompt that was here before resumes at its last token and
  prefills nothing, after a restart too. When the prefix cache in RAM leaves less than `min_gain` to
  recompute, the walk is made only if one probe says that some prompt ended at this length.

### Configuration

| Flag | Default | Meaning |
|---|---|---|
| `--ssd-cache DIR` | none | enables the SSD prefix cache in `DIR`; absent, nothing changes |
| `--ssd-cache-budget SIZE` | `64GiB` | bytes of `DIR` the SSD prefix cache may occupy; a size too small for one restore point exits 2 |
| `--ssd-cache-write-rate SIZE` | `256MiB` | bytes a second a running `serve` saves at most; 0 is no limit |

Failure to open `DIR` (not an SSD prefix cache directory, locked by another process for the same
namespace, no permission) fails start-up with exit code 6: the operator asked for it. A drive without room
does not ([A full filesystem](#a-full-filesystem)). Further knobs (log segment size 256 MiB, chunk size
32 MiB, reserve 16 GiB, storage held by the manifest 1 MiB, `min_gain` 128 tokens, idle delay 20 ms, hash
threads 4, I/O mode `auto | direct | buffered`) are `SsdCacheConfig` fields, not flags, until a
measurement asks for one.

### Telemetry

`SsdPoolStats::render_prometheus` writes the counts of the store and of the pool to a page of `/metrics`,
each as `sparkplug_ssd_prefix_cache_…`:

| Series | Type | Meaning |
|---|---|---|
| `restores_total`, `restored_tokens_total` | counter | requests that resumed from the SSD; the tokens it saved them beyond what the prefix cache in RAM would have |
| `failed_restores_total` | counter | restore points that were found where neither they nor an earlier one could be used: the prefix was computed |
| `lookups_total`, `lookup_hits_total` | counter | walks through the index; those that found something worth reading |
| `reads_total`, `shortened_reads_total`, `failed_reads_total` | counter | restores that ended at a restore point; those of them that lost a record and ended at an earlier one than the lookup had found; those that ended at none |
| `restored_strips_total`, `restored_bytes_total` | counter | what came off the drive |
| `spilled_strips_total`, `spilled_checkpoints_total`, `spilled_bytes_total` | counter | what was saved |
| `aborted_spills_total` | counter | saves given up because a request took or evicted the slot |
| `txns_committed_total`, `txns_aborted_total`, `txns_refused_total`, `duplicate_records_total` | counter | transactions, and records the SSD had already |
| `evicted_checkpoints_total`, `evicted_strips_total`, `evicted_bytes_total`, `stale_namespaces_removed_total` | counter | what went to make room |
| `corrupt_records_total` | counter | records dropped as damaged: they failed a check, or the drive did not return them |
| `read_errors_total` | counter | reads that failed; each is tried once more. If this grows and `corrupt_records_total` does not, the second try worked, or there was no memory |
| `write_errors_total`, `manifest_rewrites_total` | counter | |
| `unsaved_slots` | gauge | slots with restore points that are not on the SSD, once their request has ended: what a crash would lose now, besides the running requests (`sparkplug_active_requests`) |
| `write_rate_limit_bytes` | gauge | bytes a second that saving may write now; 0 for no limit, as during a shutdown |
| `writes_disabled` | gauge | 1 once a write or a flush has failed, or if an open found no room at all: nothing is saved until a restart. The alert `SparkplugSsdCacheNotSaving` watches this and `txns_refused_total` |
| `budget_bytes`, `live_bytes`, `live_strips`, `live_checkpoints`, `dead_bytes`, `foreign_bytes`, `segments`, `manifest_bytes`, `manifest_generation` | gauge | what is on the drive |

The existing `restore` span and `restore_us` include the SSD restore; `cached_tokens` is `R_ssd`.
`SsdStatePool::monitor` gives a handle that reads these counts from any thread while the engine has the
pool, and every scrape of `/metrics` asks it (`Telemetry::add_source`). Owed: a cache outcome that tells an
SSD restore from a prefix hit in RAM (today it is recorded as `continuation` or `repeat`, with a restore time
one to two orders above a RAM hit's).

### Gates

| Gate | Criterion | Needs the GPU |
|---|---|---|
| **G-K2** | Crash matrix: the reference workload (spills, evictions, a manifest rewrite) is crashed at *every* file operation; the unsynced bytes of every file are then, in turn, kept, dropped, torn and overwritten with noise, and unsynced directory operations undone. Each of those states reopens; every entry it returns is byte-identical to what was spilled; every acknowledged transaction is present unless evicted; the tree invariants and the budget hold; the store accepts and returns new spills. The same after every step of random histories (spills, evictions, several namespaces, kills, power cuts, failing calls, and for the store a filesystem that others fill), of the store and of `SsdStatePool`. A flush that fails leaves what it was to write in memory for good, as on Linux; a block that is written again is at risk until the next flush, also if it says the same as before; and a full filesystem alone never ends the writing. | no |
| **G-K3** | Restart ≡ uninterrupted, at seam S1 on the tiny fixture: generate; drop the engine; open a new engine on the same `DIR`; the same prompt and a continuation both report `cached_tokens` > 0 and emit exactly the tokens of an engine that never stopped. | no |
| **G-K4** | Lookup: a miss ≤ 10 µs and the full walk of a 131,072-token prompt ≤ 1 ms, both p99 `[GATE]`, in CPU time and with cold caches. Spill: ≥ 1.5 GB/s from a filled chunk to the durable commit on a drive that writes 3.2 GB/s `[GATE: half of the raw rate measured on 2026-12-21]`: for the 91.9 MB of the bench conversation, everything but the drive's own time takes ≤ 32.5 ms `[ESTIMATE: 91.87 MB ÷ 1.5 GB/s − 91.87 MB ÷ 3.2 GB/s]`. | no |
| **G-K5** | No tax: `bench --suite decode` with and without `--ssd-cache` — decode tok/s and warm TTFT within 0.5 % `[GATE]`. | yes — owed |
| **G-K6** | Restart TTFT: restart, then the 5,633-token bench prompt — `restore` ≤ 100 ms `[GATE]` and tokens identical to the generation before the restart at temperature 0. | yes — owed |
| **G-K7** | Damage: conversations that branch off each other, with restore points anywhere, of which records go bad at random: a bit flips, the drive does not return a sector, there is no memory for the read; or a read fails that works the next time. Several requests at once, while the writer deletes and saves: each resumes from exact bytes at the deepest restore point that is intact, unless four damaged records or more are in its way, and every record that is intact and hangs from intact ones only is still there. One request at a time: each comes to exactly what the rule under [Reading](#reading) says, which the test has a second time and without a walk, and exactly what it lost goes. A restart and a power cut find what is left. | no |

G-K2, G-K3, G-K4 and G-K7 are tests of `crates/sparkplug-ssd-cache`: `crash_matrix`, `crash_replay` and
`state_pool_replay`; `restart`; `lookup_and_spill`; `damage`. All pass (2026-12-23). `cargo test` runs them; G-K4
counts with `--release` only, a debug build has four times the time. `SPARKPLUG_SSD_HISTORIES` runs more
random histories, `SPARKPLUG_SSD_SEED` repeats a failing one. The amendment of 2026-12-23 was run with 30,000 cases
of `damage`, in which 33,035 records were lost, 8,000 histories of `crash_replay` and 6,000 of `state_pool_replay`
`[MEASURED-CPU: release build, Spark A, 2026-12-23]`.

## Adversarial Grill-Me Q&A

The ten hardest objections, in the order the decisions depend on each other; each is worded so that
"yes" accepts the recommendation. ➡️ is the answer taken on the maintainer's behalf.

### Round 1 — what is stored, and under which name

❓ **Q1 — Keying.** The roadmap says entries are "keyed by the SHA-256 of the token prefix (and the
artifact UUID)". Read literally that is one hash of the whole prefix per grid position — quadratic in
the prompt — and it keys state by the artifact alone, although the bytes of a slot also depend on the
backend that computed them, on the build, and on the router setting. Should the store instead key each
node by a SHA-256 **chain** over 64-token strips, rooted in a namespace digest that covers everything state bytes
depend on — and still compare the stored token ids on every restore, so that correctness never rests on
the hash?

➡️ **Yes.** `key(P) = SHA-256("SPKN" ‖ key(P − 64) ‖ 64 token ids)`, with fewer ids at a prompt end, is a
SHA-256 over the namespace and the prefix; two different (namespace, prefix) pairs with one key are a
SHA-256 collision at the first link, counted from the end, whose inputs differ. All grid keys of an
`L`-token prompt cost `L ÷ 64` links of five compression calls: 2,048 links for 131,072 tokens, which the
cores' SHA-256 instructions do in well under a millisecond (Q7). A record carries its parent's key, so a
node can be checked against its parent without the prefix. The namespace includes the build: a rebuilt
binary starts an empty namespace and the old one is deleted when its room is needed. That over-invalidates
— most rebuilds do not change state bytes — and it is the right way round: the alternative is a version
number a kernel developer must remember to bump, and the failure mode of forgetting is exactly the silent
corruption this track exists to exclude. BLAKE3 is already linked and faster, but it is the integrity
check of the payload; SHA-256 is what the roadmap names, what `sha256sum` and `hashlib` reproduce for a
debugging session, and it is hardware-accelerated on every core of the GB10's CPU. Because the 64 token
ids of every KV strip are stored and compared on restore, a collision — or an index bug — produces a miss,
not a wrong restore.

❓ **Q2 — Which GDP checkpoints.** A GDP checkpoint is 28.4 MB; the KV strip of the same 64 tokens is
0.38 MB. A GDP checkpoint at every grid position is 443,904 B per token `[ESTIMATE: 28,409,856 ÷ 64]` —
58 GB for one 131,072-token conversation, the option ADR-006 rejected for RAM — and one every 64 decoded
tokens is 49 MB/s of writes for as long as a stream runs `[ESTIMATE: 28.4 MB × 110 tok/s ÷ 64]`. Should
the store persist KV strips for every grid position of a spilled prefix, but GDP checkpoints only where the prefix
cache already keeps an end-of-request restore point — turn checkpoints, anchors, and the slot's deepest
GDP checkpoint — accepting that an SSD restore can land only there?

➡️ **Yes.** Those are the positions requests actually resume from: the same prompt again resumes at its
turn checkpoint (`floor64(prompt end)`), the next turn at `floor64(response end)`. A turn costs at most
two GDP checkpoints and its new tokens: ≤ 56,827,904 B + 5,952 B per token. At 1,000 turns a day that is
about 60 GB a day, 22 TB a year `[ESTIMATE: 1,000 × (56.83 MB + 500 tokens × 5,952 B)]`; a 1 TB TLC
drive is typically rated for 600 TB written `[ASSUMPTION: no rating was read from this drive]`. Repeated
prompts write nothing (the keys exist). The price: after a restart, branching from the *middle* of an
old turn recomputes from the previous turn checkpoint. The SSD prefix cache inherits the prefix cache's
restore points and adds none; when M3 adds anchors every 4,096 tokens, they are spilled like turn
checkpoints and bound a deep rewind after a restart to 4,095 tokens too. (They are there since b92df0c;
`--anchor-interval` sets the distance.)

**Amended (2026-12-22).** The prefix cache in RAM keeps the state before a prompt's last token now
(ADR-006), and so does the SSD. A turn has up to three GDP checkpoints then: `floor64(L − 1)`, `L − 1`, and
the end of the answer. At 1,000 turns a day that is about 88 GB a day instead of 60, 32 TB a year
`[ESTIMATE: 1,000 × (3 × 28.41 MB + 500 tokens × 5,952 B)]`, a nineteenth of the assumed rating. What it
buys is the prefill pass of every prompt that comes again, and with it that a repeat after a restart
computes its last row with the kernels of the first run, from the same bytes. The one on the grid stays: a
prompt that differs from an earlier one in its last few tokens resumes there.

### Round 2 — durability

❓ **Q3 — "Never a wrong restore".** A power cut lands between any two bytes, and three things can each
be ahead of the others: the log, the index, and the filesystem's own metadata. Is one rule enough — *an
entry exists if and only if a CRC-valid manifest frame names it, and a frame is written only after the
bytes it names have been `fdatasync`ed* — with no scan of the log at start-up, and with every byte
re-verified on the way back in as the second line?

➡️ **Yes.** The table under [The commit protocol](#the-commit-protocol) walks every window. The rule
gives three properties. *Atomicity*: a transaction is one frame with one CRC, so a path and its GDP
checkpoint appear together or not at all, and the tree invariants hold in every crash state. *No
dangling entry on an honest drive*: data is durable before its name is. *No wrong byte on a dishonest
one*: a record must match the index in key, parent, position, sequence number, segment and offset, its
payload must match its BLAKE3, and its token ids must match the prompt, before one byte reaches a slot —
so a lost, torn, misdirected or rotted write is a miss. Nobody changes what a manifest says: an open
writes a new one, or adds to the one that is there if there is no room ([A full
filesystem](#a-full-filesystem)), and appends after a restart go to a new log segment, so garbage is
never built upon. This is gate G-K2: a crash injected at every file operation of a workload with spills,
evictions and a manifest rewrite, each followed by the unsynced bytes being kept, dropped, torn and
replaced with noise.

❓ **Q4 — What a crash loses.** "At most the last unsynced entries" — but spills run only while the
engine is idle, so after a long stretch of back-to-back requests nothing recent may be on disk. Is the
contract *everything acknowledged survives; what was still only in RAM is lost; a graceful shutdown
loses nothing* the right one — rather than spilling synchronously when each request ends?

➡️ **Yes.** Spilling at the end of a request puts a 28.4 MB copy out of the slot — about 3 ms each, up
to two per request — on the engine thread before `Finished` is sent, inside the wall time the decode
gate measures: 0.1–0.3 % of a 2.33 s bench pass `[ESTIMATE: 3–6 ms ÷ (256 tokens ÷ 110 tok/s)]`, on a
gate whose step has 0.9 % of slack `[ESTIMATE: 0.17 ms ÷ 19.48 ms]`. Idle time is free, and every real
workload has it: a person reads, an agent runs a tool. What a crash loses is recomputable by
construction — the cost is one prefill, bounded by the conversation's length — and the common restart is
a graceful one, where the engine thread drains every pending spill before it exits. The loss window is
visible: pending slots are counted.

### Round 3 — throughput and the engine thread

❓ **Q5 — The write path.** Buffered writes are simpler and the kernel's writeback is good. Should the
writer nevertheless write the log with `O_DIRECT`, as one sequential stream of block-aligned chunks of up to
32 MiB, and fall back to buffered I/O only where a filesystem refuses `O_DIRECT`?

➡️ **Yes.** Measured on this drive: 3.2 GB/s direct against 1.7 GB/s buffered, both including the final
`fdatasync`. Direct I/O also leaves the page cache untouched in both directions — a restored GDP
checkpoint goes from the drive to an aligned buffer to the slot and is never a second copy in RAM that
competes with the GPU (Track 2). One writer thread appends to one active log segment, so the drive sees
one sequential stream; records are whole blocks, so a transaction's KV strips are one extent and come
back as one read. A spill of the bench conversation is 92 KV strips and two GDP checkpoints, 91.9 MB
`[ESTIMATE: 92 × 380,928 B + 2 × 28,413,952 B]`: about 29 ms of writing at the measured rate plus four
flushes of 0.6 ms. The budget and the free-space reserve are checked before each chunk, and allocated
bytes equal written bytes because every record is a whole number of filesystem blocks, which is what
makes the budget exact. The fallback path writes buffered, `fdatasync`s, and drops its pages with
`posix_fadvise(DONTNEED)`, the same hygiene as the converter.

❓ **Q6 — The engine thread.** The step has 0.17 ms of slack, and ITL p99 is a product property
(ADR-007). Is it right that the engine thread does exactly two things for the SSD prefix cache — (a)
inside `Restoring`, a RAM-only index walk followed by a synchronous verified read, in the place of the
prefill it replaces; (b) while no request is active and the queue is empty, bounded copies out of a slot
into preallocated buffers — and that hashing, writing, flushing and evicting happen on a writer thread it
never waits for?

➡️ **Yes.** (a) A synchronous restore is one unit of the tick in the sense of ADR-003: it stalls the
other slots for tens of milliseconds, where each prefill pass it replaces stalls them for about 0.4 s
`[ESTIMATE: 1,024 rows, ADR-003]`. (b) Idle copies yield to the queue between units and start only
after 20 ms of idleness, so a client that sends its next request immediately never meets one; one that
arrives mid-unit waits for at most one GDP checkpoint copy. If the writer falls behind, the engine does
not wait for it: with no free chunk `maintain` returns at once and the slot stays pending; the SSD
prefix cache degrades to "spilled later", never to "engine blocked". The index mutex is taken once per
`acquire` and per idle unit, never per step, and never across file I/O. With `--ssd-cache` absent the
default `maintain` returns immediately and the engine blocks on its queue exactly as before. Gate G-K5
holds this to a number on the GPU; it is owed.

(2026-12-23, (a) on the GB10 with the 95B model `[MEASURED]`: a restore of 8,073 tokens, 76.8 MB, took
47 ms, and three of about 32,000 tokens, 219 MB, took 110, 123 and 205 ms. A stream that was decoding
beside them, at a step period of 18 ms, had one period of 113 ms for the first and of 173 and 277 ms for
two of the others. Without a restore such a prompt has its first token after 2.0 s at 7,990 tokens and
after 8.5 to 8.7 s at 32,010, alone. The drive and the hashes are nearly all of a restore: writing to
device memory was 2.2 ms of the 47 and 7.2 to 7.6 ms of the others. Reading the next run during the
verification of this one came after these runs. Into host memory, by turns with the code before, it
took a restore of 77.2 MB from 47.6 to 39.0 ms and one of 223.4 MB from 136.0 to 107.9 ms
`[MEASURED-CPU: medians of 8]`. On the GB10, in 7 pairs whose order alternated `[MEASURED]`, it took the median restore of 8,096 tokens from 37.6 to 29.0 ms (8.4 ms shorter, 4.6 to 21.3 in the pairs) and that of 32,130 tokens from 98.2 to 78.3 ms (27.2 ms shorter, 9.4 to 46.8); the longest step period of a stream decoding beside it went from 57.2 to 47.4 ms and from 117.6 to 97.5 ms. The answers, compared in one pair, were the same bytes. What is left of the stall would go
with a restore that reads and verifies on another thread while the engine steps, which is not built.)

❓ **Q7 — Lookup latency.** Sub-millisecond lookup has to survive a 131,072-token prompt, whose prefix
is 524 KB of token ids. Is the right definition *the whole index is in RAM; a lookup hashes one link and
probes one hash-map entry per 64 tokens; a miss stops at the first absent node; no lookup ever touches
the drive* — rather than a Bloom filter in front of an on-disk tree?

➡️ **Yes.** The index is one hash-map entry per node (180,400 at 64 GiB if it held nothing but KV strips
`[ESTIMATE: 68.7 GB ÷ 380,928 B]`, a few tens of MB of RAM), rebuilt from the manifest at start-up and
never read from disk again. Three cases. A **miss** — a new conversation — stops after the first strip:
one link. A **continuation in a running server** is a prefix hit in RAM that leaves fewer than
`min_gain` tokens, and costs one probe: whether any prompt ended at this length. The **first request after
a restart** walks
from the root: 2,048 links for 131,072 tokens — the only case that grows with the prompt, and the one
that is followed by hundreds of milliseconds of restore I/O that it makes possible. `[ESTIMATE]`: 0.3 ms
with the SHA-256 instructions at about 2 GB/s; measured, 0.5 to 0.6 ms with cold caches
([Measured](#measured-on-spark-a)), of which hashing is 0.4 and waiting for the memory of the index the
rest; that wait grows while the GPU uses the same memory, to just under 1 ms in all. A Bloom filter would
save a probe that costs 50 ns; an on-disk tree would add a read to a lookup that today has none.

### Round 4 — bounded size, and when the drive misbehaves

❓ **Q8 — Eviction.** LRU over log records evicts the oldest bytes first — which are the roots, the
system prompts every conversation hangs from. A clock over whole log segments pins a 256 MiB file for
one hot 0.38 MB strip, or has to copy it forward. Should eviction run **LRU over restore points only**, keep a KV
strip exactly as long as some GDP checkpoint at or below it survives, and give space back by punching
holes instead of rewriting log segments?

➡️ **Yes.** Value lives in restore points: a KV strip is worth exactly the restore points it leads to,
so reachability, not age, decides its life — the root goes last, by construction. Evicting the least
recently used GDP checkpoint removes the oldest superseded turn of the coldest conversation, and with it
only the strips nothing else needs. Records are immutable and block-aligned, so a punched hole returns
exactly the record's blocks to the filesystem with no copy: write amplification is 1.0, and the drive
never sees garbage-collection traffic competing with a spill. `Del`s are durable before the punch, so a
crash between the two costs a redone punch, not an entry that reads as zeros. Where a filesystem cannot
punch holes, dead bytes are reclaimed when their log segment empties, and the budget is enforced on
allocated bytes all the same. A transaction larger than the whole budget is refused and counted.

❓ **Q9 — Build or buy.** A log, a manifest, recovery and eviction are a small database. Should this be
SQLite, RocksDB or LMDB — or just one file per GDP checkpoint, written with `rename`? Should sparkplug
keep a store of its own, a few thousand lines of Rust with no new dependency?

➡️ **Yes.** The workload is degenerate for a database: tens of thousands of immutable values of 0.38 MB
and 28.4 MB, written once, read rarely, looked up by exact key from RAM. An LSM tree writes each value
to a WAL and again on compaction (blob files reduce, not remove, the rewrite); a B-tree stores large
values as overflow page chains; neither appends at device speed with `O_DIRECT`; LMDB is a mapped file,
which is the page-cache growth Track 2 removed. Each is a C or C++ library behind an FFI, and ADR-001
confines FFI to the CUDA crate. One file per entry needs a file flush, a directory flush and a rename
per entry, cannot commit a path and its GDP checkpoint atomically, and makes 180,000 directory entries
of a full budget. What is needed — append, atomic batch, delete by hole punch, recover by replaying one
small file — is small enough to test at every crash point, which is the property being bought. No crate
is added: SHA-256 is implemented in the crate (FIPS 180-4, with the Armv8 instructions, checked against
the standard's vectors and against `sha256sum`), CRC32C and BLAKE3 are the workspace's existing
dependencies.

❓ **Q10 — A drive that misbehaves.** The SSD prefix cache shares the root filesystem with everything
else, on a consumer drive with a volatile write cache, on a machine where a full disk is an outage. Is
this the right policy: refuse to start if `--ssd-cache` cannot be opened; once running, never fail a
request because of the SSD — drop the entry, prefill instead, count it and say so; after any write or
flush error stop writing for the life of the process and never retry a flush; and keep a free-space
reserve?

➡️ **Yes.** At start-up the operator asked for it and gets it or an exit code (user stories 4 and 5:
degraded is never silent). At run time it is an optimisation and must not be able to hurt: a read that
fails any check becomes a prefill (since Q13: from the restore point before it on); `ENOSPC`, `EIO` or a
failed `fdatasync` abandons the transaction and stops all writing, with one error-level log line and a gauge
— restores keep working. A failed flush is
never retried: the kernel may have dropped the dirty pages and cleared the error, so a second `fsync`
can succeed over lost data; the transaction is simply not committed. A drive that lies about flushes is
caught on read, by identity and BLAKE3. The reserve (16 GiB) and the budget are checked before a chunk
is written. Nothing in the SSD prefix cache can panic the engine thread or return an error from
`acquire`: the decorator's contract is the inner pool's lease, or a better one.

### Later — a server that runs for weeks

❓ **Q11 — A device that lies.** All of the above assumes that what the engine saves is right. M2 met a server that
computed coherent nonsense for its whole life and reported nothing ([M2_NOTES.md](../M2_NOTES.md) §11, item 5).
With an SSD prefix cache its state survives the restart that was meant to end it. Should the store delete what
was saved since the engine was last known to be right, rather than the whole namespace, or nothing?

➡️ **Yes, what is in doubt and no more.** Deleting nothing makes the restart worthless. Deleting everything costs
every conversation its state for one check that failed, and a fault of the check itself would cost the same.
The order of the records already says when each was written, so the line can be drawn without a new
format: a mark is the number the next record gets. A mark is taken before a check begins, not when it passes:
what is computed beside a running check has not been vouched for. What a crash leaves behind cannot be taken
back this way: the records since the last check that passed stay if a server is killed while it is wrong. A drain
is not such a case, it checks first. The interval between two checks (`--self-check-interval`) bounds what a
kill can leave.

❓ **Q12 — A full drive at a restart.** Q10 gives the operator an exit code for a cache that cannot be opened, and
ends the writing after any write that fails. On a drive that somebody else fills, the two together meant: nothing is
saved any more, and after the next crash or reboot there is no server either, because its open finds no room for a
manifest, and exit code 6 is none that systemd restarts. Does a server come up on a full drive?

➡️ **Yes, and with its cache if the drive lets it.** A directory that is no cache, or that another process has, is a
mistake: a person made it and can correct it, and it shows at the first start. A full drive is not a mistake of whoever
starts the server. It comes and goes, and it may be there at a restart that nobody asked for. "Degraded is never silent"
holds: a line at level ERROR, a metric, an alert that watches it. But most of the time nothing needs to be degraded at
all, and so the store learned to work on a full drive instead of only surviving it. Nothing was given up for that:
every acknowledged transaction is there after a crash, on a full drive too, and G-K2 has both.

❓ **Q13 — One bad sector.** Q10 made a prefill of a read that fails any check, and meant the whole restore. One flipped
bit in the last GDP checkpoint of a full context cost 37.4 s `[ESTIMATE: 131,072 ÷ 3,500 tok/s]`, although every KV strip
had just been verified and the restore point of the turn before was intact. And when a read of several records failed,
the store dropped the first of them with all that hangs from it, because it could not tell which one was bad. At the
start of a path, that is every conversation with the same system prompt. Should damage cost what it hit, and no more?

➡️ **Yes.** The KV strips that lead to a restore point are the same whichever restore point they were read for, so going
back costs one GDP checkpoint, not the path again. A second read, one record at a time, tells which record is bad, or
that none is. What is dropped is the very record that was read, not its node: a lost GDP checkpoint hides nothing below
it, and a good copy written later is taken neither for the bad one nor for a duplicate of it. What speaks against going
back is time, because the engine thread waits for every read, and a drive may be slowest where it fails. Therefore a
restore gives up at the fourth record that it loses. Each can cost two reads that fail, one of its run and one of its
own; how long this drive takes over such a read is `[UNVERIFIED]`. Q3 is untouched: no byte reaches a slot unverified.
So is the format on the drive.

## Consequences

- A restart costs a conversation one SSD restore instead of one cold prefill: for the bench prompt, 88 KV
  strips and one GDP checkpoint, 61.9 MB `[ESTIMATE: 88 × 380,928 B + 28,413,952 B]`, about 15 ms of
  reading at 4.2 GB/s plus verification and the copy into the slot, against 1.61 s at the prefill gate.
  The first request after a restart is slower than a prefix hit in RAM; the second is one.
- Disk is spent deliberately: 5,952 B per token and 28.4 MB per restore point, within one budget that the
  operator sets and the store never exceeds, but for the 1 MiB that the manifest holds. An open that can record no
  deletion keeps what it finds until it can, also if the budget is lower now.
- The step path and the B = 1 fast path are untouched; the SSD prefix cache costs TTFT only when it saves
  a prefill, and idle time otherwise. Until G-K5 runs on the GPU this is a design property, not a
  measurement.
- An entry is valid for exactly one artifact, backend, build and router setting. Rebuilding the binary
  starts an empty namespace. That is the price of never asking whether old state is still right.
- The workspace gains a seventh crate and `StatePool` gains one defaulted method. No version 1 signature
  changes; with `--ssd-cache` absent no code path changes.
- `rayon`, until now used by the converter only, also runs a four-thread hashing pool in a serving
  process that enables the SSD prefix cache.
- Restore points on SSD are the prefix cache's (Q2). A change to GDP checkpoint retention in M3 changes
  what an SSD restore can resume from, with no change here.
- A slot that is reused before its spill is lost to the SSD, also when the RAM tier (ADR-006) has taken over
  what it held: the spill reads slots only.
- The drafter's KV rows are written by requests that draft. What a slot has without them is filed under a
  second name, its first token with the top bit flipped: a request that drafts does not find it, and one at K = 0
  looks under both names and counts as two lookups. It reads under the name that leads further, and if it loses a
  record there it goes back under that name. The format on the drive is the same. If a slot has the rows of
  a part only, all of it goes under the second name, and a request that drafts computes that part again after a
  restart. An entry that an earlier build made could lack the rows without a mark; no build reads another's.
- After a self-check that failed, the records since the last one that passed are gone, and with them the
  conversations of up to one interval; what is older is there for the next server.
- A damaged record costs the request that finds it the tokens since the restore point before it, once: when its slot is
  saved, what was lost is written again. For others it depends on the record. With a GDP checkpoint they lose one
  restore point, with a KV strip every restore point below it. A slot that was saved and still holds one of those is
  saved again after its next request, not before, as after an eviction. Damage is found by whoever reads it; nothing
  looks for it.
- Linux is the only platform the store is tested on; elsewhere it builds with buffered I/O and without
  hole punching.
- Under load without a pause of `idle_delay` nothing is spilled, and a conversation evicted from RAM
  meanwhile never is. That is Q4's answer taken to its end; the gauge of unsaved slots shows it. A soak
  of `serve` with eight clients that never paused kept six to eight slots unsaved for as long as it lasted, and
  had all of them on the drive at its first pause `[MEASURED-CPU: deploy/soak/soak.py, tiny model]`. A
  shutdown is such a pause; a crash is not.
- Owed, in order: G-K5 and G-K6 on the GPU (this track was built on the CPU only); an
  SSD cache outcome in telemetry; a device-side staging copy so that a GDP checkpoint leaves the slot at
  GPU bandwidth instead of through a host read.

## Measured on Spark A

By the tests of G-K4 in a release build `[MEASURED: lookup_and_spill, Spark A, 2026-12-22]`:

| | Fast cores (3.9 GHz) | Slow cores (2.8 GHz) | Gate |
|---|---:|---:|---:|
| Lookup, miss, p99 | 0.43 µs | 0.53 µs | 10 µs |
| Lookup, full walk of 131,072 tokens, cold caches, p99 | 0.52 ms | 0.63 ms | 1 ms |
| of which hashing, median | 0.40 ms | 0.43 ms | |
| The same walk while the GPU runs another process's inference | 0.94–0.98 ms | 0.86–0.91 ms | 1 ms |

- **The GPU slows the walk**, because the two share the memory. The last row is the best of up to ten
  rounds of 200 walks, which is what the test accepts; the margin is thin there, on the fast cores above
  all.
- **Spill** of the bench conversation (92 KV strips, 2 GDP checkpoints, 91,873,280 B): one write per
  chunk, two flushes per restore point, and 15 to 20 ms for everything but the drive's own time, where
  the gate leaves 32.5 ms. On a drive that writes 3.2 GB/s that is about 2.0 GB/s.
- **The drive has changed.** The `dd` that gave 3.2 GB/s on 2026-12-21 (`O_DIRECT`, 16 MiB blocks,
  `fdatasync`) gives 0.58 to 0.73 GB/s for 256 MiB on 2026-12-22, at 89 % full and nearly idle, and
  anything from 0.02 to 5.6 GB/s at other moments. At that rate no store reaches 1.5 GB/s, which is why
  the gate is now on the store's share.

By the bench of this track, on the same machine, with a load average of about 9 and the GPU busy at times
`[MEASURED: cargo run --release -p sparkplug-ssd-cache --example ssd_bench, 2026-12-22]`:

| | Median | At most |
|---|---:|---:|
| Open a store of 18,432 KV strips and 288 GDP checkpoints (2.4 MB of manifest) | 15 ms | 21 ms |
| Open one of 178,176 KV strips, a full 64 GiB, and 2,784 GDP checkpoints (22.8 MB of manifest) | 0.15 s | 0.20 s |
| The same with the page cache dropped | 0.15 s | 0.17 s |
| The same on a busier machine | 0.30 s | 0.44 s |
| Restore 300 tokens (30.3 MB) | 12 ms | 16 ms |
| Restore 2,048 tokens (40.6 MB) | 16–19 ms | 20 ms |
| Restore 8,192 tokens (77.2 MB) | 31 ms | 40 ms |
| Restore 32,768 tokens (223.4 MB), 2.4–2.7 GB/s | 86–88 ms | 92 ms |
| Look up 4,096 / 16,384 / 65,536 / 131,072 tokens in the large store | 22 / 75 / 284 / 561 µs | p99 26 / 82 / 294 / 632 µs |
| BLAKE3 with 1 / 2 / 4 / 8 threads | 2.0 / 3.8 / 7.1 / 13.1 GB/s | |

- **Opening is CPU time and one flush.** On the fast cores 84 ms, on the slow ones 136, without the drive in
  the way; before the snapshot was written off an iterator, and the map made as large as it gets, it was 130
  and 200 ms on the same store. The flush of the new manifest took 5 ms on a quiet drive and 290 ms on a
  busy one.
- **The index** of the large store takes 65 MB of RAM, 365 B per KV strip.
- **A restore** is a read, a check and a copy into the slot of the reference backend, in the order of
  "Reading". (2026-12-23: the copy into device memory was 2.2 to 2.8 ms of 47 to 49 ms for 77 to 88 MB,
  and 7.2 to 7.6 ms of 110 to 205 ms for 219 MB `[MEASURED on the GB10]`. G-K6 itself, with its prompt
  and its comparison of tokens, is still owed.)
- **G-K4's walk is not far from its limit when the machine is busy.** At a load average of 13 its p99 was 1.02
  and 1.14 ms in two runs; it has held in every run since.

On a filesystem of 20 GiB that something else fills to the last byte, with `sparkplug serve` and the tiny model
`[MEASURED-CPU: a FUSE filesystem with a capacity, debug build, Spark A, 2026-12-22]`:

- A server that was killed on the full filesystem starts again on it, going on with the manifest that is there, and
  answers. It counts no write error. Its four restore points were given up for the free-space reserve before that.
- 27 s after there is room again, both conversations that were refused are saved, without a request from anybody. A
  server that is stopped as soon as there is room saves them at the stop, and the next one has 272 of 273 and 279 of 280
  prompt tokens.
- With a new directory the server starts without the SSD prefix cache, answers, and has it after the next start.
