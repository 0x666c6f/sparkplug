//! A draft tree's step under the `moe` program: the window record its kernels read, the launches
//! that read it, the rule that commits it, and [`TreeSink`], which turns the step program of a
//! chain into a tree's (docs/V2_SPEC_TREE.md §7.2 and §7.5).
//!
//! In a chain, row `r` of a window follows row `r − 1`. In a draft tree it follows its **parent
//! row** and stands at position `position + depth[r]`, so one pass over the trunk verifies several
//! continuations at once: the MTP drafter's chain beside one the lookup drafter found, say. The
//! contract is that of a chain: every row computes, bit for bit, what a chain over its root path
//! computes. K14's equality rule then emits the tokens of K = 0 whatever the tree holds (I8).
//!
//! Four launches of a step differ, and only in which earlier rows a row reads:
//!
//! | Launch | Chain | Tree |
//! |---|---|---|
//! | K09 | row `r` continues the state of row `r − 1` | of row `parent[r]` |
//! | K11 top-k | sees every position up to its own | the committed ones, and the window rows in `attend[r]` |
//! | K14 | variate of `position + r + 1`; leading matches | of `position + depth[r] + 1`; a walk from child to child |
//! | behind K14 | nothing | the accepted path's KV rows move into line |
//!
//! They are [`TreeCall`]s, outside [`KernelCall`], so that the 14 families of the C ABI and every
//! backend that matches on them stay as they are. The reference backend runs them; a device that
//! gets them says so with [`Backend::has_tree_kernels`]. The engine does not run trees yet.
use smallvec::SmallVec;

use crate::arch::StateGeometry;
use crate::backend::*;
use crate::backend_v3::{V3Call, V3Op};
use crate::error::BackendError;
use crate::ids::TokenId;
use crate::sampler::commit_path;
use crate::speculation::{WindowError, WindowShape};
use crate::weights::HostRegion;

/// "No row" in the record: the parent of row 0 and the end of a list of children.
pub const TREE_NO_ROW: u8 = 0xFF;

/// The window of a tree's step: the counterpart of `rows` and `window_ids` in [`SpkStepCtl`], and
/// what the kernels need besides. `sparkplug_spec::DraftTree::fill_window` writes the same bytes
/// from a draft tree; [`SpkTreeWindow::new`] makes one from a [`WindowShape`].
///
/// Up to 8 rows the tokens of a window are those of the control block, which K01 embeds:
/// `window_ids` repeats them and must agree.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpkTreeWindow {
    /// M = 1 + K, K counting every draft of the tree.
    pub rows: u32,
    pub max_depth: u32,
    /// Rows whose state may be committed: bit 0 always, and no row below one that is not.
    pub live: u64,
    pub window_ids: [u32; 64],
    /// [`TREE_NO_ROW`] for row 0; an earlier row for every other.
    pub parent: [u8; 64],
    /// Row `r` stands at `position + depth[r]`. Its KV row goes to arena index `position + r`.
    pub depth: [u8; 64],
    pub first_child: [u8; 64],
    pub next_sibling: [u8; 64],
    /// Bit `j` of `attend[r]`: row `r` reads the KV row and indexer key of window row `j`, one of
    /// its ancestors or itself.
    pub attend: [u64; 64],
    /// The order in which a budget on routed experts admits the rows.
    pub admit: [u8; 64],
    pub reserved: [u8; 48],
}

impl SpkTreeWindow {
    pub const BYTES: usize = 1152;
    /// Rows a record has room for: a `u64` holds an attention set.
    pub const MAX_ROWS: usize = 64;

    /// The record of `shape` with `tokens[r]` at row `r`: every row live, admitted in row order.
    pub fn new(shape: &WindowShape, tokens: &[TokenId]) -> Result<SpkTreeWindow, WindowError> {
        let n = shape.rows() as usize;
        if tokens.len() != n {
            return Err(WindowError::Shape(format!("{} tokens for a window of {n} rows", tokens.len())));
        }
        if n > Self::MAX_ROWS {
            return Err(WindowError::Shape(format!("a window record has at most {} rows, not {n}", Self::MAX_ROWS)));
        }
        let mut t = SpkTreeWindow {
            rows: n as u32,
            max_depth: shape.longest_path(),
            live: u64::MAX >> (Self::MAX_ROWS - n),
            window_ids: [0; 64],
            parent: [0; 64],
            depth: [0; 64],
            first_child: [0; 64],
            next_sibling: [0; 64],
            attend: [0; 64],
            admit: [0; 64],
            reserved: [0; 48],
        };
        t.window_ids[..n].copy_from_slice(tokens);
        t.first_child[..n].fill(TREE_NO_ROW);
        t.next_sibling[..n].fill(TREE_NO_ROW);
        for r in 0..n {
            t.parent[r] = shape.parent(r).map_or(TREE_NO_ROW, |p| p as u8);
            t.depth[r] = shape.depth(r) as u8;
            t.attend[r] = 1 << r | shape.parent(r).map_or(0, |p| t.attend[p]);
            t.admit[r] = r as u8;
            let mut earlier = None;
            for c in shape.children(r) {
                match earlier {
                    None => t.first_child[r] = c as u8,
                    Some(e) => t.next_sibling[e] = c as u8,
                }
                earlier = Some(c);
            }
        }
        t.check()?;
        Ok(t)
    }

    /// What the kernels rely on. A device trusts the record; the reference backend checks it.
    pub fn check(&self) -> Result<(), WindowError> {
        let bad = |what: &str| Err(WindowError::Shape(format!("window record: {what}")));
        let n = self.rows as usize;
        if n == 0 || n > Self::MAX_ROWS {
            return bad("1 to 64 rows");
        }
        if (self.parent[0], self.depth[0], self.attend[0]) != (TREE_NO_ROW, 0, 1) {
            return bad("row 0 is the root");
        }
        for r in 1..n {
            let p = self.parent[r] as usize;
            if p >= r {
                return bad("a parent row comes before its children");
            }
            if self.depth[r] != self.depth[p] + 1 || self.attend[r] != self.attend[p] | 1 << r {
                return bad("a row is one deeper than its parent and reads its ancestors and itself");
            }
        }
        let mut listed = 1u64;
        for r in 0..n {
            for c in self.children(r) {
                if c >= n || self.parent[c] as usize != r || listed >> c & 1 == 1 {
                    return bad("a list of children holds the children of its row, each once");
                }
                listed |= 1 << c;
                if self.children(r).take_while(|&s| s != c).any(|s| self.window_ids[s] == self.window_ids[c]) {
                    return bad("the children of a row carry distinct tokens");
                }
            }
        }
        let all = u64::MAX >> (Self::MAX_ROWS - n);
        if listed != all {
            return bad("every draft is in one list of children");
        }
        let dead_parent = (1..n).any(|r| self.live >> r & 1 == 1 && self.live >> self.parent[r] & 1 == 0);
        if self.live & 1 == 0 || self.live & !all != 0 || dead_parent {
            return bad("row 0 is live, and no row below one that is not");
        }
        Ok(())
    }

    /// The children of `row`, in the order of their rank.
    pub fn children(&self, row: usize) -> impl Iterator<Item = usize> + '_ {
        let some = |c: u8| (c != TREE_NO_ROW).then_some(c as usize);
        // A malformed list may run in a circle: no list is longer than the window.
        std::iter::successors(some(self.first_child[row]), move |&c| self.next_sibling.get(c).and_then(|&n| some(n))).take(Self::MAX_ROWS)
    }

    /// The rows from row 0 down to `row`. For `commit_row` of the control block after a step they
    /// are the rows whose tokens the step committed: row `path[i]` holds the token at `position +
    /// i`, and its ring entry `(ring_base + 1 + path[i]) % ring_entries` the GDP state after it.
    pub fn path(&self, row: u32) -> SmallVec<[u32; 8]> {
        let mut p: SmallVec<[u32; 8]> = SmallVec::new();
        let mut at = row as usize;
        p.push(row);
        while at > 0 {
            at = self.parent[at] as usize;
            p.push(at as u32);
        }
        p.reverse();
        p
    }

    /// `(from, to)`: the KV row and indexer key at arena index `position + from` go to `position +
    /// to`, to commit the path to `row`. In this order no move reads what an earlier one wrote:
    /// `from ≥ to`, and both increase.
    pub fn moves(&self, row: u32) -> impl Iterator<Item = (u32, u32)> {
        self.path(row).into_iter().zip(0..).filter(|(from, to)| from != to)
    }

    pub fn to_bytes(&self) -> [u8; Self::BYTES] {
        let mut b = [0u8; Self::BYTES];
        b[0..4].copy_from_slice(&self.rows.to_le_bytes());
        b[4..8].copy_from_slice(&self.max_depth.to_le_bytes());
        b[8..16].copy_from_slice(&self.live.to_le_bytes());
        for (at, id) in b[16..272].chunks_exact_mut(4).zip(&self.window_ids) {
            at.copy_from_slice(&id.to_le_bytes());
        }
        b[272..336].copy_from_slice(&self.parent);
        b[336..400].copy_from_slice(&self.depth);
        b[400..464].copy_from_slice(&self.first_child);
        b[464..528].copy_from_slice(&self.next_sibling);
        for (at, set) in b[528..1040].chunks_exact_mut(8).zip(&self.attend) {
            at.copy_from_slice(&set.to_le_bytes());
        }
        b[1040..1104].copy_from_slice(&self.admit);
        b[1104..].copy_from_slice(&self.reserved);
        b
    }

    pub fn from_bytes(b: &[u8]) -> SpkTreeWindow {
        let word = |at: usize| u32::from_le_bytes(b[at..at + 4].try_into().unwrap());
        let long = |at: usize| u64::from_le_bytes(b[at..at + 8].try_into().unwrap());
        let bytes = |at: usize| -> [u8; 64] { b[at..at + 64].try_into().unwrap() };
        SpkTreeWindow {
            rows: word(0),
            max_depth: word(4),
            live: long(8),
            window_ids: std::array::from_fn(|r| word(16 + 4 * r)),
            parent: bytes(272),
            depth: bytes(336),
            first_child: bytes(400),
            next_sibling: bytes(464),
            attend: std::array::from_fn(|r| long(528 + 8 * r)),
            admit: bytes(1040),
            reserved: b[1104..Self::BYTES].try_into().unwrap(),
        }
    }
}

/// K14's verification of a draft tree, on the host or in the reference backend, as
/// [`verify_commit`](crate::sampler::verify_commit) is a chain's: from row 0, go on to the child
/// that carries the token sampled at the row (`sampled[r]`), until no live child does. The tokens
/// sampled along that path are the step's, up to the first stop token.
///
/// `commit_row` and `ring_base` name the last row of the path by its place in the window; the path
/// itself is [`SpkTreeWindow::path`] of `commit_row`. On a chain this writes what `verify_commit`
/// writes.
pub fn verify_commit_tree(ctl: &mut SpkStepCtl, tree: &SpkTreeWindow, sampled: &[TokenId], ring_entries: u32) {
    assert!(sampled.len() >= tree.rows as usize && tree.rows as usize <= ctl.window_ids.len(), "one sample per row, at most 8 rows");
    let mut path: SmallVec<[usize; 8]> = SmallVec::new();
    let mut next = Some(0);
    while let Some(row) = next {
        path.push(row);
        next = tree.children(row).find(|&c| ctl.window_ids[c] == sampled[row]).filter(|c| tree.live >> c & 1 == 1);
    }
    commit_path(ctl, sampled, ring_entries, &path);
}

/// The arguments of [`TreeCall::KvCommit`].
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SpkTreeCommitArgs {
    /// The control block behind K14's verification: `prev_position` and `commit_row`.
    pub ctl: Dev,
    pub slot: Dev,
    pub tree: Dev,
    pub kv_row_bytes: u32,
    pub index_key_bytes: u32,
    /// The KV layers whose rows move: `[first_layer, first_layer + layers)`.
    pub first_layer: u32,
    pub layers: u32,
}

/// A launch of a tree's step that is not a chain's. The first three carry the arguments of the
/// kernel they extend and the address of the window record. On the record of a chain they give
/// that kernel's result bit for bit.
#[derive(Debug, Clone, Copy)]
pub enum TreeCall<'a> {
    /// K09: row `r` continues the state its parent row left, the recurrent state **and** the three
    /// inputs of the conv window. Every row writes its own ring entry as in a chain, so the
    /// parent's is there when the parent is not the row before.
    GdpDecode(&'a SpkGdpDecodeArgs, Dev),
    /// K11. The append is a chain's: KV rows and indexer keys go to `position + r`, by row, so that
    /// two rows of one depth do not collide. The top-k of row `r` sees the committed positions and
    /// the window rows in `attend[r]`, `position + depth[r] + 1` of them; their arena order is the
    /// path's order, so ties resolve and `sel` lists them as in a chain.
    DsaIndex(&'a SpkDsaIndexArgs, Dev),
    /// K14: row `r` is sampled with the variate of `position + depth[r] + 1`, and verification is
    /// [`verify_commit_tree`].
    SampleVerify(&'a SpkSampleArgs, Dev),
    /// Behind the verification: the KV rows and indexer keys of the accepted path to where a chain
    /// writes them ([`SpkTreeWindow::moves`]). Within a layer the moves are ordered: a row can be
    /// the source of one and the destination of the next.
    KvCommit(&'a SpkTreeCommitArgs),
}

impl TreeCall<'_> {
    /// The kernel family the call belongs to, marked as its tree form.
    pub fn family(&self) -> &'static str {
        match self {
            TreeCall::GdpDecode(..) => "K09 tree",
            TreeCall::DsaIndex(..) => "K11 tree",
            TreeCall::SampleVerify(..) => "K14 tree",
            TreeCall::KvCommit(..) => "KV tree",
        }
    }
    pub fn name(&self) -> &'static str {
        match self {
            TreeCall::GdpDecode(..) => "gdp_decode_tree",
            TreeCall::DsaIndex(..) => "dsa_index_tree",
            TreeCall::SampleVerify(..) => "sample_verify_tree",
            TreeCall::KvCommit(..) => "tree_kv_commit",
        }
    }
}

/// Emits the step program of a chain as that of a draft tree:
///
/// ```text
/// bound.emit_step(shape, &mut TreeSink::new(backend, tree, slot, &geometry))
/// ```
///
/// with `shape.k` the drafts of the tree and its [`SpkTreeWindow`] at `tree`. Launches pass
/// through as they are, except K09, K11's top-k and K14 up to K14's verification: these go out as
/// [`TreeCall`]s, and behind the verification goes [`TreeCall::KvCommit`]. What follows it are the
/// drafter's passes of one row at the new position, a chain's again.
///
/// The record is data behind a fixed address, like the control block: a graph captured through a
/// sink serves every tree of its row count. One sink emits one step program, of one slot.
///
/// **No factor commit.** A chain's program stores most states as the factors of their update
/// ([`SPK_GDP_FACTOR_COMMIT`]). A row of a tree may start from any earlier row, so the sink has K09
/// store every state in full. That binds the steps around a tree's as well: the state it starts
/// from has to be in the ring in full, which it is not behind a chain's step that committed a draft
/// off the checkpoint grid ([`SpkStepCtl::factor_chain`]); and behind a tree's step the host puts
/// `commit_row` back to 0 before the next one reads the control block, as wherever it installs a
/// state.
pub struct TreeSink<'a> {
    inner: &'a mut dyn Backend,
    tree: Dev,
    commit: SpkTreeCommitArgs,
    verified: bool,
}

impl<'a> TreeSink<'a> {
    pub fn new(inner: &'a mut dyn Backend, tree: Dev, slot: Dev, geom: &StateGeometry) -> TreeSink<'a> {
        let commit = SpkTreeCommitArgs {
            ctl: 0,
            slot,
            tree,
            kv_row_bytes: geom.kv_row_bytes,
            index_key_bytes: geom.index_key_bytes,
            first_layer: 0,
            layers: geom.kv_layers as u32,
        };
        TreeSink { inner, tree, commit, verified: false }
    }

    /// Commits KV layer `layer` alone. For the drafter's half of a step run a second time, from the
    /// control block the step started from (the MTP drafter on demand): the trunk's layers are in
    /// line already, and moving them again would copy rows that have moved. The drafter's own layer,
    /// the last, is written again by that program and moves again.
    pub fn committing_only(mut self, layer: u32) -> TreeSink<'a> {
        (self.commit.first_layer, self.commit.layers) = (layer, 1);
        self
    }
}

/// One window record is one slot's window.
fn one_entry(rows: u32, entry_rows: u32) -> Result<(), BackendError> {
    if entry_rows == 0 || entry_rows == rows {
        return Ok(());
    }
    Err(BackendError::Unsupported(format!("a draft tree in a step program of {} slots", rows / entry_rows)))
}

impl Backend for TreeSink<'_> {
    fn launch(&mut self, call: &KernelCall<'_>) -> Result<(), BackendError> {
        match call {
            _ if self.verified => self.inner.launch(call),
            KernelCall::GdpDecode(a) => {
                one_entry(a.rows, a.entry_rows)?;
                let a = SpkGdpDecodeArgs { flags: a.flags & !SPK_GDP_FACTOR_COMMIT, ..**a };
                self.inner.launch_tree(&TreeCall::GdpDecode(&a, self.tree))
            }
            KernelCall::DsaIndex(a) if a.ops & SPK_DSA_TOPK != 0 => {
                one_entry(a.rows, a.entry_rows)?;
                self.inner.launch_tree(&TreeCall::DsaIndex(a, self.tree))
            }
            KernelCall::SampleVerify(a) => {
                one_entry(a.rows, a.entry_rows)?;
                self.inner.launch_tree(&TreeCall::SampleVerify(a, self.tree))?;
                if a.ops & SPK_SV_VERIFY != 0 {
                    self.verified = true;
                    self.inner.launch_tree(&TreeCall::KvCommit(&SpkTreeCommitArgs { ctl: a.ctl, ..self.commit }))?;
                }
                Ok(())
            }
            _ => self.inner.launch(call),
        }
    }
    fn caps(&self) -> &DeviceCaps {
        self.inner.caps()
    }
    fn alloc(&mut self, bytes: u64, class: MemClass) -> Result<Buf, BackendError> {
        self.inner.alloc(bytes, class)
    }
    fn free(&mut self, buf: Buf) {
        self.inner.free(buf)
    }
    fn adopt(&mut self, region: HostRegion, read_only: bool) -> Result<Dev, BackendError> {
        self.inner.adopt(region, read_only)
    }
    fn copy(&mut self, dst: BufSlice, src: BufSlice) -> Result<(), BackendError> {
        self.inner.copy(dst, src)
    }
    fn fork(&mut self) -> Result<(), BackendError> {
        self.inner.fork()
    }
    fn lane(&mut self, side: bool) -> Result<(), BackendError> {
        self.inner.lane(side)
    }
    fn join(&mut self) -> Result<(), BackendError> {
        self.inner.join()
    }
    fn begin_graph(&mut self) -> Result<(), BackendError> {
        self.inner.begin_graph()
    }
    fn end_graph(&mut self) -> Result<GraphId, BackendError> {
        self.inner.end_graph()
    }
    fn abort_graph(&mut self) {
        self.inner.abort_graph()
    }
    fn run_graph(&mut self, g: GraphId) -> Result<(), BackendError> {
        self.inner.run_graph(g)
    }
    fn sync(&mut self) -> Result<(), BackendError> {
        self.inner.sync()
    }
    fn write(&mut self, dst: Dev, data: &[u8]) -> Result<(), BackendError> {
        self.inner.write(dst, data)
    }
    fn read(&mut self, src: Dev, out: &mut [u8]) -> Result<(), BackendError> {
        self.inner.read(src, out)
    }
    fn device_info(&self) -> Option<SpkDeviceInfo> {
        self.inner.device_info()
    }
    fn host_ptr(&self, dev: Dev, bytes: u64) -> Option<*mut u8> {
        self.inner.host_ptr(dev, bytes)
    }
    fn release(&mut self, region: HostRegion) -> Result<(), BackendError> {
        self.inner.release(region)
    }
    fn advise_read_mostly(&mut self, dev: Dev, bytes: u64) -> Result<(), BackendError> {
        self.inner.advise_read_mostly(dev, bytes)
    }
    fn stream_read(&mut self, dev: Dev, bytes: u64) -> Result<Option<StreamRead>, BackendError> {
        self.inner.stream_read(dev, bytes)
    }
    fn stream_copy(&mut self, dst: Dev, src: Dev, bytes: u64) -> Result<Option<StreamRead>, BackendError> {
        self.inner.stream_copy(dst, src, bytes)
    }
    fn crc32c(&mut self, dev: Dev, bytes: u64) -> Result<Option<u32>, BackendError> {
        self.inner.crc32c(dev, bytes)
    }
    fn has_dense_kernels(&self) -> bool {
        self.inner.has_dense_kernels()
    }
    fn launch_dense(&mut self, call: &DenseCall<'_>) -> Result<(), BackendError> {
        self.inner.launch_dense(call)
    }
    fn max_window_rows(&self) -> u32 {
        self.inner.max_window_rows()
    }
    fn max_program_rows(&self) -> u32 {
        self.inner.max_program_rows()
    }
    fn has_tree_kernels(&self) -> bool {
        self.inner.has_tree_kernels()
    }
    fn launch_tree(&mut self, call: &TreeCall<'_>) -> Result<(), BackendError> {
        self.inner.launch_tree(call)
    }
    fn supports_v3(&self, op: V3Op) -> bool {
        self.inner.supports_v3(op)
    }
    fn launch_v3(&mut self, call: &V3Call<'_>) -> Result<(), BackendError> {
        self.inner.launch_v3(call)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::numerics::uniform_at;
    use crate::reference::ReferenceBackend;
    use crate::sampler::verify_commit;
    use crate::speculation::verify_tree;

    /// A pseudo-random number below `n`, the `i`-th of stream `seed`.
    fn below(seed: u64, i: u64, n: u32) -> u32 {
        (uniform_at(seed, i) * n as f32) as u32
    }

    /// A random tree of `rows` rows over a few tokens, siblings distinct.
    fn random(seed: u64, rows: usize) -> (WindowShape, Vec<TokenId>) {
        let (mut parents, mut tokens) = (vec![SPK_TREE_ROOT], vec![7]);
        let mut i = 0;
        while parents.len() < rows {
            let (p, t) = (below(seed, i, parents.len() as u32), 10 + below(seed, i + 1, 4));
            i += 2;
            if !(1..parents.len()).any(|r| parents[r] == p && tokens[r] == t) {
                parents.push(p);
                tokens.push(t);
            }
        }
        (WindowShape::from_parents(&parents).unwrap(), tokens)
    }

    #[test]
    fn the_record_has_the_documented_layout() {
        use std::mem::{offset_of, size_of};
        assert_eq!(size_of::<SpkTreeWindow>(), SpkTreeWindow::BYTES);
        let offsets = [
            offset_of!(SpkTreeWindow, rows),
            offset_of!(SpkTreeWindow, max_depth),
            offset_of!(SpkTreeWindow, live),
            offset_of!(SpkTreeWindow, window_ids),
            offset_of!(SpkTreeWindow, parent),
            offset_of!(SpkTreeWindow, depth),
            offset_of!(SpkTreeWindow, first_child),
            offset_of!(SpkTreeWindow, next_sibling),
            offset_of!(SpkTreeWindow, attend),
            offset_of!(SpkTreeWindow, admit),
            offset_of!(SpkTreeWindow, reserved),
        ];
        assert_eq!(offsets, [0, 4, 8, 16, 272, 336, 400, 464, 528, 1040, 1104]);
        assert_eq!((size_of::<SpkTreeCommitArgs>(), offset_of!(SpkTreeCommitArgs, kv_row_bytes)), (40, 24));
        for seed in 0..200 {
            let (shape, tokens) = random(seed, 1 + seed as usize % 16);
            let t = SpkTreeWindow::new(&shape, &tokens).unwrap();
            let b = t.to_bytes();
            assert_eq!(SpkTreeWindow::from_bytes(&b), t);
            // SAFETY: the record is plain integers with no padding (the offsets above).
            let raw = unsafe { std::slice::from_raw_parts((&t as *const SpkTreeWindow).cast::<u8>(), SpkTreeWindow::BYTES) };
            assert_eq!(raw, b, "the bytes of the C struct on a little-endian machine");
        }
    }

    #[test]
    fn a_record_describes_its_shape() {
        // 0 ─ 1 ─ 2, 1 ─ 3, 0 ─ 4 ─ 5.
        let shape = WindowShape::from_parents(&[SPK_TREE_ROOT, 0, 1, 1, 0, 4]).unwrap();
        let t = SpkTreeWindow::new(&shape, &[10, 11, 12, 13, 14, 15]).unwrap();
        assert_eq!((t.rows, t.max_depth, t.live), (6, 2, 0b11_1111));
        assert_eq!(t.attend[..6], [0b1, 0b11, 0b111, 0b1011, 0b1_0001, 0b11_0001]);
        assert_eq!(t.depth[..6], [0, 1, 2, 2, 1, 2]);
        assert_eq!((t.children(0).collect::<Vec<_>>(), t.children(1).collect::<Vec<_>>(), t.children(2).count()), (vec![1, 4], vec![2, 3], 0));
        assert_eq!((t.path(5).as_slice(), t.path(0).as_slice()), (&[0u32, 4, 5][..], &[0u32][..]));
        assert_eq!(t.moves(5).collect::<Vec<_>>(), [(4, 1), (5, 2)]);
        assert_eq!(t.moves(3).collect::<Vec<_>>(), [(3, 2)]);
        assert_eq!(t.moves(2).count(), 0, "the first child at every row is already in line");
        assert!(SpkTreeWindow::new(&shape, &[10, 11, 12, 12, 14, 15]).is_err(), "two children of row 1 carry token 12");
        assert!(SpkTreeWindow::new(&shape, &[10, 11, 12]).is_err(), "one token per row");
    }

    #[test]
    fn a_record_is_full_at_64_rows_and_a_longer_window_is_refused() {
        let tokens: Vec<TokenId> = (0..256).collect();
        let chain = |k: u8| SpkTreeWindow::new(&WindowShape::chain(k), &tokens[..=k as usize]);
        for k in [0, 1, 62, 63] {
            let t = chain(k).unwrap();
            let all = (1u128 << (k + 1)) - 1;
            assert_eq!((t.rows, t.max_depth, t.live as u128, t.attend[k as usize] as u128), (k as u32 + 1, k as u32, all, all));
        }
        for k in [64, 65, 255] {
            assert!(matches!(chain(k), Err(WindowError::Shape(_))), "{k} drafts");
        }
    }

    #[test]
    fn a_malformed_record_is_refused() {
        let shape = WindowShape::from_parents(&[SPK_TREE_ROOT, 0, 1, 1, 0, 4]).unwrap();
        let good = SpkTreeWindow::new(&shape, &[10, 11, 12, 13, 14, 15]).unwrap();
        assert_eq!(good.check(), Ok(()));
        type Fault = (&'static str, fn(&mut SpkTreeWindow));
        let faults: [Fault; 14] = [
            ("no rows", |t| t.rows = 0),
            ("more rows than the record holds", |t| t.rows = 65),
            ("a row outside the lists", |t| t.rows = 7),
            ("row 0 with a parent", |t| t.parent[0] = 0),
            ("a parent behind its child", |t| t.parent[2] = 3),
            ("a wrong depth", |t| t.depth[3] = 1),
            ("a sibling in the attention set", |t| t.attend[3] |= 1 << 2),
            ("an ancestor missing from it", |t| t.attend[5] &= !1),
            ("a child in no list", |t| t.next_sibling[2] = TREE_NO_ROW),
            ("a list that runs in a circle", |t| t.next_sibling[3] = 2),
            ("a child in another row's list", |t| t.first_child[5] = 2),
            ("a child outside the window", |t| t.first_child[5] = 9),
            ("a dead root", |t| t.live &= !1),
            ("a live row below a dead one", |t| t.live &= !(1 << 4)),
        ];
        for (what, fault) in faults {
            let mut t = good;
            fault(&mut t);
            assert!(t.check().is_err(), "{what}");
        }
    }

    /// There is one record, for one entry's window: a launch over the windows of several does not
    /// reach the backend.
    #[test]
    fn a_tree_in_a_program_of_several_slots_is_refused() {
        let mut b = ReferenceBackend::new();
        let geom = StateGeometry { kv_layers: 1, kv_row_bytes: 8, index_key_bytes: 4, recurrent_bytes: 64, checkpoint_grid: 64, ring_entries: 5 };
        let calls = |rows: u32, entry_rows: u32| {
            [
                OwnedCall::GdpDecode(SpkGdpDecodeArgs { rows, entry_rows, ..Default::default() }),
                OwnedCall::DsaIndex(SpkDsaIndexArgs { rows, entry_rows, ops: SPK_DSA_APPEND | SPK_DSA_TOPK, ..Default::default() }),
                OwnedCall::SampleVerify(SpkSampleArgs { rows, entry_rows, ops: SPK_SV_SAMPLE | SPK_SV_VERIFY, ..Default::default() }),
            ]
        };
        for c in calls(4, 2) {
            let e = TreeSink::new(&mut b, 0, 0, &geom).launch(&c.as_call()).unwrap_err();
            assert!(matches!(&e, BackendError::Unsupported(m) if m == "a draft tree in a step program of 2 slots"), "{e}");
        }
        assert!(b.launch_counts().is_empty(), "{:?}", b.launch_counts());
        // One entry's does, and says that there is no record at address 0.
        for c in calls(4, 0).into_iter().chain(calls(4, 4)) {
            let e = TreeSink::new(&mut b, 0, 0, &geom).launch(&c.as_call()).unwrap_err();
            assert!(!matches!(e, BackendError::Unsupported(_)), "{e}");
        }
        assert_eq!(b.launch_counts().iter().map(|(k, n)| (*k, *n)).collect::<Vec<_>>(), [("K09 tree", 2), ("K11 tree", 2), ("K14 tree", 2)]);
    }

    #[test]
    fn on_a_chain_the_walk_is_version_1s_verification() {
        for i in 0..4000u64 {
            let k = below(1, i, 8) as usize;
            let mut ctl = SpkStepCtl {
                position: 100 + i,
                rows: 1 + k as u32,
                k_drafts: k as u32,
                ring_base: below(2, i, 9),
                flags_out: below(3, i, 8),
                n_stop_ids: below(4, i, 2),
                ..Default::default()
            };
            ctl.stop_ids[0] = 12;
            let sampled: Vec<u32> = (0..8).map(|r| 10 + below(5, 8 * i + r, 3)).collect();
            // Drafts that mostly follow the samples, so that every length is accepted.
            for r in 0..8usize {
                let right = below(6, 8 * i + r as u64, 4) > 0;
                ctl.window_ids[r] = if r == 0 { 9 } else { sampled[r - 1] + !right as u32 };
            }
            let tree = SpkTreeWindow::new(&WindowShape::chain(k as u8), &ctl.window_ids[..=k]).unwrap();
            let mut chain = ctl;
            verify_commit(&mut chain, &sampled, 9);
            verify_commit_tree(&mut ctl, &tree, &sampled, 9);
            assert_eq!(ctl.to_bytes(), chain.to_bytes(), "K = {k}");
        }
    }

    #[test]
    fn the_walk_commits_the_path_the_samples_take() {
        let mut deepest = 0;
        for seed in 0..4000u64 {
            let rows = 1 + below(seed, 1 << 40, 8) as usize;
            let (shape, tokens) = random(seed, rows);
            let sampled: Vec<u32> = (0..rows as u64).map(|r| 10 + below(seed, (1 << 41) + r, 4)).collect();
            let mut ctl = SpkStepCtl { position: 1000, k_drafts: rows as u32 - 1, ring_base: 3, ..Default::default() };
            ctl.window_ids[..rows].copy_from_slice(&tokens);
            let mut tree = SpkTreeWindow::new(&shape, &tokens).unwrap();
            let want = verify_tree(&shape, &tokens, &sampled);
            let before = ctl;
            verify_commit_tree(&mut ctl, &tree, &sampled, 9);
            let n = want.emitted.len();
            deepest = deepest.max(n);
            assert_eq!((&ctl.emit_ids[..n], ctl.n_emit as usize, ctl.n_acc as usize), (want.emitted.as_slice(), n, n - 1));
            assert_eq!(tree.path(ctl.commit_row).as_slice(), want.path.as_slice());
            assert_eq!(tree.moves(ctl.commit_row).collect::<Vec<_>>(), want.moves.to_vec());
            assert_eq!((ctl.position, ctl.context_len, ctl.prev_position, ctl.prev_ring_base), (1000 + n as u64, 1000 + n as u64, 1000, 3));
            assert_eq!((ctl.ring_base, ctl.window_ids[0]), ((3 + 1 + ctl.commit_row) % 9, want.emitted[n - 1]));
            // A stop token on the path ends the step with itself, and a dead row before itself.
            if n > 1 {
                let mut stopped = before;
                (stopped.n_stop_ids, stopped.stop_ids[0]) = (1, want.emitted[0]);
                verify_commit_tree(&mut stopped, &tree, &sampled, 9);
                assert_eq!((stopped.n_emit, stopped.commit_row, stopped.flags_out & CTL_STOP_HIT), (1, 0, CTL_STOP_HIT));
                assert_eq!(stopped.n_acc as usize, n - 1, "as verify_commit counts them");
                let first = want.path[1] as usize;
                tree.live = (0..rows).filter(|&r| !shape.sees(r, first)).map(|r| 1 << r).sum();
                assert_eq!(tree.check(), Ok(()));
                let mut cut = before;
                verify_commit_tree(&mut cut, &tree, &sampled, 9);
                assert_eq!((cut.n_emit, cut.n_acc, cut.window_ids[0]), (1, 0, want.emitted[0]), "right, but not verified: emitted all the same");
            }
        }
        assert!(deepest >= 4, "the trees were walked {deepest} tokens deep at most");
    }
}
