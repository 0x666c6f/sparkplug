//! The draft tree: the rows of one window when the drafts are not a single chain.
//!
//! Row 0 is the last emitted token. Every other row is a draft whose **parent row** is the row
//! of the token it follows; a row at **depth** `d` stands at position `position + d`. Rows are
//! numbered so that a parent comes before its children, and a row may read, besides the committed
//! context, exactly the window rows of its ancestors and itself: bit `j` of [`DraftTree::attend`]
//! says that row `j` is one of them. A chain is the tree in which row `r` has parent `r − 1`.
//!
//! [`TreeBuilder`] makes a tree out of what several drafters propose. Proposals are merged by
//! token under the same parent, each with a **confidence**: the drafter's estimate of the
//! probability that the draft is accepted given that its parent was. The product along a path is
//! the probability the row is accepted at all, and their sum over the rows is what a step expects
//! to accept; [`TreeBuilder::rank`] keeps the K rows that maximise it.
//!
//! Rows are laid out depth first, best child first. The greedy path, the best child at every
//! row, is then rows 0, 1, 2, … (its KV rows are already where a commit wants them), and a GDP
//! mixer walks most of the window with its state in registers: it reloads a parent's state only
//! at a row whose parent is not the row before it ([`DraftTree::jumps`]).
use std::ops::BitOr;

use crate::frontier::{Entry, Frontier};
use crate::{SpecError, TokenId, MAX_ROWS};

/// "No row": the parent of row 0 and the end of a list of children.
pub const NO_ROW: u8 = u8::MAX;

/// Which drafters proposed a draft. A set, because two drafters can propose the same token.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Hash)]
pub struct Sources(pub u8);

impl Sources {
    pub const NONE: Sources = Sources(0);
    /// The lookup drafter ([`crate::lookup`]).
    pub const LOOKUP: Sources = Sources(1);
    /// The MTP drafter of the model.
    pub const MTP: Sources = Sources(2);
    /// An autoregressive draft head expanded to several candidates per node (EAGLE-style).
    pub const EAGLE: Sources = Sources(4);
    /// A block drafter that proposes several positions in one pass (DFlash-style).
    pub const DFLASH: Sources = Sources(8);
    pub const OTHER: Sources = Sources(0x80);

    pub const fn contains(self, other: Sources) -> bool {
        self.0 & other.0 == other.0
    }
}

impl BitOr for Sources {
    type Output = Sources;
    fn bitor(self, rhs: Sources) -> Sources {
        Sources(self.0 | rhs.0)
    }
}

#[inline]
fn unit(x: f32) -> f32 {
    if x.is_nan() {
        0.0
    } else {
        x.clamp(0.0, 1.0)
    }
}

/// The rows of one window as a tree. A plain value of fixed size: building one allocates nothing. Two
/// are equal when their rows are, whatever windows were built in them before.
#[derive(Debug, Clone)]
pub struct DraftTree {
    n: u8,
    token: [TokenId; MAX_ROWS],
    parent: [u8; MAX_ROWS],
    depth: [u8; MAX_ROWS],
    rank: [u8; MAX_ROWS],
    first_child: [u8; MAX_ROWS],
    last_child: [u8; MAX_ROWS],
    next_sibling: [u8; MAX_ROWS],
    sources: [u8; MAX_ROWS],
    conf: [f32; MAX_ROWS],
    path_prob: [f32; MAX_ROWS],
    attend: [u64; MAX_ROWS],
}

impl PartialEq for DraftTree {
    /// The rows from `n` on are what longer windows left. Of the others, the rest follows from these four.
    fn eq(&self, other: &Self) -> bool {
        let n = self.n as usize;
        self.n == other.n
            && self.token[..n] == other.token[..n]
            && self.parent[..n] == other.parent[..n]
            && self.sources[..n] == other.sources[..n]
            && self.conf[..n] == other.conf[..n]
    }
}

impl DraftTree {
    /// The window of a K = 0 step: row 0 alone.
    pub fn new(root: TokenId) -> Self {
        let mut t = DraftTree {
            n: 0,
            token: [0; MAX_ROWS],
            parent: [NO_ROW; MAX_ROWS],
            depth: [0; MAX_ROWS],
            rank: [0; MAX_ROWS],
            first_child: [NO_ROW; MAX_ROWS],
            last_child: [NO_ROW; MAX_ROWS],
            next_sibling: [NO_ROW; MAX_ROWS],
            sources: [0; MAX_ROWS],
            conf: [0.0; MAX_ROWS],
            path_prob: [0.0; MAX_ROWS],
            attend: [0; MAX_ROWS],
        };
        t.reset(root);
        t
    }

    /// Back to row 0 alone.
    pub fn reset(&mut self, root: TokenId) {
        self.n = 1;
        self.token[0] = root;
        self.parent[0] = NO_ROW;
        self.depth[0] = 0;
        self.rank[0] = 0;
        self.first_child[0] = NO_ROW;
        self.last_child[0] = NO_ROW;
        self.next_sibling[0] = NO_ROW;
        self.sources[0] = 0;
        self.conf[0] = 1.0;
        self.path_prob[0] = 1.0;
        self.attend[0] = 1;
    }

    /// The window version 1 runs: `drafts` one after the other.
    pub fn chain(root: TokenId, drafts: &[TokenId]) -> Result<Self, SpecError> {
        let mut t = DraftTree::new(root);
        for (i, &d) in drafts.iter().enumerate() {
            t.push(i, d, 1.0, Sources::OTHER)?;
        }
        Ok(t)
    }

    /// Row `i + 1` carries `tokens[i]` under parent row `parents[i]`, which must be at most `i`.
    pub fn from_parents(root: TokenId, tokens: &[TokenId], parents: &[u8]) -> Result<Self, SpecError> {
        if tokens.len() != parents.len() {
            return Err(SpecError::Tree("one parent row per draft"));
        }
        let mut t = DraftTree::new(root);
        for (&tok, &p) in tokens.iter().zip(parents) {
            t.push(p as usize, tok, 1.0, Sources::OTHER)?;
        }
        Ok(t)
    }

    /// Appends a draft under `parent` and returns its row. Children keep the order in which they
    /// are appended: that order is their rank.
    pub fn push(&mut self, parent: usize, token: TokenId, conf: f32, sources: Sources) -> Result<usize, SpecError> {
        let row = self.n as usize;
        if row == MAX_ROWS {
            return Err(SpecError::Capacity("a window holds at most 64 rows"));
        }
        if parent >= row {
            return Err(SpecError::Tree("the parent row must come before its child"));
        }
        let mut c = self.first_child[parent];
        let mut rank = 0u8;
        while c != NO_ROW {
            if self.token[c as usize] == token {
                return Err(SpecError::Tree("two children of one row carry the same token"));
            }
            c = self.next_sibling[c as usize];
            rank += 1;
        }
        self.token[row] = token;
        self.parent[row] = parent as u8;
        self.depth[row] = self.depth[parent] + 1;
        self.rank[row] = rank;
        self.first_child[row] = NO_ROW;
        self.last_child[row] = NO_ROW;
        self.next_sibling[row] = NO_ROW;
        self.sources[row] = sources.0;
        self.conf[row] = unit(conf);
        self.path_prob[row] = self.path_prob[parent] * self.conf[row];
        self.attend[row] = self.attend[parent] | (1u64 << row);
        if self.last_child[parent] == NO_ROW {
            self.first_child[parent] = row as u8;
        } else {
            self.next_sibling[self.last_child[parent] as usize] = row as u8;
        }
        self.last_child[parent] = row as u8;
        self.n += 1;
        Ok(row)
    }

    /// Rows of the window, M = 1 + K.
    pub fn rows(&self) -> usize {
        self.n as usize
    }

    /// K: the drafts of the window.
    pub fn drafts(&self) -> usize {
        self.n as usize - 1
    }

    pub fn token(&self, row: usize) -> TokenId {
        self.token[row]
    }

    pub fn parent(&self, row: usize) -> Option<usize> {
        (self.parent[row] != NO_ROW).then_some(self.parent[row] as usize)
    }

    /// Distance from row 0; the row stands at `position + depth`.
    pub fn depth(&self, row: usize) -> usize {
        self.depth[row] as usize
    }

    /// Rank among the children of its parent, in the order they were proposed.
    pub fn rank(&self, row: usize) -> usize {
        self.rank[row] as usize
    }

    pub fn sources(&self, row: usize) -> Sources {
        Sources(self.sources[row])
    }

    /// The estimated probability that the row is accepted given that its parent was.
    pub fn conf(&self, row: usize) -> f32 {
        self.conf[row]
    }

    /// The estimated probability that the row is accepted: the product of `conf` from row 0 down.
    pub fn path_prob(&self, row: usize) -> f32 {
        self.path_prob[row]
    }

    /// Accepted drafts a step expects, by the drafters' own estimates.
    pub fn expected_accepted(&self) -> f32 {
        self.path_prob[1..self.n as usize].iter().sum()
    }

    /// The children of `row` in rank order.
    pub fn children(&self, row: usize) -> Children<'_> {
        Children { tree: self, next: self.first_child[row] }
    }

    /// The child of `row` that carries `token`.
    pub fn child_with_token(&self, row: usize, token: TokenId) -> Option<usize> {
        self.children(row).find(|&c| self.token[c] == token)
    }

    /// The window rows `row` may read: its ancestors and itself. Bit `j` stands for row `j`.
    pub fn attend(&self, row: usize) -> u64 {
        self.attend[row]
    }

    /// May `row` read the KV row of window row `other`?
    pub fn visible(&self, row: usize, other: usize) -> bool {
        self.attend[row] >> other & 1 == 1
    }

    /// The rows below `row`, itself included.
    pub fn subtree(&self, row: usize) -> u64 {
        let mut m = 0u64;
        for (r, set) in self.attend[..self.n as usize].iter().enumerate() {
            if set >> row & 1 == 1 {
                m |= 1 << r;
            }
        }
        m
    }

    /// Every row of the window as a bit set.
    pub fn all_rows(&self) -> u64 {
        if self.n as usize == MAX_ROWS {
            u64::MAX
        } else {
            (1u64 << self.n) - 1
        }
    }

    /// `live` without the rows that have a dead ancestor: a row computed on a dead row's state is
    /// dead too. Row 0 is always live.
    pub fn close_live(&self, live: u64) -> u64 {
        let mut out = 1u64;
        for (r, parent) in self.parent[..self.n as usize].iter().enumerate().skip(1) {
            if live >> r & 1 == 1 && out >> parent & 1 == 1 {
                out |= 1 << r;
            }
        }
        out
    }

    pub fn max_depth(&self) -> usize {
        self.depth[..self.n as usize].iter().copied().max().unwrap_or(0) as usize
    }

    /// Rows without children.
    pub fn leaves(&self) -> usize {
        (0..self.n as usize).filter(|&r| self.first_child[r] == NO_ROW).count()
    }

    /// Rows whose parent is not the row before them: where a recurrent mixer reloads state.
    pub fn jumps(&self) -> usize {
        (1..self.n as usize).filter(|&r| self.parent[r] as usize != r - 1).count()
    }

    pub fn is_chain(&self) -> bool {
        self.jumps() == 0
    }

    /// The rows from row 0 down to `row`, in that order; returns how many.
    pub fn path(&self, row: usize, out: &mut [u8; MAX_ROWS]) -> usize {
        let len = self.depth[row] as usize + 1;
        let mut r = row;
        for i in (0..len).rev() {
            out[i] = r as u8;
            r = self.parent[r] as usize;
        }
        len
    }

    /// The rows in the order a budget admits them: decreasing path probability, equal ones by
    /// row, so that a parent comes before the rows below it. Returns the number of rows.
    pub fn admission_order(&self, out: &mut [u8; MAX_ROWS]) -> usize {
        let n = self.n as usize;
        for (r, &p) in self.path_prob[..n].iter().enumerate() {
            let mut j = r;
            while j > 0 && p > self.path_prob[out[j - 1] as usize] {
                out[j] = out[j - 1];
                j -= 1;
            }
            out[j] = r as u8;
        }
        n
    }

    pub fn tokens(&self) -> &[TokenId] {
        &self.token[..self.n as usize]
    }

    /// Parent row of every row; [`NO_ROW`] for row 0.
    pub fn parents(&self) -> &[u8] {
        &self.parent[..self.n as usize]
    }

    /// Position offset of every row.
    pub fn depths(&self) -> &[u8] {
        &self.depth[..self.n as usize]
    }

    /// The attention bit set of every row: `M` words.
    pub fn masks(&self) -> &[u64] {
        &self.attend[..self.n as usize]
    }

    /// The attention sets as `M × M` bytes, row-major, 1 where row `r` reads row `j`.
    pub fn write_mask_bytes(&self, out: &mut [u8]) -> Result<usize, SpecError> {
        let n = self.n as usize;
        if out.len() < n * n {
            return Err(SpecError::Capacity("the mask needs rows × rows bytes"));
        }
        for r in 0..n {
            for j in 0..n {
                out[r * n + j] = (self.attend[r] >> j & 1) as u8;
            }
        }
        Ok(n * n)
    }

    /// The attention sets as an additive mask: 0 where row `r` reads row `j`, −∞ elsewhere.
    pub fn write_mask_additive(&self, out: &mut [f32]) -> Result<usize, SpecError> {
        let n = self.n as usize;
        if out.len() < n * n {
            return Err(SpecError::Capacity("the mask needs rows × rows values"));
        }
        for r in 0..n {
            for j in 0..n {
                out[r * n + j] = if self.attend[r] >> j & 1 == 1 { 0.0 } else { f32::NEG_INFINITY };
            }
        }
        Ok(n * n)
    }

    /// Fills the record the kernels read. `live` is closed over ancestors first.
    pub fn fill_window(&self, live: u64, out: &mut SpkTreeWindow) {
        let n = self.n as usize;
        *out = SpkTreeWindow::zeroed();
        out.rows = n as u32;
        out.max_depth = self.max_depth() as u32;
        out.live = self.close_live(live);
        out.window_ids[..n].copy_from_slice(&self.token[..n]);
        out.parent[..n].copy_from_slice(&self.parent[..n]);
        out.depth[..n].copy_from_slice(&self.depth[..n]);
        out.first_child[..n].copy_from_slice(&self.first_child[..n]);
        out.next_sibling[..n].copy_from_slice(&self.next_sibling[..n]);
        out.attend[..n].copy_from_slice(&self.attend[..n]);
        self.admission_order(&mut out.admit);
    }

    /// Checks every invariant the kernels and the verifier rely on.
    pub fn validate(&self) -> Result<(), SpecError> {
        let n = self.n as usize;
        if n == 0 || n > MAX_ROWS {
            return Err(SpecError::Tree("a window has 1 to 64 rows"));
        }
        if self.parent[0] != NO_ROW || self.depth[0] != 0 || self.attend[0] != 1 {
            return Err(SpecError::Tree("row 0 is the root"));
        }
        for r in 1..n {
            let p = self.parent[r] as usize;
            if p >= r {
                return Err(SpecError::Tree("the parent row must come before its child"));
            }
            if self.depth[r] != self.depth[p] + 1 {
                return Err(SpecError::Tree("depth is the parent's plus one"));
            }
            if self.attend[r] != self.attend[p] | (1 << r) {
                return Err(SpecError::Tree("a row reads its ancestors and itself"));
            }
            if self.attend[r].count_ones() as usize != self.depth[r] as usize + 1 {
                return Err(SpecError::Tree("a row reads one row per depth"));
            }
            if !(0.0..=1.0).contains(&self.conf[r]) || self.path_prob[r] > self.path_prob[p] {
                return Err(SpecError::Tree("confidences are probabilities"));
            }
        }
        for r in 0..n {
            let mut seen: [TokenId; MAX_ROWS] = [0; MAX_ROWS];
            for (rank, c) in self.children(r).enumerate() {
                if self.parent[c] as usize != r || self.rank[c] as usize != rank {
                    return Err(SpecError::Tree("children are listed under their parent in rank order"));
                }
                if seen[..rank].contains(&self.token[c]) {
                    return Err(SpecError::Tree("two children of one row carry the same token"));
                }
                seen[rank] = self.token[c];
            }
        }
        let listed: usize = (0..n).map(|r| self.children(r).count()).sum();
        if listed != n - 1 {
            return Err(SpecError::Tree("every draft is the child of one row"));
        }
        Ok(())
    }
}

/// The children of a row, in rank order.
#[derive(Debug, Clone)]
pub struct Children<'a> {
    tree: &'a DraftTree,
    next: u8,
}

impl Iterator for Children<'_> {
    type Item = usize;
    fn next(&mut self) -> Option<usize> {
        if self.next == NO_ROW {
            return None;
        }
        let row = self.next as usize;
        self.next = self.tree.next_sibling[row];
        Some(row)
    }
}

/// The window of one decode step as kernels would read it: the tree-shaped counterpart of
/// `window_ids` and `rows` in `SpkStepCtl` (ARCHITECTURE.md §5.3). 1,152 bytes, nine lines of
/// 128; fixed layout, little-endian. The tree launches of the engine read it
/// (`sparkplug_core::tree`, docs/V2_SPEC_TREE.md §7.5); the reference backend has them, the CUDA
/// backend not yet.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpkTreeWindow {
    /// `M = 1 + K`.
    pub rows: u32, //                        0
    pub max_depth: u32, //                   4
    /// Rows whose state may be committed; bit 0 is always set.
    pub live: u64, //                        8
    /// Token of each row; `window_ids[0]` is the last emitted token.
    pub window_ids: [u32; MAX_ROWS], //     16
    /// Parent row; `0xFF` for row 0. Row `r` continues the GDP state written by its parent.
    pub parent: [u8; MAX_ROWS], //         272
    /// Row `r` stands at `position + depth[r]`; its KV row is written at arena index `position + r`.
    pub depth: [u8; MAX_ROWS], //          336
    pub first_child: [u8; MAX_ROWS], //    400
    pub next_sibling: [u8; MAX_ROWS], //   464
    /// Bit `j` of `attend[r]`: row `r` reads the KV row and indexer key of window row `j`.
    pub attend: [u64; MAX_ROWS], //        528
    /// The rows in the order a budget admits them: decreasing path probability, a parent before
    /// its children. A co-routing policy on the device drops the rows the planner drops by
    /// walking this list ([`DraftTree::admission_order`]).
    pub admit: [u8; MAX_ROWS], //         1040
    pub reserved: [u8; 48], //            1104
}

/// Size of [`SpkTreeWindow`].
pub const SPK_TREE_WINDOW_BYTES: usize = 1152;

impl SpkTreeWindow {
    pub const fn zeroed() -> Self {
        SpkTreeWindow {
            rows: 0,
            max_depth: 0,
            live: 0,
            window_ids: [0; MAX_ROWS],
            parent: [0; MAX_ROWS],
            depth: [0; MAX_ROWS],
            first_child: [0; MAX_ROWS],
            next_sibling: [0; MAX_ROWS],
            attend: [0; MAX_ROWS],
            admit: [0; MAX_ROWS],
            reserved: [0; 48],
        }
    }

    /// The record as the bytes a device reads.
    pub fn write_le(&self, out: &mut [u8]) -> Result<usize, SpecError> {
        if out.len() < SPK_TREE_WINDOW_BYTES {
            return Err(SpecError::Capacity("the window record is 1,152 bytes"));
        }
        out[0..4].copy_from_slice(&self.rows.to_le_bytes());
        out[4..8].copy_from_slice(&self.max_depth.to_le_bytes());
        out[8..16].copy_from_slice(&self.live.to_le_bytes());
        for (i, id) in self.window_ids.iter().enumerate() {
            out[16 + 4 * i..20 + 4 * i].copy_from_slice(&id.to_le_bytes());
        }
        out[272..336].copy_from_slice(&self.parent);
        out[336..400].copy_from_slice(&self.depth);
        out[400..464].copy_from_slice(&self.first_child);
        out[464..528].copy_from_slice(&self.next_sibling);
        for (i, m) in self.attend.iter().enumerate() {
            out[528 + 8 * i..536 + 8 * i].copy_from_slice(&m.to_le_bytes());
        }
        out[1040..1104].copy_from_slice(&self.admit);
        out[1104..1152].copy_from_slice(&self.reserved);
        Ok(SPK_TREE_WINDOW_BYTES)
    }
}

/// A tree shape fixed in advance: node `i` is the child of rank `rank[i]` of node `parent[i]`.
/// Node 0 is row 0. Shapes are built at start-up, not per step.
#[derive(Debug, Clone, PartialEq)]
pub struct TreeShape {
    n: u8,
    parent: [u8; MAX_ROWS],
    rank: [u8; MAX_ROWS],
}

impl TreeShape {
    /// `drafts` nodes, each the first child of the one before.
    pub fn chain(drafts: usize) -> Result<Self, SpecError> {
        let parents: Vec<u8> = (0..drafts.min(MAX_ROWS)).map(|i| i as u8).collect();
        Self::from_parents(&parents, &vec![0; parents.len()])
    }

    /// Node `i + 1` has parent `parents[i]`, at most `i`, and is that parent's child of rank `ranks[i]`.
    pub fn from_parents(parents: &[u8], ranks: &[u8]) -> Result<Self, SpecError> {
        if parents.len() != ranks.len() {
            return Err(SpecError::Tree("one rank per node"));
        }
        if parents.len() >= MAX_ROWS {
            return Err(SpecError::Capacity("a shape holds at most 63 drafts"));
        }
        let mut s = TreeShape { n: parents.len() as u8, parent: [0; MAX_ROWS], rank: [0; MAX_ROWS] };
        for (i, (&p, &r)) in parents.iter().zip(ranks).enumerate() {
            if p as usize > i {
                return Err(SpecError::Tree("the parent node must come before its child"));
            }
            if (0..i).any(|j| parents[j] == p && ranks[j] == r) {
                return Err(SpecError::Tree("two nodes of a shape are the same child"));
            }
            s.parent[i + 1] = p;
            s.rank[i + 1] = r;
        }
        Ok(s)
    }

    /// Every node at depth `d` has its `branching[d]` best children.
    pub fn full(branching: &[u8]) -> Result<Self, SpecError> {
        let (mut parents, mut ranks) = (vec![], vec![]);
        let mut level = vec![0u8];
        for &b in branching {
            let mut next = vec![];
            for &p in &level {
                for r in 0..b {
                    if parents.len() + 1 >= MAX_ROWS {
                        return Err(SpecError::Capacity("a shape holds at most 63 drafts"));
                    }
                    parents.push(p);
                    ranks.push(r);
                    next.push(parents.len() as u8);
                }
            }
            level = next;
        }
        Self::from_parents(&parents, &ranks)
    }

    /// A chain of `depth` first children; at every depth the `width − 1` next-best children as leaves.
    pub fn comb(depth: usize, width: usize) -> Result<Self, SpecError> {
        if width == 0 {
            return Self::chain(0);
        }
        if depth.saturating_mul(width) >= MAX_ROWS {
            return Err(SpecError::Capacity("a shape holds at most 63 drafts"));
        }
        let (mut parents, mut ranks) = (vec![], vec![]);
        let mut spine = 0u8;
        for _ in 0..depth {
            for r in 0..width {
                parents.push(spine);
                ranks.push(r as u8);
            }
            spine = (parents.len() - width + 1) as u8;
        }
        Self::from_parents(&parents, &ranks)
    }

    /// The shape of `drafts` nodes that expects the most accepted drafts when the child of rank
    /// `j` of an accepted node is accepted with probability `rank_accept[j]` (non-increasing).
    /// Best first over the infinite tree: a node's probability is the product along its path,
    /// which never grows going down or to the next rank, so the `drafts` largest form a tree.
    pub fn optimal(drafts: usize, rank_accept: &[f32]) -> Result<Self, SpecError> {
        if drafts >= MAX_ROWS {
            return Err(SpecError::Capacity("a shape holds at most 63 drafts"));
        }
        let (mut parents, mut ranks) = (vec![], vec![]);
        if rank_accept.is_empty() {
            return Self::from_parents(&parents, &ranks);
        }
        let mut frontier = Frontier::with_capacity(2 * drafts + 2);
        let mut tie = 0u32;
        frontier.push(Entry { key: unit(rank_accept[0]), tie, a: 0, b: 0, aux: 1.0 });
        while parents.len() < drafts {
            let Some(e) = frontier.pop() else { break };
            if e.key <= 0.0 {
                break;
            }
            parents.push(e.a as u8);
            ranks.push(e.b as u8);
            let node = parents.len() as u32;
            tie += 1;
            frontier.push(Entry { key: e.key * unit(rank_accept[0]), tie, a: node, b: 0, aux: e.key });
            if let Some(&next) = rank_accept.get(e.b as usize + 1) {
                tie += 1;
                frontier.push(Entry { key: e.aux * unit(next), tie, a: e.a, b: e.b + 1, aux: e.aux });
            }
        }
        Self::from_parents(&parents, &ranks)
    }

    /// Draft nodes of the shape.
    pub fn drafts(&self) -> usize {
        self.n as usize
    }

    /// Parent node of node `i` (1-based; node 0 is row 0).
    pub fn parent(&self, i: usize) -> usize {
        self.parent[i] as usize
    }

    pub fn rank(&self, i: usize) -> usize {
        self.rank[i] as usize
    }

    /// Accepted drafts the shape expects under `rank_accept`.
    pub fn expected_accepted(&self, rank_accept: &[f32]) -> f32 {
        let mut p = [1.0f32; MAX_ROWS];
        let mut sum = 0.0;
        for i in 1..=self.n as usize {
            p[i] = p[self.parent[i] as usize] * rank_accept.get(self.rank[i] as usize).copied().map_or(0.0, unit);
            sum += p[i];
        }
        sum
    }
}

/// A node of the candidate tree a [`TreeBuilder`] is collecting.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NodeId(u16);

const NONE: u16 = u16::MAX;

#[derive(Debug, Clone, Copy)]
struct Cand {
    token: TokenId,
    conf: f32,
    path_prob: f32,
    parent: u16,
    first_child: u16,
    last_child: u16,
    next_sibling: u16,
    /// Selection index: 0 for the root, 1..=K for a kept node, `NONE` otherwise.
    sel: u16,
    depth: u8,
    sources: u8,
}

/// How the confidences of a draft proposed twice under one parent combine.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Merge {
    /// The larger of the two: agreement adds no confidence. The default.
    #[default]
    Max,
    /// `1 − (1 − a)(1 − b)`: the two drafters are treated as independent witnesses.
    NoisyOr,
}

/// How a [`TreeShape`] numbers the children of a node.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RankBy {
    /// Rank 0 is the most confident child.
    Confidence,
    /// Rank 0 is the child proposed first. What the rejection rule needs: the order in which a
    /// drafter sampled its children.
    Proposal,
}

/// Collects the proposals of the drafters for one step and turns them into a [`DraftTree`].
#[derive(Debug, Clone)]
pub struct TreeBuilder {
    nodes: Vec<Cand>,
    cap: usize,
    frontier: Frontier,
    ranked: Vec<u16>,
    merge: Merge,
}

impl TreeBuilder {
    /// A builder that can hold `candidates` proposed drafts per step (at most 65,000). It holds none, and
    /// token 0 as row 0, until the first [`TreeBuilder::begin`].
    pub fn new(candidates: usize) -> Self {
        let cap = candidates.clamp(1, 65_000) + 1;
        let mut b = TreeBuilder {
            nodes: Vec::with_capacity(cap),
            cap,
            frontier: Frontier::with_capacity(cap + MAX_ROWS),
            ranked: Vec::with_capacity(MAX_ROWS),
            merge: Merge::Max,
        };
        b.begin(0);
        b
    }

    pub fn with_merge(mut self, merge: Merge) -> Self {
        self.merge = merge;
        self
    }

    /// Bytes the builder holds; fixed at construction.
    pub fn memory_bytes(&self) -> usize {
        self.cap * std::mem::size_of::<Cand>() + self.frontier.bytes() + MAX_ROWS * 2
    }

    /// Starts a step: forgets every proposal and takes `root`, the last emitted token, as row 0.
    pub fn begin(&mut self, root: TokenId) {
        self.nodes.clear();
        self.ranked.clear();
        self.nodes.push(Cand {
            token: root,
            conf: 1.0,
            path_prob: 1.0,
            parent: NONE,
            first_child: NONE,
            last_child: NONE,
            next_sibling: NONE,
            sel: 0,
            depth: 0,
            sources: 0,
        });
    }

    pub fn root(&self) -> NodeId {
        NodeId(0)
    }

    /// Proposed drafts so far.
    pub fn candidates(&self) -> usize {
        self.nodes.len().saturating_sub(1)
    }

    pub fn token(&self, node: NodeId) -> TokenId {
        self.nodes[node.0 as usize].token
    }

    pub fn depth(&self, node: NodeId) -> usize {
        self.nodes[node.0 as usize].depth as usize
    }

    /// The drafts proposed after `parent`, in the order they were.
    pub fn children(&self, parent: NodeId) -> impl Iterator<Item = NodeId> + '_ {
        let listed = |c: u16| (c != NONE).then_some(NodeId(c));
        std::iter::successors(listed(self.nodes[parent.0 as usize].first_child), move |c| listed(self.nodes[c.0 as usize].next_sibling))
    }

    /// The probability that none of the drafts proposed after `parent` is right: 1 when there are
    /// none.
    pub fn left(&self, parent: NodeId) -> f32 {
        unit(1.0 - self.children(parent).map(|c| self.nodes[c.0 as usize].conf).sum::<f32>())
    }

    /// Proposes `token` after `parent` with confidence `conf`. A token already proposed there is
    /// merged, not added. `None` when the builder is full or the draft would be deeper than a
    /// window can hold.
    pub fn add_child(&mut self, parent: NodeId, token: TokenId, conf: f32, sources: Sources) -> Option<NodeId> {
        let p = parent.0 as usize;
        if p >= self.nodes.len() {
            return None;
        }
        let (conf, merge) = (unit(conf), self.merge);
        let mut c = self.nodes[p].first_child;
        while c != NONE {
            let n = &mut self.nodes[c as usize];
            if n.token == token {
                n.conf = match merge {
                    Merge::Max => n.conf.max(conf),
                    Merge::NoisyOr => 1.0 - (1.0 - n.conf) * (1.0 - conf),
                };
                n.sources |= sources.0;
                return Some(NodeId(c));
            }
            c = n.next_sibling;
        }
        let depth = self.nodes[p].depth as usize + 1;
        if self.nodes.len() == self.cap || depth >= MAX_ROWS {
            return None;
        }
        let id = self.nodes.len() as u16;
        self.nodes.push(Cand {
            token,
            conf,
            path_prob: 0.0,
            parent: p as u16,
            first_child: NONE,
            last_child: NONE,
            next_sibling: NONE,
            sel: NONE,
            depth: depth as u8,
            sources: sources.0,
        });
        if self.nodes[p].last_child == NONE {
            self.nodes[p].first_child = id;
        } else {
            let last = self.nodes[p].last_child as usize;
            self.nodes[last].next_sibling = id;
        }
        self.nodes[p].last_child = id;
        Some(NodeId(id))
    }

    /// Proposes a chain of `(token, confidence)` drafts below `parent`; returns the deepest node reached.
    pub fn add_chain(&mut self, parent: NodeId, drafts: &[(TokenId, f32)], sources: Sources) -> NodeId {
        let mut at = parent;
        for &(token, conf) in drafts {
            match self.add_child(at, token, conf, sources) {
                Some(n) => at = n,
                None => break,
            }
        }
        at
    }

    /// Proposes the drafts of a block drafter: `levels[d]` are the candidates for the token `d + 1`
    /// positions after `parent`, each with its probability, most probable first and independent of
    /// which candidate came before. The `max_nodes` most probable combinations are added (best
    /// first over the product, one child and one sibling per node taken); returns how many. A token
    /// that a level lists twice is one candidate, as likely as the first of the two.
    pub fn add_lattice(&mut self, parent: NodeId, levels: &[&[(TokenId, f32)]], max_nodes: usize, sources: Sources) -> usize {
        if levels.is_empty() || levels[0].is_empty() || parent.0 as usize >= self.nodes.len() {
            return 0;
        }
        self.frontier.clear();
        // `a` is a level and the node that its candidates would follow, `b` the place of one of them: a level
        // can list more than 16 bits count, and nothing is deeper than a window.
        let below = |level: usize, node: NodeId| (level as u32) << 16 | node.0 as u32;
        let mut tie = 0u32;
        self.frontier.push(Entry { key: unit(levels[0][0].1), tie, a: below(0, parent), b: 0, aux: 1.0 });
        let mut added = 0;
        while added < max_nodes {
            let Some(e) = self.frontier.pop() else { break };
            let (level, node, alt) = ((e.a >> 16) as usize, NodeId(e.a as u16), e.b as usize);
            let (token, conf) = levels[level][alt];
            // The sibling is offered whether or not this node fits: it hangs off the same parent.
            if let Some(&(_, next)) = levels[level].get(alt + 1) {
                tie += 1;
                self.frontier.push(Entry { key: e.aux * unit(next), tie, a: e.a, b: e.b + 1, aux: e.aux });
            }
            // Proposed already, and by this level: what is behind it has been offered, too.
            if self.children(node).any(|c| self.token(c) == token) && levels[level][..alt].iter().any(|before| before.0 == token) {
                continue;
            }
            let Some(node) = self.add_child(node, token, conf, sources) else { continue };
            added += 1;
            if let Some(first) = levels.get(level + 1).and_then(|l| l.first()) {
                tie += 1;
                self.frontier.push(Entry { key: e.key * unit(first.1), tie, a: below(level + 1, node), b: 0, aux: e.key });
            }
        }
        added
    }

    /// The most probable proposed drafts that have no child yet, most probable first: where an
    /// autoregressive drafter should expand next. Returns how many were written.
    pub fn best_leaves(&mut self, out: &mut [NodeId]) -> usize {
        let mut n = 0;
        for i in 1..self.nodes.len() {
            let pp = self.nodes[self.nodes[i].parent as usize].path_prob * self.nodes[i].conf;
            self.nodes[i].path_prob = pp;
            if self.nodes[i].first_child != NONE {
                continue;
            }
            // Insert into `out[..n]`, kept in decreasing path probability.
            let mut at = n;
            while at > 0 && self.nodes[out[at - 1].0 as usize].path_prob < pp {
                at -= 1;
            }
            if at < out.len() {
                let end = n.min(out.len() - 1);
                out.copy_within(at..end, at + 1);
                out[at] = NodeId(i as u16);
                n = (n + 1).min(out.len());
            }
        }
        n
    }

    /// Ranks the proposed drafts by path probability, best first, up to `max_drafts` and down to
    /// `min_path_prob`; returns how many were ranked. Any prefix of the ranking is a tree: a
    /// draft never outranks its parent. The first `k` are the `k` drafts with the largest sum of
    /// path probabilities, the accepted drafts a step expects.
    pub fn rank(&mut self, max_drafts: usize, min_path_prob: f32) -> usize {
        for n in self.nodes.iter_mut().skip(1) {
            n.sel = NONE;
        }
        self.ranked.clear();
        self.frontier.clear();
        if self.nodes.is_empty() {
            return 0;
        }
        self.offer_children(0, 1.0);
        let limit = max_drafts.min(MAX_ROWS - 1);
        while self.ranked.len() < limit {
            let Some(e) = self.frontier.pop() else { break };
            if e.key < min_path_prob {
                break;
            }
            let node = e.a as usize;
            self.nodes[node].path_prob = e.key;
            self.ranked.push(node as u16);
            self.nodes[node].sel = self.ranked.len() as u16;
            self.offer_children(node, e.key);
        }
        self.ranked.len()
    }

    fn offer_children(&mut self, node: usize, path_prob: f32) {
        let mut c = self.nodes[node].first_child;
        while c != NONE {
            let n = &self.nodes[c as usize];
            self.frontier.push(Entry { key: path_prob * n.conf, tie: c as u32, a: c as u32, b: 0, aux: 0.0 });
            c = n.next_sibling;
        }
    }

    /// Drafts ranked by the last [`TreeBuilder::rank`].
    pub fn ranked(&self) -> usize {
        self.ranked.len()
    }

    /// Path probability of the `i`-th ranked draft (0-based); non-increasing in `i`.
    pub fn ranked_path_prob(&self, i: usize) -> f32 {
        self.nodes[self.ranked[i] as usize].path_prob
    }

    /// Whether the `i`-th draft of the last [`TreeBuilder::rank`] is a jump in the window
    /// [`TreeBuilder::build`] lays out: it is unless it is the best ranked child of its parent,
    /// whatever prefix of the ranking is kept.
    pub fn ranked_jump(&self, i: usize) -> bool {
        let mut c = self.nodes[self.nodes[self.ranked[i] as usize].parent as usize].first_child;
        while c != NONE {
            let n = &self.nodes[c as usize];
            // `sel` is the place in the ranking, from 1.
            if n.sel != NONE && n.sel as usize <= i {
                return true;
            }
            c = n.next_sibling;
        }
        false
    }

    /// Where the parent of the `i`-th ranked draft is in the ranking: before `i`, or `None` when it
    /// is row 0.
    pub fn ranked_parent(&self, i: usize) -> Option<usize> {
        let parent = self.nodes[self.ranked[i] as usize].parent as usize;
        (self.nodes[parent].sel as usize).checked_sub(1)
    }

    /// The drafters that proposed the `i`-th ranked draft.
    pub fn ranked_sources(&self, i: usize) -> Sources {
        Sources(self.nodes[self.ranked[i] as usize].sources)
    }

    /// Lays out the first `k` ranked drafts as a window.
    pub fn build(&mut self, k: usize, out: &mut DraftTree) -> usize {
        let k = k.min(self.ranked.len());
        let mut keys = [0u16; MAX_ROWS];
        for (i, key) in keys.iter_mut().enumerate().take(k + 1) {
            *key = i as u16;
        }
        self.layout(k, &keys, out);
        k
    }

    /// [`TreeBuilder::rank`] then [`TreeBuilder::build`] of everything ranked: the K most
    /// probable drafts, whatever shape that is.
    pub fn build_dynamic(&mut self, max_drafts: usize, min_path_prob: f32, out: &mut DraftTree) -> usize {
        let k = self.rank(max_drafts, min_path_prob);
        self.build(k, out)
    }

    /// The most confident chain of at most `k` drafts.
    pub fn build_chain(&mut self, k: usize, out: &mut DraftTree) -> usize {
        for n in self.nodes.iter_mut().skip(1) {
            n.sel = NONE;
        }
        self.ranked.clear();
        let keys = [0u16; MAX_ROWS];
        let mut at = 0usize;
        while self.ranked.len() < k.min(MAX_ROWS - 1) {
            let Some(c) = self.nth_child(at, 0, RankBy::Confidence) else { break };
            self.nodes[c].path_prob = self.nodes[at].path_prob * self.nodes[c].conf;
            self.ranked.push(c as u16);
            self.nodes[c].sel = self.ranked.len() as u16;
            at = c;
        }
        let k = self.ranked.len();
        self.layout(k, &keys, out);
        k
    }

    /// Fills `shape` with the proposed drafts: node `i` takes the child of rank `rank[i]` of the
    /// draft node `parent[i]` took. A node whose draft does not exist is left out with everything
    /// below it. Returns the drafts placed.
    pub fn build_static(&mut self, shape: &TreeShape, by: RankBy, out: &mut DraftTree) -> usize {
        for n in self.nodes.iter_mut().skip(1) {
            n.sel = NONE;
        }
        self.ranked.clear();
        let mut taken = [NONE; MAX_ROWS];
        let mut keys = [0u16; MAX_ROWS];
        taken[0] = 0;
        for i in 1..=shape.drafts() {
            let p = taken[shape.parent(i)];
            if p == NONE {
                continue;
            }
            let Some(c) = self.nth_child(p as usize, shape.rank(i), by) else { continue };
            taken[i] = c as u16;
            self.nodes[c].path_prob = self.nodes[p as usize].path_prob * self.nodes[c].conf;
            self.ranked.push(c as u16);
            self.nodes[c].sel = self.ranked.len() as u16;
            keys[self.ranked.len()] = shape.rank(i) as u16;
        }
        let k = self.ranked.len();
        self.layout(k, &keys, out);
        k
    }

    /// The child of `node` of rank `rank`.
    fn nth_child(&self, node: usize, rank: usize, by: RankBy) -> Option<usize> {
        let mut c = self.nodes[node].first_child;
        let mut i = 0;
        while c != NONE {
            let n = &self.nodes[c as usize];
            let r = match by {
                RankBy::Proposal => i,
                RankBy::Confidence => {
                    // Children better than this one: more confident, or as confident and proposed earlier.
                    let (mut better, mut o, mut j) = (0, self.nodes[node].first_child, 0);
                    while o != NONE {
                        let m = &self.nodes[o as usize];
                        if m.conf > n.conf || (m.conf == n.conf && j < i) {
                            better += 1;
                        }
                        o = m.next_sibling;
                        j += 1;
                    }
                    better
                }
            };
            if r == rank {
                return Some(c as usize);
            }
            c = n.next_sibling;
            i += 1;
        }
        None
    }

    /// Lays out `ranked[..k]` depth first, children in increasing `keys[selection index]`.
    fn layout(&mut self, k: usize, keys: &[u16; MAX_ROWS], out: &mut DraftTree) {
        out.reset(self.nodes[0].token);
        // Lists of kept children per kept node, by selection index (0 is the root), in
        // decreasing key: the depth-first stack then pops them in increasing key.
        let mut first = [NONE; MAX_ROWS];
        let mut next = [NONE; MAX_ROWS];
        for i in 1..=k {
            let ps = self.nodes[self.nodes[self.ranked[i - 1] as usize].parent as usize].sel as usize;
            let (mut prev, mut at) = (NONE, first[ps]);
            while at != NONE && keys[at as usize] > keys[i] {
                prev = at;
                at = next[at as usize];
            }
            next[i] = at;
            if prev == NONE {
                first[ps] = i as u16;
            } else {
                next[prev as usize] = i as u16;
            }
        }
        let mut row_of = [0u8; MAX_ROWS];
        let mut stack = [0u16; MAX_ROWS];
        let mut top = 0usize;
        let mut c = first[0];
        while c != NONE {
            stack[top] = c;
            top += 1;
            c = next[c as usize];
        }
        while top > 0 {
            top -= 1;
            let s = stack[top] as usize;
            let n = self.nodes[self.ranked[s - 1] as usize];
            let parent_row = row_of[self.nodes[n.parent as usize].sel as usize] as usize;
            let row = out.push(parent_row, n.token, n.conf, Sources(n.sources)).expect("a kept draft has a kept parent and a token of its own");
            row_of[s] = row as u8;
            let mut c = first[s];
            while c != NONE {
                stack[top] = c;
                top += 1;
                c = next[c as usize];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::SplitMix64;
    use std::mem::{offset_of, size_of};

    #[test]
    fn a_chain_is_the_window_of_version_1() {
        let t = DraftTree::chain(7, &[8, 9, 10]).unwrap();
        assert_eq!((t.rows(), t.drafts(), t.max_depth(), t.leaves(), t.jumps()), (4, 3, 3, 1, 0));
        assert!(t.is_chain());
        assert_eq!(t.tokens(), &[7, 8, 9, 10]);
        assert_eq!(t.parents(), &[NO_ROW, 0, 1, 2]);
        assert_eq!(t.depths(), &[0, 1, 2, 3]);
        // Causal: row r reads rows 0..=r.
        assert_eq!(t.masks(), &[0b1, 0b11, 0b111, 0b1111]);
        t.validate().unwrap();
        assert_eq!(DraftTree::new(3).rows(), 1);
    }

    #[test]
    fn a_tree_reads_ancestors_only() {
        //        0
        //      /   \
        //     1     4
        //    / \    |
        //   2   3   5
        let t = DraftTree::from_parents(100, &[11, 12, 13, 14, 15], &[0, 1, 1, 0, 4]).unwrap();
        t.validate().unwrap();
        assert_eq!(t.depths(), &[0, 1, 2, 2, 1, 2]);
        assert_eq!(t.masks(), &[0b000001, 0b000011, 0b000111, 0b001011, 0b010001, 0b110001]);
        assert!(t.visible(3, 1) && !t.visible(3, 2) && !t.visible(5, 1) && t.visible(5, 4));
        assert_eq!(t.children(1).collect::<Vec<_>>(), [2, 3]);
        assert_eq!(t.children(0).collect::<Vec<_>>(), [1, 4]);
        assert_eq!((t.rank(3), t.rank(4), t.rank(5)), (1, 1, 0));
        assert_eq!(t.child_with_token(1, 13), Some(3));
        assert_eq!(t.child_with_token(1, 14), None);
        assert_eq!(t.subtree(1), 0b001110);
        assert_eq!(t.subtree(0), t.all_rows());
        // Rows 3 and 4 do not continue the row before them.
        assert_eq!((t.leaves(), t.jumps()), (3, 2));
        let mut path = [0u8; MAX_ROWS];
        assert_eq!(t.path(5, &mut path), 3);
        assert_eq!(&path[..3], &[0, 4, 5]);
        // A dead row takes its subtree with it; row 0 cannot die.
        assert_eq!(t.close_live(0b111101), 0b110001);
        assert_eq!(t.close_live(0), 1);
        let mut bytes = [9u8; 36];
        assert_eq!(t.write_mask_bytes(&mut bytes).unwrap(), 36);
        assert_eq!(&bytes[18..24], &[1, 1, 0, 1, 0, 0]);
        let mut additive = [1.0f32; 36];
        t.write_mask_additive(&mut additive).unwrap();
        assert!(additive[18] == 0.0 && additive[20] == f32::NEG_INFINITY);
    }

    #[test]
    fn broken_trees_are_refused() {
        let mut t = DraftTree::new(1);
        assert_eq!(t.push(1, 5, 1.0, Sources::MTP), Err(SpecError::Tree("the parent row must come before its child")));
        t.push(0, 5, 1.0, Sources::MTP).unwrap();
        assert_eq!(t.push(0, 5, 1.0, Sources::MTP), Err(SpecError::Tree("two children of one row carry the same token")));
        assert!(DraftTree::from_parents(1, &[2, 3], &[0]).is_err());
        let drafts: Vec<TokenId> = (0..63).collect();
        let mut full = DraftTree::chain(999, &drafts).unwrap();
        assert_eq!((full.rows(), full.all_rows()), (64, u64::MAX));
        full.validate().unwrap();
        assert!(matches!(full.push(63, 1000, 1.0, Sources::MTP), Err(SpecError::Capacity(_))));
        // A confidence that is not a probability is clamped, and one that is not a number counts as 0.
        let mut t = DraftTree::new(1);
        t.push(0, 2, 7.0, Sources::MTP).unwrap();
        t.push(0, 3, f32::NAN, Sources::MTP).unwrap();
        assert_eq!((t.conf(1), t.conf(2)), (1.0, 0.0));
    }

    #[test]
    fn the_window_record_has_a_fixed_layout() {
        assert_eq!(size_of::<SpkTreeWindow>(), SPK_TREE_WINDOW_BYTES);
        assert_eq!(SPK_TREE_WINDOW_BYTES % 128, 0, "whole lines (CUDA_KERNELS.md §1.2 rule 10)");
        assert_eq!(
            (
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
            ),
            (0, 4, 8, 16, 272, 336, 400, 464, 528, 1040, 1104)
        );
        let t = DraftTree::from_parents(100, &[11, 12, 13], &[0, 1, 0]).unwrap();
        let mut w = SpkTreeWindow::zeroed();
        t.fill_window(u64::MAX, &mut w);
        assert_eq!((w.rows, w.max_depth, w.live), (4, 2, 0b1111));
        assert_eq!(&w.window_ids[..4], &[100, 11, 12, 13]);
        assert_eq!(&w.parent[..4], &[0xFF, 0, 1, 0]);
        assert_eq!(&w.first_child[..4], &[1, 2, 0xFF, 0xFF]);
        assert_eq!(&w.next_sibling[..4], &[0xFF, 3, 0xFF, 0xFF]);
        let mut bytes = vec![0xAAu8; SPK_TREE_WINDOW_BYTES];
        assert_eq!(w.write_le(&mut bytes).unwrap(), 1152);
        assert_eq!(&bytes[0..16], &[4, 0, 0, 0, 2, 0, 0, 0, 0b1111, 0, 0, 0, 0, 0, 0, 0]);
        assert_eq!(&bytes[16..24], &[100, 0, 0, 0, 11, 0, 0, 0]);
        assert_eq!((bytes[272], bytes[273], bytes[336 + 2]), (0xFF, 0, 2));
        // attend[2] = rows 0, 1, 2; attend[3] = rows 0 and 3.
        assert_eq!((bytes[528 + 16], bytes[528 + 24]), (0b0111, 0b1001));
        // Drafts of equal path probability are admitted in row order.
        assert_eq!(&bytes[1040..1044], &[0, 1, 2, 3]);
        assert!(bytes[1044..].iter().all(|&b| b == 0));
        assert!(w.write_le(&mut [0u8; 100]).is_err());
        // Otherwise the more probable row first; a parent before the rows below it.
        let mut t = DraftTree::new(100);
        let a = t.push(0, 11, 0.5, Sources::LOOKUP).unwrap();
        t.push(a, 12, 0.9, Sources::LOOKUP).unwrap();
        t.push(0, 13, 0.6, Sources::MTP).unwrap();
        t.fill_window(u64::MAX, &mut w);
        assert_eq!(&w.admit[..4], &[0, 3, 1, 2]);
    }

    #[test]
    fn proposals_of_two_drafters_merge_by_token() {
        let mut b = TreeBuilder::new(32);
        b.begin(1);
        // Lookup proposes 5 6 7; the MTP drafter proposes 5 6 9 and, as a second choice, 8.
        b.add_chain(b.root(), &[(5, 0.9), (6, 0.9), (7, 0.9)], Sources::LOOKUP);
        let six = b.add_chain(b.root(), &[(5, 0.6), (6, 0.95)], Sources::MTP);
        b.add_child(six, 9, 0.5, Sources::MTP);
        b.add_child(b.root(), 8, 0.2, Sources::MTP);
        assert_eq!((b.candidates(), b.depth(six), b.token(six)), (5, 2, 6));
        let mut t = DraftTree::new(0);
        assert_eq!(b.build_dynamic(8, 0.0, &mut t), 5);
        t.validate().unwrap();
        // Depth first, best child first: 5, 6, then 7 (0.9 · 0.95 · 0.9) before 9, then 8.
        assert_eq!(t.tokens(), &[1, 5, 6, 7, 9, 8]);
        assert_eq!(t.parents(), &[NO_ROW, 0, 1, 2, 2, 0]);
        assert_eq!(t.sources(1), Sources::LOOKUP | Sources::MTP);
        assert!(t.sources(1).contains(Sources::MTP) && !t.sources(3).contains(Sources::MTP));
        assert_eq!((t.conf(1), t.conf(2)), (0.9, 0.95), "the larger confidence wins");
        assert!((t.path_prob(3) - 0.9 * 0.95 * 0.9).abs() < 1e-6);
        assert!((t.expected_accepted() - (0.9 + 0.855 + 0.7695 + 0.4275 + 0.2)).abs() < 1e-5);
        // A budget of three keeps the three most probable drafts: the chain 5 6 7.
        assert_eq!(b.build_dynamic(3, 0.0, &mut t), 3);
        assert_eq!(t.tokens(), &[1, 5, 6, 7]);
        // A floor on the path probability stops earlier than the budget.
        assert_eq!(b.build_dynamic(8, 0.5, &mut t), 3);
        assert_eq!(b.build_chain(2, &mut t), 2);
        assert_eq!(t.tokens(), &[1, 5, 6]);
        // Independent witnesses instead of the larger confidence.
        let mut b = TreeBuilder::new(4).with_merge(Merge::NoisyOr);
        b.begin(1);
        b.add_child(b.root(), 5, 0.5, Sources::LOOKUP);
        b.add_child(b.root(), 5, 0.5, Sources::MTP);
        b.build_dynamic(4, 0.0, &mut t);
        assert_eq!(t.conf(1), 0.75);
    }

    /// Every ancestor-closed set of `k` candidates, by brute force.
    fn best_closed_sum(parent: &[usize], path_prob: &[f32], k: usize) -> f32 {
        let n = parent.len();
        let mut best = 0.0f32;
        for set in 0u32..1 << n {
            if set.count_ones() as usize != k {
                continue;
            }
            let closed = (0..n).all(|i| set >> i & 1 == 0 || parent[i] == usize::MAX || set >> parent[i] & 1 == 1);
            if closed {
                best = best.max((0..n).filter(|&i| set >> i & 1 == 1).map(|i| path_prob[i]).sum());
            }
        }
        best
    }

    #[test]
    fn ranking_keeps_the_drafts_that_expect_the_most_accepted_tokens() {
        let mut rng = SplitMix64(11);
        let mut t = DraftTree::new(0);
        for _ in 0..200 {
            let mut b = TreeBuilder::new(16);
            b.begin(0);
            let mut ids = vec![b.root()];
            let (mut parent, mut path_prob) = (vec![], vec![]);
            let n = 4 + rng.below(9) as usize;
            for i in 0..n {
                let p = rng.below(ids.len() as u64) as usize;
                let conf = 0.05 + 0.9 * rng.unit() as f32;
                // Token = index: no two children merge.
                ids.push(b.add_child(ids[p], i as TokenId + 1, conf, Sources::EAGLE).unwrap());
                parent.push(if p == 0 { usize::MAX } else { p - 1 });
                path_prob.push(conf * if p == 0 { 1.0 } else { path_prob[p - 1] });
            }
            for k in 1..=n.min(8) {
                assert_eq!(b.build_dynamic(k, 0.0, &mut t), k);
                t.validate().unwrap();
                let want = best_closed_sum(&parent, &path_prob, k);
                assert!((t.expected_accepted() - want).abs() < 1e-5, "k {k}: {} against {want}", t.expected_accepted());
                // The ranking is non-increasing and the layout is depth first: a first child follows its parent.
                assert!((1..b.ranked()).all(|i| b.ranked_path_prob(i) <= b.ranked_path_prob(i - 1)));
                for r in 0..t.rows() {
                    if let Some(c) = t.children(r).next() {
                        assert_eq!(c, r + 1, "the first child of row {r}");
                    }
                    let kids: Vec<usize> = t.children(r).collect();
                    assert!(kids.windows(2).all(|w| t.path_prob(w[0]) >= t.path_prob(w[1])), "best child first");
                }
                assert_eq!(t.jumps(), t.leaves() - 1, "one reload per extra leaf");
            }
        }
    }

    #[test]
    fn static_shapes() {
        let chain = TreeShape::chain(3).unwrap();
        assert_eq!((chain.drafts(), chain.parent(3), chain.rank(3)), (3, 2, 0));
        let full = TreeShape::full(&[2, 2]).unwrap();
        assert_eq!(full.drafts(), 6);
        assert_eq!((1..=6).map(|i| (full.parent(i), full.rank(i))).collect::<Vec<_>>(), [(0, 0), (0, 1), (1, 0), (1, 1), (2, 0), (2, 1)]);
        let comb = TreeShape::comb(3, 2).unwrap();
        assert_eq!((1..=6).map(|i| (comb.parent(i), comb.rank(i))).collect::<Vec<_>>(), [(0, 0), (0, 1), (1, 0), (1, 1), (3, 0), (3, 1)]);
        assert!(TreeShape::from_parents(&[0, 0], &[1, 1]).is_err(), "the same child twice");
        assert!(TreeShape::from_parents(&[1], &[0]).is_err(), "a parent after its child");
        assert!(TreeShape::full(&[8, 8]).is_err() && TreeShape::comb(8, 8).is_err() && TreeShape::chain(64).is_err());

        // Three ranked candidates under every node.
        let mut b = TreeBuilder::new(64);
        b.begin(0);
        let mut level = vec![b.root()];
        for d in 0..3u32 {
            let mut next = vec![];
            for (i, &p) in level.iter().enumerate() {
                // Proposed least confident first, so the two rankings differ.
                for (j, conf) in [0.1f32, 0.3, 0.6].into_iter().enumerate() {
                    next.push(b.add_child(p, 1000 * (d + 1) + 10 * i as u32 + j as u32, conf, Sources::EAGLE).unwrap());
                }
            }
            level = next;
        }
        let mut t = DraftTree::new(0);
        assert_eq!(b.build_static(&TreeShape::full(&[2, 1]).unwrap(), RankBy::Confidence, &mut t), 4);
        t.validate().unwrap();
        // The two most confident children of the root (0.6 then 0.3), each with its best child.
        assert_eq!(t.tokens(), &[0, 1002, 2022, 1001, 2012]);
        assert_eq!(t.parents(), &[NO_ROW, 0, 1, 0, 3]);
        assert_eq!((t.conf(1), t.conf(3)), (0.6, 0.3));
        assert_eq!(b.build_static(&TreeShape::full(&[2, 1]).unwrap(), RankBy::Proposal, &mut t), 4);
        assert_eq!(t.tokens(), &[0, 1000, 2000, 1001, 2010], "in the order proposed");
        // A shape asking for a child nobody proposed leaves that node and what hangs below it out.
        let wide = TreeShape::from_parents(&[0, 0, 0, 0, 4], &[0, 1, 2, 3, 0]).unwrap();
        assert_eq!(b.build_static(&wide, RankBy::Confidence, &mut t), 3);
        assert_eq!(b.build_static(&TreeShape::chain(9).unwrap(), RankBy::Confidence, &mut t), 3, "the candidates are three deep");
        assert!(t.is_chain());
    }

    #[test]
    fn the_optimal_shape_beats_the_chain_and_the_comb_it_generalises() {
        // The first-ranked child is accepted 60 % of the time, the second 15 %, the third 5 %.
        let accept = [0.6, 0.15, 0.05];
        for k in [4, 6, 8, 12] {
            let best = TreeShape::optimal(k, &accept).unwrap();
            assert_eq!(best.drafts(), k);
            let e = best.expected_accepted(&accept);
            let chain = TreeShape::chain(k).unwrap().expected_accepted(&accept);
            assert!(e > chain, "k {k}: {e} against the chain's {chain}");
            for width in 2..=3 {
                if k % width == 0 {
                    assert!(e >= TreeShape::comb(k / width, width).unwrap().expected_accepted(&accept) - 1e-6);
                }
            }
        }
        // Brute force over every shape of four nodes with ranks under three.
        let mut best = 0.0f32;
        for code in 0..(3u32 * 4).pow(4) {
            let (mut parents, mut ranks, mut c) = (vec![], vec![], code);
            for _ in 0..4 {
                ranks.push((c % 3) as u8);
                parents.push((c / 3 % 4) as u8);
                c /= 12;
            }
            if let Ok(s) = TreeShape::from_parents(&parents, &ranks) {
                best = best.max(s.expected_accepted(&accept));
            }
        }
        assert!((TreeShape::optimal(4, &accept).unwrap().expected_accepted(&accept) - best).abs() < 1e-6, "{best}");
        // With a single rank the best shape is the chain.
        assert_eq!(TreeShape::optimal(5, &[0.7]).unwrap(), TreeShape::chain(5).unwrap());
        assert_eq!(TreeShape::optimal(5, &[]).unwrap().drafts(), 0);
    }

    #[test]
    fn a_block_drafter_contributes_its_most_probable_combinations() {
        // Two positions, three candidates each, independent.
        let l0 = [(10, 0.6f32), (11, 0.3), (12, 0.1)];
        let l1 = [(20, 0.7f32), (21, 0.2), (22, 0.1)];
        let levels: [&[(TokenId, f32)]; 2] = [&l0, &l1];
        // All single tokens and pairs, by brute force.
        let mut all: Vec<(f32, Vec<TokenId>)> = l0.iter().map(|a| (a.1, vec![a.0])).collect();
        for a in &l0 {
            for c in &l1 {
                all.push((a.1 * c.1, vec![a.0, c.0]));
            }
        }
        all.sort_by(|x, y| y.0.partial_cmp(&x.0).unwrap());
        for n in 1..=12 {
            let mut b = TreeBuilder::new(32);
            b.begin(0);
            assert_eq!(b.add_lattice(b.root(), &levels, n, Sources::DFLASH), n);
            let mut t = DraftTree::new(0);
            assert_eq!(b.build_dynamic(63, 0.0, &mut t), n);
            t.validate().unwrap();
            let want: f32 = all[..n].iter().map(|x| x.0).sum();
            assert!((t.expected_accepted() - want).abs() < 1e-5, "n {n}: {} against {want}", t.expected_accepted());
        }
        // A lattice merges with a chain another drafter proposed.
        let mut b = TreeBuilder::new(32);
        b.begin(0);
        b.add_chain(b.root(), &[(10, 0.5), (21, 0.9)], Sources::LOOKUP);
        b.add_lattice(b.root(), &levels, 3, Sources::DFLASH);
        let mut t = DraftTree::new(0);
        b.build_dynamic(63, 0.0, &mut t);
        assert_eq!(t.tokens(), &[0, 10, 21, 20, 11]);
        assert_eq!(t.sources(1), Sources::LOOKUP | Sources::DFLASH);
        assert_eq!(b.add_lattice(b.root(), &[], 3, Sources::DFLASH), 0);
    }

    #[test]
    fn the_builder_is_bounded() {
        let mut b = TreeBuilder::new(4);
        let bytes = b.memory_bytes();
        b.begin(0);
        let chain: Vec<(TokenId, f32)> = (1..=10).map(|t| (t, 0.9)).collect();
        let last = b.add_chain(b.root(), &chain, Sources::LOOKUP);
        assert_eq!((b.candidates(), b.depth(last)), (4, 4), "four candidates and no more");
        assert!(b.add_child(b.root(), 99, 0.5, Sources::MTP).is_none());
        assert!(b.add_child(b.root(), 1, 0.95, Sources::MTP).is_some(), "merging needs no room");
        assert_eq!(b.memory_bytes(), bytes);
        // Deeper than a window: 63 drafts fit, the 64th does not.
        let mut b = TreeBuilder::new(100);
        b.begin(0);
        let chain: Vec<(TokenId, f32)> = (1..=80).map(|t| (t, 1.0)).collect();
        let last = b.add_chain(b.root(), &chain, Sources::LOOKUP);
        assert_eq!(b.depth(last), 63);
        let mut t = DraftTree::new(0);
        assert_eq!(b.build_dynamic(100, 0.0, &mut t), 63);
        t.validate().unwrap();
        // Leaves an autoregressive drafter should expand next, most probable first.
        let mut b = TreeBuilder::new(16);
        b.begin(0);
        let a = b.add_child(b.root(), 1, 0.5, Sources::EAGLE).unwrap();
        let c = b.add_child(b.root(), 2, 0.4, Sources::EAGLE).unwrap();
        let d = b.add_child(a, 3, 0.9, Sources::EAGLE).unwrap();
        b.add_child(a, 4, 0.1, Sources::EAGLE).unwrap();
        let mut out = [b.root(); 2];
        assert_eq!(b.best_leaves(&mut out), 2);
        assert_eq!(out, [d, c], "0.45 then 0.4; the leaf at 0.05 does not make it");
    }

    /// A tree is its rows. What a longer window left behind them is no part of it.
    #[test]
    fn trees_are_equal_when_their_rows_are() {
        let mut reused = DraftTree::from_parents(9, &[1, 2, 3, 4], &[0, 0, 1, 3]).unwrap();
        reused.reset(7);
        assert_eq!(reused, DraftTree::new(7));
        let grow = |t: &mut DraftTree, token, conf, sources| {
            t.push(0, 5, 0.5, Sources::MTP).unwrap();
            t.push(1, token, conf, sources).unwrap();
        };
        grow(&mut reused, 6, 0.25, Sources::LOOKUP);
        let grown = |token, conf, sources| {
            let mut t = DraftTree::new(7);
            grow(&mut t, token, conf, sources);
            t
        };
        assert_eq!(reused, grown(6, 0.25, Sources::LOOKUP));
        assert_eq!(reused.clone(), reused);
        // Another token, confidence or drafter, another parent, another root and another row make another tree.
        for other in [grown(8, 0.25, Sources::LOOKUP), grown(6, 0.5, Sources::LOOKUP), grown(6, 0.25, Sources::MTP)] {
            assert_ne!(reused, other);
        }
        let mut flat = DraftTree::new(7);
        flat.push(0, 5, 0.5, Sources::MTP).unwrap();
        assert_ne!(reused, flat);
        flat.push(0, 6, 0.25, Sources::LOOKUP).unwrap();
        assert_ne!(reused, flat);
        assert_ne!(DraftTree::new(7), DraftTree::new(8));
    }

    /// A block drafter may hand over its whole distribution: a vocabulary is more than 16 bits count.
    #[test]
    fn a_level_of_a_lattice_can_hold_a_vocabulary() {
        const VOCABULARY: u32 = 70_000;
        let first: Vec<(TokenId, f32)> = (0..VOCABULARY).map(|t| (t, 1.0 / (t + 2) as f32)).collect();
        let mut b = TreeBuilder::new(5);
        b.begin(0);
        // Another drafter proposed a token far down the list. Then there is room for four more, and the rest of
        // the list is gone through for what is there already.
        let far = b.add_child(b.root(), 69_000, 1e-6, Sources::LOOKUP).unwrap();
        // The second position says 1 for sure: that is no word about the first.
        let levels: [&[(TokenId, f32)]; 2] = [&first, &[(1, 1.0)]];
        assert_eq!(b.add_lattice(b.root(), &levels, 100, Sources::DFLASH), 5);
        let mut t = DraftTree::new(0);
        assert_eq!(b.build_dynamic(63, 0.0, &mut t), 5);
        t.validate().unwrap();
        // 0 at 1/2 and 1 behind it; 1 at 1/3 and 1 behind it; and the one that was merged.
        assert_eq!((t.tokens(), t.parents()), (&[0, 0, 1, 1, 1, 69_000][..], &[NO_ROW, 0, 1, 0, 3, 0][..]));
        assert_eq!((t.conf(1), t.conf(2), t.conf(3), t.conf(4), t.conf(5)), (0.5, 1.0, 1.0 / 3.0, 1.0, 1.0 / 69_002.0));
        assert_eq!((b.token(far), t.sources(5)), (69_000, Sources::LOOKUP | Sources::DFLASH));
    }

    /// Gone through again, a token that a level lists twice would take the room of the drafts that are missing then.
    #[test]
    fn a_token_that_a_level_lists_twice_is_one_candidate() {
        let twice: [&[(TokenId, f32)]; 2] = [&[(10, 0.5), (10, 0.4), (11, 0.1)], &[(20, 0.6), (21, 0.3), (20, 0.1)]];
        let once: [&[(TokenId, f32)]; 2] = [&[(10, 0.5), (11, 0.1)], &[(20, 0.6), (21, 0.3)]];
        for merge in [Merge::Max, Merge::NoisyOr] {
            for most in 1..=8 {
                // Another drafter's draft of the same token is another word for it, and still merged with it.
                for other in [&[][..], &[(11, 0.2)], &[(10, 0.3), (20, 0.5)]] {
                    let grown = |levels: &[&[(TokenId, f32)]]| {
                        let (mut b, mut t) = (TreeBuilder::new(8).with_merge(merge), DraftTree::new(0));
                        b.add_chain(b.root(), other, Sources::LOOKUP);
                        let added = b.add_lattice(b.root(), levels, most, Sources::DFLASH);
                        b.build_dynamic(63, 0.0, &mut t);
                        (added, t)
                    };
                    let (added, tree) = grown(&twice);
                    assert_eq!((added, &tree), (most.min(6), &grown(&once).1), "{merge:?}, {most} at most beside {other:?}");
                }
            }
        }
    }

    #[test]
    fn a_shape_larger_than_a_window_is_refused_at_any_size() {
        let full = Err(SpecError::Capacity("a shape holds at most 63 drafts"));
        for n in [64, 65, 1 << 20, usize::MAX] {
            assert_eq!(TreeShape::chain(n), full, "a chain of {n}");
            assert_eq!((TreeShape::comb(n, 1), TreeShape::comb(1, n)), (full.clone(), full.clone()), "a comb of {n}");
        }
        // Whose size does not fit a machine word, and comes to 0 in one.
        assert_eq!(TreeShape::comb(1 << (usize::BITS - 1), 2), full);
        // Without a child at a depth there is nothing below it.
        for empty in [TreeShape::chain(0), TreeShape::comb(0, 5), TreeShape::comb(5, 0), TreeShape::comb(usize::MAX, 0), TreeShape::full(&[0, 3])] {
            assert_eq!(empty.unwrap().drafts(), 0);
        }
        assert_eq!((TreeShape::chain(63).unwrap().drafts(), TreeShape::comb(9, 7).unwrap().drafts()), (63, 63));
    }

    /// A builder that nothing was proposed to makes the window of row 0 alone, from the first moment on.
    #[test]
    fn a_new_builder_is_an_empty_one() {
        let mut t = DraftTree::chain(9, &[1, 2]).unwrap();
        type Build = fn(&mut TreeBuilder, &mut DraftTree) -> usize;
        let builds: [Build; 3] =
            [|b, t| b.build_dynamic(4, 0.0, t), |b, t| b.build_chain(4, t), |b, t| b.build_static(&TreeShape::chain(2).unwrap(), RankBy::Proposal, t)];
        for build in builds {
            let mut b = TreeBuilder::new(4);
            assert_eq!((b.candidates(), b.ranked(), b.token(b.root()), b.depth(b.root()), b.left(b.root())), (0, 0, 0, 0, 1.0));
            assert_eq!((build(&mut b, &mut t), t.tokens()), (0, &[0][..]));
        }
        let mut b = TreeBuilder::new(4);
        assert!(b.add_child(b.root(), 5, 0.5, Sources::MTP).is_some());
        assert_eq!((b.build_dynamic(4, 0.0, &mut t), t.tokens()), (1, &[0, 5][..]));
    }

    /// The same with one position alone: there is no second level to carry into.
    #[test]
    fn a_full_builder_goes_through_a_vocabulary() {
        let level: Vec<(TokenId, f32)> = (0..70_000).map(|t| (t, 1.0 / (t + 2) as f32)).collect();
        let mut b = TreeBuilder::new(4);
        b.begin(0);
        assert_eq!(b.add_lattice(b.root(), &[&level], 100, Sources::DFLASH), 4);
        assert_eq!(b.children(b.root()).map(|c| b.token(c)).collect::<Vec<_>>(), [0, 1, 2, 3]);
    }
}
