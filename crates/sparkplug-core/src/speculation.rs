//! Speculation windows per runtime profile (ADR-011): how many rows a decode step gives each
//! slot, the shape of a window — a chain or a draft tree — and the verification of a tree by
//! K14's equality rule.
//!
//! All windows of a step program have as many rows, so a slot of a program over B slots gets
//! `⌊R ÷ B⌋` of its R rows ([`k_for_batch`]): one for its emitted token and the rest for drafts. What
//! the profiles disagree on is R ([`program_rows`]). Under `moe` it is what the backend's kernels
//! take, 24 rows on the device, and a row must pay for its routed experts, so a program over many
//! slots makes fewer drafts than fit (`engine::batch::drafts_for_batch`) and its windows are chains.
//! Under `dense` every step reads the whole model whatever its rows, so the activation operand is
//! filled: R = 8 with one operand and 16 with two, and the drafts may form a tree, since a sibling
//! costs no weight bytes. The design point at B = 1 is K = 6…7 in one operand and K = 8…12 (up to
//! 15) in two.
//!
//! A window is described by its longest path K (the most tokens it can accept) and its node
//! count N (drafts; rows are `1 + N`). Row 0 is the input token, the root; every other row is a
//! draft whose parent is an earlier row. A chain is the tree whose row `r` has parent `r − 1`.
use smallvec::SmallVec;

use crate::backend::{SPK_MAX_WINDOW_ROWS, SPK_TREE_ROOT};
use crate::ids::TokenId;
use crate::profile::ResolvedProfile;

/// The activation operands of one weight pass: 8 rows each.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Operands {
    #[default]
    One,
    /// Two operands stream the weights once for up to 16 rows (ADR-012 E-S5, G-W16).
    Two,
}

impl Operands {
    /// R: the rows a step holds.
    pub const fn rows(self) -> u32 {
        match self {
            Operands::One => 8,
            Operands::Two => SPK_MAX_WINDOW_ROWS,
        }
    }
}

/// R: the rows of a step program over all of its slots, on a backend whose kernels take
/// `backend_rows` ([`Backend::max_program_rows`](crate::backend::Backend::max_program_rows)).
pub fn program_rows(profile: ResolvedProfile, backend_rows: u32, operands: Operands) -> u32 {
    match profile {
        ResolvedProfile::Moe => backend_rows,
        ResolvedProfile::Dense => backend_rows.min(operands.rows()),
    }
}

/// K per slot in a program of at most `rows` rows over `batch` slots: `min(requested, ⌊R ÷ B⌋ − 1)`.
pub fn k_for_batch(requested: u8, batch: u32, rows: u32) -> u8 {
    let per_slot = rows / batch.max(1);
    requested.min(per_slot.saturating_sub(1).min(u8::MAX as u32) as u8)
}

/// Why a window cannot run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WindowError {
    /// The parents do not describe a tree rooted at row 0 with every parent before its child.
    Shape(String),
    /// More rows than the operands hold.
    Rows { rows: u32, operands: Operands },
    /// The runtime profile does not run this window.
    Profile(String),
}

impl std::fmt::Display for WindowError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            WindowError::Shape(m) | WindowError::Profile(m) => f.write_str(m),
            WindowError::Rows { rows, operands } => write!(f, "{rows} rows do not fit {} rows of operand", operands.rows()),
        }
    }
}

impl std::error::Error for WindowError {}

/// The rows of a speculation window as parent links: `parents()[0]` is [`SPK_TREE_ROOT`], every
/// other entry an earlier row. This is the `tree` array the dense attention kernels read.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WindowShape {
    parents: SmallVec<[u32; 16]>,
}

impl WindowShape {
    /// Row 0 and `k` drafts in a line.
    pub fn chain(k: u8) -> WindowShape {
        let parents = std::iter::once(SPK_TREE_ROOT).chain(0..k as u32).collect();
        WindowShape { parents }
    }

    /// A tree from its parent links (`parents[0]` must be [`SPK_TREE_ROOT`]).
    pub fn from_parents(parents: &[u32]) -> Result<WindowShape, WindowError> {
        if parents.first() != Some(&SPK_TREE_ROOT) {
            return Err(WindowError::Shape("row 0 is the root of a window".into()));
        }
        if parents.len() > SPK_MAX_WINDOW_ROWS as usize {
            return Err(WindowError::Shape(format!("a window has at most {SPK_MAX_WINDOW_ROWS} rows")));
        }
        if let Some(r) = parents.iter().enumerate().skip(1).find(|(r, &p)| p as usize >= *r).map(|(r, _)| r) {
            return Err(WindowError::Shape(format!("row {r}'s parent does not come before it")));
        }
        Ok(WindowShape { parents: parents.iter().copied().collect() })
    }

    /// A deep tree: the chain of `k` drafts, then siblings on its shallowest rows — one more
    /// candidate for the first draft, then for the second, and so on — until the window has
    /// `rows` rows. Where acceptance is least certain, near the root, the tree is widest.
    pub fn deep(k: u8, rows: u32) -> Result<WindowShape, WindowError> {
        if k == 0 || rows < 1 + k as u32 || rows > SPK_MAX_WINDOW_ROWS {
            return Err(WindowError::Shape(format!("a deep tree of K = {k} needs {} to {SPK_MAX_WINDOW_ROWS} rows, not {rows}", 1 + k as u32)));
        }
        let mut s = WindowShape::chain(k);
        // A sibling of chain row d (depth d) hangs from chain row d − 1.
        let mut depth = 1u32;
        while (s.parents.len() as u32) < rows {
            s.parents.push(depth - 1);
            depth = if depth >= k as u32 { 1 } else { depth + 1 };
        }
        Ok(s)
    }

    /// A comb: `depth` levels, each row of the main chain with `width − 1` extra children.
    pub fn comb(depth: u8, width: u8) -> Result<WindowShape, WindowError> {
        if depth == 0 || width == 0 {
            return Err(WindowError::Shape("a comb has at least one level and one child per level".into()));
        }
        let mut parents: SmallVec<[u32; 16]> = SmallVec::new();
        parents.push(SPK_TREE_ROOT);
        let mut spine = 0u32;
        for _ in 0..depth {
            let first = parents.len() as u32;
            for _ in 0..width {
                parents.push(spine);
            }
            spine = first;
        }
        WindowShape::from_parents(&parents)
    }

    pub fn parents(&self) -> &[u32] {
        &self.parents
    }
    /// Rows of the window: `1 + drafts`.
    pub fn rows(&self) -> u32 {
        self.parents.len() as u32
    }
    /// N: the drafts (nodes besides the root).
    pub fn drafts(&self) -> u32 {
        self.rows() - 1
    }
    pub fn parent(&self, row: usize) -> Option<usize> {
        (row > 0).then(|| self.parents[row] as usize)
    }
    /// Depth of `row`: its RoPE position is the window's position plus its depth.
    pub fn depth(&self, row: usize) -> u32 {
        let (mut d, mut at) = (0, row);
        while let Some(p) = self.parent(at) {
            at = p;
            d += 1;
        }
        d
    }
    /// K: the longest path, the most drafts one window can accept.
    pub fn longest_path(&self) -> u32 {
        (0..self.parents.len()).map(|r| self.depth(r)).max().unwrap_or(0)
    }
    pub fn is_chain(&self) -> bool {
        self.parents.iter().enumerate().skip(1).all(|(r, &p)| p as usize == r - 1)
    }
    pub fn children(&self, row: usize) -> impl Iterator<Item = usize> + '_ {
        self.parents.iter().enumerate().skip(1).filter(move |(_, &p)| p as usize == row).map(|(r, _)| r)
    }
    /// Whether `other` is `row` or one of its ancestors: what `row` attends to in the window.
    pub fn sees(&self, row: usize, other: usize) -> bool {
        let mut at = row;
        loop {
            if at == other {
                return true;
            }
            match self.parent(at) {
                Some(p) => at = p,
                None => return false,
            }
        }
    }
}

/// What a decode step's window is, and how many operands carry it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpeculationConfig {
    pub shape: WindowShape,
    pub operands: Operands,
}

impl SpeculationConfig {
    /// A chain of `k` drafts in the fewest operands that hold it.
    pub fn chain(k: u8) -> SpeculationConfig {
        // The window is the input row and the drafts.
        let rows = 1 + k as u32;
        let operands = if rows <= Operands::One.rows() { Operands::One } else { Operands::Two };
        SpeculationConfig { shape: WindowShape::chain(k), operands }
    }

    /// The `dense` profile's design point at B = 1: a deep tree of K = 12 filling two operands.
    pub fn dense_default() -> SpeculationConfig {
        SpeculationConfig { shape: WindowShape::deep(12, SPK_MAX_WINDOW_ROWS).expect("a valid deep tree"), operands: Operands::Two }
    }

    /// K: the window's longest path.
    pub fn k(&self) -> u32 {
        self.shape.longest_path()
    }

    /// Whether `profile` runs this window at B = 1. `moe` keeps version 1's chain in one operand
    /// (draft trees stay closed until sibling rows are shown to co-route, ADR-012 E-S4, and two
    /// operands wait for a drafter that earns them, E-S5); `dense` runs any tree its operands hold.
    pub fn validate(&self, profile: ResolvedProfile) -> Result<(), WindowError> {
        let rows = self.shape.rows();
        if rows > self.operands.rows() {
            return Err(WindowError::Rows { rows, operands: self.operands });
        }
        match profile {
            ResolvedProfile::Moe if !self.shape.is_chain() => {
                Err(WindowError::Profile("draft trees are closed under the moe profile: sibling rows would stream their own routed experts".into()))
            }
            ResolvedProfile::Moe if self.operands == Operands::Two => {
                Err(WindowError::Profile("two activation operands are not built for the moe profile (ADR-012 E-S5)".into()))
            }
            _ => Ok(()),
        }
    }
}

/// The outcome of verifying a window: the accepted path and what it emits and moves.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct TreeVerdict {
    /// Window rows of the accepted path, root first: `n_0 = 0, n_1, …, n_a`.
    pub path: SmallVec<[u32; 16]>,
    /// The tokens emitted: the target's token after each path row, `a` accepted drafts and the
    /// bonus token.
    pub emitted: SmallVec<[TokenId; 16]>,
    /// `(from, to)` window rows: the KV row of path row `n_i` goes to row `i`, so that the
    /// committed context is contiguous (only where `n_i ≠ i`; in increasing `to` order, which is
    /// safe in place because `n_i ≥ i`).
    pub moves: SmallVec<[(u32, u32); 16]>,
}

impl TreeVerdict {
    /// Drafts accepted.
    pub fn accepted(&self) -> u32 {
        self.path.len() as u32 - 1
    }
}

/// K14's equality rule down a tree: from the root, the child whose draft equals the token sampled
/// at the current row is accepted, until no child matches. `tokens[r]` is row `r`'s token (row 0
/// the input), `sampled[r]` the token the target chose after row `r`. With a chain this is
/// version 1's verification.
pub fn verify_tree(shape: &WindowShape, tokens: &[TokenId], sampled: &[TokenId]) -> TreeVerdict {
    let rows = shape.rows() as usize;
    assert!(tokens.len() >= rows && sampled.len() >= rows, "one token and one sample per row");
    let mut v = TreeVerdict::default();
    let mut at = 0usize;
    loop {
        v.path.push(at as u32);
        v.emitted.push(sampled[at]);
        match shape.children(at).find(|&c| tokens[c] == sampled[at]) {
            Some(c) => at = c,
            None => break,
        }
    }
    v.moves = v.path.iter().enumerate().filter(|&(i, &n)| n as usize != i).map(|(i, &n)| (n, i as u32)).collect();
    v
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::SPK_STEP_ROWS;

    #[test]
    fn the_slots_of_a_program_share_its_rows() {
        let ks = |profile, operands, batches: &[u32]| -> Vec<u8> {
            let rows = program_rows(profile, SPK_STEP_ROWS, operands);
            batches.iter().map(|&b| k_for_batch(15, b, rows)).collect()
        };
        // Under moe the 24 rows of the device's kernels: eight slots have room for two drafts each.
        assert_eq!(ks(ResolvedProfile::Moe, Operands::One, &[1, 2, 3, 4, 6, 8, 9, 16, 24, 32]), [15, 11, 7, 5, 3, 2, 1, 0, 0, 0]);
        // ADR-011: B = 1 → K ≤ 15 with two operands; B = 2 → 7; B = 4 → 3; B = 8 → 1; B = 16 → 0.
        assert_eq!(ks(ResolvedProfile::Dense, Operands::Two, &[1, 2, 3, 4, 8, 16]), [15, 7, 4, 3, 1, 0]);
        assert_eq!(ks(ResolvedProfile::Dense, Operands::One, &[1, 2, 4, 8]), [7, 3, 1, 0]);
        assert_eq!(k_for_batch(6, 1, 16), 6, "never more than requested");
        assert_eq!((k_for_batch(5, 0, 24), k_for_batch(u8::MAX, 1, u32::MAX)), (5, u8::MAX));
    }

    #[test]
    fn windows_have_a_longest_path_and_a_node_count() {
        let c = WindowShape::chain(12);
        assert_eq!((c.rows(), c.drafts(), c.longest_path(), c.is_chain()), (13, 12, 12, true));
        let d = WindowShape::deep(12, 16).unwrap();
        assert_eq!((d.rows(), d.drafts(), d.longest_path(), d.is_chain()), (16, 15, 12, false));
        // The three extra rows are siblings of drafts 1, 2 and 3.
        assert_eq!(&d.parents()[13..], &[0, 1, 2]);
        assert_eq!((d.depth(13), d.depth(14), d.depth(15)), (1, 2, 3));
        let comb = WindowShape::comb(3, 2).unwrap();
        assert_eq!(comb.parents(), &[SPK_TREE_ROOT, 0, 0, 1, 1, 3, 3]);
        assert_eq!((comb.longest_path(), comb.drafts()), (3, 6));
        assert!(comb.sees(5, 3) && comb.sees(5, 1) && comb.sees(5, 0) && !comb.sees(5, 2) && !comb.sees(5, 4));
        for k in 6..=12 {
            let s = WindowShape::deep(k, 16).unwrap();
            assert_eq!(s.longest_path(), k as u32);
            assert!(WindowShape::from_parents(s.parents()).is_ok());
        }
        assert!(WindowShape::deep(15, 16).unwrap().is_chain(), "K = 15 fills 16 rows with the chain alone");
        assert!(WindowShape::deep(16, 16).is_err() && WindowShape::deep(0, 4).is_err());
        assert!(WindowShape::from_parents(&[SPK_TREE_ROOT, 1]).is_err(), "a row cannot be its own parent");
        assert!(WindowShape::from_parents(&[0, 0]).is_err(), "row 0 is the root");
    }

    #[test]
    fn each_profile_runs_the_windows_it_can_pay_for() {
        let dense = SpeculationConfig::dense_default();
        assert_eq!((dense.k(), dense.shape.rows(), dense.operands), (12, 16, Operands::Two));
        assert!(dense.validate(ResolvedProfile::Dense).is_ok());
        assert!(matches!(dense.validate(ResolvedProfile::Moe), Err(WindowError::Profile(_))), "trees are closed under moe");
        let v1 = SpeculationConfig::chain(2);
        assert_eq!(v1.operands, Operands::One);
        assert!(v1.validate(ResolvedProfile::Moe).is_ok() && v1.validate(ResolvedProfile::Dense).is_ok());
        let long = SpeculationConfig::chain(9);
        assert_eq!(long.operands, Operands::Two);
        assert!(long.validate(ResolvedProfile::Dense).is_ok());
        assert!(long.validate(ResolvedProfile::Moe).is_err(), "two operands are not built for moe");
        let over = SpeculationConfig { shape: WindowShape::chain(8), operands: Operands::One };
        assert_eq!(over.validate(ResolvedProfile::Dense), Err(WindowError::Rows { rows: 9, operands: Operands::One }));
    }

    #[test]
    fn verification_walks_the_tree_and_moves_the_accepted_rows_into_line() {
        // Root 10; drafts: row 1 = 11 (child of 0), row 2 = 21 (child of 0), row 3 = 22 (child of 2),
        // row 4 = 12 (child of 1), row 5 = 23 (child of 3).
        let shape = WindowShape::from_parents(&[SPK_TREE_ROOT, 0, 0, 2, 1, 3]).unwrap();
        let tokens = [10, 11, 21, 22, 12, 23];
        // The target follows 21, 22, then picks 99 after row 3 (not 23).
        let sampled = [21, 0, 22, 99, 0, 0];
        let v = verify_tree(&shape, &tokens, &sampled);
        assert_eq!(v.path.as_slice(), &[0, 2, 3]);
        assert_eq!(v.emitted.as_slice(), &[21, 22, 99]);
        assert_eq!(v.moves.as_slice(), &[(2, 1), (3, 2)]);
        assert_eq!(v.accepted(), 2);
        // A chain accepts its prefix and moves nothing.
        let chain = WindowShape::chain(3);
        let v = verify_tree(&chain, &[1, 2, 3, 4], &[2, 3, 7, 0]);
        assert_eq!((v.path.as_slice(), v.emitted.as_slice(), v.moves.is_empty()), (&[0u32, 1, 2][..], &[2u32, 3, 7][..], true));
        // Nothing accepted: the bonus token alone.
        let v = verify_tree(&shape, &tokens, &[5, 0, 0, 0, 0, 0]);
        assert_eq!((v.path.as_slice(), v.emitted.as_slice()), (&[0u32][..], &[5u32][..]));
    }
}
