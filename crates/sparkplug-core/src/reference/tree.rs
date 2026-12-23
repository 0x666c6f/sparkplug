//! The launches of a draft tree's step (`crate::tree`): K09, K11 and K14 with the window record
//! saying which rows a row follows, and the KV moves that commit the accepted path. They run the
//! chain kernels' own code, so that a chain's record gives a chain's result by construction.
//!
//! What a device takes on trust is checked here: the record itself, that its tokens are the ones
//! K01 embedded, and that a launch's rows are the window's.
use super::common::{invalid, read_ctl};
use super::{k09, k11, k14, Mem};
use crate::backend::*;
use crate::error::BackendError;
use crate::tree::{SpkTreeCommitArgs, SpkTreeWindow, TreeCall};

/// A recorded [`TreeCall`].
#[derive(Debug, Clone)]
pub enum OwnedTree {
    GdpDecode(SpkGdpDecodeArgs, Dev),
    DsaIndex(SpkDsaIndexArgs, Dev),
    SampleVerify(SpkSampleArgs, Dev),
    KvCommit(SpkTreeCommitArgs),
}

impl OwnedTree {
    pub fn from(c: &TreeCall<'_>) -> OwnedTree {
        match *c {
            TreeCall::GdpDecode(a, t) => OwnedTree::GdpDecode(*a, t),
            TreeCall::DsaIndex(a, t) => OwnedTree::DsaIndex(*a, t),
            TreeCall::SampleVerify(a, t) => OwnedTree::SampleVerify(*a, t),
            TreeCall::KvCommit(a) => OwnedTree::KvCommit(*a),
        }
    }
    pub fn as_call(&self) -> TreeCall<'_> {
        match self {
            OwnedTree::GdpDecode(a, t) => TreeCall::GdpDecode(a, *t),
            OwnedTree::DsaIndex(a, t) => TreeCall::DsaIndex(a, *t),
            OwnedTree::SampleVerify(a, t) => TreeCall::SampleVerify(a, *t),
            OwnedTree::KvCommit(a) => TreeCall::KvCommit(a),
        }
    }
}

pub fn execute(m: &mut Mem, call: &TreeCall<'_>) -> Result<(), BackendError> {
    match *call {
        TreeCall::GdpDecode(a, tree) => {
            let t = window(m, tree, a.ctl, a.rows, a.entry_rows)?;
            if a.flags & SPK_GDP_FACTOR_COMMIT != 0 {
                return invalid("K09 over a draft tree stores every state in full: any row may be another's parent");
            }
            if read_ctl(m, a.ctl)?.factor_chain() > 0 {
                return invalid("K09 over a draft tree starts from a state stored in full, and the control block's is one of factors (commit_row)");
            }
            k09::gdp_rows(m, a, |r| t.parent[r] as usize)
        }
        TreeCall::DsaIndex(a, tree) => {
            let t = window(m, tree, a.ctl, a.rows, a.entry_rows)?;
            if a.from_ctl == 0 || a.start_position != 0 || a.row_sel != SPK_ROWS_ALL {
                return invalid("K11 over a draft tree takes the window's rows, at the step's position");
            }
            k11::dsa_rows(m, a, Some(&t.attend))
        }
        TreeCall::SampleVerify(a, tree) => {
            let t = window(m, tree, a.ctl, a.rows, a.entry_rows)?;
            k14::sample_verify_rows(m, a, Some(&t))
        }
        TreeCall::KvCommit(a) => kv_commit(m, a),
    }
}

fn record(m: &Mem, at: Dev) -> Result<SpkTreeWindow, BackendError> {
    let mut b = [0u8; SpkTreeWindow::BYTES];
    m.read_into(at, &mut b)?;
    let t = SpkTreeWindow::from_bytes(&b);
    t.check().map_err(|e| BackendError::Invalid(e.to_string()))?;
    Ok(t)
}

/// The record at `at`, for a launch over the `rows` rows of the window the control block holds: one
/// entry's, since there is one record.
fn window(m: &Mem, at: Dev, ctl: Dev, rows: u32, entry_rows: u32) -> Result<SpkTreeWindow, BackendError> {
    if entry_rows != 0 && entry_rows != rows {
        return invalid("a draft tree's launch takes the window of one entry");
    }
    let (t, ctl) = (record(m, at)?, read_ctl(m, ctl)?);
    if t.rows != rows || rows as usize > ctl.window_ids.len() {
        return invalid(format!("a launch over {rows} rows with a window record of {}", t.rows));
    }
    if t.window_ids[..rows as usize] != ctl.window_ids[..rows as usize] {
        return invalid("the window record's tokens are not the control block's");
    }
    Ok(t)
}

fn kv_commit(m: &mut Mem, a: &SpkTreeCommitArgs) -> Result<(), BackendError> {
    let (t, ctl) = (record(m, a.tree)?, read_ctl(m, a.ctl)?);
    let sv = SpkSlotView::from_bytes(&m.read(a.slot, SpkSlotView::BYTES)?);
    if a.first_layer + a.layers > sv.kv_layers {
        return invalid("KV layers out of range");
    }
    if sv.page_table != 0 {
        return invalid("a draft tree does not move rows through a page table");
    }
    if ctl.commit_row >= t.rows || ctl.n_emit != t.depth[ctl.commit_row as usize] as u32 + 1 {
        return invalid("the control block is not the one K14 left for this window record");
    }
    for l in (a.first_layer..a.first_layer + a.layers).map(|l| l as usize) {
        for (from, to) in t.moves(ctl.commit_row) {
            for (arena, bytes) in [(sv.kv_rows[l], a.kv_row_bytes as u64), (sv.index_keys[l], a.index_key_bytes as u64)] {
                let row = |r: u32| arena + (ctl.prev_position + r as u64) * bytes;
                m.copy(row(to), row(from), bytes)?;
            }
        }
    }
    Ok(())
}
