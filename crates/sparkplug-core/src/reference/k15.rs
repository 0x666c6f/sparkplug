//! K15 `gqa_kv`: RoPE on the q and k heads of a window, the K and V rows into the slot's packed
//! KV arena, and the KV moves that commit the accepted path of a draft tree (dense GQA).
use super::common::{invalid, read_ctl};
use super::Mem;
use crate::backend::{gqa_kv_row_bytes, Dev, SpkGqaKvArgs, SpkSlotView, SPK_GQA_KV_MOVE, SPK_GQA_ROPE_APPEND, SPK_MAX_WINDOW_ROWS, SPK_TREE_ROOT};
use crate::error::BackendError;

/// What K15 and K16 agree on about one launch: the slot's arena, the window's base position and
/// its shape.
pub struct Window {
    pub slot: SpkSlotView,
    /// Position (and arena row) of window row 0.
    pub base: u64,
    /// Bytes of one packed KV row.
    pub row_bytes: u64,
    /// `parents[r]` for a tree; `None` for a chain (and a prefill pass).
    pub parents: Option<Vec<u32>>,
}

impl Window {
    #[allow(clippy::too_many_arguments)]
    pub fn read(
        m: &Mem,
        slot: Dev,
        ctl: Dev,
        from_ctl: u32,
        start_position: u64,
        rows: u32,
        tree: Dev,
        geometry: (u32, u32, u32, u32, u32),
    ) -> Result<Window, BackendError> {
        let (layer, layers, q_heads, kv_heads, head_dim) = geometry;
        if slot == 0 {
            return invalid("dense GQA needs the active-slot record");
        }
        if kv_heads == 0 || q_heads % kv_heads != 0 {
            return invalid("q_heads must be a multiple of kv_heads");
        }
        if head_dim == 0 || head_dim % 2 != 0 {
            return invalid("head_dim must be even");
        }
        if layer >= layers {
            return invalid("layer out of range");
        }
        let sv = SpkSlotView::from_bytes(&m.read(slot, SpkSlotView::BYTES)?);
        if sv.kv_layers < 1 || sv.kv_rows[0] == 0 {
            return invalid("the slot has no KV arena");
        }
        let base = if from_ctl != 0 { read_ctl(m, ctl)?.position + start_position } else { start_position };
        if base + rows as u64 > sv.capacity_tokens {
            return invalid(format!("window rows [{base}, {}) beyond the slot's capacity {}", base + rows as u64, sv.capacity_tokens));
        }
        let parents = if tree == 0 {
            None
        } else {
            if rows > SPK_MAX_WINDOW_ROWS {
                return invalid(format!("a draft tree has at most {SPK_MAX_WINDOW_ROWS} rows"));
            }
            let p = m.u32s(tree, rows as usize)?;
            if p.first() != Some(&SPK_TREE_ROOT) || p.iter().enumerate().skip(1).any(|(r, &q)| q as usize >= r) {
                return invalid("a draft tree's rows come after their parents, row 0 is the root");
            }
            Some(p)
        };
        Ok(Window { slot: sv, base, row_bytes: gqa_kv_row_bytes(layers, kv_heads, head_dim) as u64, parents })
    }

    /// Depth of row `r` in the window (its RoPE position is `base + depth`).
    pub fn depth(&self, r: usize) -> u64 {
        match &self.parents {
            None => r as u64,
            Some(p) => {
                let (mut d, mut at) = (0, r);
                while at != 0 {
                    at = p[at] as usize;
                    d += 1;
                }
                d
            }
        }
    }

    /// Whether window row `j` is visible to row `r`: itself or an ancestor.
    pub fn sees(&self, r: usize, j: usize) -> bool {
        match &self.parents {
            None => j <= r,
            Some(p) => {
                let mut at = r;
                loop {
                    if at == j {
                        return true;
                    }
                    if at == 0 {
                        return false;
                    }
                    at = p[at] as usize;
                }
            }
        }
    }

    /// Address of arena row `pos`.
    pub fn row(&self, pos: u64) -> Dev {
        self.slot.kv_rows[0] + pos * self.row_bytes
    }
}

/// Rotates one head in place, rotate-half layout: element `i` pairs with `i + head_dim / 2`, and
/// `θ_i = position · inv_freq[i]` in f32.
pub fn rope_half(x: &mut [f32], position: u64, inv_freq: &[f32]) {
    let half = x.len() / 2;
    for i in 0..half {
        let theta = position as f32 * inv_freq[i];
        let (s, c) = (theta as f64).sin_cos();
        let (s, c) = (s as f32, c as f32);
        let (x1, x2) = (x[i], x[i + half]);
        x[i] = x1 * c - x2 * s;
        x[i + half] = x2 * c + x1 * s;
    }
}

pub fn gqa_kv(m: &mut Mem, a: &SpkGqaKvArgs) -> Result<(), BackendError> {
    if a.ops & !(SPK_GQA_ROPE_APPEND | SPK_GQA_KV_MOVE) != 0 || a.ops == 0 {
        return invalid("gqa_kv: unknown ops");
    }
    let w = Window::read(m, a.slot, a.ctl, a.from_ctl, a.start_position, a.rows, a.tree, (a.layer, a.layers, a.q_heads, a.kv_heads, a.head_dim))?;
    let (hq, hkv, hd) = (a.q_heads as usize, a.kv_heads as usize, a.head_dim as usize);
    if a.ops & SPK_GQA_ROPE_APPEND != 0 {
        let width = (hq + 2 * hkv) * hd;
        let inv_freq = m.f32s(a.inv_freq, hd / 2)?;
        let kv_off = a.layer as u64 * 4 * (hkv * hd) as u64;
        for r in 0..a.rows as usize {
            let at = a.qkv + (r * width * 2) as u64;
            let mut row = m.bf16(at, width)?;
            let position = w.base + w.depth(r);
            for h in 0..hq + hkv {
                rope_half(&mut row[h * hd..(h + 1) * hd], position, &inv_freq);
            }
            // The rotated queries for K16, in place; K and V (stored BF16) into the arena row.
            m.put_bf16(at, &row[..hq * hd])?;
            m.put_bf16(w.row(w.base + r as u64) + kv_off, &row[hq * hd..])?;
        }
    }
    if a.ops & SPK_GQA_KV_MOVE != 0 {
        let moves = m.u32s(a.moves, 2 * a.n_moves as usize)?;
        for mv in moves.chunks_exact(2) {
            let (from, to) = (mv[0] as u64, mv[1] as u64);
            if from >= a.rows as u64 || to >= a.rows as u64 {
                return invalid("a KV move outside the window");
            }
            m.copy(w.row(w.base + to), w.row(w.base + from), w.row_bytes)?;
        }
    }
    Ok(())
}
