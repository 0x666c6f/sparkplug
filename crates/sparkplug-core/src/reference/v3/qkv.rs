//! K15 with a norm on the q and k heads before they turn, on rows in either format.
use super::super::common::invalid;
use super::super::k15::{rope_half, Window};
use super::{elem, offset, Memory, Slot};
use crate::backend_v3::{Elem, SpkQkvArgs, SpkRowsAt, SPK_V3_QKV_APPEND, SPK_V3_QKV_NORM, SPK_V3_QKV_ROTATE};
use crate::error::BackendError;

/// The packed KV rows of a slot as one layer of a launch sees them.
pub struct KvRows {
    pub window: Window,
    /// Where the layer's K begins in a row.
    pub layer: u64,
}

impl KvRows {
    /// `heads` are the KV heads of a layer and their width.
    pub fn open(m: &mut dyn Memory, at: &SpkRowsAt, layer: u32, layers: u32, heads: [u32; 2], e: Elem) -> Result<KvRows, BackendError> {
        let Slot { view, p0, .. } = Slot::open(m, at)?;
        if view.kv_layers < 1 || view.kv_rows[0] == 0 || layer >= layers {
            return invalid(format!("KV layer {layer} of {layers} in a slot with {} KV arenas", view.kv_layers));
        }
        let of_a_layer = 2 * heads[0] as u64 * heads[1] as u64 * e.bytes();
        Ok(KvRows { window: Window { slot: view, base: p0, row_bytes: layers as u64 * of_a_layer, parents: None }, layer: layer as u64 * of_a_layer })
    }
}

pub fn qkv(m: &mut dyn Memory, a: &SpkQkvArgs) -> Result<(), BackendError> {
    let has = |op: u32| a.ops & op != 0;
    let (e, hq, hkv, hd) = (elem(a.elem)?, a.q_heads as usize, a.kv_heads as usize, a.head_dim as usize);
    let (turning, width, stride) = ((hq + hkv) * hd, (hq + 2 * hkv) * hd, a.stride as usize);
    if a.ops == 0 || a.ops > 7 || hd == 0 || hd % 2 != 0 || stride < width {
        return invalid(format!("qkv ops {} on {hq} q heads and {hkv} KV heads of {hd} in rows of {stride}", a.ops));
    }
    let mut factors = |at| if at == 0 { Ok(None) } else { m.f32s(at, hd).map(Some) };
    let (q_weight, k_weight) = (factors(a.q_weight)?, factors(a.k_weight)?);
    let frequencies = if has(SPK_V3_QKV_ROTATE) { m.f32s(a.inv_freq, hd / 2)? } else { vec![] };
    let kv = if a.ops == SPK_V3_QKV_NORM { None } else { Some(KvRows::open(m, &a.at, a.layer, a.layers, [a.kv_heads, a.head_dim], e)?) };
    for r in 0..a.at.rows as usize {
        let at = a.qkv + offset(e, r, stride);
        let mut row = m.elems(at, width, e)?;
        for (h, head) in row[..turning].chunks_exact_mut(hd).enumerate() {
            if has(SPK_V3_QKV_NORM) {
                let (factors, scale) = if h < hq { (&q_weight, a.q_scale) } else { (&k_weight, 1.0) };
                e.rms_norm(head, factors.as_deref(), hd, a.eps, scale);
            }
            if let (true, Some(kv)) = (has(SPK_V3_QKV_ROTATE), &kv) {
                rope_half(head, kv.window.base + r as u64, &frequencies);
            }
        }
        m.put_elems(at, &row[..turning], e)?;
        if let (true, Some(kv)) = (has(SPK_V3_QKV_APPEND), &kv) {
            m.put_elems(kv.window.row(kv.window.base + r as u64) + kv.layer, &row[hq * hd..], e)?;
        }
    }
    Ok(())
}
