//! K12 `smqa_attend`: sparse MQA over the selected FP8 KV rows (CUDA_KERNELS.md K12).
use super::common::{invalid, selected_rows};
use super::k11::decode_kv_row;
use super::Mem;
use crate::backend::{SpkSlotView, SpkSmqaArgs};
use crate::error::BackendError;
use crate::geometry::kv_row_bytes;

pub fn smqa_attend(m: &mut Mem, a: &SpkSmqaArgs) -> Result<(), BackendError> {
    if a.slot == 0 {
        return invalid("SMQA needs the active-slot record");
    }
    let sv = SpkSlotView::from_bytes(&m.read(a.slot, SpkSlotView::BYTES)?);
    if sv.page_table != 0 {
        return super::paged::smqa_attend_tabled(m, a, &sv);
    }
    if a.kv_layer >= sv.kv_layers || a.kv_layer as usize >= sv.kv_rows.len() {
        return invalid("kv_layer out of range");
    }
    let (h, hd, topk) = (a.heads as usize, a.head_dim as usize, a.topk as usize);
    let kvb = kv_row_bytes(a.head_dim) as u64;
    let qkv_w = h * hd + 2 * hd;
    let scale = 1.0 / (hd as f32).sqrt();
    for r in selected_rows(m, a.rows, a.row_sel, a.ctl)? {
        let q = m.bf16(a.qkv + (r * qkv_w * 2) as u64, h * hd)?;
        let sel = m.i32s(a.sel + (r * topk * 4) as u64, topk)?;
        let mut kv = vec![];
        for &s in sel.iter().filter(|&&s| s >= 0) {
            if s as u64 >= sv.capacity_tokens {
                return invalid("selected position beyond capacity");
            }
            let row = m.read(sv.kv_rows[a.kv_layer as usize] + s as u64 * kvb, kvb as usize)?;
            kv.push(decode_kv_row(&row, hd));
        }
        if kv.is_empty() {
            return invalid("no position selected");
        }
        let mut out = vec![0.0f32; h * hd];
        for hh in 0..h {
            let qh = &q[hh * hd..(hh + 1) * hd];
            let sc: Vec<f32> = kv.iter().map(|(k, _)| k.iter().zip(qh).map(|(x, y)| x * y).sum::<f32>() * scale).collect();
            let mx = sc.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let p: Vec<f32> = sc.iter().map(|v| (v - mx).exp()).collect();
            let z: f32 = p.iter().sum();
            for (i, (_, v)) in kv.iter().enumerate() {
                for c in 0..hd {
                    out[hh * hd + c] += p[i] / z * v[c];
                }
            }
        }
        m.put_bf16(a.out + (r * h * hd * 2) as u64, &out)?;
    }
    Ok(())
}
