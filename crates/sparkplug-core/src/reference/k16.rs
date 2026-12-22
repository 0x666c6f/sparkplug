//! K16 `gqa_attend`: grouped-query attention of a window over the committed positions and the
//! window rows each row sees (dense GQA).
use super::k15::Window;
use super::Mem;
use crate::backend::SpkGqaAttendArgs;
use crate::error::BackendError;

pub fn gqa_attend(m: &mut Mem, a: &SpkGqaAttendArgs) -> Result<(), BackendError> {
    let w = Window::read(m, a.slot, a.ctl, a.from_ctl, a.start_position, a.rows, a.tree, (a.layer, a.layers, a.q_heads, a.kv_heads, a.head_dim))?;
    let (hq, hkv, hd) = (a.q_heads as usize, a.kv_heads as usize, a.head_dim as usize);
    let (width, group) = ((hq + 2 * hkv) * hd, hq / hkv);
    let kv_off = a.layer as u64 * 4 * (hkv * hd) as u64;
    let scale = 1.0 / (hd as f32).sqrt();
    let rows = a.rows as usize;
    // K and V of every arena row the window reads: the committed positions, then the window's.
    let span = w.base as usize + rows;
    let mut keys = Vec::with_capacity(span);
    for pos in 0..span as u64 {
        keys.push(m.bf16(w.row(pos) + kv_off, 2 * hkv * hd)?);
    }
    for r in 0..rows {
        let q = m.bf16(a.qkv + (r * width * 2) as u64, hq * hd)?;
        let visible: Vec<usize> = (0..w.base as usize).chain((0..rows).filter(|&j| w.sees(r, j)).map(|j| w.base as usize + j)).collect();
        let mut out = vec![0.0f32; hq * hd];
        for h in 0..hq {
            let g = h / group;
            let qh = &q[h * hd..(h + 1) * hd];
            let sc: Vec<f32> = visible.iter().map(|&p| keys[p][g * hd..(g + 1) * hd].iter().zip(qh).map(|(k, q)| k * q).sum::<f32>() * scale).collect();
            let mx = sc.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let p: Vec<f32> = sc.iter().map(|v| (v - mx).exp()).collect();
            let z: f32 = p.iter().sum();
            let o = &mut out[h * hd..(h + 1) * hd];
            for (i, &pos) in visible.iter().enumerate() {
                let v = &keys[pos][(hkv + g) * hd..(hkv + g + 1) * hd];
                for c in 0..hd {
                    o[c] += p[i] / z * v[c];
                }
            }
        }
        m.put_bf16(a.out + (r * hq * hd * 2) as u64, &out)?;
    }
    Ok(())
}
