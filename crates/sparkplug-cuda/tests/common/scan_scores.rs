//! The exact same K11 input generation and scalar oracle run on the device and in hosttest.
use sparkplug_core::backend::{Dev, MemClass, SpkDsaIndexArgs, SpkSlotView, SpkStepCtl, SPK_DSA_TOPK, SPK_ROWS_ALL};
use sparkplug_core::geometry::index_key_bytes;
use sparkplug_core::numerics::{bf16_slice_to_f32, e4m3_to_f32, f32_to_bf16_bytes};
use std::io::Write;

pub fn check<B>(new: fn() -> B, put: fn(&mut B, &[u8], MemClass) -> Dev, launch: fn(&mut B, &SpkDsaIndexArgs) -> Vec<u8>) {
    const QH: u32 = 16;
    const HD: u32 = 256;
    let mut trace = std::env::var_os("SPARKPLUG_K11_TRACE").map(|path| std::fs::File::create_new(path).unwrap());
    const TOPK: usize = 64;
    const CAPACITY: usize = 700;
    let h = |i: usize| (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(29).wrapping_mul(0xBF58_476D_1CE4_E5B9) >> 40;
    let noise = |i: usize| (h(i) % 2001) as f32 / 1000.0 - 1.0;
    for (idim, ih) in [(128usize, 4usize), (64, 8), (248, 8)] {
        let mut b = new();
        let ikb = index_key_bytes(idim as u32) as usize;
        // Entry 1 is further on than entry 0, entry 2 sees fewer positions than the top-k and selects them all.
        let positions = [300usize, 690, 40];
        let mut keys: Vec<u8> = (0..positions.len() * CAPACITY * ikb).map(|i| h(i + idim) as u8).collect();
        for (r, rec) in keys.chunks_exact_mut(ikb).enumerate() {
            rec[..idim].iter_mut().filter(|c| **c & 0x7F == 0x7F).for_each(|c| *c ^= 1);
            rec[idim..].copy_from_slice(&2f32.powi(-((h(r + 5) % 13) as i32)).to_le_bytes());
        }
        let at = put(&mut b, &keys, MemClass::State);
        let (mut slots, mut ctls) = (vec![], vec![]);
        for (e, &position) in positions.iter().enumerate() {
            let mut sv = SpkSlotView { capacity_tokens: CAPACITY as u64, kv_layers: 1, ..Default::default() };
            sv.index_keys[0] = at + (e * CAPACITY * ikb) as u64;
            slots.extend(sv.to_bytes());
            ctls.extend(SpkStepCtl { position: position as u64, ..Default::default() }.to_bytes());
        }
        let (slot, ctl) = (put(&mut b, &slots, MemClass::Control), put(&mut b, &ctls, MemClass::Control));
        for own in 1..=8usize {
            let rows = positions.len() * own;
            let q: Vec<f32> = (0..rows * ih * idim).map(|i| noise(i + 11) * 2f32.powi((h(i + 3) % 9) as i32 - 4)).collect();
            let q = f32_to_bf16_bytes(&q);
            let w: Vec<f32> = (0..rows * ih).map(|i| 0.05 * noise(i + 29)).collect();
            let unset = f32::from_bits(0x7FC0_1234);
            let args = SpkDsaIndexArgs {
                q_idx: put(&mut b, &q, MemClass::Scratch),
                head_w: put(&mut b, &w.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>(), MemClass::Scratch),
                sel: put(&mut b, &vec![0u8; rows * TOPK * 4], MemClass::Scratch),
                scores: put(&mut b, &unset.to_le_bytes().repeat(rows * CAPACITY), MemClass::Scratch),
                scores_stride: CAPACITY as u32,
                scores_rows: rows as u32,
                ctl,
                slot,
                ops: SPK_DSA_TOPK,
                rows: rows as u32,
                entry_rows: own as u32,
                topk: TOPK as u32,
                from_ctl: 1,
                row_sel: SPK_ROWS_ALL,
                q_heads: QH,
                head_dim: HD,
                idx_heads: ih as u32,
                idx_dim: idim as u32,
                ..Default::default()
            };
            let bytes = launch(&mut b, &args);
            assert_eq!(bytes.len(), rows * CAPACITY * 4);
            if let Some(file) = &mut trace {
                file.write_all(&bytes).unwrap();
            }
            let got: Vec<f32> = bytes.chunks_exact(4).map(|v| f32::from_le_bytes(v.try_into().unwrap())).collect();
            let q = bf16_slice_to_f32(&q);
            for r in 0..rows {
                let (e, visible) = (r / own, positions[r / own] + r % own + 1);
                for s in 0..CAPACITY {
                    let got = got[r * CAPACITY + s];
                    if visible <= TOPK || s >= visible {
                        assert_eq!(got.to_bits(), unset.to_bits(), "{ih} x {idim}, {own} rows an entry: row {r} has a score for position {s} of {visible}");
                        continue;
                    }
                    let rec = &keys[(e * CAPACITY + s) * ikb..][..ikb];
                    let scale = f32::from_le_bytes(rec[idim..].try_into().unwrap());
                    let key: Vec<f32> = rec[..idim].iter().map(|&c| e4m3_to_f32(c) * scale).collect();
                    let head = |h: usize| q[(r * ih + h) * idim..][..idim].iter().zip(&key).map(|(x, y)| x * y).sum::<f32>().max(0.0);
                    // K11 starts at positive zero and adds the weighted heads in order.
                    let mut want = 0.0_f32;
                    for h in 0..ih {
                        want += w[r * ih + h] * head(h);
                    }
                    assert!(got.is_finite() && want.is_finite(), "nonfinite score at row {r}, position {s}");
                    assert_eq!(got.to_bits(), want.to_bits(), "{ih} x {idim}, {own} rows an entry: row {r}, position {s}");
                }
            }
        }
    }
}
