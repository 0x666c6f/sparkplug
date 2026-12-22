//! Four operations of Muse-Glimmer's block that no kernel family has, as host math over
//! [`Backend::read`] and [`Backend::write`].
//!
//! Each stands in for one launch, and is named for the kernel that should do it
//! (docs/ADRs/ADR-014-muse-qwen4.md §5):
//!
//! | Here | Kernel work owed |
//! |---|---|
//! | [`qk_norm`] | K15: normalise q and k heads before rotating them |
//! | [`attend_window`] | K16: a sliding window |
//! | [`sigmoid_gate`] | K03/K04: the epilogue `y = add ⊙ σ(W·x)` |
//! | [`softcap`] | K13: `cap · tanh(z · multiplier / cap)` on the logits it writes |
//!
//! They exist so that the program, the converter and the tests around them can be right before the
//! kernels are written, and so that the kernels have numbers to be compared with. They are for the
//! reference backend alone: on a device each would be a round trip to the host per layer, so
//! [`admit`] refuses, and names the kernels.
use sparkplug_core::backend::*;
use sparkplug_core::error::{ArchError, BackendError};
use sparkplug_core::numerics::{bf16_slice_to_f32, f32_slice, f32_to_bf16, sigmoid};
use sparkplug_core::reference::k15::Window;

/// Checks that the host may stand in for kernels on `sink`. `probe` is any address of the scratch.
pub(super) fn admit(sink: &mut dyn Backend, probe: Dev) -> Result<(), ArchError> {
    if !sink.caps().is_reference {
        return Err(ArchError::Unsupported(format!(
            "Muse-Glimmer's block on {}: QK-norm (K15), the sliding window (K16), the sigmoid gate (K03) and the logit softcap (K13) are not kernels yet; use the reference backend",
            sink.caps().name
        )));
    }
    // Host math cannot be recorded into a graph. A write says so at once, before a launch is
    // recorded for nothing; the engine then runs the program launch by launch.
    Ok(sink.write(probe, &[])?)
}

fn read(sink: &mut dyn Backend, at: Dev, bytes: usize) -> Result<Vec<u8>, BackendError> {
    let mut b = vec![0u8; bytes];
    sink.read(at, &mut b)?;
    Ok(b)
}

fn read_bf16(sink: &mut dyn Backend, at: Dev, n: usize) -> Result<Vec<f32>, BackendError> {
    Ok(bf16_slice_to_f32(&read(sink, at, 2 * n)?))
}

fn write_bf16(sink: &mut dyn Backend, at: Dev, v: &[f32]) -> Result<(), BackendError> {
    sink.write(at, &v.iter().flat_map(|&x| f32_to_bf16(x).to_le_bytes()).collect::<Vec<u8>>())
}

/// Each q and k head of `a`'s rows over its RMS, `x / √(mean(x²) + eps)`, and the q heads times
/// `q_scale`: in place, before K15 rotates them.
pub(super) fn qk_norm(sink: &mut dyn Backend, a: &SpkGqaKvArgs, eps: f32, q_scale: f32) -> Result<(), ArchError> {
    let (hq, hkv, hd) = (a.q_heads as usize, a.kv_heads as usize, a.head_dim as usize);
    let stride = ((hq + 2 * hkv) * hd * 2) as u64;
    for r in 0..a.rows as u64 {
        let mut row = read_bf16(sink, a.qkv + r * stride, (hq + hkv) * hd)?;
        for (h, x) in row.chunks_mut(hd).enumerate() {
            let ms = x.iter().map(|v| v * v).sum::<f32>() / hd as f32;
            let scale = 1.0 / (ms + eps).sqrt() * if h < hq { q_scale } else { 1.0 };
            x.iter_mut().for_each(|v| *v *= scale);
        }
        write_bf16(sink, a.qkv + r * stride, &row)?;
    }
    Ok(())
}

/// K16 with a sliding window: row `r` at position `p` attends to positions `p − window + 1 ..= p`
/// of its own context, which in a draft tree is the committed context and its ancestors. The
/// arithmetic is K16's, in its order: while the context fits the window the bits are the same.
pub(super) fn attend_window(sink: &mut dyn Backend, a: &SpkGqaAttendArgs, window: u32) -> Result<(), ArchError> {
    let (hq, hkv, hd, rows) = (a.q_heads as usize, a.kv_heads as usize, a.head_dim as usize, a.rows as usize);
    let slot = SpkSlotView::from_bytes(&read(sink, a.slot, SpkSlotView::BYTES)?);
    let position = if a.from_ctl != 0 { SpkStepCtl::from_bytes(&read(sink, a.ctl, SpkStepCtl::BYTES)?).position } else { 0 };
    let parents = match a.tree {
        0 => None,
        t => Some(read(sink, t, 4 * rows)?.chunks_exact(4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect()),
    };
    let w = Window { slot, base: position + a.start_position, row_bytes: gqa_kv_row_bytes(a.layers, a.kv_heads, a.head_dim) as u64, parents };
    let (width, group, window) = ((hq + 2 * hkv) * hd, hq / hkv, window as u64);
    let scale = 1.0 / (hd as f32).sqrt();
    // K and V of the arena rows some row of this launch can see, from `first` on.
    let first = (w.base + 1).saturating_sub(window);
    let kv_off = a.layer as u64 * 4 * (hkv * hd) as u64;
    let keys = (first..w.base + rows as u64).map(|p| read_bf16(sink, w.row(p) + kv_off, 2 * hkv * hd)).collect::<Result<Vec<_>, _>>()?;
    for r in 0..rows {
        let q = read_bf16(sink, a.qkv + (r * width * 2) as u64, hq * hd)?;
        let from = (w.base + w.depth(r) + 1).saturating_sub(window).max(first);
        let visible: Vec<usize> = (from..w.base)
            .chain((0..rows).filter(|&j| w.sees(r, j) && w.depth(r) - w.depth(j) < window).map(|j| w.base + j as u64))
            .map(|p| (p - first) as usize)
            .collect();
        let mut out = vec![0.0f32; hq * hd];
        for h in 0..hq {
            let g = h / group;
            let qh = &q[h * hd..(h + 1) * hd];
            let sc: Vec<f32> = visible.iter().map(|&p| keys[p][g * hd..(g + 1) * hd].iter().zip(qh).map(|(k, q)| k * q).sum::<f32>() * scale).collect();
            let mx = sc.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let p: Vec<f32> = sc.iter().map(|v| (v - mx).exp()).collect();
            let z: f32 = p.iter().sum();
            let o = &mut out[h * hd..(h + 1) * hd];
            for (p, &at) in p.iter().zip(&visible) {
                for (o, v) in o.iter_mut().zip(&keys[at][(hkv + g) * hd..(hkv + g + 1) * hd]) {
                    *o += p / z * v;
                }
            }
        }
        write_bf16(sink, a.out + (r * hq * hd * 2) as u64, &out)?;
    }
    Ok(())
}

/// `x ⊙ σ(gate)` in place: `x` is BF16 and `gate` f32, both `[rows, width]`.
pub(super) fn sigmoid_gate(sink: &mut dyn Backend, x: Dev, gate: Dev, rows: u32, width: u32) -> Result<(), ArchError> {
    let n = rows as usize * width as usize;
    let g = f32_slice(&read(sink, gate, 4 * n)?);
    let y: Vec<f32> = read_bf16(sink, x, n)?.iter().zip(&g).map(|(x, &g)| x * sigmoid(g)).collect();
    Ok(write_bf16(sink, x, &y)?)
}

/// `cap · tanh(z · multiplier / cap)` in place, on f32 `[rows, vocab]`. A logit that is not a number
/// stays what it is: the softcap would make a finite one of an infinity, and hide the fault.
pub(super) fn softcap(sink: &mut dyn Backend, logits: Dev, rows: u32, vocab: u32, multiplier: f32, cap: f32) -> Result<(), ArchError> {
    let z = f32_slice(&read(sink, logits, rows as usize * vocab as usize * 4)?);
    let bend = |z: f32| if z.is_finite() { cap * (z * multiplier / cap).tanh() } else { z };
    Ok(sink.write(logits, &z.iter().flat_map(|&z| bend(z).to_le_bytes()).collect::<Vec<u8>>())?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use sparkplug_core::reference::ReferenceBackend;

    const HQ: usize = 4;
    const HKV: usize = 2;
    const HD: usize = 8;
    const LAYERS: u32 = 3;

    /// Numbers of order one, the same on every run.
    fn noise(n: usize, salt: u32) -> Vec<f32> {
        (0..n as u32).map(|i| ((i * 7919 + salt * 104_729) % 2039) as f32 / 1019.0 - 1.0).collect()
    }

    /// A row of a chain that sees the last `W` positions computes what K16 computes in an arena
    /// that begins `W − 1` positions before the row: the same sums in the same order, bit for bit.
    /// A row with fewer positions behind it computes what K16 does without a window.
    #[test]
    fn a_window_is_k16_over_the_last_positions() {
        const ROWS: usize = 6;
        let mut b = ReferenceBackend::new();
        let row_bytes = gqa_kv_row_bytes(LAYERS, HKV as u32, HD as u32) as u64;
        let width = (HQ + 2 * HKV) * HD;
        let mut alloc = |bytes: u64| b.alloc(bytes, MemClass::Scratch).unwrap().dev;
        let (arena, qkv, out, one, slot, shifted) =
            (alloc(64 * row_bytes), alloc((ROWS * width * 2) as u64), alloc(4096), alloc(4096), alloc(1024), alloc(1024));
        write_bf16(&mut b, arena, &noise(64 * row_bytes as usize / 2, 1)).unwrap();
        write_bf16(&mut b, qkv, &noise(ROWS * width, 2)).unwrap();
        let view = |at: Dev| {
            let mut kv_rows = [0; 16];
            kv_rows[0] = at;
            SpkSlotView { kv_rows, index_keys: [0; 16], ring: 0, capacity_tokens: 64, kv_layers: 1, ring_entries: 1, recurrent_bytes: 0 }.to_bytes()
        };
        b.write(slot, &view(arena)).unwrap();
        let (hq, hkv, hd) = (HQ as u32, HKV as u32, HD as u32);
        for (base, window) in [(20u64, 8u64), (20, 1), (20, 3), (3, 8), (0, 4)] {
            let a = SpkGqaAttendArgs {
                qkv,
                out,
                slot,
                start_position: base,
                rows: ROWS as u32,
                layer: 1,
                layers: LAYERS,
                q_heads: hq,
                kv_heads: hkv,
                head_dim: hd,
                ..Default::default()
            };
            attend_window(&mut b, &a, window as u32).unwrap();
            for r in 0..ROWS as u64 {
                let seen = (base + r + 1).min(window);
                b.write(shifted, &view(arena + (base + r + 1 - seen) * row_bytes)).unwrap();
                let k16 = SpkGqaAttendArgs { qkv: qkv + r * (width * 2) as u64, out: one, slot: shifted, start_position: seen - 1, rows: 1, ..a };
                b.launch_dense(&DenseCall::GqaAttend(&k16)).unwrap();
                let bytes = HQ * HD * 2;
                let (got, want) = (read(&mut b, out + r * bytes as u64, bytes).unwrap(), read(&mut b, one, bytes).unwrap());
                assert_eq!(got, want, "base {base}, window {window}, row {r}");
            }
        }
    }

    /// Every q and k head has a mean square of one after the norm, times `q_scale²` for a query, each
    /// head by itself; v is not touched. A head of zeros stays one, and ε holds a tiny one down.
    #[test]
    fn qk_norm_scales_each_head_by_its_own_length() {
        const ROWS: usize = 2;
        const EPS: f32 = 1e-5;
        let mut b = ReferenceBackend::new();
        let width = (HQ + 2 * HKV) * HD;
        let qkv = b.alloc((ROWS * width * 2) as u64, MemClass::Scratch).unwrap().dev;
        // Heads of lengths 2^h, but for a query of zeros and a key whose square is below ε.
        let mut x: Vec<f32> = noise(ROWS * width, 3).chunks(HD).enumerate().flat_map(|(h, c)| c.iter().map(move |v| v * (1 << (h % 8)) as f32)).collect();
        x[HD..2 * HD].fill(0.0);
        x[HQ * HD..(HQ + 1) * HD].fill(1.0 / 1024.0);
        write_bf16(&mut b, qkv, &x).unwrap();
        let x = read_bf16(&mut b, qkv, ROWS * width).unwrap();
        let a = SpkGqaKvArgs { qkv, rows: ROWS as u32, q_heads: HQ as u32, kv_heads: HKV as u32, head_dim: HD as u32, ..Default::default() };
        qk_norm(&mut b, &a, EPS, 3.5).unwrap();
        let y = read_bf16(&mut b, qkv, ROWS * width).unwrap();
        for (h, (x, y)) in x.chunks(HD).zip(y.chunks(HD)).enumerate() {
            let head = h % (HQ + 2 * HKV);
            if head >= HQ + HKV {
                assert_eq!(x, y, "head {h} is a value");
                continue;
            }
            let mean = x.iter().map(|&v| v as f64 * v as f64).sum::<f64>() / HD as f64;
            let factor = if head < HQ { 3.5 } else { 1.0 } / (mean + EPS as f64).sqrt();
            for (x, y) in x.iter().zip(y) {
                let want = *x as f64 * factor;
                assert!((*y as f64 - want).abs() <= want.abs() / 256.0, "head {h}: {x} became {y}, expected {want}");
            }
        }
        assert!(y[HD..2 * HD].iter().all(|&v| v == 0.0), "a head of zeros");
        // 2^-20 against an ε of 1e-5: a fifth of the length it would have without.
        assert!((y[HQ * HD] - 0.295).abs() < 0.002, "{}", y[HQ * HD]);
    }

    /// `x · σ(g)`, element by element: half at zero, all of it and nothing at the ends, and the
    /// exact value to BF16 between them.
    #[test]
    fn the_sigmoid_gate_scales_each_element_by_its_own_gate() {
        let mut b = ReferenceBackend::new();
        let (at, gate) = (b.alloc(64, MemClass::Scratch).unwrap().dev, b.alloc(64, MemClass::Scratch).unwrap().dev);
        let x = [2.0f32, -3.0, 5.0, 1.5, -0.75, 8.0, 0.0, 1.0];
        let g = [0.0f32, 200.0, -200.0, 1.0, -1.0, 0.25, 3.0, -4.0];
        write_bf16(&mut b, at, &[&x[..], &[7.0]].concat()).unwrap();
        b.write(gate, &g.iter().flat_map(|g| g.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
        sigmoid_gate(&mut b, at, gate, 2, 4).unwrap();
        let y = read_bf16(&mut b, at, 9).unwrap();
        assert_eq!([y[0], y[1], y[2], y[6], y[8]], [1.0, -3.0, 0.0, 0.0, 7.0], "{y:?}");
        for i in [3, 4, 5, 7] {
            let want = x[i] as f64 / (1.0 + (-g[i] as f64).exp());
            assert!((y[i] as f64 - want).abs() <= want.abs() / 256.0, "{}·σ({}) = {}, expected {want}", x[i], g[i], y[i]);
        }
    }

    /// The softcap bends what is finite and leaves a fault to be seen.
    #[test]
    fn the_softcap_does_not_hide_a_fault() {
        let mut b = ReferenceBackend::new();
        let at = b.alloc(64, MemClass::Scratch).unwrap().dev;
        let z = [0.0f32, 1.0, -8.0, 1e6, f32::INFINITY, f32::NAN];
        b.write(at, &z.iter().flat_map(|z| z.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
        softcap(&mut b, at, 2, 3, 0.5, 20.0).unwrap();
        let got = f32_slice(&read(&mut b, at, 24).unwrap());
        for (g, z) in got.iter().zip(&z[..4]) {
            let want = 20.0 * (*z as f64 * 0.5 / 20.0).tanh();
            assert!((*g as f64 - want).abs() < 1e-5, "{z}: {g}, expected {want}");
        }
        assert!(got[4] == f32::INFINITY && got[5].is_nan(), "{got:?}");
    }
}
