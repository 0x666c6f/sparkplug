//! K17 `gated_delta`: Gated DeltaNet's linear recurrence.
use super::super::common::invalid;
use super::{elem, offset, tap_sum, Memory, Slot};
use crate::backend_v3::{Elem, SpkGatedDeltaArgs, SPK_V3_GATE_SIGMOID, SPK_V3_GATE_SILU};
use crate::error::BackendError;
use crate::numerics::{sigmoid, silu, softplus};

pub fn gated_delta(m: &mut dyn Memory, a: &SpkGatedDeltaArgs) -> Result<(), BackendError> {
    let (e, d, taps) = (elem(a.elem)?, a.d_model as usize, a.taps as usize);
    let (key_heads, heads, dk, dv) = (a.key_heads as usize, a.value_heads as usize, a.key_dim as usize, a.value_dim as usize);
    let gate = match a.gate {
        SPK_V3_GATE_SIGMOID => sigmoid,
        SPK_V3_GATE_SILU => silu,
        other => return invalid(format!("unknown gate {other}")),
    };
    if key_heads == 0 || heads % key_heads != 0 || dk == 0 || dv == 0 || taps == 0 {
        return invalid(format!("{heads} value heads of {dv} over {key_heads} key heads of {dk}, {taps} taps"));
    }
    let (keys, values) = (key_heads * dk, heads * dv);
    let channels = 2 * keys + values;
    let decay_beta = m.bf16s(a.decay_beta, 2 * heads * d)?;
    let conv = m.bf16s(a.conv, channels * taps)?;
    let params = m.bf16s(a.decay_params, 2 * heads)?;
    let norm = m.bf16s(a.norm, dv)?;

    let slot = Slot::open(m, &a.at)?;
    slot.owns(a.state_offset, (values * dk * 4) as u64)?;
    slot.owns(a.window_offset, offset(e, taps - 1, channels))?;
    let before = slot.before()?;
    let mut state = m.f32s(before + a.state_offset, values * dk)?;
    let mut window = m.elems(before + a.window_offset, (taps - 1) * channels, e)?;
    for r in 0..a.at.rows as usize {
        let u = m.row(a.u, r, channels + values, e)?;
        let x = m.row(a.x, r, d, e)?;
        window.extend(&u[..channels]);
        let c: Vec<f32> = conv.chunks_exact(taps).enumerate().map(|(i, taps)| silu(tap_sum(e, taps, &window[i..], channels))).collect();
        window.drain(..channels);
        let (q, rest) = c.split_at(keys);
        let (k, v) = rest.split_at(keys);

        let rows: Vec<f32> = decay_beta.chunks_exact(d).map(|row| e.dot(row, &x)).collect();
        let mut out = Vec::with_capacity(values);
        for h in 0..heads {
            let key_head = h * key_heads / heads * dk;
            let (q, k) = (unit(e, &q[key_head..][..dk]), unit(e, &k[key_head..][..dk]));
            let decay = (-params[h].exp() * softplus(rows[h] + params[heads + h])).exp();
            let beta = sigmoid(rows[heads + h]);
            for (s, v) in state[h * dv * dk..][..dv * dk].chunks_exact_mut(dk).zip(&v[h * dv..]) {
                s.iter_mut().for_each(|s| *s *= decay);
                let delta = (v - e.dot(s, &k)) * beta;
                s.iter_mut().zip(&k).for_each(|(s, k)| *s += delta * k);
                out.push(e.dot(s, &q) / (dk as f32).sqrt());
            }
        }
        e.rms_norm(&mut out, Some(&norm), dv, a.eps, 1.0);
        out.iter_mut().zip(&u[channels..]).for_each(|(o, z)| *o *= gate(*z));
        m.put_row(a.out, r, &out, e)?;
        for to in slot.after(r as u32)? {
            m.put_f32s(to + a.state_offset, &state)?;
            m.put_elems(to + a.window_offset, &window, e)?;
        }
    }
    Ok(())
}

/// `x / √(Σx² + 10⁻⁶)`.
fn unit(e: Elem, x: &[f32]) -> Vec<f32> {
    let r = 1.0 / (e.dot(x, x) + 1e-6).sqrt();
    x.iter().map(|x| x * r).collect()
}

/// ADR-014 §11 gives whoever writes these kernels for a device the layouts of their arguments and
/// vectors small enough to follow by hand. Every line of it is what the code here makes.
#[cfg(test)]
mod tests {
    use std::mem::{offset_of, size_of};

    use super::super::{attend, moe, ngram, streams, Mem};
    use super::*;
    use crate::backend::{Dev, SpkSlotView, SpkStepCtl, SpkWeight};
    use crate::backend_v3::*;
    use crate::layouts::ExpertGeom;
    use crate::numerics::{bf16_slice_to_f32, f32_bytes, f32_slice, f32_to_bf16_bytes};
    use crate::weights::TensorFormat;

    macro_rules! layouts {
        ($($t:ident [$($f:ident)*])*) => {
            vec![$(format!("{} {}: {}", stringify!($t), size_of::<$t>(), [$(format!("{} {}", stringify!($f), offset_of!($t, $f))),*].join(", "))),*]
        };
    }

    fn arguments() -> Vec<String> {
        layouts! {
            SpkWeight [dev bytes format n k group tile_rows reserved stride_bytes sub_offsets aux]
            SpkRowsAt [ctl slot start_position checkpoint_bitmap checkpoint_out rows from_ctl ring_in ring_out]
            SpkSlotView [kv_rows index_keys ring capacity_tokens kv_layers ring_entries recurrent_bytes page_table]
            SpkGatedDeltaArgs [at u x out decay_beta conv decay_params norm state_offset window_offset eps gate key_heads value_heads key_dim value_dim taps d_model elem reserved]
            SpkExpertsV3Args [experts x shared ids weights out rows top_k elem reserved]
            SpkRouteV3Args [gate x ids weights rows top_k elem reserved]
            SpkStreamMixArgs [streams update gains weight out eps ops rows branches d_model gain_stride elem reserved]
            SpkGroupIndexArgs [at qk weight inv_freq groups ring_offset eps layer layers heads dim group group_cap elem]
            SpkAttendV3Args [at q gate out tree groups stride window group group_cap layer layers q_heads kv_heads head_dim elem]
            SpkNgramRowsArgs [at ids out ring_offset multipliers head_rows head_offsets max_n heads_per_n eos reserved]
            SpkNgramGatherArgs [table index out rows heads elem reserved]
            SpkNgramMixArgs [at kv streams weight conv ring_offset eps branches d_model taps dilation elem]
        }
    }

    /// Numbers as a page has them: the shortest decimal that is the same FP32.
    fn list<T: ToString>(v: &[T]) -> String {
        v.iter().map(T::to_string).collect::<Vec<_>>().join(" ")
    }

    fn put(m: &mut Mem, bytes: &[u8]) -> Dev {
        let at = m.alloc(bytes.len() as u64);
        m.write(at, bytes).unwrap();
        at
    }

    fn bf16(m: &mut Mem, v: &[f32]) -> Dev {
        put(m, &f32_to_bf16_bytes(v))
    }

    fn f32s(m: &mut Mem, v: &[f32]) -> Dev {
        put(m, &f32_bytes(v))
    }

    fn read(m: &Mem, at: Dev, bytes: usize) -> Vec<u8> {
        let mut b = vec![0; bytes];
        m.read_into(at, &mut b).unwrap();
        b
    }

    fn matrix(m: &mut Mem, k: u32, v: &[f32]) -> SpkWeight {
        let (dev, bytes) = (bf16(m, v), 2 * v.len() as u64);
        SpkWeight { dev, bytes, format: TensorFormat::RawBf16 as u32, n: v.len() as u32 / k, k, ..Default::default() }
    }

    /// A slot whose ring has three entries, the first of them `state`, and the rows of a step in it.
    fn step(m: &mut Mem, state: &[u8], keys: Dev, position: u64, rows: u32) -> (SpkRowsAt, Dev) {
        let bytes = state.len() as u64;
        let ring = put(m, &[state, &vec![0; 2 * state.len()]].concat());
        let mut view = SpkSlotView { ring, capacity_tokens: 64, kv_layers: 1, ring_entries: 3, recurrent_bytes: bytes, ..Default::default() };
        view.index_keys[0] = keys;
        let slot = put(m, &view.to_bytes());
        let ctl = put(m, &SpkStepCtl { position, ..Default::default() }.to_bytes());
        (SpkRowsAt { ctl, slot, from_ctl: 1, rows, ..Default::default() }, ring + bytes)
    }

    const ELEM: u32 = Elem::Bf16 as u32;
    const EPS: f32 = 1e-6;

    fn nvfp4(page: &mut Vec<String>) {
        let (codes, scale, scale_2): (Vec<u8>, u8, f32) = ((0..8).map(|i| 0x10 + 0x22 * i).collect(), 0x41, 0.01);
        let hex: Vec<String> = codes.iter().map(|c| format!("{c:02x}")).collect();
        let w = ExpertGeom::nvfp4_matrix_decode(&codes, &[scale], scale_2);
        page.push(format!("nvfp4: codes {}, their scale {scale:02x}, scale_2 {scale_2}", hex.join(" ")));
        page.push(format!("  -> {}", list(&w)));
    }

    fn delta_net(page: &mut Vec<String>) {
        let m = &mut Mem::default();
        let (x, decay_beta) = ([1.0, -1.0], [1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, -1.0]);
        let (params, taps, norm) = ([0.0, -1.0, 0.0, 1.0], [0.5, 1.0], [1.0, 2.0]);
        let (u, z) = ([1.0, 2.0, 1.0, 0.0, 1.0, -1.0, 2.0, 0.0], [0.0, 1.0, -1.0, 2.0]);
        let (state, window) = ([1.0, 0.0, 0.0, 1.0, 0.5, 0.5, -0.5, 0.5], [0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 1.0]);
        let (at, after) = step(m, &[f32_bytes(&state), f32_to_bf16_bytes(&window)].concat(), 0, 5, 1);
        let out = m.alloc(8);
        let a = SpkGatedDeltaArgs {
            at,
            u: bf16(m, &[u, z.repeat(2).try_into().unwrap()].concat()[..12]),
            x: bf16(m, &x),
            out,
            decay_beta: bf16(m, &decay_beta),
            conv: bf16(m, &taps.repeat(8)),
            decay_params: bf16(m, &params),
            norm: bf16(m, &norm),
            state_offset: 0,
            window_offset: 32,
            eps: EPS,
            gate: SPK_V3_GATE_SIGMOID,
            key_heads: 1,
            value_heads: 2,
            key_dim: 2,
            value_dim: 2,
            taps: 2,
            d_model: 2,
            elem: ELEM,
            reserved: 0,
        };
        gated_delta(m, &a).unwrap();
        let (said, held) = (bf16_slice_to_f32(&read(m, out, 8)), read(m, after, 48));
        assert_eq!(bf16_slice_to_f32(&held[32..]), u);
        page.push(format!("gated_delta: a key head for 2 value heads, all of 2; x {}; DECAY_BETA {}", list(&x), list(&decay_beta)));
        page.push(format!("  A {}, dt {}; taps {} of every channel; w {}", list(&params[..2]), list(&params[2..]), list(&taps), list(&norm)));
        page.push(format!("  window {}; u {}, z {}; S {}", list(&window), list(&u), list(&z), list(&state)));
        page.push(format!("  -> out {}; S {}", list(&said), list(&f32_slice(&held[..32]))));
    }

    fn routes(page: &mut Vec<String>) {
        let m = &mut Mem::default();
        let z = [1.0, 2.0, 2.0, 0.0, 0.5];
        let gate = matrix(m, 1, &z);
        let (x, ids, weights) = (bf16(m, &[1.0]), m.alloc(12), m.alloc(16));
        moe::route(m, &SpkRouteV3Args { gate, x, ids, weights, rows: 1, top_k: 3, elem: ELEM, reserved: 0 }).unwrap();
        let ids: Vec<u32> = read(m, ids, 12).chunks(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
        page.push(format!("route: z {}, the last of the shared expert; top_k 3", list(&z)));
        page.push(format!("  -> ids {}, weights {}", list(&ids), list(&f32_slice(&read(m, weights, 16)))));
    }

    fn streams_mixed(page: &mut Vec<String>) {
        let m = &mut Mem::default();
        let (h, u, g, w) = ([1.0, 2.0, 3.0, 4.0], [1.0, -1.0], [0.5, 2.0], [1.0, 2.0, 0.5, 4.0]);
        let (streams, out) = (bf16(m, &h), m.alloc(8));
        let a = SpkStreamMixArgs {
            streams,
            update: bf16(m, &u),
            gains: bf16(m, &g),
            weight: f32s(m, &w),
            out,
            eps: EPS,
            ops: SPK_V3_MIX_WRITE | SPK_V3_MIX_NORM,
            rows: 1,
            branches: 2,
            d_model: 2,
            gain_stride: 2,
            elem: ELEM,
            reserved: 0,
        };
        streams::mix(m, &a).unwrap();
        let [h_after, normed] = [streams, out].map(|at| bf16_slice_to_f32(&read(m, at, 8)));
        page.push(format!("stream_mix: 2 streams of 2, h {}; u {}, g {}; w {}", list(&h), list(&u), list(&g), list(&w)));
        page.push(format!("  -> h {}; out {}", list(&h_after), list(&normed)));
    }

    fn groups(page: &mut Vec<String>) {
        let m = &mut Mem::default();
        let (keys, qk, w, f) = ([1.0, -1.0, -1.0, -1.0, 1.0, 1.0, 0.0, 0.0], [1.0, 1.0, 1.0, 0.0, 3.0, 4.0, 1.0, 2.0], [1.0, 1.0, 1.0, 2.0], 0.5);
        let index = bf16(m, &keys);
        let (at, after) = step(m, &[0; 4], index, 6, 2);
        let groups = m.alloc(16);
        let a = SpkGroupIndexArgs {
            at,
            qk: bf16(m, &qk),
            weight: f32s(m, &w),
            inv_freq: f32s(m, &[f]),
            groups,
            ring_offset: 0,
            eps: EPS,
            layer: 0,
            layers: 1,
            heads: 1,
            dim: 2,
            group: 2,
            group_cap: 2,
            elem: ELEM,
        };
        attend::group_index(m, &a).unwrap();
        let picked: Vec<u32> = read(m, groups, 16).chunks(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
        let raw = bf16_slice_to_f32(&read(m, after, 8));
        page.push(format!("group_index: a head of 2, groups of 2, the best 2; w_q {}, w_k {}; frequency {f}", list(&w[..2]), list(&w[2..])));
        page.push(format!(
            "  keys {}; at position 6 q {}, k {}; at 7 q {}, k {}",
            list(&keys[..6]),
            list(&qk[..2]),
            list(&qk[2..4]),
            list(&qk[4..6]),
            list(&qk[6..])
        ));
        page.push(format!("  -> groups {} and {}; key 3 {}", list(&picked[..2]), list(&picked[2..]), list(&bf16_slice_to_f32(&read(m, index + 12, 4)))));
        page.push(format!("  -> raw keys of the open group {} after 6, {} after 7", list(&raw[..2]), list(&raw[2..])));
    }

    fn ngrams(page: &mut Vec<String>) {
        let m = &mut Mem::default();
        const EOS: u32 = 248_044;
        let ids = [9_707, EOS, 11];
        let mut a = SpkNgramRowsArgs { max_n: 3, heads_per_n: 8, eos: EOS, ..Default::default() };
        a.multipliers[..3].copy_from_slice(&[23_703_573_157_769, 20_109_073_645_365, 8_052_911_324_071]);
        let mut offset = 0;
        for (h, more) in [19, 79, 103, 121, 139, 141, 169, 189, 223, 229, 247, 253, 261, 271, 303, 339].into_iter().enumerate() {
            (a.head_rows[h], a.head_offsets[h]) = (10_000_000 + more, offset);
            offset += a.head_rows[h];
        }
        let (at, after) = step(m, &[0; 8], 0, 0, 3);
        // The third row's entry is the first one again.
        let first = after - 8;
        (a.at, a.ids, a.out) = (at, put(m, &ids.map(u32::to_le_bytes).concat()), m.alloc(3 * 128));
        ngram::rows(m, &a).unwrap();
        let rows: Vec<u64> = read(m, a.out, 3 * 128).chunks(8).map(|b| u64::from_le_bytes(b.try_into().unwrap())).collect();
        let held: Vec<u32> = read(m, first, 8).chunks(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
        page.push(format!("ngram_rows: multipliers {}; end of text {EOS}", list(&a.multipliers[..3])));
        page.push(format!("  head_rows {}", list(&a.head_rows)));
        page.push(format!("  a text begins with {}, ends, and the next begins with {}", ids[0], ids[2]));
        rows.chunks(16).for_each(|r| page.push(format!("  -> {}", list(r))));
        page.push(format!("  -> remembered {}", list(&held)));
    }

    fn features(page: &mut Vec<String>) {
        let m = &mut Mem::default();
        let (k, v, h) = ([1.0, 1.0], [1.0, -2.0], [1.0, -1.0]);
        let (w, taps, window) = ([1.0, 1.0, 1.0, 1.5, 1.0, 2.0], [1.0, 0.5], [2.0, -1.0, 4.0, 4.0]);
        let (at, after) = step(m, &f32_to_bf16_bytes(&window), 0, 9, 1);
        let streams = bf16(m, &h);
        let a = SpkNgramMixArgs {
            at,
            kv: bf16(m, &[k, v].concat()),
            streams,
            weight: f32s(m, &w),
            conv: bf16(m, &taps.repeat(2)),
            ring_offset: 0,
            eps: EPS,
            branches: 1,
            d_model: 2,
            taps: 2,
            dilation: 2,
            elem: ELEM,
        };
        ngram::mix(m, &a).unwrap();
        page.push(format!(
            "ngram_mix: a stream of 2, h {}; k {}, v {}; w {}, w' {}, w'' {}",
            list(&h),
            list(&k),
            list(&v),
            list(&w[..2]),
            list(&w[2..4]),
            list(&w[4..])
        ));
        page.push(format!("  taps {} of either element, 2 tokens apart; window {}", list(&taps), list(&window)));
        page.push(format!("  -> h {}; window {}", list(&bf16_slice_to_f32(&read(m, streams, 4))), list(&bf16_slice_to_f32(&read(m, after, 8)))));
    }

    #[test]
    fn the_page_of_the_device_kernels_is_what_they_do() {
        let mut lines = arguments();
        for vector in [nvfp4, delta_net, routes, streams_mixed, groups, ngrams, features] {
            vector(&mut lines);
        }
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../docs/ADRs/ADR-014-muse-qwen4.md");
        let page = std::fs::read_to_string(path).unwrap();
        let held: Vec<&str> = page.lines().map(str::trim_end).collect();
        assert!(
            held.windows(lines.len()).any(|w| w == lines),
            "docs/ADRs/ADR-014-muse-qwen4.md §11 does not have these lines, one after another:\n{}",
            lines.join("\n")
        );
    }
}
