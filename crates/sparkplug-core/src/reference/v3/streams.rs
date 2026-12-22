//! K01 with a stream count, K18 `stream_mix`: the streams of a gated residual; and K13 `draft_head`.
use super::super::common::invalid;
use super::{elem, offset, Memory};
use crate::backend_v3::{Elem, SpkDraftHeadArgs, SpkEmbedStreamsArgs, SpkStreamMixArgs, SPK_V3_MIX_NORM, SPK_V3_MIX_WRITE};
use crate::error::BackendError;
use crate::weights::TensorFormat;

/// The table is one of embeddings, RAW_BF16, or it is rows of a launch before, in either format: then
/// this is a gather.
pub fn embed(m: &mut dyn Memory, a: &SpkEmbedStreamsArgs) -> Result<(), BackendError> {
    let (e, d) = (elem(a.elem)?, a.table.k as usize);
    let Some(t) = Elem::from_u32(a.table.format).filter(|t| a.table.bytes == offset(*t, a.table.n as usize, d)) else {
        return invalid("the embedding table is RAW_BF16 or RAW_F32 [vocab, d]");
    };
    for (r, id) in m.tokens(a.ids, a.ctl, a.rows)?.into_iter().enumerate() {
        if id >= a.table.n {
            return invalid(format!("token {id} in a vocabulary of {}", a.table.n));
        }
        let row = m.row(a.table.dev, id as usize, d, t)?;
        m.put_row(a.streams, r, &row.repeat(a.branches as usize), e)?;
    }
    Ok(())
}

/// Without gains (`gains == 0`) the update goes into every stream as it is.
pub fn mix(m: &mut dyn Memory, a: &SpkStreamMixArgs) -> Result<(), BackendError> {
    let (e, d, b) = (elem(a.elem)?, a.d_model as usize, a.branches as usize);
    let (write, norm) = (a.ops & SPK_V3_MIX_WRITE != 0, a.ops & SPK_V3_MIX_NORM != 0);
    if d == 0 || b == 0 || (write && a.gains != 0 && (a.gain_stride as usize) < b) {
        return invalid(format!("{b} streams of {d}, their gains in rows of {}", a.gain_stride));
    }
    let weight = if norm { m.f32s(a.weight, b * d)? } else { vec![] };
    for r in 0..a.rows as usize {
        let mut h = m.row(a.streams, r, b * d, e)?;
        if write {
            let update = m.row(a.update, r, d, e)?;
            let gains = match a.gains {
                0 => vec![1.0; b],
                gains => m.elems(gains + offset(e, r, a.gain_stride as usize), b, e)?,
            };
            for (stream, g) in h.chunks_exact_mut(d).zip(&gains) {
                stream.iter_mut().zip(&update).for_each(|(h, x)| *h += g * x);
            }
            m.put_row(a.streams, r, &h, e)?;
        }
        if norm {
            // What the norm reads is what the streams hold.
            e.round(&mut h);
            e.rms_norm(&mut h, Some(&weight), d, a.eps, 1.0);
            m.put_row(a.out, r, &h, e)?;
        }
    }
    Ok(())
}

pub fn draft_head(m: &mut dyn Memory, a: &SpkDraftHeadArgs) -> Result<(), BackendError> {
    let (e, vocab, d) = (elem(a.elem)?, a.head.n, a.head.k as usize);
    if a.head.format != TensorFormat::RawBf16 as u32 || a.head.bytes != offset(Elem::Bf16, vocab as usize, d) {
        return invalid(format!("a draft reads a head in RAW_BF16, not {} bytes of format {} as [{vocab}, {d}]", a.head.bytes, a.head.format));
    }
    let ids = if a.ids == 0 { (0..vocab).collect() } else { m.u32s(a.ids, a.count as usize)? };
    let Some(&first) = ids.first() else {
        return invalid("a draft head of no tokens");
    };
    if let Some(id) = ids.iter().find(|&&id| id >= vocab) {
        return invalid(format!("token {id} of a draft head, in a vocabulary of {vocab}"));
    }
    let rows = (0..a.rows as usize).map(|r| m.row(a.x, r, d, e)).collect::<Result<Vec<_>, _>>()?;
    let mut best: Vec<Option<(f32, u32)>> = vec![None; rows.len()];
    for id in ids {
        let w = m.row(a.head.dev, id as usize, d, Elem::Bf16)?;
        for (best, x) in best.iter_mut().zip(&rows) {
            let z = e.dot(&w, x);
            if !z.is_nan() && best.is_none_or(|b| z > b.0) {
                *best = Some((z, id));
            }
        }
    }
    m.put_u32s(a.out, &best.iter().map(|b| b.map_or(first, |b| b.1)).collect::<Vec<_>>())
}

/// What the draft layer asks of these launches. (The others are in [`super::tests`].)
#[cfg(test)]
mod tests {
    use super::super::Mem;
    use super::*;
    use crate::backend::{Dev, SpkWeight};
    use crate::numerics::{bf16_slice_to_f32, f32_bytes, f32_slice, f32_to_bf16_bytes};

    fn put(m: &mut Mem, bytes: &[u8]) -> Dev {
        let at = m.alloc(bytes.len().max(8) as u64);
        m.write(at, bytes).unwrap();
        at
    }

    fn put_u32s(m: &mut Mem, v: &[u32]) -> Dev {
        put(m, &v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())
    }

    fn put_rows(m: &mut Mem, v: &[f32], e: Elem) -> Dev {
        put(m, &if e == Elem::F32 { f32_bytes(v) } else { f32_to_bf16_bytes(v) })
    }

    fn bytes(m: &Mem, at: Dev, n: usize) -> Vec<u8> {
        let mut b = vec![0; n];
        m.read_into(at, &mut b).unwrap();
        b
    }

    fn rows(m: &Mem, at: Dev, n: usize, e: Elem) -> Vec<f32> {
        match e {
            Elem::F32 => f32_slice(&bytes(m, at, 4 * n)),
            Elem::Bf16 => bf16_slice_to_f32(&bytes(m, at, 2 * n)),
        }
    }

    /// The drafts of the rows `x` by a head of rows of `d`, out of the tokens `ids` or of all.
    fn drafts(head: &[f32], d: usize, ids: Option<&[u32]>, x: &[f32], e: Elem) -> Result<Vec<u32>, String> {
        let mut m = Mem::default();
        let (n, count) = ((head.len() / d) as u32, (x.len() / d) as u32);
        let head = SpkWeight {
            dev: put(&mut m, &f32_to_bf16_bytes(head)),
            bytes: 2 * head.len() as u64,
            format: Elem::Bf16 as u32,
            n,
            k: d as u32,
            ..Default::default()
        };
        let list = ids.map_or(0, |ids| put_u32s(&mut m, ids));
        let (x, out) = (put_rows(&mut m, x, e), m.alloc(4 * count as u64));
        let a = SpkDraftHeadArgs { head, ids: list, x, out, rows: count, count: ids.map_or(0, |i| i.len() as u32), elem: e as u32, reserved: 0 };
        draft_head(&mut m, &a).map_err(|e| e.to_string())?;
        Ok(bytes(&m, out, 4 * count as usize).chunks(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect())
    }

    #[test]
    fn a_draft_is_the_best_of_the_tokens_it_may_be() {
        // Rows 0 to 5 of a head: what the first element says, and what the second does.
        let head = [5.0, 0.0, 1.0, 1.0, 2.0, 0.0, 0.0, 3.0, 1.0, 1.0, 0.0, 9.0];
        let x = [1.0, 0.0, 0.0, 1.0, -1.0, -1.0];
        for e in [Elem::F32, Elem::Bf16] {
            assert_eq!(drafts(&head, 2, None, &x, e).unwrap(), [0, 5, 1]);
            // Without 0 and 5. For the last row 1, 2 and 4 are equal: the one the list has first.
            assert_eq!(drafts(&head, 2, Some(&[4, 3, 2, 1]), &x, e).unwrap(), [2, 3, 4]);
            assert_eq!(drafts(&head, 2, Some(&[1, 2, 3, 4]), &x, e).unwrap(), [2, 3, 1]);
        }
    }

    /// Nothing the draft layer computes is a fault: a draft is always a token of the list.
    #[test]
    fn a_draft_is_a_token_whatever_the_rows_hold() {
        let (nan, inf) = (f32::NAN, f32::INFINITY);
        let of = |scores: &[f32], ids: &[u32]| drafts(scores, 1, Some(ids), &[1.0], Elem::F32).unwrap()[0];
        assert_eq!(of(&[nan, 1.0, nan, 2.0], &[0, 1, 2, 3]), 3);
        // Less than any number is still more than none.
        assert_eq!(of(&[nan, -inf, nan], &[0, 1, 2]), 1);
        assert_eq!(of(&[nan, nan, nan], &[2, 0, 1]), 2);
        assert_eq!(of(&[1.0, inf, inf], &[0, 2, 1]), 2);
    }

    /// As many tokens as the released draft list of NemoChonk has, spread over Qwen4's vocabulary.
    #[test]
    fn a_list_of_44_800_tokens() {
        let (vocab, d) = (248_320u32, 2);
        let score = |i: u32, salt: u32| (i.wrapping_mul(2_654_435_761).wrapping_add(salt) >> 20) as f32 / 256.0 - 8.0;
        let head: Vec<f32> = (0..vocab).flat_map(|i| [score(i, 0), score(i, 1 << 27)]).collect();
        let ids: Vec<u32> = (0..44_800).map(|i| (i * 5 + 3) % vocab).collect();
        let x = [1.0, 0.0, 0.0, -1.0, 0.5, 0.25];
        // The products are exact, in either format, and so is their order.
        let head_rows = bf16_slice_to_f32(&f32_to_bf16_bytes(&head));
        let of = |id: u32, x: &[f32]| (0..d).map(|j| head_rows[id as usize * d + j] as f64 * x[j] as f64).sum::<f64>();
        let want: Vec<u32> = x.chunks(d).map(|x| ids.iter().copied().reduce(|a, b| if of(b, x) > of(a, x) { b } else { a }).unwrap()).collect();
        for e in [Elem::F32, Elem::Bf16] {
            assert_eq!(drafts(&head, d, Some(&ids), &x, e).unwrap(), want);
        }
        let whole = drafts(&head, d, None, &x, Elem::F32).unwrap();
        assert!(whole.iter().any(|id| !ids.contains(id)), "a list that leaves nothing out tests nothing");
    }

    #[test]
    fn what_is_no_draft_head_is_refused() {
        let head = [1.0, 2.0, 3.0];
        let said = |ids: &[u32]| drafts(&head, 1, Some(ids), &[1.0], Elem::F32).unwrap_err();
        assert!(said(&[0, 3]).contains("token 3 of a draft head, in a vocabulary of 3"), "{}", said(&[0, 3]));
        assert!(said(&[]).contains("a draft head of no tokens"), "{}", said(&[]));
        let mut m = Mem::default();
        let head = SpkWeight { bytes: 8, format: TensorFormat::Int4G32T16 as u32, n: 2, k: 2, ..Default::default() };
        let a = SpkDraftHeadArgs { head, elem: Elem::F32 as u32, ..Default::default() };
        let why = draft_head(&mut m, &a).unwrap_err().to_string();
        assert!(why.contains("a draft reads a head in RAW_BF16, not 8 bytes of format 16 as [2, 2]"), "{why}");
    }

    /// The row a step commits to, taken out of the rows a launch before left, in their own format.
    #[test]
    fn a_gather_takes_rows_as_they_are() {
        for e in [Elem::F32, Elem::Bf16] {
            let mut m = Mem::default();
            let table = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
            let dev = put_rows(&mut m, &table, e);
            let table = SpkWeight { dev, bytes: 6 * e.bytes(), format: e as u32, n: 3, k: 2, ..Default::default() };
            let (ids, streams) = (put_u32s(&mut m, &[2, 0]), m.alloc(64));
            embed(&mut m, &SpkEmbedStreamsArgs { table, ids, streams, rows: 2, branches: 1, elem: e as u32, ..Default::default() }).unwrap();
            assert_eq!(rows(&m, streams, 4, e), [5.0, 6.0, 1.0, 2.0]);
        }
    }

    /// The embedding's half of the draft layer's first streams goes into every stream alike.
    #[test]
    fn an_update_without_gains_is_added_as_it_is() {
        for e in [Elem::F32, Elem::Bf16] {
            let mut m = Mem::default();
            let (streams, update) = (put_rows(&mut m, &[1.0, 2.0, 3.0, 4.0], e), put_rows(&mut m, &[10.0, 20.0], e));
            let a = SpkStreamMixArgs { streams, update, rows: 1, branches: 2, d_model: 2, ops: SPK_V3_MIX_WRITE, elem: e as u32, ..Default::default() };
            mix(&mut m, &a).unwrap();
            assert_eq!(rows(&m, streams, 4, e), [11.0, 22.0, 13.0, 24.0]);
        }
    }
}
