//! Where a slot keeps the K and V of each layer.
//!
//! In the rows of its arena, one for every position it has room for: all layers side by side, and the
//! drafter's behind them. But a layer with a window never looks further back than that, and only 13 of
//! Muse-Glimmer's 52 layers, and none of its drafter's, have no window. So [`DenseArch::with_kv_ring`] leaves
//! those 13 in the arena and gives the others a ring, which is as long as a window and a pass, whatever the
//! slot has room for:
//!
//! ```text
//! arena   [capacity, the layers without a window]                 position p: row p
//! ring    [rows, the layers with a window ‖ the drafter's]        position p: row p mod rows
//! ```
//!
//! The launches that read and write a ring are K15's and K16's with one argument more (`SpkInRing`), and
//! what they compute is the same.
//!
//! **What a ring costs.** To the engine it is recurrent state, in a ring of one entry: a row stands where its
//! position says, so that a step whose drafts are not kept has nothing to put back. An arena can be cut back
//! to any position. A ring has only its last rows, so a prefix resumes where a copy of it was kept, on the
//! grid of 64 tokens, as the hybrids' do. The copy that K19 `keep_ring` makes after a pass serves every
//! position of the pass: from there on, new rows take the places of those that came after it.
use sparkplug_core::backend::gqa_kv_row_bytes;
use sparkplug_core::error::ArchError;

use super::{DenseArch, DenseDims};
use crate::dflash::{KvSpan, Model};

/// Where the K and V of one layer stand.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Place {
    /// How long the ring is that they stand in; 0: they stand in the arena.
    pub ring_rows: u32,
    /// Which layer of a row they are, and how many of the model's layers such a row is long.
    pub layer: u32,
    pub layers: u32,
}

impl DenseDims {
    fn in_ring(&self, layer: u32) -> bool {
        self.kv_ring != 0 && self.window(layer).is_some()
    }

    fn window(&self, layer: u32) -> Option<u32> {
        self.block.as_ref().and_then(|b| b.windows[layer as usize])
    }

    /// How many of the model's layers a row of the arena is long, and a row of the ring. Where the drafter's
    /// K and V stand behind the model's, that is more than there are.
    fn row_layers(&self) -> [u32; 2] {
        let windowed = (0..self.layers).filter(|l| self.in_ring(*l)).count() as u32;
        let mut rows = [self.layers - windowed, windowed];
        if let Some(d) = &self.drafter {
            rows[(self.kv_ring != 0) as usize] = d.kv.model_layers;
        }
        rows
    }

    pub(super) fn place(&self, layer: u32) -> Place {
        let ring = self.in_ring(layer);
        let before = (0..layer).filter(|l| self.in_ring(*l) == ring).count() as u32;
        Place { ring_rows: if ring { self.kv_ring } else { 0 }, layer: before, layers: self.row_layers()[ring as usize] }
    }

    /// How many layers of this model a row of the KV arena is long.
    pub fn kv_layers(&self) -> u32 {
        self.row_layers()[0]
    }

    /// Bytes of one position of the KV arena: K and V of every layer that stands there, BF16.
    pub fn kv_row_bytes(&self) -> u32 {
        gqa_kv_row_bytes(self.kv_layers(), self.kv_heads, self.head_dim)
    }

    /// Bytes of a slot's ring of KV rows; 0 without one.
    pub fn kv_ring_bytes(&self) -> u64 {
        self.kv_ring as u64 * gqa_kv_row_bytes(self.row_layers()[1], self.kv_heads, self.head_dim) as u64
    }

    /// The rows that a ring needs for launches of `rows` rows: they and what the first of them looks back to.
    /// A longer launch has put its own over some of those before, so this holds for the longest there is.
    pub fn kv_ring_rows(&self, rows: u32) -> u32 {
        let own = (0..self.layers).filter_map(|l| self.window(l));
        let drafters = self.drafter.iter().flat_map(|d| d.windows.iter().copied().flatten());
        rows.saturating_add(own.chain(drafters).max().unwrap_or(1) - 1)
    }
}

impl DenseArch {
    /// Has every slot keep the K and V of the layers with a window in a ring of `rows` rows, the drafter's
    /// too. Passes and windows then have at most as many rows as [`DenseDims::kv_ring_rows`] says fit.
    pub fn with_kv_ring(mut self, rows: u32) -> Result<DenseArch, ArchError> {
        let d = &mut self.dims;
        let refuse = |why: String| Err(ArchError::Unsupported(format!("a ring of KV rows: {why}")));
        let windowed = (0..d.layers).filter(|l| d.window(*l).is_some()).count() as u32;
        if windowed == 0 {
            return refuse("no layer of this model has a window".into());
        }
        if windowed == d.layers {
            return refuse("every layer of this model has a window, and nothing would be left for the arena".into());
        }
        if let Some(j) = d.drafter.as_ref().and_then(|d| d.windows.iter().position(Option::is_none)) {
            return refuse(format!("layer {j} of the drafter has no window"));
        }
        if rows < d.kv_ring_rows(1) {
            return refuse(format!("{rows} rows, and a row looks back over {}", d.kv_ring_rows(1)));
        }
        let model = Model { layers: windowed, ..d.model() };
        if let Some(drafter) = &mut d.drafter {
            drafter.kv = KvSpan::of(drafter, model)?;
        }
        d.kv_ring = rows;
        Ok(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dflash::tests::released as drafter;
    use serde_json::{json, Value};
    use sparkplug_core::ids::ArchId;

    /// Muse-Glimmer-1.5-30B's, with the released drafter or without.
    fn released(drafter: Value) -> DenseArch {
        let windows: Vec<Value> = (0..52).map(|l| if l % 4 == 3 { Value::Null } else { json!(2048) }).collect();
        let block = json!({
            "kind": "muse_glimmer", "post_norm_eps": 1e-8, "q_scale": 3.87, "layer_windows": windows,
            "layer_rotary": (0..52).map(|l| l % 4 != 3).collect::<Vec<_>>(), "logit_multiplier": 0.19612, "logit_softcap": 20.0,
        });
        let params = json!({
            "sparkplug_arch": "dense_gqa", "dim": 6656, "n_layers": 52, "head_dim": 128, "hidden_dim": 19968, "n_heads": 32, "n_kv_heads": 2,
            "norm_eps": 1e-5, "vocab_size": 202_048, "rope_theta": 500_000.0, "max_position_embeddings": 1_048_576, "tied_embeddings": false,
            "block": block, "drafter": drafter, "bos_token_id": 200_000, "eos_token_ids": [200_001, 200_008],
        });
        let dims = DenseDims::from_params(params.to_string().as_bytes()).unwrap();
        DenseArch::new(ArchId::DENSE_GQA, dims, false, true)
    }

    /// What a slot of so many tokens takes: its arena and its ring.
    fn slot(a: &DenseArch, tokens: u64) -> u64 {
        use sparkplug_core::arch::ModelArch;
        let g = a.state_geometry();
        assert_eq!((g.kv_layers, g.index_key_bytes, g.checkpoint_grid, g.ring_entries), (1, 0, 64, 1));
        tokens * g.kv_row_bytes as u64 + g.recurrent_bytes
    }

    /// Passes of 1,024 rows: a slot of 131,072 tokens takes 1.87 GB and not 6.98, and with the drafter 1.93
    /// and not 9.66.
    #[test]
    fn a_ring_takes_most_of_a_slot_away() {
        for (drafter, arena, ring_row) in [(Value::Null, 53_248, 39_936), (drafter(), 73_728, 61_440)] {
            let flat = released(drafter);
            assert_eq!((flat.dims.kv_row_bytes(), flat.dims.kv_ring_bytes()), (arena, 0));
            let rows = flat.dims.kv_ring_rows(1024);
            assert_eq!(rows, 3071);
            let ring = flat.clone().with_kv_ring(3072).unwrap();
            assert_eq!((ring.dims.kv_row_bytes(), ring.dims.kv_ring_bytes()), (13_312, 3072 * ring_row));
            assert_eq!(slot(&flat, 131_072), 131_072 * arena as u64);
            assert_eq!(slot(&ring, 131_072), 131_072 * 13_312 + 3072 * ring_row);
        }
    }

    /// Every layer has a place of its own in the one or the other, and the drafter's are behind the ring's.
    #[test]
    fn each_layer_has_its_place() {
        let flat = released(drafter());
        assert_eq!(flat.dims.place(51), Place { ring_rows: 0, layer: 51, layers: 72 });
        let d = flat.with_kv_ring(4096).unwrap().dims;
        let places: Vec<Place> = (0..52).map(|l| d.place(l)).collect();
        for (l, p) in places.iter().enumerate() {
            let l = l as u32;
            let global = l % 4 == 3;
            assert_eq!(*p, if global { Place { ring_rows: 0, layer: l / 4, layers: 13 } } else { Place { ring_rows: 4096, layer: l - l / 4, layers: 60 } });
        }
        // 39 layers of 1,024 bytes, 1,024 of nothing, and the drafter's 5 of 4,096.
        assert_eq!(d.drafter.unwrap().kv, KvSpan { row_bytes: 61_440, model_layers: 60, layers: 15, first: 10 });
    }

    #[test]
    fn a_ring_that_cannot_be_is_refused() {
        let refused = |a: DenseArch, rows| a.with_kv_ring(rows).unwrap_err().to_string();
        assert!(refused(released(Value::Null), 2047).contains("2047 rows, and a row looks back over 2048"));
        assert!(released(Value::Null).with_kv_ring(2048).is_ok());
        let edited = |edit: fn(&mut DenseDims)| {
            let mut a = released(drafter());
            edit(&mut a.dims);
            a
        };
        assert!(refused(edited(|d| d.block = None), 4096).contains("no layer of this model has a window"));
        assert!(refused(edited(|d| d.block.as_mut().unwrap().windows.fill(Some(8))), 4096).contains("nothing would be left for the arena"));
        assert!(refused(edited(|d| d.drafter.as_mut().unwrap().windows[3] = None), 4096).contains("layer 3 of the drafter has no window"));
        assert!(refused(edited(|d| d.drafter.as_mut().unwrap().windows[3] = Some(4097)), 4096).contains("a row looks back over 4097"));
        // The parameters may name a window of any length. No ring is longer than this one, and no pass fits it.
        let longest = edited(|d| d.block.as_mut().unwrap().windows[0] = Some(u32::MAX));
        assert!(refused(longest.clone(), 4096).contains("a row looks back over 4294967295"));
        assert_eq!(longest.dims.kv_ring_rows(1024), u32::MAX);
    }
}
