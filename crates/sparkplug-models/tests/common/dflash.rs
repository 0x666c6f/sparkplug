//! Meta's DFlash-2 drafter as a scalar program, beside [`crate::common::muse`]: what the drafter's launches have to
//! compute, bit for bit.
//!
//! One position at a time, with lists for a cache and lists for the rows of a block. The arithmetic is that
//! of the model it drafts for: with rows in BF16 the program's, without rounding the reference code's own.
#![allow(dead_code)]

use std::path::Path;

use serde_json::Value;
use sparkplug_core::ids::TokenId;
use sparkplug_core::numerics::{bf16_slice_to_f32, f32_slice, f32_to_bf16_bytes, silu};
use sparkplug_core::weights::{MetaKind, TensorRole as R, WeightStore};
use sparkplug_format::convert::safetensors::Checkpoint;

use crate::common::muse::{Cache, Matrix, Muse};

pub struct Dflash {
    q_heads: usize,
    kv_heads: usize,
    head_dim: usize,
    eps: f32,
    taps: Vec<usize>,
    mask: TokenId,
    conv_taps: usize,
    /// Columns that share a weight of a row's own kernel.
    columns: usize,
    rank: usize,
    top_k: usize,
    fuse: Matrix,
    /// Of the context, and before the head.
    norms: [Vec<f32>; 2],
    layers: Vec<Layer>,
    hidden: Matrix,
    before: Vec<f32>,
    after: Vec<f32>,
}

struct Layer {
    /// The positions that a row attends back to, its own included.
    window: Option<usize>,
    /// Before the attention, before the MLP; and the convolutions around the one and the other.
    norms: [Vec<f32>; 2],
    convs: [Conv; 2],
    q: Matrix,
    k: Matrix,
    v: Matrix,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    o: Matrix,
    gate: Matrix,
    up: Matrix,
    down: Matrix,
}

/// The convolutions before and after a sublayer: each has kernels that all rows share, and a row's own.
struct Conv {
    /// `[2, taps, d]`.
    base: Vec<f32>,
    /// From a row to its `[2, taps, groups]`.
    kernels: Matrix,
}

/// What the drafter keeps of a text: by layer, K and V of every position.
#[derive(Clone, Default)]
pub struct Context(Vec<Vec<[Vec<f32>; 2]>>);

impl Context {
    /// That of the first `n` positions.
    pub fn first(&self, n: usize) -> Context {
        Context(self.0.iter().map(|layer| layer[..n].to_vec()).collect())
    }
}

/// A block as the drafter leaves it.
pub struct Block {
    pub drafts: Vec<TokenId>,
    /// By draft: the row it was made from, and the head's product with it.
    pub rows: Vec<Vec<f32>>,
    pub scores: Vec<Vec<f32>>,
    /// By draft: how far the best candidate was before the next.
    pub leads: Vec<f32>,
}

impl Dflash {
    /// The drafter of a checkpoint in BF16, under the names and with the parameters of the release.
    pub fn of_checkpoint(dir: &Path) -> Dflash {
        let ck = Checkpoint::open(dir).unwrap();
        let c: Value = serde_json::from_slice(&ck.file("config.json").unwrap()).unwrap();
        let own = &c["dflash_config"];
        let (int, of) = (|key: &str| c[key].as_u64().unwrap() as usize, |key: &str| own[key].as_u64().unwrap() as usize);
        let (d, q_heads, kv_heads, head_dim, rank) =
            (int("hidden_size"), int("num_attention_heads"), int("num_key_value_heads"), int("head_dim"), of("selector_rank"));
        let taps: Vec<usize> = own["target_layer_ids"].as_array().unwrap().iter().map(|t| t.as_u64().unwrap() as usize).collect();
        let read = |name: &str| ck.read_f32(name).unwrap();
        let layer = |j: usize| {
            let weight = |name: &str| read(&format!("layers.{j}.{name}.weight"));
            let matrix = |name: &str, k: usize| Matrix::whole(k, weight(name));
            let conv = |name: &str| Conv { base: read(&format!("layers.{j}.{name}.base_kernel")), kernels: matrix(&format!("{name}.kernel_projection"), d) };
            Layer {
                window: (c["layer_types"][j] == "sliding_attention").then(|| int("sliding_window")),
                norms: ["input_layernorm", "post_attention_layernorm"].map(weight),
                convs: ["attention_conv", "mlp_conv"].map(conv),
                q: matrix("self_attn.q_proj", d),
                k: matrix("self_attn.k_proj", d),
                v: matrix("self_attn.v_proj", d),
                q_norm: weight("self_attn.q_norm"),
                k_norm: weight("self_attn.k_norm"),
                o: matrix("self_attn.o_proj", q_heads * head_dim),
                gate: matrix("mlp.gate_proj", d),
                up: matrix("mlp.up_proj", d),
                down: matrix("mlp.down_proj", int("intermediate_size")),
            }
        };
        Dflash {
            q_heads,
            kv_heads,
            head_dim,
            eps: c["rms_norm_eps"].as_f64().unwrap() as f32,
            mask: of("mask_token_id") as TokenId,
            conv_taps: of("conv_kernel_size"),
            columns: of("conv_group_size"),
            rank,
            top_k: of("selector_top_k"),
            fuse: Matrix::whole(taps.len() * d, read("fc.weight")),
            taps,
            norms: ["hidden_norm.weight", "norm.weight"].map(read),
            layers: (0..int("num_hidden_layers")).map(layer).collect(),
            hidden: Matrix::whole(d, read("candidate_selector.hidden_projection.weight")),
            before: read("candidate_selector.predecessor_codebook"),
            after: read("candidate_selector.successor_codebook"),
        }
    }

    /// The drafter of an artifact. For those without a checkpoint.
    pub fn of_artifact(store: &dyn WeightStore) -> Dflash {
        let c: Value = serde_json::from_slice(store.metadata(MetaKind::Params).unwrap()).unwrap();
        let (d, first, c) = (c["dim"].as_u64().unwrap() as usize, c["n_layers"].as_u64().unwrap() as usize, &c["drafter"]);
        let int = |key: &str| c[key].as_u64().unwrap() as usize;
        let (q_heads, kv_heads, head_dim, conv_taps) = (int("n_heads"), int("n_kv_heads"), int("head_dim"), int("conv_taps"));
        let table = |role: R, l: Option<u16>| bf16_slice_to_f32(store.tensor(role, l).unwrap().host);
        let halves = |mut v: Vec<f32>| {
            let after = v.split_off(v.len() / 2);
            [v, after]
        };
        let layer = |j: usize| {
            let at = Some((first + j) as u16);
            let matrix = |role: R| Matrix::of_artifact(store, role, at);
            let (qkv, q, kv) = (matrix(R::DflashQkv), q_heads * head_dim, kv_heads * head_dim);
            let kernels = halves(table(R::DflashConvProj, at)).map(|w| Matrix::whole(d, w));
            let [q_norm, k_norm] = halves(f32_slice(store.tensor(R::DflashQkNorm, at).unwrap().host).to_vec());
            let mut base = halves(table(R::DflashConvBase, at)).into_iter();
            Layer {
                window: c["layer_windows"][j].as_u64().map(|w| w as usize),
                norms: halves(table(R::DflashLayerNorms, at)),
                convs: kernels.map(|kernels| Conv { base: base.next().unwrap(), kernels }),
                q: qkv.rows(0, q),
                k: qkv.rows(q, kv),
                v: qkv.rows(q + kv, kv),
                q_norm,
                k_norm,
                o: matrix(R::DflashOproj),
                gate: matrix(R::DflashW1),
                up: matrix(R::DflashW3),
                down: matrix(R::DflashW2),
            }
        };
        Dflash {
            q_heads,
            kv_heads,
            head_dim,
            eps: c["norm_eps"].as_f64().unwrap() as f32,
            taps: c["target_layers"].as_array().unwrap().iter().map(|t| t.as_u64().unwrap() as usize).collect(),
            mask: int("mask_token_id") as TokenId,
            conv_taps,
            columns: d / int("conv_groups"),
            rank: c["selector"]["rank"].as_u64().unwrap() as usize,
            top_k: c["selector"]["top_k"].as_u64().unwrap() as usize,
            fuse: Matrix::of_artifact(store, R::DflashTapProj, None),
            norms: halves(table(R::DflashNorms, None)),
            layers: (0..int("n_layers")).map(layer).collect(),
            hidden: Matrix::whole(d, table(R::DflashSelHidden, None)),
            before: table(R::DflashSelBefore, None),
            after: table(R::DflashSelAfter, None),
        }
    }

    /// Takes in one more position of a text, by the outputs that the layers of the model `m` had for it.
    pub fn read(&self, m: &Muse, context: &mut Context, outputs: &[Vec<f32>]) {
        context.0.resize(self.layers.len(), vec![]);
        let taps: Vec<f32> = self.taps.iter().flat_map(|&l| outputs[l].iter().copied()).collect();
        let c = m.normed(&m.kept(m.apply(&self.fuse, &taps)), self.eps, &self.norms[0]);
        for (layer, seen) in self.layers.iter().zip(&mut context.0) {
            let position = seen.len();
            seen.push(self.kv(m, layer, &c, position));
        }
    }

    /// The model's scores after each of `tokens`, what it keeps of them, and what the drafter does.
    pub fn read_all(&self, m: &Muse, tokens: &[TokenId]) -> (Vec<Vec<f32>>, Cache, Context) {
        let (mut cache, mut context) = (Cache::default(), Context::default());
        let mut read = |&token: &TokenId| {
            let outputs = m.outputs(&mut cache, token);
            self.read(m, &mut context, &outputs);
            m.scores(outputs.last().unwrap())
        };
        let scores = tokens.iter().map(&mut read).collect();
        (scores, cache, context)
    }

    /// `n` drafts for the positions after that of `last`, the token that follows the text of `context`.
    pub fn draft(&self, m: &Muse, context: &Context, last: TokenId, n: usize) -> Block {
        let start = context.0[0].len();
        let mut h: Vec<Vec<f32>> = (0..=n).map(|r| m.embedding(if r == 0 { last } else { self.mask })).collect();
        for (layer, seen) in self.layers.iter().zip(&context.0) {
            let (x, own) = self.enter(m, layer, 0, &h);
            let mut seen = seen.clone();
            seen.extend(x.iter().enumerate().map(|(r, x)| self.kv(m, layer, x, start + r)));
            let attend = |(r, x): (usize, &Vec<f32>)| {
                let q = self.heads(m, &layer.q, x, &layer.q_norm, start + r);
                // Back to the edge of its window, and ahead to the end of the block.
                let first = layer.window.map_or(0, |w| (start + r + 1).saturating_sub(w));
                m.kept(m.apply(&layer.o, &m.attend(&q, &seen[first..], self.q_heads / self.kv_heads)))
            };
            let a: Vec<Vec<f32>> = x.iter().enumerate().map(attend).collect();
            h = self.convolve(m, &a, &own, &layer.convs[0].base[h[0].len() * self.conv_taps..], Some(&h));

            let (x, own) = self.enter(m, layer, 1, &h);
            let mlp = |x: &Vec<f32>| {
                let gate = m.kept(m.apply(&layer.gate, x));
                m.kept(m.apply(&layer.down, &m.kept(gate.iter().zip(m.apply(&layer.up, x)).map(|(g, up)| silu(*g) * up).collect())))
            };
            let y: Vec<Vec<f32>> = x.iter().map(mlp).collect();
            h = self.convolve(m, &y, &own, &layer.convs[1].base[h[0].len() * self.conv_taps..], Some(&h));
        }
        let rows: Vec<Vec<f32>> = h[1..].iter().map(|h| m.normed(h, self.eps, &self.norms[1])).collect();
        let scores: Vec<Vec<f32>> = rows.iter().map(|x| m.products(x)).collect();
        let (mut drafts, mut leads) = (vec![last], vec![]);
        for (x, scores) in rows.iter().zip(&scores) {
            let (token, lead) = self.select(&m.kept(m.apply(&self.hidden, x)), scores, drafts[drafts.len() - 1]);
            drafts.push(token);
            leads.push(lead);
        }
        Block { drafts: drafts.split_off(1), rows, scores, leads }
    }

    /// Of the tokens with the largest scores, the one that goes best after `before`, and by how much.
    fn select(&self, hidden: &[f32], scores: &[f32], before: TokenId) -> (TokenId, f32) {
        let mut best: Vec<usize> = (0..scores.len()).collect();
        best.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
        best.truncate(self.top_k);
        let row = |table: &'_ [f32], t: usize| table[t * self.rank..][..self.rank].to_vec();
        let before = row(&self.before, before as usize);
        let total = |t: usize| scores[t] + before.iter().zip(hidden).zip(row(&self.after, t)).fold(0.0, |sum, ((b, h), a)| sum + b * h * a);
        let mut of: Vec<(f32, usize)> = best.into_iter().map(|t| (total(t), t)).collect();
        of.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        (of[0].1 as TokenId, of.get(1).map_or(f32::INFINITY, |next| of[0].0 - next.0))
    }

    /// K and V of a row, of the text or of a block.
    fn kv(&self, m: &Muse, layer: &Layer, x: &[f32], position: usize) -> [Vec<f32>; 2] {
        [self.heads(m, &layer.k, x, &layer.k_norm, position), m.kept(m.apply(&layer.v, x))]
    }

    /// Heads over their RMS, each times `weight`, and turned. The norm is not rounded: the kernel does both.
    fn heads(&self, m: &Muse, w: &Matrix, x: &[f32], weight: &[f32], position: usize) -> Vec<f32> {
        let turned = |head: &[f32]| m.turn(&m.unit(head, self.eps, 1.0).iter().zip(weight).map(|(x, w)| x * w).collect::<Vec<_>>(), position);
        m.kept(m.kept(m.apply(w, x)).chunks(self.head_dim).flat_map(turned).collect())
    }

    /// What a sublayer reads of the rows `h`: normalised, and through the first of its convolutions. And the
    /// kernels that the rows have for the second.
    fn enter(&self, m: &Muse, layer: &Layer, half: usize, h: &[Vec<f32>]) -> (Vec<Vec<f32>>, Vec<Vec<f32>>) {
        let conv = &layer.convs[half];
        let x: Vec<Vec<f32>> = h.iter().map(|h| m.normed(h, self.eps, &layer.norms[half])).collect();
        let mut before: Vec<Vec<f32>> = x.iter().map(|x| m.kept(m.apply(&conv.kernels, x))).collect();
        let after = before.iter_mut().map(|own| own.split_off(own.len() / 2)).collect();
        (self.convolve(m, &x, &before, &conv.base, None), after)
    }

    /// Of row `r`, the sum over the rows `r − t` of the block, with the shared kernel's weight for the column
    /// and the row's own for the group it is in, and `add`.
    fn convolve(&self, m: &Muse, x: &[Vec<f32>], own: &[Vec<f32>], base: &[f32], add: Option<&[Vec<f32>]>) -> Vec<Vec<f32>> {
        let (d, groups) = (x[0].len(), x[0].len() / self.columns);
        let element = |r: usize, i: usize| {
            let mut y = 0.0;
            for t in 0..self.conv_taps.min(r + 1) {
                y += base[t * d + i] * x[r - t][i];
                y += own[r][t * groups + i / self.columns] * x[r - t][i];
            }
            y + add.map_or(0.0, |add| add[r][i])
        };
        (0..x.len()).map(|r| m.kept((0..d).map(|i| element(r, i)).collect())).collect()
    }
}

/// The KV rows of the first `n` positions as a slot holds them: the model's, and the drafter's at the end of
/// each. Between them are zeros, if the layers of one are not as large as those of the other.
pub fn kv_rows(cache: &Cache, context: &Context, n: usize, row_bytes: usize) -> Vec<u8> {
    let row = |p: usize| {
        let (mut row, own) = (cache.row(p), context.0.iter().flat_map(|layer| layer[p].iter().flat_map(|x| f32_to_bf16_bytes(x))).collect::<Vec<u8>>());
        assert!(row.len() + own.len() <= row_bytes, "{} and {} bytes in rows of {row_bytes}", row.len(), own.len());
        row.resize(row_bytes - own.len(), 0);
        row.extend(own);
        row
    };
    (0..n).flat_map(row).collect()
}
