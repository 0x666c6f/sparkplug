//! Muse-Glimmer's text model as a scalar program: what the dense program has to compute, bit for bit.
//!
//! One token at a time, with lists for a cache. There is no backend here, no pass, no window of drafts
//! and no slot, so what the program makes of those shows as a difference. What the two share is the
//! definition of the arithmetic (CUDA_KERNELS.md): with [`Elem::Bf16`] a vector that is kept between two
//! formulas is rounded to BF16, sums are taken in FP32 in the order of the elements, and a matrix is
//! applied by groups of 32 columns, or by whole rows if it is one of Meta's INT4 release.
//!
//! With [`Elem::F32`] nothing is rounded on the way and sums are taken in FP64: the same lines are then
//! the model itself, for a comparison with transformers' own.
use std::path::Path;

use serde_json::Value;
use sparkplug_core::backend_v3::Elem;
use sparkplug_core::ids::{RecipeId, TokenId};
use sparkplug_core::layouts::{int4_decode, packed_int4};
use sparkplug_core::numerics::{bf16_slice_to_f32, f32_to_bf16_bytes, round_bf16, sigmoid, silu};
use sparkplug_core::weights::{MetaKind, TensorFormat, TensorRole as R, WeightStore};
use sparkplug_format::convert::safetensors::Checkpoint;

pub struct Muse {
    rows: Elem,
    q_heads: usize,
    kv_heads: usize,
    head_dim: usize,
    eps: f32,
    post_eps: f32,
    q_scale: f32,
    multiplier: f32,
    softcap: f32,
    frequencies: Vec<f32>,
    /// The rows of the table, for a drafter, and each over its RMS.
    table: Vec<f32>,
    embed: Vec<f32>,
    layers: Vec<Layer>,
    norm: Vec<f32>,
    head: Matrix,
}

struct Layer {
    /// The positions a query attends to, its own included; `None` is all of them.
    window: Option<usize>,
    rotary: bool,
    /// Before and after the attention, before and after the MLP.
    norms: [Vec<f32>; 4],
    q: Matrix,
    k: Matrix,
    v: Matrix,
    attn_gate: Matrix,
    o: Matrix,
    gate: Matrix,
    up: Matrix,
    down: Matrix,
}

/// Rows of `k` weights, each `group` of them with a factor and a sum of its own.
pub struct Matrix {
    k: usize,
    group: usize,
    w: Vec<f32>,
    scale: Vec<f32>,
}

/// How the program applies the matrices of a checkpoint.
#[derive(Clone, Copy, PartialEq)]
enum Sums {
    /// Quantized by the engine: by groups of 32 columns.
    Groups,
    /// Quantized by Meta: by whole rows.
    Rows,
}

impl Matrix {
    fn plain(k: usize, w: Vec<f32>, sums: Sums) -> Matrix {
        let group = if sums == Sums::Rows { k } else { 32 };
        Matrix { k, group, scale: vec![1.0; w.len() / group], w }
    }

    /// Rows of `k` weights that a kernel sums up without groups.
    pub fn whole(k: usize, w: Vec<f32>) -> Matrix {
        Matrix::plain(k, w, Sums::Rows)
    }

    /// Rows `[first, first + n)`.
    pub fn rows(&self, first: usize, n: usize) -> Matrix {
        let of = |v: &[f32], width: usize| v[first * width..(first + n) * width].to_vec();
        Matrix { k: self.k, group: self.group, w: of(&self.w, self.k), scale: of(&self.scale, self.k / self.group) }
    }

    /// The matrix of an artifact, in either of the formats that the program applies.
    pub fn of_artifact(store: &dyn WeightStore, role: R, l: Option<u16>) -> Matrix {
        let t = store.tensor(role, l).unwrap();
        let (n, k) = (t.desc.dims()[0] as usize, t.desc.dims()[1] as usize);
        match t.desc.format().unwrap() {
            TensorFormat::PackedInt4G256 => Matrix::whole(k, packed_int4::decode(t.host, n, k)),
            TensorFormat::Int4G32T16 => {
                let m = int4_decode(t.host, n, k);
                Matrix { k: m.k, group: 32, w: m.q, scale: m.scale }
            }
            other => panic!("{role:?}: {other:?}"),
        }
    }
}

/// What the model keeps of a text: by layer, K and V of every position.
#[derive(Clone, Default)]
pub struct Cache(Vec<Vec<[Vec<f32>; 2]>>);

impl Cache {
    /// The KV rows of the first `n` positions as a slot holds them: BF16, by position, then by layer.
    pub fn rows(&self, n: usize) -> Vec<u8> {
        (0..n).flat_map(|p| self.row(p)).collect()
    }

    /// That of position `p`.
    pub fn row(&self, p: usize) -> Vec<u8> {
        self.0.iter().flat_map(|layer| layer[p].iter().flat_map(|x| f32_to_bf16_bytes(x))).collect()
    }
}

impl Muse {
    /// The model of a checkpoint in BF16, under the names and with the parameters of the release.
    pub fn of_checkpoint(dir: &Path, rows: Elem) -> Muse {
        Muse::read_checkpoint(dir, rows, Sums::Groups)
    }

    /// The model of a checkpoint in BF16 with the weights of an INT4 release. Its embeddings are divided by
    /// a factor in FP32, which the artifact has for each.
    pub fn of_release(dir: &Path, rows: Elem) -> Muse {
        Muse::read_checkpoint(dir, rows, Sums::Rows)
    }

    fn read_checkpoint(dir: &Path, rows: Elem, sums: Sums) -> Muse {
        let ck = Checkpoint::open(dir).unwrap();
        let c: Value = serde_json::from_slice(&ck.file("config.json").unwrap()).unwrap();
        let c = &c["text_config"];
        let (int, num) = (|key: &str| c[key].as_u64().unwrap() as usize, |key: &str| c[key].as_f64().unwrap());
        let (d, head_dim, hidden) = (int("hidden_size"), int("head_dim"), int("intermediate_size"));
        let eps = num("rms_norm_eps");
        let read = |name: &str| ck.read_f32(&format!("model.language_model.{name}.weight")).unwrap();
        let kept = |x: f64| if rows == Elem::Bf16 { round_bf16(x as f32) } else { x as f32 };
        let layer = |l: usize| {
            let read = |name: &str| read(&format!("layers.{l}.{name}"));
            let matrix = |name: &str, k: usize| Matrix::plain(k, read(name), sums);
            // A norm's weight is its distance from one. The factor of a release is not rounded to BF16.
            let factor = |w: f32| if sums == Sums::Rows { 1.0 + w } else { kept(1.0 + w as f64) };
            let norm = |name: &str| read(name).into_iter().map(factor).collect();
            Layer {
                window: (c["layer_types"][l] == "sliding_attention").then(|| int("sliding_window")),
                rotary: c["layer_rope_theta"][l].as_f64() != Some(0.0),
                norms: ["input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm"].map(norm),
                q: matrix("self_attn.q_proj", d),
                k: matrix("self_attn.k_proj", d),
                v: matrix("self_attn.v_proj", d),
                attn_gate: matrix("self_attn.gate_proj", d),
                o: matrix("self_attn.o_proj", int("num_attention_heads") * head_dim),
                gate: matrix("mlp.gate_proj", d),
                up: matrix("mlp.up_proj", d),
                down: matrix("mlp.down_proj", hidden),
            }
        };
        let theta = c["rope_parameters"]["rope_theta"].as_f64().unwrap();
        let table = read("embed_tokens");
        let unit = |row: &[f32]| {
            let r = (row.iter().map(|&x| x as f64 * x as f64).sum::<f64>() / d as f64 + eps).sqrt().recip();
            let over = |x: f32| if sums == Sums::Rows { kept((x * r as f32) as f64) } else { kept(x as f64 * r) };
            row.iter().map(|&x| over(x)).collect::<Vec<_>>()
        };
        Muse {
            rows,
            q_heads: int("num_attention_heads"),
            kv_heads: int("num_key_value_heads"),
            head_dim,
            eps: eps as f32,
            post_eps: num("post_norm_eps") as f32,
            q_scale: num("qk_scale_factor") as f32,
            multiplier: num("output_multiplier") as f32,
            softcap: num("final_logit_softcapping") as f32,
            frequencies: (0..head_dim / 2).map(|i| (1.0 / theta.powf(2.0 * i as f64 / head_dim as f64)) as f32).collect(),
            embed: table.chunks(d).flat_map(unit).collect(),
            table,
            layers: (0..int("num_hidden_layers")).map(layer).collect(),
            norm: read("norm"),
            head: Matrix::plain(d, ck.read_f32("lm_head.weight").unwrap(), sums),
        }
    }

    /// The model of an artifact, which has rounded weights. For those without a checkpoint.
    pub fn of_artifact(store: &dyn WeightStore) -> Muse {
        let c: Value = serde_json::from_slice(store.metadata(MetaKind::Params).unwrap()).unwrap();
        let b = &c["block"];
        let (int, num) = (|key: &str| c[key].as_u64().unwrap() as usize, |key: &str| b[key].as_f64().unwrap() as f32);
        let (q_heads, kv_heads, head_dim, theta) = (int("n_heads"), int("n_kv_heads"), int("head_dim"), c["rope_theta"].as_f64().unwrap());
        let table = |role: R, l: Option<u16>| bf16_slice_to_f32(store.tensor(role, l).unwrap().host);
        let matrix = |role: R, l: Option<u16>| Matrix::of_artifact(store, role, l);
        // The recipe `int4` has the factors of the norms, and a release has weights that are less by one.
        let less = if store.recipe() == RecipeId::PACKED_INT4 { 1.0 } else { 0.0 };
        let layer = |l: usize| {
            let at = Some(l as u16);
            let halves = |role: R| {
                let mut before: Vec<f32> = table(role, at).into_iter().map(|w| w + less).collect();
                let after = before.split_off(int("dim"));
                [before, after]
            };
            let ([before, after], [before_mlp, after_mlp]) = (halves(R::ResidMixerNorm), halves(R::ResidFfnNorm));
            let (qkv, q, kv) = (matrix(R::AttnQkv, at), q_heads * head_dim, kv_heads * head_dim);
            Layer {
                window: b["layer_windows"][l].as_u64().map(|w| w as usize),
                rotary: b["layer_rotary"][l].as_bool().unwrap(),
                norms: [before, after, before_mlp, after_mlp],
                q: qkv.rows(0, q),
                k: qkv.rows(q, kv),
                v: qkv.rows(q + kv, kv),
                attn_gate: qkv.rows(q + 2 * kv, q),
                o: matrix(R::AttnOproj, at),
                gate: matrix(R::MlpW1, at),
                up: matrix(R::MlpW3, at),
                down: matrix(R::MlpW2, at),
            }
        };
        // Of the recipe `int4` the rows over their RMS; of the release, the rows and what divides them.
        let (rows, embed) = if store.recipe() == RecipeId::PACKED_INT4 {
            let (t, d) = (store.tensor(R::EmbedTok, None).unwrap(), int("dim"));
            let rows: Vec<&[u8]> = t.host.chunks(packed_int4::row_stride(d as u64) as usize).collect();
            let table: Vec<Vec<f32>> = rows.iter().map(|r| packed_int4::decode_row(r, d)).collect();
            let unit = |(row, w): (&&[u8], &Vec<f32>)| w.iter().map(|w| round_bf16(w * packed_int4::row_factor(row, d))).collect::<Vec<_>>();
            (table.concat(), rows.iter().zip(&table).flat_map(unit).collect())
        } else {
            (vec![], table(R::EmbedTok, None))
        };
        Muse {
            rows: Elem::Bf16,
            q_heads,
            kv_heads,
            head_dim,
            eps: c["norm_eps"].as_f64().unwrap() as f32,
            post_eps: num("post_norm_eps"),
            q_scale: num("q_scale"),
            multiplier: num("logit_multiplier"),
            softcap: num("logit_softcap"),
            frequencies: (0..head_dim / 2).map(|i| (1.0 / theta.powf(2.0 * i as f64 / head_dim as f64)) as f32).collect(),
            table: rows,
            embed,
            layers: (0..int("n_layers")).map(layer).collect(),
            norm: table(R::FinalNorm, None),
            head: matrix(R::HeadInt4, None),
        }
    }

    /// The scores after each of `tokens`, and what is kept of them.
    pub fn read(&self, tokens: &[TokenId]) -> (Vec<Vec<f32>>, Cache) {
        let mut cache = Cache::default();
        (tokens.iter().map(|&t| self.step(&mut cache, t)).collect(), cache)
    }

    /// The scores after one more token.
    pub fn step(&self, cache: &mut Cache, token: TokenId) -> Vec<f32> {
        self.scores(self.outputs(cache, token).last().unwrap())
    }

    /// The output of every layer for one more token.
    pub fn outputs(&self, cache: &mut Cache, token: TokenId) -> Vec<Vec<f32>> {
        let mut outputs = vec![];
        cache.0.resize(self.layers.len(), vec![]);
        let (d, position) = (self.norm.len(), cache.0[0].len());
        let mut h = self.embed[token as usize * d..][..d].to_vec();
        for (layer, seen) in self.layers.iter().zip(&mut cache.0) {
            let x = self.normed(&h, self.eps, &layer.norms[0]);
            let heads = |m: &Matrix, scale: f32| -> Vec<f32> {
                let turned = |head: &[f32]| {
                    let head = self.kept(self.unit(head, self.eps, scale));
                    if layer.rotary {
                        self.kept(self.turn(&head, position))
                    } else {
                        head
                    }
                };
                self.kept(self.apply(m, &x)).chunks(self.head_dim).flat_map(turned).collect()
            };
            let q = heads(&layer.q, self.q_scale);
            seen.push([heads(&layer.k, 1.0), self.kept(self.apply(&layer.v, &x))]);
            let first = layer.window.map_or(0, |w| (position + 1).saturating_sub(w));
            let a = self.attend(&q, &seen[first..], self.q_heads / self.kv_heads);
            let a = a.iter().zip(self.apply(&layer.attn_gate, &x)).map(|(a, g)| a * sigmoid(g)).collect();
            self.add(&mut h, &layer.o, self.kept(a), &layer.norms[1]);

            let x = self.normed(&h, self.eps, &layer.norms[2]);
            let gate = self.kept(self.apply(&layer.gate, &x));
            let m = gate.iter().zip(self.apply(&layer.up, &x)).map(|(g, up)| silu(*g) * up).collect();
            self.add(&mut h, &layer.down, self.kept(m), &layer.norms[3]);
            outputs.push(h.clone());
        }
        outputs
    }

    /// The scores that the output of the last layer has.
    pub fn scores(&self, h: &[f32]) -> Vec<f32> {
        let z = self.products(&self.normed(h, self.eps, &self.norm));
        z.iter().map(|z| self.softcap * (z * self.multiplier / self.softcap).tanh()).collect()
    }

    /// The head's products with a row, which a drafter takes as they are.
    pub fn products(&self, x: &[f32]) -> Vec<f32> {
        self.apply(&self.head, x)
    }

    /// The embedding of a token as the table has it.
    pub fn embedding(&self, token: TokenId) -> Vec<f32> {
        let d = self.norm.len();
        self.table[token as usize * d..][..d].to_vec()
    }

    /// What a sublayer adds to the residual: its last product, normalised by itself.
    fn add(&self, h: &mut [f32], m: &Matrix, x: Vec<f32>, weight: &[f32]) {
        let y = self.normed(&self.kept(self.apply(m, &x)), self.post_eps, weight);
        let sum = self.kept(h.iter().zip(y).map(|(h, y)| h + y).collect());
        h.copy_from_slice(&sum);
    }

    /// Every query head over the positions `seen`, each with the KV head that `share` of them have.
    pub fn attend(&self, q: &[f32], seen: &[[Vec<f32>; 2]], share: usize) -> Vec<f32> {
        let (hd, root) = (self.head_dim, (self.head_dim as f32).sqrt());
        let head = |(i, q): (usize, &[f32])| {
            let own = i / share * hd..;
            let scores: Vec<f32> = seen.iter().map(|[k, _]| self.dot(q, &k[own.clone()][..hd]) * (1.0 / root)).collect();
            let top = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let p: Vec<f32> = scores.iter().map(|s| (s - top).exp()).collect();
            let sum = self.dot(&p, &vec![1.0; p.len()]);
            let mut out = vec![0f32; hd];
            for (p, [_, v]) in p.iter().zip(seen) {
                out.iter_mut().zip(&v[own.clone()]).for_each(|(o, v)| *o += p / sum * v);
            }
            out
        };
        self.kept(q.chunks(hd).enumerate().flat_map(head).collect())
    }

    /// Element `i` of a head and the one half a head after it, turned by `position · frequency[i]`.
    pub fn turn(&self, x: &[f32], position: usize) -> Vec<f32> {
        let (a, b) = x.split_at(x.len() / 2);
        let turned = |i: usize| {
            let (sin, cos) = ((position as f32 * self.frequencies[i]) as f64).sin_cos();
            let (sin, cos) = (sin as f32, cos as f32);
            (a[i] * cos - b[i] * sin, b[i] * cos + a[i] * sin)
        };
        let (a, b): (Vec<f32>, Vec<f32>) = (0..a.len()).map(turned).unzip();
        [a, b].concat()
    }

    /// `x / √(mean(x²) + ε) · scale`.
    pub fn unit(&self, x: &[f32], eps: f32, scale: f32) -> Vec<f32> {
        let r = 1.0 / (self.dot(x, x) / x.len() as f32 + eps).sqrt() * scale;
        x.iter().map(|x| x * r).collect()
    }

    pub fn normed(&self, x: &[f32], eps: f32, weight: &[f32]) -> Vec<f32> {
        self.kept(self.unit(x, eps, 1.0).iter().zip(weight).map(|(x, w)| x * w).collect())
    }

    pub fn apply(&self, m: &Matrix, x: &[f32]) -> Vec<f32> {
        let row = |(w, scale): (&[f32], &[f32])| match self.rows {
            Elem::Bf16 => w.chunks(m.group).zip(x.chunks(m.group)).zip(scale).fold(0.0, |y, ((w, x), s)| y + s * self.dot(w, x)),
            Elem::F32 => w.iter().zip(x).enumerate().map(|(i, (w, x))| (w * scale[i / m.group]) as f64 * *x as f64).sum::<f64>() as f32,
        };
        m.w.chunks(m.k).zip(m.scale.chunks(m.k / m.group)).map(row).collect()
    }

    pub fn dot(&self, a: &[f32], b: &[f32]) -> f32 {
        match self.rows {
            Elem::Bf16 => a.iter().zip(b).fold(0.0, |sum, (a, b)| sum + a * b),
            Elem::F32 => a.iter().zip(b).map(|(&a, &b)| a as f64 * b as f64).sum::<f64>() as f32,
        }
    }

    /// A vector that one formula leaves for another.
    pub fn kept(&self, x: Vec<f32>) -> Vec<f32> {
        match self.rows {
            Elem::Bf16 => x.into_iter().map(round_bf16).collect(),
            Elem::F32 => x,
        }
    }
}
