//! Muse-Glimmer's block in the dense program.
//!
//! ```text
//! xn = rms_norm(x) · attn_norm[0]                      K02 (stream 0)
//! qkv = W_qkv · xn                                     K03 / K04
//! q, k = rms_norm per head; q ·= q_scale               K15 qk_norm
//! rotate q and k, or not (NoPE); K, V → arena          K15, by the table or by the table of zeros
//! a = attention over all positions, or the last W      K16, or K16 attend_window
//! a = a ⊙ σ(W_gate · xn)                               K03 linear_gate, more rows of qkv's tensor
//! u = W_o · a                                          K03 / K04
//! u = rms_norm(u, ε_post) · attn_norm[1]               K02 (plain)
//! x = x + u;  xn = rms_norm(x) · ffn_norm[0]           K02 (write and read stream 0)
//! …the SwiGLU MLP, its norm ffn_norm[1], and the write the same way
//! logits = softcap(head · rms_norm(x))                 K13, K13 softcap
//! ```
//!
//! The four operations with a name are `sparkplug_core::backend_v3`'s: kernels that exist, with an
//! argument they do not have in the C ABI. Only the reference backend has them; an engine asks when it
//! opens, and the program before its first launch.
//!
//! The norm after a sublayer stands between the projection and the residual, so the residual
//! epilogue of K03 does not apply. The residual rows are stream 0 of K02's wide residual, which
//! writes an update and reads the next sublayer's input in one launch; the other two streams take
//! no part, and are zero from the first write on.
use serde_json::Value;
use sparkplug_core::arch::HeadMode;
use sparkplug_core::backend::*;
use sparkplug_core::backend_v3::*;
use sparkplug_core::error::ArchError;

use super::{bf16_rows, BoundDense, DenseDims, Epi, Pass};

/// What the block launches beyond K01 to K16.
pub(super) const OPS: [V3Op; 4] = [V3Op::QkNorm, V3Op::AttendWindow, V3Op::LinearGate, V3Op::Softcap];
/// Its rows, between launches and in the arena.
const ELEM: u32 = Elem::Bf16 as u32;

/// What the block has beyond [`DenseDims`]: the canonical parameters' `block` object
/// (WEIGHT_FORMAT.md §5.1).
#[derive(Debug, Clone, PartialEq)]
pub struct MuseBlock {
    /// ε of the norms after attention and after the MLP.
    pub post_norm_eps: f32,
    /// Multiplies the normalised queries.
    pub q_scale: f32,
    /// By layer: the positions a query attends to, its own included; `None` is all of them.
    pub windows: Vec<Option<u32>>,
    /// By layer: whether q and k are rotated (`false` is NoPE).
    pub rotary: Vec<bool>,
    pub logit_multiplier: f32,
    pub logit_softcap: f32,
}

impl MuseBlock {
    /// Reads `block`, which has to be complete: this program runs the whole of it or none.
    pub(super) fn from_params(b: &Value, layers: u32) -> Result<MuseBlock, ArchError> {
        const KEYS: [&str; 7] = ["kind", "post_norm_eps", "q_scale", "layer_windows", "layer_rotary", "logit_multiplier", "logit_softcap"];
        let bad = |what: String| ArchError::BadShape(format!("params.json: block: {what}"));
        let Some(map) = b.as_object() else { return Err(bad(format!("{b}"))) };
        if b["kind"] != "muse_glimmer" {
            return Err(ArchError::Unsupported(format!("params.json: a block of kind {} (this runtime has muse_glimmer)", b["kind"])));
        }
        if let Some(k) = map.keys().find(|k| !KEYS.contains(&k.as_str())) {
            return Err(ArchError::Unsupported(format!("params.json: block: `{k}` is not known to this runtime")));
        }
        let num = |k: &str| match b[k].as_f64() {
            Some(x) if x.is_finite() && x > 0.0 => Ok(x as f32),
            _ => Err(bad(format!("{k} is {}, expected a positive number", b[k]))),
        };
        let list = |k: &str| match b[k].as_array() {
            Some(l) if l.len() == layers as usize => Ok(l),
            _ => Err(bad(format!("{k} is not a list of {layers} layers"))),
        };
        let window = |v: &Value| match (v, v.as_u64().and_then(|w| u32::try_from(w).ok())) {
            (Value::Null, _) => Ok(None),
            (_, Some(w)) if w > 0 => Ok(Some(w)),
            _ => Err(bad(format!("layer_windows holds {v}"))),
        };
        Ok(MuseBlock {
            post_norm_eps: num("post_norm_eps")?,
            q_scale: num("q_scale")?,
            windows: list("layer_windows")?.iter().map(window).collect::<Result<_, _>>()?,
            rotary: list("layer_rotary")?.iter().map(|v| v.as_bool().ok_or_else(|| bad(format!("layer_rotary holds {v}")))).collect::<Result<_, _>>()?,
            logit_multiplier: num("logit_multiplier")?,
            logit_softcap: num("logit_softcap")?,
        })
    }

    /// Whether the artifact's rotation table has a second row, the zeros of the layers without
    /// positions.
    pub fn has_nope(&self) -> bool {
        self.rotary.iter().any(|r| !r)
    }
}

impl BoundDense {
    /// K02 on stream 0 of the residual rows: adds `update`, then reads `rms_norm(x) · weight` into
    /// `out`; one of the two, or both.
    pub(super) fn stream(&self, sink: &mut dyn Backend, rows: u32, update: Option<Dev>, read: Option<(Dev, Dev)>) -> Result<(), ArchError> {
        const STREAM_0: [f32; 3] = [1.0, 0.0, 0.0];
        let mut a = SpkResidNormArgs { streams: self.bufs.streams, eps: self.dims.eps, rows, d_model: self.dims.d_model, ..Default::default() };
        if let Some(u) = update {
            (a.update, a.retain, a.write_gain) = (u, STREAM_0, STREAM_0);
            a.ops |= SPK_RN_WRITE;
        }
        if let Some((weight, out)) = read {
            (a.weight_a, a.out_a, a.read_a) = (weight, out, STREAM_0);
            a.ops |= SPK_RN_READ_A;
        }
        sink.launch(&KernelCall::ResidNorm(&a))?;
        Ok(())
    }

    /// K02 on the output of a sublayer: `post = rms_norm(x, ε_post) · weight`, with the weight in
    /// row 1 of the sublayer's norm tensor.
    fn post_norm(&self, sink: &mut dyn Backend, rows: u32, norm: Dev, eps: f32) -> Result<(), ArchError> {
        let (b, d_model) = (&self.bufs, self.dims.d_model);
        let weight_a = norm + bf16_rows(1, d_model);
        let a = SpkResidNormArgs { plain_in: b.x, weight_a, out_a: b.post, eps, ops: SPK_RN_PLAIN, rows, d_model, ..Default::default() };
        sink.launch(&KernelCall::ResidNorm(&a))?;
        Ok(())
    }

    /// Each q and k head over its RMS, and the q heads times `q_scale`, in place. The rotation is the
    /// next launch's: K15 knows where the rows of a draft tree stand.
    fn qk_norm(&self, sink: &mut dyn Backend, rows: u32, q_scale: f32) -> Result<(), ArchError> {
        let d = &self.dims;
        let a = SpkQkvArgs {
            at: SpkRowsAt { rows, ..Default::default() },
            qkv: self.bufs.qkv,
            eps: d.eps,
            q_scale,
            ops: SPK_V3_QKV_NORM,
            stride: d.qkv_rows(),
            q_heads: d.q_heads,
            kv_heads: d.kv_heads,
            head_dim: d.head_dim,
            elem: ELEM,
            ..Default::default()
        };
        Ok(sink.launch_v3(&V3Call::Qkv(&a))?)
    }

    /// K16 of `layer` over the last `window` positions of each row's context.
    fn attend_window(&self, sink: &mut dyn Backend, pass: Pass, layer: u32, window: u32) -> Result<(), ArchError> {
        let k16 = self.attend_args(pass, layer);
        let SpkGqaAttendArgs { ctl, slot, start_position, rows, from_ctl, .. } = k16;
        let a = SpkAttendV3Args {
            at: SpkRowsAt { ctl, slot, start_position, rows, from_ctl, ..Default::default() },
            q: k16.qkv,
            out: k16.out,
            tree: k16.tree,
            stride: self.dims.qkv_rows(),
            window,
            layer,
            layers: k16.layers,
            q_heads: k16.q_heads,
            kv_heads: k16.kv_heads,
            head_dim: k16.head_dim,
            elem: ELEM,
            ..Default::default()
        };
        Ok(sink.launch_v3(&V3Call::Attend(&a))?)
    }

    /// The blocks over `pass.rows()` rows, leaving the residual rows in stream 0.
    pub(super) fn muse_trunk(&self, m: &MuseBlock, pass: Pass, sink: &mut dyn Backend) -> Result<(), ArchError> {
        sink.require_v3(&OPS)?;
        let (b, d, rows) = (&self.bufs, &self.dims, pass.rows());
        self.embed(sink, pass, b.streams, 0)?;
        // The output of the sublayer before: added by the launch that reads the next one's input.
        let mut update = None;
        for (l, w) in self.layers.iter().enumerate() {
            self.stream(sink, rows, update, Some((w.attn_norm, b.xn)))?;
            self.linear(sink, pass, w.qkv, b.xn, b.qkv, Epi::None)?;
            self.qk_norm(sink, rows, m.q_scale)?;
            let mut kv = self.kv_args(pass, l as u32);
            if !m.rotary[l] {
                kv.inv_freq += (d.head_dim / 2 * 4) as u64;
            }
            sink.launch_dense(&DenseCall::GqaKv(&kv))?;
            match m.windows[l] {
                Some(window) => self.attend_window(sink, pass, l as u32, window)?,
                None => sink.launch_dense(&DenseCall::GqaAttend(&self.attend_args(pass, l as u32)))?,
            }
            let gate = w.attn_gate.ok_or_else(|| ArchError::BadShape("bound without the attention gate".into()))?;
            let gate = SpkLinearV3Args { w: gate, x: b.xn, y: b.attn, add: b.attn, epilogue: SPK_V3_EPI_GATE, rows, elem: ELEM, ..Default::default() };
            sink.launch_v3(&V3Call::Linear(&gate))?;
            self.linear(sink, pass, w.o_proj, b.attn, b.x, Epi::None)?;
            self.post_norm(sink, rows, w.attn_norm, m.post_norm_eps)?;
            self.stream(sink, rows, Some(b.post), Some((w.ffn_norm, b.xn)))?;
            self.linear(sink, pass, w.w1, b.xn, b.gate, Epi::None)?;
            self.linear(sink, pass, w.w3, b.xn, b.mlp_h, Epi::SwiGlu(b.gate))?;
            self.linear(sink, pass, w.w2, b.mlp_h, b.x, Epi::None)?;
            self.post_norm(sink, rows, w.ffn_norm, m.post_norm_eps)?;
            update = Some(b.post);
        }
        self.stream(sink, rows, update, None)
    }

    /// The model's logits from the ones K13 wrote.
    pub(super) fn muse_logits(&self, m: &MuseBlock, mode: HeadMode, rows: u32, sink: &mut dyn Backend) -> Result<(), ArchError> {
        if mode != HeadMode::Full {
            // `enable_screen` said no; a screened step was never asked for.
            return Err(ArchError::Unsupported("the Q2 screen on logits with a softcap".into()));
        }
        // Without a head: K13 has written the products, and has seen whether they are numbers.
        let a = SpkHeadV3Args {
            logits: self.bufs.logits,
            multiplier: m.logit_multiplier,
            cap: m.logit_softcap,
            rows,
            vocab: self.dims.vocab,
            elem: ELEM,
            ..Default::default()
        };
        Ok(sink.launch_v3(&V3Call::Head(&a))?)
    }
}

impl DenseDims {
    /// Rows of `ATTN_QKV` that project the gate on the attention's output: its last ones.
    pub fn gate_rows(&self) -> u32 {
        if self.block.is_some() {
            self.q_heads * self.head_dim
        } else {
            0
        }
    }

    /// Whether `stored` is the rotation table of these parameters: the frequencies, and a row of
    /// zeros when some layer has no positions.
    pub(super) fn check_rope_table(&self, stored: &[f32]) -> Result<(), ArchError> {
        let half = self.head_dim as usize / 2;
        if !self.block.as_ref().is_some_and(MuseBlock::has_nope) {
            return self.rope.check_table(self.head_dim, stored);
        }
        if stored.len() != 2 * half || stored[half..].iter().any(|&f| f != 0.0) {
            return Err(ArchError::BadShape("ROPE_INV_FREQ: expected the frequencies and a row of zeros for the layers without positions".into()));
        }
        self.rope.check_table(self.head_dim, &stored[..half])
    }
}
