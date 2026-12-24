//! The image encoder on the device: patch convolution, 30 blocks, the merger and the adapter, as launches of the four
//! kernels of `include/sparkplug_vision.h`. The contract is `docs/P6_PIXTRAL_VISION_SPEC.md` §3, the oracle
//! `sparkplug_core::reference::vision`.
//!
//! Nothing here runs unless somebody opens a [`VisionEncoder`]. It then holds the weights as the checkpoint has them
//! (BF16), a table of RoPE angles and the scratch of one picture, all allocated by [`VisionEncoder::open`] and given
//! back by [`VisionEncoder::close`]; [`VisionMemory::of`] says how much that is before anything is allocated.
//! `CudaBackend::open_pictures` opens one for `serve --vision`, whose memory plan has it as `vision`, and the engine then
//! runs a pass in parts, between the steps of the streams (docs/P6_VISION_GPU.md §6).
//!
//! One picture is one pass. Its patches attend to each other and to no other picture's, which is what the block-diagonal
//! mask of a batch says.
//!
//! # Where the values are
//!
//! Three regions of FP32, for N patches of width D, a feed-forward width I and M = N / 4 image tokens of width T:
//!
//! | Region | Values | Patches | A block | Merger and adapter |
//! |---|---|---|---|---|
//! | `x` | N·D | the convolution's result | the residual | the adapter's result, M·T |
//! | `h` | N·D | the unfolded patches | the normed input; the attention's sums | the normed input; the merged cells |
//! | `wide` | N·max(3D, I) | the pixels | q, k and v; the gated values | the unfolded cells; the adapter's middle |
use std::mem::{offset_of, size_of};

use sparkplug_core::backend::{Backend, Buf, Dev, MemClass};
use sparkplug_core::error::BackendError;
use sparkplug_core::numerics::f32_bytes;
use sparkplug_core::reference::vision::{patch_grid, rope_2d_angle, VisionEncoderConfig, VisionImageInput, VisionStage};

#[cfg(feature = "cuda")]
use crate::ffi::{SpkRt, SpkStatus};

mod reference;

pub const SPK_VIS_NONE: u32 = 0;
pub const SPK_VIS_ADD: u32 = 1;
pub const SPK_VIS_ROPE: u32 = 2;
pub const SPK_VIS_GATE: u32 = 3;
pub const SPK_VIS_GELU_TANH: u32 = 4;
pub const SPK_VIS_GELU_ERF: u32 = 5;

/// `y = epilogue(x · wᵀ)`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SpkVisLinearArgs {
    pub w: Dev,
    pub w2: Dev,
    pub x: Dev,
    pub y: Dev,
    pub rope: Dev,
    pub rows: u32,
    pub n: u32,
    pub k: u32,
    pub epilogue: u32,
    pub cols: u32,
    pub head_dim: u32,
    pub positions: u32,
    pub reserved: u32,
}

/// `y = x / sqrt(mean(x²) + eps) · weight`, row by row.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SpkVisNormArgs {
    pub weight: Dev,
    pub x: Dev,
    pub y: Dev,
    pub rows: u32,
    pub d: u32,
    pub eps: f32,
    pub reserved: u32,
}

/// `out = softmax(q · kᵀ · scale) · v` per head.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SpkVisAttendArgs {
    pub q: Dev,
    pub k: Dev,
    pub v: Dev,
    pub out: Dev,
    pub rows: u32,
    pub heads: u32,
    pub head_dim: u32,
    pub scale: f32,
}

/// The cells of a volume as rows.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SpkVisUnfoldArgs {
    pub x: Dev,
    pub y: Dev,
    pub rows: u32,
    pub cols: u32,
    pub side: u32,
    pub channels: u32,
    pub stride: u32,
    pub interleaved: u32,
}

// The header asserts the same numbers of its own structs, in every build (build.rs).
const _: () = {
    assert!(size_of::<SpkVisLinearArgs>() == 72 && offset_of!(SpkVisLinearArgs, rope) == 32 && offset_of!(SpkVisLinearArgs, rows) == 40);
    assert!(offset_of!(SpkVisLinearArgs, cols) == 56 && offset_of!(SpkVisLinearArgs, positions) == 64);
    assert!(size_of::<SpkVisNormArgs>() == 40 && offset_of!(SpkVisNormArgs, rows) == 24 && offset_of!(SpkVisNormArgs, eps) == 32);
    assert!(size_of::<SpkVisAttendArgs>() == 48 && offset_of!(SpkVisAttendArgs, rows) == 32 && offset_of!(SpkVisAttendArgs, scale) == 44);
    assert!(size_of::<SpkVisUnfoldArgs>() == 40 && offset_of!(SpkVisUnfoldArgs, rows) == 16 && offset_of!(SpkVisUnfoldArgs, stride) == 32);
};

/// One launch of the encoder.
#[derive(Debug, Clone, Copy)]
pub enum VisionCall {
    Linear(SpkVisLinearArgs),
    Norm(SpkVisNormArgs),
    Attend(SpkVisAttendArgs),
    Unfold(SpkVisUnfoldArgs),
}

impl VisionCall {
    /// The C function that takes the call.
    pub fn name(&self) -> &'static str {
        match self {
            VisionCall::Linear(_) => "spk_v_linear",
            VisionCall::Norm(_) => "spk_v_norm",
            VisionCall::Attend(_) => "spk_v_attend",
            VisionCall::Unfold(_) => "spk_v_unfold",
        }
    }

    /// About how long it takes on a device that does nothing else, in nanoseconds, by the rates of
    /// docs/P6_VISION_GPU.md §2 and §4: what a pass is cut by. Products read their weights once for all rows, which is
    /// what a small picture waits for.
    pub fn nanos(&self) -> u64 {
        const PRODUCT: u64 = 6_500;
        const ATTENTION: u64 = 4_600;
        const WEIGHT_BYTES: u64 = 50;
        const COPIED_BYTES: u64 = 100;
        let work = |sides: &[u32]| sides.iter().map(|&n| n as u64).product::<u64>();
        match self {
            VisionCall::Linear(a) => {
                let weights = work(&[a.n, a.k]) * if a.w2 != 0 { 2 } else { 1 };
                weights * a.rows as u64 / PRODUCT + 2 * weights / WEIGHT_BYTES
            }
            VisionCall::Attend(a) => 2 * work(&[a.rows, a.rows, a.heads, a.head_dim]) / ATTENTION,
            VisionCall::Norm(a) => 8 * work(&[a.rows, a.d]) / COPIED_BYTES,
            VisionCall::Unfold(a) => 8 * work(&[a.rows, a.cols, a.stride]) / COPIED_BYTES,
        }
    }
}

/// A backend that has the encoder's kernels.
pub trait VisionBackend: Backend {
    /// Enqueues one launch, after everything enqueued before it.
    fn launch_vision(&mut self, call: &VisionCall) -> Result<(), BackendError>;
}

#[cfg(feature = "cuda")]
unsafe extern "C" {
    fn spk_v_linear(rt: *mut SpkRt, a: *const SpkVisLinearArgs) -> SpkStatus;
    fn spk_v_norm(rt: *mut SpkRt, a: *const SpkVisNormArgs) -> SpkStatus;
    fn spk_v_attend(rt: *mut SpkRt, a: *const SpkVisAttendArgs) -> SpkStatus;
    fn spk_v_unfold(rt: *mut SpkRt, a: *const SpkVisUnfoldArgs) -> SpkStatus;
}

/// Enqueues one call on the runtime's stream.
///
/// # Safety
///
/// `rt` is a live runtime, and every address in the call one of its device ranges with the extent that
/// `sparkplug_vision.h` gives it.
#[cfg(feature = "cuda")]
pub(crate) unsafe fn launch(rt: *mut SpkRt, call: &VisionCall) -> SpkStatus {
    // SAFETY: the structs are #[repr(C)] mirrors with the header's sizes and offsets; the rest is the caller's.
    unsafe {
        match call {
            VisionCall::Linear(a) => spk_v_linear(rt, a),
            VisionCall::Norm(a) => spk_v_norm(rt, a),
            VisionCall::Attend(a) => spk_v_attend(rt, a),
            VisionCall::Unfold(a) => spk_v_unfold(rt, a),
        }
    }
}

#[cfg(feature = "cuda")]
impl VisionBackend for crate::CudaBackend {
    fn launch_vision(&mut self, call: &VisionCall) -> Result<(), BackendError> {
        self.inner.launch_vision(call)
    }
}

/// How long the encoder may run in the place of a prefill pass, for each row of that pass: about half of what a row takes
/// in a pass of 1,024.
pub const NANOS_A_ROW: u64 = 150_000;

/// Tensors and regions start on a line.
const LINE: u64 = 128;

fn lines(bytes: u64) -> u64 {
    bytes.next_multiple_of(LINE)
}

/// Values in a patch as a row of the convolution's product: `channels · patch²`, and zeros up to a multiple of 8, which
/// the kernel takes. 588 become 592.
fn patch_row(cfg: &VisionEncoderConfig) -> usize {
    (cfg.num_channels * cfg.patch_size * cfg.patch_size).next_multiple_of(8)
}

/// What an encoder takes of the device's memory, in bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VisionMemory {
    /// The tensors as published, BF16; the rows of the patch convolution with the zeros of [`patch_row`].
    pub weights: u64,
    /// Cosine and sine of every position of the table with every frequency.
    pub angles: u64,
    /// The three regions of the module's table, for the largest picture.
    pub scratch: u64,
}

impl VisionMemory {
    /// For an encoder that takes pictures of up to `max_patches` patches.
    pub fn of(cfg: &VisionEncoderConfig, max_patches: usize) -> VisionMemory {
        VisionMemory {
            weights: cfg.tensor_inventory().iter().enumerate().map(|(i, (_, shape))| lines(tensor_bytes(cfg, i, shape))).sum(),
            angles: (positions(cfg) * cfg.head_dim() / 2 * 8) as u64,
            scratch: Regions::sizes(cfg, max_patches).iter().sum(),
        }
    }

    pub fn total(&self) -> u64 {
        self.weights + self.angles + self.scratch
    }
}

/// Bytes on the device of tensor `i` of the inventory; the first is the patch convolution.
fn tensor_bytes(cfg: &VisionEncoderConfig, i: usize, shape: &[usize]) -> u64 {
    2 * if i == 0 { cfg.hidden_size * patch_row(cfg) } else { shape.iter().product() } as u64
}

/// Patches a side that the table of angles reaches.
fn positions(cfg: &VisionEncoderConfig) -> usize {
    cfg.max_image_size / cfg.patch_size
}

#[derive(Debug, Clone, Copy)]
struct Regions {
    x: Dev,
    h: Dev,
    wide: Dev,
}

impl Regions {
    /// Bytes of `x`, `h` and `wide` for `n` patches.
    fn sizes(cfg: &VisionEncoderConfig, n: usize) -> [u64; 3] {
        let (d, i, t) = (cfg.hidden_size, cfg.intermediate_size, cfg.text_hidden_size);
        let m = n.div_ceil(cfg.spatial_merge_size * cfg.spatial_merge_size);
        let pixels = cfg.num_channels * cfg.patch_size * cfg.patch_size;
        let most = |uses: &[usize]| lines(4 * *uses.iter().max().expect("a region has uses") as u64);
        [most(&[n * d, m * t]), most(&[n * d, n * patch_row(cfg)]), most(&[n * 3 * d, n * i, n * pixels, m * t])]
    }
}

/// The weights of one block on the device.
#[derive(Debug, Clone, Copy)]
struct Block {
    attention_norm: Dev,
    wq: Dev,
    wk: Dev,
    wv: Dev,
    wo: Dev,
    ffn_norm: Dev,
    w1: Dev,
    w2: Dev,
    w3: Dev,
}

/// Rows of FP32 on the device.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VisionRows {
    pub dev: Dev,
    pub rows: usize,
    pub width: usize,
}

impl VisionRows {
    /// The values on the host, after everything enqueued.
    pub fn read(&self, b: &mut dyn Backend) -> Result<Vec<f32>, BackendError> {
        let mut bytes = vec![0u8; self.rows * self.width * 4];
        b.read(self.dev, &mut bytes)?;
        Ok(sparkplug_core::numerics::f32_slice(&bytes))
    }
}

/// Returns a tensor of the checkpoint by its name and shape, as its BF16 bytes.
pub type ReadTensor<'a> = dyn FnMut(&str, &[usize]) -> Result<Vec<u8>, BackendError> + 'a;

/// Is shown the rows of a stage.
pub type SeeStage<'a> = dyn FnMut(VisionStage, &[f32]) + 'a;

/// One step of a pass: a launch, and the stage whose rows it completes.
type Step = (VisionCall, Option<(VisionStage, VisionRows)>);

/// A pass that runs piece by piece: from [`VisionEncoder::begin`], by [`VisionEncoder::advance`].
pub struct VisionPass {
    steps: std::iter::Peekable<std::vec::IntoIter<Step>>,
    last: Option<VisionRows>,
}

/// The encoder with its weights and its scratch on a device.
pub struct VisionEncoder {
    cfg: VisionEncoderConfig,
    max_patches: usize,
    memory: VisionMemory,
    /// Weights, angles, scratch: what [`VisionEncoder::close`] gives back.
    held: Vec<Buf>,
    angles: Dev,
    at: Regions,
    patch_conv: Dev,
    ln_pre: Dev,
    blocks: Vec<Block>,
    projector_norm: Dev,
    merging_layer: Dev,
    w_in: Dev,
    w_out: Dev,
}

impl VisionEncoder {
    /// Allocates an encoder for pictures of up to `max_patches` patches and fills it. `read` is asked for
    /// every tensor of [`VisionEncoderConfig::tensor_inventory`]. On an error nothing stays allocated.
    pub fn open<B: VisionBackend>(b: &mut B, cfg: &VisionEncoderConfig, max_patches: usize, read: &mut ReadTensor<'_>) -> Result<VisionEncoder, BackendError> {
        cfg.validate().map_err(BackendError::Invalid)?;
        let (hd, merge) = (cfg.head_dim(), cfg.spatial_merge_size * cfg.spatial_merge_size);
        if hd % 8 != 0 || hd > 128 || cfg.intermediate_size % 8 != 0 || cfg.text_hidden_size % 8 != 0 {
            let (i, t) = (cfg.intermediate_size, cfg.text_hidden_size);
            return Err(BackendError::Unsupported(format!("vision: heads of {hd} (at most 128), widths {i} and {t}: the kernels take multiples of 8")));
        }
        if max_patches < merge || max_patches > positions(cfg) * positions(cfg) {
            return Err(BackendError::Invalid(format!("vision: scratch for {max_patches} patches")));
        }
        let mut held = vec![];
        let opened = VisionEncoder::fill(b, cfg, max_patches, read, &mut held);
        if opened.is_err() {
            held.drain(..).for_each(|buf| b.free(buf));
        }
        opened.map(|encoder| VisionEncoder { held, ..encoder })
    }

    fn fill<B: VisionBackend>(
        b: &mut B,
        cfg: &VisionEncoderConfig,
        max_patches: usize,
        read: &mut ReadTensor<'_>,
        held: &mut Vec<Buf>,
    ) -> Result<VisionEncoder, BackendError> {
        let memory = VisionMemory::of(cfg, max_patches);
        let mut alloc = |b: &mut B, bytes: u64, class: MemClass| {
            let buf = b.alloc(bytes, class)?;
            held.push(buf);
            Ok::<Dev, BackendError>(buf.dev)
        };
        let mut next = alloc(b, memory.weights, MemClass::State)?;
        let angles = alloc(b, memory.angles, MemClass::State)?;
        let x = alloc(b, memory.scratch, MemClass::Scratch)?;

        let mut tensors = vec![];
        for (i, (name, shape)) in cfg.tensor_inventory().iter().enumerate() {
            let mut bytes = read(name, shape)?;
            let want = 2 * shape.iter().product::<usize>();
            if bytes.len() != want {
                return Err(BackendError::Invalid(format!("{name}: {} bytes, not the {want} of its shape in BF16", bytes.len())));
            }
            if i == 0 {
                bytes = pad_rows(&bytes, want / cfg.hidden_size, 2 * patch_row(cfg));
            }
            b.write(next, &bytes)?;
            tensors.push(next);
            next += lines(bytes.len() as u64);
        }
        // The reference's own angles, so that a device's sine cannot differ from it.
        let hd = cfg.head_dim();
        let table = (0..positions(cfg)).flat_map(|p| (0..hd / 2).map(move |pair| (p, pair))).flat_map(|(p, pair)| {
            let (sin, cos) = rope_2d_angle(pair, p, p, hd, cfg.rope_theta as f32).sin_cos();
            [cos, sin]
        });
        b.write(angles, &table.flat_map(f32::to_le_bytes).collect::<Vec<u8>>())?;

        let mut tensors = tensors.into_iter();
        let mut take = || tensors.next().expect("a tensor for every name of the inventory");
        let [x_bytes, h_bytes, _] = Regions::sizes(cfg, max_patches);
        // The fields of a struct are evaluated in the order they are written: that of the inventory.
        Ok(VisionEncoder {
            cfg: *cfg,
            max_patches,
            memory,
            held: vec![],
            angles,
            at: Regions { x, h: x + x_bytes, wide: x + x_bytes + h_bytes },
            patch_conv: take(),
            ln_pre: take(),
            blocks: (0..cfg.num_hidden_layers)
                .map(|_| Block { attention_norm: take(), wq: take(), wk: take(), wv: take(), wo: take(), ffn_norm: take(), w1: take(), w2: take(), w3: take() })
                .collect(),
            projector_norm: take(),
            merging_layer: take(),
            w_in: take(),
            w_out: take(),
        })
    }

    pub fn config(&self) -> &VisionEncoderConfig {
        &self.cfg
    }

    /// The patches of the largest picture it has room for.
    pub fn max_patches(&self) -> usize {
        self.max_patches
    }

    /// What this encoder holds of the device's memory.
    pub fn memory(&self) -> VisionMemory {
        self.memory
    }

    /// Gives the memory back.
    pub fn close<B: VisionBackend>(self, b: &mut B) {
        self.held.into_iter().for_each(|buf| b.free(buf));
    }

    /// Enqueues the pass of one picture. The rows of its image tokens, `[tokens, text_hidden_size]` in the order of the
    /// `[IMG]` of the prompt, are at the address returned until the next pass, for whatever is enqueued after this.
    /// Not inside the capture of a graph.
    pub fn encode<B: VisionBackend>(&self, b: &mut B, image: &VisionImageInput) -> Result<VisionRows, BackendError> {
        self.run(b, image, None)
    }

    /// [`VisionEncoder::encode`] that reads the rows of every stage back and shows them, as
    /// `sparkplug_core::reference::vision::encode_images_traced` does.
    pub fn encode_traced<B: VisionBackend>(&self, b: &mut B, image: &VisionImageInput, see: &mut SeeStage<'_>) -> Result<VisionRows, BackendError> {
        self.run(b, image, Some(see))
    }

    /// Writes the pixels of a picture, for a pass that [`VisionEncoder::advance`] runs. Whatever pass was under way is
    /// lost.
    pub fn begin<B: VisionBackend>(&self, b: &mut B, image: &VisionImageInput) -> Result<VisionPass, BackendError> {
        let grid = patch_grid(&self.cfg, image).map_err(BackendError::Invalid)?;
        if grid.0 * grid.1 > self.max_patches {
            return Err(BackendError::Invalid(format!("a picture of {} patches for an encoder of {}", grid.0 * grid.1, self.max_patches)));
        }
        b.write(self.at.wide, &f32_bytes(&image.chw))?;
        Ok(VisionPass { steps: self.program(grid).into_iter().peekable(), last: None })
    }

    /// Enqueues the next launches of a pass: at least one, and no more than take about `nanos` together on a device that
    /// does nothing else ([`VisionCall::nanos`]). At the end of the pass its rows, as of [`VisionEncoder::encode`].
    pub fn advance<B: VisionBackend>(&self, b: &mut B, pass: &mut VisionPass, nanos: u64) -> Result<Option<VisionRows>, BackendError> {
        let mut left = nanos;
        while let Some((call, stage)) = pass.steps.next() {
            b.launch_vision(&call)?;
            pass.last = stage.map(|(_, rows)| rows).or(pass.last);
            left = left.saturating_sub(call.nanos());
            if pass.steps.peek().is_some_and(|(next, _)| next.nanos() > left) {
                return Ok(None);
            }
        }
        Ok(pass.last)
    }

    fn run<B: VisionBackend>(&self, b: &mut B, image: &VisionImageInput, mut see: Option<&mut SeeStage<'_>>) -> Result<VisionRows, BackendError> {
        let mut last = None;
        for (call, stage) in self.begin(b, image)?.steps {
            b.launch_vision(&call)?;
            if let Some((stage, rows)) = stage {
                if let Some(see) = &mut see {
                    see(stage, &rows.read(b)?);
                }
                last = Some(rows);
            }
        }
        Ok(last.expect("the adapter's rows end a pass"))
    }

    /// The launches for a picture of `rows` by `cols` patches whose pixels are in `wide`.
    fn program(&self, (rows, cols): (usize, usize)) -> Vec<Step> {
        let (cfg, Regions { x, h, wide }) = (&self.cfg, self.at);
        let (d, i, t, s) = (cfg.hidden_size, cfg.intermediate_size, cfg.text_hidden_size, cfg.spatial_merge_size);
        let (n, m, hd) = (rows * cols, rows * cols / (s * s), cfg.head_dim());
        let linear = |x, w, y, [rows, n, k]: [usize; 3], epilogue| SpkVisLinearArgs {
            w,
            x,
            y,
            rows: rows as u32,
            n: n as u32,
            k: k as u32,
            epilogue,
            ..Default::default()
        };
        let product = |x, w, y, shape, epilogue| VisionCall::Linear(linear(x, w, y, shape, epilogue));
        let turned = |w, y| {
            let (cols, head_dim, positions) = (cols as u32, hd as u32, positions(cfg) as u32);
            VisionCall::Linear(SpkVisLinearArgs { rope: self.angles, cols, head_dim, positions, ..linear(h, w, y, [n, d, d], SPK_VIS_ROPE) })
        };
        let norm = |weight, y| VisionCall::Norm(SpkVisNormArgs { weight, x, y, rows: n as u32, d: d as u32, eps: cfg.norm_eps as f32, ..Default::default() });
        let seen = |stage, dev, rows, width| Some((stage, VisionRows { dev, rows, width }));

        let taps = patch_row(cfg);
        let patches = SpkVisUnfoldArgs {
            x: wide,
            y: h,
            rows: rows as u32,
            cols: cols as u32,
            side: cfg.patch_size as u32,
            channels: cfg.num_channels as u32,
            stride: taps as u32,
            interleaved: 0,
        };
        let mut steps: Vec<Step> = vec![
            (VisionCall::Unfold(patches), None),
            (product(h, self.patch_conv, x, [n, d, taps], SPK_VIS_NONE), seen(VisionStage::PatchEmbedding, x, n, d)),
            (norm(self.ln_pre, x), seen(VisionStage::PreNorm, x, n, d)),
        ];
        // q, k and v side by side; the gated values take the same place.
        let (q, k, v) = (wide, wide + (4 * n * d) as u64, wide + (8 * n * d) as u64);
        for (l, w) in self.blocks.iter().enumerate() {
            let attend =
                SpkVisAttendArgs { q, k, v, out: h, rows: n as u32, heads: (d / hd) as u32, head_dim: hd as u32, scale: (hd as f64).powf(-0.5) as f32 };
            steps.extend([
                (norm(w.attention_norm, h), None),
                (turned(w.wq, q), None),
                (turned(w.wk, k), None),
                (product(h, w.wv, v, [n, d, d], SPK_VIS_NONE), None),
                (VisionCall::Attend(attend), None),
                (product(h, w.wo, x, [n, d, d], SPK_VIS_ADD), None),
                (norm(w.ffn_norm, h), None),
                (VisionCall::Linear(SpkVisLinearArgs { w2: w.w3, ..linear(h, w.w1, wide, [n, i, d], SPK_VIS_GATE) }), None),
                (product(wide, w.w2, x, [n, d, i], SPK_VIS_ADD), seen(VisionStage::Layer(l + 1), x, n, d)),
            ]);
        }
        let cells = SpkVisUnfoldArgs {
            x: h,
            y: wide,
            rows: (rows / s) as u32,
            cols: (cols / s) as u32,
            side: s as u32,
            channels: d as u32,
            stride: (d * s * s) as u32,
            interleaved: 1,
        };
        let gelu = if cfg.projector_gelu_tanh_approximate { SPK_VIS_GELU_TANH } else { SPK_VIS_GELU_ERF };
        steps.extend([
            (norm(self.projector_norm, h), seen(VisionStage::ProjectorNorm, h, n, d)),
            (VisionCall::Unfold(cells), None),
            (product(wide, self.merging_layer, h, [m, d, d * s * s], SPK_VIS_NONE), seen(VisionStage::Merged, h, m, d)),
            (product(h, self.w_in, wide, [m, t, d], gelu), None),
            (product(wide, self.w_out, x, [m, t, t], SPK_VIS_NONE), seen(VisionStage::Adapter, x, m, t)),
        ]);
        steps
    }
}

/// Rows of `from` bytes with zeros behind each, up to `to` bytes.
fn pad_rows(bytes: &[u8], from: usize, to: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(bytes.len() / from * to);
    for row in bytes.chunks_exact(from) {
        out.extend_from_slice(row);
        out.resize(out.len() + to - from, 0);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    const HEADER: &str = include_str!("../include/sparkplug_vision.h");

    #[test]
    fn the_header_has_the_epilogues_and_the_entry_points() {
        let epilogues = [
            ("SPK_VIS_NONE", SPK_VIS_NONE),
            ("SPK_VIS_ADD", SPK_VIS_ADD),
            ("SPK_VIS_ROPE", SPK_VIS_ROPE),
            ("SPK_VIS_GATE", SPK_VIS_GATE),
            ("SPK_VIS_GELU_TANH", SPK_VIS_GELU_TANH),
            ("SPK_VIS_GELU_ERF", SPK_VIS_GELU_ERF),
        ];
        for (name, value) in epilogues {
            let (_, behind) = HEADER.split_once(&format!("{name} = ")).unwrap_or_else(|| panic!("no {name}"));
            assert_eq!(behind.split(|c: char| !c.is_ascii_digit()).next().unwrap().parse(), Ok(value), "{name}");
        }
        let calls = [
            VisionCall::Linear(Default::default()),
            VisionCall::Norm(Default::default()),
            VisionCall::Attend(Default::default()),
            VisionCall::Unfold(Default::default()),
        ];
        for call in calls {
            assert_eq!(HEADER.matches(&format!("SpkStatus {}(SpkRt*, ", call.name())).count(), 1, "{}", call.name());
        }
        assert_eq!(HEADER.matches("\nSpkStatus spk_").count(), calls.len());
    }

    /// The published tensors are 3,339,231,232 bytes (spec §2). The device has 16,384 more for the padded convolution, and
    /// no others: every tensor is whole lines but for the convolution's own.
    #[test]
    fn the_memory_of_the_published_encoder() {
        let cfg = VisionEncoderConfig::nemochonk_nano();
        let full = VisionMemory::of(&cfg, 110 * 110);
        assert_eq!(full.weights, 3_339_231_232 + 2048 * 4 * 2);
        assert_eq!(full.angles, 110 * 64 * 8);
        assert_eq!(full.scratch, 5 * 12_100 * 2048 * 4);
        assert_eq!(VisionMemory::of(&cfg, 38 * 38).scratch, 5 * 1_444 * 2048 * 4);
    }

    #[test]
    fn rows_are_padded_one_by_one() {
        assert_eq!(pad_rows(&[1, 2, 3, 4], 2, 3), [1, 2, 0, 3, 4, 0]);
        assert_eq!(pad_rows(&[1, 2, 3, 4], 2, 2), [1, 2, 3, 4]);
    }
}
