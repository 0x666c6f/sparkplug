//! What the two tests of the image encoder share: small encoders with seeded weights and pictures.
use sparkplug_core::error::BackendError;
use sparkplug_core::numerics::{bf16_slice_to_f32, f32_to_bf16_bytes};
use sparkplug_core::reference::vision::{VisionEncoderConfig, VisionEncoderWeights, VisionImageInput};
use sparkplug_cuda::vision::{VisionBackend, VisionEncoder};

/// Width 32 in 2 heads of 16, 2 layers, patches of 4 merged 2 by 2, an adapter into 24: the shapes of the reference's
/// own tests.
pub fn tiny() -> VisionEncoderConfig {
    VisionEncoderConfig {
        hidden_size: 32,
        intermediate_size: 48,
        num_hidden_layers: 2,
        num_attention_heads: 2,
        patch_size: 4,
        max_image_size: 32,
        text_hidden_size: 24,
        ..VisionEncoderConfig::nemochonk_nano()
    }
}

/// Seeded weights as a checkpoint has them: BF16, for the device in bytes and for the reference widened again.
pub struct Weights {
    pub bytes: Vec<Vec<u8>>,
    pub reference: VisionEncoderWeights,
}

pub fn weights(cfg: &VisionEncoderConfig, seed: u64) -> Weights {
    let mut reference = VisionEncoderWeights::synthetic(cfg, seed);
    let bytes: Vec<Vec<u8>> = reference.tensors().into_iter().map(f32_to_bf16_bytes).collect();
    let mut rounded = bytes.iter().map(|b| bf16_slice_to_f32(b));
    let mut next = || rounded.next().unwrap();
    (reference.patch_conv, reference.ln_pre) = (next(), next());
    for l in &mut reference.layers {
        for tensor in [&mut l.attention_norm, &mut l.wq, &mut l.wk, &mut l.wv, &mut l.wo, &mut l.ffn_norm, &mut l.w1, &mut l.w2, &mut l.w3] {
            *tensor = next();
        }
    }
    (reference.pre_mm_projector_norm, reference.merging_layer) = (next(), next());
    (reference.adapter_w_in, reference.adapter_w_out) = (next(), next());
    Weights { bytes, reference }
}

pub fn open<B: VisionBackend>(b: &mut B, cfg: &VisionEncoderConfig, weights: &Weights, max_patches: usize) -> Result<VisionEncoder, BackendError> {
    let mut next = weights.bytes.iter();
    VisionEncoder::open(b, cfg, max_patches, &mut |_, _| Ok(next.next().unwrap().clone()))
}

/// Pictures of whole cells: `(cells high, cells wide)`.
pub fn pictures(cfg: &VisionEncoderConfig, cells: &[(usize, usize)]) -> Vec<VisionImageInput> {
    let side = cfg.patch_size * cfg.spatial_merge_size;
    cells.iter().zip(1..).map(|(&(h, w), seed)| VisionImageInput::synthetic(h * side, w * side, cfg.num_channels, seed)).collect()
}
