//! The tiny checkpoint with an image encoder: the text model of [`super::write_checkpoint`], weight for weight, a
//! tokenizer that has the three tokens of a picture, and an encoder of two layers in a shard of its own.
use std::path::{Path, PathBuf};

use sparkplug_core::reference::vision::VisionEncoderConfig;
use sparkplug_core::RecipeId;

use super::{Rng, Tensors, TinyPaths, D, N_SPECIAL, SPECIALS};
use crate::convert::{convert, safetensors, ConvertOptions, ConvertReport};
use crate::FormatError;

/// The special tokens: [`SPECIALS`] with a picture's three, whose ids are not the reference tokenizer's.
pub const VISION_SPECIALS: [&str; N_SPECIAL + 2] = {
    let mut all = ["[IMG_BREAK]"; N_SPECIAL + 2];
    let mut i = 0;
    while i < N_SPECIAL {
        all[i] = SPECIALS[i];
        i += 1;
    }
    all[IMG as usize] = "[IMG]";
    all[END as usize] = "[IMG_END]";
    all
};
pub const IMG: u32 = 10;
pub const BREAK: u32 = 16;
pub const END: u32 = 17;

/// Patches of 4 pixels, merged 2 by 2: a token has 8 pixels a side, and a side at most 8 tokens.
pub fn config() -> VisionEncoderConfig {
    VisionEncoderConfig {
        hidden_size: 32,
        intermediate_size: 64,
        num_hidden_layers: 2,
        num_attention_heads: 2,
        num_channels: 3,
        patch_size: 4,
        spatial_merge_size: 2,
        max_image_size: 64,
        text_hidden_size: D,
        rope_theta: 10000.0,
        norm_eps: 1e-5,
        projector_gelu_tanh_approximate: true,
        image_token_id: IMG,
        image_break_token_id: BREAK,
        image_end_token_id: END,
    }
}

/// `params.json` of the text model with the encoder's description.
pub fn params_json() -> String {
    let c = config();
    let mut v: serde_json::Value = serde_json::from_str(&super::params_json()).expect("JSON");
    v["vision_encoder"] = serde_json::json!({
        "image_token_id": IMG, "image_break_token_id": BREAK, "image_end_token_id": END,
        "intermediate_size": c.intermediate_size, "num_hidden_layers": c.num_hidden_layers, "num_attention_heads": c.num_attention_heads,
        "mm_projector_id": "patch_merge", "spatial_merge_size": c.spatial_merge_size, "hidden_size": c.hidden_size,
        "num_channels": c.num_channels, "image_size": c.max_image_size, "max_image_size": c.max_image_size, "patch_size": c.patch_size,
        "rope_theta": c.rope_theta, "add_pre_mm_projector_layer_norm": true, "adapter_bias": false, "projector_gelu_tanh_approximate": true,
    });
    serde_json::to_string_pretty(&v).expect("JSON")
}

/// Writes the checkpoint. The encoder alone, as [`crate::convert::vision::add`] needs it, is in the directory returned.
pub fn write_checkpoint(dir: &Path, seed: u64) -> Result<(TinyPaths, PathBuf), FormatError> {
    let paths = super::write_checkpoint(dir, seed)?;
    let mut t = Tensors { list: vec![], rng: Rng::new(seed ^ 0x1A6E) };
    for (name, shape) in config().tensor_inventory() {
        match shape.len() {
            1 => t.norm(&name, shape[0]),
            // Rows of about length 1, as the text model's matrices have them.
            _ => t.normal(&name, &shape, 0.0, 1.0 / (shape[1..].iter().product::<usize>() as f32).sqrt()),
        }
    }
    let alone = dir.join("tiny-vision");
    std::fs::create_dir_all(&alone).map_err(|e| FormatError::io(alone.display(), e))?;
    let shard = safetensors::encode(&t.list);
    let files = [
        (paths.checkpoint.join("consolidated-00002-of-00002.safetensors"), shard.clone()),
        (paths.checkpoint.join("params.json"), params_json().into_bytes()),
        (paths.checkpoint.join("tekken.json"), super::tekken_json_with(&VISION_SPECIALS).into_bytes()),
        (alone.join("consolidated-vision.safetensors"), shard),
        (alone.join("params.json"), params_json().into_bytes()),
    ];
    for (path, bytes) in files {
        std::fs::write(&path, bytes).map_err(|e| FormatError::io(path.display(), e))?;
    }
    Ok((paths, alone))
}

/// Generates the checkpoint and converts it with recipe `mxfp4` (reproducible, verified), with the encoder or without.
pub fn build_artifact(dir: &Path, seed: u64, vision: bool) -> Result<(PathBuf, ConvertReport), FormatError> {
    let (paths, alone) = write_checkpoint(dir, seed)?;
    let mut o = ConvertOptions::new(&paths.checkpoint, dir.join(if vision { "tiny-with-vision.splug" } else { "tiny-without-vision.splug" }));
    o.shortlist = Some(paths.shortlist);
    o.recipe = RecipeId::MXFP4;
    (o.vision, o.reproducible, o.force, o.threads) = (vision, true, true, Some(2));
    Ok((alone, convert(&o)?))
}
