//! `--vision`: the image encoder of an artifact that has one, opened beside the text model (docs/P6_VISION_GPU.md).
use clap::Args;
use sparkplug_core::engine::DEFAULT_MAX_NEW_PICTURES;
use sparkplug_core::error::BackendError;
use sparkplug_core::numerics::bf16_slice_to_f32;
use sparkplug_core::picture::PictureSpec;
use sparkplug_core::reference::vision::{VisionEncoderConfig, VisionEncoderWeights};
use sparkplug_core::reference::ReferenceBackend;
use sparkplug_core::weights::{MetaKind, WeightStore, LAYER_GLOBAL};
use sparkplug_core::Tokenizer;
use sparkplug_cuda::vision::{ReadTensor, VisionMemory};
use sparkplug_format::checksum::crc32c;
use sparkplug_format::convert::vision::{config, roles};
use sparkplug_format::reader::MmapStore;
use sparkplug_format::tables::SectionKind;
use sparkplug_live::PictureBudgets;

use crate::cli::{boolean, parse_size};
use crate::fail::{Fail, Result, INVALID_ARTIFACT};

/// Pixels of the largest picture that is encoded as it comes unless `--vision-max-pixels` says otherwise: 1,036 by
/// 1,036, which are 1,369 image tokens.
pub const DEFAULT_MAX_PIXELS: u32 = 1_036 * 1_036;

#[derive(Debug, Clone, Args)]
pub struct VisionArgs {
    /// Take pictures in the messages of a request: opens the image encoder of the artifact, which has to have one
    /// (`sparkplug convert --vision`, or `--vision-from`). About 3.3 GiB of memory more. Without it a request with a
    /// picture is refused.
    #[arg(long, env = "SPARKPLUG_VISION", value_parser = boolean())]
    pub vision: bool,
    /// With `--vision`: the most pixels of a picture that reach the encoder. A larger one is scaled down, its sides
    /// alike. The default is 1,036 x 1,036 pixels; 2,371,600 is all the encoder can take. The time a picture takes and
    /// the scratch memory grow with it.
    #[arg(long, env = "SPARKPLUG_VISION_MAX_PIXELS", value_name = "PIXELS", default_value_t = DEFAULT_MAX_PIXELS)]
    pub vision_max_pixels: u32,
    /// With `--vision`: keep what the encoder makes of the pictures seen last in this much RAM, so that another question
    /// about one of them does not have it encoded again; 0 keeps nothing. A picture takes 6 KiB for each image token,
    /// 8 MiB at the default --vision-max-pixels: the default holds 31 of these.
    #[arg(long, env = "SPARKPLUG_VISION_CACHE_BUDGET", value_name = "SIZE", default_value = "256MiB", value_parser = parse_size)]
    pub vision_cache_budget: u64,
    /// With `--vision`, keep cached pictures needed before a repeated picture comes up again, and those other
    /// requests still need. Off by default.
    #[arg(long, env = "SPARKPLUG_VISION_CACHE_NEXT_USE", value_parser = boolean())]
    pub vision_cache_next_use: bool,
    /// With `--vision`: cap distinct pictures missing from the row cache after restoring the prompt prefix.
    /// The HTTP server also applies this limit to unseen image files. Later evictions or repeated encodings
    /// can increase the encoder's work.
    #[arg(long, env = "SPARKPLUG_VISION_MAX_NEW_PICTURES", value_name = "N", default_value_t = DEFAULT_MAX_NEW_PICTURES,
          value_parser = clap::value_parser!(u32).range(1..))]
    pub vision_max_new_pictures: u32,
    /// With `--vision`, count the prompt's [IMG] token for an explicitly requested repetition penalty.
    /// This can change the answer. Off by default.
    #[arg(long, env = "SPARKPLUG_VISION_REPETITION_PENALTY", value_parser = boolean())]
    pub vision_repetition_penalty: bool,
    /// With `--vision`: the RAM that the pictures of all requests together may take until the encoder has read them. A
    /// request whose files are larger than half of it is refused; one for which others leave no room is told to come again.
    #[arg(long, env = "SPARKPLUG_VISION_REQUEST_BUDGET", value_name = "SIZE", default_value = "512MiB", value_parser = parse_size)]
    pub vision_request_budget: u64,
}

impl VisionArgs {
    /// The encoder that `store` describes and the patches of its largest picture; `None` without `--vision`, or
    /// without an encoder ([`VisionArgs::check`] refuses that).
    fn encoder(&self, store: &MmapStore) -> Result<Option<(VisionEncoderConfig, usize)>> {
        let has = store.artifact().sections.iter().any(|s| s.kind() == Some(SectionKind::Vision));
        let Some(params) = store.metadata(MetaKind::Params).filter(|_| self.vision && has) else { return Ok(None) };
        let Some(cfg) = config(params)? else { return Ok(None) };
        // Whole tokens: the largest picture that is no larger than what was asked for has no part of one.
        let token = (cfg.patch_size * cfg.spatial_merge_size).pow(2);
        let side = cfg.max_image_size / (cfg.patch_size * cfg.spatial_merge_size);
        let tokens = (self.vision_max_pixels as usize / token).clamp(1, side * side);
        Ok(Some((cfg, tokens * cfg.spatial_merge_size.pow(2))))
    }

    /// Refuses `--vision` for an artifact without an encoder, or whose tokenizer has other tokens for a picture than the
    /// encoder's description, before anything is loaded.
    pub fn check(&self, store: &MmapStore, tokenizer: &dyn Tokenizer) -> Result<()> {
        if !self.vision {
            return Ok(());
        }
        let Some((cfg, _)) = self.encoder(store)? else {
            let why = "--vision: this artifact has no image encoder; `sparkplug convert --base <FILE> --vision-from <DIR> -o <FILE>` writes one that has";
            return Err(Fail::new(INVALID_ARTIFACT, why));
        };
        for (name, id) in [("[IMG]", cfg.image_token_id), ("[IMG_BREAK]", cfg.image_break_token_id), ("[IMG_END]", cfg.image_end_token_id)] {
            if tokenizer.special(name) != Some(id) {
                return Err(Fail::new(
                    INVALID_ARTIFACT,
                    format!("--vision: {name} is token {id} for the image encoder, and {:?} in the tokenizer", tokenizer.special(name)),
                ));
            }
        }
        Ok(())
    }

    /// What the encoder takes of the machine's memory, and what there may be of pictures beside it. `None` without one.
    pub fn memory(&self, store: &MmapStore) -> Option<(u64, PictureBudgets)> {
        let (cfg, max_patches) = self.encoder(store).ok()??;
        let spec = PictureSpec::of(&cfg, max_patches);
        let pixels = spec.max_tokens as u64 * (spec.stride as u64).pow(2);
        // With it the rows of a picture on their way into the prompt, and the numbers they are taken by.
        let encoder = VisionMemory::of(&cfg, max_patches).total() + spec.max_tokens as u64 * (2 * spec.width as u64 + 4);
        // Three FP32 numbers for each pixel of the one that the encoder is given.
        let requests = self.vision_request_budget.saturating_add(12 * pixels);
        Some((encoder, PictureBudgets { kept: self.vision_cache_budget, requests }))
    }

    /// Opens the encoder with `open`, which asks for the tensors one by one. Each is held against its checksum.
    pub fn open_on(
        &self,
        store: &MmapStore,
        open: impl FnOnce(&VisionEncoderConfig, usize, &mut ReadTensor<'_>) -> std::result::Result<(), BackendError>,
    ) -> Result<()> {
        let Some((cfg, max_patches)) = self.encoder(store)? else { return Ok(()) };
        let t = std::time::Instant::now();
        let mut roles = roles(&cfg).into_iter();
        open(&cfg, max_patches, &mut |name, _| {
            let (role, layer) = roles.next().ok_or_else(|| BackendError::Invalid(format!("{name}: no role")))?;
            let tensor = store.tensor(role, (layer != LAYER_GLOBAL).then_some(layer)).map_err(|e| BackendError::Invalid(format!("{name}: {e}")))?;
            if tensor.desc.name != name || crc32c(tensor.host) != tensor.desc.crc32c {
                return Err(BackendError::Invalid(format!("{name}: not the tensor that the artifact says it is")));
            }
            Ok(tensor.host.to_vec())
        })?;
        let spec = PictureSpec::of(&cfg, max_patches);
        tracing::info!(max_image_tokens = spec.max_tokens, elapsed_s = t.elapsed().as_secs_f64(), "image encoder opened");
        Ok(())
    }

    /// The same for the reference backend, which has the encoder in FP32.
    pub fn open_reference(&self, store: &MmapStore, backend: &mut ReferenceBackend) -> Result<()> {
        self.open_on(store, |cfg, max_patches, read| {
            let inventory = cfg.tensor_inventory();
            let tensors: std::result::Result<Vec<_>, BackendError> = inventory.iter().map(|(name, shape)| Ok(bf16_slice_to_f32(&read(name, shape)?))).collect();
            let tensors = tensors?;
            let weights = VisionEncoderWeights::of(cfg, tensors).map_err(BackendError::Invalid)?;
            backend.open_pictures(*cfg, weights, max_patches)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The words of the help and of the engine's constant: what a picture of the default size takes, and how many the
    /// default holds.
    #[test]
    fn the_default_budget_is_the_engines_and_holds_what_the_help_says() {
        #[derive(clap::Parser)]
        struct Cli {
            #[command(flatten)]
            vision: VisionArgs,
        }
        let vision = <Cli as clap::Parser>::parse_from(["x"]).vision;
        assert_eq!(vision.vision_cache_budget, sparkplug_core::engine::DEFAULT_PICTURE_CACHE);
        assert_eq!(vision.vision_request_budget, sparkplug_server::DEFAULT_PICTURE_BUDGET);
        let cfg = VisionEncoderConfig::nemochonk_nano();
        let rows = |pixels: usize| (pixels / 28 / 28) as u64 * 2 * cfg.text_hidden_size as u64;
        let default = rows(DEFAULT_MAX_PIXELS as usize);
        assert_eq!((default, default >> 20, vision.vision_cache_budget / default), (8_411_136, 8, 31));
        assert_eq!(vision.vision_cache_budget / rows(cfg.max_image_size.pow(2)), 14);
        // As many new pictures of the default size as the longest context has room for, a break behind each row of 37.
        let tokens = DEFAULT_MAX_PIXELS / 28 / 28 + 37;
        assert_eq!((tokens, 131_072 / tokens), (1_406, 93));
        assert!(vision.vision_max_new_pictures >= 131_072 / tokens);
    }
}
