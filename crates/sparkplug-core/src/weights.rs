//! The weight store seam (S3 on the reader side): roles, formats, descriptors and `WeightStore`
//! (ARCHITECTURE.md §3.3, WEIGHT_FORMAT.md §3.3, §4.1, §6).
use crate::error::WeightError;
use crate::ids::{ArchId, BlockIdx, RecipeId};

/// What a tensor is for (WEIGHT_FORMAT.md §4.1). Values are stored as `u16` in the artifact.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(u16)]
pub enum TensorRole {
    EmbedTok = 0x0001,
    FinalNorm = 0x0002,
    ResidMixerNorm = 0x0010,
    ResidMixerLogits = 0x0011,
    ResidFfnNorm = 0x0012,
    ResidFfnLogits = 0x0013,
    MoeShortcut = 0x0014,
    GdpWqkvGate = 0x0020,
    GdpDecayBeta = 0x0021,
    GdpConv = 0x0022,
    GdpDecayParams = 0x0023,
    GdpOnorm = 0x0024,
    GdpOproj = 0x0025,
    DsaQkv = 0x0030,
    DsaOproj = 0x0031,
    DsaIdxWq = 0x0032,
    DsaIdxWkWp = 0x0033,
    DsaIdxQnorm = 0x0034,
    DsaIdxKnorm = 0x0035,
    MlpW1 = 0x0040,
    MlpW2 = 0x0041,
    /// The up projection of a SwiGLU MLP (`MLP_W1` is its gate, `MLP_W2` its down projection).
    MlpW3 = 0x0042,
    MoeGate = 0x0050,
    MoeRouterBias = 0x0051,
    MoeLatentDown = 0x0052,
    MoeLatentNorm = 0x0053,
    MoeLatentUp = 0x0054,
    MoeSharedW1 = 0x0055,
    MoeSharedW2 = 0x0056,
    MoeExperts = 0x0057,
    HeadInt4 = 0x0060,
    HeadQ2Codes = 0x0061,
    HeadQ2Params = 0x0062,
    MtpNorms = 0x0070,
    MtpEagle = 0x0071,
    MtpDraftHead = 0x0072,
    MtpShortlistIds = 0x0073,
    MtpIdxNorms = 0x0074,
    /// EAGLE-3 3-tap fusion `[d_model, 3·d_model]` of the MTP drafter (ADR-013): the trunk's tap
    /// hidden states `[u(t₀) ‖ u(t₁) ‖ u(h_final)]` → a residual added to the drafter's hidden input.
    MtpFc3Tap = 0x0075,
    /// RAW_U32 `[n_taps]`: the trunk layers whose outputs the 3-tap drafter reads (ADR-013).
    MtpTaps = 0x0076,
    /// GQA attention: `[(q_heads + 2·kv_heads)·head_dim, d_model]`, the q heads, then the k heads,
    /// then the v heads; the rows of each q and k head in the rotate-half RoPE order.
    AttnQkv = 0x0080,
    /// `[d_model, q_heads·head_dim]`.
    AttnOproj = 0x0081,
    /// RAW_F32 `[head_dim / 2]`: the RoPE inverse frequencies, scaling included (global).
    RopeInvFreq = 0x0082,
    /// The gated residual before a mixer (Qwen4 MoE, ADR-014 §3.1; WEIGHT_FORMAT.md §4.6 has the
    /// shapes of this role and of those below). `W_in`, then a row per stream for its gain.
    ResidMixerMixIn = 0x00A0,
    /// `W_out`: row `b·i + s` weighs element `i` of stream `s` of `b`.
    ResidMixerMixOut = 0x00A1,
    ResidFfnMixIn = 0x00A2,
    ResidFfnMixOut = 0x00A3,
    /// The last mix, before the head: it has no gains.
    FinalMixIn = 0x00A4,
    FinalMixOut = 0x00A5,
    /// The norm weights of a q head and of a k head, in the row order of `ATTN_QKV`.
    AttnQkNorm = 0x00A6,
    /// The sparse attention's index: its q heads, then its key.
    AttnIdxQk = 0x00A7,
    AttnIdxNorm = 0x00A8,
    /// The n-gram layer: a key per stream and the value they share, from a token's rows of the table.
    NgramProj = 0x00A9,
    NgramNorms = 0x00AA,
    NgramConv = 0x00AB,
    NgramTable = 0x00AC,
    /// The draft layer's projections of the next token's embedding and of the streams.
    DraftProj = 0x00AD,
    DraftNorms = 0x00AE,
    /// The DFlash-2 drafter (docs/MUSE_W7.md §4); its layers count from 0. `[d_model, taps · d_model]`:
    /// the outputs of the tapped layers of the target, side by side, to the drafter's context.
    DflashTapProj = 0x00C0,
    /// `[2, d_model]`: the norm of the context, then the one before the head.
    DflashNorms = 0x00C1,
    /// `[(q_heads + 2·kv_heads)·head_dim, d_model]`, the rows as in `ATTN_QKV`.
    DflashQkv = 0x00C2,
    /// RAW_F32 `[2, head_dim]`: the norm weights that the q heads share, then the k heads'.
    DflashQkNorm = 0x00C3,
    DflashOproj = 0x00C4,
    /// `[2, d_model]`: the norms before the attention and before the MLP.
    DflashLayerNorms = 0x00C5,
    /// The SwiGLU's gate, up and down projections.
    DflashW1 = 0x00C6,
    DflashW3 = 0x00C7,
    DflashW2 = 0x00C8,
    /// `[2, 2, taps, d_model]`: the fixed part of the convolutions around the attention and around the
    /// MLP, each before and after it.
    DflashConvBase = 0x00C9,
    /// `[2 · 2 · taps · groups, d_model]`: the projections to their other part, the attention's first.
    DflashConvProj = 0x00CA,
    /// The candidate selector: `[rank, d_model]`, and two tables `[vocab, rank]`.
    DflashSelHidden = 0x00CB,
    DflashSelBefore = 0x00CC,
    DflashSelAfter = 0x00CD,
    /// The image encoder (docs/P6_PIXTRAL_VISION_SPEC.md §2), as its checkpoint has it; its layers count from 0.
    /// `[width, channels, patch, patch]`.
    VisionPatchConv = 0x00E0,
    VisionLnPre = 0x00E1,
    VisionAttnNorm = 0x00E2,
    VisionWq = 0x00E3,
    VisionWk = 0x00E4,
    VisionWv = 0x00E5,
    VisionWo = 0x00E6,
    VisionFfnNorm = 0x00E7,
    VisionW1 = 0x00E8,
    VisionW2 = 0x00E9,
    VisionW3 = 0x00EA,
    /// The norm before the 2 by 2 merger, the merger, and the adapter into the text model's width.
    VisionProjNorm = 0x00EB,
    VisionMerger = 0x00EC,
    VisionAdapterIn = 0x00ED,
    VisionAdapterOut = 0x00EE,
}

impl TensorRole {
    pub const ALL: [TensorRole; 87] = [
        TensorRole::EmbedTok,
        TensorRole::FinalNorm,
        TensorRole::ResidMixerNorm,
        TensorRole::ResidMixerLogits,
        TensorRole::ResidFfnNorm,
        TensorRole::ResidFfnLogits,
        TensorRole::MoeShortcut,
        TensorRole::GdpWqkvGate,
        TensorRole::GdpDecayBeta,
        TensorRole::GdpConv,
        TensorRole::GdpDecayParams,
        TensorRole::GdpOnorm,
        TensorRole::GdpOproj,
        TensorRole::DsaQkv,
        TensorRole::DsaOproj,
        TensorRole::DsaIdxWq,
        TensorRole::DsaIdxWkWp,
        TensorRole::DsaIdxQnorm,
        TensorRole::DsaIdxKnorm,
        TensorRole::MlpW1,
        TensorRole::MlpW2,
        TensorRole::MlpW3,
        TensorRole::MoeGate,
        TensorRole::MoeRouterBias,
        TensorRole::MoeLatentDown,
        TensorRole::MoeLatentNorm,
        TensorRole::MoeLatentUp,
        TensorRole::MoeSharedW1,
        TensorRole::MoeSharedW2,
        TensorRole::MoeExperts,
        TensorRole::HeadInt4,
        TensorRole::HeadQ2Codes,
        TensorRole::HeadQ2Params,
        TensorRole::MtpNorms,
        TensorRole::MtpEagle,
        TensorRole::MtpDraftHead,
        TensorRole::MtpShortlistIds,
        TensorRole::MtpIdxNorms,
        TensorRole::MtpFc3Tap,
        TensorRole::MtpTaps,
        TensorRole::AttnQkv,
        TensorRole::AttnOproj,
        TensorRole::RopeInvFreq,
        TensorRole::ResidMixerMixIn,
        TensorRole::ResidMixerMixOut,
        TensorRole::ResidFfnMixIn,
        TensorRole::ResidFfnMixOut,
        TensorRole::FinalMixIn,
        TensorRole::FinalMixOut,
        TensorRole::AttnQkNorm,
        TensorRole::AttnIdxQk,
        TensorRole::AttnIdxNorm,
        TensorRole::NgramProj,
        TensorRole::NgramNorms,
        TensorRole::NgramConv,
        TensorRole::NgramTable,
        TensorRole::DraftProj,
        TensorRole::DraftNorms,
        TensorRole::DflashTapProj,
        TensorRole::DflashNorms,
        TensorRole::DflashQkv,
        TensorRole::DflashQkNorm,
        TensorRole::DflashOproj,
        TensorRole::DflashLayerNorms,
        TensorRole::DflashW1,
        TensorRole::DflashW3,
        TensorRole::DflashW2,
        TensorRole::DflashConvBase,
        TensorRole::DflashConvProj,
        TensorRole::DflashSelHidden,
        TensorRole::DflashSelBefore,
        TensorRole::DflashSelAfter,
        TensorRole::VisionPatchConv,
        TensorRole::VisionLnPre,
        TensorRole::VisionAttnNorm,
        TensorRole::VisionWq,
        TensorRole::VisionWk,
        TensorRole::VisionWv,
        TensorRole::VisionWo,
        TensorRole::VisionFfnNorm,
        TensorRole::VisionW1,
        TensorRole::VisionW2,
        TensorRole::VisionW3,
        TensorRole::VisionProjNorm,
        TensorRole::VisionMerger,
        TensorRole::VisionAdapterIn,
        TensorRole::VisionAdapterOut,
    ];

    pub fn from_u16(v: u16) -> Option<TensorRole> {
        TensorRole::ALL.iter().copied().find(|r| *r as u16 == v)
    }

    /// Whether the tensor is the image encoder's, which only a server that takes pictures reads.
    pub fn is_vision(self) -> bool {
        (TensorRole::VisionPatchConv as u16..=TensorRole::VisionAdapterOut as u16).contains(&(self as u16))
    }
}

/// How a tensor's bytes are laid out (WEIGHT_FORMAT.md §6).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u16)]
pub enum TensorFormat {
    RawBf16 = 1,
    RawF32 = 2,
    RawU32 = 3,
    /// E4M3 codes with one scale for the whole tensor: `aux` holds its FP32 bits.
    RawE4M3 = 4,
    Int4G32T16 = 16,
    Mxfp8T16 = 17,
    W25Q2 = 18,
    Mxfp4 = 19,
    Q2G64Codes = 20,
    Q2G64Params = 21,
    /// An `MXFP4` expert record followed by its scales in MXFP4-S2 form: a base exponent and
    /// 2-bit deltas per row (ADR-013, crate `sparkplug-mxfp4s2`).
    Mxfp4S2 = 22,
    /// A SwiGLU expert's E4M3 codes as released, with an FP32 scale per block of 128 × 128
    /// ([`crate::layouts::fp8_expert_decode`]).
    Fp8B128 = 23,
    /// 4-bit codes as released, with an FP16 scale and a fractional FP16 offset per row and 256 columns:
    /// tiles of 16 rows for a matrix, of one row for a table ([`crate::layouts::packed_int4`]).
    PackedInt4G256 = 24,
    /// A SwiGLU expert's E2M1 codes as released, with an E4M3 scale per 16 columns of a row and an FP32
    /// one per matrix ([`crate::layouts::ExpertGeom::nvfp4_expert_decode`]).
    Nvfp4 = 25,
}

impl TensorFormat {
    pub fn from_u16(v: u16) -> Option<TensorFormat> {
        use TensorFormat::*;
        [RawBf16, RawF32, RawU32, RawE4M3, Int4G32T16, Mxfp8T16, W25Q2, Mxfp4, Q2G64Codes, Q2G64Params, Mxfp4S2, Fp8B128, PackedInt4G256, Nvfp4]
            .into_iter()
            .find(|f| *f as u16 == v)
    }

    pub fn name(self) -> &'static str {
        use TensorFormat::*;
        match self {
            RawBf16 => "RAW_BF16",
            RawF32 => "RAW_F32",
            RawU32 => "RAW_U32",
            RawE4M3 => "RAW_E4M3",
            Int4G32T16 => "INT4G32_T16",
            Mxfp8T16 => "MXFP8_T16",
            W25Q2 => "W25Q2",
            Mxfp4 => "MXFP4",
            Q2G64Codes => "Q2G64_CODES",
            Q2G64Params => "Q2G64_PARAMS",
            Mxfp4S2 => "MXFP4_S2",
            Fp8B128 => "FP8B128",
            PackedInt4G256 => "PACKED_INT4G256",
            Nvfp4 => "NVFP4",
        }
    }

    pub fn is_tiled(self) -> bool {
        matches!(self, TensorFormat::Int4G32T16 | TensorFormat::Mxfp8T16 | TensorFormat::PackedInt4G256)
    }

    pub fn is_expert(self) -> bool {
        matches!(self, TensorFormat::W25Q2 | TensorFormat::Mxfp4 | TensorFormat::Mxfp4S2 | TensorFormat::Fp8B128 | TensorFormat::Nvfp4)
    }
}

/// Global tensors carry this layer value.
pub const LAYER_GLOBAL: u16 = 0xFFFF;

/// The 128-byte tensor descriptor of WEIGHT_FORMAT.md §3.3, decoded.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorDesc {
    pub name: String,
    pub role: u16,
    pub layer: u16,
    pub format: u16,
    pub section_index: u16,
    pub rank: u16,
    pub offset: u64,
    pub bytes: u64,
    pub shape: [u32; 4],
    pub group: u32,
    pub tile_rows: u32,
    pub stride_bytes: u64,
    pub sub_offsets: [u64; 4],
    pub aux: u64,
    pub crc32c: u32,
    pub flags: u32,
}

impl TensorDesc {
    pub fn role(&self) -> Option<TensorRole> {
        TensorRole::from_u16(self.role)
    }
    pub fn format(&self) -> Option<TensorFormat> {
        TensorFormat::from_u16(self.format)
    }
    pub fn layer(&self) -> Option<BlockIdx> {
        (self.layer != LAYER_GLOBAL).then_some(self.layer)
    }
    /// The dimensions that the descriptor has: `rank` of them, and of a damaged one no more than there are places.
    pub fn dims(&self) -> &[u32] {
        &self.shape[..(self.rank as usize).min(self.shape.len())]
    }
}

/// Metadata blobs of the artifact (section kinds 1–4).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MetaKind {
    Params,
    TokenizerJson,
    TokTab,
    Provenance,
}

/// Where the weights live and how a kernel reaches them (WEIGHT_FORMAT.md §7.3).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Residency {
    Registered,
    Pageable,
    Pinned,
    Device,
    /// Hot sections in device memory, the others read zero-copy from the page cache (M0 spike).
    Hybrid,
    /// Host memory only; the reference backend reads it directly.
    HostOnly,
}

impl Residency {
    pub fn name(self) -> &'static str {
        match self {
            Residency::Registered => "registered",
            Residency::Pageable => "pageable",
            Residency::Pinned => "pinned",
            Residency::Device => "device",
            Residency::Hybrid => "hybrid",
            Residency::HostOnly => "host",
        }
    }
}

/// A tensor as seen by an architecture binding.
#[derive(Debug, Clone, Copy)]
pub struct TensorView<'a> {
    pub desc: &'a TensorDesc,
    /// Readable by the CPU; empty for device residency.
    pub host: &'a [u8],
    /// The address a kernel dereferences. For `HostOnly` this is the host address of `host`,
    /// which is what the reference backend dereferences after `Backend::adopt`.
    pub device_addr: u64,
}

/// A contiguous host region the backend must be able to address (`Backend::adopt`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HostRegion {
    pub addr: u64,
    pub bytes: u64,
}

/// The artifact behind one interface: "give me the tensor for this role in this block".
pub trait WeightStore: Send + Sync {
    fn arch_id(&self) -> ArchId;
    fn recipe(&self) -> RecipeId;
    /// The tensor for a role in a block (`layer = None` for model-wide tensors).
    fn tensor(&self, role: TensorRole, layer: Option<BlockIdx>) -> Result<TensorView<'_>, WeightError>;
    fn tensors(&self) -> &[TensorDesc];
    fn metadata(&self, kind: MetaKind) -> Option<&[u8]>;
    fn residency(&self) -> Residency;
    fn total_bytes(&self) -> u64;
    /// The payload region a backend must adopt before kernels may read tensors (host residency).
    fn payload_region(&self) -> HostRegion;
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `rank` is a field of a file: one that says more than the four places there are has those four, and no panic.
    #[test]
    fn a_rank_beyond_the_shape_has_the_dimensions_there_are() {
        let d = |rank| TensorDesc {
            name: String::new(),
            role: 0,
            layer: LAYER_GLOBAL,
            format: 0,
            section_index: 0,
            rank,
            offset: 0,
            bytes: 0,
            shape: [2, 3, 5, 7],
            group: 0,
            tile_rows: 0,
            stride_bytes: 0,
            sub_offsets: [0; 4],
            aux: 0,
            crc32c: 0,
            flags: 0,
        };
        assert_eq!((d(0).dims(), d(2).dims(), d(4).dims()), (&[][..], &[2, 3][..], &[2, 3, 5, 7][..]));
        assert_eq!((d(5).dims(), d(u16::MAX).dims()), (&[2, 3, 5, 7][..], &[2, 3, 5, 7][..]));
    }

    #[test]
    fn role_and_format_codes_round_trip() {
        for r in TensorRole::ALL {
            assert_eq!(TensorRole::from_u16(r as u16), Some(r));
        }
        assert_eq!(TensorRole::from_u16(0x0057), Some(TensorRole::MoeExperts));
        assert_eq!(TensorRole::from_u16(0x0099), None);
        assert_eq!(TensorFormat::from_u16(18), Some(TensorFormat::W25Q2));
        assert_eq!(TensorFormat::from_u16(5), None);
        assert!(TensorFormat::Mxfp8T16.is_tiled() && TensorFormat::Mxfp4.is_expert());
        assert_eq!(TensorRole::from_u16(0x0075), Some(TensorRole::MtpFc3Tap));
        assert_eq!(TensorRole::from_u16(0x0076), Some(TensorRole::MtpTaps));
        assert_eq!(TensorFormat::from_u16(22), Some(TensorFormat::Mxfp4S2));
        assert!(TensorFormat::Mxfp4S2.is_expert() && !TensorFormat::Mxfp4S2.is_tiled());
        assert_eq!(TensorFormat::Mxfp4S2.name(), "MXFP4_S2");
        assert_eq!((TensorRole::from_u16(0x00A0), TensorRole::from_u16(0x00AE)), (Some(TensorRole::ResidMixerMixIn), Some(TensorRole::DraftNorms)));
        assert_eq!((TensorFormat::from_u16(4), TensorFormat::from_u16(23)), (Some(TensorFormat::RawE4M3), Some(TensorFormat::Fp8B128)));
        assert!(TensorFormat::Fp8B128.is_expert() && !TensorFormat::RawE4M3.is_expert() && !TensorFormat::RawE4M3.is_tiled());
        assert_eq!((TensorRole::from_u16(0x00C0), TensorRole::from_u16(0x00CD)), (Some(TensorRole::DflashTapProj), Some(TensorRole::DflashSelAfter)));
        assert_eq!(TensorFormat::from_u16(24), Some(TensorFormat::PackedInt4G256));
        assert!(TensorFormat::PackedInt4G256.is_tiled() && !TensorFormat::PackedInt4G256.is_expert());
        assert_eq!((TensorFormat::from_u16(25), TensorFormat::Nvfp4.name()), (Some(TensorFormat::Nvfp4), "NVFP4"));
        assert!(TensorFormat::Nvfp4.is_expert() && !TensorFormat::Nvfp4.is_tiled());
    }
}
