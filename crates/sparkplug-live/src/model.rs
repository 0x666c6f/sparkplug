//! What the weights are for, and how many bytes a step reads.
use std::collections::BTreeMap;

use sparkplug_core::engine::{EngineConfig, ModelInfo};
use sparkplug_core::weights::TensorDesc;
use sparkplug_core::StateGeometry;

use crate::rates::SECOND;
use crate::schema::{EngineFacts, Integrity, MoeFacts, WeightPart, Weights};

/// Memory bandwidth of a GB10: of the data sheet, and the most that a program has read on one.
pub const GB10_PEAK_BYTES_PER_S: f64 = 273e9;
pub const GB10_SUSTAINED_BYTES_PER_S: f64 = 233e9;

const EXPERTS: &str = "experts";
const DRAFTER_EXPERTS: &str = "drafter_experts";
const EMBEDDING: &str = "embedding";
const HEAD: &str = "lm_head";
const SCREEN: &str = "head_screen";
const DRAFTER: &str = "drafter";
const DRAFTER_DFLASH: &str = "drafter_dflash";
const NGRAM_TABLE: &str = "ngram_table";
const IMAGE_ENCODER: &str = "image_encoder";

/// The component a tensor belongs to, by the number of its role (WEIGHT_FORMAT.md §4): the file fixes that, and a role may be newer
/// than the engine's list of names. The drafter's tensors have the roles of the trunk's; the layer behind the last block tells them
/// apart.
fn component(t: &TensorDesc, n_blocks: u16) -> &'static str {
    const MOE_EXPERTS: u16 = 0x57;
    // Its layers are its own blocks, not the trunk's.
    if (0xE0..=0xEE).contains(&t.role) {
        return IMAGE_ENCODER;
    }
    if t.layer().is_some_and(|layer| layer >= n_blocks) {
        return if t.role == MOE_EXPERTS { DRAFTER_EXPERTS } else { DRAFTER };
    }
    match t.role {
        MOE_EXPERTS => EXPERTS,
        0x01 => EMBEDDING,
        0x02 | 0x10..=0x14 => "norms",
        0x20..=0x25 => "gdp",
        0x30..=0x35 => "dsa",
        0x40..=0x42 => "dense_mlp",
        0x50..=0x51 => "routers",
        0x52..=0x54 => "latent",
        0x55..=0x56 => "shared_experts",
        0x60 => HEAD,
        0x61..=0x62 => SCREEN,
        0x70..=0x76 | 0xAD..=0xAE => DRAFTER,
        0xC0..=0xCD => DRAFTER_DFLASH,
        0x80..=0x82 | 0xA6..=0xA8 => "attention",
        0xA0..=0xA5 => "residual",
        0xA9..=0xAB => "ngram",
        0xAC => NGRAM_TABLE,
        _ => "other",
    }
}

impl Weights {
    /// The weights by component, block and format. `n_blocks` is the architecture's: what lies behind them is the drafter.
    /// `integrity` says that every tensor matched its checksum when it was loaded; whoever knows better replaces it.
    pub fn of(tensors: &[TensorDesc], n_blocks: u16, file_bytes: u64) -> Weights {
        let mut parts: BTreeMap<(&str, Option<u32>, &str), (u32, u64)> = BTreeMap::new();
        for t in tensors {
            let key = (component(t, n_blocks), t.layer().map(u32::from), t.format().map_or("unknown", |f| f.name()));
            let part = parts.entry(key).or_default();
            *part = (part.0 + 1, part.1 + t.bytes);
        }
        let part = |((component, block, format), (tensors, bytes)): ((&str, _, &str), _)| WeightPart {
            component: component.into(),
            block,
            format: format.into(),
            tensors,
            bytes,
        };
        Weights {
            file_bytes,
            bytes: tensors.iter().map(|t| t.bytes).sum(),
            tensors: tensors.len() as u32,
            parts: parts.into_iter().map(part).collect(),
            integrity: Integrity { matched_at_start: tensors.len() as u32, ..Default::default() },
        }
    }

    /// Bytes by component and format, the largest first.
    pub fn components(&self) -> Vec<(&str, &str, u64)> {
        let mut sums: BTreeMap<(&str, &str), u64> = BTreeMap::new();
        self.parts.iter().for_each(|p| *sums.entry((&p.component, &p.format)).or_default() += p.bytes);
        let mut out: Vec<_> = sums.into_iter().map(|((c, f), bytes)| (c, f, bytes)).collect();
        out.sort_by_key(|&(_, _, bytes)| std::cmp::Reverse(bytes));
        out
    }

    fn component(&self, name: &str) -> u64 {
        self.parts.iter().filter(|p| p.component == name).map(|p| p.bytes).sum()
    }

    /// What no machine copies: a table of which a token reads a few rows. It stays in the file.
    pub(crate) fn in_file(&self) -> u64 {
        self.component(NGRAM_TABLE)
    }

    /// The image encoder's, which are none of the text model's: `--vision` makes a copy of its own, and without it they stay in the
    /// file, behind everything that is read.
    pub(crate) fn encoder(&self) -> u64 {
        self.component(IMAGE_ENCODER)
    }
}

impl EngineFacts {
    /// What the engine, its configuration and the tensors say. The caller fills in what they do not: the artifact's id, how the
    /// weights are held, the build's profile, what a row costs, and the bandwidth of the memory.
    pub fn of(info: &ModelInfo, cfg: &EngineConfig, geometry: &StateGeometry, slots: u32, tensors: &[TensorDesc], n_blocks: u16, top_k: u32) -> EngineFacts {
        let per_token = geometry.kv_layers as u64 * (geometry.kv_row_bytes + geometry.index_key_bytes) as u64;
        let experts: Vec<&TensorDesc> = tensors.iter().filter(|t| component(t, n_blocks) == EXPERTS).collect();
        let moe = experts.first().filter(|t| t.shape[0] > 0).map(|t| MoeFacts {
            blocks: experts.iter().map(|t| t.layer as u32).collect(),
            experts: t.shape[0],
            top_k,
            expert_bytes: t.bytes / t.shape[0] as u64,
        });
        EngineFacts {
            model: info.name.clone(),
            arch: info.arch.name().into(),
            recipe: info.recipe.name().into(),
            artifact_uuid: String::new(),
            backend: info.backend.clone(),
            residency: String::new(),
            runtime_profile: String::new(),
            slots,
            max_concurrency: cfg.max_concurrency,
            queue_capacity: cfg.queue_capacity as u32,
            max_context: info.max_context,
            mtp_k: info.effective_k(cfg.default_k) as u32,
            kv_bytes_per_token: per_token,
            kv_bytes_per_slot: per_token * info.max_context as u64,
            ring_bytes_per_slot: geometry.ring_entries.max(1) as u64 * geometry.recurrent_bytes,
            checkpoint_bytes: cfg.cache.checkpoint_budget,
            moe,
            draft_row_ms: None,
            peak_bytes_per_s: None,
            sustained_bytes_per_s: None,
        }
    }
}

/// How many different experts the rows of a step need, as long as nobody counts them: `effective` equally likely ones and `per_row`
/// routes a row, all independent.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Routing {
    per_row: f64,
    effective: f64,
}

impl Routing {
    /// Known for the models whose routers somebody has watched.
    fn of(arch: &str) -> Option<Routing> {
        (arch == "nemochonk_nano").then_some(Routing { per_row: 8.46, effective: 92.0 })
    }

    fn distinct(&self, rows: u32) -> f64 {
        self.effective * (1.0 - (-self.per_row * rows as f64 / self.effective).exp())
    }
}

/// One program of a step, as its spans describe it.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(crate) struct Program {
    /// Streams that it moved on, and the rows of each one's window.
    pub entries: u32,
    pub window: u32,
    /// Drafts that the drafter made for each.
    pub drafts: u32,
    /// Positions that all of them held together.
    pub positions: u64,
}

/// The bytes that a program reads from memory. Those that a cache serves count as read.
#[derive(Debug, Clone, Default)]
pub(crate) struct StepModel {
    /// What every program reads once: the trunk without its routed experts, and the head.
    dense: u64,
    blocks: u64,
    expert: u64,
    routing: Option<Routing>,
    /// Once per draft: the drafter without its experts, and one of them.
    drafter: u64,
    drafter_expert: u64,
    /// Once per program that drafts: Muse-Glimmer's drafter, of which one pass makes all the drafts.
    dflash: u64,
    /// One recurrent state of a stream: read once, and written for every row.
    state: u64,
    /// What a layer reads of every position: its index key, or without an index the keys and values themselves.
    key: u64,
    /// Layers that do so, in the trunk and in the drafter.
    scans: u64,
    drafter_scans: u64,
}

impl StepModel {
    pub fn new(facts: &EngineFacts, weights: &Weights, geometry: &StateGeometry) -> StepModel {
        let special = [EXPERTS, DRAFTER_EXPERTS, EMBEDDING, HEAD, SCREEN, DRAFTER, DRAFTER_DFLASH, NGRAM_TABLE, IMAGE_ENCODER].map(|c| weights.component(c));
        let [_, drafter_experts, _, head, screen, drafter, dflash, _, _] = special;
        let moe = facts.moe.as_ref();
        let drafter_scans = (drafter > 0 && geometry.kv_layers > 1) as u64;
        StepModel {
            dense: weights.bytes.saturating_sub(special.iter().sum()) + if screen > 0 { screen } else { head },
            blocks: moe.map_or(0, |m| m.blocks.len() as u64),
            expert: moe.map_or(0, |m| m.expert_bytes),
            routing: Routing::of(&facts.arch),
            drafter,
            drafter_expert: moe.map_or(0, |m| drafter_experts / m.experts.max(1) as u64),
            dflash,
            state: geometry.recurrent_bytes,
            key: if geometry.index_key_bytes > 0 { geometry.index_key_bytes } else { geometry.kv_row_bytes } as u64,
            scans: geometry.kv_layers as u64 - drafter_scans,
            drafter_scans,
        }
    }

    /// Bytes that a program reads of all positions: they grow with the context.
    pub fn keys(&self, p: &Program) -> u64 {
        (self.scans + p.drafts as u64 * self.drafter_scans) * self.key * p.positions
    }

    /// The part of a program's `took` microseconds that the length of its contexts explains, where the memory gives `per_s` bytes a
    /// second. Where nobody knows that, every byte that the program reads counts as read at the same speed.
    pub fn context_us(&self, p: &Program, took: u64, per_s: Option<f64>) -> u32 {
        let keys = self.keys(p);
        let us = match per_s {
            Some(per_s) => keys as f64 / per_s * SECOND as f64,
            // Without the experts if they are unknown: that is rather too much for the context than a warning about nothing.
            None => took as f64 * keys as f64 / self.bytes(p).unwrap_or(self.dense + keys).max(1) as f64,
        };
        us as u32
    }

    /// `None` for a model with experts whose routers nobody has watched.
    pub fn bytes(&self, p: &Program) -> Option<u64> {
        let distinct = |rows: u32| match (self.blocks, self.routing) {
            (0, _) => Some(0.0),
            (_, routing) => Some(routing?.distinct(rows)),
        };
        let experts = self.blocks as f64 * distinct(p.entries * p.window)? * self.expert as f64;
        let drafts = p.drafts as f64 * (self.drafter as f64 + distinct(p.entries)? * self.drafter_expert as f64);
        let dflash = if p.drafts > 0 { self.dflash } else { 0 };
        let state = p.entries as u64 * (1 + p.window as u64) * self.state;
        Some(self.dense + experts as u64 + drafts as u64 + dflash + state + self.keys(p))
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use sparkplug_core::weights::{TensorFormat, TensorRole, LAYER_GLOBAL};
    use std::sync::OnceLock;

    pub(crate) const PAYLOAD_SPAN: u64 = 31_757_172_736;
    const FILE_BYTES: u64 = 31_794_925_568;
    pub(crate) const GEOMETRY: StateGeometry =
        StateGeometry { kv_layers: 9, kv_row_bytes: 528, index_key_bytes: 132, recurrent_bytes: 28_409_856, checkpoint_grid: 64, ring_entries: 4 };

    /// The index of the NemoChonk-Nano artifact of recipe `w25-int4-mxfp8`.
    pub(crate) fn nemochonk() -> Vec<TensorDesc> {
        let formats: Vec<TensorFormat> = (0..64).filter_map(TensorFormat::from_u16).collect();
        let mut out = vec![];
        for line in include_str!("../tests/data/nemochonk.tensors").lines().filter(|l| !l.starts_with('#')) {
            let [role, format, shape, bytes, layers] = line.split(' ').collect::<Vec<_>>().try_into().unwrap();
            let dims: Vec<u32> = shape.split('x').map(|d| d.parse().unwrap()).collect();
            for layer in layers.split(',') {
                out.push(TensorDesc {
                    name: String::new(),
                    role: u16::from_str_radix(role.trim_start_matches("0x"), 16).unwrap(),
                    layer: layer.parse().unwrap(),
                    format: formats.iter().find(|f| f.name() == format).copied().unwrap() as u16,
                    section_index: 0,
                    rank: dims.len() as u16,
                    offset: 0,
                    bytes: bytes.parse().unwrap(),
                    shape: std::array::from_fn(|i| dims.get(i).copied().unwrap_or(0)),
                    group: 0,
                    tile_rows: 0,
                    stride_bytes: 0,
                    sub_offsets: [0; 4],
                    aux: 0,
                    crc32c: 0,
                    flags: 0,
                });
            }
        }
        out
    }

    pub(crate) fn weights() -> Weights {
        Weights::of(&nemochonk(), 40, FILE_BYTES)
    }

    pub(crate) fn facts() -> EngineFacts {
        static FACTS: OnceLock<EngineFacts> = OnceLock::new();
        FACTS.get_or_init(nemochonk_facts).clone()
    }

    fn nemochonk_facts() -> EngineFacts {
        // Later versions of the engine have more fields than this test names.
        let mut info = crate::testing::engine().info().clone();
        (info.name, info.backend) = ("nemochonk-nano".into(), "CUDA".into());
        (info.arch, info.recipe) = (sparkplug_core::ArchId::NEMOCHONK_NANO, sparkplug_core::RecipeId::W25_INT4_MXFP8);
        (info.vocab_size, info.max_context, info.max_k) = (262_144, 131_072, 2);
        let facts = EngineFacts::of(&info, &EngineConfig::default(), &GEOMETRY, 8, &nemochonk(), 40, 16);
        EngineFacts {
            residency: "device".into(),
            draft_row_ms: Some(1.3),
            peak_bytes_per_s: Some(GB10_PEAK_BYTES_PER_S),
            sustained_bytes_per_s: Some(GB10_SUSTAINED_BYTES_PER_S),
            ..facts
        }
    }

    /// The table of the design, to the byte.
    #[test]
    fn the_weights_of_nemochonk_add_up_by_component() {
        let w = weights();
        assert_eq!((w.bytes, w.tensors, w.integrity.matched_at_start), (31_754_837_438, 666, 666));
        let mut sums: BTreeMap<&str, u64> = BTreeMap::new();
        w.parts.iter().for_each(|p| *sums.entry(&p.component).or_default() += p.bytes);
        let want = [
            ("experts", 25_367_150_592),
            ("drafter_experts", 1_711_276_032),
            ("embedding", 1_610_612_736),
            ("gdp", 1_158_122_496),
            ("lm_head", 465_567_744),
            ("shared_experts", 407_371_776),
            ("head_screen", 251_658_240),
            ("dsa", 240_160_768),
            ("dense_mlp", 174_587_904),
            ("drafter", 143_277_056),
            ("latent", 136_292_352),
            ("routers", 88_137_728),
            ("norms", 622_014),
        ];
        assert_eq!(sums, BTreeMap::from(want));
        let c = w.components();
        assert_eq!((c[0], c.len()), (("experts", "W25Q2", 25_367_150_592), 22));
        assert_eq!(w.parts.iter().filter(|p| p.component == "experts").map(|p| p.bytes).collect::<Vec<_>>(), [905_969_664; 28]);
        assert!(w.parts.iter().any(|p| p.component == "embedding" && p.block.is_none()));
        assert_eq!(LAYER_GLOBAL, 65_535, "the layer that the test file gives to the model as a whole");
    }

    /// The names of the engine this is built with, and the numbers that the file format gave out later.
    #[test]
    fn every_role_has_a_component() {
        let of = |role: u16, layer: u16| component(&TensorDesc { role, layer, ..nemochonk().swap_remove(0) }, 40);
        let without: Vec<&TensorRole> = TensorRole::ALL.iter().filter(|r| of(**r as u16, 1) == "other").collect();
        assert!(without.is_empty(), "{without:?}");
        assert_eq!([0x80, 0x82, 0xA0, 0xA8, 0xA9, 0xAC].map(|r| of(r, 1)), ["attention", "attention", "residual", "attention", "ngram", "ngram_table"]);
        assert_eq!([of(0x57, 39), of(0x57, 40), of(0x80, 40), of(0x7FFF, 1)], ["experts", "drafter_experts", "drafter", "other"]);
        assert_eq!([of(0xE0, LAYER_GLOBAL), of(0xE3, 0), of(0xEA, 45), of(0xEE, LAYER_GLOBAL)], ["image_encoder"; 4]);
    }

    /// An image encoder in the artifact is nothing that a step reads.
    #[test]
    fn an_image_encoder_is_no_part_of_a_step() {
        let with = [nemochonk(), vec![TensorDesc { role: 0xE3, layer: 3, bytes: 1 << 30, ..nemochonk().swap_remove(0) }]].concat();
        let (with, without) = (Weights::of(&with, 40, FILE_BYTES), weights());
        assert_eq!((with.bytes - without.bytes, with.encoder(), without.encoder()), (1 << 30, 1 << 30, 0));
        let dense = |w: &Weights| StepModel::new(&facts(), w, &GEOMETRY).dense;
        assert_eq!(dense(&with), dense(&without));
    }

    #[test]
    fn the_facts_come_from_the_tensors_and_the_geometry() {
        let f = facts();
        let moe = f.moe.unwrap();
        assert_eq!((moe.blocks.len(), moe.blocks[0], moe.experts, moe.top_k, moe.expert_bytes), (28, 3, 512, 16, 1_769_472));
        assert_eq!((f.kv_bytes_per_token, f.kv_bytes_per_slot * 8, f.ring_bytes_per_slot), (5_940, 6_228_541_440, 113_639_424));
        assert_eq!((f.max_context, f.mtp_k, f.checkpoint_bytes), (131_072, 2, 4 << 30));
        let dense: Vec<TensorDesc> = nemochonk().into_iter().filter(|t| t.role() != Some(TensorRole::MoeExperts)).collect();
        assert_eq!(EngineFacts::of(crate::testing::engine().info(), &EngineConfig::default(), &GEOMETRY, 8, &dense, 40, 16).moe, None);
    }

    /// Against the two figures that others worked out: SPEC §4.2 for one stream with two drafts and a prompt of 5,633 tokens, and
    /// M2_NOTES §13 for eight streams with one.
    #[test]
    fn a_step_reads_as_many_bytes_as_on_paper() {
        let m = StepModel::new(&facts(), &weights(), &GEOMETRY);
        let near = |p: Program, want: f64| {
            let got = m.bytes(&p).unwrap() as f64;
            assert!((got / want - 1.0).abs() < 0.01, "{got:.4e} for {p:?}, {want:.4e} on paper");
        };
        near(Program { entries: 1, window: 3, drafts: 2, positions: 5_633 }, 4_049.7e6);
        near(Program { entries: 8, window: 2, drafts: 1, positions: 8 * 1_000 }, 6.95e9);
        // A long context: ten scans of 132 bytes for each of 131,072 positions.
        assert_eq!(m.keys(&Program { entries: 1, window: 3, drafts: 2, positions: 131_072 }), 173_015_040);
        let r = Routing::of("nemochonk_nano").unwrap();
        assert_eq!([3, 8, 16].map(|rows| (r.distinct(rows) * 10.0).round() / 10.0), [22.2, 47.9, 70.9]);
    }

    #[test]
    fn nobody_knows_what_unwatched_routers_read_and_a_dense_model_has_none() {
        let p = Program { entries: 2, window: 1, drafts: 0, positions: 10 };
        let other = EngineFacts { arch: "qwen4_moe".into(), ..facts() };
        assert_eq!(StepModel::new(&other, &weights(), &GEOMETRY).bytes(&p), None);
        let dense = StepModel::new(&EngineFacts { moe: None, ..other }, &weights(), &GEOMETRY);
        // The trunk and the screen once; for each stream a state read and one written; eight scans over ten positions.
        assert_eq!(dense.bytes(&p), Some(2_205_295_038 + 251_658_240 + 2 * 2 * 28_409_856 + 8 * 132 * 10));
    }

    /// Unlike NemoChonk-Nano's, which makes one draft a pass (MUSE_W7.md §4.3).
    #[test]
    fn a_step_reads_the_drafter_of_muse_glimmer_once_for_all_its_drafts() {
        let mut tensors = nemochonk();
        tensors.iter_mut().filter(|t| component(t, 40) == DRAFTER).for_each(|t| (t.role, t.layer) = (0xC2, 0));
        let m = StepModel::new(&EngineFacts { moe: None, ..facts() }, &Weights::of(&tensors, 40, FILE_BYTES), &GEOMETRY);
        let bytes = |drafts| m.bytes(&Program { entries: 1, window: 8, drafts, positions: 0 }).unwrap();
        assert_eq!([1, 7].map(|drafts| bytes(drafts) - bytes(0)), [143_277_056; 2]);
    }

    /// As with Muse-Glimmer: one row holds the keys and values of all blocks, and there is no index, no state and no drafter.
    #[test]
    fn without_an_index_a_step_reads_the_keys_and_values_of_all_positions() {
        let mut tensors = nemochonk();
        tensors.retain(|t| ["embedding", "lm_head", "dense_mlp"].contains(&component(t, 40)));
        let w = Weights::of(&tensors, 40, FILE_BYTES);
        let geometry = StateGeometry { kv_layers: 1, kv_row_bytes: 204_800, index_key_bytes: 0, recurrent_bytes: 0, checkpoint_grid: 64, ring_entries: 0 };
        let m = StepModel::new(&EngineFacts { arch: "muse_glimmer".into(), moe: None, ..facts() }, &w, &geometry);
        let p = Program { entries: 8, window: 1, drafts: 0, positions: 48_000 };
        assert_eq!(m.keys(&p), 9_830_400_000);
        assert_eq!(m.bytes(&p), Some(465_567_744 + 174_587_904 + 9_830_400_000));
    }
}
