//! The plan (§8.2 step 2): every tensor's offset from the alignment rules of §2 and the order of
//! §3. Pure arithmetic on shapes; `tools/byte_budget.py` is the reference (converter test CV-1).
use sparkplug_core::layouts::up;
use sparkplug_core::RecipeId;

use super::inventory::{Dims, LeftOut, Mixer, Planned, SecKey, Src};
use crate::header::{ALIGN_SECTION, ALIGN_TENSOR, SECTION_ENTRY_BYTES, TENSOR_DESC_BYTES};
use crate::tables::SectionKind;

/// The string-table budget per tensor name (byte_budget's `n_tensors × 64`).
pub const NAME_BUDGET: u64 = 64;
/// `META_PROVENANCE` must fit in the slack before the payload; at most 512 KiB (§5.4).
pub const PROVENANCE_MAX: u64 = 512 * 1024;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlannedSection {
    pub kind: SectionKind,
    /// Block index for `EXPERTS`; 0 otherwise.
    pub index: u32,
    pub key: Option<SecKey>,
    pub offset: u64,
    /// Used bytes: from `offset` to the end of the last tensor (or the blob length).
    pub bytes: u64,
    pub tensors: usize,
}

/// The complete layout of an artifact.
#[derive(Debug, Clone)]
pub struct Plan {
    pub dims: Dims,
    pub recipe: RecipeId,
    /// In file order (sorted by offset).
    pub tensors: Vec<Planned>,
    /// Section-table order: the four metadata sections, then payload sections by offset.
    pub sections: Vec<PlannedSection>,
    pub section_table_offset: u64,
    pub tensor_table_offset: u64,
    pub string_table_offset: u64,
    pub string_table_bytes: u64,
    /// End of the TOKTAB blob: where `META_PROVENANCE` starts.
    pub index_bytes: u64,
    pub provenance_capacity: u64,
    pub payload_offset: u64,
    pub footer_offset: u64,
    pub file_bytes: u64,
    /// When a dry run budgets for a hypothetical draft head, the file size without it.
    pub without_shortlist_bytes: Option<u64>,
    /// What of the checkpoint does not go into the artifact.
    pub left_out: Option<LeftOut>,
}

impl Plan {
    /// `meta` are the sizes of `params.json`, `tekken.json` and `META_TOKTAB`.
    pub fn layout(dims: Dims, recipe: RecipeId, tensors: Vec<Planned>, meta: [u64; 3]) -> Plan {
        Plan::layout_with_room(dims, recipe, tensors, meta, 0)
    }

    /// [`Plan::layout`], with room for `provenance` bytes of `META_PROVENANCE` or for all it may have.
    pub fn layout_with_room(dims: Dims, recipe: RecipeId, mut tensors: Vec<Planned>, meta: [u64; 3], provenance: u64) -> Plan {
        // Payload order of §3: TRUNK, HEAD, MTP, EMBED, EXPERTS in block order, NGRAM, VISION.
        tensors.sort_by_key(|t| t.section);
        let mut keys: Vec<SecKey> = tensors.iter().map(|t| t.section).collect();
        keys.dedup();
        let n_sections = 4 + keys.len() as u64;
        let n = tensors.len() as u64;
        let page = ALIGN_TENSOR;

        let section_table_offset = page;
        let tensor_table_offset = section_table_offset + up(n_sections * SECTION_ENTRY_BYTES as u64, page);
        let string_table_offset = tensor_table_offset + up(n * TENSOR_DESC_BYTES as u64, page);
        let names: u64 = tensors.iter().map(|t| t.name.len() as u64 + 1).sum();
        let string_table_bytes = up((n * NAME_BUDGET).max(names), page);
        let mut off = string_table_offset + string_table_bytes;
        let mut sections = Vec::new();
        for (kind, bytes) in [SectionKind::MetaParams, SectionKind::MetaTokenizerJson, SectionKind::MetaTokTab].into_iter().zip(meta) {
            sections.push(PlannedSection { kind, index: 0, key: None, offset: off, bytes, tensors: 0 });
            off += up(bytes, page);
        }
        let index_bytes = off;
        let mut payload_offset = up(index_bytes, ALIGN_SECTION);
        if payload_offset - index_bytes < provenance.clamp(64 * 1024, PROVENANCE_MAX) {
            payload_offset += ALIGN_SECTION;
        }
        let provenance_capacity = (payload_offset - index_bytes).min(PROVENANCE_MAX);
        sections.push(PlannedSection { kind: SectionKind::MetaProvenance, index: 0, key: None, offset: index_bytes, bytes: 0, tensors: 0 });

        off = payload_offset;
        let mut i = 0;
        for key in keys {
            off = up(off, ALIGN_SECTION);
            let start = off;
            let first = i;
            while i < tensors.len() && tensors[i].section == key {
                off = up(off, page);
                tensors[i].offset = off;
                off += tensors[i].bytes;
                i += 1;
            }
            let (kind, index) = key.kind_and_index();
            sections.push(PlannedSection { kind, index, key: Some(key), offset: start, bytes: off - start, tensors: i - first });
        }
        let footer_offset = up(off, page);
        Plan {
            dims,
            recipe,
            tensors,
            sections,
            section_table_offset,
            tensor_table_offset,
            string_table_offset,
            string_table_bytes,
            index_bytes,
            provenance_capacity,
            payload_offset,
            footer_offset,
            file_bytes: footer_offset + page,
            without_shortlist_bytes: None,
            left_out: None,
        }
    }

    /// Section-table index of a payload section.
    pub fn section_index(&self, key: SecKey) -> usize {
        self.sections.iter().position(|s| s.key == Some(key)).expect("planned section")
    }

    pub fn meta(&self, kind: SectionKind) -> &PlannedSection {
        self.sections.iter().find(|s| s.kind == kind).expect("meta section")
    }

    pub fn payload_sections(&self) -> impl Iterator<Item = &PlannedSection> {
        self.sections.iter().filter(|s| s.key.is_some())
    }

    /// Sum of unpadded tensor bytes.
    pub fn tensor_bytes(&self) -> u64 {
        self.tensors.iter().map(|t| t.bytes).sum()
    }

    fn shortlist_rows(&self) -> u32 {
        self.tensors.iter().find(|t| t.src == Src::Shortlist).map_or(0, |t| t.shape[0])
    }

    /// The number of token IDs a conversion with these inputs writes, excluding a dry run's stand-in.
    pub fn actual_shortlist_rows(&self) -> u32 {
        if self.without_shortlist_bytes.is_some() {
            0
        } else {
            self.shortlist_rows()
        }
    }

    /// A hybrid's draft head also needs a free KV layer (HybridArch::from_store).
    fn hybrid_drafts(&self) -> bool {
        self.actual_shortlist_rows() > 0 && self.dims.blocks.iter().filter(|b| b.mixer == Mixer::Dsa).count() < 16
    }

    /// A human-readable listing (`convert --dry-run`).
    pub fn render(&self) -> String {
        use std::fmt::Write;
        let mut s = String::new();
        let n_payload = self.payload_sections().count();
        let _ = writeln!(s, "arch {}  recipe {}", self.dims.arch.name(), self.recipe.name());
        if self.dims.is_hybrid() {
            let bytes = group(self.without_shortlist_bytes.unwrap_or(self.file_bytes));
            let drafting = if self.hybrid_drafts() { "available" } else { "unavailable (K = 0)" };
            let _ = writeln!(s, "actual output {bytes} B, {} shortlist rows, MTP drafting {drafting}", group(self.actual_shortlist_rows().into()));
            if self.without_shortlist_bytes.is_some() {
                let _ = writeln!(s, "budget below includes {} assumed shortlist rows", group(self.shortlist_rows().into()));
            }
        }
        let _ = writeln!(s, "tensor descriptors {}  sections {} (4 metadata + {n_payload} payload)", self.tensors.len(), self.sections.len());
        let _ = writeln!(
            s,
            "index region {} B -> first payload offset {} ({} x 2 MiB)",
            group(self.index_bytes),
            group(self.payload_offset),
            self.payload_offset / ALIGN_SECTION
        );
        let _ = writeln!(s, "{:<16} {:>16} {:>16} {:>8}", "section", "offset", "bytes", "tensors");
        for sec in &self.sections {
            let name = if sec.kind == SectionKind::Experts { format!("EXPERTS[{}]", sec.index) } else { sec.kind.name().to_string() };
            let _ = writeln!(s, "{:<16} {:>16} {:>16} {:>8}", name, group(sec.offset), group(sec.bytes), sec.tensors);
        }
        if let Some(l) = &self.left_out {
            let _ = writeln!(s, "{}: {} tensors, {} B", l.what, l.tensors, group(l.bytes));
        }
        let _ = writeln!(s, "footer offset {}", group(self.footer_offset));
        let _ = writeln!(s, "tensor bytes {}", group(self.tensor_bytes()));
        let _ = writeln!(
            s,
            "file_bytes {} B = {:.3} GB = {:.3} GiB",
            group(self.file_bytes),
            self.file_bytes as f64 / 1e9,
            self.file_bytes as f64 / (1u64 << 30) as f64
        );
        s
    }

    pub fn to_json(&self) -> serde_json::Value {
        let mut v = serde_json::json!({
            "arch": self.dims.arch.name(),
            "recipe": self.recipe.name(),
            "file_bytes": self.file_bytes,
            "payload_offset": self.payload_offset,
            "index_bytes": self.index_bytes,
            "footer_offset": self.footer_offset,
            "tensor_bytes": self.tensor_bytes(),
            "sections": self.sections.iter().map(|s| serde_json::json!({
                "kind": s.kind.name(), "index": s.index, "offset": s.offset, "bytes": s.bytes, "tensors": s.tensors,
            })).collect::<Vec<_>>(),
            "tensors": self.tensors.iter().map(|t| serde_json::json!({
                "name": t.name, "role": t.role as u16, "layer": t.layer, "format": t.format.name(),
                "shape": t.shape, "offset": t.offset, "bytes": t.bytes,
            })).collect::<Vec<_>>(),
        });
        if self.dims.is_hybrid() {
            v["shortlist_rows"] = self.shortlist_rows().into();
            v["shortlist_assumed"] = self.without_shortlist_bytes.is_some().into();
            v["actual_shortlist_rows"] = self.actual_shortlist_rows().into();
            v["actual_file_bytes"] = self.without_shortlist_bytes.unwrap_or(self.file_bytes).into();
            v["mtp_drafting"] = self.hybrid_drafts().into();
        }
        if let Some(l) = &self.left_out {
            v["left_out"] = serde_json::json!({"what": l.what, "prefixes": l.prefixes, "tensors": l.tensors, "bytes": l.bytes});
        }
        v
    }
}

/// `31794925568` → `31,794,925,568`.
pub fn group(n: u64) -> String {
    let s = n.to_string();
    let mut out = String::new();
    for (i, c) in s.chars().enumerate() {
        if i > 0 && (s.len() - i) % 3 == 0 {
            out.push(',');
        }
        out.push(c);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::convert::inventory::tensors;

    /// The reference checkpoint's `params.json`, reduced to the keys the inventory reads.
    pub(crate) const REAL_PARAMS: &str = r#"{"dim":3072,"n_layers":72,"head_dim":256,"hidden_dim":12288,"n_heads":16,"n_kv_heads":1,
        "vocab_size":262144,"hybrid_layer_pattern":"M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-",
        "dsa":{"n_heads":4,"head_dim":128},"moe":{"num_experts":512,"expert_hidden_dim":4096,"expert_latent_dim":768},
        "gdp":{"n_qk_heads":24,"qk_head_dim":128,"v_head_dim":64,"num_householder":3},"mtp":{"n_layers":1}}"#;

    /// Metadata sizes of the reference checkpoint [CKPT]: params.json, tekken.json, TOKTAB.
    const REAL_META: [u64; 3] = [3_908, 33_528_416, 3_236_820];

    fn real(recipe: RecipeId) -> Plan {
        let dims = Dims::from_params(REAL_PARAMS.as_bytes()).unwrap();
        let t = tensors(&dims, recipe, Some(44_800), None).unwrap();
        Plan::layout(dims, recipe, t, REAL_META)
    }

    /// CV-1: the layout agrees with `tools/byte_budget.py` byte for byte (WEIGHT_FORMAT.md §8.4).
    #[test]
    fn cv1_reference_artifact_layout_matches_byte_budget() {
        let p = real(RecipeId::W25_INT4_MXFP8);
        assert_eq!(p.tensors.len(), 666);
        assert_eq!(p.sections.len(), 36);
        assert_eq!(p.index_bytes, 36_913_152);
        assert_eq!(p.payload_offset, 37_748_736);
        let sec = |k: SecKey| p.sections[p.section_index(k)].clone();
        let trunk = sec(SecKey::Trunk);
        assert_eq!((trunk.offset, trunk.bytes, trunk.tensors), (37_748_736, 2_206_111_750, 617));
        let head = sec(SecKey::Head);
        assert_eq!((head.offset, head.bytes, head.tensors), (2_243_952_640, 717_225_984, 3));
        let mtp = sec(SecKey::Mtp);
        assert_eq!((mtp.offset, mtp.bytes, mtp.tensors), (2_961_178_624, 1_854_562_304, 17));
        let embed = sec(SecKey::Embed);
        assert_eq!((embed.offset, embed.bytes), (4_817_158_144, 1_610_612_736));
        let experts: Vec<_> = p.payload_sections().filter(|s| s.kind == SectionKind::Experts).collect();
        assert_eq!(experts.len(), 28);
        for (i, s) in experts.iter().enumerate() {
            assert_eq!(s.offset, 6_427_770_880 + i as u64 * 905_969_664);
            assert_eq!(s.bytes, 905_969_664);
        }
        assert_eq!(p.footer_offset, 31_794_921_472);
        assert_eq!(p.file_bytes, 31_794_925_568);
        // Totals of §8.4.
        assert_eq!(p.tensor_bytes(), 31_754_837_438);
        let trunk_used: u64 = p.tensors.iter().filter(|t| t.section == SecKey::Trunk).map(|t| t.bytes).sum();
        assert_eq!(trunk_used, 2_205_295_038);
        let mtp_used: u64 = p.tensors.iter().filter(|t| t.section == SecKey::Mtp).map(|t| t.bytes).sum();
        assert_eq!(mtp_used, 1_854_553_088);
        // META_PROVENANCE lives in the 835,584 B of slack before the payload.
        assert_eq!(p.payload_offset - p.index_bytes, 835_584);
        assert_eq!(p.provenance_capacity, PROVENANCE_MAX);
    }

    #[test]
    fn cv1_mxfp4_recipe_total() {
        let p = real(RecipeId::MXFP4);
        assert_eq!(p.file_bytes, 54_343_503_872);
        assert_eq!(p.tensor_bytes(), 54_303_415_742);

        let t = tensors(&p.dims, p.recipe, None, None).unwrap();
        let plain = Plan::layout(p.dims, p.recipe, t, REAL_META);
        assert_eq!(plain.file_bytes, 54_263_812_096);
        assert_eq!(plain.tensors.len(), 664);
    }

    #[test]
    fn spot_checks_of_the_tensor_table() {
        let p = real(RecipeId::W25_INT4_MXFP8);
        let t = |n: &str| p.tensors.iter().find(|t| t.name == n).unwrap().clone();
        // §8.4 table rows.
        assert_eq!(t("blk.0.gdp.wqkv_gate").bytes, 32_735_232);
        assert_eq!(t("blk.0.gdp.o_proj").bytes, 2_727_936);
        assert_eq!(t("blk.3.dsa.qkv_proj").bytes, 14_598_144);
        assert_eq!(t("blk.3.dsa.qkv_proj").stride, 50_688);
        assert_eq!(t("blk.3.dsa.o_proj").bytes, 12_976_128);
        assert_eq!(t("blk.3.moe.latent_up").bytes, 2_433_024);
        assert_eq!(t("blk.0.mlp.w2").bytes, 21_823_488);
        assert_eq!(t("head.lm").bytes, 465_567_744);
        assert_eq!(t("head.q2.codes").bytes, 201_326_592);
        assert_eq!(t("head.q2.params").bytes, 50_331_648);
        assert_eq!(t("mtp.draft_head").bytes, 79_564_800);
        assert_eq!(t("mtp.eagle").bytes, 10_911_744);
        assert_eq!(t("mtp.moe.experts").bytes, 1_711_276_032);
        assert_eq!(t("blk.3.moe.experts").stride, 1_769_472);
        assert_eq!(t("blk.3.moe.experts").sub_offsets, [0, 786_432, 884_736, 1_671_168]);
        assert_eq!(t("final.norm").bytes, 6_150);
        // Every tensor offset is page-aligned and tables are sorted.
        assert!(p.tensors.iter().all(|t| t.offset % 4096 == 0));
        assert!(p.tensors.windows(2).all(|w| w[0].offset + w[0].bytes <= w[1].offset));
        assert!(p.tensors.iter().map(|t| t.name.len() as u64 + 1).sum::<u64>() <= p.string_table_bytes);
    }

    #[test]
    fn digit_grouping() {
        assert_eq!(group(31_794_925_568), "31,794,925,568");
        assert_eq!(group(999), "999");
        assert_eq!(group(1000), "1,000");
    }
}
