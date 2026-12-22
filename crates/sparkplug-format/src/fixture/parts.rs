//! An artifact taken apart, changed and sealed again: the file a faulty converter would write — a
//! tensor short, one of another shape, a flag that lies — with every offset and checksum right, so
//! that nothing but the rule under test can refuse it.
use sparkplug_core::layouts::{int4_stride, mxfp8_stride};
use sparkplug_core::numerics::f32_to_bf16_bytes;
use sparkplug_core::weights::{TensorDesc, TensorFormat, TensorRole};
use sparkplug_core::{ArchId, RecipeId};

use super::Rng;
use crate::formats::{int4, mxfp8, raw};
use crate::image::{desc, ImageBuilder};
use crate::tables::SectionKind;
use crate::{FormatError, MemStore};

/// A payload section and its tensors, in file order.
#[derive(Debug, Clone)]
pub struct PartsSection {
    pub kind: SectionKind,
    pub index: u32,
    pub flags: u32,
    pub tensors: Vec<(TensorDesc, Vec<u8>)>,
}

#[derive(Debug, Clone)]
pub struct Parts {
    pub arch: ArchId,
    pub recipe: RecipeId,
    /// The header's `FLAG_*` bits.
    pub flags: u64,
    pub meta: Vec<(SectionKind, Vec<u8>)>,
    pub sections: Vec<PartsSection>,
}

impl Parts {
    pub fn of(artifact: &[u8]) -> Result<Parts, FormatError> {
        let store = MemStore::from_bytes(artifact)?;
        let (art, bytes) = (store.artifact(), store.bytes());
        let slice = |off: u64, len: u64| bytes[off as usize..(off + len) as usize].to_vec();
        let mut p = Parts { arch: art.arch(), recipe: art.recipe(), flags: art.header.flags, meta: vec![], sections: vec![] };
        for (i, s) in art.sections.iter().enumerate() {
            let kind = s.kind().ok_or_else(|| FormatError::Unsupported(format!("section kind {}", s.kind)))?;
            if kind.is_meta() {
                p.meta.push((kind, slice(s.offset, s.bytes)));
                continue;
            }
            let tensors = art.tensors.iter().filter(|t| t.section_index as usize == i).map(|t| (t.clone(), slice(t.offset, t.bytes))).collect();
            p.sections.push(PartsSection { kind, index: s.index, flags: s.flags, tensors });
        }
        Ok(p)
    }

    /// The names of the tensors, in file order.
    pub fn names(&self) -> Vec<String> {
        self.sections.iter().flat_map(|s| &s.tensors).map(|(d, _)| d.name.clone()).collect()
    }

    /// The tensor `name`, to change its descriptor or its bytes.
    pub fn tensor(&mut self, name: &str) -> &mut (TensorDesc, Vec<u8>) {
        self.sections.iter_mut().flat_map(|s| &mut s.tensors).find(|(d, _)| d.name == name).unwrap_or_else(|| panic!("no tensor {name}"))
    }

    /// The artifact without the tensors of these names.
    pub fn without(mut self, names: &[&str]) -> Parts {
        for name in names {
            self.tensor(name);
            for s in &mut self.sections {
                s.tensors.retain(|(d, _)| d.name != *name);
            }
        }
        self
    }

    /// The artifact with what a graft adds for a 3-tap EAGLE-3 drafter, at the end of the MTP section
    /// (ADR-013 §2.4): a fusion matrix, stored as `format` says, and the layers it taps. The tensors
    /// that a graft replaces keep their descriptors, so to a reader this is one.
    pub fn with_three_taps(mut self, format: TensorFormat, taps: [u32; 3]) -> Parts {
        let mtp = self.sections.iter_mut().find(|s| s.kind == SectionKind::Mtp).expect("an artifact with an MTP block");
        let norms = &mtp.tensors.iter().find(|(d, _)| d.role == TensorRole::MtpNorms as u16).expect("the MTP norms").0;
        let (d, layer) = (norms.shape[1] as usize, norms.layer);
        let (n, k, mut rng) = (d, 3 * d, Rng::new(3));
        let w: Vec<f32> = (0..n * k).map(|_| rng.normal() / (k as f32).sqrt()).collect();
        let (bytes, stride, sub_offsets) = match format {
            TensorFormat::Int4G32T16 => (int4::pack(&int4::quantize(&w, n, k)), int4_stride(k as u64), int4::sub_offsets(k as u64)),
            TensorFormat::Mxfp8T16 => (mxfp8::pack(&mxfp8::online(&w, n, k)), mxfp8_stride(k as u64), mxfp8::sub_offsets(k as u64)),
            TensorFormat::RawBf16 => (f32_to_bf16_bytes(&w), 2 * k as u64, [0; 4]),
            f => panic!("a graft does not write {}", f.name()),
        };
        let mut fusion = desc("mtp.eagle3.fc_3tap", TensorRole::MtpFc3Tap as u16, layer, format as u16, &[n as u32, k as u32], bytes.len() as u64);
        (fusion.stride_bytes, fusion.sub_offsets) = (stride, sub_offsets);
        (fusion.group, fusion.tile_rows) = if format.is_tiled() { (32, 16) } else { (0, 0) };
        let mut list = desc("mtp.eagle3.taps", TensorRole::MtpTaps as u16, layer, TensorFormat::RawU32 as u16, &[3], 12);
        list.stride_bytes = 12;
        mtp.tensors.extend([(fusion, bytes), (list, raw::u32_bytes(&taps))]);
        self
    }

    /// The file. Unchanged parts give an artifact with the same tensors, laid out by
    /// [`ImageBuilder`] instead of the converter.
    pub fn seal(&self) -> Result<Vec<u8>, FormatError> {
        let mut b = ImageBuilder::new(self.arch, self.recipe).flags(self.flags);
        for (kind, blob) in &self.meta {
            b.meta(*kind, blob.clone())?;
        }
        for s in &self.sections {
            let i = b.section(s.kind, s.index, s.flags)?;
            for (d, bytes) in &s.tensors {
                b.tensor(i, d.clone(), bytes.clone())?;
            }
        }
        b.build()
    }
}
