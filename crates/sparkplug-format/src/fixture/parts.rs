//! An artifact taken apart, changed and sealed again: the file a faulty converter would write — a
//! tensor short, one of another shape, a flag that lies — with every offset and checksum right, so
//! that nothing but the rule under test can refuse it.
use sparkplug_core::weights::TensorDesc;
use sparkplug_core::{ArchId, RecipeId};

use crate::image::ImageBuilder;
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
