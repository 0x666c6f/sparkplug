//! `MemStore`: a whole artifact held in an owned, 4 KiB-aligned buffer, for tests and tools. It checks
//! the index as `MmapStore` does, but not the inventory (§9 rule 8): an image of a few tensors opens.
use std::path::Path;

use sparkplug_core::weights::{HostRegion, MetaKind, Residency, TensorDesc, TensorRole, TensorView, WeightStore};
use sparkplug_core::{ArchId, BlockIdx, RecipeId, WeightError};

use crate::reader::{self, Artifact};
use crate::FormatError;

/// An owned byte buffer whose start is aligned to 4 KiB.
struct Aligned {
    words: Vec<[u8; 4096]>,
    len: usize,
}

impl Aligned {
    fn new(bytes: &[u8]) -> Aligned {
        let mut words = vec![[0u8; 4096]; bytes.len().div_ceil(4096)];
        for (w, c) in words.iter_mut().zip(bytes.chunks(4096)) {
            w[..c.len()].copy_from_slice(c);
        }
        Aligned { words, len: bytes.len() }
    }
    fn bytes(&self) -> &[u8] {
        // SAFETY: `words` is a contiguous allocation of at least `len` bytes.
        unsafe { std::slice::from_raw_parts(self.words.as_ptr() as *const u8, self.len) }
    }
}

pub struct MemStore {
    art: Artifact,
    buf: Aligned,
}

impl std::fmt::Debug for MemStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MemStore").field("tensors", &self.art.tensors.len()).field("bytes", &self.buf.len).finish()
    }
}

impl MemStore {
    pub fn from_bytes(bytes: &[u8]) -> Result<MemStore, FormatError> {
        let buf = Aligned::new(bytes);
        let b = buf.bytes();
        let mut read = |off: u64, n: usize| -> Result<Vec<u8>, FormatError> {
            b.get(off as usize..off as usize + n).map(|s| s.to_vec()).ok_or_else(|| FormatError::Truncated(format!("read at {off}")))
        };
        let art = Artifact::parse(b.len() as u64, &mut read)?;
        Ok(MemStore { art, buf })
    }

    pub fn open(path: &Path) -> Result<MemStore, FormatError> {
        let b = std::fs::read(path).map_err(|e| FormatError::io(path.display(), e))?;
        MemStore::from_bytes(&b)
    }

    pub fn artifact(&self) -> &Artifact {
        &self.art
    }

    pub fn bytes(&self) -> &[u8] {
        self.buf.bytes()
    }
}

impl WeightStore for MemStore {
    fn arch_id(&self) -> ArchId {
        self.art.arch()
    }
    fn recipe(&self) -> RecipeId {
        self.art.recipe()
    }
    fn tensor(&self, role: TensorRole, layer: Option<BlockIdx>) -> Result<TensorView<'_>, WeightError> {
        reader::view(&self.art, self.buf.bytes(), role, layer)
    }
    fn tensors(&self) -> &[TensorDesc] {
        &self.art.tensors
    }
    fn metadata(&self, kind: MetaKind) -> Option<&[u8]> {
        reader::meta(&self.art, self.buf.bytes(), kind)
    }
    fn residency(&self) -> Residency {
        Residency::HostOnly
    }
    fn total_bytes(&self) -> u64 {
        self.art.header.file_bytes
    }
    fn payload_region(&self) -> HostRegion {
        reader::payload(&self.art, self.buf.bytes())
    }
}
