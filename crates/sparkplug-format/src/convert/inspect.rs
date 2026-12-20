//! `convert --inspect`: header, sections, tensors and provenance of an artifact.
use std::os::unix::fs::FileExt;
use std::path::Path;

use sparkplug_core::weights::{MetaKind, TensorFormat, TensorRole};
use sparkplug_core::RecipeId;

use super::plan::group;
use crate::checksum::hex;
use crate::reader::Artifact;
use crate::FormatError;

fn provenance(art: &Artifact, f: &std::fs::File, path: &Path) -> Result<serde_json::Value, FormatError> {
    let Some(s) = art.meta_section(MetaKind::Provenance) else { return Ok(serde_json::Value::Null) };
    let mut b = vec![0u8; s.bytes as usize];
    f.read_exact_at(&mut b, s.offset).map_err(|e| FormatError::io(path.display(), e))?;
    serde_json::from_slice(&b).map_err(|e| FormatError::Invalid(format!("META_PROVENANCE: {e}")))
}

pub fn inspect_json(path: &Path) -> Result<serde_json::Value, FormatError> {
    let (art, f) = Artifact::open(path)?;
    let h = &art.header;
    Ok(serde_json::json!({
        "header": {
            "version": format!("{}.{}", h.version_major, h.version_minor),
            "file_bytes": h.file_bytes, "flags": h.flags, "arch": art.arch().name(),
            "recipe": RecipeId(h.recipe_id).name(), "payload_offset": h.payload_offset,
            "footer_offset": h.footer_offset, "uuid": hex(&h.uuid), "created_unix_s": h.created_unix_s,
            "index_blake3": hex(&h.index_blake3), "payload_blake3": hex(&h.payload_blake3),
        },
        "sections": art.sections.iter().map(|s| serde_json::json!({
            "kind": s.kind().map(|k| k.name()).unwrap_or("unknown"), "index": s.index,
            "offset": s.offset, "bytes": s.bytes, "flags": s.flags, "blake3": hex(&s.blake3),
        })).collect::<Vec<_>>(),
        "tensors": art.tensors.iter().map(|t| serde_json::json!({
            "name": t.name, "role": format!("{:#06x}", t.role), "layer": t.layer,
            "format": TensorFormat::from_u16(t.format).map(|f| f.name()).unwrap_or("unknown"),
            "shape": t.dims(), "offset": t.offset, "bytes": t.bytes, "crc32c": format!("{:08x}", t.crc32c),
            "lossless_from_source": t.flags & 1 == 1,
        })).collect::<Vec<_>>(),
        "provenance": provenance(&art, &f, path)?,
    }))
}

pub fn inspect_text(path: &Path) -> Result<String, FormatError> {
    use std::fmt::Write;
    let (art, _) = Artifact::open(path)?;
    let h = &art.header;
    let mut s = String::new();
    let _ = writeln!(s, ".splug {}.{}  arch {}  recipe {}", h.version_major, h.version_minor, art.arch().name(), RecipeId(h.recipe_id).name());
    let _ = writeln!(s, "file_bytes {}  payload_offset {}  footer_offset {}", group(h.file_bytes), group(h.payload_offset), group(h.footer_offset));
    let _ = writeln!(s, "uuid {}  payload_blake3 {}", hex(&h.uuid), hex(&h.payload_blake3));
    let _ = writeln!(s, "sections {}:", art.sections.len());
    for x in &art.sections {
        let _ = writeln!(s, "  {:<20} {:>4} {:>16} {:>16}", x.kind().map(|k| k.name()).unwrap_or("?"), x.index, group(x.offset), group(x.bytes));
    }
    let _ = writeln!(s, "tensors {}:", art.tensors.len());
    for t in &art.tensors {
        let role = TensorRole::from_u16(t.role).map(|r| format!("{r:?}")).unwrap_or_else(|| format!("{:#06x}", t.role));
        let fmt = TensorFormat::from_u16(t.format).map(|f| f.name()).unwrap_or("?");
        let _ = writeln!(s, "  {:<32} {:<18} {:<12} {:>16} {:>14} {:?}", t.name, role, fmt, group(t.offset), group(t.bytes), t.dims());
    }
    Ok(s)
}
