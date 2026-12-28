//! The image encoder's weights as an optional section of the artifact, `VISION` (WEIGHT_FORMAT.md §3): every tensor of
//! the encoder, the patch merger and the adapter under the name it was published with, in the BF16 it was published in,
//! and behind everything that a server without pictures reads. `convert --vision` writes it with a hybrid checkpoint's
//! artifact. [`add`] puts it into a copy of an artifact that exists, for which it needs the encoder's tensors alone.
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

use sparkplug_core::layouts::up;
use sparkplug_core::reference::vision::VisionEncoderConfig;
use sparkplug_core::weights::{TensorDesc, TensorRole, LAYER_GLOBAL};

use super::inventory::{Builder, Planned, SecKey};
use super::keys::Keys;
use super::safetensors::Checkpoint;
use super::staged::Staged;
use super::write::{hash_file, section_flags};
use super::{verify, ConvertReport};
use crate::checksum::{blake3, crc32c, hex};
use crate::header::*;
use crate::pagecache;
use crate::reader::{Artifact, Validation};
use crate::tables::{encode_tensor, SectionEntry, SectionKind};
use crate::FormatError;

/// The encoder that `META_PARAMS` describes in its `vision_encoder`; `None` for a model without one. What the encoder of
/// `sparkplug_core::reference::vision` is not made for is refused: another merger, no norm before it, an adapter with a bias.
pub fn config(params: &[u8]) -> Result<Option<VisionEncoderConfig>, FormatError> {
    let v: serde_json::Value = serde_json::from_slice(params).map_err(|e| FormatError::Inventory(format!("params.json: {e}")))?;
    let top = Keys::of(&v, "params.json")?;
    let Some(k) = top.object("vision_encoder")? else { return Ok(None) };
    let merger = k.str("mm_projector_id")?;
    if merger != Some("patch_merge") {
        return k.refuse(format!("the projector {merger:?} (patch_merge is the one there is)"));
    }
    if k.flag("add_pre_mm_projector_layer_norm")? != Some(true) || k.flag("adapter_bias")? == Some(true) {
        return k.refuse("an encoder without the norm before its merger, or with a bias in its adapter");
    }
    // Far more than any encoder has, and few enough for products of four of them.
    let size = |k: &Keys, key: &str, most: u64| match k.need_int(key)? {
        n if (1..=most).contains(&n) => Ok(n as usize),
        n => k.shape_error(format!("`{key}` is {n}, not from 1 to {most}")),
    };
    let id = |key: &str| Ok::<u32, FormatError>(size(&k, key, 1 << 24)? as u32);
    let cfg = VisionEncoderConfig {
        hidden_size: size(&k, "hidden_size", 1 << 16)?,
        intermediate_size: size(&k, "intermediate_size", 1 << 18)?,
        num_hidden_layers: size(&k, "num_hidden_layers", 1 << 10)?,
        num_attention_heads: size(&k, "num_attention_heads", 1 << 10)?,
        num_channels: size(&k, "num_channels", 16)?,
        patch_size: size(&k, "patch_size", 256)?,
        spatial_merge_size: size(&k, "spatial_merge_size", 16)?,
        max_image_size: size(&k, "max_image_size", 1 << 14)?,
        text_hidden_size: size(&top, "dim", 1 << 16)?,
        rope_theta: k.need_num("rope_theta")?,
        norm_eps: top.need_num("norm_eps")?,
        projector_gelu_tanh_approximate: k.flag("projector_gelu_tanh_approximate")?.unwrap_or(false),
        image_token_id: id("image_token_id")?,
        image_break_token_id: id("image_break_token_id")?,
        image_end_token_id: id("image_end_token_id")?,
    };
    match cfg.validate() {
        Ok(()) => Ok(Some(cfg)),
        Err(why) => k.shape_error(why),
    }
}

/// The role and the layer of every tensor of [`VisionEncoderConfig::tensor_inventory`], in its order.
pub fn roles(cfg: &VisionEncoderConfig) -> Vec<(TensorRole, u16)> {
    use TensorRole as R;
    let block = [R::VisionAttnNorm, R::VisionWq, R::VisionWk, R::VisionWv, R::VisionWo, R::VisionFfnNorm, R::VisionW1, R::VisionW2, R::VisionW3];
    let whole = |role: R| (role, LAYER_GLOBAL);
    let mut all = vec![whole(R::VisionPatchConv), whole(R::VisionLnPre)];
    all.extend((0..cfg.num_hidden_layers as u16).flat_map(|layer| block.map(|role| (role, layer))));
    all.extend([R::VisionProjNorm, R::VisionMerger, R::VisionAdapterIn, R::VisionAdapterOut].map(whole));
    all
}

/// The tensors of the section, checked against the checkpoint's if there is one.
pub fn tensors(cfg: &VisionEncoderConfig, ckpt: Option<&Checkpoint>) -> Result<Vec<Planned>, FormatError> {
    let mut b = Builder { out: vec![], ckpt };
    for ((name, shape), (role, layer)) in cfg.tensor_inventory().into_iter().zip(roles(cfg)) {
        let shape: Vec<u64> = shape.iter().map(|&n| n as u64).collect();
        if let Some(c) = ckpt {
            c.expect(&name, &shape, "BF16")?;
        }
        b.raw(name.clone(), role, layer, SecKey::Vision, &shape, vec![name])?;
    }
    Ok(b.out)
}

/// The tensors for an artifact with these parameters, which has to describe an encoder.
pub(crate) fn wanted(params: &[u8], ckpt: Option<&Checkpoint>) -> Result<Vec<Planned>, FormatError> {
    match config(params)? {
        Some(cfg) => tensors(&cfg, ckpt),
        None => Err(FormatError::Inventory("params.json describes no image encoder (`vision_encoder`)".into())),
    }
}

/// `convert --base FILE.splug --vision-from DIR`.
#[derive(Debug, Clone)]
pub struct AddVision {
    pub base: PathBuf,
    /// A directory with the encoder's tensors in SafeTensors under their published names, whatever else is in it.
    pub checkpoint: PathBuf,
    pub output: PathBuf,
    pub threads: Option<usize>,
    pub force: bool,
    pub verify: bool,
    pub reproducible: bool,
    pub git_sha: String,
}

fn io(path: &Path) -> impl Fn(std::io::Error) -> FormatError + '_ {
    move |e| FormatError::io(path.display(), e)
}

/// The base's provenance with the encoder's tensors and where they come from.
fn provenance(base: &[u8], opts: &AddVision, art: &Artifact, ckpt: &Checkpoint, tensors: &[Planned]) -> Result<Vec<u8>, FormatError> {
    let mut v: serde_json::Value = serde_json::from_slice(base).map_err(|e| FormatError::Invalid(format!("META_PROVENANCE: {e}")))?;
    let named = |p: &Path| p.file_name().map(|n| n.to_string_lossy().into_owned());
    let mut shards = vec![];
    for s in &ckpt.shards {
        let (bytes, digest) = hash_file(&s.path)?;
        shards.push(serde_json::json!({"name": named(&s.path), "bytes": bytes, "blake3": digest}));
    }
    let entries = tensors.iter().map(|t| serde_json::json!({"name": t.name, "lossless_from_source": true, "max_abs_requant_error": 0.0}));
    match v["per_tensor"].as_array_mut() {
        Some(list) => list.extend(entries),
        None => return Err(FormatError::Invalid("META_PROVENANCE lists no tensors".into())),
    }
    v["vision"] = serde_json::json!({
        "added_by": {"name": "sparkplug", "version": env!("CARGO_PKG_VERSION"), "git_sha": opts.git_sha},
        "source": {"dir_name": named(&opts.checkpoint), "shards": shards},
        "base": {"file_bytes": art.header.file_bytes, "payload_blake3": hex(&art.header.payload_blake3), "uuid": hex(&art.header.uuid)},
    });
    serde_json::to_vec(&v).map_err(|e| FormatError::Invalid(e.to_string()))
}

/// Copies `base` to `output` with the section `VISION` behind its own sections, whose bytes and digests stay what they
/// are. The checkpoint gives the encoder's tensors and nothing else. As after a conversion, the file has its name only
/// once it has verified, and a failure leaves the output as it was.
pub fn add(opts: &AddVision) -> Result<ConvertReport, FormatError> {
    Staged::check_free(&opts.output, opts.force && opts.verify)?;
    let (art, base) = Artifact::open(&opts.base)?;
    if let Some(s) = art.sections.iter().find(|s| s.kind().is_none()) {
        return Err(FormatError::Unsupported(format!("a section of kind {}, which this version does not know and cannot carry over", s.kind)));
    }
    if art.sections.iter().any(|s| s.kind() == Some(SectionKind::Vision)) {
        return Err(FormatError::Inventory(format!("{} has an image encoder already", opts.base.display())));
    }
    let h = &art.header;
    if [h.align_tile, h.align_tensor, h.align_section].map(u64::from) != [ALIGN_TILE, ALIGN_TENSOR, ALIGN_SECTION] {
        return Err(FormatError::Unsupported("an artifact with alignments of its own".into()));
    }
    let blob = |s: &SectionEntry| -> Result<Vec<u8>, FormatError> {
        let mut b = vec![0u8; s.bytes as usize];
        base.read_exact_at(&mut b, s.offset).map_err(io(&opts.base))?;
        Ok(b)
    };
    let of_kind = |kind: SectionKind| {
        let s = art.sections.iter().find(|s| s.kind() == Some(kind));
        s.ok_or_else(|| FormatError::Invalid(format!("{} is missing", kind.name())))
    };
    let params = blob(of_kind(SectionKind::MetaParams)?)?;
    crate::contents::check(&art, &params)?;
    let ckpt = Checkpoint::open(&opts.checkpoint)?;
    let mut new = wanted(&params, Some(&ckpt))?;
    // A mixed directory may hold other models' weights. Under the encoder's
    // prefixes every tensor must belong to this exact inventory.
    let mut read = std::collections::HashSet::new();
    for t in &new {
        if !read.insert(t.name.as_str()) {
            return Err(FormatError::Inventory(format!("{}: repeated encoder source", t.name)));
        }
    }
    let unknown = ckpt.tensors.keys().map(String::as_str).filter(|n| super::inventory::is_encoder(n) && !read.contains(n));
    super::inventory::refuse_unread(unknown.collect())?;
    // The tensors fit the base by their shapes. The rest of the encoder's numbers are in the parameters.
    if let Some(theirs) = ckpt.file_if_any("params.json")? {
        if config(&theirs)? != config(&params)? {
            return Err(FormatError::Inventory("the checkpoint's params.json describes another image encoder than the artifact's".into()));
        }
    }

    // The tables grow, so that everything behind them moves, the payload by whole sections' alignments: each of its
    // tensors stays where it is within it.
    let page = ALIGN_TENSOR;
    let mut sections = art.sections.clone();
    let vision = sections.len();
    let (kind, index) = SecKey::Vision.kind_and_index();
    sections.push(SectionEntry { kind: kind as u32, index, offset: 0, bytes: 0, crc32c: 0, flags: section_flags(SecKey::Vision), blake3: [0; 32] });
    let tensors = art.tensors.len() + new.len();
    let section_table_offset = page;
    let tensor_table_offset = section_table_offset + up(u64::from(SECTION_ENTRY_BYTES) * sections.len() as u64, page);
    let string_table_offset = tensor_table_offset + up(u64::from(TENSOR_DESC_BYTES) * tensors as u64, page);
    let names = art.tensors.iter().map(|t| &t.name).chain(new.iter().map(|t| &t.name));
    let string_table_bytes = up(names.map(|n| n.len() as u64 + 1).sum(), page);
    let mut at = string_table_offset + string_table_bytes;
    let mut index_used_bytes = at;
    let mut blobs = vec![];
    for (i, s) in sections.iter_mut().enumerate().filter(|(_, s)| s.kind().is_some_and(|k| k.is_meta())) {
        let mut bytes = blob(s)?;
        if s.kind() == Some(SectionKind::MetaProvenance) {
            bytes = provenance(&bytes, opts, &art, &ckpt, &new)?;
        }
        (s.offset, s.bytes, s.crc32c, s.blake3) = (at, bytes.len() as u64, crc32c(&bytes), blake3(&bytes));
        index_used_bytes = at + s.bytes;
        at += up(s.bytes, page);
        blobs.push((i, bytes));
    }
    let payload_offset = up(at, ALIGN_SECTION);
    if payload_offset - page > MAX_INDEX_BYTES {
        return Err(FormatError::Unsupported(format!("the tables and the tokenizer would take {} bytes, and a reader takes {MAX_INDEX_BYTES}", at - page)));
    }
    let moved = |offset: u64| offset - h.payload_offset + payload_offset;
    let mut end = payload_offset;
    for s in sections[..vision].iter_mut().filter(|s| s.kind().is_some_and(|k| !k.is_meta())) {
        s.offset = moved(s.offset);
        end = end.max(s.offset + s.bytes);
    }
    let start = up(end, ALIGN_SECTION);
    end = start;
    for t in &mut new {
        t.offset = up(end, page);
        end = t.offset + t.bytes;
    }
    (sections[vision].offset, sections[vision].bytes) = (start, end - start);
    let footer_offset = up(end, page);
    let file_bytes = footer_offset + page;

    let named = rayon::ThreadPoolBuilder::new().num_threads(opts.threads.unwrap_or(0)).thread_name(|i| format!("convert-{i}"));
    let pool = named.build().map_err(|e| FormatError::Io(e.to_string()))?;
    let (staged, out) = Staged::create(&opts.output, opts.force)?;
    let tmp = staged.path().to_path_buf();
    out.set_len(file_bytes).map_err(io(&tmp))?;
    for (old, s) in art.sections.iter().zip(&sections).filter(|(s, _)| s.kind().is_some_and(|k| !k.is_meta())) {
        let digest = pool.install(|| copy((&base, &opts.base, old.offset), (&out, &tmp, s.offset), s.bytes))?;
        if digest != s.blake3 {
            let kind = s.kind().map_or("?", |k| k.name());
            return Err(FormatError::Checksum(format!("section {kind} {} BLAKE3: {} is damaged", s.index, opts.base.display())));
        }
    }
    let mut hasher = blake3::Hasher::new();
    let (mut crcs, mut cur) = (vec![], start);
    for t in &new {
        let bytes = ckpt.read_finite(&t.name)?;
        hasher.update(&vec![0u8; (t.offset - cur) as usize]);
        pool.install(|| hasher.update_rayon(&bytes));
        out.write_all_at(&bytes, t.offset).map_err(io(&tmp))?;
        crcs.push(crc32c(&bytes));
        cur = t.offset + t.bytes;
    }
    sections[vision].blake3 = *hasher.finalize().as_bytes();

    let mut index = vec![0u8; (payload_offset - page) as usize];
    let mut put = |offset: u64, bytes: &[u8]| index[(offset - page) as usize..][..bytes.len()].copy_from_slice(bytes);
    for (i, s) in sections.iter().enumerate() {
        put(section_table_offset + u64::from(SECTION_ENTRY_BYTES) * i as u64, &s.encode());
    }
    let added = new.iter().zip(&crcs).map(|(t, &crc32c)| TensorDesc {
        name: t.name.clone(),
        role: t.role as u16,
        layer: t.layer,
        format: t.format as u16,
        section_index: vision as u16,
        rank: t.shape.len() as u16,
        offset: t.offset,
        bytes: t.bytes,
        shape: std::array::from_fn(|j| t.shape.get(j).copied().unwrap_or(0)),
        group: t.group,
        tile_rows: t.tile_rows,
        stride_bytes: t.stride,
        sub_offsets: t.sub_offsets,
        aux: t.aux,
        crc32c,
        flags: 1,
    });
    let mut name_at = 0u64;
    let kept = art.tensors.iter().map(|t| TensorDesc { offset: moved(t.offset), ..t.clone() });
    for (i, t) in kept.chain(added).enumerate() {
        put(tensor_table_offset + u64::from(TENSOR_DESC_BYTES) * i as u64, &encode_tensor(&t, name_at as u32));
        put(string_table_offset + name_at, t.name.as_bytes());
        name_at += t.name.len() as u64 + 1;
    }
    for (i, bytes) in &blobs {
        put(sections[*i].offset, bytes);
    }
    let digests: Vec<u8> = sections.iter().filter(|s| s.kind().is_some_and(|k| !k.is_meta())).flat_map(|s| s.blake3).collect();
    let payload_blake3 = blake3(&digests);
    let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default();
    let mut seed = payload_blake3.to_vec();
    seed.extend(now.as_nanos().to_le_bytes().into_iter().chain(std::process::id().to_le_bytes()));
    let uuid = if opts.reproducible { payload_blake3 } else { blake3(&seed) };
    let header = FileHeader {
        file_bytes,
        flags: h.flags & !FLAG_REPRODUCIBLE | FLAG_HAS_VISION | if opts.reproducible { FLAG_REPRODUCIBLE } else { 0 },
        section_table_offset,
        section_count: sections.len() as u32,
        tensor_table_offset,
        tensor_count: tensors as u32,
        string_table_offset,
        string_table_bytes,
        payload_offset,
        index_used_bytes,
        index_blake3: blake3(&index),
        payload_blake3,
        uuid: uuid[..16].try_into().expect("half a digest"),
        created_unix_s: if opts.reproducible { 0 } else { now.as_secs() },
        footer_offset,
        header_crc32c: 0,
        ..h.clone()
    };
    let head = header.encode();
    let header = FileHeader::decode(&head)?;
    let footer = FileFooter { file_bytes, header_crc32c: header.header_crc32c, payload_blake3 };
    Artifact::parse_index(header, footer.clone(), &index, Validation::Full)?;
    out.write_all_at(&index, page).map_err(io(&tmp))?;
    out.write_all_at(&footer.encode(), footer_offset).map_err(io(&tmp))?;
    out.sync_all().map_err(io(&tmp))?;
    out.write_all_at(&head, 0).map_err(io(&tmp))?;
    out.sync_all().map_err(io(&tmp))?;
    pagecache::drop_file(&out);
    drop(out);

    let verified = if opts.verify { Some(pool.install(|| verify(&tmp, None))?) } else { None };
    staged.publish(verified.is_some())?;
    Ok(ConvertReport { output: opts.output.clone(), file_bytes, tensors, lossless_tensors: new.len(), payload_blake3, verify: verified })
}

/// Copies `len` bytes and returns their BLAKE3. The base's pages stay in the page cache: a server may have it mapped.
fn copy((from, from_path, src): (&File, &Path, u64), (to, to_path, dst): (&File, &Path, u64), len: u64) -> Result<[u8; 32], FormatError> {
    let (mut hasher, mut buf) = (blake3::Hasher::new(), vec![0u8; pagecache::CHUNK]);
    let mut done = 0;
    while done < len {
        let part = &mut buf[..(len - done).min(pagecache::CHUNK as u64) as usize];
        from.read_exact_at(part, src + done).map_err(io(from_path))?;
        to.write_all_at(part, dst + done).map_err(io(to_path))?;
        hasher.update_rayon(part);
        done += part.len() as u64;
    }
    Ok(*hasher.finalize().as_bytes())
}
