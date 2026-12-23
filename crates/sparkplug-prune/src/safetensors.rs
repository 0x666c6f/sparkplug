//! SafeTensors checkpoints: the shard headers, tensor payloads read with `pread`, and the
//! discovery of expert layers from tensor names.
//!
//! Recognised layers (`<prefix>.experts.<e>.<tensor>`):
//!
//! | Tensors of one expert | dtype | Kind | Projections |
//! |---|---|---|---|
//! | `w1.weight`, `w1.weight_scale`, `w2.weight`, `w2.weight_scale` | `U8` | `MXFP4` (packed, WEIGHT_FORMAT.md §6.6) | up = `w1`, down = `w2` |
//! | `up_proj.weight`, `down_proj.weight`, optional `gate_proj.weight` | `F16` / `BF16` / `F32` | raw | as named |
//! | `w1.weight`, `w2.weight`, `w3.weight` | float | raw, gated | gate = `w1`, down = `w2`, up = `w3` |
//! | `w1.weight`, `w2.weight` | float | raw | up = `w1`, down = `w2` |
//!
//! An expert with any other tensor (a bias, a zero point) computes something that the record would not
//! describe. Its layer is left out, and the source says so.
use std::collections::BTreeMap;
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

use crate::error::{PruneError, Result};
use crate::payload::{FfnGeom, PayloadKind, Plane, RecordLayout};
use crate::source::{left_out, ExpertSource, Parts, SourceLayer};

/// A header larger than this is not a SafeTensors header.
const MAX_HEADER_BYTES: u64 = 1 << 30;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorInfo {
    pub dtype: String,
    pub shape: Vec<u64>,
    /// Index of the shard holding the tensor.
    pub shard: usize,
    /// Absolute offset of the payload in the shard.
    pub offset: u64,
    pub bytes: u64,
}

fn dtype_bytes(dtype: &str) -> Option<u64> {
    Some(match dtype {
        "BOOL" | "U8" | "I8" => 1,
        "U16" | "I16" | "F16" | "BF16" => 2,
        "U32" | "I32" | "F32" => 4,
        "U64" | "I64" | "F64" => 8,
        _ => return None,
    })
}

/// The headers of a checkpoint: every tensor of every shard, by name.
#[derive(Debug)]
pub struct Checkpoint {
    root: PathBuf,
    shards: Vec<(PathBuf, File)>,
    tensors: BTreeMap<String, TensorInfo>,
    id: [u8; 16],
    /// `params.json`, when the checkpoint is a directory that has one.
    params: Option<PathBuf>,
    pattern: Option<String>,
}

impl Checkpoint {
    /// Opens a directory of `*.safetensors` shards, or one shard. Reads headers only.
    pub fn open(path: &Path) -> Result<Checkpoint> {
        let io = |p: &Path, e| PruneError::io(p.display(), e);
        let is_dir = std::fs::metadata(path).map_err(|e| io(path, e))?.is_dir();
        let mut files: Vec<PathBuf> = if is_dir {
            let mut v = Vec::new();
            for entry in std::fs::read_dir(path).map_err(|e| io(path, e))? {
                let p = entry.map_err(|e| io(path, e))?.path();
                if p.extension().is_some_and(|x| x == "safetensors") {
                    v.push(p);
                }
            }
            v
        } else {
            vec![path.to_path_buf()]
        };
        files.sort();
        if files.is_empty() {
            return Err(PruneError::invalid(format!("no .safetensors file in {}", path.display())));
        }
        let mut hasher = blake3::Hasher::new();
        let mut tensors = BTreeMap::new();
        let mut shards = Vec::with_capacity(files.len());
        for (shard, p) in files.into_iter().enumerate() {
            let f = File::open(&p).map_err(|e| io(&p, e))?;
            let len = f.metadata().map_err(|e| io(&p, e))?.len();
            let mut n8 = [0u8; 8];
            if len < 8 || f.read_exact_at(&mut n8, 0).is_err() {
                return Err(PruneError::Truncated(format!("{} is shorter than a SafeTensors header", p.display())));
            }
            let n = u64::from_le_bytes(n8);
            if n < 2 || n > len - 8 || n > MAX_HEADER_BYTES {
                return Err(PruneError::BadMagic(format!("{} is not a SafeTensors file (header length {n})", p.display())));
            }
            let mut header = vec![0u8; n as usize];
            f.read_exact_at(&mut header, 8).map_err(|e| io(&p, e))?;
            hasher.update(&n8);
            hasher.update(&header);
            let json: serde_json::Value =
                serde_json::from_slice(&header).map_err(|e| PruneError::BadMagic(format!("{}: the header is not JSON: {e}", p.display())))?;
            let object = json.as_object().ok_or_else(|| PruneError::BadMagic(format!("{}: the header is not a JSON object", p.display())))?;
            let data_len = len - 8 - n;
            for (name, t) in object {
                if name == "__metadata__" {
                    continue;
                }
                let bad = |what: &str| PruneError::invalid(format!("{}: tensor {name}: {what}", p.display()));
                let dtype = t.get("dtype").and_then(|d| d.as_str()).ok_or_else(|| bad("no dtype"))?.to_string();
                let shape = t
                    .get("shape")
                    .and_then(|s| s.as_array())
                    .ok_or_else(|| bad("no shape"))?
                    .iter()
                    .map(|d| d.as_u64())
                    .collect::<Option<Vec<u64>>>()
                    .ok_or_else(|| bad("shape"))?;
                let offs = t.get("data_offsets").and_then(|o| o.as_array()).filter(|o| o.len() == 2).ok_or_else(|| bad("no data_offsets"))?;
                let (begin, end) = (offs[0].as_u64().ok_or_else(|| bad("data_offsets"))?, offs[1].as_u64().ok_or_else(|| bad("data_offsets"))?);
                if begin > end || end > data_len {
                    return Err(bad("data_offsets outside the file"));
                }
                if let Some(size) = dtype_bytes(&dtype) {
                    let elems = shape.iter().try_fold(1u64, |a, &d| a.checked_mul(d)).and_then(|e| e.checked_mul(size));
                    if elems != Some(end - begin) {
                        return Err(bad("shape and data_offsets disagree"));
                    }
                }
                let info = TensorInfo { dtype, shape, shard, offset: 8 + n + begin, bytes: end - begin };
                if tensors.insert(name.clone(), info).is_some() {
                    return Err(PruneError::invalid(format!("tensor {name} appears in two shards")));
                }
            }
            shards.push((p, f));
        }
        let params = is_dir.then(|| path.join("params.json")).filter(|p| p.symlink_metadata().is_ok());
        let pattern = params.as_deref().map(pattern_of).transpose()?.flatten();
        let mut id = [0u8; 16];
        id.copy_from_slice(&hasher.finalize().as_bytes()[..16]);
        Ok(Checkpoint { root: path.to_path_buf(), shards, tensors, id, params, pattern })
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    pub fn shard_count(&self) -> usize {
        self.shards.len()
    }

    /// The files it was opened from: the shards, and `params.json` of a directory that has one.
    pub fn files(&self) -> Vec<PathBuf> {
        self.shards.iter().map(|(path, _)| path.clone()).chain(self.params.clone()).collect()
    }

    pub fn tensors(&self) -> &BTreeMap<String, TensorInfo> {
        &self.tensors
    }

    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors.get(name)
    }

    /// The first 16 bytes of the BLAKE3 of every shard header, in shard order: names, shapes and
    /// offsets of every tensor, without reading a payload.
    pub fn id(&self) -> [u8; 16] {
        self.id
    }

    /// `hybrid_layer_pattern` of `params.json`, when the checkpoint is a directory that has one.
    pub fn pattern(&self) -> Option<&str> {
        self.pattern.as_deref()
    }

    /// Reads the first `dst.len()` payload bytes of a tensor.
    pub fn read_into(&self, t: &TensorInfo, dst: &mut [u8]) -> Result<()> {
        if dst.len() as u64 > t.bytes {
            return Err(PruneError::Truncated(format!("a tensor of {} bytes, {} wanted", t.bytes, dst.len())));
        }
        let (path, file) = &self.shards[t.shard];
        file.read_exact_at(dst, t.offset).map_err(|e| PruneError::io(path.display(), e))
    }
}

/// `hybrid_layer_pattern` of a `params.json`, `None` if it has none. A file that is there and cannot be
/// read is an error: without its pattern the layers would be numbered by their names, and a pack
/// would hold them under the ids of other blocks.
fn pattern_of(params: &Path) -> Result<Option<String>> {
    let text = std::fs::read(params).map_err(|e| PruneError::io(params.display(), e))?;
    let json: serde_json::Value = serde_json::from_slice(&text).map_err(|e| PruneError::invalid(format!("{} is not JSON: {e}", params.display())))?;
    match json.get("hybrid_layer_pattern") {
        None | Some(serde_json::Value::Null) => Ok(None),
        Some(serde_json::Value::String(pattern)) => Ok(Some(pattern.clone())),
        Some(_) => Err(PruneError::invalid(format!("{}: hybrid_layer_pattern is not a string", params.display()))),
    }
}

/// The block a sublayer belongs to in a `hybrid_layer_pattern`: every `M` or `*` opens a block,
/// the character after it (if it is not one of those) is the block's FFN. Checkpoint tensors are
/// named by sublayer (`layers.5` is the fourth block of `M-M-M*E…`); `.splug` and the engine
/// number blocks.
pub fn block_of_sublayer(pattern: &str, sublayer: usize) -> Option<u32> {
    if sublayer >= pattern.len() {
        return None;
    }
    let opened = pattern.bytes().take(sublayer + 1).filter(|c| matches!(c, b'M' | b'*')).count();
    opened.checked_sub(1).map(|b| b as u32)
}

pub fn block_count(pattern: &str) -> u32 {
    pattern.bytes().filter(|c| matches!(c, b'M' | b'*')).count() as u32
}

/// `<prefix>.experts.<e>.<tail>` → `(prefix, e, tail)`.
fn split_expert_name(name: &str) -> Option<(&str, u32, &str)> {
    let i = name.find(".experts.")?;
    let rest = &name[i + ".experts.".len()..];
    let j = rest.find('.')?;
    Some((&name[..i], rest[..j].parse().ok()?, &rest[j + 1..]))
}

const SLOTS: [&str; 8] =
    ["w1.weight", "w1.weight_scale", "w2.weight", "w2.weight_scale", "w3.weight", "up_proj.weight", "gate_proj.weight", "down_proj.weight"];
const W1: usize = 0;
const W1S: usize = 1;
const W2: usize = 2;
const W2S: usize = 3;
const W3: usize = 4;
const UP: usize = 5;
const GATE: usize = 6;
const DOWN: usize = 7;

/// Which slot of an expert feeds which plane of its dense record.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Wiring {
    up: usize,
    up_scale: Option<usize>,
    gate: Option<usize>,
    down: usize,
    down_scale: Option<usize>,
}

impl Wiring {
    /// Checks that every tensor of the expert feeds a plane. With one left over, the record would be
    /// that of another function: of a gated FFN without its gate, for example.
    fn takes_all(&self, slots: &Slots) -> Result<()> {
        let taken = [Some(self.up), self.up_scale, self.gate, Some(self.down), self.down_scale];
        match (0..SLOTS.len()).find(|&i| slots[i].is_some() && !taken.contains(&Some(i))) {
            Some(i) => Err(PruneError::unsupported(format!("{} next to {} and {} has no place in the record", SLOTS[i], SLOTS[self.up], SLOTS[self.down]))),
            None => Ok(()),
        }
    }
}

type Slots = [Option<TensorInfo>; 8];

fn resolve(slots: &Slots) -> Result<(PayloadKind, FfnGeom, Wiring)> {
    let has = |i: usize| slots[i].is_some();
    let dtype = |i: usize| slots[i].as_ref().map(|t| t.dtype.as_str()).unwrap_or("");
    let shape2 = |i: usize| -> Result<(usize, usize)> {
        match slots[i].as_ref().map(|t| t.shape.as_slice()) {
            Some(&[a, b]) if a < 1 << 32 && b < 1 << 32 => Ok((a as usize, b as usize)),
            _ => Err(PruneError::unsupported(format!("{} is not a matrix", SLOTS[i]))),
        }
    };
    if has(W1) && has(W1S) && has(W2) && has(W2S) && [W1, W1S, W2, W2S].iter().all(|&i| dtype(i) == "U8") {
        let ((hidden, half_in), (d_out, half_hidden)) = (shape2(W1)?, shape2(W2)?);
        let geom = FfnGeom::new(hidden, 2 * half_in, d_out);
        geom.validate(PayloadKind::Mxfp4)?;
        if half_hidden * 2 != hidden || shape2(W1S)? != (hidden, geom.d_in / 32) || shape2(W2S)? != (d_out, hidden / 32) {
            return Err(PruneError::unsupported(format!("packed MXFP4 tensors of inconsistent shapes for {geom:?}")));
        }
        let wiring = Wiring { up: W1, up_scale: Some(W1S), gate: None, down: W2, down_scale: Some(W2S) };
        wiring.takes_all(slots)?;
        return Ok((PayloadKind::Mxfp4, geom, wiring));
    }
    let wiring = if has(UP) && has(DOWN) {
        Wiring { up: UP, up_scale: None, gate: has(GATE).then_some(GATE), down: DOWN, down_scale: None }
    } else if has(W1) && has(W2) && has(W3) {
        Wiring { up: W3, up_scale: None, gate: Some(W1), down: W2, down_scale: None }
    } else if has(W1) && has(W2) {
        Wiring { up: W1, up_scale: None, gate: None, down: W2, down_scale: None }
    } else {
        return Err(PruneError::unsupported("no up and down projection among the expert's tensors"));
    };
    wiring.takes_all(slots)?;
    let kind = match dtype(wiring.down) {
        "F16" => PayloadKind::RawF16,
        "BF16" => PayloadKind::RawBf16,
        "F32" => PayloadKind::RawF32,
        other => return Err(PruneError::unsupported(format!("expert weights of dtype {other}"))),
    };
    let ((hidden, d_in), (d_out, down_hidden)) = (shape2(wiring.up)?, shape2(wiring.down)?);
    let geom = FfnGeom { hidden, d_in, d_out, gated: wiring.gate.is_some() };
    geom.validate(kind)?;
    let same = |i: usize| dtype(i) == dtype(wiring.down);
    if down_hidden != hidden || !same(wiring.up) || wiring.gate.is_some_and(|g| !same(g) || shape2(g).ok() != Some((hidden, d_in))) {
        return Err(PruneError::unsupported(format!("projections of inconsistent shapes or dtypes for {geom:?}")));
    }
    Ok((kind, geom, wiring))
}

#[derive(Debug)]
struct CkptLayer {
    wiring: Wiring,
    /// The eight slots of every expert, by expert id.
    experts: Vec<Slots>,
}

fn build_layer(prefix: &str, layer_id: u32, experts: &BTreeMap<u32, Slots>) -> Result<(SourceLayer, CkptLayer)> {
    let n = experts.len() as u32;
    if experts.keys().copied().ne(0..n) {
        return Err(PruneError::invalid(format!("expert ids are not 0..{n}")));
    }
    let (kind, geom, wiring) = resolve(&experts[&0])?;
    for (e, slots) in experts {
        if resolve(slots).map_err(|err| err.within(format!("expert {e}")))? != (kind, geom, wiring) {
            return Err(PruneError::invalid(format!("expert {e} differs from expert 0 in kind or shape")));
        }
    }
    let layer = SourceLayer { name: prefix.to_string(), layer_id, kind, geom, n_experts: n, aux: 0 };
    Ok((layer, CkptLayer { wiring, experts: experts.values().cloned().collect() }))
}

/// The expert layers of a checkpoint.
#[derive(Debug)]
pub struct SafetensorsSource {
    ckpt: Checkpoint,
    layers: Vec<SourceLayer>,
    wired: Vec<CkptLayer>,
    /// Prefixes that look like expert layers but could not be read, with the reason.
    skipped: Vec<(String, String)>,
}

impl SafetensorsSource {
    pub fn open(path: &Path) -> Result<SafetensorsSource> {
        SafetensorsSource::from_checkpoint(Checkpoint::open(path)?)
    }

    pub fn from_checkpoint(ckpt: Checkpoint) -> Result<SafetensorsSource> {
        let mut by_prefix: BTreeMap<String, BTreeMap<u32, Slots>> = BTreeMap::new();
        let mut skipped: BTreeMap<String, String> = BTreeMap::new();
        for (name, info) in ckpt.tensors() {
            let Some((prefix, e, tail)) = split_expert_name(name) else { continue };
            let Some(slot) = SLOTS.iter().position(|s| *s == tail) else {
                let why = || PruneError::unsupported(format!("expert {e}: {tail} has no place in the record")).to_string();
                skipped.entry(prefix.to_string()).or_insert_with(why);
                continue;
            };
            // `experts.1` and `experts.01` are one expert, and the weights of only one can be its.
            if by_prefix.entry(prefix.to_string()).or_default().entry(e).or_default()[slot].replace(info.clone()).is_some() {
                return Err(PruneError::invalid(format!("{prefix}: expert {e} has {tail} twice, under two spellings of its number")));
            }
        }
        // `layers.<s>` are numbered by sublayer; with a pattern they map to blocks, and anything
        // else (the MTP drafter's `mtp_layers.<i>`) follows the last block.
        let pattern = ckpt.pattern().map(str::to_string);
        // Names are input like any other: a sublayer number is a `u32` or the prefix is not a
        // numbered layer, and ids are added with a check.
        let sublayer_of = |prefix: &str| prefix.strip_prefix("layers.").and_then(|s| s.parse::<u32>().ok());
        let main_blocks = match &pattern {
            Some(p) => block_count(p),
            None => by_prefix.keys().filter_map(|p| sublayer_of(p)).max().map_or(0, |m| m.saturating_add(1)),
        };
        let mut order: Vec<(u32, String)> = Vec::new();
        let mut extra = 0u32;
        for prefix in by_prefix.keys() {
            let id = match (sublayer_of(prefix), &pattern) {
                (Some(s), Some(p)) => block_of_sublayer(p, s as usize).unwrap_or(s),
                (Some(s), None) => s,
                (None, _) => {
                    extra += 1;
                    main_blocks.checked_add(extra - 1).ok_or_else(|| PruneError::invalid(format!("{prefix}: no layer id left below 2^32")))?
                }
            };
            order.push((id, prefix.clone()));
        }
        order.sort();
        if let Some(w) = order.windows(2).find(|w| w[0].0 == w[1].0) {
            return Err(PruneError::invalid(format!("{} and {} both map to layer id {}", w[0].1, w[1].1, w[0].0)));
        }
        // A layer that is left out keeps its id, so that the others have the same with it and without.
        order.retain(|(_, prefix)| !skipped.contains_key(prefix));
        let (mut layers, mut wired) = (Vec::new(), Vec::new());
        for (layer_id, prefix) in order {
            match build_layer(&prefix, layer_id, &by_prefix[&prefix]) {
                Ok((l, w)) => {
                    layers.push(l);
                    wired.push(w);
                }
                Err(e) => {
                    skipped.insert(prefix, e.to_string());
                }
            }
        }
        if layers.is_empty() {
            let why = skipped.first_key_value().map_or(String::new(), |(p, e)| format!(" ({p}: {e})"));
            return Err(PruneError::invalid(format!("no expert layer found in {}{why}", ckpt.root().display())));
        }
        Ok(SafetensorsSource { ckpt, layers, wired, skipped: skipped.into_iter().collect() })
    }

    pub fn checkpoint(&self) -> &Checkpoint {
        &self.ckpt
    }

    pub fn skipped(&self) -> &[(String, String)] {
        &self.skipped
    }
}

impl ExpertSource for SafetensorsSource {
    fn describe(&self) -> String {
        let experts: u64 = self.layers.iter().map(|l| l.n_experts as u64).sum();
        format!(
            "SafeTensors checkpoint {} ({} shards, {} tensors, {} expert layers, {experts} experts){}",
            self.ckpt.root().display(),
            self.ckpt.shard_count(),
            self.ckpt.tensors().len(),
            self.layers.len(),
            left_out(&self.skipped)
        )
    }

    fn layers(&self) -> &[SourceLayer] {
        &self.layers
    }

    fn read(&self, layer: usize, expert: u32, parts: Parts, record: &mut Vec<u8>) -> Result<()> {
        let (l, w) = self.layers.get(layer).zip(self.wired.get(layer)).ok_or_else(|| PruneError::invalid(format!("layer index {layer}")))?;
        let slots = w.experts.get(expert as usize).ok_or_else(|| PruneError::invalid(format!("expert {expert} of {}", l.name)))?;
        let layout = RecordLayout::dense(l.kind, l.geom)?;
        record.clear();
        record.resize(layout.bytes, 0);
        let mut fill = |slot: Option<usize>, plane: Option<Plane>| -> Result<()> {
            let (Some(slot), Some(plane)) = (slot, plane) else { return Ok(()) };
            let t = slots[slot].as_ref().expect("resolved slots are present");
            // A raw plane is padded to 128 bytes in the record; the tensor is not.
            let n = (t.bytes as usize).min(plane.bytes);
            self.ckpt.read_into(t, &mut record[plane.offset..plane.offset + n])
        };
        fill(Some(w.wiring.down), Some(layout.down.codes))?;
        fill(w.wiring.down_scale, layout.down.scales)?;
        if parts == Parts::All {
            fill(Some(w.wiring.up), Some(layout.up.codes))?;
            fill(w.wiring.up_scale, layout.up.scales)?;
            fill(w.wiring.gate, layout.gate.map(|g| g.codes))?;
        }
        Ok(())
    }

    fn source_id(&self) -> [u8; 16] {
        self.ckpt.id()
    }

    fn files(&self) -> Vec<PathBuf> {
        self.ckpt.files()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixture::{encode_safetensors, write_checkpoint, LayerFixture};

    fn tmp(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("sparkplug-prune-st-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn sublayers_map_to_blocks_as_in_the_reference_pattern() {
        let p = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";
        assert_eq!((p.len(), block_count(p)), (72, 40));
        // The first latent MoE blocks of the reference model: layers.5 → block 3, layers.7 → 4, …
        let blocks: Vec<u32> = [5, 7, 9, 12, 14, 16, 18, 21].iter().map(|&s| block_of_sublayer(p, s).unwrap()).collect();
        assert_eq!(blocks, vec![3, 4, 5, 7, 8, 9, 10, 12]);
        assert_eq!(block_of_sublayer(p, 66), Some(37), "the last latent MoE");
        assert_eq!(block_of_sublayer(p, 0), Some(0));
        assert_eq!(block_of_sublayer(p, 6), Some(3), "the FFN sublayer of a block is in the same block");
        assert_eq!(block_of_sublayer(p, 72), None);
        assert_eq!(block_of_sublayer("-M", 0), None);
    }

    #[test]
    fn names_are_split_at_the_expert_index() {
        assert_eq!(split_expert_name("layers.5.experts.17.w2.weight_scale"), Some(("layers.5", 17, "w2.weight_scale")));
        assert_eq!(split_expert_name("mtp_layers.0.experts.3.w1.weight"), Some(("mtp_layers.0", 3, "w1.weight")));
        assert_eq!(split_expert_name("layers.5.experts.x.w2.weight"), None);
        assert_eq!(split_expert_name("layers.5.shared_expert.w2.weight"), None);
        assert_eq!(split_expert_name("layers.5.experts.3"), None);
    }

    #[test]
    fn a_packed_mxfp4_checkpoint_is_discovered_and_read_back() {
        let dir = tmp("mxfp4");
        let geom = FfnGeom::new(256, 64, 32);
        let (a, b) = (LayerFixture::generate(5, PayloadKind::Mxfp4, geom, 4, 1, 0.2), LayerFixture::generate(0, PayloadKind::Mxfp4, geom, 3, 2, 0.2));
        write_checkpoint(&dir, &[("layers.5".into(), a.clone()), ("mtp_layers.0".into(), b.clone())]).unwrap();
        // Without params.json a layer is identified by its sublayer, and the drafter follows.
        let src = SafetensorsSource::open(&dir).unwrap();
        let ids: Vec<(u32, &str, u32)> = src.layers().iter().map(|l| (l.layer_id, l.name.as_str(), l.n_experts)).collect();
        assert_eq!(ids, vec![(5, "layers.5", 4), (6, "mtp_layers.0", 3)]);
        assert!(src.layers().iter().all(|l| l.kind == PayloadKind::Mxfp4 && l.geom == geom));
        let mut rec = Vec::new();
        for (li, fx) in [(0, &a), (1, &b)] {
            for (e, expert) in fx.experts.iter().enumerate() {
                src.read(li, e as u32, Parts::All, &mut rec).unwrap();
                assert_eq!(rec, expert.record, "layer {li} expert {e}");
            }
        }
        src.read(0, 1, Parts::Down, &mut rec).unwrap();
        let l = RecordLayout::dense(PayloadKind::Mxfp4, geom).unwrap();
        assert!(rec[..l.down.codes.offset].iter().all(|&x| x == 0));
        assert_eq!(rec[l.down.codes.offset..], a.experts[1].record[l.down.codes.offset..]);
        assert!(src.read(0, 4, Parts::All, &mut rec).is_err() && src.read(2, 0, Parts::All, &mut rec).is_err());
        assert!(src.describe().contains("2 expert layers") && src.skipped().is_empty());
        // With the pattern, sublayer 5 is block 3 and the drafter is block 40.
        std::fs::write(dir.join("params.json"), r#"{"hybrid_layer_pattern": "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"}"#)
            .unwrap();
        let src = SafetensorsSource::open(&dir).unwrap();
        assert_eq!(src.layers().iter().map(|l| l.layer_id).collect::<Vec<_>>(), vec![3, 40]);
        assert_eq!(src.source_id(), Checkpoint::open(&dir).unwrap().id());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn the_files_of_a_checkpoint_are_those_it_was_opened_from() {
        let dir = tmp("files");
        let geom = FfnGeom::new(64, 32, 32);
        let layers = [("layers.0".to_string(), LayerFixture::generate(0, PayloadKind::Mxfp4, geom, 2, 1, 0.2))];
        let shard = write_checkpoint(&dir, &layers).unwrap();
        // A second shard, first in the order of the names, and a file that no reader looks at.
        let first = dir.join("a.safetensors");
        std::fs::write(&first, encode_safetensors(&[("norm.weight".to_string(), "F32", vec![4], vec![0u8; 16])])).unwrap();
        std::fs::write(dir.join("tokenizer.json"), "{}").unwrap();
        let files = |path: &Path| SafetensorsSource::open(path).unwrap().files();
        assert_eq!(files(&dir), [first.clone(), shard.clone()]);
        // `params.json` is one of them, with a pattern or without.
        let params = dir.join("params.json");
        for text in [r#"{"hybrid_layer_pattern": "M"}"#, r#"{"dim": 32}"#] {
            std::fs::write(&params, text).unwrap();
            assert_eq!(files(&dir), [first.clone(), shard.clone(), params.clone()], "{text}");
        }
        assert_eq!(files(&shard), [shard], "a shard on its own is opened without its directory");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn raw_float_checkpoints_are_discovered_in_three_namings() {
        for (kind, gated) in [(PayloadKind::RawF16, true), (PayloadKind::RawBf16, false), (PayloadKind::RawF32, true)] {
            let dir = tmp(kind.name());
            let geom = FfnGeom { hidden: 96, d_in: 20, d_out: 12, gated };
            let fx = LayerFixture::generate(2, kind, geom, 3, 7, 0.2);
            let shard = write_checkpoint(&dir, &[("layers.2".into(), fx.clone())]).unwrap();
            let src = SafetensorsSource::open(&shard).unwrap();
            assert_eq!((src.layers()[0].kind, src.layers()[0].geom, src.layers()[0].layer_id), (kind, geom, 2), "{kind}");
            let mut rec = Vec::new();
            src.read(0, 2, Parts::All, &mut rec).unwrap();
            assert_eq!(rec, fx.experts[2].record, "{kind}: raw planes are zero-padded to 128 bytes in the record");
            std::fs::remove_dir_all(&dir).unwrap();
        }
        // `w1`/`w2`/`w3` with float weights: gate = w1, down = w2, up = w3.
        let dir = tmp("w123");
        let f32s = |n: usize, v: f32| (0..n).flat_map(|_| v.to_le_bytes()).collect::<Vec<u8>>();
        let mut t = Vec::new();
        for e in 0..2 {
            t.push((format!("m.experts.{e}.w1.weight"), "F32", vec![8, 4], f32s(32, 1.0)));
            t.push((format!("m.experts.{e}.w2.weight"), "F32", vec![2, 8], f32s(16, 2.0)));
            t.push((format!("m.experts.{e}.w3.weight"), "F32", vec![8, 4], f32s(32, 3.0)));
        }
        std::fs::write(dir.join("model.safetensors"), encode_safetensors(&t)).unwrap();
        let src = SafetensorsSource::open(&dir).unwrap();
        let l = &src.layers()[0];
        assert_eq!((l.kind, l.geom, l.name.as_str()), (PayloadKind::RawF32, FfnGeom::gated(8, 4, 2), "m"));
        let mut rec = Vec::new();
        src.read(0, 0, Parts::All, &mut rec).unwrap();
        let layout = l.layout().unwrap();
        let first = |p: Plane| f32::from_le_bytes(rec[p.offset..p.offset + 4].try_into().unwrap());
        assert_eq!((first(layout.up.codes), first(layout.gate.unwrap().codes), first(layout.down.codes)), (3.0, 1.0, 2.0));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn malformed_checkpoints_are_refused() {
        let dir = tmp("bad");
        let write = |name: &str, bytes: &[u8]| std::fs::write(dir.join(name), bytes).unwrap();
        assert!(matches!(Checkpoint::open(&dir), Err(PruneError::Invalid(_))), "an empty directory");
        write("a.safetensors", b"\x05");
        assert!(matches!(Checkpoint::open(&dir), Err(PruneError::Truncated(_))));
        write("a.safetensors", &[0xFF; 64]);
        assert!(matches!(Checkpoint::open(&dir), Err(PruneError::BadMagic(_))), "an absurd header length");
        let mut not_json = 4u64.to_le_bytes().to_vec();
        not_json.extend_from_slice(b"nope");
        write("a.safetensors", &not_json);
        assert!(matches!(Checkpoint::open(&dir), Err(PruneError::BadMagic(_))));
        let with_header = |h: &str| {
            let mut b = (h.len() as u64).to_le_bytes().to_vec();
            b.extend_from_slice(h.as_bytes());
            b.extend_from_slice(&[0u8; 16]);
            b
        };
        write("a.safetensors", &with_header(r#"{"t":{"dtype":"U8","shape":[4,4],"data_offsets":[0,32]}}"#));
        assert!(Checkpoint::open(&dir).unwrap_err().to_string().contains("outside the file"));
        write("a.safetensors", &with_header(r#"{"t":{"dtype":"F16","shape":[4,4],"data_offsets":[0,16]}}"#));
        assert!(Checkpoint::open(&dir).unwrap_err().to_string().contains("disagree"));
        write("a.safetensors", &with_header(r#"{"t":{"dtype":"U8","shape":[4,4],"data_offsets":[0,16]}}"#));
        let c = Checkpoint::open(&dir).unwrap();
        assert_eq!(c.tensor("t").unwrap().offset, 8 + r#"{"t":{"dtype":"U8","shape":[4,4],"data_offsets":[0,16]}}"#.len() as u64);
        assert!(c.read_into(c.tensor("t").unwrap(), &mut [0u8; 17]).is_err());
        assert!(SafetensorsSource::from_checkpoint(c).unwrap_err().to_string().contains("no expert layer"));
        write("b.safetensors", &with_header(r#"{"t":{"dtype":"U8","shape":[4,4],"data_offsets":[0,16]}}"#));
        assert!(Checkpoint::open(&dir).unwrap_err().to_string().contains("two shards"));
        std::fs::remove_file(dir.join("b.safetensors")).unwrap();
        // Experts that are not 0..n, and experts of different shapes, are reported, not guessed.
        let t = vec![
            ("l.experts.0.up_proj.weight".to_string(), "F32", vec![2, 2], vec![0u8; 16]),
            ("l.experts.0.down_proj.weight".to_string(), "F32", vec![2, 2], vec![0u8; 16]),
            ("l.experts.2.up_proj.weight".to_string(), "F32", vec![2, 2], vec![0u8; 16]),
            ("l.experts.2.down_proj.weight".to_string(), "F32", vec![2, 2], vec![0u8; 16]),
        ];
        write("a.safetensors", &encode_safetensors(&t));
        assert!(SafetensorsSource::open(&dir).unwrap_err().to_string().contains("not 0..2"));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Opens a checkpoint of one shard with these tensors.
    fn open_tensors(tag: &str, tensors: &[(String, &str, Vec<u64>, Vec<u8>)]) -> Result<SafetensorsSource> {
        let dir = tmp(tag);
        std::fs::write(dir.join("model.safetensors"), encode_safetensors(tensors)).unwrap();
        let source = SafetensorsSource::open(&dir);
        std::fs::remove_dir_all(&dir).unwrap();
        source
    }

    /// One tensor of expert 0 of `prefix`, all zero: its slot, its dtype and its shape.
    fn zeros(prefix: &str, slot: &str, dtype: &'static str, shape: [u64; 2]) -> (String, &'static str, Vec<u64>, Vec<u8>) {
        let bytes = shape[0] * shape[1] * dtype_bytes(dtype).unwrap();
        (format!("{prefix}.experts.0.{slot}"), dtype, shape.to_vec(), vec![0u8; bytes as usize])
    }

    #[test]
    fn a_tensor_that_the_record_has_no_place_for_is_not_passed_over() {
        // A gated expert read without its gate is another function, and its parity proof would hold for that.
        let packed = |prefix: &str| {
            vec![
                zeros(prefix, "w1.weight", "U8", [64, 16]),
                zeros(prefix, "w1.weight_scale", "U8", [64, 1]),
                zeros(prefix, "w2.weight", "U8", [8, 32]),
                zeros(prefix, "w2.weight_scale", "U8", [8, 2]),
            ]
        };
        let named = |prefix: &str| vec![zeros(prefix, "up_proj.weight", "F32", [4, 2]), zeros(prefix, "down_proj.weight", "F32", [2, 4])];
        let numbered = |prefix: &str| vec![zeros(prefix, "w1.weight", "F32", [4, 2]), zeros(prefix, "w2.weight", "F32", [2, 4])];
        let cases = [
            (packed("a"), zeros("a", "w3.weight", "U8", [64, 16])),
            (packed("a"), zeros("a", "gate_proj.weight", "F32", [64, 32])),
            (named("a"), zeros("a", "w3.weight", "F32", [4, 2])),
            (numbered("a"), zeros("a", "w1.weight_scale", "F32", [4, 1])),
            (numbered("a"), zeros("a", "down_proj.weight", "F32", [2, 4])),
            // Names that no expert this reader knows has: a bias, and a zero point of another format.
            (named("a"), zeros("a", "up_proj.bias", "F32", [1, 4])),
            (packed("a"), zeros("a", "w1.weight_zero_point", "U8", [64, 1])),
        ];
        for (i, (expert, extra)) in cases.into_iter().enumerate() {
            assert!(open_tensors(&format!("extra-{i}"), &expert).is_ok(), "case {i} without it");
            let slot = extra.0.strip_prefix("a.experts.0.").unwrap().to_string();
            let e = open_tensors(&format!("extra-{i}"), &[expert.clone(), vec![extra.clone()]].concat()).unwrap_err().to_string();
            assert!(e.contains("no expert layer") && e.contains(&slot), "case {i}: {e}");
            // Next to a layer that can be read, it is left out, and the source says so.
            let src = open_tensors(&format!("extra-{i}"), &[expert, vec![extra], named("b")].concat()).unwrap();
            assert_eq!((src.layers().len(), src.skipped().len()), (1, 1), "case {i}");
            let line = src.describe();
            assert!(line.contains("left out: a (") && line.contains(&slot) && !line.contains('\n'), "case {i}: {line}");
        }
        let whole = open_tensors("extra-none", &named("a")).unwrap();
        assert!(!whole.describe().contains("left out"), "{}", whole.describe());
        // Experts with nothing but such names are named too. They are no layer, so they take no id either.
        let other = vec![zeros("a", "up_proj.qweight", "I32", [1, 2])];
        let e = open_tensors("extra-only", &other).unwrap_err().to_string();
        assert!(e.contains("no expert layer") && e.contains("a: ") && e.contains("up_proj.qweight"), "{e}");
        let src = open_tensors("extra-only", &[other, named("b")].concat()).unwrap();
        assert_eq!((src.layers()[0].layer_id, src.layers()[0].name.as_str()), (0, "b"));
        assert!(src.describe().contains("left out: a (") && src.describe().contains("up_proj.qweight"), "{}", src.describe());
        // One that has the known ones as well is a layer, and the layer after it keeps its number.
        let src = open_tensors("extra-id", &[named("a"), vec![zeros("a", "up_proj.bias", "F32", [1, 4])], named("b")].concat()).unwrap();
        assert_eq!((src.layers()[0].layer_id, src.layers()[0].name.as_str()), (1, "b"));
    }

    #[test]
    fn an_expert_that_is_there_twice_is_refused() {
        // Expert 0 and expert 00 are one expert with two sets of weights, and only one can be read.
        let named = |e: &str| ["up_proj", "down_proj"].map(|m| (format!("l.experts.{e}.{m}.weight"), "F32", vec![2u64, 2], vec![0u8; 16])).to_vec();
        for twin in ["00", "+0"] {
            let e = open_tensors("twice", &[named("0"), named(twin)].concat()).unwrap_err().to_string();
            assert!(e.contains("expert 0") && e.contains("twice"), "{e}");
        }
        // Zero padding on its own is a way to write a number.
        let src = open_tensors("padded", &[named("00"), named("01")].concat()).unwrap();
        assert_eq!(src.layers()[0].n_experts, 2);
    }

    #[test]
    fn layer_ids_do_not_fall_back_if_the_pattern_cannot_be_read() {
        // `layers.6` is block 3 of the pattern. Under a guess it would be layer 6, which is another block's
        // number to everything that takes the pack.
        let dir = tmp("params");
        let tensors: Vec<_> = ["up_proj", "down_proj"].map(|m| (format!("layers.6.experts.0.{m}.weight"), "F32", vec![2u64, 2], vec![0u8; 16])).to_vec();
        std::fs::write(dir.join("model.safetensors"), encode_safetensors(&tensors)).unwrap();
        let id_with = |params: &str| {
            std::fs::write(dir.join("params.json"), params).unwrap();
            SafetensorsSource::open(&dir).map(|s| s.layers()[0].layer_id)
        };
        assert_eq!(id_with(r#"{"hybrid_layer_pattern": "M-M-M*EMEM"}"#), Ok(3));
        for (params, why) in
            [(r#"{"hybrid_layer_pattern": "M-M-M*EM"#, "is not JSON"), ("", "is not JSON"), (r#"{"hybrid_layer_pattern": ["M", "-"]}"#, "is not a string")]
        {
            let e = id_with(params).unwrap_err();
            assert!(matches!(&e, PruneError::Invalid(m) if m.contains("params.json") && m.contains(why)), "{params}: {e}");
        }
        // Without a pattern, layers go by the number in their name.
        for params in ["{}", r#"{"dim": 32}"#, r#"{"hybrid_layer_pattern": null}"#] {
            assert_eq!(id_with(params), Ok(6), "{params}");
        }
        // A link whose target has not come is not the same as no file.
        std::fs::remove_file(dir.join("params.json")).unwrap();
        assert_eq!(SafetensorsSource::open(&dir).unwrap().layers()[0].layer_id, 6);
        std::os::unix::fs::symlink(dir.join("blobs/params"), dir.join("params.json")).unwrap();
        assert!(matches!(SafetensorsSource::open(&dir), Err(PruneError::Io(m)) if m.contains("params.json")));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn layer_ids_from_tensor_names_neither_wrap_nor_collide() {
        // A tensor name is input like any other. One expert of a 2 × 2 → 2 layer per prefix.
        let layer = |prefix: &str| ["up_proj", "down_proj"].map(|m| (format!("{prefix}.experts.0.{m}.weight"), "F32", vec![2u64, 2], vec![0u8; 16])).to_vec();
        let open = |tag: &str, prefixes: &[&str], pattern: Option<&str>| {
            let dir = tmp(tag);
            let tensors: Vec<_> = prefixes.iter().flat_map(|p| layer(p)).collect();
            std::fs::write(dir.join("model.safetensors"), encode_safetensors(&tensors)).unwrap();
            if let Some(p) = pattern {
                std::fs::write(dir.join("params.json"), format!(r#"{{"hybrid_layer_pattern": "{p}"}}"#)).unwrap();
            }
            let ids = SafetensorsSource::open(&dir).map(|s| s.layers().iter().map(|l| (l.layer_id, l.name.clone())).collect::<Vec<_>>());
            std::fs::remove_dir_all(&dir).unwrap();
            ids.map_err(|e| e.to_string())
        };
        let named = |ids: &[(u32, &str)]| Ok(ids.iter().map(|&(i, n)| (i, n.to_string())).collect::<Vec<_>>());
        // The largest sublayer number there is: the count of main layers is one more, and must
        // not wrap to zero.
        assert_eq!(open("id-max", &["layers.4294967295"], None), named(&[(u32::MAX, "layers.4294967295")]));
        assert_eq!(open("id-two", &["layers.4294967294", "x"], None), named(&[(u32::MAX - 1, "layers.4294967294"), (u32::MAX, "x")]));
        // No id is left for a layer that follows it.
        assert!(open("id-full", &["layers.4294967295", "x"], None).unwrap_err().contains("both map to layer id 4294967295"));
        assert!(open("id-none", &["layers.4294967295", "x", "y"], None).unwrap_err().contains("no layer id left"));
        // A number that is no `u32` does not name a sublayer: the layer follows the numbered ones.
        assert_eq!(open("id-big", &["layers.7", "layers.99999999999999999999"], None), named(&[(7, "layers.7"), (8, "layers.99999999999999999999")]));
        // Two sublayers of one block cannot both hold its experts.
        let p = "M-M-M*EMEMEM*EMEM-M-";
        assert_eq!(open("id-pattern", &["layers.6", "layers.8"], Some(p)), named(&[(3, "layers.6"), (4, "layers.8")]));
        assert!(open("id-block", &["layers.5", "layers.6"], Some(p)).unwrap_err().contains("layers.5 and layers.6 both map to layer id 3"));
        // A sublayer the pattern does not reach keeps its number, which may be a block's.
        assert_eq!(open("id-past", &["layers.6", "layers.30"], Some(p)), named(&[(3, "layers.6"), (30, "layers.30")]));
        assert!(open("id-clash", &["layers.6", "layers.20", "x"], Some(p)).is_ok_and(|ids| ids.len() == 3));
    }
}
