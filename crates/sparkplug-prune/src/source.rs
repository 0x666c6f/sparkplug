//! Where dense expert records come from: a SafeTensors checkpoint, the expert tensors of a
//! `.splug` artifact, or synthetic fixtures. Every source hands out records in the dense layout
//! of [`RecordLayout::dense`], so the analyzer and the repacker never see a container format.
use std::fs::File;
use std::io::ErrorKind;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

use crate::error::{PruneError, Result};
use crate::fixture::LayerFixture;
use crate::payload::{FfnGeom, PayloadKind, RecordLayout};
use crate::safetensors::SafetensorsSource;
use crate::splug::SplugSource;

/// One layer of experts in a source.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SourceLayer {
    /// The layer's name in the source, for example `layers.7` or `blk.4.moe.experts`.
    pub name: String,
    /// The block index: 0–39 for the reference model, 40 for its MTP drafter block (the `.splug`
    /// `TensorDesc.layer` convention).
    pub layer_id: u32,
    pub kind: PayloadKind,
    pub geom: FfnGeom,
    pub n_experts: u32,
    /// The WHT64 sign mask for `W25Q2`, else 0.
    pub aux: u64,
}

impl SourceLayer {
    pub fn layout(&self) -> Result<RecordLayout> {
        RecordLayout::dense(self.kind, self.geom)
    }

    /// Bytes of one expert that a read of `parts` fetches.
    pub fn read_bytes(&self, parts: Parts) -> Result<u64> {
        let l = self.layout()?;
        let planes = |m: &crate::payload::MatrixPlanes| (m.codes.bytes + m.scales.map_or(0, |s| s.bytes)) as u64;
        Ok(match parts {
            Parts::Down => planes(&l.down),
            Parts::All => l.row_matrices().map(|m| planes(&m)).sum::<u64>() + planes(&l.down),
        })
    }
}

/// How much of a record a reader wants.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Parts {
    /// Only `down_proj`: enough to decide which units are dead, at about half the I/O. The
    /// `up_proj` and `gate_proj` planes of the returned record are zero.
    Down,
    All,
}

pub trait ExpertSource: Sync {
    /// One line saying what this is.
    fn describe(&self) -> String;

    fn layers(&self) -> &[SourceLayer];

    /// Reads expert `expert` of layer index `layer` into `record`, in the dense layout.
    fn read(&self, layer: usize, expert: u32, parts: Parts, record: &mut Vec<u8>) -> Result<()>;

    /// Sixteen bytes identifying the source; all zero when it has no stable identity.
    fn source_id(&self) -> [u8; 16];

    /// The files that are read for it, none for a source in memory: what is made from the source must
    /// not be written over one of them.
    fn files(&self) -> Vec<PathBuf> {
        Vec::new()
    }
}

/// `m` of `n` expert ids, evenly spaced and centred: `⌊(i + ½)·n / m⌋`. For 64 of 512 these are
/// 4, 12, 20, … — the ids the census script of ADR-012 (`tools/dead_units.py`) reads, so sampled
/// counts are comparable. `None`, or `m ≥ n`, is every expert.
pub fn sample_ids(n: u32, m: Option<u32>) -> Vec<u32> {
    match m {
        Some(m) if m < n => (0..m as u64).map(|i| ((2 * i + 1) * n as u64 / (2 * m as u64)) as u32).collect(),
        _ => (0..n).collect(),
    }
}

/// The layers of `whose` that a selection names by id; every one if there is no selection. An id that
/// no layer has is an error: a run over the others would look like the one that was asked for.
pub fn select<L>(whose: &str, layers: impl IntoIterator<Item = L>, id: impl Fn(&L) -> u32, only: Option<&[u32]>) -> Result<Vec<L>> {
    let mut layers: Vec<L> = layers.into_iter().collect();
    if let Some(only) = only {
        if let Some(missing) = only.iter().find(|&&i| layers.iter().all(|l| id(l) != i)) {
            let there: Vec<String> = layers.iter().map(|l| id(l).to_string()).collect();
            return Err(PruneError::invalid(format!("{whose} has no layer {missing}, its layers are {}", there.join(", "))));
        }
        layers.retain(|l| only.contains(&id(l)));
    }
    if layers.is_empty() {
        return Err(PruneError::invalid(format!("no layer of {whose} is selected")));
    }
    Ok(layers)
}

/// The end of a source's one line if it holds expert layers that it does not hand out: the first with
/// the reason, and the number of the others.
pub(crate) fn left_out(skipped: &[(String, String)]) -> String {
    match skipped {
        [] => String::new(),
        [(name, why)] => format!("; left out: {name} ({why})"),
        [(name, why), others @ ..] => format!("; left out: {name} ({why}) and {} more", others.len()),
    }
}

/// The first bytes of a file. One that ends before them is truncated; any other failure is the disk's.
pub(crate) fn head_of<const N: usize>(file: &File, path: &Path, what: &str) -> Result<[u8; N]> {
    let mut head = [0u8; N];
    match file.read_exact_at(&mut head, 0) {
        Ok(()) => Ok(head),
        Err(e) if e.kind() == ErrorKind::UnexpectedEof => Err(PruneError::Truncated(format!("{} is shorter than {what}", path.display()))),
        Err(e) => Err(PruneError::io(path.display(), e)),
    }
}

/// Opens a path as whatever it is: a directory of SafeTensors shards, one shard, or a `.splug`
/// artifact.
pub fn open(path: &Path) -> Result<Box<dyn ExpertSource>> {
    let meta = std::fs::metadata(path).map_err(|e| PruneError::io(path.display(), e))?;
    if meta.is_dir() {
        return Ok(Box::new(SafetensorsSource::open(path)?));
    }
    let magic: [u8; 8] = head_of(&File::open(path).map_err(|e| PruneError::io(path.display(), e))?, path, "a header")?;
    if magic == crate::splug::MAGIC {
        Ok(Box::new(SplugSource::open(path)?))
    } else if magic == crate::mask::MAGIC {
        Err(PruneError::invalid(format!("{} is a prune pack, not a source of dense experts: use `inspect`", path.display())))
    } else {
        Ok(Box::new(SafetensorsSource::open(path)?))
    }
}

/// Synthetic layers held in memory.
#[derive(Debug)]
pub struct FixtureSource {
    layers: Vec<SourceLayer>,
    fixtures: Vec<LayerFixture>,
    id: [u8; 16],
}

impl FixtureSource {
    pub fn new(layers: Vec<(String, LayerFixture)>) -> FixtureSource {
        let mut hasher = blake3::Hasher::new();
        let mut out = Vec::with_capacity(layers.len());
        let mut fixtures = Vec::with_capacity(layers.len());
        for (name, fx) in layers {
            fx.experts.iter().for_each(|e| {
                hasher.update(&e.record);
            });
            out.push(SourceLayer { name, layer_id: fx.layer_id, kind: fx.kind, geom: fx.geom, n_experts: fx.experts.len() as u32, aux: fx.kind.aux() });
            fixtures.push(fx);
        }
        let mut id = [0u8; 16];
        id.copy_from_slice(&hasher.finalize().as_bytes()[..16]);
        FixtureSource { layers: out, fixtures, id }
    }

    pub fn fixtures(&self) -> &[LayerFixture] {
        &self.fixtures
    }
}

impl ExpertSource for FixtureSource {
    fn describe(&self) -> String {
        format!("{} synthetic layers", self.layers.len())
    }

    fn layers(&self) -> &[SourceLayer] {
        &self.layers
    }

    fn read(&self, layer: usize, expert: u32, parts: Parts, record: &mut Vec<u8>) -> Result<()> {
        let fx = self
            .fixtures
            .get(layer)
            .and_then(|l| l.experts.get(expert as usize))
            .ok_or_else(|| PruneError::invalid(format!("no expert {expert} in layer {layer}")))?;
        record.clear();
        record.extend_from_slice(&fx.record);
        if parts == Parts::Down {
            let l = fx.layout();
            record[..l.down.codes.offset].fill(0);
        }
        Ok(())
    }

    fn source_id(&self) -> [u8; 16] {
        self.id
    }
}

/// Convenience for tests and the self-test: the geometry of a small expert of `kind`.
pub fn small_geom(kind: PayloadKind, gated: bool) -> FfnGeom {
    FfnGeom { hidden: 256, d_in: 64, d_out: 32, gated: gated && kind.supports_gate() }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::{scan_record_columns, scan_record_rows};

    #[test]
    fn sampled_ids_are_the_census_ids() {
        assert_eq!(sample_ids(512, Some(64))[..4], [4, 12, 20, 28]);
        assert_eq!(sample_ids(512, Some(64)).len(), 64);
        assert_eq!(*sample_ids(512, Some(64)).last().unwrap(), 508);
        assert_eq!(sample_ids(512, Some(8)), vec![32, 96, 160, 224, 288, 352, 416, 480]);
        assert_eq!(sample_ids(512, Some(1)), vec![256]);
        assert_eq!(sample_ids(8, Some(3)), vec![1, 4, 6]);
        assert_eq!(sample_ids(6, None), vec![0, 1, 2, 3, 4, 5]);
        assert_eq!(sample_ids(6, Some(6)), sample_ids(6, Some(99)));
        assert_eq!(sample_ids(6, Some(0)), Vec::<u32>::new());
    }

    #[test]
    fn a_file_that_cannot_be_read_is_not_called_short() {
        // The first page of a process is mapped nowhere, and its file says EIO there, as a bad disk does.
        let (bad, empty) = (Path::new("/proc/self/mem"), Path::new("/dev/null"));
        for e in [open(bad).err().unwrap(), SplugSource::open(bad).err().unwrap()] {
            assert!(matches!(&e, PruneError::Io(m) if m.starts_with("/proc/self/mem: ")), "{e}");
        }
        // One that ends is short.
        for e in [open(empty).err().unwrap(), SplugSource::open(empty).err().unwrap()] {
            assert!(matches!(&e, PruneError::Truncated(m) if m.contains("/dev/null is shorter than")), "{e}");
        }
    }

    #[test]
    fn a_fixture_source_serves_whole_records_and_down_only_records() {
        let fx = LayerFixture::generate(3, PayloadKind::Mxfp4, small_geom(PayloadKind::Mxfp4, false), 4, 11, 0.2);
        let src = FixtureSource::new(vec![("layers.5".into(), fx.clone())]);
        assert_eq!(src.layers().len(), 1);
        let l = &src.layers()[0];
        assert_eq!((l.layer_id, l.n_experts, l.kind, l.name.as_str()), (3, 4, PayloadKind::Mxfp4, "layers.5"));
        assert_eq!(l.read_bytes(Parts::All).unwrap(), l.layout().unwrap().bytes as u64);
        assert_eq!(l.read_bytes(Parts::Down).unwrap(), 32 * 128 + 32 * 8);
        let mut rec = Vec::new();
        src.read(0, 2, Parts::All, &mut rec).unwrap();
        assert_eq!(rec, fx.experts[2].record);
        src.read(0, 2, Parts::Down, &mut rec).unwrap();
        let layout = l.layout().unwrap();
        assert_eq!(scan_record_columns(&rec, &layout, false).unwrap().zero.iter_ones().collect::<Vec<_>>(), fx.experts[2].dead_units);
        assert_eq!(scan_record_rows(&rec, &layout).unwrap()[0].zero.count_ones(), 256, "the up_proj planes of a down-only read are zero");
        assert!(src.read(0, 4, Parts::All, &mut rec).is_err() && src.read(1, 0, Parts::All, &mut rec).is_err());
        assert_ne!(src.source_id(), [0; 16]);
        assert!(src.files().is_empty(), "a source in memory is read from no file");
        assert_eq!(src.source_id(), FixtureSource::new(vec![("x".into(), fx)]).source_id(), "the identity is the content");
    }
}
