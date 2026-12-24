//! `--streams-after`: the wide residual behind some layers of the trunk, for a drafter that reads other taps than the
//! three of a shard (DFlash-2 reads five readouts of it, `docs/V2_MTP_DRAFTER.md` §9.3).
//!
//! The rows are not in a shard. `streams_after_LL.bf16` has `3 · d_model` BF16 values for every token, in the order of
//! the input: the three streams as the K02 launch behind layer `LL` leaves them. `streams.json` has the three gains
//! that the final readout reads them with. A file is whole only if the export ended with 0: of a sequence that failed
//! it has the rows that were read.
use std::fs::{self, File, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

use sparkplug_core::backend::{Backend, Dev, SpkResidNormArgs, SPK_RN_READ_A};
use sparkplug_core::error::BackendError;
use sparkplug_core::weights::{TensorRole, WeightStore};

use crate::cli::ExportTapsArgs;
use crate::fail::{Fail, Result, INVALID_ARTIFACT, IO};

/// What an export has made before it has a row to write. Dropped, it is gone again, or else the same command would find
/// it there the next time and refuse it.
struct Unused {
    files: Vec<PathBuf>,
    dir: Option<PathBuf>,
}

impl Unused {
    /// There are rows now, and they stay whatever comes of the export.
    fn keep(&mut self) {
        self.files.clear();
        self.dir = None;
    }
}

impl Drop for Unused {
    fn drop(&mut self) {
        self.files.iter().for_each(|file| drop(fs::remove_file(file)));
        // Only if nothing else is in it.
        self.dir.iter().for_each(|dir| drop(fs::remove_dir(dir)));
    }
}

/// The files of an export, made before the weights are loaded. None of them replaces a file that is there.
pub struct Files {
    unused: Unused,
    dir: PathBuf,
    layers: Vec<(u16, BufWriter<File>)>,
}

/// What `--streams-after` and `--streams-out` ask for, with a trunk whose last layer is `last`.
pub fn place(args: &ExportTapsArgs, last: u16) -> Result<Option<Files>> {
    let Some(dir) = &args.streams_out else { return Ok(None) };
    let layers = &args.streams_after;
    if layers.is_empty() || !layers.is_sorted_by(|a, b| a < b) || layers.iter().any(|&l| l > last) {
        return Err(Fail::usage(format!("--streams-after takes strictly increasing trunk layers up to the final one ({last})")));
    }
    let unusable = |path: &Path, e: std::io::Error| Fail::new(IO, format!("--streams-out {}: {e}", path.display()));
    let mut unused = Unused { files: vec![], dir: (!dir.exists()).then(|| dir.clone()) };
    fs::create_dir_all(dir).map_err(|e| unusable(dir, e))?;
    let mut new = |name: String| -> Result<File> {
        let path = dir.join(name);
        let file = OpenOptions::new().write(true).create_new(true).open(&path).map_err(|e| unusable(&path, e))?;
        unused.files.push(path);
        Ok(file)
    };
    // First, so that a directory that holds an export already is refused before it gains a file.
    drop(new("streams.json".into())?);
    let layers = layers.iter().map(|&l| Ok((l, BufWriter::new(new(format!("streams_after_{l:02}.bf16"))?)))).collect::<Result<_>>()?;
    Ok(Some(Files { unused, dir: dir.clone(), layers }))
}

/// The capture: the K02 launches that leave the streams of the layers, by the norm weights that each reads with.
pub struct Dump {
    files: Files,
    norms: Vec<Dev>,
    final_norm: Dev,
    d_model: usize,
    described: bool,
}

impl Dump {
    pub fn of(files: Files, store: &dyn WeightStore, last: u16, d_model: usize) -> Result<Dump> {
        let found = |role, layer: Option<u16>| {
            store
                .tensor(role, layer)
                .map(|t| t.device_addr)
                .map_err(|e| Fail::new(INVALID_ARTIFACT, format!("{role:?} of layer {layer:?}, which the capture reads: {e}")))
        };
        let final_norm = found(TensorRole::FinalNorm, None)?;
        // The streams of a layer are whole once the next block's mixer has read them, and those of the last layer once
        // the final readout has.
        let norm = |layer: u16| if layer == last { Ok(final_norm) } else { found(TensorRole::ResidMixerNorm, Some(layer + 1)) };
        let norms = files.layers.iter().map(|(l, _)| norm(*l)).collect::<Result<Vec<_>>>()?;
        if norms.contains(&0) || (1..norms.len()).any(|i| norms[..i].contains(&norms[i])) {
            return Err(Fail::new(INVALID_ARTIFACT, "the norms behind the layers of --streams-after have no places of their own in memory"));
        }
        Ok(Dump { files, norms, final_norm, d_model, described: false })
    }

    /// After a K02 launch of a sequence that is exported: writes the streams it left, if they are asked for. The inner
    /// error is what is wrong with a file, the outer one what the device refuses.
    pub fn after(&mut self, a: &SpkResidNormArgs, inner: &mut dyn Backend) -> std::result::Result<std::result::Result<(), String>, BackendError> {
        if a.ops & SPK_RN_READ_A == 0 {
            return Ok(Ok(()));
        }
        if a.weight_a == self.final_norm && !self.described {
            self.described = true;
            let layers: Vec<u16> = self.files.layers.iter().map(|(l, _)| *l).collect();
            let text = serde_json::json!({ "d_model": self.d_model, "layers": layers, "readout_gains": a.read_a, "dtype": "bf16" });
            if let Err(e) = fs::write(self.files.dir.join("streams.json"), format!("{text}\n")) {
                return Ok(Err(format!("streams.json: {e}")));
            }
        }
        let Some(i) = self.norms.iter().position(|&norm| norm == a.weight_a) else { return Ok(Ok(())) };
        self.files.unused.keep();
        let mut bytes = vec![0; a.rows as usize * 3 * self.d_model * 2];
        inner.read(a.streams, &mut bytes)?;
        let (layer, file) = &mut self.files.layers[i];
        // Flushed with every pass: a sequence that is in a shard has its rows here.
        Ok(file.write_all(&bytes).and_then(|()| file.flush()).map_err(|e| format!("streams_after_{layer:02}.bf16: {e}")))
    }
}
