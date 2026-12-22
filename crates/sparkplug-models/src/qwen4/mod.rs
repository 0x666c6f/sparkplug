//! Qwen4 MoE's text model (Qwen4-35B-A3B): a reference on the CPU, and the program the engine runs.
//!
//! [`Model`] is the reference: the model in f32, one token at a time, over the weights of a `.splug`
//! artifact ([`Artifact`]) or of a checkpoint (`sparkplug_format::convert::qwen4`), with every part
//! callable by itself: a kernel's test can feed both the same numbers. `tests/qwen4.rs` holds it to
//! what transformers computes. [`Qwen4Arch`] is the same formulas as launches of kernels, with the
//! state in a slot (docs/ADRs/ADR-014-muse-qwen4.md §4 and §5); `tests/qwen4_program.rs` holds it to the
//! reference, bit for bit: to the model, and with BF16 rows to the model rounded where a device rounds
//! ([`Model::with_rows`]). Only the reference backend has all of the kernels.
//!
//! ```text
//! h = [embed[id]; 4]                                        four streams
//! before block 1:  h += n-gram features(ids, h)             ngram
//! per block:       x, g = mix(h);  h_b += g_b · mixer(x)    residual, delta or sparse
//!                  x, g = mix(h);  h_b += g_b · moe(x)      residual, moe
//! logits = head · mix(h)
//! ```
use sparkplug_core::backend_v3::Elem;
use sparkplug_core::error::ArchError;
use sparkplug_core::ids::TokenId;

mod artifact;
mod config;
mod delta;
mod draft;
mod math;
mod moe;
mod ngram;
mod program;
mod residual;
mod sparse;

pub use artifact::Artifact;
pub use config::{AttentionDims, Config, DeltaNetDims, Gate, IndexDims, MixerKind, MoeDims, NgramDims};
pub use delta::{DeltaState, GatedDeltaNet};
pub use draft::DraftLayer;
pub use moe::{Expert, Moe};
pub use ngram::{MemoryTable, NgramContext, NgramHash, NgramLayer, NgramState, NgramTable};
pub use program::{Qwen4Arch, MAX_DRAFTS};
pub use residual::{GatedResidual, Mixed};
pub use sparse::{IndexState, Selection, SparseAttention, SparseIndex, SparseState};

use math::{held, matvec};

/// Asks for parameters by name and checks how many values come back.
struct Loader<'a> {
    read: &'a mut dyn FnMut(&str) -> Result<Vec<f32>, ArchError>,
    prefix: String,
    /// How the part that loads is to hold its rows.
    rows: Elem,
}

impl Loader<'_> {
    fn within(&mut self, part: &str) -> Loader<'_> {
        Loader { read: self.read, prefix: format!("{}{part}.", self.prefix), rows: self.rows }
    }

    fn get(&mut self, name: &str, shape: &[usize]) -> Result<Vec<f32>, ArchError> {
        let name = format!("{}{name}", self.prefix);
        let w = (self.read)(&name)?;
        if w.len() != shape.iter().product::<usize>() {
            return Err(ArchError::BadShape(format!("{name}: {} values, expected {shape:?}", w.len())));
        }
        Ok(w)
    }
}

pub enum Mixer {
    DeltaNet(GatedDeltaNet),
    Sparse(SparseAttention),
}

/// A mixer and a MoE, each behind its gated residual.
pub struct Block {
    pub mixer_residual: GatedResidual,
    pub mixer: Mixer,
    pub ffn_residual: GatedResidual,
    pub moe: Moe,
}

#[derive(Debug, Clone)]
pub enum BlockState {
    DeltaNet(DeltaState),
    Sparse(SparseState),
}

impl Block {
    fn load(c: &Config, w: &mut Loader, mixer: MixerKind) -> Result<Block, ArchError> {
        Ok(Block {
            mixer_residual: GatedResidual::load(c, &mut w.within("mixer_residual"), true)?,
            mixer: match mixer {
                MixerKind::DeltaNet => Mixer::DeltaNet(GatedDeltaNet::load(c, &mut w.within("delta_net"))?),
                MixerKind::SparseAttention => Mixer::Sparse(SparseAttention::load(c, &mut w.within("sparse_attention"))?),
            },
            ffn_residual: GatedResidual::load(c, &mut w.within("ffn_residual"), true)?,
            moe: Moe::load(c, &mut w.within("moe"))?,
        })
    }

    fn start(&self) -> BlockState {
        match &self.mixer {
            Mixer::DeltaNet(m) => BlockState::DeltaNet(m.start()),
            Mixer::Sparse(_) => BlockState::Sparse(SparseState::default()),
        }
    }

    /// Runs the next token's streams through the block.
    fn step(&self, st: &mut BlockState, streams: &mut [f32]) {
        let mixed = self.mixer_residual.read(streams);
        let out = match (&self.mixer, st) {
            (Mixer::DeltaNet(m), BlockState::DeltaNet(st)) => m.step(st, &mixed.input),
            (Mixer::Sparse(m), BlockState::Sparse(st)) => m.step(st, &mixed.input),
            _ => unreachable!("a state goes with the block that made it"),
        };
        mixed.write(streams, &out);
        let mixed = self.ffn_residual.read(streams);
        mixed.write(streams, &self.moe.run(&mixed.input));
    }
}

pub struct Model {
    pub config: Config,
    rows: Elem,
    embed: Vec<f32>,
    pub ngram: Option<NgramLayer>,
    pub blocks: Vec<Block>,
    last: GatedResidual,
    head: Vec<f32>,
}

/// Everything a slot holds. It grows by [`Config::token_bytes`] a token.
#[derive(Debug, Clone)]
pub struct State {
    pub position: usize,
    pub ngram: Option<NgramState>,
    pub blocks: Vec<BlockState>,
}

/// What a slot has to keep of a position to go back to it.
///
/// The KV rows and the index keys of a sparse-attention block are append-only: going back forgets
/// the last of them. A recurrent state, a convolution's window and the keys of an unfinished group
/// were overwritten, and are copies of what they were ([`Config::checkpoint_bytes`]).
#[derive(Debug, Clone)]
pub struct Checkpoint {
    position: usize,
    ngram: Option<NgramState>,
    blocks: Vec<BlockCheckpoint>,
}

#[derive(Debug, Clone)]
enum BlockCheckpoint {
    DeltaNet(DeltaState),
    Open(Vec<f32>),
}

impl Model {
    /// Reads the text model, asking `read` for each parameter by its name (row-major values; the
    /// names and row orders of `sparkplug_format::convert::qwen4::Source::read`).
    pub fn load(config: Config, read: &mut dyn FnMut(&str) -> Result<Vec<f32>, ArchError>) -> Result<Model, ArchError> {
        Model::with_rows(Elem::F32, config, read)
    }

    /// The model with its rows held in another format. With BF16 rows it computes what the reference
    /// backend does with a program whose rows are ([`Qwen4Arch::with_rows`]), bit for bit: sums in FP32,
    /// and a rounding wherever a row goes from one launch to the next or into a slot. (That is for the
    /// recipe `fp8`. The kernels add up the groups of an INT4 matrix one by one.)
    pub fn with_rows(rows: Elem, config: Config, read: &mut dyn FnMut(&str) -> Result<Vec<f32>, ArchError>) -> Result<Model, ArchError> {
        let c = &config;
        let mut w = Loader { read, prefix: String::new(), rows };
        let embed = w.get("embed", &[c.vocab, c.dim])?;
        let head = w.get("head", &[c.vocab, c.dim])?;
        let last = GatedResidual::load(c, &mut w.within("final_residual"), false)?;
        let blocks = c.mixers.iter().enumerate().map(|(i, &m)| Block::load(c, &mut w.within(&format!("blocks.{i}")), m)).collect::<Result<_, _>>()?;
        let ngram = c.ngram.as_ref().map(|n| NgramLayer::load(c, n, &mut w.within(&format!("blocks.{}.ngram", n.block)))).transpose()?;
        Ok(Model { embed, ngram, blocks, last, head, config, rows })
    }

    pub fn start(&self) -> State {
        State { position: 0, ngram: self.ngram.as_ref().map(NgramLayer::start), blocks: self.blocks.iter().map(Block::start).collect() }
    }

    fn embedding(&self, token: TokenId) -> Result<&[f32], ArchError> {
        let (t, d) = (token as usize, self.config.dim);
        self.embed.get(t * d..(t + 1) * d).ok_or_else(|| ArchError::BadShape(format!("token {token} in a vocabulary of {}", self.config.vocab)))
    }

    fn head(&self, x: &[f32]) -> Vec<f32> {
        matvec(self.rows, &self.head, x)
    }

    /// Runs the next token and returns its streams after the last block: what [`Model::logits`] and
    /// the draft layer read. After an error from the table the slot is between two tokens: go back to
    /// a checkpoint.
    pub fn step(&self, st: &mut State, token: TokenId, table: &dyn NgramTable) -> Result<Vec<f32>, ArchError> {
        if st.position == self.config.max_position {
            return Err(ArchError::BadShape(format!("position {} is beyond the model's context", st.position)));
        }
        let mut streams = self.embedding(token)?.repeat(self.config.branches);
        // The rows are known now and wanted after the first blocks.
        let mut rows = vec![];
        if let (Some(layer), Some(n)) = (&self.ngram, &st.ngram) {
            rows = layer.hash.rows(&n.context, token);
            table.prefetch(&rows);
        }
        for (i, (block, state)) in self.blocks.iter().zip(&mut st.blocks).enumerate() {
            if let (Some(d), Some(layer), Some(n)) = (&self.config.ngram, &self.ngram, &mut st.ngram) {
                if d.block == i {
                    let mut embed = vec![0f32; d.embed_dim];
                    table.gather(&rows, &mut embed)?;
                    let features = layer.step(n, &embed, &streams);
                    streams = held(self.rows, streams.iter().zip(features).map(|(h, f)| h + f).collect());
                    layer.hash.push(&mut n.context, token);
                }
            }
            block.step(state, &mut streams);
        }
        st.position += 1;
        Ok(streams)
    }

    /// The scores of the next token.
    pub fn logits(&self, streams: &[f32]) -> Vec<f32> {
        self.head(&self.last.read(streams).input)
    }

    pub fn checkpoint(&self, st: &State) -> Checkpoint {
        let block = |b: &BlockState| match b {
            BlockState::DeltaNet(s) => BlockCheckpoint::DeltaNet(s.clone()),
            BlockState::Sparse(s) => BlockCheckpoint::Open(s.index.open.clone()),
        };
        Checkpoint { position: st.position, ngram: st.ngram.clone(), blocks: st.blocks.iter().map(block).collect() }
    }

    /// Takes a slot back to an earlier position of its own.
    pub fn rewind(&self, st: &mut State, to: &Checkpoint) {
        assert!(to.position <= st.position, "a checkpoint of position {} for a slot at {}", to.position, st.position);
        st.position = to.position;
        st.ngram = to.ngram.clone();
        for ((block, state), kept) in self.blocks.iter().zip(&mut st.blocks).zip(&to.blocks) {
            match (&block.mixer, state, kept) {
                (_, BlockState::DeltaNet(s), BlockCheckpoint::DeltaNet(k)) => *s = k.clone(),
                (Mixer::Sparse(m), BlockState::Sparse(s), BlockCheckpoint::Open(open)) => m.rewind(s, to.position, open),
                _ => unreachable!("a checkpoint is made from a state of the same model"),
            }
        }
    }
}
