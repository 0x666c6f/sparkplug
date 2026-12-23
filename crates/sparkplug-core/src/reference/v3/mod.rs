//! The reference kernels of [`crate::backend_v3`]: K17, K18, and the families they extend.
//!
//! They run over any [`Memory`]; the reference backend's is [`Mem`]. A row's sums are taken as its
//! format says ([`Elem`]).
//! In FP32 every kernel repeats a part of `sparkplug_models::qwen4` operation by operation, so a
//! program made of them can be held to that model bit by bit; in BF16 `linear` is K03, and
//! `attend_window` without a window K16.
//!
//! Decode steps and prefill passes run the same code row by row, so a state reached by one is the
//! state the other reaches, to the bit.
use super::common::{invalid, Matrix};
use super::Mem;
use crate::arch::GridBitmap;
use crate::backend::{Dev, SpkSlotView, SpkStepCtl, SpkWeight};
use crate::backend_v3::{Elem, SpkRowsAt, V3Call};
use crate::error::BackendError;
use crate::layouts;
use crate::numerics::{bf16_slice_to_f32, f32_bytes, f32_slice, f32_to_bf16_bytes, round_bf16};
use crate::weights::TensorFormat;

mod attend;
mod delta;
mod dflash;
mod head;
mod linear;
mod moe;
mod ngram;
mod nvfp4;
mod packed;
mod qkv;
mod ring;
mod streams;
#[cfg(test)]
mod tests;

/// Runs one launch.
pub fn run(m: &mut dyn Memory, call: &V3Call<'_>) -> Result<(), BackendError> {
    match *call {
        V3Call::EmbedStreams(a) => streams::embed(m, a),
        V3Call::Linear(a) => linear::linear(m, a),
        V3Call::Head(a) => head::head(m, a),
        V3Call::DraftHead(a) => streams::draft_head(m, a),
        V3Call::Qkv(a) => qkv::qkv(m, a),
        V3Call::Attend(a) => attend::attend(m, a),
        V3Call::GatedDelta(a) => delta::gated_delta(m, a),
        V3Call::GroupIndex(a) => attend::group_index(m, a),
        V3Call::StreamMix(a) => streams::mix(m, a),
        V3Call::Route(a) => moe::route(m, a),
        V3Call::Experts(a) => moe::experts(m, a),
        V3Call::NgramRows(a) => ngram::rows(m, a),
        V3Call::NgramGather(a) => ngram::gather(m, a),
        V3Call::NgramMix(a) => ngram::mix(m, a),
        V3Call::EmbedPacked(a) => packed::embed(m, a),
        V3Call::CenteredNorm(a) => packed::centered_norm(m, a),
        V3Call::AttendBlock(a) => dflash::attend_block(m, a),
        V3Call::CopyRows(a) => dflash::copy_rows(m, a),
        V3Call::GroupedConv(a) => dflash::grouped_conv(m, a),
        V3Call::SelectDrafts(a) => dflash::select_drafts(m, a),
        V3Call::QkvInRing(a) => ring::qkv(m, a),
        V3Call::AttendInRing(a) => ring::attend(m, a),
        V3Call::BlockInRing(a) => ring::attend_block(m, a),
        V3Call::KeepRing(a) => ring::keep(m, a),
    }
}

/// The memory a kernel addresses.
pub trait Memory {
    fn load(&mut self, at: Dev, out: &mut [u8]) -> Result<(), BackendError>;
    fn store(&mut self, at: Dev, bytes: &[u8]) -> Result<(), BackendError>;
    /// The `n` bytes at `at`. A memory that can tell whether they are there does so before it makes room
    /// for them: `n` may be whatever a descriptor says.
    fn fetch(&mut self, at: Dev, n: usize) -> Result<Vec<u8>, BackendError> {
        let mut b = vec![0u8; n];
        self.load(at, &mut b)?;
        Ok(b)
    }
}

impl Memory for Mem {
    fn load(&mut self, at: Dev, out: &mut [u8]) -> Result<(), BackendError> {
        self.read_into(at, out)
    }
    fn store(&mut self, at: Dev, bytes: &[u8]) -> Result<(), BackendError> {
        self.write(at, bytes)
    }
    fn fetch(&mut self, at: Dev, n: usize) -> Result<Vec<u8>, BackendError> {
        self.read(at, n)
    }
}

impl dyn Memory + '_ {
    fn bytes(&mut self, at: Dev, n: usize) -> Result<Vec<u8>, BackendError> {
        self.fetch(at, n)
    }

    fn f32s(&mut self, at: Dev, n: usize) -> Result<Vec<f32>, BackendError> {
        Ok(f32_slice(&self.bytes(at, 4 * n)?))
    }

    fn bf16s(&mut self, at: Dev, n: usize) -> Result<Vec<f32>, BackendError> {
        self.elems(at, n, Elem::Bf16)
    }

    fn u32s(&mut self, at: Dev, n: usize) -> Result<Vec<u32>, BackendError> {
        Ok(self.bytes(at, 4 * n)?.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect())
    }

    fn u64s(&mut self, at: Dev, n: usize) -> Result<Vec<u64>, BackendError> {
        Ok(self.bytes(at, 8 * n)?.chunks_exact(8).map(|b| u64::from_le_bytes(b.try_into().unwrap())).collect())
    }

    fn put_f32s(&mut self, at: Dev, v: &[f32]) -> Result<(), BackendError> {
        self.store(at, &f32_bytes(v))
    }

    fn put_u32s(&mut self, at: Dev, v: &[u32]) -> Result<(), BackendError> {
        self.store(at, &v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())
    }

    fn elems(&mut self, at: Dev, n: usize, e: Elem) -> Result<Vec<f32>, BackendError> {
        let b = self.bytes(at, n * e.bytes() as usize)?;
        Ok(match e {
            Elem::Bf16 => bf16_slice_to_f32(&b),
            Elem::F32 => f32_slice(&b),
        })
    }

    fn put_elems(&mut self, at: Dev, v: &[f32], e: Elem) -> Result<(), BackendError> {
        self.store(
            at,
            &match e {
                Elem::Bf16 => f32_to_bf16_bytes(v),
                Elem::F32 => f32_bytes(v),
            },
        )
    }

    /// Row `r` of `[rows, width]` at `at`.
    fn row(&mut self, at: Dev, r: usize, width: usize, e: Elem) -> Result<Vec<f32>, BackendError> {
        self.elems(at + (r * width) as u64 * e.bytes(), width, e)
    }

    /// Writes row `r` of `[rows, v.len()]` at `at`.
    fn put_row(&mut self, at: Dev, r: usize, v: &[f32], e: Elem) -> Result<(), BackendError> {
        self.put_elems(at + (r * v.len()) as u64 * e.bytes(), v, e)
    }

    fn matrix(&mut self, w: &SpkWeight) -> Result<Matrix, BackendError> {
        let (n, k) = (w.n as usize, w.k as usize);
        let bytes = self.bytes(w.dev, w.bytes as usize)?;
        match TensorFormat::from_u16(w.format as u16) {
            Some(TensorFormat::RawBf16) if bytes.len() as u128 == 2 * n as u128 * k as u128 => Ok(Matrix::Dense { n, k, w: bf16_slice_to_f32(&bytes) }),
            Some(TensorFormat::Int4G32T16) if n % 16 == 0 && k % 32 == 0 && bytes.len() as u64 == (n / 16) as u64 * layouts::int4_stride(k as u64) => {
                Ok(Matrix::Group(layouts::int4_decode(&bytes, n, k)))
            }
            Some(TensorFormat::PackedInt4G256) => super::common::packed_int4(w, &bytes),
            f => invalid(format!("{} bytes of {f:?} are no matrix [{n}, {k}]", bytes.len())),
        }
    }

    fn ctl(&mut self, at: Dev) -> Result<SpkStepCtl, BackendError> {
        if at == 0 {
            return invalid("this launch needs the step control block");
        }
        Ok(SpkStepCtl::from_bytes(&self.bytes(at, SpkStepCtl::BYTES)?))
    }

    /// The tokens of a launch's rows: at `ids`, or in the step control block.
    fn tokens(&mut self, ids: Dev, ctl: Dev, rows: u32) -> Result<Vec<u32>, BackendError> {
        if ids != 0 {
            return self.u32s(ids, rows as usize);
        }
        let window = self.ctl(ctl)?.window_ids;
        match window.get(..rows as usize) {
            Some(w) => Ok(w.to_vec()),
            None => invalid(format!("{rows} rows, and the step control block holds {}", window.len())),
        }
    }
}

fn elem(code: u32) -> Result<Elem, BackendError> {
    Elem::from_u32(code).map_or_else(|| invalid(format!("rows of format {code}")), Ok)
}

/// `at + index · width` elements of `e`.
fn offset(e: Elem, index: usize, width: usize) -> u64 {
    (index * width) as u64 * e.bytes()
}

impl Elem {
    fn sum(self, terms: impl Iterator<Item = f32>) -> f32 {
        match self {
            Elem::Bf16 => terms.sum(),
            Elem::F32 => terms.map(|x| x as f64).sum::<f64>() as f32,
        }
    }

    fn dot(self, a: &[f32], b: &[f32]) -> f32 {
        debug_assert_eq!(a.len(), b.len());
        self.sum_products(a.iter().zip(b))
    }

    /// Products of FP32 values are exact in FP64.
    fn sum_products<'a>(self, terms: impl Iterator<Item = (&'a f32, &'a f32)>) -> f32 {
        match self {
            Elem::Bf16 => terms.map(|(x, y)| x * y).sum(),
            Elem::F32 => terms.map(|(&x, &y)| x as f64 * y as f64).sum::<f64>() as f32,
        }
    }

    /// `w · x`. An INT4 matrix is applied as K03 applies it, whatever the rows.
    fn matvec(self, w: &Matrix, x: &[f32]) -> Vec<f32> {
        match (self, w) {
            (Elem::F32, Matrix::Dense { k, w, .. }) => w.chunks_exact(*k).map(|row| self.dot(row, x)).collect(),
            _ => {
                let mut y = vec![0.0; w.n()];
                w.matvec(x, &mut y);
                y
            }
        }
    }

    /// `x / √(mean(x²) + ε) · scale`, times factors; the mean is over each run of `group` elements.
    /// Factors for one run serve all of them.
    fn rms_norm(self, x: &mut [f32], factors: Option<&[f32]>, group: usize, eps: f32, scale: f32) {
        for (i, run) in x.chunks_exact_mut(group).enumerate() {
            let r = 1.0 / (self.dot(run, run) / group as f32 + eps).sqrt() * scale;
            match factors {
                Some(w) => run.iter_mut().zip(&w[i * group % w.len()..]).for_each(|(x, w)| *x = *x * r * w),
                None => run.iter_mut().for_each(|x| *x *= r),
            }
        }
    }

    /// A softmax, its largest term one before the division.
    fn softmax(self, scores: &[f32]) -> Vec<f32> {
        let top = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let p: Vec<f32> = scores.iter().map(|s| (s - top).exp()).collect();
        let sum = self.sum(p.iter().copied());
        p.into_iter().map(|p| p / sum).collect()
    }

    /// `v` as rows in this format hold it.
    fn round(self, v: &mut [f32]) {
        if self == Elem::Bf16 {
            v.iter_mut().for_each(|v| *v = round_bf16(*v));
        }
    }
}

/// Σ taps[j] · rows[j · stride]: one channel of a depthwise convolution.
fn tap_sum(e: Elem, taps: &[f32], rows: &[f32], stride: usize) -> f32 {
    e.sum_products(taps.iter().zip(rows.iter().step_by(stride)))
}

/// The slot a launch's rows stand in, and the positions they stand at.
struct Slot {
    at: SpkRowsAt,
    view: SpkSlotView,
    /// Position of row 0.
    p0: u64,
    ring_base: u32,
    checkpoints: u128,
}

impl Slot {
    fn open(m: &mut dyn Memory, at: &SpkRowsAt) -> Result<Slot, BackendError> {
        if at.slot == 0 {
            return invalid("this launch needs the active-slot record");
        }
        let view = SpkSlotView::from_bytes(&m.bytes(at.slot, SpkSlotView::BYTES)?);
        let (mut p0, mut ring_base, mut checkpoints) = (at.start_position, at.ring_in, 0);
        if at.from_ctl != 0 {
            let ctl = m.ctl(at.ctl)?;
            (p0, ring_base) = (p0 + ctl.position, ctl.ring_base);
        } else if at.checkpoint_bitmap != 0 {
            checkpoints = u128::from_le_bytes(m.bytes(at.checkpoint_bitmap, 16)?.try_into().unwrap());
        }
        if p0 + at.rows as u64 > view.capacity_tokens {
            return invalid(format!("rows at [{p0}, {}) in a slot of {} tokens", p0 + at.rows as u64, view.capacity_tokens));
        }
        Ok(Slot { at: *at, view, p0, ring_base, checkpoints })
    }

    /// Checks that `[offset, offset + bytes)` is part of a ring entry.
    fn owns(&self, offset: u64, bytes: u64) -> Result<(), BackendError> {
        if offset + bytes > self.view.recurrent_bytes {
            return invalid(format!("state at [{offset}, {}) of a ring entry of {} bytes", offset + bytes, self.view.recurrent_bytes));
        }
        Ok(())
    }

    fn entry(&self, e: u32) -> Result<Dev, BackendError> {
        if e >= self.view.ring_entries || self.view.ring == 0 {
            return invalid(format!("ring entry {e} of {}", self.view.ring_entries));
        }
        Ok(self.view.ring + e as u64 * self.view.recurrent_bytes)
    }

    /// The entry with the state before row 0.
    fn before(&self) -> Result<Dev, BackendError> {
        self.entry(self.ring_base)
    }

    /// The entries and records that take the state after row `r`.
    fn after(&self, r: u32) -> Result<Vec<Dev>, BackendError> {
        if self.at.from_ctl != 0 {
            return Ok(vec![self.entry((self.ring_base + 1 + r) % self.view.ring_entries.max(1))?]);
        }
        let mut to = vec![];
        let (p, first) = (self.p0 + r as u64 + 1, GridBitmap::first_grid(self.p0));
        // A pass has 128 grid positions at most.
        let bit = p.checked_sub(first).filter(|b| b % 64 == 0 && b / 64 < 128).map(|b| b / 64);
        if let Some(bit) = bit.filter(|b| self.checkpoints >> b & 1 == 1) {
            if self.at.checkpoint_out == 0 {
                return invalid("a checkpoint is asked for, and there is nowhere to put it");
            }
            let record = (self.checkpoints & ((1 << bit) - 1)).count_ones() as u64;
            to.push(self.at.checkpoint_out + record * self.view.recurrent_bytes);
        }
        if r + 1 == self.at.rows {
            to.push(self.entry(self.at.ring_out)?);
        }
        Ok(to)
    }
}
