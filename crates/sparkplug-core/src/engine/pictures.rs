//! Pictures on their way into their prompts (docs/P6_VISION_GPU.md §6.2, §6.3 and §6.6).
//!
//! The rows a picture has in a prompt come out of the image encoder, whose pass over a large one takes longer than a
//! prefill pass. So it runs piece by piece, in the place of the prefill pass of a round, and between two pieces every
//! stream has its step. One picture is under way at a time. Its rows wait in a buffer until the prefill pass that puts
//! them into the slot has run, and then the next one may begin.
use smallvec::SmallVec;

use super::fault::too_many;
use super::prefill::PASS_ROWS;
use super::step::{Active, Phase, Runner};
use super::*;
use crate::arch::{ArchSpec, PictureRows, PrefillPass};
use crate::backend::{Dev, MemClass};
use crate::ids::{Position, TokenId};
use crate::numerics::f32_to_bf16;
use crate::picture::{put_marks, run_tokens, Marks, Picture};
use crate::state::CachePolicy;

/// Which picture has the encoder, or the buffer: that of a request with this number among the request's.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Stage {
    Idle,
    Encoding(RequestId, usize),
    /// Its rows are in the buffer, and the slot does not have all of them yet.
    Ready(RequestId, usize),
}

/// What an engine with an image encoder keeps for its pictures.
pub(super) struct Desk {
    pub spec: PictureSpec,
    marks: Marks,
    /// The rows of one picture, `[max_tokens, width]` in BF16.
    rows: Dev,
    /// 0, 1, 2, … as u32 ([`PassPictures::counting`](crate::arch::PassPictures::counting)).
    pub counting: Dev,
    stage: Stage,
    /// The encoder had the last turn: a prompt that can be read is next.
    prompts_next: bool,
}

impl Desk {
    pub fn open(spec: PictureSpec, arch: &ArchSpec, backend: &mut dyn Backend) -> Result<Desk, EngineError> {
        if spec.width != arch.d_model || spec.image.max(spec.image_break).max(spec.image_end) >= arch.vocab_size {
            return Err(EngineError::Config(format!("an image encoder of width {} for a model of width {}", spec.width, arch.d_model)));
        }
        let rows = backend.alloc(spec.max_tokens as u64 * spec.width as u64 * 2, MemClass::Scratch)?.dev;
        let counting = backend.alloc(spec.max_tokens as u64 * 4, MemClass::Scratch)?.dev;
        backend.write(counting, &(0..spec.max_tokens).flat_map(u32::to_le_bytes).collect::<Vec<u8>>())?;
        Ok(Desk { spec, marks: Marks::default(), rows, counting, stage: Stage::Idle, prompts_next: false })
    }

    /// The position behind the last `[IMG]` of `p`.
    fn end(&self, p: &Picture) -> Position {
        (p.at + run_tokens(self.spec.shape(&p.image)) - 1) as Position
    }

    /// The first picture of `a` with rows that the slot does not have.
    fn wanted(&self, a: &Active) -> Option<usize> {
        a.q.req.pictures.iter().position(|p| a.read < self.end(p))
    }

    /// Up to where the prompt of `a` can be read now; `None` while it waits for a picture. A few rows in front of one
    /// wait with it: they cost a pass of their own otherwise.
    pub fn readable(&self, a: &Active) -> Option<Position> {
        let all = Some(a.q.req.prompt.len() as Position - 1);
        let Some(first) = self.wanted(a) else { return all };
        let ready = self.stage == Stage::Ready(a.q.id, first);
        let Some(next) = a.q.req.pictures.get(first + ready as usize) else { return all };
        // The drafter pairs the row before `[IMG]` with the picture's first.
        let upto = (next.at as Position).saturating_sub(1);
        (upto > a.read && (ready || upto - a.read >= PASS_ROWS)).then_some(upto)
    }

    /// Lets go of a picture whose request has gone, or has read it.
    fn settle(&mut self, active: &[Active]) {
        let of = |id| active.iter().find(|a| a.q.id == id);
        let done = match self.stage {
            Stage::Idle => false,
            Stage::Encoding(id, _) => of(id).is_none(),
            Stage::Ready(id, n) => of(id).and_then(|a| a.q.req.pictures.get(n).filter(|p| a.read < self.end(p))).is_none(),
        };
        if done {
            self.stage = Stage::Idle;
        }
    }

    /// Where the rows of the picture in the buffer go in `pass`, whose segments are those of `indices`: in the trunk's
    /// input, and in what the drafter reads of the successors.
    pub fn place(&self, pass: PrefillPass<'_>, indices: &[usize], active: &[Active]) -> [Vec<PictureRows>; 2] {
        let mut placed = [vec![], vec![]];
        let Stage::Ready(id, n) = self.stage else { return placed };
        let Some((segment, a)) = pass.segments().zip(indices.iter().map(|&i| &active[i])).find(|(_, a)| a.q.id == id) else { return placed };
        let p = &a.q.req.pictures[n];
        let (rows, columns) = self.spec.shape(&p.image);
        let (start, end) = (segment.prompt.start, segment.prompt.start + segment.prompt.len as Position);
        for r in 0..rows {
            let first = p.at as Position + r as Position * (columns as Position + 1);
            for (ahead, out) in placed.iter_mut().enumerate().take(1 + segment.prompt.mtp as usize) {
                // The drafter pairs a row with the token behind it.
                let ahead = ahead as Position;
                let (from, to) = (first.max(start + ahead), (first + columns as Position).min(end + ahead));
                if from < to {
                    let row = r as u64 * columns as u64 + (from - first);
                    let from_row = self.rows + row * self.spec.width as u64 * 2;
                    out.push(PictureRows { first: segment.first + (from - ahead - start) as u32, rows: (to - from) as u32, from: from_row });
                }
            }
        }
        placed
    }
}

impl Runner {
    /// Puts the marks of its pictures into the prompt of a request, before anybody compares it with another.
    pub(super) fn mark_pictures(&mut self, req: &mut GenerateRequest) {
        let Some(desk) = self.desk.as_mut().filter(|_| !req.pictures.is_empty()) else { return };
        let marks: Option<SmallVec<[TokenId; 4]>> = req.pictures.iter().map(|p| desk.marks.of(p.image.digest())).collect();
        let Some(marks) = marks else {
            // Without a name for its pictures it must not leave anything that another request could take for its own.
            req.cache = CachePolicy::Bypass;
            return;
        };
        for (p, &mark) in req.pictures.iter().zip(&marks) {
            self.pool.picture(mark, p.image.digest());
        }
        put_marks(&mut req.prompt, &req.pictures, &marks, &desk.spec);
    }

    /// One turn of the image encoder, if a request waits for a picture: as long as a prefill pass would be, which it
    /// takes the place of while anything decodes. With prompts to read as well the two take turns. Returns whether there
    /// was one.
    pub(super) fn encode_pictures(&mut self, sh: &Shared, active: &mut Vec<Active>) -> Result<bool, EngineError> {
        let Some(desk) = &mut self.desk else { return Ok(false) };
        desk.settle(active);
        let begun = match desk.stage {
            Stage::Ready(..) => return Ok(false),
            Stage::Encoding(id, n) => active.iter().position(|a| a.q.id == id).map(|i| (i, n)),
            Stage::Idle => None,
        };
        let waits = |a: &Active| (a.phase == Phase::Prefill).then(|| desk.wanted(a)).flatten();
        let Some((i, n)) = begun.or_else(|| active.iter().enumerate().find_map(|(i, a)| Some((i, waits(a)?)))) else { return Ok(false) };
        let streams = active.iter().any(|a| a.phase == Phase::Decode);
        let readable = active.iter().any(|a| a.phase == Phase::Prefill && desk.readable(a).is_some());
        if streams && readable && desk.prompts_next {
            desk.prompts_next = false;
            return Ok(false);
        }
        desk.prompts_next = true;
        let a = &active[i];
        if begun.is_none() {
            self.backend.encode_picture(&a.q.req.pictures[n].image)?;
            desk.stage = Stage::Encoding(a.q.id, n);
        }
        let most = self.cfg.max_prefill_rows;
        let done = self.backend.encode_more(if streams { most.min(self.cfg.interleaved_prefill_rows) } else { most })?;
        sh.stat(|s| {
            s.picture_turns += 1;
            s.pictures_encoded += done.is_some() as u64;
        });
        let Some(from) = done else { return Ok(true) };
        let (rows, columns) = desk.spec.shape(&a.q.req.pictures[n].image);
        let mut wide = vec![0; rows as usize * columns as usize * desk.spec.width as usize * 4];
        self.backend.read(from, &mut wide)?;
        let Some(narrow) = to_bf16(&wide) else {
            // Nothing of it is in the slot, but where it comes from nobody knows, as with logits that are not numbers.
            desk.stage = Stage::Idle;
            let a = active.remove(i);
            return if self.isolate(sh, a) { Err(too_many()) } else { Ok(true) };
        };
        self.backend.write(desk.rows, &narrow)?;
        desk.stage = Stage::Ready(a.q.id, n);
        Ok(true)
    }
}

/// FP32 values in BF16, as bytes both; `None` if one is not a number there.
fn to_bf16(wide: &[u8]) -> Option<Vec<u8>> {
    let mut narrow = vec![0; wide.len() / 2];
    let mut finite = true;
    for (to, from) in narrow.chunks_exact_mut(2).zip(wide.chunks_exact(4)) {
        let bits = f32_to_bf16(f32::from_le_bytes([from[0], from[1], from[2], from[3]]));
        finite &= bits & 0x7F80 != 0x7F80;
        to.copy_from_slice(&bits.to_le_bytes());
    }
    finite.then_some(narrow)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rows_are_rounded_to_bf16_and_what_is_no_number_there_is_refused() {
        let bytes = |v: &[f32]| v.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>();
        let v = [0.0, -1.5, 3.140_625, 1.003_906_3, -65_504.0];
        let want: Vec<u8> = v.iter().flat_map(|&v| f32_to_bf16(v).to_le_bytes()).collect();
        assert_eq!(to_bf16(&bytes(&v)), Some(want));
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, f32::MAX] {
            assert_eq!(to_bf16(&bytes(&[1.0, bad, 1.0])), None, "{bad}");
        }
    }
}
