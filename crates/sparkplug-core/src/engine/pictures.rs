//! Pictures on their way into their prompts (docs/P6_VISION_GPU.md §6.2, §6.3 and §6.6).
//!
//! The rows a picture has in a prompt come out of the image encoder, whose pass over a large one takes longer than a
//! prefill pass. So it runs piece by piece, in the place of the prefill pass of a round, and between two pieces every
//! stream has its step. One picture is under way at a time. Its rows wait in a buffer until the prefill pass that puts
//! them into the slot has run, and then the next one may begin.
//!
//! What the encoder has made is kept ([`PictureCache`]), and a picture that is there goes into the buffer without it.
//!
//! A conversation sends all of its pictures with every turn. Those in the part of the prompt that the slot has cost
//! nothing here; how many of the others a request may have the encoder read is
//! [`EngineConfig::max_new_pictures`](super::EngineConfig::max_new_pictures).
use std::collections::HashSet;
use std::sync::Arc;

use smallvec::SmallVec;

use super::fault::too_many;
use super::picture_cache::{encoder_id, PictureCache};
use super::prefill::PASS_ROWS;
use super::step::{Active, Phase, Runner};
use super::*;
use crate::arch::{ArchSpec, PictureRows, PrefillPass};
use crate::backend::{Dev, MemClass};
use crate::ids::{Position, TokenId};
use crate::numerics::f32_to_bf16;
use crate::picture::{put_marks, run_tokens, Marks, Picture, PictureDigest};
use crate::state::CachePolicy;
use crate::weights::WeightStore;

/// The pictures that the encoder reads for one request at most, if
/// [`EngineConfig::max_new_pictures`](super::EngineConfig::max_new_pictures) does not say. Of the size that takes the
/// most tokens by default, 1,406 with the breaks, a context of 131,072 tokens has room for 93: a conversation whose
/// state was lost, by a restart say, can go on whatever its pictures are.
pub const DEFAULT_MAX_NEW_PICTURES: u32 = 100;

/// A picture that a prompt waits for: its number among those of the request.
type Wanted = (RequestId, usize);

/// What an engine with an image encoder keeps for its pictures.
pub(super) struct Desk {
    pub spec: PictureSpec,
    marks: Marks,
    /// The rows of one picture, `[max_tokens, width]` in BF16.
    rows: Dev,
    /// 0, 1, 2, … as u32 ([`PassPictures::counting`](crate::arch::PassPictures::counting)).
    pub counting: Dev,
    /// Which picture the encoder is at.
    encoding: Option<Wanted>,
    /// Which picture's rows are in the buffer. The slot does not have all of them yet.
    ready: Option<Wanted>,
    /// What the encoder has made while the buffer still had the rows of another.
    waiting: Option<(Wanted, Arc<Vec<u8>>)>,
    pub kept: PictureCache,
    /// The encoder had the last turn: a prompt that can be read is next.
    prompts_next: bool,
    /// Whose picture came last: those behind that request are next.
    last: Option<RequestId>,
}

impl Desk {
    /// `keep`: the bytes of rows to keep ([`EngineConfig::picture_cache`]).
    pub fn open(spec: PictureSpec, arch: &ArchSpec, weights: &dyn WeightStore, keep: u64, backend: &mut dyn Backend) -> Result<Desk, EngineError> {
        if spec.width != arch.d_model || spec.image.max(spec.image_break).max(spec.image_end) >= arch.vocab_size {
            return Err(EngineError::Config(format!("an image encoder of width {} for a model of width {}", spec.width, arch.d_model)));
        }
        let rows = backend.alloc(spec.max_tokens as u64 * spec.width as u64 * 2, MemClass::Scratch)?.dev;
        let counting = backend.alloc(spec.max_tokens as u64 * 4, MemClass::Scratch)?.dev;
        backend.write(counting, &(0..spec.max_tokens).flat_map(u32::to_le_bytes).collect::<Vec<u8>>())?;
        let kept = PictureCache::new(encoder_id(weights), keep);
        Ok(Desk { spec, marks: Marks::default(), rows, counting, encoding: None, ready: None, waiting: None, kept, prompts_next: false, last: None })
    }

    /// The position behind the last `[IMG]` of `p`.
    fn end(&self, p: &Picture) -> Position {
        (p.at + run_tokens(self.spec.shape(&p.image)) - 1) as Position
    }

    /// The first picture of `a` with rows that the slot does not have.
    fn wanted(&self, a: &Active) -> Option<usize> {
        a.q.req.pictures.iter().position(|p| a.read < self.end(p))
    }

    /// Even with an empty buffer the encoder can owe a later picture to a prompt.
    pub(super) fn idle(&self, active: &[Active]) -> bool {
        self.encoding.is_none() && self.waiting.is_none() && self.ready.is_none() && active.iter().all(|a| self.wanted(a).is_none())
    }

    /// Up to where the prompt of `a` can be read now; `None` while it waits for a picture. A few rows in front of one
    /// wait with it: they cost a pass of their own otherwise.
    pub fn readable(&self, a: &Active) -> Option<Position> {
        let all = Some(a.q.req.prompt.len() as Position - 1);
        let Some(first) = self.wanted(a) else { return all };
        let ready = self.ready == Some((a.q.id, first));
        let Some(next) = a.q.req.pictures.get(first + ready as usize) else { return all };
        // The drafter pairs the row before `[IMG]` with the picture's first.
        let upto = (next.at as Position).saturating_sub(1);
        (upto > a.read && (ready || upto - a.read >= PASS_ROWS)).then_some(upto)
    }

    /// Lets go of a picture whose request has gone, or has read it.
    fn settle(&mut self, active: &[Active]) {
        let request = |id| active.iter().find(|a| a.q.id == id);
        let wants = |(id, n): Wanted| request(id).is_some_and(|a| a.q.req.pictures.get(n).is_some_and(|p| a.read < self.end(p)));
        let (encoding, ready) = (self.encoding.filter(|&w| wants(w)), self.ready.filter(|&w| wants(w)));
        let gone = self.waiting.as_ref().is_some_and(|(w, _)| !wants(*w));
        (self.encoding, self.ready) = (encoding, ready);
        if gone {
            self.waiting = None;
        }
    }

    /// The first of `active` that waits for a picture `such` is true of, and which picture. They take turns: whoever had
    /// the last one comes after all others, or a request with forty would keep one with a single picture waiting for
    /// minutes.
    fn first(&self, active: &[Active], such: impl Fn(&Active, usize) -> bool) -> Option<(usize, usize)> {
        let waits = |a: &Active| (a.phase == Phase::Prefill).then(|| self.wanted(a)).flatten().filter(|&n| such(a, n));
        let behind = active.iter().position(|a| Some(a.q.id) == self.last).map_or(0, |i| i + 1);
        (behind..active.len()).chain(0..behind).find_map(|i| Some((i, waits(&active[i])?)))
    }

    /// Drops pictures in the restored prefix and counts distinct digests among the remaining pictures whose rows
    /// this request cannot use from the cache. Called once at admission, before subsequent encoding or evictions.
    pub fn restored(&self, a: &mut Active) -> u32 {
        let first = self.wanted(a).unwrap_or(a.q.req.pictures.len());
        a.q.req.pictures.drain(..first);
        let new = a.q.req.pictures.iter().filter(|p| !(looks_up(a) && self.kept.has(&p.image)));
        new.map(|p| p.image.digest()).collect::<HashSet<_>>().len() as u32
    }

    /// Which rows to protect when storing picture `n`. By default a repeated picture can displace any other.
    /// With `next_use` protect the pictures this request needs sooner, and all those other readers still need.
    fn awaited(&self, active: &[Active], (id, n): Wanted, digest: &PictureDigest, next_use: bool) -> HashSet<PictureDigest> {
        let reading = active.iter().filter(|a| a.phase == Phase::Prefill && looks_up(a));
        let others = reading.flat_map(|a| {
            let unread = a.q.req.pictures.iter().enumerate().filter(move |(m, p)| (a.q.id, *m) != (id, n) && a.read < self.end(p));
            unread.take_while(move |(_, p)| !next_use || a.q.id != id || p.image.digest() != digest)
        });
        let awaited: HashSet<_> = others.map(|(_, p)| *p.image.digest()).collect();
        if !next_use && awaited.contains(digest) {
            return HashSet::new();
        }
        awaited
    }

    /// Rows for the buffer, and whose they are: what the encoder has made meanwhile, or those that are kept of the first
    /// picture that a prompt waits for. The third says whether they were kept.
    fn at_hand(&mut self, active: &[Active]) -> Option<(Wanted, Arc<Vec<u8>>, bool)> {
        if let Some((whose, rows)) = self.waiting.take() {
            return Some((whose, rows, false));
        }
        let (i, n) = self.first(active, |a, n| looks_up(a) && self.kept.has(&a.q.req.pictures[n].image))?;
        let q = &active[i].q;
        Some(((q.id, n), self.kept.get(&q.req.pictures[n].image)?, true))
    }

    /// Where the rows of the picture in the buffer go in `pass`, whose segments are those of `indices`: in the trunk's
    /// input, and in what the drafter reads of the successors.
    pub fn place(&self, pass: PrefillPass<'_>, indices: &[usize], active: &[Active]) -> [Vec<PictureRows>; 2] {
        let mut placed = [vec![], vec![]];
        let Some((id, n)) = self.ready else { return placed };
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

/// Refuses a request for which the encoder would have to read more than `most` pictures.
pub(super) fn may_encode(new: u32, most: u32) -> Result<(), EngineError> {
    if new > most {
        return Err(EngineError::TooManyPictures { new, most });
    }
    Ok(())
}

/// Whether the request takes rows that are kept: a cold start (`x_cache: bypass`) is one for its pictures too.
fn looks_up(a: &Active) -> bool {
    a.q.req.cache != CachePolicy::Bypass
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

    /// Puts rows that are at hand into the buffer, if it is free. Then one turn of the image encoder, if a request waits
    /// for a picture: as long as a prefill pass would be, which it takes the place of while anything decodes. With
    /// prompts to read as well the two take turns. Returns whether the encoder had one.
    pub(super) fn encode_pictures(&mut self, sh: &Shared, active: &mut Vec<Active>) -> Result<bool, EngineError> {
        // A picture arriving mid-pass waits. Only steps may launch between parts.
        if self.cut.is_some() {
            return Ok(false);
        }
        let Some(desk) = &mut self.desk else { return Ok(false) };
        desk.settle(active);
        // A new picture is encoded while nobody reads another, or beside one that was kept: those that are kept would
        // pass it for as long as they come.
        let mut may_begin = desk.ready.is_none();
        if may_begin {
            if let Some((whose, rows, kept)) = desk.at_hand(active) {
                self.backend.write(desk.rows, &rows)?;
                (desk.ready, may_begin, desk.last) = (Some(whose), kept, Some(whose.0));
                sh.stat(|s| s.picture_cache_hits += kept as u64);
            }
        }
        let begun = desk.encoding.and_then(|(id, n)| Some((active.iter().position(|a| a.q.id == id)?, n)));
        let new = |a: &Active, n: usize| !(looks_up(a) && desk.kept.has(&a.q.req.pictures[n].image));
        let Some((i, n)) = begun.or_else(|| may_begin.then(|| desk.first(active, new)).flatten()) else { return Ok(false) };
        let streams = active.iter().any(|a| a.phase == Phase::Decode);
        let readable = active.iter().any(|a| a.phase == Phase::Prefill && desk.readable(a).is_some());
        if streams && readable && desk.prompts_next {
            desk.prompts_next = false;
            return Ok(false);
        }
        desk.prompts_next = true;
        let (t, lossy) = (Instant::now(), self.lossy);
        // A stream that waits meanwhile waits for a prompt: the turn is a pass over it, of no rows.
        let turn = |a: &Active| sh.tel.span(SpanKind::PrefillChunk, a.mode(lossy), a.q.id.0, a.slot, t, t.elapsed(), [a.read, 0, a.tr.chunks.len() as u64, 0]);
        let q = &active[i].q;
        let image = &q.req.pictures[n].image;
        if begun.is_none() {
            let in_file = image.is_in_file();
            let image = match image.with_pixels() {
                Ok(image) => image,
                Err(why) => {
                    turn(&active[i]);
                    let a = active.remove(i);
                    self.turn_away(sh, a, &EngineError::Config(format!("a picture cannot be read again: {why}")));
                    return Ok(true);
                }
            };
            self.backend.encode_picture(&image)?;
            (desk.encoding, desk.last) = (Some((q.id, n)), Some(q.id));
            let missed = desk.kept.is_on() && looks_up(&active[i]);
            sh.stat(|s| s.picture_cache_misses += missed as u64);
            if in_file && streams {
                // To read a file took the time of a turn.
                turn(&active[i]);
                return Ok(true);
            }
        }
        let most = self.cfg.max_prefill_rows;
        let done = self.backend.encode_more(if streams { most.min(self.cfg.interleaved_prefill_rows) } else { most })?;
        sh.stat(|s| {
            s.picture_turns += 1;
            s.pictures_encoded += done.is_some() as u64;
        });
        let Some(from) = done else {
            turn(&active[i]);
            return Ok(true);
        };
        desk.encoding = None;
        let (rows, columns) = desk.spec.shape(image);
        let mut wide = vec![0; rows as usize * columns as usize * desk.spec.width as usize * 4];
        self.backend.read(from, &mut wide)?;
        let Some(narrow) = to_bf16(&wide) else {
            // Nothing of it is in the slot, but where it comes from nobody knows, as with logits that are not numbers.
            turn(&active[i]);
            let a = active.remove(i);
            return if self.isolate(sh, a) { Err(too_many()) } else { Ok(true) };
        };
        let narrow = Arc::new(narrow);
        if q.req.cache == CachePolicy::UseAndStore {
            let awaited = desk.awaited(active, (q.id, n), image.digest(), self.cfg.picture_cache_next_use);
            desk.kept.put(image, narrow.clone(), |other| awaited.contains(other));
            sh.stat(|s| s.picture_cache_bytes = desk.kept.held());
        }
        // Another prompt may still read the rows of a picture that was kept.
        if desk.ready.is_none() {
            self.backend.write(desk.rows, &narrow)?;
            desk.ready = Some((q.id, n));
        } else {
            desk.waiting = Some(((q.id, n), narrow));
        }
        turn(&active[i]);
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
