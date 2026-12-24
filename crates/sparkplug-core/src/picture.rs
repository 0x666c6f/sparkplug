//! Pictures in a prompt (docs/P6_VISION_GPU.md §6): what a request brings, and what the prefix cache knows them by.
//!
//! In a prompt every picture is a run of the same three token ids, `[IMG]`, `[IMG_BREAK]` and `[IMG_END]`. Two pictures
//! of one size have the same run, and a slot that holds one must not serve the other. So where a picture's rows go into
//! the slot, its history has a [mark](mark_of) in place of `[IMG]`: a number above every vocabulary, one for each
//! picture. Everything that compares, keeps or names a prefix goes by the history and needs to know nothing else. What
//! runs on the device, or indexes a table by token id, gets `[IMG]` again ([`unmarked`]).
use std::collections::{HashMap, VecDeque};
use std::sync::Arc;

use crate::ids::TokenId;
use crate::reference::vision::VisionEncoderConfig;

/// The bit of an id that says it is a mark. No vocabulary reaches it. The bit above it is another's: the SSD prefix
/// cache files a prefix without the drafter's rows under its first id with that one flipped, and `TokenId::MAX` is no
/// mark either.
const MARK: TokenId = 1 << 30;

/// The number of the picture that `id` stands for, if it is a mark.
pub fn mark_of(id: TokenId) -> Option<u32> {
    (id >> 30 == 1).then_some(id & (MARK - 1))
}

/// The mark with the number `n`, of which the low 30 bits count.
pub fn mark(n: u32) -> TokenId {
    MARK | (n & (MARK - 1))
}

/// The token id behind `id`: `img` for a mark, any other id as it is.
pub fn unmarked(id: TokenId, img: TokenId) -> TokenId {
    if mark_of(id).is_some() {
        img
    } else {
        id
    }
}

/// What tells one picture from another: a cryptographic digest of what the encoder reads, its size and its pixels.
pub type PictureDigest = [u8; 32];

/// The file of a picture whose digest is known, for the pixels once somebody needs them. It gives the same ones each time.
pub trait PictureFile: Send + Sync {
    /// Normalized, `[3, height, width]`, as [`PictureInput::new`] takes them.
    fn pixels(&self) -> Result<Vec<f32>, String>;
}

/// One picture as the encoder reads it: normalized pixels, `[3, height, width]`. Two are equal if their digests are.
pub struct PictureInput {
    /// Empty while they are in `file`.
    chw: Vec<f32>,
    file: Option<Arc<dyn PictureFile>>,
    width: u32,
    height: u32,
    digest: PictureDigest,
}

impl PartialEq for PictureInput {
    fn eq(&self, other: &Self) -> bool {
        self.digest == other.digest
    }
}

impl Eq for PictureInput {}

/// Without its millions of values.
impl std::fmt::Debug for PictureInput {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let [a, b, c, d, ..] = self.digest;
        write!(f, "PictureInput({} x {}, {a:02x}{b:02x}{c:02x}{d:02x}…)", self.width, self.height)
    }
}

impl PictureInput {
    /// The digest is made here, of exactly these pixels, so that it cannot be that of others.
    pub fn new(chw: Vec<f32>, width: u32, height: u32) -> Result<Self, String> {
        let want = 3 * width as u64 * height as u64;
        if want == 0 || chw.len() as u64 != want {
            return Err(format!("a picture of {width} by {height} pixels has {want} values, not {}", chw.len()));
        }
        let mut h = blake3::Hasher::new();
        h.update(b"sparkplug picture v1").update(&width.to_le_bytes()).update(&height.to_le_bytes());
        let mut bytes = [0u8; 4096];
        for some in chw.chunks(bytes.len() / 4) {
            for (b, v) in bytes.chunks_exact_mut(4).zip(some) {
                b.copy_from_slice(&v.to_le_bytes());
            }
            h.update(&bytes[..4 * some.len()]);
        }
        Ok(PictureInput { chw, file: None, width, height, digest: *h.finalize().as_bytes() })
    }

    /// A picture that was read before, which had this digest and size, without its 12 bytes a pixel: they stay in
    /// `file` until somebody asks for [`with_pixels`](PictureInput::with_pixels).
    pub fn in_file(digest: PictureDigest, (width, height): (u32, u32), file: Arc<dyn PictureFile>) -> Self {
        PictureInput { chw: vec![], file: Some(file), width, height, digest }
    }

    /// Whether the pixels have to be read from a file first.
    pub fn is_in_file(&self) -> bool {
        self.file.is_some()
    }

    /// The picture with its pixels. Those from a file are held against the digest: another picture's would be given its
    /// place in the prefix cache.
    pub fn with_pixels(self: &Arc<Self>) -> Result<Arc<PictureInput>, String> {
        let Some(file) = &self.file else { return Ok(self.clone()) };
        let read = PictureInput::new(file.pixels()?, self.width, self.height)?;
        if read.digest != self.digest {
            return Err("the file of a picture gave other pixels than before".into());
        }
        Ok(Arc::new(read))
    }

    /// The pixels, if they are not in a file ([`PictureInput::with_pixels`]).
    pub fn chw(&self) -> &[f32] {
        &self.chw
    }

    pub fn width(&self) -> u32 {
        self.width
    }

    pub fn height(&self) -> u32 {
        self.height
    }

    pub fn digest(&self) -> &PictureDigest {
        &self.digest
    }
}

/// A picture of a request, and where in its prompt the run of it begins.
#[derive(Debug, Clone, PartialEq)]
pub struct Picture {
    pub at: usize,
    pub image: Arc<PictureInput>,
}

/// The pictures a backend can take ([`Backend::pictures`](crate::backend::Backend::pictures)), and the ids of their
/// runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PictureSpec {
    /// The width of the rows: the text model's.
    pub width: u32,
    /// Pixels a side that make one token.
    pub stride: u32,
    /// The longest side, in pixels.
    pub max_side: u32,
    /// The most rows of `[IMG]` that one picture may have in the prompt.
    pub max_tokens: u32,
    pub image: TokenId,
    pub image_break: TokenId,
    pub image_end: TokenId,
}

impl PictureSpec {
    /// What an encoder of `cfg` with room for `max_patches` patches takes.
    pub fn of(cfg: &VisionEncoderConfig, max_patches: usize) -> Self {
        PictureSpec {
            width: cfg.text_hidden_size as u32,
            stride: (cfg.patch_size * cfg.spatial_merge_size) as u32,
            max_side: cfg.max_image_size as u32,
            max_tokens: (max_patches / (cfg.spatial_merge_size * cfg.spatial_merge_size)) as u32,
            image: cfg.image_token_id,
            image_break: cfg.image_break_token_id,
            image_end: cfg.image_end_token_id,
        }
    }

    /// Rows and columns of tokens of `image`, or why the encoder does not take it.
    pub fn grid(&self, image: &PictureInput) -> Result<(u32, u32), String> {
        let (w, h, s) = (image.width, image.height, self.stride);
        if w % s != 0 || h % s != 0 {
            return Err(format!("a picture of {w} by {h} pixels, of which {s} a side make a token"));
        }
        if w.max(h) > self.max_side {
            return Err(format!("a picture of {w} by {h} pixels, and a side may have {}", self.max_side));
        }
        let (rows, columns) = self.shape(image);
        if rows as u64 * columns as u64 > self.max_tokens as u64 {
            return Err(format!("a picture of {columns} by {rows} tokens, and one may have {}", self.max_tokens));
        }
        Ok((rows, columns))
    }

    /// Rows and columns of tokens of `image`, which the encoder takes.
    pub fn shape(&self, image: &PictureInput) -> (u32, u32) {
        (image.height / self.stride, image.width / self.stride)
    }

    /// The id at place `i` of the run of a picture of `rows` by `columns` tokens.
    fn at(&self, i: usize, (rows, columns): (u32, u32)) -> TokenId {
        let width = columns as usize + 1;
        match i % width {
            c if c < columns as usize => self.image,
            _ if i / width + 1 == rows as usize => self.image_end,
            _ => self.image_break,
        }
    }

    /// Whether `pictures` are where they say they are in `prompt`: each the run of its size, one after the other, and
    /// the last token of the prompt not one of them. (The first step reads that token from the embedding table.)
    pub fn check(&self, prompt: &[TokenId], pictures: &[Picture]) -> Result<(), String> {
        let mut free = 0;
        for (n, p) in pictures.iter().enumerate() {
            let grid = self.grid(&p.image)?;
            let run = run_tokens(grid);
            let end = p.at.checked_add(run).filter(|end| p.at >= free && *end < prompt.len());
            let Some(end) = end else { return Err(format!("picture {n} does not fit where it is said to be in the prompt")) };
            if !prompt[p.at..end].iter().enumerate().all(|(i, &id)| id == self.at(i, grid)) {
                return Err(format!("the prompt does not have the run of picture {n} where it is said to be"));
            }
            free = end;
        }
        Ok(())
    }
}

/// The tokens of the run of a picture of `rows` by `columns` tokens: each row has a break or the end behind it.
pub fn run_tokens((rows, columns): (u32, u32)) -> usize {
    rows as usize * (columns as usize + 1)
}

/// How many pictures keep their number at most. One that has lost its number gets another, and what the prefix cache
/// has of it under the old one is not found again: that costs a computation, never a wrong answer.
pub const MARKS_KEPT: usize = 65_536;

/// The numbers of the pictures an engine has seen, by their digests. A number is given once.
#[derive(Debug, Default)]
pub struct Marks {
    given: u32,
    known: HashMap<PictureDigest, TokenId>,
    order: VecDeque<PictureDigest>,
}

impl Marks {
    /// The mark of a picture. `None` once every number has been given: a request that finds none has to do without the
    /// prefix cache.
    pub fn of(&mut self, digest: &PictureDigest) -> Option<TokenId> {
        if let Some(&id) = self.known.get(digest) {
            return Some(id);
        }
        if self.given >= MARK {
            return None;
        }
        let id = mark(self.given);
        self.given += 1;
        if self.order.len() == MARKS_KEPT {
            self.order.pop_front().map(|oldest| self.known.remove(&oldest));
        }
        self.known.insert(*digest, id);
        self.order.push_back(*digest);
        Some(id)
    }
}

/// Puts the mark of each picture where its rows go into the slot: in place of `[IMG]`, in the picture's run.
pub fn put_marks(prompt: &mut [TokenId], pictures: &[Picture], marks: &[TokenId], spec: &PictureSpec) {
    for (p, &mark) in pictures.iter().zip(marks) {
        prompt[p.at..p.at + run_tokens(spec.shape(&p.image))].iter_mut().filter(|id| **id == spec.image).for_each(|id| *id = mark);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SPEC: PictureSpec = PictureSpec { width: 4, stride: 8, max_side: 64, max_tokens: 12, image: 10, image_break: 12, image_end: 13 };

    fn picture(width: u32, height: u32, value: f32) -> Arc<PictureInput> {
        Arc::new(PictureInput::new(vec![value; (3 * width * height) as usize], width, height).unwrap())
    }

    #[test]
    fn a_digest_tells_pixels_and_sizes_apart() {
        let base = picture(16, 8, 0.5);
        assert_eq!(base.digest(), picture(16, 8, 0.5).digest());
        let mut chw = base.chw().to_vec();
        *chw.last_mut().unwrap() = 0.500_000_06;
        let nearly = PictureInput::new(chw, 16, 8).unwrap();
        // The same values in another shape are another picture; so is a zero with a sign.
        let zero = |sign: f32| PictureInput::new(vec![sign * 0.0; 3 * 64], 8, 8).unwrap();
        let all = [*base.digest(), *nearly.digest(), *picture(8, 16, 0.5).digest(), *picture(32, 4, 0.5).digest(), *zero(1.0).digest(), *zero(-1.0).digest()];
        assert_eq!(all.iter().collect::<std::collections::HashSet<_>>().len(), all.len());
        assert!(base == picture(16, 8, 0.5) && base != picture(8, 16, 0.5));
        assert!(format!("{base:?}").len() < 60, "{base:?}");
        assert!(PictureInput::new(vec![0.0; 5], 8, 8).is_err());
        assert!(PictureInput::new(vec![], 0, 8).is_err());
    }

    #[test]
    fn a_picture_in_a_file_is_the_same_one_and_gives_only_its_own_pixels() {
        struct Gives(Result<Vec<f32>, String>);
        impl PictureFile for Gives {
            fn pixels(&self) -> Result<Vec<f32>, String> {
                self.0.clone()
            }
        }
        let base = picture(16, 8, 0.5);
        assert!(!base.is_in_file() && Arc::ptr_eq(&base.with_pixels().unwrap(), &base));
        let from = |gives: Result<Vec<f32>, String>| Arc::new(PictureInput::in_file(*base.digest(), (16, 8), Arc::new(Gives(gives))));
        let kept = from(Ok(base.chw().to_vec()));
        assert!(kept == base && kept.is_in_file() && kept.chw().is_empty());
        assert_eq!((kept.width(), kept.height(), SPEC.grid(&kept)), (16, 8, Ok((1, 2))));
        let read = kept.with_pixels().unwrap();
        assert!(read == base && !read.is_in_file() && read.chw() == base.chw());
        assert!(from(Ok(vec![0.25; 3 * 16 * 8])).with_pixels().unwrap_err().contains("other pixels"));
        assert!(from(Ok(vec![0.5; 7])).with_pixels().is_err());
        assert_eq!(from(Err("gone".into())).with_pixels(), Err("gone".into()));
    }

    #[test]
    fn a_mark_is_no_token_and_no_other_sign() {
        for n in [0, 1, MARK - 1] {
            assert_eq!(mark_of(mark(n)), Some(n));
            assert_eq!(unmarked(mark(n), 10), 10);
            // What the SSD prefix cache makes of a first id is no mark, whichever it was.
            assert_eq!(mark_of(mark(n) ^ (1 << 31)), None);
        }
        for id in [0, 10, 131_071, MARK - 1, TokenId::MAX, 1 << 31] {
            assert_eq!((mark_of(id), unmarked(id, 10)), (None, id));
        }
    }

    #[test]
    fn a_picture_keeps_its_number_and_no_number_comes_twice() {
        let mut marks = Marks::default();
        let digest = |n: u32| *blake3::hash(&n.to_le_bytes()).as_bytes();
        let first = marks.of(&digest(0)).unwrap();
        assert_eq!(marks.of(&digest(0)), Some(first));
        let mut seen = std::collections::HashSet::from([first]);
        for n in 1..=MARKS_KEPT as u32 {
            assert!(seen.insert(marks.of(&digest(n)).unwrap()));
        }
        assert_eq!(marks.known.len(), MARKS_KEPT);
        // The first one had to go, and comes back as another.
        assert!(seen.insert(marks.of(&digest(0)).unwrap()));
        marks.given = MARK;
        assert_eq!(marks.of(&digest(u32::MAX)), None);
        assert!(marks.of(&digest(0)).is_some(), "whoever has a number keeps it");
    }

    #[test]
    fn a_run_is_checked_against_the_size_of_its_picture() {
        // Two rows of three tokens, then one of one.
        let prompt = [1, 10, 10, 10, 12, 10, 10, 10, 13, 10, 13, 77];
        let two = [Picture { at: 1, image: picture(24, 16, 0.0) }, Picture { at: 9, image: picture(8, 8, 1.0) }];
        assert_eq!(SPEC.check(&prompt, &two), Ok(()));
        assert_eq!(SPEC.check(&prompt, &[]), Ok(()));
        let refused = |prompt: &[TokenId], pictures: &[Picture]| assert!(SPEC.check(prompt, pictures).is_err());
        refused(&prompt, &[two[1].clone(), two[0].clone()]);
        refused(&prompt, &[Picture { at: 2, ..two[0].clone() }]);
        refused(&prompt, &[Picture { at: usize::MAX, ..two[0].clone() }]);
        refused(&prompt, &[Picture { at: 1, image: picture(16, 24, 0.0) }]);
        refused(&prompt[..11], &two);
        refused(&prompt, &[Picture { at: 1, image: picture(24, 17, 0.0) }]);
        assert!(SPEC.grid(&picture(32, 32, 0.0)).unwrap_err().contains("may have 12"));
        assert!(SPEC.grid(&picture(72, 8, 0.0)).unwrap_err().contains("may have 64"));

        let mut marked = prompt;
        put_marks(&mut marked, &two, &[mark(5), mark(6)], &SPEC);
        assert_eq!(marked, [1, mark(5), mark(5), mark(5), 12, mark(5), mark(5), mark(5), 13, mark(6), 13, 77]);
        assert_eq!(marked.map(|id| unmarked(id, SPEC.image)), prompt);
    }
}
