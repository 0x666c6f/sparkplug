//! The rows of pictures that the image encoder has read, kept for the next prompt with one of them
//! (docs/P6_VISION_GPU.md §6.5).
//!
//! They lie in the host's memory, as they go into a prefill pass, and are copied into the buffer that the pass reads
//! ([`Desk`](super::pictures::Desk)). So nothing that runs reads them here, and any of them may go at any time.
use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use crate::picture::{PictureDigest, PictureInput};
use crate::weights::{MetaKind, TensorRole, WeightStore};

/// What an engine keeps if [`EngineConfig::picture_cache`](super::EngineConfig::picture_cache) does not say. A picture
/// of 1,036 by 1,036 pixels, the largest that is not scaled down by default, has 1,369 rows of 6,144 bytes, 8.0 MiB:
/// this holds 31 of them. Of the largest that the encoder can take at all, 17.7 MiB, it holds 14.
pub const DEFAULT_PICTURE_CACHE: u64 = 256 << 20;

/// All that decides the rows of a picture. Whatever is left out of it gives one picture the rows of another.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct Key {
    /// [`encoder_id`].
    encoder: [u8; 32],
    /// As the encoder reads it: scaled.
    width: u32,
    height: u32,
    /// Of its pixels (and of its size once more).
    pixels: PictureDigest,
}

/// Which image encoder an artifact has: the description of the model, and the checksum of each of its tensors.
pub(super) fn encoder_id(weights: &dyn WeightStore) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    let params = weights.metadata(MetaKind::Params).unwrap_or_default();
    h.update(b"sparkplug image encoder v1").update(&(params.len() as u64).to_le_bytes()).update(params);
    for t in weights.tensors().iter().filter(|t| t.role().is_some_and(TensorRole::is_vision)) {
        h.update(&t.role.to_le_bytes()).update(&t.layer.to_le_bytes()).update(&t.format.to_le_bytes());
        for n in t.shape {
            h.update(&n.to_le_bytes());
        }
        h.update(&t.crc32c.to_le_bytes());
    }
    *h.finalize().as_bytes()
}

/// The rows of the pictures used last, in BF16, `budget` bytes of them at most.
pub(super) struct PictureCache {
    encoder: [u8; 32],
    budget: u64,
    held: u64,
    /// Counts the uses: the number of the last one of each picture is its place in `order`.
    uses: u64,
    rows: HashMap<Key, (u64, Arc<Vec<u8>>)>,
    order: BTreeMap<u64, Key>,
}

impl PictureCache {
    /// For the rows of one encoder. A budget of 0 keeps nothing.
    pub fn new(encoder: [u8; 32], budget: u64) -> Self {
        PictureCache { encoder, budget, held: 0, uses: 0, rows: HashMap::new(), order: BTreeMap::new() }
    }

    /// Lets go of everything.
    pub fn clear(&mut self) {
        (self.held, self.rows, self.order) = Default::default();
    }

    fn key(&self, image: &PictureInput) -> Key {
        Key { encoder: self.encoder, width: image.width(), height: image.height(), pixels: *image.digest() }
    }

    pub fn is_on(&self) -> bool {
        self.budget > 0
    }

    /// The bytes of the rows it has.
    pub fn held(&self) -> u64 {
        self.held
    }

    pub fn has(&self, image: &PictureInput) -> bool {
        self.rows.contains_key(&self.key(image))
    }

    /// The rows of `image`, which is now the one used last.
    pub fn get(&mut self, image: &PictureInput) -> Option<Arc<Vec<u8>>> {
        let key = self.key(image);
        let (used, rows) = self.rows.get_mut(&key)?;
        self.order.remove(used);
        self.uses += 1;
        *used = self.uses;
        self.order.insert(self.uses, key);
        Some(rows.clone())
    }

    /// Keeps the rows of `image`, and lets go of those used longest ago until there is room, but of none that is
    /// `awaited`: by a prompt that has yet to read them. Rows for which that leaves no room, or that would not fit into
    /// the whole budget, are not kept, and cost no other picture its place.
    ///
    /// A long conversation that is read again needs its pictures in the order they were used in. If each new one pushed
    /// out the oldest, that would always be the one needed next, and none that was kept would be of use.
    pub fn put(&mut self, image: &PictureInput, rows: Arc<Vec<u8>>, awaited: impl Fn(&PictureDigest) -> bool) {
        let bytes = rows.len() as u64;
        if bytes > self.budget {
            return;
        }
        let key = self.key(image);
        if let Some((used, old)) = self.rows.remove(&key) {
            self.order.remove(&used);
            self.held -= old.len() as u64;
        }
        let (mut left, mut out) = (self.held, vec![]);
        for (&used, oldest) in &self.order {
            if left + bytes <= self.budget {
                break;
            }
            if !awaited(&oldest.pixels) {
                left -= self.rows.get(oldest).map_or(0, |(_, rows)| rows.len() as u64);
                out.push((used, *oldest));
            }
        }
        if left + bytes > self.budget {
            return;
        }
        for (used, oldest) in out {
            self.order.remove(&used);
            self.rows.remove(&oldest);
        }
        self.held = left;
        self.uses += 1;
        self.held += bytes;
        self.order.insert(self.uses, key);
        self.rows.insert(key, (self.uses, rows));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn picture(width: u32, height: u32, value: f32) -> PictureInput {
        PictureInput::new(vec![value; (3 * width * height) as usize], width, height).unwrap()
    }

    fn rows(n: u8, bytes: usize) -> Arc<Vec<u8>> {
        Arc::new(vec![n; bytes])
    }

    /// No prompt waits for a picture.
    fn nobody(_: &PictureDigest) -> bool {
        false
    }

    #[test]
    fn rows_come_back_for_their_own_picture_only() {
        let mut c = PictureCache::new([1; 32], 100);
        c.put(&picture(16, 8, 0.5), rows(1, 10), nobody);
        assert_eq!(c.get(&picture(16, 8, 0.5)), Some(rows(1, 10)));
        // Other pixels in the same size, and the same values in another.
        for other in [picture(16, 8, 0.25), picture(8, 16, 0.5), picture(32, 4, 0.5)] {
            assert!(!c.has(&other) && c.get(&other).is_none(), "{other:?}");
        }
        // The same picture for another encoder.
        c.encoder = [2; 32];
        assert_eq!(c.get(&picture(16, 8, 0.5)), None);
    }

    #[test]
    fn the_picture_used_longest_ago_goes_first_and_the_budget_holds() {
        let of = |n: u32| picture(8, 8, n as f32);
        let mut c = PictureCache::new([1; 32], 100);
        (0..3).for_each(|n| c.put(&of(n), rows(n as u8, 30), nobody));
        assert_eq!(c.held(), 90);
        c.get(&of(0)).unwrap();
        c.put(&of(3), rows(3, 30), nobody);
        assert_eq!([0, 1, 2, 3].map(|n| c.has(&of(n))), [true, false, true, true]);
        // One that takes the room of two.
        c.put(&of(4), rows(4, 65), nobody);
        assert_eq!(([0, 2, 3, 4].map(|n| c.has(&of(n))), c.held()), ([false, false, true, true], 95));
        // To ask whether it is there is no use of it.
        assert!(c.has(&of(3)));
        c.put(&of(5), rows(5, 5), nobody);
        assert_eq!(c.held(), 100);
        c.put(&of(6), rows(6, 1), nobody);
        assert_eq!(([3, 4, 5, 6].map(|n| c.has(&of(n))), c.held()), ([false, true, true, true], 71));
        // The same picture again takes its own place, and one larger than everything takes nobody's.
        c.put(&of(4), rows(4, 65), nobody);
        c.put(&of(7), rows(7, 101), nobody);
        assert_eq!((c.held(), c.has(&of(7)), c.rows.len(), c.order.len()), (71, false, 3, 3));
        c.put(&of(8), rows(8, 100), nobody);
        assert_eq!((c.held(), c.rows.len(), c.order.len()), (100, 1, 1));
        c.clear();
        assert_eq!((c.held(), c.has(&of(8)), c.order.len()), (0, false, 0));
        c.put(&of(8), rows(8, 100), nobody);
        assert!(c.has(&of(8)));
    }

    /// Of ten pictures the last six are there, and a prompt reads all ten from the first on.
    #[test]
    fn what_a_prompt_waits_for_is_not_pushed_out_by_what_it_has_read() {
        let of = |n: u32| picture(8, 8, n as f32);
        let read = |keeps: bool| {
            let mut c = PictureCache::new([1; 32], 60);
            (0..10).for_each(|n| c.put(&of(n), rows(n as u8, 10), nobody));
            let made: Vec<u32> = (0..10u32)
                .filter(|&n| {
                    let there = c.get(&of(n)).is_some();
                    if !there {
                        c.put(&of(n), rows(n as u8, 10), |d| keeps && (n + 1..10).any(|m| of(m).digest() == d));
                    }
                    assert_eq!(c.held(), 60);
                    !there
                })
                .collect();
            made
        };
        assert_eq!(read(true), [0, 1, 2, 3]);
        assert_eq!(read(false), (0..10).collect::<Vec<_>>(), "by the order of use alone every one is made again");
        // One that finds no room leaves everything as it was, and those that nobody waits for go all the same.
        let mut c = PictureCache::new([1; 32], 60);
        (0..3).for_each(|n| c.put(&of(n), rows(n as u8, 20), nobody));
        c.put(&of(3), rows(3, 50), |d| d == of(1).digest());
        assert_eq!(([0, 1, 2, 3].map(|n| c.has(&of(n))), c.held()), ([true, true, true, false], 60));
        c.put(&of(3), rows(3, 40), |d| d == of(1).digest());
        assert_eq!(([0, 1, 2, 3].map(|n| c.has(&of(n))), c.held(), c.order.len()), ([false, true, false, true], 60, 2));
    }

    /// Whoever has the rows keeps them, whatever the cache does.
    #[test]
    fn rows_in_use_outlive_their_place() {
        let mut c = PictureCache::new([1; 32], 10);
        c.put(&picture(8, 8, 1.0), rows(1, 10), nobody);
        let mine = c.get(&picture(8, 8, 1.0)).unwrap();
        c.put(&picture(8, 8, 2.0), rows(2, 10), nobody);
        assert!(!c.has(&picture(8, 8, 1.0)));
        assert_eq!(*mine, [1; 10]);
    }

    #[test]
    fn without_a_budget_nothing_is_kept() {
        let mut c = PictureCache::new([1; 32], 0);
        c.put(&picture(8, 8, 1.0), rows(1, 1), nobody);
        assert!(!c.is_on() && c.held() == 0 && c.get(&picture(8, 8, 1.0)).is_none());
    }
}
