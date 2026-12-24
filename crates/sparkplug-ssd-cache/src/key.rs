//! Prefix keys and the namespace (ADR-008, "Names").
//!
//! ```text
//! namespace  = SHA-256("SPKS" ‖ format version ‖ artifact UUID ‖ arch id ‖ recipe id ‖ state geometry
//!                       ‖ stride ‖ sorted (label, value) pairs)
//! key(0)     = namespace
//! key(P)     = SHA-256("SPKN" ‖ key(G) ‖ le32(token[G]) ‖ … ‖ le32(token[P − 1]))
//!              where G is the last multiple of the stride before P
//! ```
//!
//! So a link covers one stride of tokens, or fewer where a prompt ends between two multiples of it.
//! Its input says how many: the tag, the parent and the ids fill it exactly. Two different
//! (namespace, prefix) pairs with the same key are therefore a SHA-256 collision at some link.
//!
//! What a slot holds behind a picture depends on the picture, which its tokens do not tell. A strip with a
//! position of a picture therefore has a link of another kind, with the digests of its pictures ([`Name`]):
//!
//! ```text
//! key(P)     = SHA-256("SPKP" ‖ key(G) ‖ le32(P − G) ‖ le32(token[G]) ‖ … ‖ le32(token[P − 1])
//!                       ‖ for each run of one picture in [G, P): le32(its first position − G) ‖ digest)
//! ```
//!
//! A strip without one has the link it always had.
use std::ops::Range;

use crate::format::{Kind, Layout, FORMAT_VERSION};
use crate::sha256::Sha256;
use crate::SsdCacheError;

/// A SHA-256 digest: a prefix key, or the namespace digest (`key(0)`).
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct Key(pub [u8; 32]);

impl std::hash::Hash for Key {
    /// Eight bytes of a SHA-256 digest are as good a hash as all thirty-two.
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        state.write_u64(u64::from_le_bytes(self.0[..8].try_into().unwrap()));
    }
}

impl Key {
    pub fn hex(&self) -> String {
        self.0.iter().map(|b| format!("{b:02x}")).collect()
    }

    /// The first eight hex digits, for logs.
    pub fn short(&self) -> String {
        self.0[..4].iter().map(|b| format!("{b:02x}")).collect()
    }
}

impl std::fmt::Debug for Key {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Key({})", self.short())
    }
}

const NAMESPACE_TAG: &[u8; 4] = b"SPKS";
const NODE_TAG: &[u8; 4] = b"SPKN";
const PICTURE_TAG: &[u8; 4] = b"SPKP";

/// Positions in a row that are of one picture, and its digest.
pub type PictureRun = (Range<usize>, [u8; 32]);

/// What a prefix goes by: its token ids, and the pictures among them. A text is its ids alone, so every slice of
/// them is one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Name<'a> {
    ids: &'a [u32],
    /// In order, without overlaps, each as long as it can be.
    pictures: &'a [PictureRun],
}

impl<'a> Name<'a> {
    /// `pictures`: the runs of positions of `ids` that are of a picture, in order. The ids at those positions are the
    /// caller's to choose, as long as they are the same for the same picture in every process: records hold them.
    pub fn new(ids: &'a [u32], pictures: &'a [PictureRun]) -> Self {
        debug_assert!(pictures.iter().all(|(run, _)| run.start < run.end && run.end <= ids.len()));
        debug_assert!(pictures.windows(2).all(|p| p[0].0.end <= p[1].0.start));
        Name { ids, pictures }
    }

    pub fn ids(&self) -> &'a [u32] {
        self.ids
    }

    /// The key of the prefix that ends at `at.end`, from the key of the node it hangs from, at `at.start`.
    pub fn link(&self, parent: &Key, at: Range<usize>) -> Key {
        let first = self.pictures.partition_point(|(run, _)| run.end <= at.start);
        let here = self.pictures[first..].iter().take_while(|(run, _)| run.start < at.end);
        let ids = &self.ids[at.clone()];
        if here.clone().next().is_none() {
            return child_key(parent, ids);
        }
        let mut h = Sha256::new();
        h.update(PICTURE_TAG).update(&parent.0).update(&(ids.len() as u32).to_le_bytes());
        hash_ids(&mut h, ids);
        for (run, digest) in here {
            h.update(&((run.start.max(at.start) - at.start) as u32).to_le_bytes()).update(digest);
        }
        Key(h.finalize())
    }

    /// The keys of every whole strip: `key(stride)`, `key(2·stride)`, …
    pub fn chain(self, root: Key, stride: usize) -> impl Iterator<Item = Key> + 'a {
        let mut parent = root;
        (0..self.ids.len() / stride).map(move |strip| {
            parent = self.link(&parent, strip * stride..(strip + 1) * stride);
            parent
        })
    }
}

impl<'a> From<&'a [u32]> for Name<'a> {
    fn from(ids: &'a [u32]) -> Self {
        Name { ids, pictures: &[] }
    }
}

impl<'a> From<&'a Vec<u32>> for Name<'a> {
    fn from(ids: &'a Vec<u32>) -> Self {
        Name { ids, pictures: &[] }
    }
}

/// `key(P)` from the key of the node it hangs from, at `G`, and the token ids of `[G, P)`.
pub fn child_key(parent: &Key, tokens: &[u32]) -> Key {
    let mut h = Sha256::new();
    h.update(NODE_TAG).update(&parent.0);
    hash_ids(&mut h, tokens);
    Key(h.finalize())
}

fn hash_ids(h: &mut Sha256, tokens: &[u32]) {
    // 64 ids at a time on the stack: no allocation on the lookup path.
    let mut buf = [0u8; 256];
    for chunk in tokens.chunks(64) {
        for (b, t) in buf.chunks_exact_mut(4).zip(chunk) {
            b.copy_from_slice(&t.to_le_bytes());
        }
        h.update(&buf[..chunk.len() * 4]);
    }
}

/// The keys of every whole strip of `tokens`: `key(stride)`, `key(2·stride)`, …
pub fn chain<'a>(root: Key, tokens: &'a [u32], stride: usize) -> impl Iterator<Item = Key> + 'a {
    let mut parent = root;
    tokens.chunks_exact(stride).map(move |strip| {
        parent = child_key(&parent, strip);
        parent
    })
}

/// The key of the whole of `tokens`, whatever their number: that of the last whole strip, and one more
/// link if there are tokens after it.
pub fn key_of(root: Key, tokens: &[u32], stride: usize) -> Key {
    let parent = chain(root, tokens, stride).last().unwrap_or(root);
    match tokens.chunks_exact(stride).remainder() {
        [] => parent,
        rest => child_key(&parent, rest),
    }
}

/// Everything besides the token prefix that the bytes of a slot depend on, reduced to one digest,
/// together with the sizes of the two kinds of record it implies.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Namespace {
    digest: Key,
    layout: Layout,
    description: String,
}

impl Namespace {
    /// `key(0)`: the root of this namespace's radix tree.
    pub fn key(&self) -> Key {
        self.digest
    }

    pub fn layout(&self) -> Layout {
        self.layout
    }

    /// The namespace's directory under the SSD prefix cache directory.
    pub fn dir_name(&self) -> String {
        let hex: String = self.digest.0[..16].iter().map(|b| format!("{b:02x}")).collect();
        format!("ns-{hex}")
    }

    /// What went into the digest, for the start-up log.
    pub fn description(&self) -> &str {
        &self.description
    }
}

/// Collects what a namespace digest covers.
#[derive(Clone, Debug)]
pub struct NamespaceBuilder {
    artifact_uuid: [u8; 16],
    arch_id: u32,
    recipe_id: u32,
    kv_layers: u32,
    kv_row_bytes: u32,
    index_key_bytes: u32,
    recurrent_bytes: u64,
    checkpoint_grid: u32,
    labels: Vec<(String, String)>,
}

impl NamespaceBuilder {
    pub fn new(artifact_uuid: [u8; 16], arch_id: u32, recipe_id: u32) -> Self {
        NamespaceBuilder {
            artifact_uuid,
            arch_id,
            recipe_id,
            kv_layers: 0,
            kv_row_bytes: 0,
            index_key_bytes: 0,
            recurrent_bytes: 0,
            checkpoint_grid: 64,
            labels: vec![],
        }
    }

    /// The state geometry of a slot (`sparkplug_core::arch::StateGeometry`).
    pub fn geometry(mut self, kv_layers: u32, kv_row_bytes: u32, index_key_bytes: u32, recurrent_bytes: u64, checkpoint_grid: u32) -> Self {
        self.kv_layers = kv_layers;
        self.kv_row_bytes = kv_row_bytes;
        self.index_key_bytes = index_key_bytes;
        self.recurrent_bytes = recurrent_bytes;
        self.checkpoint_grid = checkpoint_grid;
        self
    }

    /// One more thing state bytes depend on: the backend, the build, a router setting.
    pub fn label(mut self, name: &str, value: &str) -> Self {
        self.labels.push((name.to_string(), value.to_string()));
        self
    }

    pub fn build(mut self) -> Result<Namespace, SsdCacheError> {
        if self.checkpoint_grid == 0 || self.checkpoint_grid > 4096 {
            return Err(SsdCacheError::Config(format!("checkpoint grid {} is outside 1..=4096", self.checkpoint_grid)));
        }
        let per_position = self.kv_layers as u64 * (self.kv_row_bytes as u64 + self.index_key_bytes as u64);
        let layout = Layout { stride: self.checkpoint_grid, strip_bytes: self.checkpoint_grid as u64 * per_position, checkpoint_bytes: self.recurrent_bytes };
        if layout.stored_bytes(Kind::Kv).max(layout.stored_bytes(Kind::Checkpoint)) > u32::MAX as u64 {
            return Err(SsdCacheError::Config("a record of this geometry would exceed 4 GiB".into()));
        }
        self.labels.sort();
        let mut h = Sha256::new();
        h.update(NAMESPACE_TAG).update(&FORMAT_VERSION.to_le_bytes()).update(&self.artifact_uuid);
        for v in [self.arch_id, self.recipe_id, self.kv_layers, self.kv_row_bytes, self.index_key_bytes] {
            h.update(&v.to_le_bytes());
        }
        h.update(&self.recurrent_bytes.to_le_bytes()).update(&self.checkpoint_grid.to_le_bytes()).update(&layout.stride.to_le_bytes());
        // Length-prefixed, so no two label sets serialize to the same bytes.
        h.update(&(self.labels.len() as u32).to_le_bytes());
        for (name, value) in &self.labels {
            for s in [name, value] {
                h.update(&(s.len() as u32).to_le_bytes()).update(s.as_bytes());
            }
        }
        let uuid: String = self.artifact_uuid.iter().map(|b| format!("{b:02x}")).collect();
        let labels: Vec<String> = self.labels.iter().map(|(n, v)| format!("{n}={v}")).collect();
        let description = format!(
            "artifact {uuid} arch {:#x} recipe {} kv {}×({}+{}) B gdp {} B grid {} [{}]",
            self.arch_id,
            self.recipe_id,
            self.kv_layers,
            self.kv_row_bytes,
            self.index_key_bytes,
            self.recurrent_bytes,
            self.checkpoint_grid,
            labels.join(", ")
        );
        Ok(Namespace { digest: Key(h.finalize()), layout, description })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sha256::sha256;

    fn nano() -> NamespaceBuilder {
        NamespaceBuilder::new([7; 16], 1, 1).geometry(9, 528, 132, 28_409_856, 64)
    }

    #[test]
    fn nemochonk_nano_record_sizes_are_the_adrs() {
        let l = nano().build().unwrap().layout();
        assert_eq!((l.stride, l.strip_bytes, l.checkpoint_bytes), (64, 380_160, 28_409_856));
        assert_eq!(l.payload_bytes(Kind::Kv), 380_416);
        assert_eq!(l.stored_bytes(Kind::Kv), 380_928);
        assert_eq!(l.stored_bytes(Kind::Checkpoint), 28_413_952);
    }

    #[test]
    fn a_link_is_the_sha256_of_tag_parent_and_little_endian_ids() {
        let parent = Key([0xAB; 32]);
        let tokens: Vec<u32> = (0..64).map(|i| i * 1_000_003 + 5).collect();
        let mut msg = b"SPKN".to_vec();
        msg.extend_from_slice(&parent.0);
        for t in &tokens {
            msg.extend_from_slice(&t.to_le_bytes());
        }
        assert_eq!(msg.len(), 292);
        assert_eq!(child_key(&parent, &tokens).0, sha256(&msg));
    }

    #[test]
    fn a_strip_with_a_picture_has_a_link_that_tells_which() {
        let parent = Key([0xAB; 32]);
        let ids: Vec<u32> = (0..64).collect();
        let (one, other) = ([1u8; 32], [2u8; 32]);
        let link = |pictures: &[PictureRun], at: Range<usize>| Name::new(&ids, pictures).link(&parent, at);
        let whole = link(&[(10..14, one), (15..19, one)], 0..64);
        let mut msg = b"SPKP".to_vec();
        msg.extend_from_slice(&parent.0);
        msg.extend_from_slice(&64u32.to_le_bytes());
        ids.iter().for_each(|t| msg.extend_from_slice(&t.to_le_bytes()));
        for at in [10u32, 15] {
            msg.extend_from_slice(&at.to_le_bytes());
            msg.extend_from_slice(&one);
        }
        assert_eq!(whole.0, sha256(&msg));
        // Another picture, a picture less, one that begins elsewhere, and no picture at all are other prefixes, also
        // where the ids say nothing about it.
        let all = [
            whole,
            link(&[(10..14, other), (15..19, other)], 0..64),
            link(&[(10..14, one), (15..19, other)], 0..64),
            link(&[(10..14, one)], 0..64),
            link(&[(11..14, one), (15..19, one)], 0..64),
            link(&[], 0..64),
        ];
        let distinct: std::collections::HashSet<Key> = all.into_iter().collect();
        assert_eq!(distinct.len(), all.len());
        assert_eq!(all[5], child_key(&parent, &ids), "a text has the link it always had");
        // Of a picture that goes on past the end of a prefix, or began before it, the part inside counts. So a prefix
        // has one key, whatever comes after it.
        let picture = [(10..40, one)];
        assert_eq!(link(&picture, 0..20), Name::new(&ids[..20], &[(10..20, one)]).link(&parent, 0..20));
        assert_eq!(link(&picture, 0..10), child_key(&parent, &ids[..10]));
        assert_eq!(link(&picture, 40..64), child_key(&parent, &ids[40..]));
        assert_ne!(link(&picture, 32..64), child_key(&parent, &ids[32..]));
        assert_eq!(Name::from(&ids).chain(parent, 16).collect::<Vec<_>>(), chain(parent, &ids, 16).collect::<Vec<_>>());
    }

    #[test]
    fn the_chain_names_every_whole_strip_and_ignores_the_tail() {
        let ns = nano().build().unwrap();
        let tokens: Vec<u32> = (0..200).collect();
        let keys: Vec<Key> = chain(ns.key(), &tokens, 64).collect();
        assert_eq!(keys.len(), 3);
        assert_eq!(keys[0], child_key(&ns.key(), &tokens[..64]));
        assert_eq!(keys[2], child_key(&keys[1], &tokens[128..192]));
        // A different continuation shares the keys of the shared strips only.
        let mut other = tokens.clone();
        other[130] ^= 1;
        let o: Vec<Key> = chain(ns.key(), &other, 64).collect();
        assert_eq!((o[0], o[1]), (keys[0], keys[1]));
        assert_ne!(o[2], keys[2]);
    }

    #[test]
    fn a_prefix_that_ends_between_two_strips_has_a_key_of_its_own() {
        let ns = nano().build().unwrap();
        // Zeros at the end: what pads the ids of a short strip in its record.
        let mut tokens: Vec<u32> = (0..200).collect();
        tokens[150..].fill(0);
        let keys: Vec<Key> = chain(ns.key(), &tokens, 64).collect();
        assert_eq!(key_of(ns.key(), &[], 64), ns.key());
        assert_eq!(key_of(ns.key(), &tokens[..128], 64), keys[1]);
        assert_eq!(key_of(ns.key(), &tokens[..150], 64), child_key(&keys[1], &tokens[128..150]));
        let mut all: Vec<Key> = (0..=200).map(|n| key_of(ns.key(), &tokens[..n], 64)).collect();
        all.sort_unstable();
        all.dedup();
        assert_eq!(all.len(), 201, "one more token is another prefix, also if it is a zero");
    }

    #[test]
    fn everything_state_bytes_depend_on_changes_the_namespace() {
        let base = nano().label("backend", "cuda").label("build", "0.1.0+abc").build().unwrap();
        let same = nano().label("build", "0.1.0+abc").label("backend", "cuda").build().unwrap();
        assert_eq!(base.key(), same.key(), "label order does not matter");
        assert_eq!(base.dir_name().len(), 3 + 32);
        let variants = [
            NamespaceBuilder::new([8; 16], 1, 1).geometry(9, 528, 132, 28_409_856, 64).label("backend", "cuda").label("build", "0.1.0+abc"),
            NamespaceBuilder::new([7; 16], 2, 1).geometry(9, 528, 132, 28_409_856, 64).label("backend", "cuda").label("build", "0.1.0+abc"),
            NamespaceBuilder::new([7; 16], 1, 2).geometry(9, 528, 132, 28_409_856, 64).label("backend", "cuda").label("build", "0.1.0+abc"),
            NamespaceBuilder::new([7; 16], 1, 1).geometry(8, 528, 132, 28_409_856, 64).label("backend", "cuda").label("build", "0.1.0+abc"),
            NamespaceBuilder::new([7; 16], 1, 1).geometry(9, 528, 132, 28_409_857, 64).label("backend", "cuda").label("build", "0.1.0+abc"),
            nano().label("backend", "reference").label("build", "0.1.0+abc"),
            nano().label("backend", "cuda").label("build", "0.1.0+abd"),
            nano().label("backend", "cuda").label("build", "0.1.0+abc").label("router", "min_k=4"),
            // Moving a byte between a name and its value must not collide.
            nano().label("backendc", "uda").label("build", "0.1.0+abc"),
        ];
        let mut seen = vec![base.key()];
        for v in variants {
            let k = v.build().unwrap().key();
            assert!(!seen.contains(&k));
            seen.push(k);
        }
    }

    #[test]
    fn a_zero_grid_is_refused() {
        assert!(matches!(NamespaceBuilder::new([0; 16], 1, 1).geometry(1, 8, 8, 8, 0).build(), Err(SsdCacheError::Config(_))));
    }
}
