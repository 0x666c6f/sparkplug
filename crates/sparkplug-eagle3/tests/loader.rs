//! Artifacts that are none of a drafter: their tables and checksums are right, and a tensor is not what its
//! descriptor or the drafter calls for. The loader says so, with the tensor's name. It neither panics, now or
//! at the first draft, nor makes another drafter of them.
use sparkplug_core::error::WeightError;
use sparkplug_core::ids::BlockIdx;
use sparkplug_core::weights::{HostRegion, MetaKind, Residency, TensorDesc, TensorFormat, TensorRole, TensorView, WeightStore};
use sparkplug_core::{ArchId, RecipeId};
use sparkplug_eagle3::splug::DrafterError;
use sparkplug_eagle3::{fixture, load, Eagle3Arch};
use sparkplug_format::fixture::parts::Parts;
use sparkplug_format::MemStore;

const FC: &str = "mtp.eagle3.fc_3tap";
const TAPS: &str = "mtp.eagle3.taps";
const HEAD: &str = "mtp.draft_head";
const IDS: &str = "mtp.shortlist_ids";
const EXPERTS: &str = "mtp.moe.experts";

/// What is wrong with something, and what makes it so.
type Change<T> = (&'static str, fn(&mut T));

/// An artifact with a 3-tap drafter, as a graft leaves it.
fn grafted(fc: TensorFormat) -> Parts {
    Parts::of(&fixture::base_artifact(&fixture::tiny(), ArchId::TINY_FIXTURE, 13)).unwrap().with_three_taps(fc, [1, 3, 5])
}

/// The artifact, which the reader has nothing to say against.
fn store(p: &Parts) -> MemStore {
    MemStore::from_bytes(&p.seal().unwrap()).unwrap()
}

/// Loads a drafter, which is too much to print.
fn loaded(s: &dyn WeightStore, a: &Eagle3Arch) -> Result<(), DrafterError> {
    load(s, a).map(|_| ())
}

/// Why `p` with another tensor `name` is no drafter's artifact.
fn refusal(p: &Parts, name: &str, change: impl FnOnce(&mut TensorDesc, &mut Vec<u8>)) -> String {
    let mut p = p.clone();
    let (desc, bytes) = p.tensor(name);
    change(desc, bytes);
    desc.bytes = bytes.len() as u64;
    loaded(&store(&p), &fixture::tiny()).expect_err(name).to_string()
}

#[test]
fn a_tensor_that_is_not_as_long_as_its_shape_is_refused() {
    let p = grafted(TensorFormat::RawBf16);
    loaded(&store(&p), &fixture::tiny()).unwrap();
    let raw = [
        "mtp.norms",
        "mtp.dsa.indexer.wk_wp",
        "mtp.dsa.indexer.norms",
        "mtp.moe.gate",
        "mtp.moe.router_biases",
        "mtp.moe.latent_norm",
        IDS,
        "embed.tok",
        FC,
        TAPS,
    ];
    for name in raw {
        let changes: [Change<Vec<u8>>; 4] = [
            ("a value short", |b| b.truncate(b.len() - 4)),
            ("a value longer", |b| b.extend([0; 4])),
            ("a byte short", |b| b.truncate(b.len() - 1)),
            ("empty", Vec::clear),
        ];
        for (what, change) in changes {
            let why = refusal(&p, name, |_, bytes| change(bytes));
            assert!(why.contains(name), "{name}, {what}: {why}");
        }
    }
}

#[test]
fn a_tensor_in_other_tiles_or_records_than_the_decoders_read_is_refused() {
    // Each with `more` bytes behind it, which the reader takes for a longer tile or record.
    let padded = |more: usize| {
        move |d: &mut TensorDesc, bytes: &mut Vec<u8>| {
            *bytes = bytes.chunks(d.stride_bytes as usize).flat_map(|c| [c, &vec![0; more][..]].concat()).collect();
            d.stride_bytes += more as u64;
        }
    };
    for fc in [TensorFormat::Int4G32T16, TensorFormat::Mxfp8T16] {
        let p = grafted(fc);
        loaded(&store(&p), &fixture::tiny()).unwrap();
        let tiled = [
            "mtp.eagle",
            "mtp.dsa.qkv_proj",
            "mtp.dsa.o_proj",
            "mtp.dsa.indexer.wq_b",
            "mtp.moe.latent_down",
            "mtp.moe.latent_up",
            "mtp.moe.shared.w1",
            "mtp.moe.shared.w2",
            HEAD,
            FC,
        ];
        for name in tiled {
            let why = refusal(&p, name, padded(128));
            assert!(why.contains(name), "{name}, longer tiles: {why}");
            let why = refusal(&p, name, |d, _| (d.tile_rows, d.stride_bytes) = (32, 2 * d.stride_bytes));
            assert!(why.contains(name), "{name}, tiles of 32 rows: {why}");
        }
        let why = refusal(&p, EXPERTS, padded(64));
        assert!(why.contains(EXPERTS) && why.contains("records of"), "{why}");
    }
}

/// The engine calls half of the pair an error, and runs without drafts where there is neither
/// (`HybridArch::from_store`). The reference has the trunk's own head for that case.
#[test]
fn a_draft_head_and_its_shortlist_come_together() {
    let (p, a) = (grafted(TensorFormat::RawBf16), fixture::tiny());
    for (missing, there) in [(HEAD, "MtpDraftHead"), (IDS, "MtpShortlistIds")] {
        let why = loaded(&store(&p.clone().without(&[missing])), &a).unwrap_err();
        assert!(matches!(&why, DrafterError::Missing(m) if m.contains(there)), "{why}");
    }
    let whole = load(&store(&p.clone().without(&[HEAD, IDS])), &a).unwrap();
    assert_eq!((whole.head.n(), whole.head_ids), (a.vocab, None));
    // Together, and with nothing in them.
    let mut none = p;
    for name in [HEAD, IDS] {
        let (desc, bytes) = none.tensor(name);
        bytes.clear();
        (desc.shape[0], desc.bytes) = (0, 0);
    }
    let why = loaded(&store(&none), &a).unwrap_err().to_string();
    assert!(why.contains(IDS), "{why}");
}

#[test]
fn a_shortlist_is_a_list_of_rising_tokens() {
    let p = grafted(TensorFormat::RawBf16);
    let ids = |to: fn(&mut [u8])| move |_: &mut TensorDesc, bytes: &mut Vec<u8>| to(bytes);
    let vocab = fixture::tiny().vocab as u32;
    assert_eq!(vocab, 512);
    for (what, change) in [
        ("the last one beyond the vocabulary", ids(|b| b[255 * 4..].copy_from_slice(&512u32.to_le_bytes()))),
        ("one twice", ids(|b| b.copy_within(4 * 9..4 * 10, 4 * 10))),
        ("two in the wrong order", ids(|b| b[..8].rotate_left(4))),
    ] {
        let why = refusal(&p, IDS, change);
        assert!(why.contains(IDS) && why.contains("strictly increasing"), "{what}: {why}");
    }
    let why = refusal(&p, IDS, |d, _| (d.rank, d.shape) = (2, [128, 2, 0, 0]));
    assert!(why.contains(IDS), "a table: {why}");
}

/// The artifact is right, and what it is loaded as is no drafter.
#[test]
fn dimensions_that_no_drafter_has_are_refused_before_anything_is_read() {
    let (s, a) = (store(&grafted(TensorFormat::RawBf16)), fixture::tiny());
    let changes: [Change<Eagle3Arch>; 5] = [
        ("top_k is 9 of 8 experts", |a| a.top_k = 9),
        ("idx_topk is 0", |a| a.idx_topk = 0),
        ("n_layers is 0", |a| a.n_layers = 0),
        ("eps", |a| a.eps = f32::NAN),
        ("weights", |a| a.d_model = 1 << 31),
    ];
    for (what, change) in changes {
        let mut other = a.clone();
        change(&mut other);
        let why = loaded(&s, &other).expect_err(what);
        assert!(matches!(&why, DrafterError::Shape(m) if m.contains(what)), "{what}: {why}");
    }
}

/// A store that cannot give one of its tensors.
struct Broken(MemStore, TensorRole);

impl WeightStore for Broken {
    fn arch_id(&self) -> ArchId {
        self.0.arch_id()
    }
    fn recipe(&self) -> RecipeId {
        self.0.recipe()
    }
    fn tensor(&self, role: TensorRole, layer: Option<BlockIdx>) -> Result<TensorView<'_>, WeightError> {
        if role == self.1 {
            return Err(WeightError::Invalid("a page that does not read".into()));
        }
        self.0.tensor(role, layer)
    }
    fn tensors(&self) -> &[TensorDesc] {
        self.0.tensors()
    }
    fn metadata(&self, kind: MetaKind) -> Option<&[u8]> {
        self.0.metadata(kind)
    }
    fn residency(&self) -> Residency {
        self.0.residency()
    }
    fn total_bytes(&self) -> u64 {
        self.0.total_bytes()
    }
    fn payload_region(&self) -> HostRegion {
        self.0.payload_region()
    }
}

#[test]
fn a_tensor_that_does_not_read_is_not_one_that_is_not_there() {
    let p = grafted(TensorFormat::RawBf16);
    for role in [TensorRole::MtpTaps, TensorRole::MtpFc3Tap, TensorRole::MtpDraftHead, TensorRole::MtpShortlistIds, TensorRole::MtpNorms] {
        let why = loaded(&Broken(store(&p), role), &fixture::tiny()).unwrap_err().to_string();
        assert!(why.contains("a page that does not read"), "{role:?}: {why}");
    }
}
