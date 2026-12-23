//! Qwen4 MoE's fixture, and what the reference model makes of a text, down to the bytes a slot of the
//! program holds of it. The layout is ADR-014 §4's, written down a second time: the program's own is not
//! asked.
use std::sync::{Arc, OnceLock};

use sparkplug_core::arch::WindowLimits;
use sparkplug_core::backend_v3::Elem;
use sparkplug_core::engine::GenerateRequest;
use sparkplug_core::ids::{Position, RecipeId, TokenId};
use sparkplug_core::numerics::{f32_bytes, f32_to_bf16_bytes};
use sparkplug_format::fixture::qwen4 as fx;
use sparkplug_format::MemStore;
use sparkplug_models::qwen4::{Artifact, BlockState, Model, Qwen4Arch, SparseState, State};

use super::dense::argmax;
use super::slots::{Done, Options, Slots};

pub const SEED: u64 = 7;
pub const BOTH: [Elem; 2] = [Elem::F32, Elem::Bf16];

pub fn artifact(recipe: RecipeId) -> Vec<u8> {
    let dir = tempfile::tempdir().unwrap();
    let (_, report) = fx::build_artifact(dir.path(), SEED, recipe).unwrap();
    std::fs::read(&report.output).unwrap()
}

/// The artifact of the fixture's FP8 release, converted once.
pub fn fp8() -> &'static Arc<MemStore> {
    static FP8: OnceLock<Arc<MemStore>> = OnceLock::new();
    FP8.get_or_init(|| Arc::new(MemStore::from_bytes(&artifact(RecipeId::FP8)).unwrap()))
}

/// The first `n` tokens of a text, of which there is one for each `seed`. No two begin alike, and every
/// now and then one text ends in them and the next begins.
pub fn text(seed: u32, n: usize) -> Vec<TokenId> {
    (0..n as u32).map(|i| if (i + 3 * seed) % 29 == 17 { fx::EOS } else { 16 + (5 + 37 * seed + (53 + 2 * seed) * i) % 480 }).collect()
}

/// The reference model of an artifact, with rows of one format.
pub struct Reference {
    store: Arc<MemStore>,
    model: Model,
    pub rows: Elem,
}

/// What the reference makes of a text.
pub struct Read {
    /// The scores after every token.
    pub scores: Vec<Vec<f32>>,
    /// What a slot holds after the last one: the KV rows and the index keys.
    pub kv: Vec<u8>,
    pub keys: Vec<u8>,
    /// The recurrent state after every token.
    states: Vec<Vec<u8>>,
}

impl Read {
    /// The recurrent state after so many tokens.
    pub fn at(&self, position: Position) -> &[u8] {
        &self.states[position as usize - 1]
    }
}

impl Reference {
    pub fn of(store: Arc<MemStore>, rows: Elem) -> Reference {
        let model = Artifact::open(store.as_ref()).unwrap().model_with_rows(rows).unwrap();
        Reference { store, model, rows }
    }

    /// That of the FP8 artifact.
    pub fn fp8(rows: Elem) -> &'static Reference {
        static FP8: [OnceLock<Reference>; 2] = [OnceLock::new(), OnceLock::new()];
        FP8[(rows == Elem::Bf16) as usize].get_or_init(|| Reference::of(fp8().clone(), rows))
    }

    pub fn read(&self, tokens: &[TokenId]) -> Read {
        let table = Artifact::open(self.store.as_ref()).unwrap();
        let mut st = self.model.start();
        let (mut scores, mut states) = (vec![], vec![]);
        for &t in tokens {
            let streams = self.model.step(&mut st, t, &table).unwrap();
            scores.push(self.model.logits(&streams));
            states.push(self.recurrent(&st));
        }
        let (kv, keys) = self.appended(&st);
        Read { scores, kv, keys, states }
    }

    /// The scores after each token of a text from the one at `from` on.
    pub fn scores(&self, tokens: &[TokenId], from: usize) -> Vec<Vec<f32>> {
        let table = Artifact::open(self.store.as_ref()).unwrap();
        let mut st = self.model.start();
        let mut step = |t: TokenId| self.model.step(&mut st, t, &table).unwrap();
        tokens[..from].iter().for_each(|&t| drop(step(t)));
        tokens[from..].iter().map(|&t| self.model.logits(&step(t))).collect()
    }

    /// The greedy answer to `prompt`.
    pub fn greedy(&self, prompt: &[TokenId], n: usize) -> Vec<TokenId> {
        let table = Artifact::open(self.store.as_ref()).unwrap();
        let (mut st, mut said) = (self.model.start(), vec![]);
        let mut streams = prompt.iter().map(|&t| self.model.step(&mut st, t, &table).unwrap()).last().unwrap();
        loop {
            said.push(argmax(&self.model.logits(&streams)));
            if said.len() == n {
                return said;
            }
            streams = self.model.step(&mut st, said[said.len() - 1], &table).unwrap();
        }
    }

    fn row(&self, x: &[f32]) -> Vec<u8> {
        match self.rows {
            Elem::F32 => f32_bytes(x),
            Elem::Bf16 => f32_to_bf16_bytes(x),
        }
    }

    /// What a token adds to a slot. A KV row has the K and the V of the attention blocks, one block after
    /// another, and a row of keys the key of each block for one group.
    fn appended(&self, st: &State) -> (Vec<u8>, Vec<u8>) {
        let (a, i) = (&self.model.config.attention, &self.model.config.attention.index);
        let sparse: Vec<&SparseState> = st.blocks.iter().filter_map(|b| if let BlockState::Sparse(s) = b { Some(s) } else { None }).collect();
        let width = a.kv_heads * a.head_dim;
        let row = |x: &[f32], n: usize, width: usize| self.row(&x[n * width..][..width]);
        let kv = (0..st.position).flat_map(|p| sparse.iter().flat_map(move |s| [row(&s.k, p, width), row(&s.v, p, width)].concat())).collect();
        let keys = (0..st.position / i.group).flat_map(|g| sparse.iter().flat_map(move |s| row(&s.index.keys, g, i.dim))).collect();
        (kv, keys)
    }

    /// What a token overwrites: an entry of a slot's ring. The matrices of the DeltaNets come first, in
    /// FP32 whatever the rows are; then, block by block, the window of a DeltaNet's convolution or an
    /// attention block's unfinished group, zeros after it; then the window of the n-gram layer and the
    /// tokens before the next one, as they differ from the end of a text. Whole lines of a device, 128 bytes.
    fn recurrent(&self, st: &State) -> Vec<u8> {
        let i = &self.model.config.attention.index;
        let matrices = st.blocks.iter().map(|b| if let BlockState::DeltaNet(d) = b { f32_bytes(&d.s) } else { vec![] });
        let mut entry = matrices.collect::<Vec<_>>().concat();
        for block in &st.blocks {
            entry.extend(match block {
                BlockState::DeltaNet(d) => self.row(&d.window),
                BlockState::Sparse(s) => self.row(&[s.index.open.as_slice(), &vec![0.0; (i.group - 1) * i.dim - s.index.open.len()]].concat()),
            });
        }
        if let (Some(n), Some(dims)) = (&st.ngram, &self.model.config.ngram) {
            entry.extend(self.row(&n.window));
            entry.extend(n.context.0.iter().flat_map(|t| (t ^ dims.eos).to_le_bytes()));
        }
        entry.resize(entry.len().next_multiple_of(128), 0);
        entry
    }

    /// The program for this model, with rows of this format.
    fn arch(&self) -> Qwen4Arch {
        Qwen4Arch::from_store(self.store.as_ref()).unwrap().with_rows(self.rows)
    }

    /// An engine that runs it.
    pub fn slots(&self, o: Options) -> Slots {
        Slots::open(self.store.clone(), Arc::new(self.arch()), o)
    }

    /// One with room for windows of drafts.
    pub fn slots_with_window(&self, window: WindowLimits, o: Options) -> Slots {
        Slots::open(self.store.clone(), Arc::new(self.arch().with_window(window)), o)
    }

    /// Holds a request to the reference: its answer, and the slot it leaves, which has the reference's KV
    /// rows and index keys of everything the request had read, its recurrent state at the end, and at every
    /// position that is kept the state of that position.
    pub fn check(&self, what: &str, request: &GenerateRequest, done: &Done, capacity: usize) {
        let (what, seen) = (format!("{:?}, {what} in slot {}", self.rows, done.seen.slot), &done.seen);
        let read = done.read(request);
        let want = self.read(&read);
        done.check_answer(&what, request, capacity, &want.scores);
        self.check_slot(&what, &want, done);
        // The host chooses the tokens of a request that wants logprobs, and does not say where it stands.
        let state = seen.state == want.at(read.len() as Position);
        assert!(state || request.logprobs.is_some() && seen.state.is_empty(), "{what}: the recurrent state");
    }

    /// The slot of a request that may not have ended well.
    pub fn check_slot(&self, what: &str, want: &Read, done: &Done) {
        let (seen, group) = (&done.seen, self.model.config.attention.index.group);
        assert!(seen.kv == want.kv, "{what}: the KV rows");
        // An unfinished group has no key yet.
        let n = seen.history.len();
        assert!(seen.keys[..seen.keys.len() / n * (n / group * group)] == want.keys, "{what}: the index keys");
        for (at, state) in &seen.checkpoints {
            assert!(state == want.at(*at), "{what}: the checkpoint at {at}");
        }
    }
}
