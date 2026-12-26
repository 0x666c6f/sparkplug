//! Muse-Glimmer and its drafter where a slot keeps the K and V of the layers with a window in a ring
//! (docs/MUSE_W7.md §6). A slot with a ring and one without compute the same bits, however much longer than
//! the ring a text gets, and a text goes on from a copy of the ring as if it had been read.
mod common;
#[path = "common/dflash.rs"]
mod dflash;

use std::sync::{Arc, OnceLock};

use common::dense::*;
use common::fixed;
use common::muse::Muse;
use common::slots::{Done, Moment, Options, Slots};
use dflash::{kv_rows, Dflash};
use sparkplug_core::arch::*;
use sparkplug_core::backend::{Backend, MemClass, SpkStepCtl};
use sparkplug_core::backend_v3::Elem;
use sparkplug_core::engine::{Engine, EngineConfig, EngineParts, GenerateRequest};
use sparkplug_core::error::ArchError;
use sparkplug_core::ids::{ArchId, RecipeId, TokenId};
use sparkplug_core::reference::ReferenceBackend;
use sparkplug_core::weights::WeightStore;
use sparkplug_core::{HostStatePool, PoolConfig, StatePool};
use sparkplug_format::fixture::muse_packed::{self as fx, Favourites, Form};
use sparkplug_format::MemStore;
use sparkplug_models::DenseArch;

/// Five layers, of which the first and the last have no window and the others one of 8, and a drafter whose
/// two layers have one of 12.
fn artifact() -> &'static [u8] {
    static ARTIFACT: OnceLock<Vec<u8>> = OnceLock::new();
    ARTIFACT.get_or_init(|| {
        let dir = tempfile::tempdir().unwrap();
        let (_, report) = fx::build_artifact(dir.path(), 7, Favourites::Four, true).unwrap();
        std::fs::read(&report.output).unwrap()
    })
}

/// The longest pass. The scratch has room for windows of as many rows.
const PASS: u32 = 16;
/// The shortest ring that has room for it, and for the 11 rows before it that a window of 12 reaches.
const SHORTEST: u32 = 27;

fn with_ring(rows: u32) -> Seam {
    Seam::open(artifact(), PASS, |a| *a = a.clone().with_kv_ring(rows).unwrap()).unwrap()
}

fn text(seed: u32, n: usize) -> Vec<TokenId> {
    (0..n as u32).map(|i| (seed * 41 + i * (59 + 2 * seed) + 3) % 480).collect()
}

/// K and V of position `p`, as a slot without a ring has them: the model's five layers of 256 bytes, as much
/// of nothing, and the drafter's two of 512.
fn kv_row(s: &mut Seam, p: u64) -> Vec<u8> {
    let arena = s.kv_rows(p, 1);
    if s.slot.recurrent_bytes == 0 {
        return arena;
    }
    // In the arena: layers 0 and 4. In the ring: the three between them, 256 bytes of nothing, and the drafter's.
    let (rows, mut ring) = (s.slot.recurrent_bytes / 2048, vec![0; 2048]);
    s.b.read(s.slot.ring + p % rows * 2048, &mut ring).unwrap();
    [&arena[..256], &ring[..768], &arena[256..], &ring[768..]].concat()
}

fn bits(rows: &[Vec<f32>]) -> Vec<u32> {
    rows.iter().flatten().map(|x| x.to_bits()).collect()
}

/// A slot with a ring and one without, which are asked for the same.
struct Pair([Seam; 2]);

impl Pair {
    /// Both programs leave the same: the control block, the scores of `rows` rows, those of the drafts, and
    /// all that the next launch can look back to.
    fn both(&mut self, what: &str, rows: usize, drafts: usize, run: impl Fn(&mut Seam)) -> SpkStepCtl {
        let left = self.0.each_mut().map(|s| {
            run(s);
            let (ctl, logits) = (s.ctl(), s.logits(rows));
            let at = s.scratch.get("dflash.logits").unwrap();
            let guessed = s.scores_at(at, drafts);
            (ctl, bits(&logits), bits(&guessed))
        });
        let ([(ctl, ..), _], same) = (&left, left[0].0.to_bytes() == left[1].0.to_bytes());
        assert!(same && left[0].1 == left[1].1 && left[0].2 == left[1].2, "{what}");
        *ctl
    }

    /// The rows of the `n` positions before `end`.
    fn same_rows(&mut self, what: &str, end: u64, n: u64) {
        for p in end.saturating_sub(n)..end {
            let [got, want] = self.0.each_mut().map(|s| kv_row(s, p));
            assert!(got == want && want[..256].iter().any(|b| *b != 0), "{what}: K and V of position {p}");
        }
    }

    /// `text` from position `start` on, but for its last token, in passes of `pass` tokens.
    fn read(&mut self, start: usize, text: &[TokenId], pass: usize) {
        let last = text.len() - 1;
        for at in (start..last).step_by(pass) {
            let end = last.min(at + pass);
            for s in &mut self.0 {
                s.pass(at as u64, &text[at..end], true);
            }
            self.same_rows(&format!("a pass from {at} to {end}"), end as u64, 11);
        }
    }

    /// The step over the last token of `text`, and then steps with seven drafts until `end`: how many of them
    /// each kept.
    fn answer(&mut self, text: &[TokenId], end: u64) -> Vec<u32> {
        let first = text.len() as u64 - 1;
        let mut ctl = SpkStepCtl { position: first, context_len: first, ..Default::default() };
        ctl.window_ids[0] = text[text.len() - 1];
        let mut kept = vec![];
        while ctl.position < end {
            let at = ctl.position;
            let k = if at == first { 0 } else { 7 };
            let step = SpkStepCtl { rows: 1 + k, k_drafts: k, ..ctl };
            let shape = StepShape { entries: 1, k: k as u8, head: HeadMode::Full, part: StepPart::Whole, drafter: Drafter::Draft(7) };
            ctl = self.both(&format!("a step at {at}"), 1 + k as usize, 7, |s| {
                s.set_ctl(&step);
                s.bound.emit_step(shape, &mut s.b).unwrap();
            });
            assert_eq!(ctl.position, at + 1 + ctl.n_acc as u64);
            self.same_rows(&format!("a step at {at}"), ctl.position, 11);
            kept.push(ctl.n_acc);
        }
        kept.split_off(1)
    }
}

/// A prompt in passes of any length, its first token, and steps with seven drafts each, over a ring that is
/// as short as it can be or longer: every score and every draft is the one without a ring, and so is what the
/// slot has of the positions that a row can still look back to. Of the layers without a window it has all.
#[test]
fn a_ring_changes_no_bit() {
    let mut all = vec![];
    for (i, (rows, pass)) in [(SHORTEST, 16), (SHORTEST, 5), (31, 1), (64, 7)].into_iter().enumerate() {
        let mut pair = Pair([with_ring(rows), Seam::open(artifact(), PASS, |_| ()).unwrap()]);
        let prompt = text(i as u32, 60 + i);
        pair.read(0, &prompt, pass);
        let kept = pair.answer(&prompt, 160);
        eprintln!("a ring of {rows} rows, passes of {pass}: steps kept {kept:?}");
        all.extend(kept);
        let [got, want] = pair.0.each_mut().map(|s| s.kv_rows(0, 160));
        assert_eq!((got.len(), want.len()), (160 * 512, 160 * 2560));
        let same = |got: &[u8], want: &[u8]| got[..256] == want[..256] && got[256..] == want[1024..1280];
        assert!(got.chunks(512).zip(want.chunks(2560)).all(|(got, want)| same(got, want)), "the layers without a window");
        // A chain of sixteen rows that somebody else has drafted.
        let chain = text(9, 16);
        let [got, want] = pair.0.each_mut().map(|s| s.window(160, &chain, None));
        assert_eq!(bits(&got), bits(&want));
    }
    assert!((0..=7).filter(|n| all.contains(n)).count() >= 4, "steps that kept {all:?} drafts");
}

/// What `keep_ring` copies after a pass is the state at every position of the grid in the pass: rows that the
/// pass has read after it are not in the way. The rows of the arena go with it, as when the pool forks a slot.
#[test]
fn a_text_goes_on_from_a_copy_of_the_ring() {
    let first = text(1, 140);
    for pass in [13, 16] {
        let mut source = with_ring(SHORTEST);
        let mut kept = vec![];
        for (at, chunk) in (0..).step_by(pass).zip(first.chunks(pass)) {
            let end = at + chunk.len() as u64;
            let grid: Vec<u64> = [64, 128].into_iter().filter(|p| (at + 1..=end).contains(p)).collect();
            source.pass_keeping(at, chunk, true, &grid);
            if let [p] = grid[..] {
                let mut state = vec![0; source.slot.recurrent_bytes as usize];
                source.b.read(source.control.checkpoint_out, &mut state).unwrap();
                kept.push((p, state));
            }
        }
        assert_eq!(kept.iter().map(|k| k.0).collect::<Vec<_>>(), [64, 128]);
        for (p, state) in kept {
            let mut pair = Pair([with_ring(SHORTEST), Seam::open(artifact(), PASS, |_| ()).unwrap()]);
            let rows = source.kv_rows(0, p);
            let [ring, arena] = &mut pair.0;
            ring.b.write(ring.slot.kv_rows[0], &rows).unwrap();
            ring.b.write(ring.slot.ring, &state).unwrap();
            for (at, chunk) in (0..).step_by(16).zip(first[..p as usize].chunks(16)) {
                arena.pass(at, chunk, true);
            }
            // Another text from there, whose first pass is shorter than what the copy has beyond `p`.
            let then = [&first[..p as usize], &text(8, 37)].concat();
            pair.read(p as usize, &then, 3);
            pair.answer(&then, p + 70);
        }
    }
}

/// Tokens that a slot holds here: eleven times as many as its ring.
const CAPACITY: usize = 320;

/// An engine whose slots have the shortest ring for its passes.
fn slots(concurrency: u32) -> Slots {
    let store = Arc::new(MemStore::from_bytes(artifact()).unwrap());
    let arch = DenseArch::from_store(store.as_ref()).unwrap().with_kv_ring(SHORTEST).unwrap();
    Slots::open(store, Arc::new(arch), Options { concurrency, max_prefill_rows: PASS, capacity: CAPACITY as u32, ..Default::default() })
}

/// Requests of `(prompt, answer)` lengths with seven drafts, each about a text of its own.
fn requests(lengths: &[(usize, u32)]) -> Vec<GenerateRequest> {
    lengths.iter().zip(0..).map(|(&(prompt, answer), seed)| GenerateRequest { k: Some(7), ..fixed(&text(seed, prompt), answer) }).collect()
}

/// Holds a request to the references of the two checkpoints. Each token was chosen from the model's scores.
/// The slot had the rows of the layers without a window, of all that the request had read. And its ring, and
/// every copy that was kept of it, had the rows of the others that somebody could look back to from there.
fn check(what: &str, request: &GenerateRequest, done: &Done) {
    static REFERENCES: OnceLock<(Muse, Dflash)> = OnceLock::new();
    let (model, drafter) = REFERENCES.get_or_init(|| {
        let dir = tempfile::tempdir().unwrap();
        let model = Muse::of_release(&fx::write_checkpoint(dir.path(), 7, Favourites::Four, Form::Bf16).unwrap(), Elem::Bf16);
        (model, Dflash::of_checkpoint(&fx::write_drafter(dir.path(), 7, Form::Bf16).unwrap()))
    });
    let read = done.read(request);
    let (scores, cache, context) = drafter.read_all(model, &read);
    done.check_answer(what, request, CAPACITY, &scores);
    // As in `kv_row`: the first and the last layer of five are the arena's, the rest of a row is the ring's.
    let rows = kv_rows(&cache, &context, read.len(), 2560);
    let rows: Vec<&[u8]> = rows.chunks(2560).collect();
    assert_eq!(done.seen.kv.len(), read.len() * 512, "{what}");
    for (p, (got, want)) in done.seen.kv.chunks(512).zip(&rows).enumerate() {
        assert!(got[..256] == want[..256] && got[256..] == want[1024..1280], "{what}: the arena's row {p}");
    }
    let copies = done.seen.checkpoints.iter().map(|(at, ring)| (*at as usize, ring)).chain([(read.len(), &done.seen.state)]);
    for (at, ring) in copies {
        for p in at.saturating_sub(11)..at {
            let got = &ring[p % SHORTEST as usize * 2048..][..2048];
            assert!(got[..768] == rows[p][256..1024] && got[768..] == rows[p][1280..], "{what}: position {p} of the ring at {at}");
        }
    }
}

/// Whole requests, one after the other and side by side, with prompts and answers up to five times as long as
/// the ring: the texts are the references', and so is every copy that the pool has kept.
#[test]
fn requests_over_a_ring_are_the_reference() {
    let requests = requests(&[(3, 90), (30, 12), (100, 60), (140, 40)]);
    for concurrency in [1, 4] {
        let s = slots(concurrency);
        let done = s.run_all(requests.clone());
        for (i, (r, d)) in requests.iter().zip(&done).enumerate() {
            check(&format!("request {i}, {concurrency} at a time"), r, d);
        }
        assert!(done[3].seen.checkpoints.iter().any(|(at, _)| *at == 128), "a copy on the grid");
        assert!(done.iter().map(Done::steps).sum::<u32>() < 190, "drafts were kept");
    }
}

/// The next turn goes on from the last copy, which here a step of the answer has left, and a request that shares
/// a beginning with a slot from a copy in that beginning. Copies are at multiples of 64: a prefix does not go on
/// from anywhere, as over an arena.
#[test]
fn a_turn_and_a_fork_go_on_from_a_copy_of_the_ring() {
    let s = slots(2);
    let first = requests(&[(90, 50)]).remove(0);
    let held = s.hold(|m| m == Moment::Commits(0, 90));
    let running = s.submit(first.clone());
    held.wait();
    let fork = GenerateRequest { prompt: [&first.prompt[..80], &text(9, 9)].concat(), max_new_tokens: 40, ..first.clone() };
    let beside = s.submit(fork.clone());
    drop(held);
    let (done, forked) = (s.finish(running), s.finish(beside));
    check("the first turn", &first, &done);
    check("a request with the same beginning", &fork, &forked);
    assert_eq!((forked.seen.restored, s.pool.stats().forks), (64, 1));

    let next = GenerateRequest { prompt: [first.prompt.as_slice(), &done.tokens, &text(8, 11)].concat(), ..first };
    let turn = s.run(next.clone());
    check("the second turn", &next, &turn);
    assert_eq!((done.seen.history.len(), done.seen.kept()), (139, 128));
    assert_eq!((turn.seen.slot, turn.seen.restored), (done.seen.slot, 128));
}

/// Of two requests that arrive together and begin alike, one reads the beginning. The other waits for it and goes
/// on from the copy that is left where the two meet, while the first one's ring has gone on.
#[test]
fn a_request_goes_on_from_the_ring_of_one_that_is_still_read() {
    let s = slots(2);
    let first = requests(&[(280, 30)]).remove(0);
    let other = GenerateRequest { prompt: [&first.prompt[..200], &text(9, 25)].concat(), ..first.clone() };
    let done = s.run_all(vec![first.clone(), other.clone()]);
    check("the one that reads", &first, &done[0]);
    check("the one that waits", &other, &done[1]);
    assert_eq!((done[0].seen.restored, done[1].seen.restored, s.pool.stats().forks), (0, 192, 1));
    // The first has more of its prompt to read once the other has begun.
    let commits = s.commits();
    let after = commits.iter().skip_while(|c| c.0 == 0);
    assert!(after.filter(|c| c.0 == 0 && c.1 < 280).count() > 0, "{commits:?}");
}

/// One entry is enough for a state whose rows stand by their positions, and for no other: an architecture has
/// to say so. The same program that keeps quiet about it does not open.
#[test]
fn a_state_ring_of_one_entry_is_for_a_state_by_position_alone() {
    struct Quiet(DenseArch);
    impl ModelArch for Quiet {
        fn id(&self) -> ArchId {
            self.0.id()
        }
        fn spec(&self) -> &ArchSpec {
            self.0.spec()
        }
        fn required_tensors(&self, recipe: RecipeId) -> Vec<TensorReq> {
            self.0.required_tensors(recipe)
        }
        fn state_geometry(&self) -> StateGeometry {
            self.0.state_geometry()
        }
        fn scratch_plan(&self, limits: &Limits) -> ScratchPlan {
            self.0.scratch_plan(limits)
        }
        fn bind(&self, weights: &dyn WeightStore, scratch: &ScratchMap, recipe: RecipeId) -> Result<Box<dyn BoundArch>, ArchError> {
            self.0.bind(weights, scratch, recipe)
        }
        fn needs_dense_kernels(&self) -> bool {
            self.0.needs_dense_kernels()
        }
    }
    let weights = Arc::new(MemStore::from_bytes(artifact()).unwrap());
    let open = |arch: Arc<dyn ModelArch>| {
        let mut backend = ReferenceBackend::new();
        let slots = PoolConfig { slots: 1, capacity_tokens: 64, checkpoint_budget: 1 << 20, turn_keep: 1 };
        let pool = HostStatePool::new(arch.state_geometry(), slots, &mut backend).unwrap();
        let cfg = EngineConfig { max_context: 64, max_prefill_rows: PASS, ..Default::default() };
        let parts = EngineParts { arch, weights: weights.clone(), backend: Box::new(backend), pool: Box::new(pool) };
        Engine::open(cfg, parts).map(|_| ()).map_err(|e| e.to_string())
    };
    let arch = DenseArch::from_store(weights.as_ref()).unwrap().with_kv_ring(SHORTEST).unwrap();
    assert_eq!(open(Arc::new(arch.clone())), Ok(()));
    let said = open(Arc::new(Quiet(arch))).unwrap_err();
    assert!(said.contains("windows of 7 drafts (7 for the MTP drafter) over 1 ring entries"), "{said}");
}

/// A ring that is too short for the passes, and what is done with an arena alone.
#[test]
fn what_a_ring_has_no_room_or_no_kernel_for_is_refused() {
    let open = |rows| Seam::open(artifact(), PASS, |a| *a = a.clone().with_kv_ring(rows).unwrap()).map(|_| ()).map_err(|e| e.to_string());
    assert!(open(SHORTEST).is_ok());
    let said = open(SHORTEST - 1).unwrap_err();
    assert!(said.contains("a ring of 26 KV rows, and passes of 16 rows need 27"), "{said}");

    let mut s = with_ring(SHORTEST);
    let said = s.bound.emit_window(3, true, HeadMode::Full, &mut s.b).unwrap_err().to_string();
    assert!(said.contains("a draft tree over a ring of KV rows"), "{said}");
    let said = s.bound.emit_kv_moves(3, 1, &mut s.b).unwrap_err().to_string();
    assert!(said.contains("moves in a ring of KV rows"), "{said}");

    let mut device = AsDevice::new(true);
    device.alloc(64, MemClass::Scratch).unwrap();
    let step = |drafter| StepShape { entries: 1, k: 0, head: HeadMode::Full, part: StepPart::Whole, drafter };
    let model = "head_packed (K13), qkv_in_ring (K15), window_in_ring (K16), keep_ring (K19)";
    let said = s.bound.emit_step(step(Drafter::Off), &mut device).unwrap_err().to_string();
    assert!(said.contains(&format!("{model} on a device")), "{said}");
    let said = s.bound.emit_step(step(Drafter::Track), &mut device).unwrap_err().to_string();
    let drafter = "copy_rows (K19), qkv_in_ring (K15), block_in_ring (K16), grouped_conv (K19), select_drafts (K19)";
    assert!(said.contains(&format!("{model}, {drafter} on a device")), "{said}");
}
