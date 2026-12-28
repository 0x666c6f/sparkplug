//! Conversations of nearly the native window, resident at once in one pool of KV pages. [`Counting`] never looks at a
//! row, so it says the same whichever pages a slot has. Here the rows count: a pass over a prompt writes a tag into
//! each row through the slot's page table, and an answer is computed from rows that are read back through it.
//! These are engines of the CPU reference. They say nothing about time, or about the memory of a device.
use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;

use super::*;
use crate::arch::ControlAddrs;

const WINDOW: u32 = 1_048_576;
const ANSWER: u32 = 2_048;
const PROMPT: u32 = WINDOW - ANSWER;
/// The pages of one conversation, and of a pool that has room for three.
const EACH: u32 = WINDOW / PAGE;
const POOL: u32 = 3 * EACH;
/// The rows every answer depends on. The last one is the last of the prompt, which the first step writes.
const PROBES: [u32; 6] = [0, 255, 256, 524_287, 524_288, PROMPT - 1];
/// One more for each conversation, and the token there, which `text` has nowhere near: early, in the middle, on the
/// last page of the prompt, and late.
const HIDDEN: [(u32, TokenId); 4] = [(1_000, 60), (500_003, 61), (PROMPT - 128, 62), (777_777, 0)];
const IDS: [u32; 4] = [1, 2, 3, 4];

fn hidden(id: u32) -> (u32, TokenId) {
    HIDDEN[(id as usize - 1) % HIDDEN.len()]
}

/// The row of `token` at position `p` of conversation `id`.
fn tag(id: u32, p: u32, token: TokenId) -> u64 {
    (id as u64) << 56 | (p as u64) << 32 | token as u64
}

fn prompt(id: u32) -> Vec<TokenId> {
    let mut prompt = text(id, PROMPT as usize);
    let (at, code) = hidden(id);
    assert_ne!(std::mem::replace(&mut prompt[at as usize], code), code);
    prompt
}

/// The rows of a step: of [`PROBES`], and the hidden one.
type Rows = [u64; PROBES.len() + 1];

/// What the programs of an engine saw.
#[derive(Default)]
struct Seen {
    control: ControlAddrs,
    /// Where the pass begins that runs now.
    start: Position,
    /// Whose prompt was read last into the slot of a page table.
    owner: HashMap<Dev, u32>,
    /// The rows that each step of a conversation read, with its position.
    steps: HashMap<u32, Vec<(u64, Rows)>>,
}

/// [`Counting`], which tells `Seen` where its control blocks are and which rows it reads.
struct Watched(Counting, Arc<Mutex<Seen>>);

impl ModelArch for Watched {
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
    fn scratch_plan(&self, l: &Limits) -> ScratchPlan {
        self.0.scratch_plan(l)
    }
    fn bind(&self, weights: &dyn WeightStore, scratch: &ScratchMap, recipe: RecipeId) -> Result<Box<dyn BoundArch>, ArchError> {
        self.1.lock().unwrap().control = scratch.control;
        Ok(Box::new(WatchedBound(self.0.bind(weights, scratch, recipe)?, self.1.clone())))
    }
    fn max_step_entries(&self) -> u32 {
        self.0.max_step_entries()
    }
    fn reads_page_tables(&self) -> bool {
        self.0.reads_page_tables()
    }
}

struct WatchedBound(Box<dyn BoundArch>, Arc<Mutex<Seen>>);

impl BoundArch for WatchedBound {
    fn emit_prefill(&self, p: PrefillRows, sink: &mut dyn Backend) -> Result<(), ArchError> {
        self.1.lock().unwrap().start = p.start;
        self.0.emit_prefill(p, sink)
    }
    fn emit_step(&self, shape: StepShape, sink: &mut dyn Backend) -> Result<(), ArchError> {
        self.0.emit_step(shape, sink)
    }
    fn outputs(&self) -> ProgramOutputs {
        self.0.outputs()
    }
}

fn u32s(b: &mut dyn Backend, at: Dev, n: u32) -> Vec<u32> {
    let mut bytes = vec![0; 4 * n as usize];
    b.read(at, &mut bytes).unwrap();
    bytes.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect()
}

fn u64s(b: &mut dyn Backend, at: Dev, n: u32) -> Vec<u64> {
    let mut bytes = vec![0; 8 * n as usize];
    b.read(at, &mut bytes).unwrap();
    bytes.chunks_exact(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())).collect()
}

/// The slot record of `entry`.
fn slot(b: &mut dyn Backend, control: &ControlAddrs, entry: u32) -> SpkSlotView {
    let mut bytes = [0; SpkSlotView::BYTES];
    b.read(control.slot + entry as u64 * SpkSlotView::BYTES as u64, &mut bytes).unwrap();
    SpkSlotView::from_bytes(&bytes)
}

fn record(slot: &SpkSlotView, page: u32, p: u32) -> Dev {
    slot.kv_rows[0] + ((page as u64) << SPK_KV_PAGE_SHIFT | (p % PAGE) as u64) * 8
}

/// Where the device finds position `p` of a slot, if anywhere.
fn row(b: &mut dyn Backend, slot: &SpkSlotView, p: u32) -> Option<Dev> {
    let page = u32s(b, slot.page_table + (p / PAGE * 4) as u64, 1)[0];
    (page != SPK_KV_PAGE_UNMAPPED).then(|| record(slot, page, p))
}

/// What the model does with its rows, behind the launch that looked the tokens up.
fn remember(seen: &mut Seen, call: &KernelCall<'_>, b: &mut dyn Backend) {
    let KernelCall::EmbedGather(a) = call else { return };
    if a.ids != 0 {
        let (slot, ids) = (slot(b, &seen.control, 0), u32s(b, a.ids, a.rows));
        if seen.start == 0 {
            seen.owner.insert(slot.page_table, ids[0]);
        }
        let (id, mut p) = (seen.owner[&slot.page_table], seen.start as u32);
        let mut left = &ids[..];
        while !left.is_empty() {
            let (page, rest) = left.split_at(left.len().min((PAGE - p % PAGE) as usize));
            let tags: Vec<u8> = (p..).zip(page).flat_map(|(p, &t)| tag(id, p, t).to_le_bytes()).collect();
            let at = row(b, &slot, p).expect("the rows of a pass have pages");
            b.write(at, &tags).unwrap();
            (p, left) = (p + page.len() as u32, rest);
        }
        return;
    }
    assert_eq!(a.entry_rows, 1, "nobody drafts");
    for entry in 0..a.rows {
        let slot = slot(b, &seen.control, entry);
        let id = seen.owner[&slot.page_table];
        let mut ctl = [0; SpkStepCtl::BYTES];
        b.read(a.ctl + entry as u64 * SpkStepCtl::BYTES as u64, &mut ctl).unwrap();
        let ctl = SpkStepCtl::from_bytes(&ctl);
        let at = row(b, &slot, ctl.position as u32).expect("the row of a step has a page");
        b.write(at, &tag(id, ctl.position as u32, ctl.window_ids[0]).to_le_bytes()).unwrap();
        let mut positions = PROBES.into_iter().chain([hidden(id).0]);
        let rows: Rows = std::array::from_fn(|_| row(b, &slot, positions.next().unwrap()).map_or(u64::MAX, |at| u64s(b, at, 1)[0]));
        seen.steps.entry(id).or_default().push((ctl.position, rows));
        let mix = rows.iter().fold(ctl.position, |h, r| (h ^ r).wrapping_mul(0x9e37_79b9_7f4a_7c15).rotate_left(29));
        // The head finds the token behind the one whose activation this is.
        let before = (mix % 60) as u32 + V - 1;
        let x: Vec<u8> = (0..V).flat_map(|i| if i == before % V { 0x3f80u16 } else { 0 }.to_le_bytes()).collect();
        b.write(a.plain + entry as u64 * x.len() as u64, &x).unwrap();
    }
}

/// An engine that stops once, in front of the first step of `together` conversations. `remembers` its rows, or counts.
struct Stage {
    gate: Gate,
    e: GatedEngine,
    memory: SharedBackend,
    seen: Arc<Mutex<Seen>>,
}

fn stage(pages: u32, slots: u32, together: u32, remembers: bool) -> Stage {
    let (memory, seen) = (SharedBackend::new(), Arc::new(Mutex::new(Seen::default())));
    let mut met = false;
    let mut backend = InterposedBackend::new(SharedBackend(memory.0.clone())).pause_on(Box::new(move |c| {
        let KernelCall::EmbedGather(a) = c else { return false };
        a.ids == 0 && a.rows == together && !std::mem::replace(&mut met, true)
    }));
    if remembers {
        let seen = seen.clone();
        backend = backend.after(Box::new(move |c, b| remember(&mut seen.lock().unwrap(), c, b)));
    }
    let gate = backend.gate.clone();
    let arch = Arc::new(Watched(Counting::new(WINDOW), seen.clone()));
    let cfg = PoolConfig { slots, capacity_tokens: WINDOW as Position, checkpoint_budget: 0, turn_keep: 0 };
    let pool = Box::new(HostStatePool::shared(arch.state_geometry(), cfg, KvPoolConfig::of((pages * PAGE) as u64), &mut backend).unwrap());
    // Every pass between two steps is as long as it gets, so nobody has finished when the last of them has its prompt.
    let cfg = EngineConfig { max_context: WINDOW, max_concurrency: slots, max_prefill_rows: 8_192, interleaved_prefill_rows: 8_192, ..config() };
    let e = Engine::open(cfg, EngineParts { arch, weights: Arc::new(Tables::new()), backend: Box::new(backend), pool }).unwrap();
    Stage { gate: gate.clone(), e: GatedEngine::new(&gate, e), memory, seen }
}

impl Stage {
    fn submit(&self, id: u32) -> Generation {
        self.e.submit(GenerateRequest { k: Some(0), ..ask(prompt(id), ANSWER) }).unwrap()
    }

    /// The slot record of `entry` in the step in front of which the engine has stopped, and its page table.
    fn resident(&mut self, entry: u32) -> (SpkSlotView, Vec<u32>) {
        let slot = slot(&mut self.memory, &self.seen.lock().unwrap().control, entry);
        let table = u32s(&mut self.memory, slot.page_table, EACH);
        (slot, table)
    }

    /// Whose row the first one of `entry` is.
    fn owner(&mut self, entry: u32) -> u32 {
        let (slot, table) = self.resident(entry);
        (u64s(&mut self.memory, record(&slot, table[0], 0), 1)[0] >> 56) as u32
    }

    fn entry_of(&mut self, id: u32) -> u32 {
        (0..3).find(|&entry| self.owner(entry) == id).unwrap()
    }

    /// How many steps of conversation `id` have read their rows.
    fn begun(&self, id: u32) -> usize {
        self.seen.lock().unwrap().steps.get(&id).map_or(0, Vec::len)
    }

    fn point(&mut self, slot: &SpkSlotView, at: u32, page: u32) {
        self.memory.write(slot.page_table + at as u64 * 4, &page.to_le_bytes()).unwrap();
    }

    /// Swaps the pages `at` of two residents, in the tables that the device has.
    fn swap(&mut self, [a, b]: [u32; 2], at: u32) {
        let [a, b] = [a, b].map(|entry| self.resident(entry));
        assert_ne!(a.1[at as usize], b.1[at as usize]);
        self.point(&a.0, at, b.1[at as usize]);
        self.point(&b.0, at, a.1[at as usize]);
    }
}

/// The premise of this file: behind a page of somebody else [`Counting`] says what it would have said anyway.
#[test]
fn a_model_that_reads_no_rows_does_not_miss_a_page() {
    let mut s = stage(POOL, 4, 2, false);
    let runs = [1, 2].map(|id| s.submit(id));
    s.gate.wait_paused();
    s.swap([0, 1], 1);
    let swapped = [0, 1].map(|entry| s.resident(entry));
    s.gate.open();
    for (g, id) in runs.into_iter().zip(IDS) {
        assert_eq!(emitted_tokens(&g.collect_blocking()), counted(&prompt(id), ANSWER as usize));
    }
    // It was so to the end.
    for (slot, table) in swapped {
        assert_eq!(u32s(&mut s.memory, slot.page_table, 2), table[..2]);
    }
    settled(&s.e);
}

/// What a conversation said, and the rows it said it from.
#[derive(PartialEq)]
struct Said {
    tokens: Vec<TokenId>,
    steps: Vec<(u64, Rows)>,
}

impl Stage {
    /// All that `g` says, to the end that every one of them has. Nothing of its prompt was there before.
    fn said(&self, g: Generation, id: u32) -> Said {
        let ev = g.collect_blocking();
        let Some(Event::Finished { reason, usage, .. }) = ev.last() else { panic!("conversation {id}: {:?}", ev.last()) };
        assert_eq!((*reason, usage.completion_tokens, usage.cached_tokens), (FinishReason::Length, ANSWER, 0), "conversation {id}");
        Said { tokens: emitted_tokens(&ev), steps: self.seen.lock().unwrap().steps.remove(&id).unwrap() }
    }

    /// In front of a step: three prompts are in the pool from the first row to the last that a pass reads, each in
    /// pages of its own, and nobody has finished.
    fn all_resident(&mut self, ids: [RequestId; 3]) -> Result<(), String> {
        // A request is said to decode once its first step has run. Whether it has all its rows is seen below.
        let begun = |id| matches!(self.e.request_log(id).last(), Some(RequestState::Prefilling | RequestState::Decoding));
        let resident = ids.into_iter().filter(|&id| begun(id)).count();
        if resident != 3 {
            return Err(format!("{resident} of 3 resident"));
        }
        let (mut owners, mut pages) = (HashSet::new(), HashSet::new());
        for entry in 0..3 {
            let (id, (slot, table)) = (self.owner(entry), self.resident(entry));
            if !IDS[..3].contains(&id) || !owners.insert(id) {
                return Err(format!("entry {entry} begins as conversation {id}"));
            }
            for (at, tokens) in (0u32..).zip(prompt(id)[..PROMPT as usize - 1].chunks(PAGE as usize)) {
                let page = table[at as usize];
                if page == SPK_KV_PAGE_UNMAPPED || !pages.insert(page) {
                    return Err(format!("page {at} of conversation {id} is {page:#x}, which is nobody's or another's"));
                }
                let tags = u64s(&mut self.memory, record(&slot, page, 0), tokens.len() as u32);
                if !(at * PAGE..).zip(tokens).map(|(p, &t)| tag(id, p, t)).eq(tags) {
                    return Err(format!("page {at} of conversation {id} has other rows"));
                }
            }
            // Nor is one of those promised for the answer in two tables.
            if table[(PROMPT / PAGE) as usize..].iter().any(|&page| page != SPK_KV_PAGE_UNMAPPED && !pages.insert(page)) {
                return Err(format!("conversation {id} shares a page of its answer"));
            }
        }
        Ok(())
    }

    /// In front of the same step: `id` has asked for pages and waits, and nobody has given up any.
    fn waits(&self, id: RequestId) -> Result<(), String> {
        let s = self.e.stats();
        let is = (s.waited_for_pages, s.kv_pages.evicted, self.e.is_queued(id));
        if is == (1, 0, true) {
            Ok(())
        } else {
            Err(format!("(waited, evicted, queued) = {is:?}"))
        }
    }
}

/// What each conversation says with the pool to itself.
fn alone() -> &'static [Said; 4] {
    static ALONE: OnceLock<[Said; 4]> = OnceLock::new();
    ALONE.get_or_init(|| {
        IDS.map(|id| {
            let s = stage(POOL, 4, 0, true);
            let said = s.said(s.submit(id), id);
            settled(&s.e);
            // Its own rows, at every step: a tag names its conversation, position and token.
            let text = prompt(id);
            let own = PROBES.into_iter().chain([hidden(id).0]).map(|p| tag(id, p, text[p as usize]));
            let own: Rows = own.collect::<Vec<_>>().try_into().unwrap();
            assert!((PROMPT as u64 - 1..).zip(&said.steps).all(|(p, step)| *step == (p, own)), "conversation {id}");
            assert_eq!(said.steps.len(), ANSWER as usize);
            said
        })
    })
}

/// The first row that a conversation read otherwise than alone, or its first other token.
fn as_alone(id: u32, said: &Said) -> Result<(), String> {
    let alone = &alone()[id as usize - 1];
    for (step, (is, was)) in said.steps.iter().zip(&alone.steps).enumerate() {
        for ((p, is), was) in PROBES.into_iter().chain([hidden(id).0]).zip(is.1).zip(was.1) {
            if is != was {
                let other = [is >> 56, is >> 32 & 0xff_ffff];
                return Err(format!("step {step}: conversation {id} finds row {} of conversation {} at {p}", other[1], other[0]));
            }
        }
    }
    let first = said.tokens.iter().zip(&alone.tokens).position(|(is, was)| is != was);
    if let Some(at) = first {
        return Err(format!("conversation {id} says another token {at}"));
    }
    if *said == *alone {
        Ok(())
    } else {
        Err(format!("conversation {id} ends elsewhere"))
    }
}

/// Four conversations of the window's length share a pool with room for three.
#[test]
fn three_residents_near_the_window_answer_from_their_own_rows_and_a_fourth_waits() {
    for again in 0..3 {
        let mut s = stage(POOL, 4, 3, true);
        let runs = IDS.map(|id| s.submit(id));
        let ids = runs.each_ref().map(|g| g.id);
        s.gate.wait_paused();
        assert_eq!(s.all_resident([ids[0], ids[1], ids[2]]), Ok(()));
        assert_eq!(s.waits(ids[3]), Ok(()));
        s.gate.open();
        for (g, id) in runs.into_iter().zip(IDS) {
            assert_eq!(as_alone(id, &s.said(g, id)), Ok(()), "run {again}");
        }
        // The fourth begins when one of the others has finished, and not before.
        let log = locked(&s.e.shared.log).all();
        let at = |id, state| log.iter().position(|t| *t == (id, state)).unwrap();
        let ended = ids[..3].iter().map(|&id| at(id, RequestState::Finalizing));
        assert!(ended.min().unwrap() < at(ids[3], RequestState::Prefilling), "{log:?}");
        let st = s.e.stats();
        assert_eq!((st.waited_for_pages, st.ended_for_pages, st.failed, st.out_of_memory, st.completed), (1, 0, 0, 0, 4));
        // One conversation went for it.
        assert_eq!((st.kv_pages.evicted, st.kv_pages.total), (1, POOL));
        settled(&s.e);
    }
}

/// The page tables of two residents trade a page: both miss it at the row that lay there.
#[test]
fn a_page_of_another_resident_is_missed() {
    let mut s = stage(POOL, 4, 3, true);
    let runs = [1, 2, 3].map(|id| s.submit(id));
    s.gate.wait_paused();
    assert_eq!(s.all_resident(runs.each_ref().map(|g| g.id)), Ok(()));
    // The step in front of which they stop is the first of one of them.
    let begun = [1, 2, 3].map(|id| s.begun(id));
    let last = 1 + begun.iter().position(|&n| n == 0).unwrap() as u32;
    let other = if last == 1 { 2 } else { 1 };
    let pair = [last, other].map(|id| s.entry_of(id));
    s.swap(pair, 1);
    s.gate.open();
    for (g, id) in runs.into_iter().zip(IDS) {
        let said = s.said(g, id);
        let finds = |other| Err(format!("step {}: conversation {id} finds row 256 of conversation {other} at 256", begun[id as usize - 1]));
        let want = if id == last {
            finds(other)
        } else if id == other {
            finds(last)
        } else {
            Ok(())
        };
        assert_eq!(as_alone(id, &said), want);
        // And it is heard: the first answer of the one that had said nothing yet is another.
        assert_eq!(said.tokens[0] != alone()[id as usize - 1].tokens[0], id == last, "conversation {id}");
    }
}

/// The last page of a prompt is one that a conversation before left behind, as if the new table had not come.
#[test]
fn a_page_with_the_rows_of_a_conversation_that_went_is_missed() {
    let mut s = stage(POOL, 4, 3, true);
    // Between them they have written every page of the pool.
    let before = [4, 5, 6];
    for id in before {
        s.said(s.submit(id), id);
    }
    let runs = [1, 2, 3].map(|id| s.submit(id));
    s.gate.wait_paused();
    assert_eq!(s.all_resident(runs.each_ref().map(|g| g.id)), Ok(()));
    let taken: HashSet<u32> = (0..3).flat_map(|entry| s.resident(entry).1).collect();
    let (entry, (at, _)) = (s.entry_of(3), hidden(3));
    let slot = s.resident(entry).0;
    let left = |s: &mut Stage, page| u64s(&mut s.memory, record(&slot, page, at), 1)[0];
    let stale = (0..POOL).find(|page| !taken.contains(page)).unwrap();
    let was = left(&mut s, stale);
    let (whose, was) = ((was >> 56) as u32, was >> 32 & 0xff_ffff);
    assert!(before.contains(&whose), "{whose}");
    let begun = s.begun(3);
    assert_eq!((begun, at / PAGE), (0, (PROMPT - 1) / PAGE), "its first step writes the last row again, and no other");
    s.point(&slot, at / PAGE, stale);
    s.gate.open();
    for (g, id) in runs.into_iter().zip(IDS) {
        let want = if id == 3 { Err(format!("step 0: conversation 3 finds row {was} of conversation {whose} at {at}")) } else { Ok(()) };
        assert_eq!(as_alone(id, &s.said(g, id)), want);
    }
}

/// With room for all four, nobody waits.
#[test]
fn in_a_pool_for_four_the_fourth_does_not_wait() {
    let mut s = stage(4 * EACH, 4, 3, true);
    let runs = IDS.map(|id| s.submit(id));
    let ids = runs.each_ref().map(|g| g.id);
    s.gate.wait_paused();
    assert_eq!(s.all_resident([ids[0], ids[1], ids[2]]), Ok(()));
    assert_eq!(s.waits(ids[3]), Err("(waited, evicted, queued) = (0, 0, false)".into()));
    s.gate.open();
    for (g, id) in runs.into_iter().zip(IDS) {
        assert_eq!(as_alone(id, &s.said(g, id)), Ok(()));
    }
    assert_eq!(s.e.stats().waited_for_pages, 0);
}

/// One slot says the same one after the other, and never has three of them.
#[test]
fn in_one_slot_there_is_one_resident() {
    let mut s = stage(POOL, 1, 1, true);
    let runs = [1, 2, 3].map(|id| s.submit(id));
    s.gate.wait_paused();
    assert_eq!(s.all_resident(runs.each_ref().map(|g| g.id)), Err("1 of 3 resident".into()));
    s.gate.open();
    for (g, id) in runs.into_iter().zip(IDS) {
        assert_eq!(as_alone(id, &s.said(g, id)), Ok(()));
    }
}
