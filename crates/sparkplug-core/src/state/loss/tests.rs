//! Every scenario is a prompt whose split can be done by hand.
use super::*;
use LossReason::*;

fn text(from: TokenId, n: usize) -> Vec<TokenId> {
    (from..).take(n).collect()
}

/// Notes the strips of `tokens` as lost from `from`, and where they end.
fn lose(lost: &mut LostPrefixes, tokens: &[TokenId], from: Place) {
    let mut mark = lost.root();
    for strip in tokens.chunks(STRIP) {
        mark = extend(mark, strip);
        lost.note(mark, from, strip.len() < STRIP);
    }
}

fn parts(loss: Option<CacheLoss>) -> (u64, Vec<(LossReason, u32)>) {
    let loss = loss.expect("something was read");
    (loss.at, LossReason::ALL.into_iter().map(|r| (r, loss.tokens[r as usize])).filter(|(_, n)| *n > 0).collect())
}

#[test]
fn a_prompt_nobody_had_is_new_and_one_that_was_lost_is_not() {
    let mut lost = LostPrefixes::default();
    let conversation = text(1_000, 1_000);
    let known = |lost: &LostPrefixes, prompt: &[TokenId]| Known::new(0, false, lost.follow(lost.root(), prompt));
    assert_eq!(parts(known(&lost, &conversation).loss(0, 1_000)), (0, vec![(NeverSeen, 999)]));
    lose(&mut lost, &conversation, Place::Slot);
    // The next turn: all of the thousand tokens are gone, and thirty more are new. The last one is always computed.
    let next = [conversation.clone(), text(9_000, 30)].concat();
    assert_eq!(parts(known(&lost, &next).loss(0, 1_030)), (0, vec![(EvictedSlot, 1_000), (NeverSeen, 29)]));
    // The same thousand once more.
    assert_eq!(parts(known(&lost, &conversation).loss(0, 1_000)), (0, vec![(EvictedSlot, 999)]));
    // One that leaves it after 300 tokens: four whole strips are known to be lost. What comes then is anybody's guess.
    let other = [&conversation[..300], &text(20_000, 100)].concat();
    assert_eq!(parts(known(&lost, &other).loss(0, 400)), (0, vec![(EvictedSlot, 256), (Unknown, 143)]));
    // Text that begins otherwise was never there.
    assert_eq!(parts(known(&lost, &text(30_000, 400)).loss(0, 400)), (0, vec![(NeverSeen, 399)]));
}

#[test]
fn the_place_is_the_last_that_had_it() {
    let mut lost = LostPrefixes::default();
    let t = text(0, 256);
    lose(&mut lost, &t, Place::Slot);
    lose(&mut lost, &t[..128], Place::Ram);
    let trail = |n: usize| lost.follow(lost.root(), &t[..n]);
    assert_eq!(trail(256), Trail { tokens: 256, from: Place::Slot, rest: Rest::Perhaps });
    assert_eq!(trail(128), Trail { tokens: 128, from: Place::Ram, rest: Rest::Perhaps });
    assert_eq!(trail(0), Trail { tokens: 0, from: Place::Slot, rest: Rest::Perhaps });
}

/// The fingerprint of a strip is that of all before it too. So one whose entry went to another text hides only itself, and
/// not that a long conversation was here before.
#[test]
fn a_strip_that_is_forgotten_hides_none_that_come_after_it() {
    let mut lost = LostPrefixes::default();
    let t = text(0, 10 * STRIP + 20);
    lose(&mut lost, &t, Place::Slot);
    let forget = |lost: &mut LostPrefixes, strip: usize| {
        let (i, tag) = lost.entry(extend(lost.root(), &t[..strip * STRIP]));
        lost.table[i] = tag ^ !FLAGS | CROWDED | Place::Ram as u32;
    };
    for strip in [1, 4, 5] {
        forget(&mut lost, strip);
    }
    let trail = |lost: &LostPrefixes, prompt: &[TokenId]| lost.follow(lost.root(), prompt);
    assert_eq!(trail(&lost, &t), Trail { tokens: 660, from: Place::Slot, rest: Rest::New });
    assert_eq!(trail(&lost, &t[..320]), Trail { tokens: 192, from: Place::Slot, rest: Rest::Perhaps });
    assert_eq!(trail(&lost, &t[..70]), Trail { tokens: 0, from: Place::Slot, rest: Rest::Perhaps });
    let next = [t.clone(), text(9_000, 600)].concat();
    assert!(Known::new(0, false, trail(&lost, &next)).lost_most(1_260));
    // Without the last whole strip nothing leads to where the text ended.
    forget(&mut lost, 10);
    assert_eq!(trail(&lost, &t), Trail { tokens: 576, from: Place::Slot, rest: Rest::Perhaps });
}

/// 1,000 tokens are cached, and the last restore point before their end is at 960.
#[test]
fn a_prompt_is_split_at_its_restore_point_and_where_it_leaves_what_is_cached() {
    let lost = LostPrefixes::default();
    let known = |cached: Position, goes_on: bool, prompt: &[TokenId]| {
        let mark = extend(lost.root(), &prompt[..cached as usize / STRIP * STRIP]);
        Known::new(cached, goes_on, lost.follow(mark, &prompt[cached as usize / STRIP * STRIP..]))
    };
    let p = text(0, 1_200);
    // It goes on where the cached text ends.
    assert_eq!(parts(known(1_000, false, &p).loss(960, 1_200)), (1_000, vec![(NoCheckpoint, 40), (NeverSeen, 199)]));
    // The cached text goes on with something else.
    assert_eq!(parts(known(1_000, true, &p).loss(960, 1_200)), (1_000, vec![(NoCheckpoint, 40), (Differs, 199)]));
    // It has nothing in common with a text that goes on: that is no place where it differs from it.
    assert_eq!(parts(known(0, true, &p).loss(0, 1_200)), (0, vec![(NeverSeen, 1_199)]));
    // The whole prompt again: its last strip, but for the last token.
    assert_eq!(parts(known(1_200, true, &p).loss(1_152, 1_200)), (1_200, vec![(NoCheckpoint, 47)]));
    assert_eq!(known(1_200, true, &p).loss(1_199, 1_200), None, "nothing but the last token");
    assert_eq!(known(0, false, &p[..1]).loss(0, 1), None);
}

/// Every prompt begins with the same few tokens of the chat template.
#[test]
fn less_than_a_strip_in_common_is_another_text() {
    let lost = LostPrefixes::default();
    let p = text(0, 1_200);
    let known = |cached: Position, prompt: &[TokenId]| Known::new(cached, true, lost.follow(lost.root(), prompt));
    assert_eq!(parts(known(30, &p).loss(0, 1_200)), (30, vec![(NeverSeen, 1_199)]));
    assert_eq!(parts(known(63, &p).loss(63, 1_200)), (63, vec![(NeverSeen, 1_136)]), "a slot without checkpoints resumes anywhere");
    // The cached text goes on like the prompt after its first strip.
    let changed = Known { alike: true, ..known(30, &p) };
    assert_eq!(parts(changed.loss(0, 1_200)), (30, vec![(NoCheckpoint, 30), (Differs, 1_169)]));
    // A short prompt once more, for which the slot has an answer.
    assert_eq!(parts(known(40, &p[..40]).loss(0, 40)), (40, vec![(NoCheckpoint, 39)]));
    // What was lost of the prompt is known in full, whatever is in the slot now.
    let mut gone = LostPrefixes::default();
    lose(&mut gone, &p[..300], Place::Ram);
    let k = Known::new(30, true, gone.follow(gone.root(), &p));
    assert_eq!(parts(k.loss(0, 1_200)), (30, vec![(EvictedRam, 300), (NeverSeen, 899)]));
}

#[test]
fn what_the_ssd_has_or_had_moves_the_borders() {
    let lost = LostPrefixes::default();
    let p = text(0, 1_000);
    let new = Known::new(0, false, lost.follow(lost.root(), &p));
    let with = |cached, goes_on, gone, sure| {
        let mut k = new;
        k.on_ssd(cached, goes_on, gone, sure);
        k
    };
    // It resumed at 512 from the SSD, which has 128 tokens more without a restore point.
    assert_eq!(parts(with(640, false, 640, true).loss(512, 1_000)), (640, vec![(NoCheckpoint, 128), (NeverSeen, 359)]));
    assert_eq!(parts(with(640, true, 640, true).loss(512, 1_000)), (640, vec![(NoCheckpoint, 128), (Differs, 359)]));
    assert_eq!(parts(with(0, false, 320, true).loss(0, 1_000)), (0, vec![(EvictedSsd, 320), (Unknown, 679)]));
    assert_eq!(parts(with(0, false, 0, false).loss(0, 1_000)), (0, vec![(Unknown, 999)]));
    assert_eq!(with(0, false, 0, true), new);
    // The slots had all of it but the last 20 tokens, and the SSD 896 of those.
    let mut gone = LostPrefixes::default();
    lose(&mut gone, &p[..980], Place::Slot);
    let mut k = Known::new(0, false, gone.follow(gone.root(), &p));
    k.on_ssd(0, false, 896, true);
    assert_eq!(parts(k.loss(0, 1_000)), (0, vec![(EvictedSlot, 84), (EvictedSsd, 896), (NeverSeen, 19)]));
    let mut k = with(0, false, 0, true);
    k.at_least(100);
    assert_eq!(parts(k.loss(64, 1_000)), (100, vec![(NoCheckpoint, 36), (Differs, 899)]));
}

/// Fingerprints that push each other out of a table of 16 entries are never said to be absent.
#[test]
fn a_table_that_has_forgotten_says_so() {
    let mut lost = LostPrefixes::with_entries(16);
    let marks: Vec<u64> = (0..200).map(|i| extend(lost.root(), &[i])).collect();
    for (n, &mark) in marks.iter().enumerate() {
        lost.note(mark, Place::Slot, false);
        assert_eq!(lost.trace(mark), Trace::Lost { from: Place::Slot, end: false });
        assert!(marks[..n].iter().all(|&m| lost.trace(m) != Trace::Never), "after {n} more");
    }
    assert!(marks[..100].iter().any(|&m| lost.trace(m) == Trace::Perhaps));
    let new = lost.follow(lost.root(), &text(5_000, 64));
    assert_eq!(new, Trail { tokens: 0, from: Place::Slot, rest: Rest::Perhaps }, "200 in 16 entries: nobody knows");
}

#[test]
fn two_processes_have_other_fingerprints() {
    let [a, b] = [LostPrefixes::with_entries(16), LostPrefixes::with_entries(16)];
    assert_ne!(extend(a.root(), &[1, 2, 3]), extend(b.root(), &[1, 2, 3]));
    let m = |t: &[TokenId]| extend(a.root(), t);
    assert!(m(&[1, 2]) != m(&[2, 1]) && m(&[0]) != m(&[0, 0]) && extend(m(&[1]), &[2]) == m(&[1, 2]));
}

// ---- the pool ----------------------------------------------------------------------------------

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

use super::super::{
    CacheKey, CachePolicy, CachePriority, CacheRetention, CheckpointKind, HostStatePool, KvPoolConfig, Outcome, PoolConfig, RetentionClock, StatePool,
};
use crate::arch::StateGeometry;
use crate::ids::Position as At;
use crate::reference::ReferenceBackend;
use CachePolicy::{Bypass, UseAndStore};

/// A frame of the RAM tier: 64 rows of 92 bytes, and 64 token ids.
const FRAME: u64 = 64 * 92 + 256;

/// Slots and a RAM tier, used as the engine does, and a clock that the test moves.
struct Rig {
    b: ReferenceBackend,
    p: HostStatePool,
    /// What the requests from now on say about keeping their state.
    hint: CacheRetention,
    seconds: Arc<AtomicU64>,
}

impl Rig {
    /// One slot.
    fn new(frames: u64) -> Rig {
        Rig::with(1, frames)
    }

    fn with(slots: u32, frames: u64) -> Rig {
        Rig::over(slots, frames, None)
    }

    /// With one `pool` of KV pages for all slots, if there is one.
    fn over(slots: u32, frames: u64, pool: Option<KvPoolConfig>) -> Rig {
        let geom = StateGeometry { kv_layers: 1, kv_row_bytes: 72, index_key_bytes: 20, recurrent_bytes: 256, checkpoint_grid: 64, ring_entries: 4 };
        let cfg = PoolConfig { slots, capacity_tokens: 4096, checkpoint_budget: 64 * 256, turn_keep: 8 };
        let mut b = ReferenceBackend::new();
        let seconds = Arc::new(AtomicU64::new(0));
        let clock = seconds.clone();
        let p = match pool {
            Some(pool) => HostStatePool::shared(geom, cfg, pool, &mut b).unwrap(),
            None => HostStatePool::new(geom, cfg, &mut b).unwrap(),
        };
        let p = p.with_ram_tier(frames * FRAME, &mut b).unwrap();
        let p = p.with_retention_clock(RetentionClock::from_fn(move || Duration::from_secs(clock.load(Ordering::Relaxed))));
        Rig { b, p, hint: CacheRetention::default(), seconds }
    }

    /// A request whose answer adds `answer` to the slot. Returns where it resumed, and what became of its prompt.
    fn run(&mut self, prompt: &[TokenId], answer: &[TokenId], policy: CachePolicy, outcome: Outcome) -> (At, Option<CacheLoss>) {
        let mut lease = self.p.acquire_for(prompt, policy, true, &mut self.b).unwrap();
        if self.hint.asks() {
            self.p.retain(&lease, &self.hint);
        }
        let (from, len) = (lease.restored_to, prompt.len() as At);
        let loss = lease.known.and_then(|k| k.loss(from, len));
        let mut at = from;
        while at < len {
            let rows = self.p.prefill_pass_rows(&lease, at, 4096).min((len - at) as u32);
            let points = self.p.wanted_checkpoints(&lease, at, rows).positions(at);
            self.p.ensure_kv(&lease, at + rows as At, &mut self.b).unwrap();
            self.p.absorb_checkpoints(&mut lease, &points, &mut self.b).unwrap();
            self.p.commit(&mut lease, &prompt[at as usize..(at + rows as At) as usize], at + rows as At);
            at += rows as At;
        }
        for &token in answer {
            at += 1;
            self.p.ensure_kv(&lease, at, &mut self.b).unwrap();
            self.p.commit(&mut lease, &[token], at);
            if at % 64 == 0 {
                self.p.store_checkpoint(&mut lease, at, CheckpointKind::Tail, 0, &mut self.b).unwrap();
            }
        }
        self.p.release(lease, outcome);
        (from, loss)
    }

    fn turn(&mut self, prompt: &[TokenId], answer: &[TokenId]) -> (At, (u64, Vec<(LossReason, u32)>)) {
        let (from, loss) = self.run(prompt, answer, UseAndStore, Outcome::Ok);
        (from, parts(loss))
    }

    /// A turn of a client `key` that wants its state kept so, for a minute.
    fn kept(&mut self, key: &str, priority: CachePriority, prompt: &[TokenId]) -> (At, (u64, Vec<(LossReason, u32)>)) {
        self.hint = CacheRetention { key: Some(CacheKey::of(key.as_bytes())), priority, ttl: Some(Duration::from_secs(60)) };
        let told = self.turn(prompt, &[]);
        self.hint = CacheRetention::default();
        told
    }

    /// A minute passes: every hint has run out.
    fn wait(&self) {
        self.seconds.fetch_add(60, Ordering::Relaxed);
    }
}

/// A conversation, one that takes its slot, and the first again.
#[test]
fn a_slot_says_what_it_had_and_what_it_has() {
    let mut r = Rig::new(0);
    let (a, answer, more) = (text(1_000, 1_000), text(5_000, 39), text(6_000, 31));
    assert_eq!(r.turn(&a, &answer), (0, (0, vec![(NeverSeen, 999)])));
    // The slot has 1,039 tokens, and a restore point at 1,024. 30 of the 31 new ones are read before the last.
    let next = [a.clone(), answer.clone(), more].concat();
    assert_eq!(r.turn(&next, &[]), (1_024, (1_039, vec![(NoCheckpoint, 15), (NeverSeen, 30)])));
    // Its 501st token is another one: 499 are read behind it. The restore points before it are gone or never were.
    let edited = [&a[..500], &text(7_000, 500)].concat();
    assert_eq!(r.turn(&edited, &[]), (0, (500, vec![(NoCheckpoint, 500), (Differs, 499)])));
    // For that, the slot gave up what came after the 500, and the edited prompt left a restore point at 448.
    assert_eq!(r.turn(&next, &[]), (448, (500, vec![(NoCheckpoint, 52), (EvictedSlot, 569)])));
    // Another text, and the conversation once more: all of its 1,070 tokens were in the slot.
    assert_eq!(r.turn(&text(8_000, 300), &[]), (0, (0, vec![(NeverSeen, 299)])));
    assert_eq!(r.turn(&next, &[]), (0, (0, vec![(EvictedSlot, 1_069)])));
}

/// 20 tokens of a chat template, and what comes after them.
#[test]
fn a_change_near_the_beginning_is_told_from_another_text() {
    let mut r = Rig::new(0);
    let template = text(100, 20);
    let [a, b] = [1_000, 2_000].map(|from| [template.clone(), text(from, 300)].concat());
    assert_eq!(r.turn(&a, &[]), (0, (0, vec![(NeverSeen, 319)])));
    assert_eq!(r.turn(&b, &[]), (0, (20, vec![(NeverSeen, 319)])));
    // Its 31st token is another one, as in a date.
    let mut dated = b.clone();
    dated[30] = 9;
    assert_eq!(r.turn(&dated, &[]), (0, (30, vec![(NoCheckpoint, 30), (Differs, 289)])));
    // One token more, and all that follows is somewhere else: nothing says that it is the same text.
    let longer = [&dated[..30], &[9], &dated[30..]].concat();
    assert_eq!(r.turn(&longer, &[]), (0, (31, vec![(NeverSeen, 320)])));
}

/// The tier has room for one conversation of eight strips and its two restore points, not for two.
#[test]
fn the_ram_tier_says_what_it_gave_up() {
    let mut r = Rig::new(12);
    let [a, b, c] = [1_000, 2_000, 3_000].map(|from| text(from, 512));
    for t in [&a, &b] {
        assert_eq!(r.turn(t, &[]), (0, (0, vec![(NeverSeen, 511)])));
    }
    // From the tier. The restore point at its end is of no use: the last token has to be computed.
    assert_eq!(r.turn(&a, &[]), (448, (512, vec![(NoCheckpoint, 63)])));
    // While that was read, the tier could not give it up for the second text, which was in the slot.
    assert_eq!(r.turn(&b, &[]), (0, (0, vec![(EvictedSlot, 511)])));
    // The third takes the slot, the second the tier, and the first is gone from there.
    r.turn(&c, &[]);
    assert_eq!(r.turn(&a, &[]), (0, (0, vec![(EvictedRam, 511)])));
}

/// What nobody was to find again is no loss: a request that stores nothing, and one that failed.
#[test]
fn only_text_that_was_there_for_others_can_be_lost() {
    let mut r = Rig::new(0);
    let (a, b) = (text(1_000, 300), text(2_000, 300));
    assert_eq!(r.run(&a, &[], Bypass, Outcome::Ok), (0, None), "it did not ask");
    assert_eq!(r.turn(&b, &[]), (0, (0, vec![(NeverSeen, 299)])));
    assert_eq!(r.turn(&a, &[]), (0, (0, vec![(NeverSeen, 299)])));
    r.run(&text(3_000, 300), &[], UseAndStore, Outcome::Faulted);
    assert_eq!(r.turn(&text(3_000, 300), &[]), (0, (0, vec![(NeverSeen, 299)])));
    // A request that asks for no lookup takes the slot: what was in it is lost all the same.
    r.run(&b, &[], Bypass, Outcome::Ok);
    assert_eq!(r.turn(&text(3_000, 300), &[]), (0, (0, vec![(EvictedSlot, 299)])));
}

// ---- hints ---------------------------------------------------------------------------------------

/// Texts of `n` tokens with nothing in common.
fn texts<const N: usize>(n: usize) -> [Vec<TokenId>; N] {
    std::array::from_fn(|i| text(1_000 * (i as TokenId + 1), n))
}

/// Which slot goes is up to the hints. That it was a slot that gave the text up is true all the same.
#[test]
fn a_slot_that_goes_by_a_hint_is_the_place_of_the_loss() {
    let new = |n: u32| (0, (0, vec![(NeverSeen, n - 1)]));
    let gone = |n: u32| (0, (0, vec![(EvictedSlot, n - 1)]));
    // Two slots. The conversation that waits was used longest ago and is kept, so the other one goes, twice.
    let mut r = Rig::with(2, 0);
    let [main, a, b] = texts(300);
    assert_eq!(r.kept("main", CachePriority::High, &main), new(300));
    assert_eq!([r.turn(&a, &[]), r.turn(&b, &[]), r.turn(&a, &[])], [new(300), new(300), gone(300)]);
    assert_eq!(r.turn(&main, &[]), (256, (300, vec![(NoCheckpoint, 43)])), "it lost nothing");

    // Its hint runs out: it is the one used longest ago, and goes.
    let mut r = Rig::with(2, 0);
    r.kept("main", CachePriority::High, &main);
    r.turn(&a, &[]);
    r.wait();
    r.turn(&b, &[]);
    assert_eq!(r.turn(&a, &[]), (256, (300, vec![(NoCheckpoint, 43)])));
    assert_eq!(r.turn(&main, &[]), gone(300));

    // One that calls itself unimportant goes first, although it was used last.
    let mut r = Rig::with(2, 0);
    r.turn(&a, &[]);
    r.kept("sub", CachePriority::Low, &main);
    r.turn(&b, &[]);
    assert_eq!(r.turn(&a, &[]), (256, (300, vec![(NoCheckpoint, 43)])));
    assert_eq!(r.turn(&main, &[]), gone(300));
}

/// Eight strips and two restore points are ten frames, and a client keeps half of the tier at most.
#[test]
fn the_ram_tier_is_the_place_of_what_a_hint_pushed_out_of_it() {
    let lost = |reason| (0, (0, vec![(reason, 511)]));
    let back = (448, (512, vec![(NoCheckpoint, 63)]));
    // Room for two texts. The kept one came first and stays, and the one after it goes for the third.
    let mut r = Rig::new(24);
    let [main, a, b, c, d] = texts(512);
    r.kept("main", CachePriority::High, &main);
    for t in [&a, &b, &c] {
        r.turn(t, &[]);
    }
    assert_eq!(r.turn(&a, &[]), lost(EvictedRam));
    assert_eq!(r.kept("main", CachePriority::High, &main), back);
    // Its hint runs out in the tier, and it goes as any other does.
    r.turn(&b, &[]);
    r.wait();
    for t in [&c, &d, &a] {
        r.turn(t, &[]);
    }
    assert_eq!(r.turn(&main, &[]), lost(EvictedRam));

    // Two clients keep all of a tier. What comes after them is turned away: the slot was the last place that had it.
    let mut r = Rig::new(20);
    r.kept("one", CachePriority::High, &a);
    r.kept("two", CachePriority::High, &b);
    r.turn(&c, &[]);
    r.turn(&d, &[]);
    assert_eq!(r.turn(&c, &[]), lost(EvictedSlot));
    assert_eq!([r.turn(&a, &[]), r.turn(&b, &[])], [back.clone(), back]);
}

/// In one pool of KV pages (ADR-017) a conversation is lost when its pages are given up, and not when its slot is.
#[test]
fn a_conversation_is_lost_with_its_pages_and_not_with_its_slot() {
    let first = text(0, 700);
    let next = [first.clone(), text(9_000, 30)].concat();
    // Three pages for each of the two, and one slot. What lies behind the last restore point goes with the slot.
    let there = (640, (640, vec![(EvictedSlot, 60), (NeverSeen, 29)]));
    let gone = (0, (0, vec![(EvictedSlot, 700), (NeverSeen, 29)]));
    for (pages, want) in [(8, there), (5, gone)] {
        let mut r = Rig::over(1, 0, Some(KvPoolConfig { quantum: 0, ..KvPoolConfig::of(pages * KvPoolConfig::PAGE) }));
        assert_eq!(r.turn(&first, &[]), (0, (0, vec![(NeverSeen, 699)])));
        assert_eq!(r.turn(&text(20_000, 700), &[]), (0, (0, vec![(NeverSeen, 699)])));
        assert_eq!(r.turn(&next, &[]), want, "{pages} pages");
    }
}
