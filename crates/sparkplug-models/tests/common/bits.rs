//! What two runs of one text are compared by, to the bit: the scores a client got, and what is left in the slots.
//! A wrong bit in a KV row seldom changes a token of a random model, but it does change those.
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use sparkplug_core::backend::{Backend, KernelCall, SpkSlotView, SpkStepCtl};
use sparkplug_core::engine::{emitted_tokens, Event, GenerateRequest, Generation};
use sparkplug_core::ids::{Position, SlotId, TokenId};
use sparkplug_core::testing::CallFilter;
use sparkplug_core::StatePool;

use super::{decode_start, fixed, rig_with, usage_of, DraftScript, Rig, RigOptions};

/// `n` tokens of stream `id`, none of them special (the fixture's are 0 to 15): two streams differ from their first
/// token on.
pub fn stream(id: u32, n: usize) -> Vec<TokenId> {
    (0..n as u32).map(|i| 16 + (id * 479 + i * 31 + (i * i) % 97 * 13) % 496).collect()
}

/// Greedy, to its token budget, with the log-probabilities of every token and of the likeliest five.
pub fn scored(prompt: &[TokenId], n: u32) -> GenerateRequest {
    GenerateRequest { logprobs: Some(5), ..fixed(prompt, n) }
}

/// What the client of a finished request saw.
#[derive(Debug, Clone, PartialEq)]
pub struct Answer {
    pub tokens: Vec<TokenId>,
    /// For every token the bits of its log-probability and of those of the likeliest, if the request asked for them.
    pub scores: Vec<Vec<u32>>,
}

pub fn answer(ev: &[Event]) -> Answer {
    let mut scores = vec![];
    for e in ev {
        if let Event::Tokens { logprobs: Some(l), .. } = e {
            scores.extend(l.iter().map(|t| std::iter::once(t.logprob).chain(t.top.iter().map(|&(_, p)| p)).map(f32::to_bits).collect::<Vec<_>>()));
        }
    }
    assert!(matches!(ev.last(), Some(Event::Finished { .. })), "{ev:?}");
    Answer { tokens: emitted_tokens(ev), scores }
}

/// A filter matching the first launch of each decode step but the first one: where the engine stops, the stream has its
/// first token.
pub fn second_step() -> CallFilter {
    let (mut starts, mut seen) = (decode_start(), 0);
    Box::new(move |c| {
        let starts = starts(c);
        seen += starts as u32;
        starts && seen > 1
    })
}

/// The events of a request up to its first token. If its engine dies on the way this fails, and does not wait for ever
/// as `Gate::wait_paused` would.
pub fn first_token(g: &mut Generation) -> Vec<Event> {
    let mut heard = vec![];
    while !heard.iter().any(|e| matches!(e, Event::Tokens { .. })) {
        heard.push(g.next_blocking().unwrap_or_else(|| panic!("no first token: {heard:?}")));
    }
    heard
}

/// What a slot holds of the first positions of its text.
#[derive(Clone, PartialEq)]
pub struct State {
    pub rows: Vec<u8>,
    pub keys: Vec<u8>,
    /// The recurrent states that are kept, by position.
    pub checkpoints: Vec<(Position, Vec<u8>)>,
}

/// An engine with an eye on its slots, whose drafts a test can script.
pub struct Watched {
    pub rig: Rig,
    pub script: DraftScript,
    /// The slot records, as the last step in each slot found them.
    views: Arc<Mutex<HashMap<SlotId, SpkSlotView>>>,
}

impl Watched {
    pub fn open(o: RigOptions) -> Watched {
        let (script, views) = (DraftScript::default(), Arc::new(Mutex::new(HashMap::new())));
        let (mut drafts, seen) = (script.hook(), views.clone());
        let after = Box::new(move |call: &KernelCall<'_>, backend: &mut dyn Backend| {
            drafts(call, backend);
            // A step's: a prefill pass has no control blocks.
            if let KernelCall::DsaIndex(a) = call {
                for e in 0..if a.from_ctl == 0 { 0 } else { a.rows.checked_div(a.entry_rows).unwrap_or(1) as u64 } {
                    let (mut ctl, mut view) = ([0u8; SpkStepCtl::BYTES], [0u8; SpkSlotView::BYTES]);
                    backend.read(a.ctl + e * SpkStepCtl::BYTES as u64, &mut ctl).unwrap();
                    backend.read(a.slot + e * SpkSlotView::BYTES as u64, &mut view).unwrap();
                    seen.lock().unwrap().insert(SpkStepCtl::from_bytes(&ctl).slot_id, SpkSlotView::from_bytes(&view));
                }
            }
        });
        Watched { rig: rig_with(RigOptions { after: Some(after), ..o }), script, views }
    }

    /// The answer to a prompt, and the tokens that the prefix cache had of it.
    pub fn run(&self, prompt: &[TokenId], n: u32) -> (Answer, u64) {
        let ev = self.rig.run(scored(prompt, n));
        (answer(&ev), usage_of(&ev).cached_tokens as u64)
    }

    /// The trunk's rows and keys of positions `[0, upto)` of a slot, and its states up to there.
    pub fn state_of(&self, slot: SlotId, upto: usize) -> State {
        let (rows, keys) = self.rig.kv(&self.views.lock().unwrap()[&slot], 0, upto as Position);
        let kept = self.rig.pool.checkpoints(slot).into_iter().filter(|c| c.0 <= upto as Position);
        State { rows, keys, checkpoints: kept.map(|(at, _, dev)| (at, self.rig.backend.read_bytes(dev, self.rig.recurrent_bytes as usize))).collect() }
    }

    /// The slot that holds a text which begins like this.
    pub fn slot_of(&self, text: &[TokenId]) -> SlotId {
        (0..16).find(|&s| self.rig.pool.history(s).starts_with(text)).expect("no slot holds it")
    }
}

/// The states of `a` that `b` has as well are the same, and there is one at `at`.
#[track_caller]
pub fn same_state(a: &State, b: &State, at: usize, what: &str) {
    assert!(!a.rows.is_empty() && a.rows == b.rows, "{what}: the KV rows");
    assert!(a.keys == b.keys, "{what}: the indexer keys");
    let both: Vec<_> = a.checkpoints.iter().filter_map(|x| b.checkpoints.iter().find(|y| y.0 == x.0).map(|y| (x, y))).collect();
    assert!(both.iter().any(|p| p.0 .0 == at as Position), "{what}: no state at {at} in both");
    for (x, y) in both {
        assert!(x.1 == y.1, "{what}: the recurrent state at {}", x.0);
    }
}
