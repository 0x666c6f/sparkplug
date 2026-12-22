//! A toy model with what matters about the real one: a KV arena whose rows a row reads through its
//! attention set, and a recurrent state a row takes over from its parent row through the state ring.
//! It reads nothing but the window record a device would read ([`SpkTreeWindow`]) and its logits
//! depend on every KV row and state it was given, so a wrong mask, a wrong arena index, a wrong
//! parent row or a wrong rollback index changes the tokens.
#![allow(dead_code)]
use sparkplug_spec::rng::SplitMix64;
use sparkplug_spec::tree::SpkTreeWindow;
use sparkplug_spec::TokenId;

pub const V: usize = 12;
pub const RING: u32 = 20;
pub const GRID: u32 = 16;

pub fn mix(a: u64, b: u64) -> u64 {
    let mut z = (a ^ b.rotate_left(29)).wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// The KV row of a token at a position, and the state after a token.
fn kv_row(token: TokenId, position: u64) -> u64 {
    mix(token as u64 + 1, position.wrapping_mul(0xD6E8_FEB8_6659_FD93))
}
fn next_state(state: u64, token: TokenId) -> u64 {
    mix(state, 0xABCD ^ token as u64)
}
const STATE_0: u64 = 0x5EED;

/// The token a text tends to go on with: the one `stride` after the last, by `by` in the logits.
/// [`Lean::NONE`] makes texts without a pattern, a strong one makes texts that repeat themselves.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Lean {
    pub stride: u32,
    pub by: f32,
}

impl Lean {
    pub const NONE: Lean = Lean { stride: 0, by: 0.0 };
}

/// The logits behind `token`, given a digest of everything its row read.
fn logits(read: u64, token: TokenId, lean: Lean) -> [f32; V] {
    let mut rng = SplitMix64(read);
    let mut out = std::array::from_fn(|_| (rng.normal() * 2.0) as f32);
    out[(token + lean.stride) as usize % V] += lean.by;
    out
}

/// The state of one sequence, as the engine keeps it.
pub struct Slot {
    lean: Lean,
    /// KV arena: slot `i` holds the row of position `i`; slots at and beyond `position` are stale.
    arena: Vec<u64>,
    /// A digest of `arena[..position]`: what attention over the committed context reads.
    context: u64,
    ring: Vec<u64>,
    pub ring_base: u32,
    /// Position of the next step's row 0, which is also the number of committed KV rows.
    pub position: u64,
    /// The last emitted token: row 0 of the next step.
    pub root: TokenId,
    checkpoints: Vec<(u64, u64)>,
    garbage: SplitMix64,
}

impl Slot {
    /// A slot after the prefill of `prompt`: every token but the last is committed.
    pub fn prefilled(prompt: &[TokenId]) -> Self {
        Slot::of(prompt, prompt.len() + 400, Lean::NONE)
    }

    /// [`prefilled`](Self::prefilled) with `positions` in its KV arena, where a row that is written
    /// past the last one panics, and a model that leans.
    pub fn of(prompt: &[TokenId], positions: usize, lean: Lean) -> Self {
        let mut s = Slot {
            lean,
            arena: vec![0; positions],
            context: 0,
            ring: vec![0; RING as usize],
            ring_base: 7,
            position: 0,
            root: prompt[0],
            checkpoints: vec![],
            garbage: SplitMix64(0xDEAD),
        };
        s.ring[7] = STATE_0;
        for (i, &t) in prompt[..prompt.len() - 1].iter().enumerate() {
            s.arena[i] = kv_row(t, i as u64);
            s.context = mix(s.context, s.arena[i]);
            let state = next_state(s.ring[s.ring_base as usize], t);
            s.ring_base = (s.ring_base + 1) % RING;
            s.ring[s.ring_base as usize] = state;
            s.position = i as u64 + 1;
            if s.position % GRID as u64 == 0 {
                s.checkpoints.push((s.position, state));
            }
        }
        s.root = prompt[prompt.len() - 1];
        s
    }

    /// The trunk on one window. Row `r` writes its KV row at slot `position + r` and its state
    /// at ring entry `ring_base + 1 + r`; its logits are a function of the committed context, of
    /// the KV rows its attention set names, in row order, and of the state it wrote. Rows that
    /// are not live write garbage and produce NaN.
    pub fn trunk(&mut self, w: &SpkTreeWindow, logits: &mut Vec<f32>) {
        logits.clear();
        for r in 0..w.rows as usize {
            let slot = self.position as usize + r;
            let entry = ((self.ring_base + 1 + r as u32) % RING) as usize;
            if w.live >> r & 1 == 0 {
                self.arena[slot] = self.garbage.next_u64();
                self.ring[entry] = self.garbage.next_u64();
                logits.extend([f32::NAN; V]);
                continue;
            }
            self.arena[slot] = kv_row(w.window_ids[r], self.position + w.depth[r] as u64);
            let mut attention = self.context;
            for j in 0..w.rows as usize {
                if w.attend[r] >> j & 1 == 1 {
                    attention = mix(attention, self.arena[self.position as usize + j]);
                }
            }
            let before = if r == 0 { self.ring[self.ring_base as usize] } else { self.ring[((self.ring_base + 1 + w.parent[r] as u32) % RING) as usize] };
            let state = next_state(before, w.window_ids[r]);
            self.ring[entry] = state;
            logits.extend(self::logits(mix(attention, state), w.window_ids[r], self.lean));
        }
    }

    /// The trunk's own greedy continuation of the next `n` positions: a drafter that agrees with
    /// the trunk as far as a drafter can.
    pub fn rollout(&self, n: usize) -> Vec<(TokenId, f32)> {
        let (mut context, mut state, mut token) = (self.context, self.ring[self.ring_base as usize], self.root);
        let mut out = vec![];
        for d in 0..n {
            context = mix(context, kv_row(token, self.position + d as u64));
            state = next_state(state, token);
            let logits = logits(mix(context, state), token, self.lean);
            token = (0..V).fold(0, |best, i| if logits[i] > logits[best] { i } else { best }) as TokenId;
            out.push((token, 0.9));
        }
        out
    }

    /// Applies what verification returned: the only writes a commit makes.
    pub fn commit(&mut self, outcome: &sparkplug_spec::Outcome) {
        let r = &outcome.rollback;
        assert_eq!((r.prev_position, r.prev_ring_base), (self.position, self.ring_base));
        for m in r.moves() {
            assert!(m.src > m.dst && m.dst >= 1, "a move goes down and never touches row 0: {m:?}");
            self.arena[self.position as usize + m.dst as usize] = self.arena[self.position as usize + m.src as usize];
        }
        for c in outcome.checkpoints() {
            self.checkpoints.push((c.position, self.ring[c.ring_entry as usize]));
        }
        for slot in self.position..r.context_len {
            self.context = mix(self.context, self.arena[slot as usize]);
        }
        self.position = r.position;
        self.ring_base = r.ring_base;
        self.root = outcome.bonus();
    }

    /// I3, I6 and I7 against the token history `tokens` (prompt and emitted tokens).
    pub fn check(&self, tokens: &[TokenId]) {
        assert_eq!(self.position as usize, tokens.len() - 1, "all tokens but the next row 0 are committed");
        assert_eq!(self.root, tokens[tokens.len() - 1]);
        let (mut context, mut state) = (0u64, STATE_0);
        let mut grid = vec![];
        for (i, &t) in tokens[..tokens.len() - 1].iter().enumerate() {
            assert_eq!(self.arena[i], kv_row(t, i as u64), "the KV row of position {i}");
            context = mix(context, self.arena[i]);
            state = next_state(state, t);
            if (i as u64 + 1) % GRID as u64 == 0 {
                grid.push((i as u64 + 1, state));
            }
        }
        assert_eq!(self.context, context);
        assert_eq!(self.ring[self.ring_base as usize], state, "the ring base holds the state of the committed tokens");
        assert_eq!(self.checkpoints, grid, "one checkpoint per grid position, each the state of the tokens before it");
    }
}

/// The logits behind `tokens`, at least one, by their definition: of a model that has read them one
/// by one, with no window, arena or ring.
pub fn logits_after(tokens: &[TokenId], lean: Lean) -> [f32; V] {
    let context = tokens.iter().enumerate().fold(0, |context, (i, &t)| mix(context, kv_row(t, i as u64)));
    let state = tokens.iter().fold(STATE_0, |state, &t| next_state(state, t));
    logits(mix(context, state), tokens[tokens.len() - 1], lean)
}
