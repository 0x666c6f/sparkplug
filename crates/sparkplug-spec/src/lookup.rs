//! The lookup drafter (docs/V2_SPEC_TREE.md §3): drafts copied from the sequence itself.
//!
//! Code, JSON, tool calls and answers that quote retrieved text repeat what the prompt or the
//! output already holds. The index finds the longest earlier occurrence of the current suffix and
//! proposes what followed it. It streams no weight and launches no kernel, so a long draft costs
//! the step only the routed experts of the rows it adds.
//!
//! **Structure.** A ring of the last `capacity` tokens and, per indexed n-gram order, a hash
//! table of chain heads plus one link per ring slot: the n-gram ending at a position links to the
//! previous position whose n-gram fell in the same bucket. A push writes one token and one link
//! per order; nothing is ever moved or freed, so memory is fixed at construction
//! ([`LookupIndex::memory_bytes`]). Positions are stored modulo 2³² and every candidate is
//! compared token by token before it is used: a stale or aliased link can cost a match, never
//! produce a wrong one.
//!
//! **Cost.** A push is `O(sum of the orders)`. While the model keeps emitting what the match
//! predicted, the match is extended in place and the next query costs nothing; a search runs only
//! after a miss and examines at most `max_chain` earlier occurrences per order.
use std::ops::Range;

use crate::tree::{Sources, TreeBuilder};
use crate::{SpecError, TokenId, MAX_ROWS};

/// n-gram orders an index can hold.
pub const MAX_ORDERS: usize = 4;
/// Buckets of match length the confidence is calibrated in: 1, 2, 3–4, 5–8, 9–16, 17–32, 33 and more.
pub const LEN_BUCKETS: usize = 7;
/// Alternatives [`LookupIndex::propose`] can branch into.
pub const MAX_BRANCHES: usize = 8;
/// Distinct continuations [`LookupIndex::candidates`] tells apart in one query.
pub const MAX_CANDIDATES: usize = 64;
/// The most tokens of a sequence that stand behind a prediction once more ([`LookupIndex::predict`]).
const ANCHOR: u64 = 16;

/// The bucket of a match length.
pub fn len_bucket(len: u32) -> usize {
    match len {
        0 | 1 => 0,
        2 => 1,
        3..=4 => 2,
        5..=8 => 3,
        9..=16 => 4,
        17..=32 => 5,
        _ => 6,
    }
}

/// Sizes of a lookup index.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LookupConfig {
    /// Tokens kept: the last `capacity`, rounded up to a power of two (16 to 2³⁰).
    pub capacity: usize,
    /// The n-gram orders indexed, increasing; unused entries are 0. A suffix shorter than the
    /// smallest order is not matched.
    pub orders: [u8; MAX_ORDERS],
    /// Chain heads per ring slot and order (a power of two): 2 keeps chains nearly free of
    /// unrelated n-grams.
    pub heads_per_token: usize,
    /// Earlier occurrences examined per order in one search.
    pub max_chain: u32,
    /// The longest match measured; longer matches report this length.
    pub max_match: u32,
}

impl Default for LookupConfig {
    /// 65,536 tokens, orders 1, 2 and 4: 2,621,440 B. A further order, and more than 8 occurrences
    /// examined, find nothing over the replay corpus that these do not
    /// (docs/V2_LOOKUP_ACCEPTANCE.md §5).
    fn default() -> Self {
        LookupConfig { capacity: 1 << 16, orders: [1, 2, 4, 0], heads_per_token: 2, max_chain: 8, max_match: 64 }
    }
}

/// Where the current suffix occurred before.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LookupMatch {
    /// Position of the token that followed the earlier occurrence: the first draft.
    pub source: u64,
    /// Tokens of the suffix the occurrence matches, capped at `max_match`.
    pub len: u32,
    /// Tokens between the occurrence and the suffix. A draft that runs past the end of the
    /// sequence repeats with this period, as an overlapping copy does.
    pub distance: u64,
}

/// One distinct continuation of the current suffix.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LookupCandidate {
    pub token: TokenId,
    /// The longest match among the occurrences this token followed.
    pub len: u32,
    /// How many of the occurrences examined it followed.
    pub count: u32,
    /// Position of the token in the longest (then most recent) of those occurrences.
    pub source: u64,
    /// Estimated probability that the model emits this token next.
    pub conf: f32,
}

/// Counters since construction.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LookupStats {
    pub pushes: u64,
    /// Pushes that extended the running match in place.
    pub extended: u64,
    pub queries: u64,
    /// Queries answered with a match.
    pub hits: u64,
    pub searches: u64,
    /// Earlier occurrences examined by the searches.
    pub chain_steps: u64,
}

/// Acceptance of lookup drafts by match length, learned from what verification reports.
///
/// The estimate of a bucket is the mean of a Beta posterior: `(prior × weight + accepted) ÷
/// (weight + verified)`. The priors are placeholders until a sequence has produced feedback.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Calibrator {
    pub prior: [f32; LEN_BUCKETS],
    pub prior_weight: f32,
    accepted: [u64; LEN_BUCKETS],
    verified: [u64; LEN_BUCKETS],
}

impl Default for Calibrator {
    fn default() -> Self {
        Calibrator { prior: [0.15, 0.30, 0.45, 0.60, 0.75, 0.85, 0.92], prior_weight: 8.0, accepted: [0; LEN_BUCKETS], verified: [0; LEN_BUCKETS] }
    }
}

impl Calibrator {
    /// Estimated acceptance of a draft that follows a match of `len` tokens.
    pub fn rate(&self, len: u32) -> f32 {
        let b = len_bucket(len);
        let rate = (self.prior[b] * self.prior_weight + self.accepted[b] as f32) / (self.prior_weight + self.verified[b] as f32);
        if rate.is_finite() {
            rate.clamp(0.0, 1.0)
        } else {
            0.0
        }
    }

    pub fn observe(&mut self, len: u32, accepted: bool) {
        let b = len_bucket(len);
        self.verified[b] += 1;
        self.accepted[b] += accepted as u64;
    }

    /// `(accepted, verified)` drafts of a bucket.
    pub fn observed(&self, bucket: usize) -> (u64, u64) {
        (self.accepted[bucket], self.verified[bucket])
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Cursor {
    /// Not searched since the sequence last changed.
    Unknown,
    /// Searched: the suffix does not occur earlier.
    Missing,
    /// The suffix matches `len` tokens ending at position `end`.
    At { end: u64, len: u32 },
}

/// The n-gram index over the prompt and the emitted tokens.
#[derive(Debug, Clone)]
pub struct LookupIndex {
    cfg: LookupConfig,
    orders: [u32; MAX_ORDERS],
    n_orders: usize,
    cap: u64,
    mask: u64,
    table: usize,
    shift: u32,
    tokens: Vec<TokenId>,
    /// `n_orders × table` chain heads and `n_orders × cap` links: position + 1 modulo 2³², 0 for none.
    head: Vec<u32>,
    prev: Vec<u32>,
    /// Tokens pushed, and the oldest position the ring still holds.
    len: u64,
    floor: u64,
    cur: Cursor,
    calib: Calibrator,
    stats: LookupStats,
}

impl LookupIndex {
    pub fn new(cfg: LookupConfig) -> Result<Self, SpecError> {
        if !(16..=1 << 30).contains(&cfg.capacity) {
            return Err(SpecError::Config("capacity must be 16 to 2^30 tokens"));
        }
        let cap = cfg.capacity.next_power_of_two();
        let mut orders = [0u32; MAX_ORDERS];
        let mut n_orders = 0;
        for &o in cfg.orders.iter().filter(|&&o| o != 0) {
            if n_orders > 0 && o as u32 <= orders[n_orders - 1] {
                return Err(SpecError::Config("orders must increase"));
            }
            orders[n_orders] = o as u32;
            n_orders += 1;
        }
        if n_orders == 0 {
            return Err(SpecError::Config("at least one order"));
        }
        let largest = orders[n_orders - 1];
        if largest > 32 || largest as usize * 2 > cap {
            return Err(SpecError::Config("orders must be at most 32 and half the capacity"));
        }
        if !cfg.heads_per_token.is_power_of_two() || cfg.heads_per_token > 16 {
            return Err(SpecError::Config("heads_per_token must be a power of two up to 16"));
        }
        if cfg.max_chain == 0 || cfg.max_match < largest {
            return Err(SpecError::Config("max_chain must be at least 1 and max_match at least the largest order"));
        }
        let table = cap * cfg.heads_per_token;
        Ok(LookupIndex {
            cfg: LookupConfig { capacity: cap, ..cfg },
            orders,
            n_orders,
            cap: cap as u64,
            mask: cap as u64 - 1,
            table,
            shift: 64 - table.trailing_zeros(),
            tokens: vec![0; cap],
            head: vec![0; n_orders * table],
            prev: vec![0; n_orders * cap],
            len: 0,
            floor: 0,
            cur: Cursor::Missing,
            calib: Calibrator::default(),
            stats: LookupStats::default(),
        })
    }

    /// The configuration in effect (the capacity is the rounded one).
    pub fn config(&self) -> &LookupConfig {
        &self.cfg
    }

    /// Bytes held, fixed at construction: 4 per token, and per order 4 per chain head and 4 per link.
    pub fn memory_bytes(&self) -> usize {
        4 * (self.tokens.len() + self.head.len() + self.prev.len())
    }

    /// Tokens pushed since the last [`LookupIndex::clear`].
    pub fn len(&self) -> u64 {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The oldest position still held: positions `floor()..len()` can be matched.
    pub fn floor(&self) -> u64 {
        self.floor
    }

    /// The token at a held position.
    pub fn token(&self, position: u64) -> Option<TokenId> {
        (position >= self.floor && position < self.len).then(|| self.tokens[(position & self.mask) as usize])
    }

    pub fn stats(&self) -> &LookupStats {
        &self.stats
    }

    pub fn calibrator(&self) -> &Calibrator {
        &self.calib
    }

    pub fn calibrator_mut(&mut self) -> &mut Calibrator {
        &mut self.calib
    }

    /// Forgets the sequence (a new request); the calibration and the counters stay.
    pub fn clear(&mut self) {
        self.head.fill(0);
        self.len = 0;
        self.floor = 0;
        self.cur = Cursor::Missing;
    }

    #[inline]
    fn tok(&self, position: u64) -> TokenId {
        self.tokens[(position & self.mask) as usize]
    }

    /// Bucket of the n-gram of `order` tokens ending at `end`.
    #[inline]
    fn bucket(&self, end: u64, order: u32) -> usize {
        let mut h = 0u64;
        for k in 0..order as u64 {
            h = (h.rotate_left(5) ^ self.tok(end - k) as u64).wrapping_mul(0x517C_C1B7_2722_0A95);
        }
        (h >> self.shift) as usize
    }

    /// Appends one token: a prompt token or an emitted one.
    pub fn push(&mut self, token: TokenId) {
        let i = self.len;
        let floor = self.floor.max((i + 1).saturating_sub(self.cap));
        // The running match extends when the new token is the one it predicted, unless the
        // window has moved into the match: another occurrence may then be the longer one.
        self.cur = match self.cur {
            Cursor::At { end, len } if end + 1 >= floor && self.tok(end + 1) == token => {
                let longer = (len + 1).min(self.cfg.max_match);
                if end + 2 - floor >= longer as u64 {
                    self.stats.extended += 1;
                    Cursor::At { end: end + 1, len: longer }
                } else {
                    Cursor::Unknown
                }
            }
            _ => Cursor::Unknown,
        };
        self.floor = floor;
        let slot = (i & self.mask) as usize;
        self.tokens[slot] = token;
        self.len = i + 1;
        self.stats.pushes += 1;
        for j in 0..self.n_orders {
            let o = self.orders[j];
            let link = j * self.cap as usize + slot;
            if i + 1 >= o as u64 {
                let h = j * self.table + self.bucket(i, o);
                self.prev[link] = self.head[h];
                self.head[h] = (i + 1) as u32;
            } else {
                self.prev[link] = 0;
            }
        }
    }

    pub fn extend(&mut self, tokens: &[TokenId]) {
        for &t in tokens {
            self.push(t);
        }
    }

    /// Indexes `prediction` as what is expected behind the last token: the answer that a request says it
    /// will get (docs/V2_SPEC_TREE.md §3.6). The ring holds it like text that came before, and behind it the
    /// last tokens of the sequence once more, 16 at most, so that the sequence ends as it did. The match
    /// from here on is the one with that end, whatever else would match: its first draft is the first token
    /// of the prediction.
    ///
    /// Returns the positions of the prediction. The ring takes the first tokens of one that is longer than
    /// half of it: what came before keeps its place, and a copy that is in step with the prediction finds it
    /// in the ring however long it runs. Before the first token of a sequence there is nothing to match, and
    /// a prediction is left out.
    pub fn predict(&mut self, prediction: &[TokenId]) -> Range<u64> {
        let end = self.len;
        let again = ANCHOR.min(self.cap / 4).min(end - self.floor);
        let kept = if again == 0 { 0 } else { prediction.len().min(self.cap as usize / 2) };
        if kept > 0 {
            self.extend(&prediction[..kept]);
            for at in end - again..end {
                self.push(self.tok(at));
            }
            self.cur = Cursor::At { end: end - 1, len: self.match_len(end - 1, self.len - 1) };
        }
        end..end + kept as u64
    }

    /// Takes back the most recent pushes, leaving `len` tokens: the sequence returns to a prefix
    /// (an answer asked for again, an edited turn). At most `capacity − largest order` tokens can be
    /// taken back, and none whose n-grams begin before [`LookupIndex::floor`], as they can where tokens were
    /// taken back before; beyond that, clear and push again.
    pub fn truncate(&mut self, len: u64) -> Result<(), SpecError> {
        if len > self.len {
            return Err(SpecError::Config("truncation to a length beyond the sequence"));
        }
        if len == self.len {
            return Ok(());
        }
        // A push is undone in the bucket of its n-grams, which the ring has to hold as they were.
        let largest = self.orders[self.n_orders - 1] as u64;
        if self.len - len > self.cap - largest || (self.floor > 0 && len + 1 < self.floor + largest) {
            return Err(SpecError::Capacity("truncation deeper than the ring can undo"));
        }
        // Last in, first out: each undone push hands its chain heads back to the link it took.
        for i in (len..self.len).rev() {
            let slot = (i & self.mask) as usize;
            for j in 0..self.n_orders {
                let o = self.orders[j];
                if i + 1 >= o as u64 {
                    let h = j * self.table + self.bucket(i, o);
                    self.head[h] = self.prev[j * self.cap as usize + slot];
                }
            }
        }
        // The undone pushes overwrote the slots of the positions a ring length before them.
        self.floor = self.floor.max(self.len.saturating_sub(self.cap));
        self.len = len;
        self.cur = Cursor::Unknown;
        Ok(())
    }

    /// Tokens the suffix ending at `e` shares with the tokens ending at `pos`, going backwards.
    #[inline]
    fn match_len(&self, pos: u64, e: u64) -> u32 {
        let max = (self.cfg.max_match as u64).min(pos - self.floor + 1);
        let mut k = 0;
        while k < max && self.tok(pos - k) == self.tok(e - k) {
            k += 1;
        }
        k as u32
    }

    /// Walks the chain of order `j` from the suffix backwards. `visit(position, match length)` is
    /// called for every earlier occurrence examined and returns `false` to stop. Returns the
    /// oldest position examined when the walk was cut short (0 when the chain was exhausted) and
    /// the number of occurrences examined.
    fn walk(&self, j: usize, mut visit: impl FnMut(u64, u32) -> bool) -> (u64, u32) {
        let e = self.len - 1;
        let links = j * self.cap as usize;
        let mut x = self.prev[links + (e & self.mask) as usize];
        let mut steps = 0u32;
        let mut reach = 0u64;
        while x != 0 {
            // Positions are stored modulo 2³²: the distance back from the end decides.
            let back = (self.len as u32).wrapping_sub(x) as u64;
            if back == 0 || back > e - self.floor {
                break;
            }
            let pos = e - back;
            if steps == self.cfg.max_chain {
                reach = pos + 1;
                break;
            }
            steps += 1;
            if !visit(pos, self.match_len(pos, e)) {
                reach = pos;
                break;
            }
            x = self.prev[links + (pos & self.mask) as usize];
        }
        (reach, steps)
    }

    fn search(&mut self) -> Cursor {
        self.stats.searches += 1;
        if self.len == 0 || self.len - 1 < self.floor {
            return Cursor::Missing;
        }
        let (found, steps) = self.longest(|_| true);
        self.stats.chain_steps += steps;
        found.map_or(Cursor::Missing, |(len, end)| Cursor::At { end, len })
    }

    /// Length and end of the longest earlier occurrence of the suffix of those whose end `fits`, the
    /// most recent among equals, and the occurrences examined.
    fn longest(&self, fits: impl Fn(u64) -> bool) -> (Option<(u32, u64)>, u64) {
        let max_match = self.cfg.max_match;
        let mut examined = 0;
        for j in (0..self.n_orders).rev() {
            let o = self.orders[j];
            if self.len < o as u64 {
                continue;
            }
            // Every occurrence that matches `o` tokens or more is on this chain, most recent
            // first: the longest of them is the longest match there is.
            let mut best = (0u32, 0u64);
            let (_, steps) = self.walk(j, |pos, len| {
                if len >= o && len > best.0 && fits(pos) {
                    best = (len, pos);
                }
                best.0 < max_match
            });
            examined += steps as u64;
            if best.0 > 0 {
                return (Some(best), examined);
            }
        }
        (None, examined)
    }

    /// The longest earlier occurrence of the current suffix that went on with none of the tokens
    /// `not`, the most recent among equals: the next guess where the longest match's is wrong.
    pub fn other_match(&self, not: &[TokenId]) -> Option<LookupMatch> {
        self.match_where(|end| !not.contains(&self.tok(end + 1)))
    }

    /// The longest earlier occurrence of the current suffix that goes on at one of `sources`, the most
    /// recent among equals: where a text that is held there says the sequence is.
    pub fn match_within(&self, sources: &Range<u64>) -> Option<LookupMatch> {
        self.match_where(|end| sources.contains(&(end + 1)))
    }

    fn match_where(&self, fits: impl Fn(u64) -> bool) -> Option<LookupMatch> {
        if self.len == 0 || self.len - 1 < self.floor {
            return None;
        }
        let (len, end) = self.longest(fits).0?;
        Some(LookupMatch { source: end + 1, len, distance: self.len - 1 - end })
    }

    /// The longest earlier occurrence of the current suffix, the most recent among equals.
    /// `None` when the suffix does not repeat over the smallest indexed order.
    ///
    /// A match that runs keeps its occurrence: among matches that have reached `max_match` it
    /// need not be the most recent.
    pub fn longest_match(&mut self) -> Option<LookupMatch> {
        let m = self.current_match();
        self.stats.queries += 1;
        self.stats.hits += u64::from(m.is_some());
        m
    }

    /// [`longest_match`](Self::longest_match), not counted as a query.
    pub(crate) fn current_match(&mut self) -> Option<LookupMatch> {
        if self.cur == Cursor::Unknown {
            self.cur = self.search();
        }
        self.current()
    }

    /// The tokens a copy behind `m` repeats: its distance, or those the sequence has left when tokens were
    /// taken back since `m` was found. 0 when `m` is of nothing that is held.
    fn period(&self, m: &LookupMatch) -> u64 {
        if m.source < self.floor {
            return 0;
        }
        m.distance.min(self.len.saturating_sub(m.source))
    }

    /// The tokens that followed a match: `out[k]` is the draft of depth `k + 1`. A copy that
    /// reaches the end of the sequence continues from its own start, with the match's period.
    pub fn continuation(&self, m: &LookupMatch, out: &mut [TokenId]) -> usize {
        let period = self.period(m);
        if period == 0 {
            return 0;
        }
        for (k, o) in out.iter_mut().enumerate() {
            *o = self.tok(m.source + k as u64 % period);
        }
        out.len()
    }

    /// The draft chain of the longest match with the estimated acceptance of each draft given
    /// that the one before it was accepted. Returns the number of drafts written.
    pub fn draft(&mut self, out: &mut [(TokenId, f32)]) -> usize {
        let Some(m) = self.longest_match() else { return 0 };
        self.chain(&m, out)
    }

    /// The draft chain of `m`, the longest match since the last push, with the estimated
    /// acceptance of each draft given that the one before it was accepted ([`LookupIndex::draft`]).
    pub fn chain(&self, m: &LookupMatch, out: &mut [(TokenId, f32)]) -> usize {
        let period = self.period(m);
        if period == 0 {
            return 0;
        }
        for (k, o) in out.iter_mut().enumerate() {
            *o = (self.tok(m.source + k as u64 % period), self.calib.rate(m.len.saturating_add(k as u32)));
        }
        out.len()
    }

    /// The distinct tokens that followed earlier occurrences of the suffix, best first: longest
    /// match, then most occurrences, then most recent. Returns how many were written.
    ///
    /// The confidences follow the escape scheme of PPM: the candidates of the longest match share
    /// the calibrated acceptance of that length in proportion to their counts, and shorter matches
    /// share what the longer ones leave.
    ///
    /// Neither the order nor the confidences depend on the room in `out`: every continuation is
    /// collected before the best are chosen. Past [`MAX_CANDIDATES`] distinct continuations the
    /// weakest gives way, and the shares are over the ones kept.
    pub fn candidates(&mut self, out: &mut [LookupCandidate]) -> usize {
        self.stats.queries += 1;
        if out.is_empty() || self.len == 0 || self.len - 1 < self.floor {
            return 0;
        }
        let mut all = [LookupCandidate { token: 0, len: 0, count: 0, source: 0, conf: 0.0 }; MAX_CANDIDATES];
        let mut reach = [u64::MAX; MAX_ORDERS];
        let mut n = 0usize;
        let mut examined = 0u64;
        for j in (0..self.n_orders).rev() {
            let o = self.orders[j];
            if self.len < o as u64 {
                continue;
            }
            let (higher_orders, higher_reach) = (&self.orders[j + 1..self.n_orders], &reach[j + 1..self.n_orders]);
            let (r, steps) = self.walk(j, |pos, len| {
                // An occurrence long enough for a higher order was counted on that order's chain,
                // unless that walk stopped before reaching it.
                let counted = higher_orders.iter().zip(higher_reach).any(|(&h, &r)| len >= h && pos >= r);
                if len >= o && !counted {
                    let new = LookupCandidate { token: self.tok(pos + 1), len, count: 1, source: pos + 1, conf: 0.0 };
                    if let Some(c) = all[..n].iter_mut().find(|c| c.token == new.token) {
                        c.count += 1;
                        if len > c.len {
                            (c.len, c.source) = (len, pos + 1);
                        }
                    } else if n < all.len() {
                        all[n] = new;
                        n += 1;
                    } else {
                        let weakest = (1..n).fold(0, |w, i| if Self::better(&all[w], &all[i]) { i } else { w });
                        if Self::better(&new, &all[weakest]) {
                            all[weakest] = new;
                        }
                    }
                }
                true
            });
            reach[j] = r;
            examined += steps as u64;
        }
        self.stats.chain_steps += examined;
        if n == 0 {
            return 0;
        }
        self.stats.hits += 1;
        // Best first; the lists are short.
        for i in 1..n {
            let mut k = i;
            while k > 0 && Self::better(&all[k], &all[k - 1]) {
                all.swap(k, k - 1);
                k -= 1;
            }
        }
        let mut left = 1.0f32;
        let mut g = 0usize;
        while g < n {
            let len = all[g].len;
            let end = g + all[g..n].iter().take_while(|c| c.len == len).count();
            let total: u32 = all[g..end].iter().map(|c| c.count).sum();
            let rate = self.calib.rate(len);
            for c in &mut all[g..end] {
                c.conf = left * rate * c.count as f32 / total as f32;
            }
            left *= 1.0 - rate;
            g = end;
        }
        let n = n.min(out.len());
        out[..n].copy_from_slice(&all[..n]);
        n
    }

    fn better(a: &LookupCandidate, b: &LookupCandidate) -> bool {
        (a.len, a.count, a.source) > (b.len, b.count, b.source)
    }

    /// What followed the earlier occurrences of the last two tokens, or of the last one behind a
    /// match of one (`len`), among the `max_chain` most recent: `(those followed by token, all of
    /// them)`. Where these orders are not indexed, of the smallest that is. How far they agree says
    /// how much the continuation of the longest match is worth. Nothing is ranked or collected, so
    /// it costs one walk of one chain.
    pub fn followed_by(&self, token: TokenId, len: u32) -> (u32, u32) {
        let j = self.orders[..self.n_orders].iter().rposition(|&o| o <= len.min(2)).unwrap_or(0);
        let order = self.orders[j];
        if self.len < order as u64 || self.len - 1 < self.floor {
            return (0, 0);
        }
        let (mut same, mut all) = (0, 0);
        self.walk(j, |pos, len| {
            if len >= order {
                all += 1;
                same += (self.tok(pos + 1) == token) as u32;
            }
            true
        });
        (same, all)
    }

    /// Proposes drafts for the step whose row 0 is the last token pushed: a chain of up to
    /// `max_drafts` tokens under the builder's root, and with `branches > 1` a chain for each of
    /// the other continuations the suffix had. Returns the longest match, for the feedback.
    pub fn propose(&mut self, builder: &mut TreeBuilder, max_drafts: usize, branches: usize) -> Option<LookupMatch> {
        let max_drafts = max_drafts.min(MAX_ROWS - 1);
        if max_drafts == 0 {
            return None;
        }
        let mut chain: [(TokenId, f32); MAX_ROWS] = [(0, 0.0); MAX_ROWS];
        if branches <= 1 {
            let n = self.draft(&mut chain[..max_drafts]);
            if n == 0 {
                return None;
            }
            builder.add_chain(builder.root(), &chain[..n], Sources::LOOKUP);
            return self.current();
        }
        let mut cands = [LookupCandidate { token: 0, len: 0, count: 0, source: 0, conf: 0.0 }; MAX_BRANCHES];
        let n = self.candidates(&mut cands[..branches.min(MAX_BRANCHES)]);
        for c in &cands[..n] {
            let distance = self.len - c.source;
            for (k, o) in chain[..max_drafts].iter_mut().enumerate() {
                let conf = if k == 0 { c.conf } else { self.calib.rate(c.len.saturating_add(k as u32)) };
                *o = (self.tok(c.source + k as u64 % distance), conf);
            }
            builder.add_chain(builder.root(), &chain[..max_drafts], Sources::LOOKUP);
        }
        (n > 0).then(|| LookupMatch { source: cands[0].source, len: cands[0].len, distance: self.len - cands[0].source })
    }

    fn current(&self) -> Option<LookupMatch> {
        match self.cur {
            Cursor::At { end, len } => Some(LookupMatch { source: end + 1, len, distance: self.len - 1 - end }),
            _ => None,
        }
    }

    /// Reports what verification did with a draft chain proposed from a match of `match_len`
    /// tokens: `accepted` leading drafts were accepted, and `rejected` tells whether the next one
    /// was tested and refused (it was not if the chain ended, or the step stopped, before it).
    pub fn observe_chain(&mut self, match_len: u32, accepted: usize, rejected: bool) {
        for k in 0..accepted {
            self.calib.observe(match_len.saturating_add(k as u32), true);
        }
        if rejected {
            self.calib.observe(match_len.saturating_add(accepted as u32), false);
        }
    }

    /// As if `len` tokens had been pushed and forgotten: tests of positions around 2³².
    #[cfg(test)]
    fn seek(&mut self, len: u64) {
        self.clear();
        self.len = len;
        self.floor = len;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::SplitMix64;
    use crate::tree::DraftTree;

    fn index(capacity: usize, orders: [u8; 4]) -> LookupIndex {
        LookupIndex::new(LookupConfig { capacity, orders, heads_per_token: 2, max_chain: u32::MAX, max_match: 24 }).unwrap()
    }

    /// The longest match by comparing every earlier position: `(length, a position reaching it)`.
    fn oracle(seq: &[TokenId], floor: usize, min_order: u32, max_match: u32) -> Option<u32> {
        let e = seq.len().checked_sub(1)?;
        let mut best = 0u32;
        for pos in floor..e {
            let mut k = 0usize;
            while k < max_match as usize && pos >= floor + k && seq[pos - k] == seq[e - k] {
                k += 1;
            }
            best = best.max(k as u32);
        }
        (best >= min_order).then_some(best)
    }

    fn check_match(ix: &LookupIndex, m: &LookupMatch, seq: &[TokenId]) {
        // The reported occurrence really matches `len` tokens and its continuation is what followed.
        let e = seq.len() - 1;
        let end = m.source as usize - 1;
        assert!(end < e && m.distance as usize == e - end);
        for k in 0..m.len as usize {
            assert_eq!(seq[end - k], seq[e - k]);
        }
        let mut next = [0; 5];
        assert_eq!(ix.continuation(m, &mut next), 5);
        for (k, &t) in next.iter().enumerate() {
            assert_eq!(t, seq[m.source as usize + k % m.distance as usize]);
        }
    }

    #[test]
    fn the_longest_match_is_the_longest_there_is() {
        // Small alphabets repeat a lot; a 64-token ring wraps many times over 3,000 pushes.
        let (pairs, one) = ([2, 4, 8, 0], [1, 2, 4, 8]);
        for (seed, alphabet, capacity, orders) in [(1u64, 3u64, 64usize, pairs), (2, 6, 64, one), (3, 12, 256, pairs), (4, 4, 4096, pairs), (5, 40, 256, one)] {
            let mut rng = SplitMix64(seed);
            let mut ix = index(capacity, orders);
            let mut seq: Vec<TokenId> = vec![];
            let mut copy = (0usize, 0usize);
            while seq.len() < 3000 {
                // Runs copied from earlier, as emitted text has them, between random tokens.
                if copy.1 == 0 && seq.len() > 20 && rng.below(4) == 0 {
                    copy = (rng.below(seq.len() as u64 - 10) as usize, rng.below(12) as usize);
                }
                let t = if copy.1 > 0 {
                    copy = (copy.0 + 1, copy.1 - 1);
                    seq[copy.0 - 1]
                } else {
                    rng.below(alphabet) as TokenId
                };
                seq.push(t);
                ix.push(t);
                let floor = seq.len().saturating_sub(capacity);
                assert_eq!(ix.floor() as usize, floor);
                let want = oracle(&seq, floor, orders[0] as u32, 24);
                let got = ix.longest_match();
                assert_eq!(got.map(|m| m.len), want, "at {} tokens, seed {seed}", seq.len());
                if let Some(m) = got {
                    check_match(&ix, &m, &seq);
                }
            }
            assert!(ix.stats().extended > 300, "the running match carried {} pushes", ix.stats().extended);
        }
    }

    #[test]
    fn what_followed_the_suffix_is_counted() {
        let mut rng = SplitMix64(12);
        let mut ix = index(64, [2, 4, 8, 0]);
        let mut near = LookupIndex::new(LookupConfig { capacity: 64, max_chain: 3, max_match: 24, ..Default::default() }).unwrap();
        let mut seq: Vec<TokenId> = vec![];
        assert_eq!(ix.followed_by(0, 2), (0, 0), "nothing pushed");
        for _ in 0..1500 {
            seq.push(rng.below(4) as TokenId);
            ix.push(seq[seq.len() - 1]);
            near.push(seq[seq.len() - 1]);
            // By comparing every token and every pair the ring still holds, the most recent first.
            let (e, floor) = (seq.len() - 1, seq.len().saturating_sub(64));
            let after = |order: usize| -> Vec<TokenId> {
                (floor + order - 1..e).rev().filter(|&p| (0..order).all(|k| seq[p - k] == seq[e - k])).map(|p| seq[p + 1]).collect()
            };
            let (one, two) = (after(1), if e > 0 { after(2) } else { vec![] });
            let count = |of: &[TokenId], t| (of.iter().filter(|&&a| a == t).count() as u32, of.len() as u32);
            let at = seq.len();
            for t in 0..4 {
                assert_eq!(ix.followed_by(t, 2), count(&two, t), "at {at} tokens");
                assert_eq!(ix.followed_by(t, 1), count(&two, t), "single tokens are not indexed, at {at} tokens");
                // The 3 most recent: of the pair behind a match of any length but one.
                assert_eq!(near.followed_by(t, 9), count(&two[..two.len().min(3)], t), "at {at} tokens");
                assert_eq!(near.followed_by(t, 1), count(&one[..one.len().min(3)], t), "at {at} tokens");
            }
        }
    }

    #[test]
    fn a_running_match_costs_no_search() {
        let mut ix = index(1024, [2, 4, 8, 0]);
        let doc: Vec<TokenId> = (0..300).map(|i| 1000 + (i * 7919 % 4093)).collect();
        ix.extend(&doc);
        ix.extend(&[5, 6, 7]);
        // The answer quotes the document from token 100 on.
        ix.extend(&doc[100..104]);
        let first = ix.longest_match().unwrap();
        assert_eq!((first.source, first.len), (104, 4));
        let searches = ix.stats().searches;
        for (k, &t) in doc[104..250].iter().enumerate() {
            let mut next = [(0, 0.0); 3];
            assert_eq!(ix.draft(&mut next), 3);
            assert_eq!(next[0].0, t, "the draft is the next token of the quote");
            ix.push(t);
            let m = ix.longest_match().unwrap();
            assert_eq!((m.source as usize, m.len as usize), (105 + k, (5 + k).min(24)));
        }
        assert_eq!(ix.stats().searches, searches, "146 tokens copied without one search");
        // A token the quote did not have ends the run.
        ix.push(9);
        assert!(ix.longest_match().is_none());
        assert_eq!(ix.stats().searches, searches + 1);
    }

    #[test]
    fn an_overlapping_copy_repeats_with_its_period() {
        let mut ix = index(64, [2, 4, 0, 0]);
        ix.extend(&[1, 2, 3, 1, 2, 3, 1, 2]);
        let m = ix.longest_match().unwrap();
        assert_eq!((m.source, m.len, m.distance), (5, 5, 3));
        let mut out = [0; 7];
        assert_eq!(ix.continuation(&m, &mut out), 7);
        assert_eq!(out, [3, 1, 2, 3, 1, 2, 3]);
        // A run of one token.
        let mut ix = index(64, [2, 0, 0, 0]);
        ix.extend(&[7, 7, 7]);
        let m = ix.longest_match().unwrap();
        assert_eq!((m.source, m.len, m.distance), (2, 2, 1));
        assert_eq!(ix.continuation(&m, &mut out), 7);
        assert_eq!(out, [7; 7]);
    }

    #[test]
    fn a_prediction_is_what_comes_next() {
        let mut rng = SplitMix64(31);
        let mut text = |n: usize| -> Vec<TokenId> { (0..n).map(|_| rng.below(6) as TokenId).collect() };
        for capacity in [16, 64, 4096] {
            for told in [1, 2, 3, 15, 16, 17, 200] {
                for len in [1, 2, 7, 8, 9, 31, 32, 33, 500] {
                    let at = format!("a ring of {capacity}, {told} tokens, {len} predicted");
                    let (prompt, prediction) = (text(told), text(len));
                    let mut ix = index(capacity, [1, 2, 4, 0]);
                    ix.extend(&prompt);
                    let (end, kept, again) = (told as u64, len.min(capacity / 2), told.min(16).min(capacity / 4));
                    assert_eq!(ix.predict(&prediction), end..end + kept as u64, "{at}");
                    // The match is the end of the prompt, although six tokens are followed by others elsewhere.
                    let seq = [&prompt, &prediction[..kept], &prompt[told - again..]].concat();
                    let m = ix.longest_match().unwrap();
                    assert!(m.source == end && m.len as usize >= again && m.distance as usize == kept + again, "{at}: {m:?}");
                    assert_eq!(ix.len() as usize, seq.len(), "{at}");
                    check_match(&ix, &m, &seq);
                    // While the sequence goes on as predicted, the ring holds what is next. Where the match has room to
                    // grow, that is what it says, without a search.
                    let (roomy, searches) = (kept + again + 24 <= capacity, ix.stats().searches);
                    for (i, &t) in prediction[..kept].iter().enumerate() {
                        assert_eq!(ix.token(end + i as u64), Some(t), "{at}: token {i}");
                        assert!(!roomy || ix.longest_match().unwrap().source == end + i as u64, "{at}: token {i}");
                        ix.push(t);
                    }
                    assert!(!roomy || ix.stats().searches == searches, "{at}");
                }
            }
        }
    }

    #[test]
    fn behind_a_prediction_the_index_is_one_of_these_tokens() {
        let mut rng = SplitMix64(32);
        let mut text = |n: usize| -> Vec<TokenId> { (0..n).map(|_| rng.below(5) as TokenId).collect() };
        for told in [5, 40, 300] {
            let (prompt, prediction, answer) = (text(told), text(90), text(400));
            let (mut ix, mut plain) = (index(256, [1, 2, 4, 0]), index(256, [1, 2, 4, 0]));
            ix.extend(&prompt);
            ix.predict(&prediction);
            plain.extend(&[&prompt, &prediction, &prompt[told - told.min(16)..]].concat());
            // The first token is not the predicted one: from there on the match is looked for like any other.
            for t in [9].into_iter().chain(answer) {
                ix.push(t);
                plain.push(t);
                assert_eq!(ix.longest_match(), plain.longest_match(), "behind {told} tokens");
            }
        }
    }

    #[test]
    fn a_prediction_needs_a_token_to_follow() {
        let mut ix = index(64, [1, 2, 4, 0]);
        assert_eq!(ix.predict(&[1, 2, 3]), 0..0);
        assert!(ix.is_empty() && ix.longest_match().is_none());
        ix.extend(&[7, 8, 7]);
        let m = ix.longest_match();
        assert_eq!((ix.predict(&[]), ix.len(), ix.longest_match()), (3..3, 3, m), "an empty one changes nothing");
        // Another one takes over from the first, and the memory is what it was.
        let bytes = ix.memory_bytes();
        for round in 0..50 {
            let at = ix.predict(&[round, 40, 41]);
            assert_eq!((ix.token(at.start), ix.longest_match().unwrap().source), (Some(round), at.start));
        }
        assert_eq!(ix.memory_bytes(), bytes);
    }

    #[test]
    fn taking_tokens_back_restores_the_index() {
        let mut rng = SplitMix64(9);
        let mut ix = index(128, [2, 4, 8, 0]);
        let mut fresh = index(128, [2, 4, 8, 0]);
        let mut seq: Vec<TokenId> = (0..100).map(|_| rng.below(5) as TokenId).collect();
        ix.extend(&seq);
        for round in 0..200 {
            // Speculate up to 40 tokens ahead, take them back, then really push a few.
            let ahead = rng.below(40) as usize;
            let kept = seq.len();
            for _ in 0..ahead {
                ix.push(rng.below(5) as TokenId);
            }
            ix.truncate(kept as u64).unwrap();
            for _ in 0..rng.below(4) {
                let t = rng.below(5) as TokenId;
                seq.push(t);
                ix.push(t);
            }
            // The same answers as an index that saw only what was kept. Its ring holds what this
            // one's does, minus the slots the speculation overwrote.
            let floor = ix.floor() as usize;
            let want = oracle(&seq, floor, 2, 24);
            assert_eq!(ix.longest_match().map(|m| m.len), want, "round {round}");
            fresh.clear();
            fresh.extend(&seq[floor..]);
            assert_eq!(fresh.longest_match().map(|m| m.len), want, "round {round}");
        }
        assert!(ix.truncate(seq.len() as u64 + 1).is_err());
        assert!(ix.truncate(seq.len() as u64 - 125).is_err(), "deeper than the ring can undo");
        assert!(ix.truncate(ix.floor().saturating_sub(1)).is_err() || ix.floor() == 0);
    }

    /// Tokens that were taken back have overwritten those a ring length before them, and the ones to be taken back
    /// next can have been indexed with these. Undone by what stands there now, they would leave chains behind that
    /// lead back to where they start.
    #[test]
    fn tokens_are_taken_back_again_while_the_ring_knows_how_they_were_indexed() {
        let cfg = LookupConfig { capacity: 32, max_chain: 1_000, max_match: 24, ..Default::default() };
        let (mut ix, mut fresh) = (LookupIndex::new(cfg).unwrap(), LookupIndex::new(cfg).unwrap());
        let mut rng = SplitMix64(10);
        let mut seq: Vec<TokenId> = vec![];
        let (mut again, mut refused) = (0, 0);
        for round in 0..3_000 {
            for _ in 0..rng.below(if round % 4 == 0 { 40 } else { 6 }) {
                seq.push(rng.below(3) as TokenId);
                ix.push(seq[seq.len() - 1]);
            }
            let (kept, before) = (seq.len().saturating_sub(rng.below(30) as usize), ix.floor() as usize);
            match ix.truncate(kept as u64) {
                Ok(()) => seq.truncate(kept),
                Err(_) => refused += 1,
            }
            // The ring was not full, and still held less than all there was.
            again += usize::from(before > 0 && seq.len() < before + 32);
            // The same answers as an index that saw what the ring holds, and nothing else.
            fresh.clear();
            fresh.extend(&seq[ix.floor() as usize..]);
            let followed = |ix: &mut LookupIndex| {
                let mut out = [LookupCandidate { token: 0, len: 0, count: 0, source: 0, conf: 0.0 }; 3];
                let n = ix.candidates(&mut out);
                (out[..n].iter().map(|c| (c.token, c.len, c.count, c.source - ix.floor())).collect::<Vec<_>>(), ix.followed_by(1, 2))
            };
            assert_eq!(followed(&mut ix), followed(&mut fresh), "round {round}, {} tokens from {}", seq.len(), ix.floor());
        }
        assert!(again > 500 && refused > 100 && refused < 1_500, "{again}, {refused}");
        // One token less than the largest order has to stand in front of what is taken back.
        ix.clear();
        ix.extend(&[7; 50]);
        assert!(ix.truncate(30).is_ok() && (ix.floor(), ix.len()) == (18, 30));
        assert!(ix.truncate(20).is_err() && ix.truncate(21).is_ok());
    }

    #[test]
    fn memory_is_fixed_and_old_tokens_are_forgotten() {
        let cfg = LookupConfig::default();
        let mut ix = LookupIndex::new(cfg).unwrap();
        // 4 B × (65,536 tokens + 3 orders × (131,072 heads + 65,536 links)).
        assert_eq!(ix.memory_bytes(), 2_621_440);
        let mut rng = SplitMix64(5);
        let marker: Vec<TokenId> = (0..16).map(|i| 900_000 + i).collect();
        ix.extend(&marker);
        for _ in 0..300_000 {
            ix.push(rng.below(50_000) as TokenId);
        }
        assert_eq!(ix.memory_bytes(), 2_621_440, "four and a half times the ring later");
        assert_eq!((ix.len(), ix.floor()), (300_016, 300_016 - 65_536));
        // The marker left the ring: repeating it matches nothing but itself.
        ix.extend(&marker[..8]);
        assert!(ix.longest_match().is_none());
        assert_eq!(ix.token(0), None);
        ix.extend(&marker[..8]);
        let m = ix.longest_match().unwrap();
        assert_eq!((m.len, m.distance), (8, 8));
        // Sizes scale as documented.
        let small = LookupIndex::new(LookupConfig { capacity: 1000, orders: [3, 0, 0, 0], heads_per_token: 1, ..cfg }).unwrap();
        assert_eq!((small.config().capacity, small.memory_bytes()), (1024, 4 * (1024 + 1024 + 1024)));
    }

    #[test]
    fn positions_wrap_at_two_to_the_32() {
        let mut ix = index(256, [2, 4, 8, 0]);
        let start = (1u64 << 32) - 700;
        ix.seek(start);
        let mut rng = SplitMix64(13);
        let mut seq: Vec<TokenId> = vec![];
        for _ in 0..1500 {
            let t = rng.below(4) as TokenId;
            seq.push(t);
            ix.push(t);
            let floor = seq.len().saturating_sub(256);
            let got = ix.longest_match().map(|m| m.len);
            let want = oracle(&seq, floor, 2, 24);
            // The one position whose stored value is 0 is lost to the chains; nothing else is.
            if got != want {
                assert!(ix.len() > 1 << 32 && ix.len() - (1 << 32) <= 256 + 24, "at {}", ix.len());
                assert!(got.unwrap_or(0) <= want.unwrap());
            }
        }
        assert!(ix.len() > 1 << 32);
    }

    #[test]
    fn continuations_are_ranked_and_their_confidences_are_probabilities() {
        let mut ix = index(256, [2, 4, 0, 0]);
        // "8 9" was followed by 1 three times and by 2 once; "5 6 8 9" by 3.
        ix.extend(&[8, 9, 1, 0, 8, 9, 1, 0, 8, 9, 2, 0, 8, 9, 1, 7, 5, 6, 8, 9, 3, 0, 5, 6, 8, 9]);
        let mut out = [LookupCandidate { token: 0, len: 0, count: 0, source: 0, conf: 0.0 }; 4];
        let n = ix.candidates(&mut out);
        assert_eq!(n, 3);
        assert_eq!(out[..n].iter().map(|c| (c.token, c.len, c.count)).collect::<Vec<_>>(), [(3, 4, 1), (1, 2, 3), (2, 2, 1)]);
        let (r4, r2) = (ix.calibrator().rate(4), ix.calibrator().rate(2));
        assert!((out[0].conf - r4).abs() < 1e-6);
        assert!((out[1].conf - (1.0 - r4) * r2 * 0.75).abs() < 1e-6 && (out[2].conf - (1.0 - r4) * r2 * 0.25).abs() < 1e-6);
        assert!(out[..n].iter().map(|c| c.conf).sum::<f32>() <= 1.0);
        // The same continuations as a tree: three branches under the root, each a chain.
        let mut b = TreeBuilder::new(64);
        b.begin(9);
        let m = ix.propose(&mut b, 3, 4).unwrap();
        assert_eq!((m.len, m.source), (4, 20));
        let mut t = DraftTree::new(9);
        assert_eq!(b.build_dynamic(9, 0.0, &mut t), 9);
        t.validate().unwrap();
        assert_eq!(t.children(0).map(|r| t.token(r)).collect::<Vec<_>>(), [3, 1, 2]);
        assert_eq!(&t.tokens()[1..4], &[3, 0, 5], "what followed the longest match");
        // One branch is the chain of the longest match.
        let mut b = TreeBuilder::new(64);
        b.begin(9);
        ix.propose(&mut b, 5, 1).unwrap();
        assert_eq!(b.build_chain(8, &mut t), 5);
        assert_eq!(t.tokens(), &[9, 3, 0, 5, 6, 8]);
        // Nothing to propose after a suffix that never occurred.
        ix.extend(&[77, 78]);
        let mut b = TreeBuilder::new(64);
        b.begin(78);
        assert!(ix.propose(&mut b, 5, 1).is_none() && ix.propose(&mut b, 5, 3).is_none());
        assert_eq!(b.candidates(), 0);
    }

    #[test]
    fn the_best_continuations_do_not_depend_on_the_room_for_them() {
        let blank = LookupCandidate { token: 0, len: 0, count: 0, source: 0, conf: 0.0 };
        let mut ix = index(256, [2, 4, 8, 0]);
        // The suffix "11 … 17" matched seven tokens once, long ago, and four tokens twice since:
        // the chain of order 4 meets the two short matches first.
        ix.extend(&[1, 11, 12, 13, 14, 15, 16, 17, 100]);
        ix.extend(&[2, 14, 15, 16, 17, 200, 3, 14, 15, 16, 17, 300]);
        ix.extend(&[4, 11, 12, 13, 14, 15, 16, 17]);
        let mut wide = [blank; 8];
        assert_eq!(ix.candidates(&mut wide), 3);
        assert_eq!(wide[..3].iter().map(|c| (c.token, c.len, c.source)).collect::<Vec<_>>(), [(100, 7, 8), (300, 4, 20), (200, 4, 14)]);
        let (r7, r4) = (ix.calibrator().rate(7), ix.calibrator().rate(4));
        assert!((wide[0].conf - r7).abs() < 1e-6 && (wide[1].conf - (1.0 - r7) * r4 / 2.0).abs() < 1e-6 && wide[1].conf == wide[2].conf);
        // Less room returns the head of the same list, with the same confidences.
        for room in 1..3 {
            let mut narrow = [blank; 2];
            assert_eq!(ix.candidates(&mut narrow[..room]), room);
            assert_eq!(narrow[..room], wide[..room], "room for {room}");
        }
        // Two branches are the two best, and the feedback is told the length of the longest match.
        let mut b = TreeBuilder::new(64);
        b.begin(17);
        let m = ix.propose(&mut b, 3, 2).unwrap();
        assert_eq!(m, LookupMatch { source: 8, len: 7, distance: 21 });
        let mut t = DraftTree::new(9);
        assert_eq!(b.build_dynamic(9, 0.0, &mut t), 6);
        assert_eq!(t.children(0).map(|r| t.token(r)).collect::<Vec<_>>(), [100, 300]);
        assert_eq!(ix.longest_match(), Some(m), "the chain drafter agrees");
    }

    #[test]
    fn more_continuations_than_the_scratch_holds_keep_the_best() {
        let blank = LookupCandidate { token: 0, len: 0, count: 0, source: 0, conf: 0.0 };
        let mut ix = index(1024, [2, 4, 0, 0]);
        // "7 8" was followed by 100 different tokens, and before all of them "6 7 8" by 888: the
        // walk meets the three-token match last, when the scratch is full.
        ix.extend(&[1, 6, 7, 8, 888]);
        for i in 0..100 {
            ix.extend(&[3000 + i, 7, 8, 2000 + i]);
        }
        ix.extend(&[5, 6, 7, 8]);
        let mut out = [blank; 100];
        assert_eq!(ix.candidates(&mut out), MAX_CANDIDATES);
        assert_eq!((out[0].token, out[0].len, out[0].conf), (888, 3, ix.calibrator().rate(3)));
        // Then the most recent of the two-token matches, each with an equal share of what is left.
        assert!(out[1..MAX_CANDIDATES].iter().enumerate().all(|(i, c)| (c.token, c.len, c.count) == (2099 - i as TokenId, 2, 1)));
        let share = (1.0 - ix.calibrator().rate(3)) * ix.calibrator().rate(2) / (MAX_CANDIDATES - 1) as f32;
        assert!(out[1..MAX_CANDIDATES].iter().all(|c| (c.conf - share).abs() < 1e-7));
        assert!(out[..MAX_CANDIDATES].iter().map(|c| c.conf).sum::<f32>() <= 1.0);
        let mut four = [blank; 4];
        assert_eq!(ix.candidates(&mut four), 4);
        assert_eq!(four, out[..4]);
    }

    #[test]
    fn the_calibrator_learns_the_acceptance_of_each_match_length() {
        let mut ix = index(64, [2, 0, 0, 0]);
        let prior = ix.calibrator().rate(2);
        assert_eq!(prior, 0.30);
        // 400 two-token matches verified, 90 % accepted.
        for i in 0..400 {
            ix.observe_chain(2, (i % 10 != 0) as usize, i % 10 == 0);
        }
        assert_eq!(ix.calibrator().observed(len_bucket(2)), (360, 400));
        assert!((ix.calibrator().rate(2) - 0.888).abs() < 2e-3, "{}", ix.calibrator().rate(2));
        // A chain of three accepted drafts and a rejected fourth from a 7-token match.
        ix.observe_chain(7, 3, true);
        assert_eq!((ix.calibrator().observed(len_bucket(7)), ix.calibrator().observed(len_bucket(9))), ((2, 2), (1, 2)));
        assert_eq!((0..40).map(len_bucket).max(), Some(LEN_BUCKETS - 1));
        // The calibration survives a new sequence.
        ix.clear();
        assert!(ix.calibrator().rate(2) > 0.88 && ix.is_empty());
    }

    #[test]
    fn configurations_out_of_range_are_refused() {
        let ok = LookupConfig::default();
        assert!(LookupIndex::new(ok).is_ok());
        for bad in [
            LookupConfig { capacity: 8, ..ok },
            LookupConfig { orders: [0; 4], ..ok },
            LookupConfig { orders: [4, 2, 0, 0], ..ok },
            LookupConfig { orders: [2, 40, 0, 0], ..ok },
            LookupConfig { capacity: 16, orders: [2, 12, 0, 0], ..ok },
            LookupConfig { heads_per_token: 3, ..ok },
            LookupConfig { max_chain: 0, ..ok },
            LookupConfig { max_match: 3, ..ok },
        ] {
            assert!(matches!(LookupIndex::new(bad), Err(SpecError::Config(_))), "{bad:?}");
        }
    }

    /// A match is of the sequence it was found in. Of one that was cut since, it copies what is left.
    #[test]
    fn a_match_from_before_a_truncation_copies_nothing_that_was_taken_back() {
        let mut ix = index(64, [1, 2, 4, 0]);
        ix.extend(&[1, 2, 3, 4, 5, 1, 2]);
        let m = ix.longest_match().unwrap();
        assert_eq!((m.source, m.len, m.distance), (2, 2, 5));
        let (mut copy, mut chain) = ([9; 5], [(9, 9.0); 5]);
        for (len, want) in [(7, &[3, 4, 5, 1, 2][..]), (4, &[3, 4, 3, 4, 3]), (3, &[3; 5]), (2, &[])] {
            ix.truncate(len).unwrap();
            assert_eq!((ix.continuation(&m, &mut copy), ix.chain(&m, &mut chain)), (want.len(), want.len()), "{len} tokens left");
            assert!(copy.starts_with(want) && chain.map(|c| c.0).starts_with(want), "{len} tokens left: {copy:?}");
        }
    }
}
