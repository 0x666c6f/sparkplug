//! The masks of a step of an engine, made while the device is busy with it.
//!
//! A step runs a window of rows for each of several streams. What may follow at a row depends on
//! the drafts before it and not on the logits, and the drafts are known when the step is launched.
//! So the masks are made between launching a step and waiting for it, and take no time that the
//! step does not take anyway:
//!
//! ```text
//! device            |--------------- the step ---------------|
//! host       launch | masks |            waits               | logits, a token per row, commit
//! ```
//!
//! One thread is enough: for sixteen streams with two drafts it takes a quarter of a millisecond of a step of a
//! hundred, and with the hardest schemas fifteen (docs/V2_GRAMMAR_CONSTRAINED.md §5.3).
use crate::spec::SpecGrammarSession;
use crate::vocab::{Allowed, VocabMaskIndex};
use std::fmt::Debug;
use std::time::{Duration, Instant};

/// Streams of a step at most.
pub const MAX_STREAMS: usize = 16;

/// What follows a text and knows which tokens may come next: a [`SpecGrammarSession`] for a JSON
/// text, or an [`AnswerSession`](crate::AnswerSession) for a whole answer.
pub trait Follower: Debug {
    /// The mask for the token after some drafts, or none if there is no such token.
    fn mask_after(&mut self, drafts: &[u32], mask: &mut [u64]) -> Option<Allowed>;

    /// Tells this place of this text from every other: what is known of one is good as long as this is
    /// the same.
    fn place(&self) -> (u64, u64);
}

impl Follower for SpecGrammarSession {
    fn mask_after(&mut self, drafts: &[u32], mask: &mut [u64]) -> Option<Allowed> {
        SpecGrammarSession::mask_after(self, drafts, mask)
    }

    fn place(&self) -> (u64, u64) {
        SpecGrammarSession::place(self)
    }
}

/// One stream of a step: the text it writes, and the drafts that the step tries.
#[derive(Debug)]
pub struct StepWindow<'a> {
    /// Which of the streams it is: a number less than what [`StepMasks`] were made for.
    pub stream: usize,
    pub session: &'a mut dyn Follower,
    pub drafts: &'a [u32],
}

/// The masks for all rows of all streams of a step.
///
/// They are made ahead with [`prepare`](Self::prepare) and looked up with [`row`](Self::row). What a
/// row gets does not depend on what was prepared, and neither on a step before: a mask that is not
/// there, or is of another place in the text, is made when it is asked for.
#[derive(Debug)]
pub struct StepMasks {
    words: usize,
    rows: usize,
    /// A mask for every row of the first stream, then of the second, and so on.
    masks: Vec<u64>,
    streams: Vec<Prepared>,
    late: u64,
}

/// Which masks of a stream are made, and for what.
#[derive(Debug, Clone)]
struct Prepared {
    place: (u64, u64),
    drafts: Vec<u32>,
    /// Of the first rows, as many as are made: what the mask says in short, or that there is no
    /// such row.
    made: Vec<Option<Allowed>>,
}

impl StepMasks {
    /// Room for steps of so many streams, with windows of up to so many rows each. A window has a
    /// row more than drafts.
    ///
    /// # Panics
    /// If there are more than [`MAX_STREAMS`] streams.
    pub fn new(index: &VocabMaskIndex, streams: usize, rows: usize) -> StepMasks {
        assert!(streams <= MAX_STREAMS, "{streams} streams");
        let prepared = |_| Prepared { place: (u64::MAX, 0), drafts: Vec::with_capacity(rows), made: Vec::with_capacity(rows) };
        let words = index.words();
        StepMasks { words, rows, masks: vec![0; streams * rows * words], streams: (0..streams).map(prepared).collect(), late: 0 }
    }

    /// Makes the masks of a step, for at most about as long as the budget says: the time that the
    /// step is expected to take. Returns whether all are made.
    ///
    /// A row is of use only if all drafts before it are accepted. So the first row of every stream
    /// comes first, then the second of each. What is left when the time is up waits until it is
    /// asked for, and most of it never is.
    ///
    /// # Panics
    /// If a stream comes twice or has too many drafts.
    pub fn prepare<'a>(&mut self, windows: impl IntoIterator<Item = StepWindow<'a>>, budget: Duration) -> bool {
        let start = Instant::now();
        let mut sessions = [const { None }; MAX_STREAMS];
        for StepWindow { stream, session, drafts } in windows {
            assert!(drafts.len() < self.rows, "{} drafts", drafts.len());
            self.streams[stream].begin(session, drafts);
            assert!(sessions[stream].replace(session).is_none(), "a stream comes once");
        }
        for row in 0..self.rows {
            for (stream, session) in sessions.iter_mut().enumerate() {
                let Some(session) = session else { continue };
                let Prepared { drafts, made, .. } = &mut self.streams[stream];
                if made.len() > drafts.len() {
                    continue;
                }
                if start.elapsed() >= budget {
                    return false;
                }
                let mask = &mut self.masks[(stream * self.rows + row) * self.words..][..self.words];
                made.push(session.mask_after(&drafts[..row], mask));
            }
        }
        true
    }

    /// The mask for the token of a stream after some drafts: the row of the step with that many
    /// drafts before it. There is none if the drafts do not follow the grammar or if one of them
    /// ends the text, and then no token of this row or a later one is needed.
    ///
    /// # Panics
    /// If there is no such stream, or if there are too many drafts.
    pub fn row(&mut self, stream: usize, session: &mut dyn Follower, drafts: &[u32]) -> Option<(&[u64], Allowed)> {
        let row = drafts.len();
        assert!(row < self.rows, "{row} drafts");
        let prepared = &mut self.streams[stream];
        let mask = &mut self.masks[(stream * self.rows + row) * self.words..][..self.words];
        if prepared.place != session.place() || prepared.drafts.get(..row) != Some(drafts) {
            prepared.begin(session, drafts);
        }
        let allowed = match prepared.made.get(row) {
            Some(made) => *made,
            None => {
                self.late += 1;
                session.mask_after(drafts, mask)
            }
        };
        Some((mask, allowed?))
    }

    /// How many masks were made when a row was asked for, since the beginning. Those are the ones
    /// that a step had to wait for.
    pub fn late(&self) -> u64 {
        self.late
    }
}

impl Prepared {
    fn begin(&mut self, session: &dyn Follower, drafts: &[u32]) {
        self.place = session.place();
        self.drafts.clear();
        self.drafts.extend_from_slice(drafts);
        self.made.clear();
    }
}
