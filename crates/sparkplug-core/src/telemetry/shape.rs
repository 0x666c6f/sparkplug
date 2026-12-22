//! Step time and draft outcomes by what a step ran (ADR-007): how many slots decoded in its tick,
//! how many drafts its window held and who proposed them. The unlabelled step series mix every
//! shape, so a change of load moves them as much as a slower kernel does.
//!
//! The table has a cell for every shape the kernels run, allocated once: the engine thread only
//! adds to atomics. A scrape shows the shapes that ran.
use std::fmt::Write as _;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use super::hist::{HistSnapshot, Histogram, STEP_BUCKETS_US};
use super::ring::StepShapeWord;
use super::{histogram_header, render_hist, MTP_POSITIONS};
use crate::backend::SPK_MAX_BATCH;

/// Who proposed the drafts a decode step verified.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Hash)]
#[repr(u8)]
pub enum DraftSource {
    /// Nobody: the request had no draft in its window.
    #[default]
    None = 0,
    /// The MTP drafter, on the device.
    Mtp = 1,
    /// The host's lookup drafter, from the text of the request.
    Lookup = 2,
    /// The constraint on the request's output, where it leaves one token to choose.
    Forced = 3,
    /// The host's lookup drafter, from what the client said the answer would be (`GenerateRequest::prediction`).
    Prediction = 4,
}

impl DraftSource {
    pub const ALL: [DraftSource; 5] = [DraftSource::None, DraftSource::Mtp, DraftSource::Lookup, DraftSource::Forced, DraftSource::Prediction];

    pub fn name(self) -> &'static str {
        match self {
            DraftSource::None => "none",
            DraftSource::Mtp => "mtp",
            DraftSource::Lookup => "lookup",
            DraftSource::Forced => "forced",
            DraftSource::Prediction => "prediction",
        }
    }

    pub(super) fn from_code(c: u64) -> DraftSource {
        DraftSource::ALL.get(c as usize).copied().unwrap_or_default()
    }
}

/// What the decode steps of one shape measured.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShapeSteps {
    /// Slots that decoded in the step's tick.
    pub streams: usize,
    /// Drafts the program's window held, which is the K the step's time belongs to. A request
    /// with fewer drafts of its own takes its step in the same window.
    pub k: usize,
    pub source: DraftSource,
    /// Step times, µs.
    pub time: HistSnapshot,
    /// Draft tokens verified and accepted, by position in the window.
    pub drafted: [u64; MTP_POSITIONS],
    pub accepted: [u64; MTP_POSITIONS],
}

#[derive(Debug)]
struct Cell {
    time: Histogram,
    drafted: [AtomicU64; MTP_POSITIONS],
    accepted: [AtomicU64; MTP_POSITIONS],
}

const STREAMS: usize = SPK_MAX_BATCH as usize;
const WINDOWS: usize = MTP_POSITIONS + 1;
const SOURCES: usize = DraftSource::ALL.len();

#[derive(Debug)]
pub(super) struct ShapeTable {
    /// By streams, K and source; empty when telemetry is off.
    cells: Box<[Cell]>,
}

impl ShapeTable {
    pub(super) fn new(enabled: bool) -> ShapeTable {
        let n = if enabled { STREAMS * WINDOWS * SOURCES } else { 0 };
        let cell = |_| Cell { time: Histogram::new(STEP_BUCKETS_US), drafted: Default::default(), accepted: Default::default() };
        ShapeTable { cells: (0..n).map(cell).collect() }
    }

    /// One decode step of one slot; `shape.k` drafts of `source`, in a window of `shape.rows`.
    pub(super) fn observe(&self, source: DraftSource, shape: StepShapeWord, us: u64) {
        let streams = (shape.batch as usize).clamp(1, STREAMS);
        let k = (shape.rows as usize).clamp(1, WINDOWS) - 1;
        let Some(cell) = self.cells.get(((streams - 1) * WINDOWS + k) * SOURCES + source as usize) else { return };
        cell.time.observe(us);
        for p in 0..(shape.k as usize).min(MTP_POSITIONS) {
            cell.drafted[p].fetch_add(1, Relaxed);
            cell.accepted[p].fetch_add((shape.n_acc as usize > p) as u64, Relaxed);
        }
    }

    /// The shapes that ran, by streams, K and source.
    pub(super) fn steps(&self) -> Vec<ShapeSteps> {
        let load = |a: &[AtomicU64; MTP_POSITIONS]| std::array::from_fn(|p| a[p].load(Relaxed));
        let mut out = Vec::new();
        for (i, c) in self.cells.iter().enumerate() {
            let time = c.time.snapshot();
            if time.count > 0 {
                let (streams, k, source) = (i / (WINDOWS * SOURCES) + 1, i / SOURCES % WINDOWS, DraftSource::ALL[i % SOURCES]);
                out.push(ShapeSteps { streams, k, source, time, drafted: load(&c.drafted), accepted: load(&c.accepted) });
            }
        }
        out
    }

    pub(super) fn render(&self, out: &mut String) {
        let steps = self.steps();
        let labels = |s: &ShapeSteps| format!("streams=\"{}\",k=\"{}\",source=\"{}\"", s.streams, s.k, s.source.name());
        let name = "decode_step_by_shape_seconds";
        histogram_header(out, name, "One decode step of one slot, by decoding slots in its tick, drafts in its window and who proposed them.");
        for s in &steps {
            render_hist(out, name, &labels(s), &s.time, true);
        }
        let mut drafts = |name: &str, help: &str, counts: fn(&ShapeSteps) -> &[u64; MTP_POSITIONS]| {
            let _ = writeln!(out, "# HELP sparkplug_{name} {help}\n# TYPE sparkplug_{name} counter");
            for s in steps.iter().filter(|s| s.source != DraftSource::None) {
                for (p, n) in counts(s).iter().enumerate().take(s.k) {
                    let _ = writeln!(out, "sparkplug_{name}{{{},position=\"{p}\"}} {n}", labels(s));
                }
            }
        };
        drafts("draft_tokens_total", "Draft tokens verified, by step shape and draft position.", |s| &s.drafted);
        drafts("draft_tokens_accepted_total", "Draft tokens accepted, by step shape and draft position.", |s| &s.accepted);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::SpkStepCtl;

    fn shape(batch: u8, rows: u8, k: u8, n_acc: u8) -> StepShapeWord {
        StepShapeWord { batch, graph_batch: batch, k, rows, n_emit: 1 + n_acc, n_acc }
    }

    #[test]
    fn a_window_holds_as_many_drafts_as_positions_are_counted() {
        assert_eq!(MTP_POSITIONS + 1, SpkStepCtl::default().window_ids.len());
    }

    #[test]
    fn steps_are_kept_apart_by_streams_window_and_source() {
        let t = ShapeTable::new(true);
        assert!(t.steps().is_empty(), "a shape that never ran is not shown");
        t.observe(DraftSource::Mtp, shape(1, 3, 2, 1), 18_450);
        t.observe(DraftSource::Mtp, shape(1, 3, 2, 2), 18_500);
        t.observe(DraftSource::Lookup, shape(1, 8, 7, 7), 28_000);
        // Two slots in one program of three rows each, one of them without drafts.
        t.observe(DraftSource::Mtp, shape(2, 3, 2, 0), 24_000);
        t.observe(DraftSource::None, shape(2, 3, 0, 0), 24_000);
        t.observe(DraftSource::None, shape(16, 1, 0, 0), 58_600);
        let s = t.steps();
        let key = |s: &ShapeSteps| (s.streams, s.k, s.source, s.time.count);
        use DraftSource::*;
        assert_eq!(s.iter().map(key).collect::<Vec<_>>(), [(1, 2, Mtp, 2), (1, 7, Lookup, 1), (2, 2, None, 1), (2, 2, Mtp, 1), (16, 0, None, 1)]);
        assert_eq!((s[0].drafted, s[0].accepted), ([2, 2, 0, 0, 0, 0, 0], [2, 1, 0, 0, 0, 0, 0]));
        assert_eq!((s[1].drafted, s[1].accepted), ([1; 7], [1; 7]), "seven positions");
        assert_eq!((s[2].drafted, s[2].accepted), ([0; 7], [0; 7]));
        assert_eq!((s[3].drafted, s[3].accepted), ([1, 1, 0, 0, 0, 0, 0], [0; 7]));
        assert_eq!(s[0].time.sum, 36_950);
    }

    #[test]
    fn a_draft_beyond_the_requests_own_is_not_counted() {
        let t = ShapeTable::new(true);
        // One draft of its own in a window of three rows: position 1 was not proposed.
        t.observe(DraftSource::Mtp, shape(2, 3, 1, 1), 24_000);
        let s = t.steps();
        assert_eq!((s[0].k, s[0].drafted, s[0].accepted), (2, [1, 0, 0, 0, 0, 0, 0], [1, 0, 0, 0, 0, 0, 0]));
    }

    #[test]
    fn the_page_shows_time_and_drafts_of_the_shapes_that_ran() {
        let t = ShapeTable::new(true);
        t.observe(DraftSource::Mtp, shape(4, 3, 2, 1), 35_900);
        t.observe(DraftSource::None, shape(8, 1, 0, 0), 58_600);
        let mut s = String::new();
        t.render(&mut s);
        for line in [
            "# TYPE sparkplug_decode_step_by_shape_seconds histogram",
            "sparkplug_decode_step_by_shape_seconds_bucket{streams=\"4\",k=\"2\",source=\"mtp\",le=\"0.035\"} 0",
            "sparkplug_decode_step_by_shape_seconds_bucket{streams=\"4\",k=\"2\",source=\"mtp\",le=\"0.036\"} 1",
            "sparkplug_decode_step_by_shape_seconds_sum{streams=\"8\",k=\"0\",source=\"none\"} 0.0586",
            "sparkplug_decode_step_by_shape_seconds_count{streams=\"8\",k=\"0\",source=\"none\"} 1",
            "# TYPE sparkplug_draft_tokens_total counter",
            "sparkplug_draft_tokens_total{streams=\"4\",k=\"2\",source=\"mtp\",position=\"1\"} 1",
            "sparkplug_draft_tokens_accepted_total{streams=\"4\",k=\"2\",source=\"mtp\",position=\"0\"} 1",
            "sparkplug_draft_tokens_accepted_total{streams=\"4\",k=\"2\",source=\"mtp\",position=\"1\"} 0",
        ] {
            assert!(s.lines().any(|l| l == line), "missing {line:?} in\n{s}");
        }
        assert_eq!(s.matches("draft_tokens_total{").count(), 2, "the window's two positions, and none for a step without drafts");
    }

    #[test]
    fn a_table_that_is_off_takes_no_memory_and_no_steps() {
        let t = ShapeTable::new(false);
        t.observe(DraftSource::Mtp, shape(1, 3, 2, 1), 18_450);
        assert!(t.steps().is_empty() && t.cells.is_empty());
    }
}
