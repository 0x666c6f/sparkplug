//! The long pauses of the streams, as [`sparkplug_core::telemetry::Pauses`] finds them in the spans: the worst of each request, and
//! what all of them lost in the last minute; and how unequal the streams were.
use std::collections::{BTreeMap, HashMap, VecDeque};

use sparkplug_core::telemetry::{Fairness, Pause, PauseCause};

use crate::rates::SECOND;
use crate::schema::{PauseSplit, StreamPause, StreamsDist};

/// Pauses that a request shows.
const WORST: usize = 5;
/// The time of a split, and the pauses that it can have: of more, the last ones.
const WINDOW_S: u64 = 60;
const KEPT: usize = 4096;

fn ms(us: u64) -> f64 {
    us as f64 / 1000.0
}

fn by_name(by: &[u64; PauseCause::COUNT]) -> BTreeMap<String, f64> {
    PauseCause::ALL.iter().zip(by).filter(|(_, us)| **us > 0).map(|(c, us)| (c.name().to_string(), ms(*us))).collect()
}

/// The worst pauses of the requests that have a row.
#[derive(Default)]
pub(crate) struct Worst(HashMap<u64, Vec<Pause>>);

impl Worst {
    pub fn take(&mut self, p: &Pause) {
        let worst = self.0.entry(p.request).or_default();
        let at = worst.partition_point(|x| x.gap_us >= p.gap_us);
        worst.insert(at, *p);
        worst.truncate(WORST);
    }

    pub fn show(&self, request: u64, submitted: u64) -> Vec<StreamPause> {
        let show = |p: &Pause| StreamPause {
            at_ms: ms(p.end_us.saturating_sub(p.gap_us).saturating_sub(submitted)),
            ms: ms(p.gap_us),
            cause: p.cause().name().into(),
            lost_ms: by_name(&p.by),
            rows: p.rows.min(u32::MAX as u64) as u32,
            streams: p.streams as u32,
        };
        self.0.get(&request).map_or(vec![], |worst| worst.iter().map(show).collect())
    }

    /// Forgets the requests that are over, or that never had a row.
    pub fn keep(&mut self, open: impl Fn(u64) -> bool) {
        self.0.retain(|id, _| open(*id));
    }

    pub fn forget(&mut self, request: u64) {
        self.0.remove(&request);
    }
}

/// The pauses of the last minute.
#[derive(Default)]
pub(crate) struct Lately(VecDeque<Pause>);

impl Lately {
    pub fn take(&mut self, p: &Pause) {
        if self.0.len() == KEPT {
            self.0.pop_front();
        }
        self.0.push_back(*p);
    }

    /// Of streams that wrote for `written` µs in the last minute; `None` if none did.
    pub fn split(&mut self, now: u64, written: u64) -> Option<PauseSplit> {
        while self.0.front().is_some_and(|p| p.end_us + WINDOW_S * SECOND <= now) {
            self.0.pop_front();
        }
        let mut lost = [0; PauseCause::COUNT];
        self.0.iter().for_each(|p| lost.iter_mut().zip(p.by).for_each(|(sum, us)| *sum += us));
        (written > 0).then(|| PauseSplit { n: self.0.len() as u32, lost_ms: by_name(&lost), written_ms: ms(written), window_s: WINDOW_S as u32 })
    }
}

/// How the streams that wrote together compare, over the windows that ended in the last minute.
#[derive(Default)]
pub(crate) struct Together(VecDeque<Fairness>);

impl Together {
    pub fn take(&mut self, f: Fairness) {
        self.0.push_back(f);
    }

    /// Adds the lowest ratio of each number of streams to `rows`.
    pub fn show(&mut self, now: u64, rows: &mut [StreamsDist]) {
        while self.0.front().is_some_and(|f| f.end_us + WINDOW_S * SECOND <= now) {
            self.0.pop_front();
        }
        for row in rows {
            row.fairness = self.0.iter().filter(|f| f.streams as u32 == row.streams).map(|f| f.ratio).reduce(f64::min);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pause(request: u64, end_us: u64, parts: &[(PauseCause, u64)]) -> Pause {
        let mut by = [0; PauseCause::COUNT];
        parts.iter().for_each(|(c, us)| by[*c as usize] = *us);
        Pause { request, end_us, gap_us: by.iter().sum::<u64>() + 20_000, by, rows: 4096, streams: 2 }
    }

    #[test]
    fn a_request_shows_its_five_longest_pauses() {
        let mut w = Worst::default();
        for i in [3, 1, 7, 5, 2, 6, 4] {
            w.take(&pause(9, 1_000_000 * i, &[(PauseCause::Prompt, 100_000 * i), (PauseCause::Slot, 1_000)]));
        }
        w.take(&pause(8, 5_000_000, &[(PauseCause::Client, 9_000_000)]));
        let shown = w.show(9, 500_000);
        assert_eq!(shown.iter().map(|p| p.ms).collect::<Vec<_>>(), [721.0, 621.0, 521.0, 421.0, 321.0]);
        let p = &shown[0];
        assert_eq!((p.at_ms, p.cause.as_str(), p.rows, p.streams), (7_000.0 - 721.0 - 500.0, "prompt", 4096, 2));
        assert_eq!(p.lost_ms, BTreeMap::from([("prompt".into(), 700.0), ("slot".into(), 1.0)]));
        w.keep(|id| id == 8);
        assert_eq!((w.show(9, 0).len(), w.show(8, 0).len()), (0, 1));
        w.forget(8);
        assert!(w.0.is_empty());
    }

    #[test]
    fn the_lowest_ratio_of_the_minute_stands_at_its_number_of_streams() {
        let mut t = Together::default();
        for (s, streams, ratio) in [(10, 4, 0.2), (30, 4, 0.7), (40, 2, 0.9), (50, 4, 0.8)] {
            t.take(Fairness { end_us: s * SECOND, streams, ratio });
        }
        let row = |streams| StreamsDist { streams, us: Default::default(), tokens_per_piece: 1.0, fairness: None };
        let mut rows = [row(1), row(2), row(4)];
        let mut at = |s: u64| {
            t.show(s * SECOND, &mut rows);
            rows.each_ref().map(|r| r.fairness)
        };
        assert_eq!(at(69), [None, Some(0.9), Some(0.2)]);
        assert_eq!(at(70), [None, Some(0.9), Some(0.7)]);
        assert_eq!(at(110), [None, None, None]);
    }

    #[test]
    fn the_last_minute_is_added_up_by_cause() {
        let mut l = Lately::default();
        l.take(&pause(1, SECOND, &[(PauseCause::Graph, 700_000)]));
        l.take(&pause(1, 30 * SECOND, &[(PauseCause::Prompt, 300_000)]));
        l.take(&pause(2, 30 * SECOND, &[(PauseCause::Prompt, 300_000), (PauseCause::Unknown, 500)]));
        let lost = |s: Option<PauseSplit>| s.map(|s| (s.n, s.lost_ms, s.written_ms));
        let of = |v: &[(&str, f64)]| v.iter().map(|(c, ms)| (c.to_string(), *ms)).collect::<BTreeMap<_, _>>();
        assert_eq!(lost(l.split(60 * SECOND, 5_000_000)), Some((3, of(&[("graph", 700.0), ("prompt", 600.0), ("unknown", 0.5)]), 5_000.0)));
        assert_eq!(lost(l.split(61 * SECOND, 5_000_000)), Some((2, of(&[("prompt", 600.0), ("unknown", 0.5)]), 5_000.0)));
        assert_eq!(lost(l.split(90 * SECOND, 1_000)), Some((0, of(&[]), 1.0)), "streams that wrote without a pause");
        assert_eq!(l.split(91 * SECOND, 0), None);
    }
}
