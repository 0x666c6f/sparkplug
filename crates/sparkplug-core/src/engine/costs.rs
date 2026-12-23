//! What a step program takes, as data (ADR-003): the times that the K of a program goes by.
//!
//! A program is known by its shape: the slots in it, the rows of their windows, and what the drafter does
//! behind them. [`StepCosts`] has a time for every shape. `tools/step_sim --json` writes such a table for
//! the kernels of a build, and [`StepCosts::of`] takes it from whoever read the file. Without one the engine
//! goes by the table below; [`CostLine`] makes one out of six numbers.
//!
//! These are programs whose tokens K14 draws. What it adds if the host draws them is in [`HostCosts`].
//!
//! Only what the times are in proportion to each other decides a K. A machine that is slower by the same
//! factor everywhere picks the same one.
use std::sync::LazyLock;

use super::batch::MAX_CONCURRENCY;
use super::k::MAX_DRAFTS;
use crate::arch::Drafter;
#[cfg(test)]
use crate::backend::{SPK_MAX_ENTRIES, SPK_STEP_ROWS};

const SLOTS: usize = MAX_CONCURRENCY as usize;
const WINDOWS: usize = MAX_DRAFTS + 1;

/// The times of the programs of one shape, by what the drafter does, in ms.
#[derive(Debug, Clone, PartialEq)]
pub struct ShapeCosts {
    pub slots: usize,
    /// Rows of each slot: its token, and the drafts to verify.
    pub window: usize,
    /// No drafter in the program.
    pub off: f64,
    /// It only keeps its KV rows, as behind drafts that the host wrote.
    pub track: f64,
    /// `draft[n - 1]`: it makes `n` drafts for the next step.
    pub draft: Vec<f64>,
}

/// A step that was timed: `window` rows for each of `slots`, and `drafts` made behind them (0: none, and
/// no drafter in the program).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TimedStep {
    pub slots: usize,
    pub window: usize,
    pub drafts: usize,
    pub ms: f64,
}

/// `[0]`: without a drafter. `[1]`: one that keeps its KV rows. `[1 + n]`: one that makes `n` drafts.
type Times = [f64; MAX_DRAFTS + 2];

fn column(drafter: Drafter) -> usize {
    match drafter {
        Drafter::Off => 0,
        Drafter::Track => 1,
        Drafter::Draft(n) => 1 + (n as usize).min(MAX_DRAFTS),
    }
}

/// What a step program takes longer, in ms, if the host draws its tokens.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HostCosts {
    /// Once: the full head reads almost twice the bytes that the Q2 screen does, and the program runs in two
    /// halves with the host between them.
    pub program_ms: f64,
    /// For every row of its windows: one thread reads its logits and draws a token from them. That several may draw
    /// side by side (`workers`) is left out.
    pub row_ms: f64,
}

impl Default for HostCosts {
    /// Those of a GB10. The full head takes 0.95 ms longer than the screen, for one row as for three
    /// `[MEASURED: M2_NOTES §8]`, and 0.1 ms are for the second half `[ASSUMPTION]`. A row of 262,144 logits is
    /// read in 0.09 ms, and at temperature 1 with `min_p` 0.005 its token is drawn in 0.06 `[MEASURED-CPU: one
    /// X925 core, 24 rows]`.
    fn default() -> Self {
        HostCosts { program_ms: 1.05, row_ms: 0.15 }
    }
}

/// A time for every step program. A process goes by one such table for as long as it runs, or by a few that it
/// compares, and every rule and every program refers to it: so its 9 KB are never given back.
#[derive(Clone, Copy, PartialEq)]
pub struct StepCosts {
    /// By slots, then rows of a window, each from 1 on.
    ms: &'static [[Times; WINDOWS]; SLOTS],
    /// `None`: no program has slots that K14 samples beside slots that the host samples.
    host: Option<HostCosts>,
}

impl std::fmt::Debug for StepCosts {
    /// One time stands for the table, which has 1,152.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "StepCosts({:.2} ms for a slot with 2 drafts, …)", self.program_ms(1, 3, Drafter::Draft(2)))
    }
}

/// Shapes covered by the original timing tables. Keep accepting those tables and
/// extrapolate larger programs until timings for them are supplied.
fn baseline_shapes() -> impl Iterator<Item = (usize, usize)> {
    (1..=8).flat_map(|slots| (1..=WINDOWS.min(24 / slots)).map(move |window| (slots, window)))
}

#[cfg(test)]
fn on_the_device() -> impl Iterator<Item = (usize, usize)> {
    (1..=SPK_MAX_ENTRIES as usize).flat_map(|slots| (1..=WINDOWS.min(SPK_STEP_ROWS as usize / slots)).map(move |window| (slots, window)))
}

/// Where `a` and `b` lead on to.
fn onwards(a: f64, b: f64) -> f64 {
    b + (b - a).max(0.0)
}

impl StepCosts {
    fn kept(ms: [[Times; WINDOWS]; SLOTS]) -> StepCosts {
        StepCosts { ms: Box::leak(Box::new(ms)), host: Some(HostCosts::default()) }
    }

    /// The same programs with other costs of the host's sampling. A table comes with those of a GB10, whoever
    /// made it.
    pub fn with_host(self, host: HostCosts) -> StepCosts {
        StepCosts { host: Some(host), ..self }
    }

    /// The same programs, none of which has slots that K14 samples beside slots that the host samples.
    pub fn apart(self) -> StepCosts {
        StepCosts { host: None, ..self }
    }

    /// Whether a slot that K14 samples may share a program with one that the host samples.
    pub(super) fn mixes(&self) -> bool {
        self.host.is_some()
    }

    /// The table of `shapes`, corrected by the steps that were `timed`: those take what they took, and what
    /// lies between two of them, or beyond them, is off by as much as they are, in proportion.
    ///
    /// Supply at least the original shapes through eight slots and 24 rows. Larger shapes
    /// take their supplied times or extend the last two values along each dimension.
    pub fn of(shapes: &[ShapeCosts], timed: &[TimedStep]) -> Result<StepCosts, String> {
        let mut ms = [[[f64::NAN; MAX_DRAFTS + 2]; WINDOWS]; SLOTS];
        let named = |slots: usize, window: usize| format!("{slots} streams with windows of {window} rows");
        for s in shapes {
            let known = (1..=SLOTS).contains(&s.slots) && (1..=WINDOWS).contains(&s.window);
            let times = [s.off, s.track].into_iter().chain(s.draft.iter().copied());
            // Above ten slots only one draft fits. Extrapolate from Track and Draft(1).
            let required = if s.slots > crate::backend::SPK_STEP_ROWS as usize / 3 { 1 } else { 2 };
            if !known || s.draft.len() < required || !times.clone().all(|ms| ms.is_finite() && ms > 0.0) {
                return Err(format!(
                    "{}: 1 to {SLOTS} streams, 1 to {WINDOWS} rows, a time above 0 for each, and for at least {required} drafts",
                    named(s.slots, s.window)
                ));
            }
            let to = &mut ms[s.slots - 1][s.window - 1];
            if !to[0].is_nan() {
                return Err(format!("{}: twice", named(s.slots, s.window)));
            }
            to.iter_mut().zip(times).for_each(|(to, ms)| *to = ms);
            for n in 2 + s.draft.len()..to.len() {
                to[n] = onwards(to[n - 2], to[n - 1]);
            }
        }
        if let Some((slots, window)) = baseline_shapes().find(|&(slots, window)| ms[slots - 1][window - 1][0].is_nan()) {
            return Err(format!("no step of {}", named(slots, window)));
        }
        for slots in 0..SLOTS {
            for window in 0..WINDOWS {
                if ms[slots][window][0].is_nan() {
                    let (a, b) = if window > 1 { (ms[slots][window - 2], ms[slots][window - 1]) } else { (ms[slots - 2][window], ms[slots - 1][window]) };
                    ms[slots][window] = std::array::from_fn(|n| onwards(a[n], b[n]));
                }
            }
        }
        correct(&mut ms, timed)?;
        Ok(StepCosts::kept(ms))
    }

    /// The time of a program: `window` rows for each of `slots`, and what the drafter does behind them.
    pub fn program_ms(&self, slots: usize, window: usize, drafter: Drafter) -> f64 {
        self.ms[slots.clamp(1, SLOTS) - 1][window.clamp(1, WINDOWS) - 1][column(drafter)]
    }

    /// What it takes on top of that if the host draws its tokens, from `rows` rows of all its windows together.
    pub fn host_ms(&self, rows: usize) -> f64 {
        let HostCosts { program_ms, row_ms } = self.host.unwrap_or_default();
        program_ms + rows as f64 * row_ms
    }
}

/// Scales the times by how far off they are at the steps `timed`.
fn correct(ms: &mut [[Times; WINDOWS]; SLOTS], timed: &[TimedStep]) -> Result<(), String> {
    // By slots: the windows timed, and what those steps took for one ms of the table.
    let mut off: [Vec<(f64, f64)>; SLOTS] = Default::default();
    for t in timed {
        let known = (1..=SLOTS).contains(&t.slots) && (1..=WINDOWS).contains(&t.window) && t.drafts <= MAX_DRAFTS;
        if !known || !t.ms.is_finite() || t.ms <= 0.0 {
            return Err(format!("no step to time: {t:?}"));
        }
        let drafter = if t.drafts == 0 { Drafter::Off } else { Drafter::Draft(t.drafts as u8) };
        off[t.slots - 1].push((t.window as f64, t.ms / ms[t.slots - 1][t.window - 1][column(drafter)]));
    }
    off.iter_mut().for_each(|of| of.sort_by(|a, b| a.0.total_cmp(&b.0)));
    let by_slots: Vec<usize> = (0..SLOTS).filter(|&s| !off[s].is_empty()).collect();
    if by_slots.is_empty() {
        return Ok(());
    }
    for (slots, of) in ms.iter_mut().enumerate() {
        for (window, times) in of.iter_mut().enumerate() {
            let known: Vec<(f64, f64)> = by_slots.iter().map(|&s| (s as f64, between(&off[s], (window + 1) as f64))).collect();
            let by = between(&known, slots as f64);
            times.iter_mut().for_each(|ms| *ms *= by);
        }
    }
    Ok(())
}

/// The value at `x` of what goes through `points`, which are in the order of their `x`, in straight lines,
/// and stays as it is before the first and behind the last one.
fn between(points: &[(f64, f64)], x: f64) -> f64 {
    let after = points.partition_point(|p| p.0 < x);
    match (after.checked_sub(1).map(|i| points[i]), points.get(after)) {
        (Some((x0, y0)), Some(&(x1, y1))) => y0 + (y1 - y0) * (x - x0) / (x1 - x0),
        (Some((_, y)), None) | (None, Some(&(_, y))) => y,
        (None, None) => 1.0,
    }
}

/// Programs that take what a line has for them.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CostLine {
    /// The pass over the weights, which all its rows share.
    pub pass_ms: f64,
    /// Every row, whichever slot it is of.
    pub row_ms: f64,
    /// Once, with more than one entry: a lone slot has a faster step of its own.
    pub batch_ms: f64,
    /// Every entry, besides its rows: its state and its index keys.
    pub entry_ms: f64,
    /// Every draft the drafter makes for the next step, for the first entry and for each further one.
    /// Where it only keeps its KV rows, that is charged as one draft, the most it can take.
    pub draft_ms: f64,
    pub draft_entry_ms: f64,
}

impl Default for CostLine {
    /// A line through steps of 1 to 8 slots at K = 0 to 7, timed on a GB10 with the default recipe's artifact and the
    /// kernels of 7a314ff (ADR-003 has the table). It misses none of them by more than 3 % `[ESTIMATE]`.
    fn default() -> Self {
        CostLine { pass_ms: 12.7, row_ms: 1.3, batch_ms: 2.7, entry_ms: 0.09, draft_ms: 0.85, draft_entry_ms: 0.11 }
    }
}

impl CostLine {
    pub fn program_ms(&self, slots: usize, window: usize, drafter: Drafter) -> f64 {
        let shared = if slots > 1 { self.batch_ms } else { 0.0 };
        let draft = self.draft_ms + slots.saturating_sub(1) as f64 * self.draft_entry_ms;
        let drafts = if drafter == Drafter::Off { 0.0 } else { drafter.drafts().max(1) as f64 };
        self.pass_ms + shared + (slots * window) as f64 * self.row_ms + slots as f64 * self.entry_ms + drafts * draft
    }

    /// The table of these programs.
    pub fn costs(&self) -> Result<StepCosts, String> {
        let CostLine { pass_ms, row_ms, batch_ms, entry_ms, draft_ms, draft_entry_ms } = *self;
        let all = [pass_ms, row_ms, batch_ms, entry_ms, draft_ms, draft_entry_ms];
        if !all.iter().all(|ms| ms.is_finite() && *ms >= 0.0) || pass_ms + row_ms == 0.0 {
            return Err(format!("step costs in ms: none below 0, and a step takes some time: {self:?}"));
        }
        let drafter = |n: usize| match n {
            0 => Drafter::Off,
            1 => Drafter::Track,
            n => Drafter::Draft(n as u8 - 1),
        };
        let of = |slots, window| std::array::from_fn(|n| self.program_ms(slots, window, drafter(n)));
        Ok(StepCosts::kept(std::array::from_fn(|s| std::array::from_fn(|w| of(s + 1, w + 1)))))
    }
}

/// `(slots, window, off, track, draft)`: the programs of the device as `tools/step_sim` has them for the
/// kernels of 816f28d `[ESTIMATE: tools/step_sim, bytes at 233 GB/s and times of single kernels]`.
type Shape = (usize, usize, f64, f64, &'static [f64]);

#[rustfmt::skip]
const SHAPES: [Shape; 44] = [
    (1, 1, 14.16, 14.31, &[14.97, 15.70, 16.43, 17.16, 17.89, 18.62, 19.34]),
    (1, 2, 15.16, 15.31, &[15.96, 16.66, 17.36, 18.06, 18.76, 19.46, 20.16]),
    (1, 3, 16.92, 17.08, &[17.74, 18.44, 19.14, 19.84, 20.54, 21.24, 21.94]),
    (1, 4, 18.99, 19.16, &[19.82, 20.52, 21.22, 21.92, 22.62, 23.32, 24.03]),
    (1, 5, 19.73, 19.91, &[20.58, 21.28, 21.98, 22.68, 23.38, 24.08, 24.78]),
    (1, 6, 20.99, 21.17, &[21.85, 22.55, 23.25, 23.95, 24.65, 25.35, 26.06]),
    (1, 7, 22.15, 22.33, &[23.03, 23.73, 24.43, 25.13, 25.83, 26.53, 27.23]),
    (1, 8, 23.22, 23.41, &[24.12, 24.82, 25.52, 26.22, 26.92, 27.62, 28.32]),
    (2, 1, 15.64, 15.80, &[16.63, 17.53, 18.42, 19.32, 20.21, 21.11, 22.00]),
    (2, 2, 19.39, 19.55, &[20.40, 21.30, 22.19, 23.09, 23.98, 24.88, 25.78]),
    (2, 3, 21.67, 21.83, &[22.71, 23.60, 24.50, 25.40, 26.29, 27.19, 28.08]),
    (2, 4, 24.12, 24.29, &[25.19, 26.08, 26.98, 27.88, 28.77, 29.67, 30.56]),
    (2, 5, 26.91, 27.09, &[28.01, 28.91, 29.80, 30.70, 31.59, 32.49, 33.38]),
    (2, 6, 28.84, 29.02, &[29.97, 30.86, 31.76, 32.65, 33.55, 34.44, 35.34]),
    (2, 7, 30.98, 31.17, &[32.14, 33.03, 33.93, 34.82, 35.72, 36.61, 37.51]),
    (2, 8, 32.52, 32.72, &[33.70, 34.60, 35.49, 36.39, 37.28, 38.18, 39.07]),
    (3, 1, 17.86, 18.02, &[19.04, 20.12, 21.20, 22.27, 23.35, 24.43, 25.50]),
    (3, 2, 22.16, 22.33, &[23.38, 24.46, 25.53, 26.61, 27.69, 28.76, 29.84]),
    (3, 3, 26.49, 26.67, &[27.75, 28.83, 29.91, 30.98, 32.06, 33.14, 34.21]),
    (3, 4, 29.62, 29.81, &[30.93, 32.00, 33.08, 34.16, 35.23, 36.31, 37.39]),
    (3, 5, 32.72, 32.91, &[34.06, 35.14, 36.21, 37.29, 38.37, 39.44, 40.52]),
    (3, 6, 36.47, 36.67, &[37.85, 38.93, 40.01, 41.08, 42.16, 43.24, 44.31]),
    (3, 7, 38.48, 38.70, &[39.91, 40.99, 42.06, 43.14, 44.22, 45.29, 46.37]),
    (3, 8, 40.22, 40.44, &[41.68, 42.76, 43.84, 44.91, 45.99, 47.07, 48.15]),
    (4, 1, 20.32, 20.48, &[21.68, 22.92, 24.16, 25.41, 26.65]),
    (4, 2, 25.17, 25.34, &[26.58, 27.82, 29.06, 30.31, 31.55]),
    (4, 3, 30.18, 30.37, &[31.66, 32.90, 34.14, 35.38, 36.62]),
    (4, 4, 34.18, 34.38, &[35.71, 36.95, 38.19, 39.43, 40.67]),
    (4, 5, 38.58, 38.79, &[40.16, 41.40, 42.64, 43.88, 45.12]),
    (4, 6, 41.07, 41.29, &[42.70, 43.94, 45.18, 46.42, 47.66]),
    (5, 1, 21.87, 22.04, &[23.42, 24.83, 26.25]),
    (5, 2, 28.55, 28.73, &[30.17, 31.58, 32.99]),
    (5, 3, 33.87, 34.07, &[35.56, 36.97, 38.38]),
    (5, 4, 39.17, 39.38, &[40.92, 42.33, 43.74]),
    (6, 1, 23.71, 23.88, &[25.41, 26.95, 28.49]),
    (6, 2, 31.09, 31.28, &[32.87, 34.41, 35.95]),
    (6, 3, 38.23, 38.43, &[40.08, 41.63, 43.17]),
    (6, 4, 42.23, 42.46, &[44.17, 45.71, 47.26]),
    (7, 1, 25.47, 25.65, &[27.31, 28.98]),
    (7, 2, 33.86, 34.06, &[35.79, 37.46]),
    (7, 3, 40.84, 41.06, &[42.87, 44.54]),
    (8, 1, 27.16, 27.35, &[29.14, 30.93]),
    (8, 2, 36.03, 36.24, &[38.11, 39.91]),
    (8, 3, 43.16, 43.38, &[45.35, 47.14]),
];

/// `(slots, K, ms)`: steps timed on a GB10 with the default recipe's artifact and the MTP drafter. One slot at K = 2, 3,
/// 4, 5 and 7: `[MEASURED: M2_NOTES §12, 2026-12-22]`, kernels of 3a718e6; at K = 0: `[MEASURED: G-D0]`. Four and
/// eight slots: `[MEASURED: ADR-003]`, kernels of 7a314ff.
const TIMED: [(usize, usize, f64); 9] =
    [(1, 0, 14.4), (1, 2, 18.2), (1, 3, 20.9), (1, 4, 23.2), (1, 5, 26.7), (1, 7, 29.9), (4, 1, 27.4), (8, 1, 38.7), (8, 2, 50.1)];

impl Default for StepCosts {
    /// The device's programs, as far as they have been timed as they were, and by the model of
    /// `tools/step_sim` between those steps.
    fn default() -> Self {
        static BUILT_IN: LazyLock<StepCosts> = LazyLock::new(|| {
            let shapes = SHAPES.map(|(slots, window, off, track, draft)| ShapeCosts { slots, window, off, track, draft: draft.to_vec() });
            let timed = TIMED.map(|(slots, k, ms)| TimedStep { slots, window: 1 + k, drafts: k, ms });
            StepCosts::of(&shapes, &timed).expect("every program of the device has a time")
        });
        *BUILT_IN
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shapes() -> Vec<ShapeCosts> {
        SHAPES.map(|(slots, window, off, track, draft)| ShapeCosts { slots, window, off, track, draft: draft.to_vec() }).to_vec()
    }

    fn made(k: usize) -> Drafter {
        if k == 0 {
            Drafter::Off
        } else {
            Drafter::Draft(k as u8)
        }
    }

    #[test]
    fn the_built_in_table_has_the_steps_that_were_timed() {
        let c = StepCosts::default();
        for (slots, k, ms) in TIMED {
            assert!((c.program_ms(slots, 1 + k, made(k)) - ms).abs() < 1e-9, "{slots} slots at K = {k}");
        }
        // Six drafts have not been timed: between five and seven, and as far off as they are.
        assert!((28.0..28.6).contains(&c.program_ms(1, 7, Drafter::Draft(6))), "{}", c.program_ms(1, 7, Drafter::Draft(6)));
        // Eight rows that the host drafted: 25 to 26 ms, says the backlog of W7, of kernels one build older.
        let host = c.program_ms(1, 8, Drafter::Track);
        assert!((24.0..26.0).contains(&host), "{host}");
        // The line of ADR-003 went through steps of the same kernels.
        for (slots, window) in baseline_shapes() {
            let (table, line) = (c.program_ms(slots, window, Drafter::Draft(1)), CostLine::default().program_ms(slots, window, Drafter::Draft(1)));
            assert!((table / line - 1.0).abs() < 0.12, "{slots} slots, windows of {window}: {table:.2} ms, {line:.2} by the line");
        }
    }

    #[test]
    fn more_rows_and_more_drafts_take_longer_everywhere() {
        for c in [StepCosts::default(), StepCosts::of(&shapes(), &[]).unwrap(), CostLine::default().costs().unwrap()] {
            for slots in 1..=SLOTS {
                for window in 1..=WINDOWS {
                    let of = |drafter| c.program_ms(slots, window, drafter);
                    assert!(of(Drafter::Off) <= of(Drafter::Track) && of(Drafter::Track) <= of(Drafter::Draft(1)), "{slots} × {window}");
                    assert!((1..MAX_DRAFTS as u8).all(|n| of(Drafter::Draft(n)) < of(Drafter::Draft(n + 1))), "{slots} × {window}");
                    assert!(window == 1 || c.program_ms(slots, window - 1, Drafter::Off) < of(Drafter::Off), "{slots} × {window}");
                }
            }
            for (slots, window) in on_the_device().filter(|&(slots, _)| slots > 1) {
                assert!(c.program_ms(slots, window, Drafter::Off) > c.program_ms(slots - 1, window, Drafter::Off), "{slots} × {window}");
            }
        }
    }

    #[test]
    fn a_table_is_what_it_was_made_of_and_goes_on_as_it_ends() {
        let c = StepCosts::of(&shapes(), &[]).unwrap();
        for s in shapes() {
            assert_eq!(c.program_ms(s.slots, s.window, Drafter::Off), s.off);
            assert_eq!(c.program_ms(s.slots, s.window, Drafter::Track), s.track);
            for (i, &ms) in s.draft.iter().enumerate() {
                assert_eq!(c.program_ms(s.slots, s.window, Drafter::Draft(i as u8 + 1)), ms);
            }
        }
        let near = |a: f64, b: f64| assert!((a - b).abs() < 1e-9, "{a} for {b}");
        near(c.program_ms(8, 4, Drafter::Off), 43.16 + (43.16 - 36.03));
        near(c.program_ms(8, 2, Drafter::Draft(3)), 39.91 + (39.91 - 38.11));
        near(c.program_ms(9, 1, Drafter::Off), 27.16 + (27.16 - 25.47));
        // The bounds of a program are the caller's to keep: outside the table it is the nearest shape.
        assert_eq!(c.program_ms(17, 9, Drafter::Draft(9)), c.program_ms(16, 8, Drafter::Draft(7)));
    }

    #[test]
    fn a_timed_step_corrects_those_around_it() {
        let (plain, twice) = (StepCosts::of(&shapes(), &[]).unwrap(), |slots, window, by: f64| {
            let ms = by * StepCosts::of(&shapes(), &[]).unwrap().program_ms(slots, window, Drafter::Draft(1));
            TimedStep { slots, window, drafts: 1, ms }
        });
        let by = |c: &StepCosts, slots, window| {
            let of = [Drafter::Off, Drafter::Track, Drafter::Draft(2)].map(|d| c.program_ms(slots, window, d) / plain.program_ms(slots, window, d));
            assert!((of[0] - of[1]).abs() < 1e-9 && (of[0] - of[2]).abs() < 1e-9, "{of:?}");
            (of[0] * 1e6).round() / 1e6
        };
        // One step: the whole table is off by that much.
        let c = StepCosts::of(&shapes(), &[twice(4, 2, 1.5)]).unwrap();
        assert_eq!([by(&c, 1, 1), by(&c, 4, 2), by(&c, 16, 8)], [1.5; 3]);
        // Between two windows of the same slots, and between two numbers of slots.
        let c = StepCosts::of(&shapes(), &[twice(8, 3, 1.2), twice(8, 1, 1.0), twice(4, 2, 2.0)]).unwrap();
        assert_eq!([1, 2, 3, 8].map(|window| by(&c, 8, window)), [1.0, 1.1, 1.2, 1.2]);
        assert_eq!([by(&c, 4, 1), by(&c, 6, 1), by(&c, 6, 3), by(&c, 2, 5), by(&c, 12, 2)], [2.0, 1.5, 1.6, 2.0, 1.1]);
    }

    #[test]
    fn a_table_has_what_the_host_adds() {
        let near = |a: f64, b: f64| assert!((a - b).abs() < 1e-9, "{a} for {b}");
        let tables = [StepCosts::default(), StepCosts::of(&shapes(), &[]).unwrap(), CostLine::default().costs().unwrap()];
        for c in tables {
            near(c.host_ms(1), 1.05 + 0.15);
            near(c.host_ms(24), 1.05 + 24.0 * 0.15);
            // For all rows of a program less than half of what another pass over the weights takes.
            assert!(2.0 * c.host_ms(SPK_STEP_ROWS as usize) < c.program_ms(1, 1, Drafter::Off));
            let other = c.with_host(HostCosts { program_ms: 2.0, row_ms: 0.5 });
            near(other.host_ms(3), 3.5);
            assert!(c.mixes() && other.mixes() && !c.apart().mixes() && c.apart().with_host(HostCosts::default()) == c);
            assert_eq!(other.program_ms(3, 2, Drafter::Track), c.program_ms(3, 2, Drafter::Track), "the programs are the same ones");
        }
    }

    #[test]
    fn a_table_with_a_hole_or_a_time_that_is_none_is_refused() {
        let with = |change: fn(&mut Vec<ShapeCosts>)| {
            let mut s = shapes();
            change(&mut s);
            StepCosts::of(&s, &[]).unwrap_err()
        };
        assert_eq!(with(|s| drop(s.remove(26))), "no step of 4 streams with windows of 3 rows");
        assert_eq!(with(Vec::clear), "no step of 1 streams with windows of 1 rows");
        assert_eq!(with(|s| s.push(s[5].clone())), "1 streams with windows of 6 rows: twice");
        for change in [
            (|s| s[3].off = 0.0) as fn(&mut Vec<ShapeCosts>),
            |s| s[3].track = f64::NAN,
            |s| s[3].draft[1] = -1.0,
            |s| s[3].draft.truncate(1),
            |s| s[3].slots = 0,
            |s| s[3].slots = 17,
            |s| s[3].window = 9,
        ] {
            assert!(with(change).contains("a time above 0"), "{}", with(change));
        }
        let timed = |t: TimedStep| StepCosts::of(&shapes(), &[t]).is_err();
        let step = TimedStep { slots: 1, window: 3, drafts: 2, ms: 18.0 };
        assert!(!timed(step) && timed(TimedStep { ms: 0.0, ..step }) && timed(TimedStep { window: 0, ..step }) && timed(TimedStep { drafts: 8, ..step }));
    }

    /// ADR-003's table of the steps of 7a314ff: slots, K, and the ms of a step.
    const ADR_003: [(usize, usize, f64); 9] =
        [(1, 0, 14.4), (1, 2, 18.3), (1, 3, 20.9), (1, 4, 22.95), (1, 7, 28.45), (2, 1, 22.4), (4, 1, 27.4), (8, 1, 38.7), (8, 2, 50.1)];

    #[test]
    fn the_line_goes_through_the_steps_it_was_drawn_through() {
        for (slots, k, ms) in ADR_003 {
            let estimate = CostLine::default().program_ms(slots, 1 + k, made(k));
            assert!((estimate / ms - 1.0).abs() < 0.03, "{slots} slots at K = {k}: {estimate:.2} ms for {ms}");
        }
    }

    #[test]
    fn a_line_is_a_table_of_its_programs() {
        let line = CostLine::default();
        let c = line.costs().unwrap();
        for (slots, window) in (1..=SLOTS).flat_map(|s| (1..=WINDOWS).map(move |w| (s, w))) {
            for drafter in [Drafter::Off, Drafter::Track, Drafter::Draft(1), Drafter::Draft(7)] {
                assert_eq!(c.program_ms(slots, window, drafter), line.program_ms(slots, window, drafter));
            }
        }
        assert_eq!(c.program_ms(8, 1, Drafter::Track), c.program_ms(8, 1, Drafter::Draft(1)), "keeping the drafter's rows is charged as one draft");
        let bad = |f: fn(&mut CostLine)| {
            let mut c = line;
            f(&mut c);
            c.costs().is_err()
        };
        assert!(bad(|c| c.row_ms = -0.1) && bad(|c| c.draft_ms = f64::NAN) && bad(|c| c.pass_ms = f64::INFINITY));
        assert!(bad(|c| (c.pass_ms, c.row_ms) = (0.0, 0.0)), "a step that takes no time");
        assert!(!bad(|c| (c.batch_ms, c.entry_ms, c.draft_ms, c.draft_entry_ms) = (0.0, 0.0, 0.0, 0.0)));
    }
}
