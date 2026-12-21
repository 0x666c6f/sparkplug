//! The table of captured step graphs: capture at start-up or on first use, replay, and the
//! eager fallback (ARCHITECTURE.md §9.3).
//!
//! A graph is the launch list of one step of one shape ([`GraphKey`]):
//!
//! ```text
//! [spk_sg_begin]            batched graphs: gather the working records
//!  the emitter's program    each entry b on working records b, through the lever sink
//! [spk_sg_end]              advance the windows, scatter, publish
//! ```
//!
//! Capturing is `begin_graph`, that list, `end_graph`; running eagerly is the same list without
//! the capture, so a shape whose capture fails still runs, launch by launch.
use std::collections::BTreeMap;
use std::fmt;

use sparkplug_core::arch::BoundArch;
use sparkplug_core::backend::{Backend, GraphId};
use sparkplug_core::error::{ArchError, BackendError};

use super::control::ControlMap;
use super::glue::SpkSgArgs;
use super::key::{GraphKey, GraphPolicy, PlannedLaunch};
use super::launch::{M2Backend, M2Call};
use crate::levers::sink::{LeverSink, SinkStats};

/// Emits the launch list of one step. The glue launches are the table's business, not the
/// emitter's.
pub trait StepEmitter {
    /// The program of a step of shape `key`: entry `b < key.batch` runs `key.rows()` rows on the
    /// working records `map.ctl(b)` and `map.slot(b)`.
    fn emit(&self, key: &GraphKey, map: &ControlMap, sink: &mut dyn Backend) -> Result<(), ArchError>;
}

impl<F> StepEmitter for F
where
    F: Fn(&GraphKey, &ControlMap, &mut dyn Backend) -> Result<(), ArchError>,
{
    fn emit(&self, key: &GraphKey, map: &ControlMap, sink: &mut dyn Backend) -> Result<(), ArchError> {
        self(key, map, sink)
    }
}

/// The batch as M1 runs it: the B = 1 program once per entry, each bound to its entry's working
/// records (`ControlMap::entry`). The weights are streamed once per entry; a program that streams
/// them once for all rows of a batch replaces this emitter, not the table.
pub struct PerEntry {
    programs: Vec<Box<dyn BoundArch>>,
}

impl PerEntry {
    /// `programs[b]` is the architecture bound to the working records of entry `b`.
    pub fn new(programs: Vec<Box<dyn BoundArch>>) -> PerEntry {
        PerEntry { programs }
    }

    /// The largest batch this emitter can emit.
    pub fn entries(&self) -> usize {
        self.programs.len()
    }
}

impl StepEmitter for PerEntry {
    fn emit(&self, key: &GraphKey, _map: &ControlMap, sink: &mut dyn Backend) -> Result<(), ArchError> {
        if key.batch as usize > self.programs.len() {
            return Err(ArchError::Unsupported(format!("{key}: {} programs are bound", self.programs.len())));
        }
        // `StepShape` carries K but no draft length: a program emits 1 + K rows.
        if key.verify != key.k {
            return Err(ArchError::Unsupported(format!("{key}: a bound program verifies exactly K drafts (StepShape has no draft length)")));
        }
        self.programs[..key.batch as usize].iter().try_for_each(|p| p.emit_step(key.shape(), sink))
    }
}

/// How a shape runs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GraphState {
    Captured(GraphId),
    /// Capture failed (`SPK_E_CAPTURE`); the shape runs launch by launch.
    Eager {
        reason: String,
    },
    /// The emitter has no program for the shape.
    Unavailable {
        reason: String,
    },
}

#[derive(Debug, Clone, PartialEq)]
pub enum GraphError {
    /// The key names no graph.
    Key(String),
    /// The default graph could not be captured and eager stepping is not allowed.
    DefaultCapture {
        key: GraphKey,
        reason: String,
    },
    /// The emitter has no program for the shape.
    Unavailable {
        key: GraphKey,
        reason: String,
    },
    Arch(ArchError),
    Backend(BackendError),
}

impl fmt::Display for GraphError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            GraphError::Key(m) => write!(f, "no such step graph: {m}"),
            GraphError::DefaultCapture { key, reason } => {
                write!(f, "the default step graph ({key}) could not be captured: {reason}; pass --allow-eager to run it launch by launch")
            }
            GraphError::Unavailable { key, reason } => write!(f, "no program for step graph {key}: {reason}"),
            GraphError::Arch(e) => write!(f, "{e}"),
            GraphError::Backend(e) => write!(f, "{e}"),
        }
    }
}
impl std::error::Error for GraphError {}

impl From<BackendError> for GraphError {
    fn from(e: BackendError) -> Self {
        GraphError::Backend(e)
    }
}

/// How one step launch ran.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ran {
    Graph(GraphId),
    Eager,
}

/// Counters of the table.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct GraphStats {
    pub captured: u32,
    pub capture_failures: u32,
    pub replays: u64,
    pub eager_runs: u64,
}

struct Entry {
    key: GraphKey,
    state: GraphState,
    /// What the lever sink did to the shape's launch list (the last time it was emitted).
    sink: SinkStats,
}

pub struct StepGraphs {
    policy: GraphPolicy,
    map: ControlMap,
    entries: BTreeMap<u32, Entry>,
    warnings: Vec<String>,
    stats: GraphStats,
}

impl StepGraphs {
    /// A table over the control memory `map`; nothing is captured yet.
    pub fn new(policy: GraphPolicy, map: ControlMap) -> StepGraphs {
        StepGraphs { policy, map, entries: BTreeMap::new(), warnings: vec![], stats: GraphStats::default() }
    }

    pub fn policy(&self) -> &GraphPolicy {
        &self.policy
    }

    pub fn map(&self) -> &ControlMap {
        &self.map
    }

    pub fn stats(&self) -> GraphStats {
        self.stats
    }

    /// How `key` runs, if the table has met it.
    pub fn state(&self, key: &GraphKey) -> Option<&GraphState> {
        self.entries.get(&key.code()).map(|e| &e.state)
    }

    /// What the lever sink did to the launch list of `key`.
    pub fn sink_stats(&self, key: &GraphKey) -> Option<SinkStats> {
        self.entries.get(&key.code()).map(|e| e.sink)
    }

    /// The keys the table has met, in table order.
    pub fn keys(&self) -> Vec<GraphKey> {
        self.entries.values().map(|e| e.key).collect()
    }

    /// Warnings since the last call (a capture that fell back to eager, a shape with no program).
    pub fn take_warnings(&mut self) -> Vec<String> {
        std::mem::take(&mut self.warnings)
    }

    /// The launch list of `key`, into `backend`: glue, the program through the lever sink, glue.
    fn emit(&self, backend: &mut dyn M2Backend, emitter: &dyn StepEmitter, key: &GraphKey) -> Result<SinkStats, ArchError> {
        let sg = self.map.sg_args(key);
        if key.has_begin() {
            backend.launch_m2(&M2Call::SgBegin(SpkSgArgs { flags: 0, ..sg }))?;
        }
        let ((), stats) = LeverSink::with(backend, self.policy.levers, |sink| emitter.emit(key, &self.map, sink))?;
        if key.has_end() {
            backend.launch_m2(&M2Call::SgEnd(sg))?;
        }
        Ok(stats)
    }

    /// Captures `key`, or records why it runs eagerly or not at all.
    ///
    /// * the capture fails with `SPK_E_CAPTURE` → the shape runs eagerly, with a warning; for the
    ///   default graph that is an error unless the policy allows eager stepping;
    /// * the emitter reports `Unsupported` → the shape is unavailable (an error for the default
    ///   graph: there is nothing to step with);
    /// * anything else is an error of the program or the device and is returned.
    pub fn capture(&mut self, backend: &mut dyn M2Backend, emitter: &dyn StepEmitter, key: GraphKey) -> Result<&GraphState, GraphError> {
        key.check().map_err(GraphError::Key)?;
        let is_default = key == self.policy.default_key();
        let (state, sink) = match backend.begin_graph() {
            Err(BackendError::Capture(reason)) => (GraphState::Eager { reason }, SinkStats::default()),
            Err(e) => return Err(e.into()),
            Ok(()) => match self.emit(backend, emitter, &key) {
                Ok(sink) => match backend.end_graph() {
                    Ok(id) => (GraphState::Captured(id), sink),
                    Err(BackendError::Capture(reason)) => (GraphState::Eager { reason }, sink),
                    Err(e) => return Err(e.into()),
                },
                Err(e) => {
                    // Leave capture mode whatever happened; the partial graph is never launched.
                    let _ = backend.end_graph();
                    match e {
                        ArchError::Backend(BackendError::Capture(reason)) => (GraphState::Eager { reason }, SinkStats::default()),
                        ArchError::Unsupported(reason) => (GraphState::Unavailable { reason }, SinkStats::default()),
                        other => return Err(GraphError::Arch(other)),
                    }
                }
            },
        };
        match &state {
            GraphState::Captured(_) => self.stats.captured += 1,
            GraphState::Eager { reason } => {
                self.stats.capture_failures += 1;
                if is_default && !self.policy.allow_eager {
                    return Err(GraphError::DefaultCapture { key, reason: reason.clone() });
                }
                self.warnings.push(format!("step graph {key} could not be captured ({reason}); it runs eagerly"));
            }
            GraphState::Unavailable { reason } => {
                if is_default {
                    return Err(GraphError::Unavailable { key, reason: reason.clone() });
                }
                self.warnings.push(format!("no program for step graph {key}: {reason}"));
            }
        }
        self.entries.insert(key.code(), Entry { key, state, sink });
        Ok(&self.entries[&key.code()].state)
    }

    /// Captures the policy's start-up graphs, the default graph first.
    pub fn startup(&mut self, backend: &mut dyn M2Backend, emitter: &dyn StepEmitter) -> Result<(), GraphError> {
        for key in self.policy.startup_keys() {
            if self.state(&key).is_none() {
                self.capture(backend, emitter, key)?;
            }
        }
        Ok(())
    }

    /// Runs one launch of shape `key`: replays its graph, capturing it first if the table has not
    /// met the shape, or emits its launch list eagerly when the capture failed.
    pub fn run(&mut self, backend: &mut dyn M2Backend, emitter: &dyn StepEmitter, key: GraphKey) -> Result<Ran, GraphError> {
        let code = key.code();
        if !self.entries.contains_key(&code) {
            self.capture(backend, emitter, key)?;
        }
        let graph = match &self.entries[&code].state {
            GraphState::Captured(id) => Some(*id),
            GraphState::Eager { .. } => None,
            GraphState::Unavailable { reason } => return Err(GraphError::Unavailable { key, reason: reason.clone() }),
        };
        match graph {
            Some(id) => {
                backend.run_graph(id)?;
                self.stats.replays += 1;
                Ok(Ran::Graph(id))
            }
            None => {
                let sink = self.emit(backend, emitter, &key).map_err(GraphError::Arch)?;
                if let Some(e) = self.entries.get_mut(&code) {
                    e.sink = sink;
                }
                self.stats.eager_runs += 1;
                Ok(Ran::Eager)
            }
        }
    }

    /// Runs the launches of one step in order (`GraphPolicy::plan`). The batch view's window must
    /// be at entry 0 when the step starts, which is where `spk_sg_end` leaves it after every
    /// complete step.
    pub fn step(&mut self, backend: &mut dyn M2Backend, emitter: &dyn StepEmitter, launches: &[PlannedLaunch]) -> Result<Vec<Ran>, GraphError> {
        launches.iter().map(|l| self.run(backend, emitter, l.key)).collect()
    }
}

#[cfg(test)]
mod tests;
