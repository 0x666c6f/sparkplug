//! `--cpu-affinity`: gives the threads of this process the CPUs that [`sparkplug_core::cpu_affinity`] has
//! for them.
//!
//! A thread starts with the CPUs of the one that makes it, and nearly all threads of a command are made by
//! the one that opens the engine, or by theirs: those that load the weights and write the SSD cache, the
//! driver's, the workers of the HTTP server. So that one takes the CPUs of the rest before it does
//! anything else ([`apply`]), and the engine thread alone takes others, by itself.
use std::path::Path;
use std::sync::OnceLock;

use sparkplug_core::cpu_affinity::{allowed, pin_current_thread, CpuAffinity, CpuSet, NoPlacement, Placement, Topology, SYSFS};

/// The CPUs of this process before [`apply`] first changed them; `None` where the system does not say.
/// `bench` opens one engine after another, and what the first of them left is not what there is.
static STARTED_WITH: OnceLock<Option<CpuSet>> = OnceLock::new();

/// Gives this thread, and with it every thread it makes from here on, the CPUs that are for all but the engine,
/// and returns the engine's, for its thread to take ([`sparkplug_core::EngineConfig::engine_cpus`]). `None`:
/// nobody asked, or it is not to be had here. That is logged, and no reason not to run.
pub fn apply(affinity: &CpuAffinity) -> Option<CpuSet> {
    if *affinity == CpuAffinity::Off {
        return None;
    }
    let started_with = STARTED_WITH.get_or_init(allowed);
    let placed = match affinity {
        CpuAffinity::List(cpus) => Ok(Placement { engine: cpus.clone(), rest: cpus.clone() }),
        _ => Topology::read(Path::new(SYSFS)).place(started_with.as_ref()),
    };
    let why = match placed {
        Ok(Placement { engine, rest }) => match pin_current_thread(&rest) {
            Ok(()) => {
                // Of a list, the system passes over what it does not have.
                let got = allowed().unwrap_or_else(|| rest.clone());
                let engine = if engine == rest { got.clone() } else { engine };
                tracing::info!("--cpu-affinity {affinity}: the engine thread runs on CPUs {engine}, everything else on {got}");
                return Some(engine);
            }
            Err(e) => format!("the system refuses CPUs {rest} ({e})"),
        },
        Err(NoPlacement::OneKind) => {
            // Nothing is wrong with such a machine.
            tracing::info!("--cpu-affinity {affinity}: {}, so the threads run where the system puts them", NoPlacement::OneKind);
            return None;
        }
        Err(why) => why.to_string(),
    };
    tracing::warn!("--cpu-affinity {affinity}: {why}, so the threads run where the system puts them");
    None
}

/// Gives this thread back the CPUs that [`apply`] took from it: before it starts another process, which
/// begins with those of the thread that starts it, or says what the machine has.
pub fn give_back() {
    if let Some(Some(cpus)) = STARTED_WITH.get() {
        if let Err(e) = pin_current_thread(cpus) {
            tracing::warn!("--cpu-affinity: the system refuses CPUs {cpus}, which the process was started with ({e})");
        }
    }
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;

    /// What `f` returns on a thread of its own: the one of the test keeps its CPUs. `f` gets those it starts with.
    fn aside<T: Send>(f: impl FnOnce(CpuSet) -> T + Send) -> T {
        std::thread::scope(|s| s.spawn(|| f(now())).join().unwrap())
    }

    fn now() -> CpuSet {
        allowed().expect("Linux says it")
    }

    fn a_thread_made_here() -> CpuSet {
        std::thread::spawn(now).join().unwrap()
    }

    #[test]
    fn the_cpus_of_a_list_are_for_every_thread_until_they_are_given_back() {
        aside(|ours| {
            let one: CpuSet = ours.iter().last().unwrap().to_string().parse().unwrap();
            let list = CpuAffinity::List(one.clone());
            assert_eq!(apply(&list), Some(one.clone()), "the engine's");
            assert_eq!((now(), a_thread_made_here()), (one.clone(), one.clone()));
            // A second engine in the same process. Of its list, only one is there.
            let more = CpuAffinity::List(format!("{one},1023").parse().unwrap());
            assert_eq!((apply(&more), now()), (Some(one.clone()), one), "what it gets, and not what it asked for");
            give_back();
            assert_eq!((now(), a_thread_made_here()), (ours.clone(), ours));
        });
    }

    #[test]
    fn off_and_cpus_that_are_not_there_change_nothing() {
        aside(|ours| {
            for affinity in [CpuAffinity::Off, CpuAffinity::List("1023".parse().unwrap())] {
                assert_eq!((apply(&affinity), now()), (None, ours.clone()), "{affinity}");
            }
        });
    }

    /// Whatever this machine is: what comes of the ones there are is tested where [`Topology`] is.
    #[test]
    fn auto_does_what_the_topology_says_as_often_as_it_is_asked() {
        aside(|ours| {
            let (engine, rest) = match Topology::read(Path::new(SYSFS)).place(Some(&ours)) {
                Ok(p) => (Some(p.engine), p.rest),
                Err(_) => (None, ours.clone()),
            };
            for _ in 0..2 {
                assert_eq!((apply(&CpuAffinity::Auto), now()), (engine.clone(), rest.clone()));
            }
            give_back();
            assert_eq!(now(), ours);
        });
    }
}
