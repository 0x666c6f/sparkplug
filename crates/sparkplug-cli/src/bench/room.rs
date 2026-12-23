//! Whether the machine has the memory for one more engine of a run.
//!
//! Each suite, and each K of an axis, opens an engine of its own in this process. What the engine before it
//! took does not have to be back by then: a device backend that is dropped may leave its buffers allocated
//! until the process ends, and other programs take memory too. On a machine whose device shares the memory of
//! the host, an engine too many does not only fail. The kernel then ends other programs to make room.
//!
//! So a run looks before each engine, with what that one will take ([`Plan`]) against what is available. Where
//! it does not fit, the run ends as it does when a suite fails: with what it has measured.
use std::path::Path;

use sparkplug_core::telemetry::MemInfo;

use crate::cli::EngineArgs;
use crate::fail::{Fail, Result, OUT_OF_MEMORY};
use crate::memory::{self, size, Plan};
use crate::model::{self, Loaded, PoolArgs};

/// What the engines of a run find of the machine's memory.
pub struct Room {
    machine: Box<dyn FnMut() -> Option<MemInfo>>,
    /// What was available before the first engine that was let in.
    first: Option<u64>,
}

impl Room {
    pub fn new() -> Room {
        Room::on(MemInfo::read)
    }

    /// The room on a machine that says this of its memory, each time it is asked.
    pub fn on(machine: impl FnMut() -> Option<MemInfo> + 'static) -> Room {
        Room { machine: Box::new(machine), first: None }
    }

    /// Whether this run has had an engine.
    pub fn is_used(&self) -> bool {
        self.first.is_some()
    }

    /// Opens the model, ready at once: a suite does nothing between the engine and its first request. Without the memory
    /// for it none of that is taken, and the failure says what was missing.
    pub fn open(&mut self, artifact: &Path, e: &EngineArgs, p: &PoolArgs) -> Result<Loaded> {
        let mut m = model::open(artifact, e, p, &mut |plan| self.admit(plan))?;
        m.ready(0.0);
        Ok(m)
    }

    /// Refuses an engine that would leave less than [`memory::spare`]. Where the kernel does not say what is available,
    /// every engine is let in.
    fn admit(&mut self, plan: &Plan) -> Result<()> {
        let Some(MemInfo { total, available, .. }) = (self.machine)() else { return Ok(()) };
        let spare = memory::spare(total);
        tracing::info!(
            "memory for the engine: {} of {} available, {} in its plan, {} to stay free",
            size(available),
            size(total),
            size(plan.total()),
            size(spare)
        );
        let Some(short) = plan.shortage(total, available, spare) else {
            self.first.get_or_insert(available);
            return Ok(());
        };
        let which = if self.is_used() { "another" } else { "an" };
        let hint = match self.first {
            _ if plan.shortage(total, total, spare).is_some() => {
                "this machine is too small for it, and a smaller --max-context or --ram-tier takes less".to_string()
            }
            Some(first) => format!("it was {} before the first engine of this run, and what its engines took may be held until the process ends", size(first)),
            None => "stop what else uses the memory (nvidia-smi lists other model servers)".to_string(),
        };
        Err(Fail::new(OUT_OF_MEMORY, format!("not enough memory for {which} engine: {}, and {}; {hint}", short.wanted, short.room)))
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    pub const GIB: u64 = 1 << 30;

    /// A machine with 120 GiB, of which this many are available each time it is asked, and none after the last.
    pub fn machine(available: &[u64]) -> impl FnMut() -> Option<MemInfo> + 'static {
        let mut left: Vec<u64> = available.iter().rev().copied().collect();
        move || Some(MemInfo { total: 120 * GIB, available: left.pop().unwrap_or(0), ..MemInfo::default() })
    }

    /// An engine of a 30 GB artifact in device memory, as the single-stream suites open it.
    const ENGINE: Plan = Plan { weights: 30 * GIB, slots: GIB, checkpoints: GIB, ram_tier: 0, scratch: 2 * GIB, comes_with_use: false };

    /// How many of these engines get in one after the other, and what the first that does not is told.
    fn sweep(mut room: Room, engines: usize) -> (usize, Option<String>) {
        for done in 0..engines {
            if let Err(f) = room.admit(&ENGINE) {
                assert_eq!(f.code, OUT_OF_MEMORY);
                return (done, Some(f.message));
            }
        }
        (engines, None)
    }

    #[test]
    fn an_engine_leaves_a_twentieth_of_the_machine() {
        assert_eq!(ENGINE.total() + memory::spare(120 * GIB), 40 * GIB);
        assert_eq!(sweep(Room::on(machine(&[40 * GIB])), 1), (1, None), "all of it, to the byte");
        let (opened, says) = sweep(Room::on(machine(&[40 * GIB - 1])), 1);
        assert_eq!(opened, 0);
        assert_eq!(
            says.unwrap(),
            "not enough memory for an engine: 34.00 GiB are needed (weights 30.00 GiB, slots 1.00 GiB, checkpoints 1.00 GiB, scratch 2.00 GiB) and \
             6.00 GiB have to stay free, and 40.00 GiB are available; stop what else uses the memory (nvidia-smi lists other model servers)"
        );
    }

    /// Four engines that each keep what they took: the machine has the memory for three.
    #[test]
    fn a_sweep_ends_before_the_engine_that_does_not_fit() {
        let (opened, says) = sweep(Room::on(machine(&[112 * GIB, 78 * GIB, 44 * GIB, 10 * GIB])), 4);
        assert_eq!(opened, 3);
        assert_eq!(
            says.unwrap(),
            "not enough memory for another engine: 34.00 GiB are needed (weights 30.00 GiB, slots 1.00 GiB, checkpoints 1.00 GiB, scratch 2.00 GiB) and \
             6.00 GiB have to stay free, and 10.00 GiB are available; it was 112.00 GiB before the first engine of this run, and what its engines took may \
             be held until the process ends"
        );
        // One that another program leaves too little for is refused as well, and before the first engine too.
        assert_eq!(sweep(Room::on(machine(&[112 * GIB, 20 * GIB])), 4).0, 1);
        assert_eq!(sweep(Room::on(machine(&[])), 4).0, 0);
    }

    #[test]
    fn a_machine_that_gets_its_memory_back_takes_any_number() {
        assert_eq!(sweep(Room::on(machine(&[41 * GIB; 9])), 9), (9, None));
        // Every engine is held against what is available then, and not against what the ones before it took.
        assert_eq!(sweep(Room::on(machine(&[112 * GIB, 41 * GIB, 112 * GIB])), 3), (3, None));
    }

    /// The reference backend maps the weights and takes the rest when it is written to.
    #[test]
    fn what_comes_with_use_needs_no_more_than_the_spare() {
        let mut room = Room::on(machine(&[7 * GIB, 6 * GIB, 6 * GIB - 1]));
        let lazy = Plan { comes_with_use: true, ..ENGINE };
        assert!(room.admit(&lazy).is_ok() && room.admit(&lazy).is_ok());
        let says = room.admit(&lazy).unwrap_err().message;
        assert!(says.starts_with("not enough memory for another engine: 6.00 GiB have to stay free, and 6.00 GiB are available; it was 7.00 GiB"), "{says}");
    }

    /// Neither another process nor an idle machine would help there.
    #[test]
    fn an_engine_that_this_machine_never_fits_is_told_so() {
        let too_small = "; this machine is too small for it, and a smaller --max-context or --ram-tier takes less";
        for comes_with_use in [false, true] {
            let mut room = Room::on(machine(&[112 * GIB, 78 * GIB, 120 * GIB]));
            assert!(room.admit(&Plan { comes_with_use, ..ENGINE }).is_ok());
            let large = Plan { ram_tier: 81 * GIB, comes_with_use, ..ENGINE };
            for _ in 0..2 {
                let f = room.admit(&Plan { ram_tier: 200 * GIB, ..large }).unwrap_err();
                assert!(
                    f.code == OUT_OF_MEMORY && f.message.starts_with("not enough memory for another engine: ") && f.message.ends_with(too_small),
                    "{}",
                    f.message
                );
            }
            // To the byte: what an idle machine has room for is a matter of what else uses it.
            let fits = Plan { ram_tier: 114 * GIB - ENGINE.total(), ..large };
            let says = |plan: &Plan| Room::on(machine(&[GIB])).admit(plan).unwrap_err().message;
            assert!(says(&fits).contains("; stop what else uses the memory"), "{}", says(&fits));
            let weights = if comes_with_use { ENGINE.weights } else { 0 };
            assert!(says(&Plan { ram_tier: fits.ram_tier + weights + 1, ..fits }).ends_with(too_small));
        }
    }

    #[test]
    fn a_machine_that_does_not_say_lets_every_engine_in() {
        assert_eq!(sweep(Room::on(|| None), 9), (9, None));
        assert!(Room::on(|| None).admit(&Plan { weights: u64::MAX, ..ENGINE }).is_ok());
    }

    #[test]
    fn too_much_is_not_taken_for_little() {
        let endless = Plan { weights: u64::MAX, slots: u64::MAX, ..ENGINE };
        assert_eq!(Room::on(machine(&[120 * GIB])).admit(&endless).unwrap_err().code, OUT_OF_MEMORY);
    }
}
