//! Panics that say something about a file and not about this program: the libraries that decode a client's pictures
//! panic over some damaged ones. Whoever calls such a library refuses the file, and the panic is none of those that
//! `sparkplug_panics_total` counts, or anybody who may send a request could raise that.
use std::cell::Cell;
use std::panic::{catch_unwind, AssertUnwindSafe};

thread_local! {
    /// This thread is in a library that may panic, and has not yet.
    static EXCUSED: Cell<bool> = const { Cell::new(false) };
}

/// Runs `library`, and nothing but a library over what a client has sent: code of this program that panics is a bug.
/// `None`: it panicked. What it worked on may be half changed.
pub fn excused<T>(library: impl FnOnce() -> T) -> Option<T> {
    let outer = EXCUSED.replace(true);
    let made = catch_unwind(AssertUnwindSafe(library));
    EXCUSED.set(outer);
    made.ok()
}

/// For the panic hook: whether the panic it runs for is excused. Only the first one of a call is. If there is another
/// one while that unwinds, the process is about to end, and that has to be said.
pub fn take_excuse() -> bool {
    EXCUSED.replace(false)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_panic_is_excused_and_only_on_the_thread_that_is_in_the_library() {
        assert!(!take_excuse());
        let made = excused(|| {
            assert!(!std::thread::spawn(take_excuse).join().unwrap(), "another thread at the same time");
            assert_eq!(excused(|| 7), Some(7));
            [take_excuse(), take_excuse()]
        });
        assert_eq!(made, Some([true, false]), "the one inside has not taken it");
        assert_eq!(excused(|| ()), Some(()));
        assert!(!take_excuse(), "it ends with the call");
        // `resume_unwind` is a panic that no hook hears of.
        assert_eq!(excused(|| std::panic::resume_unwind(Box::new(()))), None::<()>);
        assert!(!take_excuse(), "and with a panic");
    }
}
