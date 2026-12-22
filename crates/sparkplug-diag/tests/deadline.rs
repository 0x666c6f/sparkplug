//! A bundle that is not ready in time. This looks at the threads of the process, so the file has one test.
mod common;

use std::time::{Duration, Instant};

use common::{meta, part};
use sparkplug_diag::{Reason, Redactor, Shelf};

/// Whether a thread of the shelf is at work. The kernel keeps 15 letters of a name.
fn at_work() -> bool {
    let threads = std::fs::read_dir("/proc/self/task").unwrap().flatten();
    threads.filter_map(|t| std::fs::read_to_string(t.path().join("comm")).ok()).any(|name| name.trim() == "sparkplug-bundl")
}

#[test]
fn a_deadline_that_has_passed_leaves_nothing_behind() {
    let dir = tempfile::tempdir().unwrap();
    let is_empty = || std::fs::read_dir(dir.path()).unwrap().next().is_none();
    let put = |parts, deadline| Shelf::new(dir.path()).put(parts, &meta(Reason::Asked), &Redactor::new(), deadline);
    assert_eq!(put(vec![part("a", "b")], Instant::now()), None);
    assert!(is_empty() && !at_work());

    // Those that pass while the file is written: going over 48 MB takes longer. On a busy machine the thread may not
    // have begun after 10 ms, and gets more time in the next round.
    for ms in [1, 3, 10, 30, 100, 100, 100, 100, 100] {
        let parts = vec![part("a", vec![b'x'; 24 << 20]), part("b", vec![b'='; 24 << 20])];
        assert_eq!(put(parts, Instant::now() + Duration::from_millis(ms)), None);
        if ms < 10 {
            continue;
        }
        let begin = Instant::now();
        let until = |done: &dyn Fn() -> bool| {
            while !done() && begin.elapsed() < Duration::from_secs(30) {
                std::thread::sleep(Duration::from_millis(1));
            }
            begin.elapsed()
        };
        let (gone, through) = (until(&is_empty), until(&|| !at_work()));
        assert!(is_empty(), "after {ms} ms");
        // The process may end here, so the file must not wait for the thread that writes and still has much to do.
        if through > Duration::from_millis(20) && gone < through / 2 {
            return;
        }
    }
    panic!("the unfinished file was left to the thread that writes it");
}
