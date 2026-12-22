//! What the shelf tells the log. Which events are of interest is remembered for the whole process, so this file has
//! one test.
mod common;

use std::io::Write;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use common::{meta, part};
use sparkplug_diag::{Part, Reason, Redactor, Shelf};

/// What `f` writes to the log.
fn log_of<T>(f: impl FnOnce() -> T) -> (T, String) {
    #[derive(Clone)]
    struct Log(Arc<Mutex<Vec<u8>>>);
    impl Write for Log {
        fn write(&mut self, data: &[u8]) -> std::io::Result<usize> {
            self.0.lock().unwrap().extend(data);
            Ok(data.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    let log = Log(Arc::default());
    let to = log.clone();
    let subscriber = tracing_subscriber::fmt().with_ansi(false).with_writer(move || to.clone()).finish();
    let result = tracing::subscriber::with_default(subscriber, f);
    let text = String::from_utf8(log.0.lock().unwrap().clone()).unwrap();
    (result, text)
}

#[test]
fn a_directory_that_cannot_be_written_is_a_line_in_the_log() {
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("file");
    std::fs::write(&file, "").unwrap();
    let soon = Instant::now() + Duration::from_secs(30);
    let put = |shelf: Shelf, parts: Vec<Part>| log_of(|| shelf.put(parts, &meta(Reason::Asked), &Redactor::new(), soon));
    let (result, log) = put(Shelf::new(file.join("bundles")), vec![]);
    assert_eq!(result, None);
    assert!(log.lines().count() == 1 && log.contains(" WARN ") && log.contains("no diagnostic bundle was written") && log.contains("file/bundles"), "{log}");
    // A part that cannot be written leaves no file either.
    let (result, log) = put(Shelf::new(dir.path()), vec![part("../up", "")]);
    assert_eq!((result, std::fs::read_dir(dir.path()).unwrap().count()), (None, 1));
    assert!(log.lines().count() == 1 && log.contains("a bundle cannot hold"), "{log}");
    // Nor does one that comes too late.
    let (result, log) = log_of(|| Shelf::new(dir.path()).put(vec![], &meta(Reason::Asked), &Redactor::new(), Instant::now()));
    assert_eq!((result, std::fs::read_dir(dir.path()).unwrap().count()), (None, 1));
    assert!(log.lines().count() == 1 && log.contains(" WARN ") && log.contains("the time for it is over"), "{log}");
    // And where it worked, the log says where it is.
    let (result, log) = put(Shelf::new(dir.path()), vec![]);
    assert!(log.lines().count() == 1 && log.contains(" INFO ") && log.contains(result.unwrap().to_str().unwrap()), "{log}");
}
