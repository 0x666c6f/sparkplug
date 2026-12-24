//! Counts the panics of the process and remembers the last ones. A server outlives most of them: the thread of
//! the engine and the handlers catch theirs.
use std::collections::VecDeque;
use std::panic::PanicHookInfo;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, MutexGuard, Once};

/// How many panics are remembered. All are counted.
const REMEMBERED: usize = 8;
const MAX_MESSAGE: usize = 200;

/// Whose panic it was.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Where {
    /// The thread that computes, or one that draws tokens for it, whose panics go on there: every request is
    /// affected.
    Engine,
    /// A handler or another task of the async runtime: one connection is.
    Http,
    /// Any other thread.
    Background,
}

impl Where {
    /// The value of the label `where` of `sparkplug_panics_total`.
    pub fn name(self) -> &'static str {
        match self {
            Where::Engine => "engine",
            Where::Http => "http",
            Where::Background => "background",
        }
    }

    fn of_thread(name: &str) -> Where {
        if ["sparkplug-engine", "sparkplug-draw"].contains(&name) {
            Where::Engine
        } else if name.starts_with("tokio-") {
            Where::Http
        } else {
            Where::Background
        }
    }
}

/// One panic.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PanicNote {
    pub place: Where,
    pub thread: String,
    /// As it stands in the source. What was put into it stays out, since that may be the words of a request.
    pub message: String,
    /// `file:line:column`.
    pub at: String,
    pub unix_ms: u64,
}

/// What [`count_panics`] has seen.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Panics {
    pub engine: u64,
    pub http: u64,
    pub background: u64,
    /// The last eight, oldest first.
    pub last: Vec<PanicNote>,
}

static COUNTS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
static LAST: Mutex<VecDeque<PanicNote>> = Mutex::new(VecDeque::new());

fn last() -> MutexGuard<'static, VecDeque<PanicNote>> {
    LAST.lock().unwrap_or_else(|e| e.into_inner())
}

/// The panics so far; none without [`count_panics`].
pub fn panics() -> Panics {
    let [engine, http, background] = [0, 1, 2].map(|i| COUNTS[i].load(Relaxed));
    Panics { engine, http, background, last: last().iter().cloned().collect() }
}

/// Counts every panic from now on, tells `also` of it, and then does what was done before, which is to
/// print it. To be called once, at the start; a second call changes nothing. Nothing is done for a panic that is
/// [`excused`](sparkplug_core::panics::excused): that of a library over a client's damaged file.
///
/// `also` is for a counter: it runs within the panic and must neither panic nor wait. Where the engine counts its
/// own panics, leave out [`Where::Engine`].
pub fn count_panics(also: impl Fn(Where) + Send + Sync + 'static) {
    static SET: Once = Once::new();
    SET.call_once(|| {
        let before = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            if sparkplug_core::panics::take_excuse() {
                return;
            }
            let note = note(info);
            COUNTS[note.place as usize].fetch_add(1, Relaxed);
            also(note.place);
            {
                let mut last = last();
                if last.len() == REMEMBERED {
                    last.pop_front();
                }
                last.push_back(note);
            }
            before(info);
        }));
    });
}

fn note(info: &PanicHookInfo<'_>) -> PanicNote {
    let thread = std::thread::current();
    let thread = thread.name().unwrap_or("unnamed");
    let payload = info.payload();
    let message = match (payload.downcast_ref::<&'static str>(), payload.downcast_ref::<String>()) {
        (Some(text), _) => text.chars().take(MAX_MESSAGE).collect(),
        (_, Some(text)) => without_arguments(text),
        _ => "a value that is no text".into(),
    };
    let at = info.location().map_or("unknown".into(), |l| format!("{}:{}:{}", in_the_source(l.file()), l.line(), l.column()));
    let unix_ms = crate::unix_time().as_millis() as u64;
    PanicNote { place: Where::of_thread(thread), thread: thread.into(), message, at, unix_ms }
}

/// A message arrives with everything in its place, and nobody can tell what was put there. Those of the
/// standard library are known: up to here their text is fixed, but for numbers. Its versions do not all say the same, so
/// some are here twice: a string that was cut in the wrong place had no `start` and no `end` before its index, and all of
/// its text behind it.
fn without_arguments(text: &str) -> String {
    const FIXED: [(&str, &str); 17] = [
        ("called `Result::unwrap()` on an `Err` value", ": "),
        ("called `Result::unwrap_err()` on an `Ok` value", ": "),
        ("assertion `left == right` failed", ""),
        ("assertion `left != right` failed", ""),
        ("assertion `left matches right` failed", ""),
        ("internal error: entered unreachable code", ": "),
        ("not yet implemented", ": "),
        ("not implemented", ": "),
        ("failed to spawn thread", ": "),
        ("byte index # is not a char boundary", "; "),
        ("start byte index # is not a char boundary", "; "),
        ("end byte index # is not a char boundary", "; "),
        ("byte index # is out of bounds", " of "),
        ("begin <= end (# <= #)", " when slicing "),
        ("slice index starts at # but ends at #", ""),
        ("already borrowed", ": "),
        ("already mutably borrowed", ": "),
    ];
    const NUMBERS: [&str; 15] = [
        "index out of bounds: the len is # but the index is #",
        "range end index # out of range for slice of length #",
        "range start index # out of range for slice of length #",
        "copy_from_slice: source slice length (#) does not match destination slice length (#)",
        "start byte index # is out of bounds for string of length #",
        "end byte index # is out of bounds for string of length #",
        "byte range starts at # but ends at #",
        "insertion index (is #) should be <= len (is #)",
        "removal index (is #) should be < len (is #)",
        "swap_remove index (is #) should be < len (is #)",
        "`at` split index (is #) should be <= len (is #)",
        "RefCell already borrowed",
        "RefCell already mutably borrowed",
        "overflow when subtracting durations",
        "no entry found for key",
    ];
    if let Some((_, "")) = NUMBERS.iter().find_map(|n| matches(text, n)) {
        return text.into();
    }
    match FIXED.iter().find_map(|(fixed, then)| matches(text, fixed).filter(|(_, rest)| rest.is_empty() || rest.starts_with(then))) {
        Some((start, "")) => start.into(),
        Some((start, _)) => format!("{start} (…)"),
        None => "(it has arguments, which may be the words of a request)".into(),
    }
}

/// Splits `text` behind `pattern`, in which `#` is a number.
fn matches<'t>(text: &'t str, pattern: &str) -> Option<(&'t str, &'t str)> {
    let mut rest = text;
    for (i, fixed) in pattern.split('#').enumerate() {
        if i > 0 {
            let digits = rest.bytes().take_while(u8::is_ascii_digit).count();
            rest = rest.get(digits..).filter(|_| digits > 0)?;
        }
        rest = rest.strip_prefix(fixed)?;
    }
    Some((&text[..text.len() - rest.len()], rest))
}

/// The file without the directories of whoever has built it: `tokio-1.55.0/src/…`, `library/core/src/…`.
fn in_the_source(file: &str) -> &str {
    if let Some((_, below)) = file.split_once("/registry/src/") {
        return below.split_once('/').map_or(below, |(_, f)| f);
    }
    for of_ours in ["/library/", "/crates/"] {
        if let Some(at) = file.find(of_ours).filter(|_| file.starts_with('/')) {
            return &file[at + 1..];
        }
    }
    file
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arguments_of_a_message_stay_out() {
        for (text, kept) in [
            ("index out of bounds: the len is 3 but the index is 12", "index out of bounds: the len is 3 but the index is 12"),
            ("range end index 9 out of range for slice of length 4", "range end index 9 out of range for slice of length 4"),
            ("called `Result::unwrap()` on an `Err` value: \"my words\"", "called `Result::unwrap()` on an `Err` value (…)"),
            ("assertion `left == right` failed: my words\n  left: 1\n right: 2", "assertion `left == right` failed (…)"),
            ("assertion `left == right` failed\n  left: \"my\"\n right: \"words\"", "assertion `left == right` failed (…)"),
            ("byte index 3 is not a char boundary; it is inside 'é' (bytes 2..4) of `my words`", "byte index 3 is not a char boundary (…)"),
            ("byte index 30 is out of bounds of `my words`", "byte index 30 is out of bounds (…)"),
            ("internal error: entered unreachable code: my words", "internal error: entered unreachable code (…)"),
            // As later versions of the standard library have it.
            ("end byte index 3 is not a char boundary; it is inside 'é' (bytes 2..4 of string)", "end byte index 3 is not a char boundary (…)"),
            ("start byte index 3 is not a char boundary; it is inside 'é' (bytes 2..4 of string)", "start byte index 3 is not a char boundary (…)"),
            ("end byte index 30 is out of bounds for string of length 12", "end byte index 30 is out of bounds for string of length 12"),
            ("byte range starts at 5 but ends at 1", "byte range starts at 5 but ends at 1"),
            ("removal index (is 9) should be < len (is 3)", "removal index (is 9) should be < len (is 3)"),
            ("RefCell already borrowed", "RefCell already borrowed"),
            ("already borrowed: BorrowMutError", "already borrowed (…)"),
            ("the tokenizer: my words", "(it has arguments, which may be the words of a request)"),
            // Not what the standard library says, although it begins like it.
            ("index out of bounds: the len is 3 but the index is 12, my words", "(it has arguments, which may be the words of a request)"),
            ("byte index my words", "(it has arguments, which may be the words of a request)"),
            ("end byte index 30 is out of bounds for string of length 12, my words", "(it has arguments, which may be the words of a request)"),
            ("RefCell already borrowed by my words", "(it has arguments, which may be the words of a request)"),
            ("index out of bounds: the len is  but the index is 12", "(it has arguments, which may be the words of a request)"),
        ] {
            assert_eq!(without_arguments(text), kept);
        }
    }

    #[test]
    fn a_file_is_named_without_the_directories_around_it() {
        for (file, short) in [
            ("crates/sparkplug-core/src/engine/mod.rs", "crates/sparkplug-core/src/engine/mod.rs"),
            ("/home/me/sparkplug/crates/sparkplug-core/src/lib.rs", "crates/sparkplug-core/src/lib.rs"),
            ("/home/me/.cargo/registry/src/index.crates.io-1949cf8c6b5b557f/tokio-1.55.0/src/task/spawn.rs", "tokio-1.55.0/src/task/spawn.rs"),
            ("/rustc/0123456789abcdef/library/core/src/option.rs", "library/core/src/option.rs"),
        ] {
            assert_eq!(in_the_source(file), short);
        }
    }

    #[test]
    fn a_thread_says_whose_panic_it_is() {
        for (thread, place) in [
            ("sparkplug-engine", "engine"),
            ("sparkplug-draw", "engine"),
            ("tokio-rt-worker", "http"),
            ("sparkplug-trace", "background"),
            ("main", "background"),
        ] {
            assert_eq!(Where::of_thread(thread).name(), place);
        }
    }
}
