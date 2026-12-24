//! The hook for panics. It belongs to the whole process, so this file has one test.
use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};
use std::sync::{Arc, Barrier};

use sparkplug_core::panics::excused;
use sparkplug_core::telemetry::Telemetry;
use sparkplug_diag::{count_panics, fault, panics, Where};

/// Not known at compile time, or the compiler puts it into the message.
fn words() -> String {
    std::hint::black_box("the words of a request, naïve ones".to_string())
}

fn on_thread(name: &str, f: impl FnOnce() + Send + 'static) {
    let thread = std::thread::Builder::new().name(name.into()).spawn(f).unwrap();
    assert!(thread.join().is_err(), "{name} was to panic");
}

#[test]
fn a_panic_is_counted_and_noted_without_the_words_of_a_request() {
    // The hook that was there before still runs. This one says nothing of the panics that are meant.
    static BEFORE: AtomicUsize = AtomicUsize::new(0);
    let print = std::panic::take_hook();
    let test = std::thread::current().id();
    std::panic::set_hook(Box::new(move |info| {
        BEFORE.fetch_add(1, SeqCst);
        if std::thread::current().id() == test {
            print(info);
        }
    }));
    assert_eq!(panics(), Default::default());
    let told: Arc<[AtomicUsize; 3]> = Arc::default();
    let counters = told.clone();
    count_panics(move |place| {
        counters[place as usize].fetch_add(1, SeqCst);
    });
    count_panics(|_| unreachable!("the second call changes nothing"));

    on_thread("sparkplug-engine", || panic!("no slot is free"));
    on_thread("sparkplug-trace", || panic!("no room for {}", words()));
    let runtime = tokio::runtime::Builder::new_multi_thread().worker_threads(2).enable_all().build().unwrap();
    let handler = runtime.block_on(async { tokio::spawn(async { words().parse::<u32>().map_err(|_| words()).unwrap() }).await });
    assert!(handler.unwrap_err().is_panic());

    let p = panics();
    assert_eq!((p.engine, p.http, p.background), (1, 1, 1));
    let seen: Vec<_> = p.last.iter().map(|n| (n.place, n.thread.as_str(), n.message.as_str())).collect();
    assert_eq!(seen[0], (Where::Engine, "sparkplug-engine", "no slot is free"));
    assert_eq!(seen[1], (Where::Background, "sparkplug-trace", "(it has arguments, which may be the words of a request)"));
    assert_eq!((seen[2].0, seen[2].2), (Where::Http, "called `Result::unwrap()` on an `Err` value (…)"));
    let here = p.last[0].at.strip_prefix("crates/sparkplug-diag/tests/panics.rs:").unwrap();
    assert!(here.split(':').all(|n| n.parse::<u32>().is_ok()), "{here}");
    assert!(p.last[0].unix_ms > 1_750_000_000_000);

    // What the standard library says itself, in this version of it.
    let zero = std::hint::black_box(0usize);
    on_thread("a", move || assert_eq!(vec![1, 2, 3][zero + 7], 0));
    on_thread("b", move || drop(words()[..zero + 27].to_string()));
    on_thread("c", move || drop(words()[..zero + 900].to_string()));
    on_thread("d", move || assert_eq!(words(), "", "{}", words()));
    on_thread("e", move || drop(vec![1u8; zero + 3][zero + 2..zero + 9].to_vec()));
    on_thread("f", move || std::panic::panic_any(zero));
    on_thread("g", move || unreachable!("{}", words()));
    let p = panics();
    let last: Vec<&str> = p.last.iter().map(|n| n.message.as_str()).collect();
    assert_eq!(last.len(), 8, "the last eight of ten");
    let expected = [
        "called `Result::unwrap()`",
        "index out of bounds: the len is 3 but the index is 7",
        // These have the whole text in them, or a part of it. Later versions also say which end it was.
        "byte index 27 is not a char boundary (…)",
        "byte index 900 is out of bounds",
        "assertion `left == right` failed (…)",
        "range end index 9 out of range for slice of length 3",
        "a value that is no text",
        "internal error: entered unreachable code (…)",
    ];
    for (message, start) in last.iter().zip(expected) {
        assert!(message.strip_prefix("end ").unwrap_or(message).starts_with(start), "{message}");
        assert!(!message.contains("words of a request,") && !message.contains("naïve"), "{message}");
    }
    assert_eq!((p.engine, p.http, p.background), (1, 1, 8));
    assert_eq!(told.each_ref().map(|n| n.load(SeqCst)), [1, 1, 8]);
    assert_eq!(BEFORE.load(SeqCst), 10);

    let fault: serde_json::Value = serde_json::from_slice(&fault("it stopped", &Telemetry::default()).bytes).unwrap();
    assert_eq!((&fault["panics"]["background"], fault["panics"]["last"].as_array().unwrap().len()), (&8.into(), 8));
    assert_eq!(fault["panics"]["last"][7]["message"], "internal error: entered unreachable code (…)");
    assert!(!fault.to_string().contains("naïve"));
    println!("{}", serde_json::to_string_pretty(&fault["panics"]).unwrap());

    // A library that panics over a client's file: no count, no note, nothing printed. What the same thread does before
    // and after it, and another one while the library runs, is counted, noted and printed as ever.
    let both = Arc::new(Barrier::new(2));
    let theirs = both.clone();
    let decoder = std::thread::Builder::new().name("tokio-decoder".into()).spawn(move || {
        assert!(std::panic::catch_unwind(|| panic!("before the library")).is_err());
        let over_a_file = excused(|| {
            theirs.wait();
            // The other thread panics here.
            theirs.wait();
            panic!("over a damaged file")
        });
        assert_eq!(over_a_file, None::<()>);
        assert_eq!(excused(|| 7), Some(7));
        panic!("behind the library");
    });
    both.wait();
    on_thread("tokio-other", || panic!("beside the library"));
    both.wait();
    assert!(decoder.unwrap().join().is_err());
    let p = panics();
    assert_eq!((p.engine, p.http, p.background), (1, 4, 8));
    assert_eq!(told.each_ref().map(|n| n.load(SeqCst)), [1, 4, 8]);
    assert_eq!(BEFORE.load(SeqCst), 13);
    let last: Vec<_> = p.last[5..].iter().map(|n| (n.place, n.message.as_str())).collect();
    assert_eq!(last, ["before the library", "beside the library", "behind the library"].map(|message| (Where::Http, message)));
}
