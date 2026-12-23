//! The directory with the last bundles.
mod common;

use std::ffi::OsStr;
use std::fs::File;
use std::io::Write;
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::PermissionsExt;
use std::path::Path;
use std::time::{Duration, Instant, SystemTime};

use common::{full_ring, meta, part};
use sparkplug_diag::{read, trace, Meta, Reason, Redactor, Shelf};

fn soon() -> Instant {
    Instant::now() + Duration::from_secs(30)
}

fn at(unix_ms: u64) -> Meta {
    Meta { created_unix_ms: unix_ms, ..meta(Reason::Asked) }
}

/// The names in a directory, hidden ones too.
fn names(dir: &Path) -> Vec<String> {
    let mut names: Vec<String> = std::fs::read_dir(dir).unwrap().map(|e| e.unwrap().file_name().into_string().unwrap()).collect();
    names.sort();
    names
}

#[test]
fn a_bundle_of_three_megabytes_is_on_disk_in_a_fifth_of_a_second() {
    let dir = tempfile::tempdir().unwrap();
    let shelf = Shelf::new(dir.path());
    // The trace of a full ring is nearly all of it.
    let trace = trace(&full_ring(), &[("runtime_profile", "balanced")]);
    let config = r#"{"api_key": "a key of 16 or more"}"#;
    let parts = vec![part("snapshot.json", include_str!("data/snapshot.json")), trace, part("config.json", config)];
    let bytes: usize = parts.iter().map(|p| p.bytes.len()).sum();
    assert!((3_000_000..4_000_000).contains(&bytes), "{bytes}");
    let redactor = Redactor::new().home("/home/ada").host("dgx-lab7").secret("another key of 16");

    // A disk that something else keeps busy takes a second for any file. So there is a plain one before and after each
    // bundle, written in the same steps, and the time that the disk needs for that is not counted.
    let plain = |bytes: &[u8]| {
        let (begin, new) = (Instant::now(), dir.path().join("new"));
        let mut file = File::create(&new).unwrap();
        file.write_all(bytes).and_then(|()| file.sync_all()).unwrap();
        std::fs::rename(new, dir.path().join("plain")).unwrap();
        File::open(dir.path()).and_then(|d| d.sync_all()).unwrap();
        begin.elapsed()
    };
    // Five times, or for half a minute until one was fast enough.
    let fast = |(bundle, plain): &(Duration, Duration)| *bundle < *plain + Duration::from_millis(200);
    let (start, mut before, mut times) = (Instant::now(), plain(&vec![1; bytes]), vec![]);
    while times.len() < 5 || start.elapsed() < Duration::from_secs(30) && !times.iter().any(fast) {
        let parts = parts.clone();
        let begin = Instant::now();
        let path = shelf.put(parts, &at(times.len() as u64), &redactor, soon()).unwrap();
        let bundle = begin.elapsed();
        let written = std::fs::read(path).unwrap();
        assert_eq!(read(&written[..]).unwrap().parts().count(), 3);
        let after = plain(&written);
        times.push((bundle, before.max(after)));
        before = after;
    }
    println!("{bytes} bytes, a bundle and a plain file: {times:?}");
    assert!(times.iter().any(fast), "too slow, or the machine is too busy to tell: {times:?}");
}

#[test]
fn the_newest_five_stay() {
    let dir = tempfile::tempdir().unwrap();
    let shelf = Shelf::new(dir.path().join("a/b"));
    let put = |ms: u64| shelf.put(vec![part("a", "b")], &at(ms), &Redactor::new(), soon()).unwrap();
    let name = |ms: u64| at(ms).file_name();
    for ms in 1000..1007 {
        assert_eq!(put(ms), shelf.dir.join(name(ms)));
    }
    assert_eq!(names(&shelf.dir), [1002, 1003, 1004, 1005, 1006].map(name));
    // The clock was set back: the new one is the oldest by its name, and still the one that is wanted.
    put(5);
    assert_eq!(names(&shelf.dir), [5, 1003, 1004, 1005, 1006].map(name));
    // Two at the same time are two.
    let second = put(1006);
    assert!(second.to_str().unwrap().ends_with("-6d795e7-2.tar.gz") && names(&shelf.dir).contains(&name(1006)), "{second:?}");
    assert_eq!(names(&shelf.dir).len(), 5);
    let mode = |path: &Path| std::fs::metadata(path).unwrap().permissions().mode() & 0o777;
    assert_eq!((mode(&second), mode(&shelf.dir)), (0o600, 0o700), "for the user alone");

    let one = Shelf { keep: 0, ..shelf.clone() };
    one.put(vec![], &at(2000), &Redactor::new(), soon()).unwrap();
    assert_eq!(names(&shelf.dir), [name(2000)]);
}

/// By its name the second one comes before the first: `-` is less than `.`.
#[test]
fn of_two_in_one_millisecond_the_first_goes_first() {
    let dir = tempfile::tempdir().unwrap();
    let shelf = Shelf { dir: dir.path().into(), keep: 2 };
    let put = |ms: u64| shelf.put(vec![part("a", "b")], &at(ms), &Redactor::new(), soon()).unwrap();
    let [first, second, next] = [1006, 1006, 1007].map(put);
    assert_eq!(names(dir.path()).into_iter().map(|n| dir.path().join(n)).collect::<Vec<_>>(), [second, next]);
    assert!(!first.exists());
}

/// A fault and a person who asks, or two servers with one directory, in the same millisecond.
#[test]
fn those_that_come_at_once_are_all_kept() {
    let dir = tempfile::tempdir().unwrap();
    let shelf = Shelf { dir: dir.path().into(), keep: 100 };
    for round in 0..12 {
        let together = std::sync::Barrier::new(6);
        let put = |i: usize| {
            together.wait();
            shelf.put(vec![part("a", format!("{round} {i}"))], &at(round), &Redactor::new(), soon()).unwrap()
        };
        std::thread::scope(|s| {
            let threads: Vec<_> = (0..6).map(|i| s.spawn(move || (i, put(i)))).collect();
            for (i, path) in threads.into_iter().map(|t| t.join().unwrap()) {
                let bundle = read(File::open(&path).unwrap()).unwrap();
                assert_eq!(bundle.part("a"), Some(format!("{round} {i}").as_bytes()), "{path:?}");
            }
        });
    }
    let names = names(dir.path());
    assert_eq!((names.len(), names.iter().all(|n| n.starts_with("sparkplug-bundle-"))), (72, true), "{names:?}");
}

#[test]
fn files_of_others_stay_and_what_was_cut_off_goes() {
    let dir = tempfile::tempdir().unwrap();
    let old = SystemTime::now() - Duration::from_secs(300);
    for (name, is_old) in [("notes.txt", true), (".sparkplug-bundle-1-0", true), (".sparkplug-bundle-2-0", false), ("sparkplug-bundle-mine.zip", true)] {
        let file = File::create(dir.path().join(name)).unwrap();
        if is_old {
            file.set_modified(old).unwrap();
        }
    }
    Shelf::new(dir.path()).put(vec![part("a", "b")], &at(9), &Redactor::new(), soon()).unwrap();
    // The second one may still be written by another server.
    assert_eq!(names(dir.path()), [".sparkplug-bundle-2-0", "notes.txt", &at(9).file_name(), "sparkplug-bundle-mine.zip"]);
}

/// Somebody may keep a bundle for longer under a name of their own, open one in an editor, or fetch one from another machine.
#[test]
fn what_only_looks_like_a_bundle_neither_goes_nor_counts() {
    let dir = tempfile::tempdir().unwrap();
    let mine = [
        ".sparkplug-bundle-19700101T000000.001Z-6d795e7.tar.gz.swp",
        ".sparkplug-bundle-notes",
        "sparkplug-bundle-19700101T000000.001Z-6d795e7-before.tar.gz",
        "sparkplug-bundle-before-the-update.tar.gz",
    ];
    for name in mine {
        File::create(dir.path().join(name)).unwrap().set_modified(SystemTime::UNIX_EPOCH).unwrap();
    }
    std::fs::create_dir(dir.path().join("sparkplug-bundle-unpacked.tar.gz")).unwrap();
    // One whose name is no text.
    let odd = dir.path().join(OsStr::from_bytes(b"sparkplug-bundle-19700101T000000.001Z-\xff.tar.gz"));
    File::create(&odd).unwrap();
    let shelf = Shelf { dir: dir.path().into(), keep: 2 };
    let put = |ms: u64| shelf.put(vec![part("a", "b")], &at(ms), &Redactor::new(), soon()).unwrap();
    for ms in 1000..1004 {
        put(ms);
    }
    let mut expected: Vec<String> =
        mine.iter().map(|n| n.to_string()).chain(["sparkplug-bundle-unpacked.tar.gz".into()]).chain([1002, 1003].map(|ms| at(ms).file_name())).collect();
    expected.sort();
    std::fs::remove_file(odd).expect("it is still there");
    assert_eq!(names(dir.path()), expected);
}

/// A machine that had the wrong time while its server was killed.
#[test]
fn a_file_from_the_future_is_forgotten_as_well() {
    let dir = tempfile::tempdir().unwrap();
    let now = SystemTime::now();
    for (name, ahead) in [(".sparkplug-bundle-3-1-0", 86_400), (".sparkplug-bundle-4-1-0", 20)] {
        File::create(dir.path().join(name)).unwrap().set_modified(now + Duration::from_secs(ahead)).unwrap();
    }
    Shelf::new(dir.path()).put(vec![part("a", "b")], &at(9), &Redactor::new(), soon()).unwrap();
    // The other may have been written a moment ago, when the clock was a little ahead.
    assert_eq!(names(dir.path()), [".sparkplug-bundle-4-1-0", &at(9).file_name()]);
}

/// A directory in which files can be made and not listed, and one that cannot be made at all. Root may do both.
#[test]
fn a_directory_with_few_rights_does_no_harm() {
    let dir = tempfile::tempdir().unwrap();
    let rights = |path: &Path, mode: u32| std::fs::set_permissions(path, std::fs::Permissions::from_mode(mode)).unwrap();
    let put = |dir: &Path| Shelf::new(dir).put(vec![part("a", "b")], &at(9), &Redactor::new(), soon());
    rights(dir.path(), 0o300);
    let path = put(dir.path());
    rights(dir.path(), 0o500);
    let below = put(&dir.path().join("bundles"));
    let root = File::create(dir.path().join("x")).is_ok();
    rights(dir.path(), 0o700);
    assert_eq!(path.map(|p| read(File::open(p).unwrap()).unwrap().parts().count()), Some(1));
    assert_eq!(below.is_some(), root);
}
