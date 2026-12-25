//! Cargo runs no test of a build script. As a module of this one, `build.rs` has its own run: those of
//! the machine-code check every kernel object goes through.
#[allow(dead_code, clippy::items_after_test_module)]
#[path = "../build.rs"]
mod build_script;

#[test]
fn the_job_limit_keeps_every_source_and_reports_failures_in_order() {
    use std::collections::HashSet;
    use std::sync::Mutex;

    let sources = [0, 1, 2, 3, 4, 5];
    for limit in [1, 2, 8] {
        let workers = Mutex::new(HashSet::new());
        let seen = Mutex::new(Vec::new());
        let failures = build_script::run_jobs(&sources, limit, |&i| {
            workers.lock().unwrap().insert(std::thread::current().id());
            seen.lock().unwrap().push(i);
            (i % 2 == 0).then(|| i.to_string())
        });
        assert!(workers.into_inner().unwrap().len() <= limit);
        let mut seen = seen.into_inner().unwrap();
        seen.sort_unstable();
        assert_eq!(seen, sources);
        assert_eq!(failures, ["0", "2", "4"]);
    }
}
