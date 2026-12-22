//! The `#[repr(C)]` mirrors of `sparkplug_tp::verbs::ffi` against the `<infiniband/verbs.h>` of
//! this machine: every size and offset that `ffi::layout()` computes, and every constant that
//! `ffi::constants()` lists, becomes one `_Static_assert`, and the C compiler checks them all
//! (`cc -fsyntax-only`). A mirror that drifts
//! from the header fails here with the C type and the member named, before any pointer crosses
//! the FFI boundary.
//!
//! Needs a C compiler (`$CC`, else `cc`) and the rdma-core headers (`libibverbs-dev` or
//! `rdma-core-devel`). Without them the test says so on stderr and passes: the numbers measured on
//! Spark A stay pinned by the unit test in `src/verbs/ffi.rs`. Set `SPARKPLUG_TP_REQUIRE_VERBS_H=1`
//! to make a missing compiler or header a failure instead.

/// So that a run without the feature says what it left out.
#[cfg(not(all(target_os = "linux", feature = "rdma")))]
#[test]
fn skipped_without_the_rdma_feature() {
    eprintln!("skipped: the verbs mirrors against the installed header, which needs `--features rdma`");
}

#[cfg(all(target_os = "linux", feature = "rdma"))]
mod installed_header {
    use sparkplug_tp::verbs::ffi::{constants, layout};
    use std::fmt::Write as _;
    use std::path::{Path, PathBuf};
    use std::process::{Command, Output};

    fn compiler() -> String {
        std::env::var("CC").ok().filter(|cc| !cc.trim().is_empty()).unwrap_or_else(|| "cc".into())
    }

    /// A C file of its own in the temporary directory, removed on drop. The tests run in parallel:
    /// every name is distinct.
    struct Scratch(PathBuf);

    impl Scratch {
        fn new(name: &str, text: &str) -> Scratch {
            let path = std::env::temp_dir().join(format!("sparkplug-tp-verbs-layout-{}-{name}", std::process::id()));
            std::fs::write(&path, text).expect("a scratch file");
            Scratch(path)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    /// A failed `_Static_assert` is an error; warnings of the header do not matter here.
    fn syntax_check(source: &Scratch) -> std::io::Result<Output> {
        Command::new(compiler()).args(["-std=gnu11", "-fsyntax-only"]).arg(source.path()).output()
    }

    fn skip(why: &str) {
        if std::env::var_os("SPARKPLUG_TP_REQUIRE_VERBS_H").is_some_and(|v| v == "1") {
            panic!("SPARKPLUG_TP_REQUIRE_VERBS_H=1 and {why}");
        }
        eprintln!("verbs_layout: skipped, {why}");
    }

    /// The C source: one assertion per number, each message naming the Rust value.
    fn assertions() -> (String, usize) {
        let mut c = String::from("#include <stddef.h>\n#include <infiniband/verbs.h>\n\n");
        let mut count = 0;
        for (name, value) in constants() {
            writeln!(c, "_Static_assert({name} == {value}, \"{name} is {value} in the Rust mirror\");").unwrap();
            count += 1;
        }
        for l in layout() {
            writeln!(c, "_Static_assert(sizeof({0}) == {1}, \"sizeof({0}) is {1} in the Rust mirror\");", l.c_type, l.size).unwrap();
            count += 1;
            for (field, offset) in &l.fields {
                writeln!(c, "_Static_assert(offsetof({0}, {1}) == {2}, \"offsetof({0}, {1}) is {2} in the Rust mirror\");", l.c_type, field, offset).unwrap();
                count += 1;
            }
        }
        (c, count)
    }

    #[test]
    fn every_mirror_has_the_size_and_offsets_of_the_installed_header() {
        let probe = Scratch::new("probe.c", "#include <infiniband/verbs.h>\nint sparkplug_tp_probe;\n");
        match syntax_check(&probe) {
            Err(e) => return skip(&format!("no C compiler `{}`: {e}", compiler())),
            Ok(out) if !out.status.success() => {
                return skip(&format!("`{}` cannot include <infiniband/verbs.h>:\n{}", compiler(), String::from_utf8_lossy(&out.stderr)));
            }
            Ok(_) => {}
        }
        let (source, count) = assertions();
        let checks = Scratch::new("layout.c", &source);
        let out = syntax_check(&checks).expect("the compiler ran a moment ago");
        assert!(out.status.success(), "the Rust mirrors differ from <infiniband/verbs.h>:\n{}", String::from_utf8_lossy(&out.stderr));
        eprintln!("verbs_layout: {count} sizes, offsets and constants agree with <infiniband/verbs.h>");
    }

    /// The check is only worth something if a wrong number fails it.
    #[test]
    fn a_wrong_number_fails_the_check() {
        let probe = Scratch::new("probe-wrong.c", "#include <infiniband/verbs.h>\nint sparkplug_tp_probe;\n");
        if !syntax_check(&probe).is_ok_and(|out| out.status.success()) {
            return skip("no C compiler or no <infiniband/verbs.h>");
        }
        let mr = layout().into_iter().find(|l| l.c_type == "struct ibv_mr").expect("a mirror of struct ibv_mr");
        let rkey = mr.fields.iter().find(|f| f.0 == "rkey").expect("ibv_mr.rkey").1;
        let source =
            format!("#include <stddef.h>\n#include <infiniband/verbs.h>\n_Static_assert(offsetof(struct ibv_mr, rkey) == {}, \"off by one\");\n", rkey + 1);
        let wrong = Scratch::new("wrong.c", &source);
        let out = syntax_check(&wrong).expect("the compiler ran a moment ago");
        assert!(!out.status.success(), "an offset off by one passed");
        assert!(String::from_utf8_lossy(&out.stderr).contains("off by one"), "{}", String::from_utf8_lossy(&out.stderr));
    }
}
