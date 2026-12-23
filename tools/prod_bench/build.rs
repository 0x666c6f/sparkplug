//! Build metadata: the git revision the harness was built from goes into every report, so two
//! reports name the code that measured them.
use std::path::Path;
use std::process::Command;

fn git(args: &[&str]) -> Option<String> {
    let o = Command::new("git").args(args).output().ok().filter(|o| o.status.success())?;
    String::from_utf8(o.stdout).ok().map(|s| s.trim().to_string()).filter(|s| !s.is_empty())
}

fn main() {
    let sha = git(&["rev-parse", "--short=12", "HEAD"]).unwrap_or_else(|| "unknown".into());
    println!("cargo:rustc-env=PROD_BENCH_GIT_SHA={sha}");
    println!("cargo:rerun-if-changed=build.rs");
    // HEAD, its log and the branch it names, wherever git keeps them: in a worktree `.git` is a file, and
    // watching a path that does not exist would rebuild the crate every time. The log is for a branch that
    // git has packed away: that has no file of its own, and a commit on it changes nothing else.
    let branch = git(&["symbolic-ref", "-q", "HEAD"]);
    for name in ["HEAD", "logs/HEAD"].map(String::from).into_iter().chain(branch) {
        if let Some(path) = git(&["rev-parse", "--git-path", &name]).filter(|p| Path::new(p).exists()) {
            println!("cargo:rerun-if-changed={path}");
        }
    }
}
