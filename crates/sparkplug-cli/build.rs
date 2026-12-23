//! Build metadata for `sparkplug --version`: git sha, enabled features, ABI version.
use std::path::{Path, PathBuf};
use std::process::Command;

fn git(dir: &Path, args: &[&str]) -> Option<String> {
    let o = Command::new("git").current_dir(dir).args(args).output().ok().filter(|o| o.status.success())?;
    String::from_utf8(o.stdout).ok().map(|s| s.trim().to_string()).filter(|s| !s.is_empty())
}

/// The files that say which commit is checked out in `dir`: at least one of them changes whenever
/// that commit does. `HEAD` alone is not enough, because a commit or a merge moves the branch it
/// names and leaves its text as it was. git is asked where each file is (in a worktree `.git` is a
/// file), and only files that exist are named: cargo runs a script that watches a missing one again
/// at every build.
pub fn commit_files(dir: &Path) -> Vec<PathBuf> {
    let branch = git(dir, &["symbolic-ref", "-q", "HEAD"]);
    // The log of HEAD gets a line with every commit; a branch without a file of its own is in `packed-refs`.
    let names = ["HEAD", "logs/HEAD", "packed-refs"].map(String::from).into_iter().chain(branch);
    names.filter_map(|name| git(dir, &["rev-parse", "--git-path", &name])).map(|path| dir.join(path)).filter(|path| path.is_file()).collect()
}

fn main() {
    let here = Path::new(".");
    let sha = git(here, &["rev-parse", "--short=12", "HEAD"]).unwrap_or_else(|| "unknown".into());
    println!("cargo:rustc-env=SPARKPLUG_GIT_SHA={sha}");
    let cuda = if std::env::var_os("CARGO_FEATURE_CUDA").is_some() { "cuda=on" } else { "cuda=off" };
    println!("cargo:rustc-env=SPARKPLUG_FEATURES={cuda}");
    println!("cargo:rustc-env=SPARKPLUG_ABI_VERSION=2");
    println!("cargo:rerun-if-changed=build.rs");
    for path in commit_files(here) {
        println!("cargo:rerun-if-changed={}", path.display());
    }
}
