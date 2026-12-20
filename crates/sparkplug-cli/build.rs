//! Build metadata for `sparkplug --version`: git sha, enabled features, ABI version.
fn main() {
    let sha = std::process::Command::new("git")
        .args(["rev-parse", "--short=12", "HEAD"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .map(|s| s.trim().to_string())
        .unwrap_or_else(|| "unknown".into());
    println!("cargo:rustc-env=SPARKPLUG_GIT_SHA={sha}");
    let cuda = if std::env::var_os("CARGO_FEATURE_CUDA").is_some() { "cuda=on" } else { "cuda=off" };
    println!("cargo:rustc-env=SPARKPLUG_FEATURES={cuda}");
    println!("cargo:rustc-env=SPARKPLUG_ABI_VERSION=1");
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=../../.git/HEAD");
}
