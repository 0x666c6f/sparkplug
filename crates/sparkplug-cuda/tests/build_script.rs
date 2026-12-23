//! Cargo runs no test of a build script. As a module of this one, `build.rs` has its own run: those of
//! the machine-code check every kernel object goes through.
#[allow(dead_code, clippy::items_after_test_module)]
#[path = "../build.rs"]
mod build_script;
