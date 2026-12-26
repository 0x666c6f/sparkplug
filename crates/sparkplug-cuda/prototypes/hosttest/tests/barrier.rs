use sparkplug_prototype_tests::emu_barrier_fixture;
use std::{env, os::unix::process::ExitStatusExt, process::Command};

#[test]
fn all_lanes_exchange_data_at_a_common_barrier() {
    unsafe { emu_barrier_fixture(false) };
}

#[test]
fn different_block_barriers_are_rejected() {
    const CHILD: &str = "SPARKPLUG_HOSTTEST_SPLIT_BARRIER";
    if env::var_os(CHILD).is_some() {
        unsafe { emu_barrier_fixture(true) };
        return;
    }
    let child = Command::new(env::current_exe().unwrap()).args(["--exact", "different_block_barriers_are_rejected"]).env(CHILD, "1").output().unwrap();
    let stderr = String::from_utf8_lossy(&child.stderr);
    assert!(child.status.signal().is_some(), "split barrier exited with {}: {stderr}", child.status);
    assert!(stderr.contains("threads of a block are at different barriers"), "{stderr}");
}
