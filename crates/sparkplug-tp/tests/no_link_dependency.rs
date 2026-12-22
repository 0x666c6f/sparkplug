//! The crate links neither `libibverbs` nor `libnccl`: they enter the process, if at all, when
//! the probe loads them. This file is its own test binary, so nothing else has run a probe before.
#![cfg(target_os = "linux")]

use sparkplug_tp::provider::{plan, probe, Plan, Provider, Tp1Reason};

fn mapped(needle: &str) -> bool {
    std::fs::read_to_string("/proc/self/maps").expect("the process can read its own map").lines().any(|line| line.contains(needle))
}

#[test]
fn providers_are_loaded_at_run_time_or_not_at_all() {
    for library in ["libibverbs", "libnccl", "libmlx5", "librdmacm", "libcuda"] {
        assert!(!mapped(library), "{library} is mapped before any probe: a link-time dependency crept in");
    }
    let first = probe();
    println!("probe: {first:?}");
    println!("plan for two ranks: {:?}", plan(2, &first));
    match &first.verbs {
        Provider::Ready(info) => {
            assert!(mapped("libibverbs"), "{} was loaded by the probe", info.library);
            let named = |only_connectx7: bool| info.devices.iter().filter(|d| !only_connectx7 || d.is_connectx7()).map(|d| d.name.clone()).collect::<Vec<_>>();
            match plan(2, &first) {
                Plan::Tp1(Tp1Reason::NoRdmaDevice) => assert!(info.devices.is_empty()),
                Plan::Tp1(reason) => {
                    assert!(!info.devices.is_empty() && named(true).is_empty() && reason == Tp1Reason::NoConnectX7(named(false)), "{reason:?}")
                }
                Plan::Tp2 { devices, .. } => assert!(!devices.is_empty() && devices == named(true), "{devices:?}"),
            }
        }
        // No rdma-core, or one without the verbs of the list: one rank, with the reason.
        Provider::Missing(_) => assert!(matches!(plan(2, &first), Plan::Tp1(Tp1Reason::VerbsMissing(_)))),
        Provider::Incomplete { .. } => assert!(matches!(plan(2, &first), Plan::Tp1(Tp1Reason::VerbsIncomplete(_)))),
    }
    if matches!(first.nccl, Provider::Missing(_)) {
        assert!(!mapped("libnccl"));
    }
    assert_eq!(probe(), first, "a second probe sees the same machine");
    assert_eq!(plan(1, &first), Plan::Tp1(Tp1Reason::Requested));
}
