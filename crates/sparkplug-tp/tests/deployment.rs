//! CPU planning bounds. The executing decoder is still the tiny fixture.
use sparkplug_tp::fixture::Fixture;
use sparkplug_tp::rankview::{Geometry, MoeSplit, NanoBudget, NanoRecipe, Plan, StepShape};
use sparkplug_tp::step::{Decoder, Sums, MAX_DRAFTS};
use sparkplug_tp::TpError;
use std::sync::Arc;

#[test]
fn the_fixture_refuses_longer_windows_before_starting_a_request() {
    let weights = Arc::new(Fixture::new(7));
    let plan = Plan::new(Geometry::TINY_FIXTURE, MoeSplit::Hidden).as_run();
    let mut decoder = Decoder::one(&weights, &plan, Sums::AsBuilt);
    for k in MAX_DRAFTS + 1..=7 {
        assert!(matches!(decoder.generate(&[1], 1, k), Err(TpError::Unavailable(_))));
    }
    assert!(decoder.generate(&[1], 1, MAX_DRAFTS).is_ok());
}

#[test]
fn the_two_complete_files_match_the_converter_budget() {
    // tools/ci/test_analysis.py checks these independently against byte_budget.py.
    assert_eq!(NanoRecipe::W25.mapped_bytes(), 31_794_925_568);
    assert_eq!(NanoRecipe::Mxfp4.mapped_bytes(), 54_343_503_872);
}

#[test]
fn every_legal_window_fits_and_each_maximum_is_reached() {
    let plan = Plan::nemochonk_nano().as_run();
    for k in 0..=7 {
        let b = NanoBudget::new(16, k, 0).unwrap();
        assert_eq!(b.ring_entries, (k + 2).max(4));
        let mut largest = vec![0; 101 + 5 * k as usize];
        for slots in 1..=16 {
            for drafts in 0..=k {
                let shape = StepShape { slots, drafts, ..StepShape::C1_K2 };
                if shape.rows() <= 32 {
                    for p in plan.exchange_points(&shape) {
                        largest[p.point] = largest[p.point].max(p.values());
                    }
                }
            }
        }
        assert_eq!(b.capacities(), largest);
        assert!(largest.iter().all(|&n| n > 0));
        assert_eq!(b.mailboxes().is_ok(), k <= 5);
        let host = NanoBudget::new(16, 0, k).unwrap();
        assert_eq!(host.capacities(), &largest[..101]);
        assert_eq!(host.ring_entries, b.ring_entries);
        assert!(host.mailboxes().is_ok());
    }
}

#[test]
fn host_drafts_widen_only_the_rows_the_trunk_feeds() {
    let mixed = NanoBudget::new(4, 2, 7).unwrap();
    let caps = mixed.capacities();
    assert_eq!(caps.len(), 111);
    assert_eq!((caps[0], caps[101], caps[102], caps[106]), (32 * 3072, 32 * 3072, 32 * 3072, 4 * 3072));
    for (slots, mtp, host) in [(0, 0, 0), (17, 1, 0), (1, 8, 0), (1, 1, u32::MAX)] {
        assert!(NanoBudget::new(slots, mtp, host).is_err());
    }
}

#[test]
fn the_planner_and_collectives_agree_on_the_last_addressable_point() {
    use sparkplug_tp::{Collectives, Loopback};
    for n in [126, 128, 129, 131, 136, 256, 257] {
        assert_eq!(Collectives::new(&Loopback, &vec![1; n]).is_ok(), n <= 128);
    }
    for k in 5..=7 {
        let b = NanoBudget::new(1, k, 0).unwrap();
        assert_eq!(Collectives::sealed(&Loopback, b.capacities()).is_ok(), b.mailboxes().is_ok());
    }
}

#[cfg(all(target_os = "linux", feature = "rdma"))]
#[test]
fn registered_bytes_include_seals_banks_and_mirrors() {
    use sparkplug_tp::verbs::window::Layout;
    let budget = NanoBudget::new(16, 2, 0).unwrap();
    let channels = budget.mailboxes().unwrap();
    assert_eq!(channels.len(), 2 * 111 + 2 * 16);
    for (pair, &capacity) in channels.chunks_exact(2).zip(budget.capacities()) {
        assert_eq!(pair, [capacity + 4; 2]);
    }
    assert_eq!(&channels[222..], &[14_204_928 / 4 + 4; 32]);
    let layout = Layout::new(&channels, 2).unwrap();
    let bytes = 4 * 128 + (254usize * 8).next_multiple_of(128) + channels.iter().map(|n| 3 * 128 + 2 * (n * 4).next_multiple_of(128)).sum::<usize>();
    assert_eq!(layout.bytes(), bytes);
}
