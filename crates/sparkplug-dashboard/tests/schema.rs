//! The contract with `sparkplug-live`: the frame of the specification's Appendix A, which both crates keep.
mod common;

use common::schema::{EngineState, Frame, Phase, Place};

#[test]
fn the_frame_of_appendix_a_parses_and_comes_back_as_the_same_json() {
    let text = include_str!("common/appendix_a.json");
    let frame: Frame = serde_json::from_str(text).unwrap();
    assert_eq!((frame.seq, frame.state.clone(), frame.requests.len()), (4711, EngineState::Busy, 3));
    assert_eq!((frame.requests[2].state.clone(), frame.memory.rows[4].place.clone()), (Phase::Queued, Place::PageCache));
    let value: serde_json::Value = serde_json::from_str(text).unwrap();
    assert_eq!(serde_json::to_value(&frame).unwrap(), value);
}
