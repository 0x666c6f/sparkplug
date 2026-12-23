//! What several test files need.
#![allow(dead_code)]

use sparkplug_diag::{write, Meta, Part, Reason, Redactor};

/// Numbers that look random and are the same in every run (splitmix64).
pub struct Random(pub u64);

impl Random {
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    pub fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

/// How many milliseconds this thread has been computing. A clock would say more while the machine is busy.
pub fn computed_ms() -> u64 {
    let ns = std::fs::read_to_string("/proc/thread-self/schedstat").unwrap();
    ns.split(' ').next().unwrap().parse::<u64>().unwrap() / 1_000_000
}

pub fn meta(reason: Reason) -> Meta {
    Meta { reason, version: "0.1.0".into(), git_sha: "6d795e7".into(), created_unix_ms: 1_797_926_400_123 }
}

pub fn part(path: &'static str, bytes: impl Into<Vec<u8>>) -> Part {
    Part { path, bytes: bytes.into() }
}

/// A bundle that somebody asked for, on a machine that has nothing private.
pub fn packed(parts: &[Part]) -> Vec<u8> {
    let mut out = vec![];
    write(parts, &meta(Reason::Asked), &Redactor::new(), &mut out).unwrap();
    out
}

/// A ring as eight streams leave it after a while: 16,384 spans, and more that were written over.
pub fn full_ring() -> sparkplug_core::telemetry::Telemetry {
    use sparkplug_core::telemetry::{Span, SpanKind, StepShapeWord, Telemetry};
    let tel = Telemetry::default();
    let shape = StepShapeWord { batch: 8, graph_batch: 8, k: 2, rows: 3, n_emit: 2, n_acc: 1 }.pack();
    for i in 0..20_000u64 {
        let (tick, slot) = (i / 9, i % 9);
        let (start_us, dur_us) = (60_000_000 + tick * 41_000, 40_020);
        tel.ring.push(&match slot {
            8 => Span { kind: SpanKind::BatchStep, mode: 1, slot: 0, request: 0, start_us, dur_us, args: [8, 8, 2, 0] },
            _ => Span { kind: SpanKind::DecodeStep, mode: 1, slot: slot as u32, request: 100 + slot, start_us, dur_us, args: [tick * 2, shape, 1200, 1] },
        });
    }
    tel
}
