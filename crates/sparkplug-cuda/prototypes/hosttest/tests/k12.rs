//! K12's launcher and the kernels it takes for heads of 20 channels (../../../kernels/k11_dsa.cu) on the CPU: how much room
//! for partial sums a batch needs, and that an entry's rows have the bits they have alone wherever the batch runs.
use sparkplug_core::backend::{smqa_parts_floats, Backend, KernelCall, SpkSlotView, SpkSmqaArgs, SPK_ROWS_ALL};
use sparkplug_core::numerics::f32_to_bf16;
use sparkplug_core::reference::ReferenceBackend;
use sparkplug_core::weights::HostRegion;
use sparkplug_prototype_tests::*;

const HEADS: usize = 3;
const DIM: usize = 20;
const TOPK: usize = 330;
/// Positions a slot holds, and the bytes of one: keys and values in E4M3, and a scale for each.
const CAPACITY: usize = 700;
const RECORD: usize = 2 * DIM + 8;
const SMS: i32 = 48;

/// Entries of `window` rows, each with a slot of its own.
struct Batch {
    entries: usize,
    window: usize,
    kv: Vec<Buf>,
    qkv: Buf,
    sel: Buf,
}

impl Batch {
    const QKV_ROW: usize = (HEADS + 2) * DIM * 2;

    /// With `cancel`, two neighbours have one key and opposite values: a row's sums are then what rounding leaves of them,
    /// and show every change of their order.
    fn new(entries: usize, window: usize, cancel: bool) -> Batch {
        let slot = |e: usize| {
            let mut b = Buf::new(CAPACITY * RECORD);
            for (p, r) in b.bytes_mut().chunks_exact_mut(RECORD).enumerate() {
                for (i, c) in r[..2 * DIM].iter_mut().enumerate() {
                    let id = if cancel { p & !1 } else { p };
                    let h = hash((e * CAPACITY + id) as u64 ^ (i as u64) << 40) as u8;
                    *c = if h & 0x7F == 0x7F { 0x3C } else { h } ^ if cancel && i >= DIM && p % 2 == 1 { 0x80 } else { 0 };
                }
                r[2 * DIM..].copy_from_slice(&[2f32.powi(-3).to_le_bytes(), 2f32.powi(-((p / 2 % 5) as i32)).to_le_bytes()].concat());
            }
            b
        };
        let rows = entries * window;
        let q = (0..rows * Self::QKV_ROW / 2).flat_map(|i| f32_to_bf16((hash(i as u64 ^ 7 << 50) % 4001) as f32 / 2000.0 - 1.0).to_le_bytes());
        // Rising positions, whole pairs, some at the end not selected.
        let sel =
            (0..rows).flat_map(|r| (0..TOPK).map(move |i| if i < TOPK - 4 * r { (i + i / 2 * 2 + r % 3 * 2) as i32 } else { -1 })).flat_map(i32::to_le_bytes);
        Batch { entries, window, kv: (0..entries).map(slot).collect(), qkv: Buf::of(&q.collect::<Vec<_>>()), sel: Buf::of(&sel.collect::<Vec<_>>()) }
    }

    /// The outputs of entries `which` in one call with `floats` floats of room, or the launcher's refusal.
    fn run(&self, which: std::ops::Range<usize>, floats: usize, launch: impl FnOnce(&SpkSmqaArgs, &[&Buf]) -> Result<(), String>) -> Result<Vec<u8>, String> {
        let (first, rows) = (which.start * self.window, which.len() * self.window);
        let views: Vec<u8> = self.kv[which.clone()]
            .iter()
            .flat_map(|kv| {
                let mut v = SpkSlotView { capacity_tokens: CAPACITY as u64, kv_layers: 1, ..Default::default() };
                v.kv_rows[0] = kv.dev();
                v.to_bytes().to_vec()
            })
            .collect();
        let (slot, out, parts) = (Buf::of(&views), Buf::new(rows * HEADS * DIM * 2), Buf::new(floats * 4));
        let (untouched, room) = (out.bytes().to_vec(), parts.bytes().to_vec());
        let a = SpkSmqaArgs {
            qkv: self.qkv.dev() + (first * Self::QKV_ROW) as u64,
            sel: self.sel.dev() + (first * TOPK * 4) as u64,
            out: out.dev(),
            slot: slot.dev(),
            rows: rows as u32,
            heads: HEADS as u32,
            head_dim: DIM as u32,
            topk: TOPK as u32,
            row_sel: SPK_ROWS_ALL,
            parts: if floats > 0 { parts.dev() } else { 0 },
            parts_floats: floats as u32,
            entry_rows: if which.len() > 1 { self.window as u32 } else { 0 },
            ..Default::default()
        };
        let done = launch(&a, &self.kv.iter().chain([&self.qkv, &self.sel, &slot, &out, &parts]).collect::<Vec<_>>());
        assert!(out.intact() && parts.intact(), "a write past `out` or `parts`");
        assert!(done.is_ok() || (out.bytes() == untouched && parts.bytes() == room), "a refused call wrote something");
        done.map(|()| out.bytes().to_vec())
    }

    fn production(&self, which: std::ops::Range<usize>, floats: usize) -> Result<Vec<u8>, String> {
        self.run(which, floats, |a, _| attend(SMS, a))
    }

    /// Every entry in a call of its own.
    fn alone(&self, floats: usize) -> Vec<u8> {
        (0..self.entries).flat_map(|e| self.production(e..e + 1, floats).unwrap_or_else(|e| panic!("one entry, {floats} floats: {e}"))).collect()
    }
}

/// The room for `rows` rows that are split over `blocks` blocks.
fn room(rows: usize, blocks: usize) -> usize {
    smqa_parts_floats(rows as u32, blocks as u32, HEADS as u32, DIM as u32) as usize
}

/// Two entries of two rows. The split is that of an entry alone, and the records of all four rows have to fit: too little room
/// for an entry's two blocks a row and no split is asked for; enough for every chunk of every row and none is refused.
#[test]
fn a_batch_needs_the_room_of_all_its_rows_once_an_entry_is_split() {
    let b = Batch::new(2, 2, true);
    let (split, whole) = (room(2, 2), room(4, TOPK.div_ceil(32)));
    assert_eq!((split, whole), (448, 4608));
    let edges = [0, 1, room(4, 1), split - 1, split, room(4, 2), 1279, 1280, 1281, room(4, 6), room(2, 11), whole - 1, whole, whole + 1, 2 * whole];
    let every: Vec<usize> = if std::env::var_os("LONG_RUN").is_some() { (0..=whole + 64).collect() } else { edges.to_vec() };
    for floats in every {
        let alone = b.alone(floats);
        match b.production(0..2, floats) {
            Ok(out) => {
                assert!(floats < split || floats >= whole, "{floats} floats are enough");
                assert!(out == alone, "{floats} floats: a row of the batch is not what it is alone");
            }
            Err(e) => {
                assert!((split..whole).contains(&floats), "{floats} floats: {e}");
                assert_eq!(e, format!("K12: parts holds {floats} floats, too few for the batch's 4 rows"));
            }
        }
    }
    // Why the batch may not take a split of its own: with another one an entry's rows have other bits.
    assert!(b.alone(split - 1) != b.alone(whole), "the split does not show in these rows");
}

/// The same for other shapes: room for every chunk of every row is always enough.
#[test]
fn room_for_every_chunk_of_every_row_is_enough() {
    for (entries, window) in [(4, 1), (3, 2), (2, 5), (2, 9)] {
        let b = Batch::new(entries, window, true);
        let whole = room(entries * window, TOPK.div_ceil(32));
        assert!(b.production(0..entries, whole).unwrap() == b.alone(whole), "{entries} entries of {window} rows");
    }
}

/// And what they compute is the reference's attention, split or not.
#[test]
fn the_rows_are_the_references() {
    let b = Batch::new(2, 2, false);
    let reference = b
        .run(0..2, 0, |a, mem| {
            let mut r = ReferenceBackend::new();
            for x in mem.iter().filter(|x| !x.bytes().is_empty()) {
                r.adopt(HostRegion { addr: x.dev(), bytes: x.bytes().len() as u64 }, false).map_err(|e| e.to_string())?;
            }
            r.launch(&KernelCall::SmqaAttend(a)).map_err(|e| e.to_string())
        })
        .unwrap();
    let values = |v: &[u8]| v.chunks_exact(2).map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16)).collect::<Vec<_>>();
    let want = values(&reference);
    let top = want.iter().fold(0f32, |m, v| m.max(v.abs()));
    assert!(top > 0.0);
    for floats in [0, room(4, 11)] {
        let far = values(&b.production(0..2, floats).unwrap()).iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        assert!(far <= top / 64.0, "{floats} floats: {far} from the reference's {top}");
    }
}
