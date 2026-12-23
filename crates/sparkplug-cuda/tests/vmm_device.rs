//! Memory on demand on the device (feature `cuda`): what `tests/capture/vmm.rs` holds the shim to over a driver
//! made of host memory, held to the real one. Needs a CUDA device that maps memory to reserved addresses.
//!
//! Every test is ignored: the device is one for all lanes of a machine, and these are run by hand, alone, with
//! memory to spare (`tools/ci/README.md`):
//!
//! ```text
//! cargo test --release -p sparkplug-cuda --features cuda --test vmm_device -- --ignored --test-threads=1
//! ```
//!
//! None of them runs the machine out of memory to see a refusal. On a device that shares its memory with the
//! host that takes everything else down with it; a limit (`CudaBackend::limit_on_demand_kv`) refuses by the same
//! way back, with real chunks to unmap.
#![cfg(feature = "cuda")]

use sparkplug_core::backend::*;
use sparkplug_core::error::BackendError;
use sparkplug_core::numerics::f32_to_bf16_bytes;
use sparkplug_core::weights::TensorFormat;
use sparkplug_cuda::CudaBackend;

/// A backend whose state comes on demand, and the bytes of its chunks.
fn backend() -> (CudaBackend, u64) {
    let mut b = CudaBackend::new().expect("a CUDA device").with_on_demand_kv(true);
    assert!(b.on_demand_kv(), "this device gives no memory on demand: {:?}", b.on_demand_kv_refused());
    // The device names its chunk with the first range.
    let probe = b.alloc_demand(1 << 30, MemClass::State).unwrap();
    let chunk = b.demand_memory_stats().chunk_bytes;
    b.free(probe);
    assert!(chunk >= 2 << 20 && chunk.is_power_of_two(), "chunks of {chunk} bytes");
    assert_eq!(b.demand_memory_stats(), DemandMemoryStats { enabled: true, chunk_bytes: chunk, ..Default::default() });
    (b, chunk)
}

fn read(b: &mut CudaBackend, at: Dev, bytes: u64) -> Vec<u8> {
    let mut out = vec![0; bytes as usize];
    b.read(at, &mut out).unwrap();
    out
}

fn pattern(bytes: u64, seed: u64) -> Vec<u8> {
    (0..bytes).map(|i| (i.wrapping_mul(2654435761).wrapping_add(seed) >> 11) as u8 | 1).collect()
}

/// `MemAvailable` of the host, in bytes: on a device that shares the host's memory, what a chunk comes out of.
fn available() -> u64 {
    let info = std::fs::read_to_string("/proc/meminfo").unwrap_or_default();
    info.lines().find_map(|l| l.strip_prefix("MemAvailable:")?.trim().strip_suffix("kB")?.trim().parse::<u64>().ok()).unwrap_or(0) * 1024
}

/// 4 GiB of addresses and no memory; then memory for the ranges that are asked for, zeroed, and for no others.
#[test]
#[ignore = "needs the device to itself: see the head of this file"]
fn a_range_is_reserved_without_memory_and_holds_what_is_written_once_it_has_some() {
    let (mut b, chunk) = backend();
    let before = available();
    let buf = b.alloc_demand(4 << 30, MemClass::State).unwrap();
    let st = b.demand_memory_stats();
    assert_eq!((buf.bytes, buf.dev % chunk, st.reserved_bytes, st.committed_bytes), (4 << 30, 0, 4 << 30, 0));
    let reserved = available();
    // Two ranges of it, far apart, neither on a chunk.
    let places = [(3 * chunk + 4096, 2 * chunk), (1000 * chunk - 512, 1024)];
    for (offset, bytes) in places {
        b.commit_range(buf, offset, bytes).unwrap();
        assert!(read(&mut b, buf.dev + offset, bytes).iter().all(|&x| x == 0), "new memory at {offset} is zeros");
    }
    let st = b.demand_memory_stats();
    assert_eq!((st.committed_bytes, st.chunks_committed, st.peak_committed_bytes), (5 * chunk, 5, 5 * chunk));
    for (i, (offset, bytes)) in places.into_iter().enumerate() {
        b.write(buf.dev + offset, &pattern(bytes, i as u64)).unwrap();
    }
    for (i, (offset, bytes)) in places.into_iter().enumerate() {
        assert_eq!(read(&mut b, buf.dev + offset, bytes), pattern(bytes, i as u64), "range {i}");
    }
    // Asked for again: nothing happens to it.
    b.commit_range(buf, 3 * chunk, 3 * chunk).unwrap();
    assert_eq!(b.demand_memory_stats().chunks_committed, 5);
    assert_eq!(read(&mut b, buf.dev + places[0].0, places[0].1), pattern(places[0].1, 0));
    eprintln!(
        "MemAvailable: {} MiB before, {} MiB with 4 GiB reserved, {} MiB with {} MiB committed",
        before >> 20,
        reserved >> 20,
        available() >> 20,
        (5 * chunk) >> 20
    );
    b.free(buf);
    assert_eq!(
        b.demand_memory_stats(),
        DemandMemoryStats { enabled: true, chunk_bytes: chunk, peak_committed_bytes: 5 * chunk, chunks_committed: 5, ..Default::default() }
    );
}

/// A captured graph writes through a pointer into a range that had no memory when it was captured: after the
/// memory has come, and after it has gone and come again, the same graph writes the same rows there.
#[test]
#[ignore = "needs the device to itself: see the head of this file"]
fn a_graph_captured_before_the_memory_came_runs_when_it_is_there_and_when_it_is_there_again() {
    let (mut b, chunk) = backend();
    let (rows, d) = (3u32, 64u32);
    let table: Vec<f32> = (0..64 * d).map(|i| ((i * 37 % 251) as f32 - 125.0) / 16.0).collect();
    let table_bytes = f32_to_bf16_bytes(&table);
    let weights = b.alloc(table_bytes.len() as u64, MemClass::State).unwrap();
    b.write(weights.dev, &table_bytes).unwrap();
    let ids = b.alloc(64, MemClass::Control).unwrap();
    let picked = [5u32, 41, 17];
    b.write(ids.dev, &picked.iter().flat_map(|i| i.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
    let state = b.alloc_demand(16 * chunk, MemClass::State).unwrap();
    // In the sixth chunk, which has no memory, and neither has any chunk before it.
    let out = state.dev + 5 * chunk + 64;
    let w = SpkWeight { dev: weights.dev, bytes: weights.bytes, format: TensorFormat::RawBf16 as u32, n: 64, k: d, ..Default::default() };
    let args = SpkEmbedGatherArgs { ids: ids.dev, table: w, plain: out, rows, d_model: d, ..Default::default() };
    b.begin_graph().unwrap();
    b.launch(&KernelCall::EmbedGather(&args)).unwrap();
    let graph = b.end_graph().unwrap();
    assert_eq!(b.demand_memory_stats().committed_bytes, 0, "captured with nothing behind the pointer");

    let row_bytes = d as usize * 2;
    let want: Vec<u8> = picked.iter().flat_map(|&i| table_bytes[i as usize * row_bytes..][..row_bytes].to_vec()).collect();
    for round in 0..3 {
        b.commit_range(state, 5 * chunk, chunk).unwrap();
        assert!(read(&mut b, out, want.len() as u64).iter().all(|&x| x == 0), "round {round}: the memory came zeroed");
        b.run_graph(graph).unwrap();
        b.sync().unwrap();
        assert_eq!(read(&mut b, out, want.len() as u64), want, "round {round}");
        // The rest of the chunk is untouched.
        assert!(read(&mut b, state.dev + 5 * chunk, 64).iter().all(|&x| x == 0), "round {round}");
        b.release_range(state, 5 * chunk, chunk).unwrap();
        assert_eq!(b.demand_memory_stats().committed_bytes, 0, "round {round}");
    }
    assert_eq!((b.demand_memory_stats().chunks_committed, b.demand_memory_stats().chunks_released), (3, 3));
}

/// What a request wrote is gone with its memory: the chunks that come back are zeros, and the chunk that a
/// release only reached into has every byte it had.
#[test]
#[ignore = "needs the device to itself: see the head of this file"]
fn memory_that_was_given_back_comes_back_zeroed_and_the_chunk_before_it_is_whole() {
    let (mut b, chunk) = backend();
    let buf = b.alloc_demand(8 * chunk + 4096, MemClass::State).unwrap();
    b.commit_range(buf, 0, buf.bytes).unwrap();
    let written = pattern(buf.bytes, 7);
    b.write(buf.dev, &written).unwrap();
    assert_eq!(b.demand_memory_stats().committed_bytes, 9 * chunk);
    // From the middle of the third chunk to the end.
    let from = 2 * chunk + chunk / 2;
    b.release_range(buf, from, buf.bytes - from).unwrap();
    let st = b.demand_memory_stats();
    assert_eq!((st.committed_bytes, st.chunks_released), (3 * chunk, 6));
    assert_eq!(read(&mut b, buf.dev, 3 * chunk), written[..3 * chunk as usize], "the chunk the release began in is whole");
    // The tail of that chunk is the caller's to zero, and only that is zeroed.
    b.zero_range(buf, from, buf.bytes - from).unwrap();
    assert_eq!(read(&mut b, buf.dev, from), written[..from as usize]);
    assert!(read(&mut b, buf.dev + from, chunk / 2).iter().all(|&x| x == 0));
    b.commit_range(buf, 0, buf.bytes).unwrap();
    assert!(read(&mut b, buf.dev + from, buf.bytes - from).iter().all(|&x| x == 0), "nothing of what was written there");
    assert_eq!(read(&mut b, buf.dev, from), written[..from as usize]);
    // All of it, twice over.
    for round in 0..2 {
        b.release_range(buf, 0, buf.bytes).unwrap();
        assert_eq!(b.demand_memory_stats().committed_bytes, 0);
        b.commit_range(buf, 0, buf.bytes).unwrap();
        assert!(read(&mut b, buf.dev, buf.bytes).iter().all(|&x| x == 0), "round {round}");
        b.write(buf.dev, &written).unwrap();
    }
}

/// A commit that finds no memory, at a limit set for the purpose: it takes back the chunks it had mapped, the
/// other ranges hold every byte they held, and with memory again the same commit goes through.
#[test]
#[ignore = "needs the device to itself: see the head of this file"]
fn a_commit_without_memory_is_refused_whole_and_the_other_ranges_live() {
    let (mut b, chunk) = backend();
    let [a, c] = [0, 1].map(|_| b.alloc_demand(64 * chunk, MemClass::State).unwrap());
    b.limit_on_demand_kv(Some(24 * chunk)).unwrap();
    b.commit_range(a, 0, 16 * chunk).unwrap();
    let written = pattern(16 * chunk, 3);
    b.write(a.dev, &written).unwrap();
    b.commit_range(c, 0, 2 * chunk).unwrap();
    b.write(c.dev, &written[..2 * chunk as usize]).unwrap();
    let before = b.demand_memory_stats();
    // Sixteen more chunks, of which six are there to be had: mapped, zeroed, and taken back.
    assert_eq!(b.commit_range(c, 2 * chunk, 16 * chunk), Err(BackendError::OutOfMemory(16 * chunk)));
    assert_eq!(b.demand_memory_stats(), DemandMemoryStats { commits_refused: 1, ..before });
    assert_eq!(read(&mut b, a.dev, 16 * chunk), written, "the other range is as it was");
    assert_eq!(read(&mut b, c.dev, 2 * chunk), written[..2 * chunk as usize], "and so is the one that was refused");
    // What fits is given, in memory that is zeros.
    b.commit_range(c, 2 * chunk, 6 * chunk).unwrap();
    assert!(read(&mut b, c.dev + 2 * chunk, 6 * chunk).iter().all(|&x| x == 0));
    assert_eq!(b.commit_range(a, 16 * chunk, 1), Err(BackendError::OutOfMemory(chunk)));
    // Memory that one range gives back is there for the other, and without a limit the first commit goes through.
    b.release_range(a, 8 * chunk, 56 * chunk).unwrap();
    b.commit_range(c, 8 * chunk, 8 * chunk).unwrap();
    b.limit_on_demand_kv(None).unwrap();
    b.commit_range(c, 2 * chunk, 16 * chunk).unwrap();
    assert_eq!(read(&mut b, a.dev, 8 * chunk), written[..8 * chunk as usize]);
    assert_eq!(read(&mut b, c.dev, 2 * chunk), written[..2 * chunk as usize]);
    let st = b.demand_memory_stats();
    assert_eq!((st.committed_bytes, st.commits_refused), (26 * chunk, 2));
    // A backend that is dropped with ranges takes them along: nothing is left for the next one to trip over.
    drop(b);
    let (mut again, _) = backend();
    let buf = again.alloc_demand(64 * chunk, MemClass::State).unwrap();
    again.commit_range(buf, 0, 64 * chunk).unwrap();
    assert!(read(&mut again, buf.dev, 64 * chunk).iter().all(|&x| x == 0));
}

/// Without the option nothing is different: `alloc_demand` allocates, and the other calls do nothing.
#[test]
#[ignore = "needs the device to itself: see the head of this file"]
fn without_the_option_state_is_allocated_whole() {
    let mut b = CudaBackend::new().expect("a CUDA device");
    assert!(!b.on_demand_kv() && b.on_demand_kv_refused().is_none());
    assert_eq!(b.demand_memory_stats(), DemandMemoryStats::default());
    let buf = b.alloc_demand(8 << 20, MemClass::State).unwrap();
    let written = pattern(8 << 20, 1);
    b.write(buf.dev, &written).unwrap();
    b.commit_range(buf, 0, buf.bytes).unwrap();
    b.release_range(buf, 0, buf.bytes).unwrap();
    b.zero_range(buf, 0, buf.bytes).unwrap();
    assert_eq!(read(&mut b, buf.dev, buf.bytes), written);
    assert_eq!(b.demand_memory_stats(), DemandMemoryStats::default());
    // A host-visible backend keeps to pinned memory, and says so.
    let h = CudaBackend::new_host_visible().unwrap().with_on_demand_kv(true);
    assert!(!h.on_demand_kv() && h.on_demand_kv_refused().is_some_and(|why| why.contains("pinned")));
}
