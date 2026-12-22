//! GPU smoke tests of the runtime shim (feature `cuda`): probe, memory classes, copies, the
//! streaming probe. They need a CUDA device; without the feature this file compiles to nothing.
#![cfg(feature = "cuda")]

use sparkplug_core::backend::{stream_checksum, Backend, BufSlice, MemClass};
use sparkplug_core::weights::HostRegion;
use sparkplug_cuda::CudaBackend;

#[test]
fn probe_reports_the_device() {
    let info = CudaBackend::probe().expect("probe");
    let name = String::from_utf8_lossy(&info.name).trim_end_matches('\0').to_string();
    eprintln!(
        "device {name}: cc {}.{}, {} SMs, {} B; integrated {}, map_host {}, uva {}, host_register {} (read-only {}), host_ptr_for_registered {}, pageable {} (host page tables {}), managed concurrent {} direct {}; regs/SM {}, smem/SM {}, smem/block {}, threads/SM {}, L2 {}",
        info.cc_major,
        info.cc_minor,
        info.sm_count,
        info.total_mem_bytes,
        info.integrated,
        info.can_map_host_memory,
        info.unified_addressing,
        info.host_register_supported,
        info.host_register_read_only_supported,
        info.can_use_host_pointer_for_registered_mem,
        info.pageable_memory_access,
        info.pageable_uses_host_page_tables,
        info.concurrent_managed_access,
        info.direct_managed_mem_access_from_host,
        info.reserved[0],
        info.reserved[1],
        info.reserved[2],
        info.reserved[3],
        info.reserved[4],
    );
    assert!(info.sm_count > 0 && info.cc_major >= 7 && info.total_mem_bytes > 0);
}

#[test]
fn every_memory_class_round_trips_through_write_and_read() {
    let mut b = CudaBackend::new().expect("backend");
    assert!(!b.caps().is_reference && b.caps().sm_count > 0);
    let data: Vec<u8> = (0..4096u32).flat_map(|i| (i.wrapping_mul(2_654_435_761)).to_le_bytes()).collect();
    for class in [MemClass::State, MemClass::Scratch, MemClass::Control, MemClass::Staging] {
        let buf = b.alloc(data.len() as u64 + 64, class).expect("alloc");
        b.write(buf.dev + 32, &data).expect("write");
        let mut back = vec![0u8; data.len()];
        b.read(buf.dev + 32, &mut back).expect("read");
        assert_eq!(back, data, "{class:?}");
        // Only the staging class is host-visible; the others are device memory.
        let visible = matches!(class, MemClass::Staging);
        assert_eq!(b.host_ptr(buf.dev, buf.bytes).is_some(), visible, "{class:?}");
        // An ordered device-to-device copy.
        let dst = b.alloc(data.len() as u64, MemClass::Scratch).expect("alloc");
        b.copy(dst.all(), BufSlice { dev: buf.dev + 32, bytes: data.len() as u64 }).expect("copy");
        b.sync().expect("sync");
        b.read(dst.dev, &mut back).expect("read");
        assert_eq!(back, data, "{class:?} copy");
        b.free(dst);
        b.free(buf);
    }
}

#[test]
fn scratch_and_control_memory_start_zeroed() {
    let mut b = CudaBackend::new().expect("backend");
    for class in [MemClass::Scratch, MemClass::Control] {
        let buf = b.alloc(1 << 16, class).expect("alloc");
        let mut back = vec![1u8; 1 << 16];
        b.read(buf.dev, &mut back).expect("read");
        assert!(back.iter().all(|&x| x == 0), "{class:?}");
        b.free(buf);
    }
}

#[test]
fn the_streaming_probe_reads_every_byte_of_device_and_host_memory() {
    let mut b = CudaBackend::new().expect("backend");
    let n = 8 << 20;
    let data: Vec<u8> = (0..n as u32 / 4).flat_map(|i| (i.wrapping_mul(0x9E37_79B9) ^ (i >> 7)).to_le_bytes()).collect();
    let want = stream_checksum(&data);
    // Device memory.
    let buf = b.alloc(n, MemClass::Scratch).expect("alloc");
    b.write(buf.dev, &data).expect("write");
    let r = b.stream_read(buf.dev, n).expect("probe").expect("a CUDA backend has the probe kernel");
    assert_eq!(r.checksum, want);
    assert!(r.seconds > 0.0);
    // One flipped bit changes the checksum.
    b.write(buf.dev + 12_345, &[data[12_345] ^ 0x10]).expect("write");
    assert_ne!(b.stream_read(buf.dev, n).unwrap().unwrap().checksum, want);
    b.free(buf);
    // Registered host memory (the mechanism of residency tier A), then released.
    let info = b.device_info().expect("device info");
    if info.host_register_supported != 0 {
        let host: Vec<u8> = data.clone();
        let region = HostRegion { addr: host.as_ptr() as u64, bytes: n };
        let dev = b.adopt(region, false).expect("adopt");
        assert_eq!(b.stream_read(dev, n).unwrap().unwrap().checksum, want);
        b.release(region).expect("release");
    }
    // Plain pageable host memory (tier A′), where the device walks the host's page tables.
    if info.pageable_memory_access != 0 && info.pageable_uses_host_page_tables != 0 {
        let host: Vec<u8> = data.clone();
        let p = host.as_ptr() as u64;
        let (lo, hi) = (p.next_multiple_of(16), (p + n) / 16 * 16);
        let r = b.stream_read(lo, hi - lo).unwrap().unwrap();
        let part = &host[(lo - p) as usize..(hi - p) as usize];
        assert_eq!(r.checksum, stream_checksum(part));
        // The same kernel as the loader's bulk copy: host mapping → device memory.
        let dst = b.alloc(n, MemClass::State).expect("alloc");
        let c = b.stream_copy(dst.dev, lo, hi - lo).unwrap().expect("a CUDA backend has the copy kernel");
        assert_eq!(c.checksum, r.checksum);
        let mut back = vec![0u8; part.len()];
        b.read(dst.dev, &mut back).expect("read");
        assert!(back == part, "the bulk copy delivered other bytes");
        b.free(dst);
    }
}

/// The loader's check of its copies: CRC32C on the device is CRC32C on the host, whatever the length
/// (nothing for the kernel, less than one round of a block, many blocks) and wherever the range starts.
#[test]
fn the_crc32c_of_device_memory_is_the_hosts() {
    let mut b = CudaBackend::new().expect("backend");
    let n = (24usize << 20) + 4096;
    let data: Vec<u8> = (0..n as u64 / 8).flat_map(|i| (i ^ 0x5bd1_e995).wrapping_mul(0x9E37_79B9_7F4A_7C15).to_le_bytes()).collect();
    let buf = b.alloc(n as u64, MemClass::State).expect("alloc");
    b.write(buf.dev, &data).expect("write");
    for bytes in [1usize, 9, 15, 16, 17, 4095, 4096, 4112, 1 << 20, (1 << 20) + 13, 9_437_184, 24 << 20, (24 << 20) + 15] {
        for at in [0usize, 16, 4080] {
            let want = sparkplug_format::checksum::crc32c(&data[at..at + bytes]);
            assert_eq!(b.crc32c(buf.dev + at as u64, bytes as u64).unwrap(), Some(want), "{bytes} bytes at {at}");
        }
    }
    // One flipped bit is another checksum.
    let want = b.crc32c(buf.dev, n as u64).unwrap();
    b.write(buf.dev + 7_654_321, &[data[7_654_321] ^ 1]).expect("write");
    assert_ne!(b.crc32c(buf.dev, n as u64).unwrap(), want);
    b.free(buf);
}

#[test]
fn an_empty_graph_can_be_captured_and_run() {
    let mut b = CudaBackend::new().expect("backend");
    let src = b.alloc(4096, MemClass::Scratch).unwrap();
    let dst = b.alloc(4096, MemClass::Scratch).unwrap();
    b.write(src.dev, &[7u8; 4096]).unwrap();
    b.begin_graph().expect("begin");
    b.copy(dst.all(), src.all()).expect("captured copy");
    let g = b.end_graph().expect("end");
    let mut out = vec![0u8; 4096];
    b.read(dst.dev, &mut out).unwrap();
    assert!(out.iter().all(|&x| x == 0), "a captured copy must not run before the graph is launched");
    b.run_graph(g).expect("launch");
    b.read(dst.dev, &mut out).unwrap();
    assert!(out.iter().all(|&x| x == 7));
}
