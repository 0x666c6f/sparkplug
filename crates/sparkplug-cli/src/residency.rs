//! `sparkplug bench --suite residency` (ROADMAP M0 item 12, gate G-C0): the device attributes of
//! WEIGHT_FORMAT.md §7.2, then for every residency tier of §7.3 the load time by stage and the
//! bandwidth of a streaming read-only kernel over the whole payload of the artifact.
//!
//! One process, one CUDA context; tiers run one after the other and each is unloaded before the
//! next. Page-cache state matters and is reported (`pmd_mapped`): a file read in through the
//! `MADV_HUGEPAGE` mapping sits in 2 MiB folios, one read in with `read()` does not.
use std::io::Write;
use std::time::Instant;

use serde_json::json;
use sparkplug_core::backend::Backend;
use sparkplug_cuda::CudaBackend;
use sparkplug_format::reader::{MlockPolicy, MmapStore, OpenOptions, ResidencyPolicy};

use crate::bench::report::{Cmp, Criterion, Gate};
use crate::cli::{BenchArgs, Residency};
use crate::fail::{Fail, Result, DEVICE_FAULT, DEVICE_UNSUPPORTED, IO, USAGE};

/// The load-time budget of the residency stage (WEIGHT_FORMAT.md §7.5).
const LOAD_BUDGET_S: f64 = 1.2;

fn gbps(bytes: u64, s: f64) -> f64 {
    if s > 0.0 {
        bytes as f64 / s / 1e9
    } else {
        0.0
    }
}

/// The suite, up to G-C0 as it judged it.
pub fn run(a: BenchArgs) -> Result<Gate> {
    let artifact = a.artifact.clone().ok_or_else(|| Fail::new(USAGE, "bench --suite residency needs an artifact"))?;
    let t = Instant::now();
    let mut backend = CudaBackend::new().map_err(|e| Fail::new(DEVICE_UNSUPPORTED, format!("CUDA backend: {e}")))?;
    let context_s = t.elapsed().as_secs_f64();
    let info = backend.device_info().expect("a CUDA backend reports its device");
    let name = String::from_utf8_lossy(&info.name).trim_end_matches('\0').to_string();
    let attrs = json!({
        "name": name, "compute_capability": format!("{}.{}", info.cc_major, info.cc_minor), "sm_count": info.sm_count,
        "total_mem_bytes": info.total_mem_bytes, "integrated": info.integrated, "can_map_host_memory": info.can_map_host_memory,
        "unified_addressing": info.unified_addressing, "host_register_supported": info.host_register_supported,
        "host_register_read_only_supported": info.host_register_read_only_supported,
        "can_use_host_pointer_for_registered_mem": info.can_use_host_pointer_for_registered_mem,
        "pageable_memory_access": info.pageable_memory_access, "pageable_uses_host_page_tables": info.pageable_uses_host_page_tables,
        "concurrent_managed_access": info.concurrent_managed_access, "direct_managed_mem_access_from_host": info.direct_managed_mem_access_from_host,
        "regs_per_sm": info.reserved[0], "shared_mem_per_sm": info.reserved[1], "shared_mem_per_block_optin": info.reserved[2],
        "max_threads_per_sm": info.reserved[3], "l2_cache_bytes": info.reserved[4], "context_create_s": context_s,
    });
    let mut out = std::io::stdout().lock();
    let _ = writeln!(
        out,
        "sparkplug bench · suite residency · {name} (cc {}.{}, {} SMs) · context {:.3} s",
        info.cc_major, info.cc_minor, info.sm_count, context_s
    );
    let _ = writeln!(
        out,
        "attributes: integrated {} · map_host {} · unified_addressing {} · host_register {} (read_only {}) · host_ptr_for_registered {} · pageable {} (host_page_tables {}) · managed concurrent {} / direct-from-host {}",
        info.integrated,
        info.can_map_host_memory,
        info.unified_addressing,
        info.host_register_supported,
        info.host_register_read_only_supported,
        info.can_use_host_pointer_for_registered_mem,
        info.pageable_memory_access,
        info.pageable_uses_host_page_tables,
        info.concurrent_managed_access,
        info.direct_managed_mem_access_from_host
    );
    let _ = writeln!(
        out,
        "sizing: {} registers/SM · {} B shared/SM · {} B shared/block (opt-in) · {} threads/SM · L2 {} B · {} B device memory",
        info.reserved[0], info.reserved[1], info.reserved[2], info.reserved[3], info.reserved[4], info.total_mem_bytes
    );
    let tiers: Vec<ResidencyPolicy> = match a.engine.residency {
        Residency::Auto => {
            vec![ResidencyPolicy::Pageable, ResidencyPolicy::Registered, ResidencyPolicy::Hybrid, ResidencyPolicy::Device, ResidencyPolicy::Pinned]
        }
        one => vec![ResidencyPolicy::from_name(one.name()).expect("a CLI residency name")],
    };
    let _ = writeln!(
        out,
        "{:<11} {:>8} {:>9} {:>9} {:>8} {:>8} {:>8} {:>10} {:>10} {:>10} {:>8}  status",
        "tier", "load_s", "populate", "register", "alloc", "copy", "pmd_GiB", "first_GB/s", "best_GB/s", "payload_GB", "≤1.2s"
    );
    let mut rows = vec![];
    let mut checksums: Vec<u64> = vec![];
    for tier in tiers {
        let label = format!("{tier:?}").to_lowercase();
        // No prefault here: the first pass is reported separately so that it shows what a first
        // touch costs on each tier.
        // No lock either: the suite times the tiers themselves.
        let opts = OpenOptions { residency: tier, prefault: false, mlock: MlockPolicy::Off, ..OpenOptions::default() };
        let (mut store, rep) = match MmapStore::open_on(&artifact, opts, &mut backend) {
            Ok(v) => v,
            Err(e) => {
                let _ = writeln!(
                    out,
                    "{label:<11} {:>8} {:>9} {:>9} {:>8} {:>8} {:>8} {:>10} {:>10} {:>10} {:>8}  unavailable: {e}",
                    "-", "-", "-", "-", "-", "-", "-", "-", "-", "-"
                );
                rows.push(json!({"tier": label, "available": false, "reason": e.to_string()}));
                continue;
            }
        };
        let ranges = store.section_ranges();
        let payload: u64 = ranges.iter().map(|r| r.2 / 16 * 16).sum();
        let mut passes = vec![];
        let mut sum = 0u64;
        for pass in 0..4 {
            let mut secs = 0.0;
            let mut x = 0u64;
            for (name, dev, bytes) in &ranges {
                let r = backend
                    .stream_read(*dev, bytes / 16 * 16)
                    .map_err(|e| Fail::new(DEVICE_FAULT, format!("{label}: streaming read of {name}: {e}")))?
                    .expect("a CUDA backend has the streaming kernel");
                secs += r.seconds;
                x = x.rotate_left(1) ^ r.checksum;
            }
            if pass == 0 {
                sum = x;
            } else if x != sum {
                return Err(Fail::new(DEVICE_FAULT, format!("{label}: the payload checksum changed between passes")));
            }
            passes.push(secs);
        }
        checksums.push(sum);
        let best = passes[1..].iter().cloned().fold(f64::INFINITY, f64::min);
        let within = rep.total_s <= LOAD_BUDGET_S;
        let _ = writeln!(
            out,
            "{:<11} {:>8.3} {:>9.3} {:>9.3} {:>8.3} {:>8.3} {:>8.2} {:>10.1} {:>10.1} {:>10.3} {:>8}  ok (checksum {:016x})",
            label,
            rep.total_s,
            rep.populate_s,
            rep.register_s,
            rep.alloc_s,
            rep.copy_s,
            rep.pmd_mapped_bytes as f64 / (1u64 << 30) as f64,
            gbps(payload, passes[0]),
            gbps(payload, best),
            payload as f64 / 1e9,
            if within { "yes" } else { "no" },
            sum
        );
        rows.push(json!({
            "tier": label, "available": true, "residency": rep.residency,
            "load_s": rep.total_s, "map_s": rep.map_s, "populate_s": rep.populate_s, "register_s": rep.register_s,
            "alloc_s": rep.alloc_s, "copy_s": rep.copy_s, "check_s": rep.check_s,
            "device_bytes": rep.device_bytes, "pinned_bytes": rep.pinned_bytes, "zero_copy_bytes": rep.zero_copy_bytes,
            "pmd_mapped_bytes": rep.pmd_mapped_bytes, "payload_bytes": payload,
            "first_pass_s": passes[0], "first_pass_gb_s": gbps(payload, passes[0]),
            "best_pass_s": best, "best_gb_s": gbps(payload, best),
            "within_load_budget": within, "checksum": format!("{sum:016x}"),
        }));
        store.unload(&mut backend).map_err(|e| Fail::new(DEVICE_FAULT, format!("{label}: unload: {e}")))?;
    }
    if checksums.windows(2).any(|w| w[0] != w[1]) {
        return Err(Fail::new(DEVICE_FAULT, "the tiers disagree on the payload checksum"));
    }
    let fits: Vec<&str> = rows.iter().filter(|r| r["within_load_budget"] == true).filter_map(|r| r["tier"].as_str()).collect();
    let _ = writeln!(
        out,
        "gate G-C0: load ≤ {LOAD_BUDGET_S} s on {} — {}",
        if fits.is_empty() { "no tier".to_string() } else { fits.join(", ") },
        if fits.is_empty() { "FAIL (the cold-start gate must be re-planned in writing)" } else { "PASS" }
    );
    let report = json!({"suite": "residency", "artifact": artifact.display().to_string(), "device": attrs, "load_budget_s": LOAD_BUDGET_S, "tiers": rows, "gate_g_c0": !fits.is_empty()});
    if let Some(path) = &a.report {
        std::fs::write(path, serde_json::to_string_pretty(&report).unwrap_or_default()).map_err(|e| Fail::new(IO, format!("{}: {e}", path.display())))?;
    }
    let within = Criterion::new("residency tiers that load within it", fits.len() as f64, Cmp::AtLeast, 1.0, "");
    Ok(Gate::new("G-C0", format!("the artifact loads in {LOAD_BUDGET_S} s"), vec![within]))
}
