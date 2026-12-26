//! Check P1's four-matrix load and identify the lane supplying a bad shared row.
use sparkplug_prototype_tests::p1_emu_ldmatrix;
use std::os::unix::process::ExitStatusExt;
use std::process::Command;

fn load(seed: u64, fault: u32) -> [u32; 512] {
    let mut out = [0; 512];
    // Two blocks of two warps, four words per lane.
    unsafe { p1_emu_ldmatrix(seed, fault, out.as_mut_ptr()) };
    out
}

#[test]
fn ldmatrix_rows() {
    const CHILD: &str = "SPARKPLUG_LDMATRIX_CHILD";
    if let Ok(case) = std::env::var(CHILD) {
        let (seed, fault) = case.split_once(',').unwrap();
        load(seed.parse().unwrap(), fault.parse().unwrap());
        panic!("accepted an invalid row");
    }

    for seed in [7, 0x0123_4567_89ab_cdef, 0x9e37_79b9_7f4a_7c15] {
        let out = load(seed, 0);
        // Each eight-row matrix sends four consecutive words per row to a quad of lanes.
        for src in 0..512 {
            let warp = src / 128;
            let matrix = (src / 32) % 4;
            let lane = src % 32;
            assert_eq!(out[warp * 128 + lane * 4 + matrix], 0xabcd_0000 | src as u32, "seed {seed}, word {src}");
        }

        for (fault, thread) in [(1, 45), (2, 6)] {
            let child = Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "ldmatrix_rows", "--nocapture"])
                .env(CHILD, format!("{seed},{fault}"))
                .output()
                .unwrap();
            let why = "cuda_emu: ldmatrix: a row is outside shared memory or not aligned";
            let expected = format!("{why} (block 1.0.0, thread {thread}, warp {}, lane {})\n", thread / 32, thread % 32);
            assert_eq!(child.status.signal(), Some(6), "expected SIGABRT for seed {seed}, fault {fault}");
            assert_eq!(String::from_utf8(child.stderr).unwrap(), expected, "seed {seed}, fault {fault}");
        }
    }
}
