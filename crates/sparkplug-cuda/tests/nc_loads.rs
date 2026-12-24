//! Which loads of the kernels are `.nc`. The wait for the predecessor (`spk_pdl_wait`) does not order such a load, and
//! of two at one address, one on each side of the wait, nvcc keeps the first (kernels/spk_l2hint.cuh). So `.nc` is for
//! weights, which no kernel writes: activations or KV rows loaded that way can be what was there before.
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::process::Command;

#[path = "launchers/source.rs"]
mod source;
use source::{body, without_comments};

const KERNELS: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/kernels");

fn kernel_file(name: &str) -> String {
    without_comments(&std::fs::read_to_string(Path::new(KERNELS).join(name)).unwrap())
}

/// The loads of spk_l2hint.cuh. true: it is ordered, a volatile load without `.nc`, which stays on its side of the
/// wait. false: it is `.nc` and free to move.
fn loads_of_the_header() -> BTreeMap<String, bool> {
    let (header, mut loads) = (kernel_file("spk_l2hint.cuh"), BTreeMap::new());
    for helper in header.split("__device__ __forceinline__ ").skip(1) {
        let name = helper.split('(').next().unwrap().rsplit(' ').next().unwrap();
        let body = &helper[body(helper).unwrap()];
        let by_another = loads.iter().find(|(other, _)| body.contains(&format!(" {other}("))).map(|(_, &ordered)| ordered);
        if body.contains("ld.global") || by_another.is_some() {
            let (nc, volatile) = (body.contains("asm(\"ld.global.nc."), body.contains("asm volatile(\"ld.global.L"));
            assert!(by_another.is_some() || nc != volatile, "{name}: neither `.nc` nor ordered, or both");
            loads.insert(name.to_owned(), by_another.unwrap_or(volatile));
        }
    }
    loads
}

/// The words of a text: where each starts, and what comes behind it.
fn words(text: &str) -> impl Iterator<Item = (usize, &str, &str)> {
    let is_word = |c: char| c.is_alphanumeric() || c == '_';
    let mut at = 0;
    std::iter::from_fn(move || {
        let start = at + text[at..].find(is_word)?;
        at = text[start..].find(|c| !is_word(c)).map_or(text.len(), |len| start + len);
        Some((start, &text[start..at], &text[at..]))
    })
}

/// The variable that an address is made from: `p.bias` of `(const float*)(p.bias + i) + 1`.
fn variable(mut address: &str) -> &str {
    while let Some(inner) = address.trim_start().strip_prefix('(') {
        address = inner.split_once("*)").filter(|(cast, _)| !cast.contains(['(', ')'])).map_or(inner, |(_, after)| after);
    }
    address.trim_start().split(|c: char| !c.is_alphanumeric() && c != '_' && c != '.').next().unwrap()
}

/// Every load that is `.nc`, or that nvcc may make so, reads one of these. If a new one is a weight, it belongs into the
/// list. If a kernel of the step writes it, it takes a plain load behind the wait, or an ordered one of the header.
#[test]
fn only_weights_are_loaded_by_nc() {
    let weights = [
        ("common.cuh", "p"), // spk_ld_weight, for its callers
        ("head_rescore.cuh", "scl tile tp"),
        ("k02_resid_norm.cu", "weight_a weight_b"),
        ("k03_batch.cu", "tw"),
        ("k03_linear.cu", "h l ts tw wr"),
        ("k03_linear.cuh", "hi lo sc tile"),
        ("k04_fp8.cu", "scales tw"), // the stored tiles; the E4M3 operands are another kernel's output of the pass
        ("k05_router.cu", "at p.bias w wr"),
        ("k06_batch.cu", "cl sl"),
        ("k06_experts.cu", "cl codes ph pl sc scales sl"),
        ("k08_batch.cu", "cl sl"),
        ("k08_columns.cu", "c far_row plane rec row"),
        ("k08_s2.cu", "ch cl o plane r.far rec"),
        ("k11_dsa.cu", "w"),
        ("k13_screen.cu", "at cw pw"),
        ("l1_draft_screen.cu", "cw pw"),
        ("l2_sparse_w2.cu", "codes scales"),
        ("stream.cu", "p"), // the reader of the bandwidth test
        ("vision.cu", "weight"),
    ];
    let ordered = loads_of_the_header();
    let mut found = BTreeMap::<String, BTreeSet<String>>::new();
    for file in std::fs::read_dir(KERNELS).unwrap() {
        let file = file.unwrap().file_name().into_string().unwrap();
        if file == "spk_l2hint.cuh" {
            continue;
        }
        // Without the first line of a macro, where the address is a parameter of it.
        let text: Vec<_> = kernel_file(&file).lines().filter(|line| !line.starts_with('#')).map(str::to_owned).collect();
        let text = text.join("\n");
        let own = text.split("ld.global").collect::<Vec<_>>();
        assert!(
            own.windows(2).all(|load| load[0].ends_with("asm volatile(\"") && !load[1].starts_with(".nc")),
            "{file}: a load of its own that is not ordered"
        );
        for (at, word, behind) in words(&text) {
            let nc = word == "__ldg" || word.ends_with("_LDW") || word.starts_with("spk_ld_") && ordered.get(word) != Some(&true);
            // nvcc loads through such a parameter with `.nc` by itself.
            let parameter = word.starts_with("__restrict") && text[..at].rsplit(['(', ',']).next().unwrap().contains("const ");
            if nc || parameter {
                let read = variable(if nc { behind.split_once('(').unwrap().1 } else { behind });
                if read != "const" {
                    found.entry(file.clone()).or_default().insert(read.to_owned());
                }
            }
        }
    }
    let found: Vec<_> = found.into_iter().map(|(file, read)| (file, Vec::from_iter(read).join(" "))).collect();
    assert_eq!(found, weights.map(|(file, read)| (file.to_owned(), read.to_owned())));
}

/// The ordered loads: for a kernel's first weights in front of the wait, and for what another kernel of the step wrote,
/// behind it. With `SPARKPLUG_CUDA_BIN` set to the `bin` directory of a CUDA toolkit also what nvcc makes of the two
/// loads that ask L2 to keep their lines, which needs no device.
#[test]
fn an_ordered_load_stays_on_its_side_of_the_wait() {
    let ordered: Vec<_> = loads_of_the_header().into_iter().filter(|&(_, ordered)| ordered).map(|(name, _)| name).collect();
    assert_eq!(ordered, ["spk_ld_block16_early", "spk_ld_gather16", "spk_ld_keep16_ordered", "spk_ld_stream16_early"]);

    let Some(bin) = std::env::var_os("SPARKPLUG_CUDA_BIN") else {
        println!("SPARKPLUG_CUDA_BIN is not set: read the header, but did not compile it");
        return;
    };
    let run = |tool: &str, args: &str, files: &[&Path]| {
        let out = Command::new(Path::new(&bin).join(tool)).current_dir(env!("CARGO_MANIFEST_DIR")).args(args.split(' ')).args(files).output().unwrap();
        assert!(out.status.success(), "{tool}: {}", String::from_utf8_lossy(&out.stderr));
        String::from_utf8(out.stdout).unwrap()
    };
    let dir = tempfile::tempdir().unwrap();
    let (cu, cubin) = (dir.path().join("twice.cu"), dir.path().join("twice.cubin"));
    let twice = |load: &str| {
        format!(
            "extern \"C\" __global__ void {load}_twice(const uint8_t* at, uint4* out) {{
               const uint64_t policy = spk_l2_policy_evict_last();
               out[0] = {load}(at, policy);
               spk_pdl_wait();
               out[1] = {load}(at, policy);
             }}\n"
        )
    };
    let source = format!("#include \"common.cuh\"\n{}{}", twice("spk_ld_keep16"), twice("spk_ld_keep16_ordered"));
    std::fs::write(&cu, source).unwrap();
    run("nvcc", "-arch=sm_121a -cubin -O3 -std=c++17 -Iinclude -Ikernels -o", &[&cubin, &cu]);
    let code = run("cuobjdump", "-sass", &[&cubin]);
    for (load, sides) in [("spk_ld_keep16", [1, 0]), ("spk_ld_keep16_ordered", [1, 1])] {
        let kernel = code.split("Function : ").find(|kernel| kernel.starts_with(&format!("{load}_twice"))).unwrap();
        let (before, behind) = kernel.split_once("ACQBULK").unwrap();
        assert_eq!([before, behind].map(|side| side.matches(" LDG.").count()), sides, "{load}: {kernel}");
        assert_eq!(kernel.contains(".CONSTANT"), !load.ends_with("_ordered"), "{load}: {kernel}");
    }
}
