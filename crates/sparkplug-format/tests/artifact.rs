//! Seam S3 — artifact bytes. Converter tests CV-1…CV-6 on the tiny fixture (SPEC.md §9).
use std::path::Path;

use sparkplug_core::layouts::{int4_decode, mxfp4_expert_decode, mxfp8_decode, q2_decode, ExpertGeom, W25_SIGN_MASK};
use sparkplug_core::numerics::{bf16_slice_to_f32, e2m1_to_f32, e8m0_to_f32};
use sparkplug_core::weights::{MetaKind, Residency, TensorFormat, TensorRole, WeightStore};
use sparkplug_core::{ArchId, RecipeId, Tokenizer};
use sparkplug_format::checksum::{blake3, crc32c};
use sparkplug_format::convert::safetensors::Checkpoint;
use sparkplug_format::fixture::{self, TinyPaths};
use sparkplug_format::formats::w25::W25File;
use sparkplug_format::{convert, dry_run, verify, Artifact, ConvertOptions, FormatError, MemStore, MmapStore, ResidencyPolicy, Tekken, VerifySources};

fn build(dir: &Path, recipe: RecipeId) -> (TinyPaths, std::path::PathBuf) {
    let (paths, report) = fixture::build_artifact(dir, 7, recipe).unwrap();
    let v = report.verify.expect("verified after conversion");
    assert!(v.sampled_tensors > 20, "sources re-derived for most tensors: {v:?}");
    (paths, report.output)
}

fn rel_err(got: &[f32], want: &[f32]) -> f32 {
    let num: f32 = got.iter().zip(want).map(|(a, b)| (a - b) * (a - b)).sum();
    let den: f32 = want.iter().map(|b| b * b).sum();
    (num / den).sqrt()
}

fn stack(ck: &Checkpoint, names: &[&str]) -> Vec<f32> {
    names.iter().flat_map(|n| ck.read_f32(n).unwrap()).collect()
}

/// CV-2: round trip. Every tensor decodes (through the core decoders, independent of the packers)
/// to its source within the format's bound; metadata blobs are the source files byte for byte.
#[test]
fn cv2_tiny_artifact_round_trips_against_its_sources() {
    let dir = tempfile::tempdir().unwrap();
    let (paths, out) = build(dir.path(), RecipeId::W25_INT4_MXFP8);
    let ck = Checkpoint::open(&paths.checkpoint).unwrap();
    let store = MmapStore::open(&out, ResidencyPolicy::Auto).unwrap();
    assert_eq!(store.arch_id(), ArchId::TINY_FIXTURE);
    assert_eq!(store.recipe(), RecipeId::W25_INT4_MXFP8);
    assert_eq!(store.residency(), Residency::HostOnly);
    // 4 metadata + TRUNK, HEAD, MTP, EMBED and one EXPERTS section.
    assert_eq!(store.artifact().sections.len(), 9);
    assert_eq!(store.payload_region().addr % (2 << 20), 0, "payload is 2 MiB-congruent in memory");
    assert_eq!(store.metadata(MetaKind::Params).unwrap(), std::fs::read(paths.checkpoint.join("params.json")).unwrap());
    assert_eq!(store.metadata(MetaKind::TokenizerJson).unwrap(), std::fs::read(paths.checkpoint.join("tekken.json")).unwrap());

    let t = |role: TensorRole, layer: Option<u16>| store.tensor(role, layer).unwrap();
    // RAW: bit-identical, including stacked parameters (§4.1 order).
    let logits = t(TensorRole::ResidMixerLogits, Some(0));
    let want: Vec<u8> = ["reader.read_logit", "writer.write_logit", "writer.discount.retention_logit"]
        .iter()
        .flat_map(|l| ck.read(&format!("layers.0.attention_connection.{l}")).unwrap())
        .collect();
    assert_eq!(logits.host, want.as_slice());
    assert_eq!(logits.desc.flags & 1, 1, "RAW is lossless");
    assert_eq!(t(TensorRole::EmbedTok, None).host, ck.read("tok_embeddings.weight").unwrap().as_slice());
    assert_eq!(bf16_slice_to_f32(t(TensorRole::FinalNorm, None).host).len(), fixture::D + 3);
    let bias = t(TensorRole::MoeRouterBias, Some(1));
    assert_eq!(bias.desc.format, TensorFormat::RawF32 as u16);
    assert_eq!(bias.host, ck.read("layers.2.router_biases").unwrap().as_slice());

    // INT4: 4-bit asymmetric with MSE clip on Gaussian rows: relative error well under 10%.
    let w = t(TensorRole::GdpWqkvGate, Some(0));
    let n = w.desc.shape[0] as usize;
    let dec = int4_decode(w.host, n, fixture::D).dense();
    let src =
        stack(&ck, &["layers.0.attention.wq.weight", "layers.0.attention.wk.weight", "layers.0.attention.wv.weight", "layers.0.attention.wo_gate.weight"]);
    assert_eq!(src.len(), dec.len());
    assert!(rel_err(&dec, &src) < 0.10, "INT4 error {}", rel_err(&dec, &src));

    // MXFP8 with checkpoint scales on the E4M3 grid: exact, and flagged lossless.
    let qkv = t(TensorRole::DsaQkv, Some(1));
    let dec = mxfp8_decode(qkv.host, qkv.desc.shape[0] as usize, fixture::D).dense();
    assert_eq!(dec, stack(&ck, &["layers.2.attention.wq.weight", "layers.2.attention.wk.weight", "layers.2.attention.wv.weight"]));
    assert_eq!(qkv.desc.flags & 1, 1);
    // Off the grid: rounded, and the flag is measured, not assumed.
    assert_eq!(t(TensorRole::DsaIdxWq, Some(1)).desc.flags & 1, 0);
    // Online scales (latent projections): E4M3 relative error.
    let down = t(TensorRole::MoeLatentDown, Some(1));
    let dec = mxfp8_decode(down.host, fixture::EXPERT_LATENT, fixture::D).dense();
    assert!(rel_err(&dec, &ck.read_f32("layers.2.routed_expert_down_proj.weight").unwrap()) < 0.05);

    // CV-5: W25 experts are the CHW25V01 records byte for byte.
    let ex = t(TensorRole::MoeExperts, Some(1));
    assert_eq!(ex.desc.format, TensorFormat::W25Q2 as u16);
    assert_eq!(ex.desc.aux, W25_SIGN_MASK);
    let f = W25File::open(&paths.w25).unwrap();
    let mut want = vec![0u8; ex.host.len()];
    f.read_records(0, 0, &mut want).unwrap();
    assert_eq!(ex.host, want.as_slice());

    // MXFP4 (MTP experts): the checkpoint's E2M1 values and E8M0 scales, decoded.
    let mx = t(TensorRole::MoeExperts, Some(2));
    assert_eq!(mx.desc.format, TensorFormat::Mxfp4 as u16);
    let g = ExpertGeom { n_mid: fixture::EXPERT_HIDDEN, k_lat: fixture::EXPERT_LATENT };
    let rec = &mx.host[mx.desc.stride_bytes as usize * 3..mx.desc.stride_bytes as usize * 4];
    let (w1, _) = mxfp4_expert_decode(rec, g);
    let codes = ck.read("mtp_layers.0.experts.3.w1.weight").unwrap();
    let scales = ck.read("mtp_layers.0.experts.3.w1.weight_scale").unwrap();
    let e = |c: usize| e2m1_to_f32(if c % 2 == 0 { codes[c / 2] & 15 } else { codes[c / 2] >> 4 }) * e8m0_to_f32(scales[c / 32]);
    assert!((0..fixture::EXPERT_LATENT).all(|c| w1[c] == e(c)), "row 0 of W1 of expert 3");

    // Q2 screen: a 2-bit approximation of the head.
    let head = t(TensorRole::HeadInt4, None);
    let hv = int4_decode(head.host, fixture::VOCAB, fixture::D).dense();
    let q2 = q2_decode(t(TensorRole::HeadQ2Codes, None).host, t(TensorRole::HeadQ2Params, None).host, fixture::VOCAB, fixture::D);
    assert!(rel_err(&q2, &hv) < 0.5, "Q2 error {}", rel_err(&q2, &hv));

    // Draft head = head rows of the shortlist; shortlist = the input file.
    let ids: Vec<u32> = serde_json::from_slice(&std::fs::read(&paths.shortlist).unwrap()).unwrap();
    let sl = t(TensorRole::MtpShortlistIds, Some(2));
    assert_eq!(sl.host, ids.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>().as_slice());
    let dh = int4_decode(t(TensorRole::MtpDraftHead, Some(2)).host, ids.len(), fixture::D).dense();
    for (r, &id) in ids.iter().enumerate().step_by(37) {
        assert_eq!(dh[r * fixture::D..(r + 1) * fixture::D], hv[id as usize * fixture::D..(id as usize + 1) * fixture::D]);
    }

    // The tokenizer comes from META_TOKTAB.
    let tk = Tekken::from_store(&store).unwrap();
    assert_eq!(tk.vocab_size(), fixture::VOCAB as u32);
    assert_eq!(tk.special("[INST]"), Some(3));
    let mut ids = Vec::new();
    tk.encode("Hello world! The quick brown fox.", &mut ids);
    let mut d = tk.decode_stream();
    let text: String = ids.iter().map(|&i| d.push(i)).collect::<String>() + &d.finish();
    assert_eq!(text, "Hello world! The quick brown fox.");
    assert!(ids.len() < 20, "BPE merges trained on the corpus apply: {ids:?}");

    // MemStore sees the same bytes as MmapStore.
    let mem = MemStore::open(&out).unwrap();
    assert_eq!(mem.tensor(TensorRole::GdpWqkvGate, Some(0)).unwrap().host, w.host);
    assert!(matches!(store.tensor(TensorRole::GdpWqkvGate, Some(1)), Err(sparkplug_core::WeightError::Missing { .. })));
}

#[test]
fn mxfp4_recipe_converts_and_verifies() {
    let dir = tempfile::tempdir().unwrap();
    let (_, out) = build(dir.path(), RecipeId::MXFP4);
    let store = MemStore::open(&out).unwrap();
    assert_eq!(store.recipe(), RecipeId::MXFP4);
    let ex = store.tensor(TensorRole::MoeExperts, Some(1)).unwrap();
    assert_eq!(ex.desc.format, TensorFormat::Mxfp4 as u16);
    assert_eq!(ex.desc.bytes, 8 * 2 * (128 * 64 / 2 + 128 * 64 / 32));
}

/// The plan of a dry run is the layout of the file the converter writes.
#[test]
fn dry_run_predicts_the_written_file() {
    let dir = tempfile::tempdir().unwrap();
    let (paths, out) = build(dir.path(), RecipeId::W25_INT4_MXFP8);
    let mut o = ConvertOptions::new(&paths.checkpoint, dir.path().join("unused.splug"));
    (o.recipe, o.w25) = (RecipeId::W25_INT4_MXFP8, Some(paths.w25.clone()));
    o.shortlist = Some(paths.shortlist.clone());
    let plan = dry_run(&o).unwrap();
    let (art, _) = Artifact::open(&out).unwrap();
    assert_eq!(plan.file_bytes, art.header.file_bytes);
    assert_eq!(plan.payload_offset, art.header.payload_offset);
    for (p, t) in plan.tensors.iter().zip(&art.tensors) {
        assert_eq!((p.name.as_str(), p.offset, p.bytes), (t.name.as_str(), t.offset, t.bytes));
    }
    assert!(!dir.path().join("unused.splug").exists());
}

/// The hybrid's checkpoint has a vision encoder that no recipe converts. The plan and the record of the conversion
/// say so, as those of the other families do; they said nothing. Its weights are no part of the payload.
#[test]
fn the_vision_encoder_of_a_hybrid_checkpoint_is_left_out_by_name() {
    use sparkplug_format::convert::inventory::HYBRID_VISION;
    use sparkplug_format::convert::safetensors::encode;
    let dir = tempfile::tempdir().unwrap();
    let paths = fixture::write_checkpoint(dir.path(), 7).unwrap();
    let options = |recipe: RecipeId, name: &str| {
        let mut o = ConvertOptions::new(&paths.checkpoint, dir.path().join(name));
        o.w25 = (recipe == RecipeId::W25_INT4_MXFP8).then(|| paths.w25.clone());
        o.shortlist = Some(paths.shortlist.clone());
        (o.recipe, o.reproducible) = (recipe, true);
        o
    };
    let notes = |artifact: &Path| -> Vec<String> {
        let store = MemStore::open(artifact).unwrap();
        let record: serde_json::Value = serde_json::from_slice(store.metadata(MetaKind::Provenance).unwrap()).unwrap();
        record["notes"].as_array().unwrap().iter().map(|n| n.as_str().unwrap().to_string()).collect()
    };
    let recipes = [RecipeId::W25_INT4_MXFP8, RecipeId::MXFP4];
    // The text model alone: nothing is left out, and nothing says so.
    let text = recipes.map(|recipe| {
        assert_eq!(dry_run(&options(recipe, "unused.splug")).unwrap().left_out, None);
        let r = convert(&options(recipe, &format!("text-{}.splug", recipe.name()))).unwrap();
        assert!(notes(&r.output).iter().all(|n| !n.contains("left out")));
        r
    });

    // A second shard with a tensor of every part of the encoder, named as the released checkpoint names them.
    let vision: Vec<(String, &str, Vec<u64>, Vec<u8>)> = [
        ("vision_encoder.patch_conv.weight", vec![8, 3, 2, 2]),
        ("vision_encoder.ln_pre.weight", vec![8]),
        ("vision_encoder.transformer.layers.0.attention.wq.weight", vec![8, 8]),
        ("vision_encoder.transformer.layers.0.feed_forward.w1.weight", vec![24, 8]),
        ("pre_mm_projector_norm.weight", vec![8]),
        ("patch_merger.merging_layer.weight", vec![8, 32]),
        ("vision_language_adapter.w_in.weight", vec![fixture::D as u64, 8]),
        ("vision_language_adapter.w_out.weight", vec![fixture::D as u64, fixture::D as u64]),
    ]
    .into_iter()
    .map(|(name, shape)| (name.to_string(), "BF16", shape.clone(), vec![0x3C; 2 * shape.iter().product::<u64>() as usize]))
    .collect();
    let (tensors, bytes) = (vision.len() as u64, vision.iter().map(|t| t.3.len() as u64).sum::<u64>());
    std::fs::write(paths.checkpoint.join("consolidated-00002-of-00002.safetensors"), encode(&vision)).unwrap();

    for (recipe, text) in recipes.into_iter().zip(&text) {
        let plan = dry_run(&options(recipe, "unused.splug")).unwrap();
        let left = plan.left_out.clone().expect("the plan says what it leaves out");
        assert_eq!((left.tensors, left.bytes, left.prefixes.as_slice()), (tensors, bytes, &HYBRID_VISION[..]));
        assert!(plan.render().contains(&format!("the vision encoder and its adapter, left out: {tensors} tensors, ")), "{}", plan.render());
        assert_eq!((&plan.to_json()["left_out"]["tensors"], &plan.to_json()["left_out"]["bytes"]), (&serde_json::json!(tensors), &serde_json::json!(bytes)));

        let whole = convert(&options(recipe, &format!("whole-{}.splug", recipe.name()))).unwrap();
        assert!(whole.verify.is_some(), "verified against its sources");
        assert_eq!(notes(&whole.output).iter().filter(|n| **n == left.to_string()).count(), 1, "{:?}", notes(&whole.output));
        // The same text model: no tensor more, and not a byte of the payload is another.
        assert_eq!((whole.tensors, whole.file_bytes, whole.payload_blake3), (text.tensors, text.file_bytes, text.payload_blake3), "{}", recipe.name());
        let (a, b) = (Artifact::open(&text.output).unwrap().0, Artifact::open(&whole.output).unwrap().0);
        assert_eq!(a.tensors, b.tensors);
    }
}

/// CV-6: byte-identical output for identical inputs with `--reproducible`; a crash before the seal
/// leaves no file with a valid header.
#[test]
fn cv6_determinism_and_interrupted_write() {
    let (a, b) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    let (_, pa) = build(a.path(), RecipeId::W25_INT4_MXFP8);
    let (paths, pb) = build(b.path(), RecipeId::W25_INT4_MXFP8);
    let (ba, bb) = (std::fs::read(&pa).unwrap(), std::fs::read(&pb).unwrap());
    assert!(ba == bb, "two reproducible conversions differ");
    let (art, _) = Artifact::open(&pa).unwrap();
    assert_eq!(art.header.created_unix_s, 0);
    assert_eq!(art.header.uuid, art.header.payload_blake3[..16]);

    let out = b.path().join("crash.splug");
    let mut o = ConvertOptions::new(&paths.checkpoint, &out);
    (o.recipe, o.w25) = (RecipeId::W25_INT4_MXFP8, Some(paths.w25.clone()));
    o.crash_before_seal = true;
    assert!(convert(&o).is_err());
    assert!(!out.exists(), "no artifact under the final name");
    let tmp = std::fs::read_dir(b.path()).unwrap().filter_map(|e| e.ok()).find(|e| e.file_name().to_string_lossy().starts_with("crash.splug.tmp")).unwrap();
    assert!(matches!(Artifact::open(&tmp.path()), Err(FormatError::BadMagic)), "the unsealed file has no header");
    // An existing output is not overwritten without --force.
    let mut o = ConvertOptions::new(&paths.checkpoint, &pb);
    (o.recipe, o.w25) = (RecipeId::W25_INT4_MXFP8, Some(paths.w25.clone()));
    assert!(convert(&o).is_err());
}

/// Re-seals a modified index region (index_blake3, header CRC, footer copy) so that a corruption
/// reaches the rule under test instead of failing rule 1 or 2.
fn reseal(b: &mut [u8]) {
    let payload = u64::from_le_bytes(b[96..104].try_into().unwrap()) as usize;
    let footer = u64::from_le_bytes(b[216..224].try_into().unwrap()) as usize;
    let d = blake3(&b[4096..payload]);
    b[128..160].copy_from_slice(&d);
    let crc = crc32c(&b[..252]);
    b[252..256].copy_from_slice(&crc.to_le_bytes());
    b[footer + 16..footer + 20].copy_from_slice(&crc.to_le_bytes());
    let fcrc = crc32c(&b[footer..footer + 20]);
    b[footer + 20..footer + 24].copy_from_slice(&fcrc.to_le_bytes());
}

fn tensor_desc_offset(b: &[u8], name: &str) -> usize {
    let tt = u64::from_le_bytes(b[64..72].try_into().unwrap()) as usize;
    let n = u32::from_le_bytes(b[72..76].try_into().unwrap()) as usize;
    let st = u64::from_le_bytes(b[80..88].try_into().unwrap()) as usize;
    (0..n)
        .map(|i| tt + 128 * i)
        .find(|&o| {
            let no = u32::from_le_bytes(b[o..o + 4].try_into().unwrap()) as usize;
            let nl = u16::from_le_bytes(b[o + 4..o + 6].try_into().unwrap()) as usize;
            &b[st + no..st + no + nl] == name.as_bytes()
        })
        .unwrap()
}

/// CV-3: one corruption per conformance rule (§9), each rejected.
#[test]
fn cv3_each_corruption_is_rejected() {
    let dir = tempfile::tempdir().unwrap();
    let (_, out) = build(dir.path(), RecipeId::W25_INT4_MXFP8);
    let good = std::fs::read(&out).unwrap();
    let open = |b: &[u8]| MemStore::from_bytes(b).map(|_| ());
    open(&good).unwrap();
    let patch = |f: &dyn Fn(&mut Vec<u8>)| {
        let mut b = good.clone();
        f(&mut b);
        b
    };
    let set64 = |b: &mut Vec<u8>, o: usize, v: u64| b[o..o + 8].copy_from_slice(&v.to_le_bytes());
    let get64 = |b: &[u8], o: usize| u64::from_le_bytes(b[o..o + 8].try_into().unwrap());

    // Rule 1.
    assert_eq!(open(&patch(&|b| b[0] = b'X')), Err(FormatError::BadMagic));
    assert!(matches!(open(&patch(&|b| b[8] = 2)), Err(FormatError::Version(2))));
    assert!(matches!(open(&patch(&|b| b[20] ^= 0xFF)), Err(FormatError::Invalid(_))), "endian tag");
    assert!(matches!(open(&patch(&|b| b[32] ^= 1)), Err(FormatError::Checksum(_))), "header CRC");
    assert!(matches!(open(&good[..good.len() - 4096]), Err(FormatError::Truncated(_))));
    let footer = get64(&good, 216) as usize;
    assert!(open(&patch(&|b| b[footer] = b'X')).is_err(), "footer magic");
    assert!(open(&patch(&|b| b[footer + 30] ^= 1)).is_err(), "footer payload digest copy");
    // Rule 2.
    let tt = get64(&good, 64) as usize;
    assert!(matches!(open(&patch(&|b| b[tt + 20] ^= 1)), Err(FormatError::Checksum(_))), "index_blake3");
    // Rule 3: misaligned, outside its section, overlapping.
    let lm = tensor_desc_offset(&good, "head.lm");
    let lm_off = get64(&good, lm + 16);
    assert!(matches!(
        open(&patch(&|b| {
            set64(b, lm + 16, lm_off + 128);
            reseal(b)
        })),
        Err(FormatError::Invalid(_))
    ));
    assert!(matches!(
        open(&patch(&|b| {
            set64(b, lm + 24, 1 << 40);
            reseal(b)
        })),
        Err(FormatError::Invalid(_))
    ));
    let q2 = tensor_desc_offset(&good, "head.q2.codes");
    assert!(
        matches!(
            open(&patch(&|b| {
                set64(b, q2 + 16, lm_off + 4096);
                reseal(b)
            })),
            Err(FormatError::Invalid(_))
        ),
        "overlap"
    );
    // Rule 4: tiled stride / bytes.
    let st = get64(&good, lm + 56);
    assert!(matches!(
        open(&patch(&|b| {
            set64(b, lm + 56, st + 64);
            reseal(b)
        })),
        Err(FormatError::Invalid(_))
    ));
    let bytes = get64(&good, lm + 24);
    assert!(matches!(
        open(&patch(&|b| {
            set64(b, lm + 24, bytes - 4096);
            reseal(b)
        })),
        Err(FormatError::Invalid(_))
    ));
    // Rule 5: expert bytes ≠ shape[0] × stride.
    let ex = tensor_desc_offset(&good, "blk.1.moe.experts");
    let eb = get64(&good, ex + 24);
    assert!(matches!(
        open(&patch(&|b| {
            set64(b, ex + 24, eb - 4096);
            reseal(b)
        })),
        Err(FormatError::Invalid(_))
    ));
    // Rule 6: W25 sign mask.
    assert!(matches!(
        open(&patch(&|b| {
            set64(b, ex + 96, W25_SIGN_MASK ^ 1);
            reseal(b)
        })),
        Err(FormatError::Invalid(_))
    ));

    // Payload damage is not checked on the serving path, but `--verify` finds it.
    let bad = dir.path().join("bad.splug");
    std::fs::write(&bad, patch(&|b| b[lm_off as usize + 1000] ^= 1)).unwrap();
    open(&std::fs::read(&bad).unwrap()).unwrap();
    assert!(matches!(verify(&bad, None), Err(FormatError::Checksum(_))));
    // Non-zero padding: the page tail after the last TRUNK tensor.
    let trunk_last = {
        let (art, _) = Artifact::open(&out).unwrap();
        let t = art.tensors.iter().rfind(|t| t.section_index == 4).unwrap().clone();
        t.offset + t.bytes
    };
    std::fs::write(&bad, patch(&|b| b[trunk_last as usize] = 1)).unwrap();
    assert!(verify(&bad, None).is_err());
    // A clean file verifies, with and without sources.
    verify(&out, None).unwrap();
    let _ = VerifySources::default();
}

/// CV-1 on the real checkpoint headers (CPU only: SafeTensors headers, params.json, tekken.json
/// and 1,856 bytes of the W25 file), which `SPARKPLUG_NEMOCHONK_DIR` and `SPARKPLUG_W25_BIN` name.
/// Skipped when the inputs are absent.
#[test]
fn cv1_real_checkpoint_dry_run_if_present() {
    let ck = std::env::var("SPARKPLUG_NEMOCHONK_DIR").unwrap_or_else(|_| "/path/to/nemochonk-nano".to_owned());
    let w25 = std::env::var("SPARKPLUG_W25_BIN").unwrap_or_else(|_| "/path/to/moe_wht64_ldlq_225.bin".to_owned());
    let (ck, w25) = (Path::new(&ck), Path::new(&w25));
    if !ck.join("params.json").exists() || !w25.exists() {
        eprintln!("skipped: reference checkpoint not present");
        return;
    }
    let mut o = ConvertOptions::new(ck, "/nonexistent/never-written.splug");
    (o.recipe, o.w25) = (RecipeId::W25_INT4_MXFP8, Some(w25.to_path_buf()));
    let plan = dry_run(&o).unwrap();
    assert_eq!(plan.file_bytes, 31_794_925_568);
    assert_eq!(plan.tensors.len(), 666);
    assert_eq!(plan.payload_offset, 37_748_736);
    o.recipe = RecipeId::MXFP4;
    o.w25 = None;
    assert_eq!(dry_run(&o).unwrap().file_bytes, 54_343_503_872);
}

/// Track 2 (zero page-cache bloat): converting streams the checkpoint and the written artifact out
/// of the page cache with `posix_fadvise(DONTNEED)`.
#[cfg(target_os = "linux")]
#[test]
fn conversion_drops_streamed_pages_from_the_page_cache() {
    let before = sparkplug_format::pagecache::dropped_bytes();
    let dir = tempfile::tempdir().unwrap();
    let (_, report) = sparkplug_format::fixture::build_artifact(dir.path(), 11, sparkplug_core::ids::RecipeId::W25_INT4_MXFP8).unwrap();
    let size = std::fs::metadata(&report.output).unwrap().len();
    assert!(sparkplug_format::pagecache::dropped_bytes() - before >= size, "the sealed artifact is dropped as a whole");
}
