//! `sparkplug convert` (API_AND_CLI.md §5, WEIGHT_FORMAT.md §8).
use sparkplug_core::ids::RecipeId;
use sparkplug_format::convert::inspect::{inspect_json, inspect_text};
use sparkplug_format::convert::{finish, stage, staged::Staged};
use sparkplug_format::{dry_run, verify, ConvertOptions, FormatError, VerifyReport, VerifySources};

use crate::cli::ConvertArgs;
use crate::fail::{Fail, Result, GATE_FAILED, IO, OK};

/// `--verify` failures are gate failures (8); a file that cannot be read stays an I/O error (6).
fn verification(e: FormatError) -> Fail {
    match e {
        FormatError::Io(m) => Fail::new(IO, m),
        other => Fail::new(GATE_FAILED, format!("verification failed: {other}")),
    }
}

pub fn run(a: ConvertArgs) -> Result<u8> {
    if let Some(path) = &a.inspect {
        if a.json {
            println!("{}", serde_json::to_string_pretty(&inspect_json(path)?).unwrap());
        } else {
            print!("{}", inspect_text(path)?);
        }
        return Ok(OK);
    }
    let sources = VerifySources { checkpoint: a.from_safetensors.clone(), w25: a.w25.clone() };
    if let Some(path) = &a.verify {
        let r = verify(path, Some(&sources)).map_err(verification)?;
        println!(
            "ok: {} tensors in {} sections, {} bytes checked, {} tensors re-derived from sources ({} rows)",
            r.tensors, r.sections, r.bytes_read, r.sampled_tensors, r.sampled_rows
        );
        if !r.unknown.is_empty() {
            println!("only the checksums of tensors with a role this version does not know: {}", r.unknown.join(", "));
        }
        return Ok(OK);
    }
    let ckpt = a.from_safetensors.clone().ok_or_else(|| Fail::usage("convert needs --from-safetensors DIR (or --verify / --inspect FILE)"))?;
    let out = a.output.clone().ok_or_else(|| Fail::usage("convert needs -o/--output FILE.splug"))?;
    if out.extension().and_then(|e| e.to_str()) != Some("splug") {
        return Err(Fail::usage(format!("output {} must end in .splug", out.display())));
    }
    let recipe = RecipeId::from_name(&a.recipe).ok_or_else(|| Fail::usage(format!("unknown recipe {:?} (w25-int4-mxfp8 or mxfp4)", a.recipe)))?;
    let mut o = ConvertOptions::new(&ckpt, &out);
    o.w25 = a.w25.clone();
    o.shortlist = a.shortlist.clone();
    o.shortlist_rows = a.shortlist_rows;
    o.recipe = recipe;
    o.threads = a.threads;
    o.reproducible = a.reproducible;
    o.q2_screen = !a.no_q2_screen;
    (o.force, o.verify) = (a.force, !a.no_verify);
    if a.dry_run {
        let plan = dry_run(&o)?;
        if a.json {
            println!("{}", serde_json::to_string_pretty(&plan.to_json()).unwrap());
        } else {
            print!("{}", plan.render());
        }
        return Ok(OK);
    }
    let (staged, r) = stage(&o)?;
    let verified = publish(staged, o.verify.then_some(&sources))?;
    println!("wrote {} ({} bytes, {} tensors, {} lossless)", r.output.display(), r.file_bytes, r.tensors, r.lossless_tensors);
    println!("payload_blake3 {}", sparkplug_format::checksum::hex(&r.payload_blake3));
    if let Some(v) = verified {
        println!("verified: {} tensors, {} sections, {} tensors re-derived from sources", v.tensors, v.sections, v.sampled_tensors);
    }
    Ok(OK)
}

/// [`finish`] for the command line: a conversion that does not verify exits with 8, not with a
/// conversion's code. `sources` is `None` with `--no-verify`.
fn publish(staged: Staged, sources: Option<&VerifySources>) -> Result<Option<VerifyReport>> {
    finish(staged, sources).map_err(verification).map_err(|f| Fail::new(f.code, format!("{}; nothing was written", f.message)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use sparkplug_format::fixture;
    use std::os::unix::fs::FileExt;

    /// A conversion that does not verify exits with 8 and changes nothing: not the artifact it was
    /// to replace (`--force`), and no temporary file is left.
    #[test]
    fn a_conversion_that_fails_verification_exits_8_and_keeps_the_old_artifact() {
        let dir = tempfile::tempdir().unwrap();
        let (paths, built) = fixture::build_artifact(dir.path(), 7, RecipeId::MXFP4).unwrap();
        let old = std::fs::read(&built.output).unwrap();
        let mut o = ConvertOptions::new(&paths.checkpoint, &built.output);
        o.recipe = RecipeId::MXFP4;
        o.force = true;
        let sources = VerifySources { checkpoint: Some(paths.checkpoint.clone()), w25: None };
        let names = || std::fs::read_dir(dir.path()).unwrap().count();
        let before = names();

        let (staged, r) = stage(&o).unwrap();
        assert_eq!(names(), before + 1, "the new artifact has a temporary name");
        // One bit of the payload flips on its way to the disk.
        let file = std::fs::OpenOptions::new().read(true).write(true).open(staged.path()).unwrap();
        let (at, mut byte) = (r.file_bytes / 2, [0u8]);
        file.read_exact_at(&mut byte, at).unwrap();
        file.write_all_at(&[byte[0] ^ 1], at).unwrap();
        let e = publish(staged, Some(&sources)).unwrap_err();
        assert_eq!(e.code, GATE_FAILED, "{}", e.message);
        assert!(e.message.contains("verification failed") && e.message.contains("nothing was written"), "{}", e.message);
        assert_eq!(std::fs::read(&built.output).unwrap(), old);
        assert_eq!(names(), before);

        // The same conversion, undamaged.
        let (staged, _) = stage(&o).unwrap();
        let v = publish(staged, Some(&sources)).unwrap().expect("verified");
        assert!(v.sampled_tensors > 20);
        assert_ne!(std::fs::read(&built.output).unwrap(), old, "without a shortlist the artifact differs");
        assert_eq!(names(), before);
        // `--no-verify` publishes what was sealed, under a name that is free.
        let (staged, _) = stage(&o).unwrap();
        let e = publish(staged, None).unwrap_err();
        assert!(e.code == IO && e.message.contains("--no-verify"), "{}: {}", e.code, e.message);
        std::fs::remove_file(&built.output).unwrap();
        let (staged, _) = stage(&o).unwrap();
        assert!(publish(staged, None).unwrap().is_none());
        verify(&built.output, Some(&sources)).unwrap();
    }
}
