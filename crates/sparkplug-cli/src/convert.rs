//! `sparkplug convert` (API_AND_CLI.md §5, WEIGHT_FORMAT.md §8).
use std::ffi::CString;
use std::os::unix::ffi::OsStringExt;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use sparkplug_core::ids::RecipeId;
use sparkplug_eagle3::{FcFormat, GraftError, GraftOptions};
use sparkplug_format::convert::inspect::{inspect_json, inspect_text};
use sparkplug_format::convert::vision::{self, AddVision};
use sparkplug_format::convert::{write::stage_with_plan, Staged};
use sparkplug_format::{dry_run, verify_with_drafter, ConvertOptions, ConvertReport, FormatError, VerifySources};

use crate::cli::ConvertArgs;
use crate::fail::{print, say, Fail, Result, GATE_FAILED, IO, OK, SOURCE_MISMATCH, USAGE};

/// `--verify` failures are gate failures (8); a file that cannot be read stays an I/O error (6).
fn verification(e: FormatError) -> Fail {
    match e {
        FormatError::Io(m) => Fail::new(IO, m),
        other => Fail::new(GATE_FAILED, format!("verification failed: {other}")),
    }
}

fn warn_missing_head(plan: &sparkplug_format::Plan) {
    if plan.dims.is_hybrid() && plan.dims.has_mtp && plan.actual_shortlist_rows() == 0 {
        say(format_args!("warning: no shortlist, so serve will use MTP K = 0. For speculative decoding pass --shortlist-first N or --shortlist FILE.json"));
    }
}

pub fn run(a: ConvertArgs) -> Result<u8> {
    if let Some(path) = &a.inspect {
        print(if a.json { format!("{:#}\n", inspect_json(path)?) } else { inspect_text(path)? })?;
        return Ok(OK);
    }
    let sources = VerifySources { checkpoint: a.from_safetensors.clone(), w25: a.w25.clone() };
    if let Some(path) = &a.verify {
        let r = verify_with_drafter(path, Some(&sources), a.drafter.as_deref()).map_err(verification)?;
        let mut out = format!(
            "ok: {} tensors in {} sections, {} bytes checked, {} tensors re-derived from sources ({} rows)\n",
            r.tensors, r.sections, r.bytes_read, r.sampled_tensors, r.sampled_rows
        );
        if !r.unknown.is_empty() {
            out += &format!("only the checksums of tensors with a role this version does not know: {}\n", r.unknown.join(", "));
        }
        print(out)?;
        return Ok(OK);
    }
    if a.eagle3.is_some() {
        return graft(&a);
    }
    if a.vision_from.is_some() {
        return add_vision(&a);
    }
    if a.json && !a.dry_run {
        return Err(Fail::usage("--json is for --inspect, --dry-run and --eagle3: a conversion says in words what it wrote"));
    }
    let ckpt = a.from_safetensors.clone().ok_or_else(|| {
        Fail::usage("convert needs --from-safetensors DIR, --base FILE --eagle3 FILE, --base FILE --vision-from DIR, or --verify / --inspect FILE")
    })?;
    let out = a.output.clone().ok_or_else(|| Fail::usage("convert needs -o/--output FILE.splug"))?;
    if out.extension().and_then(|e| e.to_str()) != Some("splug") {
        return Err(Fail::usage(format!("output {} must end in .splug", out.display())));
    }
    let (recipe, why) = match a.recipe.as_str() {
        "auto" => match sparkplug_format::convert::default_recipe(&ckpt, a.w25.is_some())? {
            r @ RecipeId::W25_INT4_MXFP8 => (r, "--w25 names a file with its routed experts, at 2.25 bits per weight"),
            r @ RecipeId::MXFP4 => (r, "the default, with the checkpoint's own routed experts at 4 bits; --w25 FILE makes the smaller w25-int4-mxfp8"),
            r => (r, "the default for this checkpoint"),
        },
        name => RecipeId::from_name(name)
            .map(|r| (r, "--recipe names it"))
            .ok_or_else(|| Fail::usage(format!("unknown recipe {name:?} (auto, mxfp4, w25-int4-mxfp8, int4, packed-int4, fp8, nvfp4 or int4-fp8)")))?,
    };
    if a.w25.is_some() && recipe == RecipeId::MXFP4 {
        return Err(Fail::usage("--w25 holds the experts of recipe w25-int4-mxfp8: mxfp4 takes those of the checkpoint"));
    }
    // Before the minutes a conversion takes, and on stderr: stdout may be the plan in JSON.
    say(format_args!("recipe {}: {why}", recipe.name()));
    let mut o = ConvertOptions::new(&ckpt, &out);
    o.drafter = a.drafter.clone();
    o.w25 = a.w25.clone();
    o.shortlist = a.shortlist.clone();
    o.shortlist_first = a.shortlist_first;
    o.shortlist_rows = a.shortlist_rows;
    o.recipe = recipe;
    o.threads = a.threads;
    o.reproducible = a.reproducible;
    o.q2_screen = !a.no_q2_screen;
    o.vision = a.vision;
    o.git_sha = env!("SPARKPLUG_GIT_SHA").into();
    (o.force, o.verify) = (a.force, !a.no_verify);
    if a.dry_run {
        let plan = dry_run(&o)?;
        warn_missing_head(&plan);
        print(if a.json { format!("{:#}\n", plan.to_json()) } else { plan.render() })?;
        return Ok(OK);
    }
    o.verify = !a.no_verify;
    clean_up_when_interrupted(&out);
    let r = publish(stage_with_plan(&o, warn_missing_head)?, o.verify)?;
    let mut out = format!("wrote {} ({} bytes, {} tensors, {} lossless)\n", r.output.display(), r.file_bytes, r.tensors, r.lossless_tensors);
    out += &format!("payload_blake3 {}\n", sparkplug_format::checksum::hex(&r.payload_blake3));
    if let Some(v) = &r.verify {
        out += &format!("verified: {} tensors, {} sections, {} tensors re-derived from sources\n", v.tensors, v.sections, v.sampled_tensors);
    }
    print(out)?;
    Ok(OK)
}

/// Where `output` is until it has verified: the name that `sparkplug_format::convert::staged` gives it.
fn temporary(output: &Path) -> PathBuf {
    let mut name = output.as_os_str().to_owned();
    name.push(format!(".tmp.{}", std::process::id()));
    name.into()
}

/// A signal that ends the process ends it at once, and [`Staged`] does not get to delete its file: that is as large as the
/// artifact, and has a name that no later conversion uses. So Ctrl-C and its like delete it first. A signal that whoever
/// started this has it ignore, as `nohup` does, stays ignored.
fn clean_up_when_interrupted(output: &Path) {
    static TEMPORARY: OnceLock<CString> = OnceLock::new();
    extern "C" fn clean_up(signal: libc::c_int) {
        if let Some(path) = TEMPORARY.get() {
            // SAFETY: the path never changes, and a signal handler may call `unlink`.
            unsafe { libc::unlink(path.as_ptr()) };
        }
        // SAFETY: a signal handler may call both. The signal does what it always does by now, which is to end the process here,
        // but for the first one of a container: that one leaves by itself.
        unsafe {
            libc::raise(signal);
            libc::_exit(128 + signal)
        }
    }
    let Ok(path) = CString::new(temporary(output).into_os_string().into_vec()) else { return };
    if TEMPORARY.set(path).is_err() {
        return;
    }
    for signal in [libc::SIGINT, libc::SIGTERM, libc::SIGHUP] {
        // SAFETY: plain data, for which zeros are a value, that outlives the calls; the handler takes what `sa_flags` say it does.
        unsafe {
            let mut action: libc::sigaction = std::mem::zeroed();
            if libc::sigaction(signal, std::ptr::null(), &mut action) == 0 && action.sa_sigaction == libc::SIG_DFL {
                action.sa_sigaction = clean_up as extern "C" fn(libc::c_int) as libc::sighandler_t;
                action.sa_flags = libc::SA_RESETHAND | libc::SA_NODEFER;
                libc::sigaction(signal, &action, std::ptr::null_mut());
            }
        }
    }
}

/// The artifact verifies under a temporary name and only then takes the output's, so a failure of
/// either pass leaves the output as it was. Verification is a step of its own for its exit code, 8.
fn publish(mut staged: Staged, verify: bool) -> Result<ConvertReport> {
    if verify {
        staged.verify().map_err(verification).map_err(|f| Fail::new(f.code, format!("{}; nothing was written", f.message)))?;
    }
    Ok(staged.publish()?)
}

/// `--base FILE.splug --eagle3 FILE.safetensors` (ADR-013 §2.6): the base with the drafter's MTP
/// block. The graft verifies what it wrote unless `--no-verify`: every checksum and padding byte,
/// then the grafted tensors against the conversion; a failure there is exit code 8.
fn graft(a: &ConvertArgs) -> Result<u8> {
    let (Some(base), Some(drafter)) = (&a.base, &a.eagle3) else { return Err(Fail::usage("--eagle3 needs --base FILE.splug")) };
    let out = a.output.clone().ok_or_else(|| Fail::usage("convert --eagle3 needs -o/--output FILE.splug"))?;
    let mut o = GraftOptions::new(base, drafter, &out);
    o.fc = a.eagle3_fc;
    o.taps = a.eagle3_taps;
    o.threads = a.threads;
    o.force = a.force;
    o.reproducible = a.reproducible;
    o.verify = !a.no_verify;
    o.drop_base_cache = a.drop_base_cache;
    o.git_sha = env!("SPARKPLUG_GIT_SHA").into();
    if a.dry_run {
        let plan = sparkplug_eagle3::graft::dry_run(&o).map_err(graft_failure)?;
        print(if a.json { format!("{:#}\n", plan.to_json()) } else { plan.render() })?;
        return Ok(OK);
    }
    clean_up_when_interrupted(&out);
    let r = sparkplug_eagle3::graft(&o).map_err(graft_failure)?;
    if a.json {
        print(format_args!("{:#}\n", r.to_json()))?;
        return Ok(OK);
    }
    let mut text = r.plan.render();
    for t in &r.tensors {
        let err = if t.lossless { "exact".to_string() } else { format!("max |stored - HF| {:.3e}", t.max_abs_err) };
        text += &format!("  {} {} {:?} {} bytes, {err}\n", t.name, t.format, t.shape, t.bytes);
    }
    let [convert, write, verify] = r.seconds;
    text += &format!("wrote {} ({} bytes; convert {convert:.2} s, write {write:.2} s, verify {verify:.2} s)\n", out.display(), r.plan.file_bytes);
    let hex = sparkplug_format::checksum::hex;
    text += &format!("payload_blake3 {} (base {})\n", hex(&r.payload_blake3), hex(&r.base_payload_blake3));
    if let Some(v) = &r.verify {
        text += &format!("verified: {} tensors, {} sections, {} bytes read\n", v.tensors, v.sections, v.bytes_read);
    }
    print(text)?;
    Ok(OK)
}

/// `--base FILE.splug --vision-from DIR`: the base with the image encoder's section behind its own.
fn add_vision(a: &ConvertArgs) -> Result<u8> {
    let (Some(base), Some(checkpoint)) = (&a.base, &a.vision_from) else { return Err(Fail::usage("--vision-from needs --base FILE.splug")) };
    let output = a.output.clone().ok_or_else(|| Fail::usage("convert --vision-from needs -o/--output FILE.splug"))?;
    if output.extension().and_then(|e| e.to_str()) != Some("splug") {
        return Err(Fail::usage(format!("output {} must end in .splug", output.display())));
    }
    clean_up_when_interrupted(&output);
    let r = vision::add(&AddVision {
        base: base.clone(),
        checkpoint: checkpoint.clone(),
        output,
        threads: a.threads,
        force: a.force,
        verify: !a.no_verify,
        reproducible: a.reproducible,
        git_sha: env!("SPARKPLUG_GIT_SHA").into(),
    })?;
    let mut text =
        format!("wrote {} ({} bytes, {} tensors, {} of them the image encoder's)\n", r.output.display(), r.file_bytes, r.tensors, r.lossless_tensors);
    text += &format!("payload_blake3 {}\n", sparkplug_format::checksum::hex(&r.payload_blake3));
    if let Some(v) = &r.verify {
        text += &format!("verified: {} tensors, {} sections, {} bytes read\n", v.tensors, v.sections, v.bytes_read);
    }
    print(text)?;
    Ok(OK)
}

/// Exit codes of a graft: usage 2, a damaged or unreadable base 3 / 6, a drafter that does not
/// fit 7, a written file that fails its verification 8.
fn graft_failure(e: GraftError) -> Fail {
    let code = match &e {
        GraftError::Usage(_) => USAGE,
        GraftError::Io(_) => IO,
        GraftError::Base(f) => Fail::from(f.clone()).code,
        GraftError::Mismatch(_) => SOURCE_MISMATCH,
        GraftError::Verify(_) => GATE_FAILED,
    };
    Fail::new(code, e.to_string())
}

/// `--eagle3-fc`.
pub fn parse_fc(s: &str) -> std::result::Result<FcFormat, String> {
    FcFormat::parse(s).ok_or_else(|| format!("{s:?} is not int4, mxfp8 or bf16"))
}

/// `--eagle3-taps L0,L1,LAST`: three trunk layer indices.
pub fn parse_taps(s: &str) -> std::result::Result<[u16; 3], String> {
    let v = s.split(',').map(|x| x.trim().parse::<u16>().map_err(|e| format!("{x:?}: {e}"))).collect::<std::result::Result<Vec<u16>, String>>()?;
    v.try_into().map_err(|v: Vec<u16>| format!("{} layers given; a 3-tap drafter reads three (L0,L1,LAST)", v.len()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use sparkplug_format::{convert::stage, fixture, verify};
    use std::os::unix::fs::FileExt;

    /// A handler of signals cannot ask for it, and the crate that makes the file does not say it.
    #[test]
    fn the_file_that_an_interrupted_conversion_deletes_is_the_one_it_writes() {
        let dir = tempfile::tempdir().unwrap();
        let output = dir.path().join("new.splug");
        let (staged, _) = sparkplug_format::convert::staged::Staged::create(&output, false).unwrap();
        assert_eq!(temporary(&output), staged.path());
    }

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

        let staged = stage(&o).unwrap();
        assert_eq!(names(), before + 1, "the new artifact has a temporary name");
        // One bit of the payload flips on its way to the disk.
        let file = std::fs::OpenOptions::new().read(true).write(true).open(staged.path()).unwrap();
        let (at, mut byte) = (file.metadata().unwrap().len() / 2, [0u8]);
        file.read_exact_at(&mut byte, at).unwrap();
        file.write_all_at(&[byte[0] ^ 1], at).unwrap();
        let e = publish(staged, true).unwrap_err();
        assert_eq!(e.code, GATE_FAILED, "{}", e.message);
        assert!(e.message.contains("verification failed") && e.message.contains("nothing was written"), "{}", e.message);
        assert_eq!(std::fs::read(&built.output).unwrap(), old);
        assert_eq!(names(), before);

        // The same conversion, undamaged.
        let v = publish(stage(&o).unwrap(), true).unwrap().verify.expect("verified");
        assert!(v.sampled_tensors > 20);
        assert_ne!(std::fs::read(&built.output).unwrap(), old, "without a shortlist the artifact differs");
        assert_eq!(names(), before);
        // One that nobody verified replaces nothing, but takes a name that is free.
        let e = publish(stage(&o).unwrap(), false).unwrap_err();
        assert!(e.code == IO && e.message.contains("--no-verify"), "{}: {}", e.code, e.message);
        assert_eq!(names(), before);
        std::fs::remove_file(&built.output).unwrap();
        assert!(publish(stage(&o).unwrap(), false).unwrap().verify.is_none());
        verify(&built.output, Some(&sources)).unwrap();
    }
}
