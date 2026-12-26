//! The `sparkplug` binary end to end: flags, exit codes (API_AND_CLI.md §1.3) and every
//! subcommand on the tiny fixture. The bench suites are in `bench.rs`, the server's start-up,
//! drain and faults in `lifecycle.rs`.
mod common;

use std::fs::File;
use std::io::{BufRead, BufReader, Read, Write};
use std::os::fd::{FromRawFd, OwnedFd};
use std::os::unix::net::UnixStream;
use std::os::unix::process::ExitStatusExt;
use std::path::Path;
use std::process::{Output, Stdio};
use std::ptr::null_mut;
use std::sync::mpsc::{channel, Receiver};
use std::time::Duration;

use common::{
    bin, bin_under, code, dense_fixture, fixture, free_port, full_disk, http_get, http_post, qwen4_fixture, qwen4_nvfp4_fixture, revision, run, s,
    signalled_while_it_writes, stderr, stdout, three_tap_artifact, write_end, Running, Server,
};
use serde_json::Value;
use sparkplug_core::ids::{RecipeId, TokenId};
use sparkplug_core::Tokenizer;
use sparkplug_eagle3::{LogitDtype, TapSequence, TapShardReader};
use sparkplug_format::{fixture, ConvertOptions, MemStore, Tekken};
use sparkplug_models::qwen4;

#[test]
fn version_names_the_features_and_the_abi() {
    let o = run(&["--version"]);
    assert_eq!(code(&o), 0);
    let v = stdout(&o);
    assert!(v.starts_with("sparkplug 0.1.0 (git "), "{v}");
    let cuda = if cfg!(feature = "cuda") { "cuda=on" } else { "cuda=off" };
    assert!(v.contains(cuda) && v.contains("abi 2"), "{v}");
}

#[path = "../build.rs"]
#[allow(dead_code)]
mod build_script;

/// `--version` and the reports name the commit of the build, so cargo has to run the build script
/// again after every commit: one of the files it watches must change, in a clone, in a worktree
/// and with packed refs, and each must exist (a missing one would rebuild the binary every time).
#[test]
fn a_commit_always_changes_a_file_the_build_script_watches() {
    use std::path::{Path, PathBuf};
    let git = |dir: &Path, args: &[&str]| {
        let identity = ["-c", "user.name=test", "-c", "user.email=test@localhost", "-c", "commit.gpgsign=false"];
        let o = std::process::Command::new("git").current_dir(dir).args(identity).args(args).output().expect("git");
        assert!(o.status.success(), "git {args:?}: {}", String::from_utf8_lossy(&o.stderr));
    };
    let read = |files: &[PathBuf]| -> Vec<Vec<u8>> { files.iter().map(|f| std::fs::read(f).unwrap_or_else(|e| panic!("{}: {e}", f.display()))).collect() };
    let commit_shows = |dir: &Path, state: &str| {
        let files = build_script::commit_files(dir);
        let before = read(&files);
        git(dir, &["commit", "-q", "--allow-empty", "-m", "next"]);
        assert_ne!(before, read(&files), "{state}: no watched file tells of the commit: {files:?}");
    };
    let tmp = tempfile::tempdir().unwrap();
    let (repo, tree) = (tmp.path().join("repo"), tmp.path().join("tree"));
    std::fs::create_dir(&repo).unwrap();
    git(&repo, &["init", "-q"]);
    assert!(build_script::commit_files(&repo).iter().all(|f| f.is_file()), "a repository without a commit");
    git(&repo, &["commit", "-q", "--allow-empty", "-m", "first"]);
    commit_shows(&repo, "a clone");
    git(&repo, &["worktree", "add", "-q", "-b", "feat/side", tree.to_str().unwrap()]);
    commit_shows(&tree, "a worktree");
    git(&repo, &["pack-refs", "--all"]);
    commit_shows(&repo, "a clone with packed refs");
    git(&repo, &["pack-refs", "--all"]);
    commit_shows(&tree, "a worktree with packed refs");
    git(&tree, &["checkout", "-q", "--detach"]);
    commit_shows(&tree, "a detached HEAD");
    // A repository without reflogs: the branch itself is watched.
    let bare_log = tmp.path().join("no-log");
    std::fs::create_dir(&bare_log).unwrap();
    git(&bare_log, &["init", "-q"]);
    git(&bare_log, &["config", "core.logAllRefUpdates", "false"]);
    git(&bare_log, &["commit", "-q", "--allow-empty", "-m", "first"]);
    commit_shows(&bare_log, "a repository without reflogs");
    // Sources git cannot read a commit of: nothing to watch, and nothing that fails.
    let unreadable = tmp.path().join("unreadable");
    std::fs::create_dir(&unreadable).unwrap();
    std::fs::write(unreadable.join(".git"), "not a repository").unwrap();
    assert_eq!(build_script::commit_files(&unreadable), Vec::<PathBuf>::new());
}

#[test]
fn usage_errors_exit_2() {
    assert_eq!(code(&run(&["convert", "--no-such-flag"])), 2);
    assert_eq!(code(&run(&["frobnicate"])), 2);
    assert_eq!(code(&run(&["convert", "-o", "x.splug"])), 2, "missing --from-safetensors");
    let f = fixture();
    assert_eq!(code(&run(&["convert", "--from-safetensors", s(&f.paths.checkpoint), "-o", "out.bin"])), 2, "output must end in .splug");
    assert_eq!(code(&run(&["convert", "--from-safetensors", s(&f.paths.checkpoint), "-o", "x.splug", "--recipe", "fp64"])), 2);

    // Of two things asked for at once, one was done, and exit code 0 stood for both.
    let dir = tempfile::tempdir().unwrap();
    let new = dir.path().join("new.splug");
    for other in [&["--inspect", s(&f.artifact)][..], &["--verify", s(&f.artifact)], &["--base", s(&f.artifact)], &["--json"]] {
        let o = run(&[&["convert", "--from-safetensors", s(&f.paths.checkpoint), "--w25", s(&f.paths.w25), "-o", s(&new)], other].concat());
        assert!(code(&o) == 2 && stdout(&o).is_empty() && stderr(&o).contains(other[0]), "{other:?}, exit {}: {}", code(&o), stderr(&o));
        assert!(!new.exists(), "{other:?}");
    }

    // The artifact had other experts than the ones that were named, and nobody said so.
    for dry in [&[][..], &["--dry-run"]] {
        let o = run(&[&["convert", "--from-safetensors", s(&f.paths.checkpoint), "--w25", s(&f.paths.w25), "--recipe", "mxfp4", "-o", s(&new)], dry].concat());
        assert!(code(&o) == 2 && stderr(&o).contains("--w25 holds the experts of recipe w25-int4-mxfp8"), "exit {}: {}", code(&o), stderr(&o));
        assert!(!new.exists());
    }

    // The serve flags of the M3 contract are checked before the artifact is opened.
    for bad in [
        &["--anchor-interval", "100"][..],
        &["--fork-threshold", "1.5"],
        &["--cache-retention-max", "1h"],
        &["--default-reasoning-effort", "medium"],
        &["--effort-none", "off"],
        &["--reasoning-field", "thoughts"],
        &["--stream-granularity", "byte"],
    ] {
        let mut args = vec!["serve", s(&f.artifact)];
        args.extend_from_slice(bad);
        assert_eq!(code(&run(&args)), 2, "{bad:?}");
    }
}

/// API_AND_CLI.md §2: a configuration that would come up and then answer every request with an error is
/// refused, before the artifact is read. Here there is none, which is the next thing to be said.
#[test]
fn serve_refuses_what_could_not_work_before_it_reads_the_artifact() {
    let serve = |env: &[(&str, &str)], flags: &[&str]| {
        let o = bin().args(["serve", "/nonexistent.splug"]).args(flags).envs(env.iter().copied()).output().unwrap();
        (code(&o), stderr(&o))
    };
    let port_0 = ("SPARKPLUG_PORT", "0");
    let (exit, said) = serve(&[port_0, ("SPARKPLUG_API_KEY", "s3cret")], &[]);
    assert!(exit == 6 && said.contains("/nonexistent.splug"), "{exit}: {said}");
    for (variable, value, flag) in [
        ("SPARKPLUG_API_KEY", "", "--api-key"),
        ("SPARKPLUG_API_KEY", "s3cret\r", "--api-key"),
        ("SPARKPLUG_API_KEY", " s3cret", "--api-key"),
        ("SPARKPLUG_API_KEY", "s3cr\u{e9}t", "--api-key"),
        ("SPARKPLUG_SERVED_MODEL_NAME", "", "--served-model-name"),
        ("SPARKPLUG_SERVED_MODEL_NAME", "nemochonk-nano spark", "--served-model-name"),
        ("SPARKPLUG_DEFAULT_TEMPERATURE", "5", "--default-temperature"),
        ("SPARKPLUG_DEFAULT_TEMPERATURE", "nan", "--default-temperature"),
        ("SPARKPLUG_DEFAULT_TOP_P", "7", "--default-top-p"),
        ("SPARKPLUG_DEFAULT_MIN_P", "1", "--default-min-p"),
        ("SPARKPLUG_MAX_BODY_BYTES", "32", "--max-body-bytes"),
        ("SPARKPLUG_HOST", "", "--host"),
        ("SPARKPLUG_SLOTS", "0", "--slots"),
        ("SPARKPLUG_QUEUE_CAPACITY", "0", "--queue-capacity"),
        ("SPARKPLUG_QUEUE_CAPACITY", "18446744073709551615", "--queue-capacity"),
        ("SPARKPLUG_KV_GROW_READY_ONLY", "maybe", "--kv-grow-ready-only"),
        ("SPARKPLUG_MAX_CONTEXT", "10", "--max-context"),
        // A time so far away ended every stream whose client fell behind in a panic.
        ("SPARKPLUG_CLIENT_TIMEOUT", "18446744073709551615", "--client-timeout"),
        ("SPARKPLUG_SHUTDOWN_GRACE", "18446744073709551615", "--shutdown-grace"),
        ("SPARKPLUG_ROUTER_MIN_K", "0", "--router-min-k"),
        ("SPARKPLUG_ROUTER_CUM_MASS", "nan", "--router-cum-mass"),
    ] {
        let (exit, said) = serve(&[port_0, (variable, value)], &[]);
        assert!(exit == 2 && said.contains(flag), "{variable}={value:?}, exit {exit}: {said}");
        assert!(!said.contains("s3cr"), "the key is in the log: {said}");
    }
    // What only the system knows is asked early too: the port, the address, the trace file.
    let taken = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = taken.local_addr().unwrap().port().to_string();
    for (flags, says) in [
        (&["--port", &port][..], format!("bind 127.0.0.1:{port}: ")),
        (&["--port", "0", "--host", "192.0.2.1"], "bind 192.0.2.1:0: ".into()),
        (&["--port", "0", "--trace-out", "/nonexistent/trace.jsonl"], "--trace-out /nonexistent/trace.jsonl: ".into()),
    ] {
        let (exit, said) = serve(&[], flags);
        assert!(exit == 6 && said.contains(&says), "{flags:?}, exit {exit}: {said}");
    }
}

/// While the model is read the port is taken, and whoever connects is refused at once: a socket that
/// already listened would let them wait. The artifact is a pipe here, so the server waits for it as
/// long as it is told to.
#[test]
fn nobody_gets_through_to_a_server_that_is_not_ready() {
    let dir = tempfile::tempdir().unwrap();
    let pipe = dir.path().join("slow.splug");
    let path = std::ffi::CString::new(s(&pipe)).unwrap();
    // SAFETY: the path is a string that lives until the call returns.
    assert_eq!(unsafe { libc::mkfifo(path.as_ptr(), 0o600) }, 0);
    let addr = std::net::SocketAddr::from(([127, 0, 0, 1], free_port()));
    let mut server = bin().args(["serve", s(&pipe), "--port", &addr.port().to_string()]).stderr(Stdio::piped()).spawn().unwrap();
    // Opens once the server opens the other end, so the server is at its artifact.
    let artifact = write_end(&pipe, &mut server);
    assert_eq!(std::net::TcpStream::connect(addr).unwrap_err().kind(), std::io::ErrorKind::ConnectionRefused);
    let other = tokio::net::TcpSocket::new_v4().unwrap();
    assert_eq!(other.bind(addr).unwrap_err().kind(), std::io::ErrorKind::AddrInUse, "the port is the server's already");
    drop(artifact);
    let o = server.wait_with_output().unwrap();
    assert!(code(&o) == 3 && stderr(&o).contains("shorter than a .splug header"), "{}", stderr(&o));
}

#[test]
fn convert_writes_the_same_artifact_as_the_library() {
    let f = fixture();
    assert!(f.convert_output.contains("verified:"), "{}", f.convert_output);
    let dir = tempfile::tempdir().unwrap();
    let mut o = ConvertOptions::new(&f.paths.checkpoint, dir.path().join("library.splug"));
    (o.recipe, o.w25, o.shortlist) = (RecipeId::W25_INT4_MXFP8, Some(f.paths.w25.clone()), Some(f.paths.shortlist.clone()));
    (o.reproducible, o.git_sha) = (true, revision());
    let lib = sparkplug_format::convert(&o).unwrap();
    assert_eq!(std::fs::read(&f.artifact).unwrap(), std::fs::read(&lib.output).unwrap());
}

/// ADR-018. `auto` takes the checkpoint's own experts, and those of a W25 file where one is named; `--recipe` wins over
/// that, and what does not go together is refused as before. Which recipe it is and why is one line, and not on stdout:
/// that has the plan.
#[test]
fn convert_picks_the_recipe_from_what_it_is_given_and_says_why() {
    let f = fixture();
    let dir = tempfile::tempdir().unwrap();
    let new = dir.path().join("new.splug");
    let base = ["convert", "--from-safetensors", s(&f.paths.checkpoint), "--shortlist", s(&f.paths.shortlist), "-o", s(&new)];
    let w25 = ["--w25", s(&f.paths.w25)];
    let default = "recipe mxfp4: the default, with the checkpoint's own routed experts at 4 bits; --w25 FILE makes the smaller w25-int4-mxfp8\n";
    let of_the_file = "recipe w25-int4-mxfp8: --w25 names a file with its routed experts, at 2.25 bits per weight\n";
    for (flags, recipe, says) in [
        (vec![], "mxfp4", default),
        (vec!["--recipe", "auto"], "mxfp4", default),
        (w25.to_vec(), "w25-int4-mxfp8", of_the_file),
        ([&w25[..], &["--recipe", "auto"]].concat(), "w25-int4-mxfp8", of_the_file),
        (vec!["--recipe", "mxfp4"], "mxfp4", "recipe mxfp4: --recipe names it\n"),
        ([&w25[..], &["--recipe", "w25-int4-mxfp8"]].concat(), "w25-int4-mxfp8", "recipe w25-int4-mxfp8: --recipe names it\n"),
    ] {
        let dry = run(&[&base[..], &flags, &["--dry-run", "--json"]].concat());
        assert_eq!((code(&dry), stderr(&dry)), (0, says.to_string()), "{flags:?}");
        let plan: Value = serde_json::from_slice(&dry.stdout).unwrap();
        assert_eq!(plan["recipe"], recipe, "{flags:?}");
        assert!(!new.exists());

        let o = run(&[&base[..], &flags].concat());
        assert_eq!((code(&o), stderr(&o)), (0, says.to_string()), "{flags:?}");
        assert!(stdout(&o).contains("verified:"), "{}", stdout(&o));
        let (artifact, _) = sparkplug_format::Artifact::open(&new).unwrap();
        assert_eq!(artifact.recipe().name(), recipe, "{flags:?}");
        assert_eq!(Some(std::fs::metadata(&new).unwrap().len()), plan["file_bytes"].as_u64(), "{flags:?}");
        std::fs::remove_file(&new).unwrap();
    }

    // The 2.25-bit recipe without its file has a plan, and no artifact.
    let bare = [&base[..], &["--recipe", "w25-int4-mxfp8"]].concat();
    let dry = run(&[&bare[..], &["--dry-run"]].concat());
    assert!(code(&dry) == 0 && stdout(&dry).contains("recipe w25-int4-mxfp8"), "{}", stderr(&dry));
    let o = run(&bare);
    assert!(code(&o) == 7 && stderr(&o).contains("recipe w25-int4-mxfp8 needs --w25 FILE"), "exit {}: {}", code(&o), stderr(&o));
    // The file without its recipe has neither, and no line of a choice before the error.
    for more in [&[][..], &["--dry-run"]] {
        let o = run(&[&base[..], &w25, &["--recipe", "mxfp4"], more].concat());
        assert!(code(&o) == 2 && stderr(&o).starts_with("sparkplug: --w25 holds the experts of recipe w25-int4-mxfp8"), "exit {}: {}", code(&o), stderr(&o));
    }
    assert!(!new.exists());
}

#[test]
fn a_budget_for_a_shortlist_does_not_supply_one() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("plain.splug");
    let base = ["convert", "--from-safetensors", s(&fixture().paths.checkpoint), "-o", s(&path)];
    let plan = |extra: &[&str]| {
        let o = run(&[&base[..], &["--dry-run", "--json"], extra].concat());
        assert_eq!(code(&o), 0, "{}", stderr(&o));
        assert!(stderr(&o).contains("K = 0"));
        assert!(!path.exists());
        serde_json::from_slice::<Value>(&o.stdout).unwrap()
    };
    let plain = plan(&[]);
    let budget = plan(&["--shortlist-rows", "256"]);
    assert_eq!(plain["shortlist_assumed"], false);
    assert_eq!(budget["shortlist_assumed"], true);
    assert_eq!(budget["shortlist_rows"], 256);
    let text = stdout(&run(&[&base[..], &["--dry-run", "--shortlist-rows", "256"]].concat()));
    assert!(text.contains("assumed") && text.contains("actual") && text.contains("K = 0"), "{text}");
    let o = run(&base);
    assert_eq!(code(&o), 0, "{}", stderr(&o));
    for part in ["K = 0", "--shortlist-first", "--shortlist "] {
        assert!(stderr(&o).contains(part), "{}", stderr(&o));
    }
    let (a, _) = sparkplug_format::Artifact::open(&path).unwrap();
    assert!(a.by_name("mtp.norms").is_some());
    assert!(a.by_name("mtp.draft_head").is_none() && a.by_name("mtp.shortlist_ids").is_none());
    for v in [plain, budget] {
        assert_eq!(v["actual_file_bytes"], a.header.file_bytes);
        assert_eq!(v["actual_shortlist_rows"], 0);
        assert_eq!(v["mtp_drafting"], false);
    }
}

#[test]
fn the_first_token_ids_give_the_same_payload_as_a_file() {
    use sparkplug_core::weights::TensorFormat;
    use sparkplug_format::checksum::{blake3, hex};
    use sparkplug_format::convert::inspect::inspect_json;
    use sparkplug_format::Artifact;

    let dir = tempfile::tempdir().unwrap();
    let list = dir.path().join("ids.json");
    let ids: Vec<u32> = (0..256).collect();
    let bytes: Vec<u8> = ids.iter().flat_map(|id| id.to_le_bytes()).collect();
    let json = serde_json::to_vec(&ids).unwrap();
    std::fs::write(&list, &json).unwrap();
    let convert = |name: &str, flags: &[&str]| {
        let path = dir.path().join(name);
        let args = ["convert", "--from-safetensors", s(&fixture().paths.checkpoint), "-o", s(&path), "--reproducible", "--threads", "2"];
        let o = run(&[&args[..], flags, &["--dry-run", "--json"]].concat());
        assert_eq!(code(&o), 0, "{}", stderr(&o));
        let plan: Value = serde_json::from_slice(&o.stdout).unwrap();
        assert_eq!(plan["shortlist_assumed"], false);
        assert_eq!(plan["actual_shortlist_rows"], 256);
        assert_eq!(plan["mtp_drafting"], true);
        let o = run(&[&args[..], flags].concat());
        assert_eq!(code(&o), 0, "{}", stderr(&o));
        assert!(stdout(&o).contains("verified:") && !stderr(&o).contains("K = 0"));
        let size = std::fs::metadata(&path).unwrap().len();
        assert_eq!(plan["file_bytes"], size);
        assert_eq!(plan["actual_file_bytes"], size);
        path
    };
    let flags = ["--shortlist-first", "256"];
    let generated = convert("first.splug", &flags);
    let repeated = convert("again.splug", &flags);
    let explicit = convert("file.splug", &["--shortlist", s(&list)]);
    let a = std::fs::read(&generated).unwrap();
    let b = std::fs::read(&explicit).unwrap();
    assert!(a == std::fs::read(&repeated).unwrap());

    // Compare the entire generated head to the stored LM head's leading tiles without repacking.
    let (artifact, _) = Artifact::open(&generated).unwrap();
    let head = artifact.by_name("head.lm").unwrap();
    let draft = artifact.by_name("mtp.draft_head").unwrap();
    let stored_ids = artifact.by_name("mtp.shortlist_ids").unwrap();
    assert_eq!(&a[stored_ids.offset as usize..(stored_ids.offset + stored_ids.bytes) as usize], bytes.as_slice());
    assert_eq!(head.format(), Some(TensorFormat::Int4G32T16));
    assert_eq!(draft.format(), head.format());
    assert_eq!(draft.tile_rows, head.tile_rows);
    assert_eq!(draft.stride_bytes, head.stride_bytes);
    let rows = ids.len() as u32;
    assert_eq!((draft.shape[0], draft.shape[1]), (rows, head.shape[1]));
    assert!(rows < head.shape[0] && rows % head.tile_rows == 0);
    let leading_bytes = u64::from(rows / head.tile_rows) * head.stride_bytes;
    assert_eq!(draft.bytes, leading_bytes);
    assert!(
        a[draft.offset as usize..(draft.offset + draft.bytes) as usize] == a[head.offset as usize..(head.offset + leading_bytes) as usize],
        "the packed draft head differs from the leading LM-head tiles"
    );

    let info = inspect_json(&generated).unwrap();
    let file = inspect_json(&explicit).unwrap();
    assert_eq!(info["tensors"], file["tensors"]);
    for t in info["tensors"].as_array().unwrap() {
        let start = t["offset"].as_u64().unwrap() as usize;
        let range = start..start + t["bytes"].as_u64().unwrap() as usize;
        assert!(a[range.clone()] == b[range], "{}", t["name"]);
    }
    let sources = |v: Value| v["provenance"]["sources"]["shortlist"].clone();
    assert_eq!(sources(file), serde_json::json!({"rows": 256, "blake3": hex(&blake3(&json))}));
    assert_eq!(sources(info), serde_json::json!({"method": "first", "version": 1, "rows": 256, "ids_le_blake3": hex(&blake3(&bytes))}));
}

#[test]
fn shortlist_first_checks_the_size_and_the_checkpoint() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("bad.splug");
    let hybrid = &fixture().paths.checkpoint;
    for (ckpt, n) in [(hybrid, "0"), (hybrid, "255"), (hybrid, "768"), (hybrid, "18446744073709551360"), (&dense_fixture().checkpoint, "256")] {
        let o = run(&["convert", "--from-safetensors", s(ckpt), "-o", s(&path), "--shortlist-first", n]);
        assert_eq!(code(&o), 7, "{}", stderr(&o));
        assert!(stderr(&o).contains("shortlist") && !path.exists());
    }
}

#[test]
fn dry_run_predicts_the_size_of_the_written_file() {
    let f = fixture();
    let out = tempfile::tempdir().unwrap();
    let target = out.path().join("never-written.splug");
    let o = run(&[
        "convert",
        "--dry-run",
        "--from-safetensors",
        s(&f.paths.checkpoint),
        "--w25",
        s(&f.paths.w25),
        "--shortlist",
        s(&f.paths.shortlist),
        "-o",
        s(&target),
    ]);
    assert_eq!(code(&o), 0);
    let size = std::fs::metadata(&f.artifact).unwrap().len();
    let grouped = size.to_string().as_bytes().rchunks(3).rev().map(|c| std::str::from_utf8(c).unwrap()).collect::<Vec<_>>().join(",");
    assert!(stdout(&o).contains(&format!("file_bytes {grouped} B")), "{} vs {}", stdout(&o), grouped);
    assert!(!target.exists());
    let j = run(&[
        "convert",
        "--dry-run",
        "--json",
        "--from-safetensors",
        s(&f.paths.checkpoint),
        "--w25",
        s(&f.paths.w25),
        "--shortlist",
        s(&f.paths.shortlist),
        "-o",
        s(&target),
    ]);
    let v: Value = serde_json::from_slice(&j.stdout).unwrap();
    assert_eq!(v["file_bytes"].as_u64(), Some(size));
}

#[test]
fn verify_passes_and_a_flipped_payload_byte_exits_8() {
    let f = fixture();
    let o = run(&["convert", "--verify", s(&f.artifact)]);
    assert_eq!(code(&o), 0, "{}", String::from_utf8_lossy(&o.stderr));
    assert!(stdout(&o).starts_with("ok: "));
    let with_sources = run(&["convert", "--verify", s(&f.artifact), "--from-safetensors", s(&f.paths.checkpoint), "--w25", s(&f.paths.w25)]);
    assert_eq!(code(&with_sources), 0);

    let dir = tempfile::tempdir().unwrap();
    let bad = dir.path().join("bad.splug");
    let mut bytes = std::fs::read(&f.artifact).unwrap();
    let header = sparkplug_format::header::FileHeader::decode(&bytes[..256]).unwrap();
    bytes[header.payload_offset as usize + 100] ^= 0x10;
    std::fs::write(&bad, &bytes).unwrap();
    assert_eq!(code(&run(&["convert", "--verify", s(&bad)])), 8);
    assert_eq!(code(&run(&["convert", "--verify", s(&dir.path().join("missing.splug"))])), 6);
    // The help of the flag named two of the three: "exit 0 or 8".
    let help = stdout(&run(&["convert", "--help"])).split_whitespace().collect::<Vec<_>>().join(" ");
    assert!(help.contains("Verify an existing artifact; exit 0 or 8, or 6 if a file cannot be read"), "{help}");
}

#[test]
fn inspect_prints_text_and_json() {
    let f = fixture();
    let t = run(&["convert", "--inspect", s(&f.artifact)]);
    assert_eq!(code(&t), 0);
    assert!(stdout(&t).contains("tiny_fixture"), "{}", stdout(&t));
    let j = run(&["convert", "--inspect", s(&f.artifact), "--json"]);
    assert_eq!(code(&j), 0);
    let v: Value = serde_json::from_slice(&j.stdout).unwrap();
    let made_by = serde_json::json!({"name": "sparkplug", "version": env!("CARGO_PKG_VERSION"), "git_sha": revision()});
    assert_eq!(v["provenance"]["converter"], made_by, "an artifact names the build that made it");
}

/// Muse-Glimmer's INT4 release and its drafter's are two directories and make one artifact, which verifies
/// against both. The model's BF16 weights are refused, with the name of the release to convert.
#[test]
fn convert_takes_muse_glimmers_release_and_its_drafter() {
    use fixture::muse_packed::{self as muse, Favourites, Form};
    let dir = tempfile::tempdir().unwrap();
    let model = muse::write_checkpoint(dir.path(), 7, Favourites::None, Form::Int4).unwrap();
    let (drafter, other) = (muse::write_drafter(dir.path(), 7, Form::Int4).unwrap(), tempfile::tempdir().unwrap());
    let other = muse::write_drafter(other.path(), 8, Form::Int4).unwrap();
    let target = dir.path().join("muse.splug");
    let convert = |flags: &[&str]| run(&[&["convert", "--from-safetensors", s(&model), "--drafter", s(&drafter), "-o", s(&target)], flags].concat());

    let plan = convert(&["--dry-run", "--json"]);
    assert_eq!(code(&plan), 0, "{}", stderr(&plan));
    let o = convert(&["--reproducible", "--threads", "2"]);
    assert_eq!(code(&o), 0, "{}", stderr(&o));
    assert!(stdout(&o).contains("verified:"), "{}", stdout(&o));
    let plan: Value = serde_json::from_slice(&plan.stdout).unwrap();
    assert_eq!(plan["file_bytes"].as_u64(), Some(std::fs::metadata(&target).unwrap().len()));

    let verify = |flags: &[&str]| run(&[&["convert", "--verify", s(&target)], flags].concat());
    let from = |drafter| ["--from-safetensors", s(&model), "--drafter", s(drafter)];
    for sources in [&[][..], &from(&drafter)[..2], &from(&drafter)] {
        let o = verify(sources);
        assert_eq!(code(&o), 0, "{sources:?}: {}", stderr(&o));
    }
    let o = verify(&from(&other));
    assert!(code(&o) == 8 && stderr(&o).contains("dflash"), "{}", stderr(&o));

    let bf16 = muse::write_checkpoint(dir.path(), 7, Favourites::None, Form::Bf16).unwrap();
    // A fixture says that it is none of the released models, and converts all the same. This one keeps quiet.
    let mut config: Value = serde_json::from_slice(&std::fs::read(bf16.join("config.json")).unwrap()).unwrap();
    config.as_object_mut().unwrap().remove("sparkplug_arch");
    std::fs::write(bf16.join("config.json"), config.to_string()).unwrap();
    let o = run(&["convert", "--from-safetensors", s(&bf16), "-o", s(&dir.path().join("x.splug"))]);
    assert!(code(&o) != 0 && stderr(&o).contains("Muse-Glimmer-1.5-30B-INT4"), "{}: {}", code(&o), stderr(&o));
}

#[test]
fn a_checkpoint_that_differs_from_its_params_exits_7() {
    let f = fixture();
    let dir = tempfile::tempdir().unwrap();
    let ck = dir.path().join("ck");
    std::fs::create_dir(&ck).unwrap();
    for e in std::fs::read_dir(&f.paths.checkpoint).unwrap() {
        let e = e.unwrap();
        std::fs::copy(e.path(), ck.join(e.file_name())).unwrap();
    }
    let params = std::fs::read_to_string(ck.join("params.json")).unwrap().replace("\"hidden_dim\": 128", "\"hidden_dim\": 256");
    assert!(params.contains("\"hidden_dim\": 256"));
    std::fs::write(ck.join("params.json"), params).unwrap();
    let o = run(&["convert", "--from-safetensors", s(&ck), "--w25", s(&f.paths.w25), "-o", s(&dir.path().join("x.splug"))]);
    assert_eq!(code(&o), 7, "{}", String::from_utf8_lossy(&o.stderr));
}

/// `--force` replaces an artifact once the new one has verified (P2-15 of the W4 review): it used to
/// rename first. Every way of not getting there leaves the old file, and no temporary one.
#[test]
fn convert_force_replaces_an_artifact_only_by_one_that_verified() {
    use sparkplug_format::convert::safetensors::Checkpoint;
    use std::os::unix::fs::FileExt;
    let dir = tempfile::tempdir().unwrap();
    let ckpt = |name: &str, seed| fixture::dense::write_checkpoint(&dir.path().join(name), seed, fixture::dense::Variant::NATIVE).unwrap();
    let (first, second, poisoned) = (ckpt("a", 7), ckpt("b", 8), ckpt("c", 9));
    {
        let ck = Checkpoint::open(&poisoned).unwrap();
        let e = ck.entry("output.weight").unwrap();
        let f = std::fs::OpenOptions::new().write(true).open(&ck.shards[e.shard].path).unwrap();
        f.write_all_at(&0x7FC0u16.to_le_bytes(), e.start).unwrap();
    }
    let out = dir.path().join("out");
    std::fs::create_dir(&out).unwrap();
    let target = out.join("model.splug");
    let convert = |ck: &std::path::Path, flags: &[&str]| {
        let mut args = vec!["convert", "--from-safetensors", s(ck), "-o", s(&target), "--reproducible", "--threads", "2"];
        args.extend_from_slice(flags);
        run(&args)
    };
    let o = convert(&first, &[]);
    assert_eq!(code(&o), 0, "{}", stderr(&o));
    let old = std::fs::read(&target).unwrap();
    for (ck, flags, exit, why) in [
        (&second, &[][..], 6, "use --force to overwrite"),
        (&second, &["--force", "--no-verify"], 6, "only an artifact that has verified replaces it"),
        (&poisoned, &["--force"], 7, "output.weight[0, 0] is NaN"),
    ] {
        let o = convert(ck, flags);
        assert_eq!(code(&o), exit, "{flags:?}: {}", stderr(&o));
        assert!(stderr(&o).contains(why), "{flags:?}: {}", stderr(&o));
        assert!(std::fs::read(&target).unwrap() == old, "{flags:?} changed the output");
        assert_eq!(std::fs::read_dir(&out).unwrap().count(), 1, "{flags:?} left a file behind");
    }
    let o = convert(&second, &["--force"]);
    assert_eq!(code(&o), 0, "{}", stderr(&o));
    assert!(stdout(&o).contains("verified:"), "{}", stdout(&o));
    assert!(std::fs::read(&target).unwrap() != old);
    assert_eq!(std::fs::read_dir(&out).unwrap().count(), 1);
    assert_eq!(code(&run(&["convert", "--verify", s(&target), "--from-safetensors", s(&second)])), 0);
}

/// Ctrl-C ends a conversion at once, and what it had written stayed: as large as the artifact, under a name that no later one
/// uses.
#[test]
fn an_interrupted_conversion_leaves_nothing_behind() {
    let f = fixture();
    let dir = tempfile::tempdir().unwrap();
    let new = dir.path().join("new.splug");
    let args = ["convert", "--from-safetensors", s(&f.paths.checkpoint), "--w25", s(&f.paths.w25), "-o", s(&new), "--threads", "1"];
    let names = || std::fs::read_dir(dir.path()).unwrap().map(|e| e.unwrap().file_name().into_string().unwrap()).collect::<Vec<_>>();
    for signal in [libc::SIGINT, libc::SIGTERM, libc::SIGHUP] {
        let ended = signalled_while_it_writes(bin().args(args), dir.path(), signal);
        // It is the signal that ends it, as whoever sent that expects.
        assert_eq!((ended.signal(), names()), (Some(signal), vec![]));
    }
    // `nohup sparkplug convert …`: the terminal closes, and the conversion goes on.
    let ended = signalled_while_it_writes(bin_under("trap '' HUP").args(args), dir.path(), libc::SIGHUP);
    assert_eq!((ended.code(), names()), (Some(0), vec!["new.splug".to_owned()]));
}

#[test]
fn run_generates_greedily_and_reports_json() {
    let f = fixture();
    let args = ["run", s(&f.artifact), "--raw", "-p", "The quick brown fox", "--temperature", "0", "--max-tokens", "6", "--json"];
    let o = run(&args);
    assert_eq!(code(&o), 0, "{}", String::from_utf8_lossy(&o.stderr));
    let v: Value = serde_json::from_slice(&o.stdout).unwrap();
    let ids: Vec<u64> = v["token_ids"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap()).collect();
    assert!(!ids.is_empty() && ids.len() <= 6);
    assert_eq!(v["usage"]["completion_tokens"].as_u64(), Some(ids.len() as u64));
    // Greedy decoding is a function of the prompt alone (I8).
    let again: Value = serde_json::from_slice(&run(&args).stdout).unwrap();
    assert_eq!(again["token_ids"], v["token_ids"]);
    let chat = run(&["run", s(&f.artifact), "-p", "hello", "--system", "be brief", "--seed", "3", "--max-tokens", "4", "--stats"]);
    assert_eq!(code(&chat), 0, "{}", String::from_utf8_lossy(&chat.stderr));
    assert!(String::from_utf8_lossy(&chat.stderr).contains("decode"), "--stats goes to stderr");
}

#[test]
fn run_reads_the_prompt_from_stdin() {
    let f = fixture();
    let mut c = bin()
        .args(["run", s(&f.artifact), "--raw", "--temperature", "0", "--max-tokens", "3", "--json"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    c.stdin.take().unwrap().write_all(b"The quick brown fox").unwrap();
    let o = c.wait_with_output().unwrap();
    assert_eq!(code(&o), 0);
    let from_flag: Value = serde_json::from_slice(
        &run(&["run", s(&f.artifact), "--raw", "-p", "The quick brown fox", "--temperature", "0", "--max-tokens", "3", "--json"]).stdout,
    )
    .unwrap();
    let from_stdin: Value = serde_json::from_slice(&o.stdout).unwrap();
    assert_eq!(from_stdin["token_ids"], from_flag["token_ids"]);
}

/// Without telemetry nothing is recorded: the flight record was a first line, a last one, and nothing in between.
#[test]
fn a_flight_record_needs_the_telemetry() {
    let dir = tempfile::tempdir().unwrap();
    let trace = dir.path().join("t.jsonl");
    for command in [&["serve", "/nonexistent.splug"][..], &["run", "/nonexistent.splug", "-p", "x"], &["bench", "/nonexistent.splug", "--suite", "decode"]] {
        let o = run(&[command, &["--trace-out", s(&trace), "--no-telemetry"]].concat());
        let says = "the argument '--trace-out <FILE.jsonl>' cannot be used with '--no-telemetry'";
        assert!(code(&o) == 2 && stderr(&o).contains(says), "{command:?}, exit {}: {}", code(&o), stderr(&o));
        assert!(!trace.exists());
    }
}

/// As for `serve`: there is no artifact here, which is what would be said next.
#[test]
fn run_refuses_what_could_not_work_before_it_reads_the_artifact() {
    for (flags, exit, says) in [
        (&[][..], 6, "/nonexistent.splug: No such file or directory"),
        (&["--trace-out", "/nonexistent/t.jsonl"], 6, "--trace-out /nonexistent/t.jsonl: No such file or directory"),
        (&["--max-tokens", "0"], 2, "'--max-tokens <N>': 0 is not in 1.."),
        (&["--temperature", "-1"], 2, "'--temperature <TEMPERATURE>': the temperature is a finite number, 0 or more"),
        (&["--top-p", "0"], 2, "'--top-p <TOP_P>': it is a share, above 0 and up to 1"),
        (&["-i", "--min-p", "nan"], 2, "'--min-p <MIN_P>': it is a share, from 0 to 1"),
        // What the template has a place for is not in a prompt without one.
        (&["--raw", "--system", "Be brief."], 2, "the argument '--raw' cannot be used with '--system <SYSTEM>'"),
        (&["--raw", "--reasoning-effort", "none"], 2, "the argument '--raw' cannot be used with '--reasoning-effort <REASONING_EFFORT>'"),
    ] {
        let o = run(&[&["run", "/nonexistent.splug", "-p", "x"], flags].concat());
        assert!(code(&o) == exit && stderr(&o).contains(says), "{flags:?}, exit {}: {}", code(&o), stderr(&o));
    }
    // How many tokens a prompt has only the model knows.
    let o = run(&["run", s(&fixture().artifact), "--raw", "-p", &"x".repeat(100), "--max-context", "64"]);
    let says = "sparkplug: the prompt is 101 tokens long: it and an answer do not fit into a context of 64\n";
    assert!(code(&o) == 2 && stderr(&o).ends_with(says), "exit {}: {}", code(&o), stderr(&o));
}

/// The flight recorder empties its file, and an artifact is mapped by then: whoever reads it after that dies of it.
#[test]
fn run_writes_no_trace_over_what_it_reads() {
    let dir = tempfile::tempdir().unwrap();
    let (model, link, prompt) = (dir.path().join("own.splug"), dir.path().join("link"), dir.path().join("prompt.txt"));
    std::fs::copy(&fixture().artifact, &model).unwrap();
    std::os::unix::fs::symlink(&model, &link).unwrap();
    std::fs::write(&prompt, "The quick brown fox").unwrap();
    let read = || (std::fs::read(&model).unwrap(), std::fs::read(&prompt).unwrap());
    let before = read();
    for (trace, name) in [(&model, "the artifact"), (&link, "the artifact"), (&prompt, "--prompt-file")] {
        for chat in [&[][..], &["-i"]] {
            let o = run(&[&["run", s(&model), "--prompt-file", s(&prompt), "--max-tokens", "2", "--trace-out", s(trace)], chat].concat());
            let says = format!("sparkplug: --trace-out {}: this is also {name}, and would overwrite it\n", s(trace));
            assert_eq!((code(&o), stderr(&o)), (2, says), "{chat:?}");
        }
    }
    assert!(read() == before, "a file that is read was changed");
}

/// A result that went to a full disk, or to a program that is gone, is not there: that is a failure, and no panic.
#[test]
fn what_could_not_be_printed_is_no_success() {
    let f = fixture();
    let (model, dir) = (s(&f.artifact), tempfile::tempdir().unwrap());
    let (new, trace) = (dir.path().join("new.splug"), dir.path().join("trace.jsonl"));
    let generate = ["run", model, "-p", "The quick brown fox", "--temperature", "0", "--max-tokens", "4"];
    for args in [
        &generate[..],
        &[&generate[..], &["--json"]].concat(),
        &[&generate[..], &["-i", "--trace-out", s(&trace)]].concat(),
        &["convert", "--inspect", model],
        &["convert", "--inspect", model, "--json"],
        &["convert", "--verify", model],
        &["convert", "--dry-run", "--from-safetensors", s(&f.paths.checkpoint), "-o", s(&new)],
        &["doctor", model, "--port", "0"],
        &["doctor", model, "--port", "0", "--json"],
    ] {
        let o = bin().args(args).stdin(Stdio::null()).stdout(full_disk()).output().unwrap();
        let says = "sparkplug: stdout: No space left on device (os error 28)\n";
        assert!(code(&o) == 6 && stderr(&o).ends_with(says), "{args:?}, exit {}: {}", code(&o), stderr(&o));
    }
    let last: Value = serde_json::from_str(std::fs::read_to_string(&trace).unwrap().lines().last().unwrap()).unwrap();
    assert!(last["type"].is_string(), "the flight record is whole all the same: {last}");
    // `sparkplug run … | head`, when `head` has what it wants.
    let (reader, pipe) = UnixStream::pair().unwrap();
    drop(reader);
    let o = bin().args(generate).stdout(OwnedFd::from(pipe)).output().unwrap();
    assert!(code(&o) == 6 && stderr(&o).ends_with("sparkplug: stdout: Broken pipe (os error 32)\n"), "exit {}: {}", code(&o), stderr(&o));

    // What is said beside the answer may be lost.
    let answer = stdout(&run(&generate));
    for more in [&["--stats"][..], &["--stats", "-i"]] {
        let o = bin().args(generate).args(more).stdin(Stdio::null()).stderr(full_disk()).output().unwrap();
        assert_eq!((code(&o), stdout(&o)), (0, answer.clone()), "{more:?}");
    }
}

/// What the model says goes into a file as it is. A terminal would obey it: the bell, a cursor that moves, another set of
/// characters for all that follows.
#[test]
fn a_terminal_gets_no_control_characters_of_an_answer() {
    let control = |c: char| c.is_control() && !matches!(c, '\n' | '\t');
    let whole = (1..=32).find_map(|seed| {
        // So warm, the tiny model says every byte now and then.
        let sampling = ["--temperature", "2", "--seed", &seed.to_string(), "--max-tokens", "300"].map(String::from);
        let o = run(&[&["run", s(&fixture().artifact), "-p", "hello"], &sampling.each_ref().map(String::as_str)[..]].concat());
        assert_eq!(code(&o), 0, "{}", stderr(&o));
        stdout(&o).contains(control).then(|| (sampling, stdout(&o)))
    });
    let (sampling, whole) = whole.expect("a control character in one of 32 answers");

    let (mut screen, mut its_end) = (0, 0);
    // SAFETY: two places for descriptors, and null for everything `openpty` may be given beyond that.
    let opened = unsafe { libc::openpty(&mut screen, &mut its_end, null_mut(), null_mut(), null_mut()) };
    assert_eq!(opened, 0, "{}", std::io::Error::last_os_error());
    // SAFETY: `openpty` succeeded, and nothing else owns the two descriptors.
    let (mut screen, its_end) = unsafe { (File::from_raw_fd(screen), File::from_raw_fd(its_end)) };
    let mut command = bin();
    command.args(["run", s(&fixture().artifact), "-p", "hello"]).args(sampling).stdin(Stdio::null()).stdout(its_end);
    let mut answer = command.spawn().unwrap();
    // Reading ends with an error once nobody is left who could write, and the command holds the other end as well.
    drop(command);
    let mut shown = vec![];
    let _ = screen.read_to_end(&mut shown);
    assert_eq!(answer.wait().unwrap().code(), Some(0));
    // A terminal begins a line at its left edge.
    let shown = String::from_utf8(shown).unwrap().replace("\r\n", "\n");
    assert_eq!(shown, whole.replace(control, ""));
}

/// `run -i` with these messages on stdin.
fn chat(args: &[&str], messages: &str) -> Output {
    let mut c = bin();
    c.args(["run", "-i", s(&fixture().artifact), "--temperature", "0", "--stats"]).args(args);
    let mut c = c.stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().unwrap();
    c.stdin.take().unwrap().write_all(messages.as_bytes()).unwrap();
    c.wait_with_output().unwrap()
}

/// `(prompt, cached, generated)` tokens of every `--stats` line.
fn token_counts(stats: &str) -> Vec<(u32, u32, u32)> {
    let before = |line: &str, what: &str| line.split(what).next().unwrap().rsplit([' ', '(']).next().unwrap().parse().unwrap();
    stats.lines().filter(|l| l.contains(" prompt tokens (")).map(|l| (before(l, " prompt tokens"), before(l, " cached"), before(l, " generated"))).collect()
}

#[test]
fn a_chat_keeps_the_conversation_and_resumes_it_from_the_prefix_cache() {
    const FIRST: &str = "Describe the bandwidth roofline of this machine in two sentences, please.";
    let max = ["--max-tokens", "12"];
    let o = chat(&max, &format!("{FIRST}\nAnd the latency?\n\"\"\"\nOne more\nquestion.\"\"\"\n/reset\n{FIRST}\n/exit\nnobody reads this\n"));
    assert_eq!(code(&o), 0, "{}", stderr(&o));
    let counts = token_counts(&stderr(&o));
    let [(p1, 0, g1), (p2, c2, g2), (p3, c3, _), (p4, c4, g4)] = counts[..] else { panic!("four answers, the first from an empty cache: {counts:?}") };
    // Every prompt holds the one before it and its answer, and computes at most a checkpoint's distance of that again.
    assert!(p2 > p1 + g1 && p3 > p2 + g2, "{counts:?}");
    assert!(c2 + 64 >= p1 + g1 && c3 + 64 >= p2 + g2 && c3 >= 64, "{counts:?}");
    // After /reset the first question is the first question.
    assert_eq!((p4, c4, g4), (p1, p1 - 1, g1), "{counts:?}");
    let out = stdout(&o);
    let one = run(&[&["run", s(&fixture().artifact), "-p", FIRST, "--temperature", "0"], &max[..]].concat());
    assert_eq!(code(&one), 0, "{}", stderr(&one));
    let first = stdout(&one);
    assert!(out.starts_with(&first) && out.ends_with(&first) && out.len() > 2 * first.len(), "{out:?} should begin and end with {first:?}");

    // The message of --prompt comes first, and stdin goes on from there.
    let o = chat(&[&["-p", FIRST], &max[..]].concat(), "And the latency?\n");
    assert_eq!(token_counts(&stderr(&o)), counts[..2]);
}

/// `--ssd-cache`: a chat leaves what it has read for the next one, as a one-shot run does.
#[test]
fn a_chat_resumes_from_the_chat_before() {
    let dir = tempfile::tempdir().unwrap();
    let text = "A tiny model reads the text and writes it back. ".repeat(8);
    let cached = [(); 2].map(|()| {
        let o = chat(&["--max-context", "1024", "--max-tokens", "24", "--ssd-cache", s(dir.path())], &text);
        assert_eq!(code(&o), 0, "{}", stderr(&o));
        token_counts(&stderr(&o))[0].1
    });
    assert!(cached[0] == 0 && cached[1] >= 128, "{cached:?}");
}

/// The flags that change what a prompt leaves in its slot are in the name under which the SSD prefix cache keeps it: a
/// chat with others reads the prompt again, and one with the same resumes.
#[test]
fn a_chat_finds_only_what_its_own_flags_have_saved() {
    let dir = tempfile::tempdir().unwrap();
    let text = "A tiny model reads the text and writes it back. ".repeat(8);
    let cached = |flags: &[&str]| {
        let o = chat(&[&["--max-context", "1024", "--max-tokens", "8", "--ssd-cache", s(dir.path())], flags].concat(), &text);
        assert_eq!(code(&o), 0, "{}", stderr(&o));
        token_counts(&stderr(&o))[0].1
    };
    let settings: [&[&str]; 4] = [&[], &["--prefill-fp8", "all"], &["--prefill-fp8", "copy-free"], &["--router-min-k", "8"]];
    assert_eq!(settings.map(cached), [0; 4], "each finds nothing of those before it");
    let again = settings.map(cached);
    assert!(again.iter().all(|&n| n >= 128), "each finds its own: {again:?}");
}

/// Without --max-tokens an answer has what the context leaves; a conversation that has filled it takes
/// no more messages.
#[test]
fn a_chat_ends_when_the_context_is_full() {
    let o = chat(&["--max-context", "64"], "hello\nand again\n");
    assert_eq!(code(&o), 2, "{}", stderr(&o));
    let (err, counts) = (stderr(&o), token_counts(&stderr(&o)));
    assert!(counts.len() == 1 && counts[0].0 + counts[0].2 == 64, "{err}");
    assert!(err.contains("(cut after ") && err.contains(": the context is full)"), "{err}");
    assert!(err.contains("tokens long, and the context holds 64"), "{err}");
}

/// A folder opens as a file does, and only reading it fails. No message was read, so there is no chat that has ended.
#[test]
fn a_chat_whose_input_breaks_is_an_io_error() {
    let folder = File::open(env!("CARGO_MANIFEST_DIR")).unwrap();
    let o = bin().args(["run", "-i", s(&fixture().artifact)]).stdin(folder).output().unwrap();
    assert!(code(&o) == 6 && stderr(&o).ends_with("sparkplug: stdin: Is a directory (os error 21)\n"), "exit {}: {}", code(&o), stderr(&o));
}

/// `run -i` with a person at the terminal, who is the test. The terminal is stdin alone, and a Ctrl-C is
/// the signal that the terminal of a foreground job would send.
struct Person {
    chat: Running,
    keyboard: File,
    stdout: Receiver<String>,
    stderr: Receiver<String>,
    /// What came on stderr and was not asked for yet.
    unread: String,
}

impl Person {
    fn at_a_terminal(args: &[&str]) -> Person {
        let (mut keyboard, mut stdin) = (0, 0);
        // SAFETY: two places for descriptors, and null for everything `openpty` may be given beyond that.
        let opened = unsafe { libc::openpty(&mut keyboard, &mut stdin, null_mut(), null_mut(), null_mut()) };
        assert_eq!(opened, 0, "{}", std::io::Error::last_os_error());
        // SAFETY: `openpty` succeeded, and nothing else owns the two descriptors.
        let (keyboard, stdin) = unsafe { (File::from_raw_fd(keyboard), File::from_raw_fd(stdin)) };
        let mut c = bin();
        c.args(["run", "-i", s(&fixture().artifact), "--temperature", "0", "--stats"]).args(args);
        let mut chat = c.stdin(stdin).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().unwrap();
        fn texts(mut from: impl Read + Send + 'static) -> Receiver<String> {
            let (tx, rx) = channel();
            std::thread::spawn(move || {
                let mut b = [0; 4096];
                while from.read(&mut b).is_ok_and(|n| n > 0 && tx.send(String::from_utf8_lossy(&b[..n]).into_owned()).is_ok()) {
                    b.fill(0);
                }
            });
            rx
        }
        let (stdout, stderr) = (texts(chat.stdout.take().unwrap()), texts(chat.stderr.take().unwrap()));
        Person { chat: Running(chat), keyboard, stdout, stderr, unread: String::new() }
    }

    fn types(&mut self, keys: &str) {
        self.keyboard.write_all(keys.as_bytes()).unwrap();
    }

    fn presses_ctrl_c(&self) {
        // SAFETY: the process is our own child and not waited for yet.
        assert_eq!(unsafe { libc::kill(self.chat.0.id() as libc::pid_t, libc::SIGINT) }, 0);
    }

    /// Waits for `what` on stderr, and returns what stood before it.
    fn reads(&mut self, what: &str) -> String {
        loop {
            if let Some((before, after)) = self.unread.split_once(what) {
                let (before, after) = (before.to_owned(), after.to_owned());
                self.unread = after;
                return before;
            }
            match self.stderr.recv_timeout(Duration::from_secs(60)) {
                Ok(text) => self.unread += &text,
                Err(e) => panic!("{e}: no {what:?} in {:?}", self.unread),
            }
        }
    }
}

/// Ctrl-C ends the answer and not the program, and what there was of the answer is a part of the
/// conversation.
#[test]
fn ctrl_c_stops_an_answer_and_twice_at_the_prompt_the_chat() {
    let mut p = Person::at_a_terminal(&["--max-tokens", "1000"]);
    p.reads("4096 tokens of context");
    p.reads("> ");
    // The answer to this has more than 1000 tokens: it is stopped at its first ones.
    p.types("tell me more\n");
    p.stdout.recv_timeout(Duration::from_secs(60)).expect("an answer");
    p.presses_ctrl_c();
    let first = token_counts(&(p.reads("finish cancelled") + "\n"));
    p.reads("> ");
    p.types("\"\"\"and\n");
    p.reads("... ");
    p.types("then\"\"\"\n");
    // This one ends as it likes: what it answers to depends on when the first one was stopped.
    let second = token_counts(&(p.reads(", finish ") + "\n"));
    assert!(first[0].2 > 0 && second[0].0 > first[0].0 + first[0].2, "{first:?}, then {second:?}");

    p.reads("> ");
    p.presses_ctrl_c();
    p.reads("Ctrl-C again leaves");
    p.reads("> ");
    p.presses_ctrl_c();
    assert_eq!(p.chat.wait(Duration::from_secs(60)), Some(0));
}

#[test]
fn artifacts_that_cannot_run_here_map_to_their_exit_codes() {
    let f = fixture();
    let dir = tempfile::tempdir().unwrap();
    assert_eq!(code(&run(&["run", s(&dir.path().join("missing.splug")), "-p", "x"])), 6);
    let junk = dir.path().join("junk.splug");
    std::fs::write(&junk, vec![0x42u8; 8192]).unwrap();
    assert_eq!(code(&run(&["run", s(&junk), "-p", "x"])), 3);
    // The reference backend has one residency; a device tier asked of it is refused, not ignored.
    assert_eq!(code(&run(&["run", s(&f.artifact), "-p", "x", "--backend", "reference", "--residency", "registered"])), 4);
    if cfg!(feature = "cuda") {
        // What a build with the CUDA backend does with these is the GPU suites' business.
        return;
    }
    // The same file declaring NemoChonk-Nano: needs the CUDA backend, which this build lacks.
    let mut bytes = std::fs::read(&f.artifact).unwrap();
    let mut h = sparkplug_format::header::FileHeader::decode(&bytes[..256]).unwrap();
    h.arch_id = sparkplug_core::ids::ArchId::NEMOCHONK_NANO.0;
    bytes[..256].copy_from_slice(&h.encode());
    let nano = dir.path().join("nano.splug");
    std::fs::write(&nano, &bytes).unwrap();
    let o = run(&["run", s(&nano), "-p", "x"]);
    assert_eq!(code(&o), 4, "{}", String::from_utf8_lossy(&o.stderr));
    assert_eq!(code(&run(&["serve", s(&nano), "--port", "0"])), 4);
    assert_eq!(code(&run(&["bench", s(&f.artifact), "--suite", "kernels"])), 4);
    assert_eq!(code(&run(&["run", s(&f.artifact), "-p", "x", "--residency", "registered"])), 4);
    assert_eq!(code(&run(&["run", s(&f.artifact), "-p", "x", "--backend", "shadow"])), 4);
}

#[test]
fn serve_answers_health_and_models_over_tcp() {
    let f = fixture();
    let mut child = Running(
        bin()
            .args(["serve", s(&f.artifact), "--port", "0", "--served-model-name", "spark", "nemochonk-nano", "--max-context", "1024"])
            .stderr(Stdio::piped())
            .spawn()
            .unwrap(),
    );
    let mut lines = BufReader::new(child.0.stderr.take().unwrap()).lines();
    let addr = loop {
        let l = lines.next().expect("serve exited before listening").unwrap();
        if let Some(a) = l.strip_prefix("listening on ") {
            break a.to_string();
        }
    };
    let (st, body) = http_get(&addr, "/healthz");
    let (mst, models) = http_get(&addr, "/v1/models");
    drop(child);
    assert_eq!(st, 200, "{body}");
    assert!(body.contains("\"status\":\"ready\""), "{body}");
    assert_eq!(mst, 200);
    assert!(models.contains("\"id\":\"spark\"") && models.contains("\"id\":\"nemochonk-nano\"") && models.contains("\"max_model_len\":1024"), "{models}");
}

#[test]
fn run_trace_out_writes_a_jsonl_flight_record() {
    let f = fixture();
    let dir = tempfile::tempdir().unwrap();
    let trace = dir.path().join("run.jsonl");
    let o = run(&[
        "run",
        s(&f.artifact),
        "--raw",
        "-p",
        "The quick brown fox",
        "--temperature",
        "0",
        "--max-tokens",
        "4",
        "--mtp-k",
        "0",
        "--json",
        "--trace-out",
        s(&trace),
    ]);
    assert_eq!(code(&o), 0, "{}", String::from_utf8_lossy(&o.stderr));
    let v: Value = serde_json::from_slice(&o.stdout).unwrap();
    assert_eq!(v["timings"]["mode"], "lossless_k0");
    assert_eq!(v["timings"]["mean_a"], 1.0);
    let lines: Vec<Value> = std::fs::read_to_string(&trace).unwrap().lines().map(|l| serde_json::from_str(l).unwrap()).collect();
    assert_eq!(lines[0]["type"], "meta");
    let req = lines.iter().find(|l| l["type"] == "request").expect("a request record");
    assert_eq!(req["mode"], "lossless_k0");
    assert_eq!(req["completion_tokens"], 4);
    assert_eq!(lines.iter().filter(|l| l["kind"] == "decode_step").count(), 3);
}

/// `--mtp-k` is the K a request runs at unless it asks otherwise: 2 by default, and 7 at most, over a
/// longer state ring. At temperature 0 the tokens are those of K = 0 (G-X1), whatever the drafter
/// proposed.
#[test]
fn run_speculates_by_default_and_emits_the_tokens_of_k0() {
    let f = fixture();
    let gen = |k: Option<&str>| {
        let mut args = vec!["run", s(&f.artifact), "--raw", "-p", "The quick brown fox", "--temperature", "0", "--max-tokens", "24", "--json"];
        if let Some(k) = k {
            args.extend(["--mtp-k", k]);
        }
        let o = run(&args);
        assert_eq!(code(&o), 0, "{}", String::from_utf8_lossy(&o.stderr));
        serde_json::from_slice::<Value>(&o.stdout).unwrap()
    };
    let (default, exact, one, seven) = (gen(None), gen(Some("0")), gen(Some("1")), gen(Some("7")));
    assert_eq!(default["timings"]["mode"], "speculative");
    assert_eq!(exact["timings"]["mode"], "lossless_k0");
    assert_eq!(exact["timings"]["mean_a"], 1.0);
    assert_eq!(default["token_ids"].as_array().unwrap().len(), 24);
    assert_eq!(default["token_ids"], exact["token_ids"]);
    assert_eq!((&seven["token_ids"], &seven["timings"]["mode"]), (&exact["token_ids"], &default["timings"]["mode"]));
    assert_eq!(one["token_ids"], exact["token_ids"]);
}

#[test]
fn three_tap_speculation_keeps_the_target_tokens() {
    let dir = tempfile::tempdir().unwrap();
    let grafted = three_tap_artifact(dir.path());
    let gen = |k| {
        let o = run(&["run", s(&grafted), "--mtp-k", k, "--raw", "-p", "The quick brown fox", "--temperature", "0", "--max-tokens", "12", "--json"]);
        assert_eq!(code(&o), 0, "{}", stderr(&o));
        assert!(!stderr(&o).contains("does not run its fusion"), "{}", stderr(&o));
        serde_json::from_slice::<Value>(&o.stdout).unwrap()["token_ids"].clone()
    };
    let ids = gen("2");
    assert_eq!(ids.as_array().unwrap().len(), 12);
    assert_eq!(ids, gen("0"));
}

#[test]
fn serve_validates_max_concurrency() {
    let f = fixture();
    for bad in ["0", "17"] {
        let o = run(&["serve", s(&f.artifact), "--port", "0", "--max-concurrency", bad]);
        assert_eq!(code(&o), 2, "--max-concurrency {bad}: {}", String::from_utf8_lossy(&o.stderr));
    }
}

/// `--profile` (ADR-011): `auto` follows the artifact, naming the same profile changes the label
/// and no token, and the profile is on every output a number is read from.
#[test]
fn profile_auto_and_moe_run_the_fixture_and_label_the_output() {
    let f = fixture();
    let base = ["run", s(&f.artifact), "--raw", "-p", "The quick brown fox", "--temperature", "0", "--max-tokens", "4", "--json"];
    let o = run(&base);
    assert_eq!(code(&o), 0, "{}", String::from_utf8_lossy(&o.stderr));
    let auto: Value = serde_json::from_slice(&o.stdout).unwrap();
    assert_eq!(auto["timings"]["runtime_profile"], "moe", "the fixture holds routed experts");

    let dir = tempfile::tempdir().unwrap();
    let trace = dir.path().join("moe.jsonl");
    let mut args = base.to_vec();
    args.extend(["--profile", "moe", "--trace-out", s(&trace)]);
    let o = run(&args);
    assert_eq!(code(&o), 0, "{}", String::from_utf8_lossy(&o.stderr));
    let moe: Value = serde_json::from_slice(&o.stdout).unwrap();
    assert_eq!(moe["timings"]["runtime_profile"], "moe");
    assert_eq!(moe["token_ids"], auto["token_ids"]);
    let lines: Vec<Value> = std::fs::read_to_string(&trace).unwrap().lines().map(|l| serde_json::from_str(l).unwrap()).collect();
    assert_eq!(lines[0]["type"], "meta");
    assert_eq!((lines[0]["runtime_profile"].as_str(), lines[0]["runtime_profile_requested"].as_str()), (Some("moe"), Some("moe")));
    let req = lines.iter().find(|l| l["type"] == "request").expect("a request record");
    assert_eq!(req["runtime_profile"], "moe");

    let stats = run(&["run", s(&f.artifact), "--raw", "-p", "hi", "--temperature", "0", "--max-tokens", "2", "--stats"]);
    assert_eq!(code(&stats), 0, "{}", String::from_utf8_lossy(&stats.stderr));
    assert!(String::from_utf8_lossy(&stats.stderr).contains("profile moe, mode lossless_k0"), "{}", String::from_utf8_lossy(&stats.stderr));
}

/// The dense profile has no router and no expert kernel: asking it of an artifact with routed
/// experts is a usage error (exit code 2) on `run`, `serve` and `bench`, from the flag or the
/// environment, and nothing is generated.
#[test]
fn profile_dense_is_a_usage_error_on_routed_experts() {
    let f = fixture();
    let o = run(&["run", s(&f.artifact), "--raw", "-p", "x", "--max-tokens", "1", "--profile", "dense"]);
    let err = String::from_utf8_lossy(&o.stderr).into_owned();
    assert_eq!(code(&o), 2, "{err}");
    assert!(err.contains("--profile dense") && err.contains("routed experts") && err.contains("moe"), "{err}");
    assert!(o.stdout.is_empty(), "{}", stdout(&o));
    assert_eq!(code(&run(&["serve", s(&f.artifact), "--port", "0", "--profile", "dense"])), 2);
    assert_eq!(code(&run(&["bench", s(&f.artifact), "--suite", "decode", "--max-tokens", "2", "--warm-passes", "1", "--profile", "dense"])), 2);

    // SPARKPLUG_PROFILE is the same setting; the flag wins over it (API_AND_CLI.md §1.1).
    let short = ["run", s(&f.artifact), "--raw", "-p", "x", "--temperature", "0", "--max-tokens", "1"];
    let from_env = bin().env("SPARKPLUG_PROFILE", "dense").args(short).output().unwrap();
    assert_eq!(code(&from_env), 2, "{}", String::from_utf8_lossy(&from_env.stderr));
    let flag_wins = bin().env("SPARKPLUG_PROFILE", "dense").args(short).args(["--profile", "auto"]).output().unwrap();
    assert_eq!(code(&flag_wins), 0, "{}", String::from_utf8_lossy(&flag_wins.stderr));

    // Not a profile: clap's own usage error, before any file is opened.
    let o = run(&["run", "no-such-file.splug", "-p", "x", "--profile", "sparse"]);
    assert_eq!(code(&o), 2);
    assert!(String::from_utf8_lossy(&o.stderr).contains("possible values: auto, moe, dense"), "{}", String::from_utf8_lossy(&o.stderr));
}

#[test]
fn bench_decode_reports_the_runtime_profile() {
    let f = fixture();
    let dir = tempfile::tempdir().unwrap();
    let report = dir.path().join("bench.json");
    // `--mtp-k 0`: a bench speculates by default (K = 2), and this one pins the exact-decode headline.
    let o = run(&[
        "bench",
        s(&f.artifact),
        "--suite",
        "decode",
        "--mtp-k",
        "0",
        "--max-tokens",
        "3",
        "--warm-passes",
        "1",
        "--profile",
        "moe",
        "--report",
        s(&report),
    ]);
    assert_eq!(code(&o), 0, "{}", String::from_utf8_lossy(&o.stderr));
    let out = stdout(&o);
    assert!(out.contains("backend reference") && out.contains(" · profile moe · mode lossless_k0 · "), "{out}");
    let r: Value = serde_json::from_str(&std::fs::read_to_string(&report).unwrap()).unwrap();
    assert_eq!((r["runtime_profile"].as_str(), r["runtime_profile_requested"].as_str()), (Some("moe"), Some("moe")));
    let passes = r["passes"].as_array().unwrap();
    assert_eq!(passes.len(), 2);
    for p in passes {
        assert_eq!(p["runtime_profile"], "moe");
    }
}

#[test]
fn serve_reports_the_runtime_profile_over_tcp() {
    let f = fixture();
    let mut child =
        Running(bin().args(["serve", s(&f.artifact), "--port", "0", "--max-context", "1024", "--profile", "moe"]).stderr(Stdio::piped()).spawn().unwrap());
    let mut lines = BufReader::new(child.0.stderr.take().unwrap()).lines();
    let addr = loop {
        let l = lines.next().expect("serve exited before listening").unwrap();
        if let Some(a) = l.strip_prefix("listening on ") {
            break a.to_string();
        }
    };
    let (mst, models) = http_get(&addr, "/v1/models");
    let (pst, metrics) = http_get(&addr, "/metrics");
    drop(child);
    assert_eq!((mst, pst), (200, 200));
    assert!(models.contains("\"runtime_profile\":\"moe\"") && models.contains("\"runtime_profile_requested\":\"moe\""), "{models}");
    assert!(metrics.contains("sparkplug_runtime_profile{runtime_profile=\"moe\",requested=\"moe\"} 1"), "{metrics}");
}

/// A dense GQA checkpoint converts with the default recipe (`auto` picks int4), in either layout,
/// to the library's bytes and one payload; the hybrid's recipes are refused on it, and int4 on the
/// hybrid.
#[test]
fn convert_picks_int4_for_a_dense_checkpoint_in_either_layout() {
    use sparkplug_format::fixture::dense::{self as fx, Variant};
    let f = dense_fixture();
    assert!(f.convert_output.contains("verified:"), "{}", f.convert_output);
    let dir = tempfile::tempdir().unwrap();
    let mut o = ConvertOptions::new(&f.checkpoint, dir.path().join("library.splug"));
    (o.recipe, o.reproducible, o.git_sha) = (RecipeId::INT4, true, revision());
    let lib = sparkplug_format::convert(&o).unwrap();
    assert_eq!(std::fs::read(&f.artifact).unwrap(), std::fs::read(&lib.output).unwrap());
    let hf = fx::write_checkpoint(dir.path(), 7, Variant::HF).unwrap();
    let out = dir.path().join("hf.splug");
    let o = run(&["convert", "--from-safetensors", s(&hf), "-o", s(&out), "--reproducible"]);
    assert_eq!(code(&o), 0, "{}", stderr(&o));
    let payload = |t: &str| t.lines().find(|l| l.starts_with("payload_blake3 ")).map(str::to_string);
    assert_eq!(payload(&stdout(&o)), payload(&f.convert_output), "one model, one payload");
    let inspect = stdout(&run(&["convert", "--inspect", s(&out)]));
    assert!(inspect.contains("tiny_dense") && inspect.contains("int4"), "{inspect}");
    let dry = run(&["convert", "--from-safetensors", s(&hf), "-o", s(&dir.path().join("never.splug")), "--dry-run"]);
    assert_eq!(code(&dry), 0, "{}", stderr(&dry));
    assert!(stdout(&dry).contains("recipe int4"), "{}", stdout(&dry));

    let wrong = run(&["convert", "--from-safetensors", s(&f.checkpoint), "-o", s(&dir.path().join("w.splug")), "--recipe", "w25-int4-mxfp8"]);
    assert_eq!(code(&wrong), 4, "{}", stderr(&wrong));
    assert!(stderr(&wrong).contains("no routed experts"), "{}", stderr(&wrong));
    let h = fixture();
    let int4 = run(&["convert", "--from-safetensors", s(&h.paths.checkpoint), "-o", s(&dir.path().join("h.splug")), "--recipe", "int4"]);
    assert_eq!(code(&int4), 4, "{}", stderr(&int4));
    let unknown = run(&["convert", "--from-safetensors", s(&f.checkpoint), "-o", s(&dir.path().join("u.splug")), "--recipe", "fp64"]);
    assert_eq!(code(&unknown), 2);
    assert!(stderr(&unknown).contains("int4"), "{}", stderr(&unknown));
}

/// `--profile` on a dense artifact (ADR-011): `auto` resolves dense, `dense` is the same engine,
/// `moe` is the control arm (a warning, the `moe` label, the same tokens). Router settings are a
/// usage error wherever the dense program runs, and a device backend is refused (exit code 4):
/// the dense attention kernels are the reference backend's alone so far.
#[test]
fn run_profiles_dense_auto_and_moe_on_the_dense_fixture() {
    let f = dense_fixture();
    let go = |extra: &[&str]| {
        let mut a = vec!["run", s(&f.artifact), "--raw", "-p", "The quick brown fox", "--temperature", "0", "--max-tokens", "8", "--json"];
        a.extend_from_slice(extra);
        run(&a)
    };
    let json = |o: &std::process::Output| -> Value {
        assert_eq!(code(o), 0, "{}", stderr(o));
        serde_json::from_slice(&o.stdout).unwrap()
    };
    let auto = go(&[]);
    assert!(!stderr(&auto).contains("CPU FP32 oracle"), "a test fixture runs on the reference backend quietly: {}", stderr(&auto));
    let auto = json(&auto);
    assert_eq!(auto["timings"]["runtime_profile"], "dense", "no block routes");
    assert!(!auto["token_ids"].as_array().unwrap().is_empty());
    let dense = json(&go(&["--profile", "dense"]));
    assert_eq!((dense["timings"]["runtime_profile"].as_str(), &dense["token_ids"]), (Some("dense"), &auto["token_ids"]));
    let moe_out = go(&["--profile", "moe"]);
    assert!(stderr(&moe_out).contains("control arm"), "{}", stderr(&moe_out));
    let moe = json(&moe_out);
    assert_eq!((moe["timings"]["runtime_profile"].as_str(), &moe["token_ids"]), (Some("moe"), &auto["token_ids"]));
    let stats = run(&["run", s(&f.artifact), "--raw", "-p", "hi", "--temperature", "0", "--max-tokens", "2", "--stats"]);
    assert_eq!(code(&stats), 0, "{}", stderr(&stats));
    assert!(stderr(&stats).contains("profile dense, mode lossless_k0"), "{}", stderr(&stats));

    for extra in [&["--profile", "dense", "--router-min-k", "4"][..], &["--no-router-pruning"]] {
        let o = go(extra);
        assert_eq!(code(&o), 2, "{extra:?}: {}", stderr(&o));
        assert!(stderr(&o).contains("no router"), "{}", stderr(&o));
    }
    for backend in ["cuda", "shadow"] {
        let o = go(&["--backend", backend]);
        assert_eq!(code(&o), 4, "{backend}: {}", stderr(&o));
        assert!(stderr(&o).contains("K15, K16") && stderr(&o).contains("--backend reference"), "{}", stderr(&o));
    }
}

/// `serve` and `bench` on the dense fixture: the profile on `/v1/models`, `/metrics` and the
/// bench report, and a chat completion over TCP.
#[test]
fn serve_and_bench_run_the_dense_fixture() {
    let f = dense_fixture();
    let srv = Server::try_start_on(&f.artifact, &[]).unwrap_or_else(|(code, log)| panic!("serve exited with {code:?}:\n{log}"));
    let (mst, models) = srv.get("/v1/models");
    let chat = r#"{"model":"nemochonk-nano","max_tokens":8,"temperature":0,"messages":[{"role":"user","content":"hello"}]}"#;
    let (cst, reply) = http_post(&srv.addr, "/v1/chat/completions", chat);
    let (pst, metrics) = srv.get("/metrics");
    drop(srv);
    assert_eq!((mst, cst, pst), (200, 200, 200), "{reply}");
    assert!(models.contains("\"runtime_profile\":\"dense\"") && models.contains("\"runtime_profile_requested\":\"auto\""), "{models}");
    let v: Value = serde_json::from_str(&reply).unwrap();
    assert!(v["usage"]["completion_tokens"].as_u64().unwrap() >= 1, "{reply}");
    assert!(metrics.contains("sparkplug_runtime_profile{runtime_profile=\"dense\",requested=\"auto\"} 1"), "{metrics}");

    let dir = tempfile::tempdir().unwrap();
    let report = dir.path().join("bench.json");
    let o = run(&["bench", s(&f.artifact), "--suite", "decode", "--max-tokens", "3", "--warm-passes", "1", "--report", s(&report)]);
    assert_eq!(code(&o), 0, "{}", stderr(&o));
    assert!(stdout(&o).contains(" · profile dense · mode lossless_k0 · "), "{}", stdout(&o));
    let r: Value = serde_json::from_str(&std::fs::read_to_string(&report).unwrap()).unwrap();
    assert_eq!((r["runtime_profile"].as_str(), r["runtime_profile_requested"].as_str()), (Some("dense"), Some("auto")));
}

/// Qwen4 MoE on the command line. Its releases in FP8 and in NVFP4 convert with the default recipe (`auto`
/// picks the one that keeps their codes), and `run` gives the reference model's greedy tokens, on the
/// reference backend alone: K17 and K18 have no CUDA build, and a device backend is refused (exit code 4).
/// So is what the program does not run: router pruning, and an artifact in int4-fp8.
#[test]
fn run_takes_qwen4_on_the_reference_backend_alone() {
    let text = "The quick brown fox";
    let go = |artifact: &Path, extra: &[&str]| {
        let mut a = vec!["run", s(artifact), "--raw", "-p", text, "--temperature", "0", "--max-tokens", "6", "--json"];
        a.extend_from_slice(extra);
        run(&a)
    };

    for (f, recipe) in [(qwen4_fixture(), "fp8"), (qwen4_nvfp4_fixture(), "nvfp4")] {
        let inspect = stdout(&run(&["convert", "--inspect", s(&f.artifact)]));
        assert!(inspect.lines().next().is_some_and(|l| l.ends_with(&format!("arch tiny_qwen4  recipe {recipe}"))), "{inspect}");
        let store = MemStore::from_bytes(&std::fs::read(&f.artifact).unwrap()).unwrap();
        let table = qwen4::Artifact::open(&store).unwrap();
        let model = table.model().unwrap();
        // The token that starts a text, then the text's.
        let mut prompt: Vec<TokenId> = vec![fixture::qwen4::EOS];
        Tekken::from_store(&store).unwrap().encode(text, &mut prompt);
        let (mut st, mut streams) = (model.start(), vec![]);
        for t in prompt {
            streams = model.step(&mut st, t, &table).unwrap();
        }
        let mut want = vec![];
        while want.len() < 6 {
            let logits = model.logits(&streams);
            let best = (0..logits.len()).max_by(|&a, &b| logits[a].total_cmp(&logits[b])).unwrap();
            want.push(best as u64);
            streams = model.step(&mut st, best as TokenId, &table).unwrap();
        }
        for extra in [&[][..], &["--backend", "reference"]] {
            let o = go(&f.artifact, extra);
            assert_eq!(code(&o), 0, "{}", stderr(&o));
            let v: Value = serde_json::from_slice(&o.stdout).unwrap();
            let got: Vec<u64> = v["token_ids"].as_array().unwrap().iter().map(|t| t.as_u64().unwrap()).collect();
            assert_eq!((got, v["timings"]["runtime_profile"].as_str()), (want.clone(), Some("moe")), "{recipe}, {extra:?}");
        }
    }

    let f = qwen4_fixture();
    let int4 = f.dir.path().join("int4.splug");
    let o = run(&["convert", "--from-safetensors", s(&f.checkpoint), "-o", s(&int4), "--recipe", "int4-fp8", "--threads", "2"]);
    assert_eq!(code(&o), 0, "{}", stderr(&o));
    let refused = [
        (&f.artifact, &["--backend", "cuda"][..], "K17, K18"),
        (&f.artifact, &["--backend", "shadow"], "K17, K18"),
        (&f.artifact, &["--router-min-k", "4"], "router pruning"),
        (&int4, &[], "recipes fp8 and nvfp4"),
    ];
    for (artifact, extra, why) in refused {
        let o = go(artifact, extra);
        assert_eq!(code(&o), 4, "{extra:?}: {}", stderr(&o));
        assert!(stderr(&o).contains(why), "{extra:?}: {}", stderr(&o));
    }
}

/// `export-taps` writes shards that the trainer's reader takes, and the teacher in them is the model that `run` asks:
/// what a row predicts first is the token that the model writes behind it.
#[test]
fn export_taps_writes_shards_of_what_the_model_predicts() {
    let dir = tempfile::tempdir().unwrap();
    let model = three_tap_artifact(dir.path());
    let input = dir.path().join("input.jsonl");
    let export = |lines: &str, out: &Path, extra: &[&str]| {
        std::fs::write(&input, lines).unwrap();
        let flags = ["export-taps", "--model", s(&model), "--input", s(&input), "--output", s(out), "--taps", "0,1,2", "--top-k", "8", "--max-context", "256"];
        run(&[&flags[..], extra].concat())
    };
    let read = |out: &Path, shard: usize| {
        let mut reader = TapShardReader::open(out.join(format!("shard_{shard:06}.spk3taps"))).unwrap();
        let sequences: Vec<TapSequence> = std::iter::from_fn(|| reader.read_sequence().unwrap()).collect();
        (*reader.header(), sequences)
    };

    // A text is tokenised as `run --raw` does it.
    let first = dir.path().join("first");
    let o = export("{\"text\":\"The quick brown fox\"}\n", &first, &[]);
    assert_eq!(code(&o), 0, "{}", stderr(&o));
    let prompt = read(&first, 0).1.remove(0).token_ids;
    let n = prompt.len();
    assert_eq!(stdout(&o), format!("shard_000000.spk3taps  1 sequences  {n} tokens\n1 shards  1 sequences  {n} tokens  in {}\n", first.display()));
    let o = run(&["run", s(&model), "--mtp-k", "0", "--raw", "-p", "The quick brown fox", "--temperature", "0", "--max-tokens", "12", "--json"]);
    assert_eq!(code(&o), 0, "{}", stderr(&o));
    let answer: Vec<u32> =
        serde_json::from_slice::<Value>(&o.stdout).unwrap()["token_ids"].as_array().unwrap().iter().map(|id| id.as_u64().unwrap() as u32).collect();
    assert_eq!(answer.len(), 12);

    // The prompt with all of the answer but its last token, and a sequence of one token in a shard of its own.
    let text = [&prompt[..], &answer[..11]].concat();
    let out = dir.path().join("taps");
    let lines = format!("{}\n\n{}\n", serde_json::json!({"token_ids": text}), serde_json::json!({"tokens": [prompt[0]]}));
    let o = export(&lines, &out, &["--shard-tokens", &text.len().to_string(), "--logit-dtype", "f16"]);
    assert_eq!(code(&o), 0, "{}", stderr(&o));
    assert_eq!(stdout(&o).lines().count(), 3, "{}", stdout(&o));
    let (header, sequences) = read(&out, 0);
    let config = header.config;
    assert_eq!((config.layers, config.hidden_size as usize, config.vocab_size as usize, config.top_k), ([0, 1, 2], fixture::D, fixture::VOCAB, 8));
    assert_eq!((config.unit_rms, config.logit_dtype, header.num_sequences, header.total_tokens), (true, LogitDtype::F16, 1, text.len() as u64));
    let [whole] = &sequences[..] else { panic!("one sequence, not {}", sequences.len()) };
    assert_eq!(whole.token_ids, text);
    assert_eq!((whole.taps.len(), whole.top_k_ids.len(), whole.top_k_logits.len()), (text.len() * 3 * fixture::D, text.len() * 8, text.len() * 8));
    for (i, &token) in answer.iter().enumerate() {
        assert_eq!(whole.top_k_ids[(n - 1 + i) * 8], token, "the token behind row {}", n - 1 + i);
    }
    let (header, sequences) = read(&out, 1);
    assert_eq!((header.num_sequences, header.total_tokens, &sequences[0].token_ids[..]), (1, 1, &prompt[..1]));
    assert_eq!(sequences[0].taps[..], whole.taps[..3 * fixture::D], "a sequence is read from its first row, whatever was read before");
    assert_eq!(std::fs::read_dir(&out).unwrap().count(), 2);

    // No shard is replaced, and what cannot be is said before anything is made.
    let o = export(&lines, &out, &[]);
    assert!(code(&o) == 6 && stderr(&o).contains("shard_000000.spk3taps already exists"), "{}", stderr(&o));
    let none = dir.path().join("none");
    let o = export(&lines, &none, &["--taps", "0,1,3"]);
    assert!(code(&o) == 2 && stderr(&o).contains("--taps"), "{}", stderr(&o));
    let o = export("{\"token_ids\":[1,2,100000]}\n", &none, &[]);
    assert!(code(&o) == 2 && stderr(&o).contains("--input line 1: token ID 100000 outside vocabulary"), "{}", stderr(&o));
    if !sparkplug_cuda::compiled_with_cuda() {
        let o = export(&lines, &none, &["--backend", "cuda"]);
        assert!(code(&o) == 4 && stderr(&o).contains("CUDA"), "{}", stderr(&o));
    }
    assert!(!none.exists());
}
