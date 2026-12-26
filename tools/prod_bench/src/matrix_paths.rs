//! Read-only identity checks for the four file roles in a matrix run.
use std::fs;
use std::io::{self, ErrorKind};
#[cfg(unix)]
use std::os::unix::fs::MetadataExt;
use std::path::{Component, Path, PathBuf};

use super::{failure, usage, MatrixArgs, Result};

struct Destination {
    path: PathBuf,
    #[cfg(unix)]
    inode: Option<(u64, u64)>,
}

impl Destination {
    fn of(path: &Path) -> io::Result<Self> {
        let path = resolve(&std::path::absolute(path)?, 0)?;
        // As in sparkplug bench, two existing names can identify one file by device and inode.
        #[cfg(unix)]
        let inode = match fs::metadata(&path) {
            Ok(meta) => Some((meta.dev(), meta.ino())),
            Err(e) if e.kind() == ErrorKind::NotFound => None,
            Err(e) => return Err(e),
        };
        Ok(Self {
            path,
            #[cfg(unix)]
            inode,
        })
    }

    fn same_as(&self, other: &Self) -> bool {
        #[cfg(unix)]
        if self.inode.is_some() && self.inode == other.inode {
            return true;
        }
        self.path == other.path
    }
}

/// Resolve existing ancestors before comparing names of future files. In particular, do not
/// fold a `..` across a symlink, and follow a dangling link to the name that a write would create.
fn resolve(path: &Path, followed: u8) -> io::Result<PathBuf> {
    let missing = match path.canonicalize() {
        Ok(path) => return Ok(path),
        Err(e) if e.kind() == ErrorKind::NotFound => e,
        Err(e) => return Err(e),
    };
    let parent = resolve(path.parent().ok_or(missing)?, followed)?;
    if path.components().next_back() == Some(Component::ParentDir) {
        return Ok(parent.parent().unwrap_or(&parent).to_path_buf());
    }
    let name = path.file_name().ok_or_else(|| io::Error::other("no file name"))?;
    let path = parent.join(name);
    match fs::symlink_metadata(&path) {
        Ok(meta) if meta.is_symlink() => {
            if followed == 40 {
                return Err(io::Error::other("too many symbolic links"));
            }
            resolve(&parent.join(fs::read_link(path)?), followed + 1)
        }
        Ok(_) => Ok(path),
        Err(e) if e.kind() == ErrorKind::NotFound => Ok(path),
        Err(e) => Err(e),
    }
}

pub(super) fn check(a: &MatrixArgs) -> Result<()> {
    let files: Vec<_> = [("--reference", &a.reference), ("--write-reference", &a.write_reference), ("--out", &a.out), ("--out-md", &a.out_md)]
        .into_iter()
        .filter_map(|(role, path)| Some((role, path.as_deref()?)))
        .collect();
    if files.len() < 2 || (a.out.is_none() && a.out_md.is_none()) {
        return Ok(());
    }
    let mut resolved: Vec<(&str, Destination)> = Vec::new();
    for (role, path) in files {
        let dest = Destination::of(path).map_err(|e| {
            let message = format!("{role} {}: {e}", path.display());
            if role == "--reference" {
                usage(message)
            } else {
                failure(message)
            }
        })?;
        // The reference is read before a valid --write-reference can replace it.
        if let Some((other, _)) = resolved.iter().find(|(_, prior)| matches!(role, "--out" | "--out-md") && dest.same_as(prior)) {
            return Err(usage(format!("{role} {}: same file as {other}", path.display())));
        }
        resolved.push((role, dest));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use clap::Parser;
    use prod_bench::{matrix, prompts, report};
    use serde_json::{json, Value};

    use super::{check, fs};
    use crate::{emit_matrix, Cli, Command, Diff, Fail, MatrixArgs, GATE_FAILED, NOT_JUDGED};

    #[test]
    fn matrix_output_keeps_diagnostics_and_only_refreshes_a_valid_reference() {
        let dir = tempfile::tempdir().unwrap();
        let reference = dir.path().join("reference.json");
        let kept = dir.path().join("kept.json");
        let raw = dir.path().join("run.json");
        let md = dir.path().join("run.md");
        let old = r#"{"tool":"prod-bench","kind":"decode","config":{"prompts":"suite"},"results":{"settings":[]}}"#;
        fs::write(&reference, old).unwrap();
        fs::write(&kept, old).unwrap();
        let cli = Cli::try_parse_from(["prod-bench", "matrix", "--url", "https://offline.invalid", "--api-key", "fixture"]).unwrap();
        let Command::Matrix(mut a) = cli.command else { panic!("expected matrix") };
        a.reference = Some(reference.clone());
        a.write_reference = Some(kept.clone());
        a.out = Some(raw.clone());
        a.out_md = Some(md.clone());
        let saved = matrix::load(&reference).unwrap();
        let kept_run = json!({
            "tool": "prod-bench", "kind": "decode", "label": "synthetic",
            "target": {"server": "sparkplug", "x_sparkplug": {
                "arch": report::GATE_ARCH, "recipe": report::GATE_RECIPE, "max_concurrency": 16
            }},
            "config": {"prompts": "suite", "warmup_passes": 1, "max_tokens": report::GATE_MAX_TOKENS,
                       "seeds": report::GATE_SEEDS, "ignore_eos": true},
            "results": {"settings": [{
                "key": "c2_t0_suite_k2", "concurrency": 2, "temperature": 0.0, "k": 2,
                "prompts_blake3_16": &prompts::SUITE_BLAKE3_16[..2],
                "summary": {
                    "warm_passes": report::GATE_WARM_PASSES,
                    "conformance": {"ok": true, "usage_reported": true, "prompt_tokens_ok": true},
                    "modes": ["speculative"], "as_solo": {"streams": 12, "differing": 0}
                }
            }]}
        });
        let mut bad = kept_run.clone();
        bad["results"]["settings"][0]["summary"]["as_solo"]["differing"] = json!(1);
        assert_eq!(matrix::reference_of(&bad).unwrap_err(), "not every stream matched its prompt alone");
        let mut diff = Diff {
            json: json!({}),
            markdown: String::new(),
            summary: String::new(),
            worse: 0,
            not_compared: 1,
            compared: 0,
            slower: vec![],
            after_only: vec![],
        };
        let emit = |args: &MatrixArgs, run: &Value, diff: &Diff| {
            check(args).unwrap_or_else(|Fail(_, why)| panic!("{why}"));
            emit_matrix(args, &saved, run, diff).unwrap_or_else(|Fail(_, why)| panic!("{why}"))
        };
        assert_eq!(emit(&a, &bad, &diff), NOT_JUDGED);
        assert_eq!(fs::read_to_string(&reference).unwrap(), old);
        assert_eq!(fs::read_to_string(&kept).unwrap(), old);
        assert_eq!(serde_json::from_slice::<Value>(&fs::read(&raw).unwrap()).unwrap(), bad);
        assert!(fs::read_to_string(&md).unwrap().starts_with("# prod-bench matrix"));

        a.write_reference = Some(reference.clone());
        diff.worse = 1;
        let expected = matrix::reference_of(&kept_run).unwrap();
        assert_eq!(emit(&a, &kept_run, &diff), GATE_FAILED);
        assert_eq!(matrix::load(&reference).unwrap(), expected);
        assert_eq!(fs::read_to_string(&kept).unwrap(), old);
    }
}
