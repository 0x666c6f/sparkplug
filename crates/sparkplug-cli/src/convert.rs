//! `sparkplug convert` (API_AND_CLI.md §5, WEIGHT_FORMAT.md §8).
use sparkplug_core::ids::RecipeId;
use sparkplug_format::convert::inspect::{inspect_json, inspect_text};
use sparkplug_format::convert::stage;
use sparkplug_format::{dry_run, verify, ConvertOptions, FormatError, VerifySources};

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
        return Ok(OK);
    }
    let ckpt = a.from_safetensors.clone().ok_or_else(|| Fail::usage("convert needs --from-safetensors DIR (or --verify / --inspect FILE)"))?;
    let out = a.output.clone().ok_or_else(|| Fail::usage("convert needs -o/--output FILE.splug"))?;
    if out.extension().and_then(|e| e.to_str()) != Some("splug") {
        return Err(Fail::usage(format!("output {} must end in .splug", out.display())));
    }
    let recipe = match a.recipe.as_str() {
        "auto" => sparkplug_format::convert::default_recipe(&ckpt)?,
        name => {
            RecipeId::from_name(name).ok_or_else(|| Fail::usage(format!("unknown recipe {name:?} (auto, w25-int4-mxfp8, mxfp4, int4, fp8 or int4-fp8)")))?
        }
    };
    let mut o = ConvertOptions::new(&ckpt, &out);
    o.w25 = a.w25.clone();
    o.shortlist = a.shortlist.clone();
    o.shortlist_rows = a.shortlist_rows;
    o.recipe = recipe;
    o.threads = a.threads;
    o.reproducible = a.reproducible;
    o.q2_screen = !a.no_q2_screen;
    o.force = a.force;
    if a.dry_run {
        let plan = dry_run(&o)?;
        if a.json {
            println!("{}", serde_json::to_string_pretty(&plan.to_json()).unwrap());
        } else {
            print!("{}", plan.render());
        }
        return Ok(OK);
    }
    // The artifact verifies under a temporary name and only then takes the output's, so a failure of
    // either pass leaves the output as it was. Verification runs as its own step for its exit code, 8.
    o.verify = !a.no_verify;
    let mut staged = stage(&o)?;
    if o.verify {
        staged.verify().map_err(verification)?;
    }
    let r = staged.publish()?;
    println!("wrote {} ({} bytes, {} tensors, {} lossless)", r.output.display(), r.file_bytes, r.tensors, r.lossless_tensors);
    println!("payload_blake3 {}", sparkplug_format::checksum::hex(&r.payload_blake3));
    if let Some(v) = &r.verify {
        println!("verified: {} tensors, {} sections, {} tensors re-derived from sources", v.tensors, v.sections, v.sampled_tensors);
    }
    Ok(OK)
}
