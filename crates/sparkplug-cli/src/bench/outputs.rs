//! What a run reads and writes besides its suites: its text on stdout, `--compare`, `--report`, `--report-md`
//! and `--trace-out`.
//!
//! A suite takes minutes and a soak half an hour. So what is wrong with one of these is said before the first
//! suite ([`check`]), and what goes wrong later costs the run its exit code and not its numbers ([`Results`]).
use std::fs::File;
use std::io::{BufReader, Error, Write};
use std::path::Path;

use serde_json::Value;

use super::name_of;
use super::report::{self, Run, Section};
use crate::cli::{BenchArgs, Suite};
use crate::fail::{Fail, Result, IO};
use crate::files::{same_file, spares, writable};

/// Refuses a command whose files cannot all be used, before anything is measured and with every one of them left
/// as it is. Returns the report of `--compare`: this run's may replace it.
pub fn check(a: &BenchArgs) -> Result<Option<Value>> {
    if matches!(a.suite, Suite::Kernels | Suite::Parity | Suite::Residency) && (a.report_md.is_some() || a.compare.is_some()) {
        let suite = name_of(&a.suite);
        return Err(Fail::usage(format!("--report-md and --compare do not go with --suite {suite}: it has a report of its own, in JSON (--report)")));
    }
    // Only an engine in this process writes a trace. Without one, SPARKPLUG_TRACE_OUT may still be set for a server.
    let traced = a.url.is_none() && !matches!(a.suite, Suite::ColdStart | Suite::Residency);
    let trace = a.engine.trace_out.as_deref().filter(|_| traced);
    let read = given([
        ("the artifact", a.artifact.as_deref()),
        ("--prompt-file", a.prompt_file.as_deref()),
        ("--step-costs", a.engine.drafts.step_costs_file()),
        ("--compare", a.compare.as_deref()),
    ]);
    let written = given([("--trace-out", trace), ("--report", a.report.as_deref()), ("--report-md", a.report_md.as_deref())]);
    for (i, &(flag, path)) in written.iter().enumerate() {
        // A saved report has been read by the time this run's replaces it.
        let others = read.iter().chain(&written[..i]).filter(|(other, _)| (*other, flag) != ("--compare", "--report"));
        spares(path, others.copied()).map_err(|f| f.of(flag))?;
    }
    let saved = a.compare.as_deref().map(saved_report).transpose()?;
    for (flag, path) in written {
        writable(path).map_err(|e| Fail::new(IO, format!("{flag} {}: {e}", path.display())))?;
    }
    Ok(saved)
}

/// Those of these files that the command names.
fn given<'a, const N: usize>(files: [(&'static str, Option<&'a Path>); N]) -> Vec<(&'static str, &'a Path)> {
    files.into_iter().filter_map(|(flag, path)| Some((flag, path?))).collect()
}

/// The report of `--compare`. Every one names its suite, back to those of M1 that name no schema.
fn saved_report(path: &Path) -> Result<Value> {
    let unread = |e: Error| Fail::new(IO, format!("--compare {}: {e}", path.display()));
    let other = |why: &str| Fail::usage(format!("--compare {}: not a bench report: {why}", path.display()));
    let file = File::open(path).map_err(unread)?;
    let report: Value = serde_json::from_reader(BufReader::new(file)).map_err(|e| if e.is_io() { unread(e.into()) } else { other(&e.to_string()) })?;
    if !report["suite"].is_string() {
        return Err(other("it names no suite"));
    }
    Ok(report)
}

/// What a run has measured so far: each section is printed as its suite ends, and kept for the reports.
pub struct Results<'a> {
    /// Where the text goes, until it cannot.
    text: Option<&'a mut dyn Write>,
    /// Whether anything but the text comes of the run: a report, or the verdict of `--gate`.
    more: bool,
    pub sections: Vec<Section>,
    /// What could not be written.
    pub lost: Vec<Fail>,
}

impl<'a> Results<'a> {
    pub fn new(a: &BenchArgs, text: &'a mut dyn Write) -> Results<'a> {
        Results { text: Some(text), more: a.report.is_some() || a.report_md.is_some() || a.gate, sections: vec![], lost: vec![] }
    }

    /// Prints a section and keeps it.
    pub fn add(&mut self, mut s: Section) -> Result<()> {
        self.lost.extend(s.lost.take());
        let text = s.text();
        self.sections.push(s);
        self.print(&text)
    }

    /// Prints `text` and an empty line. Fails only if nobody would learn anything from the rest of the run.
    pub fn print(&mut self, text: &str) -> Result<()> {
        let Some(out) = &mut self.text else { return Ok(()) };
        let Err(e) = writeln!(out, "{text}").and_then(|()| out.flush()) else { return Ok(()) };
        let f = Fail::new(IO, format!("stdout: {e}"));
        if !self.more {
            return Err(f);
        }
        self.text = None;
        self.lost.push(f);
        Ok(())
    }

    /// Holds the run against the `saved` report and writes its own, each whether or not the other can be. Returns
    /// those that were written. A run that measured nothing leaves the files as they are, and one that ended early
    /// the report it was held against.
    pub fn report(&mut self, a: &BenchArgs, run: &Run, saved: Option<&Value>) -> Vec<String> {
        if self.sections.is_empty() {
            return vec![];
        }
        let mut json = report::build(run, &self.sections);
        let comparison = a.compare.as_ref().zip(saved).map(|(path, saved)| report::compare(saved, &json, &path.display().to_string()));
        if let Some(c) = &comparison {
            json["compare"] = c.json.clone();
            let printed = self.print(&c.text());
            self.lost.extend(printed.err());
        }
        let markdown = report::markdown(&json, &self.sections, comparison.as_ref());
        let mut written = vec![];
        for (flag, path, text) in [("--report", &a.report, format!("{json:#}")), ("--report-md", &a.report_md, markdown)] {
            let Some(path) = path else { continue };
            let baseline = run.incomplete.is_some() && a.compare.as_ref().is_some_and(|saved| same_file(saved, path));
            let replaced =
                if baseline { Err(Error::other("this is also --compare, and a run that ended early does not replace it")) } else { std::fs::write(path, text) };
            match replaced {
                Ok(()) => written.push(path.display().to_string()),
                Err(e) => self.lost.push(Fail::new(IO, format!("{flag} {}: {e}", path.display()))),
            }
        }
        written
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bench::report::Started;
    use crate::cli::{Cli, Command};
    use crate::fail::USAGE;
    use crate::wire::drafter::tests::step_sim;
    use clap::Parser;
    use serde_json::json;

    fn args(argv: &[&str]) -> BenchArgs {
        match Cli::parse_from(["sparkplug", "bench"].iter().chain(argv)).command {
            Command::Bench(a) => a,
            other => panic!("{other:?}"),
        }
    }

    /// A folder with a model, a prompt, a saved report and a file with no JSON in it.
    fn folder() -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        for (name, text) in [("m.splug", "weights"), ("p.txt", "a prompt"), ("saved.json", r#"{"suite": "decode"}"#), ("junk.json", "not json")] {
            std::fs::write(dir.path().join(name), text).unwrap();
        }
        dir
    }

    /// What [`check`] makes of `suite` with `flags`; an argument that starts with `@` is a file in `dir`.
    fn checked(dir: &Path, suite: &str, flags: &[&str]) -> std::result::Result<Option<Value>, (u8, String)> {
        let own = |arg: &&str| arg.strip_prefix('@').map_or(arg.to_string(), |name| dir.join(name).display().to_string());
        let argv: Vec<String> = ["@m.splug", "--suite", suite].iter().chain(flags).map(own).collect();
        let found = check(&args(&argv.iter().map(String::as_str).collect::<Vec<_>>()));
        found.map_err(|f| (f.code, f.message.replace(&format!("{}/", dir.display()), "@")))
    }

    #[test]
    fn a_file_that_cannot_be_used_is_refused_and_none_is_touched() {
        let dir = folder();
        std::fs::write(dir.path().join("costs.json"), step_sim().to_string()).unwrap();
        let refused = |flags: &[&str]| checked(dir.path(), "decode", flags).unwrap_err();
        assert_eq!(refused(&["--report", "@no/r.json"]), (IO, "--report @no/r.json: No such file or directory (os error 2)".into()));
        assert_eq!(refused(&["--report-md", "@m.splug/r.md"]), (IO, "--report-md @m.splug/r.md: Not a directory (os error 20)".into()));
        assert_eq!(refused(&["--trace-out", "/"]), (IO, "--trace-out /: Is a directory (os error 21)".into()));
        // Two results in one file, or a result over what the run reads.
        let over = |flag: &str, file: &str, other: &str| (USAGE, format!("{flag} {file}: this is also {other}, and would overwrite it"));
        assert_eq!(refused(&["--report", "@r", "--report-md", "@r"]), over("--report-md", "@r", "--report"));
        assert_eq!(refused(&["--report", "@r", "--trace-out", "@r"]), over("--report", "@r", "--trace-out"));
        assert_eq!(refused(&["--report", "@m.splug"]), over("--report", "@m.splug", "the artifact"));
        assert_eq!(refused(&["--trace-out", "@m.splug"]), over("--trace-out", "@m.splug", "the artifact"));
        assert_eq!(refused(&["--prompt-file", "@p.txt", "--report-md", "@p.txt"]), over("--report-md", "@p.txt", "--prompt-file"));
        assert_eq!(refused(&["--step-costs", "@costs.json", "--report", "@costs.json"]), over("--report", "@costs.json", "--step-costs"));
        assert_eq!(refused(&["--compare", "@saved.json", "--report-md", "@saved.json"]), over("--report-md", "@saved.json", "--compare"));
        // All that could be used are as they were, and the new ones are not there.
        let all = ["--compare", "@saved.json", "--report", "@saved.json", "--report-md", "@new.md", "--trace-out", "@new.jsonl"];
        assert_eq!(checked(dir.path(), "all", &all), Ok(Some(json!({"suite": "decode"}))));
        assert_eq!(checked(dir.path(), "decode", &["--report", "/dev/null", "--report-md", "/dev/null"]), Ok(None), "nothing is kept there");
        let mut names: Vec<_> = std::fs::read_dir(dir.path()).unwrap().map(|e| e.unwrap().file_name().into_string().unwrap()).collect();
        names.sort();
        assert_eq!(names, ["costs.json", "junk.json", "m.splug", "p.txt", "saved.json"]);
        assert_eq!(std::fs::read_to_string(dir.path().join("m.splug")).unwrap(), "weights");
    }

    #[test]
    fn a_report_to_compare_with_has_to_be_one() {
        let dir = folder();
        std::fs::write(dir.path().join("empty.json"), "{}").unwrap();
        let refused = |file: &str| checked(dir.path(), "decode", &["--compare", file]).unwrap_err();
        assert_eq!(refused("@missing.json"), (IO, "--compare @missing.json: No such file or directory (os error 2)".into()));
        assert_eq!(refused("/"), (IO, "--compare /: Is a directory (os error 21)".into()));
        assert_eq!(refused("@junk.json"), (USAGE, "--compare @junk.json: not a bench report: expected ident at line 1 column 2".into()));
        assert_eq!(refused("@empty.json"), (USAGE, "--compare @empty.json: not a bench report: it names no suite".into()));
    }

    #[test]
    fn a_suite_of_the_device_takes_only_what_it_writes() {
        let dir = folder();
        for suite in ["kernels", "parity", "residency"] {
            for flags in [["--report-md", "@r.md"], ["--compare", "@saved.json"]] {
                let (code, says) = checked(dir.path(), suite, &flags).unwrap_err();
                assert!(code == USAGE && says.starts_with(&format!("--report-md and --compare do not go with --suite {suite}")), "{says}");
            }
            assert_eq!(checked(dir.path(), suite, &["--report", "@r.json"]), Ok(None));
            assert_eq!(checked(dir.path(), suite, &["--report", "@no/r.json"]).unwrap_err().0, IO);
        }
    }

    #[test]
    fn a_trace_that_no_suite_writes_is_not_looked_at() {
        let dir = folder();
        for (suite, flags, looked_at) in [("decode", &[][..], true), ("all", &[], true), ("cold-start", &[], false), ("soak", &["--url", "http://x:1"], false)]
        {
            let found = checked(dir.path(), suite, &[flags, &["--trace-out", "@no/t.jsonl"]].concat());
            assert_eq!(found.is_err(), looked_at, "{suite} {flags:?}: {found:?}");
        }
    }

    /// A stdout that takes `room` more writes.
    struct Full {
        room: usize,
    }

    impl Write for Full {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            self.room = self.room.checked_sub(1).ok_or(std::io::Error::from_raw_os_error(libc::ENOSPC))?;
            Ok(bytes.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    fn section(name: &str) -> Section {
        Section { name: name.into(), headline: format!("suite {name}"), ..Section::default() }
    }

    fn said(lost: &[Fail]) -> Vec<(u8, &str)> {
        lost.iter().map(|f| (f.code, f.message.as_str())).collect()
    }

    const NO_ROOM: &str = "stdout: No space left on device (os error 28)";

    #[test]
    fn a_section_is_printed_at_once_and_a_lost_trace_does_not_take_it_along() {
        let mut text = vec![];
        let mut results = Results::new(&args(&["m.splug", "--suite", "all"]), &mut text);
        results.add(Section { lost: Some(Fail::new(IO, "--trace-out: no room")), ..section("decode") }).unwrap();
        results.add(section("soak")).unwrap();
        assert_eq!((said(&results.lost), results.sections.len()), (vec![(IO, "--trace-out: no room")], 2));
        assert_eq!(String::from_utf8(text).unwrap(), "suite decode\n\nsuite soak\n\n");
    }

    #[test]
    fn without_a_stdout_a_run_goes_on_only_if_something_else_comes_of_it() {
        for flags in [&["--report", "r.json"][..], &["--report-md", "r.md"], &["--gate"]] {
            let mut full = Full { room: 0 };
            let mut results = Results::new(&args(&[&["m.splug", "--suite", "all"], flags].concat()), &mut full);
            results.add(section("decode")).unwrap();
            results.add(section("soak")).unwrap();
            assert_eq!((said(&results.lost), results.sections.len()), (vec![(IO, NO_ROOM)], 2), "said once: {flags:?}");
        }
        let mut full = Full { room: 0 };
        let mut results = Results::new(&args(&["m.splug", "--suite", "all"]), &mut full);
        let e = results.add(section("decode")).unwrap_err();
        assert_eq!((e.code, e.message.as_str(), results.lost.len()), (IO, NO_ROOM, 0));
    }

    #[test]
    fn only_a_whole_run_replaces_the_report_it_is_held_against() {
        let dir = folder();
        let (saved, md) = (dir.path().join("saved.json"), dir.path().join("r.md"));
        let (file, md) = (saved.display().to_string(), md.display().to_string());
        let a = args(&["m.splug", "--suite", "all", "--compare", &file, "--report", &file, "--report-md", &md]);
        let why = Fail::new(9, "soak: the device is gone");
        let report = |incomplete: Option<&Fail>| {
            let mut text = vec![];
            let mut results = Results::new(&a, &mut text);
            results.add(section("decode")).unwrap();
            let run = Run { suite: "all", config: json!({}), stamp: Started::now().stamp(), incomplete };
            let written = results.report(&a, &run, Some(&json!({"suite": "decode"})));
            let lost: Vec<String> = results.lost.iter().map(|f| f.message.clone()).collect();
            assert!(String::from_utf8(text).unwrap().contains(&format!("against {file}")), "held against it either way");
            (written, lost, std::fs::read_to_string(&saved).unwrap())
        };
        let kept = format!("--report {file}: this is also --compare, and a run that ended early does not replace it");
        assert_eq!(report(Some(&why)), (vec![md.clone()], vec![kept], r#"{"suite": "decode"}"#.into()));
        let (written, lost, now) = report(None);
        assert_eq!((written, lost), (vec![file.clone(), md.clone()], vec![]));
        assert_eq!(serde_json::from_str::<Value>(&now).unwrap()["suite"], "all");
    }

    #[test]
    fn each_report_is_written_whatever_becomes_of_the_other() {
        let dir = tempfile::tempdir().unwrap();
        let at = |name: &str| dir.path().join(name).display().to_string();
        let run = || Run { suite: "decode", config: json!({}), stamp: Started::now().stamp(), incomplete: None };
        let written = |json: &str, md: &str| {
            let a = args(&["m.splug", "--suite", "decode", "--report", json, "--report-md", md]);
            let mut text = std::io::sink();
            let mut results = Results::new(&a, &mut text);
            assert!(results.report(&a, &run(), None).is_empty() && !Path::new(md).exists(), "nothing was measured, and nothing is written");
            results.add(section("decode")).unwrap();
            let written = results.report(&a, &run(), None);
            (written, results.lost.iter().map(|f| f.message.clone()).collect::<Vec<_>>())
        };
        let no = at("no/such/folder");
        assert_eq!(written(&no, &at("r.md")), (vec![at("r.md")], vec![format!("--report {no}: No such file or directory (os error 2)")]));
        assert_eq!(written(&at("r.json"), &no), (vec![at("r.json")], vec![format!("--report-md {no}: No such file or directory (os error 2)")]));
        let r: Value = serde_json::from_str(&std::fs::read_to_string(at("r.json")).unwrap()).unwrap();
        assert_eq!((r["suite"].as_str(), r["headline"].as_str()), (Some("decode"), Some("suite decode")));
        assert!(std::fs::read_to_string(at("r.md")).unwrap().contains("## Suite `decode`"));
    }
}
