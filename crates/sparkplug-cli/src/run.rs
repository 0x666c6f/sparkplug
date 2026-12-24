//! `sparkplug run` (API_AND_CLI.md §3): one-shot generation through the engine, and what the chat of
//! `run -i` shares with it.
use std::fmt;
use std::io::{IsTerminal, Read};
use std::path::PathBuf;
use std::time::{Duration, Instant};

use serde_json::{json, Value};
use sparkplug_core::engine::{Event, FinishReason, GenerateRequest, Timings, Usage};
use sparkplug_core::ids::TokenId;
use sparkplug_core::picture::PictureSpec;
use sparkplug_core::tokenizer::{StreamDecoder, Tokenizer};
use sparkplug_core::{EngineError, SamplingParams};
use sparkplug_server::template::{read_picture, PicturePart};

use crate::chat_format::specials;
use crate::cli::{ReasoningEffort, RunArgs};
use crate::export_taps::{compared, Parity};
use crate::fail::{message_of, print, say, Fail, Result, DEVICE_FAULT, IO, OK};
use crate::model::{self, next_event, Loaded, PoolArgs};
use crate::serve::forget_what_is_in_doubt;

/// `--ssd-cache`: how long the end of a run may take to save its prefix.
const SAVE_GRACE: Duration = Duration::from_secs(30);

/// The end of a run and of a chat, whatever `came` of it: the flight record gets its last lines and, with
/// `--ssd-cache`, the next one resumes from what this one leaves on the drive. Of two failures the first one counts.
pub fn end(m: Loaded, a: &RunArgs, came: Result<()>) -> Result<u8> {
    let parity = compared(&m.parity);
    end_as(m, a, came, parity)
}

/// [`end`], with what `--backend shadow` has compared. That backend counts a comparison that is out of tolerance and
/// goes on with the device's result: the answer is printed, and a run that does not look here ends with 0. So the table
/// and the verdict go to stderr whatever came of the run, and one whose kernels disagree with the reference, or run on
/// the reference alone, is a device fault. Nothing of it is saved for the next run.
fn end_as(mut m: Loaded, a: &RunArgs, came: Result<()>, parity: Option<Parity>) -> Result<u8> {
    let traced = m.finish_trace();
    if let Some(parity) = &parity {
        parity.say();
    }
    let verdict = parity.map_or(Ok(()), |parity| parity.verdict("this is no answer of the device alone"));
    if verdict.is_err() {
        // The engine has not waited for the end to save it.
        forget_what_is_in_doubt(&m, m.ssd_since);
    }
    came.and(verdict)?;
    let saved = match a.engine.ssd_cache.dir {
        Some(_) => m.engine.drain(SAVE_GRACE).map_err(|e| Fail::new(DEVICE_FAULT, format!("--ssd-cache: {}", message_of(&e)))),
        None => Ok(()),
    };
    traced.and(saved).map(|()| OK)
}

/// `--reasoning-effort` as the template takes it: `none` leaves the settings block out.
pub fn effort(a: &RunArgs) -> Option<&'static str> {
    (a.reasoning_effort != ReasoningEffort::None).then(|| a.reasoning_effort.name())
}

/// The sampling flags, for the `nth` answer of a chat: each draws numbers of its own.
pub fn sampling(a: &RunArgs, nth: u64) -> SamplingParams {
    let clock = || std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos() as u64).unwrap_or(0);
    let seed = a.seed.unwrap_or_else(clock).wrapping_add(nth);
    SamplingParams { temperature: a.temperature, top_p: a.top_p, top_k: a.top_k, min_p: a.min_p, seed, ..SamplingParams::greedy() }
}

fn name(reason: FinishReason) -> &'static str {
    match reason {
        FinishReason::Stop => "stop",
        FinishReason::Length => "length",
        FinishReason::Cancelled => "cancelled",
    }
}

/// The line of `--stats`.
pub struct Stats<'a> {
    /// The runtime profile the engine resolved to (ADR-011).
    pub profile: &'static str,
    pub reason: FinishReason,
    pub usage: Usage,
    pub timings: &'a Timings,
    /// From the submission to the first token, if there was one, and to the end.
    pub ttft: Option<Duration>,
    pub elapsed: Duration,
}

impl fmt::Display for Stats<'_> {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        let (u, tm) = (&self.usage, self.timings);
        let ttft = self.ttft.unwrap_or(self.elapsed);
        let decode = self.elapsed.saturating_sub(ttft).as_secs_f64();
        let tps = if decode > 0.0 { u.completion_tokens.saturating_sub(1) as f64 / decode } else { 0.0 };
        write!(
            f,
            "profile {}, mode {}, ttft {:.3} s, decode {:.1} tok/s, mean_a {:.2}, itl p50/p99 {:.2}/{:.2} ms, {} prompt tokens ({} cached), {} generated, finish {}",
            self.profile,
            tm.mode.name(),
            ttft.as_secs_f64(),
            tps,
            tm.mean_a,
            tm.itl.p50 as f64 / 1e3,
            tm.itl.p99 as f64 / 1e3,
            u.prompt_tokens,
            u.cached_tokens,
            u.completion_tokens,
            name(self.reason)
        )
    }
}

/// What a generation that the engine has given up ends a command with.
pub fn failed(e: &EngineError) -> Fail {
    Fail::new(DEVICE_FAULT, format!("generation failed: {}", message_of(e)))
}

/// An answer that has come to its end.
#[derive(Debug)]
struct Answer {
    text: String,
    ids: Vec<TokenId>,
    reason: FinishReason,
    usage: Usage,
    timings: Timings,
    /// From the submission to the first token, if there was one, and to the end.
    ttft: Option<Duration>,
    elapsed: Duration,
}

impl Answer {
    /// Follows an answer to its end: `next` is what the engine says next of it, and `show` gets the text as it comes.
    /// Nobody reads on where that cannot be shown.
    fn follow(
        submitted: Instant,
        mut next: impl FnMut() -> Option<Event>,
        mut decoder: Box<dyn StreamDecoder>,
        mut show: impl FnMut(&str) -> Result<()>,
    ) -> Result<Answer> {
        let (mut text, mut ids, mut ttft) = (String::new(), vec![], None);
        let mut put = |more: String| {
            text += &more;
            show(&more)
        };
        let (reason, usage, timings) = loop {
            match next_event(next()) {
                Event::Started { .. } => {}
                Event::Tokens { ids: new, .. } => {
                    ttft.get_or_insert_with(|| submitted.elapsed());
                    for id in new {
                        ids.push(id);
                        put(decoder.push(id))?;
                    }
                }
                Event::Finished { reason, usage, timings } => break (reason, usage, timings),
                Event::Failed(e) => return Err(failed(&e)),
            }
        };
        put(decoder.finish())?;
        Ok(Answer { text, ids, reason, usage, timings, ttft, elapsed: submitted.elapsed() })
    }

    /// The object of `--json`.
    fn to_json(&self, profile: &str) -> Value {
        let (u, tm) = (&self.usage, &self.timings);
        json!({
            "text": self.text, "reasoning": null, "tool_calls": [], "token_ids": self.ids, "finish_reason": name(self.reason),
            "usage": {"prompt_tokens": u.prompt_tokens, "completion_tokens": u.completion_tokens, "cached_tokens": u.cached_tokens},
            "timings": {"ttft_s": self.ttft.map(|d| d.as_secs_f64()), "total_s": self.elapsed.as_secs_f64(), "mode": tm.mode.name(), "mean_a": tm.mean_a,
                        "runtime_profile": profile, "cache": tm.cache.name(),
                        "itl_us": {"p50": tm.itl.p50, "p95": tm.itl.p95, "p99": tm.itl.p99, "max": tm.itl.max}},
        })
    }
}

/// A text of the model for a terminal, which gets no control characters of it: what the model repeats from elsewhere is not
/// to move the cursor, or worse.
pub fn for_a_terminal(text: &str) -> String {
    text.chars().filter(|c| !c.is_control() || matches!(c, '\n' | '\t')).collect()
}

/// The files of `--image`.
fn pictures(a: &RunArgs, spec: &PictureSpec) -> Result<Vec<PicturePart>> {
    let read = |path: &PathBuf| {
        let file = std::fs::read(path).map_err(|e| Fail::new(IO, format!("{}: {e}", path.display())))?;
        read_picture(*spec, &file).map_err(|e| Fail::usage(format!("{}: {}", path.display(), e.message)))
    };
    a.image.iter().map(read).collect()
}

/// Has the model answer `text`, and prints the answer: as it comes, or with `--json` when it is whole.
fn answer(m: &Loaded, a: &RunArgs, text: &str) -> Result<()> {
    let t: &dyn Tokenizer = &m.tokenizer;
    let (prompt, pictures) = match &m.engine.info().pictures {
        _ if a.raw => (crate::chat::raw(t, text), vec![]),
        Some(spec) if !a.image.is_empty() => crate::chat::render_seen(t, a.system.as_deref(), text, effort(a), (pictures(a, spec)?, spec)),
        _ => (crate::chat::render(t, a.system.as_deref(), text, effort(a)), vec![]),
    };
    let stop_token_ids = specials(m.engine.info().eos, m.artifact(), t).ends.into_iter().collect();
    let req = GenerateRequest { pictures, sampling: sampling(a, 0), stop_token_ids, ..GenerateRequest::greedy(prompt, a.max_tokens.unwrap_or(512)) };
    let terminal = std::io::stdout().is_terminal();
    let show = |text: &str| match terminal {
        _ if a.json => Ok(()),
        true => print(for_a_terminal(text)),
        false => print(text),
    };
    let submitted = Instant::now();
    let mut g = m.engine.submit(req)?;
    let answer = Answer::follow(submitted, || g.next_blocking(), t.decode_stream(), show)?;
    let profile = m.engine.info().runtime_profile.resolved.name();
    print(if a.json { format!("{}\n", answer.to_json(profile)) } else { "\n".into() })?;
    if a.stats {
        let Answer { reason, usage, timings, ttft, elapsed, .. } = &answer;
        say(Stats { profile, reason: *reason, usage: *usage, timings, ttft: *ttft, elapsed: *elapsed });
    }
    Ok(())
}

/// `colour`: what `--color` comes to on stderr.
pub fn run(a: RunArgs, colour: bool) -> Result<u8> {
    // What can be known to be wrong is said now, and not when the model has been read.
    model::check_trace(&a.engine, [("the artifact", Some(a.artifact.as_path())), ("--prompt-file", a.prompt_file.as_deref())])
        .map_err(|f| f.of("--trace-out"))?;
    let given = match (&a.prompt, &a.prompt_file) {
        (Some(p), _) => Some(p.clone()),
        (None, Some(f)) => Some(std::fs::read_to_string(f).map_err(|e| Fail::new(IO, format!("{}: {e}", f.display())))?),
        (None, None) => None,
    };
    if !a.image.is_empty() && !a.engine.vision.vision {
        return Err(Fail::usage("--image needs --vision, and an artifact that has the image encoder"));
    }
    if a.interactive {
        return crate::interactive::run(&a, given, colour);
    }
    let text = match given {
        Some(text) => text,
        None => {
            let mut s = String::new();
            std::io::stdin().read_to_string(&mut s).map_err(|e| Fail::new(IO, format!("stdin: {e}")))?;
            s
        }
    };
    let m = model::open_ready(&a.artifact, &a.engine, &PoolArgs::single())?;
    let answered = answer(&m, &a, &text);
    end(m, &a, answered)
}

#[cfg(test)]
mod tests {
    use super::*;
    use sparkplug_core::tokenizer::ByteTokenizer;

    fn tokens(text: &str) -> Event {
        let mut ids = vec![];
        ByteTokenizer::default().encode(text, &mut ids);
        Event::Tokens { ids: ids.into(), logprobs: None }
    }

    /// What comes of an answer that the engine says `events` of before it closes the channel, and what was shown of it.
    fn follow(events: Vec<Event>) -> (Result<Answer>, String) {
        let (mut events, mut shown) = (events.into_iter(), String::new());
        let show = |text: &str| {
            shown += text;
            Ok(())
        };
        let answer = Answer::follow(Instant::now(), || events.next(), ByteTokenizer::default().decode_stream(), show);
        (answer, shown)
    }

    #[test]
    fn an_answer_ends_where_the_engine_says_so_and_nowhere_else() {
        let started = || Event::Started { prompt_tokens: 3, cached_tokens: 0, queue_wait: Duration::ZERO };
        let finished = Event::Finished { reason: FinishReason::Length, usage: Usage::default(), timings: Timings::default() };
        // The last character is cut in the middle: what there is of it comes at the end.
        let mut cut = vec![];
        ByteTokenizer::default().encode("é", &mut cut);
        let half = Event::Tokens { ids: cut[..1].to_vec().into(), logprobs: None };
        let (answer, shown) = follow(vec![started(), tokens("hi"), half, finished]);
        let answer = answer.unwrap();
        assert_eq!((answer.text.as_str(), shown.as_str(), answer.ids.len(), answer.reason), ("hi\u{fffd}", "hi\u{fffd}", 3, FinishReason::Length));

        // The engine is gone. It used to count as an answer, with exit code 0.
        let (answer, shown) = follow(vec![started(), tokens("hi")]);
        let f = answer.unwrap_err();
        assert_eq!((f.code, f.message.as_str(), shown.as_str()), (DEVICE_FAULT, "generation failed: the engine has stopped", "hi"));
        let (answer, _) = follow(vec![started(), Event::Failed(EngineError::Numeric("non-finite logits".into())), tokens("hi")]);
        assert_eq!(answer.unwrap_err().message, "generation failed: non-finite logits");
    }

    /// `run --backend shadow` never read what the shadow backend had compared: a run whose kernels disagreed with the
    /// reference printed its answer and ended with 0.
    #[test]
    fn a_run_whose_kernels_disagree_with_the_reference_is_a_device_fault() {
        use clap::Parser;
        let dir = tempfile::tempdir().unwrap();
        let recipe = sparkplug_core::RecipeId::W25_INT4_MXFP8;
        sparkplug_format::fixture::build_artifact(dir.path(), 7, recipe).unwrap();
        let artifact = dir.path().join(format!("tiny-{}.splug", recipe.name()));
        let argv = ["sparkplug", "run", artifact.to_str().unwrap(), "-p", "x", "--cpu-affinity", "off"];
        let crate::cli::Command::Run(a) = crate::cli::Cli::try_parse_from(argv).unwrap().command else { unreachable!() };
        let ends = |came: Result<()>, parity: Option<Parity>| {
            let m = model::open_ready(&a.artifact, &a.engine, &PoolArgs::single()).unwrap();
            end_as(m, &a, came, parity).map_err(|f| (f.code, f.message))
        };
        let sound = Parity { launches: 40, table: "fam   output\n".into(), ..Default::default() };
        assert_eq!((ends(Ok(()), None), ends(Ok(()), Some(sound.clone()))), (Ok(OK), Ok(OK)), "no shadow backend, and one that agrees");

        let failures = vec!["K13 logits: rel 3.1e-2 > 2.0e-3".to_string(), "K03 y: cos 0.9 < 0.999".to_string()];
        let wrong = Parity { failed: 2, failures, ..sound.clone() };
        let said = "kernel parity: 2 comparisons out of tolerance, the first: K13 logits: rel 3.1e-2 > 2.0e-3";
        assert_eq!(ends(Ok(()), Some(wrong.clone())), Err((DEVICE_FAULT, said.into())));
        let lacking = Parity { reference_only: vec!["K07", "K12"], ..sound };
        let said = "kernel parity: the device does not run K07, K12, so this is no answer of the device alone";
        assert_eq!(ends(Ok(()), Some(lacking)), Err((DEVICE_FAULT, said.into())));
        // Of two failures the first one counts.
        assert_eq!(ends(Err(Fail::new(IO, "stdout: Broken pipe (os error 32)")), Some(wrong)).unwrap_err().0, IO);
    }

    /// The engine saves the state of a conversation as soon as it has nothing else to do, so at the end of a chat most of
    /// it is on the drive. Of a device that computes wrong things, no later run may resume from that.
    #[test]
    fn what_a_faulty_device_has_saved_is_gone_for_the_next_run() {
        use clap::Parser;
        let dir = tempfile::tempdir().unwrap();
        let recipe = sparkplug_core::RecipeId::W25_INT4_MXFP8;
        sparkplug_format::fixture::build_artifact(dir.path(), 7, recipe).unwrap();
        let artifact = dir.path().join(format!("tiny-{}.splug", recipe.name()));
        let cache = dir.path().join("cache");
        let argv = [
            "sparkplug",
            "run",
            artifact.to_str().unwrap(),
            "-p",
            "x",
            "--cpu-affinity",
            "off",
            "--max-context",
            "1024",
            "--ssd-cache",
            cache.to_str().unwrap(),
        ];
        let crate::cli::Command::Run(a) = crate::cli::Cli::try_parse_from(argv).unwrap().command else { unreachable!() };
        let prompt = |first: u32| (0..300).map(|i| first + i % 90).collect::<Vec<u32>>();
        // How many tokens of the prompt came from the drive, and what the run ended with.
        let ask = |prompt: Vec<u32>, parity: Option<Parity>| {
            let m = model::open_ready(&a.artifact, &a.engine, &PoolArgs::single()).unwrap();
            let ssd = m.ssd.clone().unwrap();
            let before = ssd.mark();
            let events = m.engine.submit(GenerateRequest::greedy(prompt, 2)).unwrap().collect_blocking();
            let cached = events.iter().find_map(|e| if let Event::Started { cached_tokens, .. } = e { Some(*cached_tokens) } else { None });
            let since = Instant::now();
            while cached == Some(0) && (ssd.mark() == before || ssd.has_work()) {
                assert!(since.elapsed() < Duration::from_secs(60), "nothing is saved");
                std::thread::sleep(Duration::from_millis(5));
            }
            (cached.unwrap(), end_as(m, &a, Ok(()), parity).map_err(|f| f.code))
        };
        let wrong = Parity { launches: 40, failed: 1, failures: vec!["K03 y: cos 0.9 < 0.999".into()], ..Default::default() };
        assert_eq!(ask(prompt(1), None), (0, Ok(OK)));
        assert_eq!(ask(prompt(100), Some(wrong)), (0, Err(DEVICE_FAULT)));
        assert_eq!(ask(prompt(100), None), (0, Ok(OK)), "nobody resumes from what the faulty run computed");
        // The drive keeps what the others have saved.
        assert!(ask(prompt(1), None).0 >= 256 && ask(prompt(100), None).0 >= 256);
    }

    #[test]
    fn an_answer_that_cannot_be_shown_is_not_followed_to_its_end() {
        let mut asked = 0;
        let endless = || {
            asked += 1;
            Some(tokens("on and on"))
        };
        let gone = |_: &str| Err(Fail::new(IO, "stdout: Broken pipe (os error 32)"));
        let f = Answer::follow(Instant::now(), endless, ByteTokenizer::default().decode_stream(), gone).unwrap_err();
        assert_eq!((f.code, asked), (IO, 1));
    }
}
