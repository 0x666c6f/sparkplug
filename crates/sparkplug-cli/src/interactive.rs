//! `sparkplug run -i` (API_AND_CLI.md §3): a chat in the terminal.
//!
//! The conversation is kept as the token ids the model has read and written, reasoning included, and
//! not as text that would be tokenised again: every prompt begins with the one before it and its
//! answer. So the prefix cache resumes there, and a turn computes what is new and at most 63 tokens
//! more (the checkpoint grid).
//!
//! Answers go to stdout and everything else to stderr: the reasoning, the `> ` a person types behind,
//! hints, `--stats`. `sparkplug run -i MODEL < messages > answers` writes the answers alone.
use std::io::{BufRead, IsTerminal, Write};
use std::time::Instant;

use sparkplug_core::engine::{Event, FinishReason, GenerateRequest};
use sparkplug_core::error::Rejected;
use sparkplug_core::ids::TokenId;
use sparkplug_core::tokenizer::Tokenizer;
use sparkplug_server::parser::{Parser, Piece, State};
use sparkplug_server::prompt::{Specials, Start};
use tokio::signal::unix::{signal, Signal, SignalKind};
use tokio::sync::mpsc;

use crate::chat_format::specials;
use crate::cli::RunArgs;
use crate::fail::{print, say, Fail, Result, IO, UNCLASSIFIED, USAGE};
use crate::model::{self, next_event, Loaded, PoolArgs};
use crate::run::{effort, end, failed, sampling, Stats};

const HELP: &str = "\
/reset         a new conversation
/exit, Ctrl-D  leave
\"\"\"            begins a message of several lines, and ends it
Ctrl-C         stops an answer; what there is of it stays in the conversation";

/// What the input amounts to.
#[derive(Debug, PartialEq, Eq)]
enum Said {
    Message(String),
    /// An empty line, or a line of a message that goes on.
    Nothing,
    Help,
    Reset,
    Exit,
}

/// Makes messages of lines: every line is one, but for the commands and what stands between two `"""`.
#[derive(Default)]
struct Lines {
    /// The message that is open, up to here.
    block: Option<String>,
}

impl Lines {
    fn push(&mut self, line: &str) -> Said {
        const QUOTES: &str = "\"\"\"";
        let (mut text, rest) = match (self.block.take(), line.trim_start().strip_prefix(QUOTES)) {
            (Some(text), _) => (text, line),
            (None, Some(rest)) => (String::new(), rest),
            (None, None) => {
                return match line.trim() {
                    "/help" => Said::Help,
                    "/reset" => Said::Reset,
                    "/exit" | "/quit" => Said::Exit,
                    _ => message(line),
                }
            }
        };
        if let Some(last) = rest.trim_end().strip_suffix(QUOTES) {
            return message(&(text + last));
        }
        text += rest;
        // The break behind the opening quotes is not a part of the message.
        if !text.is_empty() {
            text.push('\n');
        }
        self.block = Some(text);
        Said::Nothing
    }

    /// The end of the input ends a message that is open.
    fn finish(&mut self) -> Said {
        match self.block.take().map(|text| message(&text)) {
            Some(Said::Message(text)) => Said::Message(text),
            _ => Said::Exit,
        }
    }
}

fn message(text: &str) -> Said {
    match text.trim_end() {
        "" => Said::Nothing,
        text => Said::Message(text.into()),
    }
}

/// A terminal hands over this much of a line, and drops the rest of it without a word.
const TERMINAL_LINE: usize = 4095;

/// Ctrl-C, caught for a person at a terminal. Messages from a file or a pipe leave it what it is
/// everywhere: the end of the program.
struct CtrlC {
    signal: Option<Signal>,
    /// The last one. What was typed ahead of it no longer counts.
    last: Option<Instant>,
}

impl CtrlC {
    async fn pressed(&mut self) {
        match &mut self.signal {
            Some(signal) => signal.recv().await,
            None => std::future::pending().await,
        };
        self.last = Some(Instant::now());
    }
}

/// Standard input, and the person at it if there is one.
struct Input {
    /// Every line and when it was read, by a thread: Ctrl-C can then be waited for beside it. An error is the last.
    incoming: mpsc::Receiver<(Instant, std::io::Result<String>)>,
    lines: Lines,
    ctrl_c: CtrlC,
}

impl Input {
    fn open() -> Result<Input> {
        let (tx, incoming) = mpsc::channel(1);
        std::thread::spawn(move || {
            for line in std::io::stdin().lock().split(b'\n') {
                let line = line.map(|line| String::from_utf8_lossy(line.strip_suffix(b"\r").unwrap_or(&line)).into_owned());
                let last = line.is_err();
                if tx.blocking_send((Instant::now(), line)).is_err() || last {
                    break;
                }
            }
        });
        let caught = std::io::stdin().is_terminal().then(|| signal(SignalKind::interrupt())).transpose();
        let signal = caught.map_err(|e| Fail::new(UNCLASSIFIED, format!("signal handler: {e}")))?;
        Ok(Input { incoming, lines: Lines::default(), ctrl_c: CtrlC { signal, last: None } })
    }

    fn person(&self) -> bool {
        self.ctrl_c.signal.is_some()
    }

    /// The next line that was not typed ahead of the last Ctrl-C; `None` is the end of the input.
    async fn line(incoming: &mut mpsc::Receiver<(Instant, std::io::Result<String>)>, last: Option<Instant>) -> Result<Option<String>> {
        loop {
            match incoming.recv().await {
                Some((at, Ok(_))) if last.is_some_and(|last| at < last) => {}
                Some((_, line)) => return line.map(Some).map_err(|e| Fail::new(IO, format!("stdin: {e}"))),
                None => return Ok(None),
            }
        }
    }

    /// What is said next.
    async fn next(&mut self) -> Result<Said> {
        let mut leaving = false;
        loop {
            if self.person() {
                aside(if self.lines.block.is_some() { "... " } else { "> " });
            }
            let last = self.ctrl_c.last;
            let line = tokio::select! {
                line = Input::line(&mut self.incoming, last) => line?,
                () = self.ctrl_c.pressed() => {
                    aside("\n");
                    if leaving {
                        return Ok(Said::Exit);
                    }
                    leaving = true;
                    self.lines = Lines::default();
                    say("Ctrl-C again leaves, as Ctrl-D and /exit do");
                    continue;
                }
            };
            leaving = false;
            let said = match line {
                Some(text) if self.person() && text.len() >= TERMINAL_LINE => {
                    say(format_args!(
                        "not sent: a terminal cuts a line after {TERMINAL_LINE} bytes. Break it up between two \"\"\", or begin the chat with --prompt-file"
                    ));
                    Said::Nothing
                }
                Some(text) => self.lines.push(&text),
                None => {
                    if self.person() {
                        aside("\n");
                    }
                    self.lines.finish()
                }
            };
            if said != Said::Nothing {
                return Ok(said);
            }
        }
    }
}

/// What the model has read and written, token by token.
struct Conversation<'a> {
    t: &'a dyn Tokenizer,
    system: Option<&'a str>,
    effort: Option<&'a str>,
    sp: Specials,
    ids: Vec<TokenId>,
}

impl<'a> Conversation<'a> {
    fn new(t: &'a dyn Tokenizer, sp: Specials, a: &'a RunArgs) -> Conversation<'a> {
        Conversation { t, system: a.system.as_deref(), effort: effort(a), sp, ids: vec![] }
    }

    /// Adds a message of the user: `ids` is then the prompt of its answer.
    fn ask(&mut self, text: &str) {
        if self.ids.is_empty() {
            self.ids = crate::chat::render(self.t, self.system, text, self.effort);
        } else {
            self.ids.extend(crate::chat::turn(self.t, text));
        }
    }

    /// Adds the answer. One that was cut short ends as the template has an answer end, after its
    /// reasoning if that was cut (`reasoning`).
    fn answered(&mut self, ids: &[TokenId], reasoning: bool) {
        self.ids.extend(ids);
        if !ids.last().is_some_and(|id| self.sp.ends.contains(id)) {
            self.ids.extend(self.sp.think.filter(|_| reasoning).map(|(_, close)| close));
            // The first is the EOS of the architecture.
            self.ids.push(self.sp.ends[0]);
        }
    }
}

/// Where a text goes: the answer to stdout, and what surrounds it (its reasoning, the call of a tool
/// that nobody offered) to stderr.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum To {
    Answer,
    Aside,
}

/// Lays the pieces of an answer out.
struct Screen {
    /// Asides are dimmed.
    colour: bool,
    /// Answers go to a terminal.
    terminal: bool,
    /// Where the last text went.
    at: To,
}

impl Screen {
    fn lay_out(&mut self, pieces: &mut Vec<Piece>) -> Vec<(To, String)> {
        let mut texts = vec![];
        for piece in pieces.drain(..) {
            let (to, text) = match piece {
                Piece::Content(text) => (To::Answer, text),
                Piece::Reasoning(text) | Piece::ToolArgs { text, .. } => (To::Aside, text),
                Piece::ToolCall { name, .. } => (To::Aside, format!("[TOOL_CALLS]{name}")),
            };
            texts.extend(self.turn(to));
            // A terminal gets no control characters: what the model repeats from elsewhere is not to
            // move the cursor, or worse.
            let plain = |c: &char| !c.is_control() || matches!(c, '\n' | '\t');
            texts.push((to, if self.terminal || to == To::Aside { text.chars().filter(plain).collect() } else { text }));
        }
        texts
    }

    /// The end of an answer ends its line.
    fn end(&mut self) -> Vec<(To, String)> {
        self.turn(To::Answer).into_iter().chain([(To::Answer, "\n".into())]).collect()
    }

    fn turn(&mut self, to: To) -> Option<(To, String)> {
        let (dim, normal) = if self.colour { ("\x1b[2m", "\x1b[0m") } else { ("", "") };
        (std::mem::replace(&mut self.at, to) != to).then(|| (To::Aside, if to == To::Aside { dim.into() } else { format!("{normal}\n\n") }))
    }
}

/// An answer that cannot be written ends the chat (`sparkplug run -i … | head`); an aside does not.
fn write(texts: Vec<(To, String)>) -> Result<()> {
    for (to, text) in texts {
        match to {
            To::Answer => print(text)?,
            To::Aside => aside(&text),
        }
    }
    Ok(())
}

/// Text on stderr that ends no line. As with [`say`], it is lost if it cannot be written.
fn aside(text: &str) {
    let _ = std::io::stderr().write_all(text.as_bytes());
}

/// The chat. `first` is the message of `--prompt` or `--prompt-file`, `colour` what `--color` comes to.
pub fn run(a: &RunArgs, first: Option<String>, colour: bool) -> Result<u8> {
    let m = model::open_ready(&a.artifact, &a.engine, &PoolArgs::single())?;
    let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().map_err(|e| Fail::new(UNCLASSIFIED, format!("tokio runtime: {e}")))?;
    let ended = rt.block_on(chat(&m, a, first, colour));
    end(m, a, ended)
}

async fn chat(m: &Loaded, a: &RunArgs, first: Option<String>, colour: bool) -> Result<()> {
    let info = m.engine.info();
    let mut input = Input::open()?;
    let mut talk = Conversation::new(&m.tokenizer, specials(info.eos, m.artifact(), &m.tokenizer), a);
    let mut screen = Screen { colour, terminal: std::io::stdout().is_terminal(), at: To::Answer };
    let mut first = first.filter(|text| !text.trim().is_empty());
    let mut answers = 0;
    if input.person() {
        say(format_args!("{}, {} tokens of context. /help lists the commands", m.artifact_kind.0, info.max_context));
        if let Some(text) = &first {
            say(format_args!("> {text}"));
        }
    }
    loop {
        let said = match first.take() {
            Some(text) => Said::Message(text),
            None => input.next().await?,
        };
        match said {
            Said::Nothing => {}
            Said::Help => say(HELP),
            Said::Reset => {
                talk.ids.clear();
                say("(a new conversation)");
            }
            Said::Exit => return Ok(()),
            Said::Message(text) => {
                let before = talk.ids.len();
                talk.ask(&text);
                match answer(m, a, &mut talk, answers, &mut screen, &mut input).await? {
                    Answer::Given => answers += 1,
                    Answer::None => {
                        talk.ids.truncate(before);
                        say("(stopped before the first word: the message is not in the conversation)");
                    }
                    Answer::NoRoom(why) if input.person() => {
                        talk.ids.truncate(before);
                        say(format_args!("not sent: {why}. A shorter message may fit; /reset begins a new conversation"));
                    }
                    Answer::NoRoom(why) => return Err(Fail::new(USAGE, why)),
                }
            }
        }
    }
}

enum Answer {
    /// It is in the conversation now.
    Given,
    /// Ctrl-C came before its first token.
    None,
    /// The context does not hold the conversation any more.
    NoRoom(String),
}

/// Has the model answer `talk`, and adds the answer to it. `nth` counts the answers so far.
async fn answer(m: &Loaded, a: &RunArgs, talk: &mut Conversation<'_>, nth: u64, screen: &mut Screen, input: &mut Input) -> Result<Answer> {
    let prompt = talk.ids.clone();
    let room = m.engine.info().max_context.saturating_sub(prompt.len() as u32).max(1);
    let max_tokens = a.max_tokens.unwrap_or(room).min(room);
    let t0 = Instant::now();
    // All of the end tokens, as the server does: by itself the engine stops at the architecture's EOS only.
    let stop_token_ids = talk.sp.ends.iter().copied().collect();
    let mut g = match m.engine.submit(GenerateRequest { sampling: sampling(a, nth), stop_token_ids, ..GenerateRequest::greedy(prompt, max_tokens) }) {
        Ok(g) => g,
        Err(Rejected::TooLong { prompt, max_context }) => {
            return Ok(Answer::NoRoom(format!("the conversation would be {prompt} tokens long, and the context holds {max_context}")))
        }
        Err(e) => return Err(e.into()),
    };
    let (mut parser, mut pieces) = Parser::new(talk.sp.clone(), talk.t.decode_stream(), &Start::Content, usize::MAX, 0);
    let (mut ids, mut ttft) = (vec![], None);
    let (reason, usage, timings) = loop {
        tokio::select! {
            event = g.events.recv() => match next_event(event) {
                Event::Started { .. } => {}
                Event::Tokens { ids: new, .. } => {
                    ttft.get_or_insert_with(|| t0.elapsed());
                    for id in new {
                        ids.push(id);
                        parser.push(id, &mut pieces);
                    }
                    write(screen.lay_out(&mut pieces))?;
                }
                Event::Finished { reason, usage, timings } => break (reason, usage, timings),
                Event::Failed(e) => return Err(failed(&e)),
            },
            () = input.ctrl_c.pressed() => g.cancel(),
        }
    };
    let elapsed = t0.elapsed();
    let reasoning = parser.state() == State::Reasoning;
    parser.finish(reason == FinishReason::Stop, &mut pieces);
    write(screen.lay_out(&mut pieces))?;
    write(screen.end())?;
    if reason == FinishReason::Length {
        say(format_args!("(cut after {} tokens: {})", ids.len(), if max_tokens < room { "--max-tokens" } else { "the context is full" }));
    }
    if a.stats {
        let profile = m.engine.info().runtime_profile.resolved.name();
        say(Stats { profile, reason, usage, timings: &timings, ttft, elapsed });
    }
    if ids.is_empty() {
        return Ok(Answer::None);
    }
    talk.answered(&ids, reasoning);
    Ok(Answer::Given)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn said(lines: &[&str]) -> Vec<Said> {
        let mut l = Lines::default();
        let mut all: Vec<Said> = lines.iter().map(|line| l.push(line)).filter(|said| *said != Said::Nothing).collect();
        all.push(l.finish());
        all
    }

    fn text(s: &str) -> Said {
        Said::Message(s.into())
    }

    #[test]
    fn every_line_is_a_message_but_for_commands_and_blocks() {
        let all = said(&["hello", "", "  ", "  indented  ", "/help", " /reset ", "/quit", "/exit"]);
        assert_eq!(all, [text("hello"), text("  indented"), Said::Help, Said::Reset, Said::Exit, Said::Exit, Said::Exit]);
        // Only the word alone is a command.
        assert_eq!(said(&["/etc/hosts", "/reset the counter"]), [text("/etc/hosts"), text("/reset the counter"), Said::Exit]);

        let q = "\"\"\"";
        assert_eq!(said(&[q, "a", "", "  /exit", &format!("b{q}"), "c"]), [text("a\n\n  /exit\nb"), text("c"), Said::Exit]);
        assert_eq!(said(&[&format!("{q}one line{q}"), &format!("  {q}first"), "second", q]), [text("one line"), text("first\nsecond"), Said::Exit]);
        assert_eq!(said(&[q, q, &format!("{q}{q}")]), [Said::Exit], "an empty message is none");
        // The end of the input ends a message that is open, and then the chat.
        assert_eq!(said(&[q, "open"]), [text("open")]);
    }

    #[test]
    fn what_was_typed_ahead_of_a_ctrl_c_does_not_count() {
        let rt = tokio::runtime::Builder::new_current_thread().build().unwrap();
        let (tx, mut incoming) = mpsc::channel(4);
        let ahead = Instant::now();
        let ctrl_c = ahead + std::time::Duration::from_millis(1);
        let next = |incoming: &mut mpsc::Receiver<_>, last| rt.block_on(Input::line(incoming, last)).map_err(|f| (f.code, f.message));
        for (at, line) in [(ahead, "one"), (ahead, "two"), (ctrl_c, "three")] {
            tx.try_send((at, Ok(line.to_owned()))).unwrap();
        }
        assert_eq!(next(&mut incoming, Some(ctrl_c)), Ok(Some("three".into())));
        tx.try_send((ahead, Ok("four".into()))).unwrap();
        assert_eq!(next(&mut incoming, None), Ok(Some("four".into())), "there was no Ctrl-C");
        // An input that breaks is no end of it, and a Ctrl-C does not make it one.
        tx.try_send((ahead, Ok("five".into()))).unwrap();
        tx.try_send((ahead, Err(std::io::Error::from_raw_os_error(libc::EIO)))).unwrap();
        assert_eq!(next(&mut incoming, Some(ctrl_c)), Err((IO, "stdin: Input/output error (os error 5)".into())));
        drop(tx);
        assert_eq!(next(&mut incoming, None), Ok(None), "the end of the input");
    }

    /// A conversation grows into the prompt `mistral_common` makes of the whole of it, id for id: the
    /// cases of the T-TOK corpus with several turns, reasoning among them. It makes no difference
    /// whether the model ended an answer, or its reasoning, or was cut there.
    #[test]
    fn a_conversation_equals_the_golden_corpus() {
        let (mini, cases) = crate::chat::tests::golden();
        let sp = Specials::of(&mini, &[2]);
        let (think, unthink) = sp.think.unwrap();
        let (mut checked, mut reasoned, mut only_reasoned) = (0, 0, 0);
        for (case, cut) in cases.iter().filter(|c| c.turns.len() > 1 && c.turns.len() % 2 == 1).flat_map(|c| [(c, false), (c, true)]) {
            let mut talk = Conversation { t: &mini, system: case.system.as_deref(), effort: Some(&case.effort), sp: sp.clone(), ids: vec![] };
            for pair in case.turns.chunks(2) {
                talk.ask(&pair[0].1);
                let Some((reasoning, text)) = pair.get(1) else { continue };
                let mut ids = vec![];
                let cut_reasoning = cut && text.is_empty();
                if let Some(reasoning) = reasoning {
                    ids.push(think);
                    mini.encode(reasoning, &mut ids);
                    ids.extend((!cut_reasoning).then_some(unthink));
                    reasoned += 1;
                    only_reasoned += u32::from(cut_reasoning);
                }
                mini.encode(text, &mut ids);
                ids.extend((!cut).then_some(sp.ends[0]));
                talk.answered(&ids, cut_reasoning);
            }
            assert_eq!(talk.ids, case.tokens, "{}, cut {cut}", case.id);
            checked += 1;
        }
        assert!(
            checked >= 28 && reasoned >= 12 && only_reasoned >= 1,
            "{checked} conversations, {reasoned} answers with reasoning, {only_reasoned} of nothing else"
        );
    }

    #[test]
    fn only_the_answer_goes_to_stdout() {
        let lay_out = |colour, terminal, pieces: &[Piece]| {
            let mut screen = Screen { colour, terminal, at: To::Answer };
            let mut texts = screen.lay_out(&mut pieces.to_vec());
            texts.extend(screen.end());
            texts
        };
        let pieces = [Piece::Reasoning("so\x1b[2J".into()), Piece::Reasoning(" be it\n".into()), Piece::Content("yes\x07\tno".into())];
        let on = |to: To, text: &str| (to, text.to_owned());
        let aside = |text: &str| on(To::Aside, text);
        let answer = |text: &str| on(To::Answer, text);
        assert_eq!(
            lay_out(true, true, &pieces),
            [aside("\x1b[2m"), aside("so[2J"), aside(" be it\n"), aside("\x1b[0m\n\n"), answer("yes\tno"), answer("\n")],
            "a terminal gets no control characters of the model's"
        );
        let plain = lay_out(false, false, &pieces);
        assert_eq!(
            plain,
            [aside(""), aside("so[2J"), aside(" be it\n"), aside("\n\n"), answer("yes\x07\tno"), answer("\n")],
            "a file gets the answer as it is"
        );
        // Stopped while it called a tool that nobody offered.
        let call = [Piece::ToolCall { index: 0, id: "x".into(), name: "ls".into() }, Piece::ToolArgs { index: 0, text: "{".into() }];
        assert_eq!(lay_out(true, true, &call), [aside("\x1b[2m"), aside("[TOOL_CALLS]ls"), aside("{"), aside("\x1b[0m\n\n"), answer("\n")]);
        assert_eq!(lay_out(true, true, &[]), [answer("\n")]);
    }
}
