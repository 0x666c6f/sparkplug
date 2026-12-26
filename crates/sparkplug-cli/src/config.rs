//! `--config FILE` (API_AND_CLI.md §1.1): flag, then environment, then file, then built-in default.
//!
//! A key of the file is a flag that nobody has to type: `max_context = 65536` under `[serve]` is
//! `--max-context=65536` on the command line of `serve`. The file is therefore turned into flags
//! that clap parses with the others, and the keys, the values they take and what excludes what are
//! clap's own definitions of [`crate::cli`]. A key whose flag was typed, or whose variable is set,
//! is left out, and so is one that a typed flag excludes.
//!
//! The whole file is checked, whichever command runs: a misspelt key is an error that names its
//! line, not a setting that silently does nothing. The syntax is the part of TOML that flags need
//! ([`toml`]).
use std::ffi::OsString;
use std::path::PathBuf;

use clap::error::{ContextKind, ContextValue};
use clap::parser::ValueSource;
use clap::{Arg, ArgAction, ArgMatches, Command, CommandFactory, FromArgMatches};

use crate::cli::Cli;
use crate::fail::{Fail, Result, IO};

/// The command line with the file folded in.
pub struct Parsed {
    pub cli: Cli,
    /// What became of the file's keys; `None` without `--config`.
    pub file: Option<Applied>,
}

/// The keys the file holds for the command that runs.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct Applied {
    pub table: String,
    pub used: Vec<String>,
    /// `(key, variable)`: set by the environment instead.
    pub overridden: Vec<(String, String)>,
}

impl Applied {
    /// One line for the log. Keys only: a value may be the API key.
    pub fn summary(&self) -> String {
        let used = if self.used.is_empty() { "nothing".into() } else { self.used.join(", ") };
        let mut line = format!("[{}] sets {used}", self.table);
        if !self.overridden.is_empty() {
            let by: Vec<String> = self.overridden.iter().map(|(key, variable)| format!("{key} ({variable})")).collect();
            line += &format!("; the environment overrides {}", by.join(", "));
        }
        line
    }
}

/// Why there is no [`Parsed`].
#[derive(Debug)]
enum Stop {
    /// An error, a help text or the version: clap prints it and knows its exit code.
    Clap(clap::Error),
    Fail(Fail),
}

impl From<clap::Error> for Stop {
    fn from(e: clap::Error) -> Stop {
        Stop::Clap(e)
    }
}

impl From<Fail> for Stop {
    fn from(f: Fail) -> Stop {
        Stop::Fail(f)
    }
}

/// Reads the command line, the environment and the file. As `Cli::parse`, it does not return when
/// the command line is wrong or asks for help.
pub fn parse() -> Result<Parsed> {
    match resolve(std::env::args_os().collect()) {
        Ok(parsed) => Ok(parsed),
        Err(Stop::Clap(e)) => e.exit(),
        Err(Stop::Fail(f)) => Err(f),
    }
}

fn resolve(mut argv: Vec<OsString>) -> std::result::Result<Parsed, Stop> {
    let root = Cli::command();
    // `--help` and `--version` answer whatever the file is like.
    match root.clone().try_get_matches_from(&argv) {
        Err(e) if !e.use_stderr() => return Err(e.into()),
        _ => {}
    }
    // This look only finds the file and what was typed. It ignores errors, because the file may
    // hold what is missing; whatever else is wrong is still there for the parse below.
    let seen = root.clone().ignore_errors(true).try_get_matches_from(&argv).ok();
    let mut file = None;
    if let Some((seen, path)) = seen.as_ref().and_then(|m| Some((m, m.get_one::<PathBuf>("config")?))) {
        let bytes = std::fs::read(path).map_err(|e| Fail::new(IO, format!("--config {}: {e}", path.display())))?;
        let text = String::from_utf8(bytes).map_err(|_| Fail::usage(format!("{}: not a text in UTF-8", path.display())))?;
        let at = |(line, what): (usize, String)| Fail::usage(format!("{}:{line}: {what}", path.display()));
        let settings = toml::parse(&text).map_err(at)?.into_iter().map(|e| Setting::new(&root, e)).collect::<std::result::Result<Vec<_>, _>>().map_err(at)?;
        exclusive(&root, &settings).map_err(at)?;
        if let Some((name, given)) = seen.subcommand() {
            let (flags, applied) = select(&root, table_of(name), given, &settings);
            let after = position(&root, &argv, name) + 1;
            argv.splice(after..after, flags);
            file = Some(applied);
        }
    }
    let mut command = root.mut_subcommands(|c| c.mut_args(|flag| if turned_off(&flag) { flag.env(None::<&str>) } else { flag }));
    let matches = command.try_get_matches_from_mut(argv)?;
    let mut cli = Cli::from_arg_matches(&matches).map_err(|e| e.format(&mut command))?;
    if let (crate::cli::Command::Serve(a), Some((name, given))) = (&mut cli.command, matches.subcommand()) {
        a.flags = crate::flags::flags(&command, name, given);
    }
    Ok(Parsed { cli, file })
}

/// Whether the variable of a boolean flag says that it is off, as `SPARKPLUG_NO_TELEMETRY=0` does. For clap that variable
/// gives the flag, and what the flag excludes is refused. But nobody has asked for anything: the variable is there to be
/// stronger than the file, and that is all it does.
fn turned_off(flag: &Arg) -> bool {
    if !matches!(flag.get_action(), ArgAction::SetTrue) {
        return false;
    }
    let Some(value) = flag.get_env().and_then(std::env::var_os) else { return false };
    let mut given = OsString::from("--v=");
    given.push(value);
    let probe = Arg::new("v").long("v").value_parser(flag.get_value_parser().clone());
    // A value that is neither on nor off stays, and clap says so.
    Command::new("probe").no_binary_name(true).arg(probe).try_get_matches_from([given]).is_ok_and(|m| m.get_one("v") == Some(&false))
}

/// The table a command reads. `doctor` judges what `serve` would run with, so it reads that.
fn table_of(command: &str) -> &str {
    match command {
        "doctor" => "serve",
        other => other,
    }
}

/// The commands that have a table.
fn tables(root: &Command) -> impl Iterator<Item = &Command> {
    root.get_subcommands().filter(|c| table_of(c.get_name()) == c.get_name())
}

/// `--max-context` is `max_context`; a positional argument goes by its name (`artifact`).
pub fn key_of(arg: &Arg) -> String {
    arg.get_long().unwrap_or(arg.get_id().as_str()).replace('-', "_")
}

/// The global flags, which a file may set above its tables and in each of them.
fn globals(root: &Command) -> impl Iterator<Item = &Arg> {
    root.get_arguments().filter(|a| a.get_id() != "config")
}

/// One key of the file, checked against the flag it stands for.
struct Setting<'a> {
    table: Option<String>,
    line: usize,
    arg: &'a Arg,
    /// As typed on a command line; empty for a boolean that is `false`, which is what it is unset.
    flags: Vec<OsString>,
}

impl<'a> Setting<'a> {
    fn new(root: &'a Command, e: toml::Entry) -> std::result::Result<Setting<'a>, (usize, String)> {
        let at = |what: String| (e.line, what);
        let command = match &e.table {
            None => None,
            Some(name) => Some(tables(root).find(|c| c.get_name() == name).ok_or_else(|| {
                let known: Vec<String> = tables(root).map(|c| format!("[{}]", c.get_name())).collect();
                let hint = if name == "doctor" { " (doctor reads [serve])" } else { "" };
                at(format!("no command has a table [{name}]{hint}: there are {}", known.join(", ")))
            })?),
        };
        let own = command.into_iter().flat_map(|c| c.get_arguments());
        let Some(arg) = own.chain(globals(root)).find(|a| key_of(a) == e.key) else {
            return Err(at(unknown_key(root, command, &e.key)));
        };
        let flags = flags_for(arg, &e.value).map_err(|what| at(format!("{}: {what}", e.key)))?;
        Ok(Setting { table: e.table, line: e.line, arg, flags })
    }
}

/// What to say about a key that no flag of `command` has: where it belongs, or what was meant.
fn unknown_key(root: &Command, command: Option<&Command>, key: &str) -> String {
    let table = command.map_or("above the first table".into(), |c| format!("in [{}]", c.get_name()));
    let has = |c: &Command, key: &str| c.get_arguments().any(|a| key_of(a) == key);
    let elsewhere: Vec<String> = tables(root).filter(|c| has(c, key)).map(|c| format!("[{}]", c.get_name())).collect();
    // The flag itself, written with dashes, or another name of it.
    let flag = key.replace('_', "-");
    let named = |a: &&Arg| a.get_long() == Some(&flag) || a.get_all_aliases().is_some_and(|names| names.contains(&flag.as_str()));
    let hint = if let Some(arg) = command.into_iter().flat_map(|c| c.get_arguments()).chain(globals(root)).find(named) {
        format!("did you mean `{}`?", key_of(arg))
    } else if key == "model" && command.is_some_and(|c| has(c, "artifact")) {
        "the file to load is `artifact`".into()
    } else if !elsewhere.is_empty() {
        format!("it belongs in {}", elsewhere.join(" or "))
    } else if let Some(c) = command {
        // clap knows which flag a misspelt one was meant to be.
        let error = root.clone().try_get_matches_from([root.get_name(), c.get_name(), &format!("--{flag}")]).err();
        match error.as_ref().and_then(|e| e.get(ContextKind::SuggestedArg)) {
            Some(ContextValue::String(flag)) => format!("did you mean `{}`?", flag.trim_start_matches('-').replace('-', "_")),
            _ => format!("the keys are the flags of `sparkplug {0} --help`, with _ for -", c.get_name()),
        }
    } else {
        let known: Vec<String> = globals(root).map(key_of).collect();
        format!("only {} can stand there", known.join(", "))
    };
    format!("there is no key `{key}` {table}; {hint}")
}

/// The flags `value` stands for, each value checked by the flag's own parser.
fn flags_for(arg: &Arg, value: &toml::Value) -> std::result::Result<Vec<OsString>, String> {
    use toml::{Scalar, Value};
    if matches!(arg.get_action(), ArgAction::SetTrue) {
        let on = match value {
            Value::One(Scalar::Bool(b)) => *b,
            Value::One(Scalar::Number(n)) if n == "1" || n == "0" => n == "1",
            _ => return Err("true or false (1 or 0) is what it takes".into()),
        };
        return Ok(if on { vec![format!("--{}", arg.get_long().expect("a boolean is a flag")).into()] } else { vec![] });
    }
    let values: Vec<&Scalar> = match value {
        Value::One(v) => vec![v],
        Value::Many(_) if !matches!(arg.get_action(), ArgAction::Append) => return Err("it takes one value, not a list".into()),
        Value::Many(v) if v.is_empty() => return Err("the list is empty; leave the key out for the default".into()),
        Value::Many(v) => v.iter().collect(),
    };
    let flag = |v: &Scalar| {
        let text = v.text();
        let probe = Arg::new("v").long("v").action(ArgAction::Append).value_delimiter(arg.get_value_delimiter()).value_parser(arg.get_value_parser().clone());
        match Command::new("probe").no_binary_name(true).arg(probe).try_get_matches_from([format!("--v={text}")]) {
            Ok(_) => Ok(arg.get_long().map_or(text.clone(), |long| format!("--{long}={text}")).into()),
            Err(e) => Err(format!("{text:?} is not a value it takes: {}", reason(&e))),
        }
    };
    values.into_iter().map(flag).collect()
}

/// Why clap refused a value, without the names of the probe it was given to.
fn reason(e: &clap::Error) -> String {
    if let Some(ContextValue::Strings(valid)) = e.get(ContextKind::ValidValue) {
        if !valid.is_empty() {
            return format!("it is one of {}", valid.join(", "));
        }
    }
    std::error::Error::source(e).map_or_else(|| "it is empty".into(), |s| s.to_string())
}

/// Whether clap refuses the two flags together. Either of them may be the one that says so.
fn conflict(root: &Command, table: &str, a: &Arg, b: &Arg) -> bool {
    let Some(command) = root.find_subcommand(table) else { return false };
    let own = |x: &Arg| command.get_arguments().any(|y| y.get_id() == x.get_id());
    let names = |x: &Arg, y: &Arg| command.get_arg_conflicts_with(x).iter().any(|z| z.get_id() == y.get_id());
    own(a) && own(b) && (names(a, b) || names(b, a))
}

/// Two keys of one table that exclude each other are a mistake in the file, not in the command line.
fn exclusive(root: &Command, settings: &[Setting]) -> std::result::Result<(), (usize, String)> {
    for (i, b) in settings.iter().enumerate().filter(|(_, s)| !s.flags.is_empty()) {
        for a in settings[..i].iter().filter(|a| a.table == b.table && !a.flags.is_empty()) {
            if b.table.as_deref().is_some_and(|t| conflict(root, t, a.arg, b.arg)) {
                return Err((b.line, format!("`{}` cannot be used with `{}` (line {})", key_of(b.arg), key_of(a.arg), a.line)));
            }
        }
    }
    Ok(())
}

/// The flags the file adds to a command line on which `given` was found.
fn select(root: &Command, table: &str, given: &ArgMatches, settings: &[Setting]) -> (Vec<OsString>, Applied) {
    let typed = |a: &Arg| given.value_source(a.get_id().as_str()) == Some(ValueSource::CommandLine);
    let variable = |a: &Arg| a.get_env().filter(|name| std::env::var_os(name).is_some()).map(|name| name.to_string_lossy().into_owned());
    let command = root.find_subcommand(table).expect("a command has its own name");
    let explicit: Vec<&Arg> = command.get_arguments().filter(|a| typed(a) || (variable(a).is_some() && !turned_off(a))).collect();
    let (mut flags, mut applied) = (vec![], Applied { table: table.into(), ..Default::default() });
    let here = |s: &Setting| s.table.as_deref() == Some(table);
    for s in settings.iter().filter(|s| here(s) || s.table.is_none()) {
        // What a table says about a global flag is nearer than what the file says above its tables.
        let nearer = s.table.is_none() && settings.iter().any(|o| here(o) && o.arg.get_id() == s.arg.get_id());
        if nearer || typed(s.arg) || explicit.iter().any(|e| conflict(root, table, e, s.arg)) {
            continue;
        }
        match variable(s.arg) {
            Some(name) => applied.overridden.push((key_of(s.arg), name)),
            None => {
                flags.extend(s.flags.iter().cloned());
                applied.used.push(key_of(s.arg));
            }
        }
    }
    (flags, applied)
}

/// Where the name of the command stands in `argv`: the first place where clap takes it for one.
fn position(root: &Command, argv: &[OsString], name: &str) -> usize {
    let is_command = |i: &usize| {
        let m = root.clone().ignore_errors(true).try_get_matches_from(&argv[..=*i]);
        m.is_ok_and(|m| m.subcommand_name() == Some(name))
    };
    (1..argv.len()).filter(|&i| argv[i] == name).find(is_command).unwrap_or(argv.len() - 1)
}

/// The part of TOML a file of flags needs: `[table]`, `key = value`, comments; values are strings on
/// one line, integers, floats, booleans, and lists of these. What it reads it reads as TOML does.
/// The rest of the language (dates, tables in tables, strings over several lines) is refused with
/// its line, never read as something else.
mod toml {
    #[derive(Debug, Clone, PartialEq, Eq)]
    pub enum Scalar {
        Text(String),
        /// In the notation the flags read: no `_`, integers in decimal.
        Number(String),
        Bool(bool),
    }

    impl Scalar {
        /// As it would be typed after a flag.
        pub fn text(&self) -> String {
            match self {
                Scalar::Text(s) | Scalar::Number(s) => s.clone(),
                Scalar::Bool(b) => b.to_string(),
            }
        }
    }

    #[derive(Debug, Clone, PartialEq, Eq)]
    pub enum Value {
        One(Scalar),
        Many(Vec<Scalar>),
    }

    #[derive(Debug, Clone, PartialEq, Eq)]
    pub struct Entry {
        /// `None`: above the first table.
        pub table: Option<String>,
        pub key: String,
        pub value: Value,
        pub line: usize,
    }

    /// A line and what is wrong with it.
    type Error = (usize, String);

    pub fn parse(text: &str) -> Result<Vec<Entry>, Error> {
        let mut r = Reader { rest: text.strip_prefix('\u{feff}').unwrap_or(text), line: 1 };
        let (mut entries, mut table, mut seen): (Vec<Entry>, Option<String>, Vec<(String, usize)>) = (vec![], None, vec![]);
        loop {
            r.blank()?;
            let line = r.line;
            let Some(c) = r.peek() else { return Ok(entries) };
            if c == '[' {
                r.next();
                if r.peek() == Some('[') {
                    return r.fail("[[…]] is not used here: a table is written once, as [serve]");
                }
                r.space();
                let name = r.key()?;
                r.space();
                match r.next() {
                    Some(']') => {}
                    Some('.') => return r.fail(format!("there are no tables inside [{name}]")),
                    _ => return Err((line, format!("[{name} is not closed: a table is written [{name}]"))),
                }
                if let Some((_, first)) = seen.iter().find(|(n, _)| *n == name) {
                    return Err((line, format!("[{name}] is there twice (line {first})")));
                }
                seen.push((name.clone(), line));
                table = Some(name);
            } else {
                let key = r.key()?;
                r.space();
                match r.next() {
                    Some('=') => {}
                    Some('.') => return Err((line, format!("dotted keys are not used here: write the key under [{key}]"))),
                    _ => return Err((line, format!("`{key}` needs a value: {key} = …"))),
                }
                r.space();
                let value = r.value()?;
                if let Some(first) = entries.iter().find(|e| e.table == table && e.key == key) {
                    return Err((line, format!("`{key}` is there twice (line {})", first.line)));
                }
                entries.push(Entry { table: table.clone(), key, value, line });
            }
            r.end_of_line()?;
        }
    }

    struct Reader<'a> {
        rest: &'a str,
        line: usize,
    }

    impl Reader<'_> {
        fn peek(&self) -> Option<char> {
            self.rest.chars().next()
        }

        fn next(&mut self) -> Option<char> {
            let c = self.peek()?;
            self.rest = &self.rest[c.len_utf8()..];
            self.line += usize::from(c == '\n');
            Some(c)
        }

        fn fail<T>(&self, what: impl Into<String>) -> Result<T, Error> {
            Err((self.line, what.into()))
        }

        fn space(&mut self) {
            self.rest = self.rest.trim_start_matches([' ', '\t']);
        }

        /// A line break: LF or CR LF.
        fn line_break(&mut self) -> bool {
            let found = self.rest.starts_with('\n') || self.rest.starts_with("\r\n");
            if found {
                while self.next() != Some('\n') {}
            }
            found
        }

        fn comment(&mut self) -> Result<(), Error> {
            if self.peek() == Some('#') {
                while !self.rest.is_empty() && !self.rest.starts_with('\n') && !self.rest.starts_with("\r\n") {
                    if self.next().is_some_and(|c| c.is_control() && c != '\t') {
                        return self.fail("a control character in a comment");
                    }
                }
            }
            Ok(())
        }

        /// Everything up to the next thing that is said.
        fn blank(&mut self) -> Result<(), Error> {
            loop {
                self.space();
                self.comment()?;
                if !self.line_break() {
                    return Ok(());
                }
            }
        }

        fn end_of_line(&mut self) -> Result<(), Error> {
            self.space();
            self.comment()?;
            if self.line_break() || self.rest.is_empty() {
                return Ok(());
            }
            let extra: String = self.rest.chars().take_while(|c| !c.is_control()).take(20).collect();
            self.fail(format!("one setting a line: {extra:?} is too much here"))
        }

        fn key(&mut self) -> Result<String, Error> {
            if matches!(self.peek(), Some('"' | '\'')) {
                return self.string();
            }
            let end = self.rest.find(|c: char| !(c.is_ascii_alphanumeric() || c == '_' || c == '-')).unwrap_or(self.rest.len());
            let (key, rest) = self.rest.split_at(end);
            self.rest = rest;
            match key {
                "" => self.fail("a line is `key = value`, `[table]` or `# comment`"),
                key => Ok(key.into()),
            }
        }

        fn value(&mut self) -> Result<Value, Error> {
            if self.peek() != Some('[') {
                return self.scalar().map(Value::One);
            }
            let open = self.line;
            self.next();
            let mut list = vec![];
            loop {
                self.blank()?;
                if self.peek() == Some('[') {
                    return self.fail("lists in lists are not used here");
                }
                if !matches!(self.peek(), None | Some(']')) {
                    list.push(self.scalar()?);
                    self.blank()?;
                }
                match self.next() {
                    Some(',') => {}
                    Some(']') => return Ok(Value::Many(list)),
                    Some(_) => return self.fail("values of a list are separated by commas"),
                    None => return Err((open, "the list is not closed: ] is missing".into())),
                }
            }
        }

        fn scalar(&mut self) -> Result<Scalar, Error> {
            match self.peek() {
                Some('"' | '\'') => return self.string().map(Scalar::Text),
                Some('{') => return self.fail("tables in braces are not used here"),
                _ => {}
            }
            let end = self.rest.find(|c: char| c.is_whitespace() || matches!(c, ',' | ']' | '#')).unwrap_or(self.rest.len());
            let (word, rest) = self.rest.split_at(end);
            self.rest = rest;
            match word {
                "" => self.fail("a value is missing"),
                "true" => Ok(Scalar::Bool(true)),
                "false" => Ok(Scalar::Bool(false)),
                word => match number(word) {
                    Some(n) => Ok(Scalar::Number(n)),
                    None => self.fail(format!("{word} is not a number, true or false; a text needs quotes: \"{word}\"")),
                },
            }
        }

        /// A string on one line: `"…"` with escapes, or `'…'` as it stands.
        fn string(&mut self) -> Result<String, Error> {
            let line = self.line;
            self.characters().map_err(|(_, what)| (line, what))
        }

        fn characters(&mut self) -> Result<String, Error> {
            if self.rest.starts_with("\"\"\"") || self.rest.starts_with("'''") {
                return self.fail("strings over several lines are not used here; \\n in \"…\" is a line break");
            }
            let quote = self.next();
            let mut out = String::new();
            loop {
                let c = match self.next() {
                    c if c == quote => return Ok(out),
                    None | Some('\n') => return self.fail("the string is not closed on its line"),
                    Some('\\') if quote == Some('"') => self.escape()?,
                    Some(c) if c.is_control() && c != '\t' && !(c == '\r' && self.rest.starts_with('\n')) => {
                        return self.fail("a control character in a string");
                    }
                    Some(c) => c,
                };
                out.push(c);
            }
        }

        fn escape(&mut self) -> Result<char, Error> {
            let digits = match self.next() {
                Some('b') => return Ok('\u{8}'),
                Some('t') => return Ok('\t'),
                Some('n') => return Ok('\n'),
                Some('f') => return Ok('\u{c}'),
                Some('r') => return Ok('\r'),
                Some('"') => return Ok('"'),
                Some('\\') => return Ok('\\'),
                Some('u') => 4,
                Some('U') => 8,
                _ => return self.fail("an unknown escape in \"…\"; '…' takes a backslash as it is"),
            };
            let hex: Option<String> = (0..digits).map(|_| self.next().filter(char::is_ascii_hexdigit)).collect();
            match hex.and_then(|h| u32::from_str_radix(&h, 16).ok()).and_then(char::from_u32) {
                Some(c) => Ok(c),
                None => self.fail(format!("{digits} hexadecimal digits of a character follow the escape")),
            }
        }
    }

    /// `word` as TOML reads a number, in the notation of the flags; `None` if it is not one.
    fn number(word: &str) -> Option<String> {
        /// Digits, with single `_` between two of them.
        fn digits(s: &str, radix: u32) -> Option<String> {
            let well_formed = !s.is_empty() && s.split('_').all(|part| !part.is_empty() && part.chars().all(|c| c.is_digit(radix)));
            well_formed.then(|| s.replace('_', ""))
        }
        for (prefix, radix) in [("0x", 16), ("0o", 8), ("0b", 2)] {
            if let Some(s) = word.strip_prefix(prefix) {
                return u64::from_str_radix(&digits(s, radix)?, radix).ok().map(|n| n.to_string());
            }
        }
        let (sign, rest) = match word.strip_prefix('-') {
            Some(rest) => ("-", rest),
            None => ("", word.strip_prefix('+').unwrap_or(word)),
        };
        let (mantissa, exponent) = match rest.split_once(['e', 'E']) {
            Some((m, e)) => (m, Some(e)),
            None => (rest, None),
        };
        let (whole, fraction) = match mantissa.split_once('.') {
            Some((w, f)) => (w, Some(f)),
            None => (mantissa, None),
        };
        let whole = digits(whole, 10).filter(|w| w == "0" || !w.starts_with('0'))?;
        let mut out = format!("{sign}{whole}");
        if let Some(f) = fraction {
            out += &format!(".{}", digits(f, 10)?);
        }
        if let Some(e) = exponent {
            let (sign, e) = match e.strip_prefix('-') {
                Some(e) => ("-", e),
                None => ("", e.strip_prefix('+').unwrap_or(e)),
            };
            out += &format!("e{sign}{}", digits(e, 10)?);
        }
        Some(out)
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        fn text(s: &str) -> Value {
            Value::One(Scalar::Text(s.into()))
        }
        fn num(s: &str) -> Value {
            Value::One(Scalar::Number(s.into()))
        }
        fn values(source: &str) -> Vec<Value> {
            parse(source).unwrap_or_else(|e| panic!("{source:?}: {e:?}")).into_iter().map(|e| e.value).collect()
        }

        #[test]
        fn tables_keys_and_comments() {
            let got = parse(
                "\u{feff}# top\nlog_level = \"warn\" # why\r\n\r\n[serve]\nport=8000\n  max_context\t=\t65536\n\n[ run ] # other\n'port' = 1\n\"a b\" = 2",
            )
            .unwrap();
            let entry = |table: Option<&str>, key: &str, value: Value, line| Entry { table: table.map(str::to_string), key: key.into(), value, line };
            assert_eq!(
                got,
                [
                    entry(None, "log_level", text("warn"), 2),
                    entry(Some("serve"), "port", num("8000"), 5),
                    entry(Some("serve"), "max_context", num("65536"), 6),
                    entry(Some("run"), "port", num("1"), 9),
                    entry(Some("run"), "a b", num("2"), 10),
                ]
            );
            assert_eq!(parse("").unwrap(), []);
            assert_eq!(parse("# only a comment").unwrap(), []);
        }

        #[test]
        fn strings_read_as_toml_reads_them() {
            for (source, want) in [
                (r#""""#, ""),
                (r#""a # b""#, "a # b"),
                (r#""tab\t nl\n q\" bs\\ \u00e9 \U0001F600""#, "tab\t nl\n q\" bs\\ é 😀"),
                (r"'C:\dir\n'", r"C:\dir\n"),
                ("\"é\t€\"", "é\t€"),
            ] {
                assert_eq!(values(&format!("k = {source}")), [text(want)], "{source}");
            }
        }

        #[test]
        fn numbers_come_out_as_flags_read_them() {
            for (source, want) in [
                ("0", "0"),
                ("131_072", "131072"),
                ("+5", "5"),
                ("-17", "-17"),
                ("0xFF", "255"),
                ("0o17", "15"),
                ("0b1_01", "5"),
                ("18446744073709551615", "18446744073709551615"),
                ("0.90", "0.90"),
                ("1_0.2_5", "10.25"),
                ("-0.5", "-0.5"),
                ("5e-3", "5e-3"),
                ("1.5E+2", "1.5e2"),
            ] {
                assert_eq!(values(&format!("k = {source}")), [num(want)], "{source}");
            }
        }

        #[test]
        fn lists_may_span_lines() {
            let n = |s: &str| Scalar::Number(s.into());
            assert_eq!(values("k = [ ]\nl = [1, 2,]\n"), [Value::Many(vec![]), Value::Many(vec![n("1"), n("2")])]);
            let mixed = "k = [ # names\n  \"a\", # one\n\n  true\n]\nl = 1";
            assert_eq!(values(mixed), [Value::Many(vec![Scalar::Text("a".into()), Scalar::Bool(true)]), num("1")]);
            assert_eq!(parse(mixed).unwrap()[1].line, 6, "lines are counted through a list");
        }

        /// What is not TOML, and what is TOML but not of this file, is refused where it stands.
        #[test]
        fn everything_else_is_refused_with_its_line() {
            for (source, line, says) in [
                ("port", 1, "needs a value"),
                ("\nport =", 2, "missing"),
                ("port = # none", 1, "missing"),
                ("= 1", 1, "key = value"),
                ("a = 1 b = 2", 1, "one setting a line"),
                ("a = 1\n\na = 2", 3, "twice (line 1)"),
                ("[t]\na = 1\n[u]\n[t]", 4, "twice (line 1)"),
                ("[serve", 1, "not closed"),
                ("[serve\nport = 1", 1, "not closed"),
                ("[serve] port = 1", 1, "one setting a line"),
                ("[]", 1, "key = value"),
                ("[a.b]", 1, "no tables inside [a]"),
                ("[[a]]", 1, "written once"),
                ("serve.port = 1", 1, "under [serve]"),
                ("a = {b = 1}", 1, "braces"),
                ("a = auto", 1, "\"auto\""),
                ("a = 4GiB", 1, "\"4GiB\""),
                ("a = True", 1, "quotes"),
                ("a = 2026-12-22", 1, "quotes"),
                ("a = 010", 1, "not a number"),
                ("a = 1__0", 1, "not a number"),
                ("a = _1", 1, "not a number"),
                ("a = 1.", 1, "not a number"),
                ("a = .5", 1, "not a number"),
                ("a = 1e", 1, "not a number"),
                ("a = 0x", 1, "not a number"),
                ("a = 0x1_0000_0000_0000_0000", 1, "not a number"),
                ("a = inf", 1, "not a number"),
                ("a = \"x", 1, "not closed on its line"),
                ("a = \"x\\\nb = 1\"", 1, "escape"),
                ("a = \"x\nb = 1\"", 1, "not closed on its line"),
                ("a = \"x\r\nb = 1\"", 1, "not closed on its line"),
                ("a = '''x'''", 1, "several lines"),
                ("a = \"\"\"x\"\"\"", 1, "several lines"),
                (r#"a = "\d""#, 1, "escape"),
                (r#"a = "\u12""#, 1, "4 hexadecimal"),
                (r#"a = "\ud800""#, 1, "4 hexadecimal"),
                ("a = \"\u{1}\"", 1, "control character"),
                ("# \u{1}", 1, "control character"),
                ("a = [", 1, "not closed"),
                ("a = [1, 2", 1, "not closed"),
                ("a = [1,\n2,\n", 1, "not closed"),
                ("a = [\n1\n2]", 3, "commas"),
                ("a = [[1]]", 1, "lists in lists"),
                ("a = [,]", 1, "missing"),
            ] {
                match parse(source) {
                    Err((at, what)) => assert!(at == line && what.contains(says), "{source:?}: line {at}: {what}"),
                    Ok(got) => panic!("{source:?} was read as {got:?}"),
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cli::{Command as Sub, LogLevel, Residency, RunArgs, ServeArgs};
    use crate::fail::USAGE;

    /// `argv` with `file` as its configuration. What clap prints is an `Err` with its text.
    fn with_file(argv: &[&str], file: &str) -> std::result::Result<Parsed, String> {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("sparkplug.toml");
        std::fs::write(&path, file).unwrap();
        let mut argv: Vec<OsString> = argv.iter().map(OsString::from).collect();
        argv.extend(["--config".into(), path.clone().into()]);
        resolve(argv).map_err(|stop| match stop {
            Stop::Clap(e) => e.to_string(),
            Stop::Fail(f) => {
                assert_eq!(f.code, USAGE, "{}", f.message);
                f.message.replace(path.to_str().unwrap(), "FILE")
            }
        })
    }

    fn serve(argv: &[&str], file: &str) -> ServeArgs {
        let argv: Vec<&str> = ["sparkplug", "serve"].iter().chain(argv).copied().collect();
        match with_file(&argv, file).unwrap_or_else(|e| panic!("{e}")).cli.command {
            Sub::Serve(a) => a,
            other => panic!("{other:?}"),
        }
    }

    fn artifact(a: &ServeArgs) -> Option<&str> {
        a.artifact.as_deref()?.to_str()
    }

    fn run(argv: &[&str], file: &str) -> RunArgs {
        let argv: Vec<&str> = ["sparkplug", "run"].iter().chain(argv).copied().collect();
        match with_file(&argv, file).unwrap_or_else(|e| panic!("{e}")).cli.command {
            Sub::Run(a) => a,
            other => panic!("{other:?}"),
        }
    }

    fn refused(file: &str) -> String {
        with_file(&["sparkplug", "serve", "m.splug"], file).map(|_| ()).unwrap_err()
    }

    #[test]
    fn the_file_sets_what_the_command_line_leaves_open() {
        let file = r#"
            [serve]
            artifact = "/models/m.splug"
            port = 9000
            served_model_name = ["spark", "nemochonk-nano"]
            checkpoint_budget = "2GiB"
            max_context = 65_536
            residency = "hybrid"
            router_unpruned_blocks = [3, 27]
            fork_threshold = 0.25
            strict_requests = true
            no_telemetry = 1
            warmup = false
        "#;
        let a = serve(&[], file);
        assert_eq!(artifact(&a), Some("/models/m.splug"));
        assert_eq!((a.port, a.checkpoint_budget, a.fork_threshold), (9000, 2 << 30, 0.25));
        assert_eq!(a.served_model_name, ["spark", "nemochonk-nano"]);
        assert_eq!((a.engine.max_context, a.engine.residency), (65_536, Residency::Hybrid));
        assert_eq!(a.engine.router_unpruned_blocks, [3, 27]);
        assert_eq!((a.strict_requests, a.engine.no_telemetry, a.warmup), (true, true, false));
        // What neither names keeps the built-in default.
        assert_eq!((a.host.as_str(), a.max_concurrency, a.engine.mtp_k), ("127.0.0.1", 8, 2));
    }

    #[test]
    fn vision_sampling_and_eviction_are_independent_in_toml() {
        let flags = |file: &str| {
            let v = serve(&["m.splug"], file).engine.vision;
            (v.vision_cache_next_use, v.vision_repetition_penalty)
        };
        assert_eq!(flags("[serve]\nvision = true\n"), (false, false));
        for (next_use, repetition) in [(false, false), (true, false), (false, true), (true, true)] {
            let file = format!("[serve]\nvision = true\nvision_cache_next_use = {next_use}\nvision_repetition_penalty = {repetition}\n");
            assert_eq!(flags(&file), (next_use, repetition));
        }
    }

    #[test]
    fn a_typed_flag_wins_over_the_file() {
        let file = "[serve]\nport = 9000\nserved_model_name = [\"a\", \"b\"]\nartifact = \"file.splug\"\nmax_context = 128\n";
        let a = serve(&["typed.splug", "--port", "1234", "--served-model-name", "c"], file);
        assert_eq!((artifact(&a), a.port), (Some("typed.splug"), 1234));
        assert_eq!(a.served_model_name, ["c"], "a typed list replaces the file's, it does not grow it");
        assert_eq!(a.engine.max_context, 128);
        // Wherever the flags stand, and whatever stands between them.
        let a = serve(&["--served-model-name", "c", "--port=1", "typed.splug"], file);
        assert_eq!((artifact(&a), a.port, a.served_model_name.len()), (Some("typed.splug"), 1, 1));
        let a = serve(&["typed.splug"], file);
        assert_eq!((artifact(&a), a.served_model_name.len()), (Some("typed.splug"), 2), "the file's list does not swallow what follows it");
        let a = serve(&["--served-model-name", "c", "d"], file);
        assert_eq!((artifact(&a), a.served_model_name.len()), (Some("file.splug"), 2));
    }

    #[test]
    fn global_flags_stand_above_the_tables_or_in_one() {
        let level = |argv: &[&str], file: &str| with_file(argv, file).unwrap_or_else(|e| panic!("{e}")).cli.log_level;
        let file = "log_level = \"error\"\n[run]\nlog_level = \"trace\"\n";
        assert!(matches!(level(&["sparkplug", "serve", "m.splug"], file), LogLevel::Error));
        assert!(matches!(level(&["sparkplug", "run", "m.splug"], file), LogLevel::Trace));
        assert!(matches!(level(&["sparkplug", "--log-level", "debug", "run", "m.splug"], file), LogLevel::Debug));
        assert!(matches!(level(&["sparkplug", "run", "m.splug", "--log-level=debug"], file), LogLevel::Debug));
        // The name of the command as the value of a flag in front of it.
        let dir = tempfile::tempdir().unwrap();
        let named = dir.path().join("serve");
        std::fs::write(&named, "[serve]\nport = 77\n").unwrap();
        let argv = ["sparkplug".into(), "--config".into(), named.into_os_string(), "serve".into(), "m.splug".into()];
        let Sub::Serve(a) = resolve(argv.into()).ok().unwrap().cli.command else { panic!() };
        assert_eq!(a.port, 77);
    }

    /// `--prompt-file` typed over `prompt` in the file: the typed one is the prompt, although the two
    /// are different flags.
    #[test]
    fn a_typed_flag_drops_the_keys_it_excludes() {
        let a = run(&["m.splug", "--prompt-file", "p.txt"], "[run]\nprompt = \"from the file\"\nmax_tokens = 7\n");
        assert_eq!((a.prompt, a.prompt_file.unwrap().to_str(), a.max_tokens), (None, Some("p.txt"), Some(7)));
        // A system prompt for every chat is none for a text that is typed as it is.
        let a = run(&["m.splug", "--raw"], "[run]\nsystem = \"Be brief.\"\nreasoning_effort = \"low\"\n");
        assert_eq!((a.raw, a.system, a.reasoning_effort.name()), (true, None, "high"));
        // Of what the file says for conversions, --verify gets the sources alone.
        let file = "[convert]\nfrom_safetensors = \"ck\"\nw25 = \"e.bin\"\noutput = \"a.splug\"\nthreads = 4\nforce = true\n";
        let parsed = with_file(&["sparkplug", "convert", "--verify", "b.splug"], file).unwrap_or_else(|e| panic!("{e}"));
        let Sub::Convert(a) = parsed.cli.command else { panic!() };
        assert_eq!((a.from_safetensors.is_some(), a.w25.is_some(), a.output, a.threads, a.force), (true, true, None, None, false));
        let e = with_file(&["sparkplug", "run", "m.splug"], "[run]\nprompt = \"a\"\n\nprompt_file = \"b\"\n").map(|_| ()).unwrap_err();
        assert_eq!(e, "FILE:4: `prompt_file` cannot be used with `prompt` (line 2)");
        // A boolean that is off excludes nothing.
        assert!(with_file(&["sparkplug", "convert"], "[convert]\ndry_run = false\nverify = \"a.splug\"\n").is_ok());
        assert!(with_file(&["sparkplug", "convert"], "[convert]\ndry_run = true\nverify = \"a.splug\"\n").is_err());
    }

    #[test]
    fn what_a_flag_requires_the_file_may_supply() {
        let argv = |rest: &[&'static str]| [&["sparkplug", "bench"], rest].concat();
        assert!(with_file(&argv(&["--suite", "decode"]), "[bench]\nurl = \"http://h:1\"\n").is_ok(), "required unless --url is there");
        assert!(with_file(&argv(&["m.splug"]), "[bench]\nsuite = \"decode\"\nseeds = [1, 2]\n").is_ok());
        let e = with_file(&argv(&["--suite", "decode"]), "[bench]\nseeds = [1]\n").map(|_| ()).unwrap_err();
        assert!(e.contains("<ARTIFACT.splug>"), "{e}");
    }

    /// Whichever command runs, the whole file is checked, and the error names the line.
    #[test]
    fn a_mistake_anywhere_in_the_file_is_an_error_with_its_line() {
        for (file, says) in [
            ("[serve]\nmax_contxt = 1", "FILE:2: there is no key `max_contxt` in [serve]; did you mean `max_context`?"),
            ("[serve]\n\nmax-context = 1", "FILE:3: there is no key `max-context` in [serve]; did you mean `max_context`?"),
            ("[bench]\npasses = 1", "FILE:2: there is no key `passes` in [bench]; did you mean `warm_passes`?"),
            ("[run]\nport = 1", "FILE:2: there is no key `port` in [run]; it belongs in [serve]"),
            ("port = 1", "FILE:1: there is no key `port` above the first table; it belongs in [serve]"),
            ("mtp_k = 1", "it belongs in [serve] or [run] or [bench]"),
            ("nonsense = 1", "only log_level, log_format, color can stand there"),
            ("config = \"other.toml\"", "there is no key `config`"),
            ("[serve]\nmodel = \"m.splug\"", "FILE:2: there is no key `model` in [serve]; the file to load is `artifact`"),
            ("[serve]\nqqqqqq = 1", "the keys are the flags of `sparkplug serve --help`"),
            ("[server]\nport = 1", "FILE:2: no command has a table [server]: there are [serve], [run], [bench], [convert]"),
            ("[bench]\nsuite = \"decoding\"", "FILE:2: suite: \"decoding\" is not a value it takes: it is one of decode, prefill"),
            ("[serve]\nport = 70000", "FILE:2: port: \"70000\" is not a value it takes: 70000 is not in 0..=65535"),
            ("[serve]\nmtp_k = 8", "8 is not in 0..=7"),
            ("[serve]\nmax_context = \"many\"", "invalid digit"),
            ("[serve]\ncheckpoint_budget = \"4GB\"", "is not a size"),
            ("[serve]\nport = [1, 2]", "FILE:2: port: it takes one value, not a list"),
            ("[serve]\nserved_model_name = []", "the list is empty"),
            ("[serve]\nserved_model_name = [\"a\"]\nrouter_unpruned_blocks = [1, \"x\"]", "FILE:3: router_unpruned_blocks: \"x\""),
            ("[serve]\nwarmup = \"yes\"", "FILE:2: warmup: true or false (1 or 0)"),
            ("[serve]\nwarmup = 2", "true or false"),
            ("[serve]\nport 8000", "FILE:2: `port` needs a value"),
        ] {
            let e = refused(file);
            assert!(e.contains(says), "{file:?}: {e}");
        }
    }

    /// Every flag of every command can be written in the file: a value its own default shows to be
    /// one, or `true`. The list is clap's, so a new flag is covered the day it is added. One that shows
    /// no value and refuses the `1` given for want of a better is found, and was asked.
    #[test]
    fn every_flag_has_a_key() {
        let root = Cli::command();
        let mut checked = 0;
        for command in tables(&root) {
            for arg in command.get_arguments().chain(globals(&root)) {
                let default = arg.get_default_values().first().and_then(|v| v.to_str());
                let quoted = default.map(|v| format!("{v:?}"));
                let value = match arg.get_action() {
                    ArgAction::SetTrue => "true".to_string(),
                    _ => match arg.get_possible_values().first() {
                        Some(v) => format!("{:?}", v.get_name()),
                        None => quoted.unwrap_or_else(|| "\"1\"".into()),
                    },
                };
                let source = format!("[{}]\n{} = {value}\n", command.get_name(), key_of(arg));
                let entry = toml::parse(&source).unwrap().remove(0);
                match Setting::new(&root, entry) {
                    Ok(setting) => {
                        assert_eq!((setting.arg.get_id(), setting.flags.len()), (arg.get_id(), 1), "{source}");
                        checked += 1;
                    }
                    Err((_, says)) => assert!(value == "\"1\"" && says.contains("is not a value it takes"), "{source}: {says}"),
                }
            }
        }
        assert!(checked > 100, "{checked} flags");
    }

    /// Whoever has a broken file, or none where the variable points, can still ask for help.
    #[test]
    fn help_and_version_need_no_file() {
        for argv in [&["sparkplug", "--help"][..], &["sparkplug", "serve", "--help"], &["sparkplug", "--version"]] {
            for file in ["[serve]\nport = 1\n", "not a config"] {
                let text = with_file(argv, file).map(|_| ()).unwrap_err();
                assert!(text.contains("Usage: sparkplug") || text.starts_with("sparkplug 0."), "{argv:?}: {text}");
            }
        }
    }

    #[test]
    fn the_log_line_names_keys_and_never_values() {
        let p = with_file(&["sparkplug", "serve", "m.splug", "--port", "1"], "[serve]\nport = 2\napi_key = \"s3cret\"\n[run]\nraw = true\n").ok().unwrap();
        let applied = p.file.unwrap();
        assert_eq!(applied, Applied { table: "serve".into(), used: vec!["api_key".into()], overridden: vec![] });
        assert_eq!(applied.summary(), "[serve] sets api_key");
        let applied = Applied { overridden: vec![("host".into(), "SPARKPLUG_HOST".into())], ..applied };
        assert_eq!(applied.summary(), "[serve] sets api_key; the environment overrides host (SPARKPLUG_HOST)");
        assert_eq!(Applied { table: "run".into(), ..Default::default() }.summary(), "[run] sets nothing");
        // Without a file, nothing is said and nothing changes.
        assert!(resolve(["sparkplug", "serve", "m.splug"].map(OsString::from).into()).ok().unwrap().file.is_none());
    }
}
