//! Random schemas and random texts: the grammar accepts exactly the JSON texts of the values that
//! conform, however they are written and however they are cut into tokens, and never leads into a
//! dead end.
mod common;

use common::*;
use serde_json::Value as Schema;
use sparkplug_grammar::*;
use std::sync::Arc;

/// Random schemas that have a grammar. Some have none: no value conforms, or a reference goes in
/// circles. `GRAMMAR_FUZZ=n` tries n times as many, and `GRAMMAR_SEED` others.
fn schemas(seed: u64, count: usize) -> impl Iterator<Item = (Schema, Arc<Grammar>, Rng)> {
    let number = |name: &str| std::env::var(name).ok().map(|v| v.parse::<u64>().expect("a number"));
    let count = count * number("GRAMMAR_FUZZ").unwrap_or(1) as usize;
    let mut rng = Rng(seed + 1000 * number("GRAMMAR_SEED").unwrap_or(0));
    let mut refused = 0;
    std::iter::from_fn(move || loop {
        let schema = document(&mut rng);
        match Grammar::json_schema(&schema.to_string(), &GrammarOptions::complete()) {
            Ok(grammar) => return Some((schema, Arc::new(grammar), Rng(rng.next()))),
            Err(SchemaError { reason: Reason::Unsatisfiable | Reason::Circular | Reason::TooComplex, .. }) => refused += 1,
            Err(e) => panic!("{e}: {schema}"),
        }
        assert!(refused < 20 * count + 1000);
    })
    .take(count)
}

#[test]
fn a_text_is_accepted_if_and_only_if_its_value_conforms() {
    let (mut accepted, mut refused) = (0, 0);
    for (schema, grammar, mut rng) in schemas(1, 3000) {
        let start = GrammarState::new(&grammar);
        for round in 0..24 {
            let mut doc = value(&mut rng, &schema, &schema, 6);
            for _ in 0..round % 3 {
                mutate(&mut rng, &mut doc);
            }
            let mut text = vec![];
            write(&mut rng, &doc, &mut text);
            // Now and then the text itself is damaged.
            if round % 8 == 7 {
                let at = rng.below(text.len());
                match rng.below(3) {
                    0 => drop(text.remove(at)),
                    1 => text.insert(at, *rng.pick(b"\"\\{}[],:0 e-.\x80a")),
                    _ => text[at] = *rng.pick(b"\"\\{}[],:0 e-.\x80a"),
                }
            }
            let Some(want) = should_accept(&schema, &text) else { continue };
            let mut state = start.fork();
            let got = cut(&mut rng, &text).into_iter().all(|piece| state.advance(piece)) && state.end();
            assert_eq!(got, want, "{}\nfor {schema}", String::from_utf8_lossy(&text));
            if want {
                accepted += 1;
                serde_json::from_slice::<Schema>(&text).expect("what is accepted is JSON");
            } else {
                refused += 1;
            }
        }
    }
    println!("{accepted} texts accepted, {refused} refused");
    assert!(accepted > 20_000 && refused > 20_000, "accepted {accepted}, refused {refused}");
}

/// The bytes that may follow.
fn following(state: &mut GrammarState) -> Vec<u8> {
    let here = state.checkpoint();
    (0..=255)
        .filter(|b| {
            let follows = state.advance(&[*b]);
            state.rollback(&here);
            follows
        })
        .collect()
}

/// The bytes since the quote, if the text ends inside a string.
fn open_string(text: &[u8]) -> Option<&[u8]> {
    let (mut string, mut escaped) = (None, false);
    for (i, b) in text.iter().enumerate() {
        match string {
            Some(_) if !escaped && *b == b'"' => string = None,
            None if *b == b'"' => string = Some(i + 1),
            _ => {}
        }
        escaped = string.is_some() && !escaped && *b == b'\\';
    }
    string.map(|from| &text[from..])
}

/// Ends a text that has been begun. It knows the grammar only by asking what may follow, and it
/// never takes a step back: where there are no dead ends, whatever may follow leads to an end. The
/// nesting is limited, so that this end is near.
struct Finisher<'a> {
    state: &'a mut GrammarState,
    text: Vec<u8>,
    /// Names and strings of the schemas, and values that fit most of them, as JSON.
    strings: Vec<Vec<u8>>,
    scalars: Vec<Vec<u8>>,
}

impl<'a> Finisher<'a> {
    fn new(schema: &Schema, state: &'a mut GrammarState, text: Vec<u8>) -> Finisher<'a> {
        let mut strings: Vec<Vec<u8>> = WORDS.iter().map(|w| serde_json::to_vec(w).unwrap()).collect();
        // First the names that some object must have.
        let mut required = vec![];
        collect_required(schema, &mut required);
        strings.sort_by_key(|s| !required.contains(s));
        let mut scalars: Vec<Vec<u8>> = ["null", "true", "false", "0", "1", "-1"].map(|s| s.as_bytes().to_vec()).to_vec();
        scalars.extend(strings.iter().cloned());
        scalars.extend((2..9).map(|n| format!("\"{}\"", "a".repeat(n)).into_bytes()));
        // Numbers at, next to and between those of the schema.
        let mut numbers = vec![];
        collect_numbers(schema, &mut numbers);
        numbers.sort_by(f64::total_cmp);
        for (i, n) in numbers.iter().enumerate() {
            let near = [*n, n + 1.0, n - 1.0, n + 0.5, n - 0.5, n + 0.001, n - 0.001, (n + numbers.get(i + 1).unwrap_or(n)) / 2.0, n.ceil(), n.floor()];
            scalars.extend(near.iter().map(|n| n.to_string().into_bytes()));
        }
        Finisher { state, text, strings, scalars }
    }

    /// Takes the bytes, with a space before them if that is what it takes.
    fn take(&mut self, bytes: &[u8]) -> bool {
        for space in [&b""[..], b" "] {
            let with_space = [space, bytes].concat();
            if self.state.advance(&with_space) {
                self.text.extend(with_space);
                return true;
            }
        }
        false
    }

    /// What `question` says, without going there.
    fn ask(&mut self, question: impl FnOnce(&mut Self) -> bool) -> bool {
        let (here, len) = (self.state.checkpoint(), self.text.len());
        let answer = question(self);
        self.state.rollback(&here);
        self.text.truncate(len);
        answer
    }

    /// Goes on with `attempt`, or not at all.
    fn attempt(&mut self, attempt: impl FnOnce(&mut Self) -> bool) -> bool {
        let (here, len) = (self.state.checkpoint(), self.text.len());
        let done = attempt(self);
        if !done {
            self.state.rollback(&here);
            self.text.truncate(len);
        }
        done
    }

    /// Whether a value can have ended here. Of a number only the next byte tells.
    fn is_after_value(&mut self) -> bool {
        self.state.can_end() || [b",", b"]", b"}"].iter().any(|b| self.ask(|f| f.state.advance(&b[..])))
    }

    fn scalar(&mut self) -> bool {
        (0..self.scalars.len()).any(|i| {
            let scalar = self.scalars[i].clone();
            self.attempt(|f| f.take(&scalar) && f.is_after_value())
        })
    }

    /// How far a value that has not begun is from its end: a scalar, an empty container, or more.
    fn effort(&mut self) -> usize {
        match () {
            _ if self.ask(|f| f.scalar()) => 0,
            _ if self.ask(|f| f.take(b"[]") || f.take(b"{}")) => 1,
            _ => 2,
        }
    }

    fn value(&mut self) -> bool {
        self.scalar()
            || self.take(b"[]")
            || self.take(b"{}")
            || (self.take(b"[") || self.take(b"{") || self.search(b"-0123456789.e", 6, 5000, &|f| f.is_after_value())) && {
                // Of a container only the bracket is there.
                matches!(self.text.last(), Some(b'0'..=b'9')) || self.close(true)
            }
    }

    /// An item, or a member with the name that is soonest done.
    fn part(&mut self) -> bool {
        let mut best = (3, None);
        for i in 0..self.strings.len() {
            let name = self.strings[i].clone();
            let mut effort = 3;
            self.ask(|f| {
                let named = f.take(&name) && f.take(b":");
                if named {
                    effort = f.effort();
                }
                named
            });
            if effort < best.0 {
                best = (effort, Some(name));
            }
        }
        match best.1 {
            Some(name) => self.take(&name) && self.take(b":") && self.value(),
            None => self.value(),
        }
    }

    /// What is missing in the innermost container, and its end. No generated schema asks for more
    /// than a few items or for as many members as this; what goes on is a `oneOf` that no end can
    /// satisfy any more.
    fn close(&mut self, empty: bool) -> bool {
        for i in 0..60 {
            if self.take(b"]") || self.take(b"}") {
                return true;
            }
            if !(empty && i == 0 || self.take(b",")) || !self.part() {
                return false;
            }
        }
        false
    }

    /// The rest of a token that has been begun.
    fn token(&mut self) -> bool {
        if open_string(&self.text).is_some() {
            // First to the end of a character: after a backslash, eleven bytes of a surrogate pair.
            let bytes: Vec<u8> = b"\\u0123456789abcdefnrt\"".iter().copied().chain(0x80..=0xbf).collect();
            return self.search(&bytes, 11, 300, &|f| f.string());
        }
        match self.text.last() {
            Some(b) if b"0123456789+-.E".contains(b) || self.text.ends_with(b"e") && !self.text.ends_with(b"true") && !self.text.ends_with(b"false") => {
                self.search(b"e-+0123456789.", 6, 5000, &|f| f.is_after_value())
            }
            _ => {
                while let Some(b) = b"ruelsa".iter().copied().find(|b| self.state.advance(&[*b])) {
                    self.text.push(b);
                }
                true
            }
        }
    }

    /// The rest of a string that is between two characters: as a known one, or as any.
    fn string(&mut self) -> bool {
        let Some(so_far) = open_string(&self.text) else { return self.after_string() };
        let so_far = [b"\"", so_far, b"\""].concat();
        let Ok(so_far) = serde_json::from_slice::<String>(&so_far) else { return false };
        let known = self.scalars.iter().filter_map(|s| serde_json::from_slice::<String>(s).ok());
        let mut rests: Vec<String> = known.filter_map(|s| s.strip_prefix(&so_far).map(String::from)).collect();
        rests.extend((0..8).map(|n| "a".repeat(n)));
        rests.iter().any(|rest| self.attempt(|f| f.take(&serde_json::to_vec(rest).unwrap()[1..]) && f.after_string()))
    }

    /// A string has ended, and it can be a value or a name.
    fn after_string(&mut self) -> bool {
        self.is_after_value() || self.attempt(|f| f.take(b":"))
    }

    /// Breadth first over up to `most` of the bytes, until `done`.
    fn search(&mut self, bytes: &[u8], most: usize, width: usize, done: &dyn Fn(&mut Self) -> bool) -> bool {
        let mut front = vec![vec![]];
        for _ in 0..=most {
            let mut next = vec![];
            for so_far in &front {
                let found = self.attempt(|f| {
                    f.text.extend(so_far);
                    f.state.advance(so_far) && done(f)
                });
                if found {
                    return true;
                }
                let here = self.state.checkpoint();
                for b in bytes {
                    let longer = [&so_far[..], &[*b]].concat();
                    if self.state.advance(&longer) {
                        next.push(longer);
                    }
                    self.state.rollback(&here);
                }
            }
            next.truncate(width);
            front = next;
        }
        false
    }

    /// One step outwards from wherever the text is between two tokens.
    fn step(&mut self) -> bool {
        let last = self.text.iter().rev().find(|b| !b.is_ascii_whitespace()).copied();
        match last {
            None | Some(b':') => self.value(),
            Some(b'[' | b'{') => self.close(true),
            Some(b',') => self.part(),
            Some(b'"') if self.take(b":") => self.value(),
            _ => self.close(false),
        }
    }

    fn finish(mut self) -> Result<Vec<u8>, Vec<u8>> {
        let mut going = self.token();
        while going && !self.state.end() {
            going = self.step();
        }
        if going {
            Ok(self.text)
        } else {
            Err(self.text)
        }
    }
}

fn collect_required(schema: &Schema, out: &mut Vec<Vec<u8>>) {
    match schema {
        Schema::Array(items) => items.iter().for_each(|s| collect_required(s, out)),
        Schema::Object(members) => {
            for (keyword, s) in members {
                match s {
                    Schema::Array(names) if keyword == "required" => out.extend(names.iter().map(|n| serde_json::to_vec(n).unwrap())),
                    _ => collect_required(s, out),
                }
            }
        }
        _ => {}
    }
}

fn collect_numbers(schema: &Schema, out: &mut Vec<f64>) {
    match schema {
        Schema::Number(n) => out.extend(n.as_f64()),
        Schema::Array(items) => items.iter().for_each(|s| collect_numbers(s, out)),
        Schema::Object(members) => members.values().for_each(|s| collect_numbers(s, out)),
        _ => {}
    }
}

/// Writes at random what the grammar allows, and then what ends the text. The error is a text
/// that could not be ended.
fn walk(schema: &Schema, state: &mut GrammarState, rng: &mut Rng, freely: usize) -> Result<Vec<u8>, Vec<u8>> {
    let mut text = vec![];
    for _ in 0..freely {
        let next = following(state);
        let ends = state.can_end();
        if next.is_empty() && !ends {
            return Err(text);
        }
        if ends && (next.is_empty() || rng.one_in(8)) {
            assert!(state.end());
            return Ok(text);
        }
        // Uniform choices would be mostly letters.
        let telling: Vec<u8> = next.iter().copied().filter(|b| b"\"{}[],:\\0123456789-.eutfn".contains(b)).collect();
        let byte = if telling.is_empty() || rng.one_in(3) { *rng.pick(&next) } else { *rng.pick(&telling) };
        assert!(state.advance(&[byte]));
        text.push(byte);
    }
    Finisher::new(schema, state, text).finish()
}

#[test]
fn whatever_the_grammar_allows_ends_in_a_conforming_value() {
    let (mut walks, mut stuck) = (0, 0);
    for (i, (schema, _, mut rng)) in schemas(2, 1500).enumerate() {
        let max_depth = 3 + rng.below(3) as u16;
        let mut narrow = GrammarOptions { max_depth, ..GrammarOptions::canonical() };
        if i % 3 == 1 {
            narrow = GrammarOptions { whitespace: Whitespace::AtMost(1), order: MemberOrder::Any, ..narrow };
        }
        for options in [GrammarOptions { max_depth, ..GrammarOptions::complete() }, narrow] {
            // There may be no value so shallow, or none without a member that is not declared.
            let Ok(grammar) = Grammar::json_schema(&schema.to_string(), &options) else { continue };
            let grammar = Arc::new(grammar);
            for _ in 0..3 {
                let mut state = GrammarState::new(&grammar);
                let freely = rng.below(60);
                match walk(&schema, &mut state, &mut rng, freely) {
                    Ok(text) => {
                        assert_ne!(should_accept(&schema, &text), Some(false), "{}\nfor {schema}", String::from_utf8_lossy(&text));
                        serde_json::from_slice::<Schema>(&text).expect("what is accepted is JSON");
                        walks += 1;
                    }
                    Err(text) => {
                        assert!(!grammar.is_free_of_dead_ends(), "stuck after {}\nfor {schema}", String::from_utf8_lossy(&text));
                        stuck += 1;
                    }
                }
            }
        }
    }
    println!("{walks} texts written by the grammar, {stuck} that could not be ended");
    assert!(walks > 8000 && stuck < walks / 50, "{walks} walks, {stuck} stuck");
}
