//! Writes the rest of a JSON text that a grammar has let someone begin.
#![allow(dead_code)]

use crate::common::*;
use serde_json::Value as Schema;
use sparkplug_grammar::*;

/// The bytes that may follow.
pub fn following(state: &mut GrammarState) -> Vec<u8> {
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
pub fn open_string(text: &[u8]) -> Option<&[u8]> {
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
pub struct Finisher<'a> {
    pub state: &'a mut GrammarState,
    pub text: Vec<u8>,
    /// Names and strings of the schemas, and values that fit most of them, as JSON.
    pub strings: Vec<Vec<u8>>,
    pub scalars: Vec<Vec<u8>>,
    /// What stands after the value, if the text goes on there.
    after: &'static [u8],
}

impl<'a> Finisher<'a> {
    pub fn new(schema: &Schema, state: &'a mut GrammarState, text: Vec<u8>, after: &'static [u8]) -> Finisher<'a> {
        // First the names that some object must have.
        let mut strings: Vec<Vec<u8>> = vec![];
        let mut required = vec![];
        collect_required(schema, &mut required);
        let mut others = vec![];
        collect_strings(schema, &mut others);
        for name in required.into_iter().chain(WORDS.iter().map(|w| serde_json::to_vec(w).unwrap())).chain(others) {
            if !strings.contains(&name) {
                strings.push(name);
            }
        }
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
        Finisher { state, text, strings, scalars, after }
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
    pub fn ask(&mut self, question: impl FnOnce(&mut Self) -> bool) -> bool {
        let (here, len) = (self.state.checkpoint(), self.text.len());
        let answer = question(self);
        self.state.rollback(&here);
        self.text.truncate(len);
        answer
    }

    /// Goes on with `attempt`, or not at all.
    pub fn attempt(&mut self, attempt: impl FnOnce(&mut Self) -> bool) -> bool {
        let (here, len) = (self.state.checkpoint(), self.text.len());
        let done = attempt(self);
        if !done {
            self.state.rollback(&here);
            self.text.truncate(len);
        }
        done
    }

    /// Whether a value can have ended here. Of a number only the next byte tells.
    pub fn is_after_value(&mut self) -> bool {
        self.state.can_end() || [b",", b"]", b"}", self.after].iter().any(|b| !b.is_empty() && self.ask(|f| f.state.advance(b)))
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

    pub fn value(&mut self) -> bool {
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
    /// than a few items or for as many members as this, though all other names may come before the
    /// one that must; what goes on is a `oneOf` that no end can satisfy any more.
    fn close(&mut self, empty: bool) -> bool {
        for i in 0..60 + self.strings.len() {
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
    pub fn token(&mut self) -> bool {
        if open_string(&self.text).is_some() {
            // First to the end of a character: after a backslash, eleven bytes of a surrogate pair.
            let bytes: Vec<u8> = b"\\u0123456789abcdefnrt\"".iter().copied().chain(0x80..=0xbf).collect();
            return self.search(&bytes, 11, 300, &|f| f.string());
        }
        match self.text.last() {
            Some(b) if b"0123456789+-.E".contains(b) || self.text.ends_with(b"e") && !self.text.ends_with(b"true") && !self.text.ends_with(b"false") => {
                // A number that began as 0 is between 100 and 101 as 0.1005e3.
                self.search(b"e-+0123456789.", 9, 5000, &|f| f.is_after_value())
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
    pub fn search(&mut self, bytes: &[u8], most: usize, width: usize, done: &dyn Fn(&mut Self) -> bool) -> bool {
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

    /// Writes the rest of the value, up to what stands after it.
    pub fn finish_before(&mut self) -> bool {
        let mut going = self.text.is_empty() || self.token();
        while going && !self.is_over() {
            going = self.step();
        }
        going
    }

    fn is_over(&mut self) -> bool {
        self.state.end() || !self.after.is_empty() && self.ask(|f| f.state.advance(f.after))
    }

    /// One step outwards from wherever the text is between two tokens.
    pub fn step(&mut self) -> bool {
        let last = self.text.iter().rev().find(|b| !b.is_ascii_whitespace()).copied();
        match last {
            None | Some(b':') => self.value(),
            Some(b'[' | b'{') => self.close(true),
            Some(b',') => self.part(),
            Some(b'"') if self.take(b":") => self.value(),
            _ => self.close(false),
        }
    }

    pub fn finish(mut self) -> Result<Vec<u8>, Vec<u8>> {
        if self.finish_before() {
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

/// All that is a string or a name anywhere in the schema, its constants among them.
fn collect_strings(schema: &Schema, out: &mut Vec<Vec<u8>>) {
    match schema {
        Schema::String(s) => out.push(serde_json::to_vec(s).unwrap()),
        Schema::Array(items) => items.iter().for_each(|s| collect_strings(s, out)),
        Schema::Object(members) => members.iter().for_each(|(name, s)| {
            out.push(serde_json::to_vec(name).unwrap());
            collect_strings(s, out);
        }),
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
