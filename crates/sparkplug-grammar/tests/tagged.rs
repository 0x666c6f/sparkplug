//! Arguments between tags: a call is let through if and only if what its reader makes of it conforms,
//! the masks say the same as the automaton, and whatever they let through can be ended.
mod common;
#[path = "common/finisher.rs"]
mod finisher;
#[path = "common/tagged.rs"]
mod tagged;
#[path = "common/unions.rs"]
mod unions;
#[path = "common/wide.rs"]
mod wide;

use common::*;
use finisher::*;
use serde_json::{json, Value as Schema};
use sparkplug_grammar::*;
use std::sync::Arc;
use tagged::*;
use unions::union;
use wide::wide;

/// `GRAMMAR_FUZZ=n` tries n times as many schemas, and `GRAMMAR_SEED` others.
fn setting(name: &str, default: usize) -> usize {
    std::env::var(name).map_or(default, |v| v.parse().expect("a number"))
}

/// The parameters of a tool for one of the forms, with their grammar.
type Tool = (&'static Form, Schema, Arc<Grammar>, Rng);

/// Random parameters of tools for each of the forms.
fn tools(seed: u64, count: usize, parameters: impl Fn(&mut Rng) -> Schema, options: impl Fn(&mut Rng) -> GrammarOptions) -> impl Iterator<Item = Tool> {
    let count = count * setting("GRAMMAR_FUZZ", 1);
    let mut rng = Rng(seed + 1000 * setting("GRAMMAR_SEED", 0) as u64);
    let (mut refused, mut unwritable, mut n) = (0, 0, 0);
    std::iter::from_fn(move || loop {
        let schema = parameters(&mut rng);
        let form = FORMS[n % 2];
        match Grammar::tagged_arguments(&schema.to_string(), &options(&mut rng), form.tags) {
            Ok(grammar) => {
                n += 1;
                return Some((form, schema, Arc::new(grammar), Rng(rng.next())));
            }
            Err(SchemaError { reason: Reason::Unsatisfiable | Reason::Circular | Reason::TooComplex, .. }) => refused += 1,
            Err(SchemaError { reason: Reason::Unwritable(_), .. }) => unwritable += 1,
            Err(e) => panic!("{e}: {schema}"),
        }
        assert!(refused < 20 * count + 1000 && unwritable < count + 100, "{refused} refused and {unwritable} unwritable of {n}");
    })
    .take(count)
}

/// Parameters of a tool, or many sets of them.
fn one_or_many(rng: &mut Rng) -> Schema {
    if rng.one_in(12) {
        wide(rng)
    } else {
        parameters(rng)
    }
}

/// Whether the grammar takes a text, cut at random.
fn takes_cut(rng: &mut Rng, start: &GrammarState, text: &[u8]) -> bool {
    let mut state = start.fork();
    cut(rng, text).into_iter().all(|piece| state.advance(piece)) && state.end()
}

#[test]
fn a_call_is_accepted_if_and_only_if_what_is_read_conforms() {
    let (mut accepted, mut refused, mut unsure) = ([0, 0], [0, 0], 0);
    for (form, schema, grammar, mut rng) in tools(1, 6000, one_or_many, |_| GrammarOptions::complete()) {
        let start = GrammarState::new(&grammar);
        for round in 0..24 {
            let mut arguments = value(&mut rng, &schema, &schema, 6);
            for _ in 0..round % 3 {
                mutate(&mut rng, &mut arguments);
            }
            if rng.one_in(4) {
                tell(&mut rng, &mut arguments);
            }
            let Doc::Object(members) = &arguments else { continue };
            // The reader finds JSON wherever there is a value that is no string.
            let judge = |doc: &Doc| Validator::new(&schema).judge(&schema, doc) == Some(true) && doc.names_are_unique();
            if judge(&arguments) {
                for (name, value) in members.iter().filter(|(_, value)| !matches!(value, Doc::String(_))) {
                    let text = String::from_utf8(write_bare(&mut rng, value)).unwrap();
                    assert!(grammar.argument(name).is_json(&text), "{text} of {name:?} in {schema}");
                }
            }
            let mut text = write_call(&mut rng, form, &arguments);
            if round % 8 == 7 {
                let at = rng.below(text.len());
                let telling = b"\"\\{}[],:0 e-.\x80a\n\r<>/&;";
                match rng.below(3) {
                    0 => drop(text.remove(at)),
                    1 => text.insert(at, *rng.pick(telling)),
                    _ => text[at] = *rng.pick(telling),
                }
            }
            let got = takes_cut(&mut rng, &start, &text);
            let (want, sure) = should_accept_call(form, &grammar, &schema, &text);
            assert!(if sure { got == want } else { want || !got }, "{got} for\n{}\nof {schema}", String::from_utf8_lossy(&text));
            let of = form.tags as usize;
            unsure += !sure as usize;
            if got {
                accepted[of] += 1;
            } else {
                refused[of] += 1;
            }
        }
    }
    println!("{accepted:?} calls accepted, {refused:?} refused, {unsure} with names of which only one side is known");
    assert!(accepted.iter().chain(&refused).all(|n| *n > 10_000), "{accepted:?} accepted, {refused:?} refused");
}

/// Where the text of a call is.
#[derive(Debug, PartialEq)]
enum Place<'t> {
    /// In what stands between names and values.
    Between,
    /// In a name, or in the value of the argument with this name, after so much of it.
    Name(&'t [u8]),
    Value(&'t [u8], &'t [u8]),
}

fn split<'t>(text: &'t [u8], at: &str) -> Option<(&'t [u8], &'t [u8])> {
    let n = text.windows(at.len()).position(|w| w == at.as_bytes())?;
    Some((&text[..n], &text[n + at.len()..]))
}

fn place<'t>(form: &Form, text: &'t [u8]) -> Place<'t> {
    let mut rest = text;
    loop {
        let Some(after) = rest.strip_prefix(form.open.as_bytes()) else { return Place::Between };
        let Some((name, after)) = split(after, &form.opened[..1]) else { return Place::Name(after) };
        let Some(value) = after.strip_prefix(&form.opened.as_bytes()[1..]) else { return Place::Between };
        // From the line end of the tag on, if the tag after the value begins with one.
        let from = text.len() - value.len() - form.begun();
        let Some((_, after)) = split(&text[from..], form.closes[0]) else { return Place::Value(name, value) };
        let Some(after) = after.strip_prefix(b"\n") else { return Place::Between };
        rest = after;
    }
}

/// Writes the rest of a call that has been begun, asking only what may follow and never taking a step
/// back.
struct Ender<'a> {
    form: &'static Form,
    schema: &'a Schema,
    state: &'a mut GrammarState,
    text: Vec<u8>,
    /// Names as they are spelled, and the texts of values.
    names: Vec<Vec<u8>>,
    texts: Vec<Vec<u8>>,
}

impl<'a> Ender<'a> {
    fn new(form: &'static Form, schema: &'a Schema, state: &'a mut GrammarState, text: Vec<u8>) -> Ender<'a> {
        let known = Finisher::new(schema, state, vec![], b"");
        let plain = |s: &Vec<u8>| serde_json::from_slice::<String>(s).ok();
        let mut names: Vec<Vec<u8>> = known.strings.iter().filter_map(plain).chain(declared_names(schema)).map(|n| form.spelled(&n).into_bytes()).collect();
        names.extend((1..9).map(|n| b"z".repeat(n)));
        let mut texts: Vec<Vec<u8>> = known.scalars.iter().map(|s| plain(s).map_or(s.clone(), String::into_bytes)).collect();
        texts.extend(spelled_out(schema).into_iter().map(String::into_bytes));
        texts.extend([&b"{}"[..], b"[]"].map(<[u8]>::to_vec));
        Ender { form, schema, state, text, names, texts }
    }

    fn take(&mut self, bytes: &[u8]) -> bool {
        let taken = self.state.advance(bytes);
        if taken {
            self.text.extend(bytes);
        }
        taken
    }

    fn can_take(&mut self, bytes: &[u8]) -> bool {
        let here = self.state.checkpoint();
        let can = self.state.advance(bytes);
        self.state.rollback(&here);
        can
    }

    fn close(&self) -> Vec<u8> {
        [self.form.closes[0].as_bytes(), b"\n"].concat()
    }

    /// How far a value that has not begun is from its end.
    fn effort(&mut self, name: &[u8]) -> usize {
        let before = [name, self.form.opened.as_bytes()].concat();
        if !self.can_take(&before) {
            return 3;
        }
        let close = self.close();
        match (0..self.texts.len()).any(|i| self.can_take(&[&before, &self.texts[i][..], &close].concat())) {
            true => 0,
            false => 1 + !(self.can_take(&[&before[..], b"["].concat())) as usize,
        }
    }

    /// The rest of the name, if it need not be a declared one, and else of the one that is soonest done.
    fn name(&mut self, so_far: &[u8]) -> bool {
        let mut rests: Vec<Vec<u8>> = self.names.iter().filter_map(|n| n.strip_prefix(so_far).map(<[u8]>::to_vec)).collect();
        rests.extend((0..9).map(|n| b"z".repeat(n)));
        let mut efforts: Vec<(usize, usize)> = (0..rests.len()).map(|i| (self.effort(&rests[i]), i)).collect();
        efforts.sort();
        let (effort, best) = efforts[0];
        effort < 3 && self.take(&[&rests[best], self.form.opened.as_bytes()].concat())
    }

    /// The rest of a value, and the tag after it.
    fn value(&mut self, so_far: &[u8]) -> bool {
        let close = self.close();
        let mut rests: Vec<Vec<u8>> = self.texts.iter().filter_map(|t| t.strip_prefix(so_far).map(<[u8]>::to_vec)).collect();
        rests.extend((0..9).map(|n| b"a".repeat(n)));
        rests.iter_mut().for_each(|rest| rest.extend(&close));
        // Some of the tag may be there.
        let own = [&self.form.opened.as_bytes()[2 - self.form.begun()..], so_far].concat();
        rests.extend((1..close.len()).filter(|n| own.ends_with(&close[..*n])).map(|n| close[n..].to_vec()));
        if rests.iter().any(|rest| self.take(rest)) {
            return true;
        }
        // A number that must be near another one, or a container.
        let after: &'static [u8] = if self.form.begun() > 0 { b"\n</parameter>\n" } else { b"</atem:parameter>\n" };
        let is_json =
            matches!(so_far.first(), Some(b'{' | b'[')) && self.state.grammar().argument(&self.named()).may_be_json(if so_far[0] == b'{' { "{" } else { "[" });
        let mut inner = Finisher::new(self.schema, self.state, so_far.to_vec(), after);
        let done = if is_json || so_far.is_empty() && !inner.search(b"-0123456789.", 5, 3000, &|f| f.is_after_value()) {
            inner = Finisher::new(self.schema, self.state, so_far.to_vec(), after);
            inner.finish_before()
        } else {
            so_far.is_empty() || inner.search(b"e-+0123456789.", 6, 5000, &|f| f.is_after_value())
        };
        let text = inner_text(inner);
        self.text.extend(&text[so_far.len()..]);
        done && self.take(&close)
    }

    /// The name of the argument that the text is in.
    fn named(&self) -> String {
        match place(self.form, &self.text) {
            Place::Value(name, _) => self.form.name(std::str::from_utf8(name).unwrap()),
            _ => String::new(),
        }
    }

    /// The rest of a character that has been begun, so that a name or a value can go on after it.
    fn character(&mut self) -> bool {
        let front = std::str::from_utf8(&self.text).err().map(|e| e.valid_up_to());
        let Some(from) = front else { return true };
        let known: Vec<Vec<u8>> = self.names.iter().chain(&self.texts).cloned().collect();
        let begun = self.text[from..].to_vec();
        // As one of a known text, which may be the only right one, and else as any.
        let of = |text: &Vec<u8>| -> Vec<Vec<u8>> {
            let text = String::from_utf8(text.clone()).unwrap();
            text.chars().map(|c| c.to_string().into_bytes()).filter_map(|c| c.strip_prefix(&begun[..]).map(<[u8]>::to_vec)).collect()
        };
        let mut rests: Vec<Vec<u8>> = known.iter().flat_map(of).collect();
        rests.sort();
        rests.dedup();
        let any = |lead: u8| {
            if lead < 0xe0 {
                1
            } else if lead < 0xf0 {
                2
            } else {
                3
            }
        };
        let missing = any(begun[0]) + 1 - begun.len();
        for bytes in [0x80u8, 0xbf, 0x90, 0xa0, 0x9f] {
            rests.push([&[bytes][..], &[0xa9, 0xa9][..]].concat()[..missing].to_vec());
        }
        let last = (0..rests.len()).filter(|i| self.can_take(&rests[*i])).collect::<Vec<_>>();
        // The one after which there is most to go on with.
        let best = last.into_iter().max_by_key(|i| {
            let here = self.state.checkpoint();
            assert!(self.state.advance(&rests[*i]));
            let ways = following(self.state).len();
            self.state.rollback(&here);
            ways
        });
        best.is_some_and(|i| self.take(&rests[i]))
    }

    fn finish(mut self) -> Result<Vec<u8>, Vec<u8>> {
        // Every name that is soon done comes before one that has to be there and is not.
        for _ in 0..2000 {
            if self.state.end() {
                return Ok(self.text);
            }
            let text = self.text.clone();
            let going = match place(self.form, &text) {
                Place::Between => {
                    // Rather to the end of the call than to another argument.
                    let next = following(self.state);
                    let best = if next.contains(&b'/') { Some(b'/') } else { next.first().copied() };
                    best.is_some_and(|b| self.take(&[b]))
                }
                Place::Name(_) | Place::Value(..) if std::str::from_utf8(&text).is_err() => self.character(),
                Place::Name(so_far) => self.name(so_far),
                Place::Value(_, so_far) => self.value(so_far),
            };
            if !going {
                break;
            }
        }
        Err(self.text)
    }
}

fn inner_text(finisher: Finisher) -> Vec<u8> {
    finisher.text
}

/// Writes at random what the grammar allows, and then what ends the call. The error is a text that could
/// not be ended.
fn walk(form: &'static Form, schema: &Schema, state: &mut GrammarState, rng: &mut Rng, freely: usize) -> Result<Vec<u8>, Vec<u8>> {
    let mut text = vec![];
    let close = [form.closes[0], "\n"].concat().into_bytes();
    let mut aside = state.fork();
    let known = Ender::new(form, schema, &mut aside, vec![]);
    let (names, texts) = (known.names.clone(), known.texts.clone());
    for _ in 0..freely {
        let next = following(state);
        let ends = state.can_end();
        if next.is_empty() && !ends {
            return Err(text);
        }
        if ends {
            assert!(next.is_empty() && state.end());
            return Ok(text);
        }
        // Whole names, values and tags now and then, and else a byte.
        let own = [&form.opened.as_bytes()[2 - form.begun()..], &text].concat();
        let begun = (0..close.len()).rev().find(|n| own.ends_with(&close[..*n])).unwrap_or(0);
        let piece = match rng.below(8) {
            0 => close[begun..].to_vec(),
            1 => close[begun..begun + rng.below(close.len() - begun)].to_vec(),
            2 => [&rng.pick(&names)[..], form.opened.as_bytes()].concat(),
            3 => [&rng.pick(&texts)[..], &close].concat(),
            4 => rng.pick(&texts).clone(),
            _ => vec![],
        };
        if !piece.is_empty() {
            let here = state.checkpoint();
            if state.advance(&piece) {
                text.extend(piece);
                continue;
            }
            state.rollback(&here);
        }
        let telling: Vec<u8> = next.iter().copied().filter(|b| b"\"{}[],:\\0123456789-.eutfn\n\r<>/".contains(b)).collect();
        let byte = if telling.is_empty() || rng.one_in(3) { *rng.pick(&next) } else { *rng.pick(&telling) };
        assert!(state.advance(&[byte]));
        text.push(byte);
    }
    Ender::new(form, schema, state, text).finish()
}

/// Any of the ways a server may ask for a grammar, not nested deeply.
fn some_options(rng: &mut Rng) -> GrammarOptions {
    let max_depth = 4 + rng.below(3) as u16;
    match rng.below(3) {
        0 => GrammarOptions { max_depth, ..GrammarOptions::complete() },
        1 => GrammarOptions { max_depth, ..GrammarOptions::canonical() },
        _ => GrammarOptions { max_depth, whitespace: Whitespace::AtMost(1), order: MemberOrder::Any, ..GrammarOptions::canonical() },
    }
}

/// Walks through calls of the tools. Returns how many were written in each form, and how many could not be
/// ended.
fn walks(tools: impl Iterator<Item = Tool>) -> ([usize; 2], usize) {
    let (mut walks, mut stuck) = ([0, 0], 0);
    for (form, schema, grammar, mut rng) in tools {
        for _ in 0..3 {
            let mut state = GrammarState::new(&grammar);
            let freely = rng.below(60);
            match walk(form, &schema, &mut state, &mut rng, freely) {
                Ok(text) => {
                    let (want, _) = should_accept_call(form, &grammar, &schema, &text);
                    assert!(want, "{}\nfor {schema}", String::from_utf8_lossy(&text));
                    walks[form.tags as usize] += 1;
                }
                Err(text) => {
                    assert!(!grammar.is_free_of_dead_ends(), "stuck after {}\nfor {schema}", String::from_utf8_lossy(&text));
                    stuck += 1;
                }
            }
        }
    }
    println!("{walks:?} calls written by the grammar, {stuck} that could not be ended");
    (walks, stuck)
}

#[test]
fn whatever_may_follow_leads_to_a_call_that_conforms() {
    let (walks, stuck) = walks(tools(2, 3000, parameters, some_options));
    assert!(walks.iter().all(|n| *n > 3500) && stuck < walks[0] / 25, "{walks:?} walks, {stuck} stuck");
}

/// Tools with several sets of arguments that Draft 7 leaves open, and the form of the call does not.
#[test]
fn whatever_may_follow_leads_to_one_of_several_sets_of_arguments() {
    let by_form = |(form, schema, grammar, _): &Tool| {
        let open = Grammar::tagged_arguments(&schema.to_string(), &GrammarOptions::complete(), form.tags);
        grammar.is_free_of_dead_ends() && open.is_ok_and(|open| !open.is_free_of_dead_ends())
    };
    let (walks, stuck) = walks(tools(5, 8000, |rng| union(rng, 1), some_options).filter(by_form));
    assert!(walks.iter().all(|n| *n > 300) && stuck == 0, "{walks:?} walks, {stuck} stuck");
}

/// A vocabulary that is hard on the tags: pieces of calls, parts of tags with something before and after
/// them, names, characters in parts, and long tokens.
fn vocabulary(rng: &mut Rng, form: &Form, schema: &Schema) -> Vec<Vec<u8>> {
    let mut vocab: Vec<Vec<u8>> = (0..=255).map(|b| vec![b]).collect();
    for _ in 0..16 {
        let mut arguments = value(rng, schema, schema, 5);
        if rng.one_in(4) {
            tell(rng, &mut arguments);
        }
        let text = write_call(rng, form, &arguments);
        vocab.extend(cut(rng, &text).into_iter().map(<[u8]>::to_vec));
        let from = rng.below(text.len());
        vocab.push(text[from..text.len().min(from + 5 + rng.below(60))].to_vec());
    }
    let tags = [form.open, form.opened, form.closes[0], form.closes[form.closes.len() - 1], form.end];
    let names: Vec<String> = declared_names(schema).iter().map(|n| form.spelled(n)).chain(["x".to_owned()]).collect();
    for _ in 0..120 {
        let tag = rng.pick(&tags).as_bytes();
        let from = if rng.one_in(2) { 0 } else { rng.below(tag.len()) };
        let to = if rng.one_in(2) { tag.len() } else { from + 1 + rng.below(tag.len() - from) };
        let before = *rng.pick(&["", "", "", "a", "é", "\r", "\n", "1", "-1", "null", "true", "}", "]", "\"}", "<", "</", "12345"]);
        let after = *rng.pick(&["", "", "", "\n", "a", "<", "</", "\n<", "1", "null\n", "{", "{\"", "\r\n"]);
        let after = if rng.one_in(4) { rng.pick(&names).as_str() } else { after };
        vocab.push([before.as_bytes(), &tag[from..to], after.as_bytes()].concat());
    }
    for name in &names {
        vocab.push(format!("{name}{}", form.opened).into_bytes());
        vocab.push(format!("{}{name}{}", form.open, form.opened).into_bytes());
        vocab.push(format!("\n{}{name}", form.open).into_bytes());
    }
    for n in [3, 61, 62, 63, 64, 65, 300] {
        let text = rng.pick(&["x", "é", "\n", " "]).repeat(n);
        vocab.push(format!("{text}{}{}", form.closes[0], rng.pick(&["", "\n", "\n<", "x"])).into_bytes());
        vocab.push(text.into_bytes());
    }
    vocab.push("x".repeat(64).into_bytes());
    let parts: [&[u8]; 16] = [
        b"\xc3",
        b"\xa9",
        b"\xa9\n",
        b"\xa9<",
        b"\xf0\x9f",
        b"\x98\x80",
        b"\x98\x80>",
        b"\x98\x81x\">",
        b"\xe2\x82",
        b"\xac\n</",
        b"\xed\xa0",
        b"\xff",
        b"\x7f",
        b"\r\n",
        b"\n\n",
        b"\0",
    ];
    vocab.extend(parts.iter().map(|p| p.to_vec()));
    // Control tokens, and two tokens with the same bytes.
    vocab.extend([vec![], vec![], b"a".to_vec()]);
    rng.shuffle(&mut vocab);
    vocab
}

#[test]
fn a_mask_has_exactly_the_tokens_that_can_follow() {
    let (mut states, mut in_values, mut limited) = (0, 0, 0);
    for (form, schema, grammar, mut rng) in tools(3, 1600, one_or_many, some_options) {
        let vocab = vocabulary(&mut rng, form, &schema);
        let index = VocabMaskIndex::new(&vocab);
        let mut mask = vec![0; index.words()];
        let mut state = GrammarState::new(&grammar);
        let start = state.checkpoint();
        for _ in 0..3 {
            state.rollback(&start);
            let mut text = vec![];
            for _ in 0..14 {
                let allowed = index.mask(&mut state, &mut mask);
                let here = state.checkpoint();
                let mut following = vec![];
                for (id, token) in vocab.iter().enumerate() {
                    let follows = !token.is_empty() && state.advance(token);
                    state.rollback(&here);
                    let (token, after) = (token.escape_ascii(), text.escape_ascii());
                    assert_eq!(mask_has(&mask, id as u32), follows, "{token} after {after}\nfor {schema}\n{:?}", grammar.tags());
                    if follows {
                        following.push(id as u32);
                    }
                }
                assert_eq!(allowed, Allowed { tokens: following.len(), end: state.can_end() });
                states += 1;
                let has = |text: &str| following.iter().any(|t| vocab[*t as usize] == text.as_bytes());
                let is_value = matches!(place(form, &text), Place::Value(..)) && has("a");
                in_values += is_value as usize;
                limited += (is_value && !has(&"x".repeat(64))) as usize;
                if following.is_empty() {
                    break;
                }
                // Rather a token that leads somewhere.
                let telling: Vec<u32> = following.iter().copied().filter(|t| vocab[*t as usize].iter().any(|b| b"<>\"{[".contains(b))).collect();
                let next = if telling.is_empty() || rng.one_in(3) { *rng.pick(&following) } else { *rng.pick(&telling) };
                assert!(state.advance(&vocab[next as usize]));
                text.extend(&vocab[next as usize]);
            }
        }
    }
    println!("{states} states, {in_values} in values, {limited} of them of limited length");
    assert!(states > 25_000 && in_values > 4000 && limited > 300, "{states} states, {in_values} in values, {limited} of limited length");
}

/// A token can end a name and go on to the end of another. That one may be the same, which only the token itself says.
#[test]
fn a_token_that_gives_a_name_twice_is_in_no_mask() {
    for (tags, open, opened, close) in
        [(Tags::Qwen4, "<parameter=", ">\n", "\n</parameter>\n"), (Tags::Muse, "<atem:parameter name=\"", "\">", "</atem:parameter>\n")]
    {
        let grammar = Arc::new(Grammar::tagged_arguments(r#"{"type": "object"}"#, &GrammarOptions::complete(), tags).unwrap());
        let vocab: Vec<Vec<u8>> = ["x", "y", ""].map(|second| format!("x{opened}1{close}{open}{second}{opened}").into_bytes()).into();
        let index = VocabMaskIndex::new(&vocab);
        for (before, allowed) in [("", vec![1, 2]), ("a", vec![0, 1, 2])] {
            let (mut state, mut mask) = (GrammarState::new(&grammar), vec![0; index.words()]);
            assert!(state.advance(format!("{open}{before}").as_bytes()));
            index.mask(&mut state, &mut mask);
            assert_eq!(mask_tokens(&mask).collect::<Vec<_>>(), allowed, "after {open}{before}");
        }
    }
}

#[test]
fn certain_text_is_the_only_text_there_is() {
    let mut certain = [0, 0];
    for (form, schema, grammar, mut rng) in tools(4, 3000, one_or_many, some_options) {
        let mut state = GrammarState::new(&grammar);
        let mut whole = vec![];
        for _ in 0..20 {
            let mut text = [0; 40];
            let n = state.forced(&mut text);
            for b in &text[..n] {
                assert!(!state.can_end());
                assert_eq!(following(&mut state), [*b], "after {} for {schema}", whole.escape_ascii());
                assert!(state.advance(&[*b]));
                whole.push(*b);
            }
            certain[form.tags as usize] += n;
            // It stops at a choice, at an end, or because there is no more room for it.
            let next = following(&mut state);
            let goes_on = next.len() == 1 && !state.can_end();
            assert!(n == text.len() || !goes_on, "{} after {} for {schema}", next.escape_ascii(), whole.escape_ascii());
            if next.is_empty() {
                break;
            }
            // The end of a value now and then, which no letters lead to.
            let close = [form.closes[0], "\n"].concat();
            if rng.one_in(2) && state.advance(close.as_bytes()) {
                whole.extend(close.bytes());
            } else {
                let byte = *rng.pick(&next);
                assert!(state.advance(&[byte]));
                whole.push(byte);
            }
        }
    }
    println!("{certain:?} bytes were certain");
    assert!(certain.iter().all(|n| *n > 20_000), "{certain:?} bytes were certain");
}

/// Whether a grammar takes a call with these arguments, and all that may follow it is its end.
fn takes(grammar: &Arc<Grammar>, form: &Form, arguments: &[(&str, &str)]) -> bool {
    let mut state = GrammarState::new(grammar);
    state.advance(form.call(arguments).as_bytes()) && state.end()
}

/// The schema is a text because the order of its members counts, which `Schema` does not keep.
fn tagged(schema: &str, options: &GrammarOptions, form: &Form) -> Arc<Grammar> {
    Arc::new(Grammar::tagged_arguments(schema, options, form.tags).unwrap_or_else(|e| panic!("{e}: {schema}")))
}

#[test]
fn a_call_has_the_arguments_that_the_tool_wants() {
    let schema = r#"{
        "type": "object",
        "properties": {
            "city": {"type": "string"},
            "days": {"type": "integer", "minimum": 1},
            "units": {"enum": ["metric", "imperial", null]},
            "tags": {"type": "array", "items": {"type": "string"}},
            "exact": {"type": "boolean"},
            "note": {"type": ["string", "null"], "maxLength": 5}
        },
        "required": ["city", "days"]
    }"#;
    let paris = |more: &[(&'static str, &'static str)]| [&[("city", "Paris"), ("days", "3")][..], more].concat();
    let right = [
        paris(&[]),
        // A string is a string, whatever it looks like.
        vec![("city", ""), ("days", "3")],
        vec![("city", "3"), ("days", "14")],
        vec![("city", "null"), ("days", "3")],
        vec![("city", "{\"a\": 1}"), ("days", "3")],
        vec![("city", "São\n\"Paulo\" & <b>\\n 😀"), ("days", "3")],
        vec![("city", " padded "), ("days", "3")],
        vec![("city", "</parameter"), ("days", "3")],
        vec![("city", "\n\n"), ("days", "3")],
        paris(&[("units", "metric")]),
        paris(&[("units", "null")]),
        paris(&[("tags", "[]")]),
        paris(&[("tags", "[\"a\", \"b \\n\"]"), ("exact", "true")]),
        paris(&[("note", "null")]),
        paris(&[("note", "nulls")]),
        paris(&[("note", "")]),
        paris(&[("note", "1.0")]),
    ];
    let wrong = [
        vec![],
        vec![("city", "Paris")],
        vec![("days", "3")],
        vec![("city", "Paris"), ("days", "0")],
        vec![("city", "Paris"), ("days", "3.5")],
        vec![("city", "Paris"), ("days", "three")],
        vec![("city", "Paris"), ("days", "3 ")],
        vec![("city", "Paris"), ("days", " 3")],
        vec![("city", "Paris"), ("days", "+3")],
        vec![("city", "Paris"), ("days", "\"3\"")],
        vec![("city", "Paris"), ("days", "")],
        vec![("city", "Paris"), ("city", "Rome"), ("days", "3")],
        paris(&[("units", "kelvin")]),
        paris(&[("units", "\"metric\"")]),
        paris(&[("tags", "a")]),
        paris(&[("tags", "[\"a\", 1]")]),
        paris(&[("tags", "[\"a\"]x")]),
        paris(&[("tags", "[\"a\"")]),
        paris(&[("exact", "True")]),
        paris(&[("exact", "1")]),
        paris(&[("exact", "truefalse")]),
        paris(&[("note", "nullen")]),
        paris(&[("Units", "metric")]),
        paris(&[("country", "FR")]),
    ];
    for form in FORMS {
        let canonical = tagged(schema, &GrammarOptions::canonical(), form);
        for call in &right {
            assert!(takes(&canonical, form, call), "{}", form.call(call));
        }
        for call in &wrong {
            assert!(!takes(&canonical, form, call), "{}", form.call(call));
        }
        // Order and space are the options' affair, and Draft 7 lets other members come.
        let complete = tagged(schema, &GrammarOptions::complete(), form);
        let freer = [vec![("days", "3"), ("city", "Paris")], paris(&[("tags", "[ \"a\",\"b\"]")]), paris(&[("country", "FR")]), paris(&[("country", "[1]")])];
        for call in &freer {
            assert!(takes(&complete, form, call) && !takes(&canonical, form, call), "{}", form.call(call));
        }
        // Nothing stands between the tags but what the format puts there.
        let call = form.call(&right[0]);
        for (at, more) in [(0, "\n"), (0, " "), (0, "x"), (call.len(), "\n"), (call.len(), "<")] {
            let text = [&call[..at], more, &call[at..]].concat();
            let mut state = GrammarState::new(&complete);
            assert!(!(state.advance(text.as_bytes()) && state.end()), "{text:?}");
        }
        let mut state = GrammarState::new(&canonical);
        assert!(state.advance(call.as_bytes()) && state.can_end() && following(&mut state).is_empty());
    }
}

#[test]
fn a_value_ends_where_its_reader_finds_the_tag() {
    let schema = r#"{"type": "object", "properties": {"a": {"type": "string"}, "b": {"type": "array", "items": {"type": "string"}}}}"#;
    let complete = GrammarOptions::complete();
    let (qwen4, muse) = (tagged(schema, &complete, &QWEN4), tagged(schema, &complete, &MUSE));
    // The tag of the one is a text like any other to the other.
    assert!(takes(&muse, &MUSE, &[("a", "x\n</parameter>\ny")]) && !takes(&qwen4, &QWEN4, &[("a", "x\n</parameter>\ny")]));
    assert!(takes(&qwen4, &QWEN4, &[("a", "x</atem:parameter>y")]) && !takes(&muse, &MUSE, &[("a", "x</atem:parameter>y")]));
    // The line end before the value would be taken for that of the tag, and a carriage return goes with it.
    assert!(!takes(&qwen4, &QWEN4, &[("a", "</parameter>")]) && takes(&qwen4, &QWEN4, &[("a", "x</parameter>")]));
    assert!(!takes(&qwen4, &QWEN4, &[("a", "x\r")]) && takes(&qwen4, &QWEN4, &[("a", "x\r\ny")]) && takes(&muse, &MUSE, &[("a", "x\r")]));
    // Inside a string of JSON as well, but there an escape says the same.
    assert!(takes(&qwen4, &QWEN4, &[("b", r#"["</parameter>", "</atem:parameter>"]"#)]));
    assert!(!takes(&muse, &MUSE, &[("b", r#"["x", "</atem:parameter>"]"#)]) && takes(&muse, &MUSE, &[("b", r#"["<\/atem:parameter>", "</parameter>"]"#)]));
}

#[test]
fn names_stand_in_a_tag_as_the_format_spells_them() {
    let schema = r#"{"type": "object", "properties": {"a&b": {"const": 1}, "\"c\"": {"const": 2}, "ü d": {"const": 3}}, "additionalProperties": false}"#;
    for form in FORMS {
        let grammar = tagged(schema, &GrammarOptions::canonical(), form);
        assert!(takes(&grammar, form, &[("a&b", "1"), ("\"c\"", "2"), ("ü d", "3")]), "{:?}", form.tags);
        assert!(!takes(&grammar, form, &[("a&b", "2")]) && !takes(&grammar, form, &[("a", "1")]));
        assert!(grammar.argument("a&b").is_json("1") && !grammar.argument("a").is_json("1"));
        // Not even one that the format cannot spell is taken for another.
        let open = tagged(
            r#"{"type": "object", "properties": {"": {"type": "string"}}, "additionalProperties": {"type": "integer"}}"#,
            &GrammarOptions::canonical(),
            form,
        );
        assert!(!open.argument("").is_json("1") && open.argument("a>b").is_json("1") && open.argument("a").is_json("1"));
    }
    let takes_as_it_is = |schema: &str, name: &str| {
        let mut state = GrammarState::new(&tagged(schema, &GrammarOptions::canonical(), &MUSE));
        state.advance([MUSE.open, name, MUSE.opened, "1", MUSE.closes[0], "\n", MUSE.end].concat().as_bytes()) && state.end()
    };
    assert!(takes_as_it_is(schema, "a&amp;b") && !takes_as_it_is(schema, "a&b"));
    // The way to one name leads past texts that are read as others, and those may be declared as well.
    let open = r#"{"type": "object", "properties": {"a&b": {"const": 1}, "a&": {"const": 2}}, "additionalProperties": true}"#;
    for name in ["a&", "a&am", "a&amp"] {
        assert!(!takes_as_it_is(open, name), "{name}");
    }
    assert!(takes_as_it_is(open, "a") && takes_as_it_is(open, "a&amp;b") && !takes_as_it_is(open, "a&amp;"));
    assert!(takes(&tagged(open, &GrammarOptions::canonical(), &MUSE), &MUSE, &[("a&b", "1"), ("a&", "2"), ("a", "x")]));
}

#[test]
fn the_names_of_arguments_may_be_those_of_a_list() {
    let schema = |names: &str| format!(r#"{{"type": "object", "propertyNames": {names}, "additionalProperties": {{"type": "integer"}}}}"#);
    for form in FORMS {
        let listed = tagged(&schema(r#"{"enum": ["a", "b&c"]}"#), &GrammarOptions::canonical(), form);
        for right in [&[][..], &[("a", "1")], &[("b&c", "1"), ("a", "2")], &[("a", "1"), ("b&c", "2")]] {
            assert!(takes(&listed, form, right), "{right:?}");
        }
        for wrong in [&[("c", "1")][..], &[("", "1")], &[("ab", "1")], &[("a", "x")], &[("a", "1"), ("a", "2")]] {
            assert!(!takes(&listed, form, wrong), "{wrong:?}");
        }
        assert!(listed.argument("b&c").is_json("1") && !listed.argument("c").is_json("1"));
        let named = tagged(&schema(r#"{"minLength": 1}"#), &GrammarOptions::canonical(), form);
        assert!(takes(&named, form, &[("x y", "1"), ("a", "2")]) && !takes(&named, form, &[("", "1")]));
        assert!(listed.is_free_of_dead_ends() && named.is_free_of_dead_ends());
    }
}

#[test]
fn what_cannot_stand_between_tags_is_refused_by_name() {
    let refusal = |schema: Schema, form: &Form| match Grammar::tagged_arguments(&schema.to_string(), &GrammarOptions::canonical(), form.tags) {
        Ok(_) => String::new(),
        Err(e) => e.to_string(),
    };
    let named = |name: &str| json!({"type": "object", "properties": {name: {"type": "string"}}});
    assert_eq!(refusal(named("a>b"), &QWEN4), r#""a>b" cannot be written in a call of this model (at #/properties/a>b)"#);
    assert_eq!(refusal(named("a>b"), &MUSE), "", "that is &gt; there");
    let must_be = |value: &str| json!({"type": "object", "properties": {"a": {"const": value}}, "required": ["a"]});
    let may_be = |value: &str| json!({"type": "object", "properties": {"a": {"const": value}}});
    for (value, form) in [("x\n</parameter>\n", &QWEN4), ("x\r", &QWEN4), ("</atem:parameter>", &MUSE)] {
        assert_eq!(refusal(must_be(value), form), format!("{value:?} cannot be written in a call of this model (at #/properties/a)"));
        // Without it there is another way to call the tool.
        if value.ends_with('\r') {
            assert_eq!(refusal(may_be(value), form), "");
            assert!(!takes(&tagged(&may_be(value).to_string(), &GrammarOptions::canonical(), form), form, &[("a", value)]));
        }
    }
    // The place is that of the member, wherever the schema has it: among others, behind a `$ref`, or in a part of an `allOf`.
    let places = [
        (json!({"type": "object", "properties": {"n": {"type": "integer"}, "b": {"const": "x\r"}}, "required": ["b", "n"]}), "#/properties/b"),
        (
            json!({"type": "object", "properties": {"a": {"$ref": "#/definitions/v"}}, "required": ["a"], "definitions": {"v": {"const": "x\r"}}}),
            "#/definitions/v",
        ),
        (json!({"type": "object", "allOf": [{"properties": {"a": {"const": "x\r"}}}, {"required": ["a"]}]}), "#/allOf/0/properties/a"),
    ];
    for (schema, place) in places {
        assert_eq!(refusal(schema, &QWEN4), format!("\"x\\r\" cannot be written in a call of this model (at {place})"));
    }
    let named_in_a_part = json!({"type": "object", "allOf": [{"properties": {"n": {"type": "integer"}}}, {"properties": {"a>b": {"type": "string"}}}]});
    assert_eq!(refusal(named_in_a_part, &QWEN4), r#""a>b" cannot be written in a call of this model (at #/allOf/1/properties/a>b)"#);
    // What a schema spells out has one form inside of JSON too, and there is no other way to say it there.
    let tag = "</atem:parameter>";
    let inside = [
        (json!({"type": "array", "items": {"const": tag}}), "#/properties/a/items"),
        (json!({"type": "object", "properties": {tag: {"type": "null"}}}), "#/properties/a/properties/<~1atem:parameter>"),
    ];
    for (a, place) in inside {
        let nested = json!({"type": "object", "properties": {"a": a}});
        assert_eq!(refusal(nested.clone(), &MUSE), format!("{tag:?} cannot be written in a call of this model (at {place})"));
        assert_eq!(refusal(nested, &QWEN4), "", "the tag there begins with a line end, which JSON has as an escape");
    }
    // The member that says which set of arguments this is has to be there, so it has to be one that can be written.
    let set = |kind: Schema| json!({"properties": {"kind": {"const": kind}, "a": {"type": "integer"}}});
    let sets = |one: &str, other: Schema| json!({"type": "object", "oneOf": [set(json!(one)), set(other)]});
    for form in FORMS {
        for (one, other) in [("1", json!(1)), ("null", json!(null)), ("[]", json!([]))] {
            assert_eq!(refusal(sets(one, other.clone()), form), format!("{one:?} cannot be written in a call of this model (at #/oneOf/0/properties/kind)"));
            // JSON has a way to say either.
            let nested = json!({"type": "object", "properties": {"x": sets(one, other)}}).to_string();
            let grammar = tagged(&nested, &GrammarOptions::canonical(), form);
            assert!(grammar.is_free_of_dead_ends() && !takes(&grammar, form, &[("x", "{}")]));
            for kind in [format!("{one:?}"), one.to_owned()] {
                assert!(takes(&grammar, form, &[("x", &format!(r#"{{"a": 1, "kind": {kind}}}"#))]), "{kind} for {nested}");
            }
        }
        assert_eq!(refusal(sets("one", json!(1)), form), "");
    }
    // It is a number to whoever reads it, so the string of that name cannot be said.
    let both = r#"{"type": "object", "properties": {"a": {"enum": ["1", 1, "one"]}}, "required": ["a"]}"#;
    for form in FORMS {
        let grammar = tagged(both, &GrammarOptions::canonical(), form);
        assert!(takes(&grammar, form, &[("a", "1")]) && takes(&grammar, form, &[("a", "one")]) && grammar.argument("a").is_json("1"));
    }
}

/// The name of an argument tells how its text is read, and that goes for every alternative: also for those which
/// do not declare the name and only do not forbid it.
#[test]
fn a_name_that_one_alternative_declares_is_read_alike_in_all() {
    // `n` may be a number, so `1` is one there. Under any other name it is the string that the first asks for.
    let schema = r#"{"anyOf": [
        {"type": "object", "properties": {"a": {"type": "boolean"}}, "required": ["a"], "additionalProperties": {"enum": ["1", "null", "x"]}},
        {"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"], "additionalProperties": false}]}"#;
    // And the other way round: anything goes under other names, so `null` is no string there, but it is for `n`.
    let open = schema.replace("\"additionalProperties\": false", "\"additionalProperties\": true");
    for (form, options) in FORMS.into_iter().flat_map(|form| [(form, GrammarOptions::canonical()), (form, GrammarOptions::complete())]) {
        let grammar = tagged(schema, &options, form);
        assert!(grammar.is_free_of_dead_ends() && grammar.argument("n").is_json("1") && !grammar.argument("m").is_json("1"));
        let takes_too = |arguments: &[(&str, &str)]| takes(&grammar, form, arguments);
        assert!(takes_too(&[("n", "1")]) && takes_too(&[("a", "true"), ("m", "1")]) && takes_too(&[("a", "true"), ("n", "null")]));
        assert!(takes_too(&[("a", "true"), ("n", "x"), ("m", "null")]) && !takes_too(&[("a", "true"), ("n", "1")]));
        // Not even its beginning: nothing could follow it.
        let mut state = GrammarState::new(&grammar);
        let begun = form.call(&[("a", "true"), ("n", "1")]);
        assert!(!state.advance(&begun.as_bytes()[..begun.rfind('1').unwrap() + 1]), "{begun}");

        let grammar = tagged(&open, &options, form);
        assert!(!grammar.argument("n").is_json("null") && grammar.argument("m").is_json("null"));
        assert!(takes(&grammar, form, &[("a", "true"), ("n", "null")]) && !takes(&grammar, form, &[("a", "true"), ("m", "null")]));
        assert!(takes(&grammar, form, &[("n", "7"), ("m", "null")]));
    }
}

#[test]
fn a_schema_with_a_choice_that_shows_too_late_says_where() {
    let undecided = r#"{"type": "object", "properties": {"id": {"oneOf": [{"type": "string", "maxLength": 5}, {"type": "string", "minLength": 3}]}}}"#;
    let told_apart = r#"{"type": "object", "properties": {"id": {"oneOf": [{"type": "string"}, {"type": "integer"}]}}}"#;
    for form in FORMS {
        let grammar = tagged(undecided, &GrammarOptions::canonical(), form);
        let obstacle = grammar.obstacle().expect("a text of three characters can only be refused at its end").to_string();
        assert!(obstacle.contains("`oneOf`") && obstacle.ends_with("(at #/properties/id)"), "{obstacle}");
        assert!(takes(&grammar, form, &[("id", "ab")]) && !takes(&grammar, form, &[("id", "abcd")]) && takes(&grammar, form, &[("id", "abcdef")]));
        // Beside a choice that no call can make.
        let ids = |rest: &str| format!(r#"{{"properties": {{"id": {{"type": "string", {rest}}}}}}}"#);
        let never = r#"{"properties": {"x": false}, "required": ["x"]}"#;
        let at_the_top = format!(r#"{{"type": "object", "oneOf": [{never}, {}, {}]}}"#, ids(r#""maxLength": 5"#), ids(r#""minLength": 3"#));
        let grammar = tagged(&at_the_top, &GrammarOptions::canonical(), form);
        assert!(grammar.obstacle().is_some_and(|e| e.to_string().contains("`oneOf`")));
        assert!(takes(&grammar, form, &[("id", "ab")]) && !takes(&grammar, form, &[("id", "abcd")]) && takes(&grammar, form, &[("id", "abcdef")]));
        assert_eq!(tagged(told_apart, &GrammarOptions::canonical(), form).obstacle(), None);
    }
}

#[test]
fn a_tool_may_take_one_of_several_sets_of_arguments() {
    let edit = r#"{"type": "object", "properties": {"file": {"type": "string"}}, "required": ["file"], "oneOf": [
        {"properties": {"action": {"const": "insert", "default": "insert"}, "line": {"type": "integer"}, "text": {"type": "string"}}, "required": ["line"]},
        {"properties": {"action": {"const": "delete", "default": "delete"}, "line": {"type": "integer"}}, "required": ["line"]}]}"#;
    let open = r#"{"type": "object", "properties": {"mode": {"enum": ["r", "w"]}}, "oneOf": [
        {"properties": {"url": {"type": "string"}}, "required": ["url"]},
        {"properties": {"path": {"type": "string"}, "create": {"type": "boolean"}}, "required": ["path"]}]}"#;
    let within = format!(r#"{{"type": "object", "properties": {{"edit": {edit}}}, "required": ["edit"]}}"#);
    for form in FORMS {
        let grammar = |schema: &str, place: &str| {
            let obstacle = tagged(schema, &GrammarOptions::complete(), form).obstacle().map(|e| e.pointer.clone());
            assert_eq!(obstacle.as_deref(), Some(place), "{schema}");
            let grammar = tagged(schema, &GrammarOptions::canonical(), form);
            assert_eq!(grammar.obstacle(), None, "{schema}");
            grammar
        };
        // The tag comes without being required. A text is an insertion, and without a tag this is both.
        let grammar_of_edits = grammar(edit, "#");
        let edits = |arguments: &[(&str, &str)]| takes(&grammar_of_edits, form, &[&[("file", "a.rs")], arguments].concat());
        assert!(edits(&[("action", "insert"), ("line", "3"), ("text", "4")]) && edits(&[("action", "delete"), ("line", "3")]));
        assert!(!edits(&[("line", "3")]) && !edits(&[("line", "3"), ("text", "4")]) && !edits(&[("action", "delete"), ("line", "3"), ("text", "4")]));
        // As soon as nothing else can come, all of it is certain.
        let mut state = GrammarState::new(&grammar_of_edits);
        let begun = form.argument("file", "a.rs");
        assert!(state.advance(begun.as_bytes()));
        let mut forced = [0; 80];
        let n = state.forced(&mut forced);
        assert_eq!(std::str::from_utf8(&forced[..n]), Ok(form.argument("action", "\0").split('\0').next().unwrap()));

        // By the names of the arguments.
        let grammar_of_files = grammar(open, "#");
        let opens = |arguments: &[(&str, &str)]| takes(&grammar_of_files, form, arguments);
        assert!(opens(&[("url", "x")]) && opens(&[("mode", "w"), ("path", "1"), ("create", "true")]));
        assert!(!opens(&[("url", "x"), ("path", "y")]) && !opens(&[("url", "x"), ("create", "true")]) && !opens(&[("mode", "r")]));

        // And in the JSON of one argument.
        let nested = grammar(&within, "#/properties/edit");
        let edits = |json: &str| takes(&nested, form, &[("edit", json)]);
        assert!(edits(r#"{"file": "a.rs", "action": "delete", "line": 3}"#) && !edits(r#"{"file": "a.rs", "line": 3}"#));
    }
}

#[test]
fn what_is_only_large_is_compiled() {
    let list = |n: usize, item: fn(usize) -> String| (0..n).map(item).collect::<Vec<_>>().join(", ");
    let (names, values) = (list(4000, |i| format!("\"n{i}\"")), list(4000, |i| format!(r#""n{i}": {{"enum": [{i}, "{i}", "v{i}"]}}"#)));
    let many = format!(r#"{{"type": "object", "properties": {{{values}}}, "required": [{names}]}}"#);
    // Each has a name that the others do not declare, and what they let stand under it differs from one to the next.
    let alternative =
        |i: usize| format!(r#"{{"properties": {{"n{i}": {{"const": {i}}}}}, "required": ["n{i}"], "additionalProperties": {{"enum": ["{i}", "v{i}"]}}}}"#);
    let choice = format!(r#"{{"type": "object", "anyOf": [{}]}}"#, list(400, alternative));
    let arguments: Vec<(String, String)> = (0..4000).map(|i| (format!("n{i}"), if i % 2 == 0 { format!("{i}") } else { format!("v{i}") })).collect();
    let arguments: Vec<(&str, &str)> = arguments.iter().map(|(name, value)| (name.as_str(), value.as_str())).collect();
    for form in FORMS {
        let grammar = tagged(&many, &GrammarOptions::canonical(), form);
        assert!(takes(&grammar, form, &arguments) && !takes(&grammar, form, &arguments[1..]));
        let grammar = tagged(&choice, &GrammarOptions::canonical(), form);
        assert!(takes(&grammar, form, &[("n7", "7"), ("n8", "v7"), ("m", "7")]) && !takes(&grammar, form, &[("n7", "7"), ("n8", "7")]));
    }
}

#[test]
fn a_tool_without_a_schema_takes_any_names_and_texts() {
    for form in FORMS {
        let grammar = Arc::new(Grammar::tagged_texts(form.tags));
        for call in [vec![], vec![("a", "1"), ("b c", "[1,")], vec![("x", "\n"), ("y", "{}")]] {
            assert!(takes(&grammar, form, &call), "{}", form.call(&call));
        }
        assert!(!takes(&grammar, form, &[("a", "1"), ("a", "2")]) && !takes(&grammar, form, &[("a", form.closes[0])]));
        assert!(grammar.is_free_of_dead_ends() && !grammar.argument("a").is_json("1"));
    }
}
