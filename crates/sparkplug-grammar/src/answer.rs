//! What a whole answer may say, from its first token to its last.
//!
//! An answer is more than a JSON text. A model may think before it answers, or call tools instead,
//! and control tokens stand between these parts:
//!
//! ```text
//! [THINK] any text [/THINK] {"city": "Paris"} </s>
//! [THINK] any text [/THINK] [TOOL_CALLS] get_weather [ARGS] {"city": "Paris"} [TOOL_CALLS] … </s>
//! ```
//!
//! [`AnswerRules`] say which parts are held to a grammar. They are the same for all answers to a
//! request, and an [`AnswerSession`] follows one of these. What may come next in each part:
//!
//! | Part | Any text | Under a grammar |
//! |---|---|---|
//! | the text of the answer | every token | JSON, and an end where it is complete. In place of its first token also reasoning, once, or a call |
//! | reasoning | every token | every token, but no end: the JSON is still to come |
//! | the name of a tool | – | the name of one of the tools, then the mark before the arguments |
//! | arguments | every token | JSON, and where it is complete an end or another call |
//!
//! Where every token may come, the answer goes on as it would without rules, and the control tokens
//! mean what they mean there.
use crate::grammar::Grammar;
use crate::spec::{SpecGrammarSession, MAX_ROWS};
use crate::state::number;
use crate::step::Follower;
use crate::vocab::{put, Allowed, VocabMaskIndex};
use std::sync::Arc;

/// The control tokens that divide an answer, by their numbers.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Marks {
    /// The tokens that an answer can end with.
    pub ends: Vec<u32>,
    /// Before and after reasoning.
    pub think: Option<(u32, u32)>,
    /// Before the name of a tool that is called, and between the name and the arguments.
    pub call: Option<(u32, u32)>,
}

/// What a control token says.
#[derive(Debug, Clone, Copy)]
enum Mark {
    End,
    Think,
    Thought,
    Call,
    Arguments,
}

impl Marks {
    fn of(&self, token: u32) -> Option<Mark> {
        let is = |mark: Option<u32>| mark == Some(token);
        match (self.think.unzip(), self.call.unzip()) {
            _ if self.ends.contains(&token) => Some(Mark::End),
            ((think, _), _) if is(think) => Some(Mark::Think),
            ((_, thought), _) if is(thought) => Some(Mark::Thought),
            (_, (call, _)) if is(call) => Some(Mark::Call),
            (_, (_, arguments)) if is(arguments) => Some(Mark::Arguments),
            _ => None,
        }
    }
}

/// Where an answer begins, which is where the prompt has left off.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AnswerStart<'a> {
    Text,
    /// The prompt ends with the mark before reasoning, or in the middle of it.
    Reasoning,
    /// The prompt ends with the mark before the name of a tool.
    Name,
    /// The prompt ends with the name of a tool and the mark before its arguments.
    Arguments(&'a str),
}

#[derive(Debug)]
struct Tool {
    name: String,
    arguments: Option<Arc<Grammar>>,
}

/// What the answers to a request may say.
///
/// ```
/// use sparkplug_grammar::*;
/// use std::sync::Arc;
///
/// let vocab = ["</s>", "[THINK]", "[/THINK]", "[TOOL_CALLS]", "[ARGS]", "now", "{", "}", "Hm"];
/// let vocab: Vec<Vec<u8>> = vocab.iter().enumerate().map(|(i, t)| if i < 5 { vec![] } else { t.as_bytes().to_vec() }).collect();
/// let index = Arc::new(VocabMaskIndex::new(&vocab));
/// let marks = Marks { ends: vec![0], think: Some((1, 2)), call: Some((3, 4)) };
///
/// // JSON, unless the model calls the one tool there is, which takes nothing.
/// let object = Arc::new(Grammar::json_object(&GrammarOptions::canonical()));
/// let nothing = Arc::new(Grammar::tool_arguments(r#"{"properties": {}}"#, &GrammarOptions::canonical())?);
/// let rules = Arc::new(AnswerRules::new(&index, marks).text(object).tool("now", Some(nothing)).calls(1));
///
/// let mut answer = rules.begin(AnswerStart::Text).expect("a text can always begin");
/// let mut mask = vec![0; index.words()];
/// answer.mask(&mut mask);
/// assert!(mask_tokens(&mask).eq([1, 3, 6]), "it thinks, calls or begins an object");
/// assert!(answer.commit(&[1, 8, 8, 2]), "it thinks");
///
/// // Once it calls, the rest is certain: which tool, that it takes nothing, and the end.
/// let mut drafts = [3, 0, 0, 0, 0, 0, 0];
/// assert_eq!(answer.fast_forward(&mut drafts, 1), 6);
/// assert_eq!(drafts[..6], [3, 5, 4, 6, 7, 0]);
/// assert!(answer.commit(&drafts[..6]) && answer.is_ended());
/// # Ok::<(), sparkplug_grammar::SchemaError>(())
/// ```
#[derive(Debug)]
pub struct AnswerRules {
    index: Arc<VocabMaskIndex>,
    marks: Marks,
    text: Option<Arc<Grammar>>,
    tools: Vec<Tool>,
    calls: usize,
}

impl AnswerRules {
    /// An answer of any text, which calls no tools.
    ///
    /// # Panics
    /// If one of the marks is not a control token of the vocabulary: one without bytes.
    pub fn new(index: &Arc<VocabMaskIndex>, marks: Marks) -> AnswerRules {
        let pairs = [marks.think, marks.call].into_iter().flatten().flat_map(|(a, b)| [a, b]);
        let is_control = |t: u32| (t as usize) < index.tokens() && index.bytes(t).is_empty();
        assert!(marks.ends.iter().copied().chain(pairs).all(is_control), "marks are control tokens of the vocabulary");
        AnswerRules { index: index.clone(), marks, text: None, tools: vec![], calls: usize::MAX }
    }

    /// Holds the text of the answer to a grammar.
    pub fn text(self, grammar: Arc<Grammar>) -> AnswerRules {
        AnswerRules { text: Some(grammar), ..self }
    }

    /// Lets the answer call a tool, with arguments held to a grammar or with any.
    pub fn tool(mut self, name: &str, arguments: Option<Arc<Grammar>>) -> AnswerRules {
        self.tools.push(Tool { name: name.to_owned(), arguments });
        self
    }

    /// How many calls an answer may have at most. Without this there is no limit.
    pub fn calls(self, most: usize) -> AnswerRules {
        AnswerRules { calls: most, ..self }
    }

    /// Before the first token of an answer. `None` if it is to begin with a call, and there is no
    /// such tool or no mark for calls.
    pub fn begin(self: &Arc<Self>, start: AnswerStart) -> Option<AnswerSession> {
        let thought = start == AnswerStart::Reasoning;
        let mut answer = AnswerSession { rules: self.clone(), part: Part::Ended, thought, calls: 0, id: number() };
        answer.part = match start {
            AnswerStart::Text => self.begin_text(),
            AnswerStart::Reasoning => Part::Reasoning,
            _ if !answer.can_call() => return None,
            AnswerStart::Name => Part::Name { tool: 0, len: 0 },
            AnswerStart::Arguments(name) => answer.begin_arguments(self.tools.iter().position(|t| t.name == name)?),
        };
        Some(answer)
    }

    fn begin_text(&self) -> Part {
        let json = |grammar| SpecGrammarSession::new(grammar, &self.index, &self.marks.ends);
        self.text.as_ref().map_or(Part::Free { arguments: false }, |grammar| Part::Text { json: json(grammar), begun: false })
    }

    /// The tools whose names begin like that of `tool` in its first `len` bytes, by place and name.
    fn alike(&self, tool: usize, len: usize) -> impl Iterator<Item = (usize, &[u8])> + Clone {
        let beginning = &self.tools[tool].name.as_bytes()[..len];
        self.tools.iter().map(|t| t.name.as_bytes()).enumerate().filter(move |(_, name)| name.starts_with(beginning))
    }
}

/// The part of the answer that is being written.
#[derive(Debug, Clone)]
enum Part {
    /// The text of the answer under a grammar. `begun`: some of it is there.
    Text {
        json: SpecGrammarSession,
        begun: bool,
    },
    /// The text of the answer or arguments, whatever they are.
    Free {
        arguments: bool,
    },
    Reasoning,
    /// The first `len` bytes of the name of this tool, and perhaps of others.
    Name {
        tool: usize,
        len: usize,
    },
    Arguments(SpecGrammarSession),
    /// Behind a call beyond those that are allowed, in a part where every token may come. Whoever
    /// reads the answer has stopped there.
    Unread,
    Ended,
}

/// The way of one answer through its parts, token by token.
///
/// The methods are those of a [`SpecGrammarSession`], and speculation changes no token here either:
/// what may come depends on the tokens before it alone.
#[derive(Debug)]
pub struct AnswerSession {
    rules: Arc<AnswerRules>,
    part: Part,
    /// There was reasoning.
    thought: bool,
    /// The calls so far, with the one that is being written once its name is there.
    calls: usize,
    /// Another one after every commit, and in every fork.
    id: u64,
}

impl AnswerSession {
    /// An independent session at the same place, as for a second answer to the same prompt.
    pub fn fork(&self) -> AnswerSession {
        AnswerSession { rules: self.rules.clone(), part: self.part.clone(), id: number(), ..*self }
    }

    /// Whether a token has been committed that ends the answer.
    pub fn is_ended(&self) -> bool {
        matches!(self.part, Part::Ended)
    }

    /// Goes on with what the prompt has the beginning of: a text, or reasoning, which may be anything.
    /// Returns false, and does not move, if the text cannot begin like that or if the answer begins with
    /// a call.
    #[must_use]
    pub fn resume(&mut self, beginning: &str) -> bool {
        self.id = number();
        match &mut self.part {
            Part::Text { json, begun } => {
                let taken = json.resume(beginning.as_bytes());
                *begun |= taken && !beginning.is_empty();
                taken
            }
            Part::Free { arguments: false } | Part::Reasoning => true,
            _ => beginning.is_empty(),
        }
    }

    /// The JSON text that the answer is in, if `tokens` can only go on with it: there is no mark among
    /// them. What a token means is then for that session alone to say, which copies nothing for it.
    fn within(&mut self, tokens: &[u32]) -> Option<&mut SpecGrammarSession> {
        let marks = &self.rules.marks;
        let json = match &mut self.part {
            Part::Text { json, begun } if *begun || !tokens.is_empty() => json,
            Part::Arguments(json) => json,
            _ => return None,
        };
        (tokens.len() < MAX_ROWS && tokens.iter().all(|token| marks.of(*token).is_none())).then_some(json)
    }

    fn can_call(&self) -> bool {
        self.calls < self.rules.calls && self.rules.marks.call.is_some() && !self.rules.tools.is_empty()
    }

    fn begin_arguments(&mut self, tool: usize) -> Part {
        self.calls += 1;
        let AnswerRules { index, marks, tools, .. } = &*self.rules;
        let Some(grammar) = &tools[tool].arguments else { return Part::Free { arguments: true } };
        let another = marks.call.filter(|_| self.can_call()).map(|(call, _)| call);
        let after: Vec<u32> = marks.ends.iter().copied().chain(another).collect();
        Part::Arguments(SpecGrammarSession::new(grammar, index, &after))
    }

    /// Takes one token. Returns false, and does not move, if it cannot come.
    fn step(&mut self, token: u32) -> bool {
        let rules = self.rules.clone();
        if token as usize >= rules.index.tokens() {
            return false;
        }
        let is_held = rules.text.is_some();
        let can_call = self.can_call();
        let called = if can_call { Part::Name { tool: 0, len: 0 } } else { Part::Unread };
        let next = match (&mut self.part, rules.marks.of(token)) {
            (Part::Ended, _) => return false,
            (Part::Text { begun: false, .. }, Some(Mark::Think)) if !self.thought => Some(Part::Reasoning),
            (Part::Text { begun: false, .. }, Some(Mark::Call)) if can_call => Some(called),
            // Of the marks a JSON text takes those that may come where it is complete.
            (Part::Text { json, begun }, mark) => {
                if !json.commit(&[token]) {
                    return false;
                }
                *begun = true;
                mark.map(|_| Part::Ended)
            }
            (Part::Arguments(json), mark) => {
                if !json.commit(&[token]) {
                    return false;
                }
                mark.map(|mark| if matches!(mark, Mark::End) { Part::Ended } else { called })
            }
            (Part::Reasoning, Some(Mark::End)) if is_held => return false,
            (Part::Reasoning, Some(Mark::Call)) if is_held && !can_call => return false,
            (Part::Reasoning, Some(Mark::Thought)) => Some(rules.begin_text()),
            (Part::Reasoning | Part::Free { .. }, Some(Mark::Call)) => Some(called),
            (Part::Free { arguments: false }, Some(Mark::Think)) => Some(Part::Reasoning),
            (Part::Name { tool, len }, Some(Mark::Arguments)) => {
                let Some((tool, _)) = rules.alike(*tool, *len).find(|(_, name)| name.len() == *len) else { return false };
                Some(self.begin_arguments(tool))
            }
            (Part::Name { tool, len }, _) => {
                let bytes = rules.index.bytes(token);
                let goes_on = |name: &[u8]| !bytes.is_empty() && name[*len..].starts_with(bytes);
                let Some((tool, _)) = rules.alike(*tool, *len).find(|(_, name)| goes_on(name)) else { return false };
                Some(Part::Name { tool, len: *len + bytes.len() })
            }
            (_, Some(Mark::End)) => Some(Part::Ended),
            _ => None,
        };
        if let Some(next) = next {
            self.thought |= matches!(next, Part::Reasoning);
            self.part = next;
        }
        true
    }

    /// The mask for the next token: a window without drafts.
    ///
    /// # Panics
    /// If the mask does not have [`words`](VocabMaskIndex::words) words.
    pub fn mask(&mut self, mask: &mut [u64]) -> Allowed {
        let can_call = self.can_call();
        let AnswerRules { index, marks, text, .. } = &*self.rules;
        assert_eq!(mask.len(), index.words(), "words of a mask");
        let ((think, _), (call, arguments)) = (marks.think.unzip(), marks.call.unzip());
        let mut end = false;
        match &mut self.part {
            Part::Text { json, begun: true } | Part::Arguments(json) => return json.mask(mask),
            Part::Text { json, begun: false } => {
                end = json.mask(mask).end;
                let instead = [think.filter(|_| !self.thought), call.filter(|_| can_call)];
                instead.into_iter().flatten().for_each(|mark| put(mask, mark, true));
            }
            Part::Reasoning if text.is_some() => {
                index.allow_all(mask);
                let never = marks.ends.iter().copied().chain(call.filter(|_| !can_call));
                never.for_each(|mark| put(mask, mark, false));
            }
            Part::Reasoning | Part::Free { .. } | Part::Unread => {
                index.allow_all(mask);
                end = !marks.ends.is_empty();
            }
            Part::Name { tool, len } => {
                mask.fill(0);
                for (_, name) in self.rules.alike(*tool, *len) {
                    index.allow_beginnings(&name[*len..], mask);
                    arguments.filter(|_| name.len() == *len).iter().for_each(|mark| put(mask, *mark, true));
                }
            }
            Part::Ended => mask.fill(0),
        }
        Allowed { tokens: mask.iter().map(|w| w.count_ones() as usize).sum(), end }
    }

    /// The mask for the token after some drafts, which is that of one row of a window. There is no
    /// such token if the drafts cannot come or if one of them ends the answer; then the mask is left
    /// as it was.
    pub fn mask_after(&mut self, drafts: &[u32], mask: &mut [u64]) -> Option<Allowed> {
        if let Some(json) = self.within(drafts) {
            return json.mask_after(drafts, mask);
        }
        let mut here = self.fork();
        let follow = drafts.iter().all(|token| here.step(*token));
        (follow && !here.is_ended()).then(|| here.mask(mask))
    }

    /// The masks of a window whose drafts follow one another, and how many of them can come. See
    /// [`SpecGrammarSession::mask_chain`].
    pub fn mask_chain(&mut self, drafts: &[u32], masks: &mut [u64]) -> usize {
        let words = self.rules.index.words();
        assert_eq!(masks.len(), (drafts.len() + 1) * words, "a mask per row");
        if self.within(&[]).is_some() {
            if let Some(json) = self.within(drafts) {
                return json.mask_chain(drafts, masks);
            }
        }
        let mut here = self.fork();
        let mut n = 0;
        for (row, mask) in masks.chunks_exact_mut(words).enumerate() {
            if row == 0 || n + 1 == row && here.step(drafts[n]) {
                n = row;
                here.mask(mask);
            } else {
                mask.fill(0);
            }
        }
        n
    }

    /// How many of the drafts, one after the other, can come. The others need not be run.
    pub fn check_chain(&mut self, drafts: &[u32]) -> usize {
        if let Some(json) = self.within(drafts) {
            return json.check_chain(drafts);
        }
        let mut here = self.fork();
        drafts.iter().take_while(|token| here.step(**token)).count()
    }

    /// Takes tokens for good: those of a step that were accepted, and the one sampled after them. If
    /// one of them cannot come it takes none and returns false.
    #[must_use]
    pub fn commit(&mut self, tokens: &[u32]) -> bool {
        if let Some(json) = self.within(tokens) {
            let taken = json.commit(tokens);
            if let (Part::Text { begun, .. }, true) = (&mut self.part, taken) {
                *begun = true;
            }
            self.id = number();
            return taken;
        }
        let mut next = self.fork();
        let taken = tokens.iter().all(|token| next.step(*token));
        if taken {
            *self = next;
        }
        taken
    }

    /// Drafts for what must follow the committed tokens and then `drafts[..len]`, written after
    /// those. Returns how many drafts there are then: `len`, if nothing is certain there or if the
    /// drafts cannot come.
    ///
    /// They are drafts like any other, to be verified. See
    /// [`SpecGrammarSession::fast_forward`]. A control token is among them if no other token can come:
    /// the mark after the name of a tool, or the end of the answer.
    pub fn fast_forward(&mut self, drafts: &mut [u32], len: usize) -> usize {
        let mut n = len;
        if let Some(json) = self.within(&drafts[..len]) {
            n = json.fast_forward(drafts, len);
            if n == drafts.len() || !json.is_full(&drafts[..n]) {
                return n;
            }
        }
        let mut here = self.fork();
        if !drafts[..n].iter().all(|token| here.step(*token)) {
            return n;
        }
        while n < drafts.len() {
            let more = here.certain(&mut drafts[n..]);
            if more == 0 {
                break;
            }
            let follow = drafts[n..n + more].iter().all(|token| here.step(*token));
            debug_assert!(follow, "what is certain can come");
            n += more;
        }
        n
    }

    /// Writes tokens for what must come next in this part, or the only token that ends it. Returns how
    /// many.
    fn certain(&mut self, drafts: &mut [u32]) -> usize {
        let can_call = self.can_call();
        let AnswerRules { index, marks, .. } = &*self.rules;
        let mark = match &mut self.part {
            Part::Text { begun: false, .. } if can_call || marks.think.is_some() && !self.thought => None,
            Part::Text { json, .. } | Part::Arguments(json) => {
                let n = json.fast_forward(drafts, 0);
                if n > 0 {
                    return n;
                }
                match *json.terminators() {
                    [end] => json.is_full(&[]).then_some(end),
                    _ => None,
                }
            }
            Part::Name { tool, len } => {
                let mut names = self.rules.alike(*tool, *len).map(|(_, name)| &name[*len..]);
                let one = names.next().unwrap_or_default();
                let common = names.fold(one, |a, b| &a[..a.iter().zip(b).take_while(|(a, b)| a == b).count()]);
                if !common.is_empty() {
                    return index.cut(common, drafts);
                }
                let mut names = self.rules.alike(*tool, *len);
                marks.call.filter(|_| names.all(|(_, name)| name.len() == *len)).map(|(_, arguments)| arguments)
            }
            Part::Free { .. } | Part::Reasoning | Part::Unread | Part::Ended => None,
        };
        mark.map_or(0, |mark| {
            drafts[0] = mark;
            1
        })
    }
}

impl Clone for AnswerSession {
    fn clone(&self) -> AnswerSession {
        self.fork()
    }
}

impl Follower for AnswerSession {
    fn mask_after(&mut self, drafts: &[u32], mask: &mut [u64]) -> Option<Allowed> {
        AnswerSession::mask_after(self, drafts, mask)
    }

    fn place(&self) -> (u64, u64) {
        (self.id, 0)
    }
}
