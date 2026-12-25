//! What a whole answer may say, from its first token to its last.
//!
//! An answer is more than a JSON text. A model may think before it answers, or call tools instead,
//! and every chat format divides these parts in a way of its own ([`Layout`]), with control tokens and
//! with words between them:
//!
//! ```text
//! Mistral  [THINK]any text[/THINK]{"city": "Paris"}</s>
//!          [THINK]any text[/THINK][TOOL_CALLS]get_weather[ARGS]{"city": "Paris"}[TOOL_CALLS]…</s>
//!
//! Qwen4    <think>any text</think>{"city": "Paris"}<|im_end|>
//!          <think>any text</think><tool_call>
//!          <function=get_weather>
//!          <parameter=city>
//!          Paris
//!          </parameter>
//!          </function>
//!          </tool_call><tool_call>…</tool_call><|im_end|>
//!
//! Muse      to=self<|message|>any text<|eom|><|start|>assistant to=user<|message|>{"city": "Paris"}<|eot|>
//!           to=self<|message|>any text<|eom|><|start|>assistant to=get_weather<|message|><atem:function_calls>
//!          <atem:invoke name="get_weather">
//!          <atem:parameter name="city">Paris</atem:parameter>
//!          </atem:invoke>
//!          </atem:function_calls><|eom|><|start|>assistant to=…<|eot|>
//! ```
//!
//! [`AnswerRules`] say which parts are held to a grammar. They are the same for all answers to a
//! request, and an [`AnswerSession`] follows one of these. What may come next in each part:
//!
//! | Part | Any text | Under a grammar |
//! |---|---|---|
//! | the text of the answer | every token | JSON, and an end where it is complete. In place of its first token also reasoning, once, or a call |
//! | reasoning | every token | every token, but no end: the JSON is still to come |
//! | words between the parts: the name of a tool, the head of a message | – | one of those that can come, letter by letter, and the mark after it |
//! | arguments | every token (Mistral), or tags with any names and texts between them | what the schema wants, as JSON or between tags, and where it is complete an end or another call |
//!
//! Where every token may come, the answer goes on as it would without rules, and the control tokens
//! mean what they mean there.
use crate::error::{Reason, SchemaError};
use crate::grammar::Grammar;
use crate::spec::{SpecGrammarSession, MAX_ROWS};
use crate::state::number;
use crate::step::Follower;
use crate::tags::Tags;
use crate::vocab::{mask_has, put, Allowed, VocabMaskIndex};
use std::sync::Arc;

/// How a chat format divides an answer, with the numbers of its control tokens. A pair that a model does
/// not have, or that is not to come in an answer, is `None`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Layout {
    /// `[THINK] … [/THINK]` around reasoning, and `[TOOL_CALLS] name [ARGS] {…}` for a call.
    Mistral { think: Option<(u32, u32)>, call: Option<(u32, u32)> },
    /// `<think> … </think>` around reasoning, and `<tool_call> … </tool_call>` around a call, whose name
    /// and arguments stand between tags ([`Tags::Qwen4`]).
    Qwen4 { think: Option<(u32, u32)>, call: Option<(u32, u32)> },
    /// Messages: `<|start|>`, a head, `<|message|>`, a text and `<|eom|>`. The head says whom a message is
    /// to: `self` for reasoning, the `user`, who also reads the `commentary` before a call, or a tool. Then
    /// the message is a call, with arguments between tags ([`Tags::Muse`]).
    Muse { start: u32, message: u32, end: u32 },
}

/// The control tokens that divide an answer, by their numbers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Marks {
    /// The tokens that an answer can end with, and first of them the one that it should.
    pub ends: Vec<u32>,
    pub layout: Layout,
}

/// What a control token says.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Mark {
    /// The end of the answer.
    End,
    Think,
    Thought,
    Call,
    /// Between the name of a tool and its arguments.
    Arguments,
    /// The end of a call, or of a message.
    Over,
    /// The beginning of the head of a message, and of its text.
    Head,
    Message,
}

impl Layout {
    /// The tags around the arguments of a call, unless these are one JSON text.
    pub fn tags(&self) -> Option<Tags> {
        match self {
            Layout::Mistral { .. } => None,
            Layout::Qwen4 { .. } => Some(Tags::Qwen4),
            Layout::Muse { .. } => Some(Tags::Muse),
        }
    }

    fn marks(&self) -> [(Option<u32>, Mark); 4] {
        match *self {
            Layout::Mistral { think, call } | Layout::Qwen4 { think, call } => {
                let after = if self.tags().is_none() { Mark::Arguments } else { Mark::Over };
                let ((think, thought), (call, called)) = (think.unzip(), call.unzip());
                [(think, Mark::Think), (thought, Mark::Thought), (call, Mark::Call), (called, after)]
            }
            Layout::Muse { start, message, end } => [(Some(start), Mark::Head), (Some(message), Mark::Message), (Some(end), Mark::Over), (None, Mark::Over)],
        }
    }

    /// The token that says this.
    fn token(&self, mark: Mark) -> Option<u32> {
        self.marks().into_iter().find(|(_, m)| *m == mark)?.0
    }

    /// Whether a call can name a tool like this, so that whoever reads the call finds the name again.
    fn can_name(&self, name: &str) -> bool {
        let is_word = !name.is_empty() && name.trim() == name;
        is_word
            && match self {
                Layout::Mistral { .. } => true,
                Layout::Qwen4 { .. } => !name.contains('>'),
                // A head is one line, and the format breaks what looks like a control token in it.
                Layout::Muse { .. } => {
                    let first = name.split_whitespace().next();
                    !["<|", "<image>", "<video>", "\r", "\n"].iter().any(|text| name.contains(text)) && !RECIPIENTS.iter().any(|(to, _)| first == Some(to))
                }
            }
    }
}

/// Whom a message of Muse is to, if to no tool.
const RECIPIENTS: [(&str, Then); 3] = [("self", Then::Reasoning), ("user", Then::Text), ("commentary", Then::Aside)];
/// The head of a message up to that. The prompt ends behind the first word.
const HEAD: &str = "assistant to=";

impl Marks {
    fn of(&self, token: u32) -> Option<Mark> {
        if self.ends.contains(&token) {
            return Some(Mark::End);
        }
        self.layout.marks().into_iter().find(|(t, _)| *t == Some(token)).map(|(_, mark)| mark)
    }
}

/// Where an answer begins, which is where the prompt has left off.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AnswerStart<'a> {
    /// Before the answer. In a format of messages the prompt ends with `<|start|>assistant`, and what
    /// comes is the rest of the head.
    Text,
    /// The prompt ends with the mark before reasoning, or in the middle of it.
    Reasoning,
    /// The prompt ends with the mark before the name of a tool, and the line end after it if the format
    /// has one there.
    Name,
    /// The prompt ends with the name of a tool and all that stands before its arguments.
    Arguments(&'a str),
}

#[derive(Debug)]
struct Tool {
    name: String,
    arguments: Option<Arc<Grammar>>,
}

/// What stands between two parts of an answer, letter by letter.
#[derive(Debug)]
struct Word {
    /// Words of one group stand in the same place.
    group: usize,
    text: Vec<u8>,
    /// The control token after it, if it does not say by itself that it is over.
    mark: Option<u32>,
    then: Then,
}

/// What follows a [`Word`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Then {
    Reasoning,
    Text,
    /// Text that is not the answer yet.
    Aside,
    /// A message to the tool at this place, which begins with a word of its own.
    Message(usize),
    Arguments(usize),
}

/// The words that a call begins with, or the head of a message.
const FIRST: usize = 0;

/// What the text of an answer may be.
#[derive(Debug)]
enum Text {
    Any,
    Held(Arc<Grammar>),
    /// There is none: the answer is a call.
    None,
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
/// let marks = Marks { ends: vec![0], layout: Layout::Mistral { think: Some((1, 2)), call: Some((3, 4)) } };
///
/// // JSON, unless the model calls the one tool there is, which takes nothing.
/// let object = Arc::new(Grammar::json_object(&GrammarOptions::canonical()));
/// let nothing = Arc::new(Grammar::tool_arguments(r#"{"properties": {}}"#, &GrammarOptions::canonical())?);
/// let rules = Arc::new(AnswerRules::new(&index, marks).text(object).tool("now", Some(nothing))?.calls(1));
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
    text: Text,
    tools: Vec<Tool>,
    /// For the arguments between tags of all tools that have no grammar.
    any_texts: Option<Arc<Grammar>>,
    words: Vec<Word>,
    calls: usize,
}

impl AnswerRules {
    /// An answer of any text, which calls no tools.
    ///
    /// # Panics
    /// If one of the marks is not a control token of the vocabulary: one without bytes.
    pub fn new(index: &Arc<VocabMaskIndex>, marks: Marks) -> AnswerRules {
        let is_control = |t: u32| (t as usize) < index.tokens() && index.bytes(t).is_empty();
        let mut all = marks.ends.iter().copied().chain(marks.layout.marks().into_iter().filter_map(|(token, _)| token));
        assert!(all.all(is_control), "marks are control tokens of the vocabulary");
        let head = |(to, then): (&str, Then)| Word { group: FIRST, text: format!("{HEAD}{to}").into_bytes(), mark: marks.layout.token(Mark::Message), then };
        let words = if marks.layout.token(Mark::Head).is_some() { RECIPIENTS.map(head).into() } else { vec![] };
        AnswerRules { index: index.clone(), marks, text: Text::Any, tools: vec![], any_texts: None, words, calls: usize::MAX }
    }

    /// Holds the text of the answer to a grammar.
    pub fn text(self, grammar: Arc<Grammar>) -> AnswerRules {
        AnswerRules { text: Text::Held(grammar), ..self }
    }

    /// Leaves the answer no text: it has to call a tool. It may think before it does.
    pub fn no_text(self) -> AnswerRules {
        AnswerRules { text: Text::None, ..self }
    }

    /// Lets the answer call a tool, with arguments held to a grammar. Without one they may be anything that
    /// is still read as the arguments of one call: any text, or between tags any names and texts.
    ///
    /// # Errors
    /// If a call in this format cannot name the tool. The error has no place in a schema: its pointer is empty.
    ///
    /// # Panics
    /// If the grammar is not one of arguments as this format writes them: one of
    /// [`Grammar::tagged_arguments`] with the [`tags`](Layout::tags) of the layout if it has any, and of
    /// JSON if not.
    pub fn tool(mut self, name: &str, arguments: Option<Arc<Grammar>>) -> Result<AnswerRules, SchemaError> {
        let layout = self.marks.layout;
        if !layout.can_name(name) {
            // The name is the caller's, and in no schema.
            return Err(SchemaError { pointer: String::new(), reason: Reason::Unwritable(name.into()) });
        }
        let arguments = match (arguments, layout.tags()) {
            (None, Some(tags)) => Some(self.any_texts.get_or_insert_with(|| Arc::new(Grammar::tagged_texts(tags))).clone()),
            (arguments, _) => arguments,
        };
        assert!(arguments.as_ref().is_none_or(|grammar| grammar.tags() == layout.tags()), "arguments as the format writes them");
        let tool = self.tools.len();
        self.tools.push(Tool { name: name.to_owned(), arguments });
        let mut add = |group: usize, text: String, mark: Option<u32>, then: Then| self.words.push(Word { group, text: text.into_bytes(), mark, then });
        match layout {
            Layout::Mistral { .. } => add(FIRST, name.to_owned(), layout.token(Mark::Arguments), Then::Arguments(tool)),
            Layout::Qwen4 { .. } => add(FIRST, format!("\n<function={name}>\n"), None, Then::Arguments(tool)),
            Layout::Muse { message, .. } => {
                let quoted = Tags::Muse.spelled(name).unwrap_or_default();
                add(FIRST, format!("{HEAD}{name}"), Some(message), Then::Message(tool));
                add(FIRST + 1 + tool, format!("<atem:function_calls>\n<atem:invoke name=\"{quoted}\">\n"), None, Then::Arguments(tool));
            }
        }
        Ok(self)
    }

    /// Lets every call of the answer be one of the tool `name`, however many tools there are.
    pub fn only_tool(mut self, name: &str) -> AnswerRules {
        let tools = &self.tools;
        self.words.retain(|word| match word.then {
            Then::Message(tool) | Then::Arguments(tool) => tools[tool].name == name,
            _ => true,
        });
        self
    }

    /// How many calls an answer may have at most. Without this there is no limit.
    pub fn calls(self, most: usize) -> AnswerRules {
        AnswerRules { calls: most, ..self }
    }

    /// Before the first token of an answer. `None` if it is to begin with a call, or to be one, and there is
    /// no such tool or no mark for calls.
    pub fn begin(self: &Arc<Self>, start: AnswerStart) -> Option<AnswerSession> {
        let mut answer = AnswerSession { rules: self.clone(), part: Part::Ended, thought: start == AnswerStart::Reasoning, calls: 0, id: number() };
        let has_heads = self.marks.layout.token(Mark::Head).is_some();
        let must_call = matches!(self.text, Text::None) || matches!(start, AnswerStart::Name | AnswerStart::Arguments(_));
        if must_call && !answer.can_call() || has_heads && start == AnswerStart::Name {
            return None;
        }
        answer.part = match start {
            // Behind `<|start|>assistant`.
            AnswerStart::Text if has_heads => answer.word(FIRST, HEAD.find(' ').unwrap_or(0)),
            AnswerStart::Text => self.begin_text(),
            AnswerStart::Reasoning => Part::Reasoning,
            // Behind `<tool_call>⏎`.
            AnswerStart::Name => answer.word(FIRST, self.marks.layout.tags().is_some() as usize),
            AnswerStart::Arguments(name) => answer.begin_arguments(self.tools.iter().position(|t| t.name == name)?),
        };
        Some(answer)
    }

    fn begin_text(&self) -> Part {
        match &self.text {
            Text::Any => Part::Free { arguments: false },
            Text::Held(grammar) => Part::Text { json: SpecGrammarSession::new(grammar, &self.index, &self.marks.ends), begun: false },
            Text::None => Part::Between,
        }
    }

    /// What a mask of so many tokens allows. The end of arguments need not be one of the answer.
    fn allowed(&self, tokens: usize, mask: &[u64]) -> Allowed {
        Allowed { tokens, end: self.marks.ends.iter().any(|end| mask_has(mask, *end)) }
    }

    /// The first of some tokens if it is certain that one of them comes and which. Which of its ends an
    /// answer has makes no difference, and is as good as certain.
    fn only(&self, mut tokens: impl Iterator<Item = u32>) -> Option<u32> {
        let first = tokens.next()?;
        let is_end = |token: u32| self.marks.ends.contains(&token);
        tokens.all(|token| is_end(first) && is_end(token)).then_some(first)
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
    /// The first `len` bytes of this word, and perhaps of others that stand in the same place.
    Word {
        word: usize,
        len: usize,
    },
    Arguments(SpecGrammarSession),
    /// Behind a call or a message, where only control tokens can come.
    Between,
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
    /// a call or with the head of a message.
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

    /// The grammar that the answer is under, if `tokens` can only go on with its text: there is no mark
    /// among them. What a token means is then for that session alone to say, which copies nothing for it.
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
        let layout = &self.rules.marks.layout;
        self.calls < self.rules.calls && !self.rules.tools.is_empty() && layout.token(Mark::Call).or(layout.token(Mark::Head)).is_some()
    }

    fn is_held(&self) -> bool {
        !matches!(self.rules.text, Text::Any)
    }

    /// Whether the answer cannot end before there has been a text or a call.
    fn owes(&self) -> bool {
        self.is_held() && self.calls == 0
    }

    /// Whether what a word leads to can come now. While the answer is in a word this does not change.
    fn may(&self, then: Then) -> bool {
        match then {
            Then::Reasoning => !self.is_held() || !self.thought && self.calls == 0,
            Then::Text => !self.is_held() || matches!(self.rules.text, Text::Held(_)) && self.calls == 0,
            Then::Aside => !self.is_held(),
            Then::Message(_) | Then::Arguments(_) => self.can_call(),
        }
    }

    /// The words that the answer may be in after the first `len` bytes of that one, by place.
    fn alike(&self, word: usize, len: usize) -> impl Iterator<Item = (usize, &Word)> + Clone {
        let Word { group, text, .. } = &self.rules.words[word];
        let is_alike = move |w: &Word| w.group == *group && w.text.starts_with(&text[..len]) && self.may(w.then);
        self.rules.words.iter().enumerate().filter(move |(_, w)| is_alike(w))
    }

    /// In a word of this group, with `len` bytes of it in the prompt.
    fn word(&self, group: usize, len: usize) -> Part {
        let word = self.rules.words.iter().position(|w| w.group == group && self.may(w.then));
        Part::Word { word: word.expect("there is a word that can come"), len }
    }

    fn begin_arguments(&mut self, tool: usize) -> Part {
        self.calls += 1;
        let AnswerRules { index, marks, tools, .. } = &*self.rules;
        let Some(grammar) = &tools[tool].arguments else { return Part::Free { arguments: true } };
        // What closes a call, or else what can follow it.
        let (ends, more) = match marks.layout {
            Layout::Mistral { .. } => (&marks.ends[..], marks.layout.token(Mark::Call).filter(|_| self.can_call())),
            Layout::Qwen4 { .. } => (&[][..], marks.layout.token(Mark::Over)),
            Layout::Muse { end, .. } => (&marks.ends[..], (self.can_call() || !self.is_held()).then_some(end)),
        };
        let after: Vec<u32> = ends.iter().copied().chain(more).collect();
        Part::Arguments(SpecGrammarSession::new(grammar, index, &after))
    }

    /// The control tokens that can come between two parts.
    fn between(&self) -> impl Iterator<Item = u32> + Clone + '_ {
        let layout = &self.rules.marks.layout;
        let think = layout.token(Mark::Think).filter(|_| self.owes() && !self.thought);
        let call = layout.token(Mark::Call).filter(|_| self.can_call());
        let ends = if self.owes() { &[][..] } else { &self.rules.marks.ends };
        [think, call, layout.token(Mark::Head)].into_iter().flatten().chain(ends.iter().copied())
    }

    /// The part after a token that goes on with a word, or that is the mark after it.
    fn spell(&mut self, word: usize, len: usize, token: u32) -> Option<Part> {
        let bytes = self.rules.index.bytes(token);
        let goes_on = |w: &Word| if bytes.is_empty() { w.text.len() == len && w.mark == Some(token) } else { w.text[len..].starts_with(bytes) };
        let (word, next) = self.alike(word, len).find(|(_, w)| goes_on(w))?;
        let len = len + bytes.len();
        if !bytes.is_empty() && (len < next.text.len() || next.mark.is_some()) {
            return Some(Part::Word { word, len });
        }
        Some(match next.then {
            Then::Reasoning => Part::Reasoning,
            Then::Text => self.rules.begin_text(),
            Then::Aside => Part::Free { arguments: false },
            Then::Message(tool) => self.word(FIRST + 1 + tool, 0),
            Then::Arguments(tool) => self.begin_arguments(tool),
        })
    }

    /// Takes one token. Returns false, and does not move, if it cannot come.
    fn step(&mut self, token: u32) -> bool {
        let rules = self.rules.clone();
        if token as usize >= rules.index.tokens() {
            return false;
        }
        let (can_call, owes) = (self.can_call(), self.owes());
        let next = match (&mut self.part, rules.marks.of(token)) {
            (Part::Ended, _) => return false,
            (&mut Part::Word { word, len }, _) => match self.spell(word, len, token) {
                Some(next) => next,
                None => return false,
            },
            (Part::Text { begun: false, .. }, Some(Mark::Think)) if !self.thought => Part::Reasoning,
            (Part::Text { begun: false, .. }, Some(Mark::Call)) if can_call => self.word(FIRST, 0),
            // Of the marks a JSON text takes those that may come where it is complete.
            (Part::Text { json, begun }, mark) => {
                if !json.commit(&[token]) {
                    return false;
                }
                *begun = true;
                if mark.is_none() {
                    return true;
                }
                Part::Ended
            }
            (Part::Arguments(json), mark) => match (json.commit(&[token]), mark) {
                (false, _) => return false,
                (true, None) => return true,
                (true, Some(Mark::End)) => Part::Ended,
                (true, Some(Mark::Call)) => self.word(FIRST, 0),
                (true, Some(_)) => Part::Between,
            },
            (Part::Between, mark) => match mark.filter(|_| self.between().any(|t| t == token)) {
                None => return false,
                Some(Mark::End) => Part::Ended,
                Some(Mark::Think) => Part::Reasoning,
                Some(_) => self.word(FIRST, 0),
            },
            (Part::Reasoning, Some(Mark::End)) if owes => return false,
            (Part::Reasoning, Some(Mark::Call)) if owes && !can_call => return false,
            (Part::Reasoning, Some(Mark::Thought)) => rules.begin_text(),
            (Part::Free { arguments: false }, Some(Mark::Think)) => Part::Reasoning,
            (Part::Reasoning | Part::Free { .. }, Some(Mark::Call)) if !can_call => Part::Unread,
            (Part::Reasoning | Part::Free { .. }, Some(Mark::Call | Mark::Head)) => self.word(FIRST, 0),
            (Part::Reasoning | Part::Free { .. }, Some(Mark::Over)) if rules.marks.layout.token(Mark::Head).is_some() => Part::Between,
            (_, Some(Mark::End)) => Part::Ended,
            _ => return true,
        };
        self.thought |= matches!(next, Part::Reasoning);
        self.part = next;
        true
    }

    /// The mask for the next token: a window without drafts.
    ///
    /// # Panics
    /// If the mask does not have [`words`](VocabMaskIndex::words) words.
    pub fn mask(&mut self, mask: &mut [u64]) -> Allowed {
        let rules = self.rules.clone();
        let AnswerRules { index, marks, .. } = &*rules;
        assert_eq!(mask.len(), index.words(), "words of a mask");
        let (can_call, owes) = (self.can_call(), self.owes());
        let (think, call) = (marks.layout.token(Mark::Think), marks.layout.token(Mark::Call));
        match &mut self.part {
            Part::Text { json, begun: true } | Part::Arguments(json) => return rules.allowed(json.mask(mask).tokens, mask),
            Part::Text { json, begun: false } => {
                json.mask(mask);
                let instead = [think.filter(|_| !self.thought), call.filter(|_| can_call)];
                instead.into_iter().flatten().for_each(|mark| put(mask, mark, true));
            }
            Part::Reasoning if owes => {
                index.allow_all(mask);
                let never = marks.ends.iter().copied().chain(call.filter(|_| !can_call));
                never.for_each(|mark| put(mask, mark, false));
            }
            Part::Reasoning | Part::Free { .. } | Part::Unread => index.allow_all(mask),
            &mut Part::Word { word, len } => {
                mask.fill(0);
                for (_, word) in self.alike(word, len) {
                    index.allow_beginnings(&word.text[len..], mask);
                    word.mark.filter(|_| word.text.len() == len).iter().for_each(|mark| put(mask, *mark, true));
                }
            }
            Part::Between => {
                mask.fill(0);
                self.between().for_each(|mark| put(mask, mark, true));
            }
            Part::Ended => mask.fill(0),
        }
        rules.allowed(mask.iter().map(|w| w.count_ones() as usize).sum(), mask)
    }

    /// The mask for the token after some drafts, which is that of one row of a window. There is no
    /// such token if the drafts cannot come or if one of them ends the answer; then the mask is left
    /// as it was.
    pub fn mask_after(&mut self, drafts: &[u32], mask: &mut [u64]) -> Option<Allowed> {
        let rules = self.rules.clone();
        if let Some(json) = self.within(drafts) {
            return json.mask_after(drafts, mask).map(|allowed| rules.allowed(allowed.tokens, mask));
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

    /// Lets nothing come any more, as behind the end of the answer.
    #[cfg(feature = "engine")]
    pub(crate) fn close(&mut self) {
        (self.part, self.id) = (Part::Ended, number());
    }

    /// Drafts for what must follow the committed tokens and then `drafts[..len]`, written after
    /// those. Returns how many drafts there are then: `len`, if nothing is certain there or if the
    /// drafts cannot come.
    ///
    /// They are drafts like any other, to be verified. See
    /// [`SpecGrammarSession::fast_forward`]. A control token is among them if no other token can come:
    /// the mark after the name of a tool, or the end of the answer. Of several ends it is the first.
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
        let rules = self.rules.clone();
        let layout = &rules.marks.layout;
        // What can come in place of a text. In a format of messages the head has said that it is one.
        let can_think = layout.token(Mark::Think).is_some() && !self.thought;
        let can_call = layout.token(Mark::Call).is_some() && self.can_call();
        let mark = match &mut self.part {
            Part::Text { begun: false, .. } if can_call || can_think => None,
            Part::Text { json, .. } | Part::Arguments(json) => {
                let n = json.fast_forward(drafts, 0);
                if n > 0 {
                    return n;
                }
                if json.is_full(&[]) {
                    rules.only(json.terminators().iter().copied())
                } else {
                    None
                }
            }
            &mut Part::Word { word, len } => {
                let mut rests = self.alike(word, len).map(|(_, w)| &w.text[len..]);
                let one = rests.next().unwrap_or_default();
                let common = rests.fold(one, |a, b| &a[..a.iter().zip(b).take_while(|(a, b)| a == b).count()]);
                if !common.is_empty() {
                    return rules.index.cut(common, drafts);
                }
                let all_over = self.alike(word, len).all(|(_, w)| w.text.len() == len);
                rules.words[word].mark.filter(|_| all_over)
            }
            Part::Between => rules.only(self.between()),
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
