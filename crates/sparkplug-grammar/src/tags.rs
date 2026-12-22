//! Arguments between tags: how some chat formats write a call, instead of as one JSON text.
//!
//! ```text
//! <parameter=city>                      <atem:parameter name="city">Paris</atem:parameter>
//! Paris                                 <atem:parameter name="days">3</atem:parameter>
//! </parameter>                          </atem:invoke>
//! <parameter=days>                      </atem:function_calls>
//! 3
//! </parameter>
//! </function>
//! ```
//!
//! A value stands *bare*: a string as it is, without quotes and escapes, and every other value as its
//! JSON text. So `3` may be a number or a string, and only the schema can tell. The rule here is one that
//! a reader can follow without knowing anything but the name of the argument ([`Kinds`]):
//!
//! > A text is JSON if it is, exactly as it stands, the JSON text of a value of a kind that this
//! > argument may have, strings aside. Any other text is a string.
//!
//! A grammar of such arguments ([`Grammar::tagged_arguments`](crate::Grammar::tagged_arguments)) lets
//! through a text if and only if what this rule makes of it conforms, with two restrictions: where an
//! argument may be an object (an array) as well as a string, no string begins with a brace (a bracket);
//! and numbers have the form that the options say.
use crate::json::is_json;
use crate::number::{Digits, Num};
use crate::schema::{ARRAY, FALSE, NULL, NUMBER, OBJECT, STRING, TRUE};
use std::borrow::Cow;

/// How a chat format writes the arguments of a call that are not one JSON text.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Tags {
    /// A value has lines of its own, and a name stands as it is:
    /// `<parameter=city>⏎Paris⏎</parameter>⏎</function>⏎`.
    Qwen4,
    /// A value stands between its tags, and a name in quotes, escaped as in XML:
    /// `<atem:parameter name="city">Paris</atem:parameter>⏎</atem:invoke>⏎</atem:function_calls>`.
    Muse,
}

/// The texts between names and values, as places in [`Tags::texts`].
pub(crate) const OPEN: usize = 0;
pub(crate) const OPENED: usize = 1;
pub(crate) const CLOSE: usize = 2;
pub(crate) const END: usize = 3;

const QWEN4: [&[u8]; 4] = [b"<parameter=", b">\n", b"\n</parameter>\n", b"</function>\n"];
const MUSE: [&[u8]; 4] = [b"<atem:parameter name=\"", b"\">", b"</atem:parameter>\n", b"</atem:invoke>\n</atem:function_calls>"];

impl Tags {
    pub(crate) const ALL: [Tags; 2] = [Tags::Qwen4, Tags::Muse];

    /// What stands before a name; between a name and its value; after a value; and after the last one.
    /// The first byte of the second is none that a name can have.
    pub(crate) fn texts(self) -> &'static [&'static [u8]; 4] {
        match self {
            Tags::Qwen4 => &QWEN4,
            Tags::Muse => &MUSE,
        }
    }

    /// The tag that ends a value, where it first comes. No end of it is a beginning of it, so there is
    /// always one place at most where it can have begun.
    pub(crate) fn after_value(self) -> &'static [u8] {
        let text = self.texts()[CLOSE];
        &text[..text.len() - 1]
    }

    /// What a value that is JSON may not have in its strings as they are written, for the same reason;
    /// empty if it cannot. JSON has no line end in a string.
    pub(crate) fn never_in_json(self) -> &'static [u8] {
        Some(self.after_value()).filter(|tag| tag[0] >= b' ').unwrap_or_default()
    }

    /// How much of the tag that ends a value stands there before the value has begun: with a line end
    /// before the value, the tag may take that for its own.
    pub(crate) fn begun(self) -> usize {
        matches!(self, Tags::Qwen4) as usize
    }

    /// Whether the end of a value is lost if it is this byte: `\r\n` ends a line as well.
    pub(crate) fn swallows(self, last: u8) -> bool {
        self == Tags::Qwen4 && last == b'\r'
    }

    /// A name as it stands in its tag, or `None` if it cannot.
    pub(crate) fn spelled(self, name: &str) -> Option<Cow<'_, str>> {
        match self {
            Tags::Qwen4 => (!name.contains('>')).then_some(Cow::Borrowed(name)),
            Tags::Muse if name.contains(['&', '<', '>', '"', '\'']) => {
                let escaped = |c: char| match c {
                    '&' => "&amp;".to_string(),
                    '<' => "&lt;".to_string(),
                    '>' => "&gt;".to_string(),
                    '"' => "&quot;".to_string(),
                    '\'' => "&#39;".to_string(),
                    c => c.to_string(),
                };
                Some(Cow::Owned(name.chars().map(escaped).collect()))
            }
            Tags::Muse => Some(Cow::Borrowed(name)),
        }
    }

    /// Whether a name that the schema does not declare may have this character. Such a name is spelled
    /// as it is.
    pub(crate) fn is_plain_in_name(self, char: u32) -> bool {
        let special = match self {
            Tags::Qwen4 => char == '>' as u32,
            Tags::Muse => ['&', '<', '>', '"', '\''].iter().any(|c| char == *c as u32),
        };
        !special && char >= 0x20 && char != 0x7f
    }

    /// Whether a string can stand between the tags as itself, for an argument of these kinds: the value
    /// ends where the text does and not before, and nobody takes it for JSON.
    pub(crate) fn can_hold(self, text: &str, kinds: Kinds) -> bool {
        let tag = self.after_value();
        let mut whole = tag[..self.begun()].to_vec();
        whole.extend(text.as_bytes());
        !contains(&whole, tag) && !text.bytes().last().is_some_and(|last| self.swallows(last)) && !kinds.claims(text)
    }
}

pub(crate) fn contains(text: &[u8], part: &[u8]) -> bool {
    text.windows(part.len()).any(|window| window == part)
}

/// The kinds of JSON values that an argument between tags may have, which is what tells whether its
/// text is JSON or a string. See [`Grammar::argument`](crate::Grammar::argument).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Kinds(pub(crate) u8);

const WORDS: [(&str, u8); 3] = [("null", NULL), ("false", FALSE), ("true", TRUE)];

impl Kinds {
    /// Whether an argument with this text is what the text says as JSON. If not it is a string: the text
    /// itself.
    pub fn is_json(self, text: &str) -> bool {
        match text.as_bytes() {
            [b'{', .., b'}'] => self.0 & OBJECT != 0 && is_json(text),
            [b'[', .., b']'] => self.0 & ARRAY != 0 && is_json(text),
            [b'-' | b'0'..=b'9', ..] => self.0 & NUMBER != 0 && number(text).is_some_and(|n| n.may_end()),
            _ => WORDS.iter().any(|(word, kind)| text == *word && self.0 & kind != 0),
        }
    }

    /// Whether an argument whose text begins like this may still be JSON. As soon as it cannot, the text
    /// is that of a string, and may go out as it comes.
    pub fn may_be_json(self, beginning: &str) -> bool {
        match beginning.as_bytes() {
            [] => self.0 & !STRING != 0,
            [b'{', ..] => self.0 & OBJECT != 0,
            [b'[', ..] => self.0 & ARRAY != 0,
            [b'-' | b'0'..=b'9', ..] => self.0 & NUMBER != 0 && number(beginning).is_some(),
            _ => WORDS.iter().any(|(word, kind)| word.starts_with(beginning) && self.0 & kind != 0),
        }
    }

    /// Whether a string with this text would be taken for JSON, or could not be told from it while it is
    /// written.
    fn claims(self, text: &str) -> bool {
        let opens = |bracket: char, kind: u8| text.starts_with(bracket) && self.0 & kind != 0;
        opens('{', OBJECT) || opens('[', ARRAY) || self.is_json(text)
    }
}

/// The place in a number that the text leads to, if it is one or can become one.
fn number(text: &str) -> Option<Num> {
    let none = Digits::new(std::iter::empty());
    let (first, rest) = text.as_bytes().split_first()?;
    let mut n = Num::first(*first, &none)?;
    rest.iter().all(|b| n.step(*b, &none)).then_some(n)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_text_is_json_if_the_argument_may_be_of_its_kind() {
        let numbers = ["0", "-1", "12", "1.50", "1e5", "-0", "0.0E-3"];
        let texts = ["", " ", "1 ", " 1", "01", "+1", "1.", ".5", "-", "1e", "nul", "nullx", "None", "True", "\"a\"", "{", "}", "{}x", "[1", "{\"a\": }", "é"];
        let all = [("null", NULL), ("true", TRUE), ("false", FALSE), ("{}", OBJECT), ("{\"a\": [1]}", OBJECT), ("[]", ARRAY), ("[1, {}]", ARRAY)];
        for (text, kind) in all.into_iter().chain(numbers.map(|n| (n, NUMBER))) {
            assert!(Kinds(kind).is_json(text) && Kinds(kind | STRING).is_json(text), "{text}");
            assert!(!Kinds(!kind & 127).is_json(text), "{text}");
        }
        for text in texts {
            assert!(!Kinds(127).is_json(text), "{text}");
        }
        // As long as it can still become such a text it is not certain to be a string.
        for (text, kind) in all.into_iter().chain(numbers.map(|n| (n, NUMBER))) {
            for n in 0..=text.len() {
                assert!(Kinds(kind).may_be_json(&text[..n]), "{}", &text[..n]);
                assert!(n == 0 || !Kinds(!kind & 127).may_be_json(&text[..n]) || kind & (TRUE | FALSE | NULL) != 0, "{}", &text[..n]);
            }
        }
        for text in [" ", "1 ", "01", "+1", ".5", "1.x", "nullx", "None", "\"a\"", "é", "tru "] {
            assert!(!Kinds(127).may_be_json(text), "{text}");
        }
        assert!(!Kinds(STRING).may_be_json("") && !Kinds(0).may_be_json(""));
        // Not only what a schema could have in it.
        for text in ["1e99999", "[35e-719481]", "{\"a\": -1E+99999}", &("[".repeat(300) + &"]".repeat(300))] {
            assert!(Kinds(127).is_json(text), "{text}");
        }
    }

    #[test]
    fn names_are_spelled_so_that_they_end_where_they_should() {
        assert_eq!(Tags::Qwen4.spelled("a b\"<&é"), Some("a b\"<&é".into()));
        assert_eq!(Tags::Qwen4.spelled("a>b"), None);
        assert_eq!(Tags::Muse.spelled("a&lt;<b>'\"é"), Some("a&amp;lt;&lt;b&gt;&#39;&quot;é".into()));
        assert_eq!(Tags::Muse.spelled("city"), Some("city".into()));
        for tags in Tags::ALL {
            let ends = tags.texts()[OPENED][0];
            for name in ["", "city", "a&b", "a\"b", "a<b", "ü ü"] {
                assert!(!tags.spelled(name).unwrap().as_bytes().contains(&ends), "{name}");
                assert!(!name.chars().all(|c| tags.is_plain_in_name(c as u32)) || tags.spelled(name) == Some(name.into()), "{name}");
            }
            assert!(!tags.is_plain_in_name(ends as u32) && !tags.is_plain_in_name(10) && tags.is_plain_in_name('é' as u32));
        }
    }

    #[test]
    fn a_string_that_ends_elsewhere_or_is_taken_for_json_cannot_stand_between_tags() {
        let string = Kinds(STRING);
        for text in ["", "a", "null", "1", "{}", "x</parameter>", "\n</parameter", "\n", " \n </atem:parameter", "a\r\nb"] {
            assert!(Tags::ALL.iter().all(|tags| tags.can_hold(text, string)), "{text:?}");
        }
        for (tags, texts) in [
            (Tags::Qwen4, vec!["a\n</parameter>", "a\n</parameter>\n", "</parameter>", "</parameter>x", "a\r", "\r"]),
            (Tags::Muse, vec!["</atem:parameter>", "a</atem:parameter>b"]),
        ] {
            assert!(texts.iter().all(|text| !tags.can_hold(text, string)), "{tags:?}");
            for (text, kind) in [("1", NUMBER), ("null", NULL), ("true", TRUE), ("{", OBJECT), ("{}", OBJECT), ("[draft]", ARRAY)] {
                assert!(!tags.can_hold(text, Kinds(STRING | kind)) && tags.can_hold(text, Kinds(127 & !kind)), "{text}");
            }
        }
    }

    #[test]
    fn no_end_of_the_tag_after_a_value_is_a_beginning_of_it() {
        for tag in Tags::ALL.map(Tags::after_value) {
            assert!((1..tag.len()).all(|n| !tag.ends_with(&tag[..n])));
            // Nor does the first byte come twice, which is why one number says how much of it there is.
            assert_eq!(tag.iter().filter(|b| **b == tag[0]).count(), 1);
        }
    }
}
