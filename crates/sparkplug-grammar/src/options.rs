//! Which of the texts of a value a grammar lets through.
//!
//! A schema speaks of values; a value has many JSON texts. [`GrammarOptions::complete`] accepts
//! them all. The narrower choices are sound — whatever they accept conforms to the schema — and
//! exist because a model gains nothing from the freedom: they rule out endless whitespace, and
//! they make the text between two values the only one possible, which is what can be
//! fast-forwarded.

/// The whitespace between tokens of JSON.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Whitespace {
    /// Whatever RFC 8259 allows.
    Any,
    /// Runs of at most this many characters.
    AtMost(u8),
    /// None: `{"a":1,"b":[2,3]}`.
    Compact,
    /// One space after a comma and a colon and no other, as Python's `json.dumps` writes:
    /// `{"a": 1, "b": [2, 3]}`. Chat templates show a model its earlier tool calls this way.
    Spaced,
}

/// The order of an object's members.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemberOrder {
    Any,
    /// As in `properties`, and undeclared names last. An object without `properties` that has a list of
    /// names in `propertyNames` is a record, and its members come in any order.
    Declared,
}

/// The texts of a number.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NumberForm {
    /// Whatever JSON allows: `1e3` and `10.00` are integers.
    Json,
    /// No exponent and no negative zero; an integer has no point; a number the schema spells out
    /// has the one shortest form.
    Plain,
}

/// The texts of the names and constants a schema spells out. Free text may always use escapes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Escapes {
    /// Whatever JSON allows: `"\u0061"` is `"a"`.
    Any,
    /// Only where JSON needs an escape, and then the shortest.
    Needed,
}

/// Names that an object with `properties` does not declare, if the schema has neither
/// `additionalProperties` nor a list of names in `propertyNames` to say.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Undeclared {
    /// Any name with any value, as Draft 7 has it.
    Allowed,
    /// None, as if `additionalProperties` were false. An object then also shows which branch of a
    /// `oneOf` it conforms to, where Draft 7 leaves that open: by the names it has, or by a member that
    /// can only be one constant, and another one in each branch. Such a member is always there, whether
    /// it is required or not.
    Forbidden,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GrammarOptions {
    pub whitespace: Whitespace,
    pub order: MemberOrder,
    pub numbers: NumberForm,
    pub escapes: Escapes,
    pub undeclared: Undeclared,
    /// Containers that may be open at once.
    pub max_depth: u16,
}

/// The nesting that `serde_json` reads.
pub const DEFAULT_MAX_DEPTH: u16 = 127;

impl GrammarOptions {
    /// Every JSON text of every conforming value.
    pub const fn complete() -> GrammarOptions {
        GrammarOptions {
            whitespace: Whitespace::Any,
            order: MemberOrder::Any,
            numbers: NumberForm::Json,
            escapes: Escapes::Any,
            undeclared: Undeclared::Allowed,
            max_depth: DEFAULT_MAX_DEPTH,
        }
    }

    /// One way to write what the schema leaves no choice about. This is what a server should use.
    pub const fn canonical() -> GrammarOptions {
        GrammarOptions {
            whitespace: Whitespace::Spaced,
            order: MemberOrder::Declared,
            numbers: NumberForm::Plain,
            escapes: Escapes::Needed,
            undeclared: Undeclared::Forbidden,
            max_depth: DEFAULT_MAX_DEPTH,
        }
    }
}

impl Default for GrammarOptions {
    fn default() -> GrammarOptions {
        GrammarOptions::complete()
    }
}
