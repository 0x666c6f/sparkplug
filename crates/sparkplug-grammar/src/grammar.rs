//! A compiled grammar: the tables the automaton runs on.
//!
//! A *node* is what one value must be: a set of *leaves*, alternatives of which one must pass (or
//! as its formula says, where a `oneOf` could not be decided while compiling). A leaf is a
//! conjunction and holds for each kind of value what that value may be. Containers refer to the
//! nodes of their items and members.
use crate::error::{Reason, SchemaError};
use crate::number::{Digits, Interval, Num, Point};
use crate::options::GrammarOptions;
use crate::schema::Ignored;
use crate::tags::{Kinds, Tags};
use crate::text::{Strings, ROOT};
use crate::NONE;

/// The words that the threads of one level may take. A container that would need more cannot
/// begin. No schema that is meant to be used comes near: this keeps a step from taking long, and a
/// state from growing, when a schema was made to multiply its alternatives.
pub(crate) const MAX_LEVEL: usize = 1 << 16;

/// Bytes reserved by a table, including space left over when it grew.
pub(crate) fn reserved<T>(table: &Vec<T>) -> usize {
    table.capacity() * size_of::<T>()
}

/// A part of one of the lists of a grammar.
pub(crate) type Span = (u32, u32);

pub(crate) fn part<T>(list: &[T], span: Span) -> &[T] {
    &list[span.0 as usize..span.1 as usize]
}

/// How the results of leaves combine, in prefix order: an operator, then its operands.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Op {
    /// The next leaf of the node.
    Leaf,
    /// At least one of so many.
    Any(u32),
    /// Exactly one of so many.
    One(u32),
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct Node {
    pub leaves: Span,
    /// Containers inside each other that a value has at least; [`NONE`] if no value conforms.
    pub height: u32,
    /// Empty if one leaf is enough.
    pub formula: Span,
    /// Words of the largest set of names among its objects.
    pub name_words: u32,
}

#[derive(Debug, Clone)]
pub(crate) struct Leaf {
    /// `null`, `false` and `true`, as the bits of [`crate::schema`].
    pub literals: u8,
    /// Numbers have their plain form only.
    pub plain: bool,
    /// Constants have only the escapes they need.
    pub needed: bool,
    /// A string or a number that passes here also passes in another branch of a `oneOf`: such a
    /// leaf is a reason to refuse a value and never one to continue it.
    pub hopeless: bool,
    pub intervals: Span,
    /// By the rank of their digits.
    pub points: Span,
    /// Numbers of characters, least and most.
    pub lengths: Span,
    /// Ranks of string constants, ascending.
    pub constants: Span,
    pub array: u32,
    pub object: u32,
}

#[derive(Debug, Clone)]
pub(crate) struct Array {
    pub least: u32,
    pub most: u32,
    pub prefix: Vec<u32>,
    /// The node of the items after the prefix; [`NONE`] if there can be none.
    pub rest: u32,
    pub height: u32,
}

#[derive(Debug, Clone)]
pub(crate) struct Object {
    /// Ranks of the declared names, ascending. Bit sets over names count in this order.
    pub names: Vec<u32>,
    /// The node per name; [`NONE`] if no value conforms, and then the name cannot occur.
    pub nodes: Vec<u32>,
    pub required: Vec<u32>,
    /// The names an object can begin with.
    pub open: Vec<u32>,
    /// The names in the order of the schema, and the place of each in it.
    pub order: Vec<u32>,
    pub place: Vec<u32>,
    /// Members come in the order of the schema.
    pub ordered: bool,
    /// Names have only the escapes they need.
    pub needed: bool,
    /// The node of members with other names, or [`NONE`].
    pub extra: u32,
    pub height: u32,
    /// The greatest height of a declared member.
    pub tallest: u32,
}

/// What the text of arguments between tags needs besides the tables of JSON.
#[derive(Debug)]
pub(crate) struct Tagged {
    pub tags: Tags,
    /// The kinds of values that each argument may have, by the rank of its name, ascending.
    pub kinds: Vec<(u32, u8)>,
    /// Those of an argument that the schema does not name.
    pub other: u8,
}

impl Tagged {
    /// The kinds of the argument whose name has this rank, if some object declares it.
    pub fn declared(&self, rank: u32) -> Option<Kinds> {
        let i = self.kinds.binary_search_by_key(&rank, |(rank, _)| *rank).ok()?;
        Some(Kinds(self.kinds[i].1))
    }
}

/// A JSON grammar, compiled from a schema.
///
/// It is immutable and is shared by the states of all requests that use it.
#[derive(Debug)]
pub struct Grammar {
    pub(crate) options: GrammarOptions,
    pub(crate) root: u32,
    /// If the root is an object that stands between tags.
    pub(crate) tagged: Option<Tagged>,
    /// What no string of JSON may contain as it is written, if anything: the tag that would end it.
    pub(crate) never: &'static [u8],
    pub(crate) nodes: Vec<Node>,
    pub(crate) leaves: Vec<Leaf>,
    pub(crate) formulas: Vec<Op>,
    pub(crate) intervals: Vec<Interval>,
    pub(crate) points: Vec<Point>,
    pub(crate) lengths: Vec<(u32, u32)>,
    pub(crate) constants: Vec<u32>,
    pub(crate) arrays: Vec<Array>,
    pub(crate) objects: Vec<Object>,
    pub(crate) digits: Digits,
    pub(crate) strings: Strings,
    /// Why a state may have no continuation, if that is not ruled out.
    pub(crate) obstacle: Option<SchemaError>,
    pub(crate) ignored: Vec<Ignored>,
}

impl Grammar {
    /// The values that conform to a Draft 7 schema: OpenAI's `json_schema`.
    ///
    /// Tuples may also be written as later drafts have them, with `prefixItems` for the first items and
    /// `items` for the others. `propertyNames` may be a list of names in any form, or something that allows
    /// any name or any but the empty one; and `not` may be `{}`, which is a way to say that there is no value.
    /// Anything else they can be is refused as [not supported](crate::Reason::Unsupported).
    ///
    /// ```
    /// use sparkplug_grammar::*;
    /// use std::sync::Arc;
    ///
    /// // As Pydantic writes `dict[Literal["kg", "lb"], tuple[float, str]]`.
    /// let schema = r#"{"type": "object", "propertyNames": {"enum": ["kg", "lb"]}, "additionalProperties": {
    ///     "type": "array", "prefixItems": [{"type": "number"}, {"type": "string"}], "minItems": 2, "maxItems": 2}}"#;
    /// let grammar = Arc::new(Grammar::json_schema(schema, &GrammarOptions::canonical())?);
    /// let ends = |text: &str| {
    ///     let mut state = GrammarState::new(&grammar);
    ///     state.advance(text.as_bytes()) && state.end()
    /// };
    /// assert!(ends(r#"{"lb": [2.2, "about"], "kg": [1, ""]}"#) && ends("{}"));
    /// assert!(!ends(r#"{"g": [1000, ""]}"#) && !ends(r#"{"kg": [1]}"#));
    /// # Ok::<(), sparkplug_grammar::SchemaError>(())
    /// ```
    pub fn json_schema(schema: &str, options: &GrammarOptions) -> Result<Grammar, SchemaError> {
        crate::compile::compile(schema, options, false, None)
    }

    /// The objects that conform to a Draft 7 schema: the arguments of a tool with these
    /// `parameters`. `{}` allows any object. A tool that takes nothing has
    /// `{"additionalProperties": false}`, which allows only the empty one.
    pub fn tool_arguments(parameters: &str, options: &GrammarOptions) -> Result<Grammar, SchemaError> {
        crate::compile::compile(parameters, options, true, None)
    }

    /// The same where a chat format writes each argument between tags and its value bare. The text goes
    /// from behind the name of the tool to the end of the call:
    ///
    /// ```
    /// use sparkplug_grammar::*;
    /// use std::sync::Arc;
    ///
    /// let parameters = r#"{"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": ["integer", "string"]}}, "required": ["city"]}"#;
    /// let grammar = Arc::new(Grammar::tagged_arguments(parameters, &GrammarOptions::canonical(), Tags::Qwen4)?);
    /// let ends = |text: &str| {
    ///     let mut state = GrammarState::new(&grammar);
    ///     state.advance(text.as_bytes()) && state.end()
    /// };
    /// assert!(ends("<parameter=city>\nSão \"Paulo\"\n</parameter>\n</function>\n"));
    /// assert!(ends("<parameter=city>\n75001\n</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n"));
    /// assert!(!ends("<parameter=days>\n3\n</parameter>\n</function>\n"), "no city");
    ///
    /// // Whoever reads the call needs to know what a bare text can be.
    /// assert!(grammar.argument("days").is_json("3") && !grammar.argument("days").is_json("3 or 4"));
    /// assert!(!grammar.argument("city").is_json("75001"), "it is a string");
    /// # Ok::<(), sparkplug_grammar::SchemaError>(())
    /// ```
    ///
    /// Not every text can stand between tags: a string that contains the tag after it cannot, and a name
    /// may not be written at all. Where the schema leaves nothing else, the error says so.
    pub fn tagged_arguments(parameters: &str, options: &GrammarOptions, tags: Tags) -> Result<Grammar, SchemaError> {
        crate::compile::compile(parameters, options, true, Some(tags))
    }

    /// Any arguments between tags: any names, each once, with any texts that can stand there. For a tool
    /// whose arguments are not held to a schema, in an answer whose other parts are held to something: the
    /// call is one call, and it ends.
    pub fn tagged_texts(tags: Tags) -> Grammar {
        let texts = r#"{"additionalProperties": {"type": "string"}}"#;
        crate::compile::compile(texts, &GrammarOptions::canonical(), true, Some(tags)).expect("objects of strings exist")
    }

    /// All JSON objects: OpenAI's `json_object`.
    pub fn json_object(options: &GrammarOptions) -> Grammar {
        crate::compile::compile("true", options, true, None).expect("objects exist")
    }

    /// The tags that the text has if it is one of [arguments between tags](Self::tagged_arguments).
    pub fn tags(&self) -> Option<Tags> {
        self.tagged.as_ref().map(|tagged| tagged.tags)
    }

    /// The kinds of JSON values that an argument of this name may have, which tell what its text between
    /// tags is. None if the grammar is not one of [arguments between tags](Self::tagged_arguments).
    pub fn argument(&self, name: &str) -> Kinds {
        let Some(tagged) = &self.tagged else { return Kinds::default() };
        let declared = tagged.tags.spelled(name).and_then(|name| {
            let node = name.chars().fold(ROOT, |node, c| self.strings.child(node, c as u32));
            tagged.declared(self.strings.rank(node))
        });
        declared.unwrap_or(Kinds(tagged.other))
    }

    /// Keywords of the schema that the grammar does not enforce because Draft 7 gives them no
    /// force: `format`, and words it does not know.
    pub fn ignored(&self) -> &[Ignored] {
        &self.ignored
    }

    /// Whether it is certain that every state has a continuation. If not, what the grammar accepts still
    /// conforms, but a text may reach a point where nothing can follow. [`Self::obstacle`] says why.
    pub fn is_free_of_dead_ends(&self) -> bool {
        self.obstacle.is_none()
    }

    /// What in the schema can lead to a point where nothing can follow: a `oneOf` with branches that could
    /// not be told apart while compiling ([`Reason::Undecided`](crate::Reason::Undecided)), or thousands of
    /// alternatives. Whoever promises an answer that conforms has to refuse such a schema.
    pub fn obstacle(&self) -> Option<&SchemaError> {
        self.obstacle.as_ref()
    }

    /// Bytes of the grammar and its owned buffers, including spare capacity. Excludes allocator
    /// overhead and anything a caller adds, such as the reference counts of an `Arc`.
    pub fn storage_bytes(&self) -> usize {
        let members = self
            .objects
            .iter()
            .map(|o| reserved(&o.names) + reserved(&o.nodes) + reserved(&o.required) + reserved(&o.open) + reserved(&o.order) + reserved(&o.place));
        let obstacle = self.obstacle.as_ref().map_or(0, |e| {
            e.pointer.capacity()
                + match &e.reason {
                    Reason::Malformed { keyword, .. } | Reason::Unsupported(keyword) | Reason::Reference(keyword) | Reason::Unwritable(keyword) => {
                        keyword.capacity()
                    }
                    _ => 0,
                }
        });
        size_of::<Self>()
            + reserved(&self.nodes)
            + reserved(&self.leaves)
            + reserved(&self.formulas)
            + reserved(&self.intervals)
            + reserved(&self.points)
            + reserved(&self.lengths)
            + reserved(&self.constants)
            + reserved(&self.arrays)
            + self.arrays.iter().map(|a| reserved(&a.prefix)).sum::<usize>()
            + reserved(&self.objects)
            + members.sum::<usize>()
            + self.tagged.as_ref().map_or(0, |t| reserved(&t.kinds))
            + self.digits.heap_bytes()
            + self.strings.heap_bytes()
            + reserved(&self.ignored)
            + self.ignored.iter().map(|word| word.pointer.capacity() + word.keyword.capacity()).sum::<usize>()
            + obstacle
    }

    /// How many of the leaves are for arrays, and how many for objects.
    pub(crate) fn containers(&self, leaves: Span) -> (usize, usize) {
        let leaves = part(&self.leaves, leaves);
        (leaves.iter().filter(|l| l.array != NONE).count(), leaves.iter().filter(|l| l.object != NONE).count())
    }

    /// Words of the largest set of names among the objects of some leaves.
    pub(crate) fn name_words(&self, leaves: Span) -> usize {
        let objects = part(&self.leaves, leaves).iter().filter(|l| l.object != NONE);
        objects.map(|l| self.objects[l.object as usize].open.len()).max().unwrap_or(0)
    }

    /// The most words that the threads of a level take if they are of these leaves.
    pub(crate) fn words(&self, leaves: Span) -> usize {
        let (arrays, objects) = self.containers(leaves);
        (arrays * 2).max(objects * (2 + self.name_words(leaves)))
    }

    pub(crate) fn number_reachable(&self, leaf: &Leaf, n: &Num) -> bool {
        part(&self.intervals, leaf.intervals).iter().any(|i| i.reachable(n, leaf.plain))
            || Point::with_digits(part(&self.points, leaf.points), n).iter().any(|p| p.reachable(n, leaf.plain))
    }

    pub(crate) fn number_accepted(&self, leaf: &Leaf, n: &Num) -> bool {
        part(&self.intervals, leaf.intervals).iter().any(|i| i.accepts(n, leaf.plain))
            || Point::with_digits(part(&self.points, leaf.points), n).iter().any(|p| p.accepts(n, leaf.plain))
    }

    /// The string constants of the leaf with a rank in the range.
    pub(crate) fn constants_within(&self, leaf: &Leaf, lo: u32, hi: u32) -> impl Iterator<Item = u32> + '_ {
        let ranks = part(&self.constants, leaf.constants);
        ranks[ranks.partition_point(|r| *r < lo)..].iter().copied().take_while(move |r| *r < hi)
    }

    /// Whether the leaf has a string constant with a rank in the range.
    pub(crate) fn constant_within(&self, leaf: &Leaf, lo: u32, hi: u32) -> bool {
        let ranks = part(&self.constants, leaf.constants);
        ranks.get(ranks.partition_point(|r| *r < lo)).is_some_and(|r| *r < hi)
    }

    /// Whether the leaf accepts a string of `count` characters, which is the constant `rank` if
    /// that is not [`NONE`], and has escapes it does not need if `odd`.
    pub(crate) fn string_accepted(&self, leaf: &Leaf, rank: u32, count: u32, odd: bool) -> bool {
        part(&self.lengths, leaf.lengths).iter().any(|(least, most)| (*least..=*most).contains(&count))
            || rank != NONE && !(leaf.needed && odd) && self.constant_within(leaf, rank, rank + 1)
    }

    /// Whether a value passes a node, by whether it passes each leaf.
    pub(crate) fn passes(&self, node: u32, leaf_passes: impl Fn(u32) -> bool) -> bool {
        if node == NONE {
            return false;
        }
        let node = &self.nodes[node as usize];
        let mut leaves = node.leaves.0..node.leaves.1;
        if node.formula.0 == node.formula.1 {
            return leaves.any(leaf_passes);
        }
        let mut ops = part(&self.formulas, node.formula).iter();
        evaluate(&mut ops, &mut leaves, &leaf_passes)
    }
}

fn evaluate(ops: &mut std::slice::Iter<Op>, leaves: &mut std::ops::Range<u32>, leaf_passes: &impl Fn(u32) -> bool) -> bool {
    // Every operand is read, also when the result is known, to get past it.
    match *ops.next().expect("an operand per operator") {
        Op::Leaf => leaf_passes(leaves.next().expect("a leaf per operand")),
        Op::Any(n) => (0..n).fold(false, |any, _| evaluate(ops, leaves, leaf_passes) | any),
        Op::One(n) => (0..n).map(|_| evaluate(ops, leaves, leaf_passes) as u32).sum::<u32>() == 1,
    }
}

impl Object {
    /// The index of the declared name with this rank.
    pub fn find(&self, rank: u32) -> Option<usize> {
        if rank == NONE {
            return None;
        }
        self.names.binary_search(&rank).ok()
    }

    /// The names with a rank in the range.
    pub fn within(&self, lo: u32, hi: u32) -> std::ops::Range<usize> {
        self.names.partition_point(|r| *r < lo)..self.names.partition_point(|r| *r < hi)
    }

    /// Whether one of the `open` names has a rank in the range.
    pub fn open_within(&self, open: &[u32], lo: u32, hi: u32) -> bool {
        let from = self.names.partition_point(|r| *r < lo);
        self.names[from..].iter().take_while(|r| **r < hi).enumerate().any(|(i, _)| has(open, from + i))
    }

    /// Adds the names that may come next when those before `place`, in the order of the schema,
    /// are used or passed over: up to the next one that is required, or all if members come in any
    /// order. A member must fit into `left` levels of containers.
    pub fn open_from(&self, place: usize, left: u32, height: &impl Fn(u32) -> u32, open: &mut [u32]) {
        for i in self.order[place..].iter().map(|i| *i as usize) {
            if self.nodes[i] != NONE && height(self.nodes[i]) <= left {
                insert(open, i);
            }
            if self.ordered && has(&self.required, i) {
                break;
            }
        }
    }

    /// A required name is still missing.
    pub fn incomplete(&self, open: &[u32]) -> bool {
        self.required.iter().zip(open).any(|(r, o)| r & o != 0)
    }
}

pub(crate) fn has(bits: &[u32], i: usize) -> bool {
    bits[i / 32] >> (i % 32) & 1 != 0
}

/// The words of a set with so many bits.
pub(crate) fn words_for(bits: u32) -> usize {
    bits.div_ceil(32) as usize
}

/// Whether one of the bits from `lo` to before `hi` is set.
pub(crate) fn any_within(bits: &[u32], lo: u32, hi: u32) -> bool {
    if lo >= hi {
        return false;
    }
    let (from, to) = (lo as usize / 32, (hi as usize - 1) / 32);
    let (after, before) = (u32::MAX << (lo % 32), u32::MAX >> (31 - (hi - 1) % 32));
    if from == to {
        return bits[from] & after & before != 0;
    }
    bits[from] & after != 0 || bits[to] & before != 0 || bits[from + 1..to].iter().any(|w| *w != 0)
}

pub(crate) fn insert(bits: &mut [u32], i: usize) {
    bits[i / 32] |= 1 << (i % 32);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn storage_counts_spare_capacity_inside_a_table() {
        let schema = r#"{"type":"object","properties":{"a":{"type":"integer"}}}"#;
        let mut grammar = Grammar::json_schema(schema, &GrammarOptions::canonical()).unwrap();
        let before = grammar.storage_bytes();
        let names = &mut grammar.objects[0].names;
        let old = names.capacity();
        names.reserve(old + 1);
        let extra = (names.capacity() - old) * size_of::<u32>();
        assert_eq!(grammar.storage_bytes(), before + extra);
    }

    #[test]
    fn a_range_of_bits_has_one_or_none() {
        for bits in [[0, 0, 0], [1, 0, 0], [1 << 31, 0, 1], [0, 1 << 7, 0], [0, 0, 1 << 31], [1 << 5, 1 << 9, 1 << 30]] {
            for (lo, hi) in (0..=96).flat_map(|lo| (0..=96).map(move |hi| (lo, hi))) {
                assert_eq!(any_within(&bits, lo, hi), (lo..hi).any(|i| has(&bits, i as usize)), "{bits:?} from {lo} to {hi}");
            }
        }
    }
}
