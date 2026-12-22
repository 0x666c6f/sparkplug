//! A compiled grammar: the tables the automaton runs on.
//!
//! A *node* is what one value must be: a set of *leaves*, alternatives of which one must pass (or
//! as its formula says, where a `oneOf` could not be decided while compiling). A leaf is a
//! conjunction and holds for each kind of value what that value may be. Containers refer to the
//! nodes of their items and members.
use crate::error::SchemaError;
use crate::number::{Digits, Interval, Num, Point};
use crate::options::GrammarOptions;
use crate::schema::Ignored;
use crate::text::Strings;
use crate::NONE;

/// The words that the threads of one level may take. A container that would need more cannot
/// begin. No schema that is meant to be used comes near: this keeps a step from taking long, and a
/// state from growing, when a schema was made to multiply its alternatives.
pub(crate) const MAX_LEVEL: usize = 1 << 16;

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

/// A JSON grammar, compiled from a schema.
///
/// It is immutable and is shared by the states of all requests that use it.
#[derive(Debug)]
pub struct Grammar {
    pub(crate) options: GrammarOptions,
    pub(crate) root: u32,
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
    /// Words of the largest set of names.
    pub(crate) name_words: usize,
    /// No level can need more than [`MAX_LEVEL`].
    pub(crate) roomy: bool,
    pub(crate) ignored: Vec<Ignored>,
}

impl Grammar {
    /// The values that conform to a Draft 7 schema: OpenAI's `json_schema`.
    pub fn json_schema(schema: &str, options: &GrammarOptions) -> Result<Grammar, SchemaError> {
        crate::compile::compile(schema, options, false)
    }

    /// The objects that conform to a Draft 7 schema: the arguments of a tool with these
    /// `parameters`. `{}` allows any object. A tool that takes nothing has
    /// `{"additionalProperties": false}`, which allows only the empty one.
    pub fn tool_arguments(parameters: &str, options: &GrammarOptions) -> Result<Grammar, SchemaError> {
        crate::compile::compile(parameters, options, true)
    }

    /// All JSON objects: OpenAI's `json_object`.
    pub fn json_object(options: &GrammarOptions) -> Grammar {
        crate::compile::compile("true", options, true).expect("objects exist")
    }

    /// Keywords of the schema that the grammar does not enforce because Draft 7 gives them no
    /// force: `format`, what stands next to a `$ref`, and words it does not know.
    pub fn ignored(&self) -> &[Ignored] {
        &self.ignored
    }

    /// Whether it is certain that every state has a continuation. If not — a `oneOf` has branches
    /// that could not be told apart while compiling, or there are thousands of alternatives — what
    /// the grammar accepts still conforms, but a text may reach a point where nothing can follow.
    pub fn is_free_of_dead_ends(&self) -> bool {
        self.formulas.is_empty() && self.roomy
    }

    /// How many of the leaves are for arrays, and how many for objects.
    pub(crate) fn containers(&self, leaves: Span) -> (usize, usize) {
        let leaves = part(&self.leaves, leaves);
        (leaves.iter().filter(|l| l.array != NONE).count(), leaves.iter().filter(|l| l.object != NONE).count())
    }

    /// The most words that the threads of a level take if they are of these leaves.
    pub(crate) fn words(&self, leaves: Span) -> usize {
        let (arrays, objects) = self.containers(leaves);
        (arrays * 2).max(objects * (2 + self.name_words))
    }

    pub(crate) fn number_reachable(&self, leaf: &Leaf, n: &Num) -> bool {
        part(&self.intervals, leaf.intervals).iter().any(|i| i.reachable(n, leaf.plain))
            || Point::with_digits(part(&self.points, leaf.points), n).iter().any(|p| p.reachable(n, leaf.plain))
    }

    pub(crate) fn number_accepted(&self, leaf: &Leaf, n: &Num) -> bool {
        part(&self.intervals, leaf.intervals).iter().any(|i| i.accepts(n, leaf.plain))
            || Point::with_digits(part(&self.points, leaf.points), n).iter().any(|p| p.accepts(n, leaf.plain))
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

pub(crate) fn insert(bits: &mut [u32], i: usize) {
    bits[i / 32] |= 1 << (i % 32);
}
