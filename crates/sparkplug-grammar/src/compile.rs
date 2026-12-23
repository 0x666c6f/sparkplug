//! From a schema to the tables of a grammar.
//!
//! The automaton follows all alternatives of a schema at once, so each of them must stand on its
//! own: it must be known, for each, whether some value conforms. A schema says it the other way
//! round, as assertions that all hold and that may each be a choice. So the compiler multiplies
//! out: what a value must be is a set of places, all of which it conforms to; their `allOf`s join
//! the set, and an `anyOf` makes one *cell* per branch, each with the assertions around it. A
//! member or an item of a cell has again a set of places, one from each assertion that speaks of
//! it, and sets are nodes: the same set is the same node, which is what closes the recursion.
use crate::decimal::{Decimal, Range};
use crate::error::{Reason, SchemaError};
use crate::grammar::{insert, Array, Grammar, Leaf, Node, Object, Op, Span, Tagged, MAX_LEVEL};
use crate::json::{text_size, Value};
use crate::number::{finite, Digits, Interval, Point};
use crate::options::{Escapes, GrammarOptions, MemberOrder, NumberForm, Undeclared};
use crate::schema::{kind, Place, Rule, Schemas, ARRAY, EVERY, FALSE, KINDS, NULL, NUMBER, OBJECT, STRING, TRUE};
use crate::tags::{contains, Kinds, Tags};
use crate::text::Strings;
use crate::NONE;
use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::rc::Rc;

/// Limits. Alternatives multiply, and a short schema can ask for more of them than there is
/// memory; so the cells of a node are limited, and the work on all nodes together, which is
/// counted in places, members and constants looked at. Each counts by its [size](Value::size), and every
/// time: a reference is short, whatever it leads to.
const MAX_CELLS: usize = 5_000;
const MAX_WORK: usize = 2_000_000;
/// `allOf`, `anyOf` and `oneOf` inside each other, references included.
const MAX_NESTING: usize = 200;
/// What may go into telling the branches of `oneOf`s apart, and how deep it looks. Beyond that a
/// `oneOf` stays undecided, which is no error.
const MAX_COMPARING: usize = 200_000;
const LOOK_DEPTH: usize = 6;
/// The same for a `oneOf` of names.
const MAX_WAYS: usize = 100_000;
/// Ranges of numbers beyond the first of each leaf. A byte of a number asks about all that the value may be in,
/// and a union of types multiplies them. This is as many as one node can have.
const MAX_RANGES: usize = MAX_CELLS;

const LITERALS: u8 = NULL | FALSE | TRUE;

/// The assertions of all `parts`, for values of some `kinds`.
#[derive(Debug, Clone, PartialEq)]
struct Cell {
    parts: Vec<Place>,
    kinds: u8,
    hopeless: bool,
}

/// Alternatives. `Any` of nothing is what no value conforms to. `One` knows the place whose `oneOf` it
/// is.
#[derive(Debug, Clone, PartialEq)]
enum Tree {
    Cell(Cell),
    Any(Vec<Tree>),
    One(Place, Vec<Tree>),
}

impl Tree {
    fn never() -> Tree {
        Tree::Any(vec![])
    }

    fn is_never(&self) -> bool {
        matches!(self, Tree::Any(trees) if trees.is_empty())
    }

    /// At least one of the trees, without needless nesting.
    fn any(trees: impl IntoIterator<Item = Tree>) -> Tree {
        let mut flat = vec![];
        for tree in trees {
            match tree {
                Tree::Any(inner) => flat.extend(inner),
                tree => flat.push(tree),
            }
        }
        if flat.len() == 1 {
            flat.remove(0)
        } else {
            Tree::Any(flat)
        }
    }

    /// Exactly one of the trees.
    fn one(place: Place, mut trees: Vec<Tree>) -> Tree {
        trees.retain(|t| !t.is_never());
        match trees.len() {
            0 => Tree::never(),
            1 => trees.remove(0),
            _ => Tree::One(place, trees),
        }
    }

    fn cells<'t>(&'t self, out: &mut Vec<&'t Cell>) {
        match self {
            Tree::Cell(cell) => out.push(cell),
            Tree::Any(trees) | Tree::One(_, trees) => trees.iter().for_each(|t| t.cells(out)),
        }
    }

    fn all_cells(&self) -> Vec<&Cell> {
        let mut cells = vec![];
        self.cells(&mut cells);
        cells
    }

    fn count(&self) -> usize {
        match self {
            Tree::Cell(_) => 1,
            Tree::Any(trees) | Tree::One(_, trees) => trees.iter().map(Tree::count).sum(),
        }
    }

    /// The tree with each cell replaced.
    fn map(&self, f: &mut impl FnMut(&Cell) -> Result<Tree, SchemaError>) -> Result<Tree, SchemaError> {
        Ok(match self {
            Tree::Cell(cell) => f(cell)?,
            Tree::Any(trees) => Tree::any(trees.iter().map(|t| t.map(f)).collect::<Result<Vec<_>, _>>()?),
            Tree::One(place, trees) => Tree::one(*place, trees.iter().map(|t| t.map(f)).collect::<Result<Vec<_>, _>>()?),
        })
    }

    /// The tree for values of these kinds only.
    fn restricted(&self, kinds: u8) -> Tree {
        let cell = |c: &Cell| Ok(if c.kinds & kinds == 0 { Tree::never() } else { Tree::Cell(Cell { kinds: c.kinds & kinds, ..c.clone() }) });
        self.map(&mut { cell }).expect("no error in it")
    }

    /// The result if every cell passes.
    fn passes_everywhere(&self) -> bool {
        match self {
            Tree::Cell(_) => true,
            Tree::Any(trees) => trees.iter().any(Tree::passes_everywhere),
            Tree::One(_, trees) => trees.iter().filter(|t| t.passes_everywhere()).count() == 1,
        }
    }

    /// The place of the first `oneOf` in it that is not decided.
    fn undecided(&self) -> Option<Place> {
        match self {
            Tree::Cell(_) => None,
            Tree::Any(trees) => trees.iter().find_map(Tree::undecided),
            Tree::One(place, _) => Some(*place),
        }
    }
}

struct Member<'a> {
    name: &'a str,
    places: Vec<Place>,
    required: bool,
}

/// The assertions of a set of places in one.
struct Merged<'a> {
    /// Kinds of which there may be a value, as far as can be told without looking into containers.
    kinds: u8,
    integer: bool,
    range: Range,
    length: (u32, u32),
    items: (u32, u32),
    prefix: Vec<Vec<Place>>,
    rest: Vec<Place>,
    members: Vec<Member<'a>>,
    /// Where each name is among the members.
    index: HashMap<&'a str, usize>,
    /// Has `properties`; has `additionalProperties`; has a list of names.
    declares: bool,
    says: bool,
    lists: bool,
    extra: Vec<Place>,
    values: Option<Vec<&'a Value>>,
    /// Whether it is a leaf already.
    used: std::cell::Cell<bool>,
}

impl<'a> Merged<'a> {
    fn member(&self, name: &str) -> Option<&Member<'a>> {
        self.index.get(name).map(|i| &self.members[*i])
    }

    /// The member of this name if it is required.
    fn required(&self, name: &str) -> Option<&Member<'a>> {
        self.member(name).filter(|m| m.required)
    }

    /// How much there is to look at.
    fn size(&self) -> usize {
        let members = self.members.iter().map(|m| text_size(m.name.len()) + m.places.len()).sum::<usize>();
        1 + members + self.prefix.iter().map(|set| 1 + set.len()).sum::<usize>() + self.range.size() + self.values_size()
    }

    fn values_size(&self) -> usize {
        self.values.iter().flatten().map(|value| value.size()).sum()
    }

    /// Whether every value of one `kind` that these assertions allow is known to follow `rule`.
    fn implies(&self, rule: &Rule, kind: u8) -> bool {
        let inside = |(least, most): (u32, u32), of: (u32, u32)| of.0 <= least && most <= of.1;
        let follows = match kind {
            NUMBER => (self.integer || !rule.integer) && rule.range.contains_all(&self.range),
            STRING => inside(self.length, rule.length),
            ARRAY => inside(self.items, rule.items) && (rule.prefix.is_empty() && rule.rest.is_none() || self.items.1 == 0),
            OBJECT => rule.members.is_empty() && rule.undeclared.is_none() && rule.required.iter().all(|name| self.required(name).is_some()),
            _ => true,
        };
        follows && rule.kinds & kind != 0 && rule.values.is_none()
    }
}

/// A leaf with nodes by number and everything else by value.
#[derive(Debug, Clone, Default, PartialEq)]
struct LeafDraft<'a> {
    literals: u8,
    intervals: Vec<(Range, bool)>,
    points: Vec<Decimal>,
    lengths: Vec<(u32, u32)>,
    constants: Vec<&'a str>,
    array: Option<ArrayDraft>,
    object: Option<ObjectDraft<'a>>,
    /// Within an undecided `oneOf`: judged by what the schema says and by no narrower option, for
    /// a value that one branch refused only for its form would count as passing the other alone.
    exact: bool,
    hopeless: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct ArrayDraft {
    least: u32,
    most: u32,
    prefix: Vec<u32>,
    rest: u32,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct ObjectDraft<'a> {
    names: Vec<(&'a str, u32, bool)>,
    extra: u32,
    /// Its members come in any order, whatever the options say.
    record: bool,
}

impl LeafDraft<'_> {
    fn has_scalars(&self) -> bool {
        self.literals != 0 || !self.intervals.is_empty() || !self.points.is_empty() || !self.lengths.is_empty() || !self.constants.is_empty()
    }

    /// The kinds of the values that pass, by the height of nodes.
    fn kinds(&self, height: impl Fn(u32) -> u32) -> u8 {
        let has = |some: bool, kind: u8| if some { kind } else { 0 };
        self.literals
            | has(!self.intervals.is_empty() || !self.points.is_empty(), NUMBER)
            | has(!self.lengths.is_empty() || !self.constants.is_empty(), STRING)
            | has(self.array.as_ref().is_some_and(|a| a.height(&height) != NONE), ARRAY)
            | has(self.object.as_ref().is_some_and(|o| o.height(&height) != NONE), OBJECT)
    }
}

#[derive(Clone)]
struct Draft<'a> {
    leaves: Vec<LeafDraft<'a>>,
    formula: Vec<Op>,
}

/// The arguments of a call that stand between tags.
struct TaggedDraft<'a> {
    tags: Tags,
    /// Per name that some alternative declares, and for the others.
    kinds: HashMap<&'a str, u8>,
    other: u8,
}

struct Compiler<'a> {
    schemas: Schemas<'a>,
    options: GrammarOptions,
    /// Some option is narrower than what the schema says.
    narrow: bool,
    expanded: HashMap<Place, Rc<Tree>>,
    merged: HashMap<Vec<Place>, Rc<Merged<'a>>>,
    numbers: HashMap<(Vec<Place>, bool), u32>,
    /// The nodes to make, by number.
    sets: Vec<(Vec<Place>, bool)>,
    /// The first `oneOf` that could not be decided.
    undecided: Option<Place>,
    work: usize,
    comparing: usize,
    ranges: usize,
}

/// `tags`: the object is not written as JSON but as arguments between tags.
pub(crate) fn compile(schema: &str, options: &GrammarOptions, objects_only: bool, tags: Option<Tags>) -> Result<Grammar, SchemaError> {
    let parsed = Value::parse(schema).map_err(|e| SchemaError { pointer: "#".into(), reason: Reason::NotJson(e) })?;
    let mut c = Compiler {
        schemas: Schemas::new(&parsed),
        options: *options,
        narrow: options.order == MemberOrder::Declared
            || options.numbers == NumberForm::Plain
            || options.escapes == Escapes::Needed
            || options.undeclared == Undeclared::Forbidden,
        expanded: HashMap::new(),
        merged: HashMap::new(),
        numbers: HashMap::new(),
        sets: vec![],
        undecided: None,
        work: 0,
        comparing: 0,
        ranges: 0,
    };
    let root = c.schemas.root()?;
    let mut set = vec![root];
    if objects_only {
        set.push(c.schemas.objects());
    }
    let mut root = c.node(set, false)?;
    let mut drafts = vec![];
    while drafts.len() < c.sets.len() {
        let (set, exact) = c.sets[drafts.len()].clone();
        drafts.push(c.draft(&set, exact)?);
    }
    let mut heights = heights(&drafts, options.max_depth as u32);
    let unsatisfiable = || Err(SchemaError { pointer: "#".into(), reason: Reason::Unsatisfiable });
    if heights[root as usize] == NONE {
        return unsatisfiable();
    }
    let mut tagged = None;
    if let Some(tags) = tags {
        let (between_tags, draft) = c.between_tags(&mut drafts, &heights, root, tags)?;
        (root, tagged) = (between_tags, Some(draft));
        heights = self::heights(&drafts, options.max_depth as u32);
        if heights[root as usize] == NONE {
            return unsatisfiable();
        }
    }
    let mut grammar = build(drafts, &heights, root, options, std::mem::take(&mut c.schemas.ignored), tagged);
    if let Some(node) = grammar.nodes.iter().position(|node| grammar.words(node.leaves) > MAX_LEVEL) {
        return c.too_complex(&c.sets[node].0);
    }
    if let Some(place) = c.undecided {
        grammar.obstacle = Some(SchemaError { pointer: c.schemas.pointer(place).into(), reason: Reason::Undecided });
    }
    Ok(grammar)
}

fn union(a: &[Place], b: &[Place]) -> Vec<Place> {
    let mut all = [a, b].concat();
    all.sort_unstable();
    all.dedup();
    all
}

impl<'a> Compiler<'a> {
    fn too_complex<T>(&self, places: &[Place]) -> Result<T, SchemaError> {
        let pointer = places.iter().map(|p| self.schemas.pointer(*p)).find(|p| !p.is_empty()).unwrap_or("#");
        Err(SchemaError { pointer: pointer.into(), reason: Reason::TooComplex })
    }

    /// `text` cannot be written between tags. The place is that of the first of `nodes` whose schema has one: a
    /// member's own, and where that has none, the object's.
    fn unwritable(&self, text: &str, nodes: &[u32]) -> SchemaError {
        let places = nodes.iter().filter_map(|node| self.sets.get(*node as usize)).flat_map(|set| &set.0);
        let pointer = places.map(|p| self.schemas.pointer(*p)).find(|p| !p.is_empty()).unwrap_or("#");
        SchemaError { pointer: pointer.into(), reason: Reason::Unwritable(text.into()) }
    }

    fn spend(&mut self, work: usize, on: &[Place]) -> Result<(), SchemaError> {
        self.work += work;
        if self.work > MAX_WORK {
            self.too_complex(on)
        } else {
            Ok(())
        }
    }

    /// The node of a value that conforms to all of the places.
    fn node(&mut self, mut set: Vec<Place>, exact: bool) -> Result<u32, SchemaError> {
        set.sort_unstable();
        set.dedup();
        let key = (set, exact && self.narrow);
        if let Some(node) = self.numbers.get(&key) {
            return Ok(*node);
        }
        self.spend(key.0.len() + 1, &key.0)?;
        self.sets.push(key.clone());
        self.numbers.insert(key, self.sets.len() as u32 - 1);
        Ok(self.sets.len() as u32 - 1)
    }

    /// The alternatives of one place, as the schema has them.
    fn expand(&mut self, place: Place, within: &mut Vec<Place>) -> Result<Rc<Tree>, SchemaError> {
        if let Some(tree) = self.expanded.get(&place) {
            return Ok(tree.clone());
        }
        if within.contains(&place) {
            return Err(SchemaError { pointer: self.schemas.pointer(place).into(), reason: Reason::Circular });
        }
        if within.len() == MAX_NESTING {
            return self.too_complex(&[place]);
        }
        within.push(place);
        let rule = self.schemas.rule(place)?;
        let mut tree = Tree::Cell(Cell { parts: vec![place], kinds: rule.kinds, hopeless: false });
        for place in &rule.all_of {
            let other = self.expand(*place, within)?;
            tree = self.both(&tree, &other)?;
        }
        if let Some(places) = &rule.any_of {
            let branches = self.branches(places, within)?;
            tree = self.both(&tree, &Tree::any(branches))?;
        }
        if let Some(places) = &rule.one_of {
            let branches = self.branches(places, within)?;
            let one = self.one_required(places)?.unwrap_or_else(|| Tree::one(place, branches));
            tree = self.both(&tree, &one)?;
        }
        within.pop();
        let tree = Rc::new(tree);
        self.expanded.insert(place, tree.clone());
        Ok(tree)
    }

    fn branches(&mut self, places: &[Place], within: &mut Vec<Place>) -> Result<Vec<Tree>, SchemaError> {
        let mut cells = 0;
        let mut branches = vec![];
        for place in places {
            let tree = self.expand(*place, within)?;
            cells += tree.count();
            if cells > MAX_CELLS {
                return self.too_complex(places);
            }
            branches.push(Tree::clone(&tree));
        }
        Ok(branches)
    }

    /// `oneOf` of places that only have `required`, a common way to say "either this member or
    /// that". It is `anyOf` of objects that have the names of one branch and lack one of each
    /// other branch.
    fn one_required(&mut self, places: &[Place]) -> Result<Option<Tree>, SchemaError> {
        let rules = places.iter().map(|p| self.schemas.rule(*p)).collect::<Result<Vec<Rc<Rule<'a>>>, _>>()?;
        if places.len() < 2 || rules.iter().any(|r| r.only_required().is_none()) {
            return Ok(None);
        }
        let mut alternatives = vec![];
        let mut size = 0;
        for (i, rule) in rules.iter().enumerate() {
            let has: HashSet<&str> = rule.required.iter().copied().collect();
            // Ways to lack something of every other branch.
            let mut ways: Vec<Vec<Place>> = vec![vec![places[i]]];
            for (_, other) in rules.iter().enumerate().filter(|(j, _)| *j != i) {
                size += other.required.len() + ways.iter().map(Vec::len).sum::<usize>();
                if ways.len() > 64 || size > MAX_WAYS {
                    return Ok(None);
                }
                let lacking: Vec<Place> = other.required.iter().filter(|n| !has.contains(**n)).map(|n| self.schemas.without(n)).collect();
                if alternatives.len() + ways.len() * lacking.len() > MAX_CELLS {
                    return Ok(None);
                }
                ways = ways.iter().flat_map(|w| lacking.iter().map(|l| union(w, &[*l]))).collect();
                ways.sort_unstable();
                ways.dedup();
            }
            alternatives.extend(ways.into_iter().map(|parts| Tree::Cell(Cell { parts, kinds: OBJECT, hopeless: false })));
        }
        Ok(Some(Tree::any(alternatives)))
    }

    /// What conforms to both trees.
    fn both(&mut self, a: &Tree, b: &Tree) -> Result<Tree, SchemaError> {
        let (x, y) = (a.all_cells(), b.all_cells());
        let parts = |cells: &[&Cell]| cells.iter().map(|c| c.parts.len() + 1).sum::<usize>();
        self.spend(parts(&x) * y.len() + parts(&y) * x.len(), x.first().map_or(&[], |c| &c.parts))?;
        if x.len() * y.len() > MAX_CELLS {
            return self.too_complex(&x[0].parts);
        }
        a.map(&mut |x| {
            b.map(&mut |y| {
                let kinds = x.kinds & y.kinds;
                Ok(if kinds == 0 { Tree::never() } else { Tree::Cell(Cell { parts: union(&x.parts, &y.parts), kinds, hopeless: false }) })
            })
        })
    }

    /// The alternatives of a value that conforms to all of the places.
    fn tree(&mut self, set: &[Place]) -> Result<Tree, SchemaError> {
        let mut tree = Tree::Cell(Cell { parts: vec![], kinds: EVERY, hopeless: false });
        for place in set {
            let other = self.expand(*place, &mut vec![])?;
            tree = self.both(&tree, &other)?;
        }
        Ok(tree)
    }

    fn merge(&mut self, parts: &[Place]) -> Result<Rc<Merged<'a>>, SchemaError> {
        if let Some(merged) = self.merged.get(parts) {
            return Ok(merged.clone());
        }
        let rules = parts.iter().map(|p| self.schemas.rule(*p)).collect::<Result<Vec<_>, _>>()?;
        self.spend(rules.iter().map(|r| r.size()).sum::<usize>() * rules.len(), parts)?;
        let most = |f: &dyn Fn(&Rule) -> u32| rules.iter().map(|r| f(r)).max().unwrap_or(0);
        let least = |f: &dyn Fn(&Rule) -> u32| rules.iter().map(|r| f(r)).min().unwrap_or(u32::MAX);
        let mut m = Merged {
            kinds: rules.iter().fold(EVERY, |k, r| k & r.kinds),
            integer: rules.iter().any(|r| r.integer),
            range: Range::default(),
            length: (most(&|r| r.length.0), least(&|r| r.length.1)),
            items: (most(&|r| r.items.0), least(&|r| r.items.1)),
            prefix: vec![],
            rest: rules.iter().filter_map(|r| r.rest).collect(),
            members: vec![],
            index: HashMap::new(),
            declares: rules.iter().any(|r| r.declares),
            says: rules.iter().any(|r| r.undeclared.is_some()),
            lists: rules.iter().any(|r| r.lists),
            extra: rules.iter().filter_map(|r| r.undeclared).collect(),
            values: None,
            used: false.into(),
        };
        for rule in &rules {
            rule.range.lo.iter().for_each(|b| m.range.at_least(b.clone()));
            rule.range.hi.iter().for_each(|b| m.range.at_most(b.clone()));
        }
        m.range = finite(m.range);
        // Beyond the doubles there is nothing, and its integers would have thousands of digits.
        if m.integer && !m.range.is_empty() {
            m.range = m.range.to_integers();
        }
        let prefix = rules.iter().map(|r| r.prefix.len()).max().unwrap_or(0).min(m.items.1 as usize);
        m.prefix = (0..prefix).map(|i| rules.iter().filter_map(|r| r.item(i)).collect()).collect();
        // What is declared comes before what is only in a list of names, wherever that stands: a list has no order.
        let members = |lists: bool| rules.iter().filter(move |r| r.lists == lists).flat_map(|r| r.members.iter().map(|(name, _)| *name));
        for name in members(false).chain(members(true)).chain(rules.iter().flat_map(|r| r.required.iter().copied())) {
            m.index.entry(name).or_insert_with(|| {
                m.members.push(Member { name, places: vec![], required: false });
                m.members.len() - 1
            });
        }
        for rule in &rules {
            let mut declared = vec![false; m.members.len()];
            for (name, place) in &rule.members {
                m.members[m.index[name]].places.push(*place);
                declared[m.index[name]] = true;
            }
            if let Some(place) = rule.undeclared {
                let others = m.members.iter_mut().zip(&declared).filter(|(_, declared)| !**declared);
                others.for_each(|(member, _)| member.places.push(place));
            }
            for name in &rule.required {
                m.members[m.index[name]].required = true;
            }
        }
        for (kind, empty) in [(NUMBER, m.range.is_empty()), (STRING, m.length.0 > m.length.1), (ARRAY, m.items.0 > m.items.1)] {
            if empty {
                m.kinds &= !kind;
            }
        }
        if let Some(source) = rules.iter().position(|r| r.values.is_some()) {
            let mut kept: Vec<&'a Value> = vec![];
            for value in rules[source].values.iter().flatten() {
                // A number that no double holds is not written, whoever spells it out.
                let mut follows = !matches!(value, Value::Number(n) if !m.range.contains(n));
                for (i, rule) in rules.iter().enumerate() {
                    follows = follows && (i == source || rule.has(value)) && self.schemas.follows(rule, value, 0)?;
                }
                if follows {
                    kept.push(value);
                }
            }
            m.kinds = kept.iter().fold(0, |k, v| k | kind(v));
            m.values = Some(kept);
        }
        let merged = Rc::new(m);
        self.merged.insert(parts.to_vec(), merged.clone());
        Ok(merged)
    }

    /// The tree without the cells that no value conforms to, and with every `oneOf` decided that
    /// can be: branches of which no value conforms to two are alternatives like any other.
    fn settle(&mut self, tree: &Tree) -> Result<Tree, SchemaError> {
        match tree {
            Tree::Cell(cell) => {
                let kinds = cell.kinds & self.merge(&cell.parts)?.kinds;
                Ok(if kinds == 0 { Tree::never() } else { Tree::Cell(Cell { kinds, ..cell.clone() }) })
            }
            Tree::Any(trees) => Ok(Tree::any(trees.iter().map(|t| self.settle(t)).collect::<Result<Vec<_>, _>>()?)),
            Tree::One(place, trees) => {
                let cells = tree.all_cells();
                self.spend(cells.len() * KINDS.len(), &cells[0].parts)?;
                let branches = trees.iter().map(|t| self.settle(t)).collect::<Result<Vec<_>, _>>()?;
                let branches = match Tree::one(*place, branches) {
                    Tree::One(_, branches) => branches,
                    decided => return Ok(decided),
                };
                if self.exclusive(&branches)? {
                    return Ok(Tree::any(branches));
                }
                // The first byte of a value tells its kind, so each kind is a `oneOf` by itself.
                let mut settled = vec![];
                for kind in KINDS {
                    let of_kind = Tree::one(*place, branches.iter().map(|t| t.restricted(kind)).collect());
                    settled.push(match of_kind {
                        Tree::One(_, branches) if self.exclusive(&branches)? => Tree::any(branches),
                        Tree::One(_, branches) if kind & LITERALS != 0 => {
                            let mut passing = branches.into_iter().filter(Tree::passes_everywhere);
                            passing.next().filter(|_| passing.next().is_none()).unwrap_or(Tree::never())
                        }
                        Tree::One(place, branches) => self.without_hopeless(place, kind, branches)?,
                        decided => decided,
                    });
                }
                Ok(Tree::any(settled))
            }
        }
    }

    /// The tree with those `oneOf`s decided as well whose branches are told apart by the form that the
    /// options give to objects. An object has no name that its branch does not declare, and another
    /// branch may require one. And it has every member that can only be one constant, and another one in
    /// each branch, whether that is required or not: all that it says is which branch this is.
    ///
    /// What is written for one branch must not conform to another as the schema has it, which may be more
    /// than is written for that one.
    fn settle_by_form(&mut self, tree: &Tree) -> Result<Tree, SchemaError> {
        let trees = match tree {
            Tree::Cell(_) => return Ok(tree.clone()),
            Tree::Any(trees) => return Ok(Tree::any(trees.iter().map(|t| self.settle_by_form(t)).collect::<Result<Vec<_>, _>>()?)),
            Tree::One(_, trees) => trees,
        };
        let cells: Vec<Vec<&Cell>> = trees.iter().map(Tree::all_cells).collect();
        if cells.iter().flatten().any(|c| c.kinds != OBJECT) {
            return Ok(tree.clone());
        }
        let written = trees.iter().map(|t| self.settle_by_form(t)).collect::<Result<Vec<_>, _>>()?;
        if written.iter().any(|t| t.undecided().is_some()) {
            return Ok(tree.clone());
        }
        let tags: Vec<Place> = self.tags(&cells)?.into_iter().map(|name| self.schemas.with(name)).collect();
        if tags.is_empty() {
            for (i, x) in written.iter().enumerate().flat_map(|(i, t)| t.all_cells().into_iter().map(move |c| (i, c))) {
                for y in cells.iter().enumerate().filter(|(j, _)| *j != i).flat_map(|(_, cells)| cells) {
                    if !self.apart(x, y)? {
                        return Ok(tree.clone());
                    }
                }
            }
        }
        Tree::any(written).map(&mut |c| Ok(Tree::Cell(Cell { parts: union(&c.parts, &tags), ..c.clone() })))
    }

    /// Whether it is certain that no object which is written for `x` conforms to `y`.
    fn apart(&mut self, x: &Cell, y: &Cell) -> Result<bool, SchemaError> {
        let (m, other) = (self.merge(&x.parts)?, self.merge(&y.parts)?);
        // An object that is a constant has all its names, whatever the options say.
        let names = if m.values.is_none() && self.closes(&m) { &other.members[..] } else { &[] };
        let missing = names.iter().position(|member| member.required && m.member(member.name).is_none());
        let bytes: usize = names.iter().take(missing.map_or(names.len(), |i| i + 1)).map(|member| member.name.len()).sum();
        self.comparing += x.parts.len() + y.parts.len() + missing.unwrap_or(names.len()) + bytes / 256;
        Ok(self.comparing <= MAX_COMPARING && (missing.is_some() || !self.possible(&union(&x.parts, &y.parts), OBJECT, 0)?))
    }

    /// Whether the options keep an object to the names that the schema has for it.
    fn closes(&self, m: &Merged<'a>) -> bool {
        self.options.undeclared == Undeclared::Forbidden && m.declares && !m.says
    }

    /// Marks the branches whose values all conform to another branch. All values are of one `kind`.
    fn without_hopeless(&mut self, place: Place, kind: u8, branches: Vec<Tree>) -> Result<Tree, SchemaError> {
        let mut hopeless = vec![false; branches.len()];
        for (i, a) in branches.iter().enumerate() {
            for (_, b) in branches.iter().enumerate().filter(|(j, _)| *j != i) {
                self.comparing += 1;
                if hopeless[i] || self.comparing > MAX_COMPARING {
                    break;
                }
                hopeless[i] = b.undecided().is_none() && self.within(a, b)?;
            }
            // The marks are for strings and numbers. Of containers it is enough to know that there is a branch
            // without one, so a thousand of them need not all be compared.
            if !hopeless[i] && kind & (ARRAY | OBJECT) != 0 {
                return Ok(Tree::One(place, branches));
            }
        }
        if !hopeless.contains(&false) {
            return Ok(Tree::never());
        }
        let mark = |(tree, hopeless): (&Tree, &bool)| tree.map(&mut |c| Ok(Tree::Cell(Cell { hopeless: *hopeless || c.hopeless, ..c.clone() })));
        Ok(Tree::One(place, branches.iter().zip(&hopeless).map(mark).collect::<Result<_, _>>()?))
    }

    /// Whether every value of `a` is known to be one of `b`. Both are of one kind.
    fn within(&mut self, a: &Tree, b: &Tree) -> Result<bool, SchemaError> {
        for x in a.all_cells() {
            let mut found = false;
            for y in b.all_cells() {
                found = found || self.comparing <= MAX_COMPARING && self.cell_within(x, y)?;
            }
            if !found {
                return Ok(false);
            }
        }
        Ok(true)
    }

    fn cell_within(&mut self, x: &Cell, y: &Cell) -> Result<bool, SchemaError> {
        let m = self.merge(&x.parts)?;
        self.comparing += y.parts.len();
        for part in y.parts.iter().filter(|p| !x.parts.contains(p)) {
            let rule = self.schemas.rule(*part)?;
            // Of an object without `properties` all names that it requires are looked up.
            self.comparing += m.values_size() + if x.kinds == OBJECT && rule.members.is_empty() { rule.size() } else { 0 };
            if let Some(values) = &m.values {
                for value in values.iter().filter(|v| kind(v) & x.kinds != 0) {
                    if !rule.has(value) || !self.schemas.follows(&rule, value, 0)? {
                        return Ok(false);
                    }
                }
            } else if !m.implies(&rule, x.kinds) {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// Whether it is certain that no value conforms to two of the branches.
    fn exclusive(&mut self, branches: &[Tree]) -> Result<bool, SchemaError> {
        let cells: Vec<Vec<&Cell>> = branches.iter().map(Tree::all_cells).collect();
        if self.tagged(&cells)? {
            return Ok(true);
        }
        for (i, a) in cells.iter().enumerate() {
            for x in a {
                for y in cells[..i].iter().flatten() {
                    self.comparing += x.parts.len() + y.parts.len();
                    let kinds = x.kinds & y.kinds;
                    if self.comparing > MAX_COMPARING || kinds != 0 && self.possible(&union(&x.parts, &y.parts), kinds, 0)? {
                        return Ok(false);
                    }
                }
            }
        }
        Ok(true)
    }

    /// Whether a member tells the branches apart: each of them requires it and allows other
    /// constants for it than the rest. Looking at two branches at a time finds that too, but not
    /// when there are a thousand.
    fn tagged(&mut self, branches: &[Vec<&Cell>]) -> Result<bool, SchemaError> {
        let Some(first) = branches.iter().flatten().next() else { return Ok(true) };
        let first = self.merge(&first.parts)?;
        for member in first.members.iter().filter(|m| m.required) {
            if self.tells_apart(member.name, branches, true)? {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// All members that tell those objects of the branches apart which have them. A branch that does not
    /// require such a member allows just one constant for it, and leaves it to the object to have it.
    fn tags(&mut self, branches: &[Vec<&Cell>]) -> Result<Vec<&'a str>, SchemaError> {
        let first = self.merge(&branches[0][0].parts)?;
        let mut tags = vec![];
        for member in &first.members {
            let before = self.work;
            if self.comparing <= MAX_COMPARING && self.tells_apart(member.name, branches, false)? {
                tags.push(member.name);
            } else {
                // Most members are looked at in vain, and there may be a thousand of them in each `oneOf`.
                self.comparing += self.work - before + 1;
            }
        }
        Ok(tags)
    }

    fn tells_apart(&mut self, name: &str, branches: &[Vec<&Cell>], required: bool) -> Result<bool, SchemaError> {
        let mut taken: HashMap<&'a Value, usize> = HashMap::new();
        for (i, cell) in branches.iter().enumerate().flat_map(|(i, cells)| cells.iter().map(move |c| (i, *c))) {
            if self.comparing > MAX_COMPARING {
                return Ok(false);
            }
            let before = self.work;
            let m = self.merge(&cell.parts)?;
            // An object that is a constant has it or not: nothing can be left to it, and nobody asks what it might be.
            let fits = |member: &&Member| cell.kinds == OBJECT && (member.required || !required && m.values.is_none());
            let Some(member) = m.member(name).filter(fits) else { return Ok(false) };
            let Some(constants) = self.constants(&member.places)? else { return Ok(false) };
            self.comparing += self.work - before + 1;
            let is_known = member.required || constants.len() == 1;
            if !is_known || self.comparing > MAX_COMPARING || constants.into_iter().any(|c| *taken.entry(c).or_insert(i) != i) {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// The constants that a value which conforms to all of the places may be, if they are given.
    fn constants(&mut self, set: &[Place]) -> Result<Option<Vec<&'a Value>>, SchemaError> {
        let tree = self.tree(set)?;
        let mut constants = vec![];
        for cell in tree.all_cells() {
            let m = self.merge(&cell.parts)?;
            self.comparing += m.values_size();
            let Some(values) = &m.values else { return Ok(None) };
            constants.extend(values);
        }
        Ok(Some(constants))
    }

    /// False if it is certain that no value of these kinds conforms to all parts.
    fn possible(&mut self, parts: &[Place], kinds: u8, depth: usize) -> Result<bool, SchemaError> {
        if depth > LOOK_DEPTH || self.comparing > MAX_COMPARING {
            return Ok(true);
        }
        let before = self.work;
        let m = self.merge(parts)?;
        self.comparing += self.work - before;
        let kinds = kinds & m.kinds;
        if kinds & !(ARRAY | OBJECT) != 0 || kinds != 0 && m.values.is_some() {
            return Ok(true);
        }
        if kinds & ARRAY != 0 {
            let needed = m.prefix.iter().chain([&m.rest]).take(m.items.0 as usize);
            if self.all_possible(needed, depth)? {
                return Ok(true);
            }
        }
        Ok(kinds & OBJECT != 0 && self.all_possible(m.members.iter().filter(|m| m.required).map(|m| &m.places), depth)?)
    }

    fn all_possible<'s>(&mut self, sets: impl Iterator<Item = &'s Vec<Place>>, depth: usize) -> Result<bool, SchemaError> {
        for set in sets {
            let before = self.work;
            let tree = self.tree(set)?;
            self.comparing += self.work - before;
            let mut possible = false;
            for cell in tree.all_cells() {
                possible = possible || self.possible(&cell.parts, cell.kinds, depth + 1)?;
            }
            if !possible {
                return Ok(false);
            }
        }
        Ok(true)
    }

    fn draft(&mut self, set: &[Place], exact: bool) -> Result<Draft<'a>, SchemaError> {
        let tree = self.tree(set)?;
        let mut tree = self.settle(&tree)?;
        if !exact && self.options.undeclared == Undeclared::Forbidden {
            tree = self.settle_by_form(&tree)?;
        }
        self.undecided = self.undecided.or(tree.undecided());
        let (mut decided, mut undecided) = (vec![], vec![]);
        for tree in if let Tree::Any(trees) = tree { trees } else { vec![tree] } {
            if let Tree::Cell(cell) = tree {
                decided.push(cell)
            } else {
                undecided.push(tree)
            }
        }
        let mut draft = Draft { leaves: self.leaves(&decided, exact)?, formula: vec![] };
        if !undecided.is_empty() {
            draft.formula.push(Op::Any((draft.leaves.len() + undecided.len()) as u32));
            draft.formula.extend(draft.leaves.iter().map(|_| Op::Leaf));
            for tree in &undecided {
                self.encode(tree, &mut draft)?;
            }
        }
        Ok(draft)
    }

    /// Appends an undecided tree to the leaves and the formula of a node.
    fn encode(&mut self, tree: &Tree, draft: &mut Draft<'a>) -> Result<(), SchemaError> {
        match tree {
            Tree::Cell(cell) => {
                let leaves = self.leaves(std::slice::from_ref(cell), true)?;
                if leaves.len() != 1 {
                    draft.formula.push(Op::Any(leaves.len() as u32));
                }
                draft.formula.extend(leaves.iter().map(|_| Op::Leaf));
                draft.leaves.extend(leaves);
            }
            Tree::Any(trees) | Tree::One(_, trees) => {
                let n = trees.len() as u32;
                draft.formula.push(if matches!(tree, Tree::Any(_)) { Op::Any(n) } else { Op::One(n) });
                for tree in trees {
                    self.encode(tree, draft)?;
                }
            }
        }
        Ok(())
    }

    /// The leaves of cells of which one must pass. Scalars of all cells share a leaf.
    fn leaves(&mut self, cells: &[Cell], exact: bool) -> Result<Vec<LeafDraft<'a>>, SchemaError> {
        let mut scalars = LeafDraft { exact, hopeless: cells.iter().any(|c| c.hopeless), ..LeafDraft::default() };
        let mut leaves: Vec<LeafDraft<'a>> = vec![];
        let (mut containers, mut intervals) = (HashSet::new(), HashSet::new());
        let mut add = |leaves: &mut Vec<_>, array: Option<ArrayDraft>, object: Option<ObjectDraft<'a>>| {
            if cells.len() == 1 || containers.insert((array.clone(), object.clone())) {
                leaves.push(LeafDraft { array, object, exact, ..LeafDraft::default() });
            }
        };
        for cell in cells {
            let m = self.merge(&cell.parts)?;
            // Many sets of places can come down to one cell, and each is a node with all that is in it.
            if m.used.replace(true) {
                self.spend(m.size(), &cell.parts)?;
            }
            if let Some(values) = &m.values {
                for value in values.iter().filter(|v| kind(v) & cell.kinds != 0) {
                    match value {
                        Value::Null | Value::Bool(_) => scalars.literals |= kind(value),
                        Value::Number(n) => scalars.points.push(n.clone()),
                        Value::String(s) => scalars.constants.push(s),
                        Value::Array(items) => {
                            let prefix = items.iter().map(|v| self.constant(v, exact)).collect::<Result<Vec<_>, _>>()?;
                            let n = items.len() as u32;
                            add(&mut leaves, Some(ArrayDraft { least: n, most: n, prefix, rest: NONE }), None);
                        }
                        Value::Object(members) => {
                            let names = members.iter().map(|(name, v)| Ok((name.as_str(), self.constant(v, exact)?, true)));
                            let names = names.collect::<Result<_, SchemaError>>()?;
                            add(&mut leaves, None, Some(ObjectDraft { names, extra: NONE, record: false }));
                        }
                    }
                }
                continue;
            }
            scalars.literals |= cell.kinds & LITERALS;
            if cell.kinds & NUMBER != 0 && intervals.insert((m.range.clone(), m.integer)) {
                scalars.intervals.push((m.range.clone(), m.integer));
            }
            if cell.kinds & STRING != 0 {
                scalars.lengths.push(m.length);
            }
            if cell.kinds & (ARRAY | OBJECT) != 0 {
                let array = if cell.kinds & ARRAY != 0 { Some(self.array(&m, exact)?) } else { None };
                let object = if cell.kinds & OBJECT != 0 { Some(self.object(&m, exact)?) } else { None };
                add(&mut leaves, array, object);
            }
        }
        self.ranges += scalars.intervals.len().saturating_sub(1);
        if self.ranges > MAX_RANGES {
            return self.too_complex(&cells[0].parts);
        }
        if scalars.has_scalars() {
            join(&mut scalars.lengths);
            scalars.constants.sort_unstable();
            scalars.constants.dedup();
            match leaves.first_mut() {
                Some(first) => *first = LeafDraft { array: first.array.take(), object: first.object.take(), ..scalars },
                None => leaves.push(scalars),
            }
        }
        Ok(leaves)
    }

    fn constant(&mut self, value: &'a Value, exact: bool) -> Result<u32, SchemaError> {
        let place = self.schemas.equal(value);
        self.node(vec![place], exact)
    }

    fn array(&mut self, m: &Merged<'a>, exact: bool) -> Result<ArrayDraft, SchemaError> {
        let prefix = m.prefix.iter().map(|set| self.node(set.clone(), exact)).collect::<Result<_, _>>()?;
        Ok(ArrayDraft { least: m.items.0, most: m.items.1, prefix, rest: self.node(m.rest.clone(), exact)? })
    }

    fn object(&mut self, m: &Merged<'a>, exact: bool) -> Result<ObjectDraft<'a>, SchemaError> {
        let names = m.members.iter().map(|member| Ok((member.name, self.node(member.places.clone(), exact)?, member.required)));
        let names = names.collect::<Result<_, SchemaError>>()?;
        let closed = !exact && self.closes(m);
        let extra = if closed { NONE } else { self.node(m.extra.clone(), exact)? };
        Ok(ObjectDraft { names, extra, record: m.lists && !m.declares })
    }

    /// Adds the node of the objects of `root` as they are written between tags, where the values of the
    /// members stand bare. Returns its number.
    ///
    /// What a bare text is depends on the kinds that the member may have by any of the alternatives, and
    /// on nothing else: whoever reads it knows the name and no more. So a constant that would be read as
    /// something else, or that the tags do not hold, is none in the nodes of these members.
    fn between_tags(&mut self, drafts: &mut Vec<Draft<'a>>, heights: &[u32], root: u32, tags: Tags) -> Result<(u32, TaggedDraft<'a>), SchemaError> {
        let height = |node: u32| if node == NONE { NONE } else { heights[node as usize] };
        let kinds: Vec<u8> = drafts.iter().map(|draft| draft.leaves.iter().fold(0, |kinds, leaf| kinds | leaf.kinds(height))).collect();
        let kinds_of = |node: u32| if height(node) == NONE { 0 } else { kinds[node as usize] };
        let mut draft = drafts[root as usize].clone();
        // What is no object is not written between tags. Its leaf keeps the place that the formula has for it,
        // and lets nothing pass.
        for leaf in draft.leaves.iter_mut().filter(|leaf| leaf.object.as_ref().is_none_or(|o| o.height(height) == NONE)) {
            *leaf = LeafDraft::default();
        }

        let mut tagged = TaggedDraft { tags, kinds: HashMap::new(), other: 0 };
        for object in draft.leaves.iter().filter_map(|leaf| leaf.object.as_ref()) {
            tagged.other |= kinds_of(object.extra);
            for (name, node, _) in &object.names {
                *tagged.kinds.entry(name).or_default() |= kinds_of(*node);
            }
        }
        for object in draft.leaves.iter().filter_map(|leaf| leaf.object.as_ref()).filter(|o| height(o.extra) != NONE) {
            // It may have the names that only others declare all the same.
            self.spend(tagged.kinds.len() + object.names.len(), &[])?;
            let declared: HashSet<&str> = object.names.iter().map(|(name, _, _)| *name).collect();
            let kinds = kinds_of(object.extra);
            tagged.kinds.iter_mut().filter(|(name, _)| !declared.contains(**name)).for_each(|(_, all)| *all |= kinds);
        }

        // What a schema spells out has one form in the JSON of a value, which may have the tag in it.
        let never = tags.never_in_json();
        let nested = || (0u32..).zip(drafts.iter()).flat_map(|(at, draft)| draft.leaves.iter().map(move |leaf| (at, leaf)));
        let objects = nested().filter_map(|(at, leaf)| leaf.object.as_ref().map(|object| (at, object)));
        let names = objects.flat_map(|(at, object)| object.names.iter().map(move |(name, node, _)| (*name, [*node, at])));
        let mut texts = names.chain(nested().flat_map(|(at, leaf)| leaf.constants.iter().map(move |constant| (*constant, [at, at]))));
        if let Some((text, nodes)) = texts.find(|(text, _)| !never.is_empty() && contains(text.as_bytes(), never)) {
            return Err(self.unwritable(text, &nodes));
        }

        let mut copies = HashMap::new();
        for object in draft.leaves.iter_mut().filter_map(|leaf| leaf.object.as_mut()) {
            for (name, node, required) in &mut object.names {
                if tags.spelled(name).is_none() {
                    return Err(self.unwritable(name, &[*node, root]));
                }
                let (bare, is_left) = self.bare(drafts, heights, *node, Kinds(tagged.kinds[name]), tags, &mut copies)?;
                if *required && height(*node) != NONE && !is_left {
                    let mut constants = drafts[*node as usize].leaves.iter().flat_map(|leaf| &leaf.constants);
                    return Err(self.unwritable(constants.next().unwrap_or(name), &[*node, root]));
                }
                *node = bare;
            }
            if height(object.extra) != NONE {
                let extra = object.extra;
                object.extra = self.bare(drafts, heights, extra, Kinds(tagged.other), tags, &mut copies)?.0;
                // What only others declare is of other kinds than what nobody does. If that makes a difference to
                // the constants, this object has the name as well.
                let declared: HashSet<&str> = object.names.iter().map(|(name, _, _)| *name).collect();
                let mut names: Vec<_> = tagged.kinds.iter().filter(|(name, _)| !declared.contains(**name)).collect();
                names.sort_unstable();
                for (name, kinds) in names {
                    let (node, _) = self.bare(drafts, heights, extra, Kinds(*kinds), tags, &mut copies)?;
                    if node != object.extra {
                        object.names.push((name, node, false));
                    }
                }
            }
        }
        drafts.push(draft);
        self.sets.push(self.sets[root as usize].clone());
        Ok((drafts.len() as u32 - 1, tagged))
    }

    /// The node of a value as it stands bare: `node` without the constants that cannot. Returns also whether
    /// that leaves any value.
    fn bare(
        &mut self,
        drafts: &mut Vec<Draft<'a>>,
        heights: &[u32],
        node: u32,
        kinds: Kinds,
        tags: Tags,
        copies: &mut HashMap<(u32, u8), (u32, bool)>,
    ) -> Result<(u32, bool), SchemaError> {
        if let Some(copy) = copies.get(&(node, kinds.0)) {
            return Ok(*copy);
        }
        let holds = |constant: &&'a str| tags.can_hold(constant, kinds);
        let leaves = &drafts[node as usize].leaves;
        self.spend(leaves.iter().flat_map(|leaf| &leaf.constants).map(|constant| text_size(constant.len())).sum(), &[])?;
        let mut copy = node;
        if !leaves.iter().all(|leaf| leaf.constants.iter().all(holds)) {
            let mut draft = drafts[node as usize].clone();
            draft.leaves.iter_mut().for_each(|leaf| leaf.constants.retain(holds));
            drafts.push(draft);
            self.sets.push(self.sets[node as usize].clone());
            copy = drafts.len() as u32 - 1;
        }
        let height = |node: u32| if node == NONE { NONE } else { heights[node as usize] };
        let is_left = drafts[copy as usize].leaves.iter().any(|leaf| leaf.kinds(height) != 0);
        copies.insert((node, kinds.0), (copy, is_left));
        Ok((copy, is_left))
    }
}

/// Sorts ranges of lengths and joins those that touch.
fn join(lengths: &mut Vec<(u32, u32)>) {
    lengths.sort_unstable();
    let mut joined: Vec<(u32, u32)> = vec![];
    for (least, most) in lengths.drain(..) {
        match joined.last_mut() {
            Some(last) if least <= last.1.saturating_add(1) => last.1 = last.1.max(most),
            _ => joined.push((least, most)),
        }
    }
    *lengths = joined;
}

impl ArrayDraft {
    fn height(&self, of: impl Fn(u32) -> u32) -> u32 {
        if self.least > self.most {
            return NONE;
        }
        let needed = self.prefix.iter().chain([&self.rest]).take(self.least as usize);
        needed.map(|node| of(*node)).max().unwrap_or(0).saturating_add(1)
    }
}

impl ObjectDraft<'_> {
    fn height(&self, of: impl Fn(u32) -> u32) -> u32 {
        self.names.iter().filter(|(_, _, required)| *required).map(|(_, node, _)| of(*node)).max().unwrap_or(0).saturating_add(1)
    }
}

/// The height of every node: containers inside each other that a value of it has at least, or
/// [`NONE`] if that is more than `limit`, as it is where a schema demands itself without end.
fn heights(drafts: &[Draft], limit: u32) -> Vec<u32> {
    let mut heights = vec![NONE; drafts.len()];
    loop {
        let mut changed = false;
        for (i, draft) in drafts.iter().enumerate() {
            let of = |node: u32| if node == NONE { NONE } else { heights[node as usize] };
            let leaf = |leaf: &LeafDraft| {
                let scalars = if leaf.has_scalars() { 0 } else { NONE };
                let array = leaf.array.as_ref().map_or(NONE, |a| a.height(of));
                scalars.min(array).min(leaf.object.as_ref().map_or(NONE, |o| o.height(of)))
            };
            let height = draft.leaves.iter().map(leaf).min().unwrap_or(NONE);
            if height <= limit && height < heights[i] {
                heights[i] = height;
                changed = true;
            }
        }
        if !changed {
            return heights;
        }
    }
}

fn build(
    drafts: Vec<Draft>,
    heights: &[u32],
    root: u32,
    options: &GrammarOptions,
    ignored: Vec<crate::schema::Ignored>,
    tagged: Option<TaggedDraft>,
) -> Grammar {
    let leaves = || drafts.iter().flat_map(|d| &d.leaves);
    let in_tags: Vec<_> = tagged.iter().flat_map(|t| t.kinds.keys().map(|name| spelled(name, t.tags))).collect();
    let mut texts: Vec<&str> = leaves().flat_map(|l| l.constants.iter().copied()).collect();
    texts.extend(leaves().filter_map(|l| l.object.as_ref()).flat_map(|o| o.names.iter().map(|(name, _, _)| *name)));
    texts.extend(in_tags.iter().map(|name| &**name));
    texts.sort_unstable();
    texts.dedup();
    let rank = |text: &str| texts.binary_search(&text).expect("a string of the grammar") as u32;
    let bounds = leaves().flat_map(|l| l.intervals.iter().flat_map(|(r, _)| [&r.lo, &r.hi]).flatten().map(|b| b.at.clone()));
    let digits = Digits::new(bounds.chain(leaves().flat_map(|l| l.points.iter().cloned())));
    let of = |node: u32| if node == NONE { NONE } else { heights[node as usize] };
    let usable = |node: u32| if of(node) == NONE { NONE } else { node };

    let in_tags = tagged.as_ref().map(|t| {
        let mut kinds: Vec<(u32, u8)> = t.kinds.iter().map(|(name, kinds)| (rank(&spelled(name, t.tags)), *kinds)).collect();
        kinds.sort_unstable();
        Tagged { tags: t.tags, kinds, other: t.other }
    });
    let mut g = Grammar {
        options: *options,
        root,
        never: tagged.as_ref().map(|t| t.tags.never_in_json()).unwrap_or_default(),
        tagged: in_tags,
        nodes: vec![],
        leaves: vec![],
        formulas: vec![],
        intervals: vec![],
        points: vec![],
        lengths: vec![],
        constants: vec![],
        arrays: vec![],
        objects: vec![],
        obstacle: None,
        ignored,
        strings: Strings::new(&texts),
        digits,
    };
    fn append<T>(list: &mut Vec<T>, items: impl IntoIterator<Item = T>) -> Span {
        let from = list.len() as u32;
        list.extend(items);
        (from, list.len() as u32)
    }
    for (i, (draft, height)) in drafts.iter().zip(heights).enumerate() {
        let first = g.leaves.len() as u32;
        let tags = tagged.as_ref().map(|t| t.tags).filter(|_| i as u32 == root);
        for leaf in &draft.leaves {
            let array = leaf.array.as_ref().filter(|a| of_limit(a.height(of), options)).map(|a| {
                // An item that no value conforms to ends the array before it.
                let prefix: Vec<u32> = a.prefix.iter().map(|n| usable(*n)).take_while(|n| *n != NONE).collect();
                let rest = if prefix.len() == a.prefix.len() { usable(a.rest) } else { NONE };
                let most = if rest == NONE { a.most.min(prefix.len() as u32) } else { a.most };
                g.arrays.push(Array { least: a.least, most, prefix, rest, height: a.height(of) });
                g.arrays.len() as u32 - 1
            });
            let object = leaf.object.as_ref().filter(|o| of_limit(o.height(of), options)).map(|o| {
                let object = match tags {
                    Some(tags) => object(o, leaf.exact, options, &|name| rank(&spelled(name, tags)), &of, &usable),
                    None => object(o, leaf.exact, options, &rank, &of, &usable),
                };
                g.objects.push(object);
                g.objects.len() as u32 - 1
            });
            let mut points: Vec<Point> = leaf.points.iter().map(|p| Point::new(p, &g.digits)).collect();
            points.sort_by_key(Point::rank);
            let intervals: Vec<Interval> = leaf.intervals.iter().map(|(r, integer)| Interval::new(r, *integer, &g.digits)).collect();
            g.leaves.push(Leaf {
                literals: leaf.literals,
                plain: !leaf.exact && options.numbers == NumberForm::Plain,
                needed: !leaf.exact && options.escapes == Escapes::Needed,
                hopeless: leaf.hopeless,
                intervals: append(&mut g.intervals, intervals),
                points: append(&mut g.points, points),
                lengths: append(&mut g.lengths, leaf.lengths.iter().copied()),
                constants: append(&mut g.constants, leaf.constants.iter().map(|s| rank(s))),
                array: array.unwrap_or(NONE),
                object: object.unwrap_or(NONE),
            });
        }
        let formula = append(&mut g.formulas, draft.formula.iter().copied());
        let leaves = (first, g.leaves.len() as u32);
        g.nodes.push(Node { leaves, height: *height, formula, name_words: g.name_words(leaves) as u32 });
    }
    // Where no node has two leaves of a kind a level has one thread. Otherwise it may have any of
    // the leaves, as far as is known here.
    let one_each = |node: &Node| matches!(g.containers(node.leaves), (0 | 1, 0 | 1));
    if !g.nodes.iter().all(one_each) && g.words((0, g.leaves.len() as u32)) > MAX_LEVEL {
        g.obstacle = Some(SchemaError { pointer: "#".into(), reason: Reason::TooComplex });
    }
    g
}

/// The name of an argument as its tag has it.
fn spelled(name: &str, tags: Tags) -> Cow<'_, str> {
    tags.spelled(name).expect("a name that can be written")
}

fn of_limit(height: u32, options: &GrammarOptions) -> bool {
    height <= options.max_depth as u32
}

fn object(
    draft: &ObjectDraft,
    exact: bool,
    options: &GrammarOptions,
    rank: &impl Fn(&str) -> u32,
    height: &impl Fn(u32) -> u32,
    usable: &impl Fn(u32) -> u32,
) -> Object {
    let by_rank: BTreeMap<u32, (usize, u32, bool)> =
        draft.names.iter().enumerate().map(|(place, (name, node, required))| (rank(name), (place, usable(*node), *required))).collect();
    let n = by_rank.len();
    let mut o = Object {
        names: by_rank.keys().copied().collect(),
        nodes: by_rank.values().map(|(_, node, _)| *node).collect(),
        required: vec![0; n.div_ceil(32)],
        open: vec![0; n.div_ceil(32)],
        order: vec![0; n],
        place: by_rank.values().map(|(place, _, _)| *place as u32).collect(),
        ordered: !exact && options.order == MemberOrder::Declared && !draft.record,
        needed: !exact && options.escapes == Escapes::Needed,
        extra: usable(draft.extra),
        height: draft.height(height),
        tallest: by_rank.values().filter(|(_, node, _)| *node != NONE).map(|(_, node, _)| height(*node)).max().unwrap_or(0),
    };
    for (i, (place, _, required)) in by_rank.values().enumerate() {
        o.order[*place] = i as u32;
        if *required {
            insert(&mut o.required, i);
        }
    }
    let mut open = std::mem::take(&mut o.open);
    o.open_from(0, NONE, &|_| 0, &mut open);
    o.open = open;
    o
}
