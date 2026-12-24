//! What a schema says, one place of it at a time.
//!
//! A *place* is a schema within the document, or a value that a `const` spells out. References are
//! followed when a place is named, so two references to one definition are one place; one that has
//! other assertions next to it is a place of its own. The assertions of a place are read once, when it
//! is first asked for: a definition nothing refers to is never looked at.
use crate::decimal::{Bound, Range};
use crate::error::{Reason, SchemaError};
use crate::json::{text_size, Value};
use std::cell::OnceCell;
use std::collections::{HashMap, HashSet};
use std::rc::Rc;

/// The kinds of JSON values, as bits. A constant has one value to itself.
pub(crate) const NULL: u8 = 1;
pub(crate) const FALSE: u8 = 2;
pub(crate) const TRUE: u8 = 4;
pub(crate) const NUMBER: u8 = 8;
pub(crate) const STRING: u8 = 16;
pub(crate) const ARRAY: u8 = 32;
pub(crate) const OBJECT: u8 = 64;
pub(crate) const EVERY: u8 = 127;
pub(crate) const KINDS: [u8; 7] = [NULL, FALSE, TRUE, NUMBER, STRING, ARRAY, OBJECT];

pub(crate) fn kind(value: &Value) -> u8 {
    match value {
        Value::Null => NULL,
        Value::Bool(false) => FALSE,
        Value::Bool(true) => TRUE,
        Value::Number(_) => NUMBER,
        Value::String(_) => STRING,
        Value::Array(_) => ARRAY,
        Value::Object(_) => OBJECT,
    }
}

/// A keyword that has no effect on the grammar though it might be expected to.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Ignored {
    /// The schema it is in, as a JSON pointer.
    pub pointer: String,
    pub keyword: String,
}

/// The number of a place.
pub(crate) type Place = u32;

/// The places of the schemas `false` and `true`.
pub(crate) const NEVER: Place = 0;
const ANY: Place = 1;
static FALSE_SCHEMA: Value = Value::Bool(false);
static TRUE_SCHEMA: Value = Value::Bool(true);
/// Instead of the place of a schema whose reference is being followed.
const FOLLOWING: Place = Place::MAX;

#[derive(Clone, Copy)]
enum Source<'a> {
    Schema(&'a Value),
    /// The values equal to this one.
    Equal(&'a Value),
    /// The objects with a member of this name, and those without one.
    With(&'a str),
    Without(&'a str),
    /// All objects.
    Objects,
    /// The objects whose names all conform to this place, and whatever is no object.
    Names(Place),
}

/// The assertions of one place.
#[derive(Debug, Clone)]
pub(crate) struct Rule<'a> {
    pub kinds: u8,
    /// Numbers must be integers.
    pub integer: bool,
    pub range: Range,
    /// Characters of a string, least and most.
    pub length: (u32, u32),
    /// Items of an array, least and most.
    pub items: (u32, u32),
    /// The first items one by one, and the others.
    pub prefix: Vec<Place>,
    pub rest: Option<Place>,
    /// Has `properties`, even if they are none.
    pub declares: bool,
    /// The names of `members` are a list of those there may be, which has no order.
    pub lists: bool,
    pub members: Vec<(&'a str, Place)>,
    pub required: Vec<&'a str>,
    /// Members of other names; `None` if the schema does not say.
    pub undeclared: Option<Place>,
    /// Of `enum` and `const`.
    pub values: Option<Vec<&'a Value>>,
    pub all_of: Vec<Place>,
    pub any_of: Option<Vec<Place>>,
    pub one_of: Option<Vec<Place>>,
    /// `members` and `values` to look things up in, made when first needed.
    places: OnceCell<HashMap<&'a str, Place>>,
    constants: OnceCell<HashSet<&'a Value>>,
}

impl<'a> Rule<'a> {
    fn free() -> Rule<'a> {
        Rule {
            kinds: EVERY,
            integer: false,
            range: Range::default(),
            length: (0, u32::MAX),
            items: (0, u32::MAX),
            prefix: vec![],
            rest: None,
            declares: false,
            lists: false,
            members: vec![],
            required: vec![],
            undeclared: None,
            values: None,
            all_of: vec![],
            any_of: None,
            one_of: None,
            places: OnceCell::new(),
            constants: OnceCell::new(),
        }
    }

    /// The place that the member `name` must conform to, if any.
    pub fn member(&self, name: &str) -> Option<Place> {
        let places = self.places.get_or_init(|| self.members.iter().copied().collect());
        places.get(name).copied().or(self.undeclared)
    }

    /// Whether `value` is one of the constants, if the place has any.
    pub fn has(&self, value: &Value) -> bool {
        let Some(values) = &self.values else { return true };
        self.constants.get_or_init(|| values.iter().copied().collect()).contains(value)
    }

    /// How much there is to look at.
    pub fn size(&self) -> usize {
        let names = self.members.iter().map(|(name, _)| *name).chain(self.required.iter().copied());
        let values = self.values.iter().flatten();
        1 + self.prefix.len() + self.range.size() + names.map(|n| text_size(n.len())).sum::<usize>() + values.map(|v| v.size()).sum::<usize>()
    }

    pub fn item(&self, index: usize) -> Option<Place> {
        self.prefix.get(index).copied().or(self.rest)
    }

    /// The names, if `required` is all that the place asserts.
    pub fn only_required(&self) -> Option<&[&str]> {
        let free = self.kinds == EVERY
            && self.range == Range::default()
            && self.length == (0, u32::MAX)
            && self.items == (0, u32::MAX)
            && self.prefix.is_empty()
            && self.members.is_empty()
            && self.all_of.is_empty()
            && [self.rest.is_none(), self.undeclared.is_none(), self.values.is_none(), self.any_of.is_none(), self.one_of.is_none()] == [true; 5];
        (free && !self.required.is_empty()).then_some(&self.required)
    }
}

/// The places of a schema document.
pub(crate) struct Schemas<'a> {
    root: &'a Value,
    sources: Vec<(Source<'a>, String)>,
    rules: Vec<Option<Rc<Rule<'a>>>>,
    by_address: HashMap<(bool, *const Value), Place>,
    /// Of the objects with a member of a name, and of those without.
    by_name: HashMap<(bool, &'a str), Place>,
    /// Bytes of pointers written.
    spelled: usize,
    /// What questions about values took, in [sizes](Value::size) of these.
    asked: usize,
    pub ignored: Vec<Ignored>,
}

/// The most that questions about constants may take. A short question about a long constant takes long, and a
/// reference is enough to ask it again.
const MAX_ASKED: usize = 2_000_000;
/// Combinators and containers that a constant is followed through.
const MAX_FOLLOWED: usize = 1000;
/// Combinators around the names of an object. A constant may have been followed to get there, and what that
/// takes of the stack is still taken.
const MAX_AROUND_NAMES: usize = 200;
/// The bytes of the pointers to all places. A long name is part of every pointer below it.
const MAX_SPELLED: usize = 1 << 25;

fn fail<T>(pointer: &str, reason: Reason) -> Result<T, SchemaError> {
    Err(SchemaError { pointer: pointer.to_string(), reason })
}

/// Keywords that describe and do not restrict.
/// `discriminator` is OpenAPI's: it says which member tells the branches of a `oneOf` apart, and the branches
/// say so themselves.
const ANNOTATIONS: [&str; 14] = [
    "$schema",
    "$comment",
    "$defs",
    "definitions",
    "title",
    "description",
    "default",
    "examples",
    "example",
    "readOnly",
    "writeOnly",
    "deprecated",
    "discriminator",
    "$ref",
];

/// Keywords that restrict in Draft 7, or in a later draft where a schema that has them expects
/// them to: none is enforced, so none is accepted.
const UNSUPPORTED: [&str; 16] = [
    "pattern",
    "multipleOf",
    "contains",
    "maxProperties",
    "not",
    "if",
    "unevaluatedItems",
    "unevaluatedProperties",
    "dependentRequired",
    "dependentSchemas",
    "minContains",
    "maxContains",
    "$dynamicRef",
    "$recursiveRef",
    "$dynamicAnchor",
    "$recursiveAnchor",
];

impl<'a> Schemas<'a> {
    pub fn new(root: &'a Value) -> Schemas<'a> {
        let (by_address, by_name) = (HashMap::new(), HashMap::new());
        let mut s = Schemas { root, sources: vec![], rules: vec![], by_address, by_name, spelled: 0, asked: 0, ignored: vec![] };
        s.add(Source::Schema(&FALSE_SCHEMA), String::new());
        s.add(Source::Schema(&TRUE_SCHEMA), String::new());
        s
    }

    fn add(&mut self, source: Source<'a>, pointer: String) -> Place {
        self.sources.push((source, pointer));
        self.rules.push(None);
        self.sources.len() as Place - 1
    }

    pub fn pointer(&self, place: Place) -> &str {
        &self.sources[place as usize].1
    }

    /// The root of the document.
    pub fn root(&mut self) -> Result<Place, SchemaError> {
        self.schema(self.root, "#".into())
    }

    /// The place of a schema, after its references.
    ///
    /// Draft 7 ignores what stands next to a `$ref`, and later drafts do not. Nobody writes it there to
    /// have it ignored, so it holds: what conforms then does so by either reading.
    fn schema(&mut self, mut value: &'a Value, mut pointer: String) -> Result<Place, SchemaError> {
        let mut followed = vec![];
        let place = loop {
            self.spell(&pointer)?;
            if *value == FALSE_SCHEMA {
                break NEVER;
            }
            match self.by_address.get(&(false, value as *const Value)) {
                Some(&FOLLOWING) => return fail(&pointer, Reason::Circular),
                Some(place) => break *place,
                None => {}
            }
            let is_alone = |members: &[(String, Value)]| members.iter().all(|(keyword, _)| ANNOTATIONS.contains(&keyword.as_str()));
            let to = match value {
                Value::Object(members) if is_alone(members) => members.get("$ref"),
                _ => None,
            };
            let Some(to) = to else {
                let place = self.add(Source::Schema(value), pointer);
                self.by_address.insert((false, value), place);
                break place;
            };
            let (target, to) = self.referred(to, &pointer)?;
            self.by_address.insert((false, value), FOLLOWING);
            followed.push(value);
            (value, pointer) = (target, to);
        };
        for value in followed {
            self.by_address.insert((false, value), place);
        }
        Ok(place)
    }

    /// The place that only `value` conforms to.
    pub fn equal(&mut self, value: &'a Value) -> Place {
        if let Some(place) = self.by_address.get(&(true, value as *const Value)) {
            return *place;
        }
        let place = self.add(Source::Equal(value), String::new());
        self.by_address.insert((true, value), place);
        place
    }

    /// The place of the objects that have a member `name`.
    pub fn with(&mut self, name: &'a str) -> Place {
        self.named((true, name), Source::With(name))
    }

    /// The place of the objects that have no member `name`.
    pub fn without(&mut self, name: &'a str) -> Place {
        self.named((false, name), Source::Without(name))
    }

    fn named(&mut self, name: (bool, &'a str), source: Source<'a>) -> Place {
        if let Some(place) = self.by_name.get(&name) {
            return *place;
        }
        let place = self.add(source, String::new());
        self.by_name.insert(name, place);
        place
    }

    /// A place that all objects and nothing else conform to.
    pub fn objects(&mut self) -> Place {
        self.add(Source::Objects, String::new())
    }

    fn ignore(&mut self, pointer: &str, keyword: &str) -> Result<(), SchemaError> {
        self.spell(pointer)?;
        self.ignored.push(Ignored { pointer: pointer.into(), keyword: keyword.into() });
        Ok(())
    }

    fn spell(&mut self, pointer: &str) -> Result<(), SchemaError> {
        self.spelled += pointer.len();
        if self.spelled > MAX_SPELLED {
            return fail(pointer, Reason::TooComplex);
        }
        Ok(())
    }

    /// The schema that a `$ref` with this value refers to, and its pointer.
    fn referred(&self, to: &'a Value, pointer: &str) -> Result<(&'a Value, String), SchemaError> {
        let Value::String(to) = to else {
            return fail(pointer, Reason::Malformed { keyword: "$ref".into(), wants: "a string" });
        };
        match self.resolve(to) {
            Some(target) => Ok((target, to.clone())),
            None => fail(pointer, Reason::Reference(to.clone())),
        }
    }

    /// The schema at a JSON pointer in a URI fragment.
    fn resolve(&self, to: &str) -> Option<&'a Value> {
        let fragment = unescape_percent(to.strip_prefix('#')?)?;
        if fragment.is_empty() {
            return Some(self.root);
        }
        fragment.strip_prefix('/')?.split('/').try_fold(self.root, |value, token| {
            let token = token.replace("~1", "/").replace("~0", "~");
            match value {
                Value::Array(items) if token == "0" || !token.starts_with(['0', '+']) => items.get(token.parse::<usize>().ok()?),
                _ => value.get(&token),
            }
        })
    }

    /// The assertions of a place.
    pub fn rule(&mut self, place: Place) -> Result<Rc<Rule<'a>>, SchemaError> {
        if let Some(rule) = &self.rules[place as usize] {
            return Ok(rule.clone());
        }
        let (source, pointer) = self.sources[place as usize].clone();
        let rule = Rc::new(match source {
            Source::Equal(value) => Rule { kinds: kind(value), values: Some(vec![value]), ..Rule::free() },
            Source::With(name) => Rule { kinds: OBJECT, required: vec![name], ..Rule::free() },
            Source::Without(name) => Rule { kinds: OBJECT, members: vec![(name, NEVER)], ..Rule::free() },
            Source::Objects => Rule { kinds: OBJECT, ..Rule::free() },
            Source::Names(of) => self.names(of, &pointer)?,
            Source::Schema(Value::Bool(any)) => Rule { kinds: if *any { EVERY } else { 0 }, ..Rule::free() },
            Source::Schema(Value::Object(members)) => self.read(members, &pointer)?,
            Source::Schema(_) => return fail(&pointer, Reason::Malformed { keyword: "schema".into(), wants: "an object or a boolean" }),
        });
        self.rules[place as usize] = Some(rule.clone());
        Ok(rule)
    }

    fn read(&mut self, keywords: &'a [(String, Value)], pointer: &str) -> Result<Rule<'a>, SchemaError> {
        let mut rule: Rule<'a> = Rule::free();
        let (mut constant, mut names) = (None, None);
        let (mut first_items, mut items, mut additional_items) = (vec![], None, None);
        for (keyword, value) in keywords {
            let malformed = |wants| SchemaError { pointer: pointer.into(), reason: Reason::Malformed { keyword: keyword.clone(), wants } };
            let below = |token: &str| format!("{pointer}/{keyword}/{}", token.replace('~', "~0").replace('/', "~1"));
            let itself = || format!("{pointer}/{keyword}");
            let count = || match value {
                Value::Number(n) => n.as_count().ok_or(malformed("a non-negative integer")),
                _ => Err(malformed("a non-negative integer")),
            };
            match keyword.as_str() {
                "$ref" => {
                    let (target, to) = self.referred(value, pointer)?;
                    rule.all_of.push(self.schema(target, to)?);
                }
                "type" => {
                    let names = match value {
                        Value::Array(names) if !names.is_empty() => names.as_slice(),
                        name => std::slice::from_ref(name),
                    };
                    let mut kinds = 0;
                    let mut integer = false;
                    for name in names {
                        kinds |= match name {
                            Value::String(name) => match name.as_str() {
                                "null" => NULL,
                                "boolean" => FALSE | TRUE,
                                "number" => NUMBER,
                                "string" => STRING,
                                "array" => ARRAY,
                                "object" => OBJECT,
                                "integer" => {
                                    integer = true;
                                    0
                                }
                                _ => return Err(malformed("a type of JSON Schema")),
                            },
                            _ => return Err(malformed("a type of JSON Schema")),
                        };
                    }
                    rule.integer = integer && kinds & NUMBER == 0;
                    rule.kinds = kinds | if integer { NUMBER } else { 0 };
                }
                "enum" => match value {
                    Value::Array(values) => rule.values = Some(values.iter().collect()),
                    _ => return Err(malformed("an array")),
                },
                "const" => constant = Some(value),
                "minimum" | "maximum" | "exclusiveMinimum" | "exclusiveMaximum" => {
                    let Value::Number(at) = value else { return Err(malformed("a number")) };
                    let bound = Bound { at: at.clone(), closed: !keyword.starts_with("exclusive") };
                    if keyword.ends_with("inimum") {
                        rule.range.at_least(bound)
                    } else {
                        rule.range.at_most(bound)
                    }
                }
                "minLength" => rule.length.0 = count()?,
                "maxLength" => rule.length.1 = count()?,
                "minItems" => rule.items.0 = count()?,
                "maxItems" => rule.items.1 = count()?,
                "items" | "prefixItems" => match value {
                    Value::Array(schemas) => {
                        let places = schemas.iter().enumerate().map(|(i, s)| self.schema(s, below(&i.to_string())));
                        first_items.push(places.collect::<Result<Vec<_>, _>>()?);
                    }
                    _ if keyword == "prefixItems" => return Err(malformed("an array of schemas")),
                    _ => items = Some(self.schema(value, itself())?),
                },
                "additionalItems" => additional_items = Some(self.schema(value, itself())?),
                "properties" => {
                    let Value::Object(members) = value else { return Err(malformed("an object of schemas")) };
                    rule.declares = true;
                    for (name, schema) in members.iter() {
                        rule.members.push((name, self.schema(schema, below(name))?));
                    }
                }
                "required" => {
                    let Value::Array(names) = value else { return Err(malformed("an array of names")) };
                    let mut seen = HashSet::new();
                    for name in names {
                        let Value::String(name) = name else { return Err(malformed("an array of names")) };
                        if seen.insert(name) {
                            rule.required.push(name);
                        }
                    }
                }
                "additionalProperties" => rule.undeclared = Some(self.schema(value, itself())?),
                "propertyNames" => names = Some(self.schema(value, itself())?),
                "allOf" | "anyOf" | "oneOf" => {
                    let schemas = match value {
                        Value::Array(schemas) if !schemas.is_empty() => schemas,
                        _ => return Err(malformed("a non-empty array of schemas")),
                    };
                    let places = schemas.iter().enumerate().map(|(i, s)| self.schema(s, below(&i.to_string())));
                    let places = places.collect::<Result<Vec<_>, _>>()?;
                    match keyword.as_str() {
                        "allOf" => rule.all_of.extend(places),
                        "anyOf" => rule.any_of = Some(places),
                        _ => rule.one_of = Some(places),
                    }
                }
                // Zod and others write `{"not": {}}` where there can be no value.
                "not" if *value == TRUE_SCHEMA || matches!(value, Value::Object(m) if m.is_empty()) => rule.all_of.push(NEVER),
                // These restrict nothing with the value they have.
                "not" if *value == FALSE_SCHEMA => {}
                "uniqueItems" if *value == Value::Bool(false) => {}
                "patternProperties" | "dependencies" if matches!(value, Value::Object(m) if m.is_empty()) => {}
                "minProperties" if matches!(value, Value::Number(n) if n.is_zero()) => {}
                "uniqueItems" | "patternProperties" | "dependencies" | "minProperties" => return fail(pointer, Reason::Unsupported(keyword.clone())),
                // An identifier with a path would move the references below it; a fragment only names.
                "$id" if pointer != "#" && !matches!(value, Value::String(id) if id.starts_with('#')) => {
                    return fail(pointer, Reason::Unsupported("$id below the root".into()));
                }
                "$id" => {}
                k if UNSUPPORTED.contains(&k) => return fail(pointer, Reason::Unsupported(keyword.clone())),
                k if ANNOTATIONS.contains(&k) => {}
                _ => self.ignore(pointer, keyword)?,
            }
        }
        // `prefixItems` is the later word for an array of schemas in `items`, which then speaks of the items
        // after them. Before, that was `additionalItems`; without such an array it speaks of none.
        if first_items.len() > 1 {
            return fail(pointer, Reason::Malformed { keyword: "items".into(), wants: "a schema next to `prefixItems`" });
        }
        rule.rest = items.or(additional_items.filter(|_| !first_items.is_empty()));
        rule.prefix = first_items.pop().unwrap_or_default();
        if let Some(names) = names.filter(|_| rule.kinds & OBJECT != 0) {
            self.spell(pointer)?;
            rule.all_of.push(self.add(Source::Names(names), pointer.into()));
        }
        if let Some(constant) = constant {
            rule.values = Some(match rule.values.take() {
                Some(values) => values.into_iter().filter(|v| *v == constant).collect(),
                None => vec![constant],
            });
        }
        Ok(rule)
    }

    /// What it means for an object that its names conform to `place`. The automaton tells the names that a
    /// schema spells out from all others, and nothing about those: so it can keep an object to a list of
    /// names, or let it have any.
    fn names(&mut self, place: Place, pointer: &str) -> Result<Rule<'a>, SchemaError> {
        let depth = MAX_FOLLOWED - MAX_AROUND_NAMES;
        if let Some(listed) = self.listed(place, depth)? {
            let mut members = vec![];
            let mut seen = HashSet::new();
            for value in listed {
                if let Value::String(name) = value {
                    if seen.insert(name) && self.conforms(place, value, depth)? {
                        members.push((name.as_str(), ANY));
                    }
                }
            }
            return Ok(Rule { lists: true, members, undeclared: Some(NEVER), ..Rule::free() });
        }
        if self.is_any_text(place, depth)? {
            let empty = self.conforms(place, &Value::String(String::new()), depth)?;
            return Ok(if empty { Rule::free() } else { Rule { members: vec![("", NEVER)], ..Rule::free() } });
        }
        fail(pointer, Reason::Unsupported("propertyNames".into()))
    }

    /// Constants among which are all strings that conform to a place, if it has such a list.
    fn listed(&mut self, place: Place, depth: usize) -> Result<Option<Vec<&'a Value>>, SchemaError> {
        if let Source::Names(_) = self.sources[place as usize].0 {
            return Ok(None);
        }
        let rule = self.rule(place)?;
        self.ask(place, 1 + rule.values.as_ref().map_or(0, Vec::len), depth)?;
        if rule.kinds & STRING == 0 {
            return Ok(Some(vec![]));
        }
        if rule.values.is_some() {
            return Ok(rule.values.clone());
        }
        for place in &rule.all_of {
            if let Some(values) = self.listed(*place, depth + 1)? {
                return Ok(Some(values));
            }
        }
        for places in [&rule.any_of, &rule.one_of].into_iter().flatten() {
            let lists = places.iter().map(|place| self.listed(*place, depth + 1)).collect::<Result<Option<Vec<_>>, _>>()?;
            if let Some(lists) = lists {
                self.ask(place, lists.iter().map(Vec::len).sum(), depth)?;
                return Ok(Some(lists.concat()));
            }
        }
        Ok(None)
    }

    /// Whether it is certain that every string but the empty one conforms to a place.
    fn is_any_text(&mut self, place: Place, depth: usize) -> Result<bool, SchemaError> {
        if let Source::Names(_) = self.sources[place as usize].0 {
            return Ok(true);
        }
        let rule = self.rule(place)?;
        self.ask(place, 1, depth)?;
        let any = rule.length.0 <= 1 && rule.length.1 == u32::MAX && rule.values.is_none() && rule.one_of.is_none();
        if rule.kinds & STRING == 0 || !any {
            return Ok(false);
        }
        for place in &rule.all_of {
            if !self.is_any_text(*place, depth + 1)? {
                return Ok(false);
            }
        }
        let Some(places) = &rule.any_of else { return Ok(true) };
        for place in places {
            if self.is_any_text(*place, depth + 1)? {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// Counts a question about a place, which takes so much and came up so deep within others.
    fn ask(&mut self, place: Place, size: usize, depth: usize) -> Result<(), SchemaError> {
        // The schemas that are only `true` or `false` have no place of their own: the refusal is of the document.
        let at = |schemas: &Self| if schemas.pointer(place).is_empty() { "#".to_string() } else { schemas.pointer(place).to_string() };
        if depth > MAX_FOLLOWED {
            return fail(&at(self), Reason::Circular);
        }
        self.asked += size;
        if self.asked > MAX_ASKED {
            return fail(&at(self), Reason::TooComplex);
        }
        Ok(())
    }

    /// Whether `value` conforms to a place. This decides which constants of a schema can occur; the
    /// grammar itself never looks at whole values.
    pub fn conforms(&mut self, place: Place, value: &Value, depth: usize) -> Result<bool, SchemaError> {
        if matches!(self.sources[place as usize].0, Source::Names(_)) && kind(value) != OBJECT {
            return Ok(true);
        }
        let rule = self.rule(place)?;
        // To find it among constants takes all of it. Otherwise its parts are asked for one by one.
        self.ask(place, if rule.values.is_some() { value.size() } else { value.breadth() }, depth)?;
        if !rule.has(value) || !self.follows(&rule, value, depth)? {
            return Ok(false);
        }
        for place in &rule.all_of {
            if !self.conforms(*place, value, depth + 1)? {
                return Ok(false);
            }
        }
        for (places, exactly_one) in [(&rule.any_of, false), (&rule.one_of, true)] {
            let Some(places) = places else { continue };
            let mut passed = 0;
            for place in places {
                passed += self.conforms(*place, value, depth + 1)? as usize;
            }
            if passed == 0 || exactly_one && passed > 1 {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// Whether `value` follows the assertions of a rule, apart from its constants and combinators.
    pub fn follows(&mut self, rule: &Rule<'a>, value: &Value, depth: usize) -> Result<bool, SchemaError> {
        if rule.kinds & kind(value) == 0 {
            return Ok(false);
        }
        let within = |n: usize, (least, most): (u32, u32)| n >= least as usize && n <= most as usize;
        match value {
            Value::Number(n) => return Ok(rule.range.contains(n) && (!rule.integer || n.is_integer())),
            Value::String(s) => return Ok(within(s.chars().count(), rule.length)),
            Value::Array(items) => {
                if !within(items.len(), rule.items) {
                    return Ok(false);
                }
                for (i, item) in items.iter().enumerate() {
                    if let Some(place) = rule.item(i) {
                        if !self.conforms(place, item, depth + 1)? {
                            return Ok(false);
                        }
                    }
                }
            }
            Value::Object(members) => {
                if !rule.required.iter().all(|name| value.get(name).is_some()) {
                    return Ok(false);
                }
                for (name, member) in members.iter() {
                    if let Some(place) = rule.member(name) {
                        if !self.conforms(place, member, depth + 1)? {
                            return Ok(false);
                        }
                    }
                }
            }
            _ => {}
        }
        Ok(true)
    }
}

/// Decodes `%41`; `None` if the result is not UTF-8 or an escape is not one.
fn unescape_percent(text: &str) -> Option<String> {
    let mut out = vec![];
    let mut rest = text.as_bytes();
    while let Some((b, after)) = rest.split_first() {
        rest = after;
        if *b != b'%' {
            out.push(*b);
            continue;
        }
        let (digits, after) = rest.split_at_checked(2)?;
        // `from_str_radix` takes a sign for the first of the two.
        if !digits.iter().all(u8::is_ascii_hexdigit) {
            return None;
        }
        out.push(u8::from_str_radix(std::str::from_utf8(digits).ok()?, 16).ok()?);
        rest = after;
    }
    String::from_utf8(out).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn conforms(schema: &str, value: &str) -> Result<bool, SchemaError> {
        let (schema, value) = (Value::parse(schema).unwrap(), Value::parse(value).unwrap());
        let mut s = Schemas::new(&schema);
        let root = s.root()?;
        s.conforms(root, &value, 0)
    }

    #[test]
    fn references_are_pointers_into_the_document() {
        let schema = r##"{"definitions": {"a/b~c %": {"type": "null"}, "list": [{"const": 1}, {"const": 2}]}, "properties": {
            "x": {"$ref": "#/definitions/a~1b~0c%20%25"}, "y": {"$ref": "#/definitions/list/1"}, "z": {"$ref": "#"}}}"##;
        assert_eq!(conforms(schema, r#"{"x": null, "y": 2, "z": {"x": null}}"#), Ok(true));
        for bad in [r#"{"x": 1}"#, r#"{"y": 1}"#, r#"{"z": {"x": 1}}"#] {
            assert_eq!(conforms(schema, bad), Ok(false), "{bad}");
        }
        for to in ["#/nowhere", "other.json", "#name", "http://json-schema.org/draft-07/schema#", "#/definitions/%zz", "#/definitions/01"] {
            let schema = format!(r#"{{"$ref": "{to}", "definitions": [1, 2]}}"#);
            assert_eq!(conforms(&schema, "1"), Err(SchemaError { pointer: "#".into(), reason: Reason::Reference(to.into()) }), "{to}");
        }
        // An escape has two digits, and a sign is none: `%+1` is no way to write the name U+0001.
        for (to, holds) in [("#/$defs/%01", Ok(true)), ("#/$defs/%+1", Err(Reason::Reference("#/$defs/%+1".into())))] {
            let schema = format!(r#"{{"$ref": "{to}", "$defs": {{"\u0001": {{"const": 1}}}}}}"#);
            assert_eq!(conforms(&schema, "1").map_err(|e| e.reason), holds, "{to}");
        }
    }

    #[test]
    fn a_reference_in_a_circle_is_an_error() {
        for schema in [
            r##"{"$ref": "#"}"##,
            r##"{"$ref": "#", "minLength": 1}"##,
            r##"{"$ref": "#/a", "a": {"$ref": "#/b"}, "b": {"$ref": "#/a"}}"##,
            r##"{"$ref": "#/a", "title": "x", "$defs": {}, "a": {"$ref": "#/b", "minimum": 0}, "b": {"$ref": "#/a"}}"##,
            r##"{"allOf": [{"$ref": "#"}]}"##,
        ] {
            assert_eq!(conforms(schema, "1").map_err(|e| e.reason), Err(Reason::Circular), "{schema}");
        }
    }

    #[test]
    fn what_stands_next_to_a_reference_holds_as_well() {
        let schema = Value::parse(r##"{"$ref": "#/a", "a": {"type": "string", "format": "date"}, "minLength": 3, "description": "x"}"##).unwrap();
        let mut s = Schemas::new(&schema);
        let root = s.root().unwrap();
        for (value, want) in [(Value::String("x".into()), false), (Value::String("xyz".into()), true), (Value::Null, false)] {
            assert_eq!(s.conforms(root, &value, 0), Ok(want), "{value:?}");
        }
        let ignored: Vec<(&str, &str)> = s.ignored.iter().map(|i| (i.pointer.as_str(), i.keyword.as_str())).collect();
        assert_eq!(ignored, [("#", "a"), ("#/a", "format")]);
        // With words beside it that only describe, a reference is the place that it leads to.
        let schema = r##"{"properties": {"x": {"$ref": "#/d", "title": "X"}, "y": {"$ref": "#/d", "allOf": [{"minimum": 2}], "maximum": 5}}, "d": {"type": "integer"}}"##;
        for (value, want) in [(r#"{"x": 9}"#, true), (r#"{"y": 9}"#, false), (r#"{"y": 1}"#, false), (r#"{"y": 3}"#, true), (r#"{"y": 3.5}"#, false)] {
            assert_eq!(conforms(schema, value), Ok(want), "{value}");
        }
    }

    #[test]
    fn malformed_keywords_are_errors_with_their_place() {
        for (schema, pointer, keyword) in [
            (r#"{"type": "text"}"#, "#", "type"),
            (r#"{"type": 1}"#, "#", "type"),
            (r#"{"type": []}"#, "#", "type"),
            (r#"{"allOf": [{"minLength": -1}]}"#, "#/allOf/0", "minLength"),
            (r#"{"maxItems": 1.5}"#, "#", "maxItems"),
            (r#"{"minimum": "1"}"#, "#", "minimum"),
            (r#"{"exclusiveMinimum": true}"#, "#", "exclusiveMinimum"),
            (r#"{"properties": []}"#, "#", "properties"),
            (r#"{"allOf": [{"required": "a"}]}"#, "#/allOf/0", "required"),
            (r#"{"required": [1]}"#, "#", "required"),
            (r#"{"enum": 1}"#, "#", "enum"),
            (r#"{"anyOf": []}"#, "#", "anyOf"),
            (r#"{"allOf": [3]}"#, "#/allOf/0", "schema"),
            (r#"{"$ref": 3}"#, "#", "$ref"),
        ] {
            match conforms(schema, "{}") {
                Err(SchemaError { pointer: p, reason: Reason::Malformed { keyword: k, .. } }) => {
                    assert_eq!((p.as_str(), k.as_str()), (pointer, keyword), "{schema}")
                }
                other => panic!("{schema}: {other:?}"),
            }
        }
    }

    #[test]
    fn what_cannot_be_enforced_is_refused() {
        for keyword in UNSUPPORTED.iter().chain(&["patternProperties", "dependencies"]) {
            let schema = format!(r#"{{"allOf": [{{"{keyword}": {{"a": 1}}}}]}}"#);
            assert_eq!(conforms(&schema, "1"), Err(SchemaError { pointer: "#/allOf/0".into(), reason: Reason::Unsupported(keyword.to_string()) }));
        }
        assert!(conforms(r#"{"uniqueItems": true}"#, "[]").is_err() && conforms(r#"{"minProperties": 1}"#, "{}").is_err());
        assert!(conforms(r#"{"allOf": [{"$id": "http://x/y.json"}]}"#, "1").is_err());
        let void = r##"{"$id": "http://x/y.json", "uniqueItems": false, "patternProperties": {}, "dependencies": {}, "minProperties": 0, "not": false, "allOf": [{"$id": "#name"}]}"##;
        assert_eq!(conforms(void, "[1, 1]"), Ok(true));
    }

    #[test]
    fn names_are_asked_for_with_the_objects_that_have_them() {
        // What is no object has no names, and a name is no object: so the question has an end.
        let schema = r##"{"propertyNames": {"$ref": "#"}, "enum": [{"a": 1}, {"b": 2}, "a", 3]}"##;
        assert_eq!([r#"{"a": 1}"#, r#"{"b": 2}"#, r#""a""#, "3", "4"].map(|v| conforms(schema, v)), [true, false, true, true, false].map(Ok));
        for (names, a, b, empty) in [
            (r#"{"enum": ["a", 1]}"#, true, false, false),
            (r#"{"minLength": 1}"#, true, true, false),
            (r#"{"type": "string"}"#, true, true, true),
            ("false", false, false, false),
        ] {
            let schema = format!(r#"{{"items": {{"propertyNames": {names}}}}}"#);
            for (value, want) in [(r#"[{"a": []}]"#, a), (r#"[{"b": []}]"#, b), (r#"[{"": []}]"#, empty), ("[{}, 1]", true)] {
                assert_eq!(conforms(&schema, value), Ok(want), "{value} for {schema}");
            }
        }
        // A list that is limited in some other way is still one, but lengths alone are none.
        assert_eq!(conforms(r#"{"propertyNames": {"allOf": [{"maxLength": 1}, {"enum": ["a", "ab"]}]}}"#, r#"{"ab": 1}"#), Ok(false));
        let unsupported = SchemaError { pointer: "#".into(), reason: Reason::Unsupported("propertyNames".into()) };
        assert_eq!(conforms(r#"{"propertyNames": {"maxLength": 1}}"#, "{}"), Err(unsupported));
    }

    #[test]
    fn constants_are_judged_by_the_whole_schema() {
        let schema = r##"{"type": ["object", "integer", "array"], "properties": {"a": {"minimum": 2, "exclusiveMaximum": 5}, "b": {"$ref": "#"}},
            "required": ["a"], "additionalProperties": {"type": "string", "minLength": 2, "maxLength": 3}, "items": [{"const": 1}, {"enum": ["x", null]}],
            "additionalItems": false, "minItems": 1}"##;
        for (value, want) in [
            ("3", true),
            ("3.0", true),
            ("3.5", false),
            ("\"x\"", false),
            (r#"{"a": 2}"#, true),
            (r#"{"a": 5}"#, false),
            (r#"{"a": 1.99}"#, false),
            (r#"{"b": 1}"#, false),
            (r#"{"a": 2, "b": {"a": 4.9}}"#, true),
            (r#"{"a": 2, "b": {"a": 9}}"#, false),
            (r#"{"a": 2, "c": "éé"}"#, true),
            (r#"{"a": 2, "c": "é"}"#, false),
            (r#"{"a": 2, "c": "abcd"}"#, false),
            ("[]", false),
            ("[1.0]", true),
            ("[1, null]", true),
            ("[1, \"y\"]", false),
            ("[1, \"x\", 0]", false),
        ] {
            assert_eq!(conforms(schema, value), Ok(want), "{value}");
        }
        let one = r#"{"oneOf": [{"type": "integer"}, {"minimum": 5}], "anyOf": [{"const": 3}, {"enum": [7, 7.5]}]}"#;
        assert_eq!(["3", "7", "7.5", "4"].map(|v| conforms(one, v)), [Ok(true), Ok(false), Ok(true), Ok(false)]);
    }
}
