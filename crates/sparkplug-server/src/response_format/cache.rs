//! Only the compiled tables are shared. Each request binds its own names and begins a new answer.
use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

use sparkplug_core::CacheRetention;
use sparkplug_grammar::{Grammar, GrammarOptions, Tags};

use super::{kept, ApiError};

const ENTRIES: usize = 32;
const ENTRY_BYTES: usize = 64 << 10;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Kind {
    Object,
    Schema { strict: bool },
    Tool(Option<Tags>),
}

#[derive(PartialEq, Eq)]
struct Key {
    // The parsed hints are shared across endpoints. This grouping is not a tenant identity.
    group: CacheRetention,
    options: GrammarOptions,
    kind: Kind,
    /// Exactly the compiler input, including member order and the spelling of decimal bounds.
    schema: String,
}

type Entry = (Key, Arc<Grammar>);

#[derive(Default)]
pub(crate) struct Grammars(Mutex<Entries>);

#[derive(Default)]
struct Entries {
    lru: VecDeque<Entry>,
    #[cfg(test)]
    activity: Activity,
}

#[cfg(test)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Activity {
    lookups: usize,
    hits: usize,
    inserts: usize,
}

impl Grammars {
    fn get(&self, key: &Key) -> Option<Arc<Grammar>> {
        let mut entries = self.0.lock().unwrap();
        #[cfg(test)]
        {
            entries.activity.lookups += 1;
        }
        let i = entries.lru.iter().position(|(k, _)| k == key)?;
        let entry = entries.lru.remove(i)?;
        let grammar = entry.1.clone();
        entries.lru.push_front(entry);
        #[cfg(test)]
        {
            entries.activity.hits += 1;
        }
        Some(grammar)
    }

    fn insert(&self, key: Key, grammar: &Arc<Grammar>) {
        // A short schema can expand into large tables. Charge both buffers and the Arc counts.
        if size_of::<Entry>() + key.schema.capacity() + grammar.storage_bytes() + 2 * size_of::<usize>() > ENTRY_BYTES {
            return;
        }
        let mut entries = self.0.lock().unwrap();
        // Another request may have compiled the same schema during the miss.
        if entries.lru.iter().any(|(k, _)| k == &key) {
            return;
        }
        if entries.lru.len() == ENTRIES {
            entries.lru.pop_back();
        }
        entries.lru.push_front((key, grammar.clone()));
        #[cfg(test)]
        {
            entries.activity.inserts += 1;
        }
    }
}

pub(super) struct Compiler<'a> {
    pub cache: Option<&'a Grammars>,
    pub group: CacheRetention,
    pub options: GrammarOptions,
}

impl Compiler<'_> {
    pub fn grammar(&self, kind: Kind, schema: String, what: &str) -> Result<Arc<Grammar>, ApiError> {
        let key = Key { group: self.group, options: self.options, kind, schema };
        let cache = self.cache.filter(|_| key.schema.capacity() <= ENTRY_BYTES);
        let (param, strict) = match kind {
            Kind::Object => ("response_format", false),
            Kind::Schema { strict } => ("response_format", strict),
            Kind::Tool(_) => ("tools", true),
        };
        if let Some(grammar) = cache.and_then(|cache| cache.get(&key)) {
            // Even a hit reports the words of a non-strict schema that are ignored.
            return kept(Ok(grammar), strict, param, what);
        }
        let result = match kind {
            Kind::Object => Ok(Grammar::json_object(&self.options)),
            Kind::Schema { .. } => Grammar::json_schema(&key.schema, &self.options),
            Kind::Tool(None) => Grammar::tool_arguments(&key.schema, &self.options),
            Kind::Tool(Some(tags)) => Grammar::tagged_arguments(&key.schema, &self.options, tags),
        };
        let grammar = kept(result.map(Arc::new), strict, param, what)?;
        if let Some(cache) = cache {
            cache.insert(key, &grammar);
        }
        Ok(grammar)
    }
}

#[cfg(test)]
mod tests;
