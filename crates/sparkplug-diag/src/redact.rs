//! Takes out of the parts of a bundle what is nobody's business: keys, tokens and passwords, the text of
//! requests, the home directory, the name of the host and IP addresses.
//!
//! A secret is known in one of three ways: the caller names it, it stands beside a name that says so
//! (`api_key`, `--api-key`, `Authorization:`), or it has a shape that nothing else has (`sk-…`, a JWT). One that
//! was found in one part is taken out of all of them, also where nothing gives it away, as in a path, unless it
//! might be a word. The name that `--host` gives a server is treated the same.
//!
//! An IP address is known by its shape alone, wherever it stands, and becomes `address`. A port behind it stays, and so
//! do the addresses that every machine has, such as 127.0.0.1.
//!
//! JSON is read as JSON, so that a value ends where it ends. Anything else, and JSON that cannot be read, is
//! searched as text. What is not private stays as it is, byte for byte.
use std::borrow::Cow;
use std::net::IpAddr;
use std::ops::Range;
use std::path::Path;

const SET: &[u8] = b"set";
const REMOVED: &[u8] = b"removed";
const HOST: &[u8] = b"host";
const ADDRESS: &[u8] = b"address";
/// JSON nested deeper than this is searched as text.
const MAX_DEPTH: u32 = 64;
/// Values found beside a name that are then looked for everywhere. A server has one or two.
const MAX_FOUND: usize = 256;

/// What is private on this machine, and the rules for the rest.
#[derive(Clone, Default)]
pub struct Redactor {
    secrets: Vec<Vec<u8>>,
    found: Vec<Needle>,
    home: Vec<u8>,
    host: Vec<u8>,
}

/// Says how much it knows and not what.
impl std::fmt::Debug for Redactor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Redactor").field("secrets", &(self.secrets.len() + self.found.len())).finish_non_exhaustive()
    }
}

impl Redactor {
    /// Knows the names and the shapes of secrets, and nothing of this machine.
    pub fn new() -> Redactor {
        Redactor::default()
    }

    /// Knows this process as well: its home directory, its host, and the secrets among its arguments and
    /// variables. Add the key of the server with [`Redactor::secret`] in any case: it may have come from a file, and
    /// one that might be a word is otherwise only taken out beside its name.
    pub fn of_this_process() -> Redactor {
        let mut r = Redactor::new();
        if let Some(home) = std::env::var_os("HOME") {
            r = r.home(home);
        }
        if let Ok(name) = std::fs::read_to_string("/proc/sys/kernel/hostname") {
            r = r.host(name.trim());
        }
        // As /proc has them: one after the other, with a zero between two.
        let mut all = Vec::new();
        for (name, value) in std::env::vars_os() {
            all.extend([name.as_encoded_bytes(), b"=", value.as_encoded_bytes(), b"\0"].concat());
        }
        for arg in std::env::args_os() {
            all.extend([arg.as_encoded_bytes(), b"\0"].concat());
        }
        let mut found = Vec::new();
        Search::new(&r, &[]).text(&all, true, &mut found);
        r.found = found;
        r
    }

    /// A value that must not be in a bundle, such as the key of the server. One that might be a word is taken out
    /// where it stands as one, and one of less than four characters only beside its name.
    pub fn secret(mut self, value: impl AsRef<str>) -> Redactor {
        self.secrets.push(value.as_ref().trim().into());
        self
    }

    /// The directory that becomes `~`.
    pub fn home(mut self, dir: impl AsRef<Path>) -> Redactor {
        let dir = dir.as_ref().as_os_str().as_encoded_bytes();
        let end = dir.iter().rposition(|b| *b != b'/').map_or(0, |p| p + 1);
        self.home = if dir.starts_with(b"/") { dir[..end].into() } else { vec![] };
        self
    }

    /// The name that becomes `host`, with or without its domain. One of a single letter or two gives nobody away
    /// and would take the words out of every text.
    pub fn host(mut self, name: impl AsRef<str>) -> Redactor {
        let name = name.as_ref().split('.').next().unwrap_or_default();
        let ours = ["localhost", "sparkplug", "host"].iter().any(|n| name.eq_ignore_ascii_case(n));
        self.host = if name.len() < 3 || ours { vec![] } else { name.into() };
        self
    }

    /// The parts of one bundle without what is private. A secret that one of them gives away goes from all.
    pub fn clean<'a>(&self, parts: &[&'a [u8]]) -> Vec<Cow<'a, [u8]>> {
        let mut found = Vec::new();
        let pass = |search: Search<'_>, found: &mut Vec<Needle>| parts.iter().map(|p| search.part(p, found)).collect();
        let clean = pass(Search::new(self, &[]), &mut found);
        if found.iter().all(|n| self.found.contains(n) || self.secrets.contains(&n.text)) {
            return clean;
        }
        pass(Search::new(self, &found), &mut Vec::new())
    }
}

/// What a name says about the value beside it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Name {
    Nothing,
    /// A secret, whatever it looks like.
    Secret,
    /// A secret unless it is a number: models count tokens.
    Token,
    /// `key` alone says little, as every map has keys. A secret if it looks like one.
    Key,
    /// Who somebody is.
    Person,
    /// Where a server is. An address is known without that, so this is about a name.
    Host,
    /// Words of a request.
    Text,
    /// Its tokens, or how many there are: a number stays, also in an object.
    Tokens,
}

impl Name {
    /// By the last word, and the one before it where that decides: `SPARKPLUG_API_KEY`, `apiKey`, `x-api-key`.
    fn of(name: &[u8]) -> Name {
        // These also with something before them in the same word: `PGPASSWORD`, `dbpassword`.
        const ENDS: [&[u8]; 10] =
            [b"password", b"passwd", b"passphrase", b"passcode", b"secret", b"credential", b"apikey", b"secretkey", b"accesskey", b"privatekey"];
        let mut buf = [0; 16];
        let (word, rest) = last_word(name, &mut buf);
        let one = word.strip_suffix(b"s").unwrap_or(word);
        if ENDS.iter().any(|end| one.ends_with(end)) {
            return Name::Secret;
        }
        match word {
            b"authtoken" | b"accesstoken" | b"authorization" | b"auth" | b"bearer" | b"cookie" | b"cookies" | b"jwt" | b"signature" | b"headers" => {
                Name::Secret
            }
            // PWD and OLDPWD are directories, and an engine has passes.
            b"pwd" if rest.iter().any(u8::is_ascii_alphabetic) => Name::Secret,
            b"pass" if rest.iter().any(u8::is_ascii_alphabetic) => Name::Token,
            b"key" | b"keys" | b"token" | b"tokens" => {
                let mut buf = [0; 16];
                match (last_word(rest, &mut buf).0, word) {
                    (
                        b"api" | b"access" | b"auth" | b"oauth" | b"bearer" | b"client" | b"encryption" | b"license" | b"master" | b"private" | b"refresh"
                        | b"secret" | b"session" | b"signing",
                        _,
                    ) => Name::Secret,
                    // Of a tokenizer, and `bytes_per_token`.
                    (b"bos" | b"eos" | b"pad" | b"stop" | b"per", _) => Name::Nothing,
                    (_, b"token") => Name::Token,
                    (_, b"tokens") => Name::Tokens,
                    _ => Name::Key,
                }
            }
            b"user" | b"username" | b"logname" | b"email" => Name::Person,
            b"host" => Name::Host,
            b"prompt" | b"prompts" | b"messages" | b"content" | b"contents" | b"completion" | b"completions" | b"input" | b"inputs" | b"arguments"
            | b"instructions" | b"reasoning" | b"refusal" | b"delta" | b"logprobs" => Name::Text,
            // What an answer is expected to say, and how many of the drafts that were made of it.
            b"prediction" => Name::Tokens,
            b"text" | b"calls" | b"ids" => {
                let mut buf = [0; 16];
                match (last_word(rest, &mut buf).0, word) {
                    (b"tool", b"calls") | (b"token", b"ids") | (b"reasoning" | b"summary", b"text") => Name::Tokens,
                    (b"input" | b"output" | b"prompt" | b"completion" | b"generated", b"text" | b"ids") => Name::Tokens,
                    _ => Name::Nothing,
                }
            }
            _ if word.ends_with(b"token") => Name::Token,
            _ => Name::Nothing,
        }
    }

    /// The same as an argument or a variable: a key is one, and `--max-tokens` is a number.
    fn given(self) -> Name {
        match self {
            Name::Key => Name::Token,
            Name::Tokens => Name::Nothing,
            _ => self,
        }
    }

    /// What is written in place of the value.
    fn mark(self) -> &'static [u8] {
        match self {
            Name::Text | Name::Tokens => REMOVED,
            Name::Host => HOST,
            _ => SET,
        }
    }

    /// Whether `value` has to go. What only says whether there is one stays.
    fn hides(self, value: &[u8]) -> bool {
        let says_little = [&b""[..], b"none", b"null", b"true", b"false", b"on", b"off", b"yes", b"no", SET, b"unset", REMOVED, b"[]", b"{}"];
        if says_little.iter().any(|v| value.eq_ignore_ascii_case(v)) {
            return false;
        }
        match self {
            Name::Nothing => false,
            Name::Secret | Name::Person | Name::Text | Name::Tokens => true,
            Name::Token => !is_number(value),
            Name::Host => is_name_of_host(value),
            Name::Key => {
                let plain = |b: &u8| b.is_ascii_alphanumeric() || b"-_+=".contains(b);
                value.len() >= 16 && value.iter().all(plain) && value.iter().any(u8::is_ascii_digit) && value.iter().any(u8::is_ascii_alphabetic)
            }
        }
    }
}

/// The last word of `name`, in lower case, and what is before it. Words end at anything that is no letter, and
/// where a capital follows a small one. Of a word that does not fit into `buf` it is the end.
fn last_word<'n, 'b>(name: &'n [u8], buf: &'b mut [u8; 16]) -> (&'b [u8], &'n [u8]) {
    let end = name.iter().rposition(u8::is_ascii_alphabetic).map_or(0, |p| p + 1);
    let mut start = end;
    if end > 0 && name[end - 1].is_ascii_uppercase() {
        while start > 0 && name[start - 1].is_ascii_uppercase() {
            start -= 1;
        }
    } else {
        while start > 0 && name[start - 1].is_ascii_lowercase() {
            start -= 1;
        }
        if start > 0 && name[start - 1].is_ascii_uppercase() {
            start -= 1;
        }
    }
    let n = (end - start).min(buf.len());
    for (to, from) in buf.iter_mut().zip(&name[end - n..end]) {
        *to = from.to_ascii_lowercase();
    }
    (&buf[..n], &name[..start])
}

/// Letters and digits that belong to one name of a setting, a header or a flag.
fn in_name(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.')
}

fn is_quote(b: u8) -> bool {
    matches!(b, b'"' | b'\'' | b'`')
}

/// How many tokens, and not one of eight digits.
fn is_number(v: &[u8]) -> bool {
    v.len() < 8 && v.iter().all(|b| b.is_ascii_digit() || matches!(b, b'.' | b',' | b'_' | b'-' | b'+'))
}

/// Whether this names a machine, perhaps with a port. `localhost` is what each of them calls itself.
fn is_name_of_host(v: &[u8]) -> bool {
    let (name, port) = v.split_at(until(v, 0, |b| b == b':'));
    let own = name.rsplit(|b| *b == b'.').next().is_some_and(|last| last.eq_ignore_ascii_case(b"localhost")) || [HOST, ADDRESS].contains(&name);
    !own && name.iter().any(u8::is_ascii_alphabetic) && name.iter().all(|b| in_name(*b)) && port.iter().skip(1).all(u8::is_ascii_digit)
}

/// Whether a value is long and odd enough to be looked for everywhere.
fn is_distinct(v: &[u8]) -> bool {
    v.len() >= 16 || v.len() >= 8 && !v.iter().all(u8::is_ascii_alphabetic)
}

/// A text and what is changed in it.
struct Edits<'a> {
    from: &'a [u8],
    done: usize,
    out: Vec<u8>,
}

impl<'a> Edits<'a> {
    fn new(from: &'a [u8]) -> Edits<'a> {
        Edits { from, done: 0, out: Vec::new() }
    }
    fn put(&mut self, at: Range<usize>, with: &[u8]) {
        if self.from[at.clone()] != *with {
            self.out.reserve(if self.out.capacity() == 0 { self.from.len() + with.len() } else { 0 });
            self.out.extend_from_slice(&self.from[self.done..at.start]);
            self.out.extend_from_slice(with);
            self.done = at.end;
        }
    }
    fn finish(mut self) -> Cow<'a, [u8]> {
        if self.done == 0 {
            return Cow::Borrowed(self.from);
        }
        self.out.extend_from_slice(&self.from[self.done..]);
        Cow::Owned(self.out)
    }
}

/// Something to look for, and what to put in its place.
#[derive(Clone, PartialEq, Eq)]
struct Needle {
    text: Vec<u8>,
    found: Found,
    with: &'static [u8],
}

/// Where a needle counts.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Found {
    Anywhere,
    /// Where no letter or digit is before or behind it.
    Apart,
    /// Nor a `_`, and not in the names of a schema.
    AsWord,
}

struct Search<'r> {
    /// By their first byte; the longest first.
    needles: [Vec<Needle>; 256],
    home: &'r [u8],
    host: &'r [u8],
    /// The bytes at which a rule may begin. Most of a text is passed over by this table alone.
    starts: [bool; 256],
}

impl<'r> Search<'r> {
    fn new(r: &'r Redactor, found: &[Needle]) -> Search<'r> {
        let mut s = Search { needles: std::array::from_fn(|_| Vec::new()), home: &r.home, host: &r.host, starts: [false; 256] };
        // Of the flags, headers and paths, of the shapes, and the digits of an address. A JWT and `Bearer` begin with one of those.
        for b in (0..=u8::MAX).filter(|b| b"=:-/".contains(b) || b.is_ascii_hexdigit() || SHAPES.iter().any(|(prefix, ..)| prefix[0] == *b)) {
            s.starts[b as usize] = true;
        }
        if let Some(first) = r.host.first() {
            s.starts[first.to_ascii_lowercase() as usize] = true;
            s.starts[first.to_ascii_uppercase() as usize] = true;
        }
        for v in r.secrets.iter().filter(|v| v.len() >= 4) {
            s.add(v, if is_distinct(v) { Found::Anywhere } else { Found::Apart }, SET);
        }
        for n in r.found.iter().chain(found) {
            s.add(&n.text, n.found, n.with);
        }
        // Whoever has a directory under /home has its name also in other places: /data/ada/models.
        if let Some(user) = r.home.strip_prefix(b"/home/").or(r.home.strip_prefix(b"/Users/")) {
            let shared = [&b"admin"[..], b"dev", b"nvidia", b"root", b"spark", b"sparkplug", b"test", b"ubuntu", b"user"];
            if user.len() >= 3 && !user.contains(&b'/') && !shared.contains(&user) {
                s.add(user, Found::AsWord, b"*");
            }
        }
        if !r.home.is_empty() {
            for in_a_url in percent(&r.home) {
                s.add(&in_a_url, Found::Anywhere, b"~");
            }
        }
        for of_a_byte in &mut s.needles {
            of_a_byte.sort_by_key(|n| std::cmp::Reverse(n.text.len()));
        }
        s
    }

    /// `text` itself, and as it stands in a URL and in a JSON string.
    fn add(&mut self, text: &[u8], found: Found, with: &'static [u8]) {
        let quoted = serde_json::to_string(&String::from_utf8_lossy(text)).unwrap_or_default();
        let quoted = quoted.trim_start_matches('"').strip_suffix('"').unwrap_or_default();
        let [large, small] = percent(text);
        for text in [text, &large, &small, quoted.as_bytes()] {
            let Some(first) = text.first() else { continue };
            let same = &mut self.needles[*first as usize];
            if !same.iter().any(|n| n.text == text) {
                same.push(Needle { text: text.into(), found, with });
                self.starts[*first as usize] = true;
            }
        }
    }

    fn part<'a>(&self, part: &'a [u8], found: &mut Vec<Needle>) -> Cow<'a, [u8]> {
        let seen = found.len();
        let json = std::str::from_utf8(part).ok().and_then(|_| Json { search: self, at: 0, out: Edits::new(part), found }.document());
        json.unwrap_or_else(|| {
            found.truncate(seen);
            self.text(part, true, found)
        })
    }

    /// `words` is false for a name in a schema, where a host called `memory` changes nothing.
    fn text<'a>(&self, t: &'a [u8], words: bool, found: &mut Vec<Needle>) -> Cow<'a, [u8]> {
        let mut out = Edits::new(t);
        let mut i = 0;
        while i < t.len() {
            let Some((at, with)) = (if self.starts[t[i] as usize] { self.at(t, i, words, found) } else { None }) else {
                i += 1;
                continue;
            };
            // What is known may stand between here and there, as in the name of a flag,
            while i < at.start {
                match self.known(t, i, words) {
                    Some(n) => {
                        out.put(i..i + n.text.len(), n.with);
                        i += n.text.len();
                    }
                    None => i += 1,
                }
            }
            // and may be longer than it seemed where it is found.
            let mut end = at.end.max(i);
            let mut j = i;
            while j < end {
                end = end.max(self.known(t, j, words).map_or(0, |n| j + n.text.len()));
                j += 1;
            }
            if end > i {
                out.put(i..end, with);
            }
            i = end;
        }
        out.finish()
    }

    /// The needle that begins at byte `i`.
    fn known(&self, t: &[u8], i: usize, words: bool) -> Option<&Needle> {
        let counts = |n: &&Needle| {
            let joined = |b: &u8| b.is_ascii_alphanumeric() || *b == b'_' && n.found == Found::AsWord;
            let alone = !(i > 0 && joined(&t[i - 1])) && !t.get(i + n.text.len()).is_some_and(joined);
            t[i..].starts_with(&n.text) && (n.found == Found::Anywhere || alone && (words || n.found == Found::Apart))
        };
        self.needles[t[i] as usize].iter().find(counts)
    }

    /// What has to go that is found out at byte `i`. It never begins before that byte.
    fn at(&self, t: &[u8], i: usize, words: bool, found: &mut Vec<Needle>) -> Option<(Range<usize>, &'static [u8])> {
        // First, as a user may be called ada, and ada:0::5 is an address.
        if let Some(end) = address(t, i) {
            return Some((i..end, ADDRESS));
        }
        if let Some(n) = self.known(t, i, words) {
            return Some((i..i + n.text.len(), n.with));
        }
        let rest = &t[i..];
        let before = i.checked_sub(1).map(|p| &t[p]);
        match rest[0] {
            b'/' => self.path(t, i),
            b':' if rest.starts_with(b"://") => login(t, i + 3, found),
            b'=' | b':' => named(t, i, found),
            b'-' if rest.starts_with(b"-----BEGIN ") => pem(t, i),
            b'-' if !before.is_some_and(|b| in_name(*b)) => flag(t, i, found),
            _ if before.is_some_and(u8::is_ascii_alphanumeric) => None,
            _ => shape(t, i).map(|at| (at, SET)).or_else(|| if words { self.name_of_host(t, i) } else { None }),
        }
    }

    /// The home directory, or the name of another one.
    fn path(&self, t: &[u8], i: usize) -> Option<(Range<usize>, &'static [u8])> {
        let rest = &t[i..];
        // A dot at the end of a sentence is not part of the name.
        let ends = |n: usize| !rest[n..].iter().copied().find(|b| *b != b'.').is_some_and(in_name);
        if !self.home.is_empty() && rest.starts_with(self.home) && ends(self.home.len()) {
            return Some((i..i + self.home.len(), b"~"));
        }
        let start = [&b"/home/"[..], b"/Users/", b"/media/"].iter().find(|p| rest.starts_with(p))?.len();
        let name = rest[start..].iter().take_while(|b| in_name(**b) || !b.is_ascii()).count();
        (name > 0).then_some((i + start..i + start + name, b"*"))
    }

    fn name_of_host(&self, t: &[u8], i: usize) -> Option<(Range<usize>, &'static [u8])> {
        let n = self.host.len();
        let mut end = i + n;
        if n == 0 || !t.get(i..end)?.eq_ignore_ascii_case(self.host) {
            return None;
        }
        // `spark` is not in `spark_up`, but dgx-lab7 is in `log_dgx-lab7_1`.
        let odd = n >= 6 && self.host.iter().any(|b| !b.is_ascii_alphabetic());
        let goes_on = |b: &u8| b.is_ascii_alphanumeric() || *b == b'_' && !odd;
        if t.get(end).is_some_and(goes_on) || i > 0 && goes_on(&t[i - 1]) {
            return None;
        }
        // The domain behind it.
        while t.get(end) == Some(&b'.') {
            let label = t[end + 1..].iter().take_while(|b| b.is_ascii_alphanumeric() || **b == b'-').count();
            if label == 0 {
                break;
            }
            end += 1 + label;
        }
        Some((i..end, HOST))
    }
}

/// As it stands in a URL: `%2F`, or `%2f`.
fn percent(text: &[u8]) -> [Vec<u8>; 2] {
    let written = |escape: fn(u8) -> String| {
        let mut out = Vec::with_capacity(text.len());
        for b in text {
            match b {
                b if b.is_ascii_alphanumeric() || b"-_.~".contains(b) => out.push(*b),
                b => out.extend(escape(*b).bytes()),
            }
        }
        out
    };
    [written(|b| format!("%{b:02X}")), written(|b| format!("%{b:02x}"))]
}

/// The word before the secret in `Authorization: Bearer …`.
fn is_scheme(word: &[u8]) -> bool {
    [&b"bearer"[..], b"basic", b"token", b"digest", b"apikey"].iter().any(|s| word.eq_ignore_ascii_case(s))
}

/// Notes what stands beside a name of this kind, so that it goes from the other places too: a secret, without the word
/// before it in a header, or a host, without its port. Not one that might be a word.
fn find(found: &mut Vec<Needle>, value: &[u8], kind: Name) {
    let mut v = value.trim_ascii();
    let needle = if kind == Name::Host {
        v = &v[..until(v, 0, |b| b == b':')];
        let odd = v.len() >= 4 && !v.iter().all(u8::is_ascii_alphabetic);
        odd.then(|| Needle { text: v.into(), found: Found::AsWord, with: HOST })
    } else {
        let first = until(v, 0, |b| b.is_ascii_whitespace());
        if is_scheme(&v[..first]) {
            v = v[first..].trim_ascii();
        }
        is_distinct(v).then(|| Needle { text: v.into(), found: Found::Anywhere, with: SET })
    };
    if let Some(needle) = needle.filter(|n| found.len() < MAX_FOUND && !found.contains(n)) {
        found.push(needle);
    }
}

/// In how many strings, one within the other, the quote at byte `i` stands. Each of them doubles the backslashes before it
/// and adds one, so that their number ends with as many ones in binary. Those of the text itself are above, behind a zero.
fn depth(t: &[u8], i: usize) -> u32 {
    t[..i].iter().rev().take_while(|b| **b == b'\\').count().trailing_ones()
}

/// The quote that ends what the one before `start` began: the next of its kind that is not deeper within.
fn end_quote(t: &[u8], start: usize) -> Option<usize> {
    let (quote, within) = (t[start - 1], depth(t, start - 1));
    (start..t.len()).find(|i| t[*i] == quote && depth(t, *i) <= within)
}

/// Where a value ends that began with the quote before `start`. Without another one, at the end of the line.
fn closing(t: &[u8], start: usize) -> usize {
    match end_quote(t, start) {
        // The backslashes that make the quote what it is are not part of the value.
        Some(end) => end + 1 - (1 << depth(t, end)),
        None => line_end(t, start),
    }
}

fn line_end(t: &[u8], start: usize) -> usize {
    until(t, start, |b| matches!(b, b'\n' | b'\r' | 0))
}

fn until(t: &[u8], start: usize, ends: impl Fn(u8) -> bool) -> usize {
    t[start..].iter().position(|b| ends(*b)).map_or(t.len(), |n| start + n)
}

/// A word, without the punctuation behind it.
fn word_end(t: &[u8], start: usize) -> usize {
    let mut end = until(t, start, |b| b.is_ascii_whitespace() || is_quote(b) || b == 0);
    while end > start && b",;)]}>".contains(&t[end - 1]) {
        end -= 1;
    }
    end
}

/// The end of a value that has no quotes: a word, and after `Bearer` the next one too.
fn value_end(t: &[u8], start: usize) -> usize {
    let end = word_end(t, start);
    let last = t[start..end].rsplit(|b| matches!(b, b'=' | b':')).next().unwrap_or_default();
    let next = end + t[end..].iter().take_while(|b| **b == b' ').count();
    if next > end && is_scheme(last) && !t[next..].starts_with(b"--") {
        word_end(t, next)
    } else {
        end
    }
}

/// The end of what stands behind `--prompt=` in a command line that has lost its quotes: the next flag, or the end of the line.
fn words_end(t: &[u8], start: usize) -> usize {
    (start..t.len()).find(|i| matches!(t[*i], b'\n' | b'\r' | 0) || t[*i..].starts_with(b" --")).unwrap_or(t.len())
}

/// The value of `name=value`, `name: value`, `"name":"value"` and the like, with the separator at `i`.
fn named(t: &[u8], i: usize, found: &mut Vec<Needle>) -> Option<(Range<usize>, &'static [u8])> {
    let colon = t[i] == b':';
    // `auth::check` is a path of Rust.
    if colon && (t.get(i + 1) == Some(&b':') || i > 0 && t[i - 1] == b':') {
        return None;
    }
    let blank = |b: &u8| matches!(b, b' ' | b'\t');
    let mut end = t[..i].iter().rposition(|b| !blank(b))? + 1;
    let spaced = end < i;
    let quoted = is_quote(t[end - 1]);
    if quoted {
        end = t[..end - 1].iter().rposition(|b| *b != b'\\')? + 1;
    }
    let from = t[..end].iter().rposition(|b| !in_name(*b)).map_or(0, |p| p + 1);
    let name = &t[from..end];
    let mut kind = Name::of(name);
    if kind == Name::Nothing {
        return None;
    }
    let before = from.checked_sub(1).map(|p| t[p]);
    let variable = !colon && !name.iter().any(u8::is_ascii_lowercase);
    let given = variable || name.starts_with(b"-");
    if given {
        kind = kind.given();
    }

    let mut start = i + 1;
    // `NAME= other` is an empty value.
    if colon || spaced || quoted {
        start += t[start..].iter().take_while(|b| blank(b)).count();
    }
    if t[start..].starts_with(b"Some(") {
        start = next_line(t, start + 5);
    }
    // Of /proc/<pid>/environ: whatever is in it, it ends at the zero.
    let to_zero = matches!(before, None | Some(0)) && t[start..].contains(&0);
    // What is in a list has names of its own.
    let lists = !matches!(kind, Name::Key | Name::Host);
    let typed = if to_zero { None } else { typed(t, start, lists).filter(|p| kind.hides(&t[p.inner.clone()])) };
    // b"…"
    if t.get(start) == Some(&b'b') && t.get(start + 1).is_some_and(|b| is_quote(*b)) {
        start += 1;
    }
    let slashes = t[start..].iter().take_while(|b| **b == b'\\').count();
    let opened = t.get(start + slashes).is_some_and(|b| is_quote(*b));
    if opened {
        start += slashes + 1;
    }

    let list = !opened && matches!(t.get(start), Some(b'[' | b'{'));
    let in_url = matches!(before, Some(b'?' | b'&'));
    let parameter = in_url && !colon && !spaced && !quoted;
    match kind {
        _ if typed.is_some() => {}
        // Prose has these words before a colon. What a program prints has quotes or brackets around the value.
        Name::Text | Name::Tokens if !opened && !list && !parameter && (colon || !name.starts_with(b"-")) => return None,
        Name::Person if !quoted && !opened && !given && !parameter => return None,
        // `Host: x` may be prose as well.
        Name::Host if colon && !quoted && !opened => return None,
        _ if list && !lists => return None,
        _ => {}
    }
    let mut end = if opened {
        closing(t, start)
    } else if list {
        bracket_end(t, start).unwrap_or(t.len())
    } else if to_zero {
        until(t, start, |b| b == 0)
    } else if in_url {
        let ends = |b: u8| b.is_ascii_whitespace() || is_quote(b) || b"&#".contains(&b);
        let end = until(t, start, ends);
        // No URL has a blank in it, but one that has been decoded for a log may.
        if is_scheme(&t[start..end]) && t.get(end) == Some(&b' ') {
            until(t, end + 1, ends)
        } else {
            end
        }
    } else if kind == Name::Host {
        word_end(t, start)
    } else if !quoted && before.is_some_and(is_quote) && (!colon || kind == Name::Secret) {
        // "DB_PASSWORD=a b" and 'X-API-Key: a b': the quotes are around the whole of it.
        closing(t, from).clamp(start, line_end(t, start))
    } else if given && matches!(before, None | Some(b'\n')) || colon && kind == Name::Secret && !quoted {
        // A line of its own, an argument of its own or a header: several words.
        line_end(t, start)
    } else if given && kind.mark() == REMOVED {
        words_end(t, start)
    } else {
        value_end(t, start)
    };
    let mut value = &t[start..end];
    if let Some(p) = &typed {
        // The types go as well. A password may look like that too: then all goes that would go without them, unless this is
        // a field, and the next one or the end of them all is behind it.
        let field = colon && matches!(&t[p.end..], [b',' | b')' | b']' | b'}', ..] | [b' ', b'}', ..]);
        (value, end) = (&t[p.inner.clone()], if field { p.end } else { end.max(p.end) });
    }
    // "invalid token: expected a string", and "a stop token: `x`"
    let printed = typed.is_some() || opened && t[start - 1] != b'`';
    let prose = colon && !quoted && !printed && kind == Name::Token && !(is_distinct(value) && value.iter().any(u8::is_ascii_digit));
    if prose || !kind.hides(value.trim_ascii()) {
        return None;
    }
    if kind.mark() != REMOVED && !typed.map_or(list, |p| p.list) {
        find(found, value, kind);
    }
    Some((start..end, kind.mark()))
}

/// A value that a program has printed with its types: `Secret("…")`, `Message { … }`, or `Array [ … ]` as JSON has it.
struct Typed {
    /// The string without its quotes, or the list.
    inner: Range<usize>,
    list: bool,
    /// Behind the last of its brackets.
    end: usize,
}

/// The one at byte `start`, and no list without `lists`. A string has to have all of its brackets, unless the text is cut off:
/// a quote behind a password that ends with a bracket begins none.
fn typed(t: &[u8], start: usize, lists: bool) -> Option<Typed> {
    let (mut i, mut open) = (start, 0);
    loop {
        let name = &t[i..until(t, i, |b| !b.is_ascii_alphanumeric())];
        i += name.len();
        match &t[i..] {
            [b'(', ..] if !name.is_empty() => (i, open) = (next_line(t, i + 1), open + 1),
            [b' ', b'{', ..] if !name.is_empty() => break i += 1,
            [b' ', b'[', ..] if name == b"Array" => break i += 1,
            [b, ..] if open > 0 && (name.is_empty() || name == b"b" && is_quote(*b)) => break,
            _ => return None,
        }
    }
    i = until(t, i, |b| b != b'\\');
    let list = matches!(t.get(i)?, b'[' | b'{');
    let (inner, mut end) = if list && lists {
        let end = bracket_end(t, i).unwrap_or(t.len());
        (i..end, end)
    } else if is_quote(t[i]) {
        let quote = end_quote(t, i + 1).or_else(|| Some(t.len()).filter(|end| line_end(t, i) == *end))?;
        (i + 1..closing(t, i + 1), t.len().min(quote + 1))
    } else {
        return None;
    };
    for _ in 0..open {
        // The last one in a line of its own has a comma behind it.
        let mut next = next_line(t, end);
        if t.get(next) == Some(&b',') {
            next = next_line(t, next + 1);
        }
        match t.get(next) {
            Some(b')') => end = next + 1,
            None => end = next,
            _ if list => break,
            _ => return None,
        }
    }
    Some(Typed { inner, list, end })
}

/// Behind the white space at byte `i`, also where the end of a line is written as `\n`.
fn next_line(t: &[u8], mut i: usize) -> usize {
    loop {
        i = until(t, i, |b| !b.is_ascii_whitespace());
        let slashes = until(t, i, |b| b != b'\\');
        if slashes == i || t.get(slashes) != Some(&b'n') {
            return i;
        }
        i = slashes + 1;
    }
}

/// The end of a list or an object in JSON that cannot be read. A bracket in a string is part of what somebody wrote. With a
/// string that has no end there is none.
fn bracket_end(t: &[u8], start: usize) -> Option<usize> {
    let (mut open, mut i) = (0, start);
    while let Some(b) = t.get(i) {
        i += 1;
        match b {
            b'[' | b'{' => open += 1,
            b']' | b'}' if open == 1 => return Some(i),
            b']' | b'}' => open -= 1,
            b if is_quote(*b) => i = end_quote(t, i)? + 1,
            _ => {}
        }
    }
    None
}

/// The argument behind a flag such as `--api-key`, in a command line, in /proc/<pid>/cmdline or in a list
/// of quoted ones. With `=` between them, [`named`] sees it.
fn flag(t: &[u8], i: usize, found: &mut Vec<Needle>) -> Option<(Range<usize>, &'static [u8])> {
    let name_end = until(t, i, |b| !in_name(b));
    let kind = Name::of(&t[i..name_end]).given();
    if kind == Name::Nothing {
        return None;
    }
    let (start, end);
    if t.get(name_end) == Some(&0) {
        start = name_end + 1;
        end = until(t, start, |b| b == 0);
    } else {
        start = until(t, name_end, |b| !(b.is_ascii_whitespace() || is_quote(b) || b"\\,".contains(&b)));
        let between = &t[name_end..start];
        // A command goes on in the next line behind a backslash, and a list behind a comma.
        let ended = between.contains(&b'\n') && between.iter().all(u8::is_ascii_whitespace);
        if between.is_empty() || ended || start == t.len() || t[start..].starts_with(b"--") {
            return None;
        }
        let quoted = is_quote(t[start - 1]);
        let word = if quoted { closing(t, start) } else { word_end(t, start) };
        // Advice names the flag in a sentence.
        let prose = [&b"KEY"[..], b"TOKEN", b"and", b"for", b"has", b"if", b"in", b"is", b"needs", b"or", b"the", b"to", b"with"];
        let a_word = !quoted && t[start..word].iter().all(u8::is_ascii_alphabetic);
        if prose.contains(&&t[start..word]) || kind == Name::Host && a_word {
            return None;
        }
        end = if quoted { word } else { value_end(t, start) };
    }
    let value = &t[start..end];
    if !kind.hides(value) {
        return None;
    }
    if kind.mark() != REMOVED {
        find(found, value, kind);
    }
    Some((start..end, kind.mark()))
}

/// The name and the password in `scheme://name:password@host`.
fn login(t: &[u8], start: usize, found: &mut Vec<Needle>) -> Option<(Range<usize>, &'static [u8])> {
    /// How far one is looked for that a `/` does not end.
    const FAR: usize = 512;
    let ends = |b: u8| b.is_ascii_whitespace() || is_quote(b) || b"\\<>".contains(&b) || b == 0;
    let last = |t: &[u8]| t.iter().rposition(|b| *b == b'@');
    let host = &t[start..until(t, start, |b| ends(b) || b"/?#".contains(&b))];
    // One of these three in a password has to be escaped. Where somebody forgot that, what is before it is no host with a port.
    let forgot = || {
        let colon = host.iter().position(|b| *b == b':').filter(|_| !host.starts_with(b"["))?;
        let word = &t[start..until(&t[..t.len().min(start + FAR)], start, ends)];
        let next_url = word.windows(3).position(|w| w == b"://").unwrap_or(word.len());
        let port = &host[colon + 1..];
        if matches!(port.len(), 1..=5) && port.iter().all(u8::is_ascii_digit) {
            None
        } else {
            last(&word[..next_url])
        }
    };
    let at = start + last(host).or_else(forgot)?;
    if let Some(colon) = t[start..at].iter().position(|b| *b == b':') {
        find(found, &t[start + colon + 1..at], Name::Secret);
    }
    (at > start).then_some((start..at, SET))
}

/// The inside of a private key. A certificate is public.
fn pem(t: &[u8], i: usize) -> Option<(Range<usize>, &'static [u8])> {
    let label = i + 11;
    let start = label + t[label..].windows(5).take(64).position(|w| w == b"-----")? + 5;
    if !t[label..start].windows(11).any(|w| w == b"PRIVATE KEY") {
        return None;
    }
    let end = t[start..].windows(9).position(|w| w == b"-----END ").map_or(t.len(), |n| start + n);
    Some((start..end, SET))
}

/// Where an IP address ends that begins at byte `i`. Those that every machine has stay: 127.0.0.1 and ::1, which are
/// itself, and 0.0.0.0 and ::, which are all that it has. They say whether others can reach a server.
///
/// Three numbers are a version, such as 13.0.88. Four may be one as well. Nobody can tell, so they go, unless there is
/// more before or behind them: `v1.2.3.4`, `libcublas.so.13.0.2.14`.
fn address(t: &[u8], i: usize) -> Option<usize> {
    // What is behind the first number tells nearly everything else apart.
    let digits = t[i..].iter().take(5).take_while(|b| b.is_ascii_hexdigit()).count();
    let v6 = match t.get(i + digits)? {
        b'.' if digits > 0 && digits < 4 => false,
        b':' if digits > 0 && digits < 5 || t[i..].starts_with(b"::") => true,
        _ => return None,
    };
    let begins = match &t[..i] {
        [] => true,
        // An escape: `\n10.0.0.5`, `%2F10.0.0.5`.
        [.., b'\\', b'n' | b'r' | b't'] => true,
        [.., b'%', a, b] if a.is_ascii_hexdigit() && b.is_ascii_hexdigit() => true,
        // The rest of a number, or of a path in Rust: `1.3.6.1.4.1`, `foo::dead::beef`, `<f32 as Add>::add`.
        [.., before, b'.'] if !v6 => !before.is_ascii_alphanumeric(),
        [.., b':', b':'] => t[i].is_ascii_digit(),
        [.., b':' | b'_' | b'>'] if digits == 0 => false,
        [.., before] => !before.is_ascii_alphanumeric(),
    };
    if !begins {
        return None;
    }
    // The longest one is ffff:ffff:ffff:ffff:ffff:ffff:255.255.255.255. A port or the end of a sentence may look like more of it.
    let run = t[i..].iter().take(45).take_while(|b| b.is_ascii_hexdigit() || matches!(b, b'.' | b':')).count();
    let mut ends = (i + 2..=i + run).rev().filter(|end| !t.get(*end).is_some_and(u8::is_ascii_alphanumeric));
    let (end, text, ip) = ends.find_map(|end| {
        let text = std::str::from_utf8(&t[i..end]).ok()?;
        Some((end, text, text.parse::<IpAddr>().ok()?))
    })?;
    let is_name = |n: &str| !n.contains(':') && !n.starts_with(|c: char| c.is_ascii_digit());
    let other = match (ip, &t[end..]) {
        // A fifth number.
        (IpAddr::V4(_), [b'.', b'0'..=b'9', ..]) => true,
        // The kernel of WSL 2 is called 5.15.167.4-microsoft-standard-WSL2, and `host/kernel` begins with that.
        (IpAddr::V4(_), [b'-', next, ..]) => i == 0 && next.is_ascii_alphabetic(),
        // `f32::add` is a path as well. The first number of an address that somebody has is not as short.
        (IpAddr::V6(_), _) => digits < 4 && text.split("::").all(is_name),
        _ => false,
    };
    let every_machine_has_it = match ip.to_canonical() {
        IpAddr::V4(ip) => matches!(ip.octets()[0], 0 | 127),
        IpAddr::V6(ip) => ip.is_loopback() || ip.is_unspecified(),
    };
    if other || every_machine_has_it {
        return None;
    }
    // The interface behind a `%` belongs to it, and may be named after its hardware address.
    let zone = if ip.is_ipv6() && t.get(end) == Some(&b'%') { t[end + 1..].iter().take_while(|b| b.is_ascii_alphanumeric()).count() } else { 0 };
    Some(if zone > 0 { end + 1 + zone } else { end })
}

/// How the keys and tokens of well-known services begin, what may follow besides letters and digits, and at least how much of it.
const SHAPES: [(&[u8], &[u8], usize); 21] = [
    (b"sk-", b"-_", 16),
    (b"hf_", b"", 20),
    (b"gsk_", b"", 20),
    (b"xai-", b"", 20),
    (b"pplx-", b"", 20),
    (b"r8_", b"", 20),
    (b"nvapi-", b"-_", 16),
    (b"ghp_", b"", 20),
    (b"gho_", b"", 20),
    (b"ghu_", b"", 20),
    (b"ghs_", b"", 20),
    (b"ghr_", b"", 20),
    (b"github_pat_", b"_", 20),
    (b"glpat-", b"-_", 16),
    (b"dckr_pat_", b"-_", 20),
    (b"xoxb-", b"-", 16),
    (b"xoxp-", b"-", 16),
    (b"xapp-", b"-", 16),
    (b"AKIA", b"", 16),
    (b"ASIA", b"", 16),
    (b"AIza", b"-_", 30),
];

/// A secret by its looks alone. `i` begins a word.
fn shape(t: &[u8], i: usize) -> Option<Range<usize>> {
    let rest = &t[i..];
    let run = |from: usize, more: &[u8]| rest.get(from..).unwrap_or_default().iter().take_while(|b| b.is_ascii_alphanumeric() || more.contains(b)).count();
    for (prefix, more, least) in SHAPES {
        if rest.starts_with(prefix) && run(prefix.len(), more) >= least {
            return Some(i..i + prefix.len() + run(prefix.len(), more));
        }
    }
    // A JSON web token: `{"` in base64, and two dots.
    if rest.starts_with(b"eyJ") {
        let head = run(0, b"-_");
        let body = if rest.get(head) == Some(&b'.') { run(head + 1, b"-_") } else { 0 };
        if head >= 10 && body >= 10 {
            return Some(i..i + head + 1 + body + if rest.get(head + 1 + body) == Some(&b'.') { 1 + run(head + body + 2, b"-_") } else { 0 });
        }
    }
    // "Bearer authentication" is a phrase.
    if rest.get(..7).is_some_and(|w| w.eq_ignore_ascii_case(b"bearer ")) {
        let n = run(7, b"-._~+/=");
        let odd = rest[7..7 + n].iter().any(|b| !b.is_ascii_alphabetic() && *b != b'.');
        if n >= 20 || n >= 8 && odd {
            return Some(i + 7..i + 7 + n);
        }
    }
    None
}

/// Whether a member of an object names what the `value` in it is.
fn is_label(key: &[u8]) -> bool {
    [&b"name"[..], b"key", b"header"].iter().any(|label| key.eq_ignore_ascii_case(label))
}

/// A walk over JSON, or over JSON lines. It ends with `None` where the text is not that.
struct Json<'s, 'r, 'a> {
    search: &'s Search<'r>,
    at: usize,
    out: Edits<'a>,
    found: &'s mut Vec<Needle>,
}

impl<'a> Json<'_, '_, 'a> {
    fn document(mut self) -> Option<Cow<'a, [u8]>> {
        loop {
            match self.next() {
                None => return Some(self.out.finish()),
                Some(b'{' | b'[') => self.value(Name::Nothing, 0)?,
                Some(_) => return None,
            };
        }
    }

    /// The next byte that is not white space.
    fn next(&mut self) -> Option<u8> {
        while let Some(b) = self.out.from.get(self.at) {
            if !matches!(b, b' ' | b'\n' | b'\t' | b'\r') {
                return Some(*b);
            }
            self.at += 1;
        }
        None
    }

    fn take(&mut self, b: u8) -> Option<()> {
        (self.next()? == b).then(|| self.at += 1)
    }

    /// Passes a value beside a name of this kind. A string comes back, as it was.
    fn value(&mut self, kind: Name, depth: u32) -> Option<Option<Cow<'a, [u8]>>> {
        let start = self.at;
        let from = self.out.from;
        match self.next()? {
            b'{' | b'[' if depth == MAX_DEPTH => return None,
            b if kind == Name::Text && b == b'{' || kind.mark() == REMOVED && b == b'[' => {
                let (len, done) = (self.out.out.len(), self.out.done);
                self.value(Name::Nothing, depth)?;
                self.out.out.truncate(len);
                self.out.done = done;
                if kind.hides(&from[start..self.at]) {
                    self.out.put(start..self.at, b"\"removed\"");
                }
            }
            b'{' => self.object(kind, depth)?,
            b'[' => self.array(kind, depth)?,
            b'"' => {
                let was = self.string()?;
                let new = if kind.hides(&was) {
                    if kind.mark() != REMOVED {
                        find(self.found, &was, kind);
                    }
                    Cow::Borrowed(kind.mark())
                } else {
                    self.search.text(&was, true, self.found)
                };
                self.change(start, &was, &new);
                return Some(Some(was));
            }
            b't' | b'f' | b'n' => {
                let word = [&b"true"[..], b"false", b"null"].into_iter().find(|w| from[start..].starts_with(w))?;
                self.at += word.len();
            }
            b'-' | b'0'..=b'9' => {
                self.at = until(from, start, |b| !(b.is_ascii_digit() || matches!(b, b'-' | b'+' | b'.' | b'e' | b'E')));
                let number = &from[start..self.at];
                // Eight digits and more count nothing, as in a text.
                let secret = kind == Name::Secret || kind == Name::Token && number.iter().all(u8::is_ascii_digit) && !is_number(number);
                if secret {
                    find(self.found, number, kind);
                }
                if secret || (0..number.len()).any(|i| self.search.known(number, i, false).is_some()) {
                    self.out.put(start..self.at, b"\"set\"");
                }
            }
            _ => return None,
        }
        Some(None)
    }

    /// Passes a string and gives what it says.
    fn string(&mut self) -> Option<Cow<'a, [u8]>> {
        self.take(b'"')?;
        let from = self.out.from;
        let start = self.at;
        let mut plain = true;
        loop {
            match from.get(self.at)? {
                b'"' => break,
                b'\\' => {
                    plain = false;
                    self.at += 2;
                }
                _ => self.at += 1,
            }
        }
        self.at += 1;
        if plain {
            return Some(Cow::Borrowed(&from[start..self.at - 1]));
        }
        let text: String = serde_json::from_slice(&from[start - 1..self.at]).ok()?;
        Some(Cow::Owned(text.into_bytes()))
    }

    /// Writes the string that began at `start` anew, if it says something else now.
    fn change(&mut self, start: usize, was: &[u8], new: &[u8]) {
        if was != new {
            let json = serde_json::to_string(&String::from_utf8_lossy(new)).unwrap_or_else(|_| "\"removed\"".into());
            self.out.put(start..self.at, json.as_bytes());
        }
    }

    /// What a member further on says of the `value` that comes next: those of an object have no order.
    fn told_later(&self) -> Name {
        let mut ahead = Json { search: self.search, at: self.at, out: Edits::new(self.out.from), found: &mut Vec::new() };
        let mut open = 0i64;
        let mut told = || loop {
            match ahead.next()? {
                b'}' if open == 0 => return None,
                b',' if open == 0 => {
                    ahead.at += 1;
                    ahead.next()?;
                    let key = ahead.string()?;
                    ahead.take(b':')?;
                    if is_label(&key) && ahead.next()? == b'"' {
                        let name = Name::of(&ahead.string()?).given();
                        if name != Name::Nothing {
                            return Some(name);
                        }
                    }
                }
                b'"' => drop(ahead.string()?),
                b => {
                    open += matches!(b, b'{' | b'[') as i64 - matches!(b, b'}' | b']') as i64;
                    ahead.at += 1;
                }
            }
        };
        told().unwrap_or(Name::Nothing)
    }

    fn object(&mut self, kind: Name, depth: u32) -> Option<()> {
        self.at += 1;
        if self.next()? == b'}' {
            self.at += 1;
            return Some(());
        }
        // {"name": "X_API_KEY", "value": "…"}, or the other way round
        let (mut told, mut looked) = (Name::Nothing, false);
        loop {
            self.next()?;
            let start = self.at;
            let key = self.string()?;
            let schema = key.iter().all(|b| b.is_ascii_alphanumeric() || *b == b'_');
            let new = self.search.text(&key, !schema, self.found);
            self.change(start, &key, &new);
            self.take(b':')?;
            self.next()?;
            let is_value = key.eq_ignore_ascii_case(b"value");
            if is_value && told == Name::Nothing && !looked {
                (told, looked) = (self.told_later(), true);
            }
            let of_key = match Name::of(&key) {
                _ if kind == Name::Secret => kind,
                Name::Nothing if is_value && told != Name::Nothing => told,
                // It is all part of the same.
                Name::Nothing if matches!(kind, Name::Person | Name::Token | Name::Tokens) => kind,
                name => name,
            };
            let was = self.value(of_key, depth + 1)?;
            if let Some(was) = was.filter(|_| told == Name::Nothing && is_label(&key)) {
                told = Name::of(&was).given();
            }
            if self.next()? == b'}' {
                self.at += 1;
                return Some(());
            }
            self.take(b',')?;
        }
    }

    fn array(&mut self, kind: Name, depth: u32) -> Option<()> {
        self.at += 1;
        if self.next()? == b']' {
            self.at += 1;
            return Some(());
        }
        // ["--api-key", "…"] and ["authorization", "…"]
        let mut told = Name::Nothing;
        loop {
            self.next()?;
            let of_item = if kind == Name::Nothing { std::mem::replace(&mut told, Name::Nothing) } else { kind };
            let was = self.value(of_item, depth + 1)?;
            if let (Some(was), Name::Nothing) = (was, of_item) {
                if was.iter().all(|b| in_name(*b)) {
                    told = match Name::of(&was) {
                        name if was.starts_with(b"-") => name.given(),
                        Name::Secret => Name::Secret,
                        _ => Name::Nothing,
                    };
                }
            }
            if self.next()? == b']' {
                self.at += 1;
                return Some(());
            }
            self.take(b',')?;
        }
    }
}
