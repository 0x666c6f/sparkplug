//! Header fields that go with every request to the collector.
use std::cmp::Reverse;
use std::fmt::{self, Write as _};
use std::str::FromStr;

/// Fields the exporter writes itself, or whose meaning the framing of its requests hangs on. A second
/// one of these would have the two ends disagree about where a request stops.
const OWN: [&str; 14] = [
    "host",
    "user-agent",
    "content-type",
    "content-length",
    "content-encoding",
    "transfer-encoding",
    "connection",
    "keep-alive",
    "proxy-connection",
    "expect",
    "te",
    "trailer",
    "upgrade",
    "accept-encoding",
];

/// Header fields for every request, such as the key or the tenant that a collector asks for.
///
/// Read from `NAME=VALUE[,NAME=VALUE]…`, the format of `OTEL_EXPORTER_OTLP_HEADERS`: spaces around a
/// name and a value do not count, and what a value cannot hold as it is, such as a comma, is
/// percent-encoded. A name given twice has the last value.
///
/// Values are secrets more often than not: `Debug`, the errors and the log leave them out, the last also
/// where the collector repeats them.
///
/// ```
/// let mut headers: sparkplug_otlp::Headers = "authorization=Bearer%20key,x-scope-orgid=tenant".parse()?;
/// headers.insert("x-scope-orgid", "another tenant")?;
/// assert!(headers.insert("x-note", "two\r\nlines").is_err());
/// # Ok::<(), String>(())
/// ```
#[derive(Clone, Default, PartialEq, Eq)]
pub struct Headers(Vec<(String, String)>);

impl Headers {
    /// Adds a field, or replaces the one of that name. An error for what would not arrive as this one
    /// field: a line break above all, which would let a value write fields of its own.
    pub fn insert(&mut self, name: &str, value: &str) -> Result<(), String> {
        // The errors do not repeat a name either: who forgets it has written the value there.
        let of_a_token = |c: char| c.is_ascii_alphanumeric() || "!#$%&'*+-.^_`|~".contains(c);
        if let Some(c) = name.chars().find(|c| !of_a_token(*c)) {
            return Err(format!("{c:?} cannot be part of a header's name"));
        }
        if name.is_empty() {
            return Err("a header needs a name".into());
        }
        if let Some(own) = OWN.iter().find(|own| name.eq_ignore_ascii_case(own)) {
            return Err(format!("the exporter sets {own} itself"));
        }
        if let Some(c) = value.chars().find(|c| !matches!(c, ' '..='~' | '\t')) {
            return Err(format!("{c:?} cannot be part of a header's value"));
        }
        self.0.retain(|(n, _)| !n.eq_ignore_ascii_case(name));
        self.0.push((name.into(), value.into()));
        Ok(())
    }

    /// The fields as lines of a request's head.
    pub(crate) fn lines(&self) -> String {
        self.0.iter().fold(String::new(), |mut lines, (name, value)| {
            let _ = write!(lines, "{name}: {value}\r\n");
            lines
        })
    }

    /// `text` without the words of the values, for the log: a collector that refuses a key may repeat it.
    /// Words of up to three characters stay. They are no secret, and the text would be full of holes.
    pub(crate) fn hide(&self, text: &str) -> String {
        let mut words: Vec<&str> = self.0.iter().flat_map(|(_, value)| value.split_whitespace()).filter(|w| w.len() > 3).collect();
        words.sort_by_key(|w| Reverse(w.len())); // one may be a part of another
        words.iter().fold(text.into(), |text: String, word| text.replace(word, "***"))
    }
}

impl FromStr for Headers {
    type Err = String;

    fn from_str(s: &str) -> Result<Headers, String> {
        let mut headers = Headers::default();
        for (i, pair) in s.split(',').map(str::trim).enumerate().filter(|(_, pair)| !pair.is_empty()) {
            let nth = |e: String| format!("header {}: {e}", i + 1);
            let (name, value) = pair.split_once('=').ok_or_else(|| nth("write NAME=VALUE".into()))?;
            let value = decoded(value.trim_start()).ok_or_else(|| nth("a % is followed by two hex digits; write %25 for the character".into()))?;
            headers.insert(name.trim_end(), &value).map_err(nth)?;
        }
        Ok(headers)
    }
}

impl fmt::Debug for Headers {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_map().entries(self.0.iter().map(|(name, _)| (name, "set"))).finish()
    }
}

/// The text that `s` is the percent-encoding of. Bytes that are no UTF-8 become a character that no
/// header takes.
fn decoded(s: &str) -> Option<String> {
    let mut parts = s.split('%');
    let mut bytes = parts.next()?.as_bytes().to_vec();
    for part in parts {
        let (hex, rest) = part.split_at_checked(2).filter(|(hex, _)| hex.bytes().all(|b| b.is_ascii_hexdigit()))?;
        bytes.push(u8::from_str_radix(hex, 16).ok()?);
        bytes.extend_from_slice(rest.as_bytes());
    }
    Some(String::from_utf8_lossy(&bytes).into_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn headers_are_read_as_the_environment_variable_has_them() {
        for (given, want) in [
            ("", ""),
            ("x-scope-orgid=tenant", "x-scope-orgid: tenant\r\n"),
            ("a=1,b=2", "a: 1\r\nb: 2\r\n"),
            (" a = 1 ,\tb=2 ,,", "a: 1\r\nb: 2\r\n"),
            ("authorization=Basic%20dXNlcjpwYXNz", "authorization: Basic dXNlcjpwYXNz\r\n"),
            ("authorization=Bearer abc==,x=y", "authorization: Bearer abc==\r\nx: y\r\n"),
            ("a=1%2C2%25%3d", "a: 1,2%=\r\n"),
            ("a=1+1", "a: 1+1\r\n"),
            ("empty=", "empty: \r\n"),
            ("Key=1,other=2,key=3", "other: 2\r\nkey: 3\r\n"),
        ] {
            assert_eq!(given.parse::<Headers>().unwrap().lines(), want, "{given:?}");
        }
    }

    #[test]
    fn a_header_that_would_not_arrive_as_one_is_refused() {
        for (given, why) in [
            ("letmein", "header 1: write NAME=VALUE"),
            ("a=1,letmein", "header 2: write NAME=VALUE"),
            ("=letmein", "header 1: a header needs a name"),
            ("let me=in", "' ' cannot be part of a header's name"),
            ("a:=1", "':' cannot be part of a header's name"),
            ("a\r\nx=1", "'\\r' cannot be part of a header's name"),
            ("a=1\r\nx-evil: 1", "'\\r' cannot be part of a header's value"),
            ("a=1%0d%0ax-evil: 1", "'\\r' cannot be part of a header's value"),
            ("a=1%0Ax-evil: 1", "'\\n' cannot be part of a header's value"),
            ("a=%00", "'\\0' cannot be part of a header's value"),
            ("a=%7f", "'\\u{7f}' cannot be part of a header's value"),
            ("a=%C3%A9", "'é' cannot be part of a header's value"),
            ("a=%ff", "'\u{fffd}' cannot be part of a header's value"),
            ("a=100%", "write %25"),
            ("a=%2", "write %25"),
            ("a=%zz", "write %25"),
            ("a=%+1", "write %25"),
            ("a=%é", "write %25"),
            ("Host=elsewhere", "the exporter sets host itself"),
            ("content-LENGTH=0", "the exporter sets content-length itself"),
            ("transfer-encoding=chunked", "the exporter sets transfer-encoding itself"),
        ] {
            let e = given.parse::<Headers>().unwrap_err();
            assert!(e.contains(why), "{given:?}: {e}");
            assert!(!e.contains("letmein") && !e.contains("evil"), "an error says nothing of a value: {e}");
        }
        let mut h = Headers::default();
        assert!(h.insert("a", "1\r\nx-evil: 1").is_err() && h.insert("", "1").is_err() && h.insert("a", "\tb c").is_ok());
        assert_eq!(h.lines(), "a: \tb c\r\n", "what is refused leaves nothing behind");
    }

    #[test]
    fn a_value_is_not_printed() {
        let h: Headers = "authorization=Bearer letmein,x-scope-orgid=tenant".parse().unwrap();
        assert_eq!(format!("{h:?}"), r#"{"authorization": "set", "x-scope-orgid": "set"}"#);
    }

    #[test]
    fn a_value_is_hidden_in_what_others_say() {
        let h: Headers = "authorization=Bearer letmein,x-key=letmein-again,x-scope-orgid=1,x-region= eu ".parse().unwrap();
        for (said, want) in [
            ("", ""),
            ("no such tenant: 1 in eu", "no such tenant: 1 in eu"),
            ("bad key 'letmein'", "bad key '***'"),
            ("letmein,letmein-again;key=letmein", "***,***;key=***"),
            ("not a token: Bearer letmein", "not a token: *** ***"),
        ] {
            assert_eq!(h.hide(said), want);
            assert_eq!(Headers::default().hide(said), said);
        }
    }
}
