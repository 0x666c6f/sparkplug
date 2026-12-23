//! A reader of our own `/metrics`: Prometheus text 0.0.4 into samples, keyed as they stand there.
//!
//! The page has the same names in the same order nearly every time, so the samples keep their places and a second reading allocates
//! nothing.
use std::collections::BTreeMap;

/// One sample line: the key as it stands there (name, and labels in braces) and the value.
pub(crate) fn sample(line: &str) -> Option<(&str, f64)> {
    let line = line.trim();
    if line.is_empty() || line.starts_with('#') {
        return None;
    }
    let end = match line.find(['{', ' ', '\t'])? {
        brace if line.as_bytes()[brace] == b'{' => brace + labels(&line[brace..])?,
        space => space,
    };
    // A time stamp may follow the value.
    let value = line[end..].split_ascii_whitespace().next()?;
    Some((&line[..end], value.parse().ok()?))
}

/// The length of the label set that `s` begins with, braces included. A value in quotes may hold anything, a brace or an escaped
/// quote as well.
fn labels(s: &str) -> Option<usize> {
    let (mut quoted, mut escaped) = (false, false);
    for (i, c) in s.bytes().enumerate() {
        match c {
            _ if escaped => escaped = false,
            b'\\' if quoted => escaped = true,
            b'"' => quoted = !quoted,
            b'}' if !quoted => return Some(i + 1),
            _ => {}
        }
    }
    None
}

/// The value of one label of a key, without its escapes.
pub(crate) fn label(key: &str, name: &str) -> Option<String> {
    let mut rest = key.split_once('{')?.1;
    loop {
        let (this, after) = rest.split_once("=\"")?;
        let mut value = String::new();
        let mut chars = after.char_indices();
        let end = loop {
            match chars.next()? {
                (i, '"') => break i,
                (_, '\\') => match chars.next()?.1 {
                    'n' => value.push('\n'),
                    c => value.push(c),
                },
                (_, c) => value.push(c),
            }
        };
        if this.trim_start_matches([',', ' ']) == name {
            return Some(value);
        }
        rest = &after[end + 1..];
    }
}

#[derive(Debug, Clone, Default)]
struct Sample {
    key: Box<str>,
    value: f64,
    /// As the viewers know it.
    told: f64,
}

/// The samples of the last reading.
#[derive(Debug, Clone, Default)]
pub(crate) struct Page {
    samples: Vec<Sample>,
}

impl Page {
    /// Replaces the samples by those of `text`. Values that are no numbers stay out: JSON has none for them.
    pub fn read(&mut self, text: &str) {
        let mut n = 0;
        for (key, value) in text.lines().filter_map(sample).filter(|(_, v)| v.is_finite()) {
            match self.samples.get_mut(n) {
                Some(s) if *s.key == *key => s.value = value,
                _ => {
                    // A series that is new here. What stood behind it moves on by one, if it is still there.
                    let known = self.samples[n..].iter().position(|s| *s.key == *key);
                    match known {
                        Some(gone) => _ = self.samples.drain(n..n + gone),
                        None => self.samples.insert(n, Sample { key: key.into(), value, told: f64::NAN }),
                    }
                    self.samples[n].value = value;
                }
            }
            n += 1;
        }
        self.samples.truncate(n);
    }

    #[cfg(test)]
    pub fn len(&self) -> usize {
        self.samples.len()
    }

    /// The sample with exactly this key.
    pub fn get(&self, key: &str) -> Option<f64> {
        self.samples.iter().find(|s| *s.key == *key).map(|s| s.value)
    }

    /// The first key of a series.
    pub fn key(&self, name: &str) -> Option<&str> {
        self.samples.iter().map(|s| &*s.key).find(|k| k.strip_prefix(name).is_some_and(|rest| rest.is_empty() || rest.starts_with('{')))
    }

    /// The sum of a series over all its labels; `None` if it is not there.
    pub fn sum(&self, name: &str) -> Option<f64> {
        let of = |s: &&Sample| s.key.strip_prefix(name).is_some_and(|rest| rest.is_empty() || rest.starts_with('{'));
        let mut them = self.samples.iter().filter(of).map(|s| s.value).peekable();
        them.peek()?;
        Some(them.sum())
    }

    pub fn all(&self) -> BTreeMap<String, f64> {
        self.samples.iter().map(|s| (s.key.to_string(), s.value)).collect()
    }

    /// The samples that have changed since the last call.
    pub fn changed(&mut self) -> BTreeMap<&str, f64> {
        let mut out = BTreeMap::new();
        for s in self.samples.iter_mut().filter(|s| s.value != s.told) {
            s.told = s.value;
            out.insert(&*s.key, s.value);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::Dice;

    #[test]
    fn a_line_is_a_key_and_a_value() {
        assert_eq!(sample("up 1"), Some(("up", 1.0)));
        assert_eq!(sample("a_total{b=\"c\"} 3.5e-3"), Some(("a_total{b=\"c\"}", 0.0035)));
        assert_eq!(sample("a{b=\"c\",} 2 1797926400000"), Some(("a{b=\"c\",}", 2.0)), "a time stamp");
        assert_eq!(sample("a{}\t7"), Some(("a{}", 7.0)));
        assert_eq!(sample("a_bucket{le=\"+Inf\"} +Inf"), Some(("a_bucket{le=\"+Inf\"}", f64::INFINITY)));
        assert!(sample("a NaN").unwrap().1.is_nan());
        for not in ["", "  ", "# HELP a b", "# TYPE a counter", "a", "a{b=\"c\"", "a{b=\"c\\\"} 1", "a x"] {
            assert_eq!(sample(not), None, "{not:?}");
        }
    }

    #[test]
    fn a_label_may_hold_quotes_braces_and_line_ends() {
        let line = r#"build{v="a \"b\" } c",git="x\\",note="1\n2",le="0.5"} 1"#;
        let (key, value) = sample(line).unwrap();
        assert_eq!((key, value), (&line[..line.len() - 2], 1.0));
        assert_eq!(["v", "git", "note", "le"].map(|n| label(key, n).unwrap()), ["a \"b\" } c", "x\\", "1\n2", "0.5"]);
        assert_eq!((label(key, "l"), label("bare", "v")), (None, None));
    }

    #[test]
    fn a_page_keeps_its_places_when_series_come_and_go() {
        let mut p = Page::default();
        p.read("# TYPE a counter\na 1\nb{x=\"1\"} 2\nb{x=\"2\"} 3\nc 4\nd NaN\n");
        assert_eq!((p.len(), p.sum("b"), p.sum("c"), p.sum("d"), p.get("b{x=\"2\"}")), (4, Some(5.0), Some(4.0), None, Some(3.0)));
        assert_eq!(p.changed().len(), 4);
        assert!(p.changed().is_empty());
        p.read("a 1\nnew 9\nb{x=\"1\"} 2\nc 5\n");
        assert_eq!(p.all().into_iter().collect::<Vec<_>>(), [("a".into(), 1.0), ("b{x=\"1\"}".into(), 2.0), ("c".into(), 5.0), ("new".into(), 9.0)]);
        assert_eq!(p.changed().into_iter().collect::<Vec<_>>(), [("c", 5.0), ("new", 9.0)]);
        assert_eq!((p.key("b"), p.key("ne")), (Some("b{x=\"1\"}"), None));
        p.read("");
        assert_eq!(p.len(), 0);
    }

    /// Series come, go and change places from page to page. What is known then is what the last page says, and whoever has got all the
    /// changes knows it as well.
    #[test]
    fn a_page_after_many_others_reads_like_the_first_one() {
        let mut dice = Dice(0x2545_F491_4F6C_DD1D);
        let (mut page, mut viewer) = (Page::default(), BTreeMap::new());
        for _ in 0..3_000 {
            let mut keys: Vec<u64> = (0..24).filter(|_| dice.roll(3) > 0).collect();
            for _ in 0..dice.roll(4) {
                let n = keys.len() as u64;
                if n > 0 {
                    keys.swap(dice.roll(n) as usize, dice.roll(n) as usize);
                }
            }
            let text: String = keys.iter().map(|k| format!("s{}{{x=\"{k}\"}} {}\n", k % 5, dice.roll(3))).collect();
            page.read(&text);
            let mut fresh = Page::default();
            fresh.read(&text);
            let all = |p: &Page| p.samples.iter().map(|s| (s.key.clone(), s.value)).collect::<Vec<_>>();
            assert_eq!(all(&page), all(&fresh));
            assert_eq!(page.len(), keys.len());
            viewer.extend(page.changed().into_iter().map(|(k, v)| (k.to_string(), v)));
            assert!(page.all().iter().all(|(k, v)| viewer.get(k) == Some(v)));
            let sum = |name: &str| page.all().iter().filter(|(k, _)| k.starts_with(name)).map(|(_, v)| v).sum::<f64>();
            assert_eq!(page.sum("s3").unwrap_or(0.0), sum("s3{"));
        }
    }

    /// Lines of all the characters that mean something, in any order, and labels that hold any of them.
    #[test]
    fn no_line_is_too_odd_and_no_label_is_lost() {
        const ODD: [char; 14] = ['a', '{', '}', '"', '\\', '=', ',', ' ', '\t', '\n', '1', '.', 'é', '#'];
        let mut dice = Dice(0x2545_F491_4F6C_DD1D);
        let mut any = |longest: u64| -> String {
            let n = dice.roll(longest);
            (0..n).map(|_| ODD[dice.roll(14) as usize]).collect()
        };
        for _ in 0..20_000 {
            let line = any(24);
            if let Some((key, _)) = sample(&line) {
                assert!(line.trim().starts_with(key) && !key.is_empty(), "{line:?}");
                label(key, "a");
            }
            let mut page = Page::default();
            page.read(&line);
            assert!(page.len() <= line.lines().count());

            let (a, b) = (any(9), any(9));
            let key = format!("n{{ba=\"{}\",a=\"{}\"}}", crate::export::quoted(&b), crate::export::quoted(&a));
            assert_eq!(sample(&format!("{key} 2.5 7")), Some((key.as_str(), 2.5)));
            assert_eq!((label(&key, "a"), label(&key, "ba"), label(&key, "b")), (Some(a), Some(b), None));
        }
    }

    /// The requirement: the text of a real engine, every line of it, and labels with every escape there is.
    #[test]
    fn every_line_of_the_engines_own_metrics_is_read() {
        let engine = crate::testing::engine();
        (0..3).for_each(|i| _ = engine.submit(crate::testing::request(i, 80, 20)).unwrap().collect_blocking());
        engine.telemetry().set_gauge("odd", "A label with everything.", r#"{path="C:\\\"x\" {1} # }",le="a\nb"}"#, 1.5);
        let mut text = String::new();
        engine.telemetry().render_prometheus(&mut text);
        let lines: Vec<&str> = text.lines().filter(|l| !l.is_empty() && !l.starts_with('#')).collect();
        assert!(lines.len() > 200, "{}", lines.len());
        for line in &lines {
            let (key, value) = sample(line).unwrap_or_else(|| panic!("{line}"));
            assert_eq!(format!("{key} {}", line[key.len()..].trim()), **line);
            assert_eq!(line[key.len()..].trim().parse::<f64>().unwrap(), value, "{line}");
        }
        let mut page = Page::default();
        page.read(&text);
        assert_eq!(page.len(), lines.len());
        let odd = page.key("sparkplug_odd").unwrap();
        assert_eq!((page.get(odd), label(odd, "path").unwrap(), label(odd, "le").unwrap()), (Some(1.5), "C:\\\"x\" {1} # }".into(), "a\nb".into()));
        assert_eq!(page.sum("sparkplug_requests_by_mode_total"), Some(3.0));
    }
}
