//! The text of the kernel files, for the tests that read it.

/// The text without its comments, every line where it was.
pub fn without_comments(text: &str) -> String {
    let (mut out, mut rest) = (String::new(), text);
    while let Some(at) = rest.find(['/', '"']) {
        out += &rest[..at];
        rest = &rest[at..];
        let (end, comment) = match rest.as_bytes() {
            [b'/', b'/', ..] => (rest.find('\n'), true),
            [b'/', b'*', ..] => (rest.find("*/").map(|end| end + 2), true),
            [b'"', ..] => (rest.match_indices('"').skip(1).find(|(end, _)| rest.as_bytes()[end - 1] != b'\\').map(|(end, _)| end + 1), false),
            _ => (Some(1), false),
        };
        let (token, after) = rest.split_at(end.unwrap_or(rest.len()));
        if comment {
            out.push(' ');
            out.extend(token.chars().filter(|&c| c == '\n'));
        } else {
            out += token;
        }
        rest = after;
    }
    out + rest
}

/// Where the body of the function at the start of `text` is, braces and all. None: it is only declared.
pub fn body(text: &str) -> Option<std::ops::Range<usize>> {
    let (mut parens, mut braces, mut start) = (0, 0, 0);
    for (at, c) in text.bytes().enumerate() {
        match c {
            b'(' => parens += 1,
            b')' => parens -= 1,
            b';' if parens == 0 && braces == 0 => return None,
            b'{' if parens == 0 || braces > 0 => {
                if braces == 0 {
                    start = at;
                }
                braces += 1;
            }
            b'}' if braces > 0 => {
                braces -= 1;
                if braces == 0 {
                    return Some(start..at + 1);
                }
            }
            _ => {}
        }
    }
    None
}
