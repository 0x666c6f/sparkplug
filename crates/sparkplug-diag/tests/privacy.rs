//! Nothing private is in a bundle, and everything else is there as it was.
mod common;

use std::collections::BTreeMap;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};
use std::sync::Arc;

use common::{computed_ms, meta, part, Random};
use serde_json::{json, Value};
use sparkplug_core::engine::GenerateRequest;
use sparkplug_core::picture::{Picture, PictureInput};
use sparkplug_core::telemetry::{Span, SpanKind, Telemetry};
use sparkplug_diag::{host_parts, read, write, Part, Reason, Redactor};

/// A made-up user on a made-up machine.
fn redactor() -> Redactor {
    Redactor::new().home("/home/ada").host("dgx-lab7.example.org")
}

fn clean(text: &str) -> String {
    String::from_utf8(redactor().clean(&[text.as_bytes()]).remove(0).into_owned()).unwrap()
}

#[track_caller]
fn check(cases: &[(&str, &str)]) {
    for (text, expected) in cases {
        let once = clean(text);
        assert_eq!(once, *expected, "\n  from {text}");
        assert_eq!(clean(&once), once, "\n  a second time, from {text}");
    }
}

#[test]
fn the_value_beside_the_name_of_a_secret_goes() {
    check(&[
        // Variables, alone and in a command.
        ("SPARKPLUG_API_KEY=hunter2", "SPARKPLUG_API_KEY=set"),
        ("A=1\nSPARKPLUG_API_KEY=correct horse battery\nB=2\n", "A=1\nSPARKPLUG_API_KEY=set\nB=2\n"),
        ("env HF_TOKEN=abc RUST_LOG=info sparkplug serve", "env HF_TOKEN=set RUST_LOG=info sparkplug serve"),
        ("Environment=\"DB_PASSWORD=a b\" \"PORT=1\"", "Environment=\"DB_PASSWORD=set\" \"PORT=1\""),
        ("env PGPASSWORD=a HFTOKEN=b sparkplugadminpassword=c", "env PGPASSWORD=set HFTOKEN=set sparkplugadminpassword=set"),
        // As /proc/<pid>/environ and /proc/<pid>/cmdline have them.
        ("PATH=/bin\0MY_SECRET=a b\nc\0TERM=xterm\0", "PATH=/bin\0MY_SECRET=set\0TERM=xterm\0"),
        ("sparkplug\0serve\0--api-key\0a b\0--port\x008080\0", "sparkplug\0serve\0--api-key\0set\0--port\x008080\0"),
        ("sparkplug\0--api-key=a b\0--port\x008080\0", "sparkplug\0--api-key=set\0--port\x008080\0"),
        // Flags.
        ("sparkplug serve --api-key letmein --port 8080", "sparkplug serve --api-key set --port 8080"),
        ("sparkplug serve --api-key=letmein --port 8080", "sparkplug serve --api-key=set --port 8080"),
        ("sparkplug serve --api-key 'let me in' --port 8080", "sparkplug serve --api-key 'set' --port 8080"),
        ("sparkplug serve '--api-key=let me in' --port 8080", "sparkplug serve '--api-key=set' --port 8080"),
        ("[\"serve\", \"--api-key=let me in\", \"--port\"", "[\"serve\", \"--api-key=set\", \"--port\""),
        ("[\"serve\", \"--hf-token\", \"let me in\", \"--port\"", "[\"serve\", \"--hf-token\", \"set\", \"--port\""),
        ("sparkplug serve --api-key \\\n  letmein \\\n  --port 8080", "sparkplug serve --api-key \\\n  set \\\n  --port 8080"),
        ("give it --api-key\nThe next line", "give it --api-key\nThe next line"),
        ("token=5940 of max_tokens=8192, but token=59405940", "token=5940 of max_tokens=8192, but token=set"),
        // Headers.
        ("Authorization: Bearer abc def\r\nAccept: */*\r\n", "Authorization: set\r\nAccept: */*\r\n"),
        ("curl -H \"X-API-Key: abc\" -H 'authorization: Basic YTpi' http://localhost", "curl -H \"X-API-Key: set\" -H 'authorization: set' http://localhost"),
        ("Cookie: a=b; c=d\nHost: x", "Cookie: set\nHost: x"),
        ("the header authorization=Bearer abc was refused", "the header authorization=set was refused"),
        ("serve --otlp-headers authorization=Basic  YTpi, --port 80", "serve --otlp-headers set, --port 80"),
        ("serve --auth basic --port 80, or --hf-token TOKEN or HF_TOKEN", "serve --auth set --port 80, or --hf-token TOKEN or HF_TOKEN"),
        // What a program prints of its settings.
        ("Args { api_key: Some(\"let me in\"), port: 8080 }", "Args { api_key: Some(\"set\"), port: 8080 }"),
        ("{\"authorization\": b\"Bearer abc\", \"accept\": \"*/*\"", "{\"authorization\": b\"set\", \"accept\": \"*/*\""),
        ("api_key = \"let me in\"\nport = 8080", "api_key = \"set\"\nport = 8080"),
        ("got {\\\"api_key\\\":\\\"let me in\\\",\\\"port\\\":1}", "got {\\\"api_key\\\":\\\"set\\\",\\\"port\\\":1}"),
        // In a URL.
        ("GET /v1/models?api_key=abc&limit=5 HTTP/1.1", "GET /v1/models?api_key=set&limit=5 HTTP/1.1"),
        ("GET /v1/models?authorization=Bearer abc&limit=5 HTTP/1.1", "GET /v1/models?authorization=set&limit=5 HTTP/1.1"),
        ("proxy http://ada:letmein@proxy:3128/ in use", "proxy http://set@proxy:3128/ in use"),
        // By their shape alone.
        ("the key sk-proj-0123456789abcdefABCDEF was refused", "the key set was refused"),
        ("hf_abcdefghijklmnopqrstuvwxyz0123456789", "set"),
        ("jwt eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.dozjgNryP4J3jVmNHl0w5N_XgL0n3I9P end", "jwt set end"),
        ("sent Bearer 0123abcd-ef", "sent Bearer set"),
        ("a\n-----BEGIN PRIVATE KEY-----\nMIIE\nabcd\n-----END PRIVATE KEY-----\nb", "a\n-----BEGIN PRIVATE KEY-----set-----END PRIVATE KEY-----\nb"),
    ]);
}

#[test]
fn json_is_read_as_json() {
    check(&[
        (r#"{"api_key": "let me in", "port": 8080}"#, r#"{"api_key": "set", "port": 8080}"#),
        (r#"{"apiKey":"a","XApiKey":"b","openai.api-key":"c","password":1234}"#, r#"{"apiKey":"set","XApiKey":"set","openai.api-key":"set","password":"set"}"#),
        // Whether there is one is worth to know.
        (r#"{"api_key": null, "secret": "", "token": false, "password": "none"}"#, r#"{"api_key": null, "secret": "", "token": false, "password": "none"}"#),
        (r#"{"password": 4711471147114711, "n": 4711471147114711, "m": 4711}"#, r#"{"password": "set", "n": "set", "m": 4711}"#),
        (r#"{"api_keys": ["a", "b"], "credentials": {"id": "x", "n": 5}}"#, r#"{"api_keys": ["set", "set"], "credentials": {"id": "set", "n": "set"}}"#),
        (r#"{"args": ["serve", "--api-key", "a b", "--port", "8080"]}"#, r#"{"args": ["serve", "--api-key", "set", "--port", "8080"]}"#),
        (r#"["serve", "--api-key=a b", "--port=8080"]"#, r#"["serve", "--api-key=set", "--port=8080"]"#),
        (r#"{"dbpassword": "a", "HFTOKEN": "b", "bearer": "c"}"#, r#"{"dbpassword": "set", "HFTOKEN": "set", "bearer": "set"}"#),
        (r#"[["authorization", "Bearer x"], ["accept", "*/*"]]"#, r#"[["authorization", "set"], ["accept", "*/*"]]"#),
        (
            r#"[{"name": "MY_KEY", "value": "a"}, {"name": "PORT", "value": "8080"}]"#,
            r#"[{"name": "MY_KEY", "value": "set"}, {"name": "PORT", "value": "8080"}]"#,
        ),
        // The rules for text hold in a string.
        (r#"{"cmd": "serve --api-key \"a b\" --port 1"}"#, r#"{"cmd": "serve --api-key \"set\" --port 1"}"#),
        (r#"{"env": "A=1\nTHE_TOKEN=x y\nB=2"}"#, r#"{"env": "A=1\nTHE_TOKEN=set\nB=2"}"#),
        (r#"{"p\u0061ssword": "l\u0065t"}"#, r#"{"p\u0061ssword": "set"}"#),
        // Tokens that are counted, and those of a request.
        (
            r#"{"max_tokens": 4096, "token": "abc", "tokens": [1, 2], "eos_token": "</s>"}"#,
            r#"{"max_tokens": 4096, "token": "set", "tokens": "removed", "eos_token": "</s>"}"#,
        ),
        (r#"{"messages": [{"role": "user", "content": "hi"}], "n": 1}"#, r#"{"messages": "removed", "n": 1}"#),
        (r#"{"prompt": "hi", "prompt_tokens": 5, "text": "a step was slow"}"#, r#"{"prompt": "removed", "prompt_tokens": 5, "text": "a step was slow"}"#),
        // JSON lines, and one that is broken: then it is searched as text.
        ("{\"secret\":\"a\"}\n{\"n\":1}\n", "{\"secret\":\"set\"}\n{\"n\":1}\n"),
        ("{\"secret\":\"a\"}\n{\"n\":", "{\"secret\":\"set\"}\n{\"n\":"),
        ("{\"prompt\":\"my words\",\"messages\":[{\"content\":\"mine\"}],\"n\":", "{\"prompt\":\"removed\",\"messages\":removed,\"n\":"),
        ("{\"headers\": {\"x\": \"a\"}, \"n\": 1,}", "{\"headers\": set, \"n\": 1,}"),
    ]);
    // Deeper than anybody nests, but no trouble.
    let deep = |inner: &str| format!("{}{inner}{}", "[".repeat(5000), "]".repeat(5000));
    assert_eq!(clean(&deep("{\"password\":\"abc\"}")), deep("{\"password\":\"set\"}"));
}

/// The members of an object have no order, and not everybody writes them small.
#[test]
fn a_member_that_names_the_value_may_stand_anywhere() {
    check(&[
        (r#"{"value": "a b", "name": "MY_KEY"}"#, r#"{"value": "set", "name": "MY_KEY"}"#),
        (r#"{"Name": "MY_KEY", "Value": "a b"}"#, r#"{"Name": "MY_KEY", "Value": "set"}"#),
        (r#"{"value": "a b", "of": {"x": [1, "}"]}, "header": "authorization"}"#, r#"{"value": "set", "of": {"x": [1, "}"]}, "header": "authorization"}"#),
        // Where there are two of them, one is enough.
        (r#"{"key": "MY_KEY", "name": "a", "value": "b c"}"#, r#"{"key": "MY_KEY", "name": "a", "value": "set"}"#),
        (r#"{"value": "b c", "name": "a", "key": "MY_KEY"}"#, r#"{"value": "set", "name": "a", "key": "MY_KEY"}"#),
        // An attribute of OTLP has its value one level further in.
        (r#"{"key": "MY_TOKEN", "value": {"stringValue": "a b"}}"#, r#"{"key": "MY_TOKEN", "value": {"stringValue": "set"}}"#),
        (r#"{"token": {"value": "a b", "expires": 5}, "user": {"id": "a b"}}"#, r#"{"token": {"value": "set", "expires": 5}, "user": {"id": "set"}}"#),
        // Eight digits count nothing.
        (r#"{"token": 59405940, "n": 59405940, "m": 5940}"#, r#"{"token": "set", "n": "set", "m": 5940}"#),
    ]);
    unchanged(&[
        r#"{"value": {"name": "MY_KEY"}, "name": "PORT"}"#,
        r#"{"value": "a b", "of": {"name": "MY_KEY"}}"#,
        r#"[{"value": "a b"}, {"name": "MY_KEY"}]"#,
        r#"{"value": 5, "name": "MY_TOKEN"}"#,
    ]);
}

/// What somebody wrote may hold any of the signs that end a value, and stand in a string that is in a string itself: an
/// answer of the server in a line of the log, and that in a document.
#[test]
fn a_value_ends_where_it_ends() {
    let signs = ["\"", "'", "`", "\\", "\\\"", "[", "]", "{", "}", ",", ":", " ", "\n", "\",\"n\":", "\"}]", "zebra"];
    let json = |t: &str| Value::from(t).to_string();
    let mut random = Random(45);
    for i in 0..6000 {
        let mut words = || (0..1 + random.below(6)).map(|_| signs[random.below(signs.len())]).collect::<String>();
        let (a, b) = (format!("{}zebra{}", words(), words()), format!("{}zebra{}", words(), words()));
        // As JSON and as Rust have it.
        let (mut text, mut expected) = match i % 4 {
            0 => (format!("got {{\"prompt\":{},\"n\":5}} at 6", json(&a)), r#"got {"prompt":"removed","n":5} at 6"#.to_string()),
            1 => {
                let messages = json!([{"role": "user", "content": a}, {"content": [{"text": b}]}]);
                (format!("got {{\"messages\":{messages},\"n\":5}} at 6"), r#"got {"messages":removed,"n":5} at 6"#.to_string())
            }
            2 => (format!("got Login {{ password: Some({a:?}), n: 5 }} at 6"), r#"got Login { password: Some("set"), n: 5 } at 6"#.to_string()),
            _ => (format!("got Chat {{ input: Parts([Text({a:?}), Text({b:?})]), n: 5 }} at 6"), "got Chat { input: removed, n: 5 } at 6".to_string()),
        };
        for deep in 0..4 {
            assert_eq!(clean(&text), expected, "{deep} strings deep, from {text}");
            assert_eq!(clean(&format!("{{\"said\": {}}}", json(&text))), format!("{{\"said\": {}}}", json(&expected)), "from {text}");
            (text, expected) = (format!("said {} at 7", json(&text)), format!("said {} at 7", json(&expected)));
        }
    }
    // Without an end it is the rest, and never a part of it.
    check(&[(r#"got {"messages":[{"content":"a ] b } c"#, r#"got {"messages":removed"#), (r#"got {"prompt":"a \" b"#, r#"got {"prompt":"removed"#)]);
}

/// How a program writes down what it has in memory, how a log has its fields, and what a command and a URL say.
#[test]
fn the_words_of_a_request_go_however_they_are_printed() {
    let mut request = GenerateRequest::greedy(vec![97_071, 18_793], 512);
    request.prediction = vec![40_961];
    let one_line = format!("refused {request:?}");
    assert_eq!(clean(&one_line), one_line.replace("[97071, 18793]", "removed").replace("[40961]", "removed"));
    let lines = clean(&format!("refused {request:#?}"));
    assert!(lines.contains("prompt: removed,\n    pictures: [],\n    prediction: removed,\n    max_new_tokens: 512,"), "{lines}");
    // A picture is printed without its pixels. Its size and the beginning of its digest go as well.
    let image = Arc::new(PictureInput::new(vec![0.5; 3 * 28 * 56], 56, 28).unwrap());
    request.pictures = vec![Picture { at: 3, image: image.clone() }, Picture { at: 9, image }];
    for printed in [format!("refused {request:?}"), format!("refused {request:#?}")] {
        assert!(printed.contains("56 x 28"), "{printed}");
        let text = clean(&printed);
        assert!(text.contains("pictures: removed,") && !text.contains("56 x 28") && text.contains("max_new_tokens: 512,"), "{text}");
    }

    let body = json!({"model": "m", "messages": [{"content": [{"text": "my zebra"}]}], "authorization": "Bearer zebra", "input": "zebra", "n": 5});
    assert_eq!(
        clean(&format!("refused {body:?}")),
        r#"refused Object {"authorization": set, "input": removed, "messages": removed, "model": String("m"), "n": Number(5)}"#
    );
    assert!(!clean(&format!("refused {body:#?}")).contains("zebra"));

    check(&[
        ("Message { role: User, content: Some(Text(\"a ) b\")) }", "Message { role: User, content: Some(removed) }"),
        ("Chat { input: Words { of: [\"a } b\"] }, n: 5 }", "Chat { input: removed, n: 5 }"),
        (
            "Login { user: Some(\"eve\"), email: \"eve@example.org\", token: Secret(\"a b\"), n: 5 }",
            "Login { user: Some(\"set\"), email: \"set\", token: set, n: 5 }",
        ),
        ("{'prompt': 'it\\'s', 'n': 5}", "{'prompt': 'removed', 'n': 5}"),
        ("WARN refused prompt=\"my words\" n=5", "WARN refused prompt=\"removed\" n=5"),
        ("sparkplug run --prompt='my words' --k 2", "sparkplug run --prompt='removed' --k 2"),
        ("sparkplug run --prompt=my password: a b --k 2", "sparkplug run --prompt=removed --k 2"),
        ("GET /x?prompt=my+words&user=eve%40example.org&n=5 HTTP/1.1", "GET /x?prompt=removed&user=set&n=5 HTTP/1.1"),
        // Other names for the same.
        (
            r#"{"prompt_ids": [1, 2], "generated_ids": [3], "output_text": "a b", "instructions": "a b", "refusal": "a b", "tool_calls": [{"id": "a"}]}"#,
            r#"{"prompt_ids": "removed", "generated_ids": "removed", "output_text": "removed", "instructions": "removed", "refusal": "removed", "tool_calls": "removed"}"#,
        ),
        (r#"{"prediction": {"content": [{"text": "a b"}], "accepted": 5}}"#, r#"{"prediction": {"content": "removed", "accepted": 5}}"#),
        ("token_ids: [1, 2], reasoning_text: \"a b\"", "token_ids: removed, reasoning_text: \"removed\""),
        (r#"{"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}}"#, r#"{"type": "image_url", "image_url": {"url": "removed"}}"#),
        (r#"{"image_url": "data:image/png;base64,iVBORw0KGgo=", "n": 5}"#, r#"{"image_url": "removed", "n": 5}"#),
    ]);
    // How many there are, and that there are none.
    unchanged(&[
        "energy_per_token=0.123456789 bytes_per_token: 123456789, tokens: 5, input=4, tool_calls: 3",
        r#"{"energy_per_token": 0.123456789, "bytes_per_token": 123456789, "prompt": [], "messages": [], "input": {}, "tool_calls": 3}"#,
        r#"{"tokens": {"prompt": 5, "completion": 7}, "prediction": {"accepted": 5, "rejected": 7, "of": null}}"#,
        "pictures: 3, pictures_encoded: 5, picture_turns=12, pictures: None, url: \"/v1/messages\"",
        "prompt: [], prediction: [], content: None, the prompt: a text, the user: a person, and an input (see [1])",
        "it ends with a stop token: `ignore_eos` does not go with it, invalid token: expected a string",
        "use --prompt: what to say, and fn chat(&content: &str, &user: Name)",
    ]);
}

/// What a program prints of its settings, in a line or in many, on its own or in a string, and cut off anywhere.
#[test]
fn printed_settings_do_not_tell_a_secret() {
    #[derive(Debug)]
    #[allow(dead_code)]
    struct Secret(&'static str);
    #[derive(Debug)]
    #[allow(dead_code)]
    struct Settings {
        port: u16,
        api_key: Option<&'static str>,
        hf_token: Secret,
        password: Option<Secret>,
        auth: Option<BTreeMap<&'static str, Secret>>,
        extra: BTreeMap<&'static str, &'static str>,
        user: Option<&'static str>,
        slots: usize,
    }
    let secret = r#"a zebra, "b" (zebra) {it's} [c zebra"#;
    let settings = Settings {
        port: 8080,
        api_key: Some(secret),
        hf_token: Secret(secret),
        password: Some(Secret(secret)),
        auth: Some([("basic", Secret(secret))].into()),
        extra: [("x-api-key", secret)].into(),
        user: Some(secret),
        slots: 4,
    };
    let expected = r#"Settings { port: 8080, api_key: Some("set"), hf_token: set, password: Some(set), auth: Some(set), extra: {"x-api-key": "set"}, user: Some("set"), slots: 4 }"#;
    let (line, lines) = (format!("{settings:?}"), format!("{settings:#?}"));
    assert_eq!(clean(&line), expected);
    // In lines it says the same.
    let joined = clean(&lines).split_whitespace().collect::<String>().replace(",)", ")").replace(",}", "}");
    assert_eq!(joined, expected.replace(' ', ""));
    for text in [line, lines] {
        let in_a_string = Value::from(text.as_str()).to_string();
        for text in [&text, &in_a_string, &format!("got {in_a_string}")] {
            for end in 0..=text.len() {
                let cleaned = clean(&text[..end]);
                assert!(!cleaned.contains("ze") && !cleaned.contains("bra"), "{cleaned}\n  from {}", &text[..end]);
            }
        }
    }

    // A password may look like that as well.
    check(&[
        ("password: abc(\"def", "password: set"),
        ("password: abc {horse battery} staple", "password: set"),
        ("password: Some(Abc(\"def", "password: Some(set"),
        ("found MY_TOKEN = Abc(\"def, and", "found MY_TOKEN = set"),
        // The end of the string around it, or a value that has been cut off: only what follows can tell.
        ("log \"MY_TOKEN=abc(\" end\nmore", "log \"MY_TOKEN=set\" end\nmore"),
        ("log \"MY_TOKEN=abc(\" end", "log \"MY_TOKEN=set"),
        ("log \"MY_TOKEN=abc(\" OTHER_TOKEN=\"def\"", "log \"MY_TOKEN=set\" OTHER_TOKEN=\"set\""),
        ("MY_KEY=abc {} def\nPORT=1", "MY_KEY=set\nPORT=1"),
    ]);
    // The line may end before the value begins.
    unchanged(&["log \"MY_KEY=Some(\n5"]);
}

#[test]
fn the_login_in_a_url_goes_whatever_the_password_is() {
    let long = format!("git clone https://oauth2:{}@example.org/x", "aZ09".repeat(1000));
    check(&[
        ("postgres://eve:a,b@db:5432/x", "postgres://set@db:5432/x"),
        ("postgres://eve:a#b@db/x, postgres://eve:a/b?c@db/x", "postgres://set@db/x, postgres://set@db/x"),
        // A port has one to five digits.
        ("postgres://eve:/ab@db/x, postgres://eve:123456/7@db/x", "postgres://set@db/x, postgres://set@db/x"),
        ("redis://:letmein@db:1 and http://eve@db", "redis://set@db:1 and http://set@db"),
        (&long, "git clone https://set@example.org/x"),
        ("http://a:80,http://b:81/x,http://eve:letmein@c:82,http://d", "http://a:80,http://b:81/x,http://set@c:82,http://d"),
        // Found here, it goes from other places too.
        ("amqp://eve:Zq81,vXw0@db\nopened /run/Zq81,vXw0", "amqp://set@db\nopened /run/set"),
    ]);
    unchanged(&["http://localhost:8080/x@v1, https://example.org/@scope/pkg?at=a@b, http://[::1]:80/a@b, http://a:80,http://b:81"]);
}

/// A text within a text has `\n` for the end of a line, and a URL within a URL has `%2F`. The letters of such an escape are not
/// part of what stands behind it.
#[test]
fn what_stands_behind_an_escape_is_seen() {
    check(&[
        // What is known by its looks.
        (r"said x\nsk-proj-0123456789abcdefABCDEF end", r"said x\nset end"),
        (r"x\thf_abcdefghijklmnopqrstuvwxyz0123456789, x\\nBearer 0123abcd-ef", r"x\tset, x\\nBearer set"),
        ("?to=a%3Dsk-proj-0123456789abcdefABCDEF&n=5", "?to=a%3Dset&n=5"),
        (r"x\ndgx-lab7 is up, http%3A%2F%2Fdgx-lab7%3A80, \u0026dgx-lab7.example.org\u0026", r"x\nhost is up, http%3A%2F%2Fhost%3A80, \u0026host\u0026"),
        // What has a name. In a string a line ends where that says so, however deep it is.
        (r"x\nMY_KEY=let me in\nB=2", r"x\nMY_KEY=set\nB=2"),
        (r"x\\nMY_KEY=let me in\\nB=2", r"x\\nMY_KEY=set\\nB=2"),
        (r"x\nMY_KEY=let \\n me in\nB=2", r"x\nMY_KEY=set\nB=2"),
        ("x\\nMY_KEY=let me in\nB=2", "x\\nMY_KEY=set\nB=2"),
        (r#"{"said": "x\\nMY_KEY=let me in\\nB=2"}"#, r#"{"said": "x\\nMY_KEY=set\\nB=2"}"#),
        (r"x\r\nauthorization: Bearer let me in\r\nAccept: b", r"x\r\nauthorization: set\r\nAccept: b"),
        (r"x\nhf_token: let me in\nn: 5", r"x\nhf_token: set\nn: 5"),
        (r"x\n--api-key letmein --port 80", r"x\n--api-key set --port 80"),
        (r"/x?a=1\u0026auth=letmein", r"/x?a=1\u0026auth=set"),
        // Quotes that are escapes do not say where they end.
        (r"got \u0022MY_KEY=let me 2 in\u0022, b", r"got \u0022MY_KEY=set"),
        // The separator and the end of the value are written in the same way.
        ("/x?to=http%3A%2F%2Fy%3Fapi_key%3Dletmein%26b%3D1&c=2", "/x?to=http%3A%2F%2Fy%3Fapi_key%3Dset%26b%3D1&c=2"),
        ("/x?env=A%3D1%0AMY_KEY=let%20me%20in&b=2", "/x?env=A%3D1%0AMY_KEY=set&b=2"),
        (r"redis:\/\/user:letmein@db\/x", r"redis:\/\/set@db\/x"),
        ("/x?to=http%3A%2F%2Fuser%3Aletmein%40db%2Fx%40v1&n=5", "/x?to=http%3A%2F%2Fset%40db%2Fx%40v1&n=5"),
        ("/x?to=postgres%3a%2f%2fuser%3aa%26b%252Fc%40db%3a5432&at=a@b", "/x?to=postgres%3a%2f%2fset%40db%3a5432&at=a@b"),
        ("/x?to=redis:%2F%2F:letmein@db%2Fx", "/x?to=redis:%2F%2Fset@db%2Fx"),
        // These are no escapes, or none that change what the name says.
        (r"C:\new\token=letmein, \x\nice_token=letmein", r"C:\new\token=set, \x\nice_token=set"),
    ]);
    unchanged(&[
        r"\token=5, C:\new\tokens=7",
        r"\nMY_KEY=\nB=2, a\u0026dgx-lab70\ndgx-lab70",
        "100%25 %3D %3d5 a%3Db ?q=token%3D HTTP/1.1",
        "/x?to=http%3A%2F%2Flocalhost%3A8080%2Fx%40v1&at=a%40b, ?q=at%20http%3A%2F%2Fdb%20or%20a%40b, http%3A%2F%2F%40, http%3A%2F%2F",
    ]);
}

/// Of the caller, in a URL in all the ways that there are to write one, in a form, and in a string in a string.
#[test]
fn a_known_secret_goes_however_it_is_written() {
    let signs: Vec<char> = "aZ0/+= \"\\&?#%é-_.~:@'\n".chars().collect();
    let in_json = |t: &str| Value::from(t).to_string().trim_matches('"').to_string();
    let mut random = Random(47);
    for _ in 0..4000 {
        let some: String = (0..4 + random.below(12)).map(|_| signs[random.below(signs.len())]).collect();
        let key = format!("Q7{some}X9");
        let in_url = |stays: &str, blank: &str| {
            let of = |b: u8| match b {
                b' ' => blank.to_string(),
                b if b.is_ascii_alphanumeric() || stays.as_bytes().contains(&b) => char::from(b).to_string(),
                b => format!("%{b:02X}"),
            };
            key.bytes().map(of).collect::<String>()
        };
        let json = in_json(&key);
        let forms = [
            key.clone(),
            in_url("-_.~", "%20"),
            in_url("-_.~", "%20").replace("%2F", "%2f").replace("%3D", "%3d"),
            in_url("-_.~/", "%20"),
            in_url("-_.~:/?#@&=+'", "%20"),
            in_url("-_.", "+"),
            json.replace('/', "\\/"),
            json.replace('é', "\\u00e9"),
            in_json(&json),
            in_json(&in_json(&json)),
            json,
            format!("{key:?}").trim_matches('"').to_string(),
        ];
        let r = Redactor::new().secret(&key);
        for form in forms {
            let clean = r.clean(&[format!("GET /x/{form}/y").as_bytes()]).remove(0).into_owned();
            assert_eq!(String::from_utf8(clean).unwrap(), "GET /x/set/y", "{key:?} as {form}");
        }
    }
}

/// Where a value stands beside its name, it is written in one way, and in the other parts in another.
#[test]
fn a_value_goes_from_the_other_parts_in_every_spelling() {
    for (beside_its_name, elsewhere, expected) in [
        (r#"{\"cmd\":\"serve --api-key Zq81vXw0\",\"n\":5}"#, "opened /run/Zq81vXw0/x", "opened /run/set/x"),
        (r"serve --api-key Zq81vXw0\n--port 80", "opened /run/Zq81vXw0/x", "opened /run/set/x"),
        (r"x\nMY_KEY=Zq81vXw0\ny", "opened /run/Zq81vXw0/x", "opened /run/set/x"),
        (r#"{"api_key":"Zq81\/vXw0", "#, "opened /run/Zq81/vXw0/x", "opened /run/set/x"),
        ("GET /x?api_key=Zq81%2FvXw0%2B HTTP/1.1", "opened /run/Zq81/vXw0+/x", "opened /run/set/x"),
        ("GET /x?authorization=Bearer%20Zq81vXw0&n=5 HTTP/1.1", "opened /run/Zq81vXw0/x", "opened /run/set/x"),
        ("MY_KEY=Zq81/vXw0+", r"GET \/x?q=Zq81%2fvXw0%2B&n=5, or Zq81\/vXw0+", r"GET \/x?q=set&n=5, or set"),
        (r#"{"api_key": "Zq81\"vXw0"}"#, r#"got \"Zq81\\\"vXw0\" and "Zq81\u0022vXw0""#, r#"got \"set\" and "set""#),
    ] {
        for parts in [[beside_its_name, elsewhere], [elsewhere, beside_its_name]] {
            let clean = redactor().clean(&parts.map(str::as_bytes)).into_iter().map(|c| String::from_utf8(c.into_owned()).unwrap()).collect::<Vec<_>>();
            assert!(clean.iter().any(|c| c == expected), "{clean:?} from {parts:?}");
            assert!(!clean.iter().any(|c| c.contains("Zq81") || c.contains("vXw0")), "{clean:?} from {parts:?}");
        }
    }
}

/// Not only `=` and `:` stand between a name and its value.
#[test]
fn a_setting_is_one_in_every_notation() {
    check(&[
        ("password => \"let me in\", n => 5", "password => \"set\", n => 5"),
        ("HF_TOKEN := letmein", "HF_TOKEN := set"),
        ("password == \"let me in\" or password === 'let me in'", "password == \"set\" or password === 'set'"),
        // YAML, and what a program prints of its settings without quotes.
        ("HF_TOKEN: let me in\nPORT: 80", "HF_TOKEN: set\nPORT: 80"),
        ("env:\n  hf_token: let me in\n  port: 80", "env:\n  hf_token: set\n  port: 80"),
        ("- X_TOKEN: let me in\n- port: 80", "- X_TOKEN: set\n- port: 80"),
        ("got { hf_token: letmein, port: 80 }, TOKEN: letmein", "got { hf_token: set, port: 80 }, TOKEN: set"),
        // A shell takes a blank behind a backslash as part of the word.
        (r"env HF_TOKEN=let\ me\ in serve --port 80", r"env HF_TOKEN=set serve --port 80"),
        (r"serve --hf-token let\ me\ in --port 80", r"serve --hf-token set --port 80"),
        // Names that say it in one word.
        ("env TS_AUTHKEY=letmein MASTERKEY=letmein", "env TS_AUTHKEY=set MASTERKEY=set"),
        (r#"{"creds": "let me in", "hostname": "node-7", "nodename": "collector"}"#, r#"{"creds": "set", "hostname": "host", "nodename": "host"}"#),
    ]);
    unchanged(&[
        "first_token: 12 ms, image_token: 5 of 7, prefill_pass: 3, invalid token: expected a string",
        "tokens == 5, max_tokens := 5, eos_token => \"</s>\", Token: none, password => null",
        "first_token: 12 ms\n  image_token: 5 of 7\n- draft_token: 0.5 per step\n",
    ]);
}

/// Of another user the name goes, and of this one the whole.
#[test]
fn a_home_is_seen_however_its_slashes_are_written() {
    let home = ["", "home", "somebody"].join("/");
    for slash in ["/", "%2F", "%2f", r"\/", r"\\\/", r"\u002f"] {
        let path = |names: [&str; 3]| names.map(|n| format!("{slash}{n}")).concat();
        let clean = |text: String| String::from_utf8(Redactor::new().home(&home).clean(&[text.as_bytes()]).remove(0).into_owned()).unwrap();
        for around in [("", ""), ("in ", "."), ("?file=", "&n=5"), ("\\n", "\\n"), ("x\"", "\", 5")] {
            let of = |inner: &str| format!("{}{inner}{}", around.0, around.1);
            assert_eq!(clean(of(&path(["home", "somebody", "x"]))), of(&format!("~{slash}x")), "{slash}");
            assert_eq!(clean(of(&path(["home", "somebody", ""]))), of(&format!("~{slash}")), "{slash}");
            for (above, other) in [("home", "user"), ("home", "somebody2"), ("home", "somebody.old"), ("Users", "somebody-2"), ("media", "user")] {
                assert_eq!(clean(of(&path([above, other, "x"]))), of(&path([above, "*", "x"])), "{slash}");
            }
        }
    }
    // The name goes from other places as well.
    let r = Redactor::new().home(&home);
    let clean = |text: &str| String::from_utf8(r.clean(&[text.as_bytes()]).remove(0).into_owned()).unwrap();
    assert_eq!(clean(r"x\nsomebody is in %2Fdata%2Fsomebody%2Fx, not \u0026somebody2"), r"x\n* is in %2Fdata%2F*%2Fx, not \u0026somebody2");
    // Without the name of anybody.
    unchanged(&["/home/ /home %2Fhome%2F \\/home\\/ /homes/x /media"]);
}

/// Their beginnings are put together with the rest here, so that nobody takes this file for a leak.
#[test]
fn the_keys_of_other_services_are_known_by_their_shape() {
    for begins in ["gsk_", "xai-", "pplx-", "r8_", "dckr_pat_", "xapp-", "ASIA", "AKIA", "ghp_", "nvapi-"] {
        let key = format!("{begins}{}", "0A1B2C3D4E5F6G7H8J9K");
        check(&[(&format!("the key {key} was refused"), "the key set was refused"), (&format!("[\"{key}\"]"), "[\"set\"]")]);
        unchanged(&[&format!("the key {begins}... was refused, x{key}")]);
    }
    // A web token that is encrypted has five parts, and the second one may be empty.
    let (head, part) = ("eyJhbGciOiJIUzI1NiJ9", "0A1B2C3D4E5F-6G7H8J9K_");
    check(&[
        (&format!("sent {head}..{part}.{part}{part}.{part} to it"), "sent set to it"),
        (&format!("sent {head}.{part}.{part}.{part}.{part}, twice"), "sent set, twice"),
        (&format!("It is {head}.{part}. Or a_{head}.{part}.{part}."), "It is set. Or a_set."),
        // Of two in one word the second one is whole.
        (&format!("{head}-{head}.{part}.{part}"), &format!("{head}-set")),
    ]);
    unchanged(&[&format!("{head}.json, {head}..., {head}.a.b.c.d, eyJ.{part}, x{head}.{part}")]);
}

#[test]
fn directories_and_names_of_people_and_machines_go() {
    check(&[
        ("/home/ada/models/x.splug", "~/models/x.splug"),
        ("in /home/ada.", "in ~."),
        ("/home/ada", "~"),
        ("/home/adam/x /home/ada.old/x /Users/ada/x", "/home/*/x /home/*/x /Users/*/x"),
        (r#"{"path": "\/home\/ada\/x", "of": "/home/eve"}"#, r#"{"path": "~/x", "of": "/home/*"}"#),
        ("file=%2Fhome%2Fada%2Fx", "file=~%2Fx"),
        ("/data/ada/models of ada, not adaptive or ada_x", "/data/*/models of *, not adaptive or ada_x"),
        ("USER=ada\nLOGNAME=ada\nPWD=/tmp\n", "USER=set\nLOGNAME=set\nPWD=/tmp\n"),
        ("http://dgx-lab7:8080 on DGX-LAB7.example.org.", "http://host:8080 on host."),
        ("bundle_dgx-lab7_1 and dgx-lab70", "bundle_host_1 and dgx-lab70"),
        (r#"{"node": "dgx-lab7", "at dgx-lab7": 1}"#, r#"{"node": "host", "at host": 1}"#),
    ]);
    // A short one that the caller knows, wherever it stands apart.
    let known = |text: &str| String::from_utf8(Redactor::new().secret("hunter2").clean(&[text.as_bytes()]).remove(0).into_owned()).unwrap();
    assert_eq!(
        known(r#"{"by_key": {"hunter2": 5, "a": "log_hunter2.txt"}, "b": "xhunter21"}"#),
        r#"{"by_key": {"set": 5, "a": "log_set.txt"}, "b": "xhunter21"}"#
    );
    // As a URL has it, in either way to write it.
    check(&[("A_KEY=one Two/3\nGET /x?q=one%20Two%2F3&r=one%20Two%2f3", "A_KEY=set\nGET /x?q=set&r=set")]);
    // A secret with a space in it, once found, goes as a whole from where only its first word is seen.
    check(&[("A_KEY=one Two3\nand then A_KEY=one Two3, or --a-key one Two3", "A_KEY=set\nand then A_KEY=set, or --a-key set")]);
    // Names that are words as well.
    let on = |host: &str, text: &str| String::from_utf8(Redactor::new().host(host).clean(&[text.as_bytes()]).remove(0).into_owned()).unwrap();
    assert_eq!(on("memory", r#"{"memory": {"total": 1}, "on": "memory"}"#), r#"{"memory": {"total": 1}, "on": "host"}"#);
    assert_eq!(on("spark", "sparkplug_up 1\nspark_x 1\nSpark"), "sparkplug_up 1\nspark_x 1\nhost");
    assert_eq!(on("localhost", "http://localhost:8080"), "http://localhost:8080");
    assert_eq!(on("a", "a step"), "a step");
    assert_eq!(on("4096", "4096 tokens at 4096.example.org"), "4096 tokens at 4096.example.org");
    // A container is called by twelve digits, of which none needs to be a letter.
    assert_eq!(on("204811072519", "4096 tokens at 204811072519:80, not 2048110725190"), "4096 tokens at host:80, not 2048110725190");
    // Of a machine that nobody has given a name.
    assert_eq!(on("(none)", "stop: (none)"), "stop: (none)");
    let of_a_service = Redactor::new().home("/");
    assert_eq!(&*of_a_service.clean(&[b"/etc/x"])[0], b"/etc/x");
}

/// What has to stay as it is.
#[track_caller]
fn unchanged(texts: &[&str]) {
    for text in texts {
        assert_eq!(clean(text), *text);
    }
}

#[test]
fn ip_addresses_go_wherever_they_stand() {
    check(&[
        // What a server was told, and what it says of it.
        ("sparkplug serve --host 192.168.1.5 --port 80", "sparkplug serve --host address --port 80"),
        ("sparkplug serve --host=fd12:3456::5 --port 80", "sparkplug serve --host=address --port 80"),
        ("SPARKPLUG_HOST=192.168.1.5 sparkplug serve", "SPARKPLUG_HOST=address sparkplug serve"),
        ("serve\0--host\x00192.168.1.5\0--port\x0080\0", "serve\0--host\0address\0--port\x0080\0"),
        (r#"{"host": "192.168.1.5", "port": 8080}"#, r#"{"host": "address", "port": 8080}"#),
        (r#"{"host": "fd12:3456::5", "of": ["10.0.0.5", "[fe80::1]:80"]}"#, r#"{"host": "address", "of": ["address", "[address]:80"]}"#),
        (r#"["serve", "--host", "192.168.1.5"]"#, r#"["serve", "--host", "address"]"#),
        ("192.168.1.5:8080 is free", "address:8080 is free"),
        ("[fd12:3456::5]:8080: Cannot assign requested address (os error 99)", "[address]:8080: Cannot assign requested address (os error 99)"),
        // Others that it speaks to.
        ("rank 1 at 10.0.0.2:51234: Connection reset by peer", "rank 1 at address:51234: Connection reset by peer"),
        ("rank 1 at [fe80::2%3]:51234, timed out", "rank 1 at [address]:51234, timed out"),
        ("--otlp-endpoint http://10.0.0.9:4318/v1/traces", "--otlp-endpoint http://address:4318/v1/traces"),
        ("GET http://ada:letmein@[2001:db8::9]/x HTTP/1.1", "GET http://set@[address]/x HTTP/1.1"),
        ("?to=http%3A%2F%2F10.0.0.9%3A4318", "?to=http%3A%2F%2Faddress%3A4318"),
        (r#"{"by_peer": {"10.0.0.9": 3}, "said": "a\n10.0.0.9"}"#, r#"{"by_peer": {"address": 3}, "said": "a\naddress"}"#),
        ("sparkplug_x{peer=\"10.0.0.9:80\"} 1.5", "sparkplug_x{peer=\"address:80\"} 1.5"),
        // The unit of a connection has both ends in its name.
        ("0::/system.slice/sshd@1-10.0.0.5:22-10.0.0.9:51234.service", "0::/system.slice/sshd@1-address:22-address:51234.service"),
        ("0::/system.slice/sshd@1-fe80::5:22-fe80::9:51234.service", "0::/system.slice/sshd@1-address-address:51234.service"),
        // In a sentence, and with a network, a range or an interface behind it.
        ("It is 10.0.0.5. Or 10.0.0.6, (10.0.0.7) or 2001:db8::1.", "It is address. Or address, (address) or address."),
        ("10.0.0.0/8 fd00::/8 10.0.0.1-10.0.0.9", "address/8 address/8 address-address"),
        ("fe80::1%enx001122334455 is up, fe80::1% is not", "address is up, address% is not"),
        // In every way to write one of version 6.
        ("2001:0db8:85a3:0000:0000:8a2e:0370:7334 2001:DB8::A 1:2:3:4:5:6:7:8", "address address address"),
        ("::ffff:10.0.0.5 ::FFFF:a00:5 64:ff9b::10.0.0.5 fddd::a", "address address address address"),
        // What is known may be the beginning of one, or go on behind it.
        ("[ada:0::5]:80 of ada", "[address]:80 of *"),
        ("A_KEY=10.0.0.5/Zq81\nopened /run/10.0.0.5/Zq81/x", "A_KEY=set\nopened /run/address/x"),
        // JSON that is cut off, and a text within a text.
        ("{\"host\": \"10.0.0.5\", \"said\": \"one\\n10.0.0.6\", \"n\":", "{\"host\": \"address\", \"said\": \"one\\naddress\", \"n\":"),
    ]);
}

#[test]
fn what_only_looks_like_an_ip_address_stays() {
    unchanged(&[
        // Every machine has these. They say whether others can reach a server.
        "listening on 127.0.0.1:8080 or 127.0.1.1, [::1]:8080, ::1, 0.0.0.0:8080, [::]:8080, :::8080 and ::ffff:127.0.0.1",
        "--host must be an address of this machine: 127.0.0.1, or 0.0.0.0 for all of them",
        r#"{"host": "0.0.0.0", "of": "::", "otlp_endpoint": "http://[::1]:4318"}"#,
        // Versions.
        "sparkplug 0.1.0, CUDA 13.0.88, V13.0.88, driver 580.95.05 and 580.196.07, 1.10.100-rc.1, 24.04.1, 0.7.0.0",
        "/usr/lib/libcublas.so.13.0.2.14, v1.2.3.4, 0ubuntu0.22.10.1, 1.2.3.4rc1, 1.3.6.1.4.1.8072, 1.2.3.256, 1.2.3.04",
        "7.0.0-1027-nvidia",
        "5.15.167.4-microsoft-standard-WSL2\n",
        // Times and numbers.
        "2026-12-22T08:45:00.123Z 20261222T084500.123Z 2026-12-22 08:45:00,123 08:45 12:34:56:78 1797926400.123 16:9 1.5e-3 -0.25",
        // Places in a source, paths of Rust, and what the kernel says of a group.
        "crates/sparkplug-core/src/engine/mod.rs:31:5: core::fmt, f32::add, a::b, <f32 as Add>::add, ::add, foo::dead::beef",
        "0::/user.slice/user-1000.slice/session-3.scope\n12:cpu,cpuacct:/\n",
        // Names of other things.
        "7d8a4c1e-0d4f-4e0a-9b43-5d2c8f3f6a11 4bf92f3577b34da6a3ce929d0e0e4736 00:11:22:aa:bb:cc sha256:abcdef0123 fe80 cafe:",
        r#"{"at": 5.5, "abc": [1.5, 2], "crc32": "0a1b2c3d", "a.b.c.d": "1.2.3"}"#,
    ]);
}

/// Any address in any form that a program gives it, in any surrounding; and any version, date and time as it was.
#[test]
fn every_ip_address_goes_and_no_version_or_time() {
    let is_name = |n: &str| !n.contains(':') && !n.starts_with(|c: char| c.is_ascii_digit());
    let mut random = Random(43);
    let around = [("", ""), ("at ", " it"), ("[", "]:443"), ("(", ")."), ("peer=\"", "\""), ("http://[", "]/x"), ("a/", "/24"), ("x-", ","), ("x: ", "\n")];
    for i in 0..20_000 {
        let (before, after) = around[i % around.len()];
        let bits = [random.next(), random.next()];
        // Most of the numbers in an address are zero, as in those that people choose.
        let some: Vec<u16> = (0..8).map(|n| if bits[1] >> n & 1 == 0 { 0 } else { random.next() as u16 }).collect();
        let v4 = Ipv4Addr::from(bits[0] as u32);
        let v6 = Ipv6Addr::from(<[u16; 8]>::try_from(some).unwrap());
        let full = v6.segments().map(|n| format!("{n:04x}")).join(":");
        for (text, ip) in [
            (v4.to_string(), IpAddr::V4(v4)),
            (v6.to_string(), IpAddr::V6(v6)),
            (v6.to_string().to_uppercase(), IpAddr::V6(v6)),
            (full, IpAddr::V6(v6)),
            (v4.to_ipv6_mapped().to_string(), IpAddr::V4(v4)),
        ] {
            let stays = match ip.to_canonical() {
                IpAddr::V4(v4) => matches!(v4.octets()[0], 0 | 127),
                // `f32::add` is a path of Rust, and an address that nobody has.
                IpAddr::V6(v6) => v6.is_loopback() || v6.is_unspecified() || v6.segments()[0] < 0x1000 && text.split("::").all(is_name),
            };
            let expected = if stays { text.as_str() } else { "address" };
            assert_eq!(clean(&format!("{before}{text}{after}")), format!("{before}{expected}{after}"), "{before}{text}{after}");
        }
        let [a, b, c, d] = [0, 12, 24, 36].map(|bit| bits[0] >> bit & 0xfff);
        let version = format!("{before}{}.{}.{}{after}", a % 700, b % 300, c % 200);
        assert_eq!(clean(&version), version);
        let time = format!("{before}20{:02}-{:02}-{:02}T{:02}:{:02}:{:02}.{:03}Z{after}", a % 100, 1 + b % 12, 1 + c % 28, d % 24, a % 60, b % 60, c % 1000);
        assert_eq!(clean(&time), time);
    }
}

/// Under which name others reach a server. The machine may have another one for itself.
#[test]
fn the_name_that_a_server_was_given_goes() {
    check(&[
        (r#"{"host": "llm.corp.example.com", "port": 8080}"#, r#"{"host": "host", "port": 8080}"#),
        (r#"{"host": "einstein", "of": {"host": ["einstein:80", "10.0.0.5.nip.io"]}}"#, r#"{"host": "host", "of": {"host": ["host", "host"]}}"#),
        (r#"["serve", "--host", "einstein", "--port", "80"]"#, r#"["serve", "--host", "host", "--port", "80"]"#),
        (r#"{"name": "SPARKPLUG_HOST", "value": "einstein"}"#, r#"{"name": "SPARKPLUG_HOST", "value": "host"}"#),
        ("sparkplug serve --host llm.corp --port 80", "sparkplug serve --host host --port 80"),
        ("sparkplug serve --host 'einstein' --port 80", "sparkplug serve --host 'host' --port 80"),
        ("sparkplug serve --host=einstein, --port 80", "sparkplug serve --host=host, --port 80"),
        ("serve\0--host\0einstein\0--port\x0080\0", "serve\0--host\0host\0--port\x0080\0"),
        ("SPARKPLUG_HOST=einstein sparkplug serve", "SPARKPLUG_HOST=host sparkplug serve"),
        ("A=1\nSPARKPLUG_HOST=einstein\nB=2", "A=1\nSPARKPLUG_HOST=host\nB=2"),
        ("Endpoint { host: \"collector.corp\", port: 4318 }", "Endpoint { host: \"host\", port: 4318 }"),
        // The doctor names it in a sentence, where nothing says what it is.
        (
            r#"{"detail": "llm-7.corp:8080 is free", "data": {"host": "llm-7.corp", "port": 8080}}"#,
            r#"{"detail": "host:8080 is free", "data": {"host": "host", "port": 8080}}"#,
        ),
    ]);
    unchanged(&[
        r#"{"host": "localhost", "of": {"host": ["LOCALHOST:8080", "spark.localhost", "[::1]:80", "", "none", "*"]}, "n": {"host": null}}"#,
        "--host localhost --port 80, --host needs a value, --host ADDR, --host <ADDR>, --host",
        "--host must be an address",
        "--host-drafter hybrid --host-drafts 4",
        "the host: a machine",
        r#"{"host": {"cpus": 20}, "place": "host", "host_anon": "a", "id": "host_anon"}"#,
        "sparkplug_weights_bytes{residency=\"host\"} 4096",
    ]);
    // It goes from every part, whatever their order.
    let parts = [&br#"{"detail": "llm-7.corp:8080 and 10.0.0.5"}"#[..], br#"{"host": "llm-7.corp"}"#];
    let expected = [&br#"{"detail": "host:8080 and address"}"#[..], br#"{"host": "host"}"#];
    assert_eq!(redactor().clean(&parts), expected);
    assert_eq!(redactor().clean(&[parts[1], parts[0]]), [expected[1], expected[0]]);
}

/// A span of every kind with large numbers in it, and the line in which a later recorder names the trace of the caller.
fn a_trace() -> Part {
    let tel = Telemetry::default();
    for kind in [SpanKind::QueueWait, SpanKind::Restore, SpanKind::PrefillChunk, SpanKind::FirstToken, SpanKind::DecodeStep, SpanKind::BatchStep] {
        let (start_us, args) = (98_765_432_109, [262_144, u64::MAX, 4096, 1]);
        tel.ring.push(&Span { kind, mode: 1, slot: 3, request: 12_345_678, start_us, dur_us: 18_421, args });
    }
    let mut trace = sparkplug_diag::trace(&tel, &[("runtime_profile", "balanced")]);
    let parent = r#"{"type":"trace_parent","t_us":5,"request":7,"trace_id":"4bf92f3577b34da6a3ce929d0e0e4736","span_id":"00f067aa0ba902b7","sampled":true}"#;
    trace.bytes.extend(format!("{parent}\n").bytes());
    assert_eq!(trace.bytes.iter().filter(|b| **b == b'\n').count(), 9);
    trace
}

/// Everything a server puts into a bundle, on a machine with nothing private in it.
fn honest_parts() -> Vec<Part> {
    let mut metrics = String::new();
    Telemetry::default().render_prometheus(&mut metrics);
    assert!(metrics.lines().count() > 100);
    let config = r#"{"api_key": null, "host": "127.0.0.1", "port": 8080, "max_new_tokens": 4096, "token_watch": "on", "model": "/srv/models/x.splug",
        "otlp_endpoint": "http://[::1]:4318", "of_all": "0.0.0.0"}"#;
    let mut parts = host_parts();
    // A kernel may be without pressure, and a container without a group. The others are always there.
    for path in ["host/meminfo", "host/status", "host/limits", "host/kernel"] {
        assert!(parts.iter().any(|p| p.path == path && !p.bytes.is_empty()), "{path}");
    }
    parts.extend([
        part("doctor.json", include_str!("data/doctor.json")),
        part("snapshot.json", include_str!("data/snapshot.json")),
        part("history.json", r#"{"schema": 1, "res_s": 1, "end_unix_ms": 1797926400000, "columns": {"itl_p50_us": [null, 18200]}}"#),
        part("metrics.prom", metrics),
        part("config.json", config),
        a_trace(),
        sparkplug_diag::fault("K05: the device does not answer", &Telemetry::default()),
    ]);
    parts
}

#[test]
fn what_is_not_private_stays_byte_for_byte() {
    let parts = honest_parts();
    let bytes: Vec<&[u8]> = parts.iter().map(|p| p.bytes.as_slice()).collect();
    for (p, clean) in parts.iter().zip(redactor().clean(&bytes)) {
        assert!(clean == p.bytes, "{}:\n{}", p.path, String::from_utf8_lossy(&clean));
    }
}

/// In every part: secrets of its own as a flag, as a variable, in a header and in a path; others that are beside their name
/// in one part and only in a path in the next; one that the caller knows; the home directory and the host; addresses, and
/// the name that the server was given, which one part names as such.
#[test]
fn a_secret_is_nowhere_in_the_file() {
    const FLAG: &str = "flag-Zq81vXw0";
    const VARIABLE: &str = "variable Zq82/vXw0";
    const HEADER: &str = "header+Zq83\"vXw0";
    const KNOWN: &str = "kn0wn";
    const V4: &str = "203.0.113.77";
    const V6: &str = "2001:db8:77::5";
    const GIVEN: &str = "llm-77.corp";
    let line = |i: usize| match i % 3 {
        0 => format!("sparkplug serve --api-key {FLAG} --port 80\nopened /run/{HEADER}/log and /srv/{KNOWN}/x\n"),
        1 => format!("SPARKPLUG_API_KEY={VARIABLE}\nGET /{FLAG}/x?q=variable%20Zq82%2FvXw0 of {KNOWN}\n"),
        _ => format!("X-Api-Key: {HEADER}\nfile:///tmp/{VARIABLE}/y, {FLAG}{FLAG}\n"),
    };
    let mut parts = honest_parts();
    for (i, p) in parts.iter_mut().enumerate() {
        let own =
            format!("sparkplug --api-key own{i}a-Zq9x --port 80\nMY_TOKEN=own{i}b-Zq9x\nAuthorization: Bearer own{i}c-Zq9x\n/srv/own{i}c-Zq9x/own{i}a-Zq9x\n");
        let reached = format!("{V4}:80, [{V6}]:80 and {GIVEN}:80\n{}", if i == 3 { format!("SPARKPLUG_HOST={GIVEN}\n") } else { String::new() });
        let planted = format!("{}{own}{reached}ada@dgx-lab7:/home/ada/{KNOWN}\n", line(i));
        if p.path.ends_with(".json") {
            // As a member of the document, so that it is still JSON.
            let text = String::from_utf8(p.bytes.clone()).unwrap();
            let member = format!("{{\"planted\": {}, \"of dgx-lab7\": 1, ", serde_json::Value::from(planted.as_str()));
            p.bytes = text.replacen('{', &member, 1).into_bytes();
            serde_json::from_slice::<serde_json::Value>(&p.bytes).unwrap();
        } else {
            p.bytes.extend(planted.as_bytes());
        }
    }
    let message = format!("cannot open /home/ada/{HEADER} on dgx-lab7: {}rank 1 at {V4}:51234", line(1));
    let mut out = vec![];
    write(&parts, &meta(Reason::Fault { message }), &redactor().secret(KNOWN), &mut out).unwrap();

    let found = |what: &str| out.windows(what.len()).any(|w| w.eq_ignore_ascii_case(what.as_bytes()));
    for what in ["Zq81", "Zq82", "Zq83", "Zq9x", "vXw0", KNOWN, "dgx-lab7", "/home/ada", "ada@", V4, V6, GIVEN] {
        assert!(!found(what), "{what} is in the file");
    }
    // The rest is there, and the documents can still be read.
    let bundle = read(&out[..]).unwrap();
    assert_eq!(bundle.parts().count(), parts.len());
    for (path, bytes) in bundle.parts().filter(|(path, _)| path.ends_with(".json")) {
        let v: serde_json::Value = serde_json::from_slice(bytes).unwrap_or_else(|e| panic!("{path}: {e}"));
        let planted = v["planted"].as_str().unwrap();
        assert!(planted.contains("host:~/set") && planted.contains("address:80, [address]:80 and host:80"), "{path}: {planted}");
    }
    let Reason::Fault { message } = &bundle.manifest.reason else { panic!() };
    assert!(message.starts_with("cannot open ~/set on host: SPARKPLUG_API_KEY=set\n") && message.ends_with("rank 1 at address:51234"), "{message}");
}

#[test]
fn a_text_of_any_kind_is_taken() {
    let words: Vec<&[u8]> = [
        "\"",
        "'",
        "\\",
        "\\\"",
        "{",
        "}",
        "[",
        "]",
        ":",
        "=",
        ",",
        " ",
        "\n",
        "\0",
        "--api-key",
        "api_key",
        "API_KEY",
        "Authorization",
        "Bearer ",
        "sk-",
        "://",
        "@",
        "/home/",
        "/home/ada",
        "dgx-lab7",
        ".",
        "..",
        "-----BEGIN PRIVATE KEY-----",
        "-----END ",
        "eyJhbGciOiJI",
        "Some(",
        "Some(\n",
        "\"API_KEY=",
        "Array [",
        "Text(",
        "messages",
        "\"name\"",
        "b\"",
        "null",
        "1e5",
        "\\u00",
        "é",
        "prompt",
        "\"value\"",
        "?token=",
        "&",
        "K3YK3YK3Y",
        "10.0.0.5",
        "fe80::1",
        "::",
        "%2F",
        "%eth0",
        "--host",
        "\"host\"",
        "llm-7.corp",
        "%3D",
        "%26",
        "\\n",
        "\\u0022",
        "\\/",
        "=>",
        ":=",
        "- x_token: ",
        "eyJhbGciOiJI_",
        "%",
        "+",
    ]
    .iter()
    .map(|w| w.as_bytes())
    .chain([&[0xff][..], &[0xc3]])
    .collect();
    let mut random = Random(41);
    let mut documents = 0;
    for i in 0..20_000 {
        let some = |random: &mut Random, n: usize| -> Vec<u8> { (0..1 + random.below(n)).flat_map(|_| words[random.below(words.len())]).copied().collect() };
        let mut text = some(&mut random, 24);
        if i % 4 == 0 {
            // The same as a value in a document, beside a name that is one of the words too.
            let of = |t: Vec<u8>| serde_json::Value::from(String::from_utf8_lossy(&t)).to_string();
            text = format!("{{{}: [{}, 1], \"n\": {}}}", of(some(&mut random, 3)), of(text), of(some(&mut random, 9))).into_bytes();
        }
        let r = redactor().secret("K3YK3YK3Y");
        let clean = r.clean(&[&text]).remove(0);
        let gone = |what: &[u8]| !clean.windows(what.len()).any(|w| w == what);
        assert!(gone(b"K3YK3YK3Y"), "{:?}\n{:?}", String::from_utf8_lossy(&text), String::from_utf8_lossy(&clean));
        // A document stays one.
        let document = |t: &[u8]| serde_json::from_slice::<serde_json::Value>(t).is_ok_and(|v| v.is_object() || v.is_array());
        documents += document(&text) as u32;
        assert!(!document(&text) || document(&clean), "{:?}\n{:?}", String::from_utf8_lossy(&text), String::from_utf8_lossy(&clean));
    }
    assert!(documents >= 5000, "{documents}");
}

/// Nothing makes the redactor look at all the rest of a text again and again.
#[test]
fn a_long_text_is_cleaned_in_a_moment() {
    let lists = ["\"key\":[", "\"host\":{", "key: Foo {", "password: Foo([\n", "messages:[\""];
    let values =
        ["\\nMY_KEY=", "\\nMY_KEY=a", "\\nx_token: 5n", "x_key=,", "x_host=,", "?a_token%3D5%26", "token%3D", "\"MY_KEY=\" ", "token==", "a: x_token: "];
    // The rest of the word is no value, or no key by its looks.
    let words = ["token:", ":\\n..MY_TOKEN", "-host,", "\\n--host", "-eyJ", "eyJhbGciOiJI.a.b.", "\\", "\\/", "%2Fhome%2F", "%2F....."];
    let others = ["://", "://a:b", "::%2F%2Fa", "%3A%2F%2Fa%3Ab", "\"prompt\":\"", "{\"value\":", "x --prompt= ", "token: Some(\"\n"];
    for of in lists.into_iter().chain(values).chain(words).chain(others) {
        let text = of.repeat(400_000 / of.len()) + &"]\n".repeat(50_000);
        let begin = computed_ms();
        redactor().clean(&[text.as_bytes(), format!("[{}1]", format!("{{\"value\":1,\"n\":\"{of:?}\"}},").repeat(2000)).as_bytes()]);
        let took = computed_ms() - begin;
        assert!(took < 1500, "{of}: {took} ms");
    }
    // A long value that stands somewhere else as well, but for its last sign.
    for of in ["a", "/", "\\", "%2F"] {
        let value = of.repeat(8000 / of.len());
        let text = format!("password={value}b\n{}", value.repeat(50));
        let begin = computed_ms();
        redactor().clean(&[text.as_bytes()]);
        let took = computed_ms() - begin;
        assert!(took < 1500, "{of}: {took} ms");
    }
}

#[test]
fn the_redactor_does_not_say_what_it_knows() {
    let shown = format!("{:?}", redactor().secret("hunter2"));
    assert_eq!(shown, "Redactor { secrets: 1, .. }");
}

/// This process has a home and a host; its arguments and variables are searched like any other text.
#[test]
fn a_process_knows_itself() {
    let r = Redactor::of_this_process();
    let host = std::fs::read_to_string("/proc/sys/kernel/hostname").unwrap();
    let home = std::env::var("HOME").unwrap_or_default();
    // As if somebody had told it: a machine may have a name that says nothing and stays, or the one of its user.
    let told = Redactor::new().home(&home).host(host.trim());
    let text = format!("on {}:", host.trim());
    assert_eq!(r.clean(&[text.as_bytes()]), told.clean(&[text.as_bytes()]));
    if home.len() > 1 {
        assert_eq!(&*r.clean(&[format!("{home}/x").as_bytes()])[0], b"~/x");
    }
}
