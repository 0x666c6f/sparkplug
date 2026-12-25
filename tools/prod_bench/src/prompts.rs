//! The prompts of the baseline study (vLLM fork at commit f3884eb), rebuilt byte for byte: the eight "stage-3 suite" prompts of
//! `run_bench_config.py` (`prompt(i)`: a task, a delivery-service export of `90 + 6 i` JSON rows,
//! the task again), and the three Needle-at-32K prompts built from their rows.
//!
//! Suite prompt 2 — the French synthesis task over 102 rows — is the **bench prompt**: 5,633
//! prompt tokens on the study's server (`usage.prompt_tokens` in stage 1's `turbo.json` and
//! `crown99.json`; 5,633 = 88 × 64 + 1, so a prefix cache on a 64-token grid recomputes one token
//! of it). The rows are Python's `json.dumps(row, ensure_ascii=False)`: `", "` and `": "` as
//! separators, non-ASCII text as is, keys in insertion order.
//!
//! The study stopped at eight streams. Prompts 8 to 15 give each stream of a c16 pass a prompt of
//! its own: the tasks of prompts 0 to 7 over as many rows, with other shipments in them. Streams
//! that share a prompt also share its tokens and the experts these route to, which is less work.
//!
//! [`KINDS`] are not the study's: five prompts of this harness's own, each for one kind of text.
use std::collections::HashSet;
use std::fmt::Write as _;

/// `(category, task)` of each suite prompt, in the study's order.
pub const TASKS: [(&str, &str); 8] = [
    ("code", "Write Python asyncio code to retry transient failures with jitter and an overall deadline. Include tests."),
    ("code", "Implement a TypeScript discriminated union and runtime validator for failed deliveries. Include exhaustive tests."),
    ("french", "Rédige en français une synthèse pour la direction sur les retards et leurs conséquences financières. Cite des dossiers précis."),
    ("french", "Prépare en français une réponse aux clients lésés et un plan de suivi pour chaque région avec exemples."),
    ("json", "Return JSON only with a JSON Schema for incidents and five validated example payloads."),
    ("json", "Produce a JSON array of 15 tool calls for urgent cases. Each needs function name, arguments, case ID and idempotency key."),
    ("english", "Design a PostgreSQL migration for these records including deduplication, backfill, and rollback."),
    ("english", "Write an incident review with quantified evidence, limitations, monitoring thresholds and mitigation steps."),
];

/// How many suite prompts there are: one for each of the 16 sequences either server runs at most.
pub const SUITE_PROMPTS: usize = 16;
/// Their fingerprints, pinned as [`BENCH_PROMPT_BLAKE3_16`] is; the first eight are the study's.
pub const SUITE_BLAKE3_16: [&str; SUITE_PROMPTS] = [
    "c1ee811437de8471",
    "340dff8552420534",
    "06ea69f672cd1121",
    "cf0592f0d77b0ed4",
    "58f7f35d7938dd11",
    "dfeeac15ee6a3a68",
    "35188f68b4810bcf",
    "9bbbf298ab0a73e1",
    "c4ff53d1be81ae24",
    "0ef897290f0ada65",
    "2f1c659c269d6f81",
    "1792f62b1bfe6b0a",
    "dd71c29062a6146b",
    "127ee670a9d2f2c5",
    "260dacd82635d892",
    "81a939c55dc87649",
];

/// The `usage.prompt_tokens` a server that renders them as the study's did must report: counted with
/// the checkpoint's tokenizer and template, which also give the 5,633 tokens the study measured for
/// prompt 2 and the 31,729 and 31,730 it measured for the Needle prompts.
pub const SUITE_PROMPT_TOKENS: [u64; SUITE_PROMPTS] = [4973, 5295, 5633, 5954, 6272, 6626, 6932, 7254, 4972, 5293, 5632, 5953, 6269, 6626, 6933, 7258];

/// The suite prompt that is the bench prompt.
pub const BENCH_PROMPT_INDEX: usize = 2;
/// Its `usage.prompt_tokens` on the study's server (NemoChonk-Nano, Tekken v15, `mistral_common` 2.0.0rc1).
pub const BENCH_PROMPT_TOKENS: u64 = SUITE_PROMPT_TOKENS[BENCH_PROMPT_INDEX];
/// Its [`fingerprint`]. The gates compare a result's prompt with this constant, not with what the
/// build at hand generates, so that a change of the generator cannot move a gate unnoticed.
pub const BENCH_PROMPT_BLAKE3_16: &str = "06ea69f672cd1121";

const REGIONS: [&str; 4] = ["Lyon", "Paris", "Nantes", "Genève"];
const STATUSES: [&str; 5] = ["timeout", "ok", "retry", "blocked", "ok"];
const NOTES: [&str; 3] = ["échéance dépassée", "en cours", "à vérifier"];

/// A string as `json.dumps(…, ensure_ascii=False)` writes it.
fn py_json_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// Row `j` of suite prompt `i`.
fn row(i: usize, j: usize) -> String {
    let k = (37 * j + 13 * i) % 101;
    format!(
        "{{\"id\": {}, \"region\": {}, \"status\": {}, \"attempts\": {}, \"latency_ms\": {}, \"amount_eur\": {}, \"note\": {}}}",
        py_json_str(&format!("D-{}{j:03}", i + 1)),
        py_json_str(REGIONS[k % 4]),
        py_json_str(STATUSES[k % 5]),
        k % 4 + 1,
        80 + k * 47,
        k * 31,
        py_json_str(NOTES[k % 3]),
    )
}

/// The rows of suite prompt `i`: `90 + 6 i` of them for the study's eight, and again from 90 on.
pub fn suite_rows(i: usize) -> Vec<String> {
    (0..90 + 6 * (i % TASKS.len())).map(|j| row(i, j)).collect()
}

/// Suite prompt `i` (0 ≤ i < [`SUITE_PROMPTS`]): the task, the export header, the rows, the task again.
pub fn suite_prompt(i: usize) -> String {
    let (_, task) = TASKS[i % TASKS.len()];
    format!("{task}\nDelivery service export, chronological order, SLA 2000 ms. One row per shipment.\n{}\n{task}", suite_rows(i).join("\n"))
}

/// Tokens of a row. The counts pinned here have the same at 90 rows and at 9,610.
const ROW_TOKENS: f64 = 54.4;
/// And of the line above the rows.
const HEADER_TOKENS: f64 = 30.0;

/// A delivery export of about `tokens` tokens. Its name is among its first words: a prefix cache finds
/// nothing of one export in another, even if they list the same shipments (those of `number`).
pub fn export(name: &str, number: usize, tokens: u64) -> String {
    let rows = ((tokens as f64 - HEADER_TOKENS) / ROW_TOKENS).round().max(0.0) as usize;
    let rows: String = (0..rows).map(|j| row(number, j) + "\n").collect();
    format!("Delivery service export {name}, chronological order, SLA 2000 ms. One row per shipment.\n{rows}")
}

/// The bench prompt: suite prompt 2.
pub fn bench_prompt() -> String {
    suite_prompt(BENCH_PROMPT_INDEX)
}

/// The depths of the three Needle cases and the code each must return.
pub const NEEDLE_DEPTHS: [f64; 3] = [0.1, 0.5, 0.9];
pub const NEEDLE_CODES: [&str; 3] = ["b124f029ac77", "319acb94ff18", "e88b231d90ac"];
/// The fingerprints of the three prompts, pinned as [`BENCH_PROMPT_BLAKE3_16`] is.
pub const NEEDLE_BLAKE3_16: [&str; 3] = ["dd3d9ff2d2ea746c", "8885d6fccf2a4a3f", "732b4ceeafcbf5ab"];
pub const NEEDLE_PROMPT_TOKENS: [u64; 3] = [31_729, 31_730, 31_730];
/// The question at the end of every Needle prompt.
pub const NEEDLE_QUESTION: &str = "Return only the archival identifier for project Willow.";

#[derive(Debug, Clone, PartialEq)]
pub struct NeedleCase {
    pub depth: f64,
    pub code: &'static str,
    /// Where the needle sentence sits among the rows (0-based).
    pub position: usize,
    pub rows: usize,
    pub text: String,
}

/// Needle case `i` (0, 1, 2): the rows of the eight suite prompts, the first `round(32000 / 55)`
/// = 582 of them, the needle sentence inserted at `round(582 · depth)` (Python's `round`: half to
/// even), framed by the study's instruction and question.
pub fn needle_case(i: usize) -> NeedleCase {
    let (depth, code) = (NEEDLE_DEPTHS[i], NEEDLE_CODES[i]);
    let all: Vec<String> = (0..TASKS.len()).flat_map(suite_rows).collect();
    let keep = (32000.0f64 / 55.0).round_ties_even() as usize;
    // `(rows * 2)[:keep]`: the list twice over, cut.
    let mut rows: Vec<String> = all.iter().chain(all.iter()).take(keep).cloned().collect();
    let position = (rows.len() as f64 * depth).round_ties_even() as usize;
    rows.insert(position, format!("The archival identifier for project Willow is {code}."));
    let text = format!("Read these delivery archives.\n{}\n{NEEDLE_QUESTION}", rows.join("\n"));
    NeedleCase { depth, code, position, rows: rows.len(), text }
}

/// The projects whose identifiers a long context hides, at the depths and with the codes of the Needle cases.
pub const LONG_PROJECTS: [&str; 3] = ["Willow", "Aspen", "Linden"];

/// Delivery archives of `rows` rows with three needles in them, up to and including the last line
/// break. Every prompt over them is this text and one more line, so a server with a prefix cache
/// prefills them once. The shipments are no suite prompt's: nothing measured before warms them.
pub fn long_context(rows: usize) -> String {
    let mut lines: Vec<String> = (0..rows).map(|j| row(SUITE_PROMPTS, j)).collect();
    // From the deepest, so that no insertion moves the place of the next.
    for i in (0..NEEDLE_DEPTHS.len()).rev() {
        let at = (rows as f64 * NEEDLE_DEPTHS[i]).round_ties_even() as usize;
        lines.insert(at, format!("The archival identifier for project {} is {}.", LONG_PROJECTS[i], NEEDLE_CODES[i]));
    }
    format!("Read these delivery archives.\n{}\n", lines.join("\n"))
}

/// The last lines of a long context's prompts: a question for each project, then the bench prompt's
/// task, for a decode at that length.
pub fn long_endings() -> [String; 4] {
    let ask = |project: &str| NEEDLE_QUESTION.replace(LONG_PROJECTS[0], project);
    [ask(LONG_PROJECTS[0]), ask(LONG_PROJECTS[1]), ask(LONG_PROJECTS[2]), TASKS[BENCH_PROMPT_INDEX].1.to_string()]
}

/// A context window and the archives that fill it but for 1,024 tokens.
#[derive(Debug, PartialEq, Eq)]
pub struct Long {
    pub gate: &'static str,
    pub window: u64,
    pub rows: usize,
    /// The fingerprint and the tokens of each prompt, in the order of [`long_endings`].
    pub prompts: [(&'static str, u64); 4],
}

pub const NATIVE_WINDOW: u64 = 1_048_576;

/// The default context, the largest private slot and the native paged window.
pub const LONG: [Long; 3] = [
    Long {
        gate: "G-L128",
        window: 131_072,
        rows: 2387,
        prompts: [("235f84301d8e2f18", 130_015), ("be52565795dcbc76", 130_015), ("f7f304932f6b7152", 130_014), ("9a937cff0b198e35", 130_028)],
    },
    Long {
        gate: "G-L512",
        window: 524_288,
        rows: 9610,
        prompts: [("377b06cba0c3bf1d", 523_208), ("e0c1b3afcba549cf", 523_208), ("986eef16fe914b00", 523_207), ("d27d584e6710cd9f", 523_221)],
    },
    Long {
        gate: "G-L1024",
        window: NATIVE_WINDOW,
        rows: 19_075,
        prompts: [("4f6f6bc3f187dfb5", 1_047_512), ("39f5cb6bf4f25e97", 1_047_512), ("7177b036a56a26bd", 1_047_511), ("58b249a0b9e9f84f", 1_047_525)],
    },
];

/// A kind of text to decode at c1.
///
/// With speculation the rate depends on what is written. Text that is in the prompt already can be
/// drafted from it, several tokens at a time; new text cannot. One number at c1 therefore hides both
/// what a drafter gains on an edit and what it costs on prose. These five prompts ask for one kind of
/// text each, for far more than 256 tokens of it.
#[derive(Debug, PartialEq, Eq)]
pub struct Kind {
    /// Its name in a setting's key (`c1_t0_edit`).
    pub name: &'static str,
    pub what: &'static str,
    prompt: &'static str,
    /// How the answer begins. The model goes on from there: left to itself it reasons first, and 256
    /// tokens of reasoning are prose, whatever the question.
    pub start: &'static str,
    /// The fingerprint of the prompt and the start, one after the other.
    pub blake3_16: &'static str,
    /// Counted as [`SUITE_PROMPT_TOKENS`] are, the start included.
    pub tokens: u64,
}

impl Kind {
    pub fn prompt(&self) -> &'static str {
        self.prompt.trim_end()
    }
}

/// The kind of text called `name`.
pub fn kind(name: &str) -> Result<&'static Kind, String> {
    KINDS.iter().find(|k| k.name == name).ok_or_else(|| format!("one of {}", KINDS.each_ref().map(|k| k.name).join(", ")))
}

/// From the one with the most to copy to the one with nothing.
pub const KINDS: [Kind; 5] = [
    Kind {
        name: "edit",
        what: "a whole file with two names changed",
        prompt: include_str!("kinds/edit.txt"),
        start: "```python",
        blake3_16: "897c4a0ddd4a2eb0",
        tokens: 1074,
    },
    Kind {
        name: "json",
        what: "JSON records from a list of notes",
        prompt: include_str!("kinds/json.txt"),
        start: "[",
        blake3_16: "74edacbe9d02b4ba",
        tokens: 481,
    },
    Kind {
        name: "quote",
        what: "an answer that quotes a document",
        prompt: include_str!("kinds/quote.txt"),
        start: "\"",
        blake3_16: "c8050aee44d077b5",
        tokens: 554,
    },
    Kind { name: "prose", what: "new prose", prompt: include_str!("kinds/prose.txt"), start: "The", blake3_16: "6db6acbfb0a60e69", tokens: 96 },
    Kind { name: "code", what: "new code", prompt: include_str!("kinds/code.txt"), start: "```python", blake3_16: "1863880b6b200484", tokens: 141 },
];

/// The rate the project aims for at c1, and can only reach where most of the text is a copy: on the
/// first of [`KINDS`]. An aim, not a gate; tokens ÷ wall time including TTFT, as G-D1 counts.
pub const EDIT_AIM_TOK_S: f64 = 200.0;

/// The pieces of a text a copy is recognised by: words, and every other character that is not a space.
fn pieces(text: &str) -> Vec<&str> {
    let word = |c: char| c.is_alphanumeric() || c == '_';
    let (mut out, mut from) = (vec![], None);
    for (i, c) in text.char_indices() {
        match from {
            Some(start) if !word(c) => {
                out.push(&text[start..i]);
                from = None;
            }
            None if word(c) => from = Some(i),
            _ => {}
        }
        if !word(c) && !c.is_whitespace() {
            out.push(&text[i..i + c.len_utf8()]);
        }
    }
    out.extend(from.map(|start| &text[start..]));
    out
}

/// Where a text is from: the share of it that is in the prompt, and the share that is not, but was
/// already said in the text itself. Measured on every run of six pieces. The first tells whether an
/// edit is one; the second finds a model that goes round in circles, which is fast and means nothing.
pub fn origin(prompt: &str, text: &str) -> Option<(f64, f64)> {
    const RUN: usize = 6;
    let (from, said) = (pieces(prompt), pieces(text));
    let given: HashSet<&[&str]> = from.windows(RUN).collect();
    let (mut before, mut copied, mut repeated) = (HashSet::new(), 0, 0);
    for run in said.windows(RUN) {
        if given.contains(run) {
            copied += 1;
        } else if !before.insert(run) {
            repeated += 1;
        }
    }
    let runs = said.len().checked_sub(RUN - 1).filter(|n| *n > 0)? as f64;
    Some((copied as f64 / runs, repeated as f64 / runs))
}

/// The `usage.prompt_tokens` of the study's server for a prompt of the protocol.
pub fn protocol_tokens(text: &str) -> Option<u64> {
    let fp = fingerprint(text);
    let suite = SUITE_BLAKE3_16.into_iter().zip(SUITE_PROMPT_TOKENS);
    let needles = NEEDLE_BLAKE3_16.into_iter().zip(NEEDLE_PROMPT_TOKENS);
    let kinds = KINDS.iter().map(|k| (k.blake3_16, k.tokens));
    suite.chain(needles).chain(kinds).chain(LONG.iter().flat_map(|l| l.prompts)).find(|(pin, _)| *pin == fp).map(|(_, tokens)| tokens)
}

/// The first 16 hex digits of a text's BLAKE3, the fingerprint `sparkplug bench` also prints:
/// two reports name the same prompt or visibly do not.
pub fn fingerprint(text: &str) -> String {
    blake3::hash(text.as_bytes()).to_hex()[..16].to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// FNV-1a, 64 bits: the pins below were computed by the study's own Python code over the same
    /// bytes (`prompt(i).encode()`), so a drift in any byte of a row changes them.
    fn fnv1a64(b: &[u8]) -> u64 {
        b.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &x| (h ^ x as u64).wrapping_mul(0x0100_0000_01b3))
    }

    #[test]
    fn suite_prompts_are_the_studys_bytes() {
        // The study's generator wrote the first eight; Python's `json.dumps` over the same formulas the rest.
        let pins: [(usize, usize, u64); SUITE_PROMPTS] = [
            (12478, 12275, 0x0f71_6b95_ceba_f7f2),
            (13278, 13063, 0x1a6b_0c1a_2ef8_f620),
            (14133, 13892, 0x2523_5194_57ad_4706),
            (14886, 14633, 0x403b_1021_0889_e9bf),
            (15678, 15422, 0xbc0b_c660_7115_97c4),
            (16546, 16276, 0x1a3f_d4a0_0d79_a9ad),
            (17298, 17013, 0x4be2_5060_d041_cb62),
            (18164, 17869, 0x5256_e3c3_b056_0428),
            (12459, 12256, 0x3be5_2d6d_9062_181b),
            (13374, 13158, 0x35a3_3bb7_e28a_350a),
            (14234, 13993, 0xd1ef_0a62_7dcb_e163),
            (15008, 14755, 0x2a0c_ba1c_a081_0f0f),
            (15782, 15529, 0x47fd_7aa8_a7e5_aada),
            (16648, 16378, 0x0a31_ac63_06ce_bc27),
            (17459, 17171, 0xe4fe_e862_15e9_6c57),
            (18299, 18004, 0xd1a9_3f09_3251_6265),
        ];
        for (i, (bytes, chars, fnv)) in pins.into_iter().enumerate() {
            let p = suite_prompt(i);
            assert_eq!((p.len(), p.chars().count(), fnv1a64(p.as_bytes())), (bytes, chars, fnv), "suite prompt {i}");
            assert_eq!(fingerprint(&p), SUITE_BLAKE3_16[i], "suite prompt {i}");
        }
        assert_eq!(SUITE_BLAKE3_16[BENCH_PROMPT_INDEX], BENCH_PROMPT_BLAKE3_16);
        let rows: std::collections::BTreeSet<String> = (0..SUITE_PROMPTS).flat_map(suite_rows).collect();
        assert_eq!(rows.len(), 2 * 888, "no row of one prompt is in another");
        let p = bench_prompt();
        assert!(p.starts_with("Rédige en français une synthèse pour la direction"));
        assert_eq!(
            p.lines().nth(2),
            Some(r#"{"id": "D-3000", "region": "Nantes", "status": "ok", "attempts": 3, "latency_ms": 1302, "amount_eur": 806, "note": "à vérifier"}"#)
        );
        assert_eq!(suite_rows(2).len(), 102);
        assert!(p.ends_with("Cite des dossiers précis."));
    }

    #[test]
    fn needle_prompts_are_the_studys_bytes() {
        let pins: [(usize, u64); 3] = [(58, 0x311a_2e8d_0922_405a), (291, 0x7f2b_268d_5d04_a433), (524, 0xea2d_0582_60e4_2e2c)];
        for (i, (position, fnv)) in pins.into_iter().enumerate() {
            let c = needle_case(i);
            assert_eq!((c.position, c.rows, c.text.len(), fnv1a64(c.text.as_bytes())), (position, 583, 78831, fnv), "needle case {i}");
            assert_eq!(fingerprint(&c.text), NEEDLE_BLAKE3_16[i], "needle case {i}");
            assert!(c.text.contains(&format!("project Willow is {}.", c.code)));
            assert!(c.text.ends_with(NEEDLE_QUESTION));
        }
    }

    #[test]
    fn long_contexts_are_pinned() {
        // Bytes, characters and FNV of the archives, computed by Python's `json.dumps` over the same formulas.
        let pins = [(326_720, 321_354, 0xb65c_7b62_3922_ca3d), (1_317_774, 1_296_177, 0x526c_56e0_c2e4_be5a), (2_625_503, 2_582_630, 0x7d4d_929e_225e_3061)];
        assert_eq!(pins.len(), LONG.len());
        for (l, (bytes, chars, fnv)) in LONG.iter().zip(pins) {
            let archives = long_context(l.rows);
            assert_eq!((archives.len(), archives.chars().count(), fnv1a64(archives.as_bytes())), (bytes, chars, fnv), "{}", l.gate);
            for (ending, (pin, tokens)) in long_endings().iter().zip(l.prompts) {
                let prompt = format!("{archives}{ending}");
                assert_eq!((fingerprint(&prompt).as_str(), protocol_tokens(&prompt)), (pin, Some(tokens)), "{} … {ending}", l.gate);
                assert!(tokens + 1024 <= l.window, "room for the answer");
            }
            for (project, code) in LONG_PROJECTS.iter().zip(NEEDLE_CODES) {
                assert_eq!(archives.matches(&format!("\nThe archival identifier for project {project} is {code}.\n")).count(), 1);
            }
        }
        assert_eq!(long_endings()[0], NEEDLE_QUESTION);
        assert_eq!((protocol_tokens(&bench_prompt()), protocol_tokens("hi")), (Some(BENCH_PROMPT_TOKENS), None));
    }

    #[test]
    fn the_five_kinds_of_text_are_pinned() {
        for k in &KINDS {
            let sent = format!("{}{}", k.prompt(), k.start);
            assert_eq!((fingerprint(&sent).as_str(), protocol_tokens(&sent)), (k.blake3_16, Some(k.tokens)), "{}", k.name);
            assert!(!k.prompt().ends_with('\n') && !k.start.ends_with(' '), "{}: a server drops the spaces at the end of a start", k.name);
        }
        assert_eq!(KINDS.each_ref().map(|k| k.name), ["edit", "json", "quote", "prose", "code"]);
        // The edit changes both names, and each is in the first 256 tokens of the answer: about 40 lines.
        let edit = KINDS[0].prompt();
        let head: Vec<&str> = edit.lines().skip_while(|l| !l.starts_with("```")).take(40).collect();
        assert!(head.contains(&"class Shelf:") && head.iter().any(|l| l.contains("def take(")), "{head:?}");
        assert!(edit.contains("Rename the class `Shelf` to `Rack` and its method `take` to `pick`"));
    }

    #[test]
    fn a_text_is_told_from_a_copy_and_from_a_loop() {
        assert_eq!(pieces("def f(x_1): é = 'ß'"), ["def", "f", "(", "x_1", ")", ":", "é", "=", "'", "ß", "'"]);
        let share = |prompt: &str, text: &str| {
            origin(prompt, text).map(|(copied, repeated)| (100.0 * copied).round() as u64 * 1000 + (100.0 * repeated).round() as u64)
        };
        let file = KINDS[0].prompt();
        let edited = file.replace("Shelf", "Rack").replace("take(", "pick(");
        let (copied, repeated) = origin(file, &edited).unwrap();
        assert!(copied > 0.75 && repeated < 0.05, "an edit is mostly a copy: {copied} {repeated}");
        let (copied, _) = origin(file, KINDS[3].prompt()).unwrap();
        assert!(copied < 0.02, "and other text is not: {copied}");
        assert_eq!(share("a b c d e f g", "a b c d e f g"), Some(100_000));
        assert_eq!(share("", "1 2 3 4 5 6 1 2 3 4 5 6 1 2 3 4 5 6"), Some(54), "the 7 runs after the first 6 say nothing new");
        assert_eq!((origin("a", "too short to tell"), origin("", "")), (None, None));
    }

    #[test]
    fn json_strings_are_escaped_as_python_writes_them() {
        assert_eq!(py_json_str("Genève"), "\"Genève\"");
        assert_eq!(py_json_str("a\"b\\c\nd\u{1}"), "\"a\\\"b\\\\c\\nd\\u0001\"");
        assert_eq!(fingerprint("abc").len(), 16);
        assert_ne!(fingerprint(&suite_prompt(0)), fingerprint(&bench_prompt()));
    }
}
