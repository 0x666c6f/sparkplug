//! The prompts of the W25 v3 study, rebuilt byte for byte: the eight "stage-3 suite" prompts of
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

/// The suite prompt that is the bench prompt.
pub const BENCH_PROMPT_INDEX: usize = 2;
/// Its `usage.prompt_tokens` on the study's server (NemoChonk-Nano, Tekken v15, `mistral_common` 2.0.0rc1).
pub const BENCH_PROMPT_TOKENS: u64 = 5633;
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

/// The bench prompt: suite prompt 2.
pub fn bench_prompt() -> String {
    suite_prompt(BENCH_PROMPT_INDEX)
}

/// The depths of the three Needle cases and the code each must return.
pub const NEEDLE_DEPTHS: [f64; 3] = [0.1, 0.5, 0.9];
pub const NEEDLE_CODES: [&str; 3] = ["b124f029ac77", "319acb94ff18", "e88b231d90ac"];
/// The fingerprints of the three prompts, pinned as [`BENCH_PROMPT_BLAKE3_16`] is.
pub const NEEDLE_BLAKE3_16: [&str; 3] = ["dd3d9ff2d2ea746c", "8885d6fccf2a4a3f", "732b4ceeafcbf5ab"];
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
    fn json_strings_are_escaped_as_python_writes_them() {
        assert_eq!(py_json_str("Genève"), "\"Genève\"");
        assert_eq!(py_json_str("a\"b\\c\nd\u{1}"), "\"a\\\"b\\\\c\\nd\\u0001\"");
        assert_eq!(fingerprint("abc").len(), 16);
        assert_ne!(fingerprint(&suite_prompt(0)), fingerprint(&bench_prompt()));
    }
}
