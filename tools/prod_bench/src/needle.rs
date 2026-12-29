//! Needle at 32K, as the study ran it: three prompts of about 31.7K tokens (582 delivery rows with
//! one sentence naming project Willow's archival identifier at 10 %, 50 % and 90 % of the rows),
//! one non-streaming chat completion each at temperature 0, seed 42, `max_tokens` 256. A case
//! passes when the reply's content, stripped of surrounding whitespace, is exactly the code.
//! Gate G-A2 (SPEC §10): 3 / 3.
use serde_json::{json, Map, Value};

use crate::openai::Target;
use crate::prompts;

#[derive(Debug, Clone)]
pub struct NeedleConfig {
    pub max_tokens: u64,
    pub temperature: f64,
    pub seed: u64,
    pub extra_body: Map<String, Value>,
}

impl NeedleConfig {
    pub fn protocol() -> NeedleConfig {
        NeedleConfig { max_tokens: 256, temperature: 0.0, seed: 42, extra_body: Map::new() }
    }

    pub fn json(&self) -> Value {
        json!({"max_tokens": self.max_tokens, "temperature": self.temperature, "seed": self.seed, "extra_body": self.extra_body,
               "depths": prompts::NEEDLE_DEPTHS, "rows": 583})
    }
}

/// Whether a reply is the code and nothing else, as the study judged it (`answer.strip() == code`), and the model ended
/// it. What `max_tokens` or the context cut off right after the code may have been the beginning of another answer.
pub fn passes(content: &str, code: &str, finish_reason: Option<&str>) -> bool {
    finish_reason == Some("stop") && content.trim() == code
}

/// The three cases, in order of depth; a failed request is a failed case.
pub fn run(t: &Target, cfg: &NeedleConfig, log: &mut dyn FnMut(String)) -> Vec<Value> {
    (0..prompts::NEEDLE_DEPTHS.len())
        .map(|i| {
            let case = prompts::needle_case(i);
            let body = t.body(
                json!({"messages": [{"role": "user", "content": case.text}], "temperature": cfg.temperature, "seed": cfg.seed, "max_tokens": cfg.max_tokens}),
                &cfg.extra_body,
            );
            let r = match t.chat(&body) {
                Ok(reply) => json!({
                    "depth": case.depth, "code": case.code, "position": case.position, "prompt_blake3_16": prompts::fingerprint(&case.text),
                    "prompt_tokens": reply.prompt_tokens, "completion_tokens": reply.completion_tokens, "finish_reason": reply.finish_reason,
                    "answer": reply.content, "reasoning_len": reply.reasoning.chars().count(), "latency_s": reply.latency_s,
                    "passed": passes(&reply.content, case.code, reply.finish_reason.as_deref()), "error": null,
                }),
                Err(e) => json!({
                    "depth": case.depth, "code": case.code, "position": case.position, "prompt_blake3_16": prompts::fingerprint(&case.text),
                    "passed": false, "error": e,
                }),
            };
            log(format!(
                "needle depth {}: {} ({} prompt tokens){}",
                case.depth,
                if r["passed"] == true { "pass" } else { "FAIL" },
                r["prompt_tokens"].as_u64().map_or("?".to_string(), |n| n.to_string()),
                r["error"].as_str().map(|e| format!(" · {e}")).unwrap_or_default()
            ));
            r
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_case_passes_on_the_bare_code_only() {
        let passes = |content| passes(content, "b124f029ac77", Some("stop"));
        assert!(passes("b124f029ac77"));
        assert!(passes("  b124f029ac77\n"), "the study stripped the answer");
        assert!(!passes("The identifier is b124f029ac77."));
        assert!(!passes("`b124f029ac77`"));
        assert!(!passes(""));
    }

    #[test]
    fn a_code_that_a_cut_follows_passes_nothing() {
        for finish in [Some("length"), Some("abort"), None] {
            assert!(!passes("b124f029ac77", "b124f029ac77", finish), "{finish:?}");
        }
    }
}
