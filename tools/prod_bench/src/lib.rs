//! prod-bench: an apples-to-apples benchmark and quality-gate harness for any OpenAI-compatible
//! HTTP server — `sparkplug serve` or the vLLM baseline — that measures every server with the
//! protocol of the baseline study (vLLM fork at commit f3884eb) and reports the gates of SPEC §10.
//!
//! - [`decode`]: c1/c4/c8 decode on the cached 5,633-token bench prompt, 256 tokens with
//!   `ignore_eos`, decode-only tok/s = 255 · c ÷ (t_last − t_first), TTFT, ITL p50/p95/p99 (G-D1,
//!   G-D2); or c4/c8/c16 with a prompt of its own for each stream (G-B4, G-B8, G-B16, G-I1); or five
//!   kinds of text at c1. Each at the server's own K or at several ([`k`]).
//! - [`matrix`]: c1 to c16 at every K, held against a result kept in the repository.
//! - [`gsm8k`]: GSM8K-300 with the baseline harness's prompt, extraction and paired McNemar (G-Q1).
//! - [`needle`]: Needle at 32K, three depths (G-A2).
//! - [`long`]: Needle and decode in a context of 131,072, 524,288 or 1,048,576 tokens (G-L128, G-L512, G-L1024).
//! - [`load`]: requests that arrive at random, and the highest rate that keeps two limits.
//! - [`real_bench`]: `spark-real-bench` run by its own harness, against three baseline runs (G-Q2).
//! - [`report`]: JSON envelopes, Markdown, gates, and the comparison of a candidate with a control.
//! - [`diff`]: what got worse between two results of a server, before and after a change.
//! - [`mock`]: a CPU-only stand-in server for the tests and for dry runs.
//!
//! Standalone: no sparkplug crate is a dependency, and nothing here touches a GPU.
pub mod decode;
pub mod diff;
pub mod gsm8k;
pub mod http;
pub mod k;
pub mod load;
pub mod long;
pub mod matrix;
pub mod mock;
pub mod needle;
pub mod openai;
pub mod prompts;
pub mod real_bench;
pub mod report;
pub mod stats;
