//! `POST /v1/completions`: a text goes on, with no conversation around it. OpenAI's older endpoint, still
//! what base models, benchmarks and clients with a template of their own talk to.
//!
//! The prompt is a text or token ids, or a list of either; each prompt gets `n` answers, prompt by
//! prompt. What the model writes comes back as it is: no reasoning, no tool calls, control tokens left
//! out. Everything else — sampling, stop strings, the cache, the accounting — is as in a chat.
use std::cmp::Ordering;
use std::sync::Arc;

use axum::body::Bytes;
use axum::response::Response;
use sparkplug_core::ids::TokenId;

use crate::chat::{answer, sse, usage_chunk, Asked, Choice, Listing, Reading, Received, Run, Shape, SSE_DONE};
use crate::errors::ApiError;
use crate::json::Json;
use crate::parser::{Markup, Piece};
use crate::prompt::{check_length, text_and_begins, text_of, Start};
use crate::schema::{article, choices, is_json, no_such_form, token_ids, Common, Fields, MOST_CHOICES};
use crate::template::pyjson::Value;
use crate::AppState;

/// What the endpoint has besides the fields of all of them. `add_special_tokens` is vLLM's: whether a
/// text is put behind the token that every text of the model begins with. A `response_format` can say that
/// the answer is a text, which it is.
const COMPLETION_FIELDS: &[&str] = &[
    "prompt",
    "max_tokens",
    "n",
    "best_of",
    "logprobs",
    "echo",
    "suffix",
    "add_special_tokens",
    "response_format",
    "x_output_penalties_only",
    "x_require_prompt_scores",
];

/// `max_tokens` of a request that names none: OpenAI's.
const DEFAULT_MAX_TOKENS: u32 = 16;

/// The most answers a request can have generated, those `best_of` drops included.
const MOST_ANSWERS: usize = 2_048;

const OBJECT: &str = "text_completion";

/// The answers of completions.
struct Completions {
    /// The texts of the prompts, if the answers begin with them (`echo`).
    echo: Vec<String>,
    /// `n`: how many of a prompt's candidates are returned, the likeliest ones.
    n: usize,
    /// `stream_options.include_usage`.
    include_usage: bool,
}

fn choice_json(index: usize, text: impl Into<String>, logprobs: Option<Json>, finish: Option<&str>) -> Json {
    Json::object([("index", index.into()), ("text", Json::Str(text.into())), ("logprobs", logprobs.into()), ("finish_reason", finish.into())])
}

fn chunk(run: &Run, index: usize, text: &str, logprobs: Option<Json>, finish: Option<&str>) -> Bytes {
    let mut body = run.meta.envelope(OBJECT);
    body.insert("choices", vec![choice_json(index, text, logprobs, finish)].into());
    sse(&body)
}

/// The likelier answer first.
fn likelier(a: &&mut Choice, b: &&mut Choice) -> Ordering {
    b.turn.mean_logprob().total_cmp(&a.turn.mean_logprob())
}

impl Shape for Completions {
    const NAME: &'static str = "completion";
    const ID: &'static str = "cmpl-";
    const PROMPT: &'static str = "prompt";

    fn body(&mut self, run: &mut Run) -> Json {
        let mut answers = vec![];
        for (at, candidates) in run.choices.chunks_mut(run.n).enumerate() {
            let mut candidates: Vec<&mut Choice> = candidates.iter_mut().collect();
            if candidates.len() > self.n {
                candidates.sort_by(likelier);
            }
            let prompt = self.echo.get(at).map_or("", String::as_str);
            for choice in candidates.into_iter().take(self.n) {
                let logprobs = choice.turn.take_logprobs();
                let content = choice.turn.content();
                let text = if prompt.is_empty() { content } else { [prompt, content.as_str()].concat() };
                answers.push(choice_json(answers.len(), text, logprobs, choice.finish));
            }
        }
        let mut body = run.meta.envelope(OBJECT);
        body.insert("choices", answers.into());
        body.insert("usage", run.usage().json());
        body
    }

    fn begin(&mut self, run: &mut Run, i: usize, out: &mut Vec<Bytes>) {
        if let Some(prompt) = self.echo.get(i / run.n) {
            out.push(chunk(run, i, prompt, None, None));
        }
    }

    fn pieces(&mut self, run: &mut Run, i: usize, pieces: &[Piece], out: &mut Vec<Bytes>) {
        for (at, piece) in pieces.iter().enumerate() {
            let Piece::Content(text) = piece else { continue };
            let logprobs = if at == 0 { run.choices[i].turn.take_logprobs() } else { None };
            out.push(chunk(run, i, text, logprobs, None));
        }
        if let Some(logprobs) = run.choices[i].overdue_logprobs() {
            out.push(chunk(run, i, "", Some(logprobs), None));
        }
    }

    fn end(&mut self, run: &mut Run, i: usize, out: &mut Vec<Bytes>) {
        let logprobs = run.choices[i].last_logprobs();
        out.push(chunk(run, i, "", logprobs, run.choices[i].finish));
    }

    fn close(&mut self, run: &mut Run, out: &mut Vec<Bytes>) {
        if self.include_usage {
            out.push(usage_chunk(run, OBJECT));
        }
        out.push(Bytes::from_static(SSE_DONE));
    }
}

/// The prompts of a request.
struct Prompts {
    tokens: Vec<Vec<TokenId>>,
    /// Their texts, if the answers are to begin with them.
    echo: Vec<String>,
    /// [`Asked::listed`].
    listed: Vec<Arc<[u32]>>,
}

/// `prompt`: a text or a list of token ids, or a list of either. Ids are taken as they are, a text gets
/// the token in front that every text of the model begins with. `answers`: how many each prompt will have,
/// of which `n` are returned. `listed`: whether the tokens are listed as those of the answers are, with
/// their log-probabilities.
fn prompts(s: &AppState, body: &Fields, n: usize, answers: usize, listed: bool) -> Result<Prompts, ApiError> {
    let invalid = |message: String| Err(ApiError::invalid_value("prompt", message));
    let (t, limits, max_context) = (s.tokenizer().as_ref(), s.limits(), s.engine().info().max_context);
    let special = body.boolean("add_special_tokens")?.unwrap_or(true);
    let echo = body.boolean("echo")?.unwrap_or(false);
    let Some(prompt) = body.get("prompt") else { return invalid("`prompt` is required".into()) };
    // A list of numbers is one prompt.
    let several = prompt.as_array().filter(|list| matches!(list.first(), Some(Value::Str(_) | Value::Array(_))));
    let list = several.unwrap_or(std::slice::from_ref(prompt));
    if list.len() * answers > MOST_ANSWERS {
        return invalid(format!("{} prompts with {answers} answers each: a request can have {MOST_ANSWERS} answers", list.len()));
    }
    let mut prompts = Prompts { tokens: vec![], echo: vec![], listed: vec![] };
    let (mut echoed, most) = (0, s.config().max_body_bytes);
    for (i, v) in list.iter().enumerate() {
        let name = if several.is_some() { format!("prompt[{i}]") } else { "prompt".to_owned() };
        let (tokens, text) = match v {
            Value::Str(text) => (s.renderer().text(t, text, special, max_context), Some(text)),
            Value::Array(_) => (token_ids(&name, v, &limits).and_then(|ids| check_length("prompt", &ids, max_context).map(|()| ids)), None),
            other => return invalid(format!("`{name}` must be a string or an array of token ids, not {}", article(other))),
        };
        let tokens = tokens.map_err(|e| {
            let message = if e.code == "context_length_exceeded" { format!("`{name}`: {}", e.message) } else { e.message };
            ApiError { param: Some("prompt".to_owned()), message, ..e }
        })?;
        if tokens.is_empty() {
            return invalid(format!("`{name}` is empty: there is nothing to go on from"));
        }
        if listed && tokens[1..].iter().any(|id| s.specials().ends.contains(id)) {
            return invalid(format!("`{name}` goes on behind a token that ends a text: the model does not say how likely that is"));
        }
        if echo {
            // Echo a text as it was sent. Only log-probabilities need character offsets.
            let text = if listed {
                // The token in front of a text is not in it.
                let added = text.and_then(|_| s.renderer().first(t)).filter(|_| special).iter().len();
                let (spelled, begins) = text_and_begins(t, &tokens[added..]);
                prompts.listed.push(std::iter::repeat_n(0, added).chain(begins).collect());
                text.cloned().unwrap_or(spelled)
            } else {
                text.cloned().unwrap_or_else(|| text_of(t, &tokens))
            };
            // Many answers to a few long prompts would be gigabytes. One to each is no more than was sent.
            echoed += text.len() * n;
            if echoed > most {
                return Err(ApiError::invalid_value("echo", format!("the answers would repeat more than {most} bytes of their prompts")));
            }
            prompts.echo.push(text);
        }
        prompts.tokens.push(tokens);
    }
    Ok(prompts)
}

/// `best_of`: how many answers per prompt are generated, of which the likeliest are returned.
fn best_of(body: &Fields, n: usize, stream: bool) -> Result<usize, ApiError> {
    match body.int("best_of")? {
        None => Ok(n),
        Some(best_of) if !(n as i128..=MOST_CHOICES as i128).contains(&best_of) => {
            Err(ApiError::invalid_value("best_of", format!("`best_of` must be an integer from `n` ({n}) to {MOST_CHOICES}")))
        }
        // Which are the best is known when all of them are there.
        Some(best_of) if stream && best_of as usize > n => Err(ApiError::invalid_value("best_of", "`best_of` cannot be more than `n` in a stream")),
        Some(best_of) => Ok(best_of as usize),
    }
}

fn ask(s: &AppState, body: &[u8]) -> Result<Asked<Completions>, ApiError> {
    let body = Fields::read(body)?;
    let common = Common::read(&body, &s.limits(), &[COMPLETION_FIELDS])?;
    if body.get("response_format").is_some_and(is_json) {
        return Err(no_such_form("response_format"));
    }
    let n = choices(&body)?;
    let candidates = best_of(&body, n, common.stream)?;
    let logprobs = body.alternatives("logprobs")?;
    // How likely the prompts are, and with no budget nothing else.
    let listed = logprobs.is_some() && body.boolean("echo")? == Some(true);
    let max_tokens = match body.int("max_tokens")? {
        Some(0) if listed => 0,
        _ => body.budget("max_tokens")?.unwrap_or(DEFAULT_MAX_TOKENS),
    };
    let whole_listing = body.boolean("x_require_prompt_scores")?.unwrap_or(false);
    let include_usage = body.include_usage()?;
    if body.string("suffix")?.is_some_and(|suffix| !suffix.is_empty()) {
        return Err(ApiError::unsupported_parameter("suffix", "the model goes on with a text; it does not fill in what is missing before a `suffix`"));
    }
    let Prompts { tokens, echo, listed } = prompts(s, &body, n, candidates, listed)?;
    if max_tokens == 0 && tokens.iter().any(|tokens| tokens.len() == 1) {
        return Err(ApiError::invalid_value("max_tokens", "`max_tokens` must be at least 1 for a prompt of one token, which nothing says the likelihood of"));
    }
    // The likeliest cannot be told without the log-probabilities.
    let reported = logprobs.or((candidates > n).then_some(0));
    let output_penalties_only = body.boolean("x_output_penalties_only")?.unwrap_or(false);
    let prompts = tokens
        .into_iter()
        .map(|tokens| {
            let mut request = s.generate(tokens, Some(max_tokens), reported, &common);
            request.output_penalties_only = output_penalties_only;
            request
        })
        .collect();
    let shape = Completions { echo, n, include_usage };
    let Common { model, stream, stop, logit_bias, .. } = common;
    let reading =
        Reading { markup: Markup::Plain, start: Start::Content, max_calls: 0, held: false, stop: stop.into(), logprobs: logprobs.map(|_| Listing::Columns) };
    Ok(Asked { shape, model, stream, prompts, listed, logit_bias, n: candidates, prediction: vec![], reading, whole_listing })
}

pub(crate) async fn completions(received: Received) -> Response {
    answer(received, ask).await
}
