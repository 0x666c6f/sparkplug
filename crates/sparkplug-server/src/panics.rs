//! A panic is a bug. It costs the request it happens in, whose client is told so (API_AND_CLI.md §6.9,
//! `internal_error`), and nobody else anything. Uncaught it would end the task: a connection closed
//! without a word, or a stream that ends as if that had been all.
use std::any::Any;
use std::future::Future;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::pin::pin;

use crate::errors::ApiError;

/// Runs `future`. `Err`: it panicked, and this is what its client gets. What it worked on may be half
/// changed; the caller looks at nothing of that but what it can check.
pub(crate) async fn caught<F: Future>(future: F) -> Result<F::Output, ApiError> {
    let mut future = pin!(future);
    std::future::poll_fn(|cx| match catch_unwind(AssertUnwindSafe(|| future.as_mut().poll(cx))) {
        Ok(polled) => polled.map(Ok),
        Err(panic) => std::task::Poll::Ready(Err(bug(panic))),
    })
    .await
}

/// Logs what a panic said, and says to the client only that there was one: the message is about the
/// server's insides.
pub(crate) fn bug(panic: Box<dyn Any + Send>) -> ApiError {
    let said = panic.downcast_ref::<String>().map(String::as_str).or_else(|| panic.downcast_ref::<&str>().copied());
    tracing::error!("a request panicked: {}", said.unwrap_or("without a message"));
    ApiError::internal("a bug in the server ended this request; its log says more")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn a_panic_becomes_the_error_of_the_contract_and_nothing_else_does() {
        assert_eq!(caught(async { 7 }).await, Ok(7));
        for code in [0, 1] {
            let e = caught(async move {
                tokio::task::yield_now().await;
                match code {
                    0 => panic!("a secret"),
                    code => panic!("a secret with {code}"),
                }
            });
            let e: ApiError = Result::<(), _>::unwrap_err(e.await);
            assert_eq!((e.status.as_u16(), e.code, e.message.contains("secret")), (500, "internal_error", false), "{e:?}");
        }
    }
}
