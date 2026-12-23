//! Who may see what.
//!
//! The page holds no data, so everybody may load it. With a key, all data needs it. Without one, the danger is a
//! website that the user happens to visit: a browser lets it send requests to this machine, and lets it read the
//! answers too if its own name has been pointed at this machine's address (DNS rebinding). Such a request
//! carries that name in `Host`, so a request has to name an IP address or this machine itself.
use std::net::{Ipv4Addr, Ipv6Addr};

use axum::extract::{Request, State};
use axum::http::{header, HeaderMap, HeaderValue};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};

use crate::errors::ApiError;
use crate::{header_name, App};

/// What the page may do: run its own two scripts, use its own style sheet and talk to its own server.
const POLICY: &str = "default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; img-src 'self' data:; \
                      base-uri 'none'; form-action 'none'; frame-ancestors 'none'";

/// Adds to every answer what a browser may do with it.
pub(crate) async fn confine(mut answer: Response) -> Response {
    let headers = answer.headers_mut();
    headers.insert(header::CONTENT_SECURITY_POLICY, HeaderValue::from_static(POLICY));
    headers.insert(header::X_CONTENT_TYPE_OPTIONS, HeaderValue::from_static("nosniff"));
    headers.insert(header::REFERRER_POLICY, HeaderValue::from_static("no-referrer"));
    // A browser says where a request comes from only to a server that it trusts, at `localhost` or over TLS. Elsewhere this
    // makes it hang up on what another website has asked for.
    headers.insert(header_name("cross-origin-resource-policy"), HeaderValue::from_static("same-origin"));
    answer
}

/// Refuses what another website had the browser send, and without a key what was sent to a foreign name.
pub(crate) async fn keep_out_other_sites(State(App(d)): State<App>, req: Request, next: Next) -> Response {
    let from = req.headers().get(header_name("sec-fetch-site"));
    if from.is_some_and(|site| site == "cross-site") {
        return ApiError::cross_site().into_response();
    }
    if d.access.key.is_none() && !names_this_machine(&req) {
        return ApiError::foreign_host().into_response();
    }
    next.run(req).await
}

/// Lets a request through that has the key, if one is set.
pub(crate) async fn authenticate(State(App(d)): State<App>, req: Request, next: Next) -> Response {
    match &d.access.key {
        Some(key) if !bearer(req.headers()).is_some_and(|given| same(given.as_bytes(), key.as_bytes())) => ApiError::invalid_api_key().into_response(),
        _ => next.run(req).await,
    }
}

/// The token of `Authorization: Bearer TOKEN`. The name of the scheme may be written in any case
/// (RFC 9110 §11.1); the token is taken as it stands. An empty one is none: it would fit an empty key.
fn bearer(headers: &HeaderMap) -> Option<&str> {
    let (scheme, token) = headers.get(header::AUTHORIZATION)?.to_str().ok()?.split_once(' ')?;
    (scheme.eq_ignore_ascii_case("Bearer") && !token.is_empty()).then_some(token)
}

/// Takes the same time wherever the two differ.
fn same(a: &[u8], b: &[u8]) -> bool {
    a.len() == b.len() && a.iter().zip(b).fold(0u8, |acc, (x, y)| acc | (x ^ y)) == 0
}

/// Whether every name the request gives for its server is an address, or one that no website can have.
fn names_this_machine(req: &Request) -> bool {
    let target = req.uri().authority().map(|a| a.as_str());
    let mut names = req.headers().get_all(header::HOST).iter().map(|h| h.to_str().ok()).chain(target.map(Some)).peekable();
    names.peek().is_some() && names.all(|name| name.is_some_and(is_address_or_loopback))
}

/// `Host` is a name, an IPv4 address or an IPv6 address in brackets, and perhaps a port.
fn is_address_or_loopback(host: &str) -> bool {
    let is_port = |rest: &str| rest.is_empty() || rest.strip_prefix(':').is_some_and(|port| port.bytes().all(|b| b.is_ascii_digit()));
    if let Some(rest) = host.strip_prefix('[') {
        return rest.split_once(']').is_some_and(|(address, rest)| address.parse::<Ipv6Addr>().is_ok() && is_port(rest));
    }
    let (name, rest) = host.split_at(host.find(':').unwrap_or(host.len()));
    // A browser asks nobody where `localhost` and the names below it are.
    let name = name.strip_suffix('.').unwrap_or(name).to_ascii_lowercase();
    is_port(rest) && (name == "localhost" || name.ends_with(".localhost") || name.parse::<Ipv4Addr>().is_ok())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn addresses_and_loopback_names_pass_and_every_other_name_does_not() {
        for host in [
            "localhost",
            "localhost:8000",
            "LocalHost:8000",
            "localhost.",
            "localhost.:8000",
            "spark.localhost:8000",
            "127.0.0.1",
            "127.0.0.1:8000",
            "127.8.9.10:1",
            "192.168.1.20:8000",
            "8.8.8.8",
            "[::1]",
            "[::1]:8000",
            "[fd00::1:2]:65535",
            "[::ffff:127.0.0.1]:80",
            "localhost:",
        ] {
            assert!(is_address_or_loopback(host), "{host} is refused");
        }
        for host in [
            "",
            ":8000",
            ".",
            "spark",
            "spark:8000",
            "dgx-lab7.local",
            "example.com",
            "localhost.example.com",
            "localhost.example.com:8000",
            "notlocalhost",
            ".localhost.com",
            "127.0.0.1.example.com",
            "127.0.0.1.nip.io:8000",
            "127.0.0",
            "2130706433",
            "0x7f000001",
            "127.0.0.1:80:80",
            "127.0.0.1:x",
            "localhost:80a",
            "::1",
            "[::1",
            "[::1]x",
            "[::1]:x",
            "[localhost]",
            "[127.0.0.1]",
            "[]",
            "user@localhost",
            "localhost/evil",
            "localhost, example.com",
        ] {
            assert!(!is_address_or_loopback(host), "{host} passes");
        }
    }

    #[test]
    fn every_name_a_request_gives_counts() {
        let request = |uri: &str, hosts: &[&str]| {
            let mut req = Request::builder().uri(uri);
            for host in hosts {
                req = req.header(header::HOST, *host);
            }
            names_this_machine(&req.body(axum::body::Body::empty()).unwrap())
        };
        assert!(request("/dashboard", &["127.0.0.1:8000"]));
        assert!(request("http://127.0.0.1:8000/dashboard", &["127.0.0.1:8000"]));
        assert!(request("http://127.0.0.1:8000/dashboard", &[]));
        assert!(!request("/dashboard", &[]), "a request without a name");
        assert!(!request("/dashboard", &["127.0.0.1", "example.com"]));
        assert!(!request("http://example.com/dashboard", &["127.0.0.1"]));
        assert!(!request("http://127.0.0.1/dashboard", &["example.com"]));
        // What is no text is no name.
        let mut req = Request::new(axum::body::Body::empty());
        req.headers_mut().insert(header::HOST, HeaderValue::from_bytes(b"localhost\xff").unwrap());
        assert!(!names_this_machine(&req));
    }

    #[test]
    fn a_key_is_the_same_only_if_all_of_it_is() {
        assert!(same(b"s3cret", b"s3cret"));
        for other in [&b""[..], b"s3cre", b"s3cret ", b"S3cret", b"s3crex"] {
            assert!(!same(other, b"s3cret"));
        }
    }
}
