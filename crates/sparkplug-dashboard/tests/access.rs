//! Who gets in: from which machine, with and without a key, by the name in `Host`, and from another website.
mod common;

use std::net::SocketAddr;

use axum::extract::ConnectInfo;
use axum::Router;
use common::*;
use sparkplug_dashboard::{router, Access};

const PAGE: [&str; 4] = ["/dashboard", "/dashboard/app.js", "/dashboard/charts.js", "/dashboard/app.css"];
const DATA: [&str; 10] = [
    "/v1/telemetry/snapshot",
    "/v1/telemetry/history",
    "/v1/telemetry/history?res=1m",
    "/v1/telemetry/experts?phase=decode&window=60s",
    "/debug/requests",
    "/debug/requests/812",
    "/debug/memory",
    "/debug/config",
    "/debug/anomalies",
    "/debug/bundle",
];
const STREAM: &str = "/v1/telemetry/stream";

fn app(key: Option<&str>) -> Router {
    router(Script::new(), Access { key: key.map(str::to_owned), ..Access::default() })
}

/// The status of an answer, without waiting for the end of a stream.
async fn status(app: &Router, uri: &str, headers: &[(&str, &str)]) -> u16 {
    let method = if uri == STREAM { "HEAD" } else { "GET" };
    ask(app, method, uri, headers).await.0.as_u16()
}

#[tokio::test]
async fn with_a_key_the_page_loads_and_the_data_needs_it() {
    let app = app(Some("s3cret"));
    for uri in PAGE {
        assert_eq!(status(&app, uri, &[]).await, 200, "{uri}");
    }
    for uri in DATA.into_iter().chain([STREAM]) {
        for right in ["Bearer s3cret", "bearer s3cret", "BEARER s3cret"] {
            assert_eq!(status(&app, uri, &[("authorization", right)]).await, 200, "{uri} with {right:?}");
        }
        assert_eq!(status(&app, uri, &[]).await, 401, "{uri}");
        for wrong in ["Bearer s3cre", "Bearer s3cret2", "bearer S3CRET", "Bearer ", "Bearer", "s3cret", "Basic s3cret", "Bearer  s3cret"] {
            assert_eq!(status(&app, uri, &[("authorization", wrong)]).await, 401, "{uri} with {wrong:?}");
        }
    }
    let (_, headers, body) = get(&app, "/v1/telemetry/snapshot").await;
    assert_eq!(error(&body), ("invalid_api_key".into(), "missing or invalid bearer token".into()));
    assert_eq!(headers["cache-control"], "no-store");
    // The key takes the place of the rule for names.
    for host in ["spark.example.com", "dgx-lab7:8000"] {
        assert_eq!(status(&app, "/dashboard", &[("host", host)]).await, 200);
        assert_eq!(status(&app, DATA[0], &[("host", host), ("authorization", "Bearer s3cret")]).await, 200);
        assert_eq!(status(&app, DATA[0], &[("host", host)]).await, 401);
    }
}

/// `sparkplug-server` does not start with one, but others may use these routes too.
#[tokio::test]
async fn an_empty_key_lets_nobody_in() {
    let app = app(Some(""));
    for uri in DATA.into_iter().chain([STREAM]) {
        assert_eq!(status(&app, uri, &[]).await, 401, "{uri}");
        for given in ["Bearer ", "bearer ", "Bearer", "", " ", "Bearer  ", "Bearer s3cret"] {
            assert_eq!(status(&app, uri, &[("authorization", given)]).await, 401, "{uri} with {given:?}");
        }
    }
}

#[tokio::test]
async fn without_a_key_a_request_names_an_address_or_this_machine() {
    let app = app(None);
    for uri in PAGE.into_iter().chain(DATA).chain([STREAM]) {
        for host in ["localhost", "localhost:8000", "127.0.0.1:8000", "[::1]:8000", "192.168.1.20:8000"] {
            assert_eq!(status(&app, uri, &[("host", host)]).await, 200, "{uri} at {host}");
        }
        for host in ["example.com", "localhost.example.com:8000", "127.0.0.1.nip.io", "dgx-lab7:8000"] {
            assert_eq!(status(&app, uri, &[("host", host)]).await, 403, "{uri} at {host}");
        }
    }
    let (_, _, body) = ask(&app, "GET", "/dashboard", &[("host", "spark.example.com")]).await;
    let (code, message) = error(&body);
    assert_eq!(code, "host_not_allowed");
    assert!(message.contains("--api-key"), "it says what to do: {message}");
}

#[tokio::test]
async fn another_website_gets_nothing_with_or_without_a_key() {
    let key = ("authorization", "Bearer s3cret");
    for (app, headers) in [(app(None), vec![]), (app(Some("s3cret")), vec![key]), (app(Some("s3cret")), vec![])] {
        for uri in PAGE.into_iter().chain(DATA).chain([STREAM]) {
            let from = |site| [&headers[..], &[("sec-fetch-site", site)]].concat();
            assert_eq!(status(&app, uri, &from("cross-site")).await, 403, "{uri}");
        }
        for site in ["same-origin", "same-site", "none"] {
            assert_eq!(status(&app, "/dashboard", &[("sec-fetch-site", site)]).await, 200, "{site}");
        }
    }
    let (_, headers, body) = ask(&app(None), "GET", DATA[0], &[("sec-fetch-site", "cross-site"), ("origin", "https://example.com")]).await;
    assert_eq!(error(&body).0, "cross_site_request");
    assert!(headers.keys().all(|name| !name.as_str().starts_with("access-control-")), "{headers:?}");
}

/// A browser that does not say `cross-site`, because the address is not one it trusts, still says whose page it shows.
#[tokio::test]
async fn a_page_of_another_origin_gets_nothing_with_or_without_a_key() {
    let key = ("authorization", "Bearer s3cret");
    for (app, headers) in [(app(None), vec![]), (app(Some("s3cret")), vec![key])] {
        let from = |origin| [&headers[..], &[("host", "127.0.0.1:8000"), ("origin", origin)]].concat();
        for uri in PAGE.into_iter().chain(DATA).chain([STREAM]) {
            assert_eq!(status(&app, uri, &from("http://127.0.0.1:8000")).await, 200, "{uri}");
            for foreign in ["https://example.com", "http://127.0.0.1:3000", "http://localhost:8000", "null"] {
                assert_eq!(status(&app, uri, &from(foreign)).await, 403, "{uri} from {foreign}");
            }
        }
    }
    let (_, _, body) = ask(&app(None), "GET", DATA[0], &[("origin", "https://example.com")]).await;
    assert_eq!(error(&body).0, "cross_site_request");
}

/// The rule against DNS rebinding holds for the machine itself as well: that is where the browser is.
#[tokio::test]
async fn other_machines_get_in_only_if_they_may() {
    let from = |peer: &str| Some(ConnectInfo(peer.parse::<SocketAddr>().unwrap()));
    let key = ("authorization", "Bearer s3cret");
    for (with_key, headers) in [(None, vec![]), (Some("s3cret"), vec![key]), (Some("s3cret"), vec![])] {
        let closed = app(with_key);
        let open: Router = router(Script::new(), Access { key: with_key.map(str::to_owned), other_machines: true, ..Access::default() });
        for uri in PAGE.into_iter().chain(DATA).chain([STREAM, "/dashboard/"]) {
            let method = if uri == STREAM { "HEAD" } else { "GET" };
            let here = ask_from(&closed, from("[::1]:50000"), method, uri, &headers).await.0;
            // Another machine; one by the way of a proxy on this one; and somebody of whom nobody knows where they are.
            let passed_on = [&headers[..], &[("x-forwarded-for", "192.168.1.20")]].concat();
            for (peer, headers) in
                [(from("192.168.1.20:50000"), &headers), (from("[fe80::1]:50000"), &headers), (from("127.0.0.1:50000"), &passed_on), (None, &headers)]
            {
                let (status, _, body) = ask_from(&closed, peer, method, uri, headers).await;
                assert_eq!(status.as_u16(), 403, "{uri} from {peer:?}");
                assert!(method == "HEAD" || error(&body).0 == "other_machine", "{uri} from {peer:?}");
                assert_eq!(ask_from(&open, peer, method, uri, headers).await.0, here, "{uri} from {peer:?}, who may");
            }
        }
        // Whoever may come from elsewhere still has to name the server, and to come from no other website.
        let (elsewhere, foreign) = (from("192.168.1.20:50000"), if with_key.is_none() { 403 } else { 200 });
        assert_eq!(ask_from(&open, elsewhere, "GET", "/dashboard", &[("host", "spark.example.com")]).await.0.as_u16(), foreign);
        assert_eq!(ask_from(&open, elsewhere, "GET", "/dashboard", &[("sec-fetch-site", "cross-site")]).await.0.as_u16(), 403);
    }
    let (_, _, body) = ask_from(&app(None), from("192.168.1.20:50000"), "GET", "/dashboard", &[]).await;
    assert!(error(&body).1.contains("--dashboard-allow-other-machines") && error(&body).1.contains("ssh -L"), "it says what to do: {}", error(&body).1);
}

#[tokio::test]
async fn whoever_checks_on_the_server_needs_neither_key_nor_name() {
    for app in [app(None), app(Some("s3cret"))] {
        for headers in [vec![], vec![("host", "spark.example.com")], vec![("host", "10.0.0.7:8000")]] {
            assert_eq!(status(&app, "/readyz", &headers).await, 200);
        }
        let elsewhere = Some(ConnectInfo(([192, 168, 1, 20], 50_000).into()));
        assert_eq!(ask_from(&app, elsewhere, "GET", "/readyz", &[("x-forwarded-for", "10.0.0.7")]).await.0.as_u16(), 200);
    }
}

#[tokio::test]
async fn every_answer_says_what_a_browser_may_do_with_it() {
    let app = app(None);
    let policy = "default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; img-src 'self' data:; \
                  base-uri 'none'; form-action 'none'; frame-ancestors 'none'";
    let mut answers = vec![
        ("refused", ask(&app, "GET", "/dashboard", &[("sec-fetch-site", "cross-site")]).await),
        ("not allowed", ask(&app, "POST", "/dashboard", &[]).await),
    ];
    for uri in PAGE.into_iter().chain(DATA).chain(["/dashboard/", "/readyz"]) {
        answers.push((uri, get(&app, uri).await));
    }
    answers.push((STREAM, ask(&app, "HEAD", STREAM, &[]).await));
    for (what, (_, got, _)) in answers {
        assert_eq!(got["content-security-policy"], policy, "{what}");
        assert_eq!((&got["x-content-type-options"], &got["referrer-policy"]), (&"nosniff".parse().unwrap(), &"no-referrer".parse().unwrap()), "{what}");
        // Without it one page of another website holds six of the eight places for viewers: as many connections as Firefox opens.
        assert_eq!(got["cross-origin-resource-policy"], "same-origin", "{what}");
    }
}

#[tokio::test]
async fn no_route_takes_anything() {
    for (app, headers) in [(app(None), vec![]), (app(Some("s3cret")), vec![("authorization", "Bearer s3cret")])] {
        for uri in PAGE.into_iter().chain(DATA).chain([STREAM, "/readyz"]) {
            for method in ["POST", "PUT", "PATCH", "DELETE", "OPTIONS"] {
                let (status, answer, body) = ask(&app, method, uri, &headers).await;
                assert_eq!((status.as_u16(), error(&body).0.as_str()), (405, "method_not_supported"), "{method} {uri}");
                assert_eq!(answer["allow"], "GET,HEAD", "{method} {uri}");
            }
        }
    }
    // Not even that a route exists is said without the key.
    assert_eq!(ask(&app(Some("s3cret")), "POST", DATA[0], &[]).await.0.as_u16(), 401);
}
