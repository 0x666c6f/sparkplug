//! The files of the page: how a browser keeps them, and that they need nothing but this server.
mod common;

use axum::Router;
use common::*;
use sparkplug_dashboard::{router, Access};

const FILES: [(&str, &str, &str); 4] = [
    ("/dashboard", include_str!("../assets/index.html"), "text/html; charset=utf-8"),
    ("/dashboard/app.css", include_str!("../assets/app.css"), "text/css; charset=utf-8"),
    ("/dashboard/app.js", include_str!("../assets/app.js"), "text/javascript; charset=utf-8"),
    ("/dashboard/charts.js", include_str!("../assets/charts.js"), "text/javascript; charset=utf-8"),
];

fn app() -> Router {
    router(Script::new(), Access::default())
}

#[tokio::test]
async fn a_browser_asks_again_and_gets_a_file_only_if_it_has_changed() {
    let app = app();
    let mut etags = vec![];
    for (uri, text, content_type) in FILES {
        let (status, headers, body) = get(&app, uri).await;
        assert_eq!(status.as_u16(), 200, "{uri}");
        assert!(body == text.as_bytes(), "{uri} is not the file of this build");
        assert_eq!((&headers["content-type"], &headers["cache-control"]), (&content_type.parse().unwrap(), &"no-cache".parse().unwrap()));
        let etag = headers["etag"].to_str().unwrap().to_owned();
        assert!(etag.len() == 18 && etag.starts_with('"') && etag.ends_with('"'), "{etag}");
        for known in [etag.clone(), format!("W/{etag}"), format!("\"old\", {etag}"), format!("\"old\",W/{etag} , \"x\""), "*".into()] {
            let (status, headers, body) = ask(&app, "GET", uri, &[("if-none-match", &known)]).await;
            assert_eq!((status.as_u16(), body.len()), (304, 0), "{uri} with {known}");
            assert_eq!((&headers["etag"], &headers["cache-control"]), (&etag.parse().unwrap(), &"no-cache".parse().unwrap()));
        }
        for other in ["\"old\"", etag.trim_matches('"'), ""] {
            assert_eq!(ask(&app, "GET", uri, &[("if-none-match", other)]).await.0.as_u16(), 200, "{uri} with {other:?}");
        }
        etags.push(etag);
    }
    etags.sort();
    etags.dedup();
    assert_eq!(etags.len(), 4, "every file has its own");
}

#[test]
fn the_files_are_small() {
    let bytes: usize = FILES.iter().map(|(_, text, _)| text.len()).sum();
    assert!(bytes < 200_000, "{bytes} bytes");
}

#[test]
fn the_page_needs_no_other_host() {
    for (uri, text, _) in FILES {
        for (n, line) in text.lines().enumerate() {
            // Not even the name space of SVG: the scripts take it from the element in the page.
            for bad in ["://", "@import", "url(", "\"//", "'//", "`//", "=//"] {
                assert!(!line.contains(bad), "{uri}:{}: {bad} in {line}", n + 1);
            }
        }
    }
}

#[test]
fn the_page_needs_nothing_the_policy_forbids() {
    let (html, css, scripts) = (FILES[0].1, FILES[1].1, [FILES[2], FILES[3]]);
    // Every script and style sheet is a file, and one that has a route.
    let tags = |name: &str| html.match_indices(&format!("<{name}")).map(|(at, _)| &html[at..at + html[at..].find('>').unwrap()]).collect::<Vec<_>>();
    assert_eq!(tags("script"), [r#"<script type="module" src="dashboard/app.js""#]);
    assert_eq!(html.matches("</script>").count(), 1);
    assert!(html.contains(r#"src="dashboard/app.js"></script>"#), "a script in the page itself");
    assert!(tags("link").contains(&r#"<link rel="stylesheet" href="dashboard/app.css""#));
    assert!(tags("style").is_empty() && tags("iframe").is_empty() && tags("object").is_empty() && tags("base").is_empty());
    for tag in html.split('<').skip(1).filter_map(|t| t.split('>').next()) {
        for attribute in tag.split_whitespace().skip(1) {
            assert!(!attribute.starts_with("style="), "an inline style: <{tag}>");
            assert!(!(attribute.starts_with("on") && attribute.contains('=')), "an inline handler: <{tag}>");
        }
    }
    assert!(!html.contains("javascript:") && !css.contains("expression("));
    for (uri, text, _) in scripts {
        for bad in ["eval(", "new Function", "innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "setAttribute('style'", "setAttribute(\"style\""]
        {
            assert!(!text.contains(bad), "{uri} has {bad}");
        }
    }
}
