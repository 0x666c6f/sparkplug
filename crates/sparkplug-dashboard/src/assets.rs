//! The files of the page, compiled in.
//!
//! A browser may keep them but has to ask each time whether they are still current: the page of an old server must
//! not read the numbers of a new one.
use std::sync::LazyLock;

use axum::http::{header, HeaderMap, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};

struct Asset {
    text: &'static str,
    content_type: &'static str,
    /// The hash of the text, in quotes.
    etag: HeaderValue,
}

impl Asset {
    fn new(text: &'static str, content_type: &'static str) -> Asset {
        let etag = HeaderValue::from_str(&format!("\"{:016x}\"", fnv1a(text.as_bytes()))).expect("hexadecimal digits in quotes");
        Asset { text, content_type, etag }
    }

    fn answer(&self, asked: &HeaderMap) -> Response {
        let headers = [(header::ETAG, self.etag.clone()), (header::CACHE_CONTROL, HeaderValue::from_static("no-cache"))];
        if is_current(asked, &self.etag) {
            return (StatusCode::NOT_MODIFIED, headers).into_response();
        }
        (headers, [(header::CONTENT_TYPE, self.content_type)], self.text).into_response()
    }
}

/// Whether the browser has the file of this ETag already.
fn is_current(asked: &HeaderMap, etag: &HeaderValue) -> bool {
    let known = asked.get_all(header::IF_NONE_MATCH).iter().filter_map(|v| v.to_str().ok()).flat_map(|v| v.split(','));
    // A proxy that compresses the file calls it `W/"…"` from then on.
    known.map(str::trim).any(|tag| tag == "*" || tag.strip_prefix("W/").unwrap_or(tag).as_bytes() == etag.as_bytes())
}

/// The 64-bit hash FNV-1a: enough to tell two versions of a file apart.
fn fnv1a(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |hash, &b| (hash ^ u64::from(b)).wrapping_mul(0x100_0000_01b3))
}

macro_rules! assets {
    ($($name:ident: $file:literal, $content_type:literal;)*) => {$(
        pub(crate) async fn $name(asked: HeaderMap) -> Response {
            static ASSET: LazyLock<Asset> = LazyLock::new(|| Asset::new(include_str!(concat!("../assets/", $file)), $content_type));
            ASSET.answer(&asked)
        }
    )*};
}

assets! {
    page: "index.html", "text/html; charset=utf-8";
    style: "app.css", "text/css; charset=utf-8";
    app: "app.js", "text/javascript; charset=utf-8";
    charts: "charts.js", "text/javascript; charset=utf-8";
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_hash_is_fnv1a() {
        // From the authors' test vectors.
        assert_eq!(fnv1a(b""), 0xcbf2_9ce4_8422_2325);
        assert_eq!(fnv1a(b"a"), 0xaf63_dc4c_8601_ec8c);
        assert_eq!(fnv1a(b"foobar"), 0x8594_4171_f739_67e8);
    }
}
