//! Where the collector listens.
use std::fmt;
use std::net::Ipv6Addr;
use std::str::FromStr;

/// The port of OTLP over HTTP.
const PORT: u16 = 4318;
/// The port of OTLP over gRPC, which is easily taken for the other.
pub(crate) const GRPC_PORT: u16 = 4317;
/// The port of an `http` URL that names none. The `Host` field leaves it out.
const DEFAULT_OF_HTTP: u16 = 80;
/// Where a collector takes traces, below the address it is given by.
const TRACES: &str = "/v1/traces";

/// A collector's address: `HOST[:PORT]` or `http://HOST[:PORT][/BASE]`, port 4318 unless given.
/// Traces go to `/v1/traces` below it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Endpoint {
    /// A name or an address. An IPv6 address is without its brackets, a link-local one with the
    /// interface it is behind (`fe80::1%eth0`).
    pub(crate) host: String,
    pub(crate) port: u16,
    pub(crate) path: String,
}

impl FromStr for Endpoint {
    type Err = String;

    fn from_str(s: &str) -> Result<Endpoint, String> {
        let rest = match s.split_once("://") {
            None => s,
            Some((scheme, rest)) if scheme.eq_ignore_ascii_case("http") => rest,
            Some((scheme, _)) if scheme.eq_ignore_ascii_case("https") => {
                return Err("this exporter speaks plain HTTP only; send to a collector on this machine and let that one use TLS".into());
            }
            Some((scheme, _)) => return Err(format!("unknown scheme {scheme:?}; give HOST[:PORT] or http://HOST[:PORT]")),
        };
        // What ends up in the request line and the `Host` field holds nothing that could end them.
        if let Some(c) = rest.chars().find(|c| !c.is_ascii_graphic() || "@?#\\\"<>".contains(*c)) {
            return Err(format!("{c:?} cannot be part of a collector's address"));
        }
        let (authority, base) = rest.find('/').map_or((rest, ""), |i| rest.split_at(i));
        let (host, port) = match authority.strip_prefix('[') {
            Some(v6) => {
                let (host, after) = v6.split_once(']').ok_or("an IPv6 address needs its closing bracket")?;
                match after.strip_prefix(':') {
                    None if after.is_empty() => (in_brackets(host)?, None),
                    None => return Err(format!("{after:?} after the address")),
                    port => (in_brackets(host)?, port),
                }
            }
            None => match authority.split_once(':') {
                None => (name(authority)?, None),
                Some((_, port)) if port.contains(':') => return Err("write an IPv6 address in brackets, as in [::1]:4318".into()),
                Some((host, port)) => (name(host)?, Some(port)),
            },
        };
        let port = match port {
            None => PORT,
            // `parse` alone would take a sign.
            Some(p) => p.parse().ok().filter(|&n| n != 0 && !p.starts_with('+')).ok_or_else(|| format!("{p:?} is not a port"))?,
        };
        let base = base.trim_end_matches('/');
        let path = if base.ends_with(TRACES) { base.to_string() } else { format!("{base}{TRACES}") };
        Ok(Endpoint { host, port, path })
    }
}

/// The name of a machine, or its IPv4 address.
fn name(s: &str) -> Result<String, String> {
    match s.chars().find(|c| !c.is_ascii_alphanumeric() && !"-._".contains(*c)) {
        _ if s.is_empty() => Err("no host".into()),
        Some(c) => Err(format!("{c:?} cannot be part of a host's name")),
        None => Ok(s.into()),
    }
}

/// An IPv6 address, and behind a `%` the interface that a link-local one is to be reached over. In a
/// URL that `%` is written `%25`.
fn in_brackets(s: &str) -> Result<String, String> {
    let (address, zone) = s.split_once('%').map_or((s, None), |(address, zone)| (address, Some(zone)));
    if address.parse::<Ipv6Addr>().is_err() || zone == Some("") {
        return Err(format!("{s:?} is not an IPv6 address, and only one of those has brackets"));
    }
    Ok(match zone {
        None => address.into(),
        Some(zone) => format!("{address}%{}", zone.strip_prefix("25").filter(|z| !z.is_empty()).unwrap_or(zone)),
    })
}

impl Endpoint {
    /// `HOST:PORT`, to be read.
    fn authority(&self) -> String {
        if self.host.contains(':') {
            format!("[{}]:{}", self.host, self.port)
        } else {
            format!("{}:{}", self.host, self.port)
        }
    }

    /// The value of the `Host` field: as in a URL, so without the port that is the scheme's, and
    /// without the interface, which means nothing on another machine.
    pub(crate) fn host_field(&self) -> String {
        let host = self.host.split('%').next().unwrap_or_default();
        let host = if host.contains(':') { format!("[{host}]") } else { host.to_string() };
        if self.port == DEFAULT_OF_HTTP {
            host
        } else {
            format!("{host}:{}", self.port)
        }
    }
}

impl fmt::Display for Endpoint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "http://{}{}", self.authority(), self.path)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn addresses_are_completed_to_the_traces_url() {
        for (given, want) in [
            ("127.0.0.1", "http://127.0.0.1:4318/v1/traces"),
            ("collector:9999", "http://collector:9999/v1/traces"),
            ("http://collector", "http://collector:4318/v1/traces"),
            ("HTTP://Collector", "http://Collector:4318/v1/traces"),
            ("http://otel_collector.ns.svc.:4318", "http://otel_collector.ns.svc.:4318/v1/traces"),
            ("http://collector:80/", "http://collector:80/v1/traces"),
            ("http://gateway:8080/otel/", "http://gateway:8080/otel/v1/traces"),
            ("http://gateway/otel/v1/traces", "http://gateway:4318/otel/v1/traces"),
            ("http://gateway/otel/v1/traces/", "http://gateway:4318/otel/v1/traces"),
            ("http://gateway/otel//", "http://gateway:4318/otel/v1/traces"),
            ("http://gateway//", "http://gateway:4318/v1/traces"),
            ("http://gateway/xv1/traces", "http://gateway:4318/xv1/traces/v1/traces"),
            ("gateway:4318/a%20b", "http://gateway:4318/a%20b/v1/traces"),
            ("http://gateway/v1/traces/otel", "http://gateway:4318/v1/traces/otel/v1/traces"),
            ("[::1]", "http://[::1]:4318/v1/traces"),
            ("http://[fe80::1]:4319", "http://[fe80::1]:4319/v1/traces"),
            ("[fe80::1%eth0]:4319", "http://[fe80::1%eth0]:4319/v1/traces"),
            ("http://[fe80::1%25eth0]/otel", "http://[fe80::1%eth0]:4318/otel/v1/traces"),
            ("[fe80::1%25]", "http://[fe80::1%25]:4318/v1/traces"),
        ] {
            let e = given.parse::<Endpoint>().unwrap();
            assert_eq!(e.to_string(), want, "{given}");
            assert_eq!(want.parse::<Endpoint>().unwrap(), e, "what is shown can be given");
        }
    }

    #[test]
    fn the_host_field_is_what_a_url_has() {
        for (given, want) in [
            ("collector", "collector:4318"),
            ("http://collector:80", "collector"),
            ("http://collector:8080/otel", "collector:8080"),
            ("[::1]", "[::1]:4318"),
            ("[::1]:80", "[::1]"),
            ("[fe80::1%eth0]:4319", "[fe80::1]:4319"),
        ] {
            assert_eq!(given.parse::<Endpoint>().unwrap().host_field(), want, "{given}");
        }
    }

    #[test]
    fn what_is_not_an_address_says_why() {
        for (given, why) in [
            ("", "no host"),
            (":4318", "no host"),
            ("http:///otel", "no host"),
            ("https://collector", "plain HTTP only"),
            ("HTTPS://collector", "plain HTTP only"),
            ("grpc://collector", "unknown scheme"),
            ("collector:port", "not a port"),
            ("collector:", "not a port"),
            ("collector:0", "not a port"),
            ("collector:+4318", "not a port"),
            ("collector:70000", "not a port"),
            ("::1", "brackets"),
            ("[::1", "closing bracket"),
            ("[::1]4318", "after the address"),
            ("[]", "not an IPv6 address"),
            ("[collector]:4318", "not an IPv6 address"),
            ("[127.0.0.1]:4318", "not an IPv6 address"),
            ("[fe80::1%]", "not an IPv6 address"),
            ("collector,4318", "host's name"),
            ("fe80%eth0", "host's name"),
            ("user:secret@collector", "cannot be part"),
            ("collector/a b", "cannot be part"),
            ("collector\r\nX-Evil: 1", "cannot be part"),
            ("collector?x=1", "cannot be part"),
            ("collector/otel#here", "cannot be part"),
            ("collectör", "cannot be part"),
            (" collector", "cannot be part"),
            ("http://collector:4318\n", "cannot be part"),
            ("http://http://collector", "not a port"),
            ("collector:4318:4318", "brackets"),
            ("[::1]:", "not a port"),
            ("[::1]:-1", "not a port"),
            ("[::1/64]", "closing bracket"),
        ] {
            let e = given.parse::<Endpoint>().unwrap_err();
            assert!(e.contains(why), "{given:?}: {e}");
        }
    }

    /// Whatever is given is refused, or stays within its line of the request, and can be given again as it
    /// is shown.
    #[test]
    fn no_address_breaks_the_head_of_a_request() {
        let pieces = [
            "http://",
            "HTTP://",
            "://",
            "collector",
            "127.0.0.1",
            "[::1]",
            "[fe80::1%25eth0]",
            "[",
            "]",
            "%",
            ":",
            ":80",
            ":4318",
            "/",
            "//",
            "/v1/traces",
            "/otel",
            "é",
            " ",
            "\r\n",
            "@",
            "?",
            "_-.",
        ];
        let (mut x, mut good) = (0x9e37_79b9_7f4a_7c15u64, 0);
        for _ in 0..40_000 {
            let mut s = String::new();
            for _ in 0..1 + x % 5 {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                s.push_str(pieces[(x >> 32) as usize % pieces.len()]);
            }
            x = x.wrapping_mul(0x2545_f491_4f6c_dd1d) | 1;
            let Ok(e) = s.parse::<Endpoint>() else { continue };
            good += 1;
            let harmless = |part: &str| !part.is_empty() && part.chars().all(|c| c.is_ascii_graphic());
            assert!(harmless(&e.path) && harmless(&e.host_field()) && !e.host_field().contains('%'), "{s:?}: {e:?}");
            assert!(e.path.starts_with('/') && e.path.ends_with("/v1/traces"), "{s:?}: {e:?}");
            assert!(!e.path.ends_with("//v1/traces") || s.contains("//v1/traces"), "only as it was given: {s:?}: {e:?}");
            assert_eq!(e.to_string().parse(), Ok(e), "{s:?}");
        }
        assert!(good > 1_000, "{good} of them were addresses");
    }
}
