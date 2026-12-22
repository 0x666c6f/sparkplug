//! Where the collector listens.
use std::fmt;
use std::str::FromStr;

/// The port of OTLP over HTTP.
const PORT: u16 = 4318;
/// Where a collector takes traces, below the address it is given by.
const TRACES: &str = "/v1/traces";

/// A collector's address: `HOST[:PORT]` or `http://HOST[:PORT][/BASE]`, port 4318 unless given.
/// Traces go to `/v1/traces` below it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Endpoint {
    /// A name or an address, an IPv6 address without its brackets.
    pub(crate) host: String,
    pub(crate) port: u16,
    pub(crate) path: String,
}

impl Default for Endpoint {
    /// A collector on this machine.
    fn default() -> Self {
        Endpoint { host: "127.0.0.1".into(), port: PORT, path: TRACES.into() }
    }
}

impl FromStr for Endpoint {
    type Err = String;

    fn from_str(s: &str) -> Result<Endpoint, String> {
        let rest = match s.split_once("://") {
            None => s,
            Some(("http", rest)) => rest,
            Some(("https", _)) => {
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
                    None if after.is_empty() => (host, None),
                    None => return Err(format!("{after:?} after the address")),
                    port => (host, port),
                }
            }
            None => match authority.split_once(':') {
                None => (authority, None),
                Some((_, port)) if port.contains(':') => return Err("write an IPv6 address in brackets, as in [::1]:4318".into()),
                Some((host, port)) => (host, Some(port)),
            },
        };
        if host.is_empty() {
            return Err("no host".into());
        }
        let port = match port {
            None => PORT,
            Some(p) => p.parse().ok().filter(|&p| p != 0).ok_or_else(|| format!("{p:?} is not a port"))?,
        };
        let base = base.trim_end_matches('/');
        let path = if base.ends_with(TRACES) { base.to_string() } else { format!("{base}{TRACES}") };
        Ok(Endpoint { host: host.to_string(), port, path })
    }
}

impl Endpoint {
    /// `HOST:PORT`, as in the `Host` field.
    pub(crate) fn authority(&self) -> String {
        if self.host.contains(':') {
            format!("[{}]:{}", self.host, self.port)
        } else {
            format!("{}:{}", self.host, self.port)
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
            ("http://collector:80/", "http://collector:80/v1/traces"),
            ("http://gateway:8080/otel/", "http://gateway:8080/otel/v1/traces"),
            ("http://gateway/otel/v1/traces", "http://gateway:4318/otel/v1/traces"),
            ("[::1]", "http://[::1]:4318/v1/traces"),
            ("http://[fe80::1]:4319", "http://[fe80::1]:4319/v1/traces"),
        ] {
            assert_eq!(given.parse::<Endpoint>().unwrap().to_string(), want, "{given}");
        }
        assert_eq!(Endpoint::default().to_string(), "http://127.0.0.1:4318/v1/traces");
        assert_eq!("127.0.0.1:4318".parse(), Ok(Endpoint::default()));
    }

    #[test]
    fn what_is_not_an_address_says_why() {
        for (given, why) in [
            ("", "no host"),
            (":4318", "no host"),
            ("https://collector", "plain HTTP only"),
            ("grpc://collector", "unknown scheme"),
            ("collector:port", "not a port"),
            ("collector:0", "not a port"),
            ("collector:70000", "not a port"),
            ("::1", "brackets"),
            ("[::1", "closing bracket"),
            ("[::1]4318", "after the address"),
            ("user:secret@collector", "cannot be part"),
            ("collector/a b", "cannot be part"),
            ("collector\r\nX-Evil: 1", "cannot be part"),
            ("collector?x=1", "cannot be part"),
        ] {
            let e = given.parse::<Endpoint>().unwrap_err();
            assert!(e.contains(why), "{given:?}: {e}");
        }
    }
}
