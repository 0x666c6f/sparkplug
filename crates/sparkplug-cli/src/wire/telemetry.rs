//! Where the engine's records go besides `/metrics` and the flight record: a trace of each request, to
//! an OpenTelemetry collector (`--otlp-endpoint`, ADR-007).
use std::time::Duration;

use sparkplug_otlp::{Endpoint, Exporter, ExporterConfig};

use crate::fail::{Fail, Result, UNCLASSIFIED};
use crate::model::Loaded;

/// After the server has stopped, the traces of the last requests get this long to reach the collector.
pub const EXPORT_GRACE: Duration = Duration::from_secs(3);

/// `--otlp-endpoint`: from here on, a trace of each request goes to the collector.
pub fn export_traces(m: &Loaded, collector: Endpoint) -> Result<Exporter> {
    let to = collector.to_string();
    let mut cfg = ExporterConfig::new(collector);
    cfg.resource.push(("sparkplug.artifact_uuid".into(), m.uuid_hex.clone()));
    let exporter = Exporter::start(m.engine.telemetry().clone(), cfg).map_err(|e| Fail::new(UNCLASSIFIED, format!("--otlp-endpoint: {e}")))?;
    tracing::info!("traces go to {to}");
    Ok(exporter)
}
