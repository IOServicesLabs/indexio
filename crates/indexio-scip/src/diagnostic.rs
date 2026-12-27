use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

/// Severity of an ingestion diagnostic.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DiagnosticSeverity {
    /// The record (or document/line) could not be decoded and was skipped or
    /// degraded.
    Error,
    /// The record was decoded but violated a format rule or lost precision
    /// (for example an out-of-bounds position or non-canonical relative path).
    Warning,
    /// Informational note about skipped optional features, version notices,
    /// or deliberate retention behavior.
    Info,
}

/// One explicit ingestion diagnostic. `count` is greater than 1 when identical
/// diagnostics were collapsed by the bounded deduplicating collector.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Diagnostic {
    pub severity: DiagnosticSeverity,
    pub code: String,
    pub message: String,
    pub path: Option<String>,
    pub record: Option<String>,
    pub count: u64,
}

/// Stable machine-readable codes attached to [`Diagnostic::code`].
pub mod codes {
    pub const SCIP_MALFORMED_SUBMESSAGE: &str = "scip.malformed_submessage";
    pub const SCIP_DUPLICATE_METADATA: &str = "scip.duplicate_metadata";
    pub const SCIP_MISSING_METADATA: &str = "scip.missing_metadata";
    pub const SCIP_UNKNOWN_PROTOCOL_VERSION: &str = "scip.unknown_protocol_version";
    pub const SCIP_WRONG_WIRE_TYPE: &str = "scip.wrong_wire_type";
    pub const SCIP_INVALID_PATH: &str = "scip.invalid_relative_path";
    pub const SCIP_INVALID_RANGE: &str = "scip.invalid_range";
    pub const SCIP_INVALID_ENCLOSING_RANGE: &str = "scip.invalid_enclosing_range";
    pub const SCIP_RANGE_OUT_OF_BOUNDS: &str = "scip.range_out_of_bounds";
    pub const SCIP_POSITION_MID_CODEPOINT: &str = "scip.position_mid_codepoint";
    pub const SCIP_POSITION_WITHOUT_TEXT: &str = "scip.position_without_text";
    pub const SCIP_UNSPECIFIED_POSITION_ENCODING: &str = "scip.unspecified_position_encoding";
    pub const SCIP_UNKNOWN_POSITION_ENCODING: &str = "scip.unknown_position_encoding";
    pub const SCIP_UNKNOWN_TEXT_ENCODING: &str = "scip.unknown_text_encoding";
    pub const SCIP_MALFORMED_SYMBOL: &str = "scip.malformed_symbol";
    pub const SCIP_EMPTY_SYMBOL: &str = "scip.empty_symbol";
    pub const SCIP_UNKNOWN_KIND: &str = "scip.unknown_kind";
    pub const SCIP_UNKNOWN_ROLE_BITS: &str = "scip.unknown_role_bits";
    pub const SCIP_INVALID_RELATIONSHIP: &str = "scip.invalid_relationship";
    pub const SCIP_DUPLICATE_DOCUMENT: &str = "scip.duplicate_document";
    pub const SCIP_DUPLICATE_OCCURRENCE: &str = "scip.duplicate_occurrence";

    pub const LSIF_INVALID_UTF8: &str = "lsif.invalid_utf8";
    pub const LSIF_LINE_TOO_LONG: &str = "lsif.line_too_long";
    pub const LSIF_INVALID_JSON: &str = "lsif.invalid_json";
    pub const LSIF_INVALID_ID: &str = "lsif.invalid_id";
    pub const LSIF_INVALID_ELEMENT_TYPE: &str = "lsif.invalid_element_type";
    pub const LSIF_DUPLICATE_ID: &str = "lsif.duplicate_id";
    pub const LSIF_INVALID_VERTEX: &str = "lsif.invalid_vertex";
    pub const LSIF_INVALID_EDGE: &str = "lsif.invalid_edge";
    pub const LSIF_UNKNOWN_VERTEX_LABEL: &str = "lsif.unknown_vertex_label";
    pub const LSIF_UNKNOWN_EDGE_LABEL: &str = "lsif.unknown_edge_label";
    pub const LSIF_UNSUPPORTED_VERTEX_LABEL: &str = "lsif.unsupported_vertex_label";
    pub const LSIF_UNSUPPORTED_EDGE_LABEL: &str = "lsif.unsupported_edge_label";
    pub const LSIF_DANGLING_EDGE: &str = "lsif.dangling_edge";
    pub const LSIF_INVALID_RANGE: &str = "lsif.invalid_range";
    pub const LSIF_INVALID_FULL_RANGE: &str = "lsif.invalid_full_range";
    pub const LSIF_INVALID_BASE64: &str = "lsif.invalid_base64";
    pub const LSIF_INVALID_URI: &str = "lsif.invalid_uri";
    pub const LSIF_DOCUMENT_OUTSIDE_ROOT: &str = "lsif.document_outside_root";
    pub const LSIF_UNATTACHED_RANGE: &str = "lsif.unattached_range";
    pub const LSIF_UNSUPPORTED_VERSION: &str = "lsif.unsupported_version";
    pub const LSIF_UNSUPPORTED_POSITION_ENCODING: &str = "lsif.unsupported_position_encoding";
    pub const LSIF_POSITION_WITHOUT_TEXT: &str = "lsif.position_without_text";
    pub const LSIF_CYCLE_DETECTED: &str = "lsif.cycle_detected";
    pub const LSIF_TRAVERSAL_BUDGET_EXCEEDED: &str = "lsif.traversal_budget_exceeded";
    pub const LSIF_INVALID_HIERARCHY: &str = "lsif.invalid_document_symbol_hierarchy";
    pub const LSIF_AMBIGUOUS_SYMBOL: &str = "lsif.ambiguous_symbol_resolution";

    pub const LIMIT_INPUT: &str = "limit.input_bytes";
    pub const LIMIT_SUBMESSAGE_BYTES: &str = "limit.submessage_bytes";
    pub const LIMIT_COUNT: &str = "limit.count";
    pub const LIMIT_STRING_TRUNCATED: &str = "limit.string_truncated";
    pub const LIMIT_DOCUMENTATION_TRUNCATED: &str = "limit.documentation_truncated";
    pub const LIMIT_DIAGNOSTICS: &str = "limit.diagnostics";
    pub const DUPLICATE_OCCURRENCE: &str = "index.duplicate_occurrence";
}

type DedupKey = (
    DiagnosticSeverity,
    String,
    String,
    Option<String>,
    Option<String>,
);

/// Bounded collector that deduplicates identical diagnostics (accumulating
/// `count`) and never stores more than `max_diagnostics` entries.
pub(crate) struct DiagnosticsCollector {
    max: usize,
    entries: BTreeMap<DedupKey, Diagnostic>,
    dropped: u64,
}

impl DiagnosticsCollector {
    pub fn new(max: usize) -> Self {
        Self {
            max,
            entries: BTreeMap::new(),
            dropped: 0,
        }
    }

    pub fn emit(
        &mut self,
        severity: DiagnosticSeverity,
        code: &str,
        message: impl Into<String>,
        path: Option<String>,
        record: Option<String>,
    ) {
        let key = (
            severity,
            code.to_string(),
            message.into(),
            path,
            record,
        );
        if let Some(existing) = self.entries.get_mut(&key) {
            existing.count = existing.count.saturating_add(1);
            return;
        }
        if self.entries.len() >= self.max {
            self.dropped = self.dropped.saturating_add(1);
            return;
        }
        self.entries.insert(
            key.clone(),
            Diagnostic {
                severity: key.0,
                code: key.1.clone(),
                message: key.2.clone(),
                path: key.3.clone(),
                record: key.4.clone(),
                count: 1,
            },
        );
    }

    pub fn warning(&mut self, code: &str, message: impl Into<String>, path: Option<String>, record: Option<String>) {
        self.emit(DiagnosticSeverity::Warning, code, message, path, record);
    }

    pub fn error(&mut self, code: &str, message: impl Into<String>, path: Option<String>, record: Option<String>) {
        self.emit(DiagnosticSeverity::Error, code, message, path, record);
    }

    pub fn info(&mut self, code: &str, message: impl Into<String>, path: Option<String>, record: Option<String>) {
        self.emit(DiagnosticSeverity::Info, code, message, path, record);
    }

    pub fn finish(mut self) -> Vec<Diagnostic> {
        if self.dropped > 0 {
            let summary = Diagnostic {
                severity: DiagnosticSeverity::Warning,
                code: codes::LIMIT_DIAGNOSTICS.to_string(),
                message: format!(
                    "diagnostic limit of {} reached; {} additional distinct diagnostics were dropped",
                    self.max, self.dropped
                ),
                path: None,
                record: None,
                count: self.dropped,
            };
            if self.max > 0 {
                if self.entries.len() >= self.max {
                    if let Some(last_key) = self.entries.keys().next_back().cloned() {
                        self.entries.remove(&last_key);
                    }
                }
                self.entries.insert(
                    (
                        summary.severity,
                        summary.code.clone(),
                        summary.message.clone(),
                        summary.path.clone(),
                        summary.record.clone(),
                    ),
                    summary,
                );
            }
        }
        self.entries
            .into_values()
            .collect()
    }
}
