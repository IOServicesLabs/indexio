/// Resource bounds applied while reading and normalizing compiler indexes.
///
/// Every count/string/byte budget is enforced while reading or merging, not
/// after unbounded accumulation. Global input byte limits abort with
/// [`crate::LoadError::InputTooLarge`]; per-record count and byte limits emit a
/// [`crate::Diagnostic`] and skip or truncate only the offending record and
/// mark `NormalizedIndex::truncated` when ingested graph data was dropped.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InputLimits {
    /// Maximum total input bytes read from a slice, file, or `Read` stream.
    pub max_input_bytes: u64,
    /// Maximum byte length of one top-level protobuf submessage (document,
    /// metadata, or external symbol information).
    pub max_submessage_bytes: u64,
    pub max_documents: usize,
    pub max_external_symbols: usize,
    pub max_symbols_per_document: usize,
    pub max_occurrences_per_document: usize,
    pub max_total_occurrences: usize,
    pub max_lsif_elements: usize,
    /// Maximum byte length of one NDJSON line in an LSIF dump.
    pub max_lsif_line_bytes: usize,
    /// Maximum byte length of identifiers, symbol strings, paths, and URIs.
    pub max_string_bytes: usize,
    pub max_documentation_items: usize,
    pub max_documentation_bytes_per_symbol: usize,
    pub max_relationships_per_symbol: usize,
    pub max_monikers_per_symbol: usize,
    /// Maximum number of targets on a single LSIF edge.
    pub max_edge_fanout: usize,
    /// Maximum distinct resolved target symbols attached to one reference
    /// range before emitting `LIMIT_COUNT`.
    pub max_targets_per_reference: usize,
    /// Maximum graph vertices visited during one linked-result-set or
    /// reference-link traversal (bounds cyclic/shared subgraphs).
    pub max_graph_traversal_nodes: usize,
    pub max_document_symbol_depth: usize,
    /// Maximum bytes of embedded source text decoded from one document.
    pub max_embedded_text_bytes: usize,
    pub max_diagnostics: usize,
}

impl Default for InputLimits {
    fn default() -> Self {
        Self {
            max_input_bytes: 256 * 1024 * 1024,
            max_submessage_bytes: 64 * 1024 * 1024,
            max_documents: 500_000,
            max_external_symbols: 2_000_000,
            max_symbols_per_document: 500_000,
            max_occurrences_per_document: 1_000_000,
            max_total_occurrences: 20_000_000,
            max_lsif_elements: 20_000_000,
            max_lsif_line_bytes: 8 * 1024 * 1024,
            max_string_bytes: 1024 * 1024,
            max_documentation_items: 128,
            max_documentation_bytes_per_symbol: 2 * 1024 * 1024,
            max_relationships_per_symbol: 65_536,
            max_monikers_per_symbol: 256,
            max_edge_fanout: 1_000_000,
            max_targets_per_reference: 4_096,
            max_graph_traversal_nodes: 100_000,
            max_document_symbol_depth: 128,
            max_embedded_text_bytes: 128 * 1024 * 1024,
            max_diagnostics: 10_000,
        }
    }
}

/// Reader behavior options shared by SCIP and LSIF entry points.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReadOptions {
    pub limits: InputLimits,
    /// Retain full source text on `FileRecord::text` when embedded in the dump.
    /// When `false` (default), text is still used transiently to compute exact
    /// byte offsets, UTF-8 columns, line counts, and BLAKE3 `blob_id`, then
    /// dropped before returning.
    pub retain_source_text: bool,
    /// SCIP occurrences with an empty `symbol` are syntax-highlighting tokens.
    /// Skip them (default) or include them as `OccurrenceRecord`s with empty
    /// `symbol_key`.
    pub include_syntax_only_occurrences: bool,
    /// Collapse exact duplicate occurrences within the same file after
    /// deterministic sorting (default `true`).
    pub deduplicate_occurrences: bool,
}

impl Default for ReadOptions {
    fn default() -> Self {
        Self {
            limits: InputLimits::default(),
            retain_source_text: false,
            include_syntax_only_occurrences: false,
            deduplicate_occurrences: true,
        }
    }
}

/// Truncates `s` to at most `max_bytes` bytes on a UTF-8 character boundary.
pub(crate) fn truncate_str(s: &str, max_bytes: usize) -> (&str, bool) {
    if s.len() <= max_bytes {
        return (s, false);
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    (&s[..end], true)
}
