//! Rich compiler provenance and reporting metadata kept alongside each
//! `PlannedDoc` (separate from compact storage `indexio_types::CompilerDoc`).

use serde::{Deserialize, Serialize};

use indexio_scip::model::{
    IndexFormat, Moniker, PositionEncoding, ScipSymbol, SymbolKind as CompilerSymbolKind,
};
use indexio_types::SymbolKind;

pub const METADATA_SCHEMA_VERSION: u16 = 2;

/// Origin/strength of a compiler symbol key. Distinguishes true compiler
/// identities from positional fallback keys.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CompilerKeyOrigin {
    /// Exact SCIP global symbol string, or document-scoped `local:<path>:<id>`.
    ScipSymbol,
    /// Canonical LSIF moniker identity (`lsif:<scheme>:...`).
    LsifMoniker,
    /// Positional LSIF range identity (`lsif-range:...`); unique only at that
    /// span in that document, not a cross-document compiler symbol ID.
    LsifRangeSpan,
    /// Key derived from a SCIP symbol string that failed grammar validation.
    UnparsedScipSymbol,
}

impl CompilerKeyOrigin {
    pub fn from_record(sym: Option<&indexio_scip::SymbolRecord>, key: &str) -> Self {
        if key.starts_with("lsif-range:") || key.starts_with("lsif-loc:") {
            return CompilerKeyOrigin::LsifRangeSpan;
        }
        if key.starts_with("unparsed-local:") || key.starts_with("unparsed-scip:") {
            return CompilerKeyOrigin::UnparsedScipSymbol;
        }
        if let Some(s) = sym {
            if s.scip_symbol.is_some() {
                return CompilerKeyOrigin::ScipSymbol;
            }
            if !s.monikers.is_empty() || key.starts_with("lsif:") {
                return CompilerKeyOrigin::LsifMoniker;
            }
        }
        if key.starts_with("lsif:") {
            CompilerKeyOrigin::LsifMoniker
        } else {
            CompilerKeyOrigin::ScipSymbol
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PositionBasis {
    /// Position came from the compiler's range verified directly on the
    /// indexed source bytes (identical source hash or token verified at the
    /// compiler range).
    CompilerExact,
    /// Source diverged from compiler text; position was re-anchored to a
    /// unique identifier-boundary match in the indexed source bytes. Byte
    /// offsets are exact on `content`, but differ from compiler's original range.
    TokenReanchored,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SourceOrigin {
    EmbeddedText,
    RepositorySource,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HashRelation {
    MatchedCompilerText,
    MismatchWithCompilerText,
    NoCompilerTextHash,
}

/// Exactness accounting for the rich reporting graph positions AND the
/// compact storage `CompilerDoc` emitted alongside it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PositionExactness {
    /// Always `true`: emitted `FileGraph`/`SymbolRec` positions in the plan
    /// were verified byte offsets on `content` (never clamped).
    pub emitted_byte_offsets_exact: bool,
    /// True only when compiler positions were used unchanged on verified
    /// matching source (no hash mismatch, zero re-anchored, zero omitted).
    pub compiler_positions_intact: bool,
    pub hash_matches_embedded_text: Option<bool>,
    pub reanchored_occurrences: u32,
    pub omitted_unverified_occurrences: u32,
    pub ambiguous_reanchor_omitted: u32,
    pub range_conversion_errors: u32,
    /// Number of graph node/ref slots whose compact `node_keys`/`ref_keys`
    /// entry was set to `""` (not persisted as precise compiler key facts).
    pub compact_empty_key_slots: u32,
    /// Computed by inspecting emitted compact arrays: `false` guarantees no
    /// non-empty compact key belongs to a `TokenReanchored` position.
    pub compact_contains_reanchored_keys: bool,
    /// Computed by inspecting emitted compact arrays: `false` guarantees no
    /// non-empty compact key is an `LsifRangeSpan` positional fallback key.
    pub compact_contains_span_keys: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompilerNodeInfo {
    /// Index into `FileGraph::nodes` and compact `CompilerDoc::node_keys`.
    pub node_local: u32,
    pub compiler_key: String,
    /// Exact string stored in compact `CompilerDoc::node_keys[node_local]`
    /// (`""` when suppressed by compact exactness policy).
    pub compact_key: String,
    pub key_origin: CompilerKeyOrigin,
    pub symbol_index: u32,
    pub position_basis: PositionBasis,
}

/// Rich reference reporting record, aligned 1:1 with `FileGraph::refs` and
/// compact `CompilerDoc::ref_keys`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompilerRefInfo {
    pub ref_local: u32,
    /// Exact compiler symbol key of the target for reporting (always kept
    /// here even when `compact_key` is `""`).
    pub target_compiler_key: String,
    /// Exact string stored in compact `CompilerDoc::ref_keys[ref_local]`.
    pub compact_key: String,
    pub source_compiler_key: Option<String>,
    pub source_local_node: Option<u32>,
    pub target_local_node: Option<u32>,
    pub target_package_key: Option<String>,
    pub target_defining_files: Vec<String>,
    pub key_origin: CompilerKeyOrigin,
    pub position_basis: PositionBasis,
    pub is_call_candidate: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompilerSymbolInfo {
    pub compiler_key: String,
    pub raw_symbol: String,
    pub key_origin: CompilerKeyOrigin,
    pub display_name: String,
    pub qualified_name: String,
    pub kind: SymbolKind,
    pub compiler_kind: CompilerSymbolKind,
    pub raw_kind: Option<String>,
    pub package_key: Option<String>,
    pub monikers: Vec<Moniker>,
    pub scip_symbol: Option<ScipSymbol>,
    pub is_local: bool,
    pub defined_in_doc: bool,
    pub documentation: Vec<String>,
    pub signature: Option<String>,
    pub signature_language: Option<String>,
    pub deprecated: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct CompilerRelationship {
    pub source_compiler_key: String,
    pub target_compiler_key: String,
    pub kind: CompilerRelationshipKind,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CompilerRelationshipKind {
    Implementation,
    Reference,
    TypeDefinition,
    Definition,
}

/// Rich compiler metadata for reporting and diagnostics. Persisted compact
/// storage facts live in `PlannedDoc::compiler` as `indexio_types::CompilerDoc`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompilerMetadata {
    pub schema_version: u16,
    pub index_format: IndexFormat,
    pub indexer_name: Option<String>,
    pub indexer_version: Option<String>,
    pub source_origin: SourceOrigin,
    pub hash_relation: HashRelation,
    pub embedded_blob_id: Option<String>,
    pub indexed_blob_id: String,
    pub position_encoding: PositionEncoding,
    pub precision: PositionExactness,
    pub symbols: Vec<CompilerSymbolInfo>,
    pub nodes: Vec<CompilerNodeInfo>,
    pub refs: Vec<CompilerRefInfo>,
    pub relationships: Vec<CompilerRelationship>,
}

impl CompilerMetadata {
    pub fn node_compiler_key(&self, node_local: usize) -> Option<&str> {
        self.nodes.get(node_local).map(|n| n.compiler_key.as_str())
    }

    pub fn ref_target_key(&self, ref_local: usize) -> Option<&str> {
        self.refs.get(ref_local).map(|r| r.target_compiler_key.as_str())
    }

    pub fn ref_caller_key(&self, ref_local: usize) -> Option<&str> {
        self.refs
            .get(ref_local)
            .and_then(|r| r.source_compiler_key.as_deref())
    }

    pub fn symbol(&self, compiler_key: &str) -> Option<&CompilerSymbolInfo> {
        self.symbols
            .binary_search_by(|s| s.compiler_key.as_str().cmp(compiler_key))
            .ok()
            .map(|i| &self.symbols[i])
    }
}
