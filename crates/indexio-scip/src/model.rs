use std::collections::{BTreeMap, BTreeSet, VecDeque};

use serde::{Deserialize, Serialize};

use crate::diagnostic::Diagnostic;

/// Which compiler-index format an index was read from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IndexFormat {
    Scip,
    Lsif,
}

/// Position unit used by the source format for character offsets.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PositionEncoding {
    #[default]
    Unspecified,
    Utf8,
    Utf16,
    Utf32,
}

/// Unit of `start_col`/`end_col` in a normalized [`SourceRange`].
///
/// Columns are converted to UTF-8 byte offsets whenever the source encoding is
/// already UTF-8 or embedded source text is available to convert exactly.
/// Otherwise the document's native encoding unit is preserved and stated here.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ColumnUnit {
    Utf8Byte,
    Utf16CodeUnit,
    Utf32CodeUnit,
}

/// Half-open source range. `start_line`/`end_line` are always 0-based.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct SourceRange {
    pub start_line: u32,
    pub start_col: u32,
    pub end_line: u32,
    pub end_col: u32,
    pub column_unit: ColumnUnit,
    /// 0-based absolute UTF-8 byte offset in the file, when known.
    pub start_byte: Option<u32>,
    /// Exclusive 0-based absolute UTF-8 byte offset in the file, when known.
    pub end_byte: Option<u32>,
}

impl SourceRange {
    pub fn start_line_1based(&self) -> u32 {
        self.start_line.saturating_add(1)
    }

    pub fn end_line_1based(&self) -> u32 {
        self.end_line.saturating_add(1)
    }

    pub fn is_single_line(&self) -> bool {
        self.start_line == self.end_line
    }

    pub fn is_empty(&self) -> bool {
        self.start_line == self.end_line && self.start_col == self.end_col
    }

    /// 0-based byte column when `column_unit` is UTF-8 bytes.
    pub fn byte_col(&self) -> Option<u32> {
        (self.column_unit == ColumnUnit::Utf8Byte).then_some(self.start_col)
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolInfo {
    pub name: String,
    pub version: Option<String>,
    pub arguments: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct RepositoryInfo {
    /// Repository type such as `git` (LSIF `repository.type`).
    pub kind: Option<String>,
    pub url: String,
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct ProjectInfo {
    pub kind: Option<String>,
    pub name: Option<String>,
    pub resource: Option<String>,
}

/// A package/module unit referenced by compiler symbols.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PackageInfo {
    /// Canonical deterministic package key: `manager:name@version` plus
    /// `#<repository_url>` when repository URL metadata is present.
    pub key: String,
    pub manager: String,
    pub name: String,
    pub version: String,
    pub uri: Option<String>,
    pub repository: Option<RepositoryInfo>,
}

impl PackageInfo {
    pub fn compute_key(
        manager: &str,
        name: &str,
        version: &str,
        repository: Option<&RepositoryInfo>,
    ) -> String {
        let base = format!("{manager}:{name}@{version}");
        match repository.filter(|r| !r.url.is_empty()) {
            Some(repo) => format!("{base}#{}", repo.url),
            None => base,
        }
    }
}

/// Cross-tool moniker (LSIF moniker vertex) with exact compiler strings.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct Moniker {
    pub scheme: String,
    pub identifier: String,
    /// LSIF `unique`: `document`, `project`, `workspace`, `scheme`, or `global`.
    pub uniqueness: String,
    /// LSIF `kind`: `import`, `export`, or `local`, when present.
    pub kind: Option<String>,
}

/// Structured SCIP package identity.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScipPackageRef {
    pub manager: String,
    pub name: String,
    pub version: String,
}

/// Structured SCIP descriptor suffix.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DescriptorSuffix {
    Namespace,
    Type,
    Term,
    Method,
    TypeParameter,
    Parameter,
    Meta,
    Local,
    Macro,
    Unspecified,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScipDescriptor {
    pub name: String,
    pub disambiguator: String,
    pub suffix: DescriptorSuffix,
}

/// Parsed SCIP symbol identity (scheme + package + ordered descriptors), or
/// `local` symbol identity. Never reduced to a bare name.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScipSymbol {
    pub scheme: String,
    pub package: Option<ScipPackageRef>,
    pub descriptors: Vec<ScipDescriptor>,
    pub is_local: bool,
    pub local_id: Option<String>,
}

/// Normalized symbol category. `SymbolRecord::raw_kind` retains the original
/// SCIP `Kind` or LSIF `SymbolKind` value when needed for exact fidelity.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SymbolKind {
    #[default]
    Unknown,
    Function,
    Method,
    Constructor,
    AbstractMethod,
    TraitMethod,
    ProtocolMethod,
    StaticMethod,
    MethodSpecification,
    Accessor,
    Getter,
    Setter,
    Struct,
    Class,
    SingletonClass,
    Enum,
    EnumMember,
    Trait,
    Interface,
    Protocol,
    Type,
    TypeAlias,
    AssociatedType,
    TypeParameter,
    TypeClass,
    Module,
    Namespace,
    Package,
    Library,
    File,
    Constant,
    Variable,
    Field,
    StaticField,
    Property,
    StaticProperty,
    Parameter,
    SelfParameter,
    MethodReceiver,
    Macro,
    Union,
    Array,
    Value,
    Instance,
    Object,
    Delegate,
    Event,
    Message,
    Contract,
    Extension,
    Mixin,
    DataFamily,
    TypeFamily,
    Signature,
    Operator,
    Assertion,
    Axiom,
    Theorem,
    Lemma,
    Concept,
}

/// Source occurrence roles and exact SCIP role bitset.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct OccurrenceRole {
    pub is_definition: bool,
    pub is_reference: bool,
    pub is_declaration: bool,
    pub is_import: bool,
    pub is_write: bool,
    pub is_read: bool,
    pub is_generated: bool,
    pub is_test: bool,
    pub is_forward_definition: bool,
    /// Exact SCIP `Occurrence.symbol_roles` bitmask; `0` for LSIF inputs.
    pub raw_symbol_roles: i32,
}

/// SCIP `Relationship` with orthogonal boolean flags. Direction is subject ->
/// `target`: on symbol `S`, `is_implementation: true` means `S` is an
/// implementation of `target` (SCIP convention: `Dog#` relates to `Animal#`).
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct SymbolRelationship {
    pub target: String,
    pub is_reference: bool,
    pub is_implementation: bool,
    pub is_type_definition: bool,
    pub is_definition: bool,
}

/// A symbol definition or declaration location within a file.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct SymbolLocation {
    pub path: String,
    pub range: SourceRange,
    pub full_range: Option<SourceRange>,
}

/// Hyperlink to another symbol inside signature text (SCIP signature
/// occurrences). Range is relative to `SymbolRecord::signature` text.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct SignatureReference {
    pub symbol_key: String,
    pub range: SourceRange,
}

/// Symbol-level compiler identity, package, monikers, docs, and relationships.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SymbolRecord {
    /// Globally unambiguous canonical key within this index:
    /// - SCIP global symbols: the exact SCIP symbol string.
    /// - SCIP local symbols: document-scoped key (`local:<document_path>:<id>`),
    ///   avoiding collisions of `local 1` across files.
    /// - LSIF with moniker: `lsif:<scheme>:<identifier>` (scoped by document
    ///   or project when moniker uniqueness is `document` or `project`).
    /// - LSIF without moniker: deterministic range-based key.
    pub key: String,
    /// Exact SCIP symbol string, or LSIF moniker identifier, or the range
    /// identity for moniker-less LSIF ranges.
    pub raw_symbol: String,
    pub format: IndexFormat,
    pub display_name: String,
    pub qualified_name: String,
    pub kind: SymbolKind,
    pub raw_kind: Option<String>,
    pub scip_symbol: Option<ScipSymbol>,
    pub package_key: Option<String>,
    pub monikers: Vec<Moniker>,
    /// Canonical key of the enclosing/parent symbol when known.
    pub enclosing_symbol: Option<String>,
    /// CommonMark documentation blocks, in the chosen source's paragraph order.
    pub documentation: Vec<String>,
    pub signature: Option<String>,
    pub signature_language: Option<String>,
    pub signature_references: Vec<SignatureReference>,
    pub detail: Option<String>,
    pub deprecated: bool,
    pub relationships: Vec<SymbolRelationship>,
    pub definitions: Vec<SymbolLocation>,
    pub declarations: Vec<SymbolLocation>,
    /// True when the symbol has no definition or declaration location in the
    /// ingested files (for example SCIP `external_symbols` or cross-package
    /// LSIF reference targets).
    pub external: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct OccurrenceRecord {
    pub symbol_key: String,
    pub range: SourceRange,
    pub enclosing_range: Option<SourceRange>,
    pub roles: OccurrenceRole,
    pub override_documentation: Vec<String>,
    pub syntax_kind: Option<String>,
}

/// One source document with its symbol occurrences and source metadata.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileRecord {
    /// Canonical project-relative path with `/` separators when derivable,
    /// otherwise normalized URI path. Unique across `NormalizedIndex::files`.
    pub path: String,
    pub uri: Option<String>,
    pub language: String,
    pub position_encoding: PositionEncoding,
    pub line_count: Option<u32>,
    pub byte_len: Option<u64>,
    /// First 16 bytes of BLAKE3 of embedded UTF-8 source text, hex-encoded.
    /// Matches `indexio_types::BlobId::from_content(text.as_bytes()).hex()`.
    pub blob_id: Option<String>,
    /// Present only when `ReadOptions::retain_source_text` was `true` and the
    /// dump embedded source text.
    pub text: Option<String>,
    pub occurrences: Vec<OccurrenceRecord>,
    pub skipped_syntax_only_occurrences: u64,
    pub truncated: bool,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct IndexMetadata {
    pub format: Option<IndexFormat>,
    pub protocol_version: Option<String>,
    pub tool: Option<ToolInfo>,
    pub project_root: Option<String>,
    pub text_document_encoding: Option<String>,
    pub repositories: Vec<RepositoryInfo>,
    pub projects: Vec<ProjectInfo>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct IndexStats {
    pub documents_seen: u64,
    pub documents_ingested: u64,
    pub symbols_total: usize,
    pub packages_total: usize,
    pub occurrences_total: u64,
    pub relationships_total: u64,
    pub monikers_total: u64,
}

/// Deterministic normalized compiler index. `packages`, `symbols`, and `files`
/// are sorted by their canonical keys, and all nested collections are sorted
/// and deduplicated, so identical inputs (and even reordered documents or
/// vertices/edges) serialize byte-for-byte identically.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct NormalizedIndex {
    pub metadata: IndexMetadata,
    pub packages: Vec<PackageInfo>,
    pub symbols: Vec<SymbolRecord>,
    pub files: Vec<FileRecord>,
    pub stats: IndexStats,
    /// Set when an input limit caused records or occurrences to be dropped.
    pub truncated: bool,
}

/// Result of a load: normalized index plus explicit non-fatal diagnostics.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LoadOutput {
    pub index: NormalizedIndex,
    pub diagnostics: Vec<Diagnostic>,
}

impl NormalizedIndex {
    pub fn symbol(&self, key: &str) -> Option<&SymbolRecord> {
        self.symbols
            .binary_search_by(|s| s.key.as_str().cmp(key))
            .ok()
            .map(|i| &self.symbols[i])
    }

    pub fn package(&self, key: &str) -> Option<&PackageInfo> {
        self.packages
            .binary_search_by(|p| p.key.as_str().cmp(key))
            .ok()
            .map(|i| &self.packages[i])
    }

    pub fn file(&self, path: &str) -> Option<&FileRecord> {
        self.files
            .binary_search_by(|f| f.path.as_str().cmp(path))
            .ok()
            .map(|i| &self.files[i])
    }

    /// Symbols whose `SymbolInformation.relationships` (or LSIF implementation
    /// links) state they implement `symbol_key` (`is_implementation` targeting
    /// `symbol_key`, following SCIP's `Dog -> Animal` direction).
    pub fn implementations_of(&self, symbol_key: &str) -> Vec<&SymbolRecord> {
        self.symbols
            .iter()
            .filter(|s| {
                s.relationships
                    .iter()
                    .any(|r| r.is_implementation && r.target == symbol_key)
            })
            .collect()
    }

    /// Base/interface symbols that `symbol_key` implements according to its
    /// `is_implementation` relationships.
    pub fn implemented_interfaces_of(&self, symbol_key: &str) -> Vec<&SymbolRecord> {
        let mut out = Vec::new();
        if let Some(sym) = self.symbol(symbol_key) {
            let mut seen = BTreeSet::new();
            for rel in &sym.relationships {
                if rel.is_implementation && seen.insert(rel.target.as_str()) {
                    if let Some(target) = self.symbol(&rel.target) {
                        out.push(target);
                    }
                }
            }
        }
        out
    }

    /// SCIP reference-equivalence group reachable from `symbol_key` via
    /// bidirectional `is_reference` relationships, including `symbol_key`.
    pub fn reference_symbol_group(&self, symbol_key: &str) -> Vec<String> {
        let mut adj: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
        for s in &self.symbols {
            for r in &s.relationships {
                if r.is_reference {
                    adj.entry(s.key.as_str()).or_default().push(r.target.as_str());
                    adj.entry(r.target.as_str()).or_default().push(s.key.as_str());
                }
            }
        }
        let mut seen = BTreeSet::new();
        let mut queue = VecDeque::new();
        seen.insert(symbol_key);
        queue.push_back(symbol_key);
        while let Some(cur) = queue.pop_front() {
            if let Some(nexts) = adj.get(cur) {
                for &next in nexts {
                    if seen.insert(next) {
                        queue.push_back(next);
                    }
                }
            }
        }
        seen.into_iter().map(str::to_string).collect()
    }

    /// Find references to `symbol_key`: non-definition occurrences of symbols
    /// in its reference-equivalence group. Deduplicated by source range and
    /// sorted by `(path, start_line, start_col, end_line, end_col)`.
    pub fn references_of(&self, symbol_key: &str) -> Vec<(&FileRecord, &OccurrenceRecord)> {
        let group: BTreeSet<String> = self.reference_symbol_group(symbol_key).into_iter().collect();
        let mut out = Vec::new();
        let mut seen_ranges = BTreeSet::new();
        for file in &self.files {
            for occ in &file.occurrences {
                if !group.contains(&occ.symbol_key) || occ.roles.is_definition {
                    continue;
                }
                let r = &occ.range;
                if seen_ranges.insert((
                    file.path.as_str(),
                    r.start_line,
                    r.start_col,
                    r.end_line,
                    r.end_col,
                )) {
                    out.push((file, occ));
                }
            }
        }
        out
    }

    /// All occurrences whose exact canonical `symbol_key` matches, sorted by
    /// `(path, start_line, start_col, end_line, end_col)`.
    pub fn occurrences_of(&self, symbol_key: &str) -> Vec<(&FileRecord, &OccurrenceRecord)> {
        let mut out = Vec::new();
        for file in &self.files {
            for occ in &file.occurrences {
                if occ.symbol_key == symbol_key {
                    out.push((file, occ));
                }
            }
        }
        out
    }
}
