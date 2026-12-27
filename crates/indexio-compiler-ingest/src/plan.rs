use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;

use serde::{Deserialize, Serialize};

use indexio_core::grams::{extract as extract_grams, CommonGrams, MAX_DOC_BYTES};
use indexio_scip::diagnostic::{Diagnostic, DiagnosticSeverity};
use indexio_scip::model::{PackageInfo, SourceRange, SymbolRecord};
use indexio_types::{
    BlobId, CallRec, CompilerDoc, DocMeta, ExtractedArtifact, FileGraph, GraphImport, GraphNode,
    GraphRef, Lang, RefKind, SymbolKind, SymbolRec, NODE_FLAG_ASYNC, NODE_FLAG_EXPORTED,
    NODE_FLAG_GENERIC, NODE_FLAG_STATIC, NODE_FLAG_TEST, REF_FLAG_CONSTRUCTOR, REF_FLAG_MACRO,
    REF_FLAG_METHOD,
};

use crate::codes;
use crate::metadata::{
    CompilerKeyOrigin, CompilerMetadata, CompilerNodeInfo, CompilerRefInfo, CompilerRelationship,
    CompilerRelationshipKind, CompilerSymbolInfo, HashRelation, PositionBasis, PositionExactness,
    SourceOrigin, METADATA_SCHEMA_VERSION,
};
use crate::position::{
    choose_reanchor, convert_source_range, find_token_candidates, ByteSpan, LineMap, PositionError,
    TokenSearch,
};
use crate::sink::{CompilerDocWriter, WriteFailure, WriteReport};
use crate::source::{
    normalize_plain_relative, normalize_repo_relative, uri_or_path_to_fs_string, FsSourceProvider,
    SourceError, SourceProvider,
};

pub const IMPORT_PLAN_SCHEMA_VERSION: u16 = 1;
/// Default planner generation; bump when planner output semantics change.
pub const DEFAULT_PLANNER_GENERATION: u64 = 1;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SourcePreference {
    /// Load repository source first (hash/token verified); fall back to
    /// embedded compiler text when repository file is unavailable.
    RepositoryThenEmbedded,
    /// Prefer embedded compiler text; fall back to repository source.
    EmbeddedThenRepository,
    /// Require repository source bytes (never fall back to embedded text).
    RepositoryOnly,
    /// Require embedded compiler text (never read repository source).
    EmbeddedOnly,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StalePositionPolicy {
    /// Re-anchor unverified ranges to a unique identifier-boundary occurrence
    /// in current source, marked `PositionBasis::TokenReanchored`. Ambiguous
    /// or unresolvable positions are omitted (never guessed).
    ReanchorByToken,
    /// Omit all positions that cannot be verified at the compiler range on
    /// current source (strict mode).
    DropUnverified,
}

/// Exactness policy controlling which non-empty strings enter persisted compact
/// `indexio_types::CompilerDoc` `node_keys`/`ref_keys` (where `""` means an
/// unindexed slot in storage). Rich reporting metadata always keeps full keys.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompactKeyPolicy {
    /// Default `false`: `TokenReanchored` positions emit `""` in compact keys
    /// even if `graph` placed them for reporting. Only `CompilerExact` positions
    /// enter compact facts by default.
    pub include_token_reanchored_keys: bool,
    /// Default `false`: positional `LsifRangeSpan` keys emit `""` rather than
    /// posting span-fallback identities into compiler symbol postings.
    pub include_span_keys: bool,
}

#[derive(Clone, Debug)]
pub struct PlanOptions {
    pub repo_id: u32,
    pub repo_root: Option<PathBuf>,
    pub source_preference: SourcePreference,
    /// Default `DropUnverified` for exact imports: positions not verified on
    /// indexed source are omitted rather than re-anchored by default. Even with
    /// `ReanchorByToken`, `compact_keys` defaults exclude re-anchored keys.
    pub stale_position_policy: StalePositionPolicy,
    pub compact_keys: CompactKeyPolicy,
    pub max_source_bytes: u64,
    pub max_path_bytes: usize,
    pub max_relationships_per_doc: usize,
    pub max_token_matches_per_symbol: usize,
    pub max_token_cache_entries: usize,
    pub max_doc_bytes_per_symbol: usize,
    pub include_local_var_symbols: bool,
    pub include_referenced_symbol_docs: bool,
    /// Real `indexio_core::grams::CommonGrams` used with `grams::extract`.
    pub common_grams: CommonGrams,
    pub max_diagnostics: usize,
    /// Planner behavior generation (default `DEFAULT_PLANNER_GENERATION`).
    /// Included in persisted artifact facts digests so planner changes never
    /// collide with older cached compiler facts.
    pub planner_generation: u64,
}

impl Default for PlanOptions {
    fn default() -> Self {
        Self {
            repo_id: 0,
            repo_root: None,
            source_preference: SourcePreference::RepositoryThenEmbedded,
            stale_position_policy: StalePositionPolicy::DropUnverified,
            compact_keys: CompactKeyPolicy::default(),
            max_source_bytes: MAX_DOC_BYTES as u64,
            max_path_bytes: 4096,
            max_relationships_per_doc: 1_000_000,
            max_token_matches_per_symbol: 64,
            max_token_cache_entries: 8192,
            max_doc_bytes_per_symbol: 256 * 1024,
            include_local_var_symbols: false,
            include_referenced_symbol_docs: false,
            common_grams: CommonGrams::empty(),
            max_diagnostics: 10_000,
            planner_generation: DEFAULT_PLANNER_GENERATION,
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlanMetadata {
    pub files_in_index: usize,
    pub documents_planned: usize,
    pub documents_skipped: usize,
    pub documents_from_repository: usize,
    pub documents_from_embedded_text: usize,
    pub stale_source_documents: usize,
    pub reanchored_documents: usize,
    pub duplicate_documents_collapsed: usize,
    pub nodes_total: u64,
    pub refs_total: u64,
    pub relationships_total: u64,
    pub reanchored_occurrences_total: u64,
    pub omitted_unverified_occurrences_total: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PlannedDoc {
    pub meta: DocMeta,
    pub content: Vec<u8>,
    pub artifact: ExtractedArtifact,
    pub has_graph: bool,
    /// Compact storage sidecar (`indexio_types::CompilerDoc`) aligned 1:1 with
    /// `artifact.graph.nodes` and `artifact.graph.refs` (`""` where excluded by
    /// exactness policy).
    pub compiler: Option<CompilerDoc>,
    /// Rich compiler provenance, symbols, packages, and relationships for
    /// reporting (not written as the compact storage slot).
    pub metadata: CompilerMetadata,
}

impl PlannedDoc {
    pub fn as_call_args(
        &self,
    ) -> (
        &DocMeta,
        &[u8],
        &ExtractedArtifact,
        bool,
        Option<&CompilerDoc>,
    ) {
        (
            &self.meta,
            self.content.as_slice(),
            &self.artifact,
            self.has_graph,
            self.compiler.as_ref(),
        )
    }

    pub fn into_call_args(
        self,
    ) -> (
        DocMeta,
        Vec<u8>,
        ExtractedArtifact,
        bool,
        Option<CompilerDoc>,
    ) {
        (self.meta, self.content, self.artifact, self.has_graph, self.compiler)
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ImportPlan {
    pub schema_version: u16,
    pub planner_generation: u64,
    pub compact_key_policy: CompactKeyPolicy,
    pub repo_id: u32,
    pub repo_root: Option<String>,
    pub packages: Vec<PackageInfo>,
    pub documents: Vec<PlannedDoc>,
    /// Aggregated deduplicated symbol relationships across all planned docs
    /// (for reporting; compact shards only persist aligned keys).
    pub relationships: Vec<CompilerRelationship>,
    pub metadata: PlanMetadata,
    pub diagnostics: Vec<Diagnostic>,
    pub truncated: bool,
}

impl ImportPlan {
    pub fn document(&self, repo_path: &str) -> Option<&PlannedDoc> {
        self.documents
            .binary_search_by(|d| d.meta.path.as_str().cmp(repo_path))
            .ok()
            .map(|i| &self.documents[i])
    }

    /// Find rich compiler symbol metadata by compiler key across planned docs
    /// (prefers a defining doc's entry when several docs describe the symbol).
    pub fn symbol_metadata(&self, compiler_key: &str) -> Option<&CompilerSymbolInfo> {
        let mut fallback = None;
        for doc in &self.documents {
            if let Some(s) = doc.metadata.symbol(compiler_key) {
                if s.defined_in_doc {
                    return Some(s);
                }
                if fallback.is_none() {
                    fallback = Some(s);
                }
            }
        }
        fallback
    }

    /// Write via the `CompilerDocWriter` adapter (`&self`, non-consuming).
    pub fn write_to<W: CompilerDocWriter>(
        &self,
        writer: &mut W,
        include_compiler_doc: bool,
    ) -> Result<WriteReport, WriteFailure<W::Error>> {
        let mut report = WriteReport::default();
        for doc in &self.documents {
            let compiler = if include_compiler_doc {
                doc.compiler.as_ref()
            } else {
                None
            };
            let is_compiler = compiler.is_some();
            match writer.add_doc_with_compiler(
                &doc.meta,
                &doc.content,
                &doc.artifact,
                doc.has_graph,
                compiler,
            ) {
                Ok(handle) => {
                    report.handles.push(handle);
                    report.documents_written += 1;
                    if is_compiler {
                        report.compiler_docs_written += 1;
                    }
                }
                Err(error) => {
                    return Err(WriteFailure {
                        error,
                        partial_report: report,
                    });
                }
            }
        }
        Ok(report)
    }
}

type DiagKey = (
    DiagnosticSeverity,
    String,
    String,
    Option<String>,
    Option<String>,
);

struct PlanDiags {
    max: usize,
    map: BTreeMap<DiagKey, Diagnostic>,
    dropped: u64,
}

impl PlanDiags {
    fn new(max: usize) -> Self {
        Self {
            max,
            map: BTreeMap::new(),
            dropped: 0,
        }
    }

    fn emit_counted(
        &mut self,
        severity: DiagnosticSeverity,
        code: &str,
        message: impl Into<String>,
        path: Option<String>,
        record: Option<String>,
        times: u64,
    ) {
        if times == 0 {
            return;
        }
        let key = (severity, code.to_string(), message.into(), path, record);
        if let Some(e) = self.map.get_mut(&key) {
            e.count = e.count.saturating_add(times);
            return;
        }
        if self.map.len() >= self.max {
            self.dropped = self.dropped.saturating_add(times);
            return;
        }
        self.map.insert(
            key.clone(),
            Diagnostic {
                severity: key.0,
                code: key.1.clone(),
                message: key.2.clone(),
                path: key.3.clone(),
                record: key.4.clone(),
                count: times,
            },
        );
    }

    fn warning(&mut self, code: &str, msg: impl Into<String>, path: Option<String>) {
        self.emit_counted(DiagnosticSeverity::Warning, code, msg, path, None, 1);
    }

    fn error(&mut self, code: &str, msg: impl Into<String>, path: Option<String>) {
        self.emit_counted(DiagnosticSeverity::Error, code, msg, path, None, 1);
    }

    fn info(&mut self, code: &str, msg: impl Into<String>, path: Option<String>) {
        self.emit_counted(DiagnosticSeverity::Info, code, msg, path, None, 1);
    }

    fn finish(mut self) -> Vec<Diagnostic> {
        if self.dropped > 0 && self.max > 0 {
            if self.map.len() >= self.max {
                if let Some(k) = self.map.keys().next_back().cloned() {
                    self.map.remove(&k);
                }
            }
            let msg = format!(
                "diagnostic limit reached; {} additional diagnostic occurrences dropped",
                self.dropped
            );
            let d = Diagnostic {
                severity: DiagnosticSeverity::Warning,
                code: codes::DIAGNOSTIC_LIMIT.to_string(),
                message: msg.clone(),
                path: None,
                record: None,
                count: self.dropped,
            };
            self.map.insert(
                (
                    d.severity,
                    d.code.clone(),
                    msg,
                    None,
                    None,
                ),
                d,
            );
        }
        self.map.into_values().collect()
    }
}

/// Planner for turning one `NormalizedIndex` (SCIP or LSIF) into deterministic
/// indexio documents with aligned compiler keys.
pub struct ImportPlanner {
    options: PlanOptions,
}

impl Default for ImportPlanner {
    fn default() -> Self {
        Self::new(PlanOptions::default())
    }
}

impl ImportPlanner {
    pub fn new(options: PlanOptions) -> Self {
        Self { options }
    }

    pub fn options(&self) -> &PlanOptions {
        &self.options
    }

    /// Plan using the filesystem rooted at `options.repo_root` (or `root`
    /// argument) with symlink containment and bounded reads, falling back
    /// according to `SourcePreference`.
    pub fn plan_with_fs_root(
        &self,
        index: &indexio_scip::NormalizedIndex,
        root: impl Into<PathBuf>,
    ) -> ImportPlan {
        let max_bytes = self.options.max_source_bytes;
        let provider = FsSourceProvider::new(root.into(), max_bytes);
        self.plan(index, &provider)
    }

    pub fn plan<S: SourceProvider + ?Sized>(
        &self,
        index: &indexio_scip::NormalizedIndex,
        sources: &S,
    ) -> ImportPlan {
        let opts = &self.options;
        let mut diags = PlanDiags::new(opts.max_diagnostics);

        let mut strip_roots: Vec<PathBuf> = Vec::new();
        if let Some(r) = &opts.repo_root {
            strip_roots.push(r.clone());
        }
        if let Some(pr) = &index.metadata.project_root {
            let p = uri_or_path_to_fs_string(pr);
            let pb = PathBuf::from(p);
            if !strip_roots.contains(&pb) {
                strip_roots.push(pb);
            }
        }

        let mut files: Vec<&indexio_scip::FileRecord> = index.files.iter().collect();
        files.sort_by(|a, b| a.path.cmp(&b.path).then_with(|| a.uri.cmp(&b.uri)));

        let mut planned: Vec<PlannedDoc> = Vec::new();
        let mut relationships_truncated_any = false;
        let mut meta_acc = PlanMetadata {
            files_in_index: index.files.len(),
            ..Default::default()
        };

        for file in files {
            let raw_path_for_diag = file.path.clone();
            let repo_path = match normalize_repo_relative(
                &file.path,
                file.uri.as_deref(),
                &strip_roots,
                opts.max_path_bytes,
            ) {
                Ok(p) => p,
                Err(reason) => {
                    diags.error(
                        codes::PATH_INVALID,
                        format!("file path rejected ({reason}); original {:?}", raw_path_for_diag),
                        Some(raw_path_for_diag),
                    );
                    meta_acc.documents_skipped += 1;
                    continue;
                }
            };

            if Lang::is_secret_path(&repo_path) {
                diags.warning(
                    codes::SECRET_PATH_SKIPPED,
                    "secret/credential file never indexed into repository shards",
                    Some(repo_path),
                );
                meta_acc.documents_skipped += 1;
                continue;
            }

            let allow_repo = !matches!(
                opts.source_preference,
                SourcePreference::EmbeddedOnly
            );
            let allow_embedded = !matches!(
                opts.source_preference,
                SourcePreference::RepositoryOnly
            );

            let mut repo_bytes: Option<Vec<u8>> = None;
            if allow_repo {
                match sources.read_source(&repo_path) {
                    Ok(Some(b)) => {
                        if b.len() as u64 > opts.max_source_bytes {
                            diags.warning(
                                codes::SOURCE_TOO_LARGE,
                                format!("repository source of {} bytes exceeds max_source_bytes {}; skipped source candidate", b.len(), opts.max_source_bytes),
                                Some(repo_path.clone()),
                            );
                        } else {
                            repo_bytes = Some(b);
                        }
                    }
                    Ok(None) => {}
                    Err(e @ SourceError::TooLarge { .. }) => {
                        diags.warning(codes::SOURCE_TOO_LARGE, e.to_string(), Some(repo_path.clone()));
                    }
                    Err(e @ SourceError::UnsafePath { .. })
                    | Err(e @ SourceError::OutsideRoot { .. }) => {
                        diags.error(codes::SOURCE_PATH_UNSAFE, e.to_string(), Some(repo_path.clone()));
                    }
                    Err(e) => {
                        diags.warning(codes::SOURCE_LOAD_ERROR, e.to_string(), Some(repo_path.clone()));
                    }
                }
            }

            let mut embedded_bytes: Option<Vec<u8>> = if allow_embedded {
                file.text.as_ref().map(|t| t.as_bytes().to_vec())
            } else {
                None
            };
            if let Some(eb) = &embedded_bytes {
                if eb.len() as u64 > opts.max_source_bytes {
                    diags.warning(
                        codes::SOURCE_TOO_LARGE,
                        format!("embedded text of {} bytes exceeds max_source_bytes {}; skipped text candidate", eb.len(), opts.max_source_bytes),
                        Some(repo_path.clone()),
                    );
                    embedded_bytes = None;
                }
            }

            let chosen: Option<(Vec<u8>, SourceOrigin)> = match opts.source_preference {
                SourcePreference::RepositoryThenEmbedded => repo_bytes
                    .map(|b| (b, SourceOrigin::RepositorySource))
                    .or_else(|| embedded_bytes.map(|b| (b, SourceOrigin::EmbeddedText))),
                SourcePreference::EmbeddedThenRepository => embedded_bytes
                    .map(|b| (b, SourceOrigin::EmbeddedText))
                    .or_else(|| repo_bytes.map(|b| (b, SourceOrigin::RepositorySource))),
                SourcePreference::RepositoryOnly => {
                    repo_bytes.map(|b| (b, SourceOrigin::RepositorySource))
                }
                SourcePreference::EmbeddedOnly => {
                    embedded_bytes.map(|b| (b, SourceOrigin::EmbeddedText))
                }
            };

            let Some((content, source_origin)) = chosen else {
                diags.warning(
                    codes::SOURCE_MISSING,
                    format!(
                        "no source bytes available under {:?}; document skipped",
                        opts.source_preference
                    ),
                    Some(repo_path.clone()),
                );
                meta_acc.documents_skipped += 1;
                continue;
            };

            let binary_prefix_len = content.len().min(8192);
            if content[..binary_prefix_len].contains(&0) {
                diags.info(
                    codes::SOURCE_BINARY_SKIPPED,
                    "NUL byte in first 8192 source bytes; binary file skipped",
                    Some(repo_path.clone()),
                );
                meta_acc.documents_skipped += 1;
                continue;
            }

            if content.len() > u32::MAX as usize {
                diags.warning(
                    codes::SOURCE_TOO_LARGE,
                    "source exceeds u32 raw_len limit; skipped",
                    Some(repo_path.clone()),
                );
                meta_acc.documents_skipped += 1;
                continue;
            }

            let blob = BlobId::from_content(&content);
            let hash_hex = blob.hex();
            let hash_relation = match &file.blob_id {
                Some(h) if h.eq_ignore_ascii_case(&hash_hex) => HashRelation::MatchedCompilerText,
                Some(_) => HashRelation::MismatchWithCompilerText,
                None => HashRelation::NoCompilerTextHash,
            };
            let hash_matches_embedded = match hash_relation {
                HashRelation::MatchedCompilerText => Some(true),
                HashRelation::MismatchWithCompilerText => Some(false),
                HashRelation::NoCompilerTextHash => None,
            };

            if hash_relation == HashRelation::MismatchWithCompilerText {
                meta_acc.stale_source_documents += 1;
                diags.warning(
                    codes::SOURCE_HASH_MISMATCH,
                    format!(
                        "indexed source BLAKE3-16 ({hash_hex}) differs from compiler embedded text hash ({}); positions verified/re-anchored rather than assumed exact",
                        file.blob_id.as_deref().unwrap_or("")
                    ),
                    Some(repo_path.clone()),
                );
            }

            let lang = lang_of(&file.language, &repo_path);
            if lang == Lang::Unknown {
                diags.info(
                    codes::UNKNOWN_LANGUAGE,
                    format!("language {:?} and extension mapped to Lang::Unknown", file.language),
                    Some(repo_path.clone()),
                );
            }

            let assume_compiler_fresh = matches!(source_origin, SourceOrigin::EmbeddedText)
                || hash_relation == HashRelation::MatchedCompilerText;

            let line_map = LineMap::new(&content);
            let mut placer = DocPlacer::new(&content, &line_map, opts, assume_compiler_fresh, stale_policy(opts));

            let built = build_document_facts(
                index,
                file,
                &repo_path,
                &content,
                &line_map,
                &mut placer,
                &strip_roots,
                opts,
                &mut diags,
            );
            relationships_truncated_any |= built.relationships_truncated;

            let compact_empty = built
                .nodes
                .iter()
                .filter(|n| n.compact_key.is_empty())
                .count()
                + built
                    .refs
                    .iter()
                    .filter(|r| r.compact_key.is_empty())
                    .count();
            let mut precision = PositionExactness {
                emitted_byte_offsets_exact: true,
                compiler_positions_intact: false,
                hash_matches_embedded_text: hash_matches_embedded,
                reanchored_occurrences: placer.reanchored as u32,
                omitted_unverified_occurrences: placer.omitted as u32,
                ambiguous_reanchor_omitted: placer.ambiguous_omitted as u32,
                range_conversion_errors: (placer.range_out_of_bounds + placer.conversion_failed) as u32,
                compact_empty_key_slots: compact_empty as u32,
                compact_contains_reanchored_keys: compact_has_reanchored(&built),
                compact_contains_span_keys: compact_has_span_keys(&built),
            };
            precision.compiler_positions_intact = hash_relation != HashRelation::MismatchWithCompilerText
                && placer.reanchored == 0
                && placer.omitted == 0;

            if placer.reanchored > 0 {
                diags.emit_counted(
                    DiagnosticSeverity::Warning,
                    codes::SOURCE_STALE_REANCHORED,
                    "occurrences re-anchored to unique identifier tokens in diverged source; position_basis marked TokenReanchored",
                    Some(repo_path.clone()),
                    None,
                    placer.reanchored as u64,
                );
            }
            if placer.stale_dropped > 0 {
                diags.emit_counted(
                    DiagnosticSeverity::Warning,
                    codes::SOURCE_STALE_DROPPED,
                    "compiler ranges did not match source token text; positions omitted from graph/legacy rather than guessed",
                    Some(repo_path.clone()),
                    None,
                    placer.stale_dropped as u64,
                );
            }
            if placer.ambiguous_omitted > 0 {
                diags.emit_counted(
                    DiagnosticSeverity::Warning,
                    codes::SOURCE_AMBIGUOUS_REANCHOR_DROPPED,
                    "token re-anchor found tied/nearby duplicate identifier candidates; omitted rather than guessing target",
                    Some(repo_path.clone()),
                    None,
                    placer.ambiguous_omitted as u64,
                );
            }
            if placer.range_out_of_bounds > 0 {
                diags.emit_counted(
                    DiagnosticSeverity::Warning,
                    codes::SOURCE_RANGE_OUT_OF_BOUNDS,
                    "compiler range out of bounds on indexed source; omitted",
                    Some(repo_path.clone()),
                    None,
                    placer.range_out_of_bounds as u64,
                );
            }
            if placer.conversion_failed > 0 {
                diags.emit_counted(
                    DiagnosticSeverity::Warning,
                    codes::SOURCE_POSITION_CONVERSION_FAILED,
                    "compiler position could not be converted to byte offsets on source (encoding/boundary); omitted",
                    Some(repo_path.clone()),
                    None,
                    placer.conversion_failed as u64,
                );
            }
            if hash_relation == HashRelation::NoCompilerTextHash && placer.token_mismatches > 0 {
                diags.emit_counted(
                    DiagnosticSeverity::Warning,
                    codes::SOURCE_TOKEN_MISMATCH,
                    "compiler range text did not equal expected symbol identifier on source without embedded hash",
                    Some(repo_path.clone()),
                    None,
                    placer.token_mismatches as u64,
                );
            }

            let compact_compiler = CompilerDoc {
                node_keys: built.nodes.iter().map(|n| n.compact_key.clone()).collect(),
                ref_keys: built.refs.iter().map(|r| r.compact_key.clone()).collect(),
            };
            let metadata = CompilerMetadata {
                schema_version: METADATA_SCHEMA_VERSION,
                index_format: index.metadata.format.unwrap_or(indexio_scip::IndexFormat::Scip),
                indexer_name: index.metadata.tool.as_ref().map(|t| t.name.clone()),
                indexer_version: index
                    .metadata
                    .tool
                    .as_ref()
                    .and_then(|t| t.version.clone()),
                source_origin,
                hash_relation,
                embedded_blob_id: file.blob_id.clone(),
                indexed_blob_id: hash_hex,
                position_encoding: file.position_encoding,
                precision,
                symbols: built.symbols,
                nodes: built.nodes,
                refs: built.refs,
                relationships: built.relationships,
            };

            let artifact = ExtractedArtifact {
                ngrams: extract_grams(&content, &opts.common_grams),
                symbols: built.legacy_symbols,
                calls: built.legacy_calls,
                raw_len: content.len() as u32,
                lang,
                graph: built.graph,
            };
            let has_graph = !artifact.graph.nodes.is_empty()
                || !artifact.graph.refs.is_empty()
                || !artifact.graph.imports.is_empty();

            let meta = DocMeta {
                blob,
                repo_id: opts.repo_id,
                path: repo_path,
                lang,
                raw_len: content.len() as u32,
            };

            match source_origin {
                SourceOrigin::RepositorySource => meta_acc.documents_from_repository += 1,
                SourceOrigin::EmbeddedText => meta_acc.documents_from_embedded_text += 1,
            }
            if placer.reanchored > 0 {
                meta_acc.reanchored_documents += 1;
            }
            meta_acc.reanchored_occurrences_total += placer.reanchored as u64;
            meta_acc.omitted_unverified_occurrences_total += placer.omitted as u64;

            planned.push(PlannedDoc {
                meta,
                content,
                artifact,
                has_graph,
                compiler: Some(compact_compiler),
                metadata,
            });
        }

        // Deterministic dedup of colliding normalized meta.path entries.
        planned.sort_by(|a, b| {
            a.meta
                .path
                .cmp(&b.meta.path)
                .then_with(|| origin_rank(a).cmp(&origin_rank(b)))
                .then_with(|| a.meta.blob.cmp(&b.meta.blob))
        });
        let mut unique: Vec<PlannedDoc> = Vec::with_capacity(planned.len());
        let mut last_path: Option<String> = None;
        for p in planned {
            if last_path.as_deref() == Some(p.meta.path.as_str()) {
                meta_acc.duplicate_documents_collapsed += 1;
                diags.warning(
                    codes::DUPLICATE_DOCUMENT_PATH,
                    "multiple compiler FileRecords normalized to same repo path; kept first deterministic record",
                    Some(p.meta.path.clone()),
                );
                continue;
            }
            last_path = Some(p.meta.path.clone());
            unique.push(p);
        }
        unique.sort_by(|a, b| (a.meta.repo_id, &a.meta.path).cmp(&(b.meta.repo_id, &b.meta.path)));

        let mut truncated_flag = relationships_truncated_any;
        for d in &unique {
            if d.metadata.precision.omitted_unverified_occurrences > 0 {
                truncated_flag = true;
            }
        }
        let plan_relationships: Vec<CompilerRelationship> = unique
            .iter()
            .flat_map(|d| d.metadata.relationships.iter().cloned())
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();

        meta_acc.documents_planned = unique.len();
        meta_acc.documents_skipped = meta_acc
            .files_in_index
            .saturating_sub(meta_acc.documents_planned);
        meta_acc.nodes_total = unique.iter().map(|d| d.artifact.graph.nodes.len() as u64).sum();
        meta_acc.refs_total = unique.iter().map(|d| d.artifact.graph.refs.len() as u64).sum();
        meta_acc.relationships_total = unique
            .iter()
            .map(|d| d.metadata.relationships.len() as u64)
            .sum();

        ImportPlan {
            schema_version: IMPORT_PLAN_SCHEMA_VERSION,
            planner_generation: opts.planner_generation,
            compact_key_policy: opts.compact_keys,
            repo_id: opts.repo_id,
            repo_root: opts
                .repo_root
                .as_ref()
                .map(|p| p.to_string_lossy().into_owned()),
            packages: index.packages.clone(),
            documents: unique,
            relationships: plan_relationships,
            metadata: meta_acc,
            diagnostics: diags.finish(),
            truncated: truncated_flag,
        }
    }
}

fn stale_policy(opts: &PlanOptions) -> StalePositionPolicy {
    opts.stale_position_policy
}

fn origin_rank(p: &PlannedDoc) -> u8 {
    match Some(p.metadata.source_origin) {
        Some(SourceOrigin::RepositorySource) => 0,
        Some(SourceOrigin::EmbeddedText) => 1,
        None => 2,
    }
}

struct DocPlacer<'a> {
    content: &'a [u8],
    line_map: &'a LineMap,
    assume_compiler_fresh: bool,
    stale_policy: StalePositionPolicy,
    max_token_matches: usize,
    max_token_cache_entries: usize,
    token_cache: BTreeMap<String, TokenSearch>,
    reanchored: usize,
    omitted: usize,
    ambiguous_omitted: usize,
    stale_dropped: usize,
    range_out_of_bounds: usize,
    conversion_failed: usize,
    token_mismatches: usize,
}

impl<'a> DocPlacer<'a> {
    fn new(
        content: &'a [u8],
        line_map: &'a LineMap,
        opts: &PlanOptions,
        assume_compiler_fresh: bool,
        stale_policy: StalePositionPolicy,
    ) -> Self {
        Self {
            content,
            line_map,
            assume_compiler_fresh,
            stale_policy,
            max_token_matches: opts.max_token_matches_per_symbol.max(1),
            max_token_cache_entries: opts.max_token_cache_entries,
            token_cache: BTreeMap::new(),
            reanchored: 0,
            omitted: 0,
            ambiguous_omitted: 0,
            stale_dropped: 0,
            range_out_of_bounds: 0,
            conversion_failed: 0,
            token_mismatches: 0,
        }
    }

    fn place_range(
        &mut self,
        range: &SourceRange,
        expected_token: Option<&str>,
    ) -> Option<(ByteSpan, PositionBasis)> {
        let span = match convert_source_range(self.line_map, self.content, range) {
            Ok(s) => s,
            Err(e) => {
                let is_bounds = matches!(e, PositionError::OutOfBounds(_));
                if is_bounds {
                    self.range_out_of_bounds += 1;
                } else {
                    self.conversion_failed += 1;
                }
                if self.assume_compiler_fresh {
                    self.omitted += 1;
                    self.stale_dropped += 1;
                    return None;
                }
                // Source freshness not proven: a shifted range can land past a
                // shorter line or beyond EOF. Re-anchor by verified token if unique.
                return self.reanchor_by_token(range.start_line, range.start_col, expected_token);
            }
        };

        if self.assume_compiler_fresh {
            return Some((span, PositionBasis::CompilerExact));
        }

        if span.start_line == span.end_line {
            let slice = &self.content[span.start_byte as usize..span.end_byte as usize];
            match expected_token.filter(|t| !t.is_empty()) {
                Some(tok) if slice == tok.as_bytes() => {
                    return Some((span, PositionBasis::CompilerExact));
                }
                Some(_) => {
                    self.token_mismatches += 1;
                }
                None => {}
            }
        }

        self.reanchor_by_token_with_col(range.start_line, span.start_col, expected_token)
    }

    fn reanchor_by_token(
        &mut self,
        orig_line: u32,
        orig_col_est: u32,
        expected_token: Option<&str>,
    ) -> Option<(ByteSpan, PositionBasis)> {
        self.reanchor_by_token_with_col(orig_line, orig_col_est, expected_token)
    }

    fn reanchor_by_token_with_col(
        &mut self,
        orig_line: u32,
        orig_col: u32,
        expected_token: Option<&str>,
    ) -> Option<(ByteSpan, PositionBasis)> {
        match self.stale_policy {
            StalePositionPolicy::DropUnverified => {
                self.omitted += 1;
                self.stale_dropped += 1;
                None
            }
            StalePositionPolicy::ReanchorByToken => {
                let tok = match expected_token.filter(|t| !t.is_empty()) {
                    Some(t) => t,
                    None => {
                        self.omitted += 1;
                        self.stale_dropped += 1;
                        return None;
                    }
                };
                let search = match self.token_cache.get(tok) {
                    Some(s) => s.clone(),
                    None => {
                        let s = find_token_candidates(
                            self.line_map,
                            self.content,
                            tok,
                            self.max_token_matches,
                        );
                        if self.token_cache.len() < self.max_token_cache_entries {
                            self.token_cache.insert(tok.to_string(), s.clone());
                        }
                        s
                    }
                };
                match choose_reanchor(&search, orig_line, orig_col) {
                    Some(tm) => {
                        self.reanchored += 1;
                        let byte_len = tm.end_byte.saturating_sub(tm.start_byte);
                        Some((
                            ByteSpan {
                                start_line: tm.line,
                                start_col: tm.col,
                                end_line: tm.line,
                                end_col: tm.col.saturating_add(byte_len),
                                start_byte: tm.start_byte,
                                end_byte: tm.end_byte,
                            },
                            PositionBasis::TokenReanchored,
                        ))
                    }
                    None => {
                        self.omitted += 1;
                        self.ambiguous_omitted += 1;
                        self.stale_dropped += 1;
                        None
                    }
                }
            }
        }
    }

    fn convert_enclosing(&self, range: &SourceRange) -> Option<ByteSpan> {
        convert_source_range(self.line_map, self.content, range).ok()
    }
}

struct BuiltFacts {
    graph: FileGraph,
    legacy_symbols: Vec<SymbolRec>,
    legacy_calls: Vec<CallRec>,
    symbols: Vec<CompilerSymbolInfo>,
    nodes: Vec<CompilerNodeInfo>,
    refs: Vec<CompilerRefInfo>,
    relationships: Vec<CompilerRelationship>,
    relationships_truncated: bool,
}

fn compact_key_for(
    key: &str,
    origin: CompilerKeyOrigin,
    basis: PositionBasis,
    policy: &CompactKeyPolicy,
) -> String {
    let pos_ok = basis == PositionBasis::CompilerExact || policy.include_token_reanchored_keys;
    let origin_ok = origin != CompilerKeyOrigin::LsifRangeSpan || policy.include_span_keys;
    if pos_ok && origin_ok && !key.is_empty() {
        key.to_string()
    } else {
        String::new()
    }
}

fn compact_has_reanchored(b: &BuiltFacts) -> bool {
    b.nodes
        .iter()
        .any(|n| !n.compact_key.is_empty() && n.position_basis == PositionBasis::TokenReanchored)
        || b.refs
            .iter()
            .any(|r| !r.compact_key.is_empty() && r.position_basis == PositionBasis::TokenReanchored)
}

fn compact_has_span_keys(b: &BuiltFacts) -> bool {
    b.nodes
        .iter()
        .any(|n| !n.compact_key.is_empty() && n.key_origin == CompilerKeyOrigin::LsifRangeSpan)
        || b.refs
            .iter()
            .any(|r| !r.compact_key.is_empty() && r.key_origin == CompilerKeyOrigin::LsifRangeSpan)
}

fn to_indexio_kind(k: indexio_scip::SymbolKind) -> SymbolKind {
    SymbolKind::from_u8(indexio_scip::projection::to_indexio_symbol_kind(k).as_u8())
}

fn lang_of(language: &str, path: &str) -> Lang {
    let l = Lang::from_name(language);
    if l != Lang::Unknown {
        l
    } else {
        Lang::from_path(path)
    }
}

struct NodeCandidate {
    key: String,
    span: ByteSpan,
    basis: PositionBasis,
    contain_start: u32,
    contain_end: u32,
    enclosing_key: Option<String>,
    display_name: String,
    qualified_name: String,
    kind: SymbolKind,
    compiler_kind: indexio_scip::SymbolKind,
    signature: String,
    param_count: u32,
    flags: u32,
    scope: String,
    bare_name_for_caller: String,
}

struct RefCandidate {
    target_key: String,
    span: ByteSpan,
    basis: PositionBasis,
    from_local: Option<u32>,
    target_local: Option<u32>,
    kind: RefKind,
    name: String,
    qualifier: String,
    flags: u32,
    target_package_key: Option<String>,
    target_defining_files: Vec<String>,
    target_key_origin: CompilerKeyOrigin,
    is_call_candidate: bool,
    callee_name: String,
}

fn is_type_like_compiler_kind(k: indexio_scip::SymbolKind) -> bool {
    matches!(
        to_indexio_kind(k),
        SymbolKind::Struct
            | SymbolKind::Class
            | SymbolKind::Enum
            | SymbolKind::Trait
            | SymbolKind::Interface
            | SymbolKind::Type
    )
}

fn is_callable_compiler_kind(k: indexio_scip::SymbolKind) -> bool {
    use indexio_scip::SymbolKind as K;
    matches!(
        k,
        K::Function
            | K::Method
            | K::Constructor
            | K::TraitMethod
            | K::ProtocolMethod
            | K::AbstractMethod
            | K::StaticMethod
            | K::MethodSpecification
            | K::Getter
            | K::Setter
            | K::Accessor
    )
}

fn is_param_compiler_kind(k: indexio_scip::SymbolKind) -> bool {
    use indexio_scip::SymbolKind as K;
    matches!(k, K::Parameter | K::SelfParameter | K::MethodReceiver)
}

fn clean_sig(sig: &str) -> String {
    let s: String = sig.split_whitespace().collect::<Vec<_>>().join(" ");
    if s.len() <= 240 {
        s
    } else {
        let mut end = 240;
        while end > 0 && !s.is_char_boundary(end) {
            end -= 1;
        }
        s[..end].to_string()
    }
}

fn bare_segment(name: &str) -> String {
    let after_scope = name.rsplit("::").next().unwrap_or(name);
    after_scope
        .rsplit(['.', '#', '/', '!'])
        .next()
        .filter(|s| !s.is_empty())
        .unwrap_or(after_scope)
        .trim_matches('`')
        .to_string()
}

fn qualifier_of(sym: &SymbolRecord) -> String {
    if let Some(sc) = &sym.scip_symbol {
        let non_param: Vec<&indexio_scip::ScipDescriptor> = sc
            .descriptors
            .iter()
            .filter(|d| d.suffix != indexio_scip::DescriptorSuffix::Parameter)
            .collect();
        if non_param.len() >= 2 {
            return non_param[non_param.len() - 2].name.clone();
        }
        if let Some(p) = &sc.package {
            if !p.name.is_empty() {
                return p.name.clone();
            }
        }
    }
    String::new()
}

fn scope_of_symbol(key: &str, index: &indexio_scip::NormalizedIndex) -> String {
    let mut chain = Vec::new();
    let mut seen = BTreeSet::new();
    let mut cur = index
        .symbol(key)
        .and_then(|s| s.enclosing_symbol.clone());
    while let Some(k) = cur {
        if !seen.insert(k.clone()) || chain.len() >= 32 {
            break;
        }
        if let Some(s) = index.symbol(&k) {
            chain.push(s.display_name.clone());
            cur = s.enclosing_symbol.clone();
        } else {
            break;
        }
    }
    chain.iter().rev().cloned().collect::<Vec<_>>().join("::")
}

fn cap_docs(docs: &[String], max_bytes: usize) -> Vec<String> {
    let mut out = Vec::new();
    let mut total = 0usize;
    for d in docs {
        if total + d.len() > max_bytes {
            break;
        }
        total += d.len();
        out.push(d.clone());
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn build_document_facts(
    index: &indexio_scip::NormalizedIndex,
    file: &indexio_scip::FileRecord,
    repo_path: &str,
    _content: &[u8],
    _line_map: &LineMap,
    placer: &mut DocPlacer<'_>,
    strip_roots: &[PathBuf],
    opts: &PlanOptions,
    diags: &mut PlanDiags,
) -> BuiltFacts {
    let mut missing_symbol_keys: BTreeSet<String> = BTreeSet::new();

    // Nodes from verified definitions, deduped by (start_byte, end_byte, key).
    let mut node_map: BTreeMap<(u32, u32, String), NodeCandidate> = BTreeMap::new();
    for occ in &file.occurrences {
        if !occ.roles.is_definition || occ.symbol_key.is_empty() {
            continue;
        }
        let sym = index.symbol(&occ.symbol_key);
        if sym.is_none() {
            missing_symbol_keys.insert(occ.symbol_key.clone());
        }
        let expected_token = sym
            .map(|s| s.display_name.as_str())
            .filter(|s| !s.is_empty() && !s.chars().any(char::is_whitespace));
        let Some((span, basis)) = placer.place_range(&occ.range, expected_token) else {
            continue;
        };

        let enc_range: Option<SourceRange> = occ.enclosing_range.or_else(|| {
            sym.and_then(|s| {
                s.definitions
                    .iter()
                    .find(|d| {
                        normalize_plain_relative(&d.path)
                            .map(|p| p == repo_path)
                            .unwrap_or(false)
                    })
                    .and_then(|d| d.full_range.or(Some(d.range)))
            })
        });
        let contain = enc_range
            .as_ref()
            .and_then(|er| placer.convert_enclosing(er))
            .filter(|er| er.start_byte <= span.start_byte && er.end_byte >= span.end_byte)
            .map(|er| (er.start_byte, er.end_byte))
            .unwrap_or((span.start_byte, span.end_byte));

        let (display_name, qualified_name, kind, compiler_kind, signature, param_count, mut flags, enclosing_key) =
            match sym {
                Some(s) => {
                    let idx_kind = to_indexio_kind(s.kind);
                    let sig = s
                        .signature
                        .as_deref()
                        .or(s.detail.as_deref())
                        .map(clean_sig)
                        .unwrap_or_default();
                    let pc = indexio_scip::projection::param_count_from_signature(
                        &sig,
                        indexio_scip::projection::IndexioSymbolKind::from_u8(idx_kind.as_u8()),
                    );
                    let mut fl = 0u32;
                    if s.scip_symbol.as_ref().is_some_and(|sc| !sc.is_local) {
                        fl |= NODE_FLAG_EXPORTED;
                    }
                    if sig.starts_with("async ") || sig.contains(" async ") {
                        fl |= NODE_FLAG_ASYNC;
                    }
                    if matches!(idx_kind, SymbolKind::Fn | SymbolKind::Method) && sig.contains('<') {
                        fl |= NODE_FLAG_GENERIC;
                    }
                    if matches!(
                        s.kind,
                        indexio_scip::SymbolKind::StaticMethod
                            | indexio_scip::SymbolKind::StaticField
                            | indexio_scip::SymbolKind::StaticProperty
                            | indexio_scip::SymbolKind::Constant
                    ) {
                        fl |= NODE_FLAG_STATIC;
                    }
                    let encl = s.enclosing_symbol.clone();
                    (
                        s.display_name.clone(),
                        if s.qualified_name.is_empty() {
                            s.display_name.clone()
                        } else {
                            s.qualified_name.clone()
                        },
                        idx_kind,
                        s.kind,
                        sig,
                        pc,
                        fl,
                        encl,
                    )
                }
                None => (
                    bare_segment(&occ.symbol_key),
                    bare_segment(&occ.symbol_key),
                    SymbolKind::Var,
                    indexio_scip::SymbolKind::Unknown,
                    String::new(),
                    0,
                    0,
                    None,
                ),
            };
        if occ.roles.is_test {
            flags |= NODE_FLAG_TEST;
        }
        let bare_for_caller = bare_segment(&display_name);
        let scope = scope_of_symbol(&occ.symbol_key, index);

        let cand = NodeCandidate {
            key: occ.symbol_key.clone(),
            span,
            basis,
            contain_start: contain.0,
            contain_end: contain.1,
            enclosing_key,
            display_name,
            qualified_name,
            kind,
            compiler_kind,
            signature,
            param_count,
            flags,
            scope,
            bare_name_for_caller: bare_for_caller,
        };

        node_map
            .entry((span.start_byte, span.end_byte, occ.symbol_key.clone()))
            .and_modify(|existing| {
                if existing.basis == PositionBasis::TokenReanchored
                    && basis == PositionBasis::CompilerExact
                {
                    existing.basis = PositionBasis::CompilerExact;
                }
            })
            .or_insert(cand);
    }

    let mut nodes_sorted: Vec<NodeCandidate> = node_map.into_values().collect();
    nodes_sorted.sort_by_key(|n| (n.span.start_byte, n.span.end_byte, n.key.clone()));

    let mut indices_by_key: BTreeMap<String, Vec<u32>> = BTreeMap::new();
    for (i, n) in nodes_sorted.iter().enumerate() {
        indices_by_key.entry(n.key.clone()).or_default().push(i as u32);
    }

    let mut multi_def_keys_in_file: usize = 0;
    for (k, idxs) in &indices_by_key {
        if idxs.len() > 1 {
            let _ = k;
            multi_def_keys_in_file += 1;
        }
    }

    // Innermost enclosing node intervals for from_local lookup.
    let mut interval_order: Vec<usize> = (0..nodes_sorted.len()).collect();
    interval_order.sort_by(|&a, &b| {
        (nodes_sorted[a].contain_start, std::cmp::Reverse(nodes_sorted[a].contain_end), a)
            .cmp(&(nodes_sorted[b].contain_start, std::cmp::Reverse(nodes_sorted[b].contain_end), b))
    });
    let sorted_starts: Vec<u32> = interval_order
        .iter()
        .map(|&i| nodes_sorted[i].contain_start)
        .collect();

    let find_enclosing_node = |start_byte: u32, end_byte: u32| -> Option<u32> {
        let hi = sorted_starts.partition_point(|&s| s <= start_byte);
        let mut best: Option<(usize, u32, u32)> = None; // (node_idx, span_len, cont_start)
        for pos in (0..hi).rev().take(512) {
            let idx = interval_order[pos];
            let n = &nodes_sorted[idx];
            if n.contain_start <= start_byte && n.contain_end >= end_byte {
                let span_len = n.contain_end.saturating_sub(n.contain_start);
                let better = match best {
                    None => true,
                    Some((_, best_len, best_start)) => {
                        n.contain_start > best_start
                            || (n.contain_start == best_start && span_len < best_len)
                    }
                };
                if better {
                    best = Some((idx, span_len, n.contain_start));
                }
            }
        }
        best.map(|(i, _, _)| i as u32)
    };

    let mut graph_nodes: Vec<GraphNode> = Vec::with_capacity(nodes_sorted.len());
    for (i, n) in nodes_sorted.iter().enumerate() {
        let parent = n
            .enclosing_key
            .as_ref()
            .and_then(|ek| {
                indices_by_key
                    .get(ek)
                    .and_then(|v| if v.len() == 1 { v.first().copied() } else { None })
            })
            .filter(|&p| p != i as u32);
        graph_nodes.push(GraphNode {
            parent,
            name: n.display_name.clone(),
            qualified_name: n.qualified_name.clone(),
            kind: n.kind,
            start_byte: n.span.start_byte,
            end_byte: n.span.end_byte,
            start_line: n.span.start_line_1based(),
            end_line: n.span.end_line_1based(),
            col: n.span.start_col,
            end_col: n.span.end_col,
            signature: n.signature.clone(),
            param_count: n.param_count,
            flags: n.flags,
        });
    }

    let mut refs_map: BTreeMap<(u32, u32, String), RefCandidate> = BTreeMap::new();
    let mut ambiguous_target_local_refs = 0usize;
    for occ in &file.occurrences {
        if occ.roles.is_definition || occ.roles.is_declaration || occ.symbol_key.is_empty() {
            continue;
        }
        let sym = index.symbol(&occ.symbol_key);
        if sym.is_none() {
            missing_symbol_keys.insert(occ.symbol_key.clone());
        }
        let expected_token = sym
            .map(|s| s.display_name.as_str())
            .filter(|s| !s.is_empty() && !s.chars().any(char::is_whitespace));
        let Some((span, basis)) = placer.place_range(&occ.range, expected_token) else {
            continue;
        };

        let from_local = find_enclosing_node(span.start_byte, span.end_byte).filter(|&l| {
            let n = &nodes_sorted[l as usize];
            n.span.start_byte != span.start_byte || n.span.end_byte != span.end_byte
        });

        let target_indices = indices_by_key.get(&occ.symbol_key);
        let target_local = target_indices
            .and_then(|v| if v.len() == 1 { v.first().copied() } else { None });
        if target_indices.is_some_and(|v| v.len() > 1) {
            ambiguous_target_local_refs += 1;
        }

        let (ref_kind, name, qualifier, flags, compiler_kind, pkg_key, callee_name) =
            match sym {
                Some(s) => {
                    let rk = if is_type_like_compiler_kind(s.kind) {
                        RefKind::Type
                    } else {
                        RefKind::Value
                    };
                    let mut fl = 0u32;
                    if s.kind == indexio_scip::SymbolKind::Constructor {
                        fl |= REF_FLAG_CONSTRUCTOR;
                    }
                    if s.kind == indexio_scip::SymbolKind::Macro {
                        fl |= REF_FLAG_MACRO;
                    }
                    let q = qualifier_of(s);
                    if s.kind == indexio_scip::SymbolKind::Method && !q.is_empty() {
                        fl |= REF_FLAG_METHOD;
                    }
                    (
                        rk,
                        s.display_name.clone(),
                        q,
                        fl,
                        s.kind,
                        s.package_key.clone(),
                        bare_segment(&s.display_name),
                    )
                }
                None => (
                    RefKind::Value,
                    bare_segment(&occ.symbol_key),
                    String::new(),
                    0,
                    indexio_scip::SymbolKind::Unknown,
                    None,
                    bare_segment(&occ.symbol_key),
                ),
            };

        let target_files: BTreeSet<String> = sym
            .into_iter()
            .flat_map(|s| s.definitions.iter())
            .filter_map(|loc| {
                normalize_repo_relative(
                    &loc.path,
                    None,
                    strip_roots,
                    opts.max_path_bytes,
                )
                .ok()
                .or_else(|| normalize_plain_relative(&loc.path).ok())
            })
            .collect();

        let is_call_candidate = is_callable_compiler_kind(compiler_kind);
        let cand = RefCandidate {
            target_key: occ.symbol_key.clone(),
            span,
            basis,
            from_local,
            target_local,
            kind: ref_kind,
            name,
            qualifier,
            flags,
            target_package_key: pkg_key,
            target_defining_files: target_files.into_iter().collect(),
            target_key_origin: key_origin_of(sym, &occ.symbol_key),
            is_call_candidate,
            callee_name,
        };

        refs_map
            .entry((span.start_byte, span.end_byte, occ.symbol_key.clone()))
            .and_modify(|existing| {
                if existing.basis == PositionBasis::TokenReanchored
                    && basis == PositionBasis::CompilerExact
                {
                    existing.basis = PositionBasis::CompilerExact;
                }
            })
            .or_insert(cand);
    }

    let mut graph_refs: Vec<GraphRef> = Vec::new();
    let mut compiler_refs: Vec<CompilerRefInfo> = Vec::new();
    let mut legacy_calls: Vec<CallRec> = Vec::new();

    for rc in refs_map.into_values() {
        let ref_idx = graph_refs.len() as u32;
        let source_compiler_key = rc
            .from_local
            .and_then(|l| graph_node_key_at(&nodes_sorted, l));
        let is_call = rc.is_call_candidate;
        if is_call {
            legacy_calls.push(CallRec {
                callee: rc.callee_name.clone(),
                caller: rc
                    .from_local
                    .map(|l| nodes_sorted[l as usize].bare_name_for_caller.clone())
                    .unwrap_or_default(),
                line: rc.span.start_line_1based(),
            });
        }
        graph_refs.push(GraphRef {
            kind: rc.kind,
            from_local: rc.from_local,
            name: rc.name,
            qualifier: rc.qualifier,
            import_alias: None,
            target_local: rc.target_local,
            line: rc.span.start_line_1based(),
            col: rc.span.start_col,
            end_col: rc.span.end_col,
            arg_count: 0,
            flags: rc.flags,
        });
        let compact_ref_key = compact_key_for(&rc.target_key, rc.target_key_origin, rc.basis, &opts.compact_keys);
        compiler_refs.push(CompilerRefInfo {
            ref_local: ref_idx,
            target_compiler_key: rc.target_key,
            compact_key: compact_ref_key,
            source_compiler_key,
            source_local_node: rc.from_local,
            target_local_node: rc.target_local,
            target_package_key: rc.target_package_key,
            target_defining_files: rc.target_defining_files,
            key_origin: rc.target_key_origin,
            position_basis: rc.basis,
            is_call_candidate: is_call,
        });
    }
    legacy_calls.sort_by(|a, b| {
        (a.line, &a.callee, &a.caller).cmp(&(b.line, &b.callee, &b.caller))
    });

    // Imports from verified import-role occurrences.
    let mut import_map: BTreeMap<(u32, u32, String, String), GraphImport> = BTreeMap::new();
    for occ in &file.occurrences {
        if !occ.roles.is_import || occ.roles.is_definition {
            continue;
        }
        let sym = index.symbol(&occ.symbol_key);
        let expected_token = sym
            .map(|s| s.display_name.as_str())
            .filter(|s| !s.is_empty());
        if let Some((span, _)) = placer.place_range(&occ.range, expected_token) {
            let name = sym.map(|s| s.display_name.clone()).unwrap_or_else(|| bare_segment(&occ.symbol_key));
            let module = sym
                .and_then(|s| s.package_key.as_ref())
                .and_then(|pk| index.package(pk))
                .map(|p| p.name.clone())
                .unwrap_or_default();
            let gi = GraphImport {
                module,
                imported_name: name.clone(),
                local_alias: name,
                line: span.start_line_1based(),
                col: span.start_col,
                flags: 0,
            };
            import_map.insert(
                (gi.line, gi.col, gi.module.clone(), gi.imported_name.clone()),
                gi,
            );
        }
    }
    let imports: Vec<GraphImport> = import_map.into_values().collect();

    // Legacy SymbolRec outline (dedup by (line, col, name, kind); positions verified).
    let mut legacy_map: BTreeMap<(u32, u32, String, u8), SymbolRec> = BTreeMap::new();
    for n in &nodes_sorted {
        if is_param_compiler_kind(n.compiler_kind) {
            continue;
        }
        if !opts.include_local_var_symbols
            && matches!(n.compiler_kind, indexio_scip::SymbolKind::Variable)
        {
            continue;
        }
        let rec = SymbolRec {
            name: n.display_name.clone(),
            kind: n.kind,
            line: n.span.start_line_1based(),
            col: n.span.start_col,
            scope: n.scope.clone(),
        };
        legacy_map
            .entry((rec.line, rec.col, rec.name.clone(), rec.kind.as_u8()))
            .or_insert(rec);
    }
    let legacy_symbols: Vec<SymbolRec> = legacy_map.into_values().collect();

    // Symbol table for CompilerDoc: node symbols + ref target symbols.
    let defined_keys: BTreeSet<String> = nodes_sorted.iter().map(|n| n.key.clone()).collect();
    let mut all_keys: BTreeSet<String> = defined_keys.clone();
    for r in &compiler_refs {
        all_keys.insert(r.target_compiler_key.clone());
        if let Some(sk) = &r.source_compiler_key {
            all_keys.insert(sk.clone());
        }
    }

    let mut compiler_symbols: BTreeMap<String, CompilerSymbolInfo> = BTreeMap::new();
    for k in all_keys {
        let sym = index.symbol(&k);
        if sym.is_none() {
            missing_symbol_keys.insert(k.clone());
        }
        compiler_symbols.insert(k.clone(), build_compiler_symbol(sym, &k, defined_keys.contains(&k), opts));
    }

    let key_to_sym_idx: BTreeMap<String, u32> = compiler_symbols
        .keys()
        .enumerate()
        .map(|(i, k)| (k.clone(), i as u32))
        .collect();

    let mut compiler_nodes: Vec<CompilerNodeInfo> = Vec::with_capacity(nodes_sorted.len());
    for (i, n) in nodes_sorted.iter().enumerate() {
        let origin = key_origin_of(index.symbol(&n.key), &n.key);
        let compact_key = compact_key_for(&n.key, origin, n.basis, &opts.compact_keys);
        compiler_nodes.push(CompilerNodeInfo {
            node_local: i as u32,
            compiler_key: n.key.clone(),
            compact_key,
            key_origin: origin,
            symbol_index: key_to_sym_idx.get(&n.key).copied().unwrap_or(0),
            position_basis: n.basis,
        });
    }

    // Relationships for symbols defined in this document (deduped/sorted).
    let mut rel_set: BTreeSet<CompilerRelationship> = BTreeSet::new();
    let max_rels = opts.max_relationships_per_doc;
    let mut rel_limited = false;
    'outer: for key in &defined_keys {
        if let Some(s) = index.symbol(key) {
            for r in &s.relationships {
                let mut emit = |kind: CompilerRelationshipKind| {
                    if rel_set.len() >= max_rels && !rel_set.contains(&CompilerRelationship {
                        source_compiler_key: key.clone(),
                        target_compiler_key: r.target.clone(),
                        kind,
                    }) {
                        rel_limited = true;
                        return false;
                    }
                    rel_set.insert(CompilerRelationship {
                        source_compiler_key: key.clone(),
                        target_compiler_key: r.target.clone(),
                        kind,
                    });
                    true
                };
                if r.is_implementation && !emit(CompilerRelationshipKind::Implementation) {
                    break 'outer;
                }
                if r.is_reference && !emit(CompilerRelationshipKind::Reference) {
                    break 'outer;
                }
                if r.is_type_definition && !emit(CompilerRelationshipKind::TypeDefinition) {
                    break 'outer;
                }
                if r.is_definition && !emit(CompilerRelationshipKind::Definition) {
                    break 'outer;
                }
            }
        }
    }
    if rel_limited {
        diags.warning(
            codes::RELATIONSHIP_LIMIT,
            format!("per-document compiler relationship limit of {max_rels} reached; truncated"),
            Some(repo_path.to_string()),
        );
    }

    let missing_count = missing_symbol_keys.len() as u64;
    diags.emit_counted(
        DiagnosticSeverity::Warning,
        codes::SYMBOL_METADATA_MISSING,
        "symbol key referenced by occurrences lacked SymbolRecord in index; fallback names used",
        Some(repo_path.to_string()),
        None,
        missing_count,
    );
    if multi_def_keys_in_file > 0 || ambiguous_target_local_refs > 0 {
        diags.info(
            codes::MULTIPLE_DEFINITIONS_SAME_FILE,
            format!(
                "{multi_def_keys_in_file} symbol(s) have multiple definition nodes in this file; ambiguous target_local left None for {ambiguous_target_local_refs} reference(s) while compiler keys remain exact"
            ),
            Some(repo_path.to_string()),
        );
    }

    BuiltFacts {
        graph: FileGraph {
            nodes: graph_nodes,
            refs: graph_refs,
            imports,
        },
        legacy_symbols,
        legacy_calls,
        symbols: compiler_symbols.into_values().collect(),
        nodes: compiler_nodes,
        refs: compiler_refs,
        relationships: rel_set.into_iter().collect(),
        relationships_truncated: rel_limited,
    }
}

fn graph_node_key_at(nodes: &[NodeCandidate], idx: u32) -> Option<String> {
    nodes.get(idx as usize).map(|n| n.key.clone())
}

fn key_origin_of(
    sym: Option<&SymbolRecord>,
    key: &str,
) -> CompilerKeyOrigin {
    CompilerKeyOrigin::from_record(sym, key)
}

fn build_compiler_symbol(
    sym: Option<&SymbolRecord>,
    key: &str,
    defined_in_doc: bool,
    opts: &PlanOptions,
) -> CompilerSymbolInfo {
    match sym {
        Some(s) => {
            let is_local = s.scip_symbol.as_ref().is_some_and(|sc| sc.is_local);
            CompilerSymbolInfo {
                compiler_key: s.key.clone(),
                raw_symbol: s.raw_symbol.clone(),
                key_origin: key_origin_of(Some(s), key),
                display_name: s.display_name.clone(),
                qualified_name: s.qualified_name.clone(),
                kind: to_indexio_kind(s.kind),
                compiler_kind: s.kind,
                raw_kind: s.raw_kind.clone(),
                package_key: s.package_key.clone(),
                monikers: s.monikers.clone(),
                scip_symbol: s.scip_symbol.clone(),
                is_local,
                defined_in_doc,
                documentation: if defined_in_doc || opts.include_referenced_symbol_docs {
                    cap_docs(&s.documentation, opts.max_doc_bytes_per_symbol)
                } else {
                    Vec::new()
                },
                signature: s.signature.clone(),
                signature_language: s.signature_language.clone(),
                deprecated: s.deprecated,
            }
        }
        None => CompilerSymbolInfo {
            compiler_key: key.to_string(),
            raw_symbol: key.to_string(),
            key_origin: key_origin_of(None, key),
            display_name: bare_segment(key),
            qualified_name: bare_segment(key),
            kind: SymbolKind::Var,
            compiler_kind: indexio_scip::SymbolKind::Unknown,
            raw_kind: None,
            package_key: None,
            monikers: Vec::new(),
            scip_symbol: None,
            is_local: false,
            defined_in_doc,
            documentation: Vec::new(),
            signature: None,
            signature_language: None,
            deprecated: false,
        },
    }
}
