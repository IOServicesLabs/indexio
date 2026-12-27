//! Standalone import planning from SCIP/LSIF `NormalizedIndex` (plus source
//! files) into real `indexio_types` prepared documents with aligned compact
//! storage `CompilerDoc` and separate rich `CompilerMetadata` for reporting.
//!
//! # Output types (no mirrors)
//! Uses the real crates directly:
//! - `indexio_types::{DocMeta, ExtractedArtifact, FileGraph, SymbolRec, CallRec,
//!   Lang, SymbolKind, RefKind, BlobId, CompilerDoc}` (re-exported at crate root)
//! - `indexio_core::grams::{extract, CommonGrams}` for ngrams (`options.common_grams`)
//! - `indexio_index::{ShardWriter, DocWriteOptions, ShardSet}` for storage I/O via
//!   `ShardWriterAdapter` / `CompilerDocWriter`.
//!
//! # Compact storage `CompilerDoc` vs rich `CompilerMetadata`
//! Storage `indexio_types::CompilerDoc` is `{ node_keys: Vec<String>, ref_keys:
//! Vec<String> }`, aligned 1:1 with `artifact.graph.nodes`/`refs` (`""` for
//! slots without persisted precise key facts). Non-empty `node_keys` entries
//! are indexed into shard `COMPILER_SYMBOL` postings by `ShardWriter`.
//!
//! - Default `PlanOptions::stale_position_policy` is `StalePositionPolicy::DropUnverified`
//!   so unverified/stale positions are omitted from `graph` rather than
//!   re-anchored by default.
//! - `CompactKeyPolicy` (default `include_token_reanchored_keys: false`,
//!   `include_span_keys: false`) ensures only verified `PositionBasis::CompilerExact`
//!   positions with real compiler/moniker identities contribute non-empty
//!   compact keys. Even if a caller opts into `ReanchorByToken` for reporting,
//!   re-anchored graph positions get `""` in compact `node_keys`/`ref_keys` by
//!   default (preserving 1:1 alignment) while their full details live in
//!   `CompilerMetadata`.
//! - `PlannedDoc.metadata: CompilerMetadata` carries provenance, hash/source
//!   relation, `PositionExactness` flags (computed by inspecting the actual
//!   compact arrays emitted), rich `CompilerSymbolInfo` (packages, monikers,
//!   SCIP descriptors, docs), per-node/ref caller/target keys, and symbol
//!   relationships. `ImportPlan.packages` and `ImportPlan.relationships` also
//!   expose rich package/relationship tables for reporting.

#![forbid(unsafe_code)]

use std::path::PathBuf;

pub mod codes;
pub mod metadata;
pub mod position;
pub mod repo_import;
pub mod sink;
pub mod source;
pub mod store;

mod plan;

pub use indexio_core::grams;
pub use indexio_types;
pub use indexio_types::{
    BlobId, CallRec, CompilerDoc, DocMeta, ExtractedArtifact, FileGraph, GraphImport, GraphNode,
    GraphRef, Lang, RefKind, SymbolKind, SymbolRec, NODE_FLAG_ASYNC, NODE_FLAG_EXPORTED,
    NODE_FLAG_GENERIC, NODE_FLAG_IMPL_BLOCK, NODE_FLAG_STATIC, NODE_FLAG_TEST, NODE_FLAG_TRAIT_IMPL,
    REF_FLAG_CONSTRUCTOR, REF_FLAG_MACRO, REF_FLAG_METHOD, REF_FLAG_SELF,
};

pub use indexio_scip::NormalizedIndex;
pub use plan::{
    CompactKeyPolicy, ImportPlan, ImportPlanner, PlanMetadata, PlanOptions, PlannedDoc,
    SourcePreference, StalePositionPolicy, DEFAULT_PLANNER_GENERATION, IMPORT_PLAN_SCHEMA_VERSION,
};

pub use metadata::{
    CompilerKeyOrigin, CompilerMetadata, CompilerNodeInfo, CompilerRefInfo, CompilerRelationship,
    CompilerRelationshipKind, CompilerSymbolInfo, HashRelation, PositionBasis, PositionExactness,
    SourceOrigin, METADATA_SCHEMA_VERSION,
};
pub use repo_import::{
    default_compiler_store_root, import_plan_to_repo, ImportDurability, ImportError, ImportErrorKind,
    ImportFaultPoint, ImportReport, RepoImportOptions, DEFAULT_STORE_SUBDIR,
};
pub use sink::{
    CompilerDocWriter, FnCompilerDocWriter, ShardWriterAdapter, WriteFailure, WriteReport,
};
pub use store::{
    build_facts_context, compute_facts_digest, expected_artifact_rel_path, ArtifactEnvelope,
    CompilerStore, FactsDigestContext, InvalidationReport, LookupStatus, ManifestEntry,
    PublishReport, RepoManifestItem, StoreError, StoreOptions, VerifiedArtifact,
    ARTIFACT_ENVELOPE_SCHEMA_VERSION, MANIFEST_FORMAT_VERSION,
};
pub use source::{
    normalize_plain_relative, normalize_repo_relative, FsSourceProvider, MapSourceProvider,
    SourceError, SourceProvider,
};

/// Convenience one-shot planning with caller-supplied `SourceProvider`.
pub fn plan_index<S: SourceProvider + ?Sized>(
    index: &NormalizedIndex,
    sources: &S,
    options: PlanOptions,
) -> ImportPlan {
    ImportPlanner::new(options).plan(index, sources)
}

/// Convenience one-shot planning reading repository source files from
/// `repo_root` on disk with bounded, containment-checked reads.
pub fn plan_index_from_fs(
    index: &NormalizedIndex,
    repo_root: impl Into<PathBuf>,
    mut options: PlanOptions,
) -> ImportPlan {
    let root: PathBuf = repo_root.into();
    options.repo_root = Some(root.clone());
    let provider = FsSourceProvider::new(root, options.max_source_bytes);
    ImportPlanner::new(options).plan(index, &provider)
}

/// Path helper: check whether a `SourceProvider` lookup path is already
/// canonical repo-relative.
pub fn is_safe_repo_relative(rel: &str) -> bool {
    normalize_plain_relative(rel).is_ok_and(|p| p == rel)
}
