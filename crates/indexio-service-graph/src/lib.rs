//! Cross-language service-graph fact extraction from textual evidence.
//!
//! Extraction is deterministic and language/framework aware, but it does not run a
//! compiler or type checker. Every extracted fact therefore carries
//! [`Precision::Heuristic`] and a bounded confidence score. Callers integrating
//! compiler- or LSP-resolved facts may label those [`Precision::Precise`].

mod adapter;
mod codec;
mod extract;
mod matching;
mod model;
mod normalize;
mod query_api;
mod scan;

pub use adapter::{
    CacheStats, ClosureServiceView, LoadIssue, LoadIssueKind, LoadReport, ServiceDocView,
    ServiceGraphCache, ServiceGraphView, ServiceLoadError, ServiceLoadOptions,
    SharedServiceGraphCache, ViewSnapshot, ViewToken, VisibleFileDoc, DEFAULT_MAX_ISSUE_DETAILS,
    DEFAULT_MAX_TOTAL_FACTS, DEFAULT_MAX_VISIBLE_FILES, HARD_MAX_TOTAL_FACTS,
    HARD_MAX_VISIBLE_FILES,
};
pub use codec::{
    deserialize_file_service_doc, serialize_file_service_doc,
    serialize_file_service_doc_with_limits, FileServiceDoc, ServiceDocError, ServiceDocLimits,
    DEFAULT_MAX_DOC_STRING_BYTES, DEFAULT_MAX_FACTS_PER_FILE, DEFAULT_MAX_SERVICE_DOC_BYTES,
    HARD_MAX_DOC_STRING_BYTES, HARD_MAX_FACTS_PER_FILE, HARD_MAX_SERVICE_DOC_BYTES,
    SERVICE_DOC_EXTRACTOR_TAG, SERVICE_DOC_MEDIA_TYPE, SERVICE_DOC_VERSION,
};
pub use matching::{FactMatch, MatchCandidate, MatchResult, MatchStatus, ServiceGraph};
pub use model::{
    ConfigDirection, ConfigFact, DiDirection, DiFact, FactMeta, HttpDirection, HttpRouteFact,
    Language, Position, Precision, RpcDirection, RpcFact, RpcProtocol, ServiceFact, SourceLocation,
    SourceRange, SqlDirection, SqlFact, SqlOperation,
};
pub use normalize::{
    config_env_key, join_route_paths, normalize_config_key, normalize_route_method,
    normalize_route_path, normalize_service_name, normalize_table_name, route_paths_compatible,
};
pub use query_api::{
    ConfigLookupQuery, DiLookupQuery, FactView, MatchCandidateView, MatchResponse,
    MatchTargetsQuery, Page, PageRequest, QueryBounds, QueryError, RouteLookupQuery,
    RpcLookupQuery, SqlLookupQuery, TraceEdge, TraceEdgeKind, TraceNode, TraceOptions,
    TraceRequest, TraceResponse, TraceTruncationReason, HARD_MAX_MATCH_CANDIDATES,
    HARD_MAX_MCP_LIMIT, HARD_MAX_TRACE_DEPTH, HARD_MAX_TRACE_EDGES, HARD_MAX_TRACE_NODES,
    HARD_MAX_TRACE_STARTS,
};

use std::collections::BTreeSet;

/// A borrowed file to extract facts from.
#[derive(Debug, Clone, Copy)]
pub struct SourceInput<'a> {
    pub path: &'a str,
    pub content: &'a str,
}

/// Extracts and deterministically orders facts from one file.
pub fn extract_file(repo: &str, path: &str, content: &str) -> Vec<ServiceFact> {
    extract::extract_file(repo, path, content)
}

/// Extracts facts from many files, sorted by repository, path, and source span.
/// Output does not depend on input iterator order.
pub fn extract_sources<'a, I>(repo: &str, sources: I) -> Vec<ServiceFact>
where
    I: IntoIterator<Item = SourceInput<'a>>,
{
    let mut facts: Vec<ServiceFact> = sources
        .into_iter()
        .flat_map(|input| extract_file(repo, input.path, input.content))
        .collect();
    facts.sort_by_key(ServiceFact::sort_key);
    let mut seen = BTreeSet::new();
    facts.retain(|fact| {
        seen.insert(format!(
            "{}|{}|{}|{}",
            fact.meta().location.path,
            fact.meta().location.range.start_byte,
            fact.meta().location.range.end_byte,
            fact.identity_for_dedup()
        ))
    });
    facts.sort_by(|a, b| {
        let la = &a.meta().location;
        let lb = &b.meta().location;
        (
            &la.repo,
            &la.path,
            la.range.start_byte,
            la.range.end_byte,
            a.kind_name(),
        )
            .cmp(&(
                &lb.repo,
                &lb.path,
                lb.range.start_byte,
                lb.range.end_byte,
                b.kind_name(),
            ))
            .then_with(|| a.identity_for_dedup().cmp(&b.identity_for_dedup()))
    });
    facts
}
