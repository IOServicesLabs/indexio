use std::collections::BTreeMap;
use std::ops::Deref;

use indexio_query::{HybridHit, SymbolNode};
use indexio_types::SearchHit;
use serde::{Deserialize, Serialize};

/// Graph relation channel a contribution arrived through.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GraphRelation {
    Callers,
    Callees,
    Imports,
    Implementations,
    Tests,
}

impl GraphRelation {
    pub fn as_str(self) -> &'static str {
        match self {
            GraphRelation::Callers => "callers",
            GraphRelation::Callees => "callees",
            GraphRelation::Imports => "imports",
            GraphRelation::Implementations => "implementations",
            GraphRelation::Tests => "tests",
        }
    }
}

impl std::fmt::Display for GraphRelation {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Origin of one provenance record on a hit.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProvenanceKind {
    SeedLexical,
    SeedBm25,
    SeedSemantic,
    SeedExactSymbol,
    GraphEdge,
}

/// Provenance for a seed contribution or one graph edge contribution.
///
/// For `GraphEdge` records, `chain` lists node IDs from the original seed symbol
/// through intermediate hops to `to_symbol_id` (length `hop + 1`, no repeated
/// nodes), `from_symbol_id` is the parent on the final hop, and
/// `witness_repo`/`witness_path`/`witness_line` locate the edge site that
/// justified the contribution. `score` is the weighted score added to the hit's
/// graph score for this contribution; for seed records, the leg's RRF term
/// (or the exact seed's base score for `SeedExactSymbol`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GraphProvenance {
    pub kind: ProvenanceKind,
    pub relation: Option<GraphRelation>,
    pub direction: Option<String>,
    pub hop: u32,
    pub root_symbol_id: Option<String>,
    pub from_symbol_id: Option<String>,
    pub to_symbol_id: Option<String>,
    pub chain: Vec<String>,
    pub witness_repo: String,
    pub witness_path: String,
    pub witness_line: u32,
    pub edge_type: Option<String>,
    pub ref_kind: Option<String>,
    pub resolved_by: String,
    pub confidence: f32,
    pub score: f64,
}

/// One retrieved hit, shaped like `HybridHit` (`hit`, `rrf`, `lex_rank`,
/// `bm25_rank`, `sem_rank`, `rerank_score`) with graph scores, exact-match pin
/// flag, symbol metadata and provenance attached.
///
/// `hit.score` equals `final_score as f32`. Pinned exact-identifier hits lead
/// the list in their fixed exact order; remaining hits sort by `final_score`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GraphHit {
    pub hit: SearchHit,
    pub rrf: f64,
    pub lex_rank: Option<usize>,
    pub bm25_rank: Option<usize>,
    pub sem_rank: Option<usize>,
    pub rerank_score: Option<f64>,
    pub final_score: f64,
    /// Normalized seed score in `[0, 1]` (`0` for graph-only hits).
    pub base_score: f64,
    /// Unweighted accumulated graph score for this file (sum of contributing
    /// neighbor-node graph values).
    pub graph_score: f64,
    pub pinned_exact: bool,
    pub symbol_id: Option<String>,
    pub symbol_name: Option<String>,
    pub symbol_kind: Option<String>,
    pub is_test: bool,
    /// Total graph edge contributions for this hit before provenance capping.
    pub graph_contributions: usize,
    pub provenance: Vec<GraphProvenance>,
}

impl PartialEq for GraphHit {
    fn eq(&self, other: &Self) -> bool {
        search_hit_eq(&self.hit, &other.hit)
            && self.rrf == other.rrf
            && self.lex_rank == other.lex_rank
            && self.bm25_rank == other.bm25_rank
            && self.sem_rank == other.sem_rank
            && self.rerank_score == other.rerank_score
            && self.final_score == other.final_score
            && self.base_score == other.base_score
            && self.graph_score == other.graph_score
            && self.pinned_exact == other.pinned_exact
            && self.symbol_id == other.symbol_id
            && self.symbol_name == other.symbol_name
            && self.symbol_kind == other.symbol_kind
            && self.is_test == other.is_test
            && self.graph_contributions == other.graph_contributions
            && self.provenance == other.provenance
    }
}

fn search_hit_eq(a: &SearchHit, b: &SearchHit) -> bool {
    a.repo == b.repo
        && a.path == b.path
        && a.line == b.line
        && a.col == b.col
        && a.snippet == b.snippet
        && a.score == b.score
        && a.lang == b.lang
}

impl GraphHit {
    pub fn to_search_hit(&self) -> SearchHit {
        self.hit.clone()
    }

    pub fn to_hybrid_hit(&self) -> HybridHit {
        HybridHit {
            hit: self.hit.clone(),
            rrf: self.rrf,
            lex_rank: self.lex_rank,
            bm25_rank: self.bm25_rank,
            sem_rank: self.sem_rank,
            rerank_score: self.rerank_score,
        }
    }

    pub fn graph_provenance(&self) -> impl Iterator<Item = &GraphProvenance> {
        self.provenance
            .iter()
            .filter(|p| p.kind == ProvenanceKind::GraphEdge)
    }
}

impl Deref for GraphHit {
    type Target = SearchHit;

    fn deref(&self) -> &Self::Target {
        &self.hit
    }
}

/// Coverage and recall-pool statistics for a retrieval call (deterministic).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct GraphCoverage {
    pub lexical_enabled: bool,
    pub lexical_available: bool,
    pub lexical_hits: usize,
    pub lexical_truncated: bool,
    pub bm25_available: bool,
    pub bm25_hits: usize,
    pub semantic_enabled: bool,
    pub semantic_available: bool,
    pub semantic_hits: usize,
    /// Eligible fused seed files before pool cap.
    pub fused_seed_count: usize,
    pub exact_symbol_seed: bool,
    pub exact_symbol_hits: usize,
    pub ambiguous_query_symbols: usize,
    pub ambiguous_query_total: usize,
    pub expansion_origins: usize,
    /// Sorted stable symbol IDs of seeds expanded as graph origins.
    pub origin_symbol_ids: Vec<String>,
    /// Distinct graph neighbor nodes reached by at least one origin.
    pub graph_nodes_discovered: usize,
    /// Graph contributions accumulated into node scores (before per-hit cap).
    pub graph_contributions: usize,
    /// Raw candidate edges skipped by heuristic/confidence/scope/path/lang/liveness filters.
    pub edges_filtered: usize,
    /// Returned hits that received at least one graph contribution.
    pub graph_hit_count: usize,
    /// Returned hits surfaced purely by graph expansion (no seed leg, not pinned exact).
    pub graph_only_hit_count: usize,
    pub max_depth_reached: u32,
    /// Graph contributions counted per relation channel.
    pub by_relation: BTreeMap<String, usize>,
    /// Human/machine-readable effective graph scope description.
    pub scope: String,
}

/// Deterministic truncation flags for budgets and caps (`took_ms` is separate).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct GraphTruncation {
    /// OR of all other flags.
    pub truncated: bool,
    /// `Engine::search` candidate cap / byte budget truncated the lexical leg.
    pub lexical_candidates: bool,
    /// Eligible fused seeds exceeded the seed pool cap.
    pub seed_pool: bool,
    /// More seed candidates were available than `max_seeds_to_expand`.
    pub seed_origins: bool,
    /// At least one `(frontier node, channel)` had more eligible neighbors than `fanout`.
    pub fanout: bool,
    /// `max_graph_nodes` budget was reached.
    pub node_budget: bool,
    /// `max_graph_contributions` budget was reached.
    pub contribution_budget: bool,
    /// Underlying `graph_traverse` call reported internal/postings/scan truncation.
    pub traversal_scan: bool,
    /// Some hit omitted graph provenance entries beyond `max_provenance_per_hit`.
    pub provenance: bool,
    /// More ranked candidates existed than `limit`.
    pub result_limit: bool,
}

impl GraphTruncation {
    pub(crate) fn finalize(&mut self) {
        self.truncated = self.lexical_candidates
            || self.seed_pool
            || self.seed_origins
            || self.fanout
            || self.node_budget
            || self.contribution_budget
            || self.traversal_scan
            || self.provenance
            || self.result_limit;
    }
}

/// Result of graph-aware hybrid retrieval.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GraphRetrievalResponse {
    pub hits: Vec<GraphHit>,
    pub returned: usize,
    /// Total ranked candidates before applying `limit`.
    pub total_candidates: usize,
    pub coverage: GraphCoverage,
    pub truncation: GraphTruncation,
    /// Ranked candidates when an identifier query's `graph_resolve` lookup was
    /// ambiguous; all of their symbol IDs are excluded from graph origins,
    /// frontiers, graph contributions and provenance.
    pub ambiguous_candidates: Vec<SymbolNode>,
    pub took_ms: u64,
}

impl GraphRetrievalResponse {
    /// Compare everything except wall-clock `took_ms`.
    pub fn deterministic_eq(&self, other: &Self) -> bool {
        self.hits == other.hits
            && self.returned == other.returned
            && self.total_candidates == other.total_candidates
            && self.coverage == other.coverage
            && self.truncation == other.truncation
            && self.ambiguous_candidates == other.ambiguous_candidates
    }
}

#[derive(Debug, thiserror::Error)]
pub enum GraphRetrievalError {
    #[error("sidecar retrieval failed: {0}")]
    Sidecar(#[source] anyhow::Error),
}
