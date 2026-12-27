//! Graph-aware hybrid retrieval over public `indexio-query` [`Engine`] methods.
//!
//! Additive composition: this crate owns no index or graph storage and never
//! opens shard files directly. Every seed leg, symbol resolution, graph hop and
//! snippet read goes through `Engine`'s public methods on the supplied `Engine`
//! instance, so its live `ShardSet` view (tombstones, newest-wins overlays,
//! worktree layers, and `Visibility` repo/file ACLs) governs every result.
//!
//! Pipeline:
//! 1. Lexical (`Engine::search`), chunk-BM25 (`Engine::search_bm25_in`) and
//!    semantic (`Engine::search_semantic_in`) legs fused by deterministic RRF or
//!    CombMNZ with explicit weights (`fusion_weights`, `rrf_k`), or fewer legs
//!    when sidecars are absent or options disable them. The three independent
//!    legs run concurrently via nested `rayon::join` (matching `Engine::search_hybrid_in`);
//!    results are post-filtered in fixed leg order for deterministic output and
//!    deterministic error precedence (BM25 error reported before semantic).
//! 2. For identifier queries, exact `graph_resolve` (the Engine method behind
//!    MCP `resolve_symbol`) seeds and pins the resolved symbol. Ambiguous
//!    resolutions surface `ambiguous_candidates` and never become exact symbol
//!    seeds or expansion origins: every ambiguous candidate symbol ID is excluded
//!    from origins, graph frontiers, graph contributions and provenance. Lexical
//!    file seeds may still rank, and unambiguous lexical symbols can still expand.
//! 3. Bounded multi-hop expansion through five channels: callers (`calls` in,
//!    non-test), tests (`calls` in from `is_test` functions), callees (`calls`
//!    out), imports (`imports` in and optionally out) and implementations
//!    (`inherit`/`implement` in). Edges labelled `heuristic` or `legacy` and
//!    edges below `min_confidence` (default 0.80) are excluded; remaining edges
//!    (`local`, `import`, `module`, `receiver` and compiler-resolved `compiler`
//!    edges at confidence 1.0) are used. `include_heuristic` (default `false`)
//!    lifts only the `heuristic`/`legacy` label exclusion, never `min_confidence`.
//! 4. Deterministic score fusion (`base_score + graph_weight * graph_score`)
//!    and tie-breaking with per-contribution provenance (relation, direction,
//!    hop, node-id chain, witness location, resolution method, confidence and
//!    weighted score) plus coverage and truncation reporting.
//!
//! # Wiring `code_search` graph mode
//!
//! In `indexio`'s MCP layer (which owns the ACL-scoped `Engine` view):
//!
//! ```ignore
//! use indexio_graph_retrieval::{search_graph_hybrid, GraphRetrievalOptions, GraphScope, FusionMethod};
//!
//! let opts = GraphRetrievalOptions {
//!     limit,
//!     expansion_depth: depth.unwrap_or(1),
//!     fanout: fanout.unwrap_or(8),
//!     graph_weight: graph_weight.unwrap_or(0.75),
//!     current_repo: current.map(str::to_string),
//!     fusion: match fusion { "combmnz" => FusionMethod::CombMnz, _ => FusionMethod::Rrf },
//!     exclude_repos: if wants_sessions(q) { Vec::new() } else { vec!["sessions".to_string()] },
//!     scope: GraphScope::SeedRepos, // or GraphScope::Current for strict current-repo neighbors
//!     ..Default::default()
//! };
//! let res = search_graph_hybrid(engine, q, Some(embedder), &opts)?;
//! ```
//!
//! - Always pass the per-request ACL-scoped `Engine` (the same instance used for
//!   `code_search` hybrid mode, opened with `Visibility` allow/hide rules and
//!   worktree overlays). The crate never bypasses that view.
//! - `GraphHit` serializes with the exact `hybrid_hit_to_json` fields (`hit`,
//!   `rrf`, `lex_rank`, `bm25_rank`, `sem_rank`, `rerank_score`) plus graph
//!   fields. Use `GraphHit::to_hybrid_hit()` to reuse existing `HybridHit`
//!   renderers, or return `GraphRetrievalResponse` JSON for provenance and
//!   `coverage` / `truncation` / `ambiguous_candidates` metadata.
//!
//! # Workspace integration
//!
//! This crate is a member of the root Cargo workspace: versions and shared
//! dependencies come from root `Cargo.toml` (`[workspace.dependencies]`). The
//! `indexio` crate calls [`search_graph_hybrid`] from MCP `code_search` with
//! `mode = "graph"`; CLI `search --mode` and HTTP `/search` do not wire it.

#![forbid(unsafe_code)]

mod options;
mod retrieve;
mod types;

pub use options::{FusionMethod, GraphRetrievalOptions, GraphScope};
pub use types::{
    GraphCoverage, GraphHit, GraphProvenance, GraphRelation, GraphRetrievalError,
    GraphRetrievalResponse, GraphTruncation, ProvenanceKind,
};

use indexio_embed::embed::Embedder;
use indexio_query::Engine;

/// Free-function entry point for graph-aware hybrid retrieval.
pub fn search_graph_hybrid(
    engine: &Engine,
    query: &str,
    embedder: Option<&dyn Embedder>,
    opts: &GraphRetrievalOptions,
) -> Result<GraphRetrievalResponse, GraphRetrievalError> {
    retrieve::run(engine, query, embedder, opts)
}

/// Extension trait adding graph-aware hybrid retrieval to `Engine`.
///
/// `use indexio_graph_retrieval::GraphRetrievalExt;` then call
/// `engine.search_graph_hybrid(query, embedder, &opts)`.
pub trait GraphRetrievalExt {
    fn search_graph_hybrid(
        &self,
        query: &str,
        embedder: Option<&dyn Embedder>,
        opts: &GraphRetrievalOptions,
    ) -> Result<GraphRetrievalResponse, GraphRetrievalError>;
}

impl GraphRetrievalExt for Engine {
    fn search_graph_hybrid(
        &self,
        query: &str,
        embedder: Option<&dyn Embedder>,
        opts: &GraphRetrievalOptions,
    ) -> Result<GraphRetrievalResponse, GraphRetrievalError> {
        search_graph_hybrid(self, query, embedder, opts)
    }
}
