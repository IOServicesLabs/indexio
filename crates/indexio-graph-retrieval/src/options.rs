use indexio_query::{FUSE_WEIGHTS, RRF_K};
use serde::{Deserialize, Serialize};

/// Repository scope applied to graph expansion neighbors (seeds always honor
/// explicit `repo` / `repo:` / `path` / `lang` filters and the Engine's ACL view).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GraphScope {
    /// Expand only within repos that produced at least one fused seed (the
    /// `start_repos` semantics of `graph_traverse`).
    #[default]
    #[serde(alias = "start_repos")]
    SeedRepos,
    /// Expand only within `current_repo` (or a frontier node's own repo when
    /// `current_repo` is `None`), matching `graph_traverse`'s `current` mode.
    Current,
    /// Expand across all repos visible in the Engine's ACL view.
    All,
}

/// Fusion algorithm for the lexical / chunk-BM25 / semantic seed legs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum FusionMethod {
    /// Reciprocal rank fusion with `rrf_k` (default 60).
    #[default]
    Rrf,
    /// Min-max normalized score sum multiplied by the number of contributing legs.
    CombMnz,
}

/// Options for graph-aware hybrid retrieval.
///
/// Edge safety defaults: `include_heuristic = false` and `min_confidence = 0.80`
/// exclude `heuristic` and `legacy` name-scan edges (which never pass either
/// check). Ambiguous `graph_resolve` identifier lookups never become exact
/// symbol seeds or expansion origins, and their candidate symbol IDs never
/// enter graph frontiers, graph contributions or provenance.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct GraphRetrievalOptions {
    /// Maximum hits returned in `GraphRetrievalResponse::hits`.
    pub limit: usize,
    /// Fused seed pool size and per-leg fetch depth (`max(seed_limit, limit)`).
    pub seed_limit: usize,
    /// Maximum graph hops from seed symbols. `0` disables graph expansion.
    #[serde(alias = "depth")]
    pub expansion_depth: u32,
    /// Maximum neighbors kept per frontier symbol per channel at each hop.
    #[serde(alias = "max_fanout")]
    pub fanout: usize,
    /// Per-frontier-node candidate cap passed to `graph_traverse` before
    /// confidence/resolution filtering, so low-confidence edges cannot crowd
    /// out precise ones. Always raised to at least `fanout` when sanitized.
    pub scan_fanout: usize,
    /// Maximum seed symbols used as graph expansion origins.
    pub max_seeds_to_expand: usize,
    /// Maximum distinct graph neighbor nodes accumulated before stopping.
    pub max_graph_nodes: usize,
    /// Maximum graph contributions (per-origin, per-channel paths) accumulated.
    pub max_graph_contributions: usize,
    /// Maximum graph provenance entries stored per returned hit (all seed
    /// provenance entries are always kept).
    pub max_provenance_per_hit: usize,
    /// Weight of graph score relative to normalized seed score (default `0.75`).
    #[serde(alias = "weight")]
    pub graph_weight: f64,
    /// Multiplicative decay per graph hop (`depth_decay^(hop - 1)`).
    pub depth_decay: f64,
    /// Weight of non-test incoming callers (`calls` in).
    pub caller_weight: f64,
    /// Weight of outgoing callees (`calls` out).
    pub callee_weight: f64,
    /// Weight of import relations (`imports` in/out). `0` disables the channel.
    pub import_weight: f64,
    /// Weight of incoming implementations/subtypes (`inherit`/`implement`).
    pub implementation_weight: f64,
    /// Weight of incoming callers that are test functions (`is_test`).
    pub test_weight: f64,
    /// Include outgoing module imports alongside incoming importers in the
    /// `Imports` channel.
    pub include_outgoing_imports: bool,
    /// Minimum edge confidence required (edges below it are skipped).
    pub min_confidence: f32,
    /// Explicitly opt into `heuristic` and `legacy` name-based edges. Still
    /// subject to `min_confidence` (lower `min_confidence` to admit 0.2–0.78
    /// heuristic scores).
    pub include_heuristic: bool,
    /// Enable the conjunctive/BM25-lite lexical seed leg (`Engine::search`).
    pub lexical_enabled: bool,
    /// Enable the chunk-BM25F sidecar leg (`Engine::search_bm25_in`).
    pub bm25_enabled: bool,
    /// Enable the vector semantic sidecar leg (`Engine::search_semantic_in`).
    pub semantic_enabled: bool,
    /// Model namespace for BM25 when `embedder` is `None`. When an embedder is
    /// supplied its `model_id()` namespaces both BM25 and vector legs.
    pub bm25_model_id: Option<String>,
    /// Seed leg fusion algorithm.
    pub fusion: FusionMethod,
    /// Per-leg weights `(lexical, bm25, semantic)`.
    pub fusion_weights: [f64; 3],
    /// RRF constant (default `RRF_K` = 60).
    pub rrf_k: f64,
    /// Repository scope for graph neighbors.
    pub scope: GraphScope,
    /// Session current repo (also passed to `graph_resolve` as its `current`
    /// hint for deterministic tie-breaking, and used by `GraphScope::Current`).
    pub current_repo: Option<String>,
    /// Exact repository filter overriding `Engine::repo_scope(query)`. Applied
    /// to every seed leg and every graph edge/neighbor.
    pub repo: Option<String>,
    /// Repo names excluded when no explicit repo filter is present (e.g.
    /// `["sessions"]` for MCP `code_search`). ACL-hidden repos are always excluded.
    pub exclude_repos: Vec<String>,
}

impl Default for GraphRetrievalOptions {
    fn default() -> Self {
        Self {
            limit: 10,
            seed_limit: 50,
            expansion_depth: 1,
            fanout: 8,
            scan_fanout: 64,
            max_seeds_to_expand: 8,
            max_graph_nodes: 512,
            max_graph_contributions: 4096,
            max_provenance_per_hit: 32,
            graph_weight: 0.75,
            depth_decay: 0.5,
            caller_weight: 1.0,
            callee_weight: 0.85,
            import_weight: 0.45,
            implementation_weight: 0.8,
            test_weight: 0.7,
            include_outgoing_imports: true,
            min_confidence: 0.80,
            include_heuristic: false,
            lexical_enabled: true,
            bm25_enabled: true,
            semantic_enabled: true,
            bm25_model_id: None,
            fusion: FusionMethod::Rrf,
            fusion_weights: [FUSE_WEIGHTS.0, FUSE_WEIGHTS.1, FUSE_WEIGHTS.2],
            rrf_k: RRF_K,
            scope: GraphScope::SeedRepos,
            current_repo: None,
            repo: None,
            exclude_repos: Vec::new(),
        }
    }
}

impl GraphRetrievalOptions {
    pub(crate) fn sanitized(&self) -> Self {
        fn w(v: f64, default: f64) -> f64 {
            if v.is_finite() && v >= 0.0 {
                v
            } else {
                default
            }
        }
        let mut s = self.clone();
        s.graph_weight = w(self.graph_weight, 0.75);
        s.depth_decay = w(self.depth_decay, 0.5);
        s.caller_weight = w(self.caller_weight, 0.0);
        s.callee_weight = w(self.callee_weight, 0.0);
        s.import_weight = w(self.import_weight, 0.0);
        s.implementation_weight = w(self.implementation_weight, 0.0);
        s.test_weight = w(self.test_weight, 0.0);
        s.min_confidence = if self.min_confidence.is_finite() {
            self.min_confidence.clamp(0.0, 1.0)
        } else {
            0.80
        };
        s.rrf_k = if self.rrf_k.is_finite() && self.rrf_k > 0.0 {
            self.rrf_k
        } else {
            RRF_K
        };
        for i in 0..3 {
            s.fusion_weights[i] = w(self.fusion_weights[i], FUSE_WEIGHTS.0);
        }
        s.scan_fanout = self.scan_fanout.max(self.fanout).max(1);
        s.repo = self.repo.clone().filter(|r| !r.trim().is_empty());
        s.current_repo = self.current_repo.clone().filter(|r| !r.trim().is_empty());
        s
    }
}
