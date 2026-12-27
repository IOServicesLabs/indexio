use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::Arc;
use std::time::Instant;

use indexio_embed::embed::Embedder;
use indexio_query::{
    Engine, Filters, GraphSelector, GraphTraverseEdge, GraphTraverseNode, GraphTraverseOptions,
    SymbolNode, SNIPPET_MAX_CHARS,
};
use indexio_types::{Lang, SearchHit};

use crate::options::{FusionMethod, GraphRetrievalOptions, GraphScope};
use crate::types::{
    GraphCoverage, GraphHit, GraphProvenance, GraphRelation, GraphRetrievalError,
    GraphRetrievalResponse, GraphTruncation, ProvenanceKind,
};

const MAX_AMBIGUOUS_CANDIDATES: usize = 20;

type LiveCache = HashMap<String, HashMap<String, bool>>;
type FileContentCache = HashMap<String, HashMap<String, Option<Arc<Vec<u8>>>>>;

struct Ctx<'a> {
    engine: &'a Engine,
    opts: GraphRetrievalOptions,
    filters: Filters,
    explicit_repo: Option<String>,
    current: Option<String>,
    live_cache: LiveCache,
    content_cache: FileContentCache,
    symbol_cache: HashMap<String, Option<SymbolNode>>,
}

impl<'a> Ctx<'a> {
    fn base_repo_ok(&self, repo: &str) -> bool {
        if let Some(er) = &self.explicit_repo {
            if repo != er {
                return false;
            }
        } else {
            if self.opts.exclude_repos.iter().any(|r| r == repo) {
                return false;
            }
            if let Some(sub) = &self.filters.repo {
                if !sub.is_empty()
                    && !repo
                        .to_ascii_lowercase()
                        .contains(&sub.to_ascii_lowercase())
                {
                    return false;
                }
            }
        }
        true
    }

    fn path_ok(&self, path: &str) -> bool {
        let Some(sub) = &self.filters.path else {
            return true;
        };
        let p = path.to_ascii_lowercase();
        sub.split('|').any(|alt| path_alt_matches(&p, alt))
    }

    fn lang_ok(&self, lang: Lang) -> bool {
        self.filters.lang.is_none_or(|l| l == lang)
    }

    fn file_live(&mut self, repo: &str, path: &str) -> bool {
        if let Some(by_path) = self.live_cache.get(repo) {
            if let Some(&v) = by_path.get(path) {
                return v;
            }
        }
        let v = self.engine.file_version(repo, path).is_some();
        self.live_cache
            .entry(repo.to_string())
            .or_default()
            .insert(path.to_string(), v);
        v
    }

    fn seed_hit_ok(&mut self, repo: &str, path: &str, lang: Lang) -> bool {
        self.base_repo_ok(repo)
            && self.path_ok(path)
            && self.lang_ok(lang)
            && self.file_live(repo, path)
    }

    fn expand_neighbor_ok(
        &mut self,
        n_repo: &str,
        n_path: &str,
        frontier_repo: &str,
        seed_repos: &BTreeSet<String>,
    ) -> bool {
        let lang = Lang::from_path(n_path);
        if !self.base_repo_ok(n_repo)
            || !self.path_ok(n_path)
            || !self.lang_ok(lang)
            || !self.file_live(n_repo, n_path)
        {
            return false;
        }
        match self.opts.scope {
            GraphScope::All => true,
            GraphScope::SeedRepos => seed_repos.contains(n_repo),
            GraphScope::Current => {
                let cur = self.current.as_deref().unwrap_or(frontier_repo);
                n_repo == cur
            }
        }
    }

    fn edge_ok(&self, e: &GraphTraverseEdge) -> bool {
        if !self.opts.include_heuristic
            && (e.resolved_by == "heuristic" || e.resolved_by == "legacy")
        {
            return false;
        }
        e.confidence >= self.opts.min_confidence
    }

    fn symbol_by_id(&mut self, id: &str) -> Option<SymbolNode> {
        if let Some(s) = self.symbol_cache.get(id) {
            return s.clone();
        }
        let r = self
            .engine
            .graph_resolve(&GraphSelector::by_id(id), self.current.as_deref(), 1);
        let sym = r
            .symbol
            .filter(|s| r.resolved && !r.ambiguous && self.base_repo_ok(&s.repo));
        self.symbol_cache.insert(id.to_string(), sym.clone());
        sym
    }

    fn content(&mut self, repo: &str, path: &str) -> Option<Arc<Vec<u8>>> {
        if let Some(c) = self.content_cache.get(repo).and_then(|m| m.get(path)) {
            return c.clone();
        }
        let c = self.engine.file_content(repo, path).map(Arc::new);
        self.content_cache
            .entry(repo.to_string())
            .or_default()
            .insert(path.to_string(), c.clone());
        c
    }

    fn snippet_at(&mut self, repo: &str, path: &str, line: u32) -> String {
        self.content(repo, path)
            .map(|c| line_snippet(&c, line))
            .unwrap_or_default()
    }

    fn module_hit_line(
        &self,
        repo: &str,
        path: &str,
        witness_path: &str,
        witness_line: u32,
    ) -> u32 {
        if witness_path == path && witness_line >= 1 {
            return witness_line;
        }
        self.engine
            .outline_cached(repo, path)
            .and_then(|o| o.iter().map(|it| it.start_line).min())
            .unwrap_or(1)
            .max(1)
    }

    fn scope_label(&self) -> String {
        let base = match self.opts.scope {
            GraphScope::SeedRepos => "seed_repos".to_string(),
            GraphScope::Current => format!(
                "current:{}",
                self.current.as_deref().unwrap_or("<seed_repo>")
            ),
            GraphScope::All => "all".to_string(),
        };
        match &self.explicit_repo {
            Some(r) => format!("{base}+repo:{r}"),
            None => base,
        }
    }
}

#[derive(Clone)]
struct SeedEntry {
    hit: SearchHit,
    rrf: f64,
    leg_terms: [f64; 3],
    lex_rank: Option<usize>,
    bm25_rank: Option<usize>,
    sem_rank: Option<usize>,
    n_legs: u32,
    best_rank: usize,
    symbol: Option<SymbolNode>,
    is_exact: bool,
    exact_symbol_seed: bool,
}

impl SeedEntry {
    fn from_hit(h: &SearchHit) -> Self {
        Self {
            hit: h.clone(),
            rrf: 0.0,
            leg_terms: [0.0; 3],
            lex_rank: None,
            bm25_rank: None,
            sem_rank: None,
            n_legs: 0,
            best_rank: usize::MAX,
            symbol: None,
            is_exact: false,
            exact_symbol_seed: false,
        }
    }
}

#[derive(Clone)]
struct Origin {
    symbol: SymbolNode,
    base_norm: f64,
}

type FanoutGroups = BTreeMap<String, Vec<(String, GraphTraverseEdge)>>;
type TraversalBatch = (
    GraphRelation,
    &'static str,
    indexio_query::GraphTraverseResult,
);
type FlatEdgeList<'a> = Vec<(&'a GraphTraverseNode, GraphTraverseEdge)>;

#[derive(Clone)]
struct NeighborMeta {
    repo: String,
    path: String,
    line: u32,
    col: u32,
    symbol: Option<SymbolNode>,
}

pub(crate) fn run(
    engine: &Engine,
    query: &str,
    embedder: Option<&dyn Embedder>,
    opts: &GraphRetrievalOptions,
) -> Result<GraphRetrievalResponse, GraphRetrievalError> {
    let t0 = Instant::now();
    let opts = opts.sanitized();
    let parsed = indexio_query::parse(query).ok();
    let filters = parsed
        .as_ref()
        .map(|q| q.filters.clone())
        .unwrap_or_default();
    let explicit_repo = opts.repo.clone().or_else(|| engine.repo_scope(query));

    let mut ctx = Ctx {
        engine,
        opts: opts.clone(),
        filters,
        explicit_repo: explicit_repo.clone(),
        current: opts.current_repo.clone(),
        live_cache: HashMap::new(),
        content_cache: HashMap::new(),
        symbol_cache: HashMap::new(),
    };

    let pool = opts.seed_limit.max(opts.limit).max(1);
    let mut coverage = GraphCoverage {
        lexical_enabled: opts.lexical_enabled,
        semantic_enabled: opts.semantic_enabled,
        scope: ctx.scope_label(),
        ..Default::default()
    };
    let mut truncation = GraphTruncation::default();

    // ---- 1. Three fused seed legs over the live Engine view ----
    let lex_query: Option<indexio_query::Query> = if opts.lexical_enabled {
        match indexio_query::parse(query) {
            Ok(mut q) => {
                if let Some(er) = &explicit_repo {
                    q.filters.repo = Some(er.clone());
                }
                if explicit_repo.is_none() && !opts.exclude_repos.is_empty() {
                    q.filters
                        .skip_repos
                        .extend(opts.exclude_repos.iter().cloned());
                }
                Some(q)
            }
            Err(_) => None,
        }
    } else {
        None
    };
    let lex_parsed_ok = opts.lexical_enabled && lex_query.is_some();

    let model_id = embedder
        .map(|e| e.model_id().to_string())
        .or_else(|| opts.bm25_model_id.clone());
    let text_query = strip_filter_tokens(query);

    let semantic_available = opts.semantic_enabled
        && embedder.is_some()
        && model_id
            .as_deref()
            .is_some_and(|m| engine.vec_index(m).ok().flatten().is_some());
    coverage.semantic_available = semantic_available;

    let bm25_available = opts.bm25_enabled
        && model_id.as_deref().is_some_and(|m| {
            engine.bm25_index(m).ok().flatten().is_some()
                && engine.vec_index(m).ok().flatten().is_some()
        });
    coverage.bm25_available = bm25_available;

    // Nested rayon::join mirrors Engine::search_hybrid_in (3 leaves, 2 spawned
    // tasks max on the shared pool). Raw leg results are fetched concurrently
    // with immutable borrows, then post-filtered sequentially in fixed leg
    // order (lex -> bm25 -> sem) so liveness-cache population and error
    // precedence stay deterministic regardless of worker scheduling.
    let ((lex_raw, lex_trunc), (bm25_res, sem_res)) = rayon::join(
        || match &lex_query {
            Some(q) => {
                let res = engine.search(q, pool);
                let n_before = res.hits.len();
                (res.hits, res.truncated || n_before > pool)
            }
            None => (Vec::new(), false),
        },
        || {
            rayon::join(
                || -> Result<Vec<SearchHit>, GraphRetrievalError> {
                    if bm25_available && !text_query.trim().is_empty() {
                        engine
                            .search_bm25_in(
                                &text_query,
                                pool,
                                model_id.as_deref().unwrap_or(""),
                                explicit_repo.as_deref(),
                            )
                            .map_err(GraphRetrievalError::Sidecar)
                    } else {
                        Ok(Vec::new())
                    }
                },
                || -> Result<Vec<SearchHit>, GraphRetrievalError> {
                    if semantic_available && !text_query.trim().is_empty() {
                        engine
                            .search_semantic_in(
                                &text_query,
                                pool,
                                embedder.expect("checked is_some"),
                                explicit_repo.as_deref(),
                            )
                            .map_err(GraphRetrievalError::Sidecar)
                    } else {
                        Ok(Vec::new())
                    }
                },
            )
        },
    );
    let bm25_raw = bm25_res?;
    let sem_raw = sem_res?;

    let lex_hits: Vec<SearchHit> = lex_raw
        .into_iter()
        .filter(|h| ctx.seed_hit_ok(&h.repo, &h.path, h.lang))
        .collect();
    let bm25_hits: Vec<SearchHit> = bm25_raw
        .into_iter()
        .filter(|h| ctx.seed_hit_ok(&h.repo, &h.path, h.lang))
        .collect();
    let sem_hits: Vec<SearchHit> = sem_raw
        .into_iter()
        .filter(|h| ctx.seed_hit_ok(&h.repo, &h.path, h.lang))
        .collect();

    coverage.lexical_available = opts.lexical_enabled && lex_parsed_ok;
    coverage.lexical_hits = lex_hits.len();
    coverage.lexical_truncated = lex_trunc;
    truncation.lexical_candidates = lex_trunc;

    coverage.bm25_hits = bm25_hits.len();
    coverage.semantic_hits = sem_hits.len();

    let mut fused = fuse_seed_legs(&lex_hits, &bm25_hits, &sem_hits, &opts);
    coverage.fused_seed_count = fused.len();

    // ---- 2. Exact identifier resolution via graph_resolve / find_symbol ----
    let mut pinned_keys: Vec<(String, String)> = Vec::new();
    let mut ambiguous_candidates: Vec<SymbolNode> = Vec::new();
    let mut ambiguous_ids: HashSet<String> = HashSet::new();
    if let Some((sel_symbol, bare)) = identifier_query(query) {
        let sel_path = simple_path_filter(&ctx.filters.path);
        let selector = GraphSelector {
            symbol: Some(sel_symbol),
            repo: explicit_repo.clone(),
            path: sel_path,
            ..Default::default()
        };
        let res = engine.graph_resolve(&selector, ctx.current.as_deref(), MAX_AMBIGUOUS_CANDIDATES);
        if res.resolved && !res.ambiguous {
            if let Some(sym) = res.symbol.filter(|s| {
                ctx.base_repo_ok(&s.repo)
                    && ctx.path_ok(&s.path)
                    && ctx.lang_ok(Lang::from_path(&s.path))
            }) {
                let key = (sym.repo.clone(), sym.path.clone());
                let line = sym.start_line.max(1);
                let snippet = ctx.snippet_at(&sym.repo, &sym.path, line);
                let lang = Lang::from_path(&sym.path);
                let entry = fused.entry(key.clone()).or_insert_with(|| {
                    SeedEntry::from_hit(&SearchHit {
                        repo: sym.repo.clone(),
                        path: sym.path.clone(),
                        line,
                        col: sym.col,
                        snippet: snippet.clone(),
                        score: 0.0,
                        lang,
                    })
                });
                entry.hit.line = line;
                entry.hit.col = sym.col;
                entry.hit.snippet = snippet;
                entry.symbol = Some(sym.clone());
                entry.is_exact = true;
                entry.exact_symbol_seed = true;
                pinned_keys.push(key);
                coverage.exact_symbol_seed = true;
                coverage.exact_symbol_hits = 1;
            }
        } else if res.ambiguous {
            coverage.ambiguous_query_symbols = 1;
            coverage.ambiguous_query_total = res.total;
            for c in &res.candidates {
                ambiguous_ids.insert(c.id.clone());
            }
            if res.total > res.candidates.len() {
                let full = engine.graph_resolve(
                    &selector,
                    ctx.current.as_deref(),
                    res.total.max(MAX_AMBIGUOUS_CANDIDATES),
                );
                for c in &full.candidates {
                    ambiguous_ids.insert(c.id.clone());
                }
            }
            ambiguous_candidates = res
                .candidates
                .into_iter()
                .filter(|s| {
                    ctx.base_repo_ok(&s.repo)
                        && ctx.path_ok(&s.path)
                        && ctx.lang_ok(Lang::from_path(&s.path))
                })
                .collect();
        } else {
            let found = engine.find_symbol(&bare, pool.clamp(20, 200));
            if !indexio_query::is_substring_fallback(&found) {
                let mut seen = BTreeSet::new();
                for h in found {
                    if !ctx.seed_hit_ok(&h.repo, &h.path, h.lang) {
                        continue;
                    }
                    let key = (h.repo.clone(), h.path.clone());
                    if !seen.insert(key.clone()) {
                        continue;
                    }
                    let sym = resolve_seed_symbol(&ctx, &h.repo, &h.path, h.line);
                    let entry = fused
                        .entry(key.clone())
                        .or_insert_with(|| SeedEntry::from_hit(&h));
                    if entry.symbol.is_none() {
                        entry.symbol = sym;
                    }
                    entry.is_exact = true;
                    pinned_keys.push(key);
                    coverage.exact_symbol_hits += 1;
                }
            }
        }
    }

    let mut fused_vec: Vec<SeedEntry> = fused.into_values().collect();
    fused_vec.sort_by(|a, b| {
        b.rrf
            .total_cmp(&a.rrf)
            .then_with(|| a.hit.repo.cmp(&b.hit.repo))
            .then_with(|| a.hit.path.cmp(&b.hit.path))
            .then_with(|| a.hit.line.cmp(&b.hit.line))
    });
    let seed_pool_cap = opts.seed_limit.max(opts.limit);
    if fused_vec.len() > seed_pool_cap {
        truncation.seed_pool = true;
        fused_vec.truncate(seed_pool_cap);
    }
    let mut seeds: BTreeMap<(String, String), SeedEntry> = fused_vec
        .into_iter()
        .map(|e| ((e.hit.repo.clone(), e.hit.path.clone()), e))
        .collect();
    // Pinned exact files outside the pool cap stay in the candidate map.
    for key in &pinned_keys {
        if !seeds.contains_key(key) {
            let (line, lang) = (1u32, Lang::from_path(&key.1));
            seeds.insert(
                key.clone(),
                SeedEntry {
                    hit: SearchHit {
                        repo: key.0.clone(),
                        path: key.1.clone(),
                        line,
                        col: 0,
                        snippet: String::new(),
                        score: 0.0,
                        lang,
                    },
                    rrf: 0.0,
                    leg_terms: [0.0; 3],
                    lex_rank: None,
                    bm25_rank: None,
                    sem_rank: None,
                    n_legs: 0,
                    best_rank: usize::MAX,
                    symbol: None,
                    is_exact: true,
                    exact_symbol_seed: false,
                },
            );
        }
    }

    let max_rrf = seeds.values().map(|e| e.rrf).fold(0.0_f64, f64::max);
    let base_norm_of = |e: &SeedEntry| -> f64 {
        if e.is_exact {
            1.0
        } else if max_rrf > 0.0 {
            (e.rrf / max_rrf).clamp(0.0, 1.0)
        } else {
            0.0
        }
    };

    // ---- 3. Choose expansion origins and their seed repo set ----
    let seed_repos: BTreeSet<String> = seeds.keys().map(|(r, _)| r.clone()).collect();
    let mut origin_candidates: Vec<(String, String)> = seeds.keys().cloned().collect();
    origin_candidates.sort_by(|ka, kb| {
        let ea = &seeds[ka];
        let eb = &seeds[kb];
        eb.is_exact
            .cmp(&ea.is_exact)
            .then_with(|| base_norm_of(eb).total_cmp(&base_norm_of(ea)))
            .then_with(|| ka.cmp(kb))
    });

    let any_channel_on = opts.caller_weight > 0.0
        || opts.callee_weight > 0.0
        || opts.import_weight > 0.0
        || opts.implementation_weight > 0.0
        || opts.test_weight > 0.0;
    let do_expand = opts.expansion_depth > 0 && opts.fanout > 0 && any_channel_on;
    let mut origins: Vec<Origin> = Vec::new();
    if do_expand {
        for key in origin_candidates {
            if origins.len() >= opts.max_seeds_to_expand {
                truncation.seed_origins = true;
                break;
            }
            let sym = {
                let e = &seeds[&key];
                match &e.symbol {
                    Some(s) => Some(s.clone()),
                    None => resolve_seed_symbol(&ctx, &key.0, &key.1, e.hit.line),
                }
            };
            if let Some(sym) = sym {
                if !ambiguous_ids.contains(&sym.id)
                    && !origins.iter().any(|o| o.symbol.id == sym.id)
                {
                    if let Some(e) = seeds.get_mut(&key) {
                        e.symbol = Some(sym.clone());
                    }
                    origins.push(Origin {
                        symbol: sym,
                        base_norm: base_norm_of(&seeds[&key]),
                    });
                }
            }
        }
    }
    origins.sort_by(|a, b| a.symbol.id.cmp(&b.symbol.id));
    coverage.expansion_origins = origins.len();
    coverage.origin_symbol_ids = origins.iter().map(|o| o.symbol.id.clone()).collect();

    // ---- 4. Bounded high-confidence multi-hop BFS over public graph_traverse ----
    let mut file_graph_score: HashMap<(String, String), f64> = HashMap::new();
    let mut file_prov: HashMap<(String, String), Vec<GraphProvenance>> = HashMap::new();
    let mut node_graph_score: HashMap<String, f64> = HashMap::new();
    let mut node_meta_all: HashMap<String, NeighborMeta> = HashMap::new();
    let mut by_relation: BTreeMap<String, usize> = BTreeMap::new();
    let mut total_contrib = 0usize;
    let mut all_graph_nodes: HashSet<String> = HashSet::new();

    if opts.expansion_depth > 0 && opts.fanout > 0 && !origins.is_empty() {
        let n_origins = origins.len();
        let mut origin_frontiers: Vec<BTreeSet<String>> = origins
            .iter()
            .map(|o| BTreeSet::from([o.symbol.id.clone()]))
            .collect();
        let mut origin_reached: Vec<HashSet<String>> = origins
            .iter()
            .map(|o| HashSet::from([o.symbol.id.clone()]))
            .collect();
        let mut prev_chains: Vec<HashMap<String, Vec<String>>> = origins
            .iter()
            .map(|o| HashMap::from([(o.symbol.id.clone(), vec![o.symbol.id.clone()])]))
            .collect();

        for hop in 1..=opts.expansion_depth {
            let mut frontier_owners: HashMap<String, Vec<usize>> = HashMap::new();
            for (oi, fset) in origin_frontiers.iter().enumerate() {
                for nid in fset {
                    frontier_owners.entry(nid.clone()).or_default().push(oi);
                }
            }
            if frontier_owners.is_empty() {
                break;
            }
            let mut global_frontier: Vec<String> = frontier_owners.keys().cloned().collect();
            debug_assert!(global_frontier.iter().all(|id| !ambiguous_ids.contains(id)));
            global_frontier.sort();
            let frontier_set: BTreeSet<String> = global_frontier.iter().cloned().collect();
            let starts: Vec<GraphSelector> = global_frontier
                .iter()
                .map(|id| GraphSelector::by_id(id.clone()))
                .collect();

            let want_callers = opts.caller_weight > 0.0;
            let want_tests = opts.test_weight > 0.0;
            let want_in_calls = want_callers || want_tests;
            let want_out_calls = opts.callee_weight > 0.0;
            let want_impl = opts.implementation_weight > 0.0;
            let want_in_imports = opts.import_weight > 0.0;
            let want_out_imports = opts.import_weight > 0.0 && opts.include_outgoing_imports;

            // Each entry: (relation, direction_label, result of graph_traverse)
            let mut traversals: Vec<TraversalBatch> = Vec::new();
            if want_in_calls {
                traversals.push((
                    GraphRelation::Callers,
                    "in",
                    run_traverse(engine, &starts, "in", &["calls"], &ctx, &opts),
                ));
            }
            if want_out_calls {
                traversals.push((
                    GraphRelation::Callees,
                    "out",
                    run_traverse(engine, &starts, "out", &["calls"], &ctx, &opts),
                ));
            }
            if want_impl {
                traversals.push((
                    GraphRelation::Implementations,
                    "in",
                    run_traverse(engine, &starts, "in", &["inheritance"], &ctx, &opts),
                ));
            }
            if want_in_imports {
                traversals.push((
                    GraphRelation::Imports,
                    "in",
                    run_traverse(engine, &starts, "in", &["imports"], &ctx, &opts),
                ));
            }
            if want_out_imports {
                traversals.push((
                    GraphRelation::Imports,
                    "out",
                    run_traverse(engine, &starts, "out", &["imports"], &ctx, &opts),
                ));
            }

            // Collect per-channel fanout-applied edges in deterministic order.
            let mut channel_edges: Vec<(GraphRelation, &'static str, FlatEdgeList<'_>)> =
                Vec::new();
            let mut scan_trunc = false;
            let mut new_meta_this_hop: HashMap<String, NeighborMeta> = HashMap::new();

            for (rel, dir, tr) in &traversals {
                scan_trunc |= tr.truncated;
                let is_in = *dir == "in";
                let node_map: HashMap<&str, &GraphTraverseNode> =
                    tr.nodes.iter().map(|n| (n.id.as_str(), n)).collect();

                // Filter and dedupe per (frontier_id, neighbor_id), keeping best edge.
                let mut best_pair: BTreeMap<(String, String), (f32, GraphTraverseEdge)> =
                    BTreeMap::new();
                for e in &tr.edges {
                    let (fid, nid) = if is_in {
                        (&e.dst, &e.src)
                    } else {
                        (&e.src, &e.dst)
                    };
                    if fid == nid || !frontier_set.contains(fid) {
                        continue;
                    }
                    if ambiguous_ids.contains(nid) || ambiguous_ids.contains(fid) {
                        coverage.edges_filtered += 1;
                        continue;
                    }
                    let Some(nnode) = node_map.get(nid.as_str()) else {
                        coverage.edges_filtered += 1;
                        continue;
                    };
                    let Some(fnode) = node_map.get(fid.as_str()) else {
                        coverage.edges_filtered += 1;
                        continue;
                    };
                    if !ctx.edge_ok(e)
                        || !ctx.expand_neighbor_ok(
                            &nnode.repo,
                            &nnode.path,
                            &fnode.repo,
                            &seed_repos,
                        )
                    {
                        coverage.edges_filtered += 1;
                        continue;
                    }
                    let pair = (fid.clone(), nid.clone());
                    let replace = match best_pair.get(&pair) {
                        None => true,
                        Some((bc, be)) => {
                            let key_new = (
                                -e.confidence,
                                e.repo.as_str(),
                                e.path.as_str(),
                                e.line,
                                e.col,
                            );
                            let key_old =
                                (-bc, be.repo.as_str(), be.path.as_str(), be.line, be.col);
                            key_new.partial_cmp(&key_old).is_some_and(|o| o.is_lt())
                        }
                    };
                    if replace {
                        best_pair.insert(pair, (e.confidence, e.clone()));
                    }
                }

                // Split Callers vs Tests by caller is_test flag; other channels pass through.
                let mut split_groups: Vec<(GraphRelation, FanoutGroups)> = Vec::new();
                match rel {
                    GraphRelation::Callers if want_in_calls => {
                        let mut callers: BTreeMap<String, Vec<(String, GraphTraverseEdge)>> =
                            BTreeMap::new();
                        let mut tests: BTreeMap<String, Vec<(String, GraphTraverseEdge)>> =
                            BTreeMap::new();
                        for ((fid, nid), (_, e)) in best_pair {
                            let Some(sym) = ctx.symbol_by_id(&nid) else {
                                coverage.edges_filtered += 1;
                                continue;
                            };
                            let meta = NeighborMeta {
                                repo: sym.repo.clone(),
                                path: sym.path.clone(),
                                line: sym.start_line.max(1),
                                col: sym.col,
                                symbol: Some(sym.clone()),
                            };
                            if sym.is_test {
                                if want_tests {
                                    tests.entry(fid).or_default().push((nid.clone(), e));
                                    new_meta_this_hop.entry(nid).or_insert(meta);
                                } else {
                                    coverage.edges_filtered += 1;
                                }
                            } else if want_callers {
                                callers.entry(fid).or_default().push((nid.clone(), e));
                                new_meta_this_hop.entry(nid).or_insert(meta);
                            } else {
                                coverage.edges_filtered += 1;
                            }
                        }
                        if want_callers {
                            split_groups.push((GraphRelation::Callers, callers));
                        }
                        if want_tests {
                            split_groups.push((GraphRelation::Tests, tests));
                        }
                    }
                    GraphRelation::Callees => {
                        let mut m: BTreeMap<String, Vec<(String, GraphTraverseEdge)>> =
                            BTreeMap::new();
                        for ((fid, nid), (_, e)) in best_pair {
                            m.entry(fid).or_default().push((nid, e));
                        }
                        split_groups.push((GraphRelation::Callees, m));
                    }
                    GraphRelation::Implementations => {
                        let mut m: BTreeMap<String, Vec<(String, GraphTraverseEdge)>> =
                            BTreeMap::new();
                        for ((fid, nid), (_, e)) in best_pair {
                            m.entry(fid).or_default().push((nid, e));
                        }
                        split_groups.push((GraphRelation::Implementations, m));
                    }
                    _ => {
                        let mut m: BTreeMap<String, Vec<(String, GraphTraverseEdge)>> =
                            BTreeMap::new();
                        for ((fid, nid), (_, e)) in best_pair {
                            m.entry(fid).or_default().push((nid, e));
                        }
                        split_groups.push((*rel, m));
                    }
                }

                for (channel_rel, mut by_frontier) in split_groups {
                    let mut flat: Vec<(&GraphTraverseNode, GraphTraverseEdge)> = Vec::new();
                    for list in by_frontier.values_mut() {
                        list.sort_by(|a, b| {
                            b.1.confidence
                                .total_cmp(&a.1.confidence)
                                .then_with(|| a.0.cmp(&b.0))
                        });
                        if list.len() > opts.fanout {
                            truncation.fanout = true;
                            list.truncate(opts.fanout);
                        }
                        for (nid, e) in list.iter() {
                            if let Some(nnode) = node_map.get(nid.as_str()) {
                                flat.push((nnode, e.clone()));
                            }
                        }
                    }
                    flat.sort_by(|(na, ea), (nb, eb)| {
                        let fa = if is_in { &ea.dst } else { &ea.src };
                        let fb = if is_in { &eb.dst } else { &eb.src };
                        fa.cmp(fb)
                            .then_with(|| na.id.cmp(&nb.id))
                            .then_with(|| ea.line.cmp(&eb.line))
                    });
                    channel_edges.push((channel_rel, *dir, flat));
                }
            }
            truncation.traversal_scan |= scan_trunc;

            let mut current_hop_new: Vec<BTreeSet<String>> =
                (0..n_origins).map(|_| BTreeSet::new()).collect();
            let mut current_hop_chains: Vec<HashMap<String, Vec<String>>> =
                (0..n_origins).map(|_| HashMap::new()).collect();
            let mut hop_hit_budget = false;
            let mut hop_added = false;

            for (rel, dir, flat) in &channel_edges {
                let relation_weight = match rel {
                    GraphRelation::Callers => opts.caller_weight,
                    GraphRelation::Callees => opts.callee_weight,
                    GraphRelation::Imports => opts.import_weight,
                    GraphRelation::Implementations => opts.implementation_weight,
                    GraphRelation::Tests => opts.test_weight,
                };
                if relation_weight <= 0.0 {
                    continue;
                }
                let hop_decay = opts.depth_decay.powi((hop - 1) as i32);
                for (nnode, e) in flat {
                    let fid = if *dir == "in" { &e.dst } else { &e.src };
                    let Some(owners) = frontier_owners.get(fid) else {
                        continue;
                    };
                    let nid = &nnode.id;
                    for &oi in owners {
                        if origin_reached[oi].contains(nid) {
                            continue;
                        }
                        if !all_graph_nodes.contains(nid)
                            && all_graph_nodes.len() >= opts.max_graph_nodes
                        {
                            truncation.node_budget = true;
                            continue;
                        }
                        if total_contrib >= opts.max_graph_contributions {
                            truncation.contribution_budget = true;
                            hop_hit_budget = true;
                            break;
                        }

                        let meta = if let Some(m) = new_meta_this_hop.get(nid) {
                            m.clone()
                        } else {
                            let Some(sym) = ctx.symbol_by_id(nid) else {
                                continue;
                            };
                            let line = if nnode.kind == "module" {
                                ctx.module_hit_line(&sym.repo, &sym.path, &e.path, e.line)
                            } else {
                                sym.start_line.max(1)
                            };
                            let m = NeighborMeta {
                                repo: sym.repo.clone(),
                                path: sym.path.clone(),
                                line,
                                col: if nnode.kind == "module" { 0 } else { sym.col },
                                symbol: Some(sym),
                            };
                            new_meta_this_hop.insert(nid.clone(), m.clone());
                            m
                        };

                        let value = relation_weight
                            * f64::from(e.confidence)
                            * origins[oi].base_norm
                            * hop_decay;
                        if !value.is_finite() || value <= 0.0 {
                            continue;
                        }

                        all_graph_nodes.insert(nid.clone());
                        node_meta_all
                            .entry(nid.clone())
                            .or_insert_with(|| meta.clone());
                        *node_graph_score.entry(nid.clone()).or_insert(0.0) += value;
                        let fkey = (meta.repo.clone(), meta.path.clone());
                        *file_graph_score.entry(fkey.clone()).or_insert(0.0) += value;

                        let chain = match current_hop_chains[oi].get(nid) {
                            Some(c) => c.clone(),
                            None => {
                                let mut c = prev_chains[oi]
                                    .get(fid)
                                    .cloned()
                                    .unwrap_or_else(|| vec![origins[oi].symbol.id.clone()]);
                                if c.last() != Some(nid) {
                                    c.push(nid.clone());
                                }
                                current_hop_chains[oi].insert(nid.clone(), c.clone());
                                current_hop_new[oi].insert(nid.clone());
                                c
                            }
                        };

                        file_prov.entry(fkey).or_default().push(GraphProvenance {
                            kind: ProvenanceKind::GraphEdge,
                            relation: Some(*rel),
                            direction: Some((*dir).to_string()),
                            hop,
                            root_symbol_id: Some(origins[oi].symbol.id.clone()),
                            from_symbol_id: Some(fid.clone()),
                            to_symbol_id: Some(nid.clone()),
                            chain,
                            witness_repo: e.repo.clone(),
                            witness_path: e.path.clone(),
                            witness_line: e.line,
                            edge_type: Some(e.edge_type.clone()),
                            ref_kind: Some(e.ref_kind.clone()),
                            resolved_by: e.resolved_by.clone(),
                            confidence: e.confidence,
                            score: value,
                        });
                        total_contrib += 1;
                        hop_added = true;
                        *by_relation.entry(rel.as_str().to_string()).or_insert(0) += 1;
                    }
                    if hop_hit_budget {
                        break;
                    }
                }
                if hop_hit_budget {
                    break;
                }
            }

            let mut any_active = false;
            for oi in 0..n_origins {
                for nid in &current_hop_new[oi] {
                    origin_reached[oi].insert(nid.clone());
                }
                origin_frontiers[oi] = std::mem::take(&mut current_hop_new[oi]);
                prev_chains[oi] = std::mem::take(&mut current_hop_chains[oi]);
                if !origin_frontiers[oi].is_empty() {
                    any_active = true;
                }
            }
            if hop_added {
                coverage.max_depth_reached = coverage.max_depth_reached.max(hop);
            }
            if truncation.contribution_budget || !any_active {
                break;
            }
        }
    }

    coverage.graph_nodes_discovered = all_graph_nodes.len();
    coverage.graph_contributions = total_contrib;
    coverage.by_relation = by_relation;

    // ---- 5. Merge seed files and graph-discovered files into GraphHit ----
    let mut file_best_node: HashMap<(String, String), (f64, String)> = HashMap::new();
    for (nid, &score) in &node_graph_score {
        let Some(meta) = node_meta_all.get(nid) else {
            continue;
        };
        let key = (meta.repo.clone(), meta.path.clone());
        let cand = (score, nid.clone());
        let better = match file_best_node.get(&key) {
            None => true,
            Some((bs, bid)) => score > *bs + 1e-12 || ((*bs - score).abs() <= 1e-12 && nid < bid),
        };
        if better {
            file_best_node.insert(key, cand);
        }
    }

    let mut candidates: Vec<(Option<usize>, GraphHit)> = Vec::new();
    let mut seen_files: BTreeSet<(String, String)> = BTreeSet::new();

    for (key, entry) in &seeds {
        if !ctx.file_live(&key.0, &key.1) {
            continue;
        }
        seen_files.insert(key.clone());
        let base_norm = base_norm_of(entry);
        let gscore = file_graph_score.get(key).copied().unwrap_or(0.0);
        let final_score = base_norm + opts.graph_weight * gscore;
        let pin_idx = pinned_keys.iter().position(|k| k == key);
        let prov = build_seed_provenance(entry, base_norm);
        push_file_hit(
            &mut candidates,
            pin_idx,
            entry.hit.clone(),
            entry.rrf,
            entry.lex_rank,
            entry.bm25_rank,
            entry.sem_rank,
            base_norm,
            gscore,
            final_score,
            pin_idx.is_some(),
            entry.symbol.as_ref().map(|s| {
                (
                    s.id.clone(),
                    s.qualified_name.clone(),
                    s.kind.clone(),
                    s.is_test,
                )
            }),
            prov,
            file_prov.get(key),
            opts.max_provenance_per_hit,
            &mut truncation,
        );
    }

    let mut graph_only_keys: Vec<(String, String)> = file_graph_score.keys().cloned().collect();
    graph_only_keys.sort();
    for key in graph_only_keys {
        if seen_files.contains(&key) {
            continue;
        }
        if !ctx.seed_hit_ok(&key.0, &key.1, Lang::from_path(&key.1)) {
            continue;
        }
        let best_node = file_best_node.get(&key).map(|(_, id)| id.as_str());
        let meta = best_node.and_then(|id| node_meta_all.get(id));
        let line = meta.map(|m| m.line).unwrap_or(1).max(1);
        let col = meta.map(|m| m.col).unwrap_or(0);
        let snippet = ctx.snippet_at(&key.0, &key.1, line);
        let hit = SearchHit {
            repo: key.0.clone(),
            path: key.1.clone(),
            line,
            col,
            snippet,
            score: 0.0,
            lang: Lang::from_path(&key.1),
        };
        let gscore = file_graph_score.get(&key).copied().unwrap_or(0.0);
        let final_score = opts.graph_weight * gscore;
        let sym_info = meta.and_then(|m| {
            m.symbol.as_ref().map(|s| {
                (
                    s.id.clone(),
                    s.qualified_name.clone(),
                    s.kind.clone(),
                    s.is_test,
                )
            })
        });
        push_file_hit(
            &mut candidates,
            None,
            hit,
            0.0,
            None,
            None,
            None,
            0.0,
            gscore,
            final_score,
            false,
            sym_info,
            Vec::new(),
            file_prov.get(&key),
            opts.max_provenance_per_hit,
            &mut truncation,
        );
    }

    candidates.sort_by(|(pa, a), (pb, b)| match (pa, pb) {
        (Some(ia), Some(ib)) => ia.cmp(ib),
        (Some(_), None) => std::cmp::Ordering::Less,
        (None, Some(_)) => std::cmp::Ordering::Greater,
        (None, None) => b
            .final_score
            .total_cmp(&a.final_score)
            .then_with(|| a.hit.repo.cmp(&b.hit.repo))
            .then_with(|| a.hit.path.cmp(&b.hit.path))
            .then_with(|| a.hit.line.cmp(&b.hit.line)),
    });

    let total_candidates = candidates.len();
    truncation.result_limit = total_candidates > opts.limit;
    let hits: Vec<GraphHit> = candidates
        .into_iter()
        .take(opts.limit)
        .map(|(_, h)| h)
        .collect();
    coverage.graph_hit_count = hits.iter().filter(|h| h.graph_contributions > 0).count();
    coverage.graph_only_hit_count = hits
        .iter()
        .filter(|h| {
            h.graph_contributions > 0
                && h.lex_rank.is_none()
                && h.bm25_rank.is_none()
                && h.sem_rank.is_none()
                && !h.pinned_exact
        })
        .count();

    truncation.finalize();
    Ok(GraphRetrievalResponse {
        returned: hits.len(),
        hits,
        total_candidates,
        coverage,
        truncation,
        ambiguous_candidates,
        took_ms: t0.elapsed().as_millis() as u64,
    })
}

#[allow(clippy::too_many_arguments)]
fn push_file_hit(
    out: &mut Vec<(Option<usize>, GraphHit)>,
    pin_idx: Option<usize>,
    mut hit: SearchHit,
    rrf: f64,
    lex_rank: Option<usize>,
    bm25_rank: Option<usize>,
    sem_rank: Option<usize>,
    base_norm: f64,
    gscore: f64,
    final_score: f64,
    pinned_exact: bool,
    sym_info: Option<(String, String, String, bool)>,
    seed_prov: Vec<GraphProvenance>,
    graph_prov: Option<&Vec<GraphProvenance>>,
    max_prov: usize,
    truncation: &mut GraphTruncation,
) {
    hit.score = final_score as f32;
    let mut provenance: Vec<GraphProvenance> = seed_prov;
    let mut glist = graph_prov.cloned().unwrap_or_default();
    glist.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then(a.hop.cmp(&b.hop))
            .then_with(|| a.root_symbol_id.cmp(&b.root_symbol_id))
            .then_with(|| a.witness_repo.cmp(&b.witness_repo))
            .then_with(|| a.witness_path.cmp(&b.witness_path))
            .then(a.witness_line.cmp(&b.witness_line))
            .then_with(|| a.relation.cmp(&b.relation))
    });
    let graph_contributions = glist.len();
    if glist.len() > max_prov {
        glist.truncate(max_prov);
        truncation.provenance = true;
    }
    provenance.append(&mut glist);
    let (symbol_id, symbol_name, symbol_kind, is_test) = match sym_info {
        Some((id, n, k, t)) => (Some(id), Some(n), Some(k), t),
        None => (None, None, None, false),
    };
    out.push((
        pin_idx,
        GraphHit {
            hit,
            rrf,
            lex_rank,
            bm25_rank,
            sem_rank,
            rerank_score: None,
            final_score,
            base_score: base_norm,
            graph_score: gscore,
            pinned_exact,
            symbol_id,
            symbol_name,
            symbol_kind,
            is_test,
            graph_contributions,
            provenance,
        },
    ));
}

fn build_seed_provenance(entry: &SeedEntry, base_norm: f64) -> Vec<GraphProvenance> {
    let mut out = Vec::new();
    let specs = [
        (
            entry.lex_rank,
            ProvenanceKind::SeedLexical,
            entry.leg_terms[0],
            "lexical",
        ),
        (
            entry.bm25_rank,
            ProvenanceKind::SeedBm25,
            entry.leg_terms[1],
            "bm25",
        ),
        (
            entry.sem_rank,
            ProvenanceKind::SeedSemantic,
            entry.leg_terms[2],
            "semantic",
        ),
    ];
    for (rank, kind, term, label) in specs {
        if rank.is_some() {
            out.push(GraphProvenance {
                kind,
                relation: None,
                direction: None,
                hop: 0,
                root_symbol_id: None,
                from_symbol_id: None,
                to_symbol_id: None,
                chain: Vec::new(),
                witness_repo: entry.hit.repo.clone(),
                witness_path: entry.hit.path.clone(),
                witness_line: entry.hit.line,
                edge_type: None,
                ref_kind: None,
                resolved_by: label.to_string(),
                confidence: 1.0,
                score: term,
            });
        }
    }
    if entry.exact_symbol_seed {
        out.push(GraphProvenance {
            kind: ProvenanceKind::SeedExactSymbol,
            relation: None,
            direction: None,
            hop: 0,
            root_symbol_id: entry.symbol.as_ref().map(|s| s.id.clone()),
            from_symbol_id: None,
            to_symbol_id: entry.symbol.as_ref().map(|s| s.id.clone()),
            chain: entry
                .symbol
                .as_ref()
                .map(|s| vec![s.id.clone()])
                .unwrap_or_default(),
            witness_repo: entry.hit.repo.clone(),
            witness_path: entry.hit.path.clone(),
            witness_line: entry.hit.line,
            edge_type: None,
            ref_kind: None,
            resolved_by: "resolve_symbol".to_string(),
            confidence: 1.0,
            score: base_norm,
        });
    }
    out
}

fn fuse_seed_legs(
    lex: &[SearchHit],
    bm25: &[SearchHit],
    sem: &[SearchHit],
    opts: &GraphRetrievalOptions,
) -> BTreeMap<(String, String), SeedEntry> {
    let mut map: BTreeMap<(String, String), SeedEntry> = BTreeMap::new();
    let legs = [(lex, 0usize), (bm25, 1usize), (sem, 2usize)];
    for (hits, li) in legs {
        let weight = opts.fusion_weights[li];
        if weight <= 0.0 {
            continue;
        }
        let (mut mn, mut mx) = (f32::INFINITY, f32::NEG_INFINITY);
        for h in hits {
            mn = mn.min(h.score);
            mx = mx.max(h.score);
        }
        let flat = mx
            .partial_cmp(&mn)
            .is_none_or(|o| o != std::cmp::Ordering::Greater);
        let mut repeats: HashMap<(String, String), u32> = HashMap::new();
        for (i, h) in hits.iter().enumerate() {
            let rank = i + 1;
            let key = (h.repo.clone(), h.path.clone());
            let n = repeats.entry(key.clone()).or_insert(0);
            let damp = match *n {
                0 => 1.0,
                1 => 0.5,
                2 => 0.25,
                _ => 0.0,
            };
            *n += 1;
            let entry = map.entry(key).or_insert_with(|| SeedEntry::from_hit(h));
            let unit = match opts.fusion {
                FusionMethod::Rrf => 1.0 / (opts.rrf_k + rank as f64),
                FusionMethod::CombMnz => {
                    if flat {
                        1.0
                    } else {
                        f64::from(h.score - mn) / f64::from(mx - mn)
                    }
                }
            };
            entry.rrf += damp * weight * unit;
            if entry.leg_terms[li] == 0.0 {
                entry.leg_terms[li] = weight / (opts.rrf_k + rank as f64);
            }
            let slot = match li {
                0 => &mut entry.lex_rank,
                1 => &mut entry.bm25_rank,
                _ => &mut entry.sem_rank,
            };
            if slot.is_none() {
                entry.n_legs += 1;
            }
            *slot = Some(slot.map_or(rank, |r: usize| r.min(rank)));
            if rank < entry.best_rank {
                entry.best_rank = rank;
                entry.hit = h.clone();
            }
        }
    }
    let mut out = map;
    if opts.fusion == FusionMethod::CombMnz {
        for e in out.values_mut() {
            e.rrf *= f64::from(e.n_legs);
        }
    }
    out
}

fn run_traverse(
    engine: &Engine,
    starts: &[GraphSelector],
    direction: &str,
    edge_types: &[&str],
    ctx: &Ctx<'_>,
    opts: &GraphRetrievalOptions,
) -> indexio_query::GraphTraverseResult {
    let scan_fanout = opts.scan_fanout.max(opts.fanout).max(1);
    let max_edges =
        (starts.len().saturating_mul(scan_fanout).saturating_mul(2)).clamp(256, 100_000);
    let max_nodes = (starts.len().saturating_mul(scan_fanout)).clamp(64, 25_000);
    let t_opts = GraphTraverseOptions {
        edge_types: edge_types.iter().map(|s| (*s).to_string()).collect(),
        direction: direction.to_string(),
        depth: 1,
        scope: "all".to_string(),
        include_heuristic: opts.include_heuristic,
        max_nodes,
        max_edges,
        max_fanout: scan_fanout,
        offset: 0,
        limit: max_edges.saturating_add(1),
    };
    let _ = ctx;
    engine.graph_traverse(starts, ctx.current.as_deref(), &t_opts)
}

fn resolve_seed_symbol(ctx: &Ctx<'_>, repo: &str, path: &str, line: u32) -> Option<SymbolNode> {
    let outline = ctx.engine.outline_cached(repo, path)?;
    let item = outline
        .iter()
        .filter(|it| {
            let d = if line < it.start_line {
                it.start_line - line
            } else {
                line.saturating_sub(it.end_line)
            };
            d <= 10
        })
        .min_by_key(|it| {
            let d = if line < it.start_line {
                it.start_line - line
            } else {
                line.saturating_sub(it.end_line)
            };
            (d, std::cmp::Reverse(it.start_line), it.start_line)
        })?;
    let sel = GraphSelector {
        symbol: Some(item.name.clone()),
        repo: Some(repo.to_string()),
        path: Some(path.to_string()),
        line: Some(item.start_line),
        ..Default::default()
    };
    let res = ctx.engine.graph_resolve(&sel, ctx.current.as_deref(), 20);
    if res.resolved && !res.ambiguous {
        res.symbol
    } else {
        None
    }
}

fn line_snippet(content: &[u8], line: u32) -> String {
    let text = String::from_utf8_lossy(content);
    let raw = text
        .lines()
        .nth(line.saturating_sub(1) as usize)
        .unwrap_or("");
    let t = raw.trim();
    if t.chars().count() <= SNIPPET_MAX_CHARS {
        t.to_string()
    } else {
        t.chars().take(SNIPPET_MAX_CHARS).collect()
    }
}

fn path_alt_matches(path_lower: &str, alt: &str) -> bool {
    let (start, alt) = match alt.strip_prefix('^') {
        Some(a) => (true, a),
        None => (false, alt),
    };
    let (end, alt) = match alt.strip_suffix('$') {
        Some(a) => (true, a),
        None => (false, alt),
    };
    if alt.is_empty() {
        return false;
    }
    let alt = alt.to_ascii_lowercase();
    match (start, end) {
        (true, true) => path_lower == alt,
        (true, false) => path_lower.starts_with(&alt),
        (false, true) => path_lower.ends_with(&alt),
        (false, false) => path_lower.contains(&alt),
    }
}

fn is_filter_token(tok: &str) -> bool {
    tok.starts_with("repo:")
        || tok.starts_with("path:")
        || tok.starts_with("lang:")
        || tok.starts_with("case:")
}

fn strip_filter_tokens(q: &str) -> String {
    q.split_whitespace()
        .filter(|t| !is_filter_token(t))
        .collect::<Vec<_>>()
        .join(" ")
}

fn simple_path_filter(p: &Option<String>) -> Option<String> {
    p.as_ref()
        .filter(|s| !s.contains(['|', '^', '$']) && !s.is_empty())
        .cloned()
}

fn is_ident_segment(seg: &str) -> bool {
    let mut chars = seg.chars();
    match chars.next() {
        Some(c) if c.is_alphabetic() || c == '_' => {}
        _ => return false,
    }
    chars.all(|c| c.is_alphanumeric() || c == '_')
}

pub(crate) fn identifier_query(q: &str) -> Option<(String, String)> {
    let rest: Vec<&str> = q
        .split_whitespace()
        .filter(|t| !is_filter_token(t))
        .collect();
    if rest.len() != 1 {
        return None;
    }
    let s = rest[0];
    let norm = s.replace("::", ".");
    if !norm.split('.').all(is_ident_segment) {
        return None;
    }
    let bare = s
        .rsplit("::")
        .next()
        .unwrap_or(s)
        .rsplit('.')
        .next()
        .unwrap_or(s)
        .to_string();
    Some((s.to_string(), bare))
}

#[cfg(test)]
mod unit_tests {
    use super::*;

    #[test]
    fn identifier_query_extraction() {
        assert_eq!(
            identifier_query("foo_bar"),
            Some(("foo_bar".to_string(), "foo_bar".to_string()))
        );
        assert_eq!(
            identifier_query("Foo::bar repo:alpha"),
            Some(("Foo::bar".to_string(), "bar".to_string()))
        );
        assert_eq!(
            identifier_query("mod.Foo::bar"),
            Some(("mod.Foo::bar".to_string(), "bar".to_string()))
        );
        assert_eq!(identifier_query("foo bar"), None);
        assert_eq!(identifier_query("foo|bar"), None);
        assert_eq!(identifier_query("path:src/foo.rs"), None);
        assert_eq!(identifier_query(""), None);
        assert_eq!(identifier_query("123abc"), None);
    }

    #[test]
    fn filter_stripping_and_path_matching() {
        assert_eq!(
            strip_filter_tokens("cursor pos repo:alpha path:src lang:rust"),
            "cursor pos"
        );
        assert!(path_alt_matches("src/foo/bar.rs", "^src/foo/bar.rs$"));
        assert!(path_alt_matches("src/foo/bar.rs", "foo/bar"));
        assert!(!path_alt_matches("src/foo/bar.rs", "^other$"));
        assert!(!path_alt_matches("anything", ""));
    }

    #[test]
    fn snippet_bounds_and_nan_safety() {
        assert_eq!(line_snippet(b"", 1), "");
        assert_eq!(
            line_snippet(b"first\n  second  \nthird", 2),
            "second"
        );
        assert_eq!(
            line_snippet(
                b"a
b", 99
            ),
            ""
        );
        let long = format!(
            "{}
",
            "x".repeat(500)
        );
        assert_eq!(
            line_snippet(long.as_bytes(), 1).chars().count(),
            SNIPPET_MAX_CHARS
        );

        let o = GraphRetrievalOptions {
            graph_weight: f64::NAN,
            depth_decay: f64::INFINITY,
            min_confidence: f32::NAN,
            rrf_k: -3.0,
            fanout: 5,
            scan_fanout: 1,
            ..Default::default()
        }
        .sanitized();
        assert_eq!(o.graph_weight, 0.75);
        assert_eq!(o.depth_decay, 0.5);
        assert_eq!(o.min_confidence, 0.80);
        assert!(o.rrf_k > 0.0);
        assert_eq!(o.scan_fanout, 5);
    }

    #[test]
    fn liveness_and_content_caches_dedup_repeated_lookups() {
        use indexio_index::ShardWriter;
        let dir = tempfile::tempdir().unwrap();
        let shards = dir.path().join("shards");
        std::fs::create_dir_all(&shards).unwrap();
        let mut w = ShardWriter::new(&shards).unwrap();
        for (repo_id, path, src) in [
            (
                0u32,
                "src/a.rs",
                "pub fn a_fn() -> u32 { 1 }
",
            ),
            (
                0u32,
                "src/b.rs",
                "pub fn b_fn() -> u32 { 2 }
",
            ),
        ] {
            let bytes = src.as_bytes();
            let (symbols, calls, graph) = indexio_symbols::extract_with_graph(Lang::Rust, bytes);
            let art = indexio_types::ExtractedArtifact {
                ngrams: indexio_core::grams::extract(
                    bytes,
                    &indexio_core::grams::CommonGrams::empty(),
                ),
                symbols,
                calls,
                raw_len: bytes.len() as u32,
                lang: Lang::Rust,
                graph,
            };
            let meta = indexio_types::DocMeta {
                blob: indexio_types::BlobId::from_content(bytes),
                repo_id,
                path: path.to_string(),
                lang: Lang::Rust,
                raw_len: bytes.len() as u32,
            };
            w.add_doc(&meta, bytes, &art).unwrap();
        }
        w.finish(&["alpha".to_string()]).unwrap();
        let eng = Engine::open(dir.path()).unwrap();
        let mut ctx = Ctx {
            engine: &eng,
            opts: GraphRetrievalOptions::default(),
            filters: Filters::default(),
            explicit_repo: None,
            current: None,
            live_cache: HashMap::new(),
            content_cache: HashMap::new(),
            symbol_cache: HashMap::new(),
        };
        for _ in 0..50 {
            assert!(ctx.file_live("alpha", "src/a.rs"));
            assert!(ctx.file_live("alpha", "src/b.rs"));
            assert!(ctx.content("alpha", "src/a.rs").is_some());
            assert!(ctx.content("alpha", "src/b.rs").is_some());
        }
        assert_eq!(ctx.live_cache.len(), 1);
        assert_eq!(ctx.live_cache["alpha"].len(), 2);
        assert_eq!(ctx.content_cache["alpha"].len(), 2);
        assert!(!ctx.file_live("alpha", "src/missing.rs"));
        assert_eq!(ctx.live_cache["alpha"].len(), 3);
    }
}
