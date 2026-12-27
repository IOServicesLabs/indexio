use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use indexio_query::{
    Engine, GraphReference, GraphReferenceOptions, GraphSelector, GraphTraverseNode,
    GraphTraverseOptions, SymbolNode,
};
use indexio_types::Lang;

use crate::util::{
    code_stem, content_hit_compatible, hex_bytes, is_test_path, json_cost, normalize_path,
    truncate_chars, NodeFlagsCache,
};

const HARD_MAX_TOKENS: usize = 200_000;
const HARD_MAX_BYTES: usize = 2 * 1024 * 1024;
const HARD_MAX_ITEMS: usize = 2_000;
const SITE_SNIPPET_CHARS: usize = 160;

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ContextStatus {
    Resolved,
    Ambiguous,
    Unresolved,
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct ContextOptions {
    pub max_tokens: usize,
    pub max_bytes: usize,
    pub max_source_lines: u32,
    pub max_nodes: usize,
    pub max_edges: usize,
    pub max_candidates: usize,
    pub max_imports: usize,
    pub max_sites_per_item: usize,
    pub max_doc_lines: usize,
    pub max_doc_chars: usize,
    pub include_callers: bool,
    pub include_callees: bool,
    pub include_implementations: bool,
    pub include_imports: bool,
    pub include_docs: bool,
    pub include_related_tests: bool,
    /// Allow bounded literal search in test/importer files to find related tests
    /// whose calls sit inside macro token trees that extractors do not index.
    pub include_test_content_fallback: bool,
    /// `"repo"` (target's repo, default) or `"all"` (all repos visible to the Engine's ACL).
    pub scope: String,
    pub include_heuristic: bool,
}

impl Default for ContextOptions {
    fn default() -> Self {
        Self {
            max_tokens: 2_000,
            max_bytes: 32_768,
            max_source_lines: 120,
            max_nodes: 64,
            max_edges: 160,
            max_candidates: 20,
            max_imports: 32,
            max_sites_per_item: 3,
            max_doc_lines: 40,
            max_doc_chars: 2_000,
            include_callers: true,
            include_callees: true,
            include_implementations: true,
            include_imports: true,
            include_docs: true,
            include_related_tests: true,
            include_test_content_fallback: true,
            scope: "repo".to_string(),
            include_heuristic: false,
        }
    }
}

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct WitnessSite {
    pub repo: String,
    pub path: String,
    pub line: u32,
    pub col: u32,
    pub snippet: String,
    pub resolved_by: String,
    pub confidence: f32,
}

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct RelatedSymbol {
    pub id: Option<String>,
    #[serde(rename = "ref")]
    pub reference: String,
    pub repo: String,
    pub path: String,
    pub name: String,
    pub qualified_name: String,
    pub kind: String,
    pub start_line: u32,
    pub end_line: u32,
    pub signature: String,
    pub is_test: bool,
    pub graph_backed: bool,
    pub relation: String,
    pub ref_kind: String,
    pub resolved_by: String,
    pub confidence: f32,
    pub depth: u32,
    pub sites: Vec<WitnessSite>,
    pub total_sites: usize,
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ModuleTarget {
    pub id: String,
    #[serde(rename = "ref")]
    pub reference: String,
    pub path: String,
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ContextImport {
    pub module: String,
    pub imported_name: String,
    pub local_alias: String,
    pub line: u32,
    pub flags: u32,
    pub raw: Option<String>,
    pub resolved: Vec<ModuleTarget>,
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ContextSource {
    pub text: String,
    pub start_line: u32,
    pub end_line: u32,
    pub returned_lines: usize,
    pub total_lines: u32,
    pub truncated: bool,
    pub content_hash: Option<String>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ContextTruncation {
    pub truncated: bool,
    pub token_budget: bool,
    pub byte_budget: bool,
    pub source_lines: bool,
    pub node_limit: bool,
    pub edge_limit: bool,
    pub candidate_limit: bool,
    pub docs_limit: bool,
    pub upstream_graph_truncated: bool,
    pub omitted: BTreeMap<String, usize>,
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ContextProvenance {
    /// Resolution branch used by `graph_resolve`: `"id"`, `"compiler"`, `"ref"`,
    /// or `"symbol"`, in matching precedence order. `external_symbol` deserializes
    /// into `compiler` and reports `"compiler"`.
    pub selector_kind: String,
    pub graph_backed: bool,
    pub fallback_used: bool,
    pub legacy_candidate_files: usize,
    pub caller_scope: String,
    pub relation_scope: String,
    pub imports_source: String,
    pub docs_source: String,
    pub sources_consulted: Vec<String>,
    pub edge_provenance: BTreeMap<String, usize>,
}

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct SymbolContext {
    pub status: ContextStatus,
    pub resolved: bool,
    pub ambiguous: bool,
    pub symbol: Option<SymbolNode>,
    pub signature: String,
    pub source: Option<ContextSource>,
    pub docs: Vec<String>,
    pub callers: Vec<RelatedSymbol>,
    pub callees: Vec<RelatedSymbol>,
    pub implementations: Vec<RelatedSymbol>,
    pub imports: Vec<ContextImport>,
    pub related_tests: Vec<RelatedSymbol>,
    pub candidates: Vec<SymbolNode>,
    pub total_candidates: usize,
    pub returned_tokens_estimate: usize,
    pub returned_bytes: usize,
    pub truncation: ContextTruncation,
    pub provenance: ContextProvenance,
}

struct Limits {
    max_tokens: usize,
    max_bytes: usize,
    max_source_lines: u32,
    max_nodes: usize,
    max_edges: usize,
    max_candidates: usize,
    max_imports: usize,
    max_sites_per_item: usize,
    max_doc_lines: usize,
    max_doc_chars: usize,
}

impl Limits {
    fn from_opts(o: &ContextOptions) -> Self {
        Self {
            max_tokens: o.max_tokens.min(HARD_MAX_TOKENS),
            max_bytes: o.max_bytes.min(HARD_MAX_BYTES),
            max_source_lines: o.max_source_lines.clamp(1, indexio_query::MAX_SPAN_LINES),
            max_nodes: o.max_nodes.min(HARD_MAX_ITEMS),
            max_edges: o.max_edges.min(HARD_MAX_ITEMS * 4),
            max_candidates: o.max_candidates.clamp(1, 100),
            max_imports: o.max_imports.min(HARD_MAX_ITEMS),
            max_sites_per_item: o.max_sites_per_item.clamp(1, 20),
            max_doc_lines: o.max_doc_lines.min(200),
            max_doc_chars: o.max_doc_chars.min(20_000),
        }
    }
}

struct BudgetTracker {
    max_bytes: usize,
    max_tokens: usize,
    used_bytes: usize,
    used_tokens: usize,
}

impl BudgetTracker {
    fn new<T: serde::Serialize>(base: &T, max_bytes: usize, max_tokens: usize) -> Self {
        let (b, t) = json_cost(base);
        Self { max_bytes, max_tokens, used_bytes: b, used_tokens: t }
    }

    fn try_add<T: serde::Serialize>(&mut self, item: &T) -> Result<(), (bool, bool)> {
        let (bytes, tokens) = json_cost(item);
        let nb = self.used_bytes.saturating_add(bytes).saturating_add(2);
        let nt = self.used_tokens.saturating_add(tokens).saturating_add(1);
        let b_over = nb > self.max_bytes;
        let t_over = nt > self.max_tokens;
        if b_over || t_over {
            return Err((t_over, b_over));
        }
        self.used_bytes = nb;
        self.used_tokens = nt;
        Ok(())
    }
}

/// Resolve `selector` (by `id`, `compiler` (`external_symbol` alias), `ref`, or exact
/// `symbol` plus optional repo/path/line/kind filters) and assemble a budgeted
/// context bundle. `provenance.selector_kind` reports `"id"`, `"compiler"`, `"ref"`,
/// or `"symbol"` in the same precedence order.
///
/// Ambiguity never guesses: `status` is `ContextStatus::Ambiguous` and `candidates`
/// are returned with empty relations and source. Token budgets use the deterministic
/// `estimate_tokens` heuristic (~4 chars/token) measured on the serialized JSON, and
/// source/byte/node/edge caps are enforced independently. Only one source span (the
/// target's own, capped by `max_source_lines` and `MAX_SPAN_LINES`) is emitted; related
/// items are compact metadata plus witness sites, never nested source blocks. All
/// queries run on the supplied `Engine`, so ACLs, overlays, and tombstones apply.
pub fn context_for_symbol(
    engine: &Engine,
    selector: &GraphSelector,
    options: &ContextOptions,
) -> SymbolContext {
    let limits = Limits::from_opts(options);
    let selector_kind = if selector.id.as_deref().is_some_and(|s| !s.trim().is_empty()) {
        "id"
    } else if selector.compiler.as_deref().is_some_and(|s| !s.trim().is_empty()) {
        "compiler"
    } else if selector.reference.as_deref().is_some_and(|s| !s.trim().is_empty()) {
        "ref"
    } else {
        "symbol"
    };
    let mut consulted = BTreeSet::from(["graph_resolve".to_string()]);
    let resolve = engine.graph_resolve(selector, None, limits.max_candidates);

    let mut provenance = ContextProvenance {
        selector_kind: selector_kind.to_string(),
        graph_backed: resolve.graph_backed,
        fallback_used: resolve.fallback_used,
        legacy_candidate_files: 0,
        caller_scope: if options.scope.eq_ignore_ascii_case("all") { "all".into() } else { "repo".into() },
        relation_scope: if options.scope.eq_ignore_ascii_case("all") { "all" } else { "repo" }.to_string(),
        imports_source: if options.include_imports { "file_graph".into() } else { "disabled".into() },
        docs_source: if options.include_docs { "source_text".into() } else { "disabled".into() },
        sources_consulted: Vec::new(),
        edge_provenance: BTreeMap::new(),
    };

    if !resolve.resolved {
        let mut candidates = resolve.candidates.clone();
        candidates.sort_by(|a, b| {
            (&a.repo, &a.path, a.start_line, &a.id).cmp(&(&b.repo, &b.path, b.start_line, &b.id))
        });
        let total_candidates = resolve.total.max(candidates.len());
        candidates.truncate(limits.max_candidates);
        let status = if resolve.ambiguous { ContextStatus::Ambiguous } else { ContextStatus::Unresolved };
        let mut out = SymbolContext {
            status,
            resolved: false,
            ambiguous: resolve.ambiguous,
            symbol: None,
            signature: String::new(),
            source: None,
            docs: Vec::new(),
            callers: Vec::new(),
            callees: Vec::new(),
            implementations: Vec::new(),
            imports: Vec::new(),
            related_tests: Vec::new(),
            candidates: Vec::new(),
            total_candidates,
            returned_tokens_estimate: 0,
            returned_bytes: 0,
            truncation: ContextTruncation::default(),
            provenance,
        };
        let mut tracker = BudgetTracker::new(&out, limits.max_bytes, limits.max_tokens);
        for c in &candidates {
            match tracker.try_add(c) {
                Ok(()) => out.candidates.push(c.clone()),
                Err((t_over, b_over)) => {
                    out.truncation.token_budget |= t_over;
                    out.truncation.byte_budget |= b_over;
                }
            }
        }
        out.truncation.candidate_limit = total_candidates > out.candidates.len();
        if out.truncation.candidate_limit {
            out.truncation.truncated = true;
            out.truncation.omitted.insert(
                "candidates".into(),
                total_candidates.saturating_sub(out.candidates.len()),
            );
        }
        finalize_sizes_budgeted(&mut out, &limits);
        out.provenance.sources_consulted = consulted.into_iter().collect();
        return out;
    }

    let target = resolve.symbol.clone().expect("resolved graph target has symbol");
    provenance.graph_backed = target.graph_backed;
    provenance.fallback_used |= !target.graph_backed;

    let mut out = SymbolContext {
        status: ContextStatus::Resolved,
        resolved: true,
        ambiguous: false,
        symbol: Some(target.clone()),
        signature: target.signature.clone(),
        source: None,
        docs: Vec::new(),
        callers: Vec::new(),
        callees: Vec::new(),
        implementations: Vec::new(),
        imports: Vec::new(),
        related_tests: Vec::new(),
        candidates: Vec::new(),
        total_candidates: 1,
        returned_tokens_estimate: 0,
        returned_bytes: 0,
        truncation: ContextTruncation::default(),
        provenance,
    };

    let content_bytes = engine.file_content(&target.repo, &target.path);
    let content_hash = engine
        .file_version(&target.repo, &target.path)
        .map(|b| hex_bytes(&b));
    let lines: Vec<String> = content_bytes.as_ref().map(|c| split_lines(c)).unwrap_or_default();

    let mut callers_pool: Vec<RelatedSymbol> = Vec::new();
    let mut callees_pool: Vec<RelatedSymbol> = Vec::new();
    let mut impl_pool: Vec<RelatedSymbol> = Vec::new();
    let mut tests_pool: Vec<RelatedSymbol> = Vec::new();
    let mut imports_pool: Vec<ContextImport> = Vec::new();
    let mut docs_pool: Vec<String> = Vec::new();
    let mut docs_capped = false;
    let mut extra_omitted: BTreeMap<String, usize> = BTreeMap::new();

    let query_limit = limits.max_edges.saturating_mul(4).clamp(64, 8_000);
    let mut flags_cache = NodeFlagsCache::default();

    if options.include_callers || options.include_related_tests {
        consulted.insert("graph_references".into());
        let gr = engine.graph_references(
            &GraphSelector::by_id(&target.id),
            None,
            &GraphReferenceOptions {
                scope: out.provenance.caller_scope.clone(),
                ref_kinds: vec!["call".into()],
                include_heuristic: options.include_heuristic,
                offset: 0,
                limit: query_limit,
            },
        );
        out.provenance.fallback_used |= gr.fallback_used;
        out.provenance.legacy_candidate_files = out
            .provenance
            .legacy_candidate_files
            .max(gr.legacy_candidate_files);
        out.truncation.upstream_graph_truncated |= gr.truncated || gr.has_more;
        if (gr.truncated || gr.has_more) && gr.total > gr.returned {
            extra_omitted.insert("callers".into(), gr.total - gr.returned);
        }
        let mut grouped: HashMap<String, RelatedSymbol> = HashMap::new();
        for r in &gr.references {
            if r.enclosing_symbol.as_ref().is_some_and(|s| {
                s.id == target.id || nested_in_target(&s.path, s.start_line, s.end_line, &target)
            }) {
                continue;
            }
            let is_t = r
                .enclosing_symbol
                .as_ref()
                .map(|s| s.is_test || flags_cache.is_test(engine, &s.repo, &s.path, s.start_line, &s.name, &s.kind))
                .unwrap_or(false);
            let rel = caller_relation(r, is_t);
            add_relation_site(
                &mut grouped,
                reference_group_key(r.enclosing_symbol.as_ref(), &r.repo, &r.path, &r.enclosing),
                rel,
                WitnessSite {
                    repo: r.repo.clone(),
                    path: r.path.clone(),
                    line: r.line,
                    col: r.col,
                    snippet: truncate_chars(&r.snippet, SITE_SNIPPET_CHARS).0,
                    resolved_by: r.resolved_by.clone(),
                    confidence: r.confidence,
                },
                limits.max_sites_per_item,
            );
        }
        let mut all_callers: Vec<RelatedSymbol> = grouped.into_values().collect();
        sort_related(&mut all_callers);
        for item in &all_callers {
            let is_test_caller = item.is_test
                || is_test_path(&item.path)
                || flags_cache.is_test(engine, &item.repo, &item.path, item.start_line, &item.name, &item.kind);
            if is_test_caller {
                tests_pool.push(item.clone());
            }
        }
        tests_pool.truncate(limits.max_edges.min(1_000));
        all_callers.truncate(limits.max_edges.min(1_000));
        callers_pool = all_callers;
    }

    if options.include_related_tests && options.include_test_content_fallback {
        consulted.insert("search_lines".into());
        let mut importers: HashSet<(String, String)> = HashSet::new();
        for h in engine.who_imports(&target.repo, &target.path, limits.max_edges.saturating_mul(2).clamp(32, 2_000)) {
            importers.insert((h.repo, h.path));
        }
        let mut mod_imps = HashSet::new();
        let mgt = engine.graph_traverse(
            &[GraphSelector::by_ref(format!("{}:{}", target.repo, target.path))],
            None,
            &GraphTraverseOptions {
                edge_types: vec!["imports".into()],
                direction: "in".into(),
                depth: 1,
                scope: if options.scope.eq_ignore_ascii_case("all") { "all".into() } else { "start_repos".into() },
                include_heuristic: false,
                max_nodes: 512,
                max_edges: 1_024,
                max_fanout: 256,
                offset: 0,
                limit: 512,
            },
        );
        for n in mgt.nodes {
            if n.kind == "module" {
                mod_imps.insert((n.repo, n.path));
            }
        }
        importers.extend(mod_imps);

        let mut q = indexio_query::Query::default();
        q.literals.push(indexio_query::Literal {
            text: target.name.as_bytes().to_vec(),
            phrase: false,
            case_insensitive: false,
        });
        q.filters.lang = Some(Lang::from_path(&target.path));
        if !options.scope.eq_ignore_ascii_case("all") {
            q.filters.repo = Some(target.repo.clone());
        }
        let sr = engine.search_lines(&q, limits.max_edges.saturating_mul(4).clamp(64, 2_000), 16);
        out.truncation.upstream_graph_truncated |= sr.truncated;
        let mut hits = sr.hits;
        hits.sort_by(|a, b| (&a.repo, &a.path, a.line, a.col).cmp(&(&b.repo, &b.path, b.line, b.col)));
        let mut encl_cache: HashMap<(String, String, u32), Option<SymbolNode>> = HashMap::new();
        let mut present: HashSet<String> = tests_pool
            .iter()
            .map(|t| t.id.clone().unwrap_or_else(|| t.reference.clone()))
            .collect();
        for h in hits {
            let path_test = is_test_path(&h.path);
            if !options.scope.eq_ignore_ascii_case("all") && h.repo != target.repo {
                continue;
            }
            let same_file = h.repo == target.repo && h.path == target.path;
            if same_file && h.line >= target.start_line && h.line <= target.end_line {
                continue;
            }
            let is_importer = importers.contains(&(h.repo.clone(), h.path.clone()));
            if !content_hit_compatible(
                &h.snippet,
                &target.name,
                code_stem(&target.path),
                is_importer,
                same_file,
            ) {
                continue;
            }
            let key_e = (h.repo.clone(), h.path.clone(), h.line);
            let encl = encl_cache.entry(key_e).or_insert_with(|| {
                engine
                    .definition_range(&h.repo, &h.path, h.line)
                    .and_then(|(s, e)| {
                        engine
                            .graph_resolve(
                                &GraphSelector::by_ref(format!("{}:{}:{}-{}", h.repo, h.path, s, e)),
                                None,
                                1,
                            )
                            .symbol
                    })
            });
            if let Some(sn) = encl {
                let is_t = flags_cache.is_test(engine, &sn.repo, &sn.path, sn.start_line, &sn.name, &sn.kind);
                if !is_t || sn.id == target.id || nested_in_target(&sn.path, sn.start_line, sn.end_line, &target) {
                    continue;
                }
                if !present.insert(sn.id.clone()) {
                    continue;
                }
                let mut rel = relation_from_symbol_node(sn, "related_test", "call", "content_search", 0.5);
                rel.is_test = true;
                rel.sites.push(WitnessSite {
                    repo: h.repo.clone(),
                    path: h.path.clone(),
                    line: h.line,
                    col: h.col,
                    snippet: truncate_chars(&h.snippet, SITE_SNIPPET_CHARS).0,
                    resolved_by: "content_search".into(),
                    confidence: 0.5,
                });
                rel.total_sites = 1;
                tests_pool.push(rel);
            } else if path_test
                && !same_file
                && !h.snippet.trim_start().starts_with("use ")
                && !h.snippet.trim_start().starts_with("import ")
                && !(h.snippet.trim_start().starts_with("from ") && h.snippet.contains(" import "))
                && present.insert(format!("{}:{}", h.repo, h.path))
            {
                let mut rel = base_relation(
                    None,
                    format!("{}:{}", h.repo, h.path),
                    h.repo.clone(),
                    h.path.clone(),
                    normalize_path(&h.path).rsplit('/').next().unwrap_or(&h.path).to_string(),
                    h.path.clone(),
                    "module".into(),
                    h.line,
                    h.line,
                    "test file scope".into(),
                    true,
                    true,
                    "related_test",
                    "call",
                    "content_search",
                    0.45,
                );
                rel.is_test = true;
                rel.sites.push(WitnessSite {
                    repo: h.repo.clone(),
                    path: h.path.clone(),
                    line: h.line,
                    col: h.col,
                    snippet: truncate_chars(&h.snippet, SITE_SNIPPET_CHARS).0,
                    resolved_by: "content_search".into(),
                    confidence: 0.45,
                });
                rel.total_sites = 1;
                tests_pool.push(rel);
            }
        }
        sort_related(&mut tests_pool);
        tests_pool.truncate(limits.max_edges.min(1_000));
    }

    if options.include_callees {
        consulted.insert("graph_traverse".into());
        let gt = engine.graph_traverse(
            &[GraphSelector::by_id(&target.id)],
            None,
            &GraphTraverseOptions {
                edge_types: vec!["calls".into()],
                direction: "out".into(),
                depth: 1,
                scope: if options.scope.eq_ignore_ascii_case("all") { "all".into() } else { "repo".into() },
                include_heuristic: options.include_heuristic,
                max_nodes: limits.max_nodes.saturating_mul(4).clamp(16, 2_000),
                max_edges: query_limit,
                max_fanout: query_limit,
                offset: 0,
                limit: query_limit,
            },
        );
        out.provenance.fallback_used |= gt.fallback_used;
        out.truncation.upstream_graph_truncated |= gt.truncated;
        let nodes_by_id: HashMap<&str, &GraphTraverseNode> =
            gt.nodes.iter().map(|n| (n.id.as_str(), n)).collect();
        let mut grouped: HashMap<String, RelatedSymbol> = HashMap::new();
        for e in &gt.edges {
            if e.edge_type != "calls" || e.src != target.id {
                continue;
            }
            let Some(n) = nodes_by_id.get(e.dst.as_str()) else { continue };
            if n.id == target.id || nested_in_target(&n.path, n.start_line, n.end_line, &target) {
                continue;
            }
            let is_t = flags_cache.is_test(engine, &n.repo, &n.path, n.start_line, &n.name, &n.kind);
            let mut rel = relation_from_traverse(n, "callee", "call", &e.resolved_by, e.confidence);
            rel.is_test = is_t;
            add_relation_site(
                &mut grouped,
                format!("sym:{}", n.id),
                rel,
                WitnessSite {
                    repo: e.repo.clone(),
                    path: e.path.clone(),
                    line: e.line,
                    col: e.col,
                    snippet: String::new(),
                    resolved_by: e.resolved_by.clone(),
                    confidence: e.confidence,
                },
                limits.max_sites_per_item,
            );
        }
        callees_pool = grouped.into_values().collect();
        sort_related(&mut callees_pool);
        callees_pool.truncate(limits.max_edges.min(1_000));
    }

    if options.include_implementations {
        consulted.insert("graph_references".into());
        let gr = engine.graph_references(
            &GraphSelector::by_id(&target.id),
            None,
            &GraphReferenceOptions {
                scope: out.provenance.relation_scope.clone(),
                ref_kinds: vec!["implement".into(), "inherit".into()],
                include_heuristic: options.include_heuristic,
                offset: 0,
                limit: query_limit,
            },
        );
        out.provenance.fallback_used |= gr.fallback_used;
        out.truncation.upstream_graph_truncated |= gr.truncated || gr.has_more;
        let mut grouped: HashMap<String, RelatedSymbol> = HashMap::new();
        for r in &gr.references {
            let Some(sn) = r.enclosing_symbol.as_ref() else { continue };
            if sn.id == target.id || nested_in_target(&sn.path, sn.start_line, sn.end_line, &target) {
                continue;
            }
            let is_t = sn.is_test || flags_cache.is_test(engine, &sn.repo, &sn.path, sn.start_line, &sn.name, &sn.kind);
            let mut rel = relation_from_symbol_node(sn, "implementation", &r.ref_kind, &r.resolved_by, r.confidence);
            rel.is_test = is_t;
            add_relation_site(
                &mut grouped,
                format!("sym:{}", sn.id),
                rel,
                WitnessSite {
                    repo: r.repo.clone(),
                    path: r.path.clone(),
                    line: r.line,
                    col: r.col,
                    snippet: truncate_chars(&r.snippet, SITE_SNIPPET_CHARS).0,
                    resolved_by: r.resolved_by.clone(),
                    confidence: r.confidence,
                },
                limits.max_sites_per_item,
            );
        }
        impl_pool = grouped.into_values().collect();
        sort_related(&mut impl_pool);
        impl_pool.truncate(limits.max_edges.min(1_000));
    }

    if options.include_imports {
        consulted.insert("file_graph".into());
        let set = engine.shard_set();
        let mut graph_imports = None;
        if let Some((si, docid)) = set.locate(&target.repo, &target.path) {
            graph_imports = set.file_graph(si, docid).map(|g| g.imports);
        }
        if let Some(mut imps) = graph_imports {
            imps.sort_by(|a, b| {
                (a.line, a.col, &a.module, &a.imported_name).cmp(&(b.line, b.col, &b.module, &b.imported_name))
            });
            if imps.len() > limits.max_imports {
                extra_omitted.insert("imports".into(), imps.len() - limits.max_imports);
                imps.truncate(limits.max_imports);
            }
            consulted.insert("graph_traverse".into());
            let gt = engine.graph_traverse(
                &[GraphSelector::by_ref(format!("{}:{}", target.repo, target.path))],
                None,
                &GraphTraverseOptions {
                    edge_types: vec!["imports".into()],
                    direction: "out".into(),
                    depth: 1,
                    scope: if options.scope.eq_ignore_ascii_case("all") { "all".into() } else { "repo".into() },
                    include_heuristic: false,
                    max_nodes: 256,
                    max_edges: 512,
                    max_fanout: 128,
                    offset: 0,
                    limit: 512,
                },
            );
            out.provenance.fallback_used |= gt.fallback_used;
            let nodes_by_id: HashMap<&str, &GraphTraverseNode> =
                gt.nodes.iter().map(|n| (n.id.as_str(), n)).collect();
            let mut resolved_by_line: HashMap<u32, Vec<ModuleTarget>> = HashMap::new();
            for e in &gt.edges {
                if e.edge_type != "imports" {
                    continue;
                }
                if let Some(n) = nodes_by_id.get(e.dst.as_str()) {
                    let entry = resolved_by_line.entry(e.line).or_default();
                    let mt = ModuleTarget {
                        id: n.id.clone(),
                        reference: n.reference.clone(),
                        path: n.path.clone(),
                    };
                    if !entry.contains(&mt) && entry.len() < 4 {
                        entry.push(mt);
                    }
                }
            }
            for imp in imps {
                imports_pool.push(ContextImport {
                    resolved: resolved_by_line.remove(&imp.line).unwrap_or_default(),
                    module: imp.module,
                    imported_name: imp.imported_name,
                    local_alias: imp.local_alias,
                    line: imp.line,
                    flags: imp.flags,
                    raw: None,
                });
            }
        } else {
            out.provenance.imports_source = "legacy_scan".to_string();
            out.provenance.fallback_used = true;
            for (idx, raw) in lines.iter().take(500).enumerate() {
                let t = raw.trim();
                let is_import = t.starts_with("use ")
                    || t.starts_with("import ")
                    || (t.starts_with("from ") && t.contains(" import "));
                if is_import {
                    imports_pool.push(ContextImport {
                        module: legacy_import_module(t),
                        imported_name: String::new(),
                        local_alias: String::new(),
                        line: idx as u32 + 1,
                        flags: 0,
                        raw: Some(t.to_string()),
                        resolved: Vec::new(),
                    });
                }
            }
            if imports_pool.len() > limits.max_imports {
                extra_omitted.insert("imports".into(), imports_pool.len() - limits.max_imports);
                imports_pool.truncate(limits.max_imports);
            }
        }
    }

    if options.include_docs {
        let (doc_lines, capped) = extract_docs(
            Lang::from_path(&target.path),
            &lines,
            target.start_line,
            target.end_line,
            limits.max_doc_lines,
            limits.max_doc_chars,
        );
        docs_pool = doc_lines;
        docs_capped = capped;
    }

    let source_pool = build_source(&engine, &target, &lines, &limits, content_hash);
    let mut tracker = BudgetTracker::new(&out, limits.max_bytes, limits.max_tokens);
    out.source = pack_source(source_pool, &mut tracker, &limits, &mut out.truncation);

    let mut shared_nodes: HashSet<String> = HashSet::from([target.id.clone()]);
    let mut shared_tracker = tracker;
    let mut edges_used = 0usize;
    out.callers = Vec::new();
    out.callees = Vec::new();
    out.implementations = Vec::new();
    out.related_tests = Vec::new();
    out.imports = Vec::new();
    out.docs = Vec::new();

    for (pool, section_name) in [
        (&callers_pool, 0usize),
        (&callees_pool, 1usize),
        (&impl_pool, 2usize),
        (&tests_pool, 3usize),
    ] {
        let packed = pack_section(pool, &mut shared_tracker, &limits, &mut shared_nodes, &mut edges_used, &mut out.truncation);
        match section_name {
            0 => out.callers = packed,
            1 => out.callees = packed,
            2 => out.implementations = packed,
            _ => out.related_tests = packed,
        }
    }

    for item in &imports_pool {
        match shared_tracker.try_add(item) {
            Ok(()) => out.imports.push(item.clone()),
            Err((t_over, b_over)) => {
                out.truncation.token_budget |= t_over;
                out.truncation.byte_budget |= b_over;
            }
        }
    }
    if docs_capped {
        out.truncation.docs_limit = true;
    }
    if !docs_pool.is_empty() {
        let joined = docs_pool.join("\n");
        let (clipped, was_clipped) = truncate_chars(&joined, limits.max_doc_chars.min(joined.len()));
        let mut text_to_try = if was_clipped { clipped } else { joined };
        loop {
            if shared_tracker.try_add(&text_to_try).is_ok() {
                out.docs = text_to_try.lines().map(str::to_string).collect();
                break;
            }
            if let Some(pos) = text_to_try.rfind('\n') {
                text_to_try.truncate(pos);
            }
            out.truncation.docs_limit = true;
            if !text_to_try.contains('\n') {
                break;
            }
        }
    }

    finalize_sizes_budgeted(&mut out, &limits);

    for (name, pool_len, returned) in [
        ("callers", callers_pool.len(), out.callers.len()),
        ("callees", callees_pool.len(), out.callees.len()),
        ("implementations", impl_pool.len(), out.implementations.len()),
        ("imports", imports_pool.len(), out.imports.len()),
        ("related_tests", tests_pool.len(), out.related_tests.len()),
    ] {
        let omitted = pool_len.saturating_sub(returned);
        let extra = extra_omitted.get(name).copied().unwrap_or(0);
        if omitted + extra > 0 {
            out.truncation.omitted.insert(name.to_string(), omitted + extra);
        }
    }
    out.truncation.truncated = out.truncation.token_budget
        || out.truncation.byte_budget
        || out.truncation.source_lines
        || out.truncation.node_limit
        || out.truncation.edge_limit
        || out.truncation.candidate_limit
        || out.truncation.docs_limit
        || out.truncation.upstream_graph_truncated
        || !out.truncation.omitted.is_empty();

    for sites in out
        .callers
        .iter()
        .chain(&out.callees)
        .chain(&out.implementations)
        .chain(&out.related_tests)
        .flat_map(|r| r.sites.iter())
    {
        *out.provenance.edge_provenance.entry(sites.resolved_by.clone()).or_insert(0) += 1;
    }
    consulted.insert("read_span".into());
    out.provenance.sources_consulted = consulted.into_iter().collect();
    refresh_sizes(&mut out);
    out
}

fn finalize_sizes_budgeted(out: &mut SymbolContext, limits: &Limits) {
    for _ in 0..64 {
        refresh_sizes(out);
        let over_t = out.returned_tokens_estimate > limits.max_tokens;
        let over_b = out.returned_bytes > limits.max_bytes;
        if !over_t && !over_b {
            return;
        }
        out.truncation.token_budget |= over_t;
        out.truncation.byte_budget |= over_b;
        if !pop_lowest_priority(out) {
            return;
        }
    }
}

fn pop_lowest_priority(out: &mut SymbolContext) -> bool {
    if out.imports.pop().is_some()
        || out.related_tests.pop().is_some()
        || out.implementations.pop().is_some()
        || out.callees.pop().is_some()
        || out.callers.pop().is_some()
    {
        return true;
    }
    if !out.docs.is_empty() {
        out.docs.pop();
        out.truncation.docs_limit = true;
        return true;
    }
    if out.candidates.pop().is_some() {
        out.truncation.candidate_limit = true;
        out.truncation.truncated = true;
        return true;
    }
    if let Some(src) = out.source.as_mut() {
        let mut ls: Vec<&str> = src.text.split_terminator('\n').collect();
        if ls.len() > 1 {
            ls.pop();
            let mut nt = ls.join("\n");
            nt.push('\n');
            src.text = nt;
            src.returned_lines -= 1;
            src.end_line = src.start_line + src.returned_lines as u32 - 1;
            src.truncated = true;
            out.truncation.source_lines = true;
            return true;
        }
    }
    false
}

fn refresh_sizes(out: &mut SymbolContext) {
    for _ in 0..3 {
        let (b, t) = json_cost(out);
        if out.returned_bytes == b && out.returned_tokens_estimate == t {
            return;
        }
        out.returned_bytes = b;
        out.returned_tokens_estimate = t;
    }
}

fn build_source(
    engine: &Engine,
    target: &SymbolNode,
    lines: &[String],
    limits: &Limits,
    content_hash: Option<String>,
) -> Option<ContextSource> {
    if lines.is_empty() {
        return None;
    }
    let total_lines = lines.len() as u32;
    let start = target.start_line.max(1).min(total_lines);
    let wanted_end = target
        .end_line
        .min(start.saturating_add(limits.max_source_lines.saturating_sub(1)))
        .min(total_lines);
    let (text, last) = engine
        .read_span(&target.repo, &target.path, start, wanted_end)
        .unwrap_or_else(|| (String::new(), start));
    let returned_lines = if last >= start { (last - start + 1) as usize } else { 0 };
    let truncated = last < target.end_line || target.end_line.saturating_sub(start) + 1 > limits.max_source_lines;
    Some(ContextSource {
        text,
        start_line: start,
        end_line: last.max(start.saturating_sub(1)),
        returned_lines,
        total_lines: target.end_line.saturating_sub(target.start_line).saturating_add(1),
        truncated,
        content_hash,
    })
}

fn pack_source(
    source: Option<ContextSource>,
    tracker: &mut BudgetTracker,
    _limits: &Limits,
    trunc: &mut ContextTruncation,
) -> Option<ContextSource> {
    let mut src = source?;
    loop {
        match tracker.try_add(&src) {
            Ok(()) => {
                if src.truncated {
                    trunc.source_lines = true;
                    trunc.truncated = true;
                }
                return Some(src);
            }
            Err((t_over, b_over)) => {
                if src.returned_lines > 1 {
                    let mut txt_lines: Vec<&str> = src.text.split_terminator('\n').collect();
                    txt_lines.pop();
                    let mut new_text = txt_lines.join("\n");
                    new_text.push('\n');
                    src.text = new_text;
                    src.returned_lines -= 1;
                    src.end_line = src.start_line + src.returned_lines as u32 - 1;
                    src.truncated = true;
                } else {
                    trunc.token_budget |= t_over;
                    trunc.byte_budget |= b_over;
                    trunc.source_lines = true;
                    return None;
                }
            }
        }
    }
}

fn pack_section(
    pool: &[RelatedSymbol],
    tracker: &mut BudgetTracker,
    limits: &Limits,
    seen_nodes: &mut HashSet<String>,
    edges_used: &mut usize,
    trunc: &mut ContextTruncation,
) -> Vec<RelatedSymbol> {
    let mut dest = Vec::new();
    for item in pool {
        let node_key = item.id.clone().unwrap_or_else(|| item.reference.clone());
        let is_new_node = !seen_nodes.contains(&node_key);
        if is_new_node && seen_nodes.len().saturating_sub(1) >= limits.max_nodes {
            trunc.node_limit = true;
            continue;
        }
        if *edges_used >= limits.max_edges {
            trunc.edge_limit = true;
            continue;
        }
        let mut cand = item.clone();
        let avail_edges = limits.max_edges - *edges_used;
        if cand.sites.len() > avail_edges {
            cand.sites.truncate(avail_edges);
            trunc.edge_limit = true;
        }
        if cand.sites.is_empty() && item.total_sites > 0 {
            trunc.edge_limit = true;
            continue;
        }
        match tracker.try_add(&cand) {
            Ok(()) => {
                *edges_used += cand.sites.len().max(1);
                if is_new_node {
                    seen_nodes.insert(node_key);
                }
                dest.push(cand);
            }
            Err((t_over, b_over)) => {
                trunc.token_budget |= t_over;
                trunc.byte_budget |= b_over;
            }
        }
    }
    dest
}

fn sort_related(v: &mut [RelatedSymbol]) {
    v.sort_by(|a, b| {
        (&a.repo, &a.path, a.start_line, &a.reference).cmp(&(&b.repo, &b.path, b.start_line, &b.reference))
    });
}

#[allow(clippy::too_many_arguments)]
fn base_relation(
    id: Option<String>,
    reference: String,
    repo: String,
    path: String,
    name: String,
    qualified_name: String,
    kind: String,
    start_line: u32,
    end_line: u32,
    signature: String,
    is_test: bool,
    graph_backed: bool,
    relation: &str,
    ref_kind: &str,
    resolved_by: &str,
    confidence: f32,
) -> RelatedSymbol {
    RelatedSymbol {
        id,
        reference,
        repo,
        path,
        name,
        qualified_name,
        kind,
        start_line,
        end_line,
        signature,
        is_test,
        graph_backed,
        relation: relation.to_string(),
        ref_kind: ref_kind.to_string(),
        resolved_by: resolved_by.to_string(),
        confidence,
        depth: 1,
        sites: Vec::new(),
        total_sites: 0,
    }
}

fn relation_from_symbol_node(
    s: &SymbolNode,
    relation: &str,
    ref_kind: &str,
    resolved_by: &str,
    confidence: f32,
) -> RelatedSymbol {
    base_relation(
        Some(s.id.clone()),
        s.reference.clone(),
        s.repo.clone(),
        s.path.clone(),
        s.name.clone(),
        s.qualified_name.clone(),
        s.kind.clone(),
        s.start_line,
        s.end_line,
        s.signature.clone(),
        s.is_test,
        s.graph_backed,
        relation,
        ref_kind,
        resolved_by,
        confidence,
    )
}

fn relation_from_traverse(
    n: &GraphTraverseNode,
    relation: &str,
    ref_kind: &str,
    resolved_by: &str,
    confidence: f32,
) -> RelatedSymbol {
    base_relation(
        Some(n.id.clone()),
        n.reference.clone(),
        n.repo.clone(),
        n.path.clone(),
        n.name.clone(),
        n.qualified_name.clone(),
        n.kind.clone(),
        n.start_line,
        n.end_line,
        n.signature.clone(),
        false,
        n.graph_backed,
        relation,
        ref_kind,
        resolved_by,
        confidence,
    )
}

fn caller_relation(r: &GraphReference, is_test: bool) -> RelatedSymbol {
    let mut rel = match r.enclosing_symbol.as_ref() {
        Some(s) => relation_from_symbol_node(s, "caller", &r.ref_kind, &r.resolved_by, r.confidence),
        None => {
            let norm_path = normalize_path(&r.path);
            let file_stem = norm_path
                .rsplit('/')
                .next()
                .unwrap_or(&norm_path)
                .rsplit_once('.')
                .map(|(s, _)| s)
                .unwrap_or(&norm_path)
                .to_string();
            base_relation(
                None,
                format!("{}:{}", r.repo, norm_path),
                r.repo.clone(),
                norm_path.clone(),
                file_stem,
                norm_path,
                "module".into(),
                r.line,
                r.line,
                "module scope".to_string(),
                is_test,
                true,
                "caller",
                &r.ref_kind,
                &r.resolved_by,
                r.confidence,
            )
        }
    };
    rel.is_test = is_test;
    rel
}

fn add_relation_site(
    map: &mut HashMap<String, RelatedSymbol>,
    key: String,
    base: RelatedSymbol,
    site: WitnessSite,
    cap: usize,
) {
    let entry = map.entry(key).or_insert(base);
    push_site(entry, site, cap);
}

fn push_site(rel: &mut RelatedSymbol, site: WitnessSite, cap: usize) {
    rel.total_sites += 1;
    if site.resolved_by != "legacy" && rel.resolved_by == "legacy" {
        rel.resolved_by = site.resolved_by.clone();
    }
    if site.confidence > rel.confidence {
        rel.confidence = site.confidence;
    }
    let dup = rel
        .sites
        .iter()
        .any(|s| s.repo == site.repo && s.path == site.path && s.line == site.line && s.col == site.col);
    if !dup && rel.sites.len() < cap {
        rel.sites.push(site);
        rel.sites.sort_by(|a, b| (&a.repo, &a.path, a.line, a.col).cmp(&(&b.repo, &b.path, b.line, b.col)));
    }
}

fn reference_group_key(sn: Option<&SymbolNode>, repo: &str, path: &str, enclosing: &str) -> String {
    match sn {
        Some(s) => format!("sym:{}", s.id),
        None => format!("mod:{repo}:{}:{}", normalize_path(path), enclosing),
    }
}

fn nested_in_target(path: &str, start: u32, end: u32, target: &SymbolNode) -> bool {
    let path = normalize_path(path);
    path == target.path
        && start >= target.start_line
        && end <= target.end_line
        && (start != target.start_line || end != target.end_line)
}

fn legacy_import_module(line: &str) -> String {
    if let Some(rest) = line.strip_prefix("use ") {
        return rest.trim_end_matches(';').trim().to_string();
    }
    if let Some(rest) = line.strip_prefix("from ") {
        return rest.split_whitespace().next().unwrap_or(rest).to_string();
    }
    line.split_whitespace()
        .nth(1)
        .unwrap_or(line)
        .trim_matches(['\'', '"', ';'])
        .to_string()
}

fn split_lines(content: &[u8]) -> Vec<String> {
    let text = String::from_utf8_lossy(content);
    let body = text.strip_suffix('\n').unwrap_or(&text);
    if body.is_empty() {
        return Vec::new();
    }
    body.split('\n')
        .map(|l| l.strip_suffix('\r').unwrap_or(l).to_string())
        .collect()
}

fn extract_docs(
    lang: Lang,
    lines: &[String],
    start_line: u32,
    end_line: u32,
    max_doc_lines: usize,
    max_doc_chars: usize,
) -> (Vec<String>, bool) {
    if lines.is_empty() || max_doc_lines == 0 || max_doc_chars == 0 {
        return (Vec::new(), false);
    }
    let s_idx = (start_line.max(1) as usize - 1).min(lines.len() - 1);
    if lang == Lang::Python {
        let header_limit = (end_line as usize).min(lines.len()).min(s_idx + 40);
        let mut idx = s_idx;
        while idx < header_limit {
            let t = lines[idx].trim();
            if !t.is_empty() && paren_delta(t) <= 0 && t.ends_with(':') {
                idx += 1;
                break;
            }
            if !t.is_empty() && paren_delta(t) <= 0 && t.contains(':') && !t.ends_with('\\') {
                // Single-line or annotated header ending in `:` with body same line.
                if t.ends_with(':') {
                    idx += 1;
                    break;
                }
            }
            idx += 1;
        }
        while idx < lines.len() && lines[idx].trim().is_empty() {
            idx += 1;
        }
        if idx < lines.len() {
            let t = lines[idx].trim();
            let stripped = t.trim_start_matches(['r', 'u', 'b', 'f', 'R', 'B']);
            for delim in ["\"\"\"", "'''"] {
                if let Some(after_open) = stripped.strip_prefix(delim) {
                    let mut out = Vec::new();
                    let mut capped = false;
                    if let Some(close_pos) = after_open.find(delim) {
                        out.push(after_open[..close_pos].trim().to_string());
                    } else {
                        if !after_open.trim().is_empty() {
                            out.push(after_open.trim().to_string());
                        }
                        for cont in lines.iter().skip(idx + 1).take(end_line as usize - idx - 1).take(80) {
                            if let Some(p) = cont.find(delim) {
                                out.push(cont[..p].trim().to_string());
                                break;
                            }
                            if out.len() >= max_doc_lines {
                                capped = true;
                                break;
                            }
                            out.push(cont.trim_end().to_string());
                        }
                    }
                    return cap_doc_lines(out, max_doc_lines, max_doc_chars, capped);
                }
            }
        }
    }

    let mut p = s_idx;
    while p > 0 {
        let prev = lines[p - 1].trim();
        if prev.starts_with("#[") || prev.starts_with("@") || prev.starts_with("#![") {
            p -= 1;
        } else {
            break;
        }
    }
    if p == 0 {
        return (Vec::new(), false);
    }
    let above = lines[p - 1].trim();
    if above.starts_with("//") {
        let mut rev = Vec::new();
        let mut cur = p;
        while cur > 0 {
            let t = lines[cur - 1].trim();
            if t.starts_with("//") {
                let stripped = t.trim_start_matches('/');
                rev.push(stripped.strip_prefix(' ').unwrap_or(stripped).to_string());
                cur -= 1;
            } else {
                break;
            }
        }
        rev.reverse();
        return cap_doc_lines(rev, max_doc_lines, max_doc_chars, false);
    }
    if above.ends_with("*/") {
        let mut rev = Vec::new();
        let mut cur = p;
        while cur > 0 {
            let raw = lines[cur - 1].trim();
            cur -= 1;
            let is_start = raw.contains("/*");
            let cleaned = raw
                .trim_start_matches("/*")
                .trim_end_matches("*/")
                .trim()
                .trim_start_matches('*')
                .trim()
                .to_string();
            rev.push(cleaned);
            if is_start || rev.len() > 100 {
                break;
            }
        }
        rev.reverse();
        return cap_doc_lines(rev, max_doc_lines, max_doc_chars, false);
    }
    if lang == Lang::Python && above.starts_with('#') {
        let mut rev = Vec::new();
        let mut cur = p;
        while cur > 0 {
            let t = lines[cur - 1].trim();
            if let Some(body) = t.strip_prefix('#') {
                rev.push(body.trim_start().to_string());
                cur -= 1;
            } else {
                break;
            }
        }
        rev.reverse();
        return cap_doc_lines(rev, max_doc_lines, max_doc_chars, false);
    }
    (Vec::new(), false)
}

fn cap_doc_lines(
    mut lines: Vec<String>,
    max_lines: usize,
    max_chars: usize,
    mut capped: bool,
) -> (Vec<String>, bool) {
    if lines.len() > max_lines {
        lines.truncate(max_lines);
        capped = true;
    }
    let mut total = 0usize;
    let mut out = Vec::new();
    for l in lines {
        let add = l.len() + 1;
        if total + add > max_chars {
            let remain = max_chars.saturating_sub(total);
            let (piece, _) = truncate_chars(&l, remain);
            if !piece.trim().is_empty() {
                out.push(piece);
            }
            capped = true;
            break;
        }
        total += add;
        out.push(l);
    }
    (out, capped)
}

fn paren_delta(s: &str) -> i32 {
    let mut d = 0i32;
    for c in s.chars() {
        match c {
            '(' | '[' => d += 1,
            ')' | ']' => d -= 1,
            _ => {}
        }
    }
    d
}
