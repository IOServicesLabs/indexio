use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use indexio_query::impact::parse_unified_diff;
use indexio_query::{
    Engine, FileChange, GraphSelector, GraphTraverseEdge, GraphTraverseNode, GraphTraverseOptions,
    SymbolNode,
};
use indexio_types::{Lang, SymbolKind};

use crate::packages::{FallbackCandidate, PackageIndex};
use crate::util::{
    code_stem, content_hit_compatible, is_test_path, is_test_symbol_name, normalize_path,
    parent_dir, NodeFlagsCache,
};
pub use crate::packages::BuildTargetOwnership;

const MAX_TRAVERSAL_NODES: usize = 50_000;
const MAX_TRAVERSAL_EDGES: usize = 200_000;
const MAX_COVERAGE_DOCS: usize = 50_000;
const MAX_INPUT_ITEMS: usize = 512;
const MAX_LEGACY_NAMES: usize = 64;

#[derive(Clone, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct AffectedTestsRequest {
    pub targets: Vec<GraphSelector>,
    pub repo: Option<String>,
    pub diff: Option<String>,
    pub changed_files: Vec<String>,
}

impl AffectedTestsRequest {
    pub fn for_targets(targets: Vec<GraphSelector>) -> Self {
        Self { targets, ..Self::default() }
    }

    pub fn for_diff(repo: impl Into<String>, diff: impl Into<String>) -> Self {
        Self {
            repo: Some(repo.into()),
            diff: Some(diff.into()),
            ..Self::default()
        }
    }

    pub fn for_changed_files(repo: impl Into<String>, paths: Vec<String>) -> Self {
        Self {
            repo: Some(repo.into()),
            changed_files: paths,
            ..Self::default()
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct AffectedTestsOptions {
    pub depth: u32,
    /// Graph traversal scope: `"start_repos"` (default), `"repo"`, `"current"`, or `"all"`.
    pub scope: String,
    pub edge_types: Vec<String>,
    pub include_heuristic: bool,
    /// Only consulted when `scope == "current"`; never used to silently pick among ambiguous targets.
    pub current_repo: Option<String>,
    pub max_targets: usize,
    pub max_nodes: usize,
    pub max_edges: usize,
    pub max_fanout: usize,
    pub max_tests: usize,
    pub max_witnesses_per_test: usize,
    pub max_hops_per_witness: usize,
    pub max_importers_per_file: usize,
    pub max_legacy_sites: usize,
    pub max_changed_files: usize,
    pub package_fallback_per_package: usize,
    pub include_package_fallback: bool,
    /// Bounded literal search inside test files for callers missed by graph edges
    /// (e.g. calls inside Rust macro token trees like `assert_eq!`).
    pub include_test_content_fallback: bool,
    pub max_content_sites_per_root: usize,
    pub max_candidates: usize,
}

impl Default for AffectedTestsOptions {
    fn default() -> Self {
        Self {
            depth: 5,
            scope: "start_repos".to_string(),
            edge_types: vec![
                "calls".into(),
                "types".into(),
                "values".into(),
                "inheritance".into(),
            ],
            include_heuristic: false,
            current_repo: None,
            max_targets: 64,
            max_nodes: 2_000,
            max_edges: 8_000,
            max_fanout: 200,
            max_tests: 100,
            max_witnesses_per_test: 3,
            max_hops_per_witness: 8,
            max_importers_per_file: 100,
            max_legacy_sites: 200,
            max_changed_files: 128,
            package_fallback_per_package: 24,
            include_package_fallback: true,
            include_test_content_fallback: true,
            max_content_sites_per_root: 80,
            max_candidates: 20,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Limits {
    depth: u32,
    max_targets: usize,
    max_nodes: usize,
    max_edges: usize,
    max_fanout: usize,
    max_tests: usize,
    max_witnesses_per_test: usize,
    max_hops_per_witness: usize,
    max_importers_per_file: usize,
    max_legacy_sites: usize,
    max_changed_files: usize,
    package_fallback_per_package: usize,
    max_content_sites_per_root: usize,
    max_candidates: usize,
}

impl Limits {
    fn from_opts(o: &AffectedTestsOptions) -> Self {
        Self {
            depth: o.depth.clamp(1, 12),
            max_targets: o.max_targets.min(256),
            max_nodes: o.max_nodes.min(MAX_TRAVERSAL_NODES),
            max_edges: o.max_edges.min(MAX_TRAVERSAL_EDGES),
            max_fanout: o.max_fanout.min(2_000),
            max_tests: o.max_tests.min(2_000),
            max_witnesses_per_test: o.max_witnesses_per_test.min(20),
            max_hops_per_witness: o.max_hops_per_witness.min(32),
            max_importers_per_file: o.max_importers_per_file.min(1_000),
            max_legacy_sites: o.max_legacy_sites.min(5_000),
            max_changed_files: o.max_changed_files.min(2_000),
            package_fallback_per_package: o.package_fallback_per_package.min(500),
            max_content_sites_per_root: o.max_content_sites_per_root.min(500),
            max_candidates: o.max_candidates.clamp(1, 100),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TestMatchKind {
    ReverseGraph,
    LegacyCall,
    ImportDependent,
    PathConvention,
    PackageFallback,
}

impl TestMatchKind {
    fn rank(self) -> u8 {
        match self {
            TestMatchKind::ReverseGraph => 5,
            TestMatchKind::LegacyCall => 4,
            TestMatchKind::ImportDependent => 3,
            TestMatchKind::PathConvention => 2,
            TestMatchKind::PackageFallback => 1,
        }
    }

    fn base_score(self) -> i64 {
        match self {
            TestMatchKind::ReverseGraph => 1_500,
            TestMatchKind::LegacyCall => 950,
            TestMatchKind::ImportDependent => 700,
            TestMatchKind::PathConvention => 550,
            TestMatchKind::PackageFallback => 350,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CoverageMode {
    Graph,
    Mixed,
    Legacy,
    FallbackOnly,
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ChangeCoverage {
    pub repo: String,
    pub path: String,
    pub deleted: bool,
    pub added: bool,
    pub indexed: bool,
    pub mapped_symbol_count: usize,
    pub status: String,
    pub package: Option<String>,
    pub cargo_target: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct CoverageInfo {
    pub mode: CoverageMode,
    pub graph_backed_roots: usize,
    pub legacy_roots: usize,
    pub graph_files: usize,
    pub legacy_code_files: usize,
    pub coverage_scan_truncated: bool,
    pub fallback_used: bool,
    pub fallback_reasons: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct TargetAmbiguity {
    pub selector: GraphSelector,
    pub candidates: Vec<SymbolNode>,
    pub total: usize,
    pub origin: String,
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct AffectedRoot {
    pub id: String,
    #[serde(rename = "ref")]
    pub reference: String,
    pub repo: String,
    pub path: String,
    pub name: String,
    pub qualified_name: String,
    pub kind: String,
    pub start_line: u32,
    pub end_line: u32,
    pub graph_backed: bool,
    pub origin: String,
}

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct WitnessHop {
    pub from_id: Option<String>,
    pub from_name: String,
    pub to_id: Option<String>,
    pub to_name: String,
    pub edge_type: String,
    pub ref_kind: String,
    pub repo: String,
    pub path: String,
    pub line: u32,
    pub col: u32,
    pub resolved_by: String,
    pub confidence: f32,
}

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct TestWitness {
    pub root_id: Option<String>,
    pub root_ref: String,
    pub root_name: String,
    pub hops: Vec<WitnessHop>,
    pub witness_paths: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct AffectedTest {
    pub id: Option<String>,
    #[serde(rename = "ref")]
    pub reference: String,
    pub repo: String,
    pub path: String,
    pub name: String,
    pub qualified_name: String,
    pub kind: String,
    pub start_line: u32,
    pub is_test_symbol: bool,
    pub score: i64,
    pub min_depth: u32,
    pub match_kind: TestMatchKind,
    pub package: Option<String>,
    pub package_manager: Option<String>,
    pub ownership: Option<BuildTargetOwnership>,
    pub command: String,
    pub reasons: Vec<String>,
    pub root_keys: Vec<String>,
    pub witnesses: Vec<TestWitness>,
    pub witness_paths: Vec<String>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct TraversalStats {
    pub roots_traversed: usize,
    pub nodes_processed: usize,
    pub edges_processed: usize,
}

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct AffectedTestsReport {
    pub tests: Vec<AffectedTest>,
    pub roots: Vec<AffectedRoot>,
    pub ambiguous_targets: Vec<TargetAmbiguity>,
    pub unresolved_targets: Vec<GraphSelector>,
    pub input_issues: Vec<String>,
    pub change_coverage: Vec<ChangeCoverage>,
    pub coverage: CoverageInfo,
    pub total_candidates: usize,
    pub truncated: bool,
    pub limits_hit: Vec<String>,
    pub traversal: TraversalStats,
}

/// Rank tests affected by exact target selectors, a unified `diff` for `repo`, or
/// `changed_files` in `repo`. Uses live post-change index content for new-side diff
/// ranges; for unindexed working-tree edits use `affected_tests_with_content`.
pub fn affected_tests(
    engine: &Engine,
    request: &AffectedTestsRequest,
    options: &AffectedTestsOptions,
) -> AffectedTestsReport {
    affected_tests_with_content(engine, request, options, &|_, _| None)
}

/// Variant of `affected_tests` whose `new_content(repo, path)` closure supplies
/// post-change file bytes (returning `None` falls back to the live Engine content).
/// The closure must be `Sync` because diff outline parsing runs in parallel.
///
/// Ranking combines precise reverse graph BFS (with per-test shortest witness hop
/// chains), `NODE_FLAG_TEST`/name/path conventions, module importer edges, and Cargo
/// package/build-target ownership. Fallback channels (legacy `who_calls` for deleted
/// symbols, test-path content search for macro-wrapped calls, package target fallback)
/// carry `match_kind`/`reasons` markers and surface in `coverage`. Ambiguous selectors
/// populate `ambiguous_targets` with candidates and are never traversed.
pub fn affected_tests_with_content(
    engine: &Engine,
    request: &AffectedTestsRequest,
    options: &AffectedTestsOptions,
    new_content: &(dyn Fn(&str, &str) -> Option<Vec<u8>> + Sync),
) -> AffectedTestsReport {
    let limits = Limits::from_opts(options);
    let mut b = Builder {
        engine,
        opts: options,
        limits,
        flags: NodeFlagsCache::default(),
        modules: HashMap::new(),
        resolved_at: HashMap::new(),
        candidates: HashMap::new(),
        root_ctxs: BTreeMap::new(),
        root_nodes: BTreeMap::new(),
        limits_hit: BTreeSet::new(),
        fallback_reasons: BTreeSet::new(),
        ambiguous: Vec::new(),
        unresolved: Vec::new(),
        issues: Vec::new(),
        changes: Vec::new(),
        fallback_used: false,
        legacy_fallback_emitted: false,
        package_fallback_emitted: false,
        any_reverse_graph_test: false,
        traversal_fallback: false,
        graph_backed_roots: 0,
        legacy_roots: 0,
        nodes_processed: 0,
        edges_processed: 0,
        roots_traversed: 0,
        legacy_sites_budget: limits.max_legacy_sites.saturating_mul(4),
        legacy_names: Vec::new(),
        importer_files: BTreeSet::new(),
        changed_file_keys: BTreeSet::new(),
        involved_repos: BTreeSet::new(),
        module_importers_cache: HashMap::new(),
    };

    if !options.scope.eq_ignore_ascii_case("all") {
        for t in request.targets.iter().take(MAX_INPUT_ITEMS) {
            if let Some(r) = &t.repo {
                b.involved_repos.insert(r.clone());
            }
        }
    }

    b.process_explicit_targets(&request.targets);
    b.process_diff_and_files(request, new_content);

    let allowed_import_repos: HashSet<String> = b
        .root_ctxs
        .values()
        .map(|r| r.repo.clone())
        .chain(request.repo.clone())
        .collect();
    b.collect_import_dependents(&allowed_import_repos);
    b.run_reverse_traversal();
    b.collect_test_content_references();
    b.run_legacy_name_fallback();
    b.finalize_with_packages(request.repo.as_deref())
}

struct RootScoreCtx {
    repo: String,
    path: String,
    name: String,
    reference: String,
    symbol_id: Option<String>,
    start_line: u32,
    stem: String,
    pkg_name: Option<String>,
    pkg_root: Option<String>,
}

struct CandAcc {
    id: Option<String>,
    reference: String,
    repo: String,
    path: String,
    name: String,
    qualified_name: String,
    kind: String,
    start_line: u32,
    command_filter: Option<String>,
    is_symbol_test: bool,
    best_kind: TestMatchKind,
    best_evidence_score: i64,
    min_depth: u32,
    reasons: BTreeSet<String>,
    root_keys: BTreeSet<String>,
    witnesses: Vec<TestWitness>,
    matched_stem: bool,
}

struct Builder<'a> {
    engine: &'a Engine,
    opts: &'a AffectedTestsOptions,
    limits: Limits,
    flags: NodeFlagsCache,
    modules: HashMap<(String, String), (Option<String>, String)>,
    resolved_at: HashMap<(String, String, u32), Option<SymbolNode>>,
    candidates: HashMap<String, CandAcc>,
    root_ctxs: BTreeMap<String, RootScoreCtx>,
    root_nodes: BTreeMap<String, (SymbolNode, String)>,
    limits_hit: BTreeSet<String>,
    fallback_reasons: BTreeSet<String>,
    ambiguous: Vec<TargetAmbiguity>,
    unresolved: Vec<GraphSelector>,
    issues: Vec<String>,
    changes: Vec<ChangeCoverage>,
    fallback_used: bool,
    legacy_fallback_emitted: bool,
    package_fallback_emitted: bool,
    any_reverse_graph_test: bool,
    traversal_fallback: bool,
    graph_backed_roots: usize,
    legacy_roots: usize,
    nodes_processed: usize,
    edges_processed: usize,
    roots_traversed: usize,
    legacy_sites_budget: usize,
    legacy_names: Vec<(String, String, String)>, // (name, repo, origin_path)
    importer_files: BTreeSet<(String, String)>,
    changed_file_keys: BTreeSet<(String, String)>,
    involved_repos: BTreeSet<String>,
    module_importers_cache: HashMap<(String, String), HashSet<(String, String)>>,
}

struct CandSpec {
    key: String,
    id: Option<String>,
    reference: String,
    repo: String,
    path: String,
    name: String,
    qualified_name: String,
    kind: String,
    start_line: u32,
    is_symbol_test: bool,
    command_filter: Option<String>,
}

impl<'a> Builder<'a> {
    fn process_explicit_targets(&mut self, selectors: &[GraphSelector]) {
        if selectors.len() > MAX_INPUT_ITEMS {
            self.issues.push(format!(
                "only first {MAX_INPUT_ITEMS} explicit target selectors processed ({} given)",
                selectors.len()
            ));
            self.limits_hit.insert("input_targets".into());
        }
        for sel in selectors.iter().take(MAX_INPUT_ITEMS) {
            let r = self.engine.graph_resolve(sel, None, self.limits.max_candidates);
            self.fallback_used |= r.fallback_used;
            if r.resolved {
                if let Some(sn) = r.symbol {
                    if self.root_nodes.len() >= self.limits.max_targets {
                        self.limits_hit.insert("max_targets".into());
                        continue;
                    }
                    self.register_symbol_root(sn, "target");
                }
            } else if r.ambiguous {
                self.ambiguous.push(TargetAmbiguity {
                    selector: sel.clone(),
                    candidates: r.candidates,
                    total: r.total,
                    origin: "target".into(),
                });
            } else {
                self.unresolved.push(sel.clone());
            }
        }
    }

    fn register_symbol_root(&mut self, sn: SymbolNode, origin: &str) {
        self.involved_repos.insert(sn.repo.clone());
        let key = sn.id.clone();
        let entry = self.root_nodes.entry(key.clone());
        entry.or_insert_with(|| {
            if sn.graph_backed {
                self.graph_backed_roots += 1;
            } else {
                self.legacy_roots += 1;
            }
            (sn.clone(), origin.to_string())
        });
        self.root_ctxs.entry(key.clone()).or_insert_with(|| {
            let pkg_name = None;
            RootScoreCtx {
                repo: sn.repo.clone(),
                path: sn.path.clone(),
                name: sn.name.clone(),
                reference: sn.reference.clone(),
                symbol_id: Some(sn.id.clone()),
                start_line: sn.start_line,
                stem: code_stem(&sn.path).to_string(),
                pkg_name,
                pkg_root: None,
            }
        });
    }

    fn register_file_root_ctx(&mut self, repo: &str, path: &str, label: &str) -> String {
        let norm = normalize_path(path);
        let key = format!("file:{repo}:{norm}");
        if !self.root_ctxs.contains_key(&key) {
            let (symbol_id, reference) = self.module_info(repo, &norm);
            self.root_ctxs.insert(
                key.clone(),
                RootScoreCtx {
                    repo: repo.to_string(),
                    path: norm.clone(),
                    name: label.to_string(),
                    reference,
                    symbol_id,
                    start_line: 1,
                    stem: code_stem(&norm).to_string(),
                    pkg_name: None,
                    pkg_root: None,
                },
            );
        }
        key
    }

    fn module_info(&mut self, repo: &str, path: &str) -> (Option<String>, String) {
        let k = (repo.to_string(), path.to_string());
        if let Some(v) = self.modules.get(&k) {
            return v.clone();
        }
        let r = self
            .engine
            .graph_resolve(&GraphSelector::by_ref(format!("{repo}:{path}")), None, 1);
        let out = r
            .symbol
            .filter(|s| s.kind == "module")
            .map(|s| (Some(s.id), s.reference))
            .unwrap_or((None, format!("{repo}:{path}")));
        self.modules.insert(k, out.clone());
        out
    }

    fn symbol_at_line(&mut self, repo: &str, path: &str, line: u32) -> Option<SymbolNode> {
        let key = (repo.to_string(), path.to_string(), line);
        if let Some(v) = self.resolved_at.get(&key) {
            return v.clone();
        }
        let out = match self.engine.definition_range(repo, path, line) {
            Some((s, e)) => {
                self.engine
                    .graph_resolve(&GraphSelector::by_ref(format!("{repo}:{path}:{s}-{e}")), None, 1)
                    .symbol
            }
            None => None,
        };
        self.resolved_at.insert(key, out.clone());
        out
    }

    fn process_diff_and_files(
        &mut self,
        request: &AffectedTestsRequest,
        new_content: &(dyn Fn(&str, &str) -> Option<Vec<u8>> + Sync),
    ) {
        let mut diff_paths: HashSet<String> = HashSet::new();
        if let Some(diff) = request.diff.as_deref().filter(|d| !d.trim().is_empty()) {
            let Some(repo) = request.repo.as_deref().filter(|r| !r.trim().is_empty()) else {
                self.issues.push("repo is required when diff is supplied".into());
                return;
            };
            self.involved_repos.insert(repo.to_string());
            let all_changes = parse_unified_diff(diff);
            if all_changes.len() > self.limits.max_changed_files {
                self.limits_hit.insert("max_changed_files".into());
            }
            let changes: Vec<FileChange> = all_changes.into_iter().take(self.limits.max_changed_files).collect();
            for c in &changes {
                diff_paths.insert(normalize_path(&c.path));
                if let Some(op) = &c.old_path {
                    diff_paths.insert(normalize_path(op));
                }
            }
            let deleted_names_in_diff = extract_deleted_decl_names(diff);
            let engine = self.engine;
            let content_fn = |p: &str| new_content(repo, p).or_else(|| engine.file_content(repo, p));
            let changed_syms = self.engine.changed_symbols(repo, &changes, &content_fn);
            let mut by_path: HashMap<String, Vec<_>> = HashMap::new();
            for cs in &changed_syms {
                by_path.entry(normalize_path(&cs.path)).or_default().push(cs);
            }

            for c in &changes {
                let path = normalize_path(&c.path);
                let old_p = normalize_path(c.old_path.as_deref().unwrap_or(&c.path));
                self.changed_file_keys.insert((repo.to_string(), path.clone()));
                self.changed_file_keys.insert((repo.to_string(), old_p.clone()));
                self.importer_files.insert((repo.to_string(), if c.deleted { old_p.clone() } else { path.clone() }));
                let live_now = self.engine.file_version(repo, &path).is_some();
                let file_roots_before = self.root_nodes.len();
                let empty = Vec::new();
                let cs_list = by_path.get(&path).unwrap_or(&empty);
                let mut unresolved_here = 0usize;
                for cs in cs_list.iter().take(self.limits.max_targets) {
                    let qname = if cs.scope.is_empty() { cs.name.clone() } else { format!("{}::{}", cs.scope, cs.name) };
                    let mut sel = GraphSelector::by_symbol(&qname)
                        .in_repo(repo)
                        .at_path(&path)
                        .of_kind(cs.kind.name());
                    if let Some(&ln) = cs.lines.first() {
                        sel = sel.at_line(ln);
                    }
                    let mut r = self.engine.graph_resolve(&sel, None, self.limits.max_candidates);
                    if !r.resolved && !r.ambiguous && sel.line.is_some() {
                        let bare = GraphSelector::by_symbol(&qname)
                            .in_repo(repo)
                            .at_path(&path)
                            .of_kind(cs.kind.name());
                        r = self.engine.graph_resolve(&bare, None, self.limits.max_candidates);
                    }
                    if r.resolved {
                        if let Some(sn) = r.symbol {
                            self.register_symbol_root(sn, "diff");
                        }
                    } else if r.ambiguous {
                        self.ambiguous.push(TargetAmbiguity {
                            selector: sel.clone(),
                            candidates: r.candidates,
                            total: r.total,
                            origin: "diff".into(),
                        });
                        unresolved_here += 1;
                    } else {
                        self.unresolved.push(sel);
                        unresolved_here += 1;
                        if self.legacy_names.len() < MAX_LEGACY_NAMES {
                            self.legacy_names.push((cs.name.clone(), repo.to_string(), path.clone()));
                        }
                    }
                }
                let mapped_count = self.root_nodes.len().saturating_sub(file_roots_before);
                let status = if c.deleted && !live_now {
                    if mapped_count == 0 { "deleted_file" } else { "deleted_file_prechange_roots" }
                } else if mapped_count > 0 && unresolved_here == 0 {
                    "mapped_symbols"
                } else if mapped_count > 0 {
                    "partial_file"
                } else if live_now && Lang::from_path(&path).is_code() {
                    "file_only_unmapped_lines"
                } else if live_now {
                    "manifest_or_non_code"
                } else {
                    "unindexed_path"
                };
                if c.deleted || !live_now || unresolved_here > 0 {
                    for (npath, name) in deleted_names_in_diff.iter().filter(|(np, _)| *np == path || *np == old_p) {
                        if self.legacy_names.len() >= MAX_LEGACY_NAMES {
                            break;
                        }
                        if !self.legacy_names.iter().any(|(n, r, _)| n == name && r == repo) {
                            self.legacy_names.push((name.clone(), repo.to_string(), path.clone()));
                        }
                        let _ = npath;
                    }
                }
                self.changes.push(ChangeCoverage {
                    repo: repo.to_string(),
                    path: path.clone(),
                    deleted: c.deleted,
                    added: c.added,
                    indexed: live_now,
                    mapped_symbol_count: mapped_count,
                    status: status.into(),
                    package: None,
                    cargo_target: None,
                });
            }
        } else if !request.changed_files.is_empty() && request.repo.is_none() {
            self.issues.push("repo is required when changed_files is supplied without diff".into());
        }

        if let Some(repo) = request.repo.as_deref().filter(|r| !r.trim().is_empty()) {
            for raw_p in request.changed_files.iter().take(self.limits.max_changed_files) {
                let p = normalize_path(raw_p);
                if diff_paths.contains(&p) {
                    continue;
                }
                self.involved_repos.insert(repo.to_string());
                self.changed_file_keys.insert((repo.to_string(), p.clone()));
                self.importer_files.insert((repo.to_string(), p.clone()));
                let live_now = self.engine.file_version(repo, &p).is_some();
                let mut mapped = 0usize;
                if live_now && Lang::from_path(&p).is_code() {
                    let mut items = self.engine.outline(repo, &p).unwrap_or_default();
                    items.retain(|it| !matches!(it.kind, SymbolKind::Mod | SymbolKind::Section));
                    items.sort_by_key(|it| (it.start_line, it.end_line));
                    for it in items.into_iter().take(self.limits.max_targets) {
                        if self.root_nodes.len() >= self.limits.max_targets {
                            self.limits_hit.insert("max_targets".into());
                            break;
                        }
                        let qname = if it.scope.is_empty() { it.name.clone() } else { format!("{}::{}", it.scope, it.name) };
                        let sel = GraphSelector::by_symbol(&qname)
                            .in_repo(repo)
                            .at_path(&p)
                            .at_line(it.start_line)
                            .of_kind(it.kind.name());
                        let r = self.engine.graph_resolve(&sel, None, self.limits.max_candidates);
                        if r.resolved {
                            if let Some(sn) = r.symbol {
                                self.register_symbol_root(sn, "changed_file");
                                mapped += 1;
                            }
                        } else if r.ambiguous {
                            self.ambiguous.push(TargetAmbiguity {
                                selector: sel,
                                candidates: r.candidates,
                                total: r.total,
                                origin: "changed_file".into(),
                            });
                        }
                    }
                }
                let status = if mapped > 0 {
                    "file_wide"
                } else if live_now && Lang::from_path(&p).is_code() {
                    "file_only_unmapped_lines"
                } else if live_now {
                    "manifest_or_non_code"
                } else {
                    "unindexed_or_deleted"
                };
                self.changes.push(ChangeCoverage {
                    repo: repo.to_string(),
                    path: p,
                    deleted: !live_now,
                    added: false,
                    indexed: live_now,
                    mapped_symbol_count: mapped,
                    status: status.into(),
                    package: None,
                    cargo_target: None,
                });
            }
        }
    }

    fn collect_import_dependents(&mut self, allowed_repos: &HashSet<String>) {
        let scope_all = self.opts.scope.eq_ignore_ascii_case("all");
        let importer_files: Vec<(String, String)> = self.importer_files.iter().cloned().collect();
        for (repo, path) in importer_files {
            let lang = Lang::from_path(&path);
            if !lang.is_code() {
                continue;
            }
            let mut sites: Vec<(String, String, u32, u32, String, f32)> = Vec::new();
            // (test_repo, test_path, line, col, resolved_by, confidence)
            let has_graph = self
                .engine
                .shard_set()
                .locate(&repo, &path)
                .is_some_and(|(si, d)| self.engine.shard_set().has_graph(si, d));
            if has_graph {
                let gt = self.engine.graph_traverse(
                    &[GraphSelector::by_ref(format!("{repo}:{path}"))],
                    self.opts.current_repo.as_deref(),
                    &GraphTraverseOptions {
                        edge_types: vec!["imports".into()],
                        direction: "in".into(),
                        depth: 1,
                        scope: self.opts.scope.clone(),
                        include_heuristic: false,
                        max_nodes: self.limits.max_importers_per_file.saturating_mul(4).clamp(16, 2_000),
                        max_edges: self.limits.max_importers_per_file.saturating_mul(4).clamp(16, 4_000),
                        max_fanout: self.limits.max_importers_per_file.clamp(16, 2_000),
                        offset: 0,
                        limit: self.limits.max_importers_per_file.clamp(1, 1_000),
                    },
                );
                self.traversal_fallback |= gt.fallback_used;
                for n in &gt.nodes {
                    if n.kind == "module" && is_test_path(&n.path) && !(n.repo == repo && n.path == path) {
                        if scope_all || allowed_repos.contains(&n.repo) {
                            sites.push((n.repo.clone(), n.path.clone(), n.witness_line, 0, "graph_import".into(), 0.95));
                        }
                    }
                }
            } else {
                let limit = self.limits.max_importers_per_file.max(1);
                for h in self.engine.who_imports(&repo, &path, limit) {
                    if is_test_path(&h.path) && !(h.repo == repo && h.path == path) {
                        if scope_all || allowed_repos.contains(&h.repo) {
                            sites.push((h.repo, h.path, h.line, h.col, "import_search".into(), 0.75));
                        }
                    }
                }
            }
            sites.sort_by(|a, b| (&a.0, &a.1, a.2, a.3).cmp(&(&b.0, &b.1, b.2, b.3)));
            sites.dedup_by(|a, b| a.0 == b.0 && a.1 == b.1);
            for (trepo, tpath, line, col, by, conf) in sites {
                let root_key = self.register_file_root_ctx(&repo, &path, &format!("file {path}"));
                self.add_file_candidate(
                    &trepo,
                    &tpath,
                    TestMatchKind::ImportDependent,
                    &root_key,
                    Some(WitnessHop {
                        from_id: None,
                        from_name: code_stem(&path).to_string(),
                        to_id: None,
                        to_name: code_stem(&tpath).to_string(),
                        edge_type: "imports".into(),
                        ref_kind: "import".into(),
                        repo: trepo.clone(),
                        path: tpath.clone(),
                        line,
                        col,
                        resolved_by: by,
                        confidence: conf,
                    }),
                    "imports_changed_file",
                    0,
                );
            }
        }
    }

    fn run_reverse_traversal(&mut self) {
        let roots: Vec<(SymbolNode, String)> = self.root_nodes.values().cloned().collect();
        let root_ids: HashSet<String> = self.root_nodes.keys().cloned().collect();
        for (root, _origin) in roots {
            if self.nodes_processed >= self.limits.max_nodes || self.edges_processed >= self.limits.max_edges {
                self.limits_hit.insert("max_nodes".into());
                if self.edges_processed >= self.limits.max_edges {
                    self.limits_hit.insert("max_edges".into());
                }
                break;
            }
            let rem_nodes = self.limits.max_nodes - self.nodes_processed;
            let rem_edges = self.limits.max_edges - self.edges_processed;
            let tr = self.engine.graph_traverse(
                &[GraphSelector::by_id(&root.id)],
                self.opts.current_repo.as_deref(),
                &GraphTraverseOptions {
                    edge_types: self.opts.edge_types.clone(),
                    direction: "in".into(),
                    depth: self.limits.depth,
                    scope: self.opts.scope.clone(),
                    include_heuristic: self.opts.include_heuristic,
                    max_nodes: rem_nodes.max(1),
                    max_edges: rem_edges.max(1),
                    max_fanout: self.limits.max_fanout.max(1),
                    offset: 0,
                    limit: rem_edges.max(1),
                },
            );
            self.roots_traversed += 1;
            self.traversal_fallback |= tr.fallback_used || !root.graph_backed;
            self.fallback_used |= tr.fallback_used || !root.graph_backed;
            self.nodes_processed += tr.nodes.len();
            self.edges_processed += tr.edges.len();
            if tr.truncated {
                self.limits_hit.insert("graph_traversal_cap".into());
            }

            let mut nodes_by_id: HashMap<&str, &GraphTraverseNode> = HashMap::new();
            for n in &tr.nodes {
                nodes_by_id.entry(n.id.as_str()).or_insert(n);
            }
            for node in &tr.nodes {
                if node.id == root.id || root_ids.contains(node.id.as_str()) {
                    continue;
                }
                let node_is_test = self.flags.is_test(
                    self.engine,
                    &node.repo,
                    &node.path,
                    node.start_line,
                    &node.name,
                    &node.kind,
                );
                let path_test = is_test_path(&node.path);
                if !node_is_test && !path_test {
                    continue;
                }
                let (hops, chain_paths) = witness_chain(&tr, &nodes_by_id, node, self.limits.max_hops_per_witness);
                let root_key = root.id.clone();
                if node_is_test {
                    self.add_symbol_candidate(
                        node,
                        TestMatchKind::ReverseGraph,
                        &root_key,
                        hops,
                        chain_paths,
                        node.depth,
                        "reverse_graph_test",
                    );
                    self.any_reverse_graph_test = true;
                } else {
                    self.add_file_candidate_from_node(
                        node,
                        TestMatchKind::PathConvention,
                        &root_key,
                        hops,
                        chain_paths,
                        node.depth,
                        "caller_in_test_file",
                    );
                    self.any_reverse_graph_test = true;
                }
            }
        }
    }

    fn module_importers(&mut self, repo: &str, path: &str) -> HashSet<(String, String)> {
        let key = (repo.to_string(), path.to_string());
        if let Some(s) = self.module_importers_cache.get(&key) {
            return s.clone();
        }
        let mut out = HashSet::new();
        let has_graph = self
            .engine
            .shard_set()
            .locate(repo, path)
            .is_some_and(|(si, d)| self.engine.shard_set().has_graph(si, d));
        if has_graph {
            let gt = self.engine.graph_traverse(
                &[GraphSelector::by_ref(format!("{repo}:{path}"))],
                None,
                &GraphTraverseOptions {
                    edge_types: vec!["imports".into()],
                    direction: "in".into(),
                    depth: 1,
                    scope: if self.opts.scope.eq_ignore_ascii_case("all") { "all".into() } else { "start_repos".into() },
                    include_heuristic: false,
                    max_nodes: 1_024,
                    max_edges: 2_048,
                    max_fanout: 512,
                    offset: 0,
                    limit: 1_024,
                },
            );
            for n in &gt.nodes {
                if n.kind == "module" && n.path != path {
                    out.insert((n.repo.clone(), n.path.clone()));
                }
            }
        }
        let lex_limit = self.limits.max_content_sites_per_root.saturating_mul(2).clamp(32, 2_000);
        for h in self.engine.who_imports(repo, path, lex_limit) {
            if h.path != path {
                out.insert((h.repo, h.path));
            }
        }
        self.module_importers_cache.insert(key, out.clone());
        out
    }

    fn collect_test_content_references(&mut self) {
        if !self.opts.include_test_content_fallback || self.limits.max_content_sites_per_root == 0 {
            return;
        }
        let roots: Vec<SymbolNode> = self.root_nodes.values().map(|(sn, _)| sn.clone()).collect();
        let root_repos: HashSet<String> = roots.iter().map(|r| r.repo.clone()).collect();
        for root in roots {
            let lang = Lang::from_path(&root.path);
            if !lang.is_code() {
                continue;
            }
            let importers = self.module_importers(&root.repo, &root.path);
            let mut q = indexio_query::Query::default();
            q.literals.push(indexio_query::Literal {
                text: root.name.as_bytes().to_vec(),
                phrase: false,
                case_insensitive: false,
            });
            q.filters.lang = Some(lang);
            if !self.opts.scope.eq_ignore_ascii_case("all") {
                q.filters.repo = Some(root.repo.clone());
            }
            let sr = self.engine.search_lines(
                &q,
                self.limits.max_content_sites_per_root.saturating_mul(4),
                16,
            );
            let mut hits = sr.hits;
            if self.limits_hit.len() < 64 && sr.truncated {
                self.limits_hit.insert("test_content_search_cap".into());
            }
            hits.sort_by(|a, b| (&a.repo, &a.path, a.line, a.col).cmp(&(&b.repo, &b.path, b.line, b.col)));
            let mut accepted = 0usize;
            for h in hits {
                if accepted >= self.limits.max_content_sites_per_root {
                    break;
                }
                let path_test = is_test_path(&h.path);
                if !self.opts.scope.eq_ignore_ascii_case("all") {
                    if self.opts.scope.eq_ignore_ascii_case("repo") {
                        if h.repo != root.repo {
                            continue;
                        }
                    } else if !root_repos.contains(&h.repo) {
                        continue;
                    }
                }
                let same_file = h.repo == root.repo && h.path == root.path;
                if same_file && h.line >= root.start_line && h.line <= root.end_line {
                    continue;
                }
                let is_importer = importers.contains(&(h.repo.clone(), h.path.clone()));
                let root_module = code_stem(&root.path);
                if !content_hit_compatible(&h.snippet, &root.name, root_module, is_importer, same_file) {
                    continue;
                }
                let sn = self.symbol_at_line(&h.repo, &h.path, h.line);
                let root_key = root.id.clone();
                if let Some(sn) = sn {
                    if sn.id == root.id {
                        continue;
                    }
                    let is_t = matches!(sn.kind.as_str(), "fn" | "method") && self.flags.is_test(
                        self.engine,
                        &sn.repo,
                        &sn.path,
                        sn.start_line,
                        &sn.name,
                        &sn.kind,
                    );
                    if !is_t {
                        continue;
                    }
                    let already = self
                        .candidates
                        .get(&format!("sym:{}", sn.id))
                        .is_some_and(|c| c.root_keys.contains(&root_key));
                    if already {
                        continue;
                    }
                    accepted += 1;
                    let hop = WitnessHop {
                        from_id: Some(root.id.clone()),
                        from_name: root.name.clone(),
                        to_id: Some(sn.id.clone()),
                        to_name: sn.name.clone(),
                        edge_type: "content".into(),
                        ref_kind: "name_reference".into(),
                        repo: h.repo.clone(),
                        path: h.path.clone(),
                        line: h.line,
                        col: h.col,
                        resolved_by: "content_search".into(),
                        confidence: 0.5,
                    };
                    self.add_symbol_candidate_from_sn(
                        &sn,
                        TestMatchKind::PathConvention,
                        &root_key,
                        vec![hop],
                        Vec::new(),
                        1,
                        "test_content_reference",
                    );
                } else if path_test
                    && !same_file
                    && !h.snippet.trim_start().starts_with("use ")
                    && !h.snippet.trim_start().starts_with("import ")
                    && !(h.snippet.trim_start().starts_with("from ") && h.snippet.contains(" import "))
                {
                    // Top-level test registration (e.g. TS `test("...", ...)` callbacks).
                    accepted += 1;
                    let root_key = self.register_file_root_ctx(&root.repo, &root.path, &root.name);
                    self.add_file_candidate(
                        &h.repo,
                        &h.path,
                        TestMatchKind::PathConvention,
                        &root_key,
                        Some(WitnessHop {
                            from_id: None,
                            from_name: root.name.clone(),
                            to_id: None,
                            to_name: code_stem(&h.path).to_string(),
                            edge_type: "content".into(),
                            ref_kind: "name_reference".into(),
                            repo: h.repo.clone(),
                            path: h.path.clone(),
                            line: h.line,
                            col: h.col,
                            resolved_by: "content_search".into(),
                            confidence: 0.45,
                        }),
                        "test_content_reference",
                        1,
                    );
                }
            }
        }
    }

    fn run_legacy_name_fallback(&mut self) {
        if self.legacy_names.is_empty() || self.limits.max_legacy_sites == 0 {
            return;
        }
        self.fallback_used = true;
        self.fallback_reasons.insert("legacy_who_calls_name_fallback".into());
        let names = self.legacy_names.clone();
        for (name, origin_repo, origin_path) in names {
            if self.legacy_sites_budget == 0 {
                self.limits_hit.insert("max_legacy_sites".into());
                break;
            }
            let per_name = self.limits.max_legacy_sites.min(self.legacy_sites_budget);
            let hits = self.engine.who_calls(&name, per_name.saturating_mul(3));
            let mut used_for_name = 0usize;
            let mut candidates_from_name = Vec::new();
            for h in hits {
                if used_for_name >= per_name {
                    break;
                }
                if !self.opts.scope.eq_ignore_ascii_case("all") && h.repo != origin_repo {
                    continue;
                }
                if h.path == origin_path {
                    continue;
                }
                used_for_name += 1;
                self.legacy_sites_budget = self.legacy_sites_budget.saturating_sub(1);
                let path_test = is_test_path(&h.path);
                let mut test_sym: Option<SymbolNode> = None;
                if Lang::from_path(&h.path).is_code() {
                    test_sym = self.symbol_at_line(&h.repo, &h.path, h.line).filter(|sn| {
                        let is_t = sn.is_test
                            || self.flags.is_test(
                                self.engine,
                                &sn.repo,
                                &sn.path,
                                sn.start_line,
                                &sn.name,
                                &sn.kind,
                            ) || is_test_symbol_name(&sn.name, Lang::from_path(&sn.path));
                        is_t && (!is_test_symbol_name(&sn.name, Lang::from_path(&sn.path)) || is_t)
                    });
                }
                candidates_from_name.push((h, path_test, test_sym));
            }
            for (h, path_test, test_sym) in candidates_from_name {
                let root_key = self.register_file_root_ctx(&origin_repo, &origin_path, &format!("deleted {name}"));
                let hop = WitnessHop {
                    from_id: None,
                    from_name: name.clone(),
                    to_id: test_sym.as_ref().map(|s| s.id.clone()),
                    to_name: test_sym.as_ref().map(|s| s.name.clone()).unwrap_or_else(|| code_stem(&h.path).to_string()),
                    edge_type: "legacy_call".into(),
                    ref_kind: "call".into(),
                    repo: h.repo.clone(),
                    path: h.path.clone(),
                    line: h.line,
                    col: h.col,
                    resolved_by: "legacy_name_posting".into(),
                    confidence: 0.45,
                };
                if let Some(sn) = test_sym {
                    self.add_symbol_candidate_from_sn(
                        &sn,
                        TestMatchKind::LegacyCall,
                        &root_key,
                        vec![hop],
                        Vec::new(),
                        1,
                        "legacy_who_calls_site",
                    );
                } else if path_test {
                    self.add_file_candidate(
                        &h.repo,
                        &h.path,
                        TestMatchKind::LegacyCall,
                        &root_key,
                        Some(hop),
                        "legacy_who_calls_test_file",
                        1,
                    );
                } else {
                    continue;
                }
                self.legacy_fallback_emitted = true;
            }
        }
    }

    fn add_symbol_candidate(
        &mut self,
        node: &GraphTraverseNode,
        kind: TestMatchKind,
        root_key: &str,
        hops: Vec<WitnessHop>,
        chain_paths: Vec<String>,
        depth: u32,
        reason: &str,
    ) {
        self.insert_candidate(
            CandSpec {
                key: format!("sym:{}", node.id),
                id: Some(node.id.clone()),
                reference: node.reference.clone(),
                repo: node.repo.clone(),
                path: node.path.clone(),
                name: node.name.clone(),
                qualified_name: node.qualified_name.clone(),
                kind: node.kind.clone(),
                start_line: node.start_line,
                is_symbol_test: kind != TestMatchKind::PackageFallback || node.kind == "fn" || node.kind == "method",
                command_filter: if node.kind == "fn" || node.kind == "method" { Some(node.name.clone()) } else { None },
            },
            kind,
            root_key,
            hops,
            chain_paths,
            depth,
            reason,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn add_symbol_candidate_from_sn(
        &mut self,
        sn: &SymbolNode,
        kind: TestMatchKind,
        root_key: &str,
        hops: Vec<WitnessHop>,
        chain_paths: Vec<String>,
        depth: u32,
        reason: &str,
    ) {
        self.insert_candidate(
            CandSpec {
                key: format!("sym:{}", sn.id),
                id: Some(sn.id.clone()),
                reference: sn.reference.clone(),
                repo: sn.repo.clone(),
                path: sn.path.clone(),
                name: sn.name.clone(),
                qualified_name: sn.qualified_name.clone(),
                kind: sn.kind.clone(),
                start_line: sn.start_line,
                is_symbol_test: matches!(sn.kind.as_str(), "fn" | "method"),
                command_filter: if matches!(sn.kind.as_str(), "fn" | "method") { Some(sn.name.clone()) } else { None },
            },
            kind,
            root_key,
            hops,
            chain_paths,
            depth,
            reason,
        );
    }

    fn add_file_candidate(
        &mut self,
        repo: &str,
        path: &str,
        kind: TestMatchKind,
        root_key: &str,
        hop: Option<WitnessHop>,
        reason: &str,
        depth: u32,
    ) {
        let path = normalize_path(path);
        let (mid, mref) = self.module_info(repo, &path);
        let hops = hop.into_iter().collect::<Vec<_>>();
        self.insert_candidate(
            CandSpec {
                key: format!("file:{repo}:{path}"),
                id: mid,
                reference: mref,
                name: code_stem(&path).to_string(),
                qualified_name: path.clone(),
                repo: repo.to_string(),
                path: path.clone(),
                kind: "module".into(),
                start_line: 1,
                is_symbol_test: false,
                command_filter: None,
            },
            kind,
            root_key,
            hops,
            Vec::new(),
            depth,
            reason,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn add_file_candidate_from_node(
        &mut self,
        node: &GraphTraverseNode,
        kind: TestMatchKind,
        root_key: &str,
        hops: Vec<WitnessHop>,
        chain_paths: Vec<String>,
        depth: u32,
        reason: &str,
    ) {
        let (mid, mref) = self.module_info(&node.repo, &node.path);
        self.insert_candidate(
            CandSpec {
                key: format!("file:{}:{}", node.repo, node.path),
                id: mid,
                reference: mref,
                name: code_stem(&node.path).to_string(),
                qualified_name: node.path.clone(),
                repo: node.repo.clone(),
                path: node.path.clone(),
                kind: "module".into(),
                start_line: 1,
                is_symbol_test: false,
                command_filter: None,
            },
            kind,
            root_key,
            hops,
            chain_paths,
            depth,
            reason,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn insert_candidate(
        &mut self,
        spec: CandSpec,
        kind: TestMatchKind,
        root_key: &str,
        hops: Vec<WitnessHop>,
        chain_paths: Vec<String>,
        depth: u32,
        reason: &str,
    ) {
        let depth_penalty = (depth.saturating_sub(1) as i64) * 100;
        let mut evidence_score = kind.base_score() - depth_penalty;
        if kind == TestMatchKind::LegacyCall {
            evidence_score = kind.base_score() - (depth.saturating_sub(1) as i64) * 50;
        }
        let root_info = self.root_ctxs.get(root_key).map(|r| {
            (r.symbol_id.clone(), r.reference.clone(), r.name.clone(), r.repo.clone(), r.path.clone(), r.start_line)
        });
        let mut same_file = false;
        let mut matched_stem = false;
        if let Some(r) = self.root_ctxs.get(root_key) {
            same_file = r.repo == spec.repo && r.path == spec.path;
            matched_stem = !r.stem.is_empty()
                && (code_stem(&spec.path) == r.stem || crate::util::file_name(&spec.path).contains(&r.stem));
        }
        if same_file {
            evidence_score += 350;
        }
        let (root_id, root_ref, root_name, mut witness_paths) = match root_info {
            Some((id, rf, nm, rrepo, rpath, rline)) => {
                (id, rf, nm, vec![format!("{rrepo}:{rpath}:{rline}")])
            }
            None => (
                None,
                root_key.to_string(),
                root_key.to_string(),
                vec![format!("{}:{}", spec.repo, spec.path)],
            ),
        };
        for p in &chain_paths {
            if !witness_paths.contains(p) {
                witness_paths.push(p.clone());
            }
        }
        let target_loc = format!("{}:{}:{}", spec.repo, spec.path, spec.start_line);
        if !witness_paths.contains(&target_loc) {
            witness_paths.push(target_loc);
        }
        let tw = TestWitness {
            root_id,
            root_ref,
            root_name,
            hops,
            witness_paths,
        };

        let max_w = self.limits.max_witnesses_per_test.max(1);
        let key = spec.key.clone();
        let entry = self.candidates.entry(key).or_insert_with(|| CandAcc {
            id: spec.id.clone(),
            reference: spec.reference.clone(),
            repo: spec.repo.clone(),
            path: spec.path.clone(),
            name: spec.name.clone(),
            qualified_name: spec.qualified_name.clone(),
            kind: spec.kind.clone(),
            start_line: spec.start_line,
            command_filter: spec.command_filter.clone(),
            is_symbol_test: spec.is_symbol_test,
            best_kind: kind,
            best_evidence_score: evidence_score,
            min_depth: depth,
            reasons: BTreeSet::new(),
            root_keys: BTreeSet::new(),
            witnesses: Vec::new(),
            matched_stem,
        });
        if kind.rank() > entry.best_kind.rank() {
            entry.best_kind = kind;
        }
        entry.best_evidence_score = entry.best_evidence_score.max(evidence_score);
        entry.min_depth = entry.min_depth.min(depth);
        entry.is_symbol_test |= spec.is_symbol_test;
        if entry.command_filter.is_none() {
            entry.command_filter = spec.command_filter.clone();
        }
        entry.matched_stem |= matched_stem;
        entry.reasons.insert(reason.to_string());
        entry.root_keys.insert(root_key.to_string());
        if entry.witnesses.len() < max_w
            && !entry.witnesses.iter().any(|w| {
                w.root_ref == tw.root_ref && hop_signature(&w.hops) == hop_signature(&tw.hops)
            })
        {
            entry.witnesses.push(tw);
        }
    }

    fn finalize_with_packages(mut self, request_repo: Option<&str>) -> AffectedTestsReport {
        // Prefer specific test symbols over whole-file entries for the same test file.
        let sym_paths: HashSet<(String, String)> = self
            .candidates
            .values()
            .filter(|c| c.is_symbol_test)
            .map(|c| (c.repo.clone(), c.path.clone()))
            .collect();
        self.candidates
            .retain(|_, c| c.is_symbol_test || !sym_paths.contains(&(c.repo.clone(), c.path.clone())));

        for (repo, _) in &self.changed_file_keys {
            self.involved_repos.insert(repo.clone());
        }
        for c in self.candidates.values() {
            self.involved_repos.insert(c.repo.clone());
        }
        if let Some(r) = request_repo {
            self.involved_repos.insert(r.to_string());
        }
        let pkg_repos: BTreeSet<String> = self.involved_repos.iter().take(64).cloned().collect();
        let pkg_index = PackageIndex::build(self.engine, &pkg_repos);

        for ctx in self.root_ctxs.values_mut() {
            ctx.pkg_root = pkg_index.package_root_of(&ctx.repo, &ctx.path);
            ctx.pkg_name = pkg_index.package_of_path(&ctx.repo, &ctx.path);
            if ctx.pkg_name.is_none() {
                if let Some((proot, pname)) = pkg_index.packages_in_dir(&ctx.repo, parent_dir(&ctx.path)).into_iter().next() {
                    ctx.pkg_root = Some(proot);
                    ctx.pkg_name = Some(pname);
                }
            }
        }

        if self.opts.include_package_fallback && self.limits.package_fallback_per_package > 0 {
            // Packages that already have non-fallback test evidence are only queried
            // for package fallback when a changed file in them was deleted or unmapped.
            let covered_pkgs: HashSet<(String, String)> = self
                .candidates
                .values()
                .filter(|c| c.best_kind != TestMatchKind::PackageFallback)
                .filter_map(|c| {
                    pkg_index
                        .package_root_of(&c.repo, &c.path)
                        .map(|proot| (c.repo.clone(), proot))
                })
                .collect();

            let mut groups: BTreeMap<(String, String), (BTreeSet<String>, BTreeSet<String>, bool)> = BTreeMap::new();
            for (key, ctx) in &self.root_ctxs {
                if let Some(proot) = &ctx.pkg_root {
                    let e = groups
                        .entry((ctx.repo.clone(), proot.clone()))
                        .or_insert_with(|| (BTreeSet::new(), BTreeSet::new(), false));
                    if !ctx.stem.is_empty() {
                        e.0.insert(ctx.stem.clone());
                    }
                    e.1.insert(key.clone());
                }
            }
            let mut manifest_pkgs: BTreeSet<(String, String)> = BTreeSet::new();
            for ch in &self.changes {
                let gap = ch.deleted || !ch.indexed || ch.mapped_symbol_count == 0;
                let proot = pkg_index
                    .package_root_of(&ch.repo, &ch.path)
                    .or_else(|| pkg_index.packages_in_dir(&ch.repo, parent_dir(&ch.path)).into_iter().next().map(|p| p.0));
                if let Some(proot) = proot {
                    let e = groups
                        .entry((ch.repo.clone(), proot.clone()))
                        .or_insert_with(|| (BTreeSet::new(), BTreeSet::new(), false));
                    e.0.insert(code_stem(&ch.path).to_string());
                    if gap {
                        e.2 = true;
                    }
                }
                if ch.path.ends_with("Cargo.toml") || ch.path.ends_with("package.json") || ch.path.ends_with("pyproject.toml") {
                    for (proot, _) in pkg_index.packages_in_dir(&ch.repo, parent_dir(&ch.path)) {
                        manifest_pkgs.insert((ch.repo.clone(), proot));
                    }
                }
            }
            // Pre-register file root contexts for manifest/diff paths before borrowing groups.
            let change_paths: Vec<(String, String)> = self
                .changes
                .iter()
                .map(|ch| (ch.repo.clone(), ch.path.clone()))
                .collect();
            let mut change_root_keys: HashMap<(String, String), String> = HashMap::new();
            for (repo, path) in change_paths {
                let k = self.register_file_root_ctx(&repo, &path, &format!("change {path}"));
                change_root_keys.insert((repo, path), k);
            }
            for ch in &self.changes {
                let proot = pkg_index
                    .package_root_of(&ch.repo, &ch.path)
                    .or_else(|| pkg_index.packages_in_dir(&ch.repo, parent_dir(&ch.path)).into_iter().next().map(|p| p.0));
                if let Some(proot) = proot {
                    if let Some(rk) = change_root_keys.get(&(ch.repo.clone(), ch.path.clone())) {
                        if let Some(e) = groups.get_mut(&(ch.repo.clone(), proot)) {
                            e.1.insert(rk.clone());
                        }
                    }
                }
            }
            for (repo, proot) in manifest_pkgs {
                groups.entry((repo, proot)).or_insert_with(|| (BTreeSet::new(), BTreeSet::new(), true));
            }

            for ((repo, proot), (stems, root_keys, has_gap)) in &groups {
                let pkg_covered = covered_pkgs.contains(&(repo.clone(), proot.clone()));
                if pkg_covered && !*has_gap {
                    continue;
                }
                let (fallbacks, ftrunc) = pkg_index.fallback_tests_in_package(
                    self.engine,
                    repo,
                    proot,
                    stems,
                    self.limits.package_fallback_per_package,
                );
                if ftrunc {
                    self.limits_hit.insert("package_fallback_per_package".into());
                }
                if fallbacks.is_empty() {
                    continue;
                }
                let root_key = root_keys
                    .iter()
                    .find(|rk| {
                        self.root_ctxs
                            .get(*rk)
                            .is_some_and(|rc| stems.contains(&rc.stem))
                    })
                    .or_else(|| root_keys.iter().next())
                    .cloned()
                    .unwrap_or_else(|| {
                        format!("pkg:{repo}:{proot}")
                    });
                if !self.root_ctxs.contains_key(&root_key) {
                    self.root_ctxs.insert(
                        root_key.clone(),
                        RootScoreCtx {
                            repo: repo.clone(),
                            path: proot.clone(),
                            name: proot.clone(),
                            reference: format!("{repo}:{proot}"),
                            symbol_id: None,
                            start_line: 1,
                            stem: proot.clone(),
                            pkg_name: None,
                            pkg_root: Some(proot.clone()),
                        },
                    );
                }
                for fb in fallbacks {
                    let root_ctx = self.root_ctxs.get(&root_key).map(|rc| {
                        (rc.symbol_id.clone(), rc.name.clone(), rc.repo.clone(), rc.path.clone(), rc.start_line)
                    });
                    let hop = WitnessHop {
                        from_id: root_ctx.as_ref().and_then(|r| r.0.clone()),
                        from_name: root_ctx.as_ref().map(|r| r.1.clone()).unwrap_or_else(|| proot.clone()),
                        to_id: fb.symbol_id.clone(),
                        to_name: fb.name.clone(),
                        edge_type: "package".into(),
                        ref_kind: "ownership".into(),
                        repo: root_ctx.as_ref().map(|r| r.2.clone()).unwrap_or_else(|| repo.clone()),
                        path: root_ctx.as_ref().map(|r| r.3.clone()).unwrap_or_else(|| proot.clone()),
                        line: root_ctx.as_ref().map(|r| r.4).unwrap_or(1),
                        col: 0,
                        resolved_by: "package_ownership".into(),
                        confidence: if fb.matched_stem { 0.55 } else { 0.3 },
                    };
                    let test_loc = format!("{}:{}:{}", repo, fb.path, fb.start_line);
                    let reason = if fb.matched_stem { "package_stem_match" } else { "package_target_fallback" };
                    if fb.is_symbol_test || fb.symbol_id.is_some() && fb.kind != "module" {
                        self.add_fallback_symbol(&repo, &fb, root_key.clone(), hop, reason);
                    } else {
                        self.add_fallback_file(&repo, &fb, root_key.clone(), hop, reason, test_loc);
                    }
                    self.package_fallback_emitted = true;
                }
            }
            if self.package_fallback_emitted {
                self.fallback_used = true;
                self.fallback_reasons.insert("package_ownership_fallback".into());
            }
        }

        // Convert accumulated candidates to public ranked rows.
        let mut tests: Vec<AffectedTest> = Vec::new();
        for c in self.candidates.values() {
            let (own, cmd) = pkg_index.ownership_for(&c.repo, &c.path, c.command_filter.as_deref());
            let package = own
                .as_ref()
                .map(|o| o.package.clone())
                .or_else(|| pkg_index.package_of_path(&c.repo, &c.path));
            let package_manager = own.as_ref().map(|o| o.package_manager.clone());
            let mut reasons = c.reasons.clone();
            let mut bonus = 0i64;
            if c.is_symbol_test {
                bonus += 250;
            }
            if is_test_path(&c.path) {
                bonus += 150;
            }
            if c.matched_stem {
                reasons.insert("module_stem_match".into());
                bonus += 160;
            }
            let cand_proot = pkg_index.package_root_of(&c.repo, &c.path);
            let mut same_pkg = false;
            let mut dep_pkg = false;
            let mut ws_pkg = false;
            for rk in &c.root_keys {
                let Some(rc) = self.root_ctxs.get(rk) else { continue };
                if package.is_some() && package == rc.pkg_name {
                    same_pkg = true;
                }
                if let (Some(cp), Some(cn)) = (cand_proot.as_deref(), package.as_deref()) {
                    if rc.pkg_name.as_deref().is_some_and(|rn| rn != cn && cp != rc.pkg_root.as_deref().unwrap_or("")) {
                        if pkg_index.package_depends_on(&c.repo, cp, rc.pkg_name.as_deref().unwrap_or("")) {
                            dep_pkg = true;
                        } else if let Some(rproot) = rc.pkg_root.as_deref() {
                            if pkg_index.same_workspace(&c.repo, cp, rproot) {
                                ws_pkg = true;
                            }
                        }
                    }
                }
            }
            if same_pkg {
                reasons.insert("same_package".into());
                bonus += 80;
            }
            if dep_pkg {
                reasons.insert("dependent_package".into());
                bonus += 120;
            } else if ws_pkg {
                reasons.insert("same_workspace".into());
                bonus += 30;
            }
            let multi_root_bonus = (c.root_keys.len().min(8) as i64) * 30;
            let score = c.best_evidence_score + bonus + multi_root_bonus;
            let mut ws = c.witnesses.clone();
            ws.sort_by(|a, b| (&a.root_ref, &a.root_name, a.hops.len()).cmp(&(&b.root_ref, &b.root_name, b.hops.len())));
            let mut witness_paths: Vec<String> = Vec::new();
            for w in &ws {
                for p in &w.witness_paths {
                    if !witness_paths.contains(p) {
                        witness_paths.push(p.clone());
                    }
                }
            }
            tests.push(AffectedTest {
                id: c.id.clone(),
                reference: c.reference.clone(),
                repo: c.repo.clone(),
                path: c.path.clone(),
                name: c.name.clone(),
                qualified_name: c.qualified_name.clone(),
                kind: c.kind.clone(),
                start_line: c.start_line,
                is_test_symbol: c.is_symbol_test,
                score,
                min_depth: c.min_depth,
                match_kind: c.best_kind,
                package,
                package_manager,
                ownership: own,
                command: cmd,
                reasons: reasons.into_iter().collect(),
                root_keys: c.root_keys.iter().cloned().collect(),
                witnesses: ws,
                witness_paths,
            });
        }
        tests.sort_by(|a, b| {
            b.score
                .cmp(&a.score)
                .then(a.min_depth.cmp(&b.min_depth))
                .then((&a.repo, &a.path, a.start_line, &a.reference).cmp(&(&b.repo, &b.path, b.start_line, &b.reference)))
        });
        let total_candidates = tests.len();
        let truncated = tests.len() > self.limits.max_tests;
        if truncated {
            tests.truncate(self.limits.max_tests);
            self.limits_hit.insert("max_tests".into());
        }

        let mut roots: Vec<AffectedRoot> = self
            .root_nodes
            .values()
            .map(|(sn, origin)| AffectedRoot {
                id: sn.id.clone(),
                reference: sn.reference.clone(),
                repo: sn.repo.clone(),
                path: sn.path.clone(),
                name: sn.name.clone(),
                qualified_name: sn.qualified_name.clone(),
                kind: sn.kind.clone(),
                start_line: sn.start_line,
                end_line: sn.end_line,
                graph_backed: sn.graph_backed,
                origin: origin.clone(),
            })
            .collect();
        roots.sort_by(|a, b| (&a.repo, &a.path, a.start_line, &a.id).cmp(&(&b.repo, &b.path, b.start_line, &b.id)));

        self.ambiguous.sort_by(|a, b| {
            (a.origin.clone(), a.selector.symbol.clone(), a.selector.id.clone(), a.selector.reference.clone())
                .cmp(&(b.origin.clone(), b.selector.symbol.clone(), b.selector.id.clone(), b.selector.reference.clone()))
        });
        self.ambiguous.dedup_by(|a, b| {
            a.origin == b.origin
                && a.selector.id == b.selector.id
                && a.selector.reference == b.selector.reference
                && a.selector.symbol == b.selector.symbol
                && a.selector.path == b.selector.path
                && a.selector.line == b.selector.line
        });
        self.unresolved.sort_by(|a, b| {
            serde_json::to_string(a).unwrap_or_default().cmp(&serde_json::to_string(b).unwrap_or_default())
        });
        self.unresolved.dedup();

        self.changes.sort_by(|a, b| (&a.repo, &a.path, a.status.clone()).cmp(&(&b.repo, &b.path, b.status.clone())));
        self.changes.dedup_by(|a, b| a.repo == b.repo && a.path == b.path);
        for ch in &mut self.changes {
            ch.package = pkg_index.package_of_path(&ch.repo, &ch.path);
            ch.cargo_target = pkg_index
                .ownership_for(&ch.repo, &ch.path, None)
                .0
                .and_then(|o| o.target_name);
        }

        let mut graph_files = 0usize;
        let mut legacy_code_files = 0usize;
        let mut coverage_scan_truncated = false;
        let mut scanned = 0usize;
        for (si, docid, dm) in self.engine.shard_set().visible_iter() {
            let repo = self
                .engine
                .shard_set()
                .shard(si)
                .and_then(|s| s.meta().repos.get(dm.repo_id as usize))
                .map(String::as_str)
                .unwrap_or("");
            if !pkg_repos.contains(repo) || !dm.lang.is_code() {
                continue;
            }
            if scanned >= MAX_COVERAGE_DOCS {
                coverage_scan_truncated = true;
                break;
            }
            scanned += 1;
            if self.engine.shard_set().has_graph(si, docid) {
                graph_files += 1;
            } else {
                legacy_code_files += 1;
            }
        }

        let content_only = self
            .candidates
            .values()
            .any(|c| c.best_kind == TestMatchKind::PathConvention && c.reasons.iter().any(|r| r == "test_content_reference"));
        if content_only {
            self.fallback_reasons.insert("test_path_content_search".into());
        }
        let fallback_used = self.fallback_used || self.legacy_fallback_emitted || self.package_fallback_emitted || content_only;
        let mode = if self.legacy_fallback_emitted && !self.any_reverse_graph_test {
            if self.graph_backed_roots > 0 { CoverageMode::Mixed } else { CoverageMode::Legacy }
        } else if self.any_reverse_graph_test {
            if fallback_used { CoverageMode::Mixed } else { CoverageMode::Graph }
        } else if fallback_used {
            if self.graph_backed_roots > 0 || graph_files > 0 { CoverageMode::Mixed } else { CoverageMode::FallbackOnly }
        } else if self.legacy_roots > 0 && self.graph_backed_roots == 0 {
            CoverageMode::Legacy
        } else {
            CoverageMode::Graph
        };
        if self.legacy_roots > 0 {
            self.fallback_reasons.insert("legacy_root_symbols".into());
        }
        if self.traversal_fallback {
            self.fallback_reasons.insert("graph_traversal_legacy_fallback".into());
        }

        AffectedTestsReport {
            tests,
            roots,
            ambiguous_targets: self.ambiguous,
            unresolved_targets: self.unresolved,
            input_issues: self.issues,
            change_coverage: self.changes,
            coverage: CoverageInfo {
                mode,
                graph_backed_roots: self.graph_backed_roots,
                legacy_roots: self.legacy_roots,
                graph_files,
                legacy_code_files,
                coverage_scan_truncated,
                fallback_used,
                fallback_reasons: self.fallback_reasons.into_iter().collect(),
            },
            total_candidates,
            truncated,
            limits_hit: self.limits_hit.into_iter().collect(),
            traversal: TraversalStats {
                roots_traversed: self.roots_traversed,
                nodes_processed: self.nodes_processed,
                edges_processed: self.edges_processed,
            },
        }
    }

    fn add_fallback_symbol(
        &mut self,
        repo: &str,
        fb: &FallbackCandidate,
        root_key: String,
        hop: WitnessHop,
        reason: &str,
    ) {
        self.insert_candidate(
            CandSpec {
                key: fb.symbol_id.as_ref().map(|id| format!("sym:{id}")).unwrap_or_else(|| format!("sym:{}:{}:{}", repo, fb.path, fb.start_line)),
                id: fb.symbol_id.clone(),
                reference: fb.reference.clone().unwrap_or_else(|| format!("{repo}:{}:{}", fb.path, fb.start_line)),
                repo: repo.to_string(),
                path: fb.path.clone(),
                name: fb.name.clone(),
                qualified_name: fb.name.clone(),
                kind: fb.kind.clone(),
                start_line: fb.start_line,
                is_symbol_test: true,
                command_filter: Some(fb.name.clone()),
            },
            TestMatchKind::PackageFallback,
            &root_key,
            vec![hop],
            Vec::new(),
            1,
            reason,
        );
    }

    fn add_fallback_file(
        &mut self,
        repo: &str,
        fb: &FallbackCandidate,
        root_key: String,
        hop: WitnessHop,
        reason: &str,
        _test_loc: String,
    ) {
        let path = normalize_path(&fb.path);
        self.insert_candidate(
            CandSpec {
                key: format!("file:{repo}:{path}"),
                id: fb.symbol_id.clone(),
                reference: fb.reference.clone().unwrap_or_else(|| format!("{repo}:{path}")),
                name: code_stem(&path).to_string(),
                qualified_name: path.clone(),
                repo: repo.to_string(),
                path: path.clone(),
                kind: "module".into(),
                start_line: 1,
                is_symbol_test: false,
                command_filter: None,
            },
            TestMatchKind::PackageFallback,
            &root_key,
            vec![hop],
            Vec::new(),
            1,
            reason,
        );
    }
}

fn hop_signature(hops: &[WitnessHop]) -> String {
    hops.iter()
        .map(|h| format!("{}>{}:{}:{}", h.from_name, h.to_name, h.path, h.line))
        .collect::<Vec<_>>()
        .join("|")
}

fn witness_chain(
    tr: &indexio_query::GraphTraverseResult,
    nodes_by_id: &HashMap<&str, &GraphTraverseNode>,
    target: &GraphTraverseNode,
    max_hops: usize,
) -> (Vec<WitnessHop>, Vec<String>) {
    let mut pred: HashMap<&str, Vec<&GraphTraverseEdge>> = HashMap::new();
    for e in &tr.edges {
        pred.entry(e.dst.as_str()).or_default().push(e);
    }
    for list in pred.values_mut() {
        list.sort_by(|a, b| {
            (std::cmp::Reverse(a.depth), &a.src, &a.path, a.line, a.col)
                .cmp(&(std::cmp::Reverse(b.depth), &b.src, &b.path, b.line, b.col))
        });
    }

    let mut rev_hops: Vec<WitnessHop> = Vec::new();
    let mut cur_id = target.id.as_str();
    let mut depth = target.depth;
    let mut seen_nodes: HashSet<&str> = HashSet::from([cur_id]);
    while depth > 0 && rev_hops.len() < max_hops {
        let Some(edges) = pred.get(cur_id) else { break };
        let chosen = edges.iter().find(|e| {
            if e.depth != depth {
                return false;
            }
            nodes_by_id
                .get(e.src.as_str())
                .is_some_and(|sn| sn.depth < depth && !seen_nodes.contains(e.src.as_str()))
        }).or_else(|| {
            edges.iter().find(|e| {
                nodes_by_id
                    .get(e.src.as_str())
                    .is_some_and(|sn| sn.depth < depth && !seen_nodes.contains(e.src.as_str()))
            })
        });
        let Some(e) = chosen else { break };
        let from = nodes_by_id.get(e.src.as_str()).copied();
        let to = nodes_by_id.get(e.dst.as_str()).copied();
        rev_hops.push(WitnessHop {
            from_id: from.map(|n| n.id.clone()),
            from_name: from.map(|n| n.name.clone()).unwrap_or_else(|| e.src.clone()),
            to_id: to.map(|n| n.id.clone()).or_else(|| Some(e.dst.clone())),
            to_name: to.map(|n| n.name.clone()).unwrap_or_else(|| e.dst.clone()),
            edge_type: e.edge_type.clone(),
            ref_kind: e.ref_kind.clone(),
            repo: e.repo.clone(),
            path: e.path.clone(),
            line: e.line,
            col: e.col,
            resolved_by: e.resolved_by.clone(),
            confidence: e.confidence,
        });
        let next_id = e.src.as_str();
        let next_depth = from.map(|n| n.depth).unwrap_or(depth - 1);
        seen_nodes.insert(next_id);
        cur_id = next_id;
        depth = next_depth;
        if rev_hops.len() >= max_hops {
            break;
        }
    }
    rev_hops.reverse();
    let mut chain_paths = Vec::new();
    for h in &rev_hops {
        let loc = format!("{}:{}:{}", h.repo, h.path, h.line);
        if !chain_paths.contains(&loc) {
            chain_paths.push(loc);
        }
    }
    (rev_hops, chain_paths)
}

fn strip_decl_prefixes(mut s: &str) -> &str {
    for p in ["pub(crate) ", "pub ", "export default ", "export ", "async ", "static "] {
        if let Some(rest) = s.strip_prefix(p) {
            s = rest;
        }
    }
    s
}

fn extract_deleted_decl_names(diff: &str) -> Vec<(String, String)> {
    let mut out: Vec<(String, String)> = Vec::new();
    let mut old_path: Option<String> = None;
    let mut cur_path: Option<String> = None;

    for raw in diff.lines() {
        if let Some(rest) = raw.strip_prefix("--- ") {
            let p = rest.split('\t').next().unwrap_or(rest).trim().trim_matches('"');
            old_path = Some(p.strip_prefix("a/").unwrap_or(p).to_string());
            if old_path.as_deref() == Some("/dev/null") {
                old_path = None;
            }
            continue;
        }
        if let Some(rest) = raw.strip_prefix("+++ ") {
            let p = rest.split('\t').next().unwrap_or(rest).trim().trim_matches('"');
            let p = p.strip_prefix("b/").unwrap_or(p);
            cur_path = if p == "/dev/null" { old_path.clone() } else { Some(normalize_path(p)) };
            continue;
        }
        if raw.starts_with("---") {
            continue;
        }
        let Some(body) = raw.strip_prefix('-') else { continue };
        let Some(p) = cur_path.clone() else { continue };
        let b = strip_decl_prefixes(body.trim());
        for kw in ["fn ", "def ", "function "] {
            if let Some(rest) = b.strip_prefix(kw) {
                let ident: String = rest
                    .chars()
                    .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                    .collect();
                if !ident.is_empty() && ident.chars().next().is_some_and(|c| c.is_ascii_alphabetic() || c == '_') {
                    out.push((p.clone(), ident));
                }
            }
        }
    }
    out
}
