//! Code property graph query APIs: stable symbol handles, selector
//! resolution, precise cross-file reference lookup, and bounded typed BFS
//! traversal over the live `ShardSet` view.
//!
//! All reads go through the live view (`visible_iter`, `locate`, `is_live`,
//! `file_graph`, `ref_postings`, `import_postings`), so tombstones, newest-wins
//! supersession, worktree overlays and repository ACLs apply to every endpoint,
//! candidate and count. Documents without graph data use legacy symbol/call/
//! outline data and are reported through `fallback_used` and
//! `legacy_candidate_files`.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::hash::Hash;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

use serde::{Deserialize, Serialize};

use indexio_index::ShardSet;
use indexio_symbols::OutlineItem;
use indexio_types::{
    compute_stable_id, graph_ids, graph_qnames, norm_qname, CompilerDoc, FileGraph, GraphNode,
    GraphRef, Lang, RefKind, SymbolKind, IMPORT_FLAG_NAMESPACE, IMPORT_FLAG_REEXPORT,
    IMPORT_FLAG_WILDCARD, NODE_FLAG_ASYNC, NODE_FLAG_EXPORTED, NODE_FLAG_TEST,
    REF_FLAG_CONSTRUCTOR, REF_FLAG_METHOD, REF_FLAG_SELF,
};

use crate::{content_line, snippet_line, Engine};

/// Pseudo local ID for a file's module node (never a `FileGraph::nodes` index).
const LOCAL_MODULE: u32 = u32::MAX;
/// High bit distinguishing legacy outline entries in `NodeKey.local`.
const LOCAL_LEGACY_FLAG: u32 = 0x8000_0000;
const LOCAL_LEGACY_MASK: u32 = 0x7fff_ffff;

/// Default number of candidates returned on an ambiguous resolution.
const DEFAULT_CANDIDATE_LIMIT: usize = 20;
/// Default page size for references.
const DEFAULT_REFERENCE_LIMIT: usize = 100;
/// Upper bound on legacy/graph candidate postings inspected per reference query.
const MAX_CANDIDATE_POSTINGS: usize = 60_000;
/// Upper bound on candidate docs inspected per reference query.
const MAX_CANDIDATE_DOCS: usize = 20_000;
/// Max hops for bounded re-export chasing.
const MAX_REEXPORT_DEPTH: usize = 4;

// Hard ceilings for `graph_traverse` (and callers such as exact impact that
// route through `graph_traverse`). Public so MCP and other surfaces can
// validate/clamp arguments up front with identical limits. Normal defaults
// sit far below all of these.
/// Hard ceiling on `GraphTraverseOptions::depth` (default 2).
pub const MAX_TRAVERSE_DEPTH: u32 = 32;
/// Hard ceiling on `GraphTraverseOptions::max_nodes` (default 100).
pub const MAX_TRAVERSE_NODES: usize = 10_000;
/// Hard ceiling on `GraphTraverseOptions::max_edges` (default 300).
pub const MAX_TRAVERSE_EDGES: usize = 50_000;
/// Hard ceiling on `GraphTraverseOptions::max_fanout` (default 100).
pub const MAX_TRAVERSE_FANOUT: usize = 5_000;
/// Hard ceiling on `GraphTraverseOptions::limit` (default 100).
pub const MAX_TRAVERSE_LIMIT: usize = 10_000;
/// Hard ceiling on number of start selectors considered per traversal call.
pub const MAX_TRAVERSE_STARTS: usize = 1_000;

/// Per-node import-posting expansion budget bounds (scales with `max_fanout`).
const IMPORT_EXPANSION_MIN_POSTINGS: usize = 4_096;
const IMPORT_EXPANSION_MAX_POSTINGS: usize = 50_000;

/// Default per-Engine byte budget for cached decoded `DocData` graphs and
/// strings (16 MiB). With 256 concurrent team views this bounds aggregate
/// `docs` cache bytes at `256 * 16 MiB = 4 GiB` worst case (vs 32 GiB at
/// 128 MiB; real usage is typically far lower since idle/light views cache
/// far less), while a measured ~5.06 MiB hot-hub working set fits in
/// `prot` (12 MiB) and `prob`+`prot` combined.
/// For a custom override use `WeightedDocCache::new(budget_bytes)` and size
/// conservatively as `team_views * override_budget <= team_memory_cap`
/// (suggested range 8–64 MiB per Engine; keep `max_entry_bytes = budget/8`).
pub const GRAPH_DOC_CACHE_BYTES: usize = 16 * 1024 * 1024;

// ---------------------------------------------------------------------------
// Public contract types (shared with the MCP layer)
// ---------------------------------------------------------------------------

/// Exact or name-based target selector for graph queries.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct GraphSelector {
    #[serde(default)]
    pub id: Option<String>,
    #[serde(default, alias = "ref")]
    pub reference: Option<String>,
    #[serde(default)]
    pub symbol: Option<String>,
    /// Exact compiler symbol key (e.g. canonical SCIP symbol moniker) for
    /// compiler-resolved lookup via `compiler_symbol_postings`. Alias
    /// `external_symbol` accepted on deserialization.
    #[serde(default, alias = "external_symbol")]
    pub compiler: Option<String>,
    #[serde(default)]
    pub repo: Option<String>,
    #[serde(default)]
    pub path: Option<String>,
    #[serde(default)]
    pub line: Option<u32>,
    #[serde(default)]
    pub kind: Option<String>,
}

impl GraphSelector {
    pub fn by_id(id: impl Into<String>) -> Self {
        GraphSelector {
            id: Some(id.into()),
            ..Self::default()
        }
    }

    pub fn by_ref(reference: impl Into<String>) -> Self {
        GraphSelector {
            reference: Some(reference.into()),
            ..Self::default()
        }
    }

    pub fn by_symbol(symbol: impl Into<String>) -> Self {
        GraphSelector {
            symbol: Some(symbol.into()),
            ..Self::default()
        }
    }

    pub fn by_compiler(symbol_key: impl Into<String>) -> Self {
        GraphSelector {
            compiler: Some(symbol_key.into()),
            ..Self::default()
        }
    }

    pub fn in_repo(mut self, repo: impl Into<String>) -> Self {
        self.repo = Some(repo.into());
        self
    }

    pub fn at_path(mut self, path: impl Into<String>) -> Self {
        self.path = Some(path.into());
        self
    }

    pub fn at_line(mut self, line: u32) -> Self {
        self.line = Some(line);
        self
    }

    pub fn of_kind(mut self, kind: impl Into<String>) -> Self {
        self.kind = Some(kind.into());
        self
    }
}

/// Canonical symbol node returned by graph tools.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SymbolNode {
    pub id: String,
    #[serde(rename = "ref", alias = "reference")]
    pub reference: String,
    pub repo: String,
    pub path: String,
    pub name: String,
    pub qualified_name: String,
    pub kind: String,
    pub module: String,
    pub start_line: u32,
    pub end_line: u32,
    pub col: u32,
    pub end_col: u32,
    pub signature: String,
    pub param_count: u32,
    pub exported: bool,
    pub is_async: bool,
    pub is_test: bool,
    pub graph_backed: bool,
    #[serde(default)]
    pub flags: u32,
}

/// Result of `Engine::graph_resolve`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GraphResolveResult {
    pub resolved: bool,
    pub ambiguous: bool,
    pub symbol: Option<SymbolNode>,
    pub candidates: Vec<SymbolNode>,
    pub returned: usize,
    pub total: usize,
    pub graph_backed: bool,
    pub fallback_used: bool,
    pub took_ms: u64,
}

/// Options for `Engine::graph_references`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct GraphReferenceOptions {
    /// `repo` (default: target's repo only), `current` (current repo), `all`.
    pub scope: String,
    /// Reference kinds (`call`, `type`, `value`, `inherit`, `implement`);
    /// empty means all of them. `import` additionally includes import sites.
    pub ref_kinds: Vec<String>,
    pub include_heuristic: bool,
    pub offset: usize,
    pub limit: usize,
}

impl Default for GraphReferenceOptions {
    fn default() -> Self {
        GraphReferenceOptions {
            scope: "repo".to_string(),
            ref_kinds: Vec::new(),
            include_heuristic: false,
            offset: 0,
            limit: DEFAULT_REFERENCE_LIMIT,
        }
    }
}

/// One typed incoming reference to a resolved target symbol.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GraphReference {
    pub repo: String,
    pub path: String,
    pub line: u32,
    pub col: u32,
    pub end_col: u32,
    pub end_line: u32,
    pub ref_kind: String,
    /// Enclosing symbol's qualified name (`""` at module/top-level scope).
    pub enclosing: String,
    pub enclosing_id: Option<String>,
    pub enclosing_symbol: Option<SymbolNode>,
    pub snippet: String,
    /// `local`, `import`, `module`, `receiver`, `compiler`, `legacy`, or `heuristic`.
    pub resolved_by: String,
    pub confidence: f32,
}

/// Result of `Engine::graph_references`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GraphReferenceResult {
    pub resolved: bool,
    pub ambiguous: bool,
    pub symbol: Option<SymbolNode>,
    pub candidates: Vec<SymbolNode>,
    pub references: Vec<GraphReference>,
    pub returned: usize,
    pub total: usize,
    pub next_offset: Option<usize>,
    pub has_more: bool,
    pub scope: String,
    pub fallback_used: bool,
    pub legacy_candidate_files: usize,
    pub truncated: bool,
    pub took_ms: u64,
}

/// Options for `Engine::graph_traverse`.
///
/// Values are clamped to the hard ceilings [`MAX_TRAVERSE_DEPTH`],
/// [`MAX_TRAVERSE_NODES`], [`MAX_TRAVERSE_EDGES`], [`MAX_TRAVERSE_FANOUT`] and
/// [`MAX_TRAVERSE_LIMIT`] (and starts to [`MAX_TRAVERSE_STARTS`]); any clamp
/// sets `truncated: true` in the result.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct GraphTraverseOptions {
    /// Edge types: `calls`, `references`, `imports`, `containment`,
    /// `inheritance`, `types`, `values` (singular and common aliases accepted).
    pub edge_types: Vec<String>,
    /// `in` (default) or `out`.
    pub direction: String,
    pub depth: u32,
    /// `start_repos` (default), `current`, or `all`.
    pub scope: String,
    pub include_heuristic: bool,
    pub max_nodes: usize,
    pub max_edges: usize,
    pub max_fanout: usize,
    pub offset: usize,
    pub limit: usize,
}

impl Default for GraphTraverseOptions {
    fn default() -> Self {
        GraphTraverseOptions {
            edge_types: vec!["calls".to_string()],
            direction: "in".to_string(),
            depth: 2,
            scope: "start_repos".to_string(),
            include_heuristic: false,
            max_nodes: 100,
            max_edges: 300,
            max_fanout: 100,
            offset: 0,
            limit: 100,
        }
    }
}

/// One node reached by traversal (or a start node at depth 0).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GraphTraverseNode {
    pub id: String,
    #[serde(rename = "ref", alias = "reference")]
    pub reference: String,
    pub repo: String,
    pub path: String,
    pub name: String,
    pub qualified_name: String,
    pub kind: String,
    pub module: String,
    pub start_line: u32,
    pub end_line: u32,
    pub col: u32,
    pub end_col: u32,
    pub signature: String,
    pub param_count: u32,
    pub graph_backed: bool,
    pub depth: u32,
    pub witness_repo: String,
    pub witness_path: String,
    pub witness_line: u32,
    pub witness_col: u32,
    pub resolved_by: String,
    pub confidence: f32,
}

/// One typed edge between stable node IDs.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GraphTraverseEdge {
    pub id: String,
    /// Graph-direction source node ID (caller for calls, subclass for
    /// inheritance, importer node for imports, parent for containment).
    pub src: String,
    /// Graph-direction target node ID (callee, base type, imported node, child).
    pub dst: String,
    /// Canonical edge type: `calls`, `types`, `values`, `inheritance`,
    /// `imports`, `containment`.
    pub edge_type: String,
    /// Exact reference kind (`call`, `type`, `value`, `inherit`, `implement`,
    /// `import`, `contain`).
    pub ref_kind: String,
    /// Hop count from the nearest start at which BFS traversed this edge.
    pub depth: u32,
    /// Witness source location (`repo`, `path`, `line`, `col`).
    pub repo: String,
    pub path: String,
    pub line: u32,
    pub col: u32,
    pub resolved_by: String,
    pub confidence: f32,
}

/// Aggregate counts for a traversal result.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct GraphTraverseCounts {
    /// Nodes returned in this page.
    pub nodes: usize,
    /// Edges returned in this page.
    pub edges: usize,
    /// Distinct nodes discovered before pagination.
    pub total_nodes: usize,
    /// Distinct edges collected before pagination.
    pub total_edges: usize,
    pub by_edge_type: BTreeMap<String, usize>,
}

/// Result of `Engine::graph_traverse`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GraphTraverseResult {
    pub starts: Vec<SymbolNode>,
    pub unresolved_starts: Vec<GraphSelector>,
    pub nodes: Vec<GraphTraverseNode>,
    pub edges: Vec<GraphTraverseEdge>,
    pub counts: GraphTraverseCounts,
    pub truncated: bool,
    pub fallback_used: bool,
    pub took_ms: u64,
    pub next_offset: Option<usize>,
    pub has_more: bool,
}

// ---------------------------------------------------------------------------
// Stable identity and source references
// ---------------------------------------------------------------------------

fn normalize_path(p: &str) -> String {
    let p = p.replace('\\', "/");
    let mut out: Vec<&str> = Vec::new();
    for seg in p.split('/') {
        match seg {
            "" | "." => {}
            ".." => {
                out.pop();
            }
            s => out.push(s),
        }
    }
    out.join("/")
}

pub(crate) type GraphIdIndex = HashMap<String, Vec<(String, String, u32)>>;

fn byte_line_count(content: &[u8]) -> u32 {
    let body = if content.last() == Some(&b'\n') {
        &content[..content.len() - 1]
    } else {
        content
    };
    if body.is_empty() {
        1
    } else {
        body.iter().filter(|&&b| b == b'\n').count() as u32 + 1
    }
}

fn module_node_id(repo: &str, path: &str) -> String {
    let key = format!("{repo}\0{path}\0module\0{path}");
    let hex = blake3::hash(key.as_bytes()).to_hex();
    format!("m{}", &hex[..32])
}

fn edge_id(
    src: &str,
    dst: &str,
    edge_type: &str,
    repo: &str,
    path: &str,
    line: u32,
    col: u32,
) -> String {
    let key = format!("{src}\0{dst}\0{edge_type}\0{repo}\0{path}\0{line}\0{col}");
    let hex = blake3::hash(key.as_bytes()).to_hex();
    format!("e{}", &hex[..32])
}

fn format_source_ref(repo: &str, path: &str, start_line: u32, end_line: u32) -> String {
    format!("{repo}:{path}:{start_line}-{end_line}")
}

/// Parse `repo:path:start-end` (or `repo:path:line`). Returns `(repo, path, start, end_opt)`.
fn parse_source_ref(s: &str) -> Option<(String, String, u32, Option<u32>)> {
    let s = s.trim();
    let (head, range) = s.rsplit_once(':')?;
    let (repo, path) = head.split_once(':')?;
    if repo.is_empty() || path.is_empty() {
        return None;
    }
    if let Some((a, b)) = range.split_once('-') {
        let start: u32 = a.trim().parse().ok()?;
        let end: u32 = b.trim().parse().ok()?;
        Some((repo.to_string(), normalize_path(path), start, Some(end)))
    } else {
        let line: u32 = range.trim().parse().ok()?;
        Some((repo.to_string(), normalize_path(path), line, None))
    }
}

/// Parse module handle ref `repo:path` (no trailing line range).
fn parse_module_source_ref(s: &str) -> Option<(String, String)> {
    let s = s.trim();
    let (repo, path) = s.split_once(':')?;
    if repo.is_empty() || path.is_empty() || path.contains(':') {
        return None;
    }
    Some((repo.to_string(), normalize_path(path)))
}

fn strip_code_ext(path: &str) -> String {
    for ext in [
        ".pyi", ".tsx", ".jsx", ".mts", ".cts", ".mjs", ".cjs", ".hpp", ".cpp", ".py", ".rs",
        ".ts", ".js", ".go", ".java", ".cc", ".cxx", ".hh", ".h", ".c",
    ] {
        if let Some(stem) = path.strip_suffix(ext) {
            return stem.to_string();
        }
    }
    path.to_string()
}

fn module_name_of(path: &str, lang: Lang) -> String {
    let stem = strip_code_ext(&normalize_path(path));
    let trimmed = stem.strip_prefix("src/").unwrap_or(&stem);
    match lang {
        Lang::Rust => {
            let t = trimmed
                .strip_suffix("/mod")
                .or_else(|| trimmed.strip_suffix("/lib"))
                .or_else(|| trimmed.strip_suffix("/main"))
                .unwrap_or(trimmed);
            if t.is_empty() {
                "crate".to_string()
            } else {
                t.replace('/', "::")
            }
        }
        Lang::Python => trimmed
            .strip_suffix("/__init__")
            .unwrap_or(trimmed)
            .replace('/', "."),
        Lang::Go => {
            let dir = trimmed.rsplit_once('/').map(|(d, _)| d).unwrap_or(trimmed);
            if dir.is_empty() {
                ".".to_string()
            } else {
                dir.to_string()
            }
        }
        _ => trimmed
            .strip_suffix("/index")
            .unwrap_or(trimmed)
            .to_string(),
    }
}

fn kind_compatible(ref_kind: RefKind, target: SymbolKind, ref_flags: u32) -> bool {
    match ref_kind {
        RefKind::Call => {
            matches!(target, SymbolKind::Fn | SymbolKind::Method)
                || (ref_flags & REF_FLAG_CONSTRUCTOR != 0
                    && matches!(target, SymbolKind::Struct | SymbolKind::Class))
        }
        RefKind::Type => !matches!(target, SymbolKind::Fn | SymbolKind::Method),
        RefKind::Inherit => matches!(
            target,
            SymbolKind::Struct
                | SymbolKind::Class
                | SymbolKind::Trait
                | SymbolKind::Interface
                | SymbolKind::Enum
                | SymbolKind::Type
        ),
        RefKind::Implement => matches!(
            target,
            SymbolKind::Trait
                | SymbolKind::Interface
                | SymbolKind::Struct
                | SymbolKind::Class
                | SymbolKind::Type
        ),
        RefKind::Value => true,
    }
}

fn normalize_ref_kind_label(s: &str) -> String {
    match s.trim().to_ascii_lowercase().as_str() {
        "calls" | "call" => "call".into(),
        "types" | "type" => "type".into(),
        "values" | "value" => "value".into(),
        "inherit" | "inherits" | "inheritance" => "inherit".into(),
        "implement" | "implements" | "implementation" | "impl" => "implement".into(),
        "imports" | "import" | "module" => "import".into(),
        other => other.to_string(),
    }
}

fn path_filter_matches(filter: &str, path: &str) -> bool {
    let f = normalize_path(filter);
    let p = normalize_path(path);
    !f.is_empty() && (p == f || p.ends_with(&format!("/{f}")))
}

// ---------------------------------------------------------------------------
// Per-query cache and node helpers
// ---------------------------------------------------------------------------

#[derive(Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Debug)]
struct NodeKey {
    repo: String,
    path: String,
    local: u32,
}

impl NodeKey {
    fn outline_idx(&self) -> Option<usize> {
        if self.local & LOCAL_LEGACY_FLAG != 0 && self.local != LOCAL_MODULE {
            Some((self.local & LOCAL_LEGACY_MASK) as usize)
        } else {
            None
        }
    }
}

struct DocData {
    si: usize,
    docid: u32,
    repo: String,
    path: String,
    lang: Lang,
    has_graph: bool,
    graph: Option<FileGraph>,
    qnames: Vec<String>,
    containers: Vec<String>,
    ids: Vec<String>,
    outline: Vec<OutlineItem>,
    legacy_qnames: Vec<String>,
    legacy_ids: Vec<String>,
    legacy_sigs: Vec<String>,
    legacy_params: Vec<u32>,
    compiler: Option<CompilerDoc>,
}

impl DocData {
    /// Exact compiler ref target key for `ref_idx` when `ref_keys` is aligned
    /// with `FileGraph::refs`; `""` when absent, unaligned, or empty.
    fn compiler_ref_key(&self, ref_idx: u32) -> &str {
        let Some(g) = self.graph.as_ref() else {
            return "";
        };
        let Some(cd) = self.compiler.as_ref() else {
            return "";
        };
        if cd.ref_keys.len() != g.refs.len() {
            return "";
        }
        cd.ref_keys
            .get(ref_idx as usize)
            .map(String::as_str)
            .unwrap_or("")
    }

    /// Verified compiler node key for graph node `node_idx` when
    /// `node_keys` is aligned with `FileGraph::nodes` and `node_idx` is in
    /// bounds. `None` otherwise (corrupt/unaligned slots never match).
    fn compiler_node_key(&self, node_idx: u32) -> Option<&str> {
        let g = self.graph.as_ref()?;
        if node_idx as usize >= g.nodes.len() {
            return None;
        }
        let cd = self.compiler.as_ref()?;
        if cd.node_keys.len() != g.nodes.len() {
            return None;
        }
        cd.node_keys
            .get(node_idx as usize)
            .map(String::as_str)
            .filter(|k| !k.is_empty())
    }

    fn symbol_ref(&self, start: u32, end: u32) -> String {
        format_source_ref(&self.repo, &self.path, start, end)
    }

    fn graph_node_key(&self, local: u32) -> NodeKey {
        NodeKey {
            repo: self.repo.clone(),
            path: self.path.clone(),
            local,
        }
    }

    fn line_count(&self, engine: &Engine) -> u32 {
        engine
            .cached_content(self.si, self.docid)
            .map(|c| byte_line_count(&c))
            .unwrap_or(1)
    }

    fn module_symbol_node(&self, engine: &Engine) -> SymbolNode {
        let qname = module_name_of(&self.path, self.lang);
        let name = qname
            .rsplit([':', '.', '/'])
            .next()
            .filter(|s| !s.is_empty())
            .unwrap_or(&qname)
            .to_string();
        let end = self.line_count(engine).max(1);
        let sig = format!("module {qname}");
        SymbolNode {
            id: module_node_id(&self.repo, &self.path),
            reference: format!("{}:{}", self.repo, self.path),
            repo: self.repo.clone(),
            path: self.path.clone(),
            name,
            qualified_name: qname.clone(),
            kind: "module".to_string(),
            module: qname,
            start_line: 1,
            end_line: end,
            col: 0,
            end_col: 0,
            signature: sig,
            param_count: 0,
            exported: true,
            is_async: false,
            is_test: false,
            graph_backed: self.has_graph,
            flags: 0,
        }
    }

    fn symbol_node(&self, engine: &Engine, local: u32) -> Option<SymbolNode> {
        if local == LOCAL_MODULE {
            return Some(self.module_symbol_node(engine));
        }
        if local & LOCAL_LEGACY_FLAG != 0 {
            let idx = (local & LOCAL_LEGACY_MASK) as usize;
            let it = self.outline.get(idx)?;
            return Some(SymbolNode {
                id: self.legacy_ids.get(idx)?.clone(),
                reference: self.symbol_ref(it.start_line, it.end_line),
                repo: self.repo.clone(),
                path: self.path.clone(),
                name: it.name.clone(),
                qualified_name: self.legacy_qnames.get(idx)?.clone(),
                kind: it.kind.name().to_string(),
                module: module_name_of(&self.path, self.lang),
                start_line: it.start_line,
                end_line: it.end_line,
                col: 0,
                end_col: 0,
                signature: self.legacy_sigs.get(idx).cloned().unwrap_or_default(),
                param_count: self.legacy_params.get(idx).copied().unwrap_or(0),
                exported: true,
                is_async: false,
                is_test: false,
                graph_backed: false,
                flags: 0,
            });
        }
        let g = self.graph.as_ref()?;
        let n = g.nodes.get(local as usize)?;
        Some(SymbolNode {
            id: self.ids.get(local as usize)?.clone(),
            reference: self.symbol_ref(n.start_line, n.end_line),
            repo: self.repo.clone(),
            path: self.path.clone(),
            name: n.name.clone(),
            qualified_name: self
                .qnames
                .get(local as usize)
                .cloned()
                .unwrap_or_else(|| n.name.clone()),
            kind: n.kind.name().to_string(),
            module: module_name_of(&self.path, self.lang),
            start_line: n.start_line,
            end_line: n.end_line,
            col: n.col,
            end_col: n.end_col,
            signature: n.signature.clone(),
            param_count: n.param_count,
            exported: n.flags & NODE_FLAG_EXPORTED != 0,
            is_async: n.flags & NODE_FLAG_ASYNC != 0,
            is_test: n.flags & NODE_FLAG_TEST != 0,
            graph_backed: true,
            flags: n.flags,
        })
    }
}

fn clean_container_name(s: &str) -> String {
    let base = s.rsplit("::").next().unwrap_or(s);
    match base.find('<') {
        Some(i) => base[..i].trim().to_string(),
        None => base.trim().to_string(),
    }
}



fn graph_containers(g: &FileGraph, qnames: &[String]) -> Vec<String> {
    let mut containers = Vec::with_capacity(g.nodes.len());
    for (i, n) in g.nodes.iter().enumerate() {
        let mut cname = String::new();
        let mut cur = n.parent;
        let mut hops = 0;
        while hops < g.nodes.len() {
            let Some(p) = cur.filter(|p| (*p as usize) < g.nodes.len()) else {
                break;
            };
            let pn = &g.nodes[p as usize];
            if matches!(
                pn.kind,
                SymbolKind::Struct
                    | SymbolKind::Class
                    | SymbolKind::Trait
                    | SymbolKind::Interface
                    | SymbolKind::Enum
            ) {
                cname = clean_container_name(&pn.name);
                break;
            }
            if pn.kind == SymbolKind::Impl {
                let raw = if pn.qualified_name.is_empty() {
                    &pn.name
                } else {
                    &pn.qualified_name
                };
                let target_part = raw.split(" for ").last().unwrap_or(raw);
                cname = clean_container_name(target_part);
                break;
            }
            cur = pn.parent;
            hops += 1;
        }
        if cname.is_empty() {
            if let Some((prefix, _)) = qnames[i].rsplit_once("::") {
                cname = clean_container_name(prefix);
            }
        }
        containers.push(cname);
    }
    containers
}

fn legacy_qname_of(it: &OutlineItem) -> String {
    if it.scope.is_empty() {
        it.name.clone()
    } else if it.scope == it.name || it.scope.ends_with(&format!("::{}", it.name)) {
        it.scope.clone()
    } else {
        format!("{}::{}", it.scope, it.name)
    }
}

/// Full header signature before the body opener, whitespace-normalized.
fn legacy_signature(content: Option<&[u8]>, start_line: u32, end_line: u32, lang: Lang) -> String {
    let Some(bytes) = content else {
        return String::new();
    };
    let text = String::from_utf8_lossy(bytes);
    let lines: Vec<&str> = text.lines().collect();
    if start_line == 0 || (start_line as usize) > lines.len() {
        return String::new();
    }
    let last = end_line
        .min(start_line.saturating_add(40))
        .min(lines.len() as u32);
    let mut acc = String::new();
    for ln in start_line..=last {
        let raw = lines[(ln - 1) as usize].trim();
        if acc.is_empty() {
            acc.push_str(raw);
        } else {
            acc.push(' ');
            acc.push_str(raw);
        }
        let py_done = lang == Lang::Python && raw.trim_end().ends_with(':');
        let decl_done = paren_closed(&acc) && (raw.ends_with(';') || raw.ends_with(')'));
        if raw.contains('{') || py_done || decl_done {
            break;
        }
    }
    if let Some(i) = acc.find('{') {
        acc.truncate(i);
    }
    if lang == Lang::Python {
        let t = acc.trim_end();
        if let Some(stripped) = t.strip_suffix(':') {
            acc = stripped.to_string();
        }
    }
    acc.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn paren_closed(s: &str) -> bool {
    let mut depth = 0i32;
    for ch in s.chars() {
        match ch {
            '(' => depth += 1,
            ')' => depth -= 1,
            _ => {}
        }
    }
    depth <= 0
}

/// Receiver-excluding parameter count from a full header signature.
fn param_count_from_header(sig: &str) -> u32 {
    let Some(open) = sig.find('(') else { return 0 };
    let mut depth = 0i32;
    let mut close = sig.len();
    for (off, ch) in sig[open..].char_indices() {
        match ch {
            '(' => depth += 1,
            ')' => {
                depth -= 1;
                if depth == 0 {
                    close = open + off;
                    break;
                }
            }
            _ => {}
        }
    }
    let inner = &sig[open + 1..close];
    let mut parts: Vec<&str> = Vec::new();
    let mut d = 0i32;
    let mut start = 0usize;
    for (i, ch) in inner.char_indices() {
        match ch {
            '(' | '[' | '<' | '{' => d += 1,
            ')' | ']' | '>' | '}' => d = (d - 1).max(0),
            ',' if d == 0 => {
                parts.push(&inner[start..i]);
                start = i + 1;
            }
            _ => {}
        }
    }
    if start < inner.len() {
        parts.push(&inner[start..]);
    }
    let mut count = 0u32;
    for p in parts {
        let p = p.trim();
        if p.is_empty() {
            continue;
        }
        let mut r = p;
        while let Some(rest) = r.strip_prefix('&').or_else(|| r.strip_prefix('*')) {
            r = rest.trim_start();
        }
        while let Some(rest) = r
            .strip_prefix("mut ")
            .or_else(|| r.strip_prefix("readonly "))
        {
            r = rest.trim_start();
        }
        let is_receiver = ["self", "this"].iter().any(|name| {
            r == *name
                || r.strip_prefix(name)
                    .is_some_and(|rest| rest.starts_with(':'))
        });
        if !is_receiver {
            count += 1;
        }
    }
    count
}

fn legacy_meta(
    outline: &[OutlineItem],
    content: Option<&[u8]>,
    repo: &str,
    path: &str,
    lang: Lang,
) -> (Vec<String>, Vec<String>, Vec<String>, Vec<u32>) {
    let mut qnames = Vec::with_capacity(outline.len());
    let mut sigs = Vec::with_capacity(outline.len());
    let mut params = Vec::with_capacity(outline.len());
    for it in outline {
        let q = legacy_qname_of(it);
        let sig = legacy_signature(content, it.start_line, it.end_line, lang);
        let pc = param_count_from_header(&sig);
        qnames.push(q);
        sigs.push(sig);
        params.push(pc);
    }
    let mut order: Vec<usize> = (0..outline.len()).collect();
    order.sort_by_key(|&i| (outline[i].start_line, outline[i].end_line, i));
    let mut seen: HashMap<(u8, String), u32> = HashMap::new();
    let mut ords = vec![0u32; outline.len()];
    for i in order {
        let k = (outline[i].kind.as_u8(), qnames[i].clone());
        let e = seen.entry(k).or_insert(0);
        ords[i] = *e;
        *e += 1;
    }
    let ids = outline
        .iter()
        .enumerate()
        .map(|(i, it)| compute_stable_id(repo, path, it.kind.name(), &qnames[i], ords[i]))
        .collect();
    (qnames, ids, sigs, params)
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct IndexedPath {
    repo: String,
    path: String,
    stem: String,
    si: usize,
    docid: u32,
}

/// Two-generation bounded map: inserts go into `new` until it reaches `GEN`,
/// then `new` becomes `old` (dropping the previous `old`). A hit in `old` is
/// promoted back into `new`. Capacity never exceeds `2 * GEN`.
struct GenCache<K, V, const GEN: usize> {
    new: HashMap<K, V>,
    old: HashMap<K, V>,
}

impl<K, V, const GEN: usize> Default for GenCache<K, V, GEN> {
    fn default() -> Self {
        GenCache {
            new: HashMap::new(),
            old: HashMap::new(),
        }
    }
}

impl<K: Hash + Eq + Clone, V: Clone, const GEN: usize> GenCache<K, V, GEN> {
    fn get(&mut self, key: &K) -> Option<V> {
        if let Some(v) = self.new.get(key) {
            return Some(v.clone());
        }
        let v = self.old.remove(key)?;
        self.put(key.clone(), v.clone());
        Some(v)
    }

    fn put(&mut self, key: K, val: V) {
        if GEN == 0 {
            return;
        }
        if self.new.len() >= GEN {
            self.old = std::mem::take(&mut self.new);
        }
        self.new.insert(key, val);
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.new.len() + self.old.len()
    }
}

/// Normalized module map built once per `Engine` from its live view.
/// `all` is sorted by `(repo, path)` and deduplicated; `by_*` maps hold
/// indices into `all` in that same order so callers never clone repo path lists.
struct PathIndex {
    all: Vec<IndexedPath>,
    by_repo: HashMap<String, Vec<u32>>,
    by_stem: HashMap<String, HashMap<String, Vec<u32>>>,
    by_dir: HashMap<String, HashMap<String, Vec<u32>>>,
    /// `(lang, repo)` -> stripped-mod alias -> indices; populated only for
    /// languages whose `strip_mod_alias_ref` can strip a suffix.
    by_alias: HashMap<Lang, HashMap<String, HashMap<String, Vec<u32>>>>,
}

impl PathIndex {
    fn repo_indices(&self, repo: &str) -> &[u32] {
        self.by_repo.get(repo).map(Vec::as_slice).unwrap_or(&[])
    }

    fn stem_indices(&self, repo: &str, stem: &str) -> Option<&[u32]> {
        self.by_stem
            .get(repo)
            .and_then(|m| m.get(stem))
            .map(Vec::as_slice)
    }

    fn alias_indices(&self, lang: Lang, repo: &str, alias: &str) -> Option<&[u32]> {
        self.by_alias
            .get(&lang)
            .and_then(|m| m.get(repo))
            .and_then(|m| m.get(alias))
            .map(Vec::as_slice)
    }

    fn dir_indices(&self, repo: &str, dir: &str) -> Option<&[u32]> {
        self.by_dir
            .get(repo)
            .and_then(|m| m.get(dir))
            .map(Vec::as_slice)
    }
}

fn build_path_index(set: &ShardSet) -> PathIndex {
    let mut all: Vec<IndexedPath> = Vec::new();
    for (si, docid, dm) in set.visible_iter() {
        let Some(repo) = set
            .shard(si)
            .and_then(|s| s.meta().repos.get(dm.repo_id as usize))
            .cloned()
        else {
            continue;
        };
        let stem = strip_code_ext(&normalize_path(&dm.path));
        all.push(IndexedPath {
            repo,
            path: dm.path.clone(),
            stem,
            si,
            docid,
        });
    }
    all.sort_by(|a, b| (&a.repo, &a.path).cmp(&(&b.repo, &b.path)));
    all.dedup_by(|a, b| a.repo == b.repo && a.path == b.path);

    let mut by_repo: HashMap<String, Vec<u32>> = HashMap::new();
    let mut by_stem: HashMap<String, HashMap<String, Vec<u32>>> = HashMap::new();
    let mut by_dir: HashMap<String, HashMap<String, Vec<u32>>> = HashMap::new();
    let mut by_alias: HashMap<Lang, HashMap<String, HashMap<String, Vec<u32>>>> = HashMap::new();
    for lang in [Lang::Rust, Lang::Python, Lang::TsJs] {
        by_alias.insert(lang, HashMap::new());
    }
    for (i, p) in all.iter().enumerate() {
        let i = i as u32;
        by_repo.entry(p.repo.clone()).or_default().push(i);
        by_stem
            .entry(p.repo.clone())
            .or_default()
            .entry(p.stem.clone())
            .or_default()
            .push(i);
        let dir = p.path.rsplit_once('/').map(|(d, _)| d).unwrap_or("");
        by_dir
            .entry(p.repo.clone())
            .or_default()
            .entry(dir.to_string())
            .or_default()
            .push(i);
        for (lang, by_repo_map) in by_alias.iter_mut() {
            let alias = strip_mod_alias_ref(&p.stem, *lang);
            by_repo_map
                .entry(p.repo.clone())
                .or_default()
                .entry(alias.to_string())
                .or_default()
                .push(i);
        }
    }
    PathIndex {
        all,
        by_repo,
        by_stem,
        by_dir,
        by_alias,
    }
}

type ModuleCacheKey = (String, Lang, String, String, String, bool);
/// `(repo, path, ref_idx, include_heuristic, allow_cross, scope_key, allowed)`.
type RefCacheKey = (
    String,
    String,
    u32,
    bool,
    bool,
    String,
    Option<BTreeSet<String>>,
);

fn allowed_cache_key(allowed: &Option<HashSet<String>>) -> Option<BTreeSet<String>> {
    sorted_set_key(allowed)
}

fn module_importer_key(lang: Lang, importer_path: &str) -> String {
    if lang == Lang::Rust {
        rust_module_dir(importer_path)
    } else {
        importer_path
            .rsplit_once('/')
            .map(|(d, _)| d)
            .unwrap_or("")
            .to_string()
    }
}

/// Bounded per-`Engine` graph view caches. Every field is owned by one
/// `Engine` instance (never cloned into `open_over` or across reloads), and
fn string_vec_bytes(v: &[String], vec_cap: usize) -> usize {
    v.iter()
        .map(|s| s.capacity())
        .fold(vec_cap.saturating_mul(std::mem::size_of::<String>()), |acc, c| {
            acc.saturating_add(c)
        })
}

/// Approximate heap-retained bytes of a cached `DocData`: struct + Vec
/// capacities and owned String capacities of `FileGraph` nodes/refs/imports,
/// qnames/containers/ids, legacy outline metadata, and `CompilerDoc`.
fn approx_doc_data_bytes(d: &DocData) -> usize {
    let mut b = std::mem::size_of::<DocData>()
        .saturating_add(d.repo.capacity())
        .saturating_add(d.path.capacity())
        .saturating_add(string_vec_bytes(&d.qnames, d.qnames.capacity()))
        .saturating_add(string_vec_bytes(&d.containers, d.containers.capacity()))
        .saturating_add(string_vec_bytes(&d.ids, d.ids.capacity()))
        .saturating_add(string_vec_bytes(&d.legacy_qnames, d.legacy_qnames.capacity()))
        .saturating_add(string_vec_bytes(&d.legacy_ids, d.legacy_ids.capacity()))
        .saturating_add(string_vec_bytes(&d.legacy_sigs, d.legacy_sigs.capacity()))
        .saturating_add(d.legacy_params.capacity() * std::mem::size_of::<u32>())
        .saturating_add(d.outline.capacity() * std::mem::size_of::<OutlineItem>());
    for it in &d.outline {
        b = b.saturating_add(it.name.capacity()).saturating_add(it.scope.capacity());
    }
    if let Some(g) = &d.graph {
        b = b.saturating_add(g.nodes.capacity() * std::mem::size_of::<GraphNode>());
        for n in &g.nodes {
            b = b
                .saturating_add(n.name.capacity())
                .saturating_add(n.qualified_name.capacity())
                .saturating_add(n.signature.capacity());
        }
        b = b.saturating_add(g.refs.capacity() * std::mem::size_of::<GraphRef>());
        for r in &g.refs {
            b = b.saturating_add(r.name.capacity()).saturating_add(r.qualifier.capacity());
        }
        b = b.saturating_add(g.imports.capacity() * std::mem::size_of::<indexio_types::GraphImport>());
        for imp in &g.imports {
            b = b
                .saturating_add(imp.module.capacity())
                .saturating_add(imp.imported_name.capacity())
                .saturating_add(imp.local_alias.capacity());
        }
    }
    if let Some(cd) = &d.compiler {
        b = b.saturating_add(string_vec_bytes(&cd.node_keys, cd.node_keys.capacity())).saturating_add(string_vec_bytes(&cd.ref_keys, cd.ref_keys.capacity()));
    }
    b
}

struct DocCacheSlot {
    data: Arc<DocData>,
    bytes: usize,
    seq: u64,
}

/// Byte-weighted segmented cache for decoded `DocData` (SLRU-style):
/// - `prob` (probation, `budget/4`) receives first-time puts and evicts FIFO.
/// - `prot` (protected, `3*budget/4`) receives only entries promoted on a
///   probation hit and evicts FIFO when full.
/// A one-off broad candidate scan therefore churns only `prob` and cannot
/// evict hot `prot` docs that repeated queries actually reuse. `retained_bytes`
/// never exceeds `budget_bytes`; single entries larger than `max_entry_bytes`
/// are never admitted (per-query `GraphCtx.docs` still serves them correctly).
struct WeightedDocCache {
    max_entry_bytes: usize,
    prob_cap: usize,
    prot_cap: usize,
    prob: HashMap<(usize, u32), DocCacheSlot>,
    prob_q: VecDeque<((usize, u32), u64)>,
    prob_bytes: usize,
    prot: HashMap<(usize, u32), DocCacheSlot>,
    prot_q: VecDeque<((usize, u32), u64)>,
    prot_bytes: usize,
    next_seq: u64,
}

impl Default for WeightedDocCache {
    fn default() -> Self {
        Self::new(GRAPH_DOC_CACHE_BYTES)
    }
}

impl WeightedDocCache {
    fn new(budget_bytes: usize) -> Self {
        let prob_cap = budget_bytes / 4;
        let prot_cap = budget_bytes.saturating_sub(prob_cap);
        WeightedDocCache {
            max_entry_bytes: budget_bytes / 8,
            prob_cap,
            prot_cap,
            prob: HashMap::new(),
            prob_q: VecDeque::new(),
            prob_bytes: 0,
            prot: HashMap::new(),
            prot_q: VecDeque::new(),
            prot_bytes: 0,
            next_seq: 0,
        }
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.prob.len() + self.prot.len()
    }

    #[cfg(test)]
    fn retained_bytes(&self) -> usize {
        self.prob_bytes.saturating_add(self.prot_bytes)
    }

    #[cfg(test)]
    fn contains_key(&self, key: &(usize, u32)) -> bool {
        self.prob.contains_key(key) || self.prot.contains_key(key)
    }

    fn get(&mut self, key: &(usize, u32)) -> Option<Arc<DocData>> {
        if let Some(slot) = self.prob.remove(key) {
            self.prob_bytes = self.prob_bytes.saturating_sub(slot.bytes);
            let data = Arc::clone(&slot.data);
            self.prot_insert(*key, data.clone(), slot.bytes);
            self.maintain_prob_queue();
            return Some(data);
        }
        self.prot.get(key).map(|s| Arc::clone(&s.data))
    }

    fn put(&mut self, key: (usize, u32), data: Arc<DocData>) {
        let bytes = approx_doc_data_bytes(&data);
        if bytes > self.max_entry_bytes || bytes > self.prot_cap {
            return;
        }
        if let Some(old) = self.prob.remove(&key) {
            self.prob_bytes = self.prob_bytes.saturating_sub(old.bytes);
        }
        if let Some(old) = self.prot.remove(&key) {
            self.prot_bytes = self.prot_bytes.saturating_sub(old.bytes);
        }
        self.next_seq = self.next_seq.wrapping_add(1);
        let seq = self.next_seq;
        self.prob.insert(key, DocCacheSlot { data, bytes, seq });
        self.prob_q.push_back((key, seq));
        self.prob_bytes = self.prob_bytes.saturating_add(bytes);
        while self.prob_bytes > self.prob_cap {
            let Some((k, seq)) = self.prob_q.pop_front() else {
                break;
            };
            if self.prob.get(&k).is_some_and(|s| s.seq == seq) {
                if let Some(slot) = self.prob.remove(&k) {
                    self.prob_bytes = self.prob_bytes.saturating_sub(slot.bytes);
                }
            }
        }
        self.maintain_prob_queue();
    }

    fn prot_insert(&mut self, key: (usize, u32), data: Arc<DocData>, bytes: usize) {
        if let Some(old) = self.prot.remove(&key) {
            self.prot_bytes = self.prot_bytes.saturating_sub(old.bytes);
        }
        if bytes > self.prot_cap {
            return;
        }
        self.next_seq = self.next_seq.wrapping_add(1);
        let seq = self.next_seq;
        self.prot.insert(key, DocCacheSlot { data, bytes, seq });
        self.prot_q.push_back((key, seq));
        self.prot_bytes = self.prot_bytes.saturating_add(bytes);
        while self.prot_bytes > self.prot_cap {
            let Some((k, seq)) = self.prot_q.pop_front() else {
                break;
            };
            if self.prot.get(&k).is_some_and(|s| s.seq == seq) {
                if let Some(slot) = self.prot.remove(&k) {
                    self.prot_bytes = self.prot_bytes.saturating_sub(slot.bytes);
                }
            }
        }
        self.maintain_prot_queue();
    }

    fn maintain_prob_queue(&mut self) {
        if self.prob_q.len() > self.prob.len().saturating_mul(2).saturating_add(64) {
            let map = &self.prob;
            self.prob_q.retain(|(k, seq)| map.get(k).is_some_and(|s| s.seq == *seq));
        }
    }

    fn maintain_prot_queue(&mut self) {
        if self.prot_q.len() > self.prot.len().saturating_mul(2).saturating_add(64) {
            let map = &self.prot;
            self.prot_q.retain(|(k, seq)| map.get(k).is_some_and(|s| s.seq == *seq));
        }
    }
}

/// `set` is immutable for the lifetime of an `Engine`, so `(si, docid)` keys
/// and module map entries cannot go stale. Bounded maps cap memory.
#[derive(Default)]
pub(crate) struct GraphViewCaches {
    path_index: OnceLock<Arc<PathIndex>>,
    docs: Mutex<WeightedDocCache>,
    modules: Mutex<GenCache<ModuleCacheKey, Arc<Vec<IndexedPath>>, 4096>>,
    refs: Mutex<GenCache<RefCacheKey, Arc<Vec<(NodeKey, String, f32)>>, 8192>>,
    incoming: Mutex<IncomingCache>,
}

impl GraphViewCaches {
    fn doc_get(&self, key: &(usize, u32)) -> Option<Arc<DocData>> {
        self.docs.lock().ok()?.get(key)
    }

    fn doc_put(&self, key: (usize, u32), val: Arc<DocData>) {
        if let Ok(mut c) = self.docs.lock() {
            c.put(key, val);
        }
    }

    fn module_get(&self, key: &ModuleCacheKey) -> Option<Arc<Vec<IndexedPath>>> {
        self.modules.lock().ok()?.get(key)
    }

    fn module_put(&self, key: ModuleCacheKey, val: Arc<Vec<IndexedPath>>) {
        if let Ok(mut c) = self.modules.lock() {
            c.put(key, val);
        }
    }

    fn ref_get(&self, key: &RefCacheKey) -> Option<Arc<Vec<(NodeKey, String, f32)>>> {
        self.refs.lock().ok()?.get(key)
    }

    fn ref_put(&self, key: RefCacheKey, val: Arc<Vec<(NodeKey, String, f32)>>) {
        if let Ok(mut c) = self.refs.lock() {
            c.put(key, val);
        }
    }
}

struct GraphCtx<'a> {
    engine: &'a Engine,
    set: &'a ShardSet,
    docs: HashMap<(usize, u32), Arc<DocData>>,
    keys: HashMap<NodeKey, (usize, u32)>,
    path_index: Option<Arc<PathIndex>>,
    name_candidates: HashMap<String, Vec<NodeKey>>,
    module_cache: HashMap<ModuleCacheKey, Arc<Vec<IndexedPath>>>,
    ref_cache: HashMap<RefCacheKey, Arc<Vec<(NodeKey, String, f32)>>>,
}

impl<'a> GraphCtx<'a> {
    fn new(engine: &'a Engine) -> Self {
        GraphCtx {
            engine,
            set: engine.shard_set(),
            docs: HashMap::new(),
            keys: HashMap::new(),
            path_index: None,
            name_candidates: HashMap::new(),
            module_cache: HashMap::new(),
            ref_cache: HashMap::new(),
        }
    }

    fn doc(&mut self, si: usize, docid: u32) -> Option<Arc<DocData>> {
        if !self.set.is_live(si, docid) {
            return None;
        }
        if let Some(d) = self.docs.get(&(si, docid)) {
            return Some(Arc::clone(d));
        }
        if let Some(d) = self.engine.graph_caches.doc_get(&(si, docid)) {
            self.docs.insert((si, docid), Arc::clone(&d));
            return Some(d);
        }
        let dm = self.set.doc(si, docid)?;
        let repo = self
            .set
            .shard(si)
            .and_then(|s| s.meta().repos.get(dm.repo_id as usize).cloned())
            .unwrap_or_default();
        let raw_graph = self.set.file_graph(si, docid);
        let has_graph = self.set.has_graph(si, docid) && raw_graph.is_some();
        let (
            qnames,
            containers,
            ids,
            graph,
            outline,
            legacy_qnames,
            legacy_ids,
            legacy_sigs,
            legacy_params,
        ) = if let Some(g) = raw_graph.filter(|_| has_graph) {
            let qnames = graph_qnames(&g);
            let containers = graph_containers(&g, &qnames);
            let ids = graph_ids(&repo, &dm.path, &g, &qnames);
            (
                qnames,
                containers,
                ids,
                Some(g),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
            )
        } else {
            let outline = self
                .engine
                .outline_cached(&repo, &dm.path)
                .map(|o| o.to_vec())
                .unwrap_or_default();
            let content = self.engine.cached_content(si, docid);
            let (lq, lids, lsig, lpc) = legacy_meta(
                &outline,
                content.as_deref().map(Vec::as_slice),
                &repo,
                &dm.path,
                dm.lang,
            );
            (
                Vec::new(),
                Vec::new(),
                Vec::new(),
                None,
                outline,
                lq,
                lids,
                lsig,
                lpc,
            )
        };
        let compiler = if graph.is_some() {
            self.set.compiler_doc(si, docid)
        } else {
            None
        };
        let data = Arc::new(DocData {
            si,
            docid,
            repo,
            path: dm.path,
            lang: dm.lang,
            has_graph,
            graph,
            qnames,
            containers,
            ids,
            outline,
            legacy_qnames,
            legacy_ids,
            legacy_sigs,
            legacy_params,
            compiler,
        });
        self.engine
            .graph_caches
            .doc_put((si, docid), Arc::clone(&data));
        self.docs.insert((si, docid), Arc::clone(&data));
        Some(data)
    }

    fn doc_at(&mut self, repo: &str, path: &str) -> Option<Arc<DocData>> {
        let (si, docid) = self.set.locate(repo, path)?;
        self.doc(si, docid)
    }

    fn doc_by_key(&mut self, key: &NodeKey) -> Option<(Arc<DocData>, u32)> {
        let entry = match self.keys.get(key) {
            Some(&e) => e,
            None => {
                let (si, docid) = self.set.locate(&key.repo, &key.path)?;
                self.keys.insert(key.clone(), (si, docid));
                (si, docid)
            }
        };
        let doc = self.doc(entry.0, entry.1)?;
        if key.local == LOCAL_MODULE {
            return Some((doc, LOCAL_MODULE));
        }
        if let Some(oi) = key.outline_idx() {
            doc.outline.get(oi)?;
        } else if doc
            .graph
            .as_ref()
            .is_none_or(|g| key.local as usize >= g.nodes.len())
        {
            return None;
        }
        Some((doc, key.local))
    }

    fn symbol_node(&mut self, key: &NodeKey) -> Option<SymbolNode> {
        let (doc, local) = self.doc_by_key(key)?;
        doc.symbol_node(self.engine, local)
    }

    fn path_index_arc(&mut self) -> Arc<PathIndex> {
        if let Some(pi) = &self.path_index {
            return Arc::clone(pi);
        }
        let pi = Arc::clone(
            self.engine
                .graph_caches
                .path_index
                .get_or_init(|| Arc::new(build_path_index(self.set))),
        );
        self.path_index = Some(Arc::clone(&pi));
        pi
    }

    fn name_candidates(&mut self, name: &str) -> Vec<NodeKey> {
        if let Some(c) = self.name_candidates.get(name) {
            return c.clone();
        }
        let mut pairs: Vec<(usize, u32)> = self
            .set
            .symbol_postings(name)
            .into_iter()
            .map(|(si, d, _, _, _)| (si, d))
            .collect();
        pairs.sort_unstable();
        pairs.dedup();
        let mut out: Vec<NodeKey> = Vec::new();
        for (si, docid) in pairs {
            let Some(doc) = self.doc(si, docid) else {
                continue;
            };
            if let Some(g) = &doc.graph {
                for (i, n) in g.nodes.iter().enumerate() {
                    if n.name == name {
                        out.push(doc.graph_node_key(i as u32));
                    }
                }
            } else {
                for (i, it) in doc.outline.iter().enumerate() {
                    if it.name == name {
                        out.push(NodeKey {
                            repo: doc.repo.clone(),
                            path: doc.path.clone(),
                            local: LOCAL_LEGACY_FLAG | i as u32,
                        });
                    }
                }
            }
        }
        out.sort();
        out.dedup();
        self.name_candidates.insert(name.to_string(), out.clone());
        out
    }
}

// ---------------------------------------------------------------------------
// Selector resolution
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq)]
struct ResolvedMatch {
    key: NodeKey,
    node: SymbolNode,
}

struct SelectorOutcome {
    symbol: Option<SymbolNode>,
    key: Option<NodeKey>,
    candidates: Vec<SymbolNode>,
    ambiguous: bool,
    total: usize,
    graph_backed: bool,
    fallback_used: bool,
}

impl SelectorOutcome {
    fn empty() -> Self {
        SelectorOutcome {
            symbol: None,
            key: None,
            candidates: Vec::new(),
            ambiguous: false,
            total: 0,
            graph_backed: false,
            fallback_used: false,
        }
    }

    fn to_result(&self, took_ms: u64) -> GraphResolveResult {
        GraphResolveResult {
            resolved: self.symbol.is_some(),
            ambiguous: self.ambiguous,
            symbol: self.symbol.clone(),
            candidates: self.candidates.clone(),
            returned: self.candidates.len(),
            total: self.total,
            graph_backed: self.graph_backed,
            fallback_used: self.fallback_used,
            took_ms,
        }
    }
}

fn qname_matches_selector(qname: &str, raw: &str) -> bool {
    let q = norm_qname(qname);
    let raw_t = raw.trim();
    if qname == raw_t || q == raw_t {
        return true;
    }
    let alt = raw_t.replace('.', "::");
    let alt_norm = norm_qname(&alt);
    q == alt_norm || q.ends_with(&format!("::{alt_norm}"))
}

fn doc_graph_matches(
    engine: &Engine,
    doc: &DocData,
    mut pred: impl FnMut(&GraphNode, usize, &str) -> bool,
) -> Vec<ResolvedMatch> {
    let mut out = Vec::new();
    if let Some(g) = &doc.graph {
        for (i, n) in g.nodes.iter().enumerate() {
            if pred(n, i, &doc.qnames[i]) {
                let key = doc.graph_node_key(i as u32);
                if let Some(node) = doc.symbol_node(engine, i as u32) {
                    out.push(ResolvedMatch { key, node });
                }
            }
        }
    }
    out
}

fn doc_legacy_matches(
    engine: &Engine,
    doc: &DocData,
    mut pred: impl FnMut(&OutlineItem, usize, &str) -> bool,
) -> Vec<ResolvedMatch> {
    let mut out = Vec::new();
    if doc.has_graph || doc.graph.is_some() {
        return out;
    }
    for (i, it) in doc.outline.iter().enumerate() {
        let Some(lq) = doc.legacy_qnames.get(i) else {
            continue;
        };
        if pred(it, i, lq) {
            let local = LOCAL_LEGACY_FLAG | i as u32;
            if let Some(node) = doc.symbol_node(engine, local) {
                out.push(ResolvedMatch {
                    key: NodeKey {
                        repo: doc.repo.clone(),
                        path: doc.path.clone(),
                        local,
                    },
                    node,
                });
            }
        }
    }
    out
}

fn build_graph_id_index(engine: &Engine) -> GraphIdIndex {
    let set = engine.shard_set();
    let mut map: GraphIdIndex = HashMap::new();
    for (si, docid, dm) in set.visible_iter() {
        if !set.is_live(si, docid) {
            continue;
        }
        let Some(repo) = set
            .shard(si)
            .and_then(|s| s.meta().repos.get(dm.repo_id as usize))
            .cloned()
        else {
            continue;
        };
        let path = dm.path.clone();
        map.entry(module_node_id(&repo, &path)).or_default().push((
            repo.clone(),
            path.clone(),
            LOCAL_MODULE,
        ));

        let g = if set.has_graph(si, docid) {
            set.file_graph(si, docid)
        } else {
            None
        };
        if let Some(g) = g {
            let qnames = graph_qnames(&g);
            for (i, id) in graph_ids(&repo, &path, &g, &qnames).into_iter().enumerate() {
                map.entry(id)
                    .or_default()
                    .push((repo.clone(), path.clone(), i as u32));
            }
        } else {
            let outline = engine
                .outline_cached(&repo, &path)
                .map(|o| o.to_vec())
                .unwrap_or_default();
            let content = engine.cached_content(si, docid);
            let (_, ids, _, _) = legacy_meta(
                &outline,
                content.as_deref().map(Vec::as_slice),
                &repo,
                &path,
                dm.lang,
            );
            for (i, id) in ids.into_iter().enumerate() {
                map.entry(id).or_default().push((
                    repo.clone(),
                    path.clone(),
                    LOCAL_LEGACY_FLAG | i as u32,
                ));
            }
        }
    }
    for keys in map.values_mut() {
        keys.sort();
        keys.dedup();
    }
    map
}

fn collect_id_matches(ctx: &mut GraphCtx<'_>, sel: &GraphSelector, id: &str) -> Vec<ResolvedMatch> {
    // Persisted SYMBOL_ID postings cover graph-node `s` IDs only (never module
    // `m` IDs or legacy outline IDs). A verified non-empty hit is sufficient even
    // when other shards lack ID sections: stable IDs contain repo/path identity,
    // and `symbol_id_postings` already applies liveness, ACL and overlay rules.
    // Returning that hit avoids a fleet-wide fallback scan in mixed-version
    // views. Empty or filter-rejected partial hits still require the full index:
    // the target may be a legacy/module ID or live only in an older shard.
    let hits = ctx.set.symbol_id_postings(id);
    if !hits.is_empty() {
        let mut out = Vec::new();
        for (si, docid, node_idx) in hits {
            let Some(doc) = ctx.doc(si, docid) else {
                continue;
            };
            if doc
                .graph
                .as_ref()
                .is_none_or(|g| node_idx as usize >= g.nodes.len())
            {
                continue;
            }
            if sel.repo.as_deref().is_some_and(|r| doc.repo != r)
                || sel
                    .path
                    .as_deref()
                    .is_some_and(|p| !path_filter_matches(p, &doc.path))
            {
                continue;
            }
            let Some(sn) = doc.symbol_node(ctx.engine, node_idx) else {
                continue;
            };
            if sn.id != id {
                continue;
            }
            if sel
                .kind
                .as_deref()
                .is_some_and(|k| !kind_str_matches(k, &sn.kind))
                || !sel
                    .line
                    .is_none_or(|l| sn.start_line <= l && l <= sn.end_line)
            {
                continue;
            }
            out.push(ResolvedMatch {
                key: NodeKey {
                    repo: doc.repo.clone(),
                    path: doc.path.clone(),
                    local: node_idx,
                },
                node: sn,
            });
        }
        if !out.is_empty() {
            out.sort_by(|a, b| a.key.cmp(&b.key));
            out.dedup_by(|a, b| a.key == b.key);
            return out;
        }
    }
    collect_id_matches_full_index(ctx, sel, id)
}

fn collect_id_matches_full_index(
    ctx: &mut GraphCtx<'_>,
    sel: &GraphSelector,
    id: &str,
) -> Vec<ResolvedMatch> {
    // Engine-level reverse index built once from the live ShardSet view, never
    // shared across engines/overlays. Each hit loads just its own doc and
    // re-verifies `symbol.id == id` and liveness via `ctx.doc`.
    let idx_arc = ctx.engine.graph_id_index.clone();
    let candidates = idx_arc
        .get_or_init(|| build_graph_id_index(ctx.engine))
        .get(id)
        .cloned()
        .unwrap_or_default();

    let mut out = Vec::new();
    for (repo, path, local) in candidates {
        if sel.repo.as_deref().is_some_and(|r| repo != r)
            || sel
                .path
                .as_deref()
                .is_some_and(|p| !path_filter_matches(p, &path))
        {
            continue;
        }
        let Some(doc) = ctx.doc_at(&repo, &path) else {
            continue;
        };
        let Some(sn) = doc.symbol_node(ctx.engine, local) else {
            continue;
        };
        if sn.id != id {
            continue;
        }
        if sel
            .kind
            .as_deref()
            .is_some_and(|k| !kind_str_matches(k, &sn.kind))
            || !sel
                .line
                .is_none_or(|l| sn.start_line <= l && l <= sn.end_line)
        {
            continue;
        }
        out.push(ResolvedMatch {
            key: NodeKey { repo, path, local },
            node: sn,
        });
    }
    out
}

fn collect_compiler_matches(
    ctx: &mut GraphCtx<'_>,
    sel: &GraphSelector,
    key: &str,
) -> Vec<ResolvedMatch> {
    let mut out = Vec::new();
    for (si, docid, node_idx) in ctx.set.compiler_symbol_postings(key) {
        let Some(doc) = ctx.doc(si, docid) else {
            continue;
        };
        if doc.compiler_node_key(node_idx) != Some(key) {
            continue;
        }
        if sel.repo.as_deref().is_some_and(|r| doc.repo != r)
            || sel
                .path
                .as_deref()
                .is_some_and(|p| !path_filter_matches(p, &doc.path))
        {
            continue;
        }
        let Some(sn) = doc.symbol_node(ctx.engine, node_idx) else {
            continue;
        };
        if sel
            .kind
            .as_deref()
            .is_some_and(|k| !kind_str_matches(k, &sn.kind))
            || !sel
                .line
                .is_none_or(|l| sn.start_line <= l && l <= sn.end_line)
        {
            continue;
        }
        out.push(ResolvedMatch {
            key: NodeKey {
                repo: doc.repo.clone(),
                path: doc.path.clone(),
                local: node_idx,
            },
            node: sn,
        });
    }
    out.sort_by(|a, b| a.key.cmp(&b.key));
    out.dedup_by(|a, b| a.key == b.key);
    out
}

fn kind_str_matches(filter: &str, kind_name: &str) -> bool {
    let f = filter.trim().to_ascii_lowercase();
    if f.is_empty() || f == "any" || f == "*" {
        return true;
    }
    match kind_name {
        "fn" => matches!(f.as_str(), "fn" | "function" | "func"),
        "method" => matches!(f.as_str(), "method" | "fn" | "function"),
        other => other == f,
    }
}

fn resolve_selector_inner(
    ctx: &mut GraphCtx<'_>,
    sel: &GraphSelector,
    current: Option<&str>,
    limit: usize,
) -> SelectorOutcome {
    let limit = if limit == 0 {
        DEFAULT_CANDIDATE_LIMIT
    } else {
        limit
    };
    if let Some(id) = sel.id.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        let mut found = collect_id_matches(ctx, sel, id);
        found.sort_by(|a, b| {
            (&a.node.repo, &a.node.path, a.node.start_line, &a.node.id).cmp(&(
                &b.node.repo,
                &b.node.path,
                b.node.start_line,
                &b.node.id,
            ))
        });
        found.dedup_by(|a, b| a.key == b.key);
        return finish_matches(found, None, limit, true);
    }

    if let Some(ck) = sel.compiler.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        let mut found = collect_compiler_matches(ctx, sel, ck);
        found.sort_by(|a, b| {
            (&a.node.repo, &a.node.path, a.node.start_line, &a.node.id).cmp(&(
                &b.node.repo,
                &b.node.path,
                b.node.start_line,
                &b.node.id,
            ))
        });
        found.dedup_by(|a, b| a.key == b.key);
        return finish_matches(found, None, limit, true);
    }

    if let Some(r) = sel
        .reference
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        if let Some((repo, path)) = parse_module_source_ref(r) {
            if sel.repo.as_deref().is_none_or(|f| f == repo)
                && sel
                    .path
                    .as_deref()
                    .is_none_or(|f| path_filter_matches(f, &path))
            {
                if let Some(doc) = ctx.doc_at(&repo, &path) {
                    let sn = doc.module_symbol_node(ctx.engine);
                    let ok = sel
                        .kind
                        .as_deref()
                        .is_none_or(|k| kind_str_matches(k, "module"))
                        && sel
                            .line
                            .is_none_or(|l| sn.start_line <= l && l <= sn.end_line)
                        && sel.symbol.as_deref().is_none_or(|s| {
                            sn.name == s || qname_matches_selector(&sn.qualified_name, s)
                        });
                    if ok {
                        return finish_matches(
                            vec![ResolvedMatch {
                                key: NodeKey {
                                    repo,
                                    path,
                                    local: LOCAL_MODULE,
                                },
                                node: sn,
                            }],
                            None,
                            limit,
                            true,
                        );
                    }
                }
            }
            return SelectorOutcome::empty();
        }
        if let Some((repo, path, start, end_opt)) = parse_source_ref(r) {
            if sel.repo.as_deref().is_some_and(|f| f != repo) {
                return SelectorOutcome::empty();
            }
            if sel
                .path
                .as_deref()
                .is_some_and(|f| !path_filter_matches(f, &path))
            {
                return SelectorOutcome::empty();
            }
            if let Some(doc) = ctx.doc_at(&repo, &path) {
                let matches_in_doc = |exact_range: bool, exact_start: bool| -> Vec<ResolvedMatch> {
                    let line_pred = |sl: u32, el: u32| {
                        if exact_range {
                            sl == start && end_opt.is_none_or(|e| e == el)
                        } else if exact_start {
                            sl == start
                        } else {
                            sl <= start && start <= el
                        }
                    };
                    let mut m = if doc.has_graph {
                        doc_graph_matches(ctx.engine, &doc, |n, _, _| {
                            line_pred(n.start_line, n.end_line)
                        })
                    } else {
                        doc_legacy_matches(ctx.engine, &doc, |it, _, _| {
                            line_pred(it.start_line, it.end_line)
                        })
                    };
                    m.retain(|x| {
                        sel.kind
                            .as_deref()
                            .is_none_or(|k| kind_str_matches(k, &x.node.kind))
                            && sel.symbol.as_deref().is_none_or(|s| {
                                x.node.name == s
                                    || qname_matches_selector(&x.node.qualified_name, s)
                            })
                    });
                    m
                };
                let exact_range = matches_in_doc(true, false);
                if !exact_range.is_empty() {
                    return finish_matches(exact_range, current, limit, false);
                }
                if sel
                    .kind
                    .as_deref()
                    .is_none_or(|k| kind_str_matches(k, "module"))
                    && start == 1
                {
                    let lc = doc.line_count(ctx.engine).max(1);
                    if end_opt.is_none_or(|e| e == lc || e == 0 || e == u32::MAX) {
                        let sn = doc.module_symbol_node(ctx.engine);
                        let ok_sym = sel.symbol.as_deref().is_none_or(|s| {
                            sn.name == s || qname_matches_selector(&sn.qualified_name, s)
                        });
                        if ok_sym {
                            return finish_matches(
                                vec![ResolvedMatch {
                                    key: NodeKey {
                                        repo,
                                        path,
                                        local: LOCAL_MODULE,
                                    },
                                    node: sn,
                                }],
                                None,
                                limit,
                                true,
                            );
                        }
                    }
                }
                for (er, es) in [(false, true), (false, false)] {
                    let mut m = matches_in_doc(er, es);
                    if m.is_empty() {
                        continue;
                    }
                    if er || es {
                        return finish_matches(std::mem::take(&mut m), current, limit, false);
                    }
                    m.sort_by_key(|x| {
                        (
                            x.node.end_line.saturating_sub(x.node.start_line),
                            x.node.start_line,
                        )
                    });
                    let best_span = m[0].node.end_line.saturating_sub(m[0].node.start_line);
                    m.retain(|x| x.node.end_line.saturating_sub(x.node.start_line) == best_span);
                    return finish_matches(m, current, limit, false);
                }
            }
        }
    }

    let Some(symbol) = sel
        .symbol
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    else {
        return SelectorOutcome::empty();
    };
    let bare = symbol
        .rsplit("::")
        .next()
        .unwrap_or(symbol)
        .rsplit('.')
        .next()
        .unwrap_or(symbol);
    let has_qualifier = symbol.contains("::") || symbol.contains('.');
    let norm_sel = norm_qname(&symbol.replace('.', "::"));

    let mut found: Vec<ResolvedMatch> = Vec::new();
    let pairs: Vec<(usize, u32)> = ctx
        .set
        .symbol_postings(bare)
        .into_iter()
        .map(|(si, d, _, _, _)| (si, d))
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    for (si, docid) in pairs {
        let Some(doc) = ctx.doc(si, docid) else {
            continue;
        };
        if sel.repo.as_deref().is_some_and(|r| doc.repo != r) {
            continue;
        }
        if sel
            .path
            .as_deref()
            .is_some_and(|p| !path_filter_matches(p, &doc.path))
        {
            continue;
        }
        let line_ok = |sl: u32, el: u32| sel.line.is_none_or(|l| sl <= l && l <= el);
        if doc.has_graph {
            for m in doc_graph_matches(ctx.engine, &doc, |n, _, q| {
                n.name == bare
                    && if has_qualifier {
                        qname_matches_selector(q, symbol) || norm_qname(q) == norm_sel
                    } else {
                        true
                    }
            }) {
                if sel
                    .kind
                    .as_deref()
                    .is_none_or(|k| kind_str_matches(k, &m.node.kind))
                    && line_ok(m.node.start_line, m.node.end_line)
                {
                    found.push(m);
                }
            }
        } else {
            for m in doc_legacy_matches(ctx.engine, &doc, |it, _, q| {
                it.name == bare
                    && if has_qualifier {
                        qname_matches_selector(q, symbol) || norm_qname(q) == norm_sel
                    } else {
                        true
                    }
            }) {
                if sel
                    .kind
                    .as_deref()
                    .is_none_or(|k| kind_str_matches(k, &m.node.kind))
                    && line_ok(m.node.start_line, m.node.end_line)
                {
                    found.push(m);
                }
            }
        }
    }
    finish_matches(found, current, limit, false)
}

fn finish_matches(
    mut found: Vec<ResolvedMatch>,
    current: Option<&str>,
    limit: usize,
    exact_selector: bool,
) -> SelectorOutcome {
    found.sort_by(|a, b| {
        let a_cur = current.is_some_and(|c| a.node.repo == c);
        let b_cur = current.is_some_and(|c| b.node.repo == c);
        (
            !a_cur,
            &a.node.repo,
            &a.node.path,
            a.node.start_line,
            a.node.col,
            &a.node.qualified_name,
            &a.node.id,
        )
            .cmp(&(
                !b_cur,
                &b.node.repo,
                &b.node.path,
                b.node.start_line,
                b.node.col,
                &b.node.qualified_name,
                &b.node.id,
            ))
    });
    found.dedup_by(|a, b| a.key == b.key);
    if found.is_empty() {
        return SelectorOutcome::empty();
    }

    if !exact_selector {
        if let Some(cur) = current {
            let in_cur: Vec<ResolvedMatch> = found
                .iter()
                .filter(|m| m.node.repo == cur)
                .cloned()
                .collect();
            if !in_cur.is_empty() {
                found = in_cur;
            }
        }
    }

    let total = found.len();
    if total == 1 {
        let m = found.pop().unwrap();
        let graph_backed = m.node.graph_backed;
        return SelectorOutcome {
            graph_backed,
            fallback_used: !graph_backed,
            symbol: Some(m.node.clone()),
            key: Some(m.key),
            candidates: vec![m.node],
            ambiguous: false,
            total: 1,
        };
    }
    let graph_backed = found.iter().all(|m| m.node.graph_backed);
    let fallback_used = found.iter().any(|m| !m.node.graph_backed);
    let cands: Vec<SymbolNode> = found.into_iter().take(limit).map(|m| m.node).collect();
    SelectorOutcome {
        symbol: None,
        key: None,
        graph_backed,
        fallback_used,
        ambiguous: true,
        total,
        candidates: cands,
    }
}

// ---------------------------------------------------------------------------
// Module and import resolution
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct NodeInfo {
    name: String,
    kind: SymbolKind,
    container: String,
    param_count: u32,
}

fn doc_node_info(doc: &DocData, local: u32) -> Option<NodeInfo> {
    if local == LOCAL_MODULE {
        return None;
    }
    if local & LOCAL_LEGACY_FLAG != 0 {
        let i = (local & LOCAL_LEGACY_MASK) as usize;
        let it = doc.outline.get(i)?;
        let qname = doc
            .legacy_qnames
            .get(i)
            .cloned()
            .unwrap_or_else(|| it.name.clone());
        let container = qname
            .rsplit_once("::")
            .map(|(p, _)| clean_container_name(p))
            .unwrap_or_default();
        return Some(NodeInfo {
            name: it.name.clone(),
            kind: it.kind,
            container,
            param_count: doc.legacy_params.get(i).copied().unwrap_or(0),
        });
    }
    let g = doc.graph.as_ref()?;
    let n = g.nodes.get(local as usize)?;
    Some(NodeInfo {
        name: n.name.clone(),
        kind: n.kind,
        container: doc
            .containers
            .get(local as usize)
            .cloned()
            .unwrap_or_default(),
        param_count: n.param_count,
    })
}

fn iter_doc_locals(doc: &DocData) -> Vec<u32> {
    if let Some(g) = &doc.graph {
        (0..g.nodes.len() as u32).collect()
    } else {
        (0..doc.outline.len() as u32)
            .map(|i| LOCAL_LEGACY_FLAG | i)
            .collect()
    }
}

fn doc_local_key(doc: &DocData, local: u32) -> NodeKey {
    NodeKey {
        repo: doc.repo.clone(),
        path: doc.path.clone(),
        local,
    }
}

fn is_external_root(root: &str) -> bool {
    matches!(
        root,
        "std"
            | "core"
            | "alloc"
            | "tokio"
            | "serde"
            | "serde_json"
            | "rand"
            | "clap"
            | "tracing"
            | "log"
            | "regex"
            | "async_trait"
            | "anyhow"
            | "thiserror"
            | "react"
            | "react-dom"
            | "react_dom"
            | "lodash"
            | "express"
            | "axios"
            | "vue"
            | "next"
            | "os"
            | "sys"
            | "pathlib"
            | "collections"
            | "typing"
            | "json"
            | "math"
            | "subprocess"
            | "threading"
            | "itertools"
            | "functools"
            | "re"
            | "io"
            | "fmt"
            | "strings"
            | "bytes"
            | "context"
            | "sync"
            | "net"
            | "time"
            | "strconv"
            | "errors"
            | "sort"
            | "unicode"
            | "java"
            | "javax"
            | "sun"
            | "org.springframework"
            | "com.google"
            | "cstdio"
            | "iostream"
            | "vector"
            | "string"
            | "cstring"
            | "algorithm"
            | "memory"
            | "utility"
    )
}

fn split_root_and_rest<'s>(spec: &'s str, seps: &[char]) -> (&'s str, &'s str) {
    let s = spec.trim_start_matches("::");
    match s.find(|c| seps.contains(&c)) {
        Some(i) => {
            let root = &s[..i];
            let rest = s[i..].trim_start_matches(|c| seps.contains(&c));
            (root, rest)
        }
        None => (s, ""),
    }
}

fn clean_spec(raw: &str) -> String {
    let s = raw.trim().trim_matches(['"', '\'', '`', '<', '>']).trim();
    s.replace('\\', "/")
}

fn rust_module_dir(path: &str) -> String {
    let dir = path.rsplit_once('/').map(|(d, _)| d).unwrap_or("");
    let file = path.rsplit('/').next().unwrap_or(path);
    let stem = file.strip_suffix(".rs").unwrap_or(file);
    if matches!(stem, "mod" | "lib" | "main") {
        dir.to_string()
    } else if dir.is_empty() {
        stem.to_string()
    } else {
        format!("{dir}/{stem}")
    }
}

fn join_rel(base: &str, rel: &str) -> String {
    normalize_path(&format!("{base}/{rel}"))
}

fn rel_candidates(lang: Lang, importer_path: &str, spec: &str, imported_name: &str) -> Vec<String> {
    let dir = importer_path.rsplit_once('/').map(|(d, _)| d).unwrap_or("");
    let s = clean_spec(spec);
    let mut out: Vec<String> = Vec::new();
    let mut push = |v: String| {
        let v = strip_code_ext(v.trim_end_matches('/'));
        if !v.is_empty() && !out.contains(&v) {
            out.push(v);
        }
    };

    match lang {
        Lang::Rust => {
            if let Some(rest) = s.strip_prefix("crate::") {
                push(format!("src/{}", rest.replace("::", "/")));
                push(rest.replace("::", "/"));
            } else if s == "crate" {
                push("src/lib".into());
                push("src".into());
            } else if let Some(rest) = s.strip_prefix("self::") {
                push(join_rel(
                    &rust_module_dir(importer_path),
                    &rest.replace("::", "/"),
                ));
            } else if s.starts_with("super::") || s == "super" {
                let mut base = rust_module_dir(importer_path);
                let mut rest = s.as_str();
                while let Some(r) = rest.strip_prefix("super::") {
                    base = base
                        .rsplit_once('/')
                        .map(|(d, _)| d)
                        .unwrap_or("")
                        .to_string();
                    rest = r;
                }
                if rest == "super" {
                    base = base
                        .rsplit_once('/')
                        .map(|(d, _)| d)
                        .unwrap_or("")
                        .to_string();
                    rest = "";
                }
                if rest.is_empty() {
                    push(base.clone());
                } else {
                    push(join_rel(&base, &rest.replace("::", "/")));
                }
            } else if s.starts_with("::") {
                let rest = s.trim_start_matches("::");
                push(format!("src/{}", rest.replace("::", "/")));
                push(rest.replace("::", "/"));
            } else {
                let rel = s.replace("::", "/");
                let md = rust_module_dir(importer_path);
                push(join_rel(&md, &rel));
                push(format!("src/{rel}"));
                push(rel.clone());
            }
        }
        Lang::Python => {
            let dots = s.chars().take_while(|&c| c == '.').count();
            if dots > 0 {
                let mut base = dir.to_string();
                for _ in 1..dots {
                    base = base
                        .rsplit_once('/')
                        .map(|(d, _)| d)
                        .unwrap_or("")
                        .to_string();
                }
                let rem = s[dots..].trim_matches('.');
                let sub = if rem.is_empty() {
                    imported_name.replace('.', "/")
                } else {
                    rem.replace('.', "/")
                };
                if sub.is_empty() {
                    push(base.clone());
                    if !imported_name.is_empty() {
                        push(join_rel(&base, imported_name));
                    }
                } else {
                    push(join_rel(&base, &sub));
                }
            } else {
                let rel = s.replace('.', "/");
                push(rel.clone());
                if !imported_name.is_empty() && !imported_name.contains('.') {
                    push(format!("{rel}/{}", imported_name));
                }
            }
        }
        Lang::Go => {
            let rel = s.replace('\\', "/");
            push(rel.clone());
            if let Some(rest) = rel.strip_prefix("./") {
                push(join_rel(dir, rest));
            }
        }
        Lang::TsJs => {
            if s.starts_with("./") || s.starts_with("../") {
                push(join_rel(dir, &s));
            } else {
                let stripped = s
                    .strip_prefix("@/")
                    .or_else(|| s.strip_prefix("~/"))
                    .unwrap_or(&s);
                push(stripped.to_string());
                push(format!("src/{stripped}"));
                push(rel_or_slash(stripped));
            }
        }
        _ => {
            // Java, C/C++ and fallback
            if s.contains("::") {
                push(s.replace("::", "/"));
            } else if s.starts_with('.') || s.contains('/') {
                push(join_rel(dir, &s));
                push(s.clone());
            } else if s.contains('.') && lang == Lang::Java {
                push(s.replace('.', "/"));
            } else {
                push(s.clone());
            }
        }
    }
    out
}

fn rel_or_slash(s: &str) -> String {
    s.replace('.', "/")
}

fn strip_mod_alias_ref<'s>(stem: &'s str, lang: Lang) -> &'s str {
    if lang == Lang::Python {
        if let Some(p) = stem.strip_suffix("/__init__") {
            return p;
        }
    }
    if lang == Lang::TsJs {
        for suf in ["/index", "/lib"] {
            if let Some(p) = stem.strip_suffix(suf) {
                return p;
            }
        }
    }
    if lang == Lang::Rust {
        if let Some(p) = stem.strip_suffix("/mod") {
            return p;
        }
    }
    stem
}

fn strip_mod_alias(stem: &str, lang: Lang) -> String {
    strip_mod_alias_ref(stem, lang).to_string()
}

/// `suf` must be `format!("/{rel}")`, precomputed by the caller so matching
/// runs without per-candidate string allocations.
/// Returns 0 = no match, 1 = exact file stem, 2 = package/index/mod stem, 3 = path suffix.
fn module_matches_pre(rel: &str, suf: &str, path_stem: &str, lang: Lang, cross_repo: bool) -> u8 {
    let stem = path_stem;
    let stem_alias = strip_mod_alias_ref(stem, lang);
    if !rel.is_empty() && stem == rel {
        return 1;
    }
    if !rel.is_empty() && stem_alias == rel {
        return 2;
    }
    if rel.contains('/') || !cross_repo {
        if stem.ends_with(suf) || stem_alias.ends_with(suf) {
            return 3;
        }
    }
    0
}

impl<'a> GraphCtx<'a> {
    fn module_docs_cached(
        &mut self,
        repo: &str,
        importer_path: &str,
        lang: Lang,
        spec: &str,
        imported_name: &str,
        allow_cross: bool,
    ) -> Arc<Vec<IndexedPath>> {
        // Result depends on `importer_path` only via `rel_candidates`, which
        // uses `rust_module_dir` for Rust and the parent directory otherwise.
        let key: ModuleCacheKey = (
            repo.to_string(),
            lang,
            module_importer_key(lang, importer_path),
            spec.to_string(),
            imported_name.to_string(),
            allow_cross,
        );
        if let Some(c) = self.module_cache.get(&key) {
            return Arc::clone(c);
        }
        if let Some(c) = self.engine.graph_caches.module_get(&key) {
            self.module_cache.insert(key, Arc::clone(&c));
            return c;
        }
        let chosen = Arc::new(self.resolve_module_uncached(
            repo,
            importer_path,
            lang,
            spec,
            imported_name,
            allow_cross,
        ));
        self.engine
            .graph_caches
            .module_put(key.clone(), Arc::clone(&chosen));
        self.module_cache.insert(key, Arc::clone(&chosen));
        chosen
    }

    fn resolve_module_uncached(
        &mut self,
        repo: &str,
        importer_path: &str,
        lang: Lang,
        spec: &str,
        imported_name: &str,
        allow_cross: bool,
    ) -> Vec<IndexedPath> {
        let s = clean_spec(spec);
        let root_probe = s.trim_start_matches(['.', ':', '/', ' ']);
        let (root, _) = split_root_and_rest(root_probe, &[':', '.', '/']);
        let explicit_local = s.starts_with('.')
            || s.starts_with("crate::")
            || s.starts_with("self::")
            || s.starts_with("super::");
        if !explicit_local && is_external_root(root) {
            return Vec::new();
        }

        let pi_arc = self.path_index_arc();
        let pi: &PathIndex = &pi_arc;
        let mut rels = rel_candidates(lang, importer_path, &s, imported_name);
        let repo_idxs = pi.repo_indices(repo);
        if lang == Lang::Rust {
            let (first, rest) = s.split_once("::").unwrap_or((s.as_str(), ""));
            if !matches!(first, "crate" | "self" | "super") && !first.is_empty() && !rest.is_empty()
            {
                // External crate name `other::mod` maps to workspace/repo crate `other`'s module root.
                let cross_rels = rel_candidates(lang, importer_path, &format!("crate::{rest}"), "");
                if allow_cross && first != repo {
                    let other_idxs = pi.repo_indices(first);
                    if !other_idxs.is_empty() {
                        let mut extra_scored: Vec<(u8, usize, u32)> = Vec::new();
                        for (ri, rel) in cross_rels.iter().enumerate() {
                            let suf = format!("/{rel}");
                            for &i in other_idxs {
                                let t = module_matches_pre(
                                    rel,
                                    &suf,
                                    &pi.all[i as usize].stem,
                                    lang,
                                    false,
                                );
                                if t > 0 {
                                    extra_scored.push((t, ri, i));
                                }
                            }
                        }
                        if !extra_scored.is_empty() {
                            let best_tier = extra_scored.iter().map(|x| x.0).min().unwrap_or(9);
                            let best_rel = extra_scored
                                .iter()
                                .filter(|x| x.0 == best_tier)
                                .map(|x| x.1)
                                .min()
                                .unwrap_or(0);
                            let mut chosen_cross: Vec<IndexedPath> = extra_scored
                                .into_iter()
                                .filter(|x| x.0 == best_tier && x.1 == best_rel)
                                .map(|x| pi.all[x.2 as usize].clone())
                                .collect();
                            chosen_cross.sort_by(|a, b| a.path.cmp(&b.path));
                            chosen_cross.dedup_by(|a, b| a.path == b.path);
                            return chosen_cross;
                        }
                    }
                }
                // Also support workspace sub-crates under crates/<name>/src/ or <name>/src/ in same repo.
                for r in &cross_rels {
                    let r1 = r.strip_prefix("src/").unwrap_or(r);
                    rels.push(format!("crates/{first}/src/{r1}"));
                    rels.push(format!("{first}/src/{r1}"));
                }
            }
        }

        // Tiered lookup by `(tier, min_rel_idx)` over index lists into `all`
        // (already sorted by `(repo, path)` and deduplicated).
        let mut chosen_idx: Vec<u32> = Vec::new();
        if lang == Lang::Go {
            for rel in &rels {
                if let Some(idxs) = pi.dir_indices(repo, rel).filter(|s| !s.is_empty()) {
                    chosen_idx = idxs.to_vec();
                    break;
                }
            }
            if chosen_idx.is_empty() {
                for rel in &rels {
                    let suf = format!("/{rel}");
                    let hits: Vec<u32> = repo_idxs
                        .iter()
                        .copied()
                        .filter(|&i| {
                            let path = &pi.all[i as usize].path;
                            let dir = path.rsplit_once('/').map(|(d, _)| d).unwrap_or("");
                            dir.ends_with(&suf)
                        })
                        .collect();
                    if !hits.is_empty() {
                        chosen_idx = hits;
                        break;
                    }
                }
            }
            if !chosen_idx.is_empty() {
                let dirs: BTreeSet<&str> = chosen_idx
                    .iter()
                    .map(|&i| {
                        let path = pi.all[i as usize].path.as_str();
                        path.rsplit_once('/').map(|(d, _)| d).unwrap_or("")
                    })
                    .collect();
                chosen_idx = repo_idxs
                    .iter()
                    .copied()
                    .filter(|&i| {
                        let path = pi.all[i as usize].path.as_str();
                        let d = path.rsplit_once('/').map(|(d, _)| d).unwrap_or("");
                        dirs.contains(d)
                    })
                    .collect();
            }
        } else {
            for rel in &rels {
                if let Some(idxs) = pi.stem_indices(repo, rel).filter(|s| !s.is_empty()) {
                    chosen_idx = idxs.to_vec();
                    break;
                }
            }
            if chosen_idx.is_empty() {
                for rel in &rels {
                    if let Some(idxs) = pi.alias_indices(lang, repo, rel).filter(|s| !s.is_empty()) {
                        chosen_idx = idxs.to_vec();
                        break;
                    }
                }
            }
            if chosen_idx.is_empty() {
                for rel in &rels {
                    let suf = format!("/{rel}");
                    let hits: Vec<u32> = repo_idxs
                        .iter()
                        .copied()
                        .filter(|&i| {
                            module_matches_pre(
                                rel,
                                &suf,
                                &pi.all[i as usize].stem,
                                lang,
                                false,
                            ) == 3
                        })
                        .collect();
                    if !hits.is_empty() {
                        chosen_idx = hits;
                        break;
                    }
                }
            }
        }

        // Dropping a trailing item segment (e.g. `foo::Bar` -> module `foo`) if nothing matched.
        if chosen_idx.is_empty() {
            'drop: for drop_n in 1..=2usize {
                let mut cur = s.clone();
                for _ in 0..drop_n {
                    let pos = cur
                        .rfind("::")
                        .or_else(|| cur.rfind('.'))
                        .or_else(|| cur.rfind('/'));
                    match pos {
                        Some(i) => cur = cur[..i].to_string(),
                        None => {
                            cur.clear();
                            break;
                        }
                    }
                }
                if cur.is_empty() {
                    break;
                }
                let drop_rels = rel_candidates(lang, importer_path, &cur, "");
                for rel in &drop_rels {
                    let suf = format!("/{rel}");
                    let mut best: Option<u8> = None;
                    let mut hits: Vec<u32> = Vec::new();
                    for &i in repo_idxs {
                        let t = module_matches_pre(rel, &suf, &pi.all[i as usize].stem, lang, false);
                        if t > 0 && best.is_none_or(|b| t < b) {
                            best = Some(t);
                            hits.clear();
                            hits.push(i);
                        } else if t > 0 && best == Some(t) {
                            hits.push(i);
                        }
                    }
                    if !hits.is_empty() {
                        chosen_idx = hits;
                        break 'drop;
                    }
                }
            }
        }

        if chosen_idx.is_empty() && allow_cross {
            for rel in &rels {
                if rel.matches('/').count() < 1 {
                    continue;
                }
                let suf = format!("/{rel}");
                let mut best: Option<u8> = None;
                let mut hits: Vec<u32> = Vec::new();
                for (i, p) in pi.all.iter().enumerate() {
                    if p.repo == repo {
                        continue;
                    }
                    let t = module_matches_pre(rel, &suf, &p.stem, lang, true);
                    if t > 0 && best.is_none_or(|b| t < b) {
                        best = Some(t);
                        hits.clear();
                        hits.push(i as u32);
                    } else if t > 0 && best == Some(t) {
                        hits.push(i as u32);
                    }
                }
                if !hits.is_empty() {
                    chosen_idx = hits;
                    break;
                }
            }
        }

        chosen_idx
            .into_iter()
            .map(|i| pi.all[i as usize].clone())
            .collect()
    }
}

// ---------------------------------------------------------------------------
// Reference target resolution
// ---------------------------------------------------------------------------

fn repo_allowed(repo: &str, allowed: &Option<HashSet<String>>) -> bool {
    allowed.as_ref().is_none_or(|s| s.contains(repo))
}

fn find_in_docs(
    doc: &DocData,
    name: &str,
    ref_kind: RefKind,
    ref_flags: u32,
    arg_count: Option<u32>,
    container_hint: Option<&str>,
) -> Vec<NodeKey> {
    let mut out: Vec<(NodeKey, String, u32)> = Vec::new();
    for local in iter_doc_locals(doc) {
        let Some(info) = doc_node_info(doc, local) else {
            continue;
        };
        if info.name != name || !kind_compatible(ref_kind, info.kind, ref_flags) {
            continue;
        }
        out.push((doc_local_key(doc, local), info.container, info.param_count));
    }
    if let Some(ac) = arg_count {
        if ref_kind == RefKind::Call {
            let narrowed: Vec<_> = out.iter().filter(|(_, _, pc)| *pc == ac).cloned().collect();
            if !narrowed.is_empty() {
                out = narrowed;
            }
        }
    }
    if let Some(h) = container_hint.filter(|s| !s.is_empty()) {
        let exact: Vec<_> = out.iter().filter(|(_, c, _)| c == h).cloned().collect();
        if !exact.is_empty() {
            out = exact;
        }
    }
    let mut keys: Vec<NodeKey> = out.into_iter().map(|(k, _, _)| k).collect();
    keys.sort();
    keys.dedup();
    keys
}

fn concrete_import_name(s: &str) -> Option<&str> {
    if s.is_empty() || s == "*" || s == "default" {
        None
    } else {
        Some(s)
    }
}

fn join_module_spec(base: &str, tail: &str, lang: Lang) -> String {
    if tail.is_empty() {
        return base.to_string();
    }
    if lang == Lang::Python || lang == Lang::Java {
        format!("{}.{}", base.trim_end_matches('.'), tail.replace("::", "."))
    } else if lang == Lang::Rust {
        format!(
            "{}::{}",
            base.trim_end_matches(':'),
            tail.replace('/', "::")
        )
    } else {
        format!("{}/{}", base.trim_end_matches('/'), tail.replace("::", "/"))
    }
}

fn qual_root_and_tail(qualifier: &str) -> (String, String) {
    let q = qualifier.trim();
    for sep in ["::", "."] {
        if let Some(i) = q.find(sep) {
            return (q[..i].to_string(), q[i + sep.len()..].to_string());
        }
    }
    (q.to_string(), String::new())
}

fn last_qual_segment(qualifier: &str) -> String {
    let q = qualifier.rsplit("::").next().unwrap_or(qualifier);
    let q = q.rsplit('.').next().unwrap_or(q);
    clean_container_name(q.trim().trim_start_matches(['&', '*', ' ']).trim())
}

impl<'a> GraphCtx<'a> {
    #[allow(clippy::too_many_arguments)]
    fn find_in_module(
        &mut self,
        source_doc: &DocData,
        spec: &str,
        path_imported_name: &str,
        target_names: &[String],
        ref_kind: RefKind,
        ref_flags: u32,
        arg_count: Option<u32>,
        container_hint: Option<&str>,
        allowed: &Option<HashSet<String>>,
        allow_cross: bool,
        depth: usize,
        visited: &mut HashSet<(usize, u32)>,
    ) -> Vec<NodeKey> {
        let mods = self.module_docs_cached(
            &source_doc.repo,
            &source_doc.path,
            source_doc.lang,
            spec,
            path_imported_name,
            allow_cross,
        );
        let mut docs: Vec<Arc<DocData>> = Vec::new();
        for m in mods.iter() {
            if !repo_allowed(&m.repo, allowed) {
                continue;
            }
            if let Some(d) = self.doc(m.si, m.docid) {
                docs.push(d);
            }
        }
        for name in target_names {
            let mut out: Vec<NodeKey> = Vec::new();
            for d in &docs {
                out.extend(find_in_docs(
                    d,
                    name,
                    ref_kind,
                    ref_flags,
                    arg_count,
                    container_hint,
                ));
            }
            out.sort();
            out.dedup();
            if !out.is_empty() {
                return out;
            }
        }

        if depth >= MAX_REEXPORT_DEPTH {
            return Vec::new();
        }
        let mut out: Vec<NodeKey> = Vec::new();
        for d in &docs {
            if !visited.insert((d.si, d.docid)) {
                continue;
            }
            let Some(g) = &d.graph else { continue };
            let barrel = {
                let f = d.path.rsplit('/').next().unwrap_or(&d.path);
                matches!(
                    f,
                    "__init__.py"
                        | "__init__.pyi"
                        | "mod.rs"
                        | "index.ts"
                        | "index.js"
                        | "index.tsx"
                        | "index.jsx"
                        | "index.mjs"
                )
            };
            for imp in &g.imports {
                let is_wild = imp.imported_name == "*" || imp.flags & IMPORT_FLAG_WILDCARD != 0;
                let is_reexp = imp.flags & IMPORT_FLAG_REEXPORT != 0 || barrel;
                if !is_reexp && !is_wild {
                    continue;
                }
                if imp.flags & indexio_types::IMPORT_FLAG_SIDE_EFFECT != 0 {
                    continue;
                }
                if is_wild {
                    let sub = self.find_in_module(
                        d,
                        &imp.module,
                        "",
                        target_names,
                        ref_kind,
                        ref_flags,
                        arg_count,
                        container_hint,
                        allowed,
                        allow_cross,
                        depth + 1,
                        visited,
                    );
                    out.extend(sub);
                } else {
                    let binds_target = target_names
                        .iter()
                        .any(|n| n == &imp.local_alias || n == &imp.imported_name);
                    if !binds_target {
                        continue;
                    }
                    let orig = concrete_import_name(&imp.imported_name)
                        .unwrap_or(&imp.local_alias)
                        .to_string();
                    let chase_names = if orig.is_empty() {
                        target_names.to_vec()
                    } else {
                        vec![orig]
                    };
                    let sub = self.find_in_module(
                        d,
                        &imp.module,
                        &imp.imported_name,
                        &chase_names,
                        ref_kind,
                        ref_flags,
                        arg_count,
                        container_hint,
                        allowed,
                        allow_cross,
                        depth + 1,
                        visited,
                    );
                    out.extend(sub);
                }
            }
        }
        out.sort();
        out.dedup();
        out
    }

    fn parse_type_expr(rest: &str) -> Option<String> {
        let t = rest
            .trim_start()
            .trim_start_matches('&')
            .trim_start()
            .trim_start_matches("mut ")
            .trim_start();
        let t = t.trim_start_matches('*').trim_start();
        let end = t
            .find(|c: char| !(c.is_alphanumeric() || c == '_' || c == ':'))
            .unwrap_or(t.len());
        let mut ident = &t[..end];
        if let Some(stripped) = ident.strip_suffix("::new") {
            ident = stripped;
        }
        let last = ident.rsplit("::").next().unwrap_or(ident);
        let clean = clean_container_name(last);
        if clean.is_empty()
            || matches!(
                clean.as_str(),
                "let" | "mut" | "const" | "return" | "Some" | "Ok" | "self"
            )
        {
            None
        } else {
            Some(clean)
        }
    }

    fn infer_var_type(
        &self,
        doc: &DocData,
        from_local: Option<u32>,
        ref_line: u32,
        var: &str,
    ) -> Option<String> {
        if var.is_empty() {
            return None;
        }
        let content = self.engine.cached_content(doc.si, doc.docid)?;
        let text = String::from_utf8_lossy(&content);
        let lines: Vec<&str> = text.lines().collect();
        let start_line = from_local
            .and_then(|l| doc.graph.as_ref()?.nodes.get(l as usize))
            .map(|n| n.start_line)
            .unwrap_or(ref_line.saturating_sub(120));
        let from = start_line.max(ref_line.saturating_sub(120)).max(1);
        let to = ref_line.min(lines.len() as u32);
        let mut scan_lines: Vec<(u32, &str)> = Vec::new();
        if let Some(l) = from_local.and_then(|l| doc.graph.as_ref()?.nodes.get(l as usize)) {
            let idx = l.start_line.saturating_sub(1) as usize;
            if let Some(sig) = lines.get(idx) {
                scan_lines.push((l.start_line, sig));
            }
        }
        for ln in (from..=to).rev() {
            if let Some(raw) = lines.get(ln.saturating_sub(1) as usize) {
                scan_lines.push((ln, raw));
            }
        }
        for (_, raw) in scan_lines {
            let bytes = raw.as_bytes();
            let vb = var.as_bytes();
            let mut pos = 0usize;
            while pos + vb.len() <= bytes.len() {
                let Some(rel) = raw[pos..].find(var) else {
                    break;
                };
                let i = pos + rel;
                pos = i + vb.len().max(1);
                let prev_ok =
                    i == 0 || !(bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'_');
                let next_i = i + vb.len();
                let next_ok = next_i >= bytes.len()
                    || !(bytes[next_i].is_ascii_alphanumeric() || bytes[next_i] == b'_');
                if !prev_ok || !next_ok {
                    continue;
                }
                let after = raw[next_i..].trim_start();
                // `let x: Type`, `x: Type`, `x: &mut Type`
                if let Some(rest) = after.strip_prefix(':') {
                    if rest.starts_with(':') {
                        continue;
                    }
                    if let Some(after_eq) = rest.strip_prefix('=') {
                        if let Some(t) = Self::parse_type_expr(after_eq) {
                            return Some(t);
                        }
                    }
                    let t_str = rest
                        .trim_start()
                        .trim_start_matches(['&', ' '])
                        .trim_start_matches("mut ");
                    let ident: String = t_str
                        .trim_start_matches('*')
                        .chars()
                        .skip_while(|c| c.is_whitespace())
                        .take_while(|c| c.is_alphanumeric() || *c == '_' || *c == ':' || *c == '<')
                        .collect();
                    if !ident.is_empty() {
                        let last = ident.split("::").last().unwrap_or(&ident);
                        let clean = clean_container_name(last);
                        if !clean.is_empty() && clean != var {
                            return Some(clean);
                        }
                    }
                }
                // `x = Type::new()`, `x = Type(...)`, `x := Type{...}`, `x = Type`
                if let Some(rest) = after.strip_prefix(":=").or_else(|| after.strip_prefix('=')) {
                    if let Some(t) = Self::parse_type_expr(rest) {
                        return Some(t);
                    }
                }
            }
        }
        None
    }

    #[allow(clippy::too_many_arguments)]
    fn resolve_ref(
        &mut self,
        doc: &DocData,
        ref_cache_key: u32,
        r: &GraphRef,
        allowed: &Option<HashSet<String>>,
        allow_cross: bool,
        include_heuristic: bool,
        scope_key: &str,
    ) -> Arc<Vec<(NodeKey, String, f32)>> {
        let ck: RefCacheKey = (
            doc.repo.clone(),
            doc.path.clone(),
            ref_cache_key,
            include_heuristic,
            allow_cross,
            scope_key.to_string(),
            allowed_cache_key(allowed),
        );
        if let Some(hit) = self.ref_cache.get(&ck) {
            return Arc::clone(hit);
        }
        if let Some(hit) = self.engine.graph_caches.ref_get(&ck) {
            self.ref_cache.insert(ck, Arc::clone(&hit));
            return hit;
        }
        let out = Arc::new(self.resolve_ref_uncached(
            doc,
            ref_cache_key,
            r,
            allowed,
            allow_cross,
            include_heuristic,
        ));
        self.engine
            .graph_caches
            .ref_put(ck.clone(), Arc::clone(&out));
        self.ref_cache.insert(ck, Arc::clone(&out));
        out
    }

    fn resolve_ref_uncached(
        &mut self,
        doc: &DocData,
        ref_idx: u32,
        r: &GraphRef,
        allowed: &Option<HashSet<String>>,
        allow_cross: bool,
        include_heuristic: bool,
    ) -> Vec<(NodeKey, String, f32)> {
        // 0. Exact compiler identity. A non-empty compiler ref key is
        // authoritative: query exact compiler node postings (already
        // live/ACL/overlay filtered by ShardSet, rechecked by `self.doc`),
        // re-verify `node_keys[node_idx] == key` and graph bounds, and apply
        // allowed target repos. When no verified target survives (external
        // dependency, ACL-hidden, unaligned target doc), return the empty
        // result — NEVER fall through to same-name/import heuristics.
        let ckey = doc.compiler_ref_key(ref_idx);
        if !ckey.is_empty() {
            let mut out: Vec<(NodeKey, String, f32)> = Vec::new();
            for (si, docid, node_idx) in self.set.compiler_symbol_postings(ckey) {
                let Some(td) = self.doc(si, docid) else {
                    continue;
                };
                if !repo_allowed(&td.repo, allowed) {
                    continue;
                }
                if td.compiler_node_key(node_idx) != Some(ckey) {
                    continue;
                }
                out.push((td.graph_node_key(node_idx), "compiler".to_string(), 1.0));
            }
            out.sort_by(|a, b| a.0.cmp(&b.0));
            out.dedup_by(|a, b| a.0 == b.0);
            return out;
        }

        let arg_opt = (r.kind == RefKind::Call).then_some(r.arg_count);
        let g = doc.graph.as_ref();

        // 1. Same-file target supplied by extraction.
        if let Some(gl) = g {
            if let Some(t) = r.target_local {
                if let Some(n) = gl.nodes.get(t as usize) {
                    if kind_compatible(r.kind, n.kind, r.flags) {
                        let key = doc.graph_node_key(t);
                        return vec![(key, "local".to_string(), 1.0)];
                    }
                }
            }
            // Unqualified same-file unique candidate.
            if r.qualifier.is_empty() && r.import_alias.is_none() {
                let mut cands = find_in_docs(doc, &r.name, r.kind, r.flags, arg_opt, None);
                cands.retain(|k| k.local < LOCAL_LEGACY_FLAG);
                if cands.len() == 1 {
                    return vec![(cands.pop().unwrap(), "local".to_string(), 0.95)];
                }
            }
        }

        // 2. Import binding (explicit `import_alias`, else local_alias match on qualifier/name).
        let mut imp_idx = r
            .import_alias
            .map(|i| i as usize)
            .filter(|&i| g.is_some_and(|g| i < g.imports.len()));
        if imp_idx.is_none() {
            if let Some(gl) = g {
                let (qroot, _) = qual_root_and_tail(&r.qualifier);
                imp_idx = gl.imports.iter().position(|imp| {
                    !imp.local_alias.is_empty()
                        && if r.qualifier.is_empty() {
                            imp.local_alias == r.name
                                && (imp.imported_name == imp.local_alias
                                    || concrete_import_name(&imp.imported_name).is_some())
                        } else {
                            imp.local_alias == qroot
                        }
                });
            }
        }
        if let (Some(ii), Some(gl)) = (imp_idx, g) {
            let imp = &gl.imports[ii];
            if imp.flags & indexio_types::IMPORT_FLAG_SIDE_EFFECT == 0 {
                let (qroot, qtail) = qual_root_and_tail(&r.qualifier);
                let via_root = !r.qualifier.is_empty()
                    && qroot == imp.local_alias
                    && !imp.local_alias.is_empty();
                let (spec, target_names, path_name, container_hint) = if via_root {
                    if !qtail.is_empty() {
                        let spec = join_module_spec(&imp.module, &qtail, doc.lang);
                        let hint_seg = qtail
                            .rsplit("::")
                            .next()
                            .unwrap_or("")
                            .rsplit('.')
                            .next()
                            .unwrap_or("")
                            .to_string();
                        let hint = hint_seg
                            .chars()
                            .next()
                            .filter(|c| c.is_uppercase())
                            .map(|_| hint_seg);
                        (spec, vec![r.name.clone()], imp.imported_name.clone(), hint)
                    } else if let Some(imp_name) =
                        concrete_import_name(&imp.imported_name).filter(|n| *n != r.name)
                    {
                        if imp_name.chars().next().is_some_and(char::is_uppercase) {
                            // Type import used in a static/associated call: `use m::Bar as B; B::new()`.
                            (
                                imp.module.clone(),
                                vec![r.name.clone()],
                                imp.imported_name.clone(),
                                Some(imp_name.to_string()),
                            )
                        } else {
                            // Submodule alias: `use m::sub as s; s::f()` -> module `m::sub`, symbol `f`.
                            let spec = join_module_spec(&imp.module, imp_name, doc.lang);
                            (spec, vec![r.name.clone()], String::new(), None)
                        }
                    } else {
                        (
                            imp.module.clone(),
                            vec![r.name.clone()],
                            imp.imported_name.clone(),
                            None,
                        )
                    }
                } else {
                    let tname = concrete_import_name(&imp.imported_name)
                        .map(str::to_string)
                        .unwrap_or_else(|| r.name.clone());
                    let names = if imp.imported_name == "default" {
                        vec![r.name.clone(), imp.local_alias.clone()]
                    } else {
                        vec![tname]
                    };
                    (imp.module.clone(), names, imp.imported_name.clone(), None)
                };
                let mut visited = HashSet::new();
                let found = self.find_in_module(
                    doc,
                    &spec,
                    &path_name,
                    &target_names,
                    r.kind,
                    r.flags,
                    arg_opt,
                    container_hint.as_deref(),
                    allowed,
                    allow_cross,
                    0,
                    &mut visited,
                );
                if !found.is_empty() {
                    let mut out: Vec<(NodeKey, String, f32)> = found
                        .into_iter()
                        .map(|k| (k, "import".to_string(), 0.95))
                        .collect();
                    if out.len() > 1 {
                        // Overloaded methods in one target module: arg_count already applied; only return
                        // unique bindings for cross-file import edges.
                        out.clear();
                    }
                    if !out.is_empty() {
                        return out;
                    }
                }
                // External or unresolved import module: never fall through to bare-name repo symbols.
                return self.heuristic_ref_candidates(doc, r, allowed, include_heuristic);
            }
        }

        // 3. Qualifier as module path (`util::helper`, `mod.fn`) or type path in repo.
        if !r.qualifier.is_empty() {
            let spec = clean_spec(&r.qualifier);
            let mods =
                self.module_docs_cached(&doc.repo, &doc.path, doc.lang, &spec, "", allow_cross);
            let hint = last_qual_segment(&spec);
            let mut module_hits: Vec<NodeKey> = Vec::new();
            for m in mods.iter() {
                if !repo_allowed(&m.repo, allowed) {
                    continue;
                }
                if let Some(md) = self.doc(m.si, m.docid) {
                    module_hits.extend(find_in_docs(
                        &md,
                        &r.name,
                        r.kind,
                        r.flags,
                        arg_opt,
                        Some(&hint),
                    ));
                }
            }
            module_hits.sort();
            module_hits.dedup();
            if module_hits.len() == 1 {
                return vec![(module_hits.pop().unwrap(), "module".to_string(), 0.88)];
            }
            if module_hits.is_empty() {
                // Also try dropping the last qualifier segment if extractor kept item in qualifier.
                if let Some((head, _)) = spec.rsplit_once("::").or_else(|| spec.rsplit_once('.')) {
                    if head.contains("::") || head.contains('/') || head.starts_with('.') {
                        let mods2 = self.module_docs_cached(
                            &doc.repo,
                            &doc.path,
                            doc.lang,
                            head,
                            "",
                            allow_cross,
                        );
                        for m in mods2.iter() {
                            if !repo_allowed(&m.repo, allowed) {
                                continue;
                            }
                            if let Some(md) = self.doc(m.si, m.docid) {
                                module_hits.extend(find_in_docs(
                                    &md, &r.name, r.kind, r.flags, arg_opt, None,
                                ));
                            }
                        }
                        module_hits.sort();
                        module_hits.dedup();
                        if module_hits.len() == 1 {
                            return vec![(module_hits.pop().unwrap(), "module".to_string(), 0.88)];
                        }
                    }
                }
            }

            // 4. Receiver / owner evidence.
            let q_last = last_qual_segment(&r.qualifier);
            let is_self = q_last == "self"
                || q_last == "Self"
                || q_last == "this"
                || r.flags & REF_FLAG_SELF != 0;
            let enclosing_type = r
                .from_local
                .and_then(|fl| doc.containers.get(fl as usize))
                .filter(|s| !s.is_empty())
                .cloned();

            let mut candidates = self.name_candidates(&r.name);
            candidates.retain(|k| {
                if !repo_allowed(&k.repo, allowed) {
                    return false;
                }
                // Avoid matching the enclosing symbol itself on a self call unless real.
                true
            });
            let mut enriched: Vec<(NodeKey, NodeInfo, bool)> = Vec::new();
            for k in candidates {
                if let Some((d, local)) = self.doc_by_key(&k) {
                    if let Some(info) = doc_node_info(&d, local) {
                        if kind_compatible(r.kind, info.kind, r.flags) {
                            enriched.push((k, info, d.repo == doc.repo && d.path == doc.path));
                        }
                    }
                }
            }

            if is_self {
                if let Some(etype) = &enclosing_type {
                    let same_file: Vec<_> = enriched
                        .iter()
                        .filter(|(_, info, same)| *same && info.container == *etype)
                        .collect();
                    if same_file.len() == 1 {
                        return vec![(same_file[0].0.clone(), "local".to_string(), 0.97)];
                    }
                    let all: Vec<_> = enriched
                        .iter()
                        .filter(|(_, info, _)| info.container == *etype)
                        .collect();
                    if all.len() == 1 {
                        return vec![(all[0].0.clone(), "receiver".to_string(), 0.88)];
                    }
                }
            } else {
                let by_container: Vec<(NodeKey, NodeInfo, bool)> = enriched
                    .iter()
                    .filter(|(_, info, _)| info.container == q_last)
                    .map(|(k, i, s)| (k.clone(), i.clone(), *s))
                    .collect();
                if !by_container.is_empty() {
                    let local_first: Vec<_> = by_container
                        .iter()
                        .filter(|(k, _, _)| k.repo == doc.repo)
                        .cloned()
                        .collect();
                    let pool = if local_first.is_empty() {
                        by_container
                    } else {
                        local_first
                    };
                    let narrowed = narrow_by_qualifier_module(&pool, &r.qualifier);
                    if narrowed.len() == 1 {
                        let lbl = if q_last.chars().next().is_some_and(char::is_uppercase) {
                            "receiver"
                        } else {
                            "module"
                        };
                        return vec![(narrowed[0].0.clone(), lbl.to_string(), 0.92)];
                    }
                    // Same-file method on receiver type.
                    let same_file: Vec<_> = narrowed.iter().filter(|(_, _, same)| *same).collect();
                    if same_file.len() == 1 {
                        return vec![(same_file[0].0.clone(), "local".to_string(), 0.94)];
                    }
                } else if !q_last.is_empty() && r.flags & REF_FLAG_METHOD != 0 {
                    if let Some(vtype) = self.infer_var_type(doc, r.from_local, r.line, &q_last) {
                        let by_vt: Vec<(NodeKey, NodeInfo, bool)> = enriched
                            .iter()
                            .filter(|(_, info, _)| info.container == vtype)
                            .map(|(k, i, s)| (k.clone(), i.clone(), *s))
                            .collect();
                        let local_vt: Vec<(NodeKey, NodeInfo, bool)> = by_vt
                            .iter()
                            .filter(|(k, _, _)| k.repo == doc.repo)
                            .cloned()
                            .collect();
                        let pool = if !local_vt.is_empty() {
                            local_vt
                        } else {
                            by_vt
                        };
                        if pool.len() == 1 {
                            return vec![(pool[0].0.clone(), "receiver".to_string(), 0.82)];
                        }
                    }
                }
            }
        }

        // 5. Wildcard imports and same-package (Go/C/C++) unqualified references.
        if r.qualifier.is_empty() {
            if let Some(gl) = g {
                let mut wild_hits: Vec<NodeKey> = Vec::new();
                for imp in &gl.imports {
                    if imp.imported_name == "*"
                        || imp.flags & IMPORT_FLAG_WILDCARD != 0
                        || imp.flags & IMPORT_FLAG_NAMESPACE != 0
                    {
                        if imp.flags & IMPORT_FLAG_NAMESPACE != 0 {
                            continue;
                        }
                        let mut visited = HashSet::new();
                        let hits = self.find_in_module(
                            doc,
                            &imp.module,
                            "",
                            std::slice::from_ref(&r.name),
                            r.kind,
                            r.flags,
                            arg_opt,
                            None,
                            allowed,
                            allow_cross,
                            0,
                            &mut visited,
                        );
                        wild_hits.extend(hits);
                    }
                }
                wild_hits.sort();
                wild_hits.dedup();
                if wild_hits.len() == 1 {
                    return vec![(wild_hits.pop().unwrap(), "import".to_string(), 0.85)];
                }
            }
            if matches!(doc.lang, Lang::Go | Lang::Cpp) {
                let dir = doc.path.rsplit_once('/').map(|(d, _)| d).unwrap_or("");
                let mut pkg_hits = Vec::new();
                for k in self.name_candidates(&r.name) {
                    if !repo_allowed(&k.repo, allowed) {
                        continue;
                    }
                    if let Some((d, local)) = self.doc_by_key(&k) {
                        let kdir = d.path.rsplit_once('/').map(|(x, _)| x).unwrap_or("");
                        if d.repo == doc.repo && kdir == dir && local != LOCAL_MODULE {
                            if let Some(info) = doc_node_info(&d, local) {
                                if kind_compatible(r.kind, info.kind, r.flags) {
                                    pkg_hits.push(k.clone());
                                }
                            }
                        }
                    }
                }
                pkg_hits.sort();
                pkg_hits.dedup();
                if pkg_hits.len() == 1 {
                    return vec![(pkg_hits.pop().unwrap(), "module".to_string(), 0.88)];
                }
            }
        }

        self.heuristic_ref_candidates(doc, r, allowed, include_heuristic)
    }

    fn heuristic_ref_candidates(
        &mut self,
        doc: &DocData,
        r: &GraphRef,
        allowed: &Option<HashSet<String>>,
        include_heuristic: bool,
    ) -> Vec<(NodeKey, String, f32)> {
        let _ = doc;
        if !include_heuristic {
            return Vec::new();
        }
        let mut keys: Vec<NodeKey> = self
            .name_candidates(&r.name)
            .into_iter()
            .filter(|k| repo_allowed(&k.repo, allowed))
            .collect();
        // Prefer compatible-kind candidates when present.
        let mut compatible: Vec<NodeKey> = Vec::new();
        for k in &keys {
            if let Some((d, local)) = self.doc_by_key(k) {
                if let Some(info) = doc_node_info(&d, local) {
                    if kind_compatible(r.kind, info.kind, r.flags) {
                        compatible.push(k.clone());
                    }
                }
            }
        }
        if !compatible.is_empty() {
            keys = compatible;
        }
        let n = keys.len();
        keys.into_iter()
            .map(|k| (k, "heuristic".to_string(), if n == 1 { 0.35 } else { 0.2 }))
            .collect()
    }
}

fn narrow_by_qualifier_module(
    by_container: &[(NodeKey, NodeInfo, bool)],
    qualifier: &str,
) -> Vec<(NodeKey, NodeInfo, bool)> {
    let mut out: Vec<(NodeKey, NodeInfo, bool)> =
        by_container.iter().map(|x| (*x).clone()).collect();
    let (mod_part, _) = qualifier
        .rsplit_once("::")
        .or_else(|| qualifier.rsplit_once('.'))
        .unwrap_or(("", ""));
    if out.len() > 1 && !mod_part.is_empty() {
        let mod_last = mod_part.rsplit("::").next().unwrap_or(mod_part);
        let filtered: Vec<_> = out
            .iter()
            .filter(|(k, _, _)| {
                k.path
                    .rsplit('/')
                    .next()
                    .map(strip_code_ext)
                    .is_some_and(|stem| stem == mod_last)
            })
            .cloned()
            .collect();
        if !filtered.is_empty() {
            out = filtered;
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Incoming reference collection (references + incoming traversal)
// ---------------------------------------------------------------------------

fn impl_target_local(graph: &FileGraph, local: u32) -> Option<u32> {
    let n = graph.nodes.get(local as usize)?;
    if n.kind != SymbolKind::Impl {
        return Some(local);
    }
    let target = n.qualified_name.split(" for ").last().unwrap_or(&n.name);
    let tname = target
        .rsplit("::")
        .next()
        .filter(|s| !s.is_empty())
        .unwrap_or(&n.name);
    graph
        .nodes
        .iter()
        .position(|s| {
            matches!(
                s.kind,
                SymbolKind::Struct | SymbolKind::Class | SymbolKind::Enum
            ) && s.name == tname
        })
        .map(|i| i as u32)
        .or(Some(local))
}

fn legacy_parents(items: &[OutlineItem]) -> Vec<Option<usize>> {
    let mut parents = vec![None; items.len()];
    let mut stack: Vec<usize> = Vec::new();
    for (i, it) in items.iter().enumerate() {
        while let Some(&top) = stack.last() {
            if items[top].end_line < it.start_line
                || (items[top].start_line == it.start_line
                    && items[top].end_line >= it.end_line
                    && top == i)
            {
                stack.pop();
            } else {
                break;
            }
        }
        // Proper parent: strictly encloses or higher scope.
        while let Some(&top) = stack.last() {
            if items[top].start_line <= it.start_line
                && items[top].end_line >= it.end_line
                && (items[top].start_line < it.start_line
                    || items[top].end_line > it.end_line
                    || top < i)
            {
                break;
            }
            stack.pop();
        }
        parents[i] = stack.last().copied();
        stack.push(i);
    }
    parents
}

fn module_keys_for_path(path: &str, repo_name: &str) -> Vec<String> {
    let norm = normalize_path(path);
    let stem = strip_code_ext(&norm);
    let stem_mod = strip_mod_alias(&stem, Lang::Rust);
    let mut set = BTreeSet::new();
    let mut add = |s: String| {
        if !s.is_empty() {
            set.insert(s.clone());
            let slash = s.replace("::", "/");
            set.insert(slash.clone());
            set.insert(slash.replace('/', "::"));
            if slash.contains('.') {
                set.insert(slash.replace('.', "/"));
            }
            if !slash.contains('/') && !slash.contains("::") && !slash.contains('.') {
                // single segment
            }
        }
    };

    let mut stems = vec![stem.clone(), stem_mod.clone()];
    if let Some((_, after)) = stem.rsplit_once("src/") {
        stems.push(after.to_string());
        let am = strip_mod_alias(after, Lang::Rust);
        stems.push(am);
    }
    if let Some(slash_src) = stem.rfind("/src/") {
        let after = &stem[slash_src + 5..];
        stems.push(after.to_string());
        stems.push(strip_mod_alias(after, Lang::Rust));
    }
    for s in &stems {
        if s.is_empty() {
            continue;
        }
        let clean_s = s.strip_prefix("src/").unwrap_or(s);
        add(format!("crate/{clean_s}"));
        add(format!("crate::{}", clean_s.replace('/', "::")));
        if !repo_name.is_empty() {
            add(format!("{repo_name}/{clean_s}"));
            add(format!("{repo_name}::{}", clean_s.replace('/', "::")));
        }
        add(s.clone());
        add(s.replace('/', "::"));
        add(s.replace('/', "."));
        if let Some((parent, _)) = s.rsplit_once('/') {
            if !parent.is_empty() && parent != "src" {
                add(parent.to_string());
            }
        }
    }
    // Relative import raw forms (`../util`, `./util`, `../../foo/bar`) that FST keys keep verbatim.
    if let Some((_, after)) = stem.rsplit_once("src/") {
        add(format!("crate/{after}"));
        add(format!("crate::{}", after.replace('/', "::")));
        if !repo_name.is_empty() {
            add(format!("{repo_name}/{after}"));
            add(format!("{repo_name}::{}", after.replace('/', "::")));
        }
    }
    let last = stem.rsplit('/').next().unwrap_or(&stem).to_string();
    let after_src = stem
        .rfind("src/")
        .map(|i| stem[i + 4..].to_string())
        .unwrap_or_else(|| last.clone());
    for k in 1..=4usize {
        let up = "../".repeat(k);
        add(format!("{up}{last}"));
        add(format!("{up}{after_src}"));
        add(format!("{up}{stem_mod}"));
    }
    add(format!("./{last}"));
    add(format!(".{last}"));
    add(format!("..{last}"));
    add(format!("/{last}"));
    add(format!("/{after_src}"));
    add(format!("./{after_src}"));
    if let Some((parent_stem, _)) = after_src.rsplit_once('/') {
        add(format!("./{after_src}"));
        add(parent_stem.to_string());
    }
    set.into_iter().filter(|s| !s.is_empty()).collect()
}

#[derive(Clone)]
struct IncomingHit {
    neighbor_key: NodeKey,
    enclosing_local: u32,
    repo: String,
    path: String,
    line: u32,
    col: u32,
    end_col: u32,
    ref_kind: String,
    resolved_by: String,
    confidence: f32,
    legacy: bool,
}

fn source_repo_of(set: &ShardSet, si: usize, dm: &indexio_types::DocMeta) -> String {
    set.shard(si)
        .and_then(|s| s.meta().repos.get(dm.repo_id as usize))
        .cloned()
        .unwrap_or_default()
}

#[allow(clippy::too_many_arguments)]
fn collect_incoming(
    ctx: &mut GraphCtx<'_>,
    target_key: &NodeKey,
    target_node: &SymbolNode,
    source_repos: &Option<HashSet<String>>, // None = all visible repos
    ref_kind_labels: &BTreeSet<String>,     // normalized labels; empty = all GraphRef kinds
    include_import_sites: bool,
    include_heuristic: bool,
    allowed_target_repos: &Option<HashSet<String>>,
    allow_cross: bool,
    scope_key: &str,
) -> (Vec<IncomingHit>, bool, usize, bool) {
    let mut truncated = false;
    let mut legacy_scanned = false;
    let is_module_target = target_key.local == LOCAL_MODULE;
    let target_doc = ctx.doc_by_key(target_key).map(|(d, _)| d);
    let mut direct_refs: HashMap<(usize, u32), BTreeSet<u32>> = HashMap::new();

    // Exact compiler reverse postings: refs targeting this node's verified
    // compiler key. Live-filtered by ShardSet (rechecked in `ctx.doc`), scoped
    // by source repos and budgeted like `ref_postings`; merged into the same
    // `(si, docid) -> BTreeSet<ref_idx>` map so `(si, docid, ref_idx)` dedups
    // naturally with dynamic legs. Final target matching still runs through
    // `resolve_ref` and `tk == target_key` below.
    let target_compiler_key: Option<String> = if is_module_target {
        None
    } else {
        target_doc
            .as_ref()
            .and_then(|td| td.compiler_node_key(target_key.local))
            .map(str::to_string)
    };
    if let Some(ck) = target_compiler_key {
        for (si, docid, ref_idx) in ctx.set.compiler_ref_postings(&ck) {
            let Some(dm) = ctx.set.doc(si, docid) else {
                continue;
            };
            let repo = source_repo_of(ctx.set, si, &dm);
            if !repo_allowed(&repo, source_repos) {
                continue;
            }
            direct_refs.entry((si, docid)).or_default().insert(ref_idx);
            if direct_refs.len() > MAX_CANDIDATE_DOCS {
                truncated = true;
                break;
            }
        }
    }

    for (si, docid, ref_idx) in ctx
        .set
        .ref_postings(&target_node.name)
        .into_iter()
        .filter(|_| !is_module_target)
    {
        let Some(dm) = ctx.set.doc(si, docid) else {
            continue;
        };
        let repo = source_repo_of(ctx.set, si, &dm);
        if !repo_allowed(&repo, source_repos) {
            continue;
        }
        direct_refs.entry((si, docid)).or_default().insert(ref_idx);
        if direct_refs.len() > MAX_CANDIDATE_DOCS {
            truncated = true;
            break;
        }
    }

    // Importer docs via import postings on target module keys (then verified by ref resolution).
    let mut importer_docs: BTreeSet<(usize, u32)> = BTreeSet::new();
    let mut import_site_hits: Vec<IncomingHit> = Vec::new();
    let mut import_postings_examined = 0usize;
    for key in module_keys_for_path(&target_key.path, &target_key.repo) {
        for (si, docid, imp_idx) in ctx.set.import_postings(&key) {
            import_postings_examined += 1;
            if import_postings_examined > MAX_CANDIDATE_POSTINGS {
                truncated = true;
                break;
            }
            let Some(dm) = ctx.set.doc(si, docid) else {
                continue;
            };
            let repo = source_repo_of(ctx.set, si, &dm);
            if !repo_allowed(&repo, source_repos) {
                continue;
            }
            importer_docs.insert((si, docid));
            if importer_docs.len() > MAX_CANDIDATE_DOCS {
                truncated = true;
                break;
            }
            if include_import_sites || is_module_target {
                if let Some(idoc) = ctx.doc(si, docid) {
                    if let Some(g) = &idoc.graph {
                        if let Some(imp) = g.imports.get(imp_idx as usize) {
                            // Verify this import actually resolves to the target's module.
                            let mods = ctx.module_docs_cached(
                                &idoc.repo,
                                &idoc.path,
                                idoc.lang,
                                &imp.module,
                                &imp.imported_name,
                                allow_cross,
                            );
                            let binds_sym = is_module_target
                                || concrete_import_name(&imp.imported_name)
                                    .is_none_or(|n| n == target_node.name);
                            let hits_target = if let Some(td) = &target_doc {
                                mods.iter().any(|m| m.si == td.si && m.docid == td.docid)
                            } else {
                                false
                            };
                            if hits_target && binds_sym {
                                let mut enc_local = LOCAL_MODULE;
                                let mut best_sl = 0u32;
                                if let Some(g) = &idoc.graph {
                                    for (li, gn) in g.nodes.iter().enumerate() {
                                        if gn.start_line <= imp.line
                                            && imp.line <= gn.end_line
                                            && gn.start_line >= best_sl
                                        {
                                            best_sl = gn.start_line;
                                            enc_local = li as u32;
                                        }
                                    }
                                }
                                import_site_hits.push(IncomingHit {
                                    neighbor_key: NodeKey {
                                        repo: idoc.repo.clone(),
                                        path: idoc.path.clone(),
                                        local: enc_local,
                                    },
                                    enclosing_local: enc_local,
                                    repo: idoc.repo.clone(),
                                    path: idoc.path.clone(),
                                    line: imp.line,
                                    col: imp.col,
                                    end_col: imp.col,
                                    ref_kind: "import".to_string(),
                                    resolved_by: "import".to_string(),
                                    confidence: 0.92,
                                    legacy: false,
                                });
                            }
                        }
                    }
                }
            }
        }
        if truncated {
            break;
        }
    }

    let mut all_docs: BTreeSet<(usize, u32)> = direct_refs.keys().copied().collect();
    for d in &importer_docs {
        if all_docs.len() >= MAX_CANDIDATE_DOCS {
            truncated = true;
            break;
        }
        all_docs.insert(*d);
    }

    let mut by_site: HashMap<(String, String, u32, u32, String), IncomingHit> = HashMap::new();
    let mut postings_examined = 0usize;

    for (si, docid) in all_docs {
        let Some(doc) = ctx.doc(si, docid) else {
            continue;
        };
        if doc.graph.is_none() {
            continue;
        }
        if is_module_target {
            continue;
        }
        let full_scan = importer_docs.contains(&(si, docid));
        let import_aliases: HashSet<&str> = doc
            .graph
            .as_ref()
            .map(|g| {
                g.imports
                    .iter()
                    .filter(|imp| !imp.local_alias.is_empty())
                    .map(|imp| imp.local_alias.as_str())
                    .collect()
            })
            .unwrap_or_default();
        let ref_indices: Vec<u32> = if full_scan {
            (0..doc.graph.as_ref().map_or(0, |g| g.refs.len()))
                .map(|i| i as u32)
                .collect()
        } else {
            direct_refs
                .get(&(si, docid))
                .map(|s| s.iter().copied().collect())
                .unwrap_or_default()
        };
        for ri in ref_indices {
            postings_examined += 1;
            if postings_examined > MAX_CANDIDATE_POSTINGS {
                truncated = true;
                break;
            }
            let Some(g) = &doc.graph else { break };
            let Some(r) = g.refs.get(ri as usize) else {
                continue;
            };
            if !ref_kind_labels.is_empty() && !ref_kind_labels.contains(r.kind.name()) {
                continue;
            }
            // Fast pre-check: direct refs have r.name == target.name; importer docs need alias check.
            // Compiler-keyed refs carry exact identity and bypass name/alias
            // heuristics so display/alias spelling differences never drop them.
            if r.name != target_node.name
                && (!full_scan || !import_aliases.contains(r.name.as_str()))
                && doc.compiler_ref_key(ri).is_empty()
            {
                continue;
            }
            let resolved = ctx.resolve_ref(
                &doc,
                ri,
                r,
                allowed_target_repos,
                allow_cross,
                include_heuristic,
                scope_key,
            );
            for (tk, by, conf) in resolved.iter() {
                if tk != target_key {
                    continue;
                }
                if by == "heuristic" && !include_heuristic {
                    continue;
                }
                let from_local = r.from_local;
                let mut neighbor_local = from_local.unwrap_or(LOCAL_MODULE);
                if !matches!(r.kind, RefKind::Call | RefKind::Value | RefKind::Type) {
                    if let (Some(gl), Some(fl)) = (&doc.graph, from_local) {
                        if gl
                            .nodes
                            .get(fl as usize)
                            .is_some_and(|n| n.kind == SymbolKind::Impl)
                        {
                            neighbor_local = impl_target_local(gl, fl).unwrap_or(fl);
                        }
                    }
                }
                let neighbor_key = NodeKey {
                    repo: doc.repo.clone(),
                    path: doc.path.clone(),
                    local: neighbor_local,
                };
                let hit = IncomingHit {
                    neighbor_key,
                    enclosing_local: from_local.unwrap_or(LOCAL_MODULE),
                    repo: doc.repo.clone(),
                    path: doc.path.clone(),
                    line: r.line,
                    col: r.col,
                    end_col: r.end_col,
                    ref_kind: r.kind.name().to_string(),
                    resolved_by: by.clone(),
                    confidence: *conf,
                    legacy: false,
                };
                let sk = (
                    hit.repo.clone(),
                    hit.path.clone(),
                    hit.line,
                    hit.col,
                    hit.ref_kind.clone(),
                );
                by_site
                    .entry(sk)
                    .and_modify(|e| {
                        if hit.confidence > e.confidence {
                            *e = hit.clone();
                        }
                    })
                    .or_insert(hit);
            }
        }
    }

    // Legacy fallback over non-graph live docs via legacy call postings.
    let mut legacy_docs: HashSet<(String, String)> = HashSet::new();
    let legacy_refs = if is_module_target {
        Vec::new()
    } else {
        ctx.set.call_postings(&target_node.name)
    };
    for (si, docid, _caller, line) in legacy_refs {
        if ctx.set.has_graph(si, docid) {
            continue;
        }
        let Some(dm) = ctx.set.doc(si, docid) else {
            continue;
        };
        let repo = source_repo_of(ctx.set, si, &dm);
        if !repo_allowed(&repo, source_repos) {
            continue;
        }
        let is_call_filter = ref_kind_labels.is_empty() || ref_kind_labels.contains("call");
        if !is_call_filter {
            continue;
        }
        let Some(content) = ctx.engine.cached_content(si, docid) else {
            continue;
        };
        let line_text = content_line(&content, line);
        // Cross-repo legacy name-only matches are noisy; keep cross-repo legacy refs only
        // when the site carries explicit container/module evidence for the target.
        let container = target_node
            .qualified_name
            .rsplit_once("::")
            .map(|(c, _)| clean_container_name(c))
            .unwrap_or_default();
        let mut explicit_qual = false;
        if !container.is_empty() {
            explicit_qual = line_text.contains(&format!("{container}::{}", target_node.name))
                || line_text.contains(&format!("{container}.{}", target_node.name));
        }
        // Cross-repo legacy name-only matches are never precise (applies to
        // `current` with a different session repo and to `all` alike).
        if repo != target_node.repo && !explicit_qual {
            continue;
        }
        let conflicting_other_type = {
            let mut conflict = false;
            if let Some(pos) = line_text.find(&format!("::{}", target_node.name)) {
                let prefix = line_text[..pos].trim_end();
                let owner: String = prefix
                    .chars()
                    .rev()
                    .take_while(|c| c.is_alphanumeric() || *c == '_')
                    .collect::<Vec<_>>()
                    .into_iter()
                    .rev()
                    .collect();
                if !owner.is_empty()
                    && !container.is_empty()
                    && owner != container
                    && owner != "self"
                    && owner != "Self"
                {
                    conflict = true;
                }
            }
            conflict
        };
        legacy_docs.insert((repo.clone(), dm.path.clone()));
        legacy_scanned = true;

        let col = line_text
            .find(&target_node.name)
            .map(|i| i as u32)
            .unwrap_or(0);
        let end_col = col + target_node.name.len() as u32;
        let Some(doc) = ctx.doc(si, docid) else {
            continue;
        };
        let mut enclosing_local = LOCAL_MODULE;
        let mut best_start = 0u32;
        for (i, it) in doc.outline.iter().enumerate() {
            if it.start_line <= line && line <= it.end_line && it.start_line >= best_start {
                best_start = it.start_line;
                enclosing_local = LOCAL_LEGACY_FLAG | i as u32;
            }
        }
        let (resolved_by, confidence) = if conflicting_other_type {
            ("heuristic".to_string(), 0.2)
        } else if explicit_qual {
            ("legacy".to_string(), 0.78)
        } else {
            ("legacy".to_string(), 0.5)
        };
        if resolved_by == "heuristic" && !include_heuristic {
            continue;
        }
        let neighbor_key = NodeKey {
            repo: doc.repo.clone(),
            path: doc.path.clone(),
            local: enclosing_local,
        };
        let hit = IncomingHit {
            neighbor_key,
            enclosing_local,
            repo: doc.repo.clone(),
            path: dm.path.clone(),
            line,
            col,
            end_col,
            ref_kind: "call".to_string(),
            resolved_by,
            confidence,
            legacy: true,
        };
        let sk = (
            hit.repo.clone(),
            hit.path.clone(),
            hit.line,
            hit.col,
            hit.ref_kind.clone(),
        );
        by_site.entry(sk).or_insert(hit);
    }

    for h in import_site_hits {
        let sk = (
            h.repo.clone(),
            h.path.clone(),
            h.line,
            h.col,
            h.ref_kind.clone(),
        );
        by_site.entry(sk).or_insert(h);
    }

    let mut hits: Vec<IncomingHit> = by_site.into_values().collect();
    hits.sort_by(|a, b| {
        (&a.repo, &a.path, a.line, a.col, &a.ref_kind).cmp(&(
            &b.repo,
            &b.path,
            b.line,
            b.col,
            &b.ref_kind,
        ))
    });
    (
        hits,
        truncated,
        legacy_docs.len(),
        legacy_scanned || target_doc.is_some_and(|d| !d.has_graph),
    )
}

/// Lightweight resolved incoming hits (no snippets or materialized enclosing
/// symbols); shared by reference pages and incoming traversal.
struct IncomingSummary {
    hits: Vec<IncomingHit>,
    truncated: bool,
    legacy_files: usize,
}

#[derive(Clone, PartialEq, Eq, Hash)]
struct IncomingCacheKey {
    target_key: NodeKey,
    target_name: String,
    target_repo: String,
    target_qname: String,
    source_repos: Option<BTreeSet<String>>,
    ref_kind_labels: BTreeSet<String>,
    include_import_sites: bool,
    include_heuristic: bool,
    allowed_target_repos: Option<BTreeSet<String>>,
    allow_cross: bool,
    scope_key: String,
}

fn sorted_set_key(s: &Option<HashSet<String>>) -> Option<BTreeSet<String>> {
    s.as_ref().map(|set| set.iter().cloned().collect())
}

/// Two-generation cache bounded both by entry count per generation and by
/// total hits per generation, so a hub query cannot blow up memory.
struct IncomingCache {
    new: HashMap<IncomingCacheKey, Arc<IncomingSummary>>,
    old: HashMap<IncomingCacheKey, Arc<IncomingSummary>>,
    new_hits: usize,
}

impl Default for IncomingCache {
    fn default() -> Self {
        IncomingCache {
            new: HashMap::new(),
            old: HashMap::new(),
            new_hits: 0,
        }
    }
}

const INCOMING_CACHE_GEN: usize = 32;
const INCOMING_CACHE_HITS_PER_GEN: usize = 65_536;

impl IncomingCache {
    fn get(&mut self, key: &IncomingCacheKey) -> Option<Arc<IncomingSummary>> {
        if let Some(v) = self.new.get(key) {
            return Some(Arc::clone(v));
        }
        let v = self.old.remove(key)?;
        let val = Arc::clone(&v);
        self.put(key.clone(), val);
        Some(v)
    }

    fn put(&mut self, key: IncomingCacheKey, val: Arc<IncomingSummary>) {
        let n = val.hits.len();
        if n > INCOMING_CACHE_HITS_PER_GEN {
            return;
        }
        if self.new.len() >= INCOMING_CACHE_GEN
            || self.new_hits.saturating_add(n) > INCOMING_CACHE_HITS_PER_GEN
        {
            self.old = std::mem::take(&mut self.new);
            self.new_hits = 0;
        }
        if let Some(prev) = self.new.insert(key, val) {
            self.new_hits = self.new_hits.saturating_sub(prev.hits.len());
        }
        self.new_hits += n;
    }
}

#[allow(clippy::too_many_arguments)]
fn collect_incoming_cached(
    ctx: &mut GraphCtx<'_>,
    target_key: &NodeKey,
    target_node: &SymbolNode,
    source_repos: &Option<HashSet<String>>,
    ref_kind_labels: &BTreeSet<String>,
    include_import_sites: bool,
    include_heuristic: bool,
    allowed_target_repos: &Option<HashSet<String>>,
    allow_cross: bool,
    scope_key: &str,
) -> Arc<IncomingSummary> {
    let key = IncomingCacheKey {
        target_key: target_key.clone(),
        target_name: target_node.name.clone(),
        target_repo: target_node.repo.clone(),
        target_qname: target_node.qualified_name.clone(),
        source_repos: sorted_set_key(source_repos),
        ref_kind_labels: ref_kind_labels.clone(),
        include_import_sites,
        include_heuristic,
        allowed_target_repos: sorted_set_key(allowed_target_repos),
        allow_cross,
        scope_key: scope_key.to_string(),
    };
    if let Ok(mut cache) = ctx.engine.graph_caches.incoming.lock() {
        if let Some(hit) = cache.get(&key) {
            return hit;
        }
    }
    let (hits, truncated, legacy_files, _) = collect_incoming(
        ctx,
        target_key,
        target_node,
        source_repos,
        ref_kind_labels,
        include_import_sites,
        include_heuristic,
        allowed_target_repos,
        allow_cross,
        scope_key,
    );
    let summary = Arc::new(IncomingSummary {
        hits,
        truncated,
        legacy_files,
    });
    if let Ok(mut cache) = ctx.engine.graph_caches.incoming.lock() {
        cache.put(key, Arc::clone(&summary));
    }
    summary
}

fn reference_from_hit(ctx: &mut GraphCtx<'_>, hit: &IncomingHit) -> Option<GraphReference> {
    let doc = ctx.doc_at(&hit.repo, &hit.path)?;
    let content = ctx.engine.cached_content(doc.si, doc.docid);
    let snippet = content
        .as_ref()
        .map(|c| snippet_line(c, hit.line))
        .unwrap_or_default();
    let enclosing_symbol = if hit.enclosing_local == LOCAL_MODULE {
        None
    } else {
        doc.symbol_node(ctx.engine, hit.enclosing_local)
    };
    let enclosing = enclosing_symbol
        .as_ref()
        .map(|s| s.qualified_name.clone())
        .unwrap_or_default();
    let enclosing_id = enclosing_symbol.as_ref().map(|s| s.id.clone());
    Some(GraphReference {
        repo: hit.repo.clone(),
        path: hit.path.clone(),
        line: hit.line,
        col: hit.col,
        end_col: hit.end_col,
        end_line: hit.line,
        ref_kind: hit.ref_kind.clone(),
        enclosing,
        enclosing_id,
        enclosing_symbol,
        snippet,
        resolved_by: hit.resolved_by.clone(),
        confidence: hit.confidence,
    })
}

// ---------------------------------------------------------------------------
// Engine public methods
// ---------------------------------------------------------------------------

fn ref_kind_filter_set(raw: &[String]) -> (BTreeSet<String>, bool) {
    let mut set = BTreeSet::new();
    let mut include_imports = false;
    for r in raw {
        let n = normalize_ref_kind_label(r);
        match n.as_str() {
            "all" | "references" | "ref" => {
                set.clear();
                return (set, false);
            }
            "import" => include_imports = true,
            other => {
                set.insert(other.to_string());
            }
        }
    }
    if !raw.is_empty() && set.is_empty() && include_imports {
        set.insert("import".to_string());
    }
    (set, include_imports)
}

impl Engine {
    /// Resolve a selector (`id`, `ref`, or `symbol` plus optional filters) to
    /// a canonical symbol handle, returning ranked candidates on ambiguity.
    pub fn graph_resolve(
        &self,
        selector: &GraphSelector,
        current: Option<&str>,
        limit: usize,
    ) -> GraphResolveResult {
        let t0 = Instant::now();
        let mut ctx = GraphCtx::new(self);
        let out = resolve_selector_inner(&mut ctx, selector, current, limit);
        out.to_result(t0.elapsed().as_millis() as u64)
    }

    /// Find typed incoming references to one exactly resolved target symbol.
    pub fn graph_references(
        &self,
        selector: &GraphSelector,
        current: Option<&str>,
        opts: &GraphReferenceOptions,
    ) -> GraphReferenceResult {
        let t0 = Instant::now();
        let scope_norm = opts.scope.trim().to_ascii_lowercase();
        let scope_label = match scope_norm.as_str() {
            "current" => "current",
            "all" => "all",
            _ => "repo",
        };
        let mut ctx = GraphCtx::new(self);
        let outcome = resolve_selector_inner(&mut ctx, selector, current, DEFAULT_CANDIDATE_LIMIT);
        let (Some(target_key), Some(target_node)) = (outcome.key.clone(), outcome.symbol.clone())
        else {
            return GraphReferenceResult {
                resolved: false,
                ambiguous: outcome.ambiguous,
                symbol: None,
                candidates: outcome.candidates,
                references: Vec::new(),
                returned: 0,
                total: 0,
                next_offset: None,
                has_more: false,
                scope: scope_label.to_string(),
                fallback_used: outcome.fallback_used,
                legacy_candidate_files: 0,
                truncated: false,
                took_ms: t0.elapsed().as_millis() as u64,
            };
        };

        let (source_repos, target_allowed, allow_cross) = match scope_label {
            "all" => (None, None, true),
            "current" => {
                let cur = current.unwrap_or(&target_node.repo).to_string();
                let allowed_t = if cur == target_node.repo {
                    Some(HashSet::from([target_node.repo.clone()]))
                } else {
                    Some(HashSet::from([cur.clone(), target_node.repo.clone()]))
                };
                (
                    Some(HashSet::from([cur.clone()])),
                    allowed_t,
                    cur != target_node.repo,
                )
            }
            _ => (
                Some(HashSet::from([target_node.repo.clone()])),
                Some(HashSet::from([target_node.repo.clone()])),
                false,
            ),
        };
        let src_repo_part = source_repos
            .as_ref()
            .map(|s| {
                let mut v: Vec<&str> = s.iter().map(String::as_str).collect();
                v.sort_unstable();
                v.join(",")
            })
            .unwrap_or_else(|| "*".to_string());
        let scope_key = format!("{scope_label}:{src_repo_part}:{allow_cross}");

        let (ref_kind_labels, include_import_sites) = ref_kind_filter_set(&opts.ref_kinds);
        let summary = collect_incoming_cached(
            &mut ctx,
            &target_key,
            &target_node,
            &source_repos,
            &ref_kind_labels,
            include_import_sites || target_key.local == LOCAL_MODULE,
            opts.include_heuristic,
            &target_allowed,
            allow_cross,
            &scope_key,
        );
        let truncated = summary.truncated;
        let legacy_files = summary.legacy_files;

        // Materialize snippets and enclosing symbols only for the requested
        // page; `reference_from_hit` fails only when `doc_at` is missing.
        let mut valid_idx: Vec<usize> = Vec::with_capacity(summary.hits.len());
        for (i, h) in summary.hits.iter().enumerate() {
            if ctx.doc_at(&h.repo, &h.path).is_some() {
                valid_idx.push(i);
            }
        }
        let total = valid_idx.len();
        let start = opts.offset.min(total);
        let end = start.saturating_add(opts.limit).min(total);
        let references = if opts.limit == 0 {
            Vec::new()
        } else {
            valid_idx[start..end]
                .iter()
                .filter_map(|&i| reference_from_hit(&mut ctx, &summary.hits[i]))
                .collect()
        };
        let returned = references.len();
        let has_more = opts.limit > 0 && start.saturating_add(returned) < total;
        let next_offset = if has_more {
            Some(start + returned)
        } else {
            None
        };
        let fallback_used = outcome.fallback_used || !target_node.graph_backed || legacy_files > 0;

        GraphReferenceResult {
            resolved: true,
            ambiguous: false,
            symbol: Some(target_node),
            candidates: Vec::new(),
            references,
            returned,
            total,
            next_offset,
            has_more,
            scope: scope_label.to_string(),
            fallback_used,
            legacy_candidate_files: legacy_files,
            truncated,
            took_ms: t0.elapsed().as_millis() as u64,
        }
    }
}

// ---------------------------------------------------------------------------
// Bounded typed BFS traversal
// ---------------------------------------------------------------------------

#[derive(Default, Clone, Copy)]
struct EdgeMask {
    calls: bool,
    refs: bool,
    types: bool,
    values: bool,
    inheritance: bool,
    imports: bool,
    containment: bool,
}

impl EdgeMask {
    fn from_list(raw: &[String]) -> Self {
        let mut m = EdgeMask::default();
        if raw.is_empty() {
            m.calls = true;
            return m;
        }
        for e in raw {
            match e.trim().to_ascii_lowercase().as_str() {
                "calls" | "call" | "callsites" => m.calls = true,
                "references" | "reference" | "refs" | "ref" => m.refs = true,
                "types" | "type" => m.types = true,
                "values" | "value" => m.values = true,
                "inheritance" | "inherits" | "inherit" | "implements" | "implementation"
                | "implement" => m.inheritance = true,
                "imports" | "import" | "dependencies" | "deps" => m.imports = true,
                "containment" | "contains" | "contain" | "parent" | "children" => {
                    m.containment = true
                }
                "all" | "*" => {
                    m = EdgeMask {
                        calls: true,
                        refs: true,
                        types: true,
                        values: true,
                        inheritance: true,
                        imports: true,
                        containment: true,
                    };
                }
                _ => {}
            }
        }
        m
    }

    fn allows_ref(&self, rk: RefKind) -> bool {
        match rk {
            RefKind::Call => self.calls || self.refs,
            RefKind::Type => self.types || self.refs,
            RefKind::Value => self.values || self.refs,
            RefKind::Inherit | RefKind::Implement => self.inheritance || self.refs,
        }
    }

    fn allows_ref_label(&self, label: &str) -> bool {
        match label {
            "call" => self.allows_ref(RefKind::Call),
            "type" => self.allows_ref(RefKind::Type),
            "value" => self.allows_ref(RefKind::Value),
            "inherit" => self.allows_ref(RefKind::Inherit),
            "implement" => self.allows_ref(RefKind::Implement),
            _ => false,
        }
    }

    fn ref_kind_labels(&self) -> BTreeSet<String> {
        if self.calls && self.types && self.values && self.inheritance {
            return BTreeSet::new();
        }
        let mut s = BTreeSet::new();
        if self.calls || self.refs {
            s.insert("call".to_string());
        }
        if self.types || self.refs {
            s.insert("type".to_string());
        }
        if self.values || self.refs {
            s.insert("value".to_string());
        }
        if self.inheritance || self.refs {
            s.insert("inherit".to_string());
            s.insert("implement".to_string());
        }
        if s.is_empty() {
            s.insert("none".to_string());
        }
        s
    }
}

fn canonical_edge_type_for_ref(rk: RefKind) -> &'static str {
    match rk {
        RefKind::Call => "calls",
        RefKind::Type => "types",
        RefKind::Value => "values",
        RefKind::Inherit | RefKind::Implement => "inheritance",
    }
}

fn canonical_edge_type_for_label(label: &str) -> &'static str {
    match label {
        "type" => "types",
        "value" => "values",
        "inherit" | "implement" => "inheritance",
        _ => "calls",
    }
}

struct CandidateEdge {
    neighbor: NodeKey,
    src: NodeKey,
    dst: NodeKey,
    edge_type: String,
    ref_kind: String,
    repo: String,
    path: String,
    line: u32,
    col: u32,
    resolved_by: String,
    confidence: f32,
}

fn effective_parent_local(graph: &FileGraph, local: u32) -> Option<u32> {
    let p = graph.nodes.get(local as usize)?.parent?;
    let pn = graph.nodes.get(p as usize)?;
    if pn.kind == SymbolKind::Impl {
        impl_target_local(graph, p)
    } else {
        Some(p)
    }
}

fn outgoing_legacy_calls(
    ctx: &mut GraphCtx<'_>,
    doc: &DocData,
    local: u32,
    allowed: &Option<HashSet<String>>,
) -> Vec<(NodeKey, u32, u32)> {
    // (target key, line, col)
    let Some(it) = doc.outline.get((local & LOCAL_LEGACY_MASK) as usize) else {
        return Vec::new();
    };
    let Some(content) = ctx.engine.cached_content(doc.si, doc.docid) else {
        return Vec::new();
    };
    let text = String::from_utf8_lossy(&content);
    let lines: Vec<&str> = text.lines().collect();
    let mut idents: BTreeMap<String, (u32, u32)> = BTreeMap::new();
    for ln in it.start_line..=it.end_line.min(it.start_line + 5000) {
        let Some(raw) = lines.get(ln.saturating_sub(1) as usize) else {
            continue;
        };
        let b = raw.as_bytes();
        let mut i = 0usize;
        while i < b.len() {
            if b[i].is_ascii_alphabetic() || b[i] == b'_' {
                let st = i;
                while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'_') {
                    i += 1;
                }
                let word = &raw[st..i];
                let mut j = i;
                while j < b.len() && (b[j] == b' ' || b[j] == b'\t') {
                    j += 1;
                }
                if j < b.len()
                    && b[j] == b'('
                    && !matches!(
                        word,
                        "if" | "for"
                            | "while"
                            | "match"
                            | "switch"
                            | "return"
                            | "fn"
                            | "func"
                            | "def"
                            | "sizeof"
                            | "catch"
                            | "with"
                    )
                {
                    idents.entry(word.to_string()).or_insert((ln, st as u32));
                    if idents.len() >= 64 {
                        break;
                    }
                }
            } else {
                i += 1;
            }
        }
    }
    let mut out = Vec::new();
    for (ident, (iline, icol)) in idents {
        for k in ctx.name_candidates(&ident) {
            if !repo_allowed(&k.repo, allowed) || k.local == LOCAL_MODULE {
                continue;
            }
            if let Some((td, tl)) = ctx.doc_by_key(&k) {
                if let Some(info) = doc_node_info(&td, tl) {
                    if matches!(info.kind, SymbolKind::Fn | SymbolKind::Method) {
                        out.push((k, iline, icol));
                    }
                }
            }
        }
    }
    out
}

/// Per-node expansion buffer bounded to at most ~2 * `cap` items before
/// canonical sort + dedup + truncate back down to `cap`. Because it keeps
/// exactly the canonical smallest `cap` distinct candidates seen so far
/// (same sort and dedup tuples as `graph_traverse`), `graph_traverse`'s final
/// sort/dedup/truncate produces bit-for-bit the same subset as an unbounded
/// buffer, while heap memory stays O(cap). `dropped` records whether any
/// distinct candidate was actually cut by the fanout cap.
struct CappedEdges {
    items: Vec<CandidateEdge>,
    cap: usize,
    dropped: bool,
    saw_any: bool,
}

impl CappedEdges {
    fn new(cap: usize) -> Self {
        CappedEdges {
            items: Vec::new(),
            cap,
            dropped: false,
            saw_any: false,
        }
    }

    fn is_empty(&self) -> bool {
        !self.saw_any
    }

    fn push(&mut self, e: CandidateEdge) {
        self.saw_any = true;
        if self.cap == 0 {
            self.dropped = true;
            return;
        }
        self.items.push(e);
        if self.items.len() >= self.cap.saturating_mul(2).max(64) && self.trim() {
            self.dropped = true;
        }
    }

    fn trim(&mut self) -> bool {
        self.items.sort_by(|a, b| {
            (
                &a.neighbor,
                &a.edge_type,
                &a.ref_kind,
                &a.path,
                a.line,
                a.col,
            )
                .cmp(&(
                    &b.neighbor,
                    &b.edge_type,
                    &b.ref_kind,
                    &b.path,
                    b.line,
                    b.col,
                ))
        });
        let mut local_seen: HashSet<(NodeKey, NodeKey, String, String, String, u32, u32)> =
            HashSet::new();
        self.items.retain(|c| {
            local_seen.insert((
                c.src.clone(),
                c.dst.clone(),
                c.edge_type.clone(),
                c.ref_kind.clone(),
                c.path.clone(),
                c.line,
                c.col,
            ))
        });
        if self.items.len() > self.cap {
            self.items.truncate(self.cap);
            true
        } else {
            false
        }
    }

    fn finish(mut self, truncated: bool) -> (Vec<CandidateEdge>, bool) {
        if self.items.len() > self.cap && self.trim() {
            self.dropped = true;
        }
        (self.items, truncated || self.dropped)
    }
}

#[allow(clippy::too_many_arguments)]
#[allow(clippy::too_many_arguments)]
fn expand_node(
    ctx: &mut GraphCtx<'_>,
    cur: &NodeKey,
    is_in: bool,
    mask: &EdgeMask,
    allowed: &Option<HashSet<String>>,
    allow_cross: bool,
    scope_key: &str,
    include_heuristic: bool,
    max_fanout: usize,
) -> (Vec<CandidateEdge>, bool, bool) {
    let mut out = CappedEdges::new(max_fanout);
    let mut legacy_fallback_used = false;
    let mut truncated = false;
    let import_scan_budget = max_fanout
        .saturating_mul(16)
        .clamp(IMPORT_EXPANSION_MIN_POSTINGS, IMPORT_EXPANSION_MAX_POSTINGS);

    let Some((doc, local)) = ctx.doc_by_key(cur) else {
        return (Vec::new(), false, false);
    };
    let graph = doc.graph.clone();

    if is_in {
        if (mask.calls || mask.refs || mask.types || mask.values || mask.inheritance)
            && local != LOCAL_MODULE
        {
            if let Some(cur_sn) = doc.symbol_node(ctx.engine, local) {
                let labels = mask.ref_kind_labels();
                let summary = collect_incoming_cached(
                    ctx,
                    cur,
                    &cur_sn,
                    allowed,
                    &labels,
                    false,
                    include_heuristic,
                    allowed,
                    allow_cross,
                    scope_key,
                );
                truncated |= summary.truncated;
                for h in &summary.hits {
                    if !mask.allows_ref_label(&h.ref_kind) {
                        continue;
                    }
                    if h.legacy {
                        legacy_fallback_used = true;
                    }
                    out.push(CandidateEdge {
                        neighbor: h.neighbor_key.clone(),
                        src: h.neighbor_key.clone(),
                        dst: cur.clone(),
                        edge_type: canonical_edge_type_for_label(&h.ref_kind).to_string(),
                        ref_kind: h.ref_kind.clone(),
                        repo: h.repo.clone(),
                        path: h.path.clone(),
                        line: h.line,
                        col: h.col,
                        resolved_by: h.resolved_by.clone(),
                        confidence: h.confidence,
                    });
                }
            }
        }

        if mask.containment && local != LOCAL_MODULE {
            if let Some(gl) = &graph {
                if let Some(p) = effective_parent_local(gl, local) {
                    if p != local {
                        out.push(CandidateEdge {
                            neighbor: doc.graph_node_key(p),
                            src: doc.graph_node_key(p),
                            dst: cur.clone(),
                            edge_type: "containment".to_string(),
                            ref_kind: "contain".to_string(),
                            repo: doc.repo.clone(),
                            path: doc.path.clone(),
                            line: gl
                                .nodes
                                .get(local as usize)
                                .map(|n| n.start_line)
                                .unwrap_or(1),
                            col: gl.nodes.get(local as usize).map(|n| n.col).unwrap_or(0),
                            resolved_by: "structural".to_string(),
                            confidence: 1.0,
                        });
                    }
                } else {
                    let mk = NodeKey {
                        repo: doc.repo.clone(),
                        path: doc.path.clone(),
                        local: LOCAL_MODULE,
                    };
                    out.push(CandidateEdge {
                        neighbor: mk.clone(),
                        src: mk,
                        dst: cur.clone(),
                        edge_type: "containment".to_string(),
                        ref_kind: "contain".to_string(),
                        repo: doc.repo.clone(),
                        path: doc.path.clone(),
                        line: doc
                            .graph
                            .as_ref()
                            .and_then(|g| g.nodes.get(local as usize))
                            .map(|n| n.start_line)
                            .unwrap_or(1),
                        col: 0,
                        resolved_by: "structural".to_string(),
                        confidence: 1.0,
                    });
                }
            } else if let Some(oi) = cur.outline_idx() {
                let parents = legacy_parents(&doc.outline);
                let plocal = parents
                    .get(oi)
                    .and_then(|p| *p)
                    .map(|i| LOCAL_LEGACY_FLAG | i as u32)
                    .unwrap_or(LOCAL_MODULE);
                let pk = NodeKey {
                    repo: doc.repo.clone(),
                    path: doc.path.clone(),
                    local: plocal,
                };
                out.push(CandidateEdge {
                    neighbor: pk.clone(),
                    src: pk,
                    dst: cur.clone(),
                    edge_type: "containment".to_string(),
                    ref_kind: "contain".to_string(),
                    repo: doc.repo.clone(),
                    path: doc.path.clone(),
                    line: doc.outline[oi].start_line,
                    col: 0,
                    resolved_by: "structural".to_string(),
                    confidence: 0.9,
                });
                legacy_fallback_used = true;
            }
        }

        if mask.imports {
            let mut examined = 0usize;
            let mut seen_triples: HashSet<(usize, u32, u32)> = HashSet::new();
            for key in module_keys_for_path(&cur.path, &cur.repo) {
                for (si, docid, imp_idx) in ctx.set.import_postings(&key) {
                    // Budget raw import-posting work BEFORE doc loads,
                    // module resolution or `out` pushes; dedup `(si, docid,
                    // imp_idx)` across module key variants before verifying.
                    examined += 1;
                    if examined > import_scan_budget {
                        truncated = true;
                        break;
                    }
                    if !seen_triples.insert((si, docid, imp_idx)) {
                        continue;
                    }
                    let Some(dm) = ctx.set.doc(si, docid) else {
                        continue;
                    };
                    let srepo = source_repo_of(ctx.set, si, &dm);
                    if !repo_allowed(&srepo, allowed) {
                        continue;
                    }
                    let Some(idoc) = ctx.doc(si, docid) else {
                        continue;
                    };
                    let Some(gl) = &idoc.graph else { continue };
                    let Some(imp) = gl.imports.get(imp_idx as usize) else {
                        continue;
                    };
                    let mods = ctx.module_docs_cached(
                        &idoc.repo,
                        &idoc.path,
                        idoc.lang,
                        &imp.module,
                        &imp.imported_name,
                        allow_cross,
                    );
                    if !mods.iter().any(|m| m.si == doc.si && m.docid == doc.docid) {
                        continue;
                    }
                    let src_mk = NodeKey {
                        repo: idoc.repo.clone(),
                        path: idoc.path.clone(),
                        local: LOCAL_MODULE,
                    };
                    out.push(CandidateEdge {
                        neighbor: src_mk.clone(),
                        src: src_mk,
                        dst: cur.clone(),
                        edge_type: "imports".to_string(),
                        ref_kind: "import".to_string(),
                        repo: idoc.repo.clone(),
                        path: idoc.path.clone(),
                        line: imp.line,
                        col: imp.col,
                        resolved_by: "import".to_string(),
                        confidence: 0.9,
                    });
                }
                if examined > import_scan_budget {
                    break;
                }
            }
        }

        let (items, tr) = out.finish(truncated);
        return (items, tr, legacy_fallback_used);
    }

    // Outgoing direction from `cur`.
    if local != LOCAL_MODULE && graph.is_none() {
        legacy_fallback_used = true;
    }

    if let Some(gl) = &graph {
        if mask.calls || mask.refs || mask.types || mask.values || mask.inheritance {
            for (ri, r) in gl.refs.iter().enumerate() {
                if !mask.allows_ref(r.kind) {
                    continue;
                }
                let source_matches = if local == LOCAL_MODULE {
                    r.from_local.is_none()
                } else if r.from_local == Some(local) {
                    true
                } else {
                    matches!(r.kind, RefKind::Inherit | RefKind::Implement)
                        && r.from_local.and_then(|fl| impl_target_local(gl, fl)) == Some(local)
                };
                if !source_matches {
                    continue;
                }
                let resolved = ctx.resolve_ref(
                    &doc,
                    ri as u32,
                    r,
                    allowed,
                    allow_cross,
                    include_heuristic,
                    scope_key,
                );
                for (tk, by, conf) in resolved.iter() {
                    if by == "heuristic" && !include_heuristic {
                        continue;
                    }
                    out.push(CandidateEdge {
                        neighbor: tk.clone(),
                        src: cur.clone(),
                        dst: tk.clone(),
                        edge_type: canonical_edge_type_for_ref(r.kind).to_string(),
                        ref_kind: r.kind.name().to_string(),
                        repo: doc.repo.clone(),
                        path: doc.path.clone(),
                        line: r.line,
                        col: r.col,
                        resolved_by: by.clone(),
                        confidence: *conf,
                    });
                }
            }
        }

        if mask.containment {
            for (ci, n) in gl.nodes.iter().enumerate() {
                let parent_match = if local == LOCAL_MODULE {
                    effective_parent_local(gl, ci as u32).is_none()
                } else {
                    effective_parent_local(gl, ci as u32) == Some(local)
                };
                if !parent_match || ci as u32 == local {
                    continue;
                }
                let ck = doc.graph_node_key(ci as u32);
                out.push(CandidateEdge {
                    neighbor: ck.clone(),
                    src: cur.clone(),
                    dst: ck,
                    edge_type: "containment".to_string(),
                    ref_kind: "contain".to_string(),
                    repo: doc.repo.clone(),
                    path: doc.path.clone(),
                    line: n.start_line,
                    col: n.col,
                    resolved_by: "structural".to_string(),
                    confidence: 1.0,
                });
            }
        }

        if mask.imports {
            let mut examined_out = 0usize;
            for imp in &gl.imports {
                if examined_out >= import_scan_budget {
                    truncated = true;
                    break;
                }
                examined_out += 1;
                let mods = ctx.module_docs_cached(
                    &doc.repo,
                    &doc.path,
                    doc.lang,
                    &imp.module,
                    &imp.imported_name,
                    allow_cross,
                );
                for m in mods.iter() {
                    if !repo_allowed(&m.repo, allowed) {
                        continue;
                    }
                    let dst_mk = NodeKey {
                        repo: m.repo.clone(),
                        path: m.path.clone(),
                        local: LOCAL_MODULE,
                    };
                    out.push(CandidateEdge {
                        neighbor: dst_mk.clone(),
                        src: cur.clone(),
                        dst: dst_mk,
                        edge_type: "imports".to_string(),
                        ref_kind: "import".to_string(),
                        repo: doc.repo.clone(),
                        path: doc.path.clone(),
                        line: imp.line,
                        col: imp.col,
                        resolved_by: "import".to_string(),
                        confidence: 0.9,
                    });
                }
            }
        }
    } else {
        // Legacy outline containment + name-based call fallback.
        if let Some(oi) = cur.outline_idx().filter(|_| mask.containment) {
            let parents = legacy_parents(&doc.outline);
            for (ci, p) in parents.iter().enumerate() {
                if *p == Some(oi) && ci != oi {
                    let ck = NodeKey {
                        repo: doc.repo.clone(),
                        path: doc.path.clone(),
                        local: LOCAL_LEGACY_FLAG | ci as u32,
                    };
                    out.push(CandidateEdge {
                        neighbor: ck.clone(),
                        src: cur.clone(),
                        dst: ck,
                        edge_type: "containment".to_string(),
                        ref_kind: "contain".to_string(),
                        repo: doc.repo.clone(),
                        path: doc.path.clone(),
                        line: doc.outline[ci].start_line,
                        col: 0,
                        resolved_by: "structural".to_string(),
                        confidence: 0.9,
                    });
                }
            }
        } else if local == LOCAL_MODULE && mask.containment {
            let parents = legacy_parents(&doc.outline);
            for (ci, p) in parents.iter().enumerate() {
                if p.is_none() {
                    let ck = NodeKey {
                        repo: doc.repo.clone(),
                        path: doc.path.clone(),
                        local: LOCAL_LEGACY_FLAG | ci as u32,
                    };
                    out.push(CandidateEdge {
                        neighbor: ck.clone(),
                        src: cur.clone(),
                        dst: ck,
                        edge_type: "containment".to_string(),
                        ref_kind: "contain".to_string(),
                        repo: doc.repo.clone(),
                        path: doc.path.clone(),
                        line: doc.outline[ci].start_line,
                        col: 0,
                        resolved_by: "structural".to_string(),
                        confidence: 0.9,
                    });
                }
            }
        }
        if local != LOCAL_MODULE && (mask.calls || mask.refs) {
            let mut seen_calls: HashSet<NodeKey> = HashSet::new();
            for (tk, ln, cl) in outgoing_legacy_calls(ctx, &doc, local, allowed) {
                if !seen_calls.insert(tk.clone()) {
                    continue;
                }
                out.push(CandidateEdge {
                    neighbor: tk.clone(),
                    src: cur.clone(),
                    dst: tk,
                    edge_type: "calls".to_string(),
                    ref_kind: "call".to_string(),
                    repo: doc.repo.clone(),
                    path: doc.path.clone(),
                    line: ln,
                    col: cl,
                    resolved_by: "legacy".to_string(),
                    confidence: 0.5,
                });
            }
            if !out.is_empty() {
                legacy_fallback_used = true;
            }
        }
    }

    let (items, tr) = out.finish(truncated);
    (items, tr, legacy_fallback_used)
}

impl Engine {
    /// Bounded deterministic BFS over typed graph edges and node identities.
    pub fn graph_traverse(
        &self,
        starts: &[GraphSelector],
        current: Option<&str>,
        opts: &GraphTraverseOptions,
    ) -> GraphTraverseResult {
        let t0 = Instant::now();
        let mut ctx = GraphCtx::new(self);
        let mask = EdgeMask::from_list(&opts.edge_types);
        let dir_norm = opts.direction.trim().to_ascii_lowercase();
        let is_in = !matches!(
            dir_norm.as_str(),
            "out" | "outgoing" | "forward" | "callees"
        );
        let scope_norm = opts.scope.trim().to_ascii_lowercase();

        // Hard ceilings (shared with MCP via public constants). Normal
        // defaults sit well below these so default results are unchanged.
        let depth_eff = opts.depth.min(MAX_TRAVERSE_DEPTH);
        let max_nodes_opt = opts.max_nodes.min(MAX_TRAVERSE_NODES);
        let max_edges_eff = opts.max_edges.min(MAX_TRAVERSE_EDGES);
        let max_fanout_eff = opts.max_fanout.min(MAX_TRAVERSE_FANOUT);
        let limit_eff = opts.limit.min(MAX_TRAVERSE_LIMIT);
        let starts_take = MAX_TRAVERSE_STARTS.min(MAX_TRAVERSE_NODES);
        let args_clamped = opts.depth > depth_eff
            || opts.max_nodes > max_nodes_opt
            || opts.max_edges > max_edges_eff
            || opts.max_fanout > max_fanout_eff
            || opts.limit > limit_eff
            || starts.len() > starts_take;

        let mut start_nodes: Vec<(NodeKey, SymbolNode)> = Vec::new();
        let mut unresolved_starts: Vec<GraphSelector> = Vec::new();
        let mut seen_start_keys: HashSet<NodeKey> = HashSet::new();
        for sel in starts.iter().take(starts_take) {
            let out = resolve_selector_inner(&mut ctx, sel, current, DEFAULT_CANDIDATE_LIMIT);
            if let (Some(k), Some(sn)) = (out.key, out.symbol) {
                if seen_start_keys.insert(k.clone()) {
                    start_nodes.push((k, sn));
                }
            } else {
                unresolved_starts.push(sel.clone());
            }
        }

        let start_repos: HashSet<String> =
            start_nodes.iter().map(|(_, sn)| sn.repo.clone()).collect();
        let start_ids: HashSet<String> = start_nodes.iter().map(|(_, sn)| sn.id.clone()).collect();
        let starts_sn: Vec<SymbolNode> = start_nodes.iter().map(|(_, sn)| sn.clone()).collect();

        let mut node_depths: HashMap<NodeKey, u32> = HashMap::new();
        let mut node_witness: HashMap<NodeKey, (String, String, u32, u32, String, f32)> =
            HashMap::new();
        for (k, sn) in &start_nodes {
            node_depths.insert(k.clone(), 0);
            node_witness.insert(
                k.clone(),
                (
                    sn.repo.clone(),
                    sn.path.clone(),
                    sn.start_line,
                    sn.col,
                    "start".to_string(),
                    1.0,
                ),
            );
        }
        let max_nodes_eff = max_nodes_opt.max(start_nodes.len());
        let mut all_edges: Vec<GraphTraverseEdge> = Vec::new();
        let mut seen_edges: HashSet<(NodeKey, NodeKey, String, String, String, String, u32, u32)> =
            HashSet::new();
        let mut id_cache: HashMap<NodeKey, String> = HashMap::new();
        for (k, sn) in &start_nodes {
            id_cache.insert(k.clone(), sn.id.clone());
        }

        let mut frontier: Vec<NodeKey> = start_nodes.iter().map(|(k, _)| k.clone()).collect();
        frontier.sort();
        let mut truncated = args_clamped;
        let mut legacy_used = start_nodes.iter().any(|(_, sn)| !sn.graph_backed);

        'bfs: for hop in 1..=depth_eff {
            if frontier.is_empty() {
                break;
            }
            let mut next_frontier: Vec<NodeKey> = Vec::new();
            for cur in &frontier {
                let (allowed, allow_cross, scope_key): (Option<HashSet<String>>, bool, String) =
                    match scope_norm.as_str() {
                        "all" => (None, true, "all".to_string()),
                        "current" => {
                            let cr = current.unwrap_or(&cur.repo).to_string();
                            (
                                Some(HashSet::from([cr])),
                                false,
                                format!("current:{}", current.unwrap_or(&cur.repo)),
                            )
                        }
                        "repo" => (
                            Some(HashSet::from([cur.repo.clone()])),
                            false,
                            format!("repo:{}", cur.repo),
                        ),
                        _ => (
                            Some(start_repos.clone()),
                            false,
                            format!("start_repos:{start_repos:?}"),
                        ),
                    };
                let (mut cands, exp_trunc, exp_legacy) = expand_node(
                    &mut ctx,
                    cur,
                    is_in,
                    &mask,
                    &allowed,
                    allow_cross,
                    &scope_key,
                    opts.include_heuristic,
                    max_fanout_eff,
                );
                truncated |= exp_trunc;
                legacy_used |= exp_legacy;

                cands.sort_by(|a, b| {
                    (
                        &a.neighbor,
                        &a.edge_type,
                        &a.ref_kind,
                        &a.path,
                        a.line,
                        a.col,
                    )
                        .cmp(&(
                            &b.neighbor,
                            &b.edge_type,
                            &b.ref_kind,
                            &b.path,
                            b.line,
                            b.col,
                        ))
                });
                let mut local_seen: HashSet<(NodeKey, NodeKey, String, String, String, u32, u32)> =
                    HashSet::new();
                cands.retain(|c| {
                    local_seen.insert((
                        c.src.clone(),
                        c.dst.clone(),
                        c.edge_type.clone(),
                        c.ref_kind.clone(),
                        c.path.clone(),
                        c.line,
                        c.col,
                    ))
                });

                if cands.len() > max_fanout_eff {
                    truncated = true;
                    cands.truncate(max_fanout_eff);
                }

                for c in cands {
                    let neighbor_known = node_depths.contains_key(&c.neighbor);
                    if !neighbor_known && node_depths.len() >= max_nodes_eff {
                        truncated = true;
                        continue;
                    }

                    let src_id = match id_cache.get(&c.src) {
                        Some(id) => id.clone(),
                        None => match ctx.symbol_node(&c.src) {
                            Some(sn) => {
                                id_cache.insert(c.src.clone(), sn.id.clone());
                                sn.id
                            }
                            None => continue,
                        },
                    };
                    let dst_id = match id_cache.get(&c.dst) {
                        Some(id) => id.clone(),
                        None => match ctx.symbol_node(&c.dst) {
                            Some(sn) => {
                                id_cache.insert(c.dst.clone(), sn.id.clone());
                                sn.id
                            }
                            None => continue,
                        },
                    };

                    let dedup_key = (
                        c.src.clone(),
                        c.dst.clone(),
                        c.edge_type.clone(),
                        c.ref_kind.clone(),
                        c.repo.clone(),
                        c.path.clone(),
                        c.line,
                        c.col,
                    );
                    if seen_edges.contains(&dedup_key) {
                        continue;
                    }
                    if all_edges.len() >= max_edges_eff {
                        truncated = true;
                        break 'bfs;
                    }
                    seen_edges.insert(dedup_key);
                    let eid = edge_id(
                        &src_id,
                        &dst_id,
                        &c.edge_type,
                        &c.repo,
                        &c.path,
                        c.line,
                        c.col,
                    );
                    all_edges.push(GraphTraverseEdge {
                        id: eid,
                        src: src_id,
                        dst: dst_id,
                        edge_type: c.edge_type,
                        ref_kind: c.ref_kind,
                        depth: hop,
                        repo: c.repo.clone(),
                        path: c.path.clone(),
                        line: c.line,
                        col: c.col,
                        resolved_by: c.resolved_by.clone(),
                        confidence: c.confidence,
                    });
                    if c.resolved_by == "legacy" {
                        legacy_used = true;
                    }

                    if !neighbor_known {
                        node_depths.insert(c.neighbor.clone(), hop);
                        node_witness.insert(
                            c.neighbor.clone(),
                            (
                                c.repo.clone(),
                                c.path.clone(),
                                c.line,
                                c.col,
                                c.resolved_by.clone(),
                                c.confidence,
                            ),
                        );
                        next_frontier.push(c.neighbor);
                    }
                }
            }
            next_frontier.sort();
            next_frontier.dedup();
            frontier = next_frontier;
        }

        let mut sorted_node_keys: Vec<NodeKey> = node_depths.keys().cloned().collect();
        sorted_node_keys.sort();
        let mut all_nodes_by_id: HashMap<String, GraphTraverseNode> = HashMap::new();
        for k in &sorted_node_keys {
            let Some(sn) = ctx.symbol_node(k) else {
                continue;
            };
            let depth = node_depths.get(k).copied().unwrap_or(0);
            let w = node_witness.get(k).cloned().unwrap_or_else(|| {
                (
                    sn.repo.clone(),
                    sn.path.clone(),
                    sn.start_line,
                    sn.col,
                    "start".to_string(),
                    1.0,
                )
            });
            let node = GraphTraverseNode {
                id: sn.id.clone(),
                reference: sn.reference.clone(),
                repo: sn.repo,
                path: sn.path,
                name: sn.name,
                qualified_name: sn.qualified_name,
                kind: sn.kind,
                module: sn.module,
                start_line: sn.start_line,
                end_line: sn.end_line,
                col: sn.col,
                end_col: sn.end_col,
                signature: sn.signature,
                param_count: sn.param_count,
                graph_backed: sn.graph_backed,
                depth,
                witness_repo: w.0,
                witness_path: w.1,
                witness_line: w.2,
                witness_col: w.3,
                resolved_by: w.4,
                confidence: w.5,
            };
            all_nodes_by_id.insert(sn.id, node);
        }

        all_edges.sort_by(|a, b| {
            (
                a.depth,
                &a.src,
                &a.dst,
                &a.edge_type,
                &a.ref_kind,
                &a.repo,
                &a.path,
                a.line,
                a.col,
            )
                .cmp(&(
                    b.depth,
                    &b.src,
                    &b.dst,
                    &b.edge_type,
                    &b.ref_kind,
                    &b.repo,
                    &b.path,
                    b.line,
                    b.col,
                ))
        });

        let mut by_edge_type: BTreeMap<String, usize> = BTreeMap::new();
        for e in &all_edges {
            *by_edge_type.entry(e.edge_type.clone()).or_insert(0) += 1;
        }
        let total_edges = all_edges.len();
        let total_nodes = all_nodes_by_id.len();

        let offset = opts.offset.min(total_edges);
        let end = offset.saturating_add(limit_eff).min(total_edges);
        let edges: Vec<GraphTraverseEdge> = if limit_eff == 0 {
            Vec::new()
        } else {
            all_edges[offset..end].to_vec()
        };

        let mut page_ids: HashSet<String> = start_ids.clone();
        for e in &edges {
            page_ids.insert(e.src.clone());
            page_ids.insert(e.dst.clone());
        }
        let mut nodes: Vec<GraphTraverseNode> = all_nodes_by_id
            .into_iter()
            .filter(|(id, _)| page_ids.contains(id))
            .map(|(_, n)| n)
            .collect();
        nodes.sort_by(|a, b| (a.depth, &a.id).cmp(&(b.depth, &b.id)));

        let returned_edges = edges.len();
        let has_more = limit_eff > 0 && offset.saturating_add(returned_edges) < total_edges;
        let next_offset = if has_more {
            Some(offset + returned_edges)
        } else {
            None
        };
        let returned_nodes = nodes.len();

        GraphTraverseResult {
            starts: starts_sn,
            unresolved_starts,
            nodes,
            edges,
            counts: GraphTraverseCounts {
                nodes: returned_nodes,
                edges: returned_edges,
                total_nodes,
                total_edges,
                by_edge_type,
            },
            truncated,
            fallback_used: legacy_used,
            took_ms: t0.elapsed().as_millis() as u64,
            next_offset,
            has_more,
        }
    }
}

#[cfg(test)]
mod tests;
