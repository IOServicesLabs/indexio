use std::collections::{BTreeSet, HashMap, HashSet, VecDeque};
use std::fmt;

use serde::{Deserialize, Serialize};

use crate::adapter::{ServiceGraphView, ViewToken};
use crate::codec::fnv1a64;
use crate::extract::clean_di_key;
use crate::matching::{MatchResult, MatchStatus};
use crate::model::{
    ConfigDirection, DiDirection, HttpDirection, Precision, RpcDirection, RpcProtocol, ServiceFact,
    SqlDirection, SqlOperation,
};
use crate::normalize::{
    normalize_config_key, normalize_route_method, normalize_route_path, normalize_service_name,
    normalize_table_name,
};

pub const HARD_MAX_MCP_LIMIT: usize = 500;
pub const HARD_MAX_MATCH_CANDIDATES: usize = 1_000;
pub const HARD_MAX_TRACE_DEPTH: usize = 16;
pub const HARD_MAX_TRACE_NODES: usize = 2_000;
pub const HARD_MAX_TRACE_EDGES: usize = 4_000;
pub const HARD_MAX_TRACE_STARTS: usize = 64;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct QueryBounds {
    pub default_limit: usize,
    pub max_limit: usize,
    pub max_scan_facts: usize,
    pub max_total_matches: usize,
    pub max_offset: usize,
    pub max_match_candidates: usize,
    pub max_trace_depth: usize,
    pub max_trace_nodes: usize,
    pub max_trace_edges: usize,
    pub max_trace_starts: usize,
    pub max_trace_neighbors_per_node: usize,
}

impl Default for QueryBounds {
    fn default() -> Self {
        Self {
            default_limit: 50,
            max_limit: 200,
            max_scan_facts: 200_000,
            max_total_matches: 50_000,
            max_offset: 100_000,
            max_match_candidates: 200,
            max_trace_depth: 8,
            max_trace_nodes: 500,
            max_trace_edges: 1_000,
            max_trace_starts: 32,
            max_trace_neighbors_per_node: 64,
        }
    }
}

impl QueryBounds {
    pub fn clamped(self) -> Self {
        let max_limit = self.max_limit.clamp(1, HARD_MAX_MCP_LIMIT);
        Self {
            default_limit: self.default_limit.clamp(1, max_limit),
            max_limit,
            max_scan_facts: self.max_scan_facts.clamp(1, 2_000_000),
            max_total_matches: self.max_total_matches.clamp(1, 1_000_000),
            max_offset: self.max_offset.min(1_000_000),
            max_match_candidates: self
                .max_match_candidates
                .clamp(1, HARD_MAX_MATCH_CANDIDATES),
            max_trace_depth: self.max_trace_depth.clamp(1, HARD_MAX_TRACE_DEPTH),
            max_trace_nodes: self.max_trace_nodes.clamp(1, HARD_MAX_TRACE_NODES),
            max_trace_edges: self.max_trace_edges.clamp(1, HARD_MAX_TRACE_EDGES),
            max_trace_starts: self.max_trace_starts.clamp(1, HARD_MAX_TRACE_STARTS),
            max_trace_neighbors_per_node: self.max_trace_neighbors_per_node.clamp(1, 1_024),
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PageRequest {
    #[serde(default)]
    pub limit: Option<usize>,
    #[serde(default)]
    pub cursor: Option<String>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RouteLookupQuery {
    #[serde(default)]
    pub direction: Option<HttpDirection>,
    #[serde(default)]
    pub method: Option<String>,
    /// Canonical route path exact match (for example `/users/{}`).
    #[serde(default)]
    pub path: Option<String>,
    #[serde(default)]
    pub path_contains: Option<String>,
    #[serde(default)]
    pub host: Option<String>,
    #[serde(default)]
    pub repo: Option<String>,
    #[serde(default)]
    pub file_prefix: Option<String>,
    #[serde(default, flatten)]
    pub page: PageRequest,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RpcLookupQuery {
    #[serde(default)]
    pub direction: Option<RpcDirection>,
    #[serde(default)]
    pub protocol: Option<RpcProtocol>,
    #[serde(default)]
    pub service: Option<String>,
    #[serde(default)]
    pub method: Option<String>,
    #[serde(default)]
    pub repo: Option<String>,
    #[serde(default)]
    pub file_prefix: Option<String>,
    #[serde(default, flatten)]
    pub page: PageRequest,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiLookupQuery {
    #[serde(default)]
    pub direction: Option<DiDirection>,
    #[serde(default)]
    pub key: Option<String>,
    #[serde(default)]
    pub implementation: Option<String>,
    #[serde(default)]
    pub qualifier: Option<String>,
    #[serde(default)]
    pub repo: Option<String>,
    #[serde(default)]
    pub file_prefix: Option<String>,
    #[serde(default, flatten)]
    pub page: PageRequest,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConfigLookupQuery {
    #[serde(default)]
    pub direction: Option<ConfigDirection>,
    #[serde(default)]
    pub key: Option<String>,
    #[serde(default)]
    pub env_key: Option<String>,
    #[serde(default)]
    pub repo: Option<String>,
    #[serde(default)]
    pub file_prefix: Option<String>,
    #[serde(default, flatten)]
    pub page: PageRequest,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SqlLookupQuery {
    #[serde(default)]
    pub direction: Option<SqlDirection>,
    #[serde(default)]
    pub operation: Option<SqlOperation>,
    #[serde(default)]
    pub table: Option<String>,
    #[serde(default)]
    pub repo: Option<String>,
    #[serde(default)]
    pub file_prefix: Option<String>,
    #[serde(default, flatten)]
    pub page: PageRequest,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FactView {
    pub fact_id: String,
    pub content_id: Option<String>,
    pub fact: ServiceFact,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Page<T> {
    pub items: Vec<T>,
    pub limit: usize,
    pub offset: usize,
    pub total: usize,
    /// True when `total` stopped at a scan cap and is only a lower bound.
    pub total_is_lower_bound: bool,
    pub has_more: bool,
    pub next_cursor: Option<String>,
    /// True when additional matches were omitted by scan/total budgets.
    pub results_truncated: bool,
    pub view: ViewToken,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MatchCandidateView {
    pub fact_id: String,
    pub content_id: Option<String>,
    pub score: u32,
    pub reasons: Vec<String>,
    pub fact: ServiceFact,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MatchResponse {
    pub view: ViewToken,
    pub source: Option<FactView>,
    pub relation: Option<String>,
    pub supported_source: bool,
    pub status: MatchStatus,
    /// Matching graph relations are textual/heuristic unless supplied by a separate precise engine.
    pub precision: Precision,
    pub compatible_count: usize,
    pub candidates: Vec<MatchCandidateView>,
    pub candidates_truncated: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum MatchTargetsQuery {
    Http {
        method: String,
        path: String,
        #[serde(default)]
        host: Option<String>,
    },
    Rpc {
        service: String,
        #[serde(default)]
        method: Option<String>,
    },
    DependencyInjection {
        key: String,
        #[serde(default)]
        qualifier: Option<String>,
    },
    Config {
        key: String,
        #[serde(default)]
        env_key: Option<String>,
    },
    Sql {
        table: String,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TraceEdgeKind {
    HttpClientToServer,
    RpcClientToService,
    RpcServerToDefinition,
    DiConsumerToProvider,
    ConfigConsumerToProducer,
    SqlReaderToWriter,
    /// Non-causal file co-occurrence, included only when explicitly requested.
    SameFileCooccurrence,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TraceOptions {
    pub max_depth: usize,
    pub max_nodes: usize,
    pub max_edges: usize,
    pub max_neighbors_per_node: usize,
    /// Expand facts in the same file. These edges are always `Heuristic` and non-causal.
    pub include_same_file: bool,
}

impl Default for TraceOptions {
    fn default() -> Self {
        Self {
            max_depth: 4,
            max_nodes: 100,
            max_edges: 200,
            max_neighbors_per_node: 64,
            include_same_file: false,
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TraceRequest {
    pub fact_ids: Vec<String>,
    #[serde(default)]
    pub options: TraceOptions,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TraceNode {
    pub fact_id: String,
    pub content_id: Option<String>,
    pub depth: usize,
    pub fact: ServiceFact,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TraceEdge {
    pub source_fact_id: String,
    pub target_fact_id: String,
    pub kind: TraceEdgeKind,
    /// Heuristic for graph matching and file co-occurrence edges.
    pub precision: Precision,
    pub reasons: Vec<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TraceTruncationReason {
    DepthLimit,
    NodeBudget,
    EdgeBudget,
    NeighborBudget,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TraceResponse {
    pub view: ViewToken,
    pub precision: Precision,
    pub nodes: Vec<TraceNode>,
    pub edges: Vec<TraceEdge>,
    pub depth_reached: usize,
    pub truncated: bool,
    pub truncation_reasons: Vec<TraceTruncationReason>,
    pub missing_start_ids: Vec<String>,
    pub options: TraceOptions,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub enum QueryError {
    InvalidLimit,
    InvalidCursor,
    InvalidFactId,
    FactNotFound,
    TooManyTraceStarts { max: usize },
    Serialization(String),
}

impl fmt::Display for QueryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidLimit => write!(f, "page limit must be at least 1"),
            Self::InvalidCursor => {
                write!(f, "invalid cursor, or cursor belongs to another view/query")
            }
            Self::InvalidFactId => write!(f, "invalid fact_id"),
            Self::FactNotFound => write!(f, "fact_id not found in this view"),
            Self::TooManyTraceStarts { max } => {
                write!(f, "trace start count exceeds limit {max}")
            }
            Self::Serialization(message) => write!(f, "query serialization failed: {message}"),
        }
    }
}

impl std::error::Error for QueryError {}

impl ServiceGraphView {
    pub fn lookup_routes(&self, query: &RouteLookupQuery) -> Result<Page<FactView>, QueryError> {
        let mut identity = query.clone();
        identity.page = PageRequest::default();
        let method = query.method.as_deref().map(normalize_route_method);
        let canonical_path = query.path.as_deref().map(normalize_route_path);
        let host = query.host.as_deref().map(normalize_host);
        self.page_facts("route_lookup", &identity, &query.page, |fact| {
            let ServiceFact::HttpRoute(f) = fact else {
                return false;
            };
            file_scope_matches(
                &f.meta.location.repo,
                &f.meta.location.path,
                query.repo.as_deref(),
                query.file_prefix.as_deref(),
            ) && query.direction.is_none_or(|d| f.direction == d)
                && method.as_ref().is_none_or(|m| &f.method == m)
                && canonical_path.as_ref().is_none_or(|p| &f.path == p)
                && query
                    .path_contains
                    .as_ref()
                    .is_none_or(|s| f.path.contains(s.as_str()) || f.raw_path.contains(s.as_str()))
                && host.as_ref().is_none_or(|h| {
                    f.host
                        .as_deref()
                        .is_some_and(|fh| fh.eq_ignore_ascii_case(h))
                })
        })
    }

    pub fn lookup_rpc(&self, query: &RpcLookupQuery) -> Result<Page<FactView>, QueryError> {
        let mut identity = query.clone();
        identity.page = PageRequest::default();
        let service = query.service.as_deref().map(normalize_service_name);
        self.page_facts("rpc_lookup", &identity, &query.page, |fact| {
            let ServiceFact::Rpc(f) = fact else {
                return false;
            };
            let service_match = service.as_ref().is_none_or(|s| {
                if s.contains('.') {
                    &f.service == s
                } else {
                    let short = f.service.rsplit('.').next().unwrap_or(&f.service);
                    &f.service == s || short == s
                }
            });
            file_scope_matches(
                &f.meta.location.repo,
                &f.meta.location.path,
                query.repo.as_deref(),
                query.file_prefix.as_deref(),
            ) && query.direction.is_none_or(|d| f.direction == d)
                && query.protocol.is_none_or(|p| f.protocol == p)
                && service_match
                && query
                    .method
                    .as_ref()
                    .is_none_or(|m| f.method.as_deref() == Some(m.as_str()))
        })
    }

    pub fn lookup_di(&self, query: &DiLookupQuery) -> Result<Page<FactView>, QueryError> {
        let mut identity = query.clone();
        identity.page = PageRequest::default();
        let key = query.key.as_deref().map(clean_di_key);
        self.page_facts("di_lookup", &identity, &query.page, |fact| {
            let ServiceFact::DependencyInjection(f) = fact else {
                return false;
            };
            file_scope_matches(
                &f.meta.location.repo,
                &f.meta.location.path,
                query.repo.as_deref(),
                query.file_prefix.as_deref(),
            ) && query.direction.is_none_or(|d| f.direction == d)
                && key.as_ref().is_none_or(|k| &clean_di_key(&f.key) == k)
                && query
                    .implementation
                    .as_ref()
                    .is_none_or(|i| f.implementation.as_deref() == Some(i.as_str()))
                && query
                    .qualifier
                    .as_ref()
                    .is_none_or(|q| f.qualifier.as_deref() == Some(q.as_str()))
        })
    }

    pub fn lookup_config(&self, query: &ConfigLookupQuery) -> Result<Page<FactView>, QueryError> {
        let mut identity = query.clone();
        identity.page = PageRequest::default();
        let key = query.key.as_deref().map(normalize_config_key);
        self.page_facts("config_lookup", &identity, &query.page, |fact| {
            let ServiceFact::Config(f) = fact else {
                return false;
            };
            file_scope_matches(
                &f.meta.location.repo,
                &f.meta.location.path,
                query.repo.as_deref(),
                query.file_prefix.as_deref(),
            ) && query.direction.is_none_or(|d| f.direction == d)
                && key.as_ref().is_none_or(|k| &f.key == k)
                && query.env_key.as_ref().is_none_or(|e| {
                    f.env_key
                        .as_deref()
                        .is_some_and(|fe| fe.eq_ignore_ascii_case(e))
                })
        })
    }

    pub fn lookup_sql(&self, query: &SqlLookupQuery) -> Result<Page<FactView>, QueryError> {
        let mut identity = query.clone();
        identity.page = PageRequest::default();
        let table = query.table.as_deref().map(normalize_table_name);
        self.page_facts("sql_lookup", &identity, &query.page, |fact| {
            let ServiceFact::Sql(f) = fact else {
                return false;
            };
            let table_match = table.as_ref().is_none_or(|t| {
                if t.contains('.') {
                    &f.table == t
                } else {
                    f.table == *t || f.table.rsplit('.').next().unwrap_or(&f.table) == t
                }
            });
            file_scope_matches(
                &f.meta.location.repo,
                &f.meta.location.path,
                query.repo.as_deref(),
                query.file_prefix.as_deref(),
            ) && query.direction.is_none_or(|d| f.direction == d)
                && query.operation.is_none_or(|o| f.operation == o)
                && table_match
        })
    }

    pub fn match_fact_id(&self, fact_id: &str) -> Result<MatchResponse, QueryError> {
        if fact_id.is_empty() || fact_id.len() > 128 {
            return Err(QueryError::InvalidFactId);
        }
        let Some(&index) = self.fact_indices_by_id.get(fact_id) else {
            return Err(QueryError::FactNotFound);
        };
        let source_fact = self.graph.fact(index);
        let relation = source_fact.and_then(relation_name);
        let supported = relation.is_some();
        let result = self.graph.match_at(index);
        Ok(self.build_match_response(Some(index), relation.map(str::to_string), supported, result))
    }

    pub fn match_targets(&self, query: &MatchTargetsQuery) -> Result<MatchResponse, QueryError> {
        let result = match query {
            MatchTargetsQuery::Http { method, path, host } => {
                self.graph.find_http_servers(method, path, host.as_deref())
            }
            MatchTargetsQuery::Rpc { service, method } => {
                self.graph.find_rpc_servers(service, method.as_deref())
            }
            MatchTargetsQuery::DependencyInjection { key, qualifier } => {
                self.graph.find_di_providers(key, qualifier.as_deref())
            }
            MatchTargetsQuery::Config { key, env_key } => {
                self.graph.find_config_producers(key, env_key.as_deref())
            }
            MatchTargetsQuery::Sql { table } => self.graph.find_sql_writers(table),
        };
        Ok(self.build_match_response(None, None, true, Some(result)))
    }

    pub fn trace(&self, request: &TraceRequest) -> Result<TraceResponse, QueryError> {
        let bounds = self.bounds.clamped();
        if request.fact_ids.len() > bounds.max_trace_starts {
            return Err(QueryError::TooManyTraceStarts {
                max: bounds.max_trace_starts,
            });
        }
        if request
            .fact_ids
            .iter()
            .any(|id| id.is_empty() || id.len() > 128)
        {
            return Err(QueryError::InvalidFactId);
        }
        let options = TraceOptions {
            max_depth: request.options.max_depth.clamp(1, bounds.max_trace_depth),
            max_nodes: request.options.max_nodes.clamp(1, bounds.max_trace_nodes),
            max_edges: request.options.max_edges.clamp(1, bounds.max_trace_edges),
            max_neighbors_per_node: request
                .options
                .max_neighbors_per_node
                .clamp(1, bounds.max_trace_neighbors_per_node),
            include_same_file: request.options.include_same_file,
        };

        let mut start_indices = Vec::new();
        let mut seen_starts = HashSet::new();
        let mut missing = BTreeSet::new();
        for id in &request.fact_ids {
            match self.fact_indices_by_id.get(id) {
                Some(&index) if seen_starts.insert(index) => start_indices.push(index),
                Some(_) => {}
                None => {
                    missing.insert(id.clone());
                }
            }
        }

        let file_index = if options.include_same_file {
            let mut map: HashMap<(String, String), Vec<usize>> = HashMap::new();
            for (index, fact) in self.graph.facts().iter().enumerate() {
                let loc = &fact.meta().location;
                map.entry((loc.repo.clone(), loc.path.clone()))
                    .or_default()
                    .push(index);
            }
            map
        } else {
            HashMap::new()
        };

        let mut nodes: Vec<(usize, usize)> = Vec::new();
        let mut node_depth: HashMap<usize, usize> = HashMap::new();
        let mut queue: VecDeque<(usize, usize)> = VecDeque::new();
        for index in start_indices {
            if nodes.len() >= options.max_nodes {
                break;
            }
            nodes.push((index, 0));
            node_depth.insert(index, 0);
            queue.push_back((index, 0));
        }
        let mut reasons = BTreeSet::new();
        if seen_starts.len() > nodes.len() {
            reasons.insert(TraceTruncationReason::NodeBudget);
        }

        let mut internal_edges: Vec<(usize, usize, TraceEdgeKind, Vec<String>)> = Vec::new();
        let mut edge_keys: HashSet<(usize, usize, TraceEdgeKind)> = HashSet::new();
        let mut depth_reached = 0usize;

        'bfs: while let Some((index, depth)) = queue.pop_front() {
            depth_reached = depth_reached.max(depth);
            let mut neighbors = self.trace_neighbors(index, &options, &file_index);
            neighbors.sort_by_key(|(target, kind, _)| (*target, *kind));
            neighbors.dedup_by(|a, b| a.0 == b.0 && a.1 == b.1);
            if neighbors.len() > options.max_neighbors_per_node {
                neighbors.truncate(options.max_neighbors_per_node);
                reasons.insert(TraceTruncationReason::NeighborBudget);
            }
            if depth >= options.max_depth {
                if !neighbors.is_empty() {
                    reasons.insert(TraceTruncationReason::DepthLimit);
                }
                continue;
            }
            for (target, kind, why) in neighbors {
                if internal_edges.len() >= options.max_edges {
                    reasons.insert(TraceTruncationReason::EdgeBudget);
                    break 'bfs;
                }
                if let std::collections::hash_map::Entry::Vacant(entry) = node_depth.entry(target) {
                    if nodes.len() >= options.max_nodes {
                        reasons.insert(TraceTruncationReason::NodeBudget);
                        continue;
                    }
                    nodes.push((target, depth + 1));
                    entry.insert(depth + 1);
                    queue.push_back((target, depth + 1));
                    depth_reached = depth_reached.max(depth + 1);
                }
                if edge_keys.insert((index, target, kind)) {
                    internal_edges.push((index, target, kind, why));
                }
            }
        }

        nodes.sort_by_key(|(index, _)| *index);
        internal_edges.sort_by_key(|(s, t, k, _)| (*s, *t, *k));
        let mut nodes_out = Vec::with_capacity(nodes.len());
        for (index, depth) in nodes {
            if let Some(fact) = self.graph.fact(index) {
                nodes_out.push(TraceNode {
                    fact_id: fact.stable_id(),
                    content_id: self.fact_content_id(index),
                    depth,
                    fact: fact.clone(),
                });
            }
        }
        let mut edges_out = Vec::with_capacity(internal_edges.len());
        for (s, t, kind, reasons_vec) in internal_edges {
            if let (Some(sf), Some(tf)) = (self.graph.fact(s), self.graph.fact(t)) {
                edges_out.push(TraceEdge {
                    source_fact_id: sf.stable_id(),
                    target_fact_id: tf.stable_id(),
                    kind,
                    precision: Precision::Heuristic,
                    reasons: reasons_vec,
                });
            }
        }
        let truncation_reasons: Vec<_> = reasons.into_iter().collect();
        Ok(TraceResponse {
            view: self.view,
            precision: Precision::Heuristic,
            nodes: nodes_out,
            edges: edges_out,
            depth_reached,
            truncated: !truncation_reasons.is_empty(),
            truncation_reasons,
            missing_start_ids: missing.into_iter().collect(),
            options,
        })
    }

    fn trace_neighbors(
        &self,
        index: usize,
        options: &TraceOptions,
        file_index: &HashMap<(String, String), Vec<usize>>,
    ) -> Vec<(usize, TraceEdgeKind, Vec<String>)> {
        let mut out = Vec::new();
        if let Some(result) = self.graph.match_at(index) {
            let kind = self.graph.fact(index).and_then(edge_kind_for_source);
            if let Some(kind) = kind {
                for candidate in result.candidates {
                    let why = candidate
                        .reasons
                        .into_iter()
                        .take(4)
                        .map(|r| r.chars().take(160).collect())
                        .collect();
                    out.push((candidate.fact_index, kind, why));
                }
            }
        }
        if options.include_same_file {
            if let Some(fact) = self.graph.fact(index) {
                let loc = &fact.meta().location;
                if let Some(siblings) = file_index.get(&(loc.repo.clone(), loc.path.clone())) {
                    for &target in siblings {
                        if target != index {
                            out.push((
                                target,
                                TraceEdgeKind::SameFileCooccurrence,
                                vec!["same file co-occurrence; not a call edge".to_string()],
                            ));
                        }
                    }
                }
            }
        }
        out
    }

    fn page_facts<T, F>(
        &self,
        kind: &str,
        identity: &T,
        page: &PageRequest,
        predicate: F,
    ) -> Result<Page<FactView>, QueryError>
    where
        T: Serialize,
        F: Fn(&ServiceFact) -> bool,
    {
        let hash = query_hash(&self.scope_id, self.view, kind, identity)?;
        let limit = match page.limit {
            Some(0) => return Err(QueryError::InvalidLimit),
            Some(value) => value.min(self.bounds.max_limit),
            None => self.bounds.default_limit,
        };
        let offset = match &page.cursor {
            None => 0,
            Some(cursor) => decode_cursor(cursor, hash, self.bounds.max_offset)?,
        };

        let mut matched = Vec::new();
        let mut total_is_lower_bound = false;
        for (index, fact) in self.graph.facts().iter().enumerate() {
            if index >= self.bounds.max_scan_facts {
                total_is_lower_bound = true;
                break;
            }
            if predicate(fact) {
                if matched.len() >= self.bounds.max_total_matches {
                    total_is_lower_bound = true;
                    break;
                }
                matched.push(index);
            }
        }
        let start = offset.min(matched.len());
        let end = start.saturating_add(limit).min(matched.len());
        let has_more = end < matched.len();
        let next_cursor = if has_more {
            Some(encode_cursor(end, hash))
        } else {
            None
        };
        let items = matched[start..end]
            .iter()
            .filter_map(|&index| self.make_fact_view(index))
            .collect();
        Ok(Page {
            items,
            limit,
            offset,
            total: matched.len(),
            total_is_lower_bound,
            has_more,
            next_cursor,
            results_truncated: total_is_lower_bound,
            view: self.view,
        })
    }

    fn make_fact_view(&self, index: usize) -> Option<FactView> {
        let fact = self.graph.fact(index)?;
        Some(FactView {
            fact_id: fact.stable_id(),
            content_id: self.fact_content_id(index),
            fact: fact.clone(),
        })
    }

    fn fact_content_id(&self, index: usize) -> Option<String> {
        let loc = &self.graph.fact(index)?.meta().location;
        self.content_ids
            .get(&(loc.repo.clone(), loc.path.clone()))
            .cloned()
    }

    fn build_match_response(
        &self,
        source_index: Option<usize>,
        relation: Option<String>,
        supported_source: bool,
        result: Option<MatchResult>,
    ) -> MatchResponse {
        let result = result.unwrap_or(MatchResult {
            status: MatchStatus::Unmatched,
            compatible_count: 0,
            candidates: Vec::new(),
        });
        let cap = self.bounds.max_match_candidates;
        let candidates_truncated = result.candidates.len() > cap;
        let candidates = result
            .candidates
            .into_iter()
            .take(cap)
            .filter_map(|candidate| {
                let fact = self.graph.fact(candidate.fact_index)?;
                Some(MatchCandidateView {
                    fact_id: candidate.fact_id,
                    content_id: self.fact_content_id(candidate.fact_index),
                    score: candidate.score,
                    reasons: candidate.reasons,
                    fact: fact.clone(),
                })
            })
            .collect();
        MatchResponse {
            view: self.view,
            source: source_index.and_then(|i| self.make_fact_view(i)),
            relation,
            supported_source,
            status: result.status,
            precision: Precision::Heuristic,
            compatible_count: result.compatible_count,
            candidates,
            candidates_truncated,
        }
    }
}

fn relation_name(fact: &ServiceFact) -> Option<&'static str> {
    match fact {
        ServiceFact::HttpRoute(f) if f.direction == HttpDirection::Client => {
            Some("http_client_to_server")
        }
        ServiceFact::Rpc(f) if f.direction == RpcDirection::Client => Some("rpc_client_to_service"),
        ServiceFact::Rpc(f) if f.direction == RpcDirection::Server => {
            Some("rpc_server_to_definition")
        }
        ServiceFact::DependencyInjection(f) if f.direction == DiDirection::Consumer => {
            Some("di_consumer_to_provider")
        }
        ServiceFact::Config(f) if f.direction == ConfigDirection::Consumer => {
            Some("config_consumer_to_producer")
        }
        ServiceFact::Sql(f) if f.direction == SqlDirection::Reader => Some("sql_reader_to_writer"),
        _ => None,
    }
}

fn edge_kind_for_source(fact: &ServiceFact) -> Option<TraceEdgeKind> {
    Some(match relation_name(fact)? {
        "http_client_to_server" => TraceEdgeKind::HttpClientToServer,
        "rpc_client_to_service" => TraceEdgeKind::RpcClientToService,
        "rpc_server_to_definition" => TraceEdgeKind::RpcServerToDefinition,
        "di_consumer_to_provider" => TraceEdgeKind::DiConsumerToProvider,
        "config_consumer_to_producer" => TraceEdgeKind::ConfigConsumerToProducer,
        "sql_reader_to_writer" => TraceEdgeKind::SqlReaderToWriter,
        _ => return None,
    })
}

fn file_scope_matches(
    repo: &str,
    path: &str,
    filter_repo: Option<&str>,
    prefix: Option<&str>,
) -> bool {
    filter_repo.is_none_or(|r| repo == r) && prefix.is_none_or(|p| path.starts_with(p))
}

fn normalize_host(value: &str) -> String {
    let (host, _) = crate::normalize::split_url(value);
    host.unwrap_or_else(|| value.trim().to_ascii_lowercase())
}

#[derive(Serialize)]
struct CursorIdentity<'a, T: Serialize> {
    scope: &'a str,
    view: ViewToken,
    kind: &'a str,
    filter: &'a T,
}

fn query_hash<T: Serialize>(
    scope: &str,
    view: ViewToken,
    kind: &str,
    filter: &T,
) -> Result<u64, QueryError> {
    let bytes = serde_json::to_vec(&CursorIdentity {
        scope,
        view,
        kind,
        filter,
    })
    .map_err(|err| QueryError::Serialization(err.to_string()))?;
    Ok(fnv1a64(&bytes))
}

fn encode_cursor(offset: usize, hash: u64) -> String {
    format!("sgp1.{offset}.{hash:016x}")
}

fn decode_cursor(cursor: &str, expected_hash: u64, max_offset: usize) -> Result<usize, QueryError> {
    if cursor.len() > 96 {
        return Err(QueryError::InvalidCursor);
    }
    let rest = cursor
        .strip_prefix("sgp1.")
        .ok_or(QueryError::InvalidCursor)?;
    let (offset_str, hash_str) = rest.split_once('.').ok_or(QueryError::InvalidCursor)?;
    let offset: usize = offset_str.parse().map_err(|_| QueryError::InvalidCursor)?;
    let hash = u64::from_str_radix(hash_str, 16).map_err(|_| QueryError::InvalidCursor)?;
    if hash != expected_hash || offset > max_offset || hash_str.len() != 16 {
        return Err(QueryError::InvalidCursor);
    }
    Ok(offset)
}
