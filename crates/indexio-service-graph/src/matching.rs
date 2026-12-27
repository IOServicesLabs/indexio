use serde::{Deserialize, Serialize};

use crate::extract::clean_di_key;
use crate::model::{
    ConfigDirection, DiDirection, HttpDirection, RpcDirection, RpcProtocol, ServiceFact,
    SqlDirection,
};
use crate::normalize::{
    normalize_config_key, normalize_route_method, normalize_route_path, normalize_service_name,
    normalize_table_name, route_segments,
};
use crate::{extract_sources, SourceInput};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MatchStatus {
    Unique,
    Ambiguous,
    Unmatched,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MatchCandidate {
    /// Index into `ServiceGraph::facts()`.
    pub fact_index: usize,
    pub fact_id: String,
    pub score: u32,
    pub reasons: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MatchResult {
    pub status: MatchStatus,
    /// Total structurally compatible candidates before keeping only the best score tier.
    pub compatible_count: usize,
    /// All candidates tied for the best score, or the single unique best candidate.
    pub candidates: Vec<MatchCandidate>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FactMatch {
    pub source_index: usize,
    pub source_id: String,
    pub relation: String,
    pub result: MatchResult,
}

/// In-memory graph over normalized facts with deterministic best-tier matching.
///
/// A result is `Unique` only when exactly one candidate has the highest specificity
/// score. Ties are returned intact with `Ambiguous`; missing counterparts return
/// `Unmatched`. No candidate is selected arbitrarily to break a tie.
#[derive(Debug, Clone)]
pub struct ServiceGraph {
    facts: Vec<ServiceFact>,
}

impl ServiceGraph {
    pub fn new(mut facts: Vec<ServiceFact>) -> Self {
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
        Self { facts }
    }

    pub fn from_sources<'a, I>(repo: &str, sources: I) -> Self
    where
        I: IntoIterator<Item = SourceInput<'a>>,
    {
        Self::new(extract_sources(repo, sources))
    }

    pub fn facts(&self) -> &[ServiceFact] {
        &self.facts
    }

    pub fn fact(&self, index: usize) -> Option<&ServiceFact> {
        self.facts.get(index)
    }

    pub fn len(&self) -> usize {
        self.facts.len()
    }

    pub fn is_empty(&self) -> bool {
        self.facts.is_empty()
    }

    /// Matches a fact against its counterpart role. Returns `None` for provider-side
    /// facts that are targets rather than query origins, except `RpcDirection::Server`
    /// which matches protobuf service definitions.
    pub fn match_fact(&self, fact: &ServiceFact) -> Option<MatchResult> {
        self.relation_for(fact)?;
        Some(self.match_fact_by_index_lookup(fact))
    }

    pub fn match_at(&self, index: usize) -> Option<MatchResult> {
        let fact = self.facts.get(index)?;
        self.match_fact(fact)
    }

    /// Evaluates every query-capable fact once. The result list is sorted in graph fact order.
    pub fn match_all(&self) -> Vec<FactMatch> {
        let mut results = Vec::new();
        for (index, fact) in self.facts.iter().enumerate() {
            if let Some(relation) = self.relation_for(fact) {
                let result = self.match_fact(fact).unwrap_or(MatchResult {
                    status: MatchStatus::Unmatched,
                    compatible_count: 0,
                    candidates: Vec::new(),
                });
                results.push(FactMatch {
                    source_index: index,
                    source_id: fact.stable_id(),
                    relation: relation.to_string(),
                    result,
                });
            }
        }
        results
    }

    pub fn find_http_servers(&self, method: &str, path: &str, host: Option<&str>) -> MatchResult {
        self.score_targets(|target| score_http_pair(method, path, host, target))
    }

    pub fn find_rpc_servers(&self, service: &str, method: Option<&str>) -> MatchResult {
        self.score_targets(|target| {
            score_rpc_query(service, method, RpcProtocol::Grpc, target, false)
        })
    }

    pub fn find_config_producers(&self, key: &str, env_key: Option<&str>) -> MatchResult {
        self.score_targets(|target| score_config_pair(key, env_key, target))
    }

    pub fn find_di_providers(&self, key: &str, qualifier: Option<&str>) -> MatchResult {
        self.score_targets(|target| score_di_pair(key, qualifier, target))
    }

    pub fn find_sql_writers(&self, table: &str) -> MatchResult {
        self.score_targets(|target| score_sql_pair(table, target))
    }

    fn score_targets<F>(&self, score: F) -> MatchResult
    where
        F: Fn(&ServiceFact) -> Option<(u32, Vec<String>)>,
    {
        let mut scored = Vec::new();
        for (index, fact) in self.facts.iter().enumerate() {
            if let Some((score, reasons)) = score(fact) {
                scored.push(MatchCandidate {
                    fact_index: index,
                    fact_id: fact.stable_id(),
                    score,
                    reasons,
                });
            }
        }
        result_from_candidates(scored)
    }

    fn relation_for(&self, fact: &ServiceFact) -> Option<&'static str> {
        match fact {
            ServiceFact::HttpRoute(f) if f.direction == HttpDirection::Client => {
                Some("http_client_to_server")
            }
            ServiceFact::Rpc(f) if f.direction == RpcDirection::Client => {
                Some("rpc_client_to_service")
            }
            ServiceFact::Rpc(f) if f.direction == RpcDirection::Server => {
                Some("rpc_server_to_definition")
            }
            ServiceFact::DependencyInjection(f) if f.direction == DiDirection::Consumer => {
                Some("di_consumer_to_provider")
            }
            ServiceFact::Config(f) if f.direction == ConfigDirection::Consumer => {
                Some("config_consumer_to_producer")
            }
            ServiceFact::Sql(f) if f.direction == SqlDirection::Reader => {
                Some("sql_reader_to_writer")
            }
            _ => None,
        }
    }

    fn match_fact_by_index_lookup(&self, fact: &ServiceFact) -> MatchResult {
        match fact {
            ServiceFact::HttpRoute(f) => self.score_targets(|target| {
                score_http_pair(&f.method, &f.path, f.host.as_deref(), target)
            }),
            ServiceFact::Rpc(f) => {
                let method = f.method.as_deref();
                match f.direction {
                    RpcDirection::Client => self.score_targets(|target| score_rpc_pair(f, target)),
                    RpcDirection::Server => self.score_targets(|target| {
                        if matches!(&target, ServiceFact::Rpc(t) if t.direction == RpcDirection::Definition) {
                            score_rpc_values(&f.service, method, f.protocol, target, true)
                        } else {
                            None
                        }
                    }),
                    RpcDirection::Definition => MatchResult {
                        status: MatchStatus::Unmatched,
                        compatible_count: 0,
                        candidates: Vec::new(),
                    },
                }
            }
            ServiceFact::DependencyInjection(f) => {
                self.score_targets(|target| score_di_pair(&f.key, f.qualifier.as_deref(), target))
            }
            ServiceFact::Config(f) => {
                self.score_targets(|target| score_config_pair(&f.key, f.env_key.as_deref(), target))
            }
            ServiceFact::Sql(f) => self.score_targets(|target| score_sql_pair(&f.table, target)),
        }
    }
}

fn result_from_candidates(mut scored: Vec<MatchCandidate>) -> MatchResult {
    if scored.is_empty() {
        return MatchResult {
            status: MatchStatus::Unmatched,
            compatible_count: 0,
            candidates: Vec::new(),
        };
    }
    scored.sort_by(|a, b| {
        b.score
            .cmp(&a.score)
            .then_with(|| a.fact_index.cmp(&b.fact_index))
    });
    let best = scored[0].score;
    let compatible_count = scored.len();
    scored.retain(|candidate| candidate.score == best);
    MatchResult {
        status: if scored.len() == 1 {
            MatchStatus::Unique
        } else {
            MatchStatus::Ambiguous
        },
        compatible_count,
        candidates: scored,
    }
}

fn score_http_pair(
    method: &str,
    raw_path: &str,
    host: Option<&str>,
    target: &ServiceFact,
) -> Option<(u32, Vec<String>)> {
    let ServiceFact::HttpRoute(t) = target else {
        return None;
    };
    if t.direction != HttpDirection::Server {
        return None;
    }
    let (method_score, method_reason) = method_score(method, &t.method)?;
    let (path_score, literal_segments) = route_score(raw_path, &t.path)?;
    let normalized_host = host.map(|h| {
        let (parsed, _) = crate::normalize::split_url(h);
        parsed.unwrap_or_else(|| h.trim().to_ascii_lowercase())
    });
    let target_host = t.host.as_deref().map(|h| h.to_ascii_lowercase());
    let mut score = 100 + method_score + path_score;
    let mut reasons = vec![method_reason];
    match (&normalized_host, &target_host) {
        (Some(a), Some(b)) if a != b => return None,
        (Some(_), Some(_)) => {
            score += 20;
            reasons.push("exact host".to_string());
        }
        _ => {}
    }
    reasons.push(format!("{literal_segments} literal path segment(s)"));
    Some((score, reasons))
}

fn method_score(source: &str, target: &str) -> Option<(u32, String)> {
    let s = normalize_route_method(source);
    let t = normalize_route_method(target);
    if s == t && s != "*" {
        Some((30, format!("exact method {s}")))
    } else if s == "*" || t == "*" {
        Some((0, "wildcard method compatibility".to_string()))
    } else {
        None
    }
}

fn route_score(source_path: &str, target_path: &str) -> Option<(u32, usize)> {
    let source_norm = normalize_route_path(source_path);
    let target_norm = normalize_route_path(target_path);
    if source_norm == "/" || target_norm == "/" {
        return (source_norm == target_norm).then_some((20, 0));
    }
    let left = route_segments(&source_norm);
    let right = route_segments(&target_norm);
    if left.len() != right.len() {
        return None;
    }
    let mut score = 0u32;
    let mut literals = 0usize;
    for (l, r) in left.iter().zip(right.iter()) {
        if *l == *r {
            if *l == "{}" {
                score += 2;
            } else {
                score += 8;
                literals += 1;
            }
        } else if *l == "{}" || *r == "{}" {
            score += 2;
        } else {
            return None;
        }
    }
    Some((score, literals))
}

fn score_rpc_pair(
    source: &crate::model::RpcFact,
    target: &ServiceFact,
) -> Option<(u32, Vec<String>)> {
    score_rpc_values(
        &source.service,
        source.method.as_deref(),
        source.protocol,
        target,
        false,
    )
}

fn score_rpc_query(
    service: &str,
    method: Option<&str>,
    protocol: RpcProtocol,
    target: &ServiceFact,
    require_definition: bool,
) -> Option<(u32, Vec<String>)> {
    score_rpc_values(service, method, protocol, target, require_definition)
}

fn score_rpc_values(
    service: &str,
    method: Option<&str>,
    protocol: RpcProtocol,
    target: &ServiceFact,
    require_definition: bool,
) -> Option<(u32, Vec<String>)> {
    let ServiceFact::Rpc(t) = target else {
        return None;
    };
    if require_definition {
        if t.direction != RpcDirection::Definition {
            return None;
        }
    } else if t.direction != RpcDirection::Server && t.direction != RpcDirection::Definition {
        return None;
    }
    if (protocol == RpcProtocol::Trpc) != (t.protocol == RpcProtocol::Trpc) {
        return None;
    }

    let source_service = normalize_service_name(service);
    let target_service = normalize_service_name(&t.service);
    let (service_score, service_reason) = if source_service == target_service {
        (40, "exact RPC service name".to_string())
    } else {
        let source_short = source_service.rsplit('.').next().unwrap_or(&source_service);
        let target_short = target_service.rsplit('.').next().unwrap_or(&target_service);
        if source_short != target_short {
            return None;
        }
        if let (Some((s_pkg, _)), Some((t_pkg, _))) = (
            source_service.rsplit_once('.'),
            target_service.rsplit_once('.'),
        ) {
            if s_pkg != t_pkg {
                return None;
            }
        }
        (20, "short RPC service name match".to_string())
    };

    let mut score = 100 + service_score;
    let mut reasons = vec![service_reason];
    match (method, t.method.as_deref()) {
        (Some(s), Some(t)) if s == t => {
            score += 25;
            reasons.push("exact RPC method".to_string());
        }
        (Some(s), Some(t)) if canonical_method(s) == canonical_method(t) => {
            score += 15;
            reasons.push("normalized RPC method spelling".to_string());
        }
        (Some(_), Some(_)) => return None,
        _ => {
            reasons.push("service-level RPC reference (method unspecified)".to_string());
        }
    }

    match t.direction {
        RpcDirection::Server => {
            score += 30;
            reasons.push("server implementation target".to_string());
        }
        RpcDirection::Definition => {
            score += 15;
            reasons.push("protobuf service definition target".to_string());
        }
        RpcDirection::Client => {}
    }
    Some((score, reasons))
}

fn canonical_method(value: &str) -> String {
    value
        .chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .flat_map(|c| c.to_lowercase())
        .collect()
}

fn score_config_pair(
    key: &str,
    env_key: Option<&str>,
    target: &ServiceFact,
) -> Option<(u32, Vec<String>)> {
    let ServiceFact::Config(t) = target else {
        return None;
    };
    if t.direction != ConfigDirection::Producer {
        return None;
    }
    let query_key = normalize_config_key(key);
    if query_key == t.key {
        return Some((140, vec!["exact config key".to_string()]));
    }
    if let (Some(source_env), Some(target_env)) = (env_key, t.env_key.as_deref()) {
        if source_env.eq_ignore_ascii_case(target_env) {
            return Some((125, vec!["matching environment key alias".to_string()]));
        }
    }
    None
}

fn score_di_pair(
    key: &str,
    qualifier: Option<&str>,
    target: &ServiceFact,
) -> Option<(u32, Vec<String>)> {
    let ServiceFact::DependencyInjection(t) = target else {
        return None;
    };
    if t.direction != DiDirection::Provider {
        return None;
    }
    let query_key = clean_di_key(key);
    let target_key = clean_di_key(&t.key);
    if query_key.is_empty() || query_key != target_key {
        return None;
    }
    let mut score = 140;
    let mut reasons = vec!["exact DI binding key".to_string()];
    match (
        qualifier.map(str::trim),
        t.qualifier.as_deref().map(str::trim),
    ) {
        (Some(q), Some(tq)) if q != tq => return None,
        (Some(_), Some(_)) => {
            score += 30;
            reasons.push("exact DI qualifier".to_string());
        }
        _ => {}
    }
    Some((score, reasons))
}

fn score_sql_pair(table: &str, target: &ServiceFact) -> Option<(u32, Vec<String>)> {
    let ServiceFact::Sql(t) = target else {
        return None;
    };
    if t.direction != SqlDirection::Writer {
        return None;
    }
    let query_table = normalize_table_name(table);
    let target_table = normalize_table_name(&t.table);
    if query_table.is_empty() {
        return None;
    }
    if query_table == target_table {
        return Some((140, vec!["exact SQL table".to_string()]));
    }
    let query_qualified = query_table.contains('.');
    let target_qualified = target_table.contains('.');
    if query_qualified != target_qualified
        && query_table.rsplit('.').next() == target_table.rsplit('.').next()
    {
        return Some((
            120,
            vec!["table name matches with one schema qualifier unspecified".to_string()],
        ));
    }
    None
}
