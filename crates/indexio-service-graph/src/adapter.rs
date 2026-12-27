use std::collections::{BTreeMap, HashMap};
use std::fmt;
use std::sync::{Arc, Mutex};

use serde::{Deserialize, Serialize};

use crate::codec::{
    canonical_repo_path, deserialize_file_service_doc, fnv1a64, strip_config_values,
    ServiceDocError, ServiceDocLimits,
};
use crate::query_api::QueryBounds;
use crate::{ServiceFact, ServiceGraph};

pub const DEFAULT_MAX_VISIBLE_FILES: usize = 500_000;
pub const HARD_MAX_VISIBLE_FILES: usize = 2_000_000;
pub const DEFAULT_MAX_TOTAL_FACTS: usize = 500_000;
pub const HARD_MAX_TOTAL_FACTS: usize = 5_000_000;
pub const DEFAULT_MAX_TOTAL_DOC_BYTES: usize = 512 * 1024 * 1024;
pub const HARD_MAX_TOTAL_DOC_BYTES: usize = 2 * 1024 * 1024 * 1024;
pub const DEFAULT_MAX_ISSUE_DETAILS: usize = 100;
pub const HARD_MAX_ISSUE_DETAILS: usize = 1_000;

/// Two-axis generation token supplied by the live Engine/view adapter.
///
/// `generation` advances when visible membership or source content IDs change.
/// `acl_generation` advances when ACL visibility rules change; an ACL change
/// drops all cached per-file entries before rebuilding.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ViewToken {
    pub generation: u64,
    pub acl_generation: u64,
}

/// One ACL-visible source file and its optional opaque `SERVICE_DOC` JSON bytes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VisibleFileDoc {
    pub repo: String,
    pub path: String,
    pub content_id: String,
    pub source_len: u64,
    pub service_doc: Option<Vec<u8>>,
}

/// Explicit, immutable visibility snapshot for one Engine view and principal scope.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ViewSnapshot {
    pub view_scope: String,
    pub token: ViewToken,
    pub files: Vec<VisibleFileDoc>,
}

impl ViewSnapshot {
    pub fn from_iter_bounded<I>(
        view_scope: &str,
        token: ViewToken,
        files: I,
        max_files: usize,
    ) -> Result<Self, ServiceLoadError>
    where
        I: IntoIterator<Item = Result<VisibleFileDoc, ServiceLoadError>>,
    {
        let max_files = max_files.clamp(1, HARD_MAX_VISIBLE_FILES);
        let mut out = Vec::new();
        for item in files {
            if out.len() >= max_files {
                return Err(ServiceLoadError::TooManyVisibleFiles { max: max_files });
            }
            out.push(item?);
        }
        Ok(Self {
            view_scope: view_scope.to_string(),
            token,
            files: out,
        })
    }

    pub fn from_iter_bounded_bytes<I>(
        view_scope: &str,
        token: ViewToken,
        files: I,
        max_files: usize,
        max_doc_bytes: usize,
    ) -> Result<Self, ServiceLoadError>
    where
        I: IntoIterator<Item = Result<VisibleFileDoc, ServiceLoadError>>,
    {
        let max_files = max_files.clamp(1, HARD_MAX_VISIBLE_FILES);
        let max_doc_bytes = max_doc_bytes.clamp(1, HARD_MAX_TOTAL_DOC_BYTES);
        let mut total_doc_bytes = 0usize;
        let mut out = Vec::new();
        for item in files {
            if out.len() >= max_files {
                return Err(ServiceLoadError::TooManyVisibleFiles { max: max_files });
            }
            let file = item?;
            let len = file.service_doc.as_ref().map_or(0, Vec::len);
            total_doc_bytes = total_doc_bytes.saturating_add(len);
            if total_doc_bytes > max_doc_bytes {
                return Err(ServiceLoadError::TotalDocBytesExceeded { max: max_doc_bytes });
            }
            out.push(file);
        }
        Ok(Self {
            view_scope: view_scope.to_string(),
            token,
            files: out,
        })
    }
}

/// Bridge implemented by Main over `Engine` or `ShardSet` live visibility APIs.
/// `snapshot()` must return only docs visible in that view (ACL, tombstone,
/// newest-wins, overlay/shadow rules applied) and must not read hidden base docs.
pub trait ServiceDocView {
    fn snapshot(&self) -> Result<ViewSnapshot, ServiceLoadError>;
}

impl ServiceDocView for ViewSnapshot {
    fn snapshot(&self) -> Result<ViewSnapshot, ServiceLoadError> {
        Ok(self.clone())
    }
}

pub struct ClosureServiceView<F> {
    scope: String,
    token: ViewToken,
    build: F,
}

impl<F> ClosureServiceView<F>
where
    F: Fn() -> Result<Vec<VisibleFileDoc>, ServiceLoadError>,
{
    pub fn new(scope: &str, token: ViewToken, build: F) -> Self {
        Self {
            scope: scope.to_string(),
            token,
            build,
        }
    }
}

impl<F> ServiceDocView for ClosureServiceView<F>
where
    F: Fn() -> Result<Vec<VisibleFileDoc>, ServiceLoadError>,
{
    fn snapshot(&self) -> Result<ViewSnapshot, ServiceLoadError> {
        Ok(ViewSnapshot {
            view_scope: self.scope.clone(),
            token: self.token,
            files: (self.build)()?,
        })
    }
}

#[derive(Debug, Clone)]
pub struct ServiceLoadOptions {
    pub doc_limits: ServiceDocLimits,
    pub query_bounds: QueryBounds,
    pub max_visible_files: usize,
    pub max_total_facts: usize,
    pub max_total_doc_bytes: usize,
    pub max_issue_details: usize,
    /// Strip producer `value` fields (which may hold secrets) from loaded facts.
    pub redact_config_values: bool,
}

impl Default for ServiceLoadOptions {
    fn default() -> Self {
        Self {
            doc_limits: ServiceDocLimits::default(),
            query_bounds: QueryBounds::default(),
            max_visible_files: DEFAULT_MAX_VISIBLE_FILES,
            max_total_facts: DEFAULT_MAX_TOTAL_FACTS,
            max_total_doc_bytes: DEFAULT_MAX_TOTAL_DOC_BYTES,
            max_issue_details: DEFAULT_MAX_ISSUE_DETAILS,
            redact_config_values: true,
        }
    }
}

impl ServiceLoadOptions {
    fn normalized(&self) -> Self {
        Self {
            doc_limits: self.doc_limits.clamped(),
            query_bounds: self.query_bounds.clamped(),
            max_visible_files: self.max_visible_files.clamp(1, HARD_MAX_VISIBLE_FILES),
            max_total_facts: self.max_total_facts.clamp(1, HARD_MAX_TOTAL_FACTS),
            max_total_doc_bytes: self.max_total_doc_bytes.clamp(1, HARD_MAX_TOTAL_DOC_BYTES),
            max_issue_details: self.max_issue_details.min(HARD_MAX_ISSUE_DETAILS),
            redact_config_values: self.redact_config_values,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LoadIssueKind {
    InvalidJsonOrChecksum,
    UnsupportedVersion,
    BoundsExceeded,
    InvalidEnvelopeOrFact,
    ContentIdMismatch,
    SourceLengthMismatch,
    LocationMismatch,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LoadIssue {
    pub repo: String,
    pub path: String,
    pub kind: LoadIssueKind,
    pub detail: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LoadReport {
    pub visible_files: usize,
    pub loaded_service_docs: usize,
    pub missing_service_docs: usize,
    pub rejected_service_docs: usize,
    pub parsed_service_docs_this_load: usize,
    pub reused_cache_entries_this_load: usize,
    pub fact_count: usize,
    pub graph_reused: bool,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CacheStats {
    pub parsed_service_docs_total: u64,
    pub reused_service_docs_total: u64,
    pub graph_rebuilds_total: u64,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum EntryState {
    Loaded,
    Missing,
    Rejected(LoadIssueKind),
}

struct CachedEntry {
    content_id: String,
    source_len: u64,
    doc_digest: u64,
    facts: Option<Arc<Vec<ServiceFact>>>,
    state: EntryState,
}

/// Per-Engine/view incremental cache. A single instance is permanently bound to
/// one non-secret scope identifier (e.g. `engine_id:acl-principal-hash`).
/// Different principals or Engine instances must never share an instance.
pub struct ServiceGraphCache {
    view_scope: String,
    options: ServiceLoadOptions,
    entries: BTreeMap<(String, String), CachedEntry>,
    last_token: Option<ViewToken>,
    graph_signature: Option<u64>,
    graph_cache: Option<Arc<ServiceGraph>>,
    stats: CacheStats,
}

impl ServiceGraphCache {
    pub fn new(view_scope: &str, options: ServiceLoadOptions) -> Result<Self, ServiceLoadError> {
        validate_scope(view_scope)?;
        Ok(Self {
            view_scope: view_scope.to_string(),
            options: options.normalized(),
            entries: BTreeMap::new(),
            last_token: None,
            graph_signature: None,
            graph_cache: None,
            stats: CacheStats::default(),
        })
    }

    pub fn scope_id(&self) -> &str {
        &self.view_scope
    }

    pub fn stats(&self) -> CacheStats {
        self.stats
    }

    pub fn clear(&mut self) {
        self.entries.clear();
        self.last_token = None;
        self.graph_signature = None;
        self.graph_cache = None;
    }

    pub fn load_view<V: ServiceDocView + ?Sized>(
        &mut self,
        view: &V,
    ) -> Result<Arc<ServiceGraphView>, ServiceLoadError> {
        self.load_snapshot(view.snapshot()?)
    }

    pub fn load_iter<I>(
        &mut self,
        token: ViewToken,
        files: I,
    ) -> Result<Arc<ServiceGraphView>, ServiceLoadError>
    where
        I: IntoIterator<Item = Result<VisibleFileDoc, ServiceLoadError>>,
    {
        let snapshot = ViewSnapshot::from_iter_bounded_bytes(
            &self.view_scope,
            token,
            files,
            self.options.max_visible_files,
            self.options.max_total_doc_bytes,
        )?;
        self.load_snapshot(snapshot)
    }

    pub fn load_snapshot(
        &mut self,
        snapshot: ViewSnapshot,
    ) -> Result<Arc<ServiceGraphView>, ServiceLoadError> {
        if snapshot.view_scope != self.view_scope {
            return Err(ServiceLoadError::ScopeMismatch);
        }
        if snapshot.files.len() > self.options.max_visible_files {
            return Err(ServiceLoadError::TooManyVisibleFiles {
                max: self.options.max_visible_files,
            });
        }
        let mut total_doc_bytes = 0usize;
        for file in &snapshot.files {
            total_doc_bytes =
                total_doc_bytes.saturating_add(file.service_doc.as_ref().map_or(0, Vec::len));
        }
        if total_doc_bytes > self.options.max_total_doc_bytes {
            return Err(ServiceLoadError::TotalDocBytesExceeded {
                max: self.options.max_total_doc_bytes,
            });
        }

        let mut by_key: BTreeMap<(String, String), VisibleFileDoc> = BTreeMap::new();
        for mut file in snapshot.files {
            let canonical_path = canonical_repo_path(&file.path)
                .ok_or(ServiceLoadError::InvalidFileMetadata { field: "path" })?;
            file.path = canonical_path;
            validate_file_metadata(&file)?;
            let key = (file.repo.clone(), file.path.clone());
            if by_key.insert(key, file).is_some() {
                return Err(ServiceLoadError::DuplicateVisiblePath);
            }
        }

        let acl_changed = self
            .last_token
            .is_some_and(|previous| previous.acl_generation != snapshot.token.acl_generation);
        let mut next_entries: BTreeMap<(String, String), CachedEntry> = BTreeMap::new();
        let mut parsed_this_load = 0usize;
        let mut reused_this_load = 0usize;
        let mut total_facts = 0usize;

        for (key, file) in &by_key {
            let reusable = (!acl_changed)
                .then(|| self.entries.get(key))
                .flatten()
                .filter(|entry| {
                    entry.content_id == file.content_id
                        && entry.source_len == file.source_len
                        && entry.doc_digest == file_doc_digest(file)
                });
            if let Some(entry) = reusable {
                reused_this_load += 1;
                total_facts =
                    total_facts.saturating_add(entry.facts.as_ref().map_or(0, |facts| facts.len()));
                next_entries.insert(
                    key.clone(),
                    CachedEntry {
                        content_id: entry.content_id.clone(),
                        source_len: entry.source_len,
                        doc_digest: entry.doc_digest,
                        facts: entry.facts.clone(),
                        state: entry.state,
                    },
                );
                continue;
            }

            if file.service_doc.is_some() {
                parsed_this_load += 1;
            }
            let entry = build_fresh_entry(file, &self.options);
            total_facts =
                total_facts.saturating_add(entry.facts.as_ref().map_or(0, |facts| facts.len()));
            if total_facts > self.options.max_total_facts {
                return Err(ServiceLoadError::TotalFactsLimitExceeded {
                    max: self.options.max_total_facts,
                });
            }
            next_entries.insert(key.clone(), entry);
        }

        let graph_signature = signature_for_entries(&next_entries);
        let reuse_graph = !acl_changed
            && self.graph_signature == Some(graph_signature)
            && self.graph_cache.is_some();
        let graph = if reuse_graph {
            self.graph_cache
                .clone()
                .unwrap_or_else(|| Arc::new(ServiceGraph::new(Vec::new())))
        } else {
            let mut facts = Vec::with_capacity(total_facts);
            for entry in next_entries.values() {
                if let Some(entry_facts) = &entry.facts {
                    facts.extend(entry_facts.iter().cloned());
                }
            }
            let built = Arc::new(ServiceGraph::new(facts));
            self.graph_cache = Some(built.clone());
            self.graph_signature = Some(graph_signature);
            self.graph_cache.clone().unwrap()
        };

        let mut report = LoadReport {
            visible_files: by_key.len(),
            loaded_service_docs: 0,
            missing_service_docs: 0,
            rejected_service_docs: 0,
            parsed_service_docs_this_load: parsed_this_load,
            reused_cache_entries_this_load: reused_this_load,
            fact_count: total_facts,
            graph_reused: reuse_graph,
        };
        let mut issues = Vec::new();
        for ((repo, path), entry) in &next_entries {
            match entry.state {
                EntryState::Loaded => report.loaded_service_docs += 1,
                EntryState::Missing => report.missing_service_docs += 1,
                EntryState::Rejected(kind) => {
                    report.rejected_service_docs += 1;
                    if issues.len() < self.options.max_issue_details {
                        issues.push(LoadIssue {
                            repo: repo.clone(),
                            path: path.clone(),
                            kind,
                            detail: kind.default_detail().to_string(),
                        });
                    }
                }
            }
        }

        let mut content_ids = BTreeMap::new();
        for (key, entry) in &next_entries {
            if matches!(entry.state, EntryState::Loaded) {
                content_ids.insert(key.clone(), entry.content_id.clone());
            }
        }
        let mut fact_indices_by_id = HashMap::new();
        for (index, fact) in graph.facts().iter().enumerate() {
            fact_indices_by_id.entry(fact.stable_id()).or_insert(index);
        }

        if !reuse_graph {
            self.stats.graph_rebuilds_total = self.stats.graph_rebuilds_total.saturating_add(1);
        }
        self.stats.parsed_service_docs_total = self
            .stats
            .parsed_service_docs_total
            .saturating_add(parsed_this_load as u64);
        self.stats.reused_service_docs_total = self
            .stats
            .reused_service_docs_total
            .saturating_add(reused_this_load as u64);

        self.entries = next_entries;
        self.last_token = Some(snapshot.token);
        self.graph_signature = Some(graph_signature);
        self.graph_cache = Some(graph.clone());

        let report_out = report.clone();
        Ok(Arc::new(ServiceGraphView {
            graph,
            view: snapshot.token,
            report: report_out,
            issues,
            scope_id: self.view_scope.clone(),
            content_ids,
            fact_indices_by_id,
            bounds: self.options.query_bounds.clamped(),
        }))
    }
}

pub struct SharedServiceGraphCache {
    inner: Mutex<ServiceGraphCache>,
}

impl SharedServiceGraphCache {
    pub fn new(view_scope: &str, options: ServiceLoadOptions) -> Result<Self, ServiceLoadError> {
        Ok(Self {
            inner: Mutex::new(ServiceGraphCache::new(view_scope, options)?),
        })
    }

    pub fn load_view<V: ServiceDocView + ?Sized>(
        &self,
        view: &V,
    ) -> Result<Arc<ServiceGraphView>, ServiceLoadError> {
        let mut guard = self
            .inner
            .lock()
            .map_err(|_| ServiceLoadError::CachePoisoned)?;
        guard.load_view(view)
    }

    pub fn load_snapshot(
        &self,
        snapshot: ViewSnapshot,
    ) -> Result<Arc<ServiceGraphView>, ServiceLoadError> {
        let mut guard = self
            .inner
            .lock()
            .map_err(|_| ServiceLoadError::CachePoisoned)?;
        guard.load_snapshot(snapshot)
    }

    pub fn stats(&self) -> Result<CacheStats, ServiceLoadError> {
        self.inner
            .lock()
            .map(|guard| guard.stats())
            .map_err(|_| ServiceLoadError::CachePoisoned)
    }
}

/// Immutable query handle over one consistent visible-view generation.
#[derive(Debug)]
pub struct ServiceGraphView {
    pub graph: Arc<ServiceGraph>,
    pub view: ViewToken,
    pub report: LoadReport,
    pub issues: Vec<LoadIssue>,
    pub(crate) scope_id: String,
    pub(crate) content_ids: BTreeMap<(String, String), String>,
    pub(crate) fact_indices_by_id: HashMap<String, usize>,
    pub(crate) bounds: QueryBounds,
}

impl ServiceGraphView {
    pub fn graph(&self) -> &ServiceGraph {
        &self.graph
    }

    pub fn content_id_for(&self, repo: &str, path: &str) -> Option<&str> {
        self.content_ids
            .get(&(repo.to_string(), path.to_string()))
            .map(String::as_str)
    }
}

fn build_fresh_entry(file: &VisibleFileDoc, options: &ServiceLoadOptions) -> CachedEntry {
    let digest = file_doc_digest(file);
    let Some(bytes) = file.service_doc.as_deref() else {
        return CachedEntry {
            content_id: file.content_id.clone(),
            source_len: file.source_len,
            doc_digest: digest,
            facts: None,
            state: EntryState::Missing,
        };
    };
    match deserialize_file_service_doc(bytes, options.doc_limits) {
        Ok(mut doc) => {
            let state = if doc.content_id != file.content_id {
                Some(LoadIssueKind::ContentIdMismatch)
            } else if doc.source_len != file.source_len {
                Some(LoadIssueKind::SourceLengthMismatch)
            } else if doc.repo != file.repo
                || canonical_repo_path(&doc.path).as_deref() != Some(file.path.as_str())
            {
                Some(LoadIssueKind::LocationMismatch)
            } else {
                None
            };
            if let Some(kind) = state {
                return CachedEntry {
                    content_id: file.content_id.clone(),
                    source_len: file.source_len,
                    doc_digest: digest,
                    facts: None,
                    state: EntryState::Rejected(kind),
                };
            }
            if options.redact_config_values {
                strip_config_values(&mut doc.facts);
            }
            CachedEntry {
                content_id: doc.content_id,
                source_len: doc.source_len,
                doc_digest: digest,
                facts: Some(Arc::new(doc.facts)),
                state: EntryState::Loaded,
            }
        }
        Err(error) => CachedEntry {
            content_id: file.content_id.clone(),
            source_len: file.source_len,
            doc_digest: digest,
            facts: None,
            state: EntryState::Rejected(map_doc_error(&error)),
        },
    }
}

fn map_doc_error(error: &ServiceDocError) -> LoadIssueKind {
    match error {
        ServiceDocError::InvalidJson(_) | ServiceDocError::ChecksumMismatch => {
            LoadIssueKind::InvalidJsonOrChecksum
        }
        ServiceDocError::UnsupportedVersion(_) => LoadIssueKind::UnsupportedVersion,
        ServiceDocError::TooManyBytes { .. } | ServiceDocError::TooManyFacts { .. } => {
            LoadIssueKind::BoundsExceeded
        }
        ServiceDocError::InvalidField { .. } => LoadIssueKind::InvalidEnvelopeOrFact,
        ServiceDocError::FactLocationMismatch => LoadIssueKind::LocationMismatch,
        ServiceDocError::InvalidRange | ServiceDocError::InvalidConfidence => {
            LoadIssueKind::InvalidEnvelopeOrFact
        }
    }
}

impl LoadIssueKind {
    fn default_detail(self) -> &'static str {
        match self {
            Self::InvalidJsonOrChecksum => "service doc JSON or checksum validation failed",
            Self::UnsupportedVersion => "service doc schema version is not supported",
            Self::BoundsExceeded => "service doc exceeded configured size or fact bounds",
            Self::InvalidEnvelopeOrFact => {
                "service doc field, range, or confidence validation failed"
            }
            Self::ContentIdMismatch => "service doc content_id does not match visible source blob",
            Self::SourceLengthMismatch => {
                "service doc source_len does not match visible source doc"
            }
            Self::LocationMismatch => "service doc repo/path does not match visible source doc",
        }
    }
}

fn validate_file_metadata(file: &VisibleFileDoc) -> Result<(), ServiceLoadError> {
    if file.repo.trim().is_empty()
        || file.repo.len() > 512
        || file.repo.contains('\0')
        || file.repo.chars().any(|c| c.is_control())
    {
        return Err(ServiceLoadError::InvalidFileMetadata { field: "repo" });
    }
    if file.content_id.is_empty() || file.content_id.len() > 128 {
        return Err(ServiceLoadError::InvalidFileMetadata {
            field: "content_id",
        });
    }
    Ok(())
}

fn validate_scope(scope: &str) -> Result<(), ServiceLoadError> {
    if scope.trim().is_empty() || scope.len() > 512 || scope.chars().any(|c| c.is_control()) {
        return Err(ServiceLoadError::InvalidScope);
    }
    Ok(())
}

fn file_doc_digest(file: &VisibleFileDoc) -> u64 {
    file.service_doc
        .as_deref()
        .map(fnv1a64)
        .unwrap_or(0x9e3779b97f4a7c15)
}

fn signature_for_entries(entries: &BTreeMap<(String, String), CachedEntry>) -> u64 {
    let mut hash: u64 = 0xcbf29ce484222325;
    for ((repo, path), entry) in entries {
        if !matches!(entry.state, EntryState::Loaded) {
            continue;
        }
        for bytes in [
            repo.as_bytes(),
            path.as_bytes(),
            entry.content_id.as_bytes(),
            &entry.source_len.to_le_bytes(),
            &entry.doc_digest.to_le_bytes(),
        ] {
            hash = fnv1a64_extend(hash, bytes);
        }
        hash = fnv1a64_extend(hash, &[0xff]);
    }
    hash
}

fn fnv1a64_extend(mut hash: u64, bytes: &[u8]) -> u64 {
    for byte in bytes {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x100000001b3);
    }
    hash
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub enum ServiceLoadError {
    InvalidScope,
    ScopeMismatch,
    DuplicateVisiblePath,
    TooManyVisibleFiles { max: usize },
    TotalFactsLimitExceeded { max: usize },
    TotalDocBytesExceeded { max: usize },
    InvalidFileMetadata { field: &'static str },
    Adapter(String),
    CachePoisoned,
}

impl ServiceLoadError {
    pub fn adapter(message: &str) -> Self {
        Self::Adapter(message.chars().take(200).collect())
    }
}

impl fmt::Display for ServiceLoadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidScope => write!(f, "invalid cache view scope identifier"),
            Self::ScopeMismatch => write!(f, "view scope does not match cache scope"),
            Self::DuplicateVisiblePath => {
                write!(f, "visible file iterator yielded duplicate repo/path keys")
            }
            Self::TooManyVisibleFiles { max } => {
                write!(f, "visible file count exceeds limit {max}")
            }
            Self::TotalFactsLimitExceeded { max } => {
                write!(f, "total fact count exceeds limit {max}")
            }
            Self::TotalDocBytesExceeded { max } => {
                write!(f, "total opaque service doc bytes exceed limit {max}")
            }
            Self::InvalidFileMetadata { field } => {
                write!(f, "invalid visible file metadata field `{field}`")
            }
            Self::Adapter(message) => write!(f, "view adapter error: {message}"),
            Self::CachePoisoned => write!(f, "service graph cache lock is poisoned"),
        }
    }
}

impl std::error::Error for ServiceLoadError {}
