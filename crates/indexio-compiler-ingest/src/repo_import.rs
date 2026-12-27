//! Atomic compiler-index import into a registered indexio repository's shard
//! set and `CompilerStore`, serialized under `indexio_ingest::RepoLock`.
//!
//! Commit protocol (under ONE `RepoLock` across all phases):
//! 1. Validate `repo` (path/lock-safe name) and require registered repo via
//!    `indexio_ingest::repo_state` (`<data_dir>/repos/<repo>.json` exists).
//!    Never read or write git HEAD or worktree, and never modify `RepoState`.
//! 2. Open a fresh `ShardSet` over `<data_dir>/shards` after acquiring the
//!    lock, and collect only LIVE old docs belonging to `repo` (via shard
//!    `repos[dm.repo_id]` name match) whose `path` is in the plan. Unrelated
//!    paths and omitted non-code/name-only files are never tombstoned, and
//!    their `CompilerStore` manifest entries are never deleted.
//! 3. Write ONE atomic delta shard via `ShardWriter` using real
//!    `ExtractedArtifact` and compact `CompilerDoc` (`add_doc_with_options`
//!    called exactly once per written doc, `meta.repo_id = 0`, `repos =
//!    [repo]`), preserving each superseded old doc's raw `service_json` bytes
//!    when present. With `skip_identical_live_docs` (default `true`), docs
//!    whose live `blob`, effective compact `CompilerDoc` (`None` when
//!    `include_compiler_doc` is `false`), `FileGraph`, and `has_graph`
//!    already match are left untouched (no shard doc write, no tombstone),
//!    making repeated imports a shard no-op.
//! 4. After the shard rename succeeds, tombstone superseded old docs by exact
//!    old shard file path (`Shard::open(old_path)` + `Shard::delete_docs`,
//!    immune to shard-set index shifts from the new shard). `ShardSet` also
//!    shadows older same-`(repo, path)` docs newest-wins, so partial tombstone
//!    failures never produce duplicate live docs.
//! 5. When `include_compiler_doc` is `true` (default), publish `CompilerStore`
//!    (`<data_dir>/compiler-store` by default) manifests for all planned paths
//!    for unchanged-refresh reuse, while `CompilerStore::publish_plan` preserves
//!    unrelated manifest entries. When `include_compiler_doc` is `false`, skip
//!    store publication (`store_publish_skipped = true`) and invalidate any
//!    pre-existing store manifest entries for the imported paths so the store
//!    never serves stale compiler facts that shard live docs no longer have.
//!
//! `RepoState` (including `last_commit`, `worktree`, `indexed_at`) is never
//! modified, keeping normal git/worktree delta indexing behavior intact.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::time::Duration;

use indexio_index::{DocWriteOptions, Shard, ShardSet, ShardWriter};
use indexio_ingest::{repo_state, RepoLock};
use indexio_scip::diagnostic::{Diagnostic, DiagnosticSeverity};
use indexio_types::{BlobId, DocMeta, Lang};
use serde::{Deserialize, Serialize};

use crate::plan::ImportPlan;
use crate::source::normalize_plain_relative;
use crate::store::{CompilerStore, StoreError, StoreOptions};

pub const DEFAULT_STORE_SUBDIR: &str = "compiler-store";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImportFaultPoint {
    /// Abort cleanly before creating the delta `ShardWriter`.
    BeforeShardWrite,
    /// Drop the uncommitted `ShardWriter` after staging docs (exercises its
    /// `.tmp` and spill-dir cleanup) and report shard write failure.
    BeforeShardFinish,
    /// Fail before tombstoning after the delta shard has been finalized.
    BeforeTombstones,
    /// Fail before `CompilerStore` publish after shard and tombstones committed.
    StorePublish,
}

#[derive(Clone, Debug)]
pub struct RepoImportOptions {
    pub lock_wait: Duration,
    /// Defaults to `<data_dir>/compiler-store`.
    pub store_root: Option<PathBuf>,
    pub store_options: StoreOptions,
    /// Write compact `CompilerDoc` slots into shard docs (default `true`).
    /// `false` writes shard docs without compiler facts, makes no-op
    /// equivalence compare against `None` compiler facts, skips store
    /// publication, and invalidates prior store entries for imported paths.
    pub include_compiler_doc: bool,
    pub compress_compiler: bool,
    /// Default `true`: skip shard writes and tombstones for live docs that
    /// already match planned `blob` + effective compact `CompilerDoc`
    /// (`None` when `include_compiler_doc` is `false`) + `FileGraph` +
    /// `has_graph` (store entries are upserted or invalidated per
    /// `include_compiler_doc` regardless).
    pub skip_identical_live_docs: bool,
    /// Fault injection hook for deterministic failure-path tests/callers.
    pub fault_point: Option<ImportFaultPoint>,
}

impl Default for RepoImportOptions {
    fn default() -> Self {
        Self {
            lock_wait: Duration::from_secs(5),
            store_root: None,
            store_options: StoreOptions::default(),
            include_compiler_doc: true,
            compress_compiler: true,
            skip_identical_live_docs: true,
            fault_point: None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ImportDurability {
    /// Delta shard (if any), tombstones, and `CompilerStore` manifest all committed.
    Committed,
    /// Nothing durable changed (lock timeout, unregistered repo, invalid plan,
    /// or shard write failure before shard finalize).
    AbortedBeforeShard,
    /// New delta shard is durable on disk, tombstones were only partially (or
    /// not) applied, and `CompilerStore` manifest was NOT published.
    ShardCommittedTombstonesIncomplete,
    /// New delta shard is durable and superseded old docs tombstoned, but
    /// `CompilerStore` manifest publish failed (shard IS queryable via Engine;
    /// store manifest left at its prior state).
    ShardCommittedStoreNotPublished,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ImportReport {
    pub repo: String,
    pub docs_planned: u64,
    pub docs_written: u64,
    pub docs_unchanged: u64,
    pub tombstones_written: u64,
    pub store_entries_upserted: u64,
    pub store_payloads_written: u64,
    pub store_payloads_reused: u64,
    pub unrelated_live_docs_untouched: u64,
    pub shard_path: Option<PathBuf>,
    pub store_root: PathBuf,
    pub planner_generation: u64,
    pub durability: ImportDurability,
    pub shard_committed: bool,
    pub tombstones_committed: bool,
    /// True when `CompilerStore` entries were published by this call. False
    /// when skipped (`store_publish_skipped`) or when store phase failed.
    pub store_published: bool,
    /// True when `include_compiler_doc == false` cleanly skipped store
    /// publication and invalidated prior store entries for imported paths.
    #[serde(default)]
    pub store_publish_skipped: bool,
    /// Number of prior `CompilerStore` manifest entries removed for imported
    /// paths during skipped store publication (`include_compiler_doc=false`).
    #[serde(default)]
    pub store_entries_invalidated: u64,
    pub diagnostics: Vec<Diagnostic>,
    pub error_message: Option<String>,
}

impl ImportReport {
    pub fn is_fully_committed(&self) -> bool {
        self.durability == ImportDurability::Committed
    }

    fn base(repo: &str, plan: &ImportPlan, options: &RepoImportOptions, data_dir: &Path) -> Self {
        Self {
            repo: repo.to_string(),
            docs_planned: plan.documents.len() as u64,
            docs_written: 0,
            docs_unchanged: 0,
            tombstones_written: 0,
            store_entries_upserted: 0,
            store_payloads_written: 0,
            store_payloads_reused: 0,
            unrelated_live_docs_untouched: 0,
            shard_path: None,
            store_root: options
                .store_root
                .clone()
                .unwrap_or_else(|| data_dir.join(DEFAULT_STORE_SUBDIR)),
            planner_generation: plan.planner_generation,
            durability: ImportDurability::AbortedBeforeShard,
            shard_committed: false,
            tombstones_committed: false,
            store_published: false,
            store_publish_skipped: false,
            store_entries_invalidated: 0,
            diagnostics: Vec::new(),
            error_message: None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ImportErrorKind {
    LockTimeout,
    RepoNotRegistered,
    InvalidRepoName,
    InvalidPlan,
    ShardWriteFailed,
    TombstoneFailed,
    StorePublishFailed,
    IoFailed,
}

/// Error carrying the full `ImportReport` (with committed-phase flags, exact
/// counts, durability state, and diagnostics) so callers can always see what
/// landed durably on disk even on partial failure.
#[derive(Debug)]
pub struct ImportError {
    pub kind: ImportErrorKind,
    pub message: String,
    pub report: ImportReport,
}

impl std::fmt::Display for ImportError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:?}: {}", self.kind, self.message)
    }
}

impl std::error::Error for ImportError {}

fn push_diag(
    report: &mut ImportReport,
    severity: DiagnosticSeverity,
    code: &str,
    message: impl Into<String>,
    path: Option<String>,
) {
    let message = message.into();
    report.diagnostics.push(Diagnostic {
        severity,
        code: code.to_string(),
        message,
        path,
        record: None,
        count: 1,
    });
}

fn make_err(
    kind: ImportErrorKind,
    mut report: ImportReport,
    durability: ImportDurability,
    code: &str,
    message: String,
) -> ImportError {
    report.durability = durability;
    report.error_message = Some(message.clone());
    push_diag(&mut report, DiagnosticSeverity::Error, code, message.clone(), None);
    ImportError {
        kind,
        message,
        report,
    }
}

fn lock_safe_repo_name(repo: &str) -> bool {
    !repo.is_empty()
        && repo.len() <= 255
        && repo != "."
        && repo != ".."
        && !repo.contains('/')
        && !repo.contains('\\')
        && !repo.chars().any(|c| c.is_control() || c == '\0')
}

fn canonical_rel(path: &str) -> bool {
    normalize_plain_relative(path).map(|p| p == path).unwrap_or(false)
}

/// Import `plan` atomically into registered `repo` under `<data_dir>`.
pub fn import_plan_to_repo(
    data_dir: &Path,
    repo: &str,
    plan: &ImportPlan,
    options: &RepoImportOptions,
) -> Result<ImportReport, ImportError> {
    let base_report = ImportReport::base(repo, plan, options, data_dir);

    if !lock_safe_repo_name(repo) {
        return Err(make_err(
            ImportErrorKind::InvalidRepoName,
            base_report,
            ImportDurability::AbortedBeforeShard,
            "import.invalid_repo_name",
            format!("repo {repo:?} is not a lock-safe repo name (no '/', '\\\\', control chars)"),
        ));
    }

    // ONE per-repo RepoLock held across shard write, tombstones, and store publish.
    let Some(_repo_lock) = RepoLock::acquire(data_dir, repo, options.lock_wait) else {
        return Err(make_err(
            ImportErrorKind::LockTimeout,
            base_report,
            ImportDurability::AbortedBeforeShard,
            "import.lock_timeout",
            format!("could not acquire RepoLock for {repo} within {:?}", options.lock_wait),
        ));
    };

    let state = match repo_state(data_dir, repo) {
        Ok(s) if s.name == repo => s,
        Ok(s) => {
            return Err(make_err(
                ImportErrorKind::RepoNotRegistered,
                base_report,
                ImportDurability::AbortedBeforeShard,
                "import.repo_not_registered",
                format!("state name {:?} != repo {:?}", s.name, repo),
            ));
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            return Err(make_err(
                ImportErrorKind::RepoNotRegistered,
                base_report,
                ImportDurability::AbortedBeforeShard,
                "import.repo_not_registered",
                format!("repo '{repo}' is not registered under data_dir {}", data_dir.display()),
            ));
        }
        Err(e) => {
            return Err(make_err(
                ImportErrorKind::IoFailed,
                base_report,
                ImportDurability::AbortedBeforeShard,
                "import.state_io_error",
                format!("reading RepoState for '{repo}': {e}"),
            ));
        }
    };
    let _ = state; // never written back: HEAD/worktree state stays unchanged

    let shards_dir = data_dir.join("shards");
    if let Err(e) = std::fs::create_dir_all(&shards_dir) {
        return Err(make_err(
            ImportErrorKind::IoFailed,
            base_report,
            ImportDurability::AbortedBeforeShard,
            "import.shards_dir_failed",
            format!("creating shards dir {}: {e}", shards_dir.display()),
        ));
    }
    let set = match ShardSet::open_dir(&shards_dir) {
        Ok(s) => s,
        Err(e) => {
            return Err(make_err(
                ImportErrorKind::IoFailed,
                base_report,
                ImportDurability::AbortedBeforeShard,
                "import.open_shards_failed",
                format!("opening ShardSet at {}: {e}", shards_dir.display()),
            ));
        }
    };

    // Deterministic dedup of planned paths.
    let mut doc_refs: Vec<&crate::PlannedDoc> = plan.documents.iter().collect();
    doc_refs.sort_by(|a, b| {
        a.meta.path.cmp(&b.meta.path).then_with(|| a.meta.blob.cmp(&b.meta.blob))
    });
    let mut planned_map: BTreeMap<String, &crate::PlannedDoc> = BTreeMap::new();
    let mut duplicate_inputs = 0u64;
    for doc in doc_refs {
        if planned_map.insert(doc.meta.path.clone(), doc).is_some() {
            duplicate_inputs += 1;
        }
    }
    let mut report = base_report;
    if duplicate_inputs > 0 {
        push_diag(
            &mut report,
            DiagnosticSeverity::Info,
            "import.duplicate_input_paths",
            format!("deduplicated {duplicate_inputs} duplicate input doc path(s) deterministically"),
            None,
        );
    }

    for path in planned_map.keys() {
        if !canonical_rel(path) || Lang::is_secret_path(path) {
            return Err(make_err(
                ImportErrorKind::InvalidPlan,
                report,
                ImportDurability::AbortedBeforeShard,
                "import.invalid_doc_path",
                format!("planned doc path {path:?} is not a safe canonical repo-relative code path"),
            ));
        }
    }
    for (path, doc) in &planned_map {
        if doc.meta.blob != BlobId::from_content(&doc.content)
            || doc.meta.raw_len as usize != doc.content.len()
            || doc.artifact.raw_len != doc.meta.raw_len
        {
            return Err(make_err(
                ImportErrorKind::InvalidPlan,
                report,
                ImportDurability::AbortedBeforeShard,
                "import.inconsistent_meta",
                format!("planned doc {path} blob/raw_len does not match content/artifact"),
            ));
        }
        if let Some(cd) = &doc.compiler {
            if cd.node_keys.len() != doc.artifact.graph.nodes.len()
                || cd.ref_keys.len() != doc.artifact.graph.refs.len()
            {
                return Err(make_err(
                    ImportErrorKind::InvalidPlan,
                    report,
                    ImportDurability::AbortedBeforeShard,
                    "import.misaligned_compiler_keys",
                    format!("planned doc {path} compact node/ref keys not aligned with graph"),
                ));
            }
        }
    }

    // Load live old docs for planned paths, scoped strictly to this repo name.
    let mut old_by_path: BTreeMap<String, Vec<(usize, u32, DocMeta)>> = BTreeMap::new();
    let mut unrelated_live = 0u64;
    for (si, docid, dm) in set.visible_docs() {
        let doc_repo = set
            .shard(si)
            .and_then(|s| s.meta().repos.get(dm.repo_id as usize))
            .map(String::as_str);
        if doc_repo != Some(repo) {
            continue;
        }
        if planned_map.contains_key(&dm.path) {
            old_by_path.entry(dm.path.clone()).or_default().push((si, docid, dm));
        } else {
            unrelated_live += 1;
        }
    }
    report.unrelated_live_docs_untouched = unrelated_live;

    let mut to_write: Vec<(String, &crate::PlannedDoc, Option<Vec<u8>>)> = Vec::new();
    let mut tomb_by_shard: BTreeMap<PathBuf, BTreeSet<u32>> = BTreeMap::new();

    for (path, doc) in &planned_map {
        let olds = old_by_path.get(path);
        let first_old = olds.and_then(|v| v.first());
        let effective_compiler = if options.include_compiler_doc {
            doc.compiler.as_ref()
        } else {
            None
        };

        let equivalent = options.skip_identical_live_docs && match first_old {
            Some((osi, odid, odm)) => {
                let stored_cd = set.compiler_doc(*osi, *odid);
                odm.blob == doc.meta.blob
                    && stored_cd.as_ref() == effective_compiler
                    && set.file_graph(*osi, *odid).as_ref() == Some(&doc.artifact.graph)
                    && set.has_graph(*osi, *odid) == doc.has_graph
            }
            None => false,
        };

        if equivalent {
            report.docs_unchanged += 1;
            continue;
        }

        // Preserve raw decompressed service_json bytes from old live doc.
        let preserved_service = first_old.and_then(|(osi, odid, _)| set.service_json(*osi, *odid));
        to_write.push((path.clone(), doc, preserved_service));

        if let Some(olds) = olds {
            for (osi, odid, _) in olds {
                if let Some(spath) = set.shard(*osi).map(|s| s.path().to_path_buf()) {
                    tomb_by_shard.entry(spath).or_default().insert(*odid);
                }
            }
        }
    }

    if !to_write.is_empty() {
        if options.fault_point == Some(ImportFaultPoint::BeforeShardWrite) {
            return Err(make_err(
                ImportErrorKind::ShardWriteFailed,
                report,
                ImportDurability::AbortedBeforeShard,
                "import.shard_write_failed",
                "fault injection: abort before ShardWriter creation".to_string(),
            ));
        }

        let mut writer = match ShardWriter::new(&shards_dir) {
            Ok(w) => w,
            Err(e) => {
                return Err(make_err(
                    ImportErrorKind::ShardWriteFailed,
                    report,
                    ImportDurability::AbortedBeforeShard,
                    "import.shard_writer_new_failed",
                    format!("creating ShardWriter in {}: {e}", shards_dir.display()),
                ));
            }
        };

        for (_, doc, service_bytes) in &to_write {
            let mut smeta = doc.meta.clone();
            // Single-repo shard: repos = [repo] -> repo_id must be 0.
            smeta.repo_id = 0;
            let wopts = DocWriteOptions {
                has_graph: Some(doc.has_graph),
                compiler: if options.include_compiler_doc {
                    doc.compiler.clone()
                } else {
                    None
                },
                service_json: service_bytes.clone(),
                compress_compiler: options.compress_compiler,
                compress_service: true,
            };
            if let Err(e) = writer.add_doc_with_options(&smeta, &doc.content, &doc.artifact, &wopts) {
                drop(writer);
                return Err(make_err(
                    ImportErrorKind::ShardWriteFailed,
                    report,
                    ImportDurability::AbortedBeforeShard,
                    "import.shard_add_doc_failed",
                    format!("ShardWriter add_doc_with_options failed: {e}"),
                ));
            }
        }

        if options.fault_point == Some(ImportFaultPoint::BeforeShardFinish) {
            // Dropping unfinalized ShardWriter removes its .tmp and spill dir.
            drop(writer);
            return Err(make_err(
                ImportErrorKind::ShardWriteFailed,
                report,
                ImportDurability::AbortedBeforeShard,
                "import.shard_write_failed",
                "fault injection: ShardWriter dropped before finish".to_string(),
            ));
        }

        match writer.finish(&[repo.to_string()]) {
            Ok(p) => {
                report.shard_path = Some(p);
                report.docs_written = to_write.len() as u64;
                report.shard_committed = true;
            }
            Err(e) => {
                return Err(make_err(
                    ImportErrorKind::ShardWriteFailed,
                    report,
                    ImportDurability::AbortedBeforeShard,
                    "import.shard_finish_failed",
                    format!("ShardWriter finish failed (temp cleaned by Drop): {e}"),
                ));
            }
        }
    }

    // Tombstone superseded old docs by exact old shard file path.
    report.tombstones_committed = true;
    if !tomb_by_shard.is_empty() {
        if options.fault_point == Some(ImportFaultPoint::BeforeTombstones) {
            return Err(make_err(
                ImportErrorKind::TombstoneFailed,
                report,
                ImportDurability::ShardCommittedTombstonesIncomplete,
                "import.tombstones_failed",
                "fault injection: delta shard committed before tombstones".to_string(),
            ));
        }
        for (spath, docids) in &tomb_by_shard {
            let ids: Vec<u32> = docids.iter().copied().collect();
            let res = Shard::open(spath).and_then(|mut shard| shard.delete_docs(&ids));
            match res {
                Ok(()) => {
                    report.tombstones_written += ids.len() as u64;
                }
                Err(e) => {
                    return Err(make_err(
                        ImportErrorKind::TombstoneFailed,
                        report,
                        ImportDurability::ShardCommittedTombstonesIncomplete,
                        "import.tombstones_failed",
                        format!("tombstoning superseded docs in {} failed after {e}", spath.display()),
                    ));
                }
            }
        }
    }

    if report.docs_unchanged > 0 {
        let unchanged = report.docs_unchanged;
        push_diag(
            &mut report,
            DiagnosticSeverity::Info,
            "import.docs_unchanged_skipped",
            format!("{unchanged} unchanged live docs skipped without shard writes"),
            None,
        );
    }

    // Store phase: publish compiler facts (include_compiler_doc=true) or
    // explicitly skip publication and invalidate prior store entries for the
    // imported paths (include_compiler_doc=false). Lock still held.
    if options.fault_point == Some(ImportFaultPoint::StorePublish) {
        let msg = if options.include_compiler_doc {
            "fault injection: shard and tombstones committed but store publish failed/skipped"
        } else {
            "fault injection: compiler-free shard committed but store cleanup did not complete"
        };
        return Err(make_err(
            ImportErrorKind::StorePublishFailed,
            report,
            ImportDurability::ShardCommittedStoreNotPublished,
            "import.store_publish_failed",
            msg.to_string(),
        ));
    }

    let store_root = report.store_root.clone();
    let store = match CompilerStore::with_options(&store_root, options.store_options.clone()) {
        Ok(s) => s,
        Err(e) => {
            let shard_desc = format!("{:?}", report.shard_path);
            return Err(make_err(
                ImportErrorKind::StorePublishFailed,
                report,
                ImportDurability::ShardCommittedStoreNotPublished,
                "import.store_open_failed",
                format!("shard ({shard_desc}) committed but opening CompilerStore failed: {e}"),
            ));
        }
    };

    if options.include_compiler_doc {
        match store.publish_plan(repo, plan) {
            Ok(pub_rep) => {
                report.store_entries_upserted = pub_rep.upserted_paths.len() as u64;
                report.store_payloads_written = pub_rep.payloads_written as u64;
                report.store_payloads_reused = pub_rep.payloads_reused as u64;
                report.store_published = true;
                report.store_publish_skipped = false;
                report.store_entries_invalidated = 0;
                report.durability = ImportDurability::Committed;
                report.shard_committed = true;
                report.tombstones_committed = true;
                Ok(report)
            }
            Err(e) => {
                let kind_str = match &e {
                    StoreError::LimitExceeded { .. } => "limit exceeded",
                    StoreError::CorruptManifest { .. } => "corrupt store manifest",
                    _ => "store publish error",
                };
                let shard_desc = format!("{:?}", report.shard_path);
                Err(make_err(
                    ImportErrorKind::StorePublishFailed,
                    report,
                    ImportDurability::ShardCommittedStoreNotPublished,
                    "import.store_publish_failed",
                    format!(
                        "shard ({shard_desc}) and tombstones committed durably, but CompilerStore publish failed ({kind_str}): {e}. Store manifest was not modified."
                    ),
                ))
            }
        }
    } else {
        let paths_sorted: Vec<String> = planned_map.keys().cloned().collect();
        match store.invalidate(repo, &paths_sorted) {
            Ok(removed) => {
                report.store_entries_invalidated = removed as u64;
                report.store_publish_skipped = true;
                report.store_published = false;
                report.store_entries_upserted = 0;
                report.store_payloads_written = 0;
                report.store_payloads_reused = 0;
                report.durability = ImportDurability::Committed;
                report.shard_committed = true;
                report.tombstones_committed = true;
                push_diag(
                    &mut report,
                    DiagnosticSeverity::Info,
                    "import.store_publish_skipped",
                    format!("store publication skipped (include_compiler_doc=false); invalidated {removed} prior store entries for imported paths"),
                    None,
                );
                Ok(report)
            }
            Err(e) => {
                let shard_desc = format!("{:?}", report.shard_path);
                Err(make_err(
                    ImportErrorKind::StorePublishFailed,
                    report,
                    ImportDurability::ShardCommittedStoreNotPublished,
                    "import.store_invalidate_failed",
                    format!(
                        "compiler-free shard ({shard_desc}) committed, but invalidating prior CompilerStore entries failed: {e}. Store manifest was not modified."
                    ),
                ))
            }
        }
    }
}

/// Default `CompilerStore` root directory used by `import_plan_to_repo`.
pub fn default_compiler_store_root(data_dir: &Path) -> PathBuf {
    data_dir.join(DEFAULT_STORE_SUBDIR)
}
