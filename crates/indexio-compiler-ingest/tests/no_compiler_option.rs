use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use indexio_compiler_ingest::{
    import_plan_to_repo, plan_index, CompilerStore, ImportDurability, ImportErrorKind,
    ImportFaultPoint, MapSourceProvider, PlanOptions, RepoImportOptions,
};
use indexio_index::ShardSet;
use indexio_ingest::Cas;
use indexio_types::{BlobId, CompilerDoc};
use protobuf::MessageField;
use scip::types::{symbol_information, Document, Metadata, Occurrence, PositionEncoding, SymbolInformation};

static TMP_COUNTER: AtomicU64 = AtomicU64::new(1);

struct TempDirGuard(PathBuf);
impl TempDirGuard {
    fn new(tag: &str) -> Self {
        let id = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!("no-comp-opt-{tag}-{}-{id}", std::process::id()));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).unwrap();
        Self(p)
    }
    fn path(&self) -> &Path {
        &self.0
    }
}
impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

const A_TEXT: &str = "pub fn alpha_fn() { beta_fn(); }\n";
const B_TEXT: &str = "pub fn beta_fn() -> u32 { 3 }\n";
const OTHER_TEXT: &str = "pub fn omitted_fn() {}\n";

const A_KEY: &str = "rust-analyzer cargo p 1.0.0 p/alpha_fn().";
const B_KEY: &str = "rust-analyzer cargo p 1.0.0 p/beta_fn().";

fn span_of(text: &str, needle: &str) -> Vec<i32> {
    let off = text.find(needle).unwrap();
    let line = text[..off].matches('\n').count() as i32;
    let ls = text[..off].rfind('\n').map(|i| i + 1).unwrap_or(0);
    let sc = (off - ls) as i32;
    vec![line, sc, sc + needle.len() as i32]
}

fn build_scip() -> scip::types::Index {
    let mut def_a = Occurrence {
        symbol: A_KEY.to_string(),
        range: span_of(A_TEXT, "alpha_fn"),
        symbol_roles: 1,
        ..Default::default()
    };
    def_a.enclosing_range = vec![0, 0, 0, A_TEXT.len() as i32 - 1];
    let mut def_b = Occurrence {
        symbol: B_KEY.to_string(),
        range: span_of(B_TEXT, "beta_fn"),
        symbol_roles: 1,
        ..Default::default()
    };
    def_b.enclosing_range = vec![0, 0, 0, B_TEXT.len() as i32 - 1];

    let mk_si = |k: &str, n: &str| SymbolInformation {
        symbol: k.to_string(),
        display_name: n.to_string(),
        kind: symbol_information::Kind::Function.into(),
        ..Default::default()
    };
    scip::types::Index {
        metadata: MessageField::some(Metadata {
            project_root: "file:///repo".to_string(),
            ..Default::default()
        }),
        documents: vec![
            Document {
                relative_path: "src/a.rs".to_string(),
                language: "rust".to_string(),
                position_encoding: PositionEncoding::UTF8CodeUnitOffsetFromLineStart.into(),
                symbols: vec![mk_si(A_KEY, "alpha_fn")],
                occurrences: vec![
                    def_a,
                    Occurrence {
                        symbol: B_KEY.to_string(),
                        range: span_of(A_TEXT, "beta_fn"),
                        symbol_roles: 8,
                        ..Default::default()
                    },
                ],
                ..Default::default()
            },
            Document {
                relative_path: "src/b.rs".to_string(),
                language: "rust".to_string(),
                position_encoding: PositionEncoding::UTF8CodeUnitOffsetFromLineStart.into(),
                symbols: vec![mk_si(B_KEY, "beta_fn")],
                occurrences: vec![def_b],
                ..Default::default()
            },
        ],
        ..Default::default()
    }
}

fn setup_repo(data_dir: &Path, repo: &str) -> MapSourceProvider {
    let work = data_dir.join("work");
    std::fs::create_dir_all(work.join("src")).unwrap();
    std::fs::write(work.join("src/a.rs"), A_TEXT).unwrap();
    std::fs::write(work.join("src/b.rs"), B_TEXT).unwrap();
    std::fs::write(work.join("src/other.rs"), OTHER_TEXT).unwrap();
    std::fs::create_dir_all(data_dir).unwrap();
    let cas = Cas::open(&data_dir.join("cas")).unwrap();
    indexio_ingest::index_repo(&work, repo, data_dir, &cas).unwrap();
    MapSourceProvider::new()
        .with_file("src/a.rs", A_TEXT.as_bytes())
        .with_file("src/b.rs", B_TEXT.as_bytes())
        .with_file("src/other.rs", OTHER_TEXT.as_bytes())
}

fn compiler_plan(sources: &MapSourceProvider) -> indexio_compiler_ingest::ImportPlan {
    let loaded = indexio_scip::read_scip_bytes(
        &protobuf::Message::write_to_bytes(&build_scip()).unwrap(),
        &indexio_scip::ReadOptions::default(),
    )
    .unwrap();
    plan_index(&loaded.index, sources, PlanOptions::default())
}

fn live_compiler_by_path(set: &ShardSet, repo: &str) -> Vec<(String, Option<CompilerDoc>)> {
    let mut out = Vec::new();
    for (si, docid, dm) in set.visible_docs() {
        let r = set.shard(si).and_then(|s| s.meta().repos.get(dm.repo_id as usize)).map(String::as_str);
        if r == Some(repo) {
            out.push((dm.path.clone(), set.compiler_doc(si, docid)));
        }
    }
    out.sort_by(|a, b| a.0.cmp(&b.0));
    out
}

fn cidx_set(shards_dir: &Path) -> BTreeSet<String> {
    std::fs::read_dir(shards_dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("cidx"))
        .map(|p| p.file_name().unwrap().to_string_lossy().into_owned())
        .collect()
}

fn blob_a() -> BlobId {
    BlobId::from_content(A_TEXT.as_bytes())
}
fn blob_b() -> BlobId {
    BlobId::from_content(B_TEXT.as_bytes())
}

#[test]
fn false_repeated_noop_true_false_true_and_store_consistency() {
    assert!(RepoImportOptions::default().include_compiler_doc, "default include_compiler_doc stays true");

    let guard = TempDirGuard::new("cycle");
    let data_dir = guard.path().join("data");
    let repo = "cycle-repo";
    let sources = setup_repo(&data_dir, repo);
    let plan = compiler_plan(&sources);

    // Seed an unrelated store manifest entry for an omitted path (src/other.rs).
    let mut other_plan = plan.clone();
    other_plan.documents = vec![{
        let mut d = plan.documents[0].clone();
        d.meta.path = "src/other.rs".to_string();
        d
    }];
    let store_root = data_dir.join("compiler-store");
    CompilerStore::open(&store_root).unwrap().publish_plan(repo, &other_plan).unwrap();

    // 1. True import -> shard has compiler_doc, store has facts.
    let t1 = import_plan_to_repo(&data_dir, repo, &plan, &RepoImportOptions::default()).unwrap();
    assert!(t1.is_fully_committed() && t1.store_published && !t1.store_publish_skipped);
    let store = CompilerStore::open(&store_root).unwrap();
    assert!(store.lookup(repo, "src/a.rs", blob_a()).unwrap().is_some());
    assert!(store.lookup(repo, "src/b.rs", blob_b()).unwrap().is_some());

    // 2. Switch true -> false: removes shard compiler facts and prior store entries.
    let mut false_opts = RepoImportOptions {
        include_compiler_doc: false,
        ..Default::default()
    };
    let f1 = import_plan_to_repo(&data_dir, repo, &plan, &false_opts).unwrap();
    assert!(f1.is_fully_committed(), "include_compiler_doc=false with store skipped is a clean commit");
    assert_eq!(f1.durability, ImportDurability::Committed);
    assert_eq!(f1.docs_written, 2, "true->false rewrites shard docs without compiler facts");
    assert!(f1.tombstones_written >= 2);
    assert!(!f1.store_published);
    assert!(f1.store_publish_skipped);
    assert_eq!(f1.store_entries_upserted, 0);
    assert_eq!(f1.store_entries_invalidated, 2, "prior store entries for imported paths invalidated");
    assert_eq!(f1.store_payloads_written, 0);

    {
        let ss = ShardSet::open_dir(&data_dir.join("shards")).unwrap();
        for (p, cd) in live_compiler_by_path(&ss, repo) {
            if p == "src/a.rs" || p == "src/b.rs" {
                assert!(cd.is_none(), "live doc for {p} has no compiler_doc after true->false");
            }
        }
        for k in [A_KEY, B_KEY] {
            let live_hits = ss.compiler_symbol_postings(k);
            assert!(live_hits.iter().all(|&(si, d, _)| ss.doc(si, d).map(|m| m.path != "src/a.rs" && m.path != "src/b.rs").unwrap_or(true)), "no live compiler postings for imported paths after false import");
        }
    }
    // Store now rejects imported paths (no stale compiler facts) but keeps unrelated store entry.
    assert!(store.lookup(repo, "src/a.rs", blob_a()).unwrap().is_none());
    assert!(store.lookup(repo, "src/b.rs", blob_b()).unwrap().is_none());
    assert!(store.lookup(repo, "src/other.rs", blob_a()).unwrap().is_some(), "unrelated store manifest entry preserved");

    let manifest_path = store.manifest_path_for_repo(repo).unwrap();
    let manifest_bytes_f1 = std::fs::read(&manifest_path).unwrap();
    let cidx_f1 = cidx_set(&data_dir.join("shards"));

    // 3. Repeated false no-op: equivalence compares effective None == stored None.
    let f2 = import_plan_to_repo(&data_dir, repo, &plan, &false_opts).unwrap();
    assert!(f2.is_fully_committed());
    assert_eq!(f2.docs_written, 0, "repeated false import is a shard no-op (not rewritten against Some plan)");
    assert_eq!(f2.tombstones_written, 0);
    assert_eq!(f2.docs_unchanged, 2);
    assert_eq!(f2.shard_path, None);
    assert!(f2.store_publish_skipped && !f2.store_published);
    assert_eq!(f2.store_entries_invalidated, 0);
    assert_eq!(cidx_set(&data_dir.join("shards")), cidx_f1, "no shard churn on repeated false");
    assert_eq!(std::fs::read(&manifest_path).unwrap(), manifest_bytes_f1, "no store manifest rewrite on 0 invalidations");

    // 4. Switch false -> true restores compiler facts and republishes store.
    let t2 = import_plan_to_repo(&data_dir, repo, &plan, &RepoImportOptions::default()).unwrap();
    assert!(t2.is_fully_committed());
    assert_eq!(t2.docs_written, 2, "false->true rewrites shard docs with compiler facts");
    assert!(t2.store_published && !t2.store_publish_skipped);
    assert_eq!(t2.store_entries_upserted, 2);
    assert!(t2.store_payloads_written > 0 || t2.store_payloads_reused == 2);
    assert!(store.lookup(repo, "src/a.rs", blob_a()).unwrap().is_some());
    assert!(store.lookup(repo, "src/b.rs", blob_b()).unwrap().is_some());
    let ss = ShardSet::open_dir(&data_dir.join("shards")).unwrap();
    for (p, cd) in live_compiler_by_path(&ss, repo) {
        if p == "src/a.rs" || p == "src/b.rs" {
            assert!(cd.is_some(), "live doc for {p} has compiler_doc restored");
        }
    }
    drop(ss);
    false_opts.fault_point = None;
}

#[test]
fn false_store_cleanup_failure_reports_partial_and_retry_converges() {
    let guard = TempDirGuard::new("clean-fail");
    let data_dir = guard.path().join("data");
    let repo = "clean-fail-repo";
    let sources = setup_repo(&data_dir, repo);
    let plan = compiler_plan(&sources);

    // True baseline gives store entries for both paths.
    import_plan_to_repo(&data_dir, repo, &plan, &RepoImportOptions::default()).unwrap();
    let store = CompilerStore::open(data_dir.join("compiler-store")).unwrap();
    let mpath = store.manifest_path_for_repo(repo).unwrap();
    let store_bytes_before = std::fs::read(&mpath).unwrap();

    // False import with fault at store phase -> shard committed without compiler facts, store cleanup NOT done.
    let err = import_plan_to_repo(&data_dir, repo, &plan, &RepoImportOptions {
        include_compiler_doc: false,
        fault_point: Some(ImportFaultPoint::StorePublish),
        ..Default::default()
    })
    .unwrap_err();
    assert_eq!(err.kind, ImportErrorKind::StorePublishFailed);
    assert_eq!(err.report.durability, ImportDurability::ShardCommittedStoreNotPublished);
    assert_eq!(err.report.docs_written, 2);
    assert!(err.report.shard_committed && err.report.tombstones_committed);
    assert!(!err.report.store_published && !err.report.store_publish_skipped);
    assert_eq!(err.report.store_entries_invalidated, 0);
    assert!(indexio_ingest::RepoLock::acquire(&data_dir, repo, std::time::Duration::from_millis(100)).is_some());

    // Partial state: shard live docs already compiler-free, store still has old compiler entries (reported accurately).
    assert!(store.lookup(repo, "src/a.rs", blob_a()).unwrap().is_some(), "prior store entry still present after failed cleanup");
    assert_eq!(std::fs::read(&mpath).unwrap(), store_bytes_before);

    // Real failure without fault hook via store_root manifests blocker file.
    {
        let block_store = guard.path().join("block-store");
        std::fs::create_dir_all(&block_store).unwrap();
        std::fs::write(block_store.join("manifests"), b"not a dir").unwrap();
        let e2 = import_plan_to_repo(&data_dir, repo, &plan, &RepoImportOptions {
            include_compiler_doc: false,
            store_root: Some(block_store),
            ..Default::default()
        })
        .unwrap_err();
        assert_eq!(e2.kind, ImportErrorKind::StorePublishFailed);
        assert_eq!(e2.report.durability, ImportDurability::ShardCommittedStoreNotPublished);
        assert!(!e2.report.store_publish_skipped);
    }

    // Retry with include_compiler_doc=false and no fault -> shard no-op (effective None equivalence) and store cleanup completes.
    let retry = import_plan_to_repo(&data_dir, repo, &plan, &RepoImportOptions {
        include_compiler_doc: false,
        ..Default::default()
    })
    .unwrap();
    assert!(retry.is_fully_committed());
    assert_eq!(retry.durability, ImportDurability::Committed);
    assert_eq!(retry.docs_written, 0, "retry skips shard rewrite because effective compiler is already None");
    assert_eq!(retry.tombstones_written, 0);
    assert_eq!(retry.docs_unchanged, 2);
    assert!(retry.store_publish_skipped && !retry.store_published);
    assert_eq!(retry.store_entries_invalidated, 2, "retry invalidates surviving prior store entries");

    assert!(store.lookup(repo, "src/a.rs", blob_a()).unwrap().is_none());
    assert!(store.lookup(repo, "src/b.rs", blob_b()).unwrap().is_none());
    assert!(store.lookup(repo, "src/other.rs", blob_a()).unwrap().is_none(), "unseeded path absent from store");
}
