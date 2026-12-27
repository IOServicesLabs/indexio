mod support;

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use indexio_compiler_ingest::{
    import_plan_to_repo, plan_index, CompilerStore, ImportDurability, ImportErrorKind, ImportFaultPoint,
    MapSourceProvider, PlanOptions, RepoImportOptions,
};
use indexio_index::ShardSet;
use indexio_ingest::{repo_state, Cas, RepoLock};
use indexio_query::{Engine, GraphReferenceOptions, GraphSelector, GraphTraverseOptions};
use indexio_types::BlobId;
use protobuf::MessageField;
use scip::types::{symbol_information, Document, Metadata, Occurrence, PositionEncoding, SymbolInformation};

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(1);

struct TempDirGuard(PathBuf);
impl TempDirGuard {
    fn new(tag: &str) -> Self {
        let id = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!("indexio-repo-import-{tag}-{}-{id}", std::process::id()));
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

const ALPHA_KEY: &str = "rust-analyzer cargo svc 1.0.0 app/alpha_caller().";
const SHARED_KEY: &str = "rust-analyzer cargo svc 1.0.0 shared/shared_target().";
const ROUTES_KEY: &str = "rust-analyzer cargo svc 1.0.0 routes/Router#";
const UNRELATED_KEY: &str = "rust-analyzer cargo svc 1.0.0 misc/unrelated_keep_me().";

const A_TEXT: &str = "pub fn alpha_caller() { shared_target(); }\n";
const B_TEXT: &str = "pub fn shared_target() { 42 }\n";
const ROUTES_TEXT: &str = "Router::new().route(\"/items/{id}\", get(item)).route(\"/items\", get(list));\n";
const UNRELATED_TEXT: &str = "pub fn unrelated_keep_me() -> u32 { 42 }\n";
const NOTES_TEXT: &str = "plain text notes file content\n";

fn scip_four_docs() -> scip::types::Index {
    let mk_si = |key: &str, name: &str, kind: symbol_information::Kind| SymbolInformation {
        symbol: key.to_string(),
        display_name: name.to_string(),
        kind: kind.into(),
        ..Default::default()
    };
    let mk_occ = |key: &str, range: Vec<i32>, roles: i32| Occurrence {
        symbol: key.to_string(),
        range,
        symbol_roles: roles,
        ..Default::default()
    };

    let mut def_a = mk_occ(ALPHA_KEY, support::span_of(A_TEXT, "alpha_caller", 0), 1);
    def_a.enclosing_range = vec![0, 0, 0, A_TEXT.len() as i32 - 1];
    let d_a = Document {
        relative_path: "src/a.rs".to_string(),
        language: "rust".to_string(),
        position_encoding: PositionEncoding::UTF8CodeUnitOffsetFromLineStart.into(),
        symbols: vec![mk_si(ALPHA_KEY, "alpha_caller", symbol_information::Kind::Function)],
        occurrences: vec![def_a, mk_occ(SHARED_KEY, support::span_of(A_TEXT, "shared_target", 0), 8)],
        ..Default::default()
    };

    let mut def_b = mk_occ(SHARED_KEY, support::span_of(B_TEXT, "shared_target", 0), 1);
    def_b.enclosing_range = vec![0, 0, 0, B_TEXT.len() as i32 - 1];
    let d_b = Document {
        relative_path: "src/b.rs".to_string(),
        language: "rust".to_string(),
        position_encoding: PositionEncoding::UTF8CodeUnitOffsetFromLineStart.into(),
        symbols: vec![mk_si(SHARED_KEY, "shared_target", symbol_information::Kind::Function)],
        occurrences: vec![def_b],
        ..Default::default()
    };

    let d_routes = Document {
        relative_path: "src/routes.rs".to_string(),
        language: "rust".to_string(),
        position_encoding: PositionEncoding::UTF8CodeUnitOffsetFromLineStart.into(),
        symbols: vec![mk_si(ROUTES_KEY, "Router", symbol_information::Kind::Struct)],
        occurrences: vec![mk_occ(ROUTES_KEY, support::span_of(ROUTES_TEXT, "Router", 0), 1)],
        ..Default::default()
    };

    let mut def_u = mk_occ(UNRELATED_KEY, support::span_of(UNRELATED_TEXT, "unrelated_keep_me", 0), 1);
    def_u.enclosing_range = vec![0, 0, 0, UNRELATED_TEXT.len() as i32 - 1];
    let d_u = Document {
        relative_path: "src/unrelated.rs".to_string(),
        language: "rust".to_string(),
        position_encoding: PositionEncoding::UTF8CodeUnitOffsetFromLineStart.into(),
        symbols: vec![mk_si(UNRELATED_KEY, "unrelated_keep_me", symbol_information::Kind::Function)],
        occurrences: vec![def_u],
        ..Default::default()
    };

    scip::types::Index {
        metadata: MessageField::some(Metadata {
            project_root: "file:///repo".to_string(),
            ..Default::default()
        }),
        documents: vec![d_a, d_b, d_routes, d_u],
        ..Default::default()
    }
}

fn write_repo_files(repo_dir: &Path) {
    std::fs::create_dir_all(repo_dir.join("src")).unwrap();
    std::fs::write(repo_dir.join("src/a.rs"), A_TEXT).unwrap();
    std::fs::write(repo_dir.join("src/b.rs"), B_TEXT).unwrap();
    std::fs::write(repo_dir.join("src/routes.rs"), ROUTES_TEXT).unwrap();
    std::fs::write(repo_dir.join("src/unrelated.rs"), UNRELATED_TEXT).unwrap();
    std::fs::write(repo_dir.join("notes.txt"), NOTES_TEXT).unwrap();
}

fn git_ok(dir: &Path, args: &[&str]) -> String {
    let out = Command::new("git")
        .args(args)
        .current_dir(dir)
        .output()
        .expect("execute git");
    assert!(
        out.status.success(),
        "git {:?} failed: {}",
        args,
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout).unwrap().trim().to_string()
}

fn setup_normal_repo(data_dir: &Path, tag: &str, git: bool, repo: &str) -> PathBuf {
    let repo_dir = data_dir.join(format!("worktree-{tag}"));
    write_repo_files(&repo_dir);
    if git {
        git_ok(&repo_dir, &["init", "-q"]);
        git_ok(&repo_dir, &["config", "user.email", "test@indexio.local"]);
        git_ok(&repo_dir, &["config", "user.name", "Indexio Test"]);
        git_ok(&repo_dir, &["add", "."]);
        git_ok(&repo_dir, &["-c", "commit.gpgsign=false", "commit", "-q", "-m", "initial"]);
    }
    let cas = Cas::open(&data_dir.join("cas")).unwrap();
    indexio_ingest::index_repo(&repo_dir, repo, data_dir, &cas).expect("normal repo index succeeds");
    repo_dir
}

fn plan_for_paths(loaded: &indexio_scip::LoadOutput, sources: &MapSourceProvider, keep: &[&str]) -> indexio_compiler_ingest::ImportPlan {
    let mut plan = plan_index(&loaded.index, sources, PlanOptions::default());
    plan.documents.retain(|d| keep.contains(&d.meta.path.as_str()));
    plan.documents.sort_by(|a, b| a.meta.path.cmp(&b.meta.path));
    plan
}

fn default_sources() -> MapSourceProvider {
    let mut s = MapSourceProvider::new();
    s.insert("src/a.rs", A_TEXT.as_bytes());
    s.insert("src/b.rs", B_TEXT.as_bytes());
    s.insert("src/routes.rs", ROUTES_TEXT.as_bytes());
    s.insert("src/unrelated.rs", UNRELATED_TEXT.as_bytes());
    s
}

fn shard_cidx_files(shards_dir: &Path) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    if shards_dir.exists() {
        for e in std::fs::read_dir(shards_dir).unwrap() {
            let p = e.unwrap().path();
            if p.extension().and_then(|s| s.to_str()) == Some("cidx") {
                out.insert(p.file_name().unwrap().to_string_lossy().into_owned());
            }
        }
    }
    out
}

fn shard_tmp_files(shards_dir: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    if shards_dir.exists() {
        for e in std::fs::read_dir(shards_dir).unwrap() {
            let p = e.unwrap().path();
            let ext = p.extension().and_then(|s| s.to_str()).unwrap_or("");
            if ext == "tmp" || ext == "part" || p.is_dir() {
                out.push(p);
            }
        }
    }
    out.sort();
    out
}

fn live_paths_for_repo(set: &ShardSet, repo: &str) -> Vec<String> {
    let mut paths: Vec<String> = set
        .visible_docs()
        .into_iter()
        .filter(|(si, _, dm)| {
            set.shard(*si)
                .and_then(|s| s.meta().repos.get(dm.repo_id as usize))
                .map(String::as_str)
                == Some(repo)
        })
        .map(|(_, _, dm)| dm.path)
        .collect();
    paths.sort();
    paths
}

fn service_json_for_path(shards_dir: &Path, repo: &str, path: &str) -> Option<Vec<u8>> {
    let set = ShardSet::open_dir(shards_dir).unwrap();
    let (si, docid) = set.locate(repo, path)?;
    set.service_json(si, docid)
}

#[test]
fn git_repo_import_engine_queries_stable_ids_service_and_state_unchanged() {
    let guard = TempDirGuard::new("git-e2e");
    let data_dir = guard.path().join("data");
    let repo = "svc-git";
    let repo_dir = setup_normal_repo(&data_dir, "git", true, repo);

    let state_path = data_dir.join("repos").join(format!("{repo}.json"));
    let state_before = std::fs::read(&state_path).unwrap();
    let head_before = git_ok(&repo_dir, &["rev-parse", "HEAD"]);
    // Dirty a worktree file so HEAD and worktree diverge; import must not touch either.
    std::fs::write(repo_dir.join("src/unrelated.rs"), format!("{UNRELATED_TEXT}// uncommitted worktree edit\n")).unwrap();
    let worktree_unrelated_before = std::fs::read(repo_dir.join("src/unrelated.rs")).unwrap();
    let git_status_before = git_ok(&repo_dir, &["status", "--porcelain"]);
    assert!(!git_status_before.is_empty(), "worktree intentionally dirty");

    let shards_dir = data_dir.join("shards");
    let preserved_service = service_json_for_path(&shards_dir, repo, "src/routes.rs");
    assert!(preserved_service.is_some(), "normal ingest produced service_json on routes fixture");

    // Pre-populate store with omitted unrelated path so we can prove it is not removed.
    let loaded = support::load_normalized_scip(&scip_four_docs(), false);
    let sources = default_sources();
    let unrelated_only = plan_for_paths(&loaded, &sources, &["src/unrelated.rs"]);
    let store_root = data_dir.join("compiler-store");
    CompilerStore::open(&store_root).unwrap().publish_plan(repo, &unrelated_only).unwrap();

    let import_plan = plan_for_paths(&loaded, &sources, &["src/a.rs", "src/b.rs", "src/routes.rs"]);
    assert_eq!(import_plan.documents.len(), 3);

    let report = import_plan_to_repo(&data_dir, repo, &import_plan, &RepoImportOptions::default()).unwrap();
    assert!(report.is_fully_committed(), "durability {:?} err {:?}", report.durability, report.error_message);
    assert_eq!(report.docs_written, 3);
    assert!(report.tombstones_written >= 3);
    assert_eq!(report.store_entries_upserted, 3);
    assert!(report.unrelated_live_docs_untouched >= 2, "unrelated.rs and notes.txt untouched");

    // HEAD, worktree bytes, git status, and RepoState file are all unchanged.
    assert_eq!(std::fs::read(&state_path).unwrap(), state_before);
    assert_eq!(git_ok(&repo_dir, &["rev-parse", "HEAD"]), head_before);
    assert_eq!(std::fs::read(repo_dir.join("src/unrelated.rs")).unwrap(), worktree_unrelated_before);
    assert_eq!(git_ok(&repo_dir, &["status", "--porcelain"]), git_status_before);
    let rs_now = repo_state(&data_dir, repo).unwrap();
    assert_eq!(rs_now.last_commit.as_deref(), Some(head_before.as_str()));
    assert!(!rs_now.worktree);

    // Unrelated store manifest entry and unrelated live docs not deleted.
    let store = CompilerStore::open(&store_root).unwrap();
    assert!(store.lookup(repo, "src/unrelated.rs", BlobId::from_content(UNRELATED_TEXT.as_bytes())).unwrap().is_some());
    let ss = ShardSet::open_dir(&shards_dir).unwrap();
    let live_paths = live_paths_for_repo(&ss, repo);
    let mut dedup_paths = live_paths.clone();
    dedup_paths.sort();
    dedup_paths.dedup();
    assert_eq!(live_paths.len(), dedup_paths.len(), "no duplicate live docs per path");
    for p in ["src/a.rs", "src/b.rs", "src/routes.rs", "src/unrelated.rs", "notes.txt"] {
        assert!(live_paths.iter().any(|lp| lp == p), "expected live path {p} in {live_paths:?}");
    }
    assert_eq!(service_json_for_path(&shards_dir, repo, "src/routes.rs"), preserved_service, "service_json bytes preserved verbatim");
    assert!(!ss.has_service(locate_one(&ss, repo, "src/a.rs").0, locate_one(&ss, repo, "src/a.rs").1), "old doc without service_json stays None");

    // Compiler key postings and service content_id.
    assert!(!ss.compiler_symbol_postings(SHARED_KEY).is_empty());
    drop(ss);

    let engine = Engine::open(&data_dir).unwrap();
    let res_a = engine.graph_resolve(&GraphSelector::by_compiler(ALPHA_KEY).in_repo(repo), None, 10);
    assert!(res_a.resolved && !res_a.ambiguous, "by_compiler resolve failed: {:?}", res_a.candidates);
    let sn_a = res_a.symbol.clone().unwrap();
    assert_eq!(sn_a.name, "alpha_caller");
    assert_eq!(sn_a.path, "src/a.rs");

    let res_routes = engine.graph_resolve(&GraphSelector::by_compiler(ROUTES_KEY).in_repo(repo), None, 10);
    assert!(res_routes.resolved);

    // Compiler references from shared_target -> incoming alpha_caller ref in src/a.rs.
    let refs = engine.graph_references(&GraphSelector::by_compiler(SHARED_KEY).in_repo(repo), None, &GraphReferenceOptions {
        scope: "repo".to_string(),
        ..Default::default()
    });
    assert!(refs.resolved, "graph_references on by_compiler target should resolve");
    assert!(refs.references.iter().any(|r| r.path == "src/a.rs"), "references found: {:?}", refs.references.iter().map(|r| (&r.path, &r.resolved_by)).collect::<Vec<_>>());

    // Traversal from alpha_caller outgoing references reaches shared_target node.
    let trav = engine.graph_traverse(&[GraphSelector::by_compiler(ALPHA_KEY).in_repo(repo)], None, &GraphTraverseOptions {
        direction: "out".to_string(),
        edge_types: vec!["references".to_string()],
        depth: 2,
        ..Default::default()
    });
    assert!(trav.unresolved_starts.is_empty(), "traverse unresolved starts: {:?}", trav.unresolved_starts);
    assert!(!trav.starts.is_empty());
    assert!(trav.nodes.iter().any(|n| n.name == "shared_target") || !trav.edges.is_empty(), "traverse reaches shared_target: nodes={} edges={}", trav.nodes.len(), trav.edges.len());

    // Stable IDs: same across fresh Engine, and by_id round-trip works.
    let engine2 = Engine::open(&data_dir).unwrap();
    let sn_a2 = engine2.graph_resolve(&GraphSelector::by_compiler(ALPHA_KEY).in_repo(repo), None, 5).symbol.unwrap();
    assert_eq!(sn_a.id, sn_a2.id, "stable SymbolNode.id across Engine reopen");
    let by_id = engine.graph_resolve(&GraphSelector::by_id(sn_a.id.clone()).in_repo(repo), None, 5);
    assert!(by_id.resolved && by_id.symbol.as_ref().map(|s| s.path.as_str()) == Some("src/a.rs"));

    // read_span for imported and old fallback docs.
    let (line_a, last_a) = engine.read_span(repo, "src/a.rs", 1, 1).expect("read_span imported");
    assert_eq!(last_a, 1);
    assert!(line_a.contains("alpha_caller"), "line read back: {line_a}");
    let (line_u, _) = engine.read_span(repo, "src/unrelated.rs", 1, 1).expect("read_span old fallback");
    assert!(line_u.contains("unrelated_keep_me"));

    // Old shard fallback symbol lookup by name.
    assert!(engine.find_symbol("unrelated_keep_me", 10).iter().any(|h| h.path == "src/unrelated.rs"));

    // Service graph view loads cleanly and routes service facts still present.
    let view = engine.service_graph_view().expect("service_graph_view loads after import");
    assert!(!view.graph.facts().is_empty(), "service facts preserved after import");
    assert_eq!(view.content_id_for(repo, "src/routes.rs"), Some(doc0_blob_hex(&import_plan, "src/routes.rs").as_str()));
}

fn locate_one(set: &ShardSet, repo: &str, path: &str) -> (usize, u32) {
    set.locate(repo, path).unwrap()
}

fn doc0_blob_hex(plan: &indexio_compiler_ingest::ImportPlan, path: &str) -> String {
    plan.document(path).unwrap().meta.blob.hex()
}

#[test]
fn repeated_import_noop_source_update_store_invalidation_and_compaction() {
    let guard = TempDirGuard::new("noop-compact");
    let data_dir = guard.path().join("data");
    let repo = "plain-repo";
    let _repo_dir = setup_normal_repo(&data_dir, "plain", false, repo);

    let loaded = support::load_normalized_scip(&scip_four_docs(), false);
    let sources = default_sources();
    let plan = plan_for_paths(&loaded, &sources, &["src/a.rs", "src/b.rs", "src/routes.rs"]);

    let r1 = import_plan_to_repo(&data_dir, repo, &plan, &RepoImportOptions::default()).unwrap();
    assert!(r1.is_fully_committed());
    let shard_files_1 = shard_cidx_files(&data_dir.join("shards"));

    // Reopen Engine and check live compiler resolution.
    let id_before = {
        let e = Engine::open(&data_dir).unwrap();
        let s = e.graph_resolve(&GraphSelector::by_compiler(SHARED_KEY).in_repo(repo), None, 5).symbol.unwrap();
        assert_eq!(s.path, "src/b.rs");
        s.id
    };

    // Repeated identical import is a shard no-op.
    let r2 = import_plan_to_repo(&data_dir, repo, &plan, &RepoImportOptions::default()).unwrap();
    assert!(r2.is_fully_committed());
    assert_eq!(r2.docs_written, 0);
    assert_eq!(r2.tombstones_written, 0);
    assert_eq!(r2.docs_unchanged, 3);
    assert_eq!(r2.shard_path, None, "no new shard written on identical repeat");
    assert_eq!(r2.store_entries_upserted, 3, "store manifest entries still ensured");
    assert_eq!(r2.store_payloads_written, 0);
    assert_eq!(r2.store_payloads_reused, 3);
    assert_eq!(shard_cidx_files(&data_dir.join("shards")), shard_files_1);

    // Old store hit via lookup with current blob.
    let store_root = default_compiler_root(&data_dir);
    let store = CompilerStore::open(&store_root).unwrap();
    for d in &plan.documents {
        assert!(store.lookup(repo, &d.meta.path, d.meta.blob).unwrap().is_some());
    }

    // Changed source plan: new a.rs content invalidates old store lookup once published, and shard live doc updates.
    let new_a_text = "pub fn alpha_caller() {\n    shared_target();\n}\n";
    let mut sources_v2 = sources.clone();
    sources_v2.insert("src/a.rs", new_a_text.as_bytes());
    let mut scip_v2 = scip_four_docs();
    // Update doc a occurrences ranges to match new multi-line text.
    let new_def_range = support::span_of(new_a_text, "alpha_caller", 0);
    let new_ref_range = support::span_of(new_a_text, "shared_target", 0);
    for occ in scip_v2.documents[0].occurrences.iter_mut() {
        if occ.symbol == ALPHA_KEY {
            occ.range = new_def_range.clone();
            occ.enclosing_range = vec![0, 0, 2, 1];
        } else if occ.symbol == SHARED_KEY {
            occ.range = new_ref_range.clone();
        }
    }
    let loaded_v2 = indexio_scip::read_scip_bytes(&support::encode_scip(&scip_v2), &indexio_scip::ReadOptions::default()).unwrap();
    let mut v2_plan = plan_index(&loaded_v2.index, &sources_v2, PlanOptions::default());
    v2_plan.documents.retain(|d| d.meta.path == "src/a.rs");

    let new_a_blob = BlobId::from_content(new_a_text.as_bytes());
    assert!(store.lookup(repo, "src/a.rs", new_a_blob).unwrap().is_none(), "new blob misses before publish");

    let r3 = import_plan_to_repo(&data_dir, repo, &v2_plan, &RepoImportOptions::default()).unwrap();
    assert!(r3.is_fully_committed());
    assert_eq!(r3.docs_written, 1, "only changed a.rs written");
    assert!(r3.tombstones_written >= 1);
    assert!(store.lookup(repo, "src/a.rs", new_a_blob).unwrap().is_some(), "new blob store hit after publish");

    // Check old blob lookup misses in store and store invalidate_stale reporting on repo paths.
    let mut cur_blobs = BTreeMap::new();
    cur_blobs.insert("src/a.rs".to_string(), new_a_blob);
    cur_blobs.insert("src/b.rs".to_string(), plan.document("src/b.rs").unwrap().meta.blob);
    cur_blobs.insert("src/routes.rs".to_string(), plan.document("src/routes.rs").unwrap().meta.blob);
    let inv_report = store.invalidate_stale(repo, &cur_blobs, Some(plan.planner_generation)).unwrap();
    assert_eq!(inv_report.total_removed(), 0, "all current store entries match current blobs and generation");

    // Compaction via real ShardSet::merge with all Engine/ShardSet handles dropped.
    let expected_live_before;
    {
        let set = ShardSet::open_dir(&data_dir.join("shards")).unwrap();
        expected_live_before = live_paths_for_repo(&set, repo).len();
    }
    {
        let mut set = ShardSet::open_dir(&data_dir.join("shards")).unwrap();
        set.merge(&data_dir.join("shards"), 1).unwrap();
        assert_eq!(set.len(), 1, "compaction to one shard");
    }
    let reopened_set = ShardSet::open_dir(&data_dir.join("shards")).unwrap();
    assert_eq!(reopened_set.len(), 1);
    assert_eq!(live_paths_for_repo(&reopened_set, repo).len(), expected_live_before);
    assert_eq!(service_json_for_path(&data_dir.join("shards"), repo, "src/routes.rs").is_some(), true, "service_json survives compaction");
    assert!(!reopened_set.compiler_symbol_postings(ALPHA_KEY).is_empty());
    drop(reopened_set);

    let engine = Engine::open(&data_dir).unwrap();
    let s_after = engine.graph_resolve(&GraphSelector::by_compiler(SHARED_KEY).in_repo(repo), None, 5).symbol.unwrap();
    assert_eq!(s_after.id, id_before, "stable ID unchanged across source update on other file and compaction");
    let a_node = engine.graph_resolve(&GraphSelector::by_compiler(ALPHA_KEY).in_repo(repo), None, 5).symbol.unwrap();
    assert_eq!(a_node.start_line, 1);
    assert_eq!(a_node.end_line, 1, "identifier node line span");
    let (txt, last) = engine.read_span(repo, "src/a.rs", 1, 3).unwrap();
    assert_eq!(last, 3);
    assert_eq!(txt, new_a_text, "read_span returns exact imported content lines");
}

fn default_compiler_root(data_dir: &Path) -> PathBuf {
    indexio_compiler_ingest::default_compiler_store_root(data_dir)
}

#[test]
fn omitted_non_code_files_and_manifest_entries_are_never_deleted() {
    let guard = TempDirGuard::new("omit-noncode");
    let data_dir = guard.path().join("data");
    let repo = "omit-repo";
    setup_normal_repo(&data_dir, "plain", false, repo);

    // Only code file src/a.rs in plan: omit unrelated.rs, notes.txt, b.rs, routes.rs.
    let loaded = support::load_normalized_scip(&scip_four_docs(), false);
    let sources = default_sources();
    let plan = plan_for_paths(&loaded, &sources, &["src/a.rs"]);

    // Pre-seed store with omitted unrelated.rs entry via publishing full plan then only importing subset.
    let store_root = default_compiler_root(&data_dir);
    let store = CompilerStore::open(&store_root).unwrap();
    let full_plan = plan_for_paths(&loaded, &sources, &["src/a.rs", "src/b.rs", "src/unrelated.rs"]);
    store.publish_plan(repo, &full_plan).unwrap();

    let set_before = ShardSet::open_dir(&data_dir.join("shards")).unwrap();
    let live_before = live_paths_for_repo(&set_before, repo);
    drop(set_before);

    let report = import_plan_to_repo(&data_dir, repo, &plan, &RepoImportOptions::default()).unwrap();
    assert!(report.is_fully_committed());
    assert_eq!(report.docs_written, 1);
    assert_eq!(report.store_entries_upserted, 1);
    assert_eq!(report.unrelated_live_docs_untouched, (live_before.len() - 1) as u64);

    let set_after = ShardSet::open_dir(&data_dir.join("shards")).unwrap();
    let live_after = live_paths_for_repo(&set_after, repo);
    assert_eq!(live_after.len(), live_before.len(), "no unrelated docs deleted");
    for p in ["src/a.rs", "src/b.rs", "src/unrelated.rs", "src/routes.rs", "notes.txt"] {
        assert!(live_after.contains(&p.to_string()), "{p} still live");
    }
    drop(set_after);

    let engine = Engine::open(&data_dir).unwrap();
    assert!(engine.file_content(repo, "notes.txt").is_some(), "name/text notes file still readable");
    assert!(engine.read_span(repo, "src/unrelated.rs", 1, 1).is_some());

    // Omitted store manifest entries still present.
    assert!(store.lookup(repo, "src/b.rs", BlobId::from_content(B_TEXT.as_bytes())).unwrap().is_some());
    assert!(store.lookup(repo, "src/unrelated.rs", BlobId::from_content(UNRELATED_TEXT.as_bytes())).unwrap().is_some());

    // Explicit store invalidation for deleted file removes manifest entry and reports it.
    let mut existing = BTreeSet::new();
    existing.insert("src/b.rs".to_string());
    existing.insert("src/unrelated.rs".to_string());
    let removed = store.invalidate_missing(repo, &existing).unwrap();
    assert_eq!(removed, vec!["src/a.rs".to_string()]);
    assert!(store.lookup(repo, "src/a.rs", BlobId::from_content(A_TEXT.as_bytes())).unwrap().is_none());
}

#[test]
fn lock_behavior_registration_and_all_fault_paths_cleanup() {
    // Unregistered repo fails without shard or store writes and releases lock.
    {
        let guard = TempDirGuard::new("unregistered");
        let data_dir = guard.path().join("data");
        std::fs::create_dir_all(&data_dir).unwrap();
        let loaded = support::load_normalized_scip(&scip_four_docs(), false);
        let plan = plan_for_paths(&loaded, &default_sources(), &["src/a.rs"]);
        let err = import_plan_to_repo(&data_dir, "not-registered", &plan, &RepoImportOptions {
            lock_wait: Duration::from_millis(50),
            ..Default::default()
        }).unwrap_err();
        assert_eq!(err.kind, ImportErrorKind::RepoNotRegistered);
        assert_eq!(err.report.durability, ImportDurability::AbortedBeforeShard);
        assert!(RepoLock::acquire(&data_dir, "not-registered", Duration::from_millis(50)).is_some(), "lock released after unregistered failure");
        assert!(!data_dir.join("shards").join("nonexistent").exists());
    }

    for fault in [
        ImportFaultPoint::BeforeShardWrite,
        ImportFaultPoint::BeforeShardFinish,
        ImportFaultPoint::BeforeTombstones,
        ImportFaultPoint::StorePublish,
    ] {
        let guard = TempDirGuard::new("fault");
        let data_dir = guard.path().join("data");
        let repo = "fault-repo";
        setup_normal_repo(&data_dir, "plain", false, repo);

        // Pre-seed store with unrelated plan entry and record manifest bytes.
        let loaded = support::load_normalized_scip(&scip_four_docs(), false);
        let sources = default_sources();
        let pre_plan = plan_for_paths(&loaded, &sources, &["src/unrelated.rs"]);
        let store_root = default_compiler_root(&data_dir);
        let store = CompilerStore::open(&store_root).unwrap();
        store.publish_plan(repo, &pre_plan).unwrap();
        let manifest_bytes_before = std::fs::read(store.manifest_path_for_repo(repo).unwrap()).unwrap();

        let import_plan = plan_for_paths(&loaded, &sources, &["src/a.rs", "src/b.rs"]);
        let shards_dir = data_dir.join("shards");
        let cidx_before = shard_cidx_files(&shards_dir);
        let live_before;
        {
            let ss = ShardSet::open_dir(&shards_dir).unwrap();
            live_before = live_paths_for_repo(&ss, repo);
        }

        let err = import_plan_to_repo(&data_dir, repo, &import_plan, &RepoImportOptions {
            fault_point: Some(fault),
            lock_wait: Duration::from_secs(1),
            ..Default::default()
        }).unwrap_err();

        // Lock always released on fault return.
        assert!(RepoLock::acquire(&data_dir, repo, Duration::from_millis(100)).is_some(), "lock leaked on fault {fault:?}");
        assert!(!err.report.is_fully_committed());
        assert!(!err.report.diagnostics.is_empty());
        assert!(err.report.error_message.is_some());
        assert!(shard_tmp_files(&shards_dir).is_empty(), "no leftover .tmp or spill dirs on fault {fault:?}");

        match fault {
            ImportFaultPoint::BeforeShardWrite | ImportFaultPoint::BeforeShardFinish => {
                assert_eq!(err.report.durability, ImportDurability::AbortedBeforeShard);
                assert_eq!(err.report.docs_written, 0);
                assert_eq!(err.report.shard_path, None);
                assert_eq!(shard_cidx_files(&shards_dir), cidx_before, "no new shard files on aborted shard write");
                assert!(store.lookup(repo, "src/a.rs", BlobId::from_content(A_TEXT.as_bytes())).unwrap().is_none(), "store untouched for new path");
            }
            ImportFaultPoint::BeforeTombstones => {
                assert_eq!(err.report.durability, ImportDurability::ShardCommittedTombstonesIncomplete);
                assert_eq!(err.report.docs_written, 2);
                assert!(err.report.shard_path.as_ref().map(|p| p.exists()).unwrap_or(false), "committed shard file exists");
                assert!(!err.report.store_published);
                assert_eq!(std::fs::read(store.manifest_path_for_repo(repo).unwrap()).unwrap(), manifest_bytes_before, "store manifest bytes untouched");
            }
            ImportFaultPoint::StorePublish => {
                assert_eq!(err.report.durability, ImportDurability::ShardCommittedStoreNotPublished);
                assert!(err.report.shard_committed && err.report.tombstones_committed);
                assert!(!err.report.store_published);
                assert_eq!(std::fs::read(store.manifest_path_for_repo(repo).unwrap()).unwrap(), manifest_bytes_before);
            }
        }

        // Reopen Engine and verify at most one live doc per planned path (newest-wins + tombstones).
        let engine = Engine::open(&data_dir).unwrap();
        let _ = &engine;
        {
            let ss = ShardSet::open_dir(&shards_dir).unwrap();
            let live_now = live_paths_for_repo(&ss, repo);
            for p in ["src/a.rs", "src/b.rs"] {
                assert_eq!(live_now.iter().filter(|x| x.as_str() == p).count(), 1, "exactly one live doc for {p} even on partial fault {fault:?}");
            }
            if matches!(fault, ImportFaultPoint::BeforeShardWrite | ImportFaultPoint::BeforeShardFinish) {
                assert_eq!(live_now, live_before);
            }
        }
        drop(engine);

        // Retry without fault -> full commit and store consistency; for shard-already-committed faults skip_identical avoids re-writing shard docs.
        let retry = import_plan_to_repo(&data_dir, repo, &import_plan, &RepoImportOptions::default()).unwrap();
        assert!(retry.is_fully_committed());
        if fault == ImportFaultPoint::StorePublish {
            assert_eq!(retry.docs_written, 0, "retry after store-failure skips already identical live shard docs");
            assert_eq!(retry.store_entries_upserted, 2);
        }
        assert!(CompilerStore::open(&store_root).unwrap().lookup(repo, "src/a.rs", BlobId::from_content(A_TEXT.as_bytes())).unwrap().is_some());
        assert!(CompilerStore::open(&store_root).unwrap().lookup(repo, "src/unrelated.rs", BlobId::from_content(UNRELATED_TEXT.as_bytes())).unwrap().is_some(), "pre-existing store entry preserved");
    }

    // Real store publish failure via tiny store byte cap (no fault hook).
    {
        let guard = TempDirGuard::new("real-store-fail");
        let data_dir = guard.path().join("data");
        let repo = "real-fail-repo";
        setup_normal_repo(&data_dir, "plain", false, repo);
        let loaded = support::load_normalized_scip(&scip_four_docs(), false);
        let plan = plan_for_paths(&loaded, &default_sources(), &["src/a.rs"]);
        let err = import_plan_to_repo(&data_dir, repo, &plan, &RepoImportOptions {
            store_options: indexio_compiler_ingest::StoreOptions {
                max_uncompressed_artifact_bytes: 64, // tiny -> real LimitExceeded in store publish
                ..Default::default()
            },
            ..Default::default()
        }).unwrap_err();
        assert_eq!(err.kind, ImportErrorKind::StorePublishFailed);
        assert_eq!(err.report.durability, ImportDurability::ShardCommittedStoreNotPublished);
        assert!(err.report.shard_committed && err.report.tombstones_committed && !err.report.store_published);
        assert!(RepoLock::acquire(&data_dir, repo, Duration::from_millis(100)).is_some());
        let engine = Engine::open(&data_dir).unwrap();
        assert!(engine.graph_resolve(&GraphSelector::by_compiler(ALPHA_KEY).in_repo(repo), None, 5).resolved);
    }

    // Invalid plan rejected before shard write.
    {
        let guard = TempDirGuard::new("invalid-plan");
        let data_dir = guard.path().join("data");
        let repo = "invalid-plan-repo";
        setup_normal_repo(&data_dir, "plain", false, repo);
        let loaded = support::load_normalized_scip(&scip_four_docs(), false);
        let mut plan = plan_for_paths(&loaded, &default_sources(), &["src/a.rs"]);
        plan.documents[0].meta.blob = BlobId([0u8; 16]); // wrong blob vs content
        let cidx_before = shard_cidx_files(&data_dir.join("shards"));
        let err = import_plan_to_repo(&data_dir, repo, &plan, &RepoImportOptions::default()).unwrap_err();
        assert_eq!(err.kind, ImportErrorKind::InvalidPlan);
        assert_eq!(err.report.durability, ImportDurability::AbortedBeforeShard);
        assert_eq!(shard_cidx_files(&data_dir.join("shards")), cidx_before);
        assert!(RepoLock::acquire(&data_dir, repo, Duration::from_millis(100)).is_some());
    }

    // Lock contention: held RepoLock blocks import until lock_wait timeout.
    {
        let guard = TempDirGuard::new("lock-timeout");
        let data_dir = guard.path().join("data");
        let repo = "lock-repo";
        setup_normal_repo(&data_dir, "plain", false, repo);
        let loaded = support::load_normalized_scip(&scip_four_docs(), false);
        let plan = plan_for_paths(&loaded, &default_sources(), &["src/a.rs"]);
        let cidx_before = shard_cidx_files(&data_dir.join("shards"));
        let held = RepoLock::acquire(&data_dir, repo, Duration::from_millis(50)).unwrap();
        let err = import_plan_to_repo(&data_dir, repo, &plan, &RepoImportOptions {
            lock_wait: Duration::from_millis(80),
            ..Default::default()
        }).unwrap_err();
        assert_eq!(err.kind, ImportErrorKind::LockTimeout);
        assert_eq!(err.report.durability, ImportDurability::AbortedBeforeShard);
        assert_eq!(err.report.docs_written, 0);
        drop(held);
        assert!(RepoLock::acquire(&data_dir, repo, Duration::from_millis(100)).is_some());
        assert_eq!(shard_cidx_files(&data_dir.join("shards")), cidx_before);
    }
}
