use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

static TMP_ID: AtomicU64 = AtomicU64::new(1);

struct TempDirGuard(PathBuf);
impl TempDirGuard {
    fn new(tag: &str) -> Self {
        let n = TMP_ID.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!("compiler-ingest-refresh-{tag}-{}-{n}", std::process::id()));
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

use indexio_compiler_ingest::{
    import_plan_to_repo, plan_index, CompilerStore, MapSourceProvider, PlanOptions, RepoImportOptions,
};
use indexio_index::ShardSet;
use indexio_ingest::{repo_state, Cas};
use indexio_query::{Engine, GraphReferenceOptions, GraphSelector, GraphTraverseOptions};
use indexio_types::{BlobId, CompilerDoc};
use protobuf::MessageField;
use scip::types::{symbol_information, Document, Metadata, Occurrence, PositionEncoding, SymbolInformation};

const LIB_TEXT: &str = "pub fn alpha_keep() { beta_shared(); }\n";
const BETA_TEXT: &str = "pub fn beta_shared() -> u32 { 7 }\n";
const KEEP_TEXT: &str = "pub fn keep_other() -> u32 { beta_shared() }\n";
const ROUTES_TEXT: &str = "Router::new().route(\"/items/{id}\", get(item)).route(\"/items\", get(list));\n";
const LIB_CHANGED_TEXT: &str = "pub fn alpha_keep() { beta_shared(); }\npub fn alpha_extra_helper() -> u32 { 99 }\n";

const ALPHA_KEY: &str = "rust-analyzer cargo r 1.0.0 lib/alpha_keep().";
const BETA_KEY: &str = "rust-analyzer cargo r 1.0.0 beta/beta_shared().";
const KEEP_KEY: &str = "rust-analyzer cargo r 1.0.0 keep/keep_other().";
const ROUTER_KEY: &str = "rust-analyzer cargo r 1.0.0 routes/Router#";

fn span_of(text: &str, needle: &str) -> Vec<i32> {
    let off = text.find(needle).unwrap();
    let line = text[..off].matches('\n').count() as i32;
    let ls = text[..off].rfind('\n').map(|i| i + 1).unwrap_or(0);
    let sc = (off - ls) as i32;
    vec![line, sc, sc + needle.len() as i32]
}

fn build_scip() -> scip::types::Index {
    let mk_si = |k: &str, n: &str, kind: symbol_information::Kind| SymbolInformation {
        symbol: k.to_string(),
        display_name: n.to_string(),
        kind: kind.into(),
        ..Default::default()
    };
    let mk_occ = |k: &str, r: Vec<i32>, roles: i32| Occurrence {
        symbol: k.to_string(),
        range: r,
        symbol_roles: roles,
        ..Default::default()
    };

    let mut def_a = mk_occ(ALPHA_KEY, span_of(LIB_TEXT, "alpha_keep"), 1);
    def_a.enclosing_range = vec![0, 0, 0, LIB_TEXT.len() as i32 - 1];
    let mut def_b = mk_occ(BETA_KEY, span_of(BETA_TEXT, "beta_shared"), 1);
    def_b.enclosing_range = vec![0, 0, 0, BETA_TEXT.len() as i32 - 1];
    let mut def_k = mk_occ(KEEP_KEY, span_of(KEEP_TEXT, "keep_other"), 1);
    def_k.enclosing_range = vec![0, 0, 0, KEEP_TEXT.len() as i32 - 1];

    scip::types::Index {
        metadata: MessageField::some(Metadata {
            project_root: "file:///repo".to_string(),
            ..Default::default()
        }),
        documents: vec![
            Document {
                relative_path: "src/lib.rs".to_string(),
                language: "rust".to_string(),
                position_encoding: PositionEncoding::UTF8CodeUnitOffsetFromLineStart.into(),
                symbols: vec![mk_si(ALPHA_KEY, "alpha_keep", symbol_information::Kind::Function)],
                occurrences: vec![def_a, mk_occ(BETA_KEY, span_of(LIB_TEXT, "beta_shared"), 8)],
                ..Default::default()
            },
            Document {
                relative_path: "src/beta.rs".to_string(),
                language: "rust".to_string(),
                position_encoding: PositionEncoding::UTF8CodeUnitOffsetFromLineStart.into(),
                symbols: vec![mk_si(BETA_KEY, "beta_shared", symbol_information::Kind::Function)],
                occurrences: vec![def_b],
                ..Default::default()
            },
            Document {
                relative_path: "src/keep.rs".to_string(),
                language: "rust".to_string(),
                position_encoding: PositionEncoding::UTF8CodeUnitOffsetFromLineStart.into(),
                symbols: vec![mk_si(KEEP_KEY, "keep_other", symbol_information::Kind::Function)],
                occurrences: vec![
                    def_k,
                    mk_occ(BETA_KEY, span_of(KEEP_TEXT, "beta_shared"), 8),
                ],
                ..Default::default()
            },
            Document {
                relative_path: "src/routes.rs".to_string(),
                language: "rust".to_string(),
                position_encoding: PositionEncoding::UTF8CodeUnitOffsetFromLineStart.into(),
                symbols: vec![mk_si(ROUTER_KEY, "Router", symbol_information::Kind::Struct)],
                occurrences: vec![mk_occ(ROUTER_KEY, span_of(ROUTES_TEXT, "Router"), 1)],
                ..Default::default()
            },
        ],
        ..Default::default()
    }
}

fn write_base_files(work: &Path) {
    std::fs::create_dir_all(work.join("src")).unwrap();
    std::fs::write(work.join("src/lib.rs"), LIB_TEXT).unwrap();
    std::fs::write(work.join("src/beta.rs"), BETA_TEXT).unwrap();
    std::fs::write(work.join("src/keep.rs"), KEEP_TEXT).unwrap();
    std::fs::write(work.join("src/routes.rs"), ROUTES_TEXT).unwrap();
}

fn git_ok(dir: &Path, args: &[&str]) {
    let out = std::process::Command::new("git")
        .args(args)
        .current_dir(dir)
        .output()
        .expect("run git");
    assert!(out.status.success(), "git {:?}: {}", args, String::from_utf8_lossy(&out.stderr));
}

fn cidx_names(shards_dir: &Path) -> BTreeSet<String> {
    let mut s = BTreeSet::new();
    for e in std::fs::read_dir(shards_dir).unwrap() {
        let p = e.unwrap().path();
        if p.extension().and_then(|x| x.to_str()) == Some("cidx") {
            s.insert(p.file_name().unwrap().to_string_lossy().into_owned());
        }
    }
    s
}

fn live_compiler_docs_by_path(set: &ShardSet, repo: &str) -> BTreeMap<String, Option<CompilerDoc>> {
    let mut out = BTreeMap::new();
    for (si, docid, dm) in set.visible_docs() {
        let r = set.shard(si).and_then(|s| s.meta().repos.get(dm.repo_id as usize)).map(String::as_str);
        if r == Some(repo) {
            let prev = out.insert(dm.path.clone(), set.compiler_doc(si, docid));
            assert!(prev.is_none(), "duplicate live doc for {}", dm.path);
        }
    }
    out
}

/// Expected live-filtered `compiler_symbol_postings` sets per key computed
/// directly from `compiler_doc` `node_keys` on live docs (so it also accounts
/// for non-compiler replacement docs having no compiler slot).
fn expected_live_postings(set: &ShardSet, keys: &[&str]) -> BTreeMap<String, BTreeSet<(String, u32)>> {
    let mut out: BTreeMap<String, BTreeSet<(String, u32)>> = keys.iter().map(|k| (k.to_string(), BTreeSet::new())).collect();
    for (si, docid, dm) in set.visible_docs() {
        if let Some(cd) = set.compiler_doc(si, docid) {
            for (ni, k) in cd.node_keys.iter().enumerate() {
                if let Some(entry) = out.get_mut(k.as_str()) {
                    if !k.is_empty() {
                        entry.insert((dm.path.clone(), ni as u32));
                    }
                }
            }
        }
    }
    out
}

fn store_lookup_hits(store: &CompilerStore, repo: &str, blobs: &BTreeMap<String, BlobId>) -> bool {
    blobs.iter().all(|(p, b)| store.lookup(repo, p, *b).unwrap().is_some())
}

#[test]
fn unchanged_reindex_and_worktree_and_plain_refreshes_keep_compiler_facts_without_shard_churn() {
    // 1. Git repo: reindex_repo, reindex_worktree, and post-worktree reindex_repo.
    let tmp = TempDirGuard::new("refresh");
    let data_dir = tmp.path().join("data");
    let work = data_dir.join("work");
    write_base_files(&work);
    git_ok(&work, &["init", "-q"]);
    git_ok(&work, &["config", "user.email", "t@t"]);
    git_ok(&work, &["config", "user.name", "T"]);
    git_ok(&work, &["add", "."]);
    git_ok(&work, &["-c", "commit.gpgsign=false", "commit", "-q", "-m", "init"]);

    let repo = "reg-git";
    let cas = Cas::open(&data_dir.join("cas")).unwrap();
    indexio_ingest::index_repo(&work, repo, &data_dir, &cas).unwrap();

    let loaded = indexio_scip::read_scip_bytes(&support_encode(&build_scip()), &indexio_scip::ReadOptions::default()).unwrap();
    let sources = MapSourceProvider::new()
        .with_file("src/lib.rs", LIB_TEXT.as_bytes())
        .with_file("src/beta.rs", BETA_TEXT.as_bytes())
        .with_file("src/keep.rs", KEEP_TEXT.as_bytes())
        .with_file("src/routes.rs", ROUTES_TEXT.as_bytes());
    let plan = plan_index(&loaded.index, &sources, PlanOptions::default());
    let imp = import_plan_to_repo(&data_dir, repo, &plan, &RepoImportOptions::default()).unwrap();
    assert!(imp.is_fully_committed());

    let shards_dir = data_dir.join("shards");
    let cidx_before = cidx_names(&shards_dir);
    let keys = [ALPHA_KEY, BETA_KEY, KEEP_KEY, ROUTER_KEY];
    let baseline_docs = live_compiler_docs_by_path(&ShardSet::open_dir(&shards_dir).unwrap(), repo);
    assert!(baseline_docs.len() >= 4);
    assert!(keys.iter().all(|k| {
        baseline_docs.values().any(|cd| cd.as_ref().map(|c| c.node_keys.contains(&k.to_string())).unwrap_or(false))
    }), "all 4 compiler keys present after import");
    let baseline_postings = expected_live_postings(&ShardSet::open_dir(&shards_dir).unwrap(), &keys);

    let (ids_before, ref_count_before, service_before) = {
        let e = Engine::open(&data_dir).unwrap();
        let ids: Vec<String> = [ALPHA_KEY, BETA_KEY, KEEP_KEY].into_iter().map(|k| {
            e.graph_resolve(&GraphSelector::by_compiler(k).in_repo(repo), None, 5).symbol.unwrap().id
        }).collect();
        let r = e.graph_references(&GraphSelector::by_compiler(BETA_KEY).in_repo(repo), None, &GraphReferenceOptions::default());
        assert!(r.resolved && r.references.iter().any(|x| x.path == "src/lib.rs") && r.references.iter().any(|x| x.path == "src/keep.rs"));
        let sb = service_json_for(&shards_dir, repo, "src/routes.rs").expect("preserved service json");
        let v = e.service_graph_view().unwrap();
        assert!(!v.graph.facts().is_empty());
        (ids, r.references.len(), sb)
    };

    for step in ["reindex_repo", "reindex_worktree", "reindex_repo_after_wt"] {
        match step {
            "reindex_repo" => indexio_ingest::reindex_repo(repo, &data_dir, &cas).unwrap(),
            "reindex_worktree" => indexio_ingest::reindex_worktree(repo, &data_dir, &cas).unwrap(),
            _ => indexio_ingest::reindex_repo(repo, &data_dir, &cas).unwrap(),
        };
        assert_eq!(cidx_names(&shards_dir), cidx_before, "no shard churn during unchanged {step}");
        let ss = ShardSet::open_dir(&shards_dir).unwrap();
        assert_eq!(live_compiler_docs_by_path(&ss, repo), baseline_docs, "compiler_doc identical after unchanged {step}");
        assert_eq!(expected_live_postings(&ss, &keys), baseline_postings, "live compiler postings unchanged after {step}");
        assert_eq!(service_json_for(&shards_dir, repo, "src/routes.rs").as_ref(), Some(&service_before));
        drop(ss);

        let e = Engine::open(&data_dir).unwrap();
        let ids: Vec<String> = [ALPHA_KEY, BETA_KEY, KEEP_KEY].into_iter().map(|k| {
            let r = e.graph_resolve(&GraphSelector::by_compiler(k).in_repo(repo), None, 5);
            assert!(r.resolved, "{k} still resolves via compiler after {step}");
            r.symbol.unwrap().id
        }).collect();
        assert_eq!(ids, ids_before, "stable IDs survive unchanged {step}");
        let r = e.graph_references(&GraphSelector::by_compiler(BETA_KEY).in_repo(repo), None, &GraphReferenceOptions::default());
        assert!(r.resolved && r.references.len() == ref_count_before, "exact compiler references survive unchanged {step}");
        let t = e.graph_traverse(&[GraphSelector::by_compiler(ALPHA_KEY).in_repo(repo)], None, &GraphTraverseOptions {
            direction: "out".to_string(),
            edge_types: vec!["references".to_string()],
            depth: 2,
            ..Default::default()
        });
        assert!(t.unresolved_starts.is_empty() && (t.nodes.iter().any(|n| n.name == "beta_shared") || !t.edges.is_empty()), "traversal survives {step}");
        assert!(!e.service_graph_view().unwrap().graph.facts().is_empty());
        let store = CompilerStore::open(data_dir.join("compiler-store")).unwrap();
        let blobs: BTreeMap<String, BlobId> = [
            ("src/lib.rs".to_string(), BlobId::from_content(LIB_TEXT.as_bytes())),
            ("src/beta.rs".to_string(), BlobId::from_content(BETA_TEXT.as_bytes())),
            ("src/keep.rs".to_string(), BlobId::from_content(KEEP_TEXT.as_bytes())),
            ("src/routes.rs".to_string(), BlobId::from_content(ROUTES_TEXT.as_bytes())),
        ].into_iter().collect();
        assert!(store_lookup_hits(&store, repo, &blobs), "store lookups still hit after unchanged {step}");
    }

    // 2. Plain directory repo: plain reindex_repo and plain reindex_worktree paths.
    let p_data = tmp.path().join("plain-data");
    let p_work = p_data.join("work");
    write_base_files(&p_work);
    let p_repo = "reg-plain";
    let p_cas = Cas::open(&p_data.join("cas")).unwrap();
    indexio_ingest::index_repo(&p_work, p_repo, &p_data, &p_cas).unwrap();
    assert!(repo_state(&p_data, p_repo).unwrap().is_plain(), "plain repo registered");
    let plan_p = plan_index(&loaded.index, &sources, PlanOptions::default());
    assert!(import_plan_to_repo(&p_data, p_repo, &plan_p, &RepoImportOptions::default()).unwrap().is_fully_committed());
    let p_cidx = cidx_names(&p_data.join("shards"));
    let p_docs_before = live_compiler_docs_by_path(&ShardSet::open_dir(&p_data.join("shards")).unwrap(), p_repo);
    indexio_ingest::reindex_repo(p_repo, &p_data, &p_cas).unwrap();
    indexio_ingest::reindex_worktree(p_repo, &p_data, &p_cas).unwrap();
    assert_eq!(cidx_names(&p_data.join("shards")), p_cidx, "no shard churn on unchanged plain refreshes");
    assert_eq!(live_compiler_docs_by_path(&ShardSet::open_dir(&p_data.join("shards")).unwrap(), p_repo), p_docs_before);
}

fn support_encode(idx: &scip::types::Index) -> Vec<u8> {
    protobuf::Message::write_to_bytes(idx).unwrap()
}

fn service_json_for(shards_dir: &Path, repo: &str, path: &str) -> Option<Vec<u8>> {
    let set = ShardSet::open_dir(shards_dir).unwrap();
    let (si, docid) = set.locate(repo, path)?;
    set.service_json(si, docid)
}

#[test]
fn changed_source_refresh_falls_back_to_non_compiler_until_new_compiler_import() {
    let tmp = TempDirGuard::new("refresh");
    let data_dir = tmp.path().join("data");
    let work = data_dir.join("work");
    write_base_files(&work);
    git_ok(&work, &["init", "-q"]);
    git_ok(&work, &["config", "user.email", "t@t"]);
    git_ok(&work, &["config", "user.name", "T"]);
    git_ok(&work, &["add", "."]);
    git_ok(&work, &["-c", "commit.gpgsign=false", "commit", "-q", "-m", "init"]);

    let repo = "reg-change";
    let cas = Cas::open(&data_dir.join("cas")).unwrap();
    indexio_ingest::index_repo(&work, repo, &data_dir, &cas).unwrap();

    let loaded = indexio_scip::read_scip_bytes(&support_encode(&build_scip()), &indexio_scip::ReadOptions::default()).unwrap();
    let sources = MapSourceProvider::new()
        .with_file("src/lib.rs", LIB_TEXT.as_bytes())
        .with_file("src/beta.rs", BETA_TEXT.as_bytes())
        .with_file("src/keep.rs", KEEP_TEXT.as_bytes())
        .with_file("src/routes.rs", ROUTES_TEXT.as_bytes());
    let plan = plan_index(&loaded.index, &sources, PlanOptions::default());
    assert!(import_plan_to_repo(&data_dir, repo, &plan, &RepoImportOptions::default()).unwrap().is_fully_committed());

    let shards_dir = data_dir.join("shards");
    let before_docs = live_compiler_docs_by_path(&ShardSet::open_dir(&shards_dir).unwrap(), repo);
    let keep_id_before = {
        let e = Engine::open(&data_dir).unwrap();
        e.graph_resolve(&GraphSelector::by_compiler(KEEP_KEY).in_repo(repo), None, 5).symbol.unwrap().id
    };

    // Genuinely change src/lib.rs in the worktree and run normal worktree delta refresh.
    std::fs::write(work.join("src/lib.rs"), LIB_CHANGED_TEXT).unwrap();
    let wt_report = indexio_ingest::reindex_worktree(repo, &data_dir, &cas).unwrap();
    assert_eq!(wt_report.docs_added, 1, "normal delta indexed only the changed file");

    let new_blob = BlobId::from_content(LIB_CHANGED_TEXT.as_bytes());
    let store = CompilerStore::open(data_dir.join("compiler-store")).unwrap();

    {
        let ss = ShardSet::open_dir(&shards_dir).unwrap();
        let after_docs = live_compiler_docs_by_path(&ss, repo);
        // Changed file has NO compiler_doc; non-compiler tree-sitter file_graph is present.
        assert_eq!(after_docs.get("src/lib.rs"), Some(&None), "changed source fell back to non-compiler facts (no CompilerDoc)");
        let (lsi, ldid) = ss.locate(repo, "src/lib.rs").unwrap();
        assert!(!ss.has_compiler(lsi, ldid));
        assert!(ss.file_graph(lsi, ldid).map(|g| !g.nodes.is_empty()).unwrap_or(false), "non-compiler graph facts active");

        // Unchanged other files retain their exact compiler_doc.
        for p in ["src/beta.rs", "src/keep.rs", "src/routes.rs"] {
            assert_eq!(after_docs.get(p), before_docs.get(p), "unchanged file {p} keeps compiler_doc");
        }

        // Live compiler postings for ALPHA_KEY no longer include src/lib.rs; unchanged keys unchanged.
        let live_post_alpha = ss.compiler_symbol_postings(ALPHA_KEY);
        assert!(live_post_alpha.iter().all(|&(si, d, _)| ss.doc(si, d).map(|m| m.path != "src/lib.rs").unwrap_or(true)));
        assert!(!ss.compiler_symbol_postings(KEEP_KEY).is_empty());
        assert!(!ss.compiler_symbol_postings(BETA_KEY).is_empty());
    }

    {
        let e = Engine::open(&data_dir).unwrap();
        // Non-compiler fallback serves new content, read_span, and new legacy symbol.
        assert_eq!(e.file_content(repo, "src/lib.rs").unwrap(), LIB_CHANGED_TEXT.as_bytes());
        assert!(e.read_span(repo, "src/lib.rs", 2, 2).map(|(s, _)| s.contains("alpha_extra_helper")).unwrap_or(false));
        assert!(e.find_symbol("alpha_extra_helper", 10).iter().any(|h| h.path == "src/lib.rs"));

        // Old compiler selector does not resolve ALPHA_KEY back to old compiler node in src/lib.rs.
        let old_comp = e.graph_resolve(&GraphSelector::by_compiler(ALPHA_KEY).in_repo(repo), None, 5);
        assert!(old_comp.symbol.as_ref().map_or(true, |s| s.path != "src/lib.rs"), "old compiler selector does not serve stale compiler node for changed file");

        // Unchanged compiler keys still resolve with unchanged stable IDs and exact references/traversal.
        for (k, expected_path) in [(BETA_KEY, "src/beta.rs"), (KEEP_KEY, "src/keep.rs")] {
            let r = e.graph_resolve(&GraphSelector::by_compiler(k).in_repo(repo), None, 5);
            assert!(r.resolved && r.symbol.as_ref().map(|s| s.path.as_str()) == Some(expected_path));
        }
        assert_eq!(e.graph_resolve(&GraphSelector::by_compiler(KEEP_KEY).in_repo(repo), None, 5).symbol.unwrap().id, keep_id_before, "unchanged symbol stable ID unchanged");
        let refs = e.graph_references(&GraphSelector::by_compiler(BETA_KEY).in_repo(repo), None, &GraphReferenceOptions::default());
        assert!(refs.resolved && refs.references.iter().any(|r| r.path == "src/keep.rs"), "unchanged keep.rs reference to beta_shared retained");
    }

    // Store lookup with NEW blob rejects changed file; only changed blob is rejected.
    assert!(store.lookup(repo, "src/lib.rs", new_blob).unwrap().is_none(), "store rejects lookup for new blob of changed file");
    assert!(matches!(store.lookup_status(repo, "src/lib.rs", new_blob).unwrap(), indexio_compiler_ingest::LookupStatus::StaleSource { .. }));
    for p in ["src/beta.rs", "src/keep.rs", "src/routes.rs"] {
        let b = before_blob_for(p);
        assert!(store.lookup(repo, p, b).unwrap().is_some(), "store lookup still hits for unchanged file {p}");
    }

    // Until a NEW compiler index for changed source is imported, then compiler facts return.
    let new_scip_doc = Document {
        relative_path: "src/lib.rs".to_string(),
        language: "rust".to_string(),
        position_encoding: PositionEncoding::UTF8CodeUnitOffsetFromLineStart.into(),
        symbols: vec![SymbolInformation {
            symbol: ALPHA_KEY.to_string(),
            display_name: "alpha_keep".to_string(),
            kind: symbol_information::Kind::Function.into(),
            ..Default::default()
        }],
        occurrences: vec![Occurrence {
            symbol: ALPHA_KEY.to_string(),
            range: span_of(LIB_CHANGED_TEXT, "alpha_keep"),
            symbol_roles: 1,
            ..Default::default()
        }],
        ..Default::default()
    };
    let new_proto = scip::types::Index {
        metadata: MessageField::some(Metadata { project_root: "file:///repo".to_string(), ..Default::default() }),
        documents: vec![new_scip_doc],
        ..Default::default()
    };
    let new_loaded = indexio_scip::read_scip_bytes(&support_encode(&new_proto), &indexio_scip::ReadOptions::default()).unwrap();
    let mut new_sources = sources.clone();
    new_sources.insert("src/lib.rs", LIB_CHANGED_TEXT.as_bytes());
    let new_plan = plan_index(&new_loaded.index, &new_sources, PlanOptions::default());
    assert!(import_plan_to_repo(&data_dir, repo, &new_plan, &RepoImportOptions::default()).unwrap().is_fully_committed());

    let ss = ShardSet::open_dir(&shards_dir).unwrap();
    assert!(ss.compiler_doc(ss.locate(repo, "src/lib.rs").unwrap().0, ss.locate(repo, "src/lib.rs").unwrap().1).is_some(), "new compiler import restores CompilerDoc");
    assert!(store.lookup(repo, "src/lib.rs", new_blob).unwrap().is_some(), "store now hits for new blob after new import");
}

fn before_blob_for(p: &str) -> BlobId {
    let t = match p {
        "src/beta.rs" => BETA_TEXT,
        "src/keep.rs" => KEEP_TEXT,
        "src/routes.rs" => ROUTES_TEXT,
        _ => LIB_TEXT,
    };
    BlobId::from_content(t.as_bytes())
}
