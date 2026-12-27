mod support;

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Barrier};
use std::sync::atomic::{AtomicU64, Ordering};

use bincode::Options;
use indexio_compiler_ingest::{
    compute_facts_digest, plan_index, BlobId, CompilerStore, LookupStatus, MapSourceProvider,
    PlanOptions, ShardWriterAdapter, StoreError, StoreOptions,
};
use indexio_index::{ShardSet, ShardWriter};

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(1);

struct TempDirGuard(PathBuf);
impl TempDirGuard {
    fn new(tag: &str) -> Self {
        let id = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!("indexio-comp-store-{tag}-{}-{id}", std::process::id()));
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

fn workspace_plan(repo_id: u32) -> indexio_compiler_ingest::ImportPlan {
    let loaded = support::load_workspace_normalized(false);
    let mut sources = MapSourceProvider::new();
    sources.insert("src/app/main.rs", support::WS_CALLER_TEXT.as_bytes());
    sources.insert("src/util/math.rs", support::WS_MATH_TEXT.as_bytes());
    sources.insert("src/dep/lib.rs", support::WS_DEP_TEXT.as_bytes());
    let plan = plan_index(&loaded.index, &sources, PlanOptions {
        repo_id,
        ..Default::default()
    });
    assert_eq!(plan.documents.len(), 3, "{:?}", plan.diagnostics);
    plan
}

fn blob_of(text: &str) -> BlobId {
    BlobId::from_content(text.as_bytes())
}

fn single_doc_plan_variant(base: &indexio_compiler_ingest::ImportPlan, path: &str) -> indexio_compiler_ingest::ImportPlan {
    let mut p = base.clone();
    p.documents.retain(|d| d.meta.path == path);
    assert_eq!(p.documents.len(), 1);
    p
}

#[test]
fn facts_digest_covers_all_dimensions_and_never_cross_resolves() {
    let base = workspace_plan(0);
    let doc_path = "src/app/main.rs";
    let doc = base.document(doc_path).unwrap();
    let d0 = compute_facts_digest(&base, doc).unwrap();
    assert_eq!(d0.len(), 64);

    let assert_differs = |label: &str, mut f: Box<dyn FnMut(indexio_compiler_ingest::ImportPlan) -> indexio_compiler_ingest::ImportPlan>| {
        let modified = f(base.clone());
        let mdoc = modified.document(doc_path).unwrap();
        let dm = compute_facts_digest(&modified, mdoc).unwrap();
        assert_ne!(dm, d0, "facts digest must change for {label}");
    };

    // 1. Compact node/ref keys change.
    assert_differs("compact ref_keys", Box::new(|mut p| {
        let d = p.documents.iter_mut().find(|d| d.meta.path == "src/app/main.rs").unwrap();
        d.compiler.as_mut().unwrap().ref_keys[0] = "different-target-key".to_string();
        p
    }));
    assert_differs("compact node_keys", Box::new(|mut p| {
        let d = p.documents.iter_mut().find(|d| d.meta.path == "src/app/main.rs").unwrap();
        let old_k = d.compiler.as_ref().unwrap().node_keys[0].clone();
        d.compiler.as_mut().unwrap().node_keys[0] = format!("{old_k}#changed");
        p
    }));
    // 2. Graph / legacy facts.
    assert_differs("FileGraph node flags", Box::new(|mut p| {
        let d = p.documents.iter_mut().find(|d| d.meta.path == "src/app/main.rs").unwrap();
        d.artifact.graph.nodes[0].flags ^= 1;
        p
    }));
    assert_differs("legacy CallRec", Box::new(|mut p| {
        let d = p.documents.iter_mut().find(|d| d.meta.path == "src/app/main.rs").unwrap();
        d.artifact.calls[0].line += 5;
        p
    }));
    // 3. Package context (same compact keys, different package version / package_key).
    assert_differs("package version metadata", Box::new(|mut p| {
        p.packages[0].version = "99.88.77".to_string();
        p
    }));
    assert_differs("symbol package_key", Box::new(|mut p| {
        let d = p.documents.iter_mut().find(|d| d.meta.path == "src/app/main.rs").unwrap();
        d.metadata.symbols[0].package_key = Some("cargo:other@0.0.1".to_string());
        p
    }));
    // 4. Relationship context (even if compact node/ref keys identical).
    assert_differs("symbol relationships", Box::new(|mut p| {
        let d = p.documents.iter_mut().find(|d| d.meta.path == "src/app/main.rs").unwrap();
        d.metadata.relationships.push(indexio_compiler_ingest::CompilerRelationship {
            source_compiler_key: support::WS_CALLER_SYM.to_string(),
            target_compiler_key: "new-relationship-target".to_string(),
            kind: indexio_compiler_ingest::CompilerRelationshipKind::Implementation,
        });
        p
    }));
    assert_differs("planner-wide relationship touching doc symbol", Box::new(|mut p| {
        p.relationships.push(indexio_compiler_ingest::CompilerRelationship {
            source_compiler_key: "external-caller".to_string(),
            target_compiler_key: support::WS_CALLER_SYM.to_string(),
            kind: indexio_compiler_ingest::CompilerRelationshipKind::Reference,
        });
        p
    }));
    // 5. Planner generation and compact key policy.
    assert_differs("planner_generation", Box::new(|mut p| {
        p.planner_generation += 1;
        p
    }));
    assert_differs("compact_key_policy", Box::new(|mut p| {
        p.compact_key_policy.include_span_keys = true;
        p
    }));

    // Authentic SCIP compiler difference with IDENTICAL source text/blob.
    let loaded_a = support::load_normalized_scip(&support::build_cross_pkg_index(false), false);
    let mut scip_b = support::build_cross_pkg_index(false);
    // Change caller's reference to a different compiler symbol target while keeping exact same text.
    let alt_sym = "rust-analyzer cargo other_pkg 7.0.0 other_pkg/alt_target().";
    scip_b.documents[0].occurrences[1].symbol = alt_sym.to_string();
    let mut sources = MapSourceProvider::new();
    sources.insert("src/app/main.rs", support::CALLER_TEXT.as_bytes());
    sources.insert("src/util/math.rs", support::OTHER_TEXT.as_bytes());
    sources.insert("src/dep/lib.rs", support::WS_DEP_TEXT.as_bytes());

    let plan_a = plan_index(&loaded_a.index, &sources, PlanOptions::default());
    let loaded_b = indexio_scip::read_scip_bytes(&support::encode_scip(&scip_b), &indexio_scip::ReadOptions::default()).unwrap();
    let plan_b = plan_index(&loaded_b.index, &sources, PlanOptions::default());

    let ca = plan_a.document("src/app/main.rs").unwrap();
    let cb = plan_b.document("src/app/main.rs").unwrap();
    assert_eq!(ca.meta.blob, cb.meta.blob, "same source content blob");
    assert_ne!(ca.compiler.as_ref().unwrap().ref_keys, cb.compiler.as_ref().unwrap().ref_keys);
    let da = compute_facts_digest(&plan_a, ca).unwrap();
    let db = compute_facts_digest(&plan_b, cb).unwrap();
    assert_ne!(da, db);

    let guard = TempDirGuard::new("no-cross-resolve");
    let store = CompilerStore::open(guard.path()).unwrap();
    store.publish_plan("repo-one", &plan_a).unwrap();
    store.publish_plan("repo-two", &plan_b).unwrap();
    let cur_blob = ca.meta.blob;

    let hit_a = store.lookup("repo-one", "src/app/main.rs", cur_blob).unwrap().unwrap();
    let hit_b = store.lookup("repo-two", "src/app/main.rs", cur_blob).unwrap().unwrap();
    assert_eq!(hit_a.compiler.ref_keys, ca.compiler.as_ref().unwrap().ref_keys);
    assert_eq!(hit_b.compiler.ref_keys, cb.compiler.as_ref().unwrap().ref_keys);
    assert_ne!(hit_a.facts_digest, hit_b.facts_digest);

    // Repo A artifact file and Repo B artifact file are separate content-addressed files.
    let entries_a = store.list_entries("repo-one").unwrap();
    let entries_b = store.list_entries("repo-two").unwrap();
    assert_ne!(
        entries_a.iter().find(|e| e.path == "src/app/main.rs").unwrap().entry.artifact_path,
        entries_b.iter().find(|e| e.path == "src/app/main.rs").unwrap().entry.artifact_path,
        "same source blob with different compiler facts uses distinct payload paths"
    );

    // Overwriting repo-one manifest with B moves repo-one to B without destroying A on disk.
    store.publish_plan("repo-one", &plan_b).unwrap();
    let now_b = store.lookup("repo-one", "src/app/main.rs", cur_blob).unwrap().unwrap();
    assert_eq!(now_b.facts_digest, db);
}

#[test]
fn unchanged_reload_reuse_and_direct_shard_write_apis_work() {
    let guard = TempDirGuard::new("reload");
    let plan = workspace_plan(0);
    let repo = "https://github.com/example/project";

    let manifest_bytes_initial;
    {
        let store = CompilerStore::open(guard.path()).unwrap();
        let rep = store.publish_plan(repo, &plan).unwrap();
        assert_eq!(rep.payloads_written, 3);
        assert_eq!(rep.payloads_reused, 0);
        assert_eq!(rep.upserted_paths.len(), 3);

        manifest_bytes_initial = std::fs::read(store.manifest_path_for_repo(repo).unwrap()).unwrap();

        // Re-publishing identical plan reuses content-addressed payloads (no rewrites).
        let rep2 = store.publish_plan(repo, &plan).unwrap();
        assert_eq!(rep2.payloads_written, 0);
        assert_eq!(rep2.payloads_reused, 3);
        let m_after = std::fs::read(store.manifest_path_for_repo(repo).unwrap()).unwrap();
        assert_eq!(manifest_bytes_initial, m_after, "deterministic manifest bytes unchanged on re-publish");
    }

    // Fresh CompilerStore instance reading from disk (reload).
    let store = CompilerStore::open(guard.path()).unwrap();
    for d in &plan.documents {
        let cur_blob = d.meta.blob;
        let v = store.lookup(repo, &d.meta.path, cur_blob).unwrap().expect("verified cache hit");
        assert_eq!(v.blob, cur_blob);
        assert_eq!(v.compiler, *d.compiler.as_ref().unwrap());
        assert_eq!(v.facts_digest, compute_facts_digest(&plan, d).unwrap());
        assert_eq!(v.planner_generation, plan.planner_generation);
        assert_eq!(v.schema_version, indexio_compiler_ingest::ARTIFACT_ENVELOPE_SCHEMA_VERSION);

        // Generation-aware lookup.
        assert!(store.lookup_for_generation(repo, &d.meta.path, cur_blob, v.planner_generation).unwrap().is_some());
        assert!(store.lookup_for_generation(repo, &d.meta.path, cur_blob, v.planner_generation + 1).unwrap().is_none());
    }

    // Use VerifiedArtifact APIs for shard write-time reuse and shard import.
    let shard_dir = TempDirGuard::new("reuse-shard");
    let mut writer = ShardWriter::new(shard_dir.path()).unwrap();
    let doc0 = plan.document("src/app/main.rs").unwrap();
    let v0 = store.lookup(repo, &doc0.meta.path, doc0.meta.blob).unwrap().unwrap();
    v0.write_to_writer(&mut writer, &doc0.meta, &doc0.content, Some(true)).unwrap();
    {
        // Second write via adapter trait method.
        let mut adapter = ShardWriterAdapter::new(&mut writer);
        let doc1 = plan.document("src/util/math.rs").unwrap();
        let v1 = store.lookup(repo, &doc1.meta.path, doc1.meta.blob).unwrap().unwrap();
        let h = v1.write_to_adapter(&mut adapter, &doc1.meta, &doc1.content, true).unwrap();
        assert!(h < 1000);
    }
    writer.finish(&["repo".to_string()]).unwrap();
    let set = ShardSet::open_dir(shard_dir.path()).unwrap();
    assert_eq!(set.doc_count(), 2);
    for d in [doc0, plan.document("src/util/math.rs").unwrap()] {
        let found: Vec<(usize, u32)> = set.visible_docs().iter().filter(|(_, _, m)| m.path == d.meta.path).map(|(s, i, _)| (*s, *i)).collect();
        assert_eq!(found.len(), 1);
        let (si, docid) = found[0];
        assert_eq!(set.compiler_doc(si, docid).unwrap(), *d.compiler.as_ref().unwrap());
        assert_eq!(set.content(si, docid).unwrap(), d.content);
        assert!(!set.compiler_symbol_postings(&d.metadata.nodes[0].compiler_key).is_empty());
    }
}

#[test]
fn deterministic_manifests_across_delete_and_republish_order() {
    let guard = TempDirGuard::new("det-manifest");
    let store = CompilerStore::open(guard.path()).unwrap();
    let plan = workspace_plan(0);
    let repo = "repo/det";

    store.publish_plan(repo, &plan).unwrap();
    let mpath = store.manifest_path_for_repo(repo).unwrap();
    let bytes1 = std::fs::read(&mpath).unwrap();

    store.invalidate(repo, &["src/util/math.rs".to_string()]).unwrap();
    assert_ne!(bytes1, std::fs::read(&mpath).unwrap());

    let mut rev_plan = plan.clone();
    rev_plan.documents.reverse();
    store.publish_plan(repo, &rev_plan).unwrap();
    let bytes2 = std::fs::read(&mpath).unwrap();
    assert_eq!(bytes1, bytes2, "deterministic BTreeMap manifests identical regardless of republish order");
}

#[test]
fn changed_source_and_generation_invalidation_and_reporting() {
    let guard = TempDirGuard::new("stale-report");
    let store = CompilerStore::open(guard.path()).unwrap();
    let plan = workspace_plan(0);
    let repo = "repo/stale";
    store.publish_plan(repo, &plan).unwrap();

    let doc0 = plan.document("src/app/main.rs").unwrap();
    let blob_old = doc0.meta.blob;
    let new_bytes = b"pub fn changed_source_text() {}\n";
    let blob_new = BlobId::from_content(new_bytes);

    assert!(store.lookup(repo, &doc0.meta.path, blob_old).unwrap().is_some());
    assert!(store.lookup(repo, &doc0.meta.path, blob_new).unwrap().is_none());

    match store.lookup_status(repo, &doc0.meta.path, blob_new).unwrap() {
        LookupStatus::StaleSource { expected_blob, current_blob } => {
            assert_eq!(expected_blob, blob_old);
            assert_eq!(current_blob, blob_new);
        }
        other => panic!("expected StaleSource, got {other:?}"),
    }
    assert!(matches!(store.lookup_status(repo, &doc0.meta.path, blob_old).unwrap(), LookupStatus::Hit(_)));
    assert!(matches!(store.lookup_status(repo, "src/missing.rs", blob_old).unwrap(), LookupStatus::Missing));

    // invalidate_stale removes changed-blob and deleted files and generation mismatches.
    let mut current_blobs = BTreeMap::new();
    current_blobs.insert("src/app/main.rs".to_string(), blob_new); // changed blob
    current_blobs.insert("src/util/math.rs".to_string(), plan.document("src/util/math.rs").unwrap().meta.blob); // unchanged
    // src/dep/lib.rs omitted -> deleted.

    let report = store.invalidate_stale(repo, &current_blobs, Some(plan.planner_generation + 1)).unwrap();
    assert_eq!(report.deleted, vec!["src/dep/lib.rs".to_string()]);
    assert_eq!(report.stale_blob, vec!["src/app/main.rs".to_string()]);
    assert_eq!(report.stale_generation, vec!["src/util/math.rs".to_string()]);
    assert_eq!(report.total_removed(), 3);

    for d in &plan.documents {
        assert!(store.lookup(repo, &d.meta.path, d.meta.blob).unwrap().is_none(), "all removed entries now miss");
    }
    assert!(store.list_entries(repo).unwrap().is_empty());
}

#[test]
fn repo_and_path_isolation_and_deleted_file_apis() {
    let guard = TempDirGuard::new("isolation");
    let store = CompilerStore::open(guard.path()).unwrap();
    let base_plan = workspace_plan(0);
    let p_main = "src/app/main.rs";

    let repos = ["https://github.com/a/repo", "../evil\\repo/with/slashes", "α β repo 名:01"];
    for (i, r) in repos.iter().enumerate() {
        let mut p = single_doc_plan_variant(&base_plan, p_main);
        p.documents[0].compiler.as_mut().unwrap().node_keys[0] = format!("unique-key-{i}");
        store.publish_plan(r, &p).unwrap();
    }

    // Manifest files on disk are pure hex filenames with no path traversal characters.
    let entries_dir = std::fs::read_dir(guard.path().join("manifests")).unwrap();
    let mut count = 0;
    for e in entries_dir {
        let name = e.unwrap().file_name().to_string_lossy().into_owned();
        assert!(name.ends_with(".manifest"));
        let stem = name.trim_end_matches(".manifest");
        assert_eq!(stem.len(), 64);
        assert!(stem.chars().all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase()));
        count += 1;
    }
    assert_eq!(count, repos.len());

    for (i, r) in repos.iter().enumerate() {
        let v = store.lookup(r, p_main, blob_of(support::WS_CALLER_TEXT)).unwrap().unwrap();
        assert_eq!(v.compiler.node_keys[0], format!("unique-key-{i}"), "repo isolation");
        // Non-canonical / traversal path queries never resolve.
        assert!(store.lookup(r, "../src/app/main.rs", v.blob).unwrap().is_none());
        assert!(store.lookup(r, "./src/app/main.rs", v.blob).unwrap().is_none());
        assert!(store.lookup(r, "/src/app/main.rs", v.blob).unwrap().is_none());
    }

    // Invalidate explicit deleted path and missing paths.
    assert_eq!(store.invalidate(repos[0], &[p_main.to_string()]).unwrap(), 1);
    assert!(store.lookup(repos[0], p_main, blob_of(support::WS_CALLER_TEXT)).unwrap().is_none());
    assert!(store.lookup(repos[1], p_main, blob_of(support::WS_CALLER_TEXT)).unwrap().is_some(), "other repo unaffected");

    let mut keep = BTreeSet::new();
    keep.insert("src/util/math.rs".to_string());
    let mut p2 = base_plan.clone();
    p2.documents.retain(|d| d.meta.path == "src/util/math.rs");
    store.publish_plan("repo/full", &base_plan).unwrap();
    let removed = store.invalidate_missing("repo/full", &keep).unwrap();
    assert_eq!(removed.len(), 2, "removed two missing deleted files");
    assert!(store.list_entries("repo/full").unwrap().len() == 1);
    assert!(store.list_entries("repo/nonexistent").unwrap().is_empty());
}

#[test]
fn corrupted_payloads_and_manifests_fail_closed_without_cross_resolving_or_panic() {
    let guard = TempDirGuard::new("corrupt");
    let store = CompilerStore::open(guard.path()).unwrap();
    let plan = workspace_plan(0);
    let repo = "repo/corrupt";

    // 1. Truncated/corrupted compressed bytes at artifact path.
    store.publish_plan(repo, &plan).unwrap();
    let doc0 = plan.document("src/app/main.rs").unwrap();
    let full_payload_path = {
        let item = store.list_entries(repo).unwrap().into_iter().find(|e| e.path == doc0.meta.path).unwrap();
        assert!(item.entry.artifact_path.starts_with("artifacts/"));
        store.artifact_full_path(&item.entry)
    };
    let orig_compressed = std::fs::read(&full_payload_path).unwrap();

    std::fs::write(&full_payload_path, &orig_compressed[..orig_compressed.len() / 2]).unwrap();
    assert!(matches!(
        store.lookup(repo, doc0.meta.path.as_str(), doc0.meta.blob),
        Err(StoreError::CorruptPayload { .. })
    ));
    match store.lookup_status(repo, &doc0.meta.path, doc0.meta.blob).unwrap() {
        LookupStatus::Corrupt { is_manifest: false, .. } => {}
        other => panic!("expected payload Corrupt status, got {other:?}"),
    }

    // 2. Swap with a DIFFERENT doc's valid payload file -> must not cross-resolve.
    let other_doc = plan.document("src/util/math.rs").unwrap();
    let other_item = store.list_entries(repo).unwrap().into_iter().find(|e| e.path == other_doc.meta.path).unwrap();
    let other_payload = std::fs::read(store.artifact_full_path(&other_item.entry)).unwrap();
    std::fs::write(&full_payload_path, &other_payload).unwrap();
    assert!(matches!(
        store.lookup(repo, &doc0.meta.path, doc0.meta.blob),
        Err(StoreError::CorruptPayload { .. })
    ));

    // 3. Valid zstd + tampered bincode envelope with altered node_keys byte (same uncompressed length).
    // Restore valid original first via republish, then craft tampered payload bytes with matching size or let hash catch.
    store.publish_plan(repo, &plan).unwrap();
    assert!(store.lookup(repo, &doc0.meta.path, doc0.meta.blob).unwrap().is_some(), "re-publish repairs corrupted payload file");
    {
        let uncompressed = zstd::bulk::decompress(&std::fs::read(&full_payload_path).unwrap(), 64 * 1024 * 1024).unwrap();
        let mut raw = uncompressed.clone();
        // Flip one byte of node key string content in the serialized bincode without changing lengths.
        let needle = doc0.compiler.as_ref().unwrap().node_keys[0].as_bytes();
        let pos = raw.windows(needle.len()).position(|w| w == needle).expect("node key bytes present in bincode");
        raw[pos] ^= 0x01;
        let tampered_zstd = zstd::bulk::compress(&raw, 3).unwrap();
        std::fs::write(&full_payload_path, &tampered_zstd).unwrap();
        assert!(matches!(
            store.lookup(repo, &doc0.meta.path, doc0.meta.blob),
            Err(StoreError::CorruptPayload { .. })
        ));
    }

    // Corrupt one manifest file -> lookup fails closed; reset_repo_manifest recovers cleanly.
    store.publish_plan(repo, &plan).unwrap();
    let mpath = store.manifest_path_for_repo(repo).unwrap();
    std::fs::write(&mpath, b"not a valid bincode manifest\xff\xfe").unwrap();
    assert!(store.lookup(repo, &doc0.meta.path, doc0.meta.blob).is_err());
    assert!(matches!(
        store.lookup_status(repo, &doc0.meta.path, doc0.meta.blob).unwrap(),
        LookupStatus::Corrupt { is_manifest: true, .. }
    ));
    store.reset_repo_manifest(repo).unwrap();
    assert!(store.lookup(repo, &doc0.meta.path, doc0.meta.blob).unwrap().is_none());
    assert!(store.list_entries(repo).unwrap().is_empty());
}

#[test]
fn failed_publish_leaves_prior_manifest_and_lookups_byte_identical() {
    let guard = TempDirGuard::new("fail-publish");
    let plan = build_two_doc_plan();
    let repo = "repo/atomic";

    let v1_doc = &plan.documents[0];
    let v1_only = single_doc_plan_variant(&plan, &v1_doc.meta.path);
    let v1_env_size = estimate_envelope_bytes_for_plan(&v1_only, &v1_only.documents[0]);

    let mut v2 = plan.clone();
    let long_key = format!("rust-analyzer cargo extra 1.0.0 long/{}.()", "x".repeat(8192));
    for d in v2.documents.iter_mut() {
        for k in d.compiler.as_mut().unwrap().node_keys.iter_mut() {
            *k = long_key.clone();
        }
        for k in d.compiler.as_mut().unwrap().ref_keys.iter_mut() {
            *k = long_key.clone();
        }
    }

    let store = CompilerStore::with_options(
        guard.path(),
        StoreOptions {
            max_uncompressed_artifact_bytes: v1_env_size + 1024,
            ..Default::default()
        },
    )
    .unwrap();
    store.publish_plan(repo, &v1_only).unwrap();
    let mpath = store.manifest_path_for_repo(repo).unwrap();
    let before_manifest = std::fs::read(&mpath).unwrap();
    let before_hit = store.lookup(repo, &v1_doc.meta.path, v1_doc.meta.blob).unwrap().unwrap();

    let err = store.publish_plan(repo, &v2).expect_err("v2 exceeds per-artifact byte limit");
    assert!(matches!(err, StoreError::LimitExceeded { .. } | StoreError::InvalidInput(_)), "unexpected error {err}");

    let after_manifest = std::fs::read(&mpath).unwrap();
    assert_eq!(before_manifest, after_manifest, "failed publish must not modify prior manifest bytes");
    let after_hit = store.lookup(repo, &v1_doc.meta.path, v1_doc.meta.blob).unwrap().unwrap();
    assert_eq!(after_hit.facts_digest, before_hit.facts_digest);
    assert_eq!(after_hit.compiler, before_hit.compiler);
    assert_eq!(store.list_entries(repo).unwrap().len(), 1);

    // Also failure via invalid path in a later doc leaves manifest unchanged.
    let mut bad_plan = v1_only.clone();
    let mut second = v1_doc.clone();
    // Starts with "zz" so it sorts after src/app/main.rs: fails AFTER first doc's payload was written.
    second.meta.path = "zz_noncanonical/./path.rs".to_string();
    bad_plan.documents.push(second);
    assert!(store.publish_plan(repo, &bad_plan).is_err());
    assert_eq!(std::fs::read(&mpath).unwrap(), before_manifest);
    let still_hit = store.lookup(repo, &v1_doc.meta.path, v1_doc.meta.blob).unwrap().unwrap();
    assert_eq!(still_hit.facts_digest, before_hit.facts_digest);
}

fn estimate_envelope_bytes_for_plan(plan: &indexio_compiler_ingest::ImportPlan, doc: &indexio_compiler_ingest::PlannedDoc) -> usize {
    let ctx = indexio_compiler_ingest::build_facts_context(plan, doc);
    let digest = compute_facts_digest(plan, doc).unwrap();
    let env = indexio_compiler_ingest::ArtifactEnvelope {
        schema_version: indexio_compiler_ingest::ARTIFACT_ENVELOPE_SCHEMA_VERSION,
        blob: doc.meta.blob,
        facts_digest: digest,
        artifact: doc.artifact.clone(),
        compiler: doc.compiler.clone().unwrap(),
        context: ctx,
    };
    bincode_opts_test().serialize(&env).unwrap().len()
}

fn bincode_opts_test() -> impl Options {
    bincode::DefaultOptions::new()
        .with_fixint_encoding()
        .reject_trailing_bytes()
}

fn build_two_doc_plan() -> indexio_compiler_ingest::ImportPlan {
    workspace_plan(0)
}

#[test]
fn concurrent_readers_never_see_torn_or_corrupt_state_during_publishes_and_disjoint_writes_merge() {
    let guard = TempDirGuard::new("concurrency");
    let store = Arc::new(CompilerStore::open(guard.path()).unwrap());
    let plan_a = workspace_plan(0);
    let mut plan_b = plan_a.clone();
    // Different compiler context for every doc so compiler_doc A != compiler_doc B.
    for d in plan_b.documents.iter_mut() {
        for k in d.compiler.as_mut().unwrap().ref_keys.iter_mut() {
            *k = format!("{k}#alt-compiler-version");
        }
        for k in d.compiler.as_mut().unwrap().node_keys.iter_mut() {
            *k = format!("{k}#alt-node-version");
        }
    }

    store.publish_plan("conc/repo", &plan_a).unwrap();
    let blob_main = blob_of(support::WS_CALLER_TEXT);
    let ca = Arc::new(plan_a.document("src/app/main.rs").unwrap().compiler.clone().unwrap());
    let cb = Arc::new(plan_b.document("src/app/main.rs").unwrap().compiler.clone().unwrap());
    assert_ne!(*ca, *cb);

    let barrier = Arc::new(Barrier::new(7)); // 4 readers + 2 writers + main
    let mut handles = Vec::new();

    for _ in 0..4 {
        let s = store.clone();
        let b = barrier.clone();
        let ca = ca.clone();
        let cb = cb.clone();
        handles.push(std::thread::spawn(move || {
            b.wait();
            for _ in 0..150 {
                let hit = s.lookup("conc/repo", "src/app/main.rs", blob_main)
                    .expect("concurrent readers must NEVER see corruption errors");
                let v = hit.expect("after initial publish lookup must always return a complete snapshot");
                assert!(&v.compiler == ca.as_ref() || &v.compiler == cb.as_ref(), "reader saw a torn/mixed compiler_doc");
                assert!(v.facts_digest.len() == 64);
                assert_eq!(v.compiler.node_keys.len(), v.artifact.graph.nodes.len());
                assert_eq!(v.compiler.ref_keys.len(), v.artifact.graph.refs.len());
            }
        }));
    }

    // Two writer threads alternating A and B on the same repo, plus concurrent disjoint-path writers.
    for plan in [plan_a.clone(), plan_b.clone()] {
        let s = store.clone();
        let b = barrier.clone();
        handles.push(std::thread::spawn(move || {
            b.wait();
            for _ in 0..25 {
                s.publish_plan("conc/repo", &plan).expect("concurrent same-repo publishes succeed");
            }
        }));
    }

    // Disjoint-path concurrent writers into one repo -> no lost manifest updates (do not touch main barrier).
    for worker in 0..4usize {
        let s = store.clone();
        let base_p = plan_a.clone();
        handles.push(std::thread::spawn(move || {
            let docs: Vec<_> = (0..4).map(|j| {
                let idx = worker * 4 + j;
                let mut d = base_p.documents[idx % base_p.documents.len()].clone();
                d.meta.path = format!("src/worker_{worker}/doc_{j}.rs");
                d
            }).collect();
            let mut p = base_p;
            p.documents = docs;
            for _ in 0..5 {
                s.publish_plan("conc/disjoint", &p).expect("disjoint concurrent publishes succeed");
            }
        }));
    }

    b_wait(&barrier); // main is 7th party -> releases all
    for h in handles {
        h.join().expect("thread did not panic");
    }

    // Final state is a complete valid A or B snapshot.
    let final_v = store.lookup("conc/repo", "src/app/main.rs", blob_main).unwrap().unwrap();
    assert!(&final_v.compiler == ca.as_ref() || &final_v.compiler == cb.as_ref());

    let disjoint_entries = store.list_entries("conc/disjoint").unwrap();
    assert_eq!(disjoint_entries.len(), 16, "all 16 disjoint paths from concurrent writers present, none lost");
}

fn b_wait(b: &Barrier) {
    b.wait();
}
