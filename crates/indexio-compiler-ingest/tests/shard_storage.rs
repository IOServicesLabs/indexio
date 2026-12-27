mod support;

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use indexio_compiler_ingest::{
    plan_index, ImportPlan, MapSourceProvider, PlanOptions, ShardWriterAdapter,
};
use indexio_index::{ShardSet, ShardWriter};
use indexio_types::{BlobId, CompilerDoc, DocMeta, ExtractedArtifact, Lang};
use protobuf::MessageField;
use scip::types::{symbol_information, Document, Metadata, Occurrence, PositionEncoding, SymbolInformation};

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempDirGuard(PathBuf);
impl TempDirGuard {
    fn new(tag: &str) -> Self {
        let id = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!("indexio-comp-ing-shards-{tag}-{}-{id}", std::process::id()));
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

fn workspace_plan(repo_id: u32) -> ImportPlan {
    let loaded = support::load_workspace_normalized(false);
    assert_eq!(loaded.index.files.len(), 3, "{:?}", loaded.diagnostics);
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

/// Expected non-empty `node_keys` postings per key: map key -> set of
/// `(doc_path, node_idx)` pairs, computed from the plan.
fn expected_postings_from_plan(plan: &ImportPlan) -> BTreeMap<String, BTreeSet<(String, u32)>> {
    let mut map: BTreeMap<String, BTreeSet<(String, u32)>> = BTreeMap::new();
    for d in &plan.documents {
        let comp = d.compiler.as_ref().unwrap();
        for (idx, key) in comp.node_keys.iter().enumerate() {
            if !key.is_empty() {
                map.entry(key.clone())
                    .or_default()
                    .insert((d.meta.path.clone(), idx as u32));
            }
        }
    }
    map
}

fn locate_all(set: &ShardSet, path: &str) -> Vec<(usize, u32)> {
    let mut out = Vec::new();
    for (si, shard) in set.shards().iter().enumerate() {
        for docid in 0..shard.doc_count() as u32 {
            if shard.doc(docid).map(|m| m.path == path).unwrap_or(false) && set.is_live(si, docid) {
                out.push((si, docid));
            }
        }
    }
    out.sort_unstable();
    out
}

fn assert_set_matches_plan(set: &ShardSet, plan: &ImportPlan, expect_compiler: bool) {
    let expected_postings = expected_postings_from_plan(plan);

    for d in &plan.documents {
        let locs = locate_all(set, &d.meta.path);
        assert_eq!(locs.len(), 1, "exactly one live doc for {}: {locs:?}", d.meta.path);
        let (si, docid) = locs[0];

        assert_eq!(set.content(si, docid).unwrap(), d.content, "content bytes match");
        let dm = set.doc(si, docid).unwrap();
        assert_eq!(dm.blob, d.meta.blob);
        assert_eq!(dm.repo_id, plan.repo_id);
        assert_eq!(dm.lang, d.meta.lang);
        assert_eq!(dm.raw_len, d.meta.raw_len);

        // We always pass service_json: None.
        assert!(!set.has_service(si, docid), "service facts never written");
        assert!(set.service_json(si, docid).is_none());

        if expect_compiler {
            let planned_cd = d.compiler.as_ref().unwrap();
            assert!(set.has_compiler(si, docid));
            let stored_cd: CompilerDoc = set.compiler_doc(si, docid).expect("compiler_doc decodes");
            assert_eq!(&stored_cd, planned_cd, "decoded compiler_doc matches plan keys");
            assert_eq!(stored_cd.node_keys, planned_cd.node_keys);
            assert_eq!(stored_cd.ref_keys, planned_cd.ref_keys);

            let fg = set.file_graph(si, docid).expect("file_graph decodes");
            assert_eq!(stored_cd.node_keys.len(), fg.nodes.len(), "1:1 node alignment");
            assert_eq!(stored_cd.ref_keys.len(), fg.refs.len(), "1:1 ref alignment");
            assert_eq!(fg.nodes, d.artifact.graph.nodes, "graph nodes identical after shard roundtrip");
            assert_eq!(fg.refs, d.artifact.graph.refs, "graph refs identical after shard roundtrip");
        } else {
            assert!(!set.has_compiler(si, docid));
            assert!(set.compiler_doc(si, docid).is_none());
        }
    }

    // Every compiler_symbol_postings fan-out matches plan node_keys exactly.
    for (key, expected_pairs) in &expected_postings {
        let hits = set.compiler_symbol_postings(key);
        let mut got_pairs: BTreeSet<(String, u32)> = BTreeSet::new();
        for (si, docid, node_idx) in hits {
            assert!(set.is_live(si, docid));
            let dm = set.doc(si, docid).unwrap();
            let cd = set.compiler_doc(si, docid).expect("postings target doc has compiler_doc");
            assert_eq!(cd.node_keys[node_idx as usize].as_str(), key.as_str(), "posting node_idx points at exact key");
            let fg = set.file_graph(si, docid).unwrap();
            assert!((node_idx as usize) < fg.nodes.len(), "node_idx aligned with file_graph");
            got_pairs.insert((dm.path, node_idx));
        }
        if expect_compiler {
            assert_eq!(&got_pairs, expected_pairs, "postings for key {key} match plan");
        } else {
            assert!(got_pairs.is_empty(), "no postings expected when compiler omitted");
        }
    }

    if expect_compiler {
        // Legacy symbol postings and ngram postings work generically.
        if let Some(node) = plan.documents.iter().find_map(|d| d.artifact.graph.nodes.first()) {
            assert!(!set.symbol_postings(&node.name).is_empty(), "legacy symbol postings readable for {}", node.name);
        }
        if let Some(gram) = plan.documents.iter().find(|d| !d.artifact.ngrams.is_empty())
            .and_then(|d| d.artifact.ngrams.first())
        {
            assert!(!set.posting_doc_ids(gram).is_empty(), "ngram postings indexed from real grams::extract");
        }
    }
}

fn assert_workspace_extras(set: &ShardSet) {
    let cross_hits = set.compiler_symbol_postings(support::WS_DEP_SYM);
    assert!(!cross_hits.is_empty(), "cross-package node key is indexed in postings");
    assert!(cross_hits.iter().all(|&(si, d, ni)| {
        set.doc(si, d).map(|m| m.path == "src/dep/lib.rs").unwrap_or(false)
            && set.compiler_doc(si, d).map(|c| c.node_keys[ni as usize] == support::WS_DEP_SYM).unwrap_or(false)
    }));

    // External-only ref target key is stored verbatim in ref_keys, never in node postings.
    assert!(set.compiler_symbol_postings(support::WS_EXT_ONLY_SYM).is_empty());
    let caller_loc = locate_all(set, "src/app/main.rs");
    assert_eq!(caller_loc.len(), 1);
    let (csi, cdid) = caller_loc[0];
    let caller_cd = set.compiler_doc(csi, cdid).unwrap();
    assert!(caller_cd.ref_keys.iter().any(|k| k == support::WS_DEP_SYM));
    assert!(caller_cd.ref_keys.iter().any(|k| k == support::WS_MATH_SYM));
    assert!(caller_cd.ref_keys.iter().any(|k| k == support::WS_EXT_ONLY_SYM));

    assert!(!set.call_postings("run_helper").is_empty(), "legacy call postings readable");
    assert!(!set.symbol_postings("caller_entry").is_empty(), "legacy symbol postings readable");
}

#[test]
fn shard_writer_adapter_writes_real_shards_readable_after_reopen_compressed_and_raw() {
    for compress in [true, false] {
        let dir_guard = TempDirGuard::new(&format!("reopen-{compress}"));
        let plan = workspace_plan(1);

        let mut writer = ShardWriter::new(dir_guard.path()).unwrap();
        {
            let mut adapter = ShardWriterAdapter::new(&mut writer).with_compress_compiler(compress);
            let report = plan.write_to(&mut adapter, true).expect("ShardWriterAdapter writes");
            assert_eq!(report.documents_written, 3);
            assert_eq!(report.compiler_docs_written, 3);
        }
        let shard_path = writer.finish(&["r0".to_string(), "r1".to_string()]).unwrap();
        assert!(shard_path.exists());
        assert_eq!(std::fs::read_dir(dir_guard.path()).unwrap().count(), 1, "no leftover temp/spill files after finish");

        let set = ShardSet::open_dir(dir_guard.path()).unwrap();
        assert_eq!(set.len(), 1);
        assert_eq!(set.doc_count(), 3);
        assert_set_matches_plan(&set, &plan, true);
        assert_workspace_extras(&set);

        // locate via repo table also works with repo_id=1 mapped to "r1".
        assert!(set.locate("r1", "src/app/main.rs").is_some());

        // Non-compiler optional write: compiler=None -> no compiler slots/postings.
        if compress {
            let dir2 = TempDirGuard::new("reopen-none");
            let mut w2 = ShardWriter::new(dir2.path()).unwrap();
            {
                let mut a2 = ShardWriterAdapter::new(&mut w2);
                plan.write_to(&mut a2, false).unwrap();
            }
            w2.finish(&["r0".to_string(), "r1".to_string()]).unwrap();
            let set2 = ShardSet::open_dir(dir2.path()).unwrap();
            assert_set_matches_plan(&set2, &plan, false);
        }
    }
}

/// Generates `n_docs` files with shared group symbols defined in two files
/// each (multi-doc posting fan-out per key) so spill/compaction remapping is
/// exercised on multi-hit postings.
fn build_large_plan(n_docs: usize) -> ImportPlan {
    let mut docs = Vec::new();
    let mut texts = BTreeMap::new();
    for i in 0..n_docs {
        let path = format!("src/mod_{i:02}/file_{i:02}.rs");
        let group = (i / 2) % 4;
        let group_key = format!("rust-analyzer cargo many 1.0.0 shared/group_{group}_sym().");
        let group_name = format!("group_{group}_sym");
        let text = if i % 2 == 0 {
            format!("pub fn {group_name}() {{}}\npub fn caller_{i}() {{}}\n")
        } else {
            format!("pub fn {group_name}() {{}}\npub fn caller_{i}() {{ {group_name}(); }}\n")
        };
        let own_key = format!("rust-analyzer cargo many 1.0.0 m{i}/caller_{i}().");
        let mut symbols = Vec::new();
        let mut occurrences = Vec::new();
        if i % 2 == 0 {
            symbols.push(SymbolInformation {
                symbol: group_key.clone(),
                display_name: group_name.clone(),
                kind: symbol_information::Kind::Function.into(),
                ..Default::default()
            });
            occurrences.push(Occurrence {
                symbol: group_key.clone(),
                range: support::span_of(&text, &group_name, 0),
                symbol_roles: 1,
                ..Default::default()
            });
        }
        symbols.push(SymbolInformation {
            symbol: own_key.clone(),
            display_name: format!("caller_{i}"),
            kind: symbol_information::Kind::Function.into(),
            ..Default::default()
        });
        occurrences.push(Occurrence {
            symbol: own_key.clone(),
            range: support::span_of(&text, &format!("caller_{i}"), 0),
            symbol_roles: 1,
            ..Default::default()
        });

        docs.push(Document {
            relative_path: path.clone(),
            language: "rust".to_string(),
            position_encoding: PositionEncoding::UTF8CodeUnitOffsetFromLineStart.into(),
            text: String::new(),
            symbols,
            occurrences,
            ..Default::default()
        });
        texts.insert(path, text);
    }

    let proto = scip::types::Index {
        metadata: MessageField::some(Metadata {
            project_root: "file:///repo".to_string(),
            ..Default::default()
        }),
        documents: docs,
        ..Default::default()
    };
    let loaded = support::load_normalized_scip(&proto, false);
    let mut sources = MapSourceProvider::new();
    for (p, t) in &texts {
        sources.insert(p, t.as_bytes());
    }
    let plan = plan_index(&loaded.index, &sources, PlanOptions::default());
    assert_eq!(plan.documents.len(), n_docs, "{:?}", plan.diagnostics);
    plan
}

#[test]
fn spill_forced_shard_writer_preserves_compiler_slots_and_postings() {
    for compress in [true, false] {
        let dir_guard = TempDirGuard::new(&format!("spill-{compress}"));
        let plan = build_large_plan(32);
        let expected_postings = expected_postings_from_plan(&plan);

        let mut writer = ShardWriter::new(dir_guard.path()).unwrap();
        writer.set_spill_max_docs(2);
        writer.set_spill_threshold_bytes(512);
        writer.set_spill_threads(1);
        {
            let mut adapter = ShardWriterAdapter::new(&mut writer).with_compress_compiler(compress);
            let report = plan.write_to(&mut adapter, true).unwrap();
            assert_eq!(report.documents_written, 32);
        }
        writer.finish(&["test-repo".to_string()]).unwrap();

        let mut set = ShardSet::open_dir(dir_guard.path()).unwrap();
        assert_set_matches_plan(&set, &plan, true);

        // Group symbols have multiple definition nodes across files -> multi-hit postings (exact set match already verified above).
        assert!(expected_postings.values().any(|s| s.len() > 1), "corpus contains multi-hit postings keys");

        // Also compact the spilled set down to one shard and verify after reopen.
        set.merge(dir_guard.path(), 1).unwrap();
        assert_eq!(set.len(), 1, "compacted to one shard after spill");
        let reopened = ShardSet::open_dir(dir_guard.path()).unwrap();
        assert_set_matches_plan(&reopened, &plan, true);
    }
}

#[test]
fn multi_shard_compaction_preserves_and_remaps_compiler_docs_and_postings_with_legacy_docs() {
    let dir_guard = TempDirGuard::new("multi-merge");
    let base_plan = build_large_plan(18);

    // Split plan documents across 3 writers + include legacy docs without CompilerDoc.
    for batch in 0..3usize {
        let mut writer = ShardWriter::new(dir_guard.path()).unwrap();
        writer.set_created_unix(1_700_000_000 + batch as u64 * 100);
        {
            let mut adapter = ShardWriterAdapter::new(&mut writer).with_compress_compiler(batch != 1);
            let mut count = 0;
            for (idx, d) in base_plan.documents.iter().enumerate() {
                if idx % 3 == batch {
                    indexio_compiler_ingest::CompilerDocWriter::add_doc_with_compiler(
                        &mut adapter,
                        &d.meta,
                        &d.content,
                        &d.artifact,
                        d.has_graph,
                        d.compiler.as_ref(),
                    )
                    .unwrap();
                    count += 1;
                }
            }
            assert!(count > 0);
        }
        {
            // Adapter dropped -> direct ShardWriter::add_doc for legacy docs.
            for l in 0..2u32 {
                let content = format!("pub fn legacy_{batch}_{l}() {{}}\n").into_bytes();
                let _ = content.len();
                let art = ExtractedArtifact {
                    ngrams: indexio_compiler_ingest::grams::extract(&content, &indexio_core::grams::CommonGrams::empty()),
                    raw_len: content.len() as u32,
                    lang: Lang::Rust,
                    ..Default::default()
                };
                let meta = DocMeta {
                    blob: BlobId::from_content(&content),
                    repo_id: 0,
                    path: format!("src/legacy_{batch}_{l}.rs"),
                    lang: Lang::Rust,
                    raw_len: content.len() as u32,
                };
                writer.add_doc(&meta, &content, &art).unwrap();
            }
        }
        writer.finish(&["test-repo".to_string()]).unwrap();
    }

    let mut set = ShardSet::open_dir(dir_guard.path()).unwrap();
    assert!(set.len() >= 3, "multiple shards before merge: {}", set.len());
    assert_set_matches_plan(&set, &base_plan, true);

    set.merge(dir_guard.path(), 1).unwrap();
    assert_eq!(set.len(), 1, "compacted to single shard");

    let reopened = ShardSet::open_dir(dir_guard.path()).unwrap();
    assert_eq!(reopened.len(), 1);
    assert_set_matches_plan(&reopened, &base_plan, true);

    // Legacy docs remain readable and still have no compiler facts.
    for b in 0..3 {
        for l in 0..2 {
            let p = format!("src/legacy_{b}_{l}.rs");
            let loc = locate_all(&reopened, &p);
            assert_eq!(loc.len(), 1);
            assert!(!reopened.has_compiler(loc[0].0, loc[0].1));
        }
    }
}
