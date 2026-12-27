mod support;

use std::io;

use indexio_compiler_ingest::metadata::CompilerKeyOrigin;
use indexio_compiler_ingest::{
    normalize_plain_relative, normalize_repo_relative, plan_index, BlobId, CompilerDoc,
    CompilerDocWriter, FnCompilerDocWriter, HashRelation, MapSourceProvider, PlanOptions,
};

const DOG_CALLER_MONIKER: &str = "rust:crate::caller_fn";
const EXT_PKG_MONIKER_KEY: &str = "lsif:rust:ext_crate::exported_fn";

#[test]
fn lsif_cross_package_moniker_ref_carries_exact_target_key_and_package_metadata() {
    let a_text = "pub fn caller_fn() { exported_fn(); }\n";
    let b_text = "pub fn other_local() {}\n";

    let lsp_range = |line: u32, sc: u32, ec: u32| json!({"start": {"line": line, "character": sc}, "end": {"line": line, "character": ec}});
    use serde_json::json;
    let a_exported_col = a_text.find("exported_fn").unwrap() as u32;

    let a_b64 = base64_encode(a_text.as_bytes());
    let b_b64 = base64_encode(b_text.as_bytes());

    let elements = vec![
        json!({"id": "meta", "type": "vertex", "label": "metaData", "version": "0.6.0", "positionEncoding": "utf-16", "projectRoot": "file:///proj", "toolInfo": {"name": "lsif-test", "version": "1.2"}}),
        json!({"id": "doc-a", "type": "vertex", "label": "document", "uri": "file:///proj/src/a.rs", "languageId": "rust", "contents": a_b64}),
        json!({"id": "doc-b", "type": "vertex", "label": "document", "uri": "file:///proj/src/b.rs", "languageId": "rust", "contents": b_b64}),
        json!({"id": "r-caller", "type": "vertex", "label": "range", "start": lsp_range(0, 7, 16)["start"], "end": lsp_range(0, 7, 16)["end"], "tag": {"type": "definition", "text": "caller_fn", "kind": 12, "fullRange": lsp_range(0, 0, a_text.len() as u32 - 1)}}),
        json!({"id": "r-ref", "type": "vertex", "label": "range", "start": lsp_range(0, a_exported_col, a_exported_col + 11)["start"], "end": lsp_range(0, a_exported_col, a_exported_col + 11)["end"], "tag": {"type": "reference", "text": "exported_fn"}}),
        json!({"id": "r-other", "type": "vertex", "label": "range", "start": lsp_range(0, 8, 18)["start"], "end": lsp_range(0, 8, 18)["end"], "tag": {"type": "definition", "text": "other_local", "kind": 12}}),
        json!({"id": "m-caller", "type": "vertex", "label": "moniker", "scheme": "rust", "identifier": DOG_CALLER_MONIKER, "unique": "global", "kind": "export"}),
        json!({"id": "m-ext", "type": "vertex", "label": "moniker", "scheme": "rust", "identifier": "ext_crate::exported_fn", "unique": "global", "kind": "export"}),
        json!({"id": "pkg-ext", "type": "vertex", "label": "packageInformation", "name": "ext-crate", "manager": "cargo", "version": "3.1.0", "uri": "file:///cargo/registry/ext-crate/Cargo.toml", "repository": {"type": "git", "url": "https://github.com/ext/ext-crate"}}),
        json!({"id": "rs-a", "type": "vertex", "label": "resultSet"}),
        json!({"id": "dr-a", "type": "vertex", "label": "definitionResult"}),
        json!({"id": "c-doc-a", "type": "edge", "label": "contains", "outV": "doc-a", "inVs": ["r-caller", "r-ref"]}),
        json!({"id": "c-doc-b", "type": "edge", "label": "contains", "outV": "doc-b", "inVs": ["r-other"]}),
        json!({"id": "m-c-edge", "type": "edge", "label": "moniker", "outV": "r-caller", "inV": "m-caller"}),
        json!({"id": "m-r-edge", "type": "edge", "label": "moniker", "outV": "r-ref", "inV": "m-ext"}),
        json!({"id": "pkg-edge", "type": "edge", "label": "packageInformation", "outV": "m-ext", "inV": "pkg-ext"}),
        json!({"id": "next-a", "type": "edge", "label": "next", "outV": "r-ref", "inV": "rs-a"}),
        json!({"id": "def-a", "type": "edge", "label": "textDocument/definition", "outV": "rs-a", "inV": "dr-a"}),
        json!({"id": "item-a", "type": "edge", "label": "item", "outV": "dr-a", "inVs": [], "shard": 1}),
    ];
    let lsif_text = format!(
        "{}\n",
        elements.iter().map(|v| v.to_string()).collect::<Vec<_>>().join("\n")
    );

    let out = indexio_scip::read_lsif_str(&lsif_text, &indexio_scip::ReadOptions::default()).unwrap();
    assert!(!out.index.truncated);

    let mut sources = MapSourceProvider::new();
    sources.insert("src/a.rs", a_text.as_bytes());
    sources.insert("src/b.rs", b_text.as_bytes());

    let plan = plan_index(&out.index, &sources, PlanOptions::default());
    assert_eq!(plan.documents.len(), 2, "{:?}", plan.diagnostics);
    let doc_a = plan.document("src/a.rs").expect("src/a.rs");
    let graph = &doc_a.artifact.graph;
    let compact = doc_a.compiler.as_ref().unwrap();
    let cmeta = &doc_a.metadata;

    assert_eq!(cmeta.index_format, indexio_scip::IndexFormat::Lsif);
    assert_eq!(cmeta.indexer_name.as_deref(), Some("lsif-test"));
    assert_eq!(compact.node_keys.len(), graph.nodes.len());
    assert_eq!(compact.ref_keys.len(), graph.refs.len());
    assert_eq!(compact.node_keys[0], format!("lsif:rust:{DOG_CALLER_MONIKER}"));
    assert_eq!(cmeta.nodes[0].key_origin, CompilerKeyOrigin::LsifMoniker);

    let ext_ref_pos = compact.ref_keys.iter().position(|k| k == EXT_PKG_MONIKER_KEY).expect("external moniker key in compact ref_keys");
    assert_eq!(graph.refs[ext_ref_pos].target_local, None);

    let cref = &cmeta.refs[ext_ref_pos];
    assert_eq!(cref.target_compiler_key, EXT_PKG_MONIKER_KEY);
    assert_eq!(cref.compact_key, EXT_PKG_MONIKER_KEY);
    assert_eq!(cref.key_origin, CompilerKeyOrigin::LsifMoniker);
    assert_eq!(cref.source_compiler_key.as_deref(), Some(format!("lsif:rust:{DOG_CALLER_MONIKER}").as_str()));

    let pkg_key = cref.target_package_key.as_ref().expect("target package key");
    let pkg = plan.packages.iter().find(|p| &p.key == pkg_key).expect("package in plan.packages");
    assert_eq!((pkg.name.as_str(), pkg.manager.as_str(), pkg.version.as_str()), ("ext-crate", "cargo", "3.1.0"));
    assert_eq!(pkg.repository.as_ref().unwrap().url, "https://github.com/ext/ext-crate");

    let gr = &graph.refs[ext_ref_pos];
    assert_eq!(&a_text.as_bytes()[gr.col as usize..gr.end_col as usize], b"exported_fn");

    let csym = cmeta.symbol(EXT_PKG_MONIKER_KEY).expect("external symbol metadata");
    assert_eq!(csym.package_key.as_deref(), Some(pkg_key.as_str()));
    assert!(!csym.defined_in_doc);

    // Span-only child symbol in doc b (other_local has no moniker) is not a moniker symbol:
    // verify graph is valid and rich metadata still available.
    let doc_b = plan.document("src/b.rs").unwrap();
    assert_eq!(doc_b.artifact.graph.nodes.len(), doc_b.metadata.nodes.len());
}

fn base64_encode(bytes: &[u8]) -> String {
    use base64::Engine as _;
    base64::engine::general_purpose::STANDARD.encode(bytes)
}

type MockCallRecord = (
    String,
    Vec<u8>,
    usize,
    usize,
    bool,
    Option<CompilerDoc>,
);

#[derive(Default)]
struct MockShardWriter {
    calls: Vec<MockCallRecord>,
    fail_at_call: Option<usize>,
}

impl MockShardWriter {
    fn add_doc_with_compiler(
        &mut self,
        meta: &indexio_compiler_ingest::DocMeta,
        content: &[u8],
        art: &indexio_compiler_ingest::ExtractedArtifact,
        has_graph: bool,
        compiler: Option<&CompilerDoc>,
    ) -> io::Result<u32> {
        let handle = self.calls.len() as u32;
        if self.fail_at_call == Some(handle as usize) {
            return Err(io::Error::other("simulated storage write failure"));
        }
        self.calls.push((
            meta.path.clone(),
            content.to_vec(),
            art.graph.nodes.len(),
            art.graph.refs.len(),
            has_graph,
            compiler.cloned(),
        ));
        Ok(handle + 100)
    }
}

#[test]
fn storage_adapter_trait_and_closure_wire_into_extended_writer_without_redesign() {
    let loaded = support::load_normalized_scip(&support::build_cross_pkg_index(false), false);
    let mut sources = MapSourceProvider::new();
    sources.insert("src/app/main.rs", support::CALLER_TEXT.as_bytes());
    sources.insert("src/util/math.rs", support::OTHER_TEXT.as_bytes());
    let plan = plan_index(&loaded.index, &sources, PlanOptions::default());
    assert_eq!(plan.documents.len(), 2);

    let mut mock = MockShardWriter::default();
    let mut writer = FnCompilerDocWriter(|meta: &indexio_compiler_ingest::DocMeta,
                                         content: &[u8],
                                         art: &indexio_compiler_ingest::ExtractedArtifact,
                                         has_graph: bool,
                                         compiler: Option<&CompilerDoc>| {
        mock.add_doc_with_compiler(meta, content, art, has_graph, compiler)
    });
    let report = plan.write_to(&mut writer, true).expect("writes succeed");
    assert_eq!(report.documents_written, 2);
    assert_eq!(report.compiler_docs_written, 2);
    assert_eq!(report.handles, vec![100, 101]);
    assert_eq!(mock.calls.len(), 2);
    assert!(mock.calls.iter().all(|c| c.5.is_some()));

    let mut mock_no_sidecar = MockShardWriter::default();
    struct TraitAdapter<'a>(&'a mut MockShardWriter);
    impl<'a> CompilerDocWriter for TraitAdapter<'a> {
        type Error = io::Error;
        fn add_doc_with_compiler(
            &mut self,
            meta: &indexio_compiler_ingest::DocMeta,
            content: &[u8],
            artifact: &indexio_compiler_ingest::ExtractedArtifact,
            has_graph: bool,
            compiler: Option<&CompilerDoc>,
        ) -> Result<u32, Self::Error> {
            self.0.add_doc_with_compiler(meta, content, artifact, has_graph, compiler)
        }
    }
    let mut adapter = TraitAdapter(&mut mock_no_sidecar);
    let report2 = plan.write_to(&mut adapter, false).unwrap();
    assert_eq!(report2.compiler_docs_written, 0);
    assert!(mock_no_sidecar.calls.iter().all(|c| c.5.is_none()));

    let mut mock_fail = MockShardWriter {
        fail_at_call: Some(1),
        ..Default::default()
    };
    let mut fail_writer = FnCompilerDocWriter(|meta: &indexio_compiler_ingest::DocMeta,
                                              content: &[u8],
                                              art: &indexio_compiler_ingest::ExtractedArtifact,
                                              has_graph: bool,
                                              compiler: Option<&CompilerDoc>| {
        mock_fail.add_doc_with_compiler(meta, content, art, has_graph, compiler)
    });
    let err = plan.write_to(&mut fail_writer, true).expect_err("second write fails");
    assert_eq!(err.partial_report.documents_written, 1);
    assert_eq!(err.partial_report.handles, vec![100]);
    assert_eq!(err.error.kind(), io::ErrorKind::Other);

    let doc = &plan.documents[0];
    let (m, c, a, hg, cd) = doc.as_call_args();
    assert_eq!(m.path, doc.meta.path);
    assert_eq!(c.len(), doc.content.len());
    assert_eq!(a.graph.nodes.len(), doc.artifact.graph.nodes.len());
    assert_eq!(hg, doc.has_graph);
    assert!(cd.is_some());
}

#[test]
fn ngram_vectors_and_secure_path_helpers_match_indexio_rules() {
    use indexio_compiler_ingest::grams::{extract, CommonGrams};
    let grams = extract(b"abcde", &CommonGrams::empty());
    assert_eq!(grams, vec![b"abc".to_vec(), b"bcd".to_vec(), b"cde".to_vec()]);
    assert!(extract(b"ab", &CommonGrams::empty()).is_empty());
    assert!(extract(&[b'x'; 5 * 1024 * 1024], &CommonGrams::empty()).is_empty());

    let counts: Vec<(Vec<u8>, u64)> = vec![(b"aaa".to_vec(), 100)];
    let common = CommonGrams::from_stats(&counts, 100, 0.5);
    let ext = extract(b"aaaaaaaaaa", &common);
    assert_eq!(ext, vec![b"aaaaaaaa".to_vec()]);

    assert_eq!(normalize_plain_relative("./src//a/../b.rs").unwrap(), "src/b.rs");
    assert!(normalize_plain_relative("../x.rs").is_err());
    assert!(normalize_plain_relative("/etc/passwd").is_err());
    assert!(normalize_plain_relative("C:/windows/x.dll").is_err());
    assert!(normalize_plain_relative("a/\0b.rs").is_err());

    let roots = vec![std::path::PathBuf::from("/repo")];
    assert_eq!(
        normalize_repo_relative("/repo/src/lib.rs", Some("file:///repo/src/lib.rs"), &roots, 4096).unwrap(),
        "src/lib.rs"
    );
    assert_eq!(
        normalize_repo_relative("file:///repo/src/my%20file.rs", None, &roots, 4096).unwrap(),
        "src/my file.rs"
    );
    assert!(normalize_repo_relative("../escape.rs", None, &roots, 4096).is_err());
}

#[test]
fn plans_are_deterministic_across_runs_and_provider_insertion_order() {
    let loaded = support::load_normalized_scip(&support::build_cross_pkg_index(true), true);

    let mut sources_a = MapSourceProvider::new();
    sources_a.insert("src/app/main.rs", support::CALLER_TEXT.as_bytes());
    sources_a.insert("src/util/math.rs", support::OTHER_TEXT.as_bytes());
    let mut sources_b = MapSourceProvider::new();
    sources_b.insert("src/util/math.rs", support::OTHER_TEXT.as_bytes());
    sources_b.insert("src/app/main.rs", support::CALLER_TEXT.as_bytes());

    let opts = PlanOptions { repo_root: Some(std::path::PathBuf::from("/repo")), ..Default::default() };
    let a = plan_index(&loaded.index, &sources_a, opts.clone());
    let b = plan_index(&loaded.index, &sources_b, opts);
    assert_eq!(serde_json::to_vec(&a).unwrap(), serde_json::to_vec(&b).unwrap());
    assert_eq!(a.documents[0].compiler, a.documents[0].compiler);
    assert_eq!(a.documents[0].metadata, b.documents[0].metadata);
    assert_eq!(a.documents[0].compiler.as_ref().unwrap(), b.documents[0].compiler.as_ref().unwrap());
    assert_eq!(a.documents[0].metadata.hash_relation, HashRelation::MatchedCompilerText);
}

#[test]
fn mutated_scip_and_hostile_sources_never_panic_or_break_precision_invariants() {
    let base_bytes = support::encode_scip(&support::build_cross_pkg_index(true));
    let mut state: u64 = 0x243f6a8885a308d3;
    let mut rng = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };

    for round in 0..300usize {
        let mut bytes = base_bytes.clone();
        let flips = (rng() % 6 + 1) as usize;
        for _ in 0..flips {
            let pos = (rng() as usize) % bytes.len();
            bytes[pos] ^= (rng() & 0xff) as u8;
        }
        if round % 4 == 0 {
            let cut = (rng() as usize) % bytes.len();
            bytes.truncate(cut);
        }

        let loaded = match indexio_scip::read_scip_bytes(&bytes, &indexio_scip::ReadOptions::default()) {
            Ok(l) => l,
            Err(_) => continue,
        };

        let mut sources = MapSourceProvider::new();
        sources.insert("src/app/main.rs", support::CALLER_TEXT.as_bytes());
        sources.insert("src/util/math.rs", [0xff, 0xfe, b'z', b'a'].to_vec());
        sources.insert("escape.rs", b"pub fn wrong() {}\n".to_vec());

        let opts = PlanOptions {
            max_source_bytes: 4096,
            max_diagnostics: 200,
            ..Default::default()
        };
        let plan = plan_index(&loaded.index, &sources, opts);

        for (i, d) in plan.documents.iter().enumerate() {
            assert_eq!(plan.document(&d.meta.path).map(|x| x.meta.path.as_str()), Some(d.meta.path.as_str()));
            assert!(i == 0 || plan.documents[i - 1].meta.path < d.meta.path);
            assert_eq!(d.meta.raw_len as usize, d.content.len());
            assert_eq!(d.meta.blob, BlobId::from_content(&d.content));

            let cmeta = &d.metadata;
            let compact = d.compiler.as_ref().unwrap();
            assert_eq!(compact.node_keys.len(), d.artifact.graph.nodes.len());
            assert_eq!(compact.ref_keys.len(), d.artifact.graph.refs.len());
            assert_eq!(cmeta.nodes.len(), d.artifact.graph.nodes.len());
            assert_eq!(cmeta.refs.len(), d.artifact.graph.refs.len());
            for (j, cn) in cmeta.nodes.iter().enumerate() {
                assert_eq!(cn.compact_key, compact.node_keys[j]);
                assert_eq!(cn.node_local as usize, j);
                assert!((cn.symbol_index as usize) < cmeta.symbols.len());
                if !cn.compact_key.is_empty() {
                    assert_eq!(cn.position_basis, indexio_compiler_ingest::PositionBasis::CompilerExact);
                }
                let gn = &d.artifact.graph.nodes[j];
                assert!(gn.start_byte <= gn.end_byte && gn.end_byte as usize <= d.content.len());
                if let Some(p) = gn.parent {
                    assert!((p as usize) < d.artifact.graph.nodes.len() && p as usize != j);
                }
            }
            for (j, cr) in cmeta.refs.iter().enumerate() {
                assert_eq!(cr.ref_local as usize, j);
                assert_eq!(cr.compact_key, compact.ref_keys[j]);
                if !cr.compact_key.is_empty() {
                    assert_eq!(cr.position_basis, indexio_compiler_ingest::PositionBasis::CompilerExact);
                }
                assert_eq!(d.artifact.graph.refs[j].from_local, cr.source_local_node);
                assert_eq!(d.artifact.graph.refs[j].target_local, cr.target_local_node);
                if let Some(sl) = cr.source_local_node {
                    assert!((sl as usize) < d.artifact.graph.nodes.len());
                    assert_eq!(cr.source_compiler_key.as_deref(), Some(cmeta.nodes[sl as usize].compiler_key.as_str()));
                } else {
                    assert!(cr.source_compiler_key.is_none());
                }
            }

            assert!(!cmeta.precision.compact_contains_reanchored_keys);
            assert!(!cmeta.precision.compact_contains_span_keys);
            assert_eq!(cmeta.precision.compact_empty_key_slots as usize,
                       compact.node_keys.iter().filter(|k| k.is_empty()).count()
                       + compact.ref_keys.iter().filter(|k| k.is_empty()).count());
            if cmeta.precision.compiler_positions_intact {
                assert_eq!(cmeta.precision.omitted_unverified_occurrences, 0);
                assert_eq!(cmeta.precision.reanchored_occurrences, 0);
                assert_ne!(cmeta.hash_relation, HashRelation::MismatchWithCompilerText);
            }
            assert!(cmeta.precision.emitted_byte_offsets_exact);
        }

        let json_a = serde_json::to_vec(&plan).unwrap();
        let plan_again = plan_index(&loaded.index, &sources, PlanOptions { max_source_bytes: 4096, max_diagnostics: 200, ..Default::default() });
        let json_b = serde_json::to_vec(&plan_again).unwrap();
        assert_eq!(json_a, json_b);
    }
}
