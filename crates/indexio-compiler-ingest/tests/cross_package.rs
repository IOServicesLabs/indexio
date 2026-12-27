#![allow(clippy::field_reassign_with_default)]

mod support;

use indexio_compiler_ingest::{
    plan_index, BlobId, CompilerRelationshipKind, MapSourceProvider, PlanOptions, PositionBasis,
    SourceOrigin, METADATA_SCHEMA_VERSION, NODE_FLAG_EXPORTED, RefKind, SymbolKind,
};
use scip::types::{
    symbol_information, Document, Occurrence, PositionEncoding, SymbolInformation,
};

use support::{
    build_cross_pkg_index, load_normalized_scip, span_of, CALLER_SYM, CALLER_TEXT, DEP_SYM,
    OTHER_SYM, OTHER_TEXT,
};

const LOCAL_X_KEY: &str = "local:src/app/main.rs:1";

#[test]
fn cross_file_and_cross_package_refs_carry_exact_compiler_keys_end_to_end() {
    let fixture_bytes = include_bytes!("fixtures/cross_pkg.scip");
    assert_eq!(fixture_bytes.first().copied(), Some(0x0a));
    let parsed_official: scip::types::Index = protobuf::Message::parse_from_bytes(fixture_bytes).unwrap();
    assert_eq!(parsed_official, build_cross_pkg_index(false));
    let loaded = indexio_scip::read_scip_bytes(fixture_bytes, &indexio_scip::ReadOptions::default()).unwrap();

    let mut sources = MapSourceProvider::new();
    sources.insert("src/app/main.rs", CALLER_TEXT.as_bytes());
    sources.insert("src/util/math.rs", OTHER_TEXT.as_bytes());

    let mut opts = PlanOptions::default();
    opts.repo_id = 7;
    opts.repo_root = Some(std::path::PathBuf::from("/repo"));
    let plan = plan_index(&loaded.index, &sources, opts);

    assert_eq!(plan.documents.len(), 2, "both documents planned: {:?}", plan.diagnostics);
    assert_eq!(plan.repo_id, 7);
    assert_eq!(plan.metadata.documents_from_repository, 2);
    assert_eq!(plan.metadata.documents_from_embedded_text, 0);
    assert!(plan.relationships.iter().any(|r| r.kind == CompilerRelationshipKind::Implementation));

    let doc = plan.document("src/app/main.rs").expect("caller document");
    assert_eq!(doc.meta.repo_id, 7);
    assert_eq!(doc.meta.path, "src/app/main.rs");
    assert_eq!(doc.meta.lang, indexio_compiler_ingest::Lang::Rust);
    assert_eq!(doc.meta.raw_len as usize, CALLER_TEXT.len());
    assert_eq!(doc.content.as_slice(), CALLER_TEXT.as_bytes());
    assert_eq!(doc.meta.blob, BlobId::from_content(CALLER_TEXT.as_bytes()));
    assert_eq!(doc.artifact.raw_len, CALLER_TEXT.len() as u32);
    assert!(doc.has_graph);

    let grams = &doc.artifact.ngrams;
    for w in grams.windows(2) {
        assert!(w[0] < w[1], "ngrams strictly sorted and unique");
    }
    assert!(grams.iter().all(|g| g.len() == 3));

    let graph = &doc.artifact.graph;
    // Real compact storage CompilerDoc aligned 1:1.
    let compact = doc.compiler.as_ref().expect("compact CompilerDoc present");
    assert_eq!(compact.node_keys.len(), graph.nodes.len());
    assert_eq!(compact.ref_keys.len(), graph.refs.len());

    // Rich metadata kept separately on PlannedDoc.
    let cmeta = &doc.metadata;
    assert_eq!(cmeta.schema_version, METADATA_SCHEMA_VERSION);
    assert_eq!(cmeta.indexer_name.as_deref(), Some("rust-analyzer"));
    assert_eq!(cmeta.nodes.len(), graph.nodes.len());
    assert_eq!(cmeta.refs.len(), graph.refs.len());
    for (i, n) in cmeta.nodes.iter().enumerate() {
        assert_eq!(n.compact_key, compact.node_keys[i]);
    }
    for (i, r) in cmeta.refs.iter().enumerate() {
        assert_eq!(r.compact_key, compact.ref_keys[i]);
    }

    assert_eq!(graph.nodes.len(), 2);
    assert_eq!(graph.nodes[0].name, "caller_entry");
    assert_eq!(graph.nodes[0].kind, SymbolKind::Fn);
    assert_ne!(graph.nodes[0].flags & NODE_FLAG_EXPORTED, 0);
    assert_eq!(compact.node_keys[0], CALLER_SYM);
    assert_eq!(graph.nodes[0].start_byte, 7);
    assert_eq!(graph.nodes[0].end_byte, 19);

    assert_eq!(compact.node_keys[1], LOCAL_X_KEY);
    assert_eq!(graph.nodes[1].parent, Some(0));
    assert_eq!(graph.nodes[1].flags & NODE_FLAG_EXPORTED, 0);

    assert_eq!(cmeta.hash_relation, indexio_compiler_ingest::HashRelation::NoCompilerTextHash);
    assert!(cmeta.precision.emitted_byte_offsets_exact);
    assert!(cmeta.precision.compiler_positions_intact, "{:?}", cmeta.precision);
    assert_eq!(cmeta.precision.omitted_unverified_occurrences, 0);
    assert_eq!(cmeta.precision.compact_empty_key_slots, 0);
    assert!(!cmeta.precision.compact_contains_reanchored_keys);
    assert!(!cmeta.precision.compact_contains_span_keys);

    assert_eq!(graph.refs.len(), 3);

    let dep_ref_idx = compact.ref_keys.iter().position(|k| k == DEP_SYM).expect("cross-package target in compact ref_keys");
    assert_eq!(compact.ref_keys[dep_ref_idx], DEP_SYM);
    assert_eq!(graph.refs[dep_ref_idx].target_local, None);
    assert_eq!(graph.refs[dep_ref_idx].kind, RefKind::Value);

    let rdep = &cmeta.refs[dep_ref_idx];
    assert_eq!(rdep.target_compiler_key, DEP_SYM);
    assert_eq!(rdep.compact_key, DEP_SYM);
    assert_eq!(rdep.target_local_node, None);
    assert_eq!(rdep.target_package_key.as_deref(), Some("cargo:dep_crate@9.9.9"));
    assert!(rdep.target_defining_files.is_empty());
    assert_eq!(rdep.source_compiler_key.as_deref(), Some(CALLER_SYM));
    assert_eq!(rdep.source_local_node, Some(0));
    assert_eq!(graph.refs[dep_ref_idx].from_local, Some(0));
    assert!(rdep.is_call_candidate);
    assert!(plan.packages.iter().any(|p| p.key == "cargo:dep_crate@9.9.9" && p.name == "dep_crate" && p.version == "9.9.9"));

    let other_ref_idx = compact.ref_keys.iter().position(|k| k == OTHER_SYM).unwrap();
    assert_eq!(graph.refs[other_ref_idx].target_local, None);
    assert_eq!(cmeta.refs[other_ref_idx].target_defining_files, vec!["src/util/math.rs"]);
    assert_eq!(cmeta.refs[other_ref_idx].source_compiler_key.as_deref(), Some(CALLER_SYM));

    let local_ref_idx = compact.ref_keys.iter().position(|k| k == LOCAL_X_KEY).unwrap();
    assert_eq!(graph.refs[local_ref_idx].target_local, Some(1));
    assert_eq!(cmeta.refs[local_ref_idx].target_local_node, Some(1));

    assert_eq!(doc.artifact.symbols.len(), 1);
    assert_eq!(doc.artifact.symbols[0].name, "caller_entry");
    assert_eq!(doc.artifact.symbols[0].line, 1);
    assert_eq!(doc.artifact.symbols[0].col, 7);
    assert_eq!(doc.artifact.calls.len(), 2);
    assert_eq!(doc.artifact.calls[0].callee, "run_helper");
    assert_eq!(doc.artifact.calls[1].callee, "target_calc");
    assert_eq!(doc.artifact.calls[0].line, 2);
    assert_eq!(doc.artifact.calls[1].line, 3);
    assert!(doc.artifact.calls.iter().all(|c| c.caller == "caller_entry"));

    let other_doc = plan.document("src/util/math.rs").unwrap();
    assert!(other_doc.metadata.relationships.iter().any(|r| {
        r.source_compiler_key == OTHER_SYM
            && r.target_compiler_key == DEP_SYM
            && r.kind == CompilerRelationshipKind::Implementation
    }));
    assert_eq!(plan.symbol_metadata(DEP_SYM).map(|s| s.compiler_key.as_str()), Some(DEP_SYM));

    let mut doc_opts = PlanOptions::default();
    doc_opts.include_referenced_symbol_docs = true;
    let plan_with_docs = plan_index(&loaded.index, &sources, doc_opts);
    let dep_sym = plan_with_docs
        .document("src/app/main.rs")
        .unwrap()
        .metadata
        .symbol(DEP_SYM)
        .unwrap();
    assert_eq!(dep_sym.documentation, vec!["External package helper"]);
    assert!(!dep_sym.defined_in_doc);
}

#[test]
fn embedded_text_used_directly_and_when_repository_missing() {
    let loaded = load_normalized_scip(&build_cross_pkg_index(true), true);
    let sources = MapSourceProvider::new();

    let plan = plan_index(&loaded.index, &sources, PlanOptions::default());
    assert_eq!(plan.documents.len(), 2);
    assert_eq!(plan.metadata.documents_from_embedded_text, 2);
    let d = plan.document("src/app/main.rs").unwrap();
    assert_eq!(d.content.as_slice(), CALLER_TEXT.as_bytes());
    let c = &d.metadata;
    assert_eq!(c.source_origin, SourceOrigin::EmbeddedText);
    assert_eq!(c.hash_relation, indexio_compiler_ingest::HashRelation::MatchedCompilerText);
    assert!(c.precision.compiler_positions_intact);
    assert!(c.refs.iter().all(|r| r.position_basis == PositionBasis::CompilerExact));
}

#[test]
fn overloaded_and_multiple_definition_symbols_keep_distinct_keys_without_false_target_local() {
    let oa = "rust-analyzer cargo demo 0.1.0 ov/f_a().";
    let ob = "rust-analyzer cargo demo 0.1.0 ov/f_b().";
    let dt = "rust-analyzer cargo demo 0.1.0 partial/D#";

    let build_t = "fn foo() {}\nfn foo() {}\nfn dup() {}\nfn dup() {}\nfn caller_f() { foo(); dup(); }\n";
    let foo_span_0 = span_of(build_t, "foo", 0);
    let foo_span_1 = span_of(build_t, "foo", 1);
    let dup_span_0 = span_of(build_t, "dup", 0);
    let dup_span_1 = span_of(build_t, "dup", 1);
    let ref_foo = span_of(build_t, "foo", 2);
    let ref_dup = span_of(build_t, "dup", 2);

    let mk_sif = |key: &str, name: &str| SymbolInformation {
        symbol: key.to_string(),
        display_name: name.to_string(),
        kind: symbol_information::Kind::Function.into(),
        ..Default::default()
    };

    let ovr_doc = Document {
        relative_path: "src/ov.rs".to_string(),
        language: "rust".to_string(),
        text: build_t.to_string(),
        position_encoding: PositionEncoding::UTF8CodeUnitOffsetFromLineStart.into(),
        symbols: vec![
            mk_sif(oa, "foo"),
            mk_sif(ob, "foo"),
            mk_sif(dt, "dup"),
            mk_sif(CALLER_SYM, "caller_f"),
        ],
        occurrences: vec![
            Occurrence { symbol: oa.to_string(), range: foo_span_0, symbol_roles: 1, ..Default::default() },
            Occurrence { symbol: ob.to_string(), range: foo_span_1, symbol_roles: 1, ..Default::default() },
            Occurrence { symbol: dt.to_string(), range: dup_span_0.clone(), symbol_roles: 1, ..Default::default() },
            Occurrence { symbol: dt.to_string(), range: dup_span_0.clone(), symbol_roles: 1, ..Default::default() },
            Occurrence { symbol: dt.to_string(), range: dup_span_1, symbol_roles: 1, ..Default::default() },
            Occurrence { symbol: oa.to_string(), range: ref_foo, symbol_roles: 8, ..Default::default() },
            Occurrence { symbol: dt.to_string(), range: ref_dup, symbol_roles: 8, ..Default::default() },
        ],
        ..Default::default()
    };
    let real_idx = scip::types::Index { documents: vec![ovr_doc], ..Default::default() };
    let loaded = load_normalized_scip(&real_idx, false);

    let mut sources = MapSourceProvider::new();
    sources.insert("src/ov.rs", build_t.as_bytes());
    let plan = plan_index(&loaded.index, &sources, PlanOptions::default());
    assert_eq!(plan.documents.len(), 1, "{:?}", plan.diagnostics);
    let planned = &plan.documents[0];
    let graph = &planned.artifact.graph;
    let compact = planned.compiler.as_ref().unwrap();
    let cmeta = &planned.metadata;

    assert_eq!(graph.nodes.len(), 4);
    assert_eq!(compact.node_keys.len(), 4);
    assert_eq!(compact.ref_keys.len(), 2);
    assert_eq!(cmeta.refs.len(), 2);

    assert!(cmeta.symbols.iter().any(|s| s.compiler_key == oa));
    assert!(cmeta.symbols.iter().any(|s| s.compiler_key == ob));

    let dt_ref_pos = compact.ref_keys.iter().position(|k| k == dt).unwrap();
    assert_eq!(graph.refs[dt_ref_pos].target_local, None);
    assert_eq!(cmeta.refs[dt_ref_pos].target_local_node, None);
    assert_eq!(cmeta.refs[dt_ref_pos].target_compiler_key, dt);
    assert!(plan.diagnostics.iter().any(|d| d.code == indexio_compiler_ingest::codes::MULTIPLE_DEFINITIONS_SAME_FILE));

    let oa_ref_pos = compact.ref_keys.iter().position(|k| k == oa).unwrap();
    assert!(graph.refs[oa_ref_pos].target_local.is_some());
    assert_eq!(graph.refs[oa_ref_pos].name, "foo");
}

#[test]
fn exact_duplicate_refs_collapsed_and_aligned() {
    let mut idx = support::build_cross_pkg_index(false);
    let dup = idx.documents[0].occurrences[1].clone();
    idx.documents[0].occurrences.push(dup);
    let loaded = load_normalized_scip(&idx, false);
    let mut sources = MapSourceProvider::new();
    sources.insert("src/app/main.rs", CALLER_TEXT.as_bytes());
    sources.insert("src/util/math.rs", OTHER_TEXT.as_bytes());
    let plan = plan_index(&loaded.index, &sources, PlanOptions::default());
    let doc = plan.document("src/app/main.rs").unwrap();
    assert_eq!(doc.artifact.graph.refs.len(), doc.compiler.as_ref().unwrap().ref_keys.len());
    assert_eq!(doc.artifact.graph.refs.len(), doc.metadata.refs.len());
}
