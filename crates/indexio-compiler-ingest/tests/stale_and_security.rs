#![allow(clippy::field_reassign_with_default)]

mod support;

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use indexio_compiler_ingest::position::LineMap;
use indexio_compiler_ingest::{
    plan_index, plan_index_from_fs, BlobId, FsSourceProvider, HashRelation, PlanOptions,
    PositionBasis, SourceError, SourcePreference, SourceProvider, StalePositionPolicy,
};
use protobuf::MessageField;
use scip::types::{
    symbol_information, Document, Metadata, Occurrence, PositionEncoding, SymbolInformation,
};

use support::span_of;

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn new(tag: &str) -> Self {
        let id = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!(
            "indexio-compiler-ingest-{tag}-{}-{id}",
            std::process::id()
        ));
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

fn utf16_range(text: &str, byte_off: usize, byte_len: usize) -> Vec<i32> {
    let before = &text[..byte_off];
    let line = before.matches('\n').count() as i32;
    let ls = before.rfind('\n').map(|i| i + 1).unwrap_or(0);
    let u16_col = text[ls..byte_off].encode_utf16().count() as i32;
    let u16_len = text[byte_off..byte_off + byte_len].encode_utf16().count() as i32;
    vec![line, u16_col, u16_col + u16_len]
}

fn utf32_range(text: &str, byte_off: usize, byte_len: usize) -> Vec<i32> {
    let before = &text[..byte_off];
    let line = before.matches('\n').count() as i32;
    let ls = before.rfind('\n').map(|i| i + 1).unwrap_or(0);
    let cp_col = text[ls..byte_off].chars().count() as i32;
    let cp_len = text[byte_off..byte_off + byte_len].chars().count() as i32;
    vec![line, cp_col, cp_col + cp_len]
}

fn scip_with_doc(doc: Document) -> scip::types::Index {
    scip::types::Index {
        metadata: MessageField::some(Metadata {
            project_root: "file:///repo".to_string(),
            tool_info: MessageField::some(scip::types::ToolInfo {
                name: "test-indexer".to_string(),
                version: "1.0".to_string(),
                arguments: Vec::new(),
                ..Default::default()
            }),
            ..Default::default()
        }),
        documents: vec![doc],
        ..Default::default()
    }
}

fn build_stale_test_fixture() -> (indexio_scip::LoadOutput, String, String, String) {
    let old_text = "pub fn alpha_tok() {}\npub fn gone_tok() {}\npub fn caller_tok() { alpha_tok(); }\n";
    let alpha_key = "rust-analyzer cargo pkg 1.0.0 pkg/alpha_tok().";
    let gone_key = "rust-analyzer cargo pkg 1.0.0 pkg/gone_tok().";
    let caller_key = "rust-analyzer cargo pkg 1.0.0 pkg/caller_tok().";

    let mk_si = |k: &str, name: &str| SymbolInformation {
        symbol: k.to_string(),
        display_name: name.to_string(),
        kind: symbol_information::Kind::Function.into(),
        ..Default::default()
    };

    let doc = Document {
        relative_path: "src/stale.rs".to_string(),
        language: "rust".to_string(),
        text: old_text.to_string(),
        position_encoding: PositionEncoding::UTF8CodeUnitOffsetFromLineStart.into(),
        symbols: vec![
            mk_si(alpha_key, "alpha_tok"),
            mk_si(gone_key, "gone_tok"),
            mk_si(caller_key, "caller_tok"),
        ],
        occurrences: vec![
            Occurrence { symbol: alpha_key.to_string(), range: span_of(old_text, "alpha_tok", 0), symbol_roles: 1, ..Default::default() },
            Occurrence { symbol: gone_key.to_string(), range: span_of(old_text, "gone_tok", 0), symbol_roles: 1, ..Default::default() },
            Occurrence { symbol: caller_key.to_string(), range: span_of(old_text, "caller_tok", 0), symbol_roles: 1, ..Default::default() },
            Occurrence { symbol: alpha_key.to_string(), range: span_of(old_text, "alpha_tok", 1), symbol_roles: 8, ..Default::default() },
        ],
        ..Default::default()
    };
    let loaded = support::load_normalized_scip(&scip_with_doc(doc), true);
    let new_text = "// line 0\n// line 1\n// line 2\n// line 3\n// line 4\npub fn alpha_tok() { body_changed(); }\nfn caller_tok() { alpha_tok(); }\n".to_string();
    (loaded, old_text.to_string(), new_text, alpha_key.to_string())
}

#[test]
fn default_drop_unverified_policy_omits_stale_positions_and_keeps_only_exact_compact_keys() {
    assert_eq!(PlanOptions::default().stale_position_policy, StalePositionPolicy::DropUnverified);
    let (loaded, _old, new_text, _alpha_key) = build_stale_test_fixture();
    let mut sources = indexio_compiler_ingest::MapSourceProvider::new();
    sources.insert("src/stale.rs", new_text.as_bytes());

    let plan = plan_index(&loaded.index, &sources, PlanOptions::default());
    let d = &plan.documents[0];
    let cmeta = &d.metadata;
    let compact = d.compiler.as_ref().unwrap();

    assert_eq!(cmeta.hash_relation, HashRelation::MismatchWithCompilerText);
    assert_eq!(cmeta.precision.reanchored_occurrences, 0);
    assert!(cmeta.precision.omitted_unverified_occurrences > 0);
    assert!(!cmeta.precision.compiler_positions_intact);
    assert_eq!(compact.node_keys.len(), d.artifact.graph.nodes.len());
    assert_eq!(compact.ref_keys.len(), d.artifact.graph.refs.len());
    // Default exact import: every non-empty compact key belongs to a CompilerExact position.
    assert!(!cmeta.precision.compact_contains_reanchored_keys);
    assert!(!cmeta.precision.compact_contains_span_keys);
    for (i, k) in compact.node_keys.iter().enumerate() {
        if !k.is_empty() {
            assert_eq!(cmeta.nodes[i].position_basis, PositionBasis::CompilerExact);
        }
    }
    assert!(plan.diagnostics.iter().any(|c| c.code == indexio_compiler_ingest::codes::SOURCE_HASH_MISMATCH));
}

#[test]
fn reanchor_reporting_mode_keeps_rich_keys_but_excludes_reanchored_keys_from_compact_by_default() {
    let (loaded, _old, new_text, alpha_key) = build_stale_test_fixture();
    let mut sources = indexio_compiler_ingest::MapSourceProvider::new();
    sources.insert("src/stale.rs", new_text.as_bytes());

    let mut opts = PlanOptions::default();
    opts.stale_position_policy = StalePositionPolicy::ReanchorByToken;
    let plan = plan_index(&loaded.index, &sources, opts);
    let d = &plan.documents[0];
    assert_eq!(d.content.as_slice(), new_text.as_bytes());
    assert_eq!(d.meta.blob, BlobId::from_content(new_text.as_bytes()));

    let cmeta = &d.metadata;
    let compact = d.compiler.as_ref().unwrap();
    assert!(cmeta.precision.reanchored_occurrences >= 2);
    assert!(!cmeta.precision.compiler_positions_intact);
    assert!(cmeta.precision.omitted_unverified_occurrences >= 1, "gone_tok omitted");

    // Rich graph nodes/refs still have exact byte spans of tokens on content.
    let lm = LineMap::new(&d.content);
    for (i, n) in d.artifact.graph.nodes.iter().enumerate() {
        assert_eq!(&d.content[n.start_byte as usize..n.end_byte as usize], n.name.as_bytes());
        // Compact key suppressed ("") for TokenReanchored positions by default CompactKeyPolicy.
        if cmeta.nodes[i].position_basis == PositionBasis::TokenReanchored {
            assert_eq!(compact.node_keys[i], "");
        }
        assert_eq!(cmeta.nodes[i].compact_key, compact.node_keys[i]);
    }
    for cr in &cmeta.refs {
        let gr = &d.artifact.graph.refs[cr.ref_local as usize];
        let (ls, _) = lm.line_span_bytes(gr.line - 1).unwrap();
        let start = ls + gr.col;
        let end = ls + gr.end_col;
        let sym = cmeta.symbol(&cr.target_compiler_key).unwrap();
        assert_eq!(&d.content[start as usize..end as usize], sym.display_name.as_bytes());
        if cr.position_basis == PositionBasis::TokenReanchored {
            assert_eq!(cr.compact_key, "");
            assert_eq!(compact.ref_keys[cr.ref_local as usize], "");
        }
    }
    assert!(!cmeta.precision.compact_contains_reanchored_keys);
    assert!(cmeta.precision.compact_empty_key_slots > 0);

    // Explicit opt-in compact policy puts reanchored keys into compact arrays AND flags it.
    let mut opt_opts = PlanOptions::default();
    opt_opts.stale_position_policy = StalePositionPolicy::ReanchorByToken;
    opt_opts.compact_keys.include_token_reanchored_keys = true;
    let opt_plan = plan_index(&loaded.index, &sources, opt_opts);
    let opt_doc = &opt_plan.documents[0];
    let opt_compact = opt_doc.compiler.as_ref().unwrap();
    assert!(opt_doc.metadata.precision.compact_contains_reanchored_keys);
    assert!(opt_compact.node_keys.iter().any(|k| k.as_str() == alpha_key) || opt_compact.ref_keys.iter().any(|k| k.as_str() == alpha_key));

    // `gone_tok` never appears anywhere persisted or in graph.
    assert!(cmeta.nodes.iter().all(|n| n.compiler_key != "rust-analyzer cargo pkg 1.0.0 pkg/gone_tok()."));
    assert!(compact.node_keys.iter().all(|k| k != "rust-analyzer cargo pkg 1.0.0 pkg/gone_tok()."));
    assert!(plan.diagnostics.iter().any(|c| c.code == indexio_compiler_ingest::codes::SOURCE_STALE_REANCHORED));

    let mut strict_opts = PlanOptions::default();
    strict_opts.stale_position_policy = StalePositionPolicy::DropUnverified;
    let strict_plan = plan_index(&loaded.index, &sources, strict_opts);
    let sc = &strict_plan.documents[0].metadata;
    assert_eq!(sc.precision.reanchored_occurrences, 0);
    assert!(sc.precision.omitted_unverified_occurrences >= 1);
}

#[test]
fn ambiguous_token_reanchor_is_omitted_never_guessed() {
    let token = "ambig_tok";
    let new_text = "ambig_tok   ambig_tok\n";
    let sym_key = "rust-analyzer cargo pkg 1.0.0 pkg/ambig_tok().";

    let orig_range = vec![0, 6, 6 + token.len() as i32];
    let doc = Document {
        relative_path: "src/amb.rs".to_string(),
        language: "rust".to_string(),
        text: String::new(),
        position_encoding: PositionEncoding::UTF8CodeUnitOffsetFromLineStart.into(),
        symbols: vec![SymbolInformation {
            symbol: sym_key.to_string(),
            display_name: token.to_string(),
            kind: symbol_information::Kind::Function.into(),
            ..Default::default()
        }],
        occurrences: vec![Occurrence {
            symbol: sym_key.to_string(),
            range: orig_range,
            symbol_roles: 1,
            ..Default::default()
        }],
        ..Default::default()
    };
    let loaded = support::load_normalized_scip(&scip_with_doc(doc), false);
    let mut sources = indexio_compiler_ingest::MapSourceProvider::new();
    sources.insert("src/amb.rs", new_text.as_bytes());

    let mut opts = PlanOptions::default();
    opts.stale_position_policy = StalePositionPolicy::ReanchorByToken;
    let plan = plan_index(&loaded.index, &sources, opts);
    let d = &plan.documents[0];
    let cmeta = &d.metadata;
    assert_eq!(d.artifact.graph.nodes.len(), 0, "equidistant candidates must not be guessed");
    assert_eq!(cmeta.nodes.len(), 0);
    assert!(cmeta.precision.omitted_unverified_occurrences >= 1);
    assert!(cmeta.precision.ambiguous_reanchor_omitted >= 1);
    assert!(!cmeta.precision.compiler_positions_intact);
    assert!(plan.diagnostics.iter().any(|c| c.code == indexio_compiler_ingest::codes::SOURCE_AMBIGUOUS_REANCHOR_DROPPED));
}

#[test]
fn utf16_and_utf32_external_source_positions_converted_to_exact_bytes() {
    let text = "let prefix = \"🚀\"; let target_name = 99;\n";
    let target_off = text.rfind("target_name").unwrap();

    for (enc, coords) in [
        (PositionEncoding::UTF16CodeUnitOffsetFromLineStart, utf16_range(text, target_off, 11)),
        (PositionEncoding::UTF32CodeUnitOffsetFromLineStart, utf32_range(text, target_off, 11)),
    ] {
        let sym = "rust-analyzer cargo u 1.0.0 u/target_name#";
        let absent_sym = "rust-analyzer cargo u 1.0.0 u/absent_name#";
        let doc = Document {
            relative_path: "src/enc.rs".to_string(),
            language: "rust".to_string(),
            text: String::new(),
            position_encoding: enc.into(),
            symbols: vec![
                SymbolInformation {
                    symbol: sym.to_string(),
                    display_name: "target_name".to_string(),
                    kind: symbol_information::Kind::Variable.into(),
                    ..Default::default()
                },
                SymbolInformation {
                    symbol: absent_sym.to_string(),
                    display_name: "absent_token_name".to_string(),
                    kind: symbol_information::Kind::Function.into(),
                    ..Default::default()
                },
            ],
            occurrences: vec![
                Occurrence { symbol: sym.to_string(), range: coords.clone(), symbol_roles: 1, ..Default::default() },
                Occurrence { symbol: absent_sym.to_string(), range: vec![99, 0, 1], symbol_roles: 8, ..Default::default() },
            ],
            ..Default::default()
        };
        let loaded = support::load_normalized_scip(&scip_with_doc(doc), false);
        let mut sources = indexio_compiler_ingest::MapSourceProvider::new();
        sources.insert("src/enc.rs", text.as_bytes());
        let plan = plan_index(&loaded.index, &sources, PlanOptions::default());
        let d = &plan.documents[0];
        let cmeta = &d.metadata;
        assert_eq!(d.artifact.graph.nodes.len(), 1, "{:?}", plan.diagnostics);
        let node = &d.artifact.graph.nodes[0];
        assert_eq!(&text.as_bytes()[node.start_byte as usize..node.end_byte as usize], b"target_name");
        assert_eq!(node.col, target_off as u32);
        assert_ne!(node.col, coords[1] as u32);
        assert_eq!(node.start_line, 1);
        assert!(cmeta.refs.is_empty());
        assert_eq!(d.compiler.as_ref().unwrap().node_keys.len(), 1);
        assert_eq!(d.compiler.as_ref().unwrap().node_keys[0], sym);
        assert!(cmeta.precision.omitted_unverified_occurrences >= 1);
        assert!(!cmeta.precision.compiler_positions_intact);
        assert!(cmeta.precision.emitted_byte_offsets_exact);
        assert!(plan.diagnostics.iter().any(|c| c.code == indexio_compiler_ingest::codes::SOURCE_RANGE_OUT_OF_BOUNDS));
    }
}

#[test]
fn secure_repo_paths_reject_traversal_and_secrets_and_normalize_dots() {
    let cases: [(&str, Option<&str>, Option<&str>); 5] = [
        ("src/../../escape.rs", None, Some("src/escape.rs")),
        ("src/./sub/../lib.rs", None, Some("src/lib.rs")),
        ("/abs/outside.rs", None, None),
        (".env", None, Some(".env")),
        ("/repo/src/inside.rs", None, Some("src/inside.rs")),
    ];

    let mut sources = indexio_compiler_ingest::MapSourceProvider::new();
    for (_, _, provider_key) in &cases {
        if let Some(pk) = provider_key {
            sources.insert(pk, "pub fn safe_name() {}\n");
        }
    }

    let docs: Vec<Document> = cases
        .iter()
        .enumerate()
        .map(|(i, (path, _uri, _))| {
            let symbol = format!("rust-analyzer cargo p 1.0.0 p/case_{i}().");
            Document {
                relative_path: path.to_string(),
                language: "rust".to_string(),
                text: String::new(),
                position_encoding: PositionEncoding::UTF8CodeUnitOffsetFromLineStart.into(),
                symbols: vec![SymbolInformation {
                    symbol: symbol.clone(),
                    display_name: "safe_name".to_string(),
                    kind: symbol_information::Kind::Function.into(),
                    ..Default::default()
                }],
                occurrences: vec![Occurrence {
                    symbol,
                    range: vec![0, 7, 16],
                    symbol_roles: 1,
                    ..Default::default()
                }],
                ..Default::default()
            }
        })
        .collect();
    let full_proto = scip::types::Index { documents: docs, ..Default::default() };
    let loaded = support::load_normalized_scip(&full_proto, false);

    let mut opts = PlanOptions::default();
    opts.repo_root = Some(PathBuf::from("/repo"));
    let plan = plan_index(&loaded.index, &sources, opts);

    assert!(plan.document("src/lib.rs").is_some(), "dot-normalized path loaded: {:?}", plan.diagnostics);
    assert!(plan.documents.iter().all(|d| !d.meta.path.contains("..") && !d.meta.path.starts_with('/')));
    assert!(plan.documents.iter().all(|d| d.meta.path != ".env"));
    assert!(plan.document("src/inside.rs").is_some());
    assert!(plan.diagnostics.iter().any(|c| c.code == indexio_compiler_ingest::codes::PATH_INVALID));
    assert!(plan.diagnostics.iter().any(|c| c.code == indexio_compiler_ingest::codes::SECRET_PATH_SKIPPED));
}

#[test]
fn fs_source_provider_and_plan_from_fs_secure_reads_and_limits() {
    let root_guard = TempDirGuard::new("fsroot");
    let root = root_guard.path().to_path_buf();
    std::fs::create_dir_all(root.join("src")).unwrap();
    std::fs::write(root.join("src/real.rs"), b"pub fn safe_name() {}\n").unwrap();
    std::fs::write(root.join("big.rs"), vec![b'a'; 5000]).unwrap();

    let outside_guard = TempDirGuard::new("outside");
    std::fs::write(outside_guard.path().join("outside.rs"), b"pub fn outside() {}\n").unwrap();

    let provider = FsSourceProvider::new(&root, 1024);
    assert_eq!(provider.read_source("src/real.rs").unwrap().unwrap(), b"pub fn safe_name() {}\n");
    assert_eq!(provider.read_source("missing.rs").unwrap(), None);
    assert!(matches!(provider.read_source("../outside.rs"), Err(SourceError::UnsafePath { .. })));
    assert!(matches!(provider.read_source("big.rs"), Err(SourceError::TooLarge { .. })));

    #[cfg(unix)]
    {
        let link = root.join("link.rs");
        std::os::unix::fs::symlink(outside_guard.path().join("outside.rs"), &link).unwrap();
        assert!(matches!(provider.read_source("link.rs"), Err(SourceError::OutsideRoot { .. })));
    }
    #[cfg(windows)]
    {
        let link = root.join("link.rs");
        if std::os::windows::fs::symlink_file(outside_guard.path().join("outside.rs"), &link).is_ok() {
            assert!(matches!(provider.read_source("link.rs"), Err(SourceError::OutsideRoot { .. })));
        }
    }

    let p2 = scip_with_doc(Document {
        relative_path: "src/inside.rs".to_string(),
        language: "rust".to_string(),
        text: "pub fn safe_name() {}\n".to_string(),
        position_encoding: PositionEncoding::UTF8CodeUnitOffsetFromLineStart.into(),
        symbols: vec![SymbolInformation {
            symbol: "rust-analyzer cargo p 1.0.0 p/safe_name().".to_string(),
            display_name: "safe_name".to_string(),
            kind: symbol_information::Kind::Function.into(),
            ..Default::default()
        }],
        occurrences: vec![Occurrence {
            symbol: "rust-analyzer cargo p 1.0.0 p/safe_name().".to_string(),
            range: vec![0, 7, 16],
            symbol_roles: 1,
            ..Default::default()
        }],
        ..Default::default()
    });
    let loaded2 = support::load_normalized_scip(&p2, true);
    let new_fs_bytes = b"// shifted\npub fn safe_name() {}\n".to_vec();
    std::fs::write(root.join("src/inside.rs"), &new_fs_bytes).unwrap();

    let mut opts = PlanOptions::default();
    opts.max_source_bytes = 1024;
    let plan = plan_index_from_fs(&loaded2.index, &root, opts);
    assert_eq!(plan.documents.len(), 1, "{:?}", plan.diagnostics);
    let d = &plan.documents[0];
    assert_eq!(d.content, new_fs_bytes);
    assert_eq!(d.metadata.hash_relation, HashRelation::MismatchWithCompilerText);
    assert!(plan.diagnostics.iter().any(|c| c.code == indexio_compiler_ingest::codes::SOURCE_HASH_MISMATCH));
}

#[test]
fn malformed_non_utf8_oversized_binary_sources_handled_without_panic_or_false_precision() {
    let sym = "rust-analyzer cargo p 1.0.0 p/safe_name().";
    let doc = Document {
        relative_path: "src/s.rs".to_string(),
        language: "rust".to_string(),
        text: String::new(),
        position_encoding: PositionEncoding::UTF16CodeUnitOffsetFromLineStart.into(),
        symbols: vec![SymbolInformation {
            symbol: sym.to_string(),
            display_name: "safe_name".to_string(),
            kind: symbol_information::Kind::Function.into(),
            ..Default::default()
        }],
        occurrences: vec![Occurrence {
            symbol: sym.to_string(),
            range: vec![0, 7, 16],
            symbol_roles: 1,
            ..Default::default()
        }],
        ..Default::default()
    };
    let loaded = support::load_normalized_scip(&scip_with_doc(doc), false);

    let bad_utf8: Vec<u8> = vec![b'l', b'e', b't', b' ', 0xff, 0xfe, 0x80, b' ', b'x'];
    let p1 = plan_index(&loaded.index, &|_p: &str| Ok(Some(bad_utf8.clone())) as Result<_, SourceError>, PlanOptions {
        source_preference: SourcePreference::RepositoryOnly,
        ..Default::default()
    });
    assert_eq!(p1.documents.len(), 1);
    let c1 = &p1.documents[0].metadata;
    assert_eq!(p1.documents[0].artifact.graph.nodes.len(), 0);
    assert!(!c1.precision.compiler_positions_intact);
    assert!(c1.precision.emitted_byte_offsets_exact);
    assert!(p1.diagnostics.iter().any(|d| d.code == indexio_compiler_ingest::codes::SOURCE_POSITION_CONVERSION_FAILED));

    let bin_bytes = b"abc\0def".to_vec();
    let p2 = plan_index(&loaded.index, &|_p: &str| Ok(Some(bin_bytes.clone())) as Result<_, SourceError>, PlanOptions {
        source_preference: SourcePreference::RepositoryOnly,
        ..Default::default()
    });
    assert_eq!(p2.documents.len(), 0);
    assert!(p2.diagnostics.iter().any(|d| d.code == indexio_compiler_ingest::codes::SOURCE_BINARY_SKIPPED));

    let mut loaded_emb = loaded.clone();
    loaded_emb.index.files[0].text = Some("pub fn safe_name() {}\n".to_string());
    loaded_emb.index.files[0].blob_id = Some(BlobId::from_content(b"pub fn safe_name() {}\n").hex());
    let huge = vec![b'x'; 10_000];
    let mut opts = PlanOptions::default();
    opts.max_source_bytes = 1024;
    opts.source_preference = SourcePreference::RepositoryThenEmbedded;
    let p3 = plan_index(&loaded_emb.index, &|_p: &str| Ok(Some(huge.clone())) as Result<_, SourceError>, opts);
    assert_eq!(p3.documents.len(), 1);
    assert_eq!(p3.documents[0].metadata.source_origin, indexio_compiler_ingest::SourceOrigin::EmbeddedText);
    assert!(p3.diagnostics.iter().any(|d| d.code == indexio_compiler_ingest::codes::SOURCE_TOO_LARGE));

    let p4 = plan_index(&loaded.index, &indexio_compiler_ingest::MapSourceProvider::new(), PlanOptions::default());
    assert_eq!(p4.documents.len(), 0);
    assert_eq!(p4.metadata.documents_skipped, 1);
    assert!(p4.diagnostics.iter().any(|d| d.code == indexio_compiler_ingest::codes::SOURCE_MISSING));
}
