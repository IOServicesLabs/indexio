mod support;

use std::io::{Cursor, Read};

use indexio_scip::diagnostic::codes;
use indexio_scip::model::{ColumnUnit, IndexFormat, SymbolKind};
use indexio_scip::projection::{IndexioRefKind, IndexioSymbolKind};
use indexio_scip::{
    read_auto_bytes, read_auto_reader, read_scip_bytes, read_scip_reader, LoadError, ReadOptions,
};
use protobuf::Message;
use scip::types::{
    occurrence, symbol_information, Document, Occurrence, PositionEncoding, SingleLineRange,
};

use support::{
    encode_document_field, encode_message, encode_top_level_field, symbol_info, BAR_SYM,
    FOO_SYM, FWD_SYM, LIB_TEXT, SERDE_SYM, TRAIT_SYM, U32_SYM,
};

const FIXTURE_SCIP: &[u8] = include_bytes!("fixtures/sample.scip");

fn has_code(out: &indexio_scip::LoadOutput, code: &str) -> bool {
    out.diagnostics.iter().any(|d| d.code == code)
}

#[test]
fn fixture_is_real_protobuf_and_parses_with_official_scip_types() {
    assert!(!FIXTURE_SCIP.starts_with(b"{"));
    assert_eq!(FIXTURE_SCIP[0], 0x0a, "top-level field 1 (Metadata) tag 0x0a");
    assert!(serde_json::from_slice::<serde_json::Value>(FIXTURE_SCIP).is_err());

    // Independent standard protobuf parser from the official `scip` crate parses it.
    let parsed: scip::types::Index = Message::parse_from_bytes(FIXTURE_SCIP).expect("protobuf parse");
    assert_eq!(parsed.documents.len(), 2);
    assert_eq!(parsed.metadata.project_root, "file:///repo/proj");
    assert_eq!(parsed.external_symbols.len(), 1);

    let out = read_scip_bytes(FIXTURE_SCIP, &ReadOptions::default()).unwrap();
    assert_eq!(out.index.metadata.format, Some(IndexFormat::Scip));
    assert_eq!(out.index.files.len(), 2);
    assert_eq!(out.index.stats.documents_seen, 2);
    assert_eq!(out.index.stats.documents_ingested, 2);
    assert!(!out.index.truncated);
}

#[test]
fn normalizes_symbols_packages_docs_ranges_and_relationships() {
    let out = read_scip_bytes(FIXTURE_SCIP, &ReadOptions::default()).unwrap();
    let idx = &out.index;
    assert_eq!(out.diagnostics.iter().filter(|d| d.code == codes::SCIP_INVALID_RANGE).count(), 0);

    assert_eq!(idx.metadata.project_root.as_deref(), Some("file:///repo/proj"));
    assert_eq!(idx.metadata.text_document_encoding.as_deref(), Some("UTF8"));
    let tool = idx.metadata.tool.as_ref().unwrap();
    assert_eq!(tool.name, "rust-analyzer");
    assert_eq!(tool.version.as_deref(), Some("0.4.999"));

    let paths: Vec<&str> = idx.files.iter().map(|f| f.path.as_str()).collect();
    assert_eq!(paths, vec!["src/lib.rs", "src/other.rs"]);

    let lib = idx.file("src/lib.rs").unwrap();
    assert_eq!(lib.language, "rust");
    assert_eq!(lib.skipped_syntax_only_occurrences, 1);
    assert!(lib.text.is_none(), "text dropped by default");
    let hash = blake3::hash(LIB_TEXT.as_bytes());
    let expected_blob = hash.as_bytes()[..16]
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect::<String>();
    assert_eq!(lib.blob_id.as_deref(), Some(expected_blob.as_str()));

    let foo = idx.symbol(FOO_SYM).expect("Foo symbol");
    assert_eq!(foo.raw_symbol, FOO_SYM);
    assert_eq!(foo.display_name, "Foo");
    assert_eq!(foo.kind, SymbolKind::Struct);
    assert_eq!(foo.raw_kind.as_deref(), Some("Struct"));
    assert_eq!(foo.documentation, vec!["A demo struct.", "Second paragraph."]);
    assert_eq!(foo.signature.as_deref(), Some("pub struct Foo"));
    assert_eq!(foo.signature_language.as_deref(), Some("rust"));
    assert!(!foo.external);
    let pkg_key = foo.package_key.as_ref().unwrap();
    let pkg = idx.package(pkg_key).unwrap();
    assert_eq!((pkg.manager.as_str(), pkg.name.as_str(), pkg.version.as_str()), ("cargo", "demo", "0.1.0"));
    let scip = foo.scip_symbol.as_ref().unwrap();
    assert_eq!(scip.scheme, "rust-analyzer");
    assert_eq!(scip.descriptors.len(), 2);
    assert_eq!(scip.descriptors[0].name, "demo");
    assert_eq!(scip.descriptors[1].name, "Foo");
    assert_eq!(foo.definitions.len(), 1);
    assert_eq!(foo.definitions[0].range.start_col, 11);
    assert_eq!(foo.definitions[0].range.end_col, 14);
    assert_eq!(foo.definitions[0].range.start_byte, Some(11));
    assert_eq!(foo.definitions[0].range.column_unit, ColumnUnit::Utf8Byte);

    // SCIP direction: Dog/Foo relates to interface with is_implementation.
    let impls_of_trait = idx.implementations_of(TRAIT_SYM);
    assert_eq!(impls_of_trait.len(), 1);
    assert_eq!(impls_of_trait[0].key, FOO_SYM);
    let ifaces_of_foo = idx.implemented_interfaces_of(FOO_SYM);
    assert_eq!(ifaces_of_foo.len(), 1);
    assert_eq!(ifaces_of_foo[0].key, TRAIT_SYM);
    assert!(idx.symbol(TRAIT_SYM).unwrap().external);

    let bar = idx.symbol(BAR_SYM).unwrap();
    assert_eq!(bar.signature_references.len(), 1);
    assert_eq!(bar.signature_references[0].symbol_key, U32_SYM);
    assert_eq!(bar.signature_references[0].range.start_col, 14);
    assert_eq!(bar.signature_references[0].range.end_col, 17);
    assert_eq!(bar.signature_references[0].range.start_byte, Some(14));

    let bar_refs = idx.references_of(BAR_SYM);
    assert_eq!(bar_refs.len(), 1);
    assert_eq!(bar_refs[0].0.path, "src/lib.rs");
    assert_eq!(bar_refs[0].1.range.start_line_1based(), 2);
    assert_eq!(bar_refs[0].1.override_documentation, vec!["Monomorphized doc"]);
    assert!(bar.definitions[0].full_range.is_some());

    // External symbol metadata and occurrence-level references.
    let serde_sym = idx.symbol(SERDE_SYM).unwrap();
    assert!(serde_sym.external);
    assert_eq!(serde_sym.documentation, vec!["External serde method docs"]);
    assert_eq!(serde_sym.package_key.as_deref(), Some("cargo:serde@1.0.210"));
    assert_eq!(idx.references_of(SERDE_SYM).len(), 1);

    let fwd = idx.symbol(FWD_SYM).unwrap();
    assert_eq!(fwd.declarations.len(), 1);
    assert!(idx.files[1]
        .occurrences
        .iter()
        .any(|o| o.roles.is_forward_definition && o.roles.is_declaration && !o.roles.is_definition));
}

#[test]
fn local_symbols_scoped_per_document_with_enclosing_links() {
    let out = read_scip_bytes(FIXTURE_SCIP, &ReadOptions::default()).unwrap();
    let l1 = out.index.symbol("local:src/lib.rs:1").expect("local 1 in lib.rs");
    let l2 = out.index.symbol("local:src/other.rs:1").expect("local 1 in other.rs");
    assert_ne!(l1.key, l2.key);
    assert_eq!(l1.raw_symbol, "local 1");
    assert_eq!(l2.raw_symbol, "local 1");
    assert_eq!(l1.enclosing_symbol.as_deref(), Some(BAR_SYM));
    assert_eq!(l1.display_name, "x");
    assert_eq!(l1.kind, SymbolKind::Parameter);
    assert_eq!(l2.display_name, "q");
    assert_eq!(l1.definitions[0].path, "src/lib.rs");
    assert_eq!(l2.definitions[0].path, "src/other.rs");
}

#[test]
fn retain_source_text_option_and_reader_and_auto_detection() {
    let opts = ReadOptions {
        retain_source_text: true,
        ..Default::default()
    };
    let via_reader = read_scip_reader(Cursor::new(FIXTURE_SCIP), &opts).unwrap();
    assert_eq!(via_reader.index.file("src/lib.rs").unwrap().text.as_deref(), Some(LIB_TEXT));

    let auto_bytes = read_auto_bytes(FIXTURE_SCIP, &opts).unwrap();
    assert_eq!(auto_bytes.index, via_reader.index);
    let auto_reader = read_auto_reader(Cursor::new(FIXTURE_SCIP), &opts).unwrap();
    assert_eq!(auto_reader.index, via_reader.index);
}

#[test]
fn typed_range_takes_precedence_over_packed_range() {
    let mut doc = Document {
        relative_path: "src/t.rs".to_string(),
        language: "rust".to_string(),
        text: "let abc = 1;\n".to_string(),
        position_encoding: PositionEncoding::UTF8CodeUnitOffsetFromLineStart.into(),
        ..Default::default()
    };
    let o = Occurrence {
        symbol: FOO_SYM.to_string(),
        range: vec![99, 0, 1], // wrong packed range must be ignored
        symbol_roles: 0x1,
        typed_range: Some(occurrence::Typed_range::SingleLineRange(SingleLineRange {
            line: 0,
            start_character: 4,
            end_character: 7,
            special_fields: protobuf::SpecialFields::default(),
        })),
        ..Default::default()
    };
    doc.occurrences.push(o);
    doc.occurrences.push(Occurrence {
        symbol: FOO_SYM.to_string(),
        range: vec![99, 0, 1],
        symbol_roles: 0x8,
        typed_range: Some(occurrence::Typed_range::MultiLineRange(scip::types::MultiLineRange {
            start_line: 0,
            start_character: 4,
            end_line: 0,
            end_character: 7,
            special_fields: protobuf::SpecialFields::default(),
        })),
        ..Default::default()
    });
    let idx = scip::types::Index {
        documents: vec![doc],
        ..Default::default()
    };
    let out = read_scip_bytes(&encode_message(&idx), &ReadOptions::default()).unwrap();
    assert!(!has_code(&out, codes::SCIP_INVALID_RANGE));
    let f = out.index.file("src/t.rs").unwrap();
    assert_eq!(f.occurrences.len(), 2);
    assert!(f.occurrences.iter().all(|o| o.range.start_col == 4 && o.range.end_col == 7));
}

fn utf16_coords_for(text: &str, byte_off: usize, byte_len: usize) -> Vec<i32> {
    let before = &text[..byte_off];
    let line = before.matches('\n').count() as i32;
    let ls = before.rfind('\n').map(|i| i + 1).unwrap_or(0);
    let u16_col = text[ls..byte_off].encode_utf16().count() as i32;
    let u16_len = text[byte_off..byte_off + byte_len].encode_utf16().count() as i32;
    vec![line, u16_col, u16_col + u16_len]
}

#[test]
fn utf16_positions_converted_to_utf8_byte_columns_and_offsets() {
    let text = "let emoji = \"🚀\"; let target = 42;\n";
    let byte_off = text.rfind("target").unwrap();
    let raw_u16_range = utf16_coords_for(text, byte_off, 6);
    let raw_u16_col = raw_u16_range[1] as u32;
    let byte_col = byte_off as u32; // single line starting at byte 0
    assert_ne!(raw_u16_col, byte_col, "test must exercise non-identity UTF-16 -> UTF-8 conversion");

    let emoji_u16_range = utf16_coords_for(text, text.find("🚀").unwrap(), 4);
    let mid_range = vec![emoji_u16_range[0], emoji_u16_range[1] + 1, emoji_u16_range[1] + 2];

    let doc = Document {
        relative_path: "src/u16.rs".to_string(),
        language: "rust".to_string(),
        text: text.to_string(),
        position_encoding: PositionEncoding::UTF16CodeUnitOffsetFromLineStart.into(),
        occurrences: vec![
            Occurrence { symbol: FOO_SYM.to_string(), range: raw_u16_range, symbol_roles: 0x1, ..Default::default() },
            Occurrence {
                symbol: BAR_SYM.to_string(),
                range: mid_range,
                symbol_roles: 0x1,
                ..Default::default()
            },
        ],
        ..Default::default()
    };

    let out = read_scip_bytes(&encode_message(&scip::types::Index { documents: vec![doc], ..Default::default() }), &ReadOptions::default()).unwrap();
    assert!(has_code(&out, codes::SCIP_POSITION_MID_CODEPOINT));
    let f = out.index.file("src/u16.rs").unwrap();
    assert_eq!(f.occurrences.len(), 1, "mid-surrogate occurrence skipped, valid one kept");
    assert_eq!(f.occurrences[0].range.start_col, byte_col);
    assert_eq!(f.occurrences[0].range.end_col, byte_col + 6);
    assert_eq!(f.occurrences[0].range.start_byte, Some(byte_off as u32));
    assert_eq!(f.occurrences[0].range.end_byte, Some((byte_off + 6) as u32));
    assert_eq!(f.occurrences[0].range.column_unit, ColumnUnit::Utf8Byte);
}

#[test]
fn malformed_records_produce_specific_diagnostics_without_losing_valid_data() {
    let mut doc = Document {
        relative_path: "../bad/../src/ok.rs".to_string(),
        language: "rust".to_string(),
        text: "fn ok() {}\n".to_string(),
        position_encoding: PositionEncoding::UTF8CodeUnitOffsetFromLineStart.into(),
        ..Default::default()
    };
    doc.occurrences = vec![
        Occurrence { symbol: FOO_SYM.to_string(), range: vec![0, 3, 0, 6, 9], symbol_roles: 0x1, ..Default::default() }, // len 5
        Occurrence { symbol: FOO_SYM.to_string(), range: vec![0, -1, 0, 2], symbol_roles: 0x1, ..Default::default() }, // negative
        Occurrence { symbol: FOO_SYM.to_string(), range: vec![0, 9, 0, 3], symbol_roles: 0x1, ..Default::default() }, // inverted
        Occurrence { symbol: FOO_SYM.to_string(), range: vec![0, 3, 6], symbol_roles: 0x1 | 0x100, ..Default::default() }, // unknown role bit, valid range
        Occurrence { symbol: "local ".to_string(), range: vec![0, 3, 5], symbol_roles: 0x1, ..Default::default() }, // malformed local symbol
        Occurrence { symbol: "not-a-valid-scip-symbol".to_string(), range: vec![0, 3, 5], symbol_roles: 0x8, ..Default::default() }, // malformed global
    ];
    doc.symbols = vec![
        symbol_info("", symbol_information::Kind::Struct, "empty"),
        {
            let mut si = symbol_info(FOO_SYM, symbol_information::Kind::Class, "FooCls");
            si.relationships.push(scip::types::Relationship { symbol: TRAIT_SYM.to_string(), is_reference: false, is_implementation: false, is_type_definition: false, is_definition: false, special_fields: protobuf::SpecialFields::default() });
            si
        },
    ];
    let bytes = encode_message(&scip::types::Index { documents: vec![doc], ..Default::default() });
    let out = read_scip_bytes(&bytes, &ReadOptions::default()).unwrap();

    assert!(has_code(&out, codes::SCIP_INVALID_PATH));
    assert!(has_code(&out, codes::SCIP_INVALID_RANGE));
    assert!(has_code(&out, codes::SCIP_UNKNOWN_ROLE_BITS));
    assert!(has_code(&out, codes::SCIP_MALFORMED_SYMBOL));
    assert!(has_code(&out, codes::SCIP_EMPTY_SYMBOL));
    assert!(has_code(&out, codes::SCIP_INVALID_RELATIONSHIP));

    let f = out.index.file("../bad/../src/ok.rs").unwrap();
    assert!(f.occurrences.iter().any(|o| o.symbol_key == FOO_SYM && o.range.end_col == 6));
    // Malformed symbols still preserved with explicit fallback keys.
    assert!(out.index.symbol("unparsed-local:../bad/../src/ok.rs:local ").is_some());
    assert!(out.index.symbol("unparsed-scip:not-a-valid-scip-symbol").is_some());
    let foo = out.index.symbol(FOO_SYM).unwrap();
    assert_eq!(foo.kind, SymbolKind::Class);
    assert!(foo.relationships.iter().any(|r| r.target == TRAIT_SYM));
}

#[test]
fn corrupt_document_submessage_is_isolated_and_stream_continues() {
    let idx = support::build_rich_scip_index();
    let meta_bytes = encode_top_level_field(1, &encode_message(idx.metadata.as_ref().unwrap()));
    let doc_a = encode_document_field(&idx.documents[0]);
    // Malformed Document payload: relative_path string tag (0x0a) length 127 but only 1 byte inside declared 4-byte submessage.
    let bad_payload = vec![0x0a, 0x7f, b'a', 0x0b];
    let bad_doc = encode_top_level_field(2, &bad_payload);
    let doc_c = encode_document_field(&idx.documents[1]);

    let mut stream = Vec::new();
    stream.extend_from_slice(&meta_bytes);
    stream.extend_from_slice(&doc_a);
    stream.extend_from_slice(&bad_doc);
    stream.extend_from_slice(&doc_c);

    let out = read_scip_bytes(&stream, &ReadOptions::default()).unwrap();
    assert_eq!(out.index.files.len(), 2);
    assert!(out.index.file("src/lib.rs").is_some());
    assert!(out.index.file("src/other.rs").is_some());
    assert!(has_code(&out, codes::SCIP_MALFORMED_SUBMESSAGE));
    assert!(out.index.truncated);
}

#[test]
fn oversized_submessage_is_skipped_without_decoding_or_losing_following_docs() {
    let idx = support::build_rich_scip_index();
    let small_doc = Document {
        relative_path: "s.rs".to_string(),
        language: "rust".to_string(),
        occurrences: vec![Occurrence { symbol: FOO_SYM.to_string(), range: vec![0, 0, 1], symbol_roles: 1, ..Default::default() }],
        ..Default::default()
    };
    let small_bytes = encode_message(&small_doc);
    let mut opts = ReadOptions::default();
    opts.limits.max_submessage_bytes = small_bytes.len() as u64;

    let mut stream = encode_document_field(&small_doc);
    stream.extend_from_slice(&encode_document_field(&idx.documents[0])); // much larger doc
    stream.extend_from_slice(&encode_document_field(&small_doc)); // duplicate path small doc after big doc

    let out = read_scip_bytes(&stream, &opts).unwrap();
    assert!(has_code(&out, codes::LIMIT_SUBMESSAGE_BYTES));
    assert!(out.index.truncated);
    assert!(out.index.file("s.rs").is_some());
}

#[test]
fn truncated_outer_stream_returns_partial_results_with_truncated_flag() {
    let idx = support::build_rich_scip_index();
    let bytes = encode_message(&idx);
    let truncated = &bytes[..bytes.len() - 7];
    let out = read_scip_bytes(truncated, &ReadOptions::default()).unwrap();
    assert!(out.index.truncated);
    assert!(out.index.file("src/lib.rs").is_some());
    assert!(out.diagnostics.iter().any(|d| d.code == codes::SCIP_MALFORMED_SUBMESSAGE || d.code == codes::LIMIT_SUBMESSAGE_BYTES));
}

#[test]
fn input_byte_budget_is_hard_limit_for_slice_and_reader() {
    let n = FIXTURE_SCIP.len();
    let mut opts = ReadOptions::default();
    opts.limits.max_input_bytes = n as u64;
    assert!(read_scip_bytes(FIXTURE_SCIP, &opts).is_ok());
    assert!(read_scip_reader(Cursor::new(FIXTURE_SCIP), &opts).is_ok());

    opts.limits.max_input_bytes = (n - 1) as u64;
    assert!(matches!(
        read_scip_bytes(FIXTURE_SCIP, &opts),
        Err(LoadError::InputTooLarge { limit }) if limit == (n - 1) as u64
    ));
    assert!(matches!(
        read_scip_reader(Cursor::new(FIXTURE_SCIP), &opts),
        Err(LoadError::InputTooLarge { limit }) if limit == (n - 1) as u64
    ));

    // Extra trailing byte past budget must be detected via the 1-byte probe.
    let mut with_extra = FIXTURE_SCIP.to_vec();
    with_extra.push(0u8);
    assert!(matches!(
        read_scip_reader(Cursor::new(with_extra), &opts),
        Err(LoadError::InputTooLarge { .. })
    ));

    // Tiny-chunk reader (1 byte per read call) works with exact budget.
    opts.limits.max_input_bytes = n as u64;
    struct OneByteReader<'a>(&'a [u8]);
    impl<'a> Read for OneByteReader<'a> {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            if self.0.is_empty() || buf.is_empty() {
                return Ok(0);
            }
            buf[0] = self.0[0];
            self.0 = &self.0[1..];
            Ok(1)
        }
    }
    let r = OneByteReader(FIXTURE_SCIP);
    assert!(read_scip_reader(r, &opts).is_ok());
}

#[test]
fn count_limits_mark_truncation_and_emit_diagnostics() {
    let mut opts = ReadOptions::default();
    opts.limits.max_documents = 1;
    let out = read_scip_bytes(FIXTURE_SCIP, &opts).unwrap();
    assert!(out.index.truncated);
    assert_eq!(out.index.files.len(), 1);
    assert!(has_code(&out, codes::LIMIT_COUNT));

    let mut opts2 = ReadOptions::default();
    opts2.limits.max_occurrences_per_document = 2;
    let out2 = read_scip_bytes(FIXTURE_SCIP, &opts2).unwrap();
    assert!(out2.index.truncated);
    assert!(out2.index.file("src/lib.rs").unwrap().truncated);
    assert!(out2.index.file("src/lib.rs").unwrap().occurrences.len() <= 2);
}

#[test]
fn scip_output_is_deterministic_and_order_independent_for_documents() {
    let idx = support::build_rich_scip_index();
    let bytes = encode_message(&idx);
    let a = read_scip_bytes(&bytes, &ReadOptions::default()).unwrap();
    let b = read_scip_bytes(&bytes, &ReadOptions::default()).unwrap();
    assert_eq!(a, b);
    assert_eq!(serde_json::to_vec(&a).unwrap(), serde_json::to_vec(&b).unwrap());

    // Reverse document order by concatenating valid protobuf top-level fields.
    let mut reordered = Vec::new();
    reordered.extend_from_slice(&encode_top_level_field(1, &encode_message(idx.metadata.as_ref().unwrap())));
    reordered.extend_from_slice(&encode_document_field(&idx.documents[1]));
    reordered.extend_from_slice(&encode_document_field(&idx.documents[0]));
    reordered.extend_from_slice(&encode_top_level_field(3, &encode_message(&idx.external_symbols[0])));
    let c = read_scip_bytes(&reordered, &ReadOptions::default()).unwrap();
    assert_eq!(a.index, c.index);
}

#[test]
fn indexio_projection_shapes_flags_and_symbol_key_channels() {
    let out = read_scip_bytes(FIXTURE_SCIP, &ReadOptions::default()).unwrap();
    let proj = out.index.to_indexio_file_graph("src/lib.rs").unwrap();
    assert!(proj.byte_offsets_exact);
    assert_eq!(proj.graph.nodes.len(), 3); // Foo, bar, local x
    // Check kinds discriminants mirror indexio_types.
    assert_eq!(IndexioSymbolKind::Fn.as_u8(), 0);
    assert_eq!(IndexioSymbolKind::Struct.as_u8(), 1);
    assert_eq!(IndexioSymbolKind::Interface.as_u8(), 11);
    assert_eq!(IndexioSymbolKind::from_u8(9), IndexioSymbolKind::Method);
    assert_eq!(IndexioRefKind::Implement.as_u8(), 4);

    let foo_node = proj.graph.nodes.iter().find(|n| n.name == "Foo").unwrap();
    assert_eq!(foo_node.kind, IndexioSymbolKind::Struct);
    assert_eq!(foo_node.start_line, 1); // 1-based line for indexio
    assert_eq!(foo_node.start_byte, 11);
    assert_eq!(foo_node.end_byte, 14);

    let bar_node = proj.graph.nodes.iter().find(|n| n.name == "bar").unwrap();
    assert_eq!(bar_node.kind, IndexioSymbolKind::Fn);
    assert_eq!(bar_node.param_count, 1);
    let bar_idx = proj.graph.nodes.iter().position(|n| n.name == "bar").unwrap() as u32;
    let local_node = proj.graph.nodes.iter().find(|n| n.name == "x").unwrap();
    assert_eq!(local_node.parent, Some(bar_idx));

    // Reference to bar inside bar has from_local = bar node and target_local = bar node.
    let bar_ref = proj.graph.refs.iter().find(|r| r.name == "bar").unwrap();
    assert_eq!(bar_ref.target_local, Some(bar_idx));
    assert_eq!(bar_ref.from_local, Some(bar_idx));
    assert_eq!(bar_ref.line, 2); // 1-based

    // External reference to serde method has exact symbol_key channel even with target_local None.
    let other_proj = out.index.to_indexio_file_graph("src/other.rs").unwrap();
    let ext_ref_pos = other_proj
        .ref_symbol_keys
        .iter()
        .position(|k| k == SERDE_SYM)
        .unwrap();
    assert_eq!(other_proj.ref_symbol_keys[ext_ref_pos], SERDE_SYM);
    assert_eq!(other_proj.graph.refs[ext_ref_pos].target_local, None);

    assert_eq!(indexio_scip::projection::param_count_from_signature("pub fn bar(&self, x: u32) -> u32", IndexioSymbolKind::Method), 1);
}

#[test]
fn projection_from_utf16_without_text_reports_non_exact_byte_offsets() {
    let doc = Document {
        relative_path: "u16_no_text.rs".to_string(),
        language: "rust".to_string(),
        position_encoding: PositionEncoding::UTF16CodeUnitOffsetFromLineStart.into(),
        occurrences: vec![Occurrence {
            symbol: FOO_SYM.to_string(),
            range: vec![0, 3, 6],
            symbol_roles: 1,
            ..Default::default()
        }],
        ..Default::default()
    };
    let out = read_scip_bytes(&encode_message(&scip::types::Index { documents: vec![doc], ..Default::default() }), &ReadOptions::default()).unwrap();
    let f = out.index.file("u16_no_text.rs").unwrap();
    assert_eq!(f.occurrences[0].range.column_unit, ColumnUnit::Utf16CodeUnit);
    assert_eq!(f.occurrences[0].range.start_col, 3);
    assert_eq!(f.occurrences[0].range.start_byte, None);
    assert!(has_code(&out, codes::SCIP_POSITION_WITHOUT_TEXT));
    let proj = out.index.to_indexio_file_graph("u16_no_text.rs").unwrap();
    assert!(!proj.byte_offsets_exact);
}
