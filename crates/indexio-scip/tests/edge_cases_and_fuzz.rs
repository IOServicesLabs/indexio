mod support;

use indexio_scip::diagnostic::codes;
use indexio_scip::{read_lsif_bytes, read_lsif_str, read_scip_bytes, ReadOptions};
use serde_json::json;
use support::{encode_message, encode_top_level_field};

const FIXTURE_SCIP: &[u8] = include_bytes!("fixtures/sample.scip");

#[test]
fn lsif_non_range_based_document_symbols_synthesize_hierarchy_and_definitions() {
    let lines = [json!({"id": "d", "type": "vertex", "label": "document", "uri": "file:///proj/src/lib.rs", "languageId": "rust"}).to_string(),
        json!({"id": "dsr", "type": "vertex", "label": "documentSymbolResult", "result": [
            {
                "name": "Outer", "kind": 23, "detail": "struct Outer",
                "range": {"start": {"line": 0, "character": 0}, "end": {"line": 2, "character": 1}},
                "selectionRange": {"start": {"line": 0, "character": 7}, "end": {"line": 0, "character": 12}},
                "children": [
                    {
                        "name": "field_a", "kind": 8,
                        "range": {"start": {"line": 1, "character": 2}, "end": {"line": 1, "character": 12}},
                        "selectionRange": {"start": {"line": 1, "character": 2}, "end": {"line": 1, "character": 9}}
                    }
                ]
            }
        ]}).to_string(),
        json!({"id": "c1", "type": "edge", "label": "contains", "outV": "d", "inVs": []}).to_string(),
        json!({"id": "e-ds", "type": "edge", "label": "textDocument/documentSymbol", "outV": "d", "inV": "dsr"}).to_string()];
    let text = lines.join("\n");
    let out = read_lsif_str(&text, &ReadOptions::default()).unwrap();
    let idx = &out.index;
    let outer = idx.symbols.iter().find(|s| s.display_name == "Outer").expect("Outer symbol");
    let field = idx.symbols.iter().find(|s| s.display_name == "field_a").expect("field_a symbol");
    assert_eq!(outer.qualified_name, "Outer");
    assert_eq!(field.qualified_name, "Outer::field_a");
    assert_eq!(field.enclosing_symbol.as_deref(), Some(outer.key.as_str()));
    assert_eq!(field.kind, indexio_scip::SymbolKind::Field);
    assert_eq!(field.declarations.len() + field.definitions.len(), 1);
    assert_eq!(outer.definitions.len(), 1);
    assert!(idx.references_of(&outer.key).is_empty());
}

#[test]
fn lsif_type_definition_links_set_is_type_definition_relationship() {
    let lines = [json!({"id": 1, "type": "vertex", "label": "document", "uri": "file:///p/x.rs", "languageId": "rust"}).to_string(),
        json!({"id": 10, "type": "vertex", "label": "range", "start": {"line": 0, "character": 0}, "end": {"line": 0, "character": 1}, "tag": {"type": "definition", "text": "AliasT", "kind": 26}}).to_string(),
        json!({"id": 11, "type": "vertex", "label": "range", "start": {"line": 1, "character": 0}, "end": {"line": 1, "character": 1}, "tag": {"type": "definition", "text": "RealType", "kind": 23}}).to_string(),
        json!({"id": 2, "type": "edge", "label": "contains", "outV": 1, "inVs": [10, 11]}).to_string(),
        json!({"id": 20, "type": "vertex", "label": "typeDefinitionResult"}).to_string(),
        json!({"id": 21, "type": "edge", "label": "textDocument/typeDefinition", "outV": 10, "inV": 20}).to_string(),
        json!({"id": 22, "type": "edge", "label": "item", "outV": 20, "inVs": [11], "shard": 1}).to_string()];
    let out = read_lsif_str(&lines.join("\n"), &ReadOptions::default()).unwrap();
    let alias = out.index.symbols.iter().find(|s| s.display_name == "AliasT").unwrap();
    let real = out.index.symbols.iter().find(|s| s.display_name == "RealType").unwrap();
    assert!(alias.relationships.iter().any(|r| r.is_type_definition && r.target == real.key));
}

#[test]
fn scip_metadata_late_or_duplicate_and_unknown_version_diagnosed() {
    let idx = support::build_rich_scip_index();
    let mut stream = Vec::new();
    // Put documents BEFORE metadata (legal protobuf field order; SCIP consumers must tolerate).
    stream.extend_from_slice(&encode_top_level_field(2, &encode_message(&idx.documents[0])));
    stream.extend_from_slice(&encode_top_level_field(1, &encode_message(idx.metadata.as_ref().unwrap())));
    // Duplicate metadata field (ignored with warning).
    stream.extend_from_slice(&encode_top_level_field(1, &encode_message(idx.metadata.as_ref().unwrap())));

    let out = read_scip_bytes(&stream, &ReadOptions::default()).unwrap();
    assert_eq!(out.index.metadata.tool.as_ref().unwrap().name, "rust-analyzer");
    assert_eq!(out.index.metadata.project_root.as_deref(), Some("file:///repo/proj"));
    assert!(out.diagnostics.iter().any(|d| d.code == codes::SCIP_DUPLICATE_METADATA));

    // Unknown protocol version value.
    let mut meta = idx.metadata.as_ref().unwrap().clone();
    meta.version = protobuf::EnumOrUnknown::from_i32(77);
    let bytes = encode_top_level_field(1, &encode_message(&meta));
    let out2 = read_scip_bytes(&bytes, &ReadOptions::default()).unwrap();
    assert!(out2.diagnostics.iter().any(|d| d.code == codes::SCIP_UNKNOWN_PROTOCOL_VERSION));
}

#[test]
fn hostile_mutated_and_truncated_inputs_never_panic() {
    let mut state: u64 = 0x9e3779b97f4a7c15;
    let mut next_u64 = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };

    // Truncations of valid SCIP at many offsets.
    for cut in (0..FIXTURE_SCIP.len()).step_by(7) {
        let opts = ReadOptions {
            limits: indexio_scip::InputLimits {
                max_input_bytes: 1 << 20,
                max_diagnostics: 200,
                ..Default::default()
            },
            ..Default::default()
        };
        if let Ok(out) = read_scip_bytes(&FIXTURE_SCIP[..cut], &opts) {
            // Result must still serialize deterministically.
            let _ = serde_json::to_vec(&out).unwrap();
        }
    }

    // Bit flips and random garbage with protobuf-like framing.
    for round in 0..600usize {
        let mut buf = FIXTURE_SCIP.to_vec();
        let flips = (next_u64() % 8) as usize + 1;
        for _ in 0..flips {
            let pos = (next_u64() as usize) % buf.len();
            buf[pos] ^= (next_u64() & 0xff) as u8;
        }
        if round % 3 == 0 {
            let cut = (next_u64() as usize) % buf.len();
            buf.truncate(cut);
        } else if round % 7 == 0 {
            // Prepend a fake huge top-level length tag claiming 1GB.
            let mut fake = vec![0x12u8, 0x80, 0x80, 0x80, 0x80, 0x04]; // varint 0x40000000 = 1GiB
            fake.extend_from_slice(&buf[..buf.len().min(64)]);
            buf = fake;
        }
        let opts = ReadOptions {
            limits: indexio_scip::InputLimits {
                max_input_bytes: 2 << 20,
                max_submessage_bytes: 256 * 1024,
                max_occurrences_per_document: 10_000,
                max_symbols_per_document: 5_000,
                max_diagnostics: 300,
                ..Default::default()
            },
            ..Default::default()
        };
        let _ = read_scip_bytes(&buf, &opts);
        let _ = read_lsif_bytes(&buf, &opts);
    }

    // Pathological LSIF JSON nesting inside allowed serde depth and huge IDs.
    let deep_json = format!(
        "{{\"id\":{},\"type\":\"vertex\",\"label\":\"range\",\"start\":{{\"line\":0,\"character\":0}},\"end\":{{\"line\":0,\"character\":1}}}}",
        "9".repeat(5000)
    );
    let _ = read_lsif_str(&deep_json, &ReadOptions::default());

    // Also run mutation against unmutated metadata+document tail fields.
    let tail_start = FIXTURE_SCIP.len() / 2;
    for cut in tail_start..FIXTURE_SCIP.len() {
        let slice = &FIXTURE_SCIP[tail_start..cut];
        let _ = read_scip_bytes(slice, &ReadOptions::default());
    }
}
