mod support;

use std::io::Cursor;

use indexio_scip::diagnostic::{codes, DiagnosticSeverity};
use indexio_scip::model::{ColumnUnit, SymbolKind};
use indexio_scip::{read_auto_bytes, read_lsif_bytes, read_lsif_reader, read_lsif_str, LoadError, ReadOptions};
use serde_json::json;

use support::sample_lsif_text;

const FIXTURE_LSIF: &str = include_str!("fixtures/sample.lsif");

const DOG_KEY: &str = "lsif:tsc:tsc:module:dog:Dog";
const ANIMAL_KEY: &str = "lsif:tsc:tsc:module:animals:Animal";
const LODASH_KEY: &str = "lsif:npm:npm:lodash:debounce";

fn has_code(out: &indexio_scip::LoadOutput, code: &str) -> bool {
    out.diagnostics.iter().any(|d| d.code == code)
}

#[test]
fn lsif_fixture_matches_builder_and_normalizes_graph() {
    let (built, _) = sample_lsif_text();
    assert_eq!(built, FIXTURE_LSIF, "committed LSIF fixture matches builder");

    let out = read_lsif_str(FIXTURE_LSIF, &ReadOptions::default()).unwrap();
    assert!(!has_code(&out, codes::LSIF_DUPLICATE_ID), "fixture IDs must be unique");
    let idx = &out.index;
    assert_eq!(idx.metadata.format, Some(indexio_scip::IndexFormat::Lsif));
    assert_eq!(idx.metadata.protocol_version.as_deref(), Some("0.6.0"));
    assert_eq!(idx.metadata.tool.as_ref().unwrap().name, "lsif-tsc");
    assert_eq!(idx.metadata.projects.len(), 1);
    assert_eq!(idx.metadata.projects[0].name.as_deref(), Some("demo-proj"));

    let repo_urls: Vec<&str> = idx.metadata.repositories.iter().map(|r| r.url.as_str()).collect();
    assert!(repo_urls.contains(&"https://example.com/org/demo.git"));
    assert!(repo_urls.contains(&"https://github.com/org/animals.git"));
    assert!(repo_urls.contains(&"https://github.com/lodash/lodash.git"));

    let dog = idx.symbol(DOG_KEY).expect("Dog canonical moniker symbol");
    assert_eq!(dog.raw_symbol, "tsc:module:dog:Dog");
    assert_eq!(dog.display_name, "Dog");
    assert_eq!(dog.kind, SymbolKind::Class);
    assert_eq!(dog.signature.as_deref(), Some("class Dog"));
    assert_eq!(dog.signature_language.as_deref(), Some("typescript"));
    assert_eq!(dog.documentation, vec!["**Dog** implements `Animal`."]);
    assert_eq!(dog.detail.as_deref(), Some("class Dog"));
    assert_eq!(dog.monikers.len(), 2, "export moniker + attached import moniker");
    assert!(!dog.external);

    // UTF-16 LSP positions with emoji before reference converted to UTF-8 bytes.
    let dog_refs = idx.references_of(DOG_KEY);
    assert_eq!(dog_refs.len(), 2, "expected references in src/a.ts and src/b.ts");
    assert_eq!(dog_refs[0].0.path, "src/a.ts");
    assert_eq!(dog_refs[1].0.path, "src/b.ts");

    let a_text = "// 🐶 demo\nexport interface Animal {\n  sound(): string;\n}\nexport class Dog implements Animal {\n  sound(): string { return \"woof\"; }\n}\nconst d = \"🐶\"; new Dog();\n";
    let expected_byte_off = a_text.rfind("Dog();").unwrap();
    let line_start = a_text.rfind('\n').map(|i| i + 1).unwrap_or(0);
    // src/a.ts has multiple newlines: compute line start of the line containing expected_byte_off.
    let line_start_abs = a_text[..expected_byte_off].rfind('\n').unwrap() + 1;
    let expected_byte_col = (expected_byte_off - line_start_abs) as u32;
    assert!(line_start < line_start_abs || line_start > 0);

    let occ_a = &dog_refs[0].1;
    assert_eq!(occ_a.range.start_line, 7);
    assert_eq!(occ_a.range.column_unit, ColumnUnit::Utf8Byte);
    assert_eq!(occ_a.range.start_byte, Some(expected_byte_off as u32));
    assert_eq!(occ_a.range.start_col, expected_byte_col);
    assert_eq!(occ_a.range.end_col, expected_byte_col + 3);

    let occ_b = &dog_refs[1].1;
    assert_eq!(occ_b.range.column_unit, ColumnUnit::Utf16CodeUnit, "no text in src/b.ts keeps native columns");
    assert_eq!(occ_b.range.start_byte, None);
    assert!(has_code(&out, codes::LSIF_POSITION_WITHOUT_TEXT));

    // Implementations follow SCIP direction: Dog implements Animal.
    let impls = idx.implementations_of(ANIMAL_KEY);
    assert_eq!(impls.len(), 1);
    assert_eq!(impls[0].key, DOG_KEY);
    let ifaces = idx.implemented_interfaces_of(DOG_KEY);
    assert_eq!(ifaces.len(), 1);
    assert_eq!(ifaces[0].key, ANIMAL_KEY);

    // Animal has moniker packageInformation + deprecated tag + fullRange.
    let animal = idx.symbol(ANIMAL_KEY).unwrap();
    assert!(animal.deprecated);
    assert_eq!(animal.kind, SymbolKind::Interface);
    let pkg = idx.package(animal.package_key.as_ref().unwrap()).unwrap();
    assert_eq!(pkg.manager, "npm");
    assert_eq!(pkg.name, "@org/animals");
    assert_eq!(pkg.version, "1.2.3");
    assert_eq!(pkg.repository.as_ref().unwrap().url, "https://github.com/org/animals.git");
    assert_eq!(animal.definitions[0].range.start_byte, Some(a_text.find("Animal").unwrap() as u32));

    // External moniker-only symbol keeps moniker & package & repository metadata.
    let lodash_sym = idx.symbol(LODASH_KEY).expect("external lodash symbol");
    assert!(lodash_sym.external);
    assert_eq!(lodash_sym.monikers[0].identifier, "npm:lodash:debounce");
    let lodash_pkg = idx.package(lodash_sym.package_key.as_ref().unwrap()).unwrap();
    assert_eq!(lodash_pkg.version, "4.17.21");
    assert_eq!(idx.references_of(LODASH_KEY).len(), 1);

    // DocumentSymbol hierarchy: sound's enclosing symbol is Dog.
    let sound_sym = idx
        .symbols
        .iter()
        .find(|s| s.enclosing_symbol.as_deref() == Some(DOG_KEY))
        .expect("child symbol with Dog enclosing");
    assert_eq!(sound_sym.qualified_name, "Dog::sound");
    assert_eq!(sound_sym.kind, SymbolKind::Method);

    // Indexio projection: external target ref keeps symbol key even without target_local.
    let proj_b = idx.to_indexio_file_graph("src/b.ts").unwrap();
    assert!(!proj_b.byte_offsets_exact);
    assert!(proj_b.ref_symbol_keys.contains(&DOG_KEY.to_string()));
}

#[test]
fn lsif_reads_from_file_path_and_reader_and_auto_detect() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/sample.lsif");
    let via_path = indexio_scip::read_lsif_path(path, &ReadOptions::default()).unwrap();
    let via_reader = read_lsif_reader(Cursor::new(FIXTURE_LSIF.as_bytes()), &ReadOptions::default()).unwrap();
    assert_eq!(via_path.index, via_reader.index);
    assert_eq!(via_path.diagnostics, via_reader.diagnostics);

    let auto = read_auto_bytes(FIXTURE_LSIF.as_bytes(), &ReadOptions::default()).unwrap();
    assert_eq!(auto.index, via_path.index);
}

#[test]
fn lsif_line_length_bounds_skip_oversized_lines_and_continue() {
    let short = serde_json::to_string(&json!({"id": "d1", "type": "vertex", "label": "document", "uri": "file:///p/a.ts", "languageId": "typescript"})).unwrap();
    let limit = short.len();
    let long = serde_json::to_string(&json!({"id": "pad", "type": "vertex", "label": "resultSet", "padding": "x".repeat(limit + 50)})).unwrap();
    assert!(long.len() > limit);

    let mut opts = ReadOptions::default();
    opts.limits.max_lsif_line_bytes = limit;

    // Exact limit length line succeeds.
    let out_exact = read_lsif_str(&short, &opts).unwrap();
    assert!(out_exact.index.file("a.ts").is_some() || out_exact.index.file("/a.ts").is_some() || out_exact.index.files.len() == 1);
    assert!(!has_code(&out_exact, codes::LSIF_LINE_TOO_LONG));

    // Oversized line followed by exact-limit line: oversized skipped, next line loaded.
    let input_mid = format!("{long}\n{short}\n");
    let out_mid = read_lsif_str(&input_mid, &opts).unwrap();
    assert!(has_code(&out_mid, codes::LSIF_LINE_TOO_LONG));
    assert!(out_mid.index.truncated);
    assert_eq!(out_mid.index.files.len(), 1);
    let out_count: u64 = out_mid.diagnostics.iter().find(|d| d.code == codes::LSIF_LINE_TOO_LONG).map(|d| d.count).unwrap_or(0);
    assert_eq!(out_count, 1);

    // Oversized line at EOF without trailing newline is drained and skipped cleanly.
    let input_eof = format!("{short}\n{long}");
    let out_eof = read_lsif_str(&input_eof, &opts).unwrap();
    assert_eq!(out_eof.index.files.len(), 1);
    assert!(has_code(&out_eof, codes::LSIF_LINE_TOO_LONG));
}

#[test]
fn lsif_malformed_elements_and_unsupported_labels_have_explicit_diagnostics() {
    let lines = vec![
        json!({"id": 1, "type": "vertex", "label": "metaData", "version": "9.9.9", "positionEncoding": "utf-7"}).to_string(),
        "{broken json".to_string(),
        "[1, 2, 3]".to_string(),
        json!({"type": "vertex", "label": "resultSet"}).to_string(), // missing id
        json!({"id": 9, "type": "node", "label": "resultSet"}).to_string(), // bad element type
        json!({"id": 10, "type": "vertex", "label": "range", "start": {"line": -2, "character": 0}, "end": {"line": 0, "character": 1}}).to_string(), // invalid range
        json!({"id": 11, "type": "vertex", "label": "document", "uri": "file:///proj/bad.ts", "languageId": "typescript", "contents": "!!invalid-base64!!"}).to_string(),
        json!({"id": 12, "type": "vertex", "label": "foldingRangeResult", "result": []}).to_string(), // known unsupported
        json!({"id": 13, "type": "vertex", "label": "someCustomLabel"}).to_string(), // unknown
        json!({"id": 14, "type": "edge", "label": "textDocument/foldingRange", "outV": 11, "inV": 12}).to_string(), // known unsupported edge
        json!({"id": 15, "type": "edge", "label": "custom/edge", "outV": 11, "inV": 12}).to_string(), // unknown edge
        json!({"id": 16, "type": "edge", "label": "moniker", "outV": 99999, "inV": 88888}).to_string(), // dangling outV
        json!({"id": 17, "type": "edge", "label": "contains", "outV": 11, "inV": 77777}).to_string(), // dangling target
        // Duplicate id 11 vertex: first (document) kept.
        json!({"id": 11, "type": "vertex", "label": "resultSet"}).to_string(),
    ];
    let mut raw = lines.join("\n").into_bytes();
    raw.extend_from_slice(b"\n{\"id\": \"bad-utf8-\xff\"}\n");

    let out = read_lsif_bytes(&raw, &ReadOptions::default()).unwrap();
    for code in [
        codes::LSIF_INVALID_JSON,
        codes::LSIF_INVALID_UTF8,
        codes::LSIF_INVALID_ID,
        codes::LSIF_INVALID_ELEMENT_TYPE,
        codes::LSIF_INVALID_RANGE,
        codes::LSIF_INVALID_BASE64,
        codes::LSIF_UNSUPPORTED_VERTEX_LABEL,
        codes::LSIF_UNKNOWN_VERTEX_LABEL,
        codes::LSIF_UNSUPPORTED_EDGE_LABEL,
        codes::LSIF_UNKNOWN_EDGE_LABEL,
        codes::LSIF_DANGLING_EDGE,
        codes::LSIF_DUPLICATE_ID,
        codes::LSIF_UNSUPPORTED_VERSION,
        codes::LSIF_UNSUPPORTED_POSITION_ENCODING,
    ] {
        assert!(has_code(&out, code), "expected diagnostic code {code}; got {:?}", out.diagnostics.iter().map(|d| (&d.code, &d.message)).collect::<Vec<_>>());
    }
    // Document with invalid base64 still loaded (without text), and wasn't overwritten by duplicate id 11.
    let bfile = out.index.files.iter().find(|f| f.path.contains("bad.ts")).expect("bad.ts loaded");
    assert!(bfile.text.is_none());
}

#[test]
fn lsif_string_ids_and_in_v_form_edges_work() {
    let items = [
        json!({"id": "v-doc", "type": "vertex", "label": "document", "uri": "file:///root/src/lib.rs", "languageId": "rust"}).to_string(),
        json!({"id": "v-r", "type": "vertex", "label": "range", "start": {"line": 0, "character": 4}, "end": {"line": 0, "character": 8}, "tag": {"type": "definition", "text": "main", "kind": 12}}).to_string(),
        // contains with singular inV instead of inVs.
        json!({"id": "e-c", "type": "edge", "label": "contains", "outV": "v-doc", "inV": "v-r"}).to_string(),
        json!({"id": "v-ds", "type": "vertex", "label": "definitionResult"}).to_string(),
        json!({"id": "e-def", "type": "edge", "label": "textDocument/definition", "outV": "v-r", "inV": "v-ds"}).to_string(),
        // item with inV singular target range.
        json!({"id": "e-item", "type": "edge", "label": "item", "outV": "v-ds", "inV": "v-r"}).to_string(),
    ];
    let text = format!("{}\n", items.join("\n"));
    let out = read_lsif_str(&text, &ReadOptions::default()).unwrap();
    assert_eq!(out.index.files.len(), 1);
    assert!(out.index.files[0].occurrences.iter().any(|o| o.roles.is_definition));
    assert!(!out.diagnostics.iter().any(|d| d.severity == DiagnosticSeverity::Error), "unexpected errors: {:?}", out.diagnostics);
}

#[test]
fn lsif_cycles_in_next_and_reference_result_links_terminate_and_resolve() {
    let lines = vec![
        json!({"id": 1, "type": "vertex", "label": "document", "uri": "file:///p/a.rs", "languageId": "rust"}).to_string(),
        json!({"id": 10, "type": "vertex", "label": "range", "start": {"line": 0, "character": 0}, "end": {"line": 0, "character": 4}, "tag": {"type": "reference", "text": "foo"}}).to_string(),
        // Second range via ReferenceResult item link with no next edge and no direct moniker.
        json!({"id": 11, "type": "vertex", "label": "range", "start": {"line": 0, "character": 5}, "end": {"line": 0, "character": 8}, "tag": {"type": "reference", "text": "foo"}}).to_string(),
        json!({"id": 2, "type": "edge", "label": "contains", "outV": 1, "inVs": [10, 11]}).to_string(),
        json!({"id": 3, "type": "vertex", "label": "resultSet"}).to_string(),
        json!({"id": 4, "type": "vertex", "label": "resultSet"}).to_string(),
        json!({"id": 5, "type": "edge", "label": "next", "outV": 10, "inV": 3}).to_string(),
        json!({"id": 6, "type": "edge", "label": "next", "outV": 3, "inV": 4}).to_string(),
        json!({"id": 7, "type": "edge", "label": "next", "outV": 4, "inV": 3}).to_string(), // cycle RS3 <-> RS4
        json!({"id": 20, "type": "vertex", "label": "referenceResult"}).to_string(),
        json!({"id": 21, "type": "vertex", "label": "referenceResult"}).to_string(),
        // RR1 links to RR2 and RR2 back to RR1 (cycle), RR1 has item to range 11.
        json!({"id": 30, "type": "edge", "label": "item", "outV": 20, "inVs": [11, 21], "shard": 1, "property": "referenceResults"}).to_string(),
        json!({"id": 31, "type": "edge", "label": "item", "outV": 21, "inVs": [20], "shard": 1, "property": "referenceLinks"}).to_string(),
        json!({"id": 40, "type": "vertex", "label": "moniker", "scheme": "rust", "identifier": "crate::foo", "unique": "scheme"}).to_string(),
        json!({"id": 41, "type": "edge", "label": "moniker", "outV": 20, "inV": 40}).to_string(),
    ];
    let text = lines.join("\n");
    let out = read_lsif_str(&text, &ReadOptions::default()).unwrap();
    let key = "lsif:rust:crate::foo";
    let refs = out.index.references_of(key);
    assert_eq!(refs.len(), 1, "range 11 resolves via ReferenceResult moniker propagation without infinite loop: {refs:?}");
    assert_eq!(refs[0].1.range.start_col, 5);
}

#[test]
fn lsif_limits_enforced() {
    let (text, _) = sample_lsif_text();
    let mut opts = ReadOptions::default();
    opts.limits.max_input_bytes = 100;
    assert!(matches!(
        read_lsif_str(&text, &opts),
        Err(LoadError::InputTooLarge { limit: 100 })
    ));
    assert!(matches!(
        read_lsif_reader(Cursor::new(text.as_bytes()), &opts),
        Err(LoadError::InputTooLarge { limit: 100 })
    ));

    let mut opts2 = ReadOptions::default();
    opts2.limits.max_lsif_elements = 4;
    let out2 = read_lsif_str(&text, &opts2).unwrap();
    assert!(out2.index.truncated);
    assert!(has_code(&out2, codes::LIMIT_COUNT));

    let mut opts3 = ReadOptions::default();
    opts3.limits.max_edge_fanout = 1;
    let out3 = read_lsif_str(&text, &opts3).unwrap();
    assert!(out3.index.truncated);
    assert!(has_code(&out3, codes::LIMIT_COUNT));
}

#[test]
fn lsif_is_deterministic_across_runs_and_line_order() {
    let a = read_lsif_str(FIXTURE_LSIF, &ReadOptions::default()).unwrap();
    let b = read_lsif_str(FIXTURE_LSIF, &ReadOptions::default()).unwrap();
    assert_eq!(a, b);
    assert_eq!(serde_json::to_vec(&a).unwrap(), serde_json::to_vec(&b).unwrap());

    let mut lines: Vec<&str> = FIXTURE_LSIF.lines().collect();
    lines.reverse();
    let reversed = format!("{}\n", lines.join("\n"));
    let c = read_lsif_str(&reversed, &ReadOptions::default()).unwrap();
    assert_eq!(a.index, c.index, "NormalizedIndex must be independent of LSIF line order");
}
