#![allow(dead_code)]

use base64::Engine as _;
use protobuf::{Message, MessageField};
use scip::types::{
    symbol_information, Document, Metadata, Occurrence, PositionEncoding, Relationship, Signature,
    SymbolInformation, SyntaxKind, TextEncoding, ToolInfo,
};
use serde_json::{json, Value};

pub const FOO_SYM: &str = "rust-analyzer cargo demo 0.1.0 demo/Foo#";
pub const BAR_SYM: &str = "rust-analyzer cargo demo 0.1.0 demo/bar().";
pub const TRAIT_SYM: &str = "rust-analyzer cargo traits 0.9.1 traits/Greeter#";
pub const SERDE_SYM: &str = "rust-analyzer cargo serde 1.0.210 serde/de/Visitor#visit_str().";
pub const FWD_SYM: &str = "rust-analyzer cargo demo 0.1.0 demo/fwd_decl().";
pub const U32_SYM: &str = "rust-analyzer cargo core 1.78.0 core/primitive/u32#";

pub const LIB_TEXT: &str = "pub struct Foo;\npub fn bar(x: u32) -> u32 { bar(1) }\nlet x = Foo;\n";
pub const OTHER_TEXT: &str = "fn helper() { let q = 5; }\n";

pub fn span_at(text: &str, byte_offset: usize, byte_len: usize) -> Vec<i32> {
    let before = &text[..byte_offset];
    let line = before.matches('\n').count() as i32;
    let line_start = before.rfind('\n').map(|i| i + 1).unwrap_or(0);
    let start_char = (byte_offset - line_start) as i32;
    vec![line, start_char, start_char + byte_len as i32]
}

pub fn span_of(text: &str, needle: &str, nth: usize) -> Vec<i32> {
    let mut pos = 0usize;
    let mut found = None;
    for i in 0..=nth {
        let rel = text[pos..].find(needle).unwrap_or_else(|| panic!("needle {needle} missing"));
        let abs = pos + rel;
        found = Some(abs);
        pos = abs + needle.len().max(1);
        if i == nth {
            break;
        }
    }
    let off = found.unwrap();
    span_at(text, off, needle.len())
}

pub fn doc_lsp_span(text: &str, needle: &str, nth: usize) -> (Value, Value) {
    let mut pos = 0usize;
    let mut abs = 0usize;
    for _ in 0..=nth {
        abs = pos + text[pos..].find(needle).expect("lsp span needle");
        pos = abs + needle.len().max(1);
    }
    let end = abs + needle.len();
    let start_pos = lsp_position_at(text, abs);
    let end_pos = lsp_position_at(text, end);
    (start_pos, end_pos)
}

pub fn lsp_position_at(text: &str, byte_offset: usize) -> Value {
    let before = &text[..byte_offset];
    let line = before.matches('\n').count();
    let line_start = before.rfind('\n').map(|i| i + 1).unwrap_or(0);
    let utf16_col = text[line_start..byte_offset].encode_utf16().count();
    json!({"line": line, "character": utf16_col})
}

fn occ(symbol: &str, range: Vec<i32>, roles: i32) -> Occurrence {
    Occurrence {
        range,
        symbol: symbol.to_string(),
        symbol_roles: roles,
        syntax_kind: SyntaxKind::IdentifierFunction.into(),
        ..Default::default()
    }
}

pub fn symbol_info(symbol: &str, kind: symbol_information::Kind, display: &str) -> SymbolInformation {
    SymbolInformation {
        symbol: symbol.to_string(),
        kind: kind.into(),
        display_name: display.to_string(),
        ..Default::default()
    }
}

pub fn build_rich_scip_index() -> scip::types::Index {
    let mut foo_si = symbol_info(FOO_SYM, symbol_information::Kind::Struct, "Foo");
    foo_si.documentation = vec!["A demo struct.".to_string(), "Second paragraph.".to_string()];
    foo_si.signature_documentation = MessageField::some(Signature {
        language: "rust".to_string(),
        text: "pub struct Foo".to_string(),
        occurrences: Vec::new(),
        special_fields: protobuf::SpecialFields::default(),
    });
    foo_si.relationships = vec![Relationship {
        symbol: TRAIT_SYM.to_string(),
        is_implementation: true,
        ..Default::default()
    }];

    let mut bar_si = symbol_info(BAR_SYM, symbol_information::Kind::Function, "bar");
    bar_si.documentation = vec!["Runs bar.".to_string()];
    bar_si.signature_documentation = MessageField::some(Signature {
        language: "rust".to_string(),
        text: "pub fn bar(x: u32) -> u32".to_string(),
        occurrences: vec![Occurrence {
            symbol: U32_SYM.to_string(),
            range: pack_range_for_str("pub fn bar(x: u32) -> u32", "u32"),
            ..Occurrence::default()
        }],
        special_fields: protobuf::SpecialFields::default(),
    });

    let mut local_si = symbol_info("local 1", symbol_information::Kind::Parameter, "x");
    local_si.enclosing_symbol = BAR_SYM.to_string();

    let mut def_foo = occ(FOO_SYM, span_of(LIB_TEXT, "Foo", 0), 0x1);
    def_foo.syntax_kind = SyntaxKind::IdentifierType.into();

    let mut def_bar = occ(BAR_SYM, span_of(LIB_TEXT, "bar", 0), 0x1);
    def_bar.enclosing_range = span_of(LIB_TEXT, "pub fn bar(x: u32) -> u32 { bar(1) }", 0);
    def_bar.syntax_kind = SyntaxKind::IdentifierFunctionDefinition.into();

    let mut ref_bar = occ(BAR_SYM, span_of(LIB_TEXT, "bar", 1), 0x8);
    ref_bar.override_documentation = vec!["Monomorphized doc".to_string()];

    let x_def_off = LIB_TEXT.find("bar(x").unwrap() + 4;
    let mut local_def = occ("local 1", span_at(LIB_TEXT, x_def_off, 1), 0x1);
    local_def.symbol_roles = 0x1 | 0x4; // Definition | WriteAccess

    let x_ref_off = LIB_TEXT.find("let x = Foo").unwrap() + 4;
    let local_ref = occ("local 1", span_at(LIB_TEXT, x_ref_off, 1), 0x8);

    let syntax_only = occ("", span_of(LIB_TEXT, "pub", 0), 0);

    let doc1 = Document {
        relative_path: "src/lib.rs".to_string(),
        language: "rust".to_string(),
        text: LIB_TEXT.to_string(),
        position_encoding: PositionEncoding::UTF8CodeUnitOffsetFromLineStart.into(),
        symbols: vec![foo_si, bar_si, local_si],
        occurrences: vec![def_foo, def_bar, ref_bar, local_def, local_ref, syntax_only],
        ..Default::default()
    };

    let q_off = OTHER_TEXT.find('q').unwrap();
    let mut doc2_local_si = symbol_info("local 1", symbol_information::Kind::Variable, "q");
    doc2_local_si.documentation = vec!["local q doc".to_string()];

    let doc2 = Document {
        relative_path: "src/other.rs".to_string(),
        language: "rust".to_string(),
        text: OTHER_TEXT.to_string(),
        position_encoding: PositionEncoding::UTF8CodeUnitOffsetFromLineStart.into(),
        symbols: vec![doc2_local_si],
        occurrences: vec![
            occ("local 1", span_at(OTHER_TEXT, q_off, 1), 0x1),
            occ(SERDE_SYM, span_at(OTHER_TEXT, q_off + 4, 1), 0x8),
            occ(FWD_SYM, span_of(OTHER_TEXT, "fn", 0), 0x40),
        ],
        ..Default::default()
    };

    let mut serde_si = symbol_info(SERDE_SYM, symbol_information::Kind::Method, "visit_str");
    serde_si.documentation = vec!["External serde method docs".to_string()];

    scip::types::Index {
        metadata: MessageField::some(Metadata {
            version: scip::types::ProtocolVersion::UnspecifiedProtocolVersion.into(),
            project_root: "file:///repo/proj".to_string(),
            text_document_encoding: TextEncoding::UTF8.into(),
            tool_info: MessageField::some(ToolInfo {
                name: "rust-analyzer".to_string(),
                version: "0.4.999".to_string(),
                arguments: vec!["scip".to_string()],
                ..Default::default()
            }),
            ..Default::default()
        }),
        documents: vec![doc1, doc2],
        external_symbols: vec![serde_si],
        ..Default::default()
    }
}

fn pack_range_for_str(text: &str, needle: &str) -> Vec<i32> {
    span_of(text, needle, 0)
}

pub fn encode_message<M: Message>(m: &M) -> Vec<u8> {
    m.write_to_bytes().expect("encode protobuf")
}

/// Encodes each top-level message field individually so tests can reorder
/// concatenated fields while remaining 100% valid protobuf `Index` wire data.
pub fn encode_top_level_field(field_number: u32, bytes: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    let tag = (field_number << 3) | 2;
    write_varint(&mut out, tag as u64);
    write_varint(&mut out, bytes.len() as u64);
    out.extend_from_slice(bytes);
    out
}

pub fn write_varint(out: &mut Vec<u8>, mut v: u64) {
    loop {
        let mut b = (v & 0x7f) as u8;
        v >>= 7;
        if v != 0 {
            b |= 0x80;
        }
        out.push(b);
        if v == 0 {
            break;
        }
    }
}

pub fn encode_document_field(doc: &Document) -> Vec<u8> {
    encode_top_level_field(2, &encode_message(doc))
}

/// LSIF fixture with real graph topology: contains, next, item, moniker,
/// attach, packageInformation, hover, implementation, references, documentSymbol.
pub fn sample_lsif_text() -> (String, Value /*expected metadata anchor info*/) {
    let a_text = "// 🐶 demo\nexport interface Animal {\n  sound(): string;\n}\nexport class Dog implements Animal {\n  sound(): string { return \"woof\"; }\n}\nconst d = \"🐶\"; new Dog();\n";
    let b_text = "import { Dog } from \"./a\";\nconst d = new Dog();\n";

    let a_range = |needle: &str, nth: usize| -> Value {
        let (start, end) = doc_lsp_span(a_text, needle, nth);
        json!({"start": start, "end": end})
    };
    let b_range = |needle: &str, nth: usize| -> Value {
        let (start, end) = doc_lsp_span(b_text, needle, nth);
        json!({"start": start, "end": end})
    };

    let mut lines: Vec<String> = Vec::new();
    let push = |v: Value, lines: &mut Vec<String>| lines.push(serde_json::to_string(&v).unwrap());

    push(json!({
        "id": 1, "type": "vertex", "label": "metaData", "version": "0.6.0",
        "positionEncoding": "utf-16",
        "projectRoot": "file:///proj",
        "toolInfo": {"name": "lsif-tsc", "version": "1.0.0", "args": ["-p", "."]}
    }), &mut lines);
    push(json!({
        "id": 2, "type": "vertex", "label": "project", "kind": "typescript",
        "name": "demo-proj", "resource": "file:///proj/tsconfig.json"
    }), &mut lines);
    push(json!({
        "id": 3, "type": "vertex", "label": "source",
        "workspaceRoot": "file:///proj",
        "repository": {"type": "git", "url": "https://example.com/org/demo.git"}
    }), &mut lines);

    let a_contents = base64::engine::general_purpose::STANDARD.encode(a_text.as_bytes());
    push(json!({
        "id": 10, "type": "vertex", "label": "document", "uri": "file:///proj/src/a.ts",
        "languageId": "typescript", "contents": a_contents
    }), &mut lines);
    push(json!({
        "id": 11, "type": "vertex", "label": "document", "uri": "file:///proj/src/b.ts",
        "languageId": "typescript"
    }), &mut lines);

    // Ranges.
    let full_animal = a_range("Animal", 0);
    push(json!({
        "id": 100, "type": "vertex", "label": "range",
        "start": full_animal["start"], "end": full_animal["end"],
        "tag": {"type": "definition", "text": "Animal", "kind": 11, "fullRange": a_range("interface Animal", 0), "tags": [1]}
    }), &mut lines);
    let class_body_anchor = "  sound(): string { return \"woof\"; }";
    let class_body_end = a_text.find(class_body_anchor).unwrap() + class_body_anchor.len();
    push(json!({
        "id": 102, "type": "vertex", "label": "range",
        "start": a_range("Dog", 0)["start"], "end": a_range("Dog", 0)["end"],
        "tag": {"type": "definition", "text": "Dog", "kind": 5, "fullRange": {"start": a_range("Dog", 0)["start"], "end": lsp_position_at(a_text, class_body_end)}, "detail": "class Dog"}
    }), &mut lines);
    push(json!({
        "id": 105, "type": "vertex", "label": "range",
        "start": a_range("sound", 1)["start"], "end": a_range("sound", 1)["end"],
        "tag": {"type": "definition", "text": "sound", "kind": 6, "fullRange": a_range("sound", 1)}
    }), &mut lines);
    push(json!({
        "id": 103, "type": "vertex", "label": "range",
        "start": a_range("Dog", 1)["start"], "end": a_range("Dog", 1)["end"],
        "tag": {"type": "reference", "text": "Dog"}
    }), &mut lines);
    push(json!({
        "id": 110, "type": "vertex", "label": "range",
        "start": b_range("Dog", 0)["start"], "end": b_range("Dog", 0)["end"],
        "tag": {"type": "reference", "text": "Dog"}
    }), &mut lines);
    push(json!({
        "id": 111, "type": "vertex", "label": "range",
        "start": b_range("new", 0)["start"], "end": b_range("new", 0)["end"],
        "tag": {"type": "reference", "text": "debounce"}
    }), &mut lines);

    // Result sets and results.
    push(json!({"id": 200, "type": "vertex", "label": "resultSet"}), &mut lines);
    push(json!({"id": 201, "type": "vertex", "label": "definitionResult"}), &mut lines);
    push(json!({"id": 410, "type": "vertex", "label": "implementationResult"}), &mut lines);
    push(json!({
        "id": 400, "type": "vertex", "label": "hoverResult",
        "result": {"contents": [
            {"language": "typescript", "value": "class Dog"},
            {"kind": "markdown", "value": "**Dog** implements `Animal`."}
        ]}
    }), &mut lines);

    // Monikers and packages.
    push(json!({"id": 300, "type": "vertex", "label": "moniker", "scheme": "tsc", "identifier": "tsc:module:dog:Dog", "unique": "scheme", "kind": "export"}), &mut lines);
    push(json!({"id": 301, "type": "vertex", "label": "moniker", "scheme": "tsc", "identifier": "tsc:import:dog:Dog", "unique": "scheme", "kind": "import"}), &mut lines);
    push(json!({"id": 305, "type": "vertex", "label": "moniker", "scheme": "tsc", "identifier": "tsc:module:animals:Animal", "unique": "scheme", "kind": "export"}), &mut lines);
    push(json!({"id": 304, "type": "vertex", "label": "moniker", "scheme": "npm", "identifier": "npm:lodash:debounce", "unique": "global", "kind": "import"}), &mut lines);

    push(json!({
        "id": 303, "type": "vertex", "label": "packageInformation",
        "name": "@org/animals", "manager": "npm", "version": "1.2.3",
        "uri": "file:///proj/node_modules/@org/animals/package.json",
        "repository": {"type": "git", "url": "https://github.com/org/animals.git"}
    }), &mut lines);
    push(json!({
        "id": 307, "type": "vertex", "label": "packageInformation",
        "name": "lodash", "manager": "npm", "version": "4.17.21",
        "repository": {"type": "git", "url": "https://github.com/lodash/lodash.git"}
    }), &mut lines);
    push(json!({
        "id": 500, "type": "vertex", "label": "documentSymbolResult",
        "result": [{"id": 102, "children": [{"id": 105}]}]
    }), &mut lines);

    // Edges: contains (E1N uses inVs).
    push(json!({"id": 40, "type": "edge", "label": "contains", "outV": 2, "inVs": [10, 11]}), &mut lines);
    push(json!({"id": 4, "type": "edge", "label": "contains", "outV": 10, "inVs": [100, 102, 105, 103]}), &mut lines);
    push(json!({"id": 5, "type": "edge", "label": "contains", "outV": 11, "inVs": [110, 111]}), &mut lines);

    // next: range -> resultSet.
    push(json!({"id": 30, "type": "edge", "label": "next", "outV": 103, "inV": 200}), &mut lines);
    push(json!({"id": 31, "type": "edge", "label": "textDocument/definition", "outV": 200, "inV": 201}), &mut lines);
    push(json!({"id": 32, "type": "edge", "label": "item", "outV": 201, "inVs": [102], "shard": 10, "property": "definitions"}), &mut lines);

    // References result set for Dog listing both reference ranges.
    push(json!({"id": 202, "type": "vertex", "label": "referenceResult"}), &mut lines);
    push(json!({"id": 33, "type": "edge", "label": "textDocument/references", "outV": 200, "inV": 202}), &mut lines);
    push(json!({"id": 34, "type": "edge", "label": "item", "outV": 202, "inVs": [103, 110], "shard": 10, "property": "references"}), &mut lines);

    // Moniker edges and attach (import moniker attached to export moniker).
    push(json!({"id": 20, "type": "edge", "label": "moniker", "outV": 102, "inV": 300}), &mut lines);
    push(json!({"id": 21, "type": "edge", "label": "moniker", "outV": 110, "inV": 301}), &mut lines);
    push(json!({"id": 22, "type": "edge", "label": "moniker", "outV": 111, "inV": 304}), &mut lines);
    push(json!({"id": 23, "type": "edge", "label": "attach", "outV": 301, "inV": 300}), &mut lines);
    push(json!({"id": 26, "type": "edge", "label": "moniker", "outV": 100, "inV": 305}), &mut lines);

    // packageInformation edges.
    push(json!({"id": 24, "type": "edge", "label": "packageInformation", "outV": 305, "inV": 303}), &mut lines);
    push(json!({"id": 25, "type": "edge", "label": "packageInformation", "outV": 304, "inV": 307}), &mut lines);

    // Hover, implementation, documentSymbol edges.
    push(json!({"id": 27, "type": "edge", "label": "textDocument/hover", "outV": 102, "inV": 400}), &mut lines);
    push(json!({"id": 28, "type": "edge", "label": "textDocument/implementation", "outV": 100, "inV": 410}), &mut lines);
    push(json!({"id": 29, "type": "edge", "label": "item", "outV": 410, "inVs": [102], "shard": 10, "property": "implementations"}), &mut lines);
    push(json!({"id": 36, "type": "edge", "label": "textDocument/documentSymbol", "outV": 10, "inV": 500}), &mut lines);

    let text = format!("{}\n", lines.join("\n"));
    (text, json!({"animal_uri": "file:///proj/src/a.ts"}))
}
