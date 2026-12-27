#![allow(dead_code, clippy::field_reassign_with_default)]

use protobuf::MessageField;
use scip::types::{
    symbol_information, Document, Metadata, Occurrence, PositionEncoding, Signature,
    SymbolInformation, SyntaxKind, TextEncoding, ToolInfo,
};

pub const CALLER_SYM: &str = "rust-analyzer cargo app 1.0.0 app/caller_entry().";
pub const DEP_SYM: &str = "rust-analyzer cargo dep_crate 9.9.9 dep_crate/helpers/run_helper().";
pub const OTHER_SYM: &str = "rust-analyzer cargo app 1.0.0 util/math/target_calc().";

pub const CALLER_TEXT: &str =
    "pub fn caller_entry() {\n    let x = run_helper(1);\n    let y = target_calc(x);\n}\n";
pub const OTHER_TEXT: &str = "pub fn target_calc(v: i32) -> i32 { v }\n";

pub fn span_at(text: &str, byte_offset: usize, byte_len: usize) -> Vec<i32> {
    let before = &text[..byte_offset];
    let line = before.matches('\n').count() as i32;
    let line_start = before.rfind('\n').map(|i| i + 1).unwrap_or(0);
    let sc = (byte_offset - line_start) as i32;
    vec![line, sc, sc + byte_len as i32]
}

pub fn span_of(text: &str, needle: &str, nth: usize) -> Vec<i32> {
    let mut pos = 0usize;
    let mut abs = 0usize;
    for _ in 0..=nth {
        abs = pos + text[pos..].find(needle).expect("needle in span_of");
        pos = abs + needle.len().max(1);
    }
    span_at(text, abs, needle.len())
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

fn si(symbol: &str, kind: symbol_information::Kind, display: &str) -> SymbolInformation {
    SymbolInformation {
        symbol: symbol.to_string(),
        kind: kind.into(),
        display_name: display.to_string(),
        ..Default::default()
    }
}

pub fn caller_symbol_info() -> SymbolInformation {
    let mut s = si(CALLER_SYM, symbol_information::Kind::Function, "caller_entry");
    s.documentation = vec!["Entry point that calls cross-package and cross-file functions.".to_string()];
    s.signature_documentation = MessageField::some(Signature {
        language: "rust".to_string(),
        text: "pub fn caller_entry()".to_string(),
        occurrences: Vec::new(),
        special_fields: protobuf::SpecialFields::default(),
    });
    s
}

pub fn build_cross_pkg_index(include_text: bool) -> scip::types::Index {
    // Multi-line [startLine, startChar, endLine, endChar]: `}` on line 3 at col 0..1.
    let caller_enclosing = vec![0, 0, 3, 1];
    let mut def_caller = occ(CALLER_SYM, span_of(CALLER_TEXT, "caller_entry", 0), 0x1);
    def_caller.enclosing_range = caller_enclosing;

    let ref_dep = occ(DEP_SYM, span_of(CALLER_TEXT, "run_helper", 0), 0x8);
    let ref_other = occ(OTHER_SYM, span_of(CALLER_TEXT, "target_calc", 0), 0x8);

    let x_def_off = CALLER_TEXT.find("let x =").unwrap() + 4;
    let local_def = occ("local 1", span_at(CALLER_TEXT, x_def_off, 1), 0x1);
    let mut local_si = si("local 1", symbol_information::Kind::Variable, "x");
    local_si.enclosing_symbol = CALLER_SYM.to_string();

    let x_ref_off = CALLER_TEXT.find("target_calc(x)").unwrap() + "target_calc(".len();
    let local_ref = occ("local 1", span_at(CALLER_TEXT, x_ref_off, 1), 0x8);

    let doc1 = Document {
        relative_path: "src/app/main.rs".to_string(),
        language: "rust".to_string(),
        position_encoding: PositionEncoding::UTF8CodeUnitOffsetFromLineStart.into(),
        text: if include_text { CALLER_TEXT.to_string() } else { String::new() },
        symbols: vec![caller_symbol_info(), local_si],
        occurrences: vec![def_caller, ref_dep, ref_other, local_def, local_ref],
        ..Default::default()
    };

    let mut target_si = si(OTHER_SYM, symbol_information::Kind::Function, "target_calc");
    target_si.documentation = vec!["Target in a different file of the same package".to_string()];
    target_si.relationships = vec![scip::types::Relationship {
        symbol: DEP_SYM.to_string(),
        is_implementation: true,
        is_reference: false,
        is_type_definition: false,
        is_definition: false,
        special_fields: protobuf::SpecialFields::default(),
    }];

    let doc2 = Document {
        relative_path: "src/util/math.rs".to_string(),
        language: "rust".to_string(),
        position_encoding: PositionEncoding::UTF8CodeUnitOffsetFromLineStart.into(),
        text: if include_text { OTHER_TEXT.to_string() } else { String::new() },
        symbols: vec![target_si],
        occurrences: vec![occ(OTHER_SYM, span_of(OTHER_TEXT, "target_calc", 0), 0x1)],
        ..Default::default()
    };

    let mut dep_si = si(DEP_SYM, symbol_information::Kind::Function, "run_helper");
    dep_si.documentation = vec!["External package helper".to_string()];

    scip::types::Index {
        metadata: MessageField::some(Metadata {
            version: scip::types::ProtocolVersion::UnspecifiedProtocolVersion.into(),
            project_root: "file:///repo".to_string(),
            text_document_encoding: TextEncoding::UTF8.into(),
            tool_info: MessageField::some(ToolInfo {
                name: "rust-analyzer".to_string(),
                version: "0.4.0".to_string(),
                arguments: Vec::new(),
                ..Default::default()
            }),
            ..Default::default()
        }),
        documents: vec![doc1, doc2],
        external_symbols: vec![dep_si],
        ..Default::default()
    }
}

pub fn encode_scip(idx: &scip::types::Index) -> Vec<u8> {
    protobuf::Message::write_to_bytes(idx).expect("write SCIP protobuf")
}

pub fn load_normalized_scip(idx: &scip::types::Index, retain_text: bool) -> indexio_scip::LoadOutput {
    let bytes = encode_scip(idx);
    let mut opts = indexio_scip::ReadOptions::default();
    opts.retain_source_text = retain_text;
    indexio_scip::read_scip_bytes(&bytes, &opts).expect("read SCIP")
}

pub const WS_CALLER_SYM: &str = "rust-analyzer cargo app 1.0.0 app/caller_entry().";
pub const WS_DEP_SYM: &str = "rust-analyzer cargo dep_crate 9.9.9 dep_crate/helpers/run_helper().";
pub const WS_MATH_SYM: &str = "rust-analyzer cargo app 1.0.0 util/math/target_calc().";
pub const WS_EXT_ONLY_SYM: &str = "rust-analyzer cargo ext_pkg 5.0.0 ext_pkg/remote_only().";

pub const WS_CALLER_TEXT: &str = "pub fn caller_entry() {\n    run_helper(1);\n    target_calc(2);\n    remote_only(3);\n}\n";
pub const WS_MATH_TEXT: &str = "pub fn target_calc(v: i32) -> i32 { v * 2 }\n";
pub const WS_DEP_TEXT: &str = "pub fn run_helper(x: i32) -> i32 { x + 1 }\n";

/// Three-package workspace SCIP index: caller in `app`, `run_helper` defined in
/// cross-package `dep_crate` source also indexed, `target_calc` in another file,
/// and `remote_only` in external `ext_pkg` not indexed (ref_keys only).
pub fn build_workspace_scip(include_text: bool) -> scip::types::Index {
    let mk_si = |key: &str, name: &str, doc: &str| SymbolInformation {
        symbol: key.to_string(),
        display_name: name.to_string(),
        kind: symbol_information::Kind::Function.into(),
        documentation: if doc.is_empty() { Vec::new() } else { vec![doc.to_string()] },
        ..Default::default()
    };

    let mut def_caller = occ(WS_CALLER_SYM, span_of(WS_CALLER_TEXT, "caller_entry", 0), 1);
    def_caller.enclosing_range = vec![0, 0, 4, 1];

    let d1 = Document {
        relative_path: "src/app/main.rs".to_string(),
        language: "rust".to_string(),
        position_encoding: PositionEncoding::UTF8CodeUnitOffsetFromLineStart.into(),
        text: if include_text { WS_CALLER_TEXT.to_string() } else { String::new() },
        symbols: vec![mk_si(WS_CALLER_SYM, "caller_entry", "Caller entry point")],
        occurrences: vec![
            def_caller,
            occ(WS_DEP_SYM, span_of(WS_CALLER_TEXT, "run_helper", 0), 8),
            occ(WS_MATH_SYM, span_of(WS_CALLER_TEXT, "target_calc", 0), 8),
            occ(WS_EXT_ONLY_SYM, span_of(WS_CALLER_TEXT, "remote_only", 0), 8),
        ],
        ..Default::default()
    };

    let mut def_math = occ(WS_MATH_SYM, span_of(WS_MATH_TEXT, "target_calc", 0), 1);
    def_math.enclosing_range = vec![0, 0, 0, WS_MATH_TEXT.len() as i32 - 1];
    let d2 = Document {
        relative_path: "src/util/math.rs".to_string(),
        language: "rust".to_string(),
        position_encoding: PositionEncoding::UTF8CodeUnitOffsetFromLineStart.into(),
        text: if include_text { WS_MATH_TEXT.to_string() } else { String::new() },
        symbols: vec![mk_si(WS_MATH_SYM, "target_calc", "Math target")],
        occurrences: vec![def_math],
        ..Default::default()
    };

    let mut def_dep = occ(WS_DEP_SYM, span_of(WS_DEP_TEXT, "run_helper", 0), 1);
    def_dep.enclosing_range = vec![0, 0, 0, WS_DEP_TEXT.len() as i32 - 1];
    let d3 = Document {
        relative_path: "src/dep/lib.rs".to_string(),
        language: "rust".to_string(),
        position_encoding: PositionEncoding::UTF8CodeUnitOffsetFromLineStart.into(),
        text: if include_text { WS_DEP_TEXT.to_string() } else { String::new() },
        symbols: vec![mk_si(WS_DEP_SYM, "run_helper", "External package helper")],
        occurrences: vec![def_dep],
        ..Default::default()
    };

    let ext_si = mk_si(WS_EXT_ONLY_SYM, "remote_only", "External-only package function");

    scip::types::Index {
        metadata: MessageField::some(Metadata {
            version: scip::types::ProtocolVersion::UnspecifiedProtocolVersion.into(),
            project_root: "file:///repo".to_string(),
            text_document_encoding: TextEncoding::UTF8.into(),
            tool_info: MessageField::some(ToolInfo {
                name: "rust-analyzer".to_string(),
                version: "0.4.0".to_string(),
                arguments: Vec::new(),
                ..Default::default()
            }),
            ..Default::default()
        }),
        documents: vec![d1, d2, d3],
        external_symbols: vec![ext_si],
        ..Default::default()
    }
}

pub fn load_workspace_normalized(include_text: bool) -> indexio_scip::LoadOutput {
    load_normalized_scip(&build_workspace_scip(include_text), include_text)
}
