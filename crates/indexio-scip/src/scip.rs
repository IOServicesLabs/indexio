use std::io::Read;

use protobuf::{CodedInputStream, Enum, Message};
use scip::types::{
    occurrence, symbol_information, Document, Metadata, Occurrence,
    PositionEncoding as ProtoPositionEncoding, SyntaxKind, TextEncoding,
};

use crate::builder::{FileInput, IndexBuilder, SymbolInput};
use crate::diagnostic::{codes, DiagnosticSeverity};
use crate::error::LoadError;
use crate::io_util::BoundedReader;
use crate::limits::{truncate_str, ReadOptions};
use crate::model::{
    DescriptorSuffix, LoadOutput, OccurrenceRecord, OccurrenceRole, PositionEncoding,
    ScipSymbol, SignatureReference, SourceRange, SymbolKind, SymbolLocation,
    SymbolRelationship, ToolInfo,
};
use crate::range::{convert_range, validate_coords, LineIndex};
use crate::symbol::{
    descriptor_display_name, fallback_scip_symbol_key, local_scip_symbol_key, parse_scip_symbol,
    scip_parent_key, scip_symbol_key,
};

const ROLE_DEFINITION: u32 = 0x1;
const ROLE_IMPORT: u32 = 0x2;
const ROLE_WRITE_ACCESS: u32 = 0x4;
const ROLE_READ_ACCESS: u32 = 0x8;
const ROLE_GENERATED: u32 = 0x10;
const ROLE_TEST: u32 = 0x20;
const ROLE_FORWARD_DEFINITION: u32 = 0x40;
const KNOWN_ROLE_MASK: u32 = 0x7F;



pub(crate) fn read_scip_from_slice(
    bytes: &[u8],
    options: ReadOptions,
) -> Result<LoadOutput, LoadError> {
    if bytes.len() as u64 > options.limits.max_input_bytes {
        return Err(LoadError::InputTooLarge {
            limit: options.limits.max_input_bytes,
        });
    }
    let mut cis = CodedInputStream::from_bytes(bytes);
    let _ = cis.push_limit(bytes.len() as u64);
    run_scip_stream(&mut cis, options)
}

pub(crate) fn read_scip_from_reader<R: Read>(
    reader: R,
    options: ReadOptions,
) -> Result<LoadOutput, LoadError> {
    let limit = options.limits.max_input_bytes;
    let mut bounded = BoundedReader::new(reader, limit);
    let result = {
        let mut cis = CodedInputStream::new(&mut bounded);
        let _ = cis.push_limit(limit);
        run_scip_stream(&mut cis, options)
    };
    if !bounded.exceeded {
        let mut extra = [0u8; 1];
        let _ = bounded.read(&mut extra);
    }
    if bounded.exceeded {
        return Err(LoadError::InputTooLarge { limit });
    }
    result
}

pub(crate) fn blake3_hex16(bytes: &[u8]) -> String {
    let hash = blake3::hash(bytes);
    let bytes = &hash.as_bytes()[..16];
    let mut s = String::with_capacity(32);
    for b in bytes {
        s.push_str(&format!("{b:02x}"));
    }
    s
}

enum LenDelimError {
    Oversized(u64),
    Malformed(String),
    TruncatedOuter(String),
}

fn skip_len_delimited_bytes(
    cis: &mut CodedInputStream<'_>,
    mut len: u64,
) -> Result<(), LenDelimError> {
    while len > 0 {
        let chunk = len.min(1 << 20) as u32;
        cis.skip_raw_bytes(chunk).map_err(|e| {
            LenDelimError::TruncatedOuter(format!("failed to skip {len} remaining bytes: {e}"))
        })?;
        len -= chunk as u64;
    }
    Ok(())
}

fn skip_field_body(cis: &mut CodedInputStream<'_>) -> Result<(), LenDelimError> {
    let len = cis.read_raw_varint64().map_err(|e| {
        LenDelimError::TruncatedOuter(format!("cannot read length varint: {e}"))
    })?;
    skip_len_delimited_bytes(cis, len)
}

fn decode_len_delimited<M: Message>(
    cis: &mut CodedInputStream<'_>,
    max_bytes: u64,
) -> Result<M, LenDelimError> {
    let len = cis
        .read_raw_varint64()
        .map_err(|e| LenDelimError::TruncatedOuter(format!("cannot read length varint: {e}")))?;
    if len > max_bytes {
        skip_len_delimited_bytes(cis, len)?;
        return Err(LenDelimError::Oversized(len));
    }
    let old_limit = cis.push_limit(len).map_err(|e| {
        LenDelimError::TruncatedOuter(format!("cannot push submessage limit {len}: {e}"))
    })?;
    let mut msg = M::new();
    let res = msg.merge_from(cis).and_then(|_| msg.check_initialized());
    match res {
        Ok(()) => {
            cis.pop_limit(old_limit);
            Ok(msg)
        }
        Err(e) => {
            let rem = cis.bytes_until_limit();
            let skip_res = if rem > 0 && rem != u64::MAX {
                skip_len_delimited_bytes(cis, rem)
            } else {
                Ok(())
            };
            cis.pop_limit(old_limit);
            match skip_res {
                Ok(()) => Err(LenDelimError::Malformed(e.to_string())),
                Err(other) => Err(other),
            }
        }
    }
}

fn handle_len_delim_err(
    b: &mut IndexBuilder,
    err: LenDelimError,
    record_label: &str,
    kind_desc: &str,
) -> bool {
    match err {
        LenDelimError::Oversized(len) => {
            b.truncated = true;
            b.diag.emit(
                DiagnosticSeverity::Error,
                codes::LIMIT_SUBMESSAGE_BYTES,
                format!(
                    "{kind_desc} submessage of {len} bytes exceeds max_submessage_bytes ({}); skipped",
                    b.options.limits.max_submessage_bytes
                ),
                None,
                Some(record_label.to_string()),
            );
            false
        }
        LenDelimError::Malformed(msg) => {
            b.truncated = true;
            b.diag.error(
                codes::SCIP_MALFORMED_SUBMESSAGE,
                format!("malformed {kind_desc} protobuf payload: {msg}"),
                None,
                Some(record_label.to_string()),
            );
            false
        }
        LenDelimError::TruncatedOuter(msg) => {
            b.truncated = true;
            b.diag.error(
                codes::SCIP_MALFORMED_SUBMESSAGE,
                format!("truncated outer SCIP stream at {kind_desc}: {msg}; stopping stream"),
                None,
                Some(record_label.to_string()),
            );
            true
        }
    }
}

fn run_scip_stream(
    cis: &mut CodedInputStream<'_>,
    options: ReadOptions,
) -> Result<LoadOutput, LoadError> {
    let mut b = IndexBuilder::new(crate::model::IndexFormat::Scip, options);
    let mut metadata_seen = false;
    let mut documents_seen = 0u64;
    let mut documents_ingested = 0u64;
    let mut external_infos = Vec::new();
    let mut doc_ordinal = 0usize;
    let mut external_ordinal = 0usize;
    let mut stop = false;

    while !stop {
        let tag = match cis.read_raw_tag_or_eof() {
            Ok(Some(t)) => t,
            Ok(None) => break,
            Err(e) => {
                b.diag.error(
                    codes::SCIP_MALFORMED_SUBMESSAGE,
                    format!("top-level protobuf tag decode failed; stopping stream: {e}"),
                    None,
                    None,
                );
                b.truncated = true;
                break;
            }
        };
        let field_number = tag >> 3;
        let wire_num = (tag & 7) as u32;
        if field_number == 0 || field_number > 0x1fff_ffff || wire_num > 5 {
            b.diag.error(
                codes::SCIP_MALFORMED_SUBMESSAGE,
                format!("invalid top-level protobuf tag {tag}; stopping stream"),
                None,
                None,
            );
            b.truncated = true;
            break;
        }

        if field_number != 1 && field_number != 2 && field_number != 3 {
            if protobuf::rt::skip_field_for_tag(tag, cis).is_err() {
                b.diag.error(
                    codes::SCIP_MALFORMED_SUBMESSAGE,
                    "failed to skip unknown top-level protobuf field; stopping stream".to_string(),
                    None,
                    Some(format!("field {field_number}")),
                );
                b.truncated = true;
                break;
            }
            continue;
        }

        if wire_num != 2 {
            b.diag.warning(
                codes::SCIP_WRONG_WIRE_TYPE,
                format!("expected length-delimited wire type 2 for field {field_number}, got {wire_num}"),
                None,
                Some(format!("field {field_number}")),
            );
            if protobuf::rt::skip_field_for_tag(tag, cis).is_err() {
                b.truncated = true;
                break;
            }
            continue;
        }

        let record_label = match field_number {
            1 => "metadata".to_string(),
            2 => {
                let s = format!("documents[{doc_ordinal}]");
                doc_ordinal += 1;
                s
            }
            _ => {
                let s = format!("external_symbols[{external_ordinal}]");
                external_ordinal += 1;
                s
            }
        };

        if field_number == 2 {
            documents_seen += 1;
            if (documents_ingested as usize) >= b.options.limits.max_documents {
                b.truncated = true;
                b.diag.emit(
                    DiagnosticSeverity::Warning,
                    codes::LIMIT_COUNT,
                    format!(
                        "document limit of {} reached; further documents skipped",
                        b.options.limits.max_documents
                    ),
                    None,
                    None,
                );
                if let Err(e) = skip_field_body(cis) {
                    handle_len_delim_err(&mut b, e, &record_label, "Document");
                    break;
                }
                continue;
            }
        } else if field_number == 3
            && external_infos.len() >= b.options.limits.max_external_symbols
        {
            b.truncated = true;
            b.diag.emit(
                DiagnosticSeverity::Warning,
                codes::LIMIT_COUNT,
                format!(
                    "external symbol limit of {} reached; further external symbols skipped",
                    b.options.limits.max_external_symbols
                ),
                None,
                None,
            );
            if let Err(e) = skip_field_body(cis) {
                handle_len_delim_err(&mut b, e, &record_label, "SymbolInformation");
                break;
            }
            continue;
        }

        match field_number {
            1 => match decode_len_delimited::<Metadata>(cis, b.options.limits.max_submessage_bytes) {
                Ok(meta) => {
                    if metadata_seen {
                        b.diag.warning(
                            codes::SCIP_DUPLICATE_METADATA,
                            "multiple Metadata messages in Index; keeping first metadata",
                            None,
                            Some(record_label),
                        );
                    } else {
                        metadata_seen = true;
                        apply_metadata(&mut b, meta);
                    }
                }
                Err(e) => {
                    stop = handle_len_delim_err(&mut b, e, &record_label, "Metadata");
                }
            },
            2 => match decode_len_delimited::<Document>(cis, b.options.limits.max_submessage_bytes) {
                Ok(doc) => {
                    documents_ingested += 1;
                    normalize_document(&mut b, doc, &record_label);
                }
                Err(e) => {
                    stop = handle_len_delim_err(&mut b, e, &record_label, "Document");
                }
            },
            _ => match decode_len_delimited::<scip::types::SymbolInformation>(
                cis,
                b.options.limits.max_submessage_bytes,
            ) {
                Ok(si) => external_infos.push(si),
                Err(e) => {
                    stop = handle_len_delim_err(&mut b, e, &record_label, "SymbolInformation");
                }
            },
        }
    }

    external_infos.sort_by(|a, c| {
        a.symbol
            .cmp(&c.symbol)
            .then_with(|| a.kind.value().cmp(&c.kind.value()))
            .then_with(|| a.documentation.join("\n\n").cmp(&c.documentation.join("\n\n")))
    });
    for (idx, si) in external_infos.iter().enumerate() {
        let record = format!("external_symbols[{idx}]");
        apply_symbol_information(&mut b, si, None, &record);
    }

    b.documents_seen_hint = Some(documents_seen);
    let mut out = b.finish();
    out.index.stats.documents_seen = documents_seen;
    out.index.stats.documents_ingested = documents_ingested;
    Ok(out)
}

fn apply_metadata(b: &mut IndexBuilder, meta: Metadata) {
    let v = meta.version.value();
    b.metadata.protocol_version = Some(if v == 0 {
        "UnspecifiedProtocolVersion".to_string()
    } else {
        format!("unknown({v})")
    });
    if v != 0 {
        b.diag.warning(
            codes::SCIP_UNKNOWN_PROTOCOL_VERSION,
            format!("unknown SCIP ProtocolVersion value {v}; continuing best-effort"),
            None,
            None,
        );
    }
    if let Some(ti) = meta.tool_info.as_ref() {
        let name = b.string_cap(&ti.name, "tool name");
        let version = if ti.version.is_empty() {
            None
        } else {
            Some(b.string_cap(&ti.version, "tool version"))
        };
        let mut arguments = Vec::with_capacity(ti.arguments.len().min(1024));
        for a in ti.arguments.iter().take(1024) {
            arguments.push(b.string_cap(a, "tool argument"));
        }
        b.set_tool(ToolInfo {
            name,
            version,
            arguments,
        });
    }
    if !meta.project_root.is_empty() {
        b.metadata.project_root = Some(b.string_cap(&meta.project_root, "project_root"));
    }
    b.metadata.text_document_encoding = match meta.text_document_encoding.enum_value() {
        Ok(TextEncoding::UTF8) => Some("UTF8".to_string()),
        Ok(TextEncoding::UTF16) => Some("UTF16".to_string()),
        Ok(TextEncoding::UnspecifiedTextEncoding) => None,
        Err(v) => {
            b.diag.warning(
                codes::SCIP_UNKNOWN_TEXT_ENCODING,
                format!("unknown SCIP TextEncoding value {v}"),
                None,
                None,
            );
            Some(format!("unknown({v})"))
        }
    };
}

fn validate_scip_relative_path(path: &str) -> Result<(), String> {
    if path.is_empty() {
        return Err("relative_path is empty".to_string());
    }
    if path.starts_with('/') {
        return Err("relative_path must not start with '/'".to_string());
    }
    if path.contains('\\') {
        return Err("relative_path must use '/' separators, not '\\'".to_string());
    }
    if path.ends_with('/') {
        return Err("relative_path must not end with '/'".to_string());
    }
    for comp in path.split('/') {
        if comp.is_empty() {
            return Err("relative_path contains an empty path component ('//')".to_string());
        }
        if comp == "." || comp == ".." {
            return Err(format!("relative_path contains disallowed component '{comp}'"));
        }
    }
    Ok(())
}

fn map_position_encoding(b: &mut IndexBuilder, doc: &Document, path: &str) -> PositionEncoding {
    match doc.position_encoding.enum_value() {
        Ok(ProtoPositionEncoding::UTF8CodeUnitOffsetFromLineStart) => PositionEncoding::Utf8,
        Ok(ProtoPositionEncoding::UTF16CodeUnitOffsetFromLineStart) => PositionEncoding::Utf16,
        Ok(ProtoPositionEncoding::UTF32CodeUnitOffsetFromLineStart) => PositionEncoding::Utf32,
        Ok(ProtoPositionEncoding::UnspecifiedPositionEncoding) => {
            b.diag.info(
                codes::SCIP_UNSPECIFIED_POSITION_ENCODING,
                "position_encoding unspecified; interpreting columns as UTF-8 bytes",
                Some(path.to_string()),
                None,
            );
            PositionEncoding::Utf8
        }
        Err(v) => {
            b.diag.warning(
                codes::SCIP_UNKNOWN_POSITION_ENCODING,
                format!("unknown PositionEncoding value {v}; interpreting columns as UTF-8 bytes"),
                Some(path.to_string()),
                None,
            );
            PositionEncoding::Utf8
        }
    }
}

fn normalize_document(b: &mut IndexBuilder, mut doc: Document, record_label: &str) {
    let raw_path = b.string_cap(&doc.relative_path, "relative_path");
    if let Err(reason) = validate_scip_relative_path(&raw_path) {
        b.diag.warning(
            codes::SCIP_INVALID_PATH,
            reason,
            Some(raw_path.clone()),
            Some(record_label.to_string()),
        );
    }
    let path = if raw_path.is_empty() {
        format!("<missing-relative-path-{}>", record_label)
    } else {
        raw_path
    };

    let encoding = map_position_encoding(b, &doc, &path);

    if doc.text.len() > b.options.limits.max_embedded_text_bytes {
        b.diag.warning(
            codes::LIMIT_SUBMESSAGE_BYTES,
            format!(
                "embedded text length {} exceeds max_embedded_text_bytes ({}); positions kept without text conversion",
                doc.text.len(),
                b.options.limits.max_embedded_text_bytes
            ),
            Some(path.clone()),
            Some(record_label.to_string()),
        );
        doc.text.clear();
    }

    let has_text = !doc.text.is_empty();
    let blob_id = if has_text {
        Some(blake3_hex16(doc.text.as_bytes()))
    } else {
        None
    };
    let byte_len = if has_text {
        Some(doc.text.len() as u64)
    } else {
        None
    };
    let line_index = if has_text {
        Some(LineIndex::new(&doc.text))
    } else {
        None
    };
    let line_count = line_index.as_ref().map(LineIndex::line_count_u32);

    if line_index.is_none() && encoding != PositionEncoding::Utf8 {
        b.diag.info(
            codes::SCIP_POSITION_WITHOUT_TEXT,
            "UTF-16/UTF-32 position encoding without embedded text; columns kept in native code units",
            Some(path.clone()),
            None,
        );
    }

    b.add_file_metadata(FileInput {
        path: path.clone(),
        uri: None,
        language: doc.language.clone(),
        position_encoding: encoding,
        text: if b.options.retain_source_text && has_text {
            Some(doc.text.clone())
        } else {
            None
        },
        blob_id,
        line_count,
        byte_len,
        skipped_syntax_only: 0,
    });

    let max_syms = b.options.limits.max_symbols_per_document;
    if doc.symbols.len() > max_syms {
        b.mark_file_truncated(&path);
        b.diag.emit(
            DiagnosticSeverity::Warning,
            codes::LIMIT_COUNT,
            format!(
                "SymbolInformation count {} exceeds max_symbols_per_document {max_syms}; truncated",
                doc.symbols.len()
            ),
            Some(path.clone()),
            Some(record_label.to_string()),
        );
    }
    let line_src = line_index.as_ref().map(|li| (doc.text.as_str(), li));
    for (si_idx, si) in doc.symbols.iter().take(max_syms).enumerate() {
        let rec = format!("{record_label}.symbols[{si_idx}]");
        apply_symbol_information(b, si, Some((&path, line_src, encoding)), &rec);
    }

    let mut skipped_syntax_only = 0u64;
    for (occ_idx, occ) in doc.occurrences.iter().enumerate() {
        let rec = format!("{record_label}.occurrences[{occ_idx}]");
        let range = match normalize_occ_range(b, occ, encoding, line_src, &path, &rec) {
            Some(r) => r,
            None => continue,
        };
        let roles = build_roles(b, occ.symbol_roles, &path, &rec);

        if occ.symbol.is_empty() && !b.options.include_syntax_only_occurrences {
            skipped_syntax_only += 1;
            continue;
        }

        let enclosing_range =
            normalize_enclosing_range(b, occ, encoding, line_src, &path, &rec);
        let override_documentation =
            cap_documentation(b, &occ.override_documentation, &path, &rec);
        let syntax_kind = match occ.syntax_kind.enum_value() {
            Ok(SyntaxKind::UnspecifiedSyntaxKind) => None,
            Ok(k) => Some(format!("{k:?}")),
            Err(v) => Some(format!("unknown({v})")),
        };

        if occ.symbol.is_empty() {
            b.add_occurrence(
                &path,
                OccurrenceRecord {
                    symbol_key: String::new(),
                    range,
                    enclosing_range,
                    roles,
                    override_documentation,
                    syntax_kind,
                },
            );
            continue;
        }

        let raw_symbol = b.string_cap(&occ.symbol, "occurrence symbol");
        let (key, parsed) = resolve_scip_key(&raw_symbol, Some(&path), Some(rec.as_str()), b);
        if let Some(p) = &parsed {
            b.enrich_symbol_once(SymbolInput {
                key: key.clone(),
                raw_symbol: raw_symbol.clone(),
                derived_name: descriptor_display_name(p),
                kind: suffix_fallback_kind(p),
                kind_rank: 2,
                scip_symbol: Some(p.clone()),
                ..Default::default()
            });
        } else {
            b.ensure_symbol_stub(&key, &raw_symbol, None);
        }

        if roles.is_definition {
            b.add_definition_location(
                &key,
                SymbolLocation {
                    path: path.clone(),
                    range,
                    full_range: enclosing_range,
                },
                false,
            );
        }
        if roles.is_forward_definition {
            b.add_definition_location(
                &key,
                SymbolLocation {
                    path: path.clone(),
                    range,
                    full_range: enclosing_range,
                },
                true,
            );
        }

        b.add_occurrence(
            &path,
            OccurrenceRecord {
                symbol_key: key,
                range,
                enclosing_range,
                roles,
                override_documentation,
                syntax_kind,
            },
        );
    }
    b.add_skipped_syntax_only(&path, skipped_syntax_only);
}

fn normalize_occ_range(
    b: &mut IndexBuilder,
    occ: &Occurrence,
    encoding: PositionEncoding,
    line_src: Option<(&str, &LineIndex)>,
    path: &str,
    rec: &str,
) -> Option<SourceRange> {
    let coords = match extract_range_coords(occ, false) {
        Ok(c) => c,
        Err(msg) => {
            b.diag.error(
                codes::SCIP_INVALID_RANGE,
                format!("invalid occurrence range: {msg}"),
                Some(path.to_string()),
                Some(rec.to_string()),
            );
            return None;
        }
    };
    match convert_range(coords, encoding, line_src) {
        Ok(r) => Some(r),
        Err(e) => {
            let code = if e.is_mid_codepoint() {
                codes::SCIP_POSITION_MID_CODEPOINT
            } else {
                codes::SCIP_RANGE_OUT_OF_BOUNDS
            };
            b.diag.error(
                code,
                format!("occurrence range position cannot be converted: {}", e.message()),
                Some(path.to_string()),
                Some(rec.to_string()),
            );
            None
        }
    }
}

fn normalize_enclosing_range(
    b: &mut IndexBuilder,
    occ: &Occurrence,
    encoding: PositionEncoding,
    line_src: Option<(&str, &LineIndex)>,
    path: &str,
    rec: &str,
) -> Option<SourceRange> {
    let has_enclosing = occ.typed_enclosing_range.is_some() || !occ.enclosing_range.is_empty();
    if !has_enclosing {
        return None;
    }
    let coords = match extract_range_coords(occ, true) {
        Ok(c) => c,
        Err(msg) => {
            b.diag.warning(
                codes::SCIP_INVALID_ENCLOSING_RANGE,
                format!("invalid enclosing range ignored: {msg}"),
                Some(path.to_string()),
                Some(rec.to_string()),
            );
            return None;
        }
    };
    match convert_range(coords, encoding, line_src) {
        Ok(r) => Some(r),
        Err(e) => {
            b.diag.warning(
                codes::SCIP_INVALID_ENCLOSING_RANGE,
                format!("enclosing range position ignored: {}", e.message()),
                Some(path.to_string()),
                Some(rec.to_string()),
            );
            None
        }
    }
}

fn extract_range_coords(occ: &Occurrence, enclosing: bool) -> Result<(u32, u32, u32, u32), String> {
    if !enclosing {
        if let Some(tr) = &occ.typed_range {
            match tr {
                occurrence::Typed_range::SingleLineRange(r) => {
                    return validate_coords(
                        r.line as i64,
                        r.start_character as i64,
                        r.line as i64,
                        r.end_character as i64,
                    );
                }
                occurrence::Typed_range::MultiLineRange(r) => {
                    return validate_coords(
                        r.start_line as i64,
                        r.start_character as i64,
                        r.end_line as i64,
                        r.end_character as i64,
                    );
                }
                _ => {}
            }
        }
    } else if let Some(te) = &occ.typed_enclosing_range {
        match te {
            occurrence::Typed_enclosing_range::SingleLineEnclosingRange(r) => {
                return validate_coords(
                    r.line as i64,
                    r.start_character as i64,
                    r.line as i64,
                    r.end_character as i64,
                );
            }
            occurrence::Typed_enclosing_range::MultiLineEnclosingRange(r) => {
                return validate_coords(
                    r.start_line as i64,
                    r.start_character as i64,
                    r.end_line as i64,
                    r.end_character as i64,
                );
            }
            _ => {}
        }
    }

    let flat: &[i32] = if enclosing {
        &occ.enclosing_range
    } else {
        &occ.range
    };
    match flat.len() {
        3 => validate_coords(
            flat[0] as i64,
            flat[1] as i64,
            flat[0] as i64,
            flat[2] as i64,
        ),
        4 => validate_coords(
            flat[0] as i64,
            flat[1] as i64,
            flat[2] as i64,
            flat[3] as i64,
        ),
        n => Err(format!("packed range must have 3 or 4 integers, got {n}")),
    }
}

fn build_roles(b: &mut IndexBuilder, raw_roles: i32, path: &str, rec: &str) -> OccurrenceRole {
    let bits = raw_roles as u32;
    if bits & !KNOWN_ROLE_MASK != 0 {
        b.diag.info(
            codes::SCIP_UNKNOWN_ROLE_BITS,
            format!("unknown SymbolRole bit(s) set: 0x{:x}", bits & !KNOWN_ROLE_MASK),
            Some(path.to_string()),
            Some(rec.to_string()),
        );
    }
    let is_def = bits & ROLE_DEFINITION != 0;
    let is_fwd = bits & ROLE_FORWARD_DEFINITION != 0;
    OccurrenceRole {
        is_definition: is_def,
        is_reference: !is_def && !is_fwd,
        is_declaration: is_fwd,
        is_import: bits & ROLE_IMPORT != 0,
        is_write: bits & ROLE_WRITE_ACCESS != 0,
        is_read: bits & ROLE_READ_ACCESS != 0,
        is_generated: bits & ROLE_GENERATED != 0,
        is_test: bits & ROLE_TEST != 0,
        is_forward_definition: is_fwd,
        raw_symbol_roles: raw_roles,
    }
}

fn cap_documentation(
    b: &mut IndexBuilder,
    docs: &[String],
    path: &str,
    rec: &str,
) -> Vec<String> {
    let max_items = b.options.limits.max_documentation_items;
    let max_bytes = b.options.limits.max_documentation_bytes_per_symbol;
    let mut out = Vec::new();
    let mut bytes = 0usize;
    let mut limited = false;
    for d in docs {
        if d.is_empty() {
            continue;
        }
        if out.len() >= max_items || bytes + d.len() > max_bytes {
            limited = true;
            break;
        }
        bytes += d.len();
        out.push(d.clone());
    }
    if limited {
        b.diag.emit(
            DiagnosticSeverity::Warning,
            codes::LIMIT_DOCUMENTATION_TRUNCATED,
            format!("occurrence documentation truncated to {max_items} items / {max_bytes} bytes"),
            Some(path.to_string()),
            Some(rec.to_string()),
        );
    }
    out
}

fn resolve_scip_key(
    raw: &str,
    doc_path: Option<&str>,
    record: Option<&str>,
    b: &mut IndexBuilder,
) -> (String, Option<ScipSymbol>) {
    match parse_scip_symbol(raw) {
        Ok(p) => {
            let scope = doc_path.unwrap_or("<external>");
            let key = if p.is_local {
                local_scip_symbol_key(p.local_id.as_deref().unwrap_or(""), scope)
            } else {
                scip_symbol_key(raw, &p, scope)
            };
            (key, Some(p))
        }
        Err(reason) => {
            if let Some(rec) = record {
                let preview = truncate_str(raw, 120).0.to_string();
                b.diag.warning(
                    codes::SCIP_MALFORMED_SYMBOL,
                    format!("malformed SCIP symbol {preview:?}: {reason}"),
                    doc_path.map(str::to_string),
                    Some(rec.to_string()),
                );
            }
            let scope = doc_path.unwrap_or("<external>");
            (fallback_scip_symbol_key(raw, scope), None)
        }
    }
}

fn suffix_fallback_kind(sym: &ScipSymbol) -> SymbolKind {
    sym.descriptors
        .iter()
        .rev()
        .find(|d| d.suffix != DescriptorSuffix::Parameter)
        .map(|d| match d.suffix {
            DescriptorSuffix::Namespace => SymbolKind::Namespace,
            DescriptorSuffix::Type => SymbolKind::Type,
            DescriptorSuffix::Method => SymbolKind::Method,
            DescriptorSuffix::Macro => SymbolKind::Macro,
            _ => SymbolKind::Unknown,
        })
        .unwrap_or(SymbolKind::Unknown)
}

fn map_scip_kind(v: i32) -> (SymbolKind, String, bool) {
    use symbol_information::Kind as K;
    let mapped = match v {
        x if x == K::AbstractMethod as i32 => Some(SymbolKind::AbstractMethod),
        x if x == K::Accessor as i32 => Some(SymbolKind::Accessor),
        x if x == K::Array as i32 => Some(SymbolKind::Array),
        x if x == K::Assertion as i32 || x == K::Fact as i32 => Some(SymbolKind::Assertion),
        x if x == K::AssociatedType as i32 => Some(SymbolKind::AssociatedType),
        x if x == K::Attribute as i32 => Some(SymbolKind::Property),
        x if x == K::Axiom as i32 => Some(SymbolKind::Axiom),
        x if x == K::Boolean as i32 || x == K::Number as i32 || x == K::String as i32 => {
            Some(SymbolKind::Value)
        }
        x if x == K::Class as i32 => Some(SymbolKind::Class),
        x if x == K::Concept as i32 => Some(SymbolKind::Concept),
        x if x == K::Constant as i32 => Some(SymbolKind::Constant),
        x if x == K::Constructor as i32 => Some(SymbolKind::Constructor),
        x if x == K::Contract as i32 => Some(SymbolKind::Contract),
        x if x == K::DataFamily as i32 => Some(SymbolKind::DataFamily),
        x if x == K::Delegate as i32 => Some(SymbolKind::Delegate),
        x if x == K::Enum as i32 => Some(SymbolKind::Enum),
        x if x == K::EnumMember as i32 => Some(SymbolKind::EnumMember),
        x if x == K::Error as i32 => Some(SymbolKind::Type),
        x if x == K::Event as i32 || x == K::StaticEvent as i32 => Some(SymbolKind::Event),
        x if x == K::Extension as i32 => Some(SymbolKind::Extension),
        x if x == K::Field as i32 => Some(SymbolKind::Field),
        x if x == K::File as i32 => Some(SymbolKind::File),
        x if x == K::Function as i32 || x == K::Modifier as i32 || x == K::Predicate as i32 => {
            Some(SymbolKind::Function)
        }
        x if x == K::Getter as i32 => Some(SymbolKind::Getter),
        x if x == K::Instance as i32 => Some(SymbolKind::Instance),
        x if x == K::Interface as i32 => Some(SymbolKind::Interface),
        x if x == K::Macro as i32 || x == K::Quasiquoter as i32 => Some(SymbolKind::Macro),
        x if x == K::Method as i32
            || x == K::MethodAlias as i32
            || x == K::SingletonMethod as i32
            || x == K::Subscript as i32 =>
        {
            Some(SymbolKind::Method)
        }
        x if x == K::MethodReceiver as i32 => Some(SymbolKind::MethodReceiver),
        x if x == K::MethodSpecification as i32 => Some(SymbolKind::MethodSpecification),
        x if x == K::Message as i32 => Some(SymbolKind::Message),
        x if x == K::Mixin as i32 => Some(SymbolKind::Mixin),
        x if x == K::Module as i32 || x == K::PackageObject as i32 => Some(SymbolKind::Module),
        x if x == K::Namespace as i32 => Some(SymbolKind::Namespace),
        x if x == K::Null as i32 || x == K::Key as i32 => Some(SymbolKind::Value),
        x if x == K::Object as i32 => Some(SymbolKind::Object),
        x if x == K::Operator as i32 => Some(SymbolKind::Operator),
        x if x == K::Package as i32 => Some(SymbolKind::Package),
        x if x == K::Parameter as i32 || x == K::ParameterLabel as i32 => Some(SymbolKind::Parameter),
        x if x == K::Property as i32 => Some(SymbolKind::Property),
        x if x == K::Protocol as i32 => Some(SymbolKind::Protocol),
        x if x == K::ProtocolMethod as i32 => Some(SymbolKind::ProtocolMethod),
        x if x == K::PureVirtualMethod as i32 => Some(SymbolKind::AbstractMethod),
        x if x == K::SelfParameter as i32 || x == K::ThisParameter as i32 => {
            Some(SymbolKind::SelfParameter)
        }
        x if x == K::Setter as i32 => Some(SymbolKind::Setter),
        x if x == K::Signature as i32 => Some(SymbolKind::Signature),
        x if x == K::SingletonClass as i32 => Some(SymbolKind::SingletonClass),
        x if x == K::StaticDataMember as i32 || x == K::StaticField as i32 => {
            Some(SymbolKind::StaticField)
        }
        x if x == K::StaticMethod as i32 => Some(SymbolKind::StaticMethod),
        x if x == K::StaticProperty as i32 => Some(SymbolKind::StaticProperty),
        x if x == K::StaticVariable as i32 || x == K::Variable as i32 => Some(SymbolKind::Variable),
        x if x == K::Struct as i32 => Some(SymbolKind::Struct),
        x if x == K::Theorem as i32 => Some(SymbolKind::Theorem),
        x if x == K::Lemma as i32 => Some(SymbolKind::Lemma),
        x if x == K::Trait as i32 => Some(SymbolKind::Trait),
        x if x == K::TypeClass as i32 => Some(SymbolKind::TypeClass),
        x if x == K::TraitMethod as i32 || x == K::TypeClassMethod as i32 => {
            Some(SymbolKind::TraitMethod)
        }
        x if x == K::Type as i32 => Some(SymbolKind::Type),
        x if x == K::TypeAlias as i32 => Some(SymbolKind::TypeAlias),
        x if x == K::TypeFamily as i32 => Some(SymbolKind::TypeFamily),
        x if x == K::TypeParameter as i32 => Some(SymbolKind::TypeParameter),
        x if x == K::Union as i32 => Some(SymbolKind::Union),
        x if x == K::Value as i32 => Some(SymbolKind::Value),
        _ => None,
    };
    let enum_name = K::from_i32(v).map(|k| format!("{k:?}"));
    match mapped {
        Some(k) => {
            let label = enum_name.unwrap_or_else(|| format!("{v}"));
            (k, label, true)
        }
        None if v == K::UnspecifiedKind as i32 => (
            SymbolKind::Unknown,
            format!("{:?}", K::UnspecifiedKind),
            false,
        ),
        None => (
            SymbolKind::Unknown,
            enum_name.unwrap_or_else(|| format!("unknown({v})")),
            true,
        ),
    }
}

type DocPositionCtx<'a> = (&'a str, Option<(&'a str, &'a LineIndex)>, PositionEncoding);

fn apply_symbol_information(
    b: &mut IndexBuilder,
    si: &scip::types::SymbolInformation,
    doc_ctx: Option<DocPositionCtx<'_>>,
    rec: &str,
) {
    let path_opt = doc_ctx.map(|d| d.0);
    if si.symbol.is_empty() {
        b.diag.warning(
            codes::SCIP_EMPTY_SYMBOL,
            "SymbolInformation has an empty symbol field; skipped",
            path_opt.map(str::to_string),
            Some(rec.to_string()),
        );
        return;
    }
    let raw_symbol = b.string_cap(&si.symbol, "SymbolInformation symbol");
    let (key, parsed) = resolve_scip_key(&raw_symbol, path_opt, Some(rec), b);

    let (mapped_kind, raw_kind_label, explicit_kind) = map_scip_kind(si.kind.value());
    if explicit_kind && raw_kind_label.starts_with("unknown(") {
        b.diag.warning(
            codes::SCIP_UNKNOWN_KIND,
            format!("unknown SCIP SymbolInformation.Kind value {}", si.kind.value()),
            path_opt.map(str::to_string),
            Some(rec.to_string()),
        );
    }
    let (kind, kind_rank) = match parsed.as_ref() {
        _ if explicit_kind => (mapped_kind, 4),
        Some(p) => {
            let fallback = suffix_fallback_kind(p);
            if fallback != SymbolKind::Unknown {
                (fallback, 2)
            } else {
                (mapped_kind, 0)
            }
        }
        None => (mapped_kind, if explicit_kind { 4 } else { 0 }),
    };

    let display_name = if !si.display_name.is_empty() {
        Some(b.string_cap(&si.display_name, "display_name"))
    } else {
        None
    };
    let derived_name = parsed.as_ref().and_then(descriptor_display_name);

    let (enclosing_key, enclosing_rank) = if !si.enclosing_symbol.is_empty() {
        let enc = b.string_cap(&si.enclosing_symbol, "enclosing_symbol");
        (Some(resolve_scip_key(&enc, path_opt, None, b).0), 4)
    } else if let Some(p) = parsed.as_ref() {
        (scip_parent_key(p, &raw_symbol), 2)
    } else {
        (None, 0)
    };

    let mut relationships = Vec::new();
    for rel in &si.relationships {
        if rel.symbol.is_empty() {
            b.diag.warning(
                codes::SCIP_INVALID_RELATIONSHIP,
                "relationship with empty target symbol skipped",
                path_opt.map(str::to_string),
                Some(rec.to_string()),
            );
            continue;
        }
        if !rel.is_reference
            && !rel.is_implementation
            && !rel.is_type_definition
            && !rel.is_definition
        {
            b.diag.warning(
                codes::SCIP_INVALID_RELATIONSHIP,
                "relationship has all flags false; preserved verbatim",
                path_opt.map(str::to_string),
                Some(rec.to_string()),
            );
        }
        let target_raw = b.string_cap(&rel.symbol, "relationship symbol");
        let (target_key, target_parsed) = resolve_scip_key(&target_raw, path_opt, None, b);
        if let Some(tp) = target_parsed {
            b.enrich_symbol_once(SymbolInput {
                key: target_key.clone(),
                raw_symbol: target_raw.clone(),
                derived_name: descriptor_display_name(&tp),
                kind: suffix_fallback_kind(&tp),
                kind_rank: 1,
                scip_symbol: Some(tp),
                ..Default::default()
            });
        } else {
            b.ensure_symbol_stub(&target_key, &target_raw, None);
        }
        relationships.push(SymbolRelationship {
            target: target_key,
            is_reference: rel.is_reference,
            is_implementation: rel.is_implementation,
            is_type_definition: rel.is_type_definition,
            is_definition: rel.is_definition,
        });
    }

    let mut signature = None;
    let mut signature_language = None;
    let mut signature_references = Vec::new();
    if let Some(sig) = si.signature_documentation.as_ref() {
        if !sig.text.is_empty() {
            signature = Some(b.string_cap(&sig.text, "signature text"));
            if !sig.language.is_empty() {
                signature_language = Some(b.string_cap(&sig.language, "signature language"));
            }
        }
        if !sig.occurrences.is_empty() {
            let sig_li = LineIndex::new(&sig.text);
            let enc = doc_ctx.map(|d| d.2).unwrap_or(PositionEncoding::Utf8);
            for occ in sig.occurrences.iter().take(b.options.limits.max_relationships_per_symbol) {
                if occ.symbol.is_empty() {
                    continue;
                }
                let coords = match extract_range_coords(occ, false) {
                    Ok(c) => c,
                    Err(e) => {
                        b.diag.warning(
                            codes::SCIP_INVALID_RANGE,
                            format!("signature occurrence range invalid: {e}"),
                            path_opt.map(str::to_string),
                            Some(rec.to_string()),
                        );
                        continue;
                    }
                };
                match convert_range(coords, enc, Some((&sig.text, &sig_li))) {
                    Ok(range) => {
                        let target_raw = b.string_cap(&occ.symbol, "signature symbol");
                        let tkey = resolve_scip_key(&target_raw, path_opt, None, b).0;
                        signature_references.push(SignatureReference {
                            symbol_key: tkey,
                            range,
                        });
                    }
                    Err(e) => {
                        b.diag.warning(
                            codes::SCIP_INVALID_RANGE,
                            format!("signature occurrence out of bounds: {}", e.message()),
                            path_opt.map(str::to_string),
                            Some(rec.to_string()),
                        );
                    }
                }
            }
        }
    }

    b.add_symbol(SymbolInput {
        key,
        raw_symbol,
        display_name,
        display_rank: 4,
        derived_name,
        kind,
        kind_rank,
        raw_kind: explicit_kind.then_some(raw_kind_label),
        scip_symbol: parsed,
        enclosing_key,
        enclosing_rank,
        documentation: si.documentation.clone(),
        doc_rank: 4,
        signature,
        signature_language,
        signature_rank: 4,
        signature_references,
        relationships,
        ..Default::default()
    });
}
