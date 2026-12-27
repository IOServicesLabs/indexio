use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::io::{BufReader, Read};

use base64::Engine as _;
use serde_json::Value;

use crate::builder::IndexBuilder;
use crate::diagnostic::{codes, DiagnosticSeverity};
use crate::error::LoadError;
use crate::io_util::{read_line_bounded, BoundedReader, LineOutcome};
use crate::model::{RepositoryInfo, ToolInfo};
use crate::range::validate_coords;

pub(crate) type RawCoords = (u32, u32, u32, u32);

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum ElementId {
    Int(u64),
    Str(String),
}

impl fmt::Display for ElementId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ElementId::Int(v) => write!(f, "{v}"),
            ElementId::Str(s) => f.write_str(s),
        }
    }
}

pub(crate) fn parse_id(v: &Value, max_string_bytes: usize) -> Result<ElementId, String> {
    match v {
        Value::Number(n) => n
            .as_u64()
            .map(ElementId::Int)
            .ok_or_else(|| format!("LSIF id must be a non-negative integer, got {v}")),
        Value::String(s) => {
            if s.len() > max_string_bytes {
                Err(format!(
                    "LSIF string id exceeds max_string_bytes ({max_string_bytes})"
                ))
            } else {
                Ok(ElementId::Str(s.clone()))
            }
        }
        _ => Err(format!("LSIF id must be a string or integer, got {v}")),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TagType {
    Definition,
    Declaration,
    Reference,
    Unknown,
}

#[derive(Clone, Debug)]
pub(crate) struct RangeTag {
    pub tag_type: TagType,
    pub text: String,
    pub kind_id: Option<i64>,
    pub deprecated: bool,
    pub full_range: Option<RawCoords>,
    pub detail: Option<String>,
}

#[derive(Clone, Debug)]
pub(crate) enum HoverPart {
    Markup(String),
    Code { language: String, value: String },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ResultKind {
    Declaration,
    Definition,
    TypeDefinition,
    Reference,
    Implementation,
}

#[derive(Clone, Debug)]
pub(crate) struct DocSymbolEntry {
    pub range_id: Option<ElementId>,
    pub parent: Option<usize>,
    pub name: String,
    pub detail: Option<String>,
    pub kind_id: Option<i64>,
    pub deprecated: bool,
    pub range: Option<RawCoords>,
    pub selection_range: Option<RawCoords>,
    pub invalid: Option<String>,
}

#[derive(Debug)]
pub(crate) enum Vertex {
    MetaData {
        version: String,
        position_encoding: String,
        project_root: Option<String>,
        tool: Option<ToolInfo>,
    },
    Project {
        kind: Option<String>,
        name: Option<String>,
        resource: Option<String>,
    },
    Source {
        workspace_root: String,
        repository: Option<RepositoryInfo>,
    },
    Document {
        uri: String,
        language_id: String,
        contents: Option<String>,
    },
    Range {
        coords: RawCoords,
        tag: Option<RangeTag>,
    },
    Location {
        coords: RawCoords,
        uri: Option<String>,
    },
    Moniker {
        scheme: String,
        identifier: String,
        unique: String,
        kind: Option<String>,
    },
    PackageInformation {
        name: String,
        manager: String,
        version: String,
        uri: Option<String>,
        repository: Option<RepositoryInfo>,
    },
    ResultSet,
    Hover(Vec<HoverPart>),
    Result(ResultKind),
    DocumentSymbols(Vec<DocSymbolEntry>),
    Unsupported,
}

#[derive(Debug)]
pub(crate) struct EdgeRec {
    pub id: ElementId,
    pub label: String,
    pub out_v: ElementId,
    pub in_vs: Vec<ElementId>,
    pub property: Option<String>,
}

pub(crate) struct RawGraph {
    pub vertices: BTreeMap<ElementId, Vertex>,
    pub edges: Vec<EdgeRec>,
}

fn is_handled_vertex_label(label: &str) -> bool {
    matches!(
        label,
        "metaData"
            | "project"
            | "source"
            | "document"
            | "range"
            | "location"
            | "moniker"
            | "packageInformation"
            | "resultSet"
            | "hoverResult"
            | "definitionResult"
            | "declarationResult"
            | "typeDefinitionResult"
            | "referenceResult"
            | "implementationResult"
            | "documentSymbolResult"
    )
}

fn is_known_unsupported_vertex_label(label: &str) -> bool {
    matches!(
        label,
        "capabilities" | "$event" | "foldingRangeResult" | "documentLinkResult" | "diagnosticResult"
    )
}

fn is_handled_edge_label(label: &str) -> bool {
    matches!(
        label,
        "contains"
            | "item"
            | "next"
            | "moniker"
            | "attach"
            | "packageInformation"
            | "textDocument/documentSymbol"
            | "textDocument/hover"
            | "textDocument/definition"
            | "textDocument/declaration"
            | "textDocument/typeDefinition"
            | "textDocument/references"
            | "textDocument/implementation"
    )
}

fn is_known_unsupported_edge_label(label: &str) -> bool {
    matches!(
        label,
        "textDocument/foldingRange" | "textDocument/documentLink" | "textDocument/diagnostic"
    )
}

fn opt_string(obj: &serde_json::Map<String, Value>, key: &str) -> Option<String> {
    obj.get(key).and_then(Value::as_str).map(str::to_string)
}

fn parse_repository(v: &Value) -> Option<RepositoryInfo> {
    let obj = v.as_object()?;
    let url = obj.get("url")?.as_str()?.to_string();
    Some(RepositoryInfo {
        kind: obj.get("type").and_then(Value::as_str).map(str::to_string),
        url,
    })
}

fn parse_raw_coords(v: &Value) -> Result<RawCoords, String> {
    let obj = v.as_object().ok_or("range must be a JSON object")?;
    parse_raw_coords_obj(obj)
}

fn parse_raw_coords_obj(obj: &serde_json::Map<String, Value>) -> Result<RawCoords, String> {
    let start = obj.get("start").ok_or("missing start position")?;
    let end = obj.get("end").ok_or("missing end position")?;
    let sl = start.get("line").and_then(Value::as_i64).ok_or("missing start.line")?;
    let sc = start
        .get("character")
        .and_then(Value::as_i64)
        .ok_or("missing start.character")?;
    let el = end.get("line").and_then(Value::as_i64).ok_or("missing end.line")?;
    let ec = end
        .get("character")
        .and_then(Value::as_i64)
        .ok_or("missing end.character")?;
    validate_coords(sl, sc, el, ec)
}

fn is_deprecated(obj: &serde_json::Map<String, Value>) -> bool {
    if obj.get("deprecated").and_then(Value::as_bool) == Some(true) {
        return true;
    }
    obj.get("tags")
        .and_then(Value::as_array)
        .is_some_and(|tags| tags.iter().any(|t| t.as_i64() == Some(1)))
}

fn parse_range_tag(
    v: &Value,
    b: &mut IndexBuilder,
    path: Option<&str>,
    line_no: usize,
) -> Option<RangeTag> {
    let obj = v.as_object()?;
    let tag_type_str = obj.get("type").and_then(Value::as_str).unwrap_or("");
    let tag_type = match tag_type_str {
        "definition" => TagType::Definition,
        "declaration" => TagType::Declaration,
        "reference" => TagType::Reference,
        "unknown" => TagType::Unknown,
        other => {
            b.diag.warning(
                codes::LSIF_INVALID_VERTEX,
                format!("unsupported range tag type {other:?}; ignoring tag"),
                path.map(str::to_string),
                Some(format!("line {line_no}")),
            );
            return None;
        }
    };
    let text = obj.get("text").and_then(Value::as_str).unwrap_or("").to_string();
    if obj.get("text").is_some() && obj.get("text").and_then(Value::as_str).is_none() {
        b.diag.warning(
            codes::LSIF_INVALID_VERTEX,
            "range tag text is not a string; using empty text",
            path.map(str::to_string),
            Some(format!("line {line_no}")),
        );
    }
    let kind_id = obj.get("kind").and_then(Value::as_i64);
    if matches!(tag_type, TagType::Definition | TagType::Declaration) && kind_id.is_none() {
        b.diag.warning(
            codes::LSIF_INVALID_VERTEX,
            "definition/declaration range tag missing numeric kind; kind will be unknown",
            path.map(str::to_string),
            Some(format!("line {line_no}")),
        );
    }
    let full_range = match obj.get("fullRange") {
        None | Some(Value::Null) => None,
        Some(fr) => match parse_raw_coords(fr) {
            Ok(c) => Some(c),
            Err(e) => {
                b.diag.warning(
                    codes::LSIF_INVALID_FULL_RANGE,
                    format!("invalid range tag fullRange ignored: {e}"),
                    path.map(str::to_string),
                    Some(format!("line {line_no}")),
                );
                None
            }
        },
    };
    Some(RangeTag {
        tag_type,
        text,
        kind_id,
        deprecated: is_deprecated(obj),
        full_range,
        detail: opt_string(obj, "detail"),
    })
}

fn parse_hover_parts(v: &Value) -> Option<Vec<HoverPart>> {
    fn from_part(p: &Value) -> Option<HoverPart> {
        if let Some(s) = p.as_str() {
            return Some(HoverPart::Markup(s.to_string()));
        }
        if let Some(obj) = p.as_object() {
            let value = obj.get("value")?.as_str()?.to_string();
            if let Some(kind) = obj.get("kind").and_then(Value::as_str) {
                if kind == "markdown" || kind == "plaintext" {
                    return Some(HoverPart::Markup(value));
                }
            }
            if let Some(lang) = obj.get("language").and_then(Value::as_str) {
                return Some(HoverPart::Code {
                    language: lang.to_string(),
                    value,
                });
            }
        }
        None
    }

    let contents = v.get("contents")?;
    match contents {
        Value::Array(arr) => {
            if arr.is_empty() {
                return Some(Vec::new());
            }
            let mut parts = Vec::new();
            for item in arr {
                parts.push(from_part(item)?);
            }
            Some(parts)
        }
        other => Some(vec![from_part(other)?]),
    }
}

fn decode_document_contents(
    obj: &serde_json::Map<String, Value>,
    max_text_bytes: usize,
    b: &mut IndexBuilder,
    line_no: usize,
) -> Option<String> {
    let raw = obj.get("contents")?;
    let s = match raw.as_str() {
        Some(s) => s,
        None => {
            b.diag.warning(
                codes::LSIF_INVALID_VERTEX,
                "document.contents is present but not a base64 string; ignored",
                None,
                Some(format!("line {line_no}")),
            );
            return None;
        }
    };
    let approx_max = ((max_text_bytes as u64 / 3) + 3) * 4;
    if s.len() as u64 > approx_max {
        b.diag.emit(
            DiagnosticSeverity::Warning,
            codes::LIMIT_SUBMESSAGE_BYTES,
            format!(
                "base64 document contents of {} bytes exceeds embedded text limit {max_text_bytes}; decoded text omitted",
                s.len()
            ),
            None,
            Some(format!("line {line_no}")),
        );
        return None;
    }
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(s.as_bytes())
        .or_else(|_| base64::engine::general_purpose::STANDARD_NO_PAD.decode(s.as_bytes()));
    let bytes = match bytes {
        Ok(b) if b.len() <= max_text_bytes => b,
        Ok(_) => {
            b.diag.emit(
                DiagnosticSeverity::Warning,
                codes::LIMIT_SUBMESSAGE_BYTES,
                format!("decoded document text exceeds embedded text limit {max_text_bytes}; omitted"),
                None,
                Some(format!("line {line_no}")),
            );
            return None;
        }
        Err(e) => {
            b.diag.warning(
                codes::LSIF_INVALID_BASE64,
                format!("invalid base64 in document.contents: {e}"),
                None,
                Some(format!("line {line_no}")),
            );
            return None;
        }
    };
    match String::from_utf8(bytes) {
        Ok(text) => Some(text),
        Err(_) => {
            b.diag.warning(
                codes::LSIF_INVALID_UTF8,
                "decoded document.contents is not UTF-8 text; position text conversion omitted",
                None,
                Some(format!("line {line_no}")),
            );
            None
        }
    }
}

fn parse_doc_symbol_range(v: &Value) -> Option<RawCoords> {
    parse_raw_coords(v).ok()
}

fn flatten_doc_symbols(
    result: &Value,
    b: &mut IndexBuilder,
    line_no: usize,
) -> Vec<DocSymbolEntry> {
    let arr = match result.as_array() {
        Some(a) => a,
        None => {
            b.diag.warning(
                codes::LSIF_INVALID_VERTEX,
                "documentSymbolResult.result must be an array; ignored",
                None,
                Some(format!("line {line_no}")),
            );
            return Vec::new();
        }
    };
    let max_depth = b.options.limits.max_document_symbol_depth;
    let max_items = b.options.limits.max_edge_fanout;
    let max_str = b.options.limits.max_string_bytes;
    let mut entries: Vec<DocSymbolEntry> = Vec::new();
    let mut stack: Vec<(&Value, usize, Option<usize>)> = Vec::new();
    for item in arr.iter().rev() {
        stack.push((item, 0, None));
    }
    let mut depth_limit_hit = false;
    while let Some((item, depth, parent)) = stack.pop() {
        if depth > max_depth {
            depth_limit_hit = true;
            continue;
        }
        if entries.len() >= max_items {
            b.diag.emit(
                DiagnosticSeverity::Warning,
                codes::LIMIT_COUNT,
                format!("documentSymbol entries limit of {max_items} reached; remaining entries skipped"),
                None,
                Some(format!("line {line_no}")),
            );
            b.truncated = true;
            break;
        }
        let obj = item.as_object();
        let Some(obj) = obj else {
            entries.push(DocSymbolEntry {
                range_id: None,
                parent,
                name: String::new(),
                detail: None,
                kind_id: None,
                deprecated: false,
                range: None,
                selection_range: None,
                invalid: Some("documentSymbol entry is not an object".to_string()),
            });
            continue;
        };

        let is_range_based = obj.get("id").is_some() && obj.get("selectionRange").is_none();
        let my_idx = entries.len();
        if is_range_based {
            let rid = obj.get("id").and_then(|id| parse_id(id, max_str).ok());
            let invalid = if rid.is_none() {
                Some("RangeBasedDocumentSymbol.id is invalid".to_string())
            } else {
                None
            };
            entries.push(DocSymbolEntry {
                range_id: rid,
                parent,
                name: String::new(),
                detail: None,
                kind_id: None,
                deprecated: false,
                range: None,
                selection_range: None,
                invalid,
            });
        } else {
            let name = obj.get("name").and_then(Value::as_str).unwrap_or("").to_string();
            let range = obj.get("range").and_then(parse_doc_symbol_range);
            let selection_range = obj.get("selectionRange").and_then(parse_doc_symbol_range);
            let invalid = if name.is_empty() || obj.get("range").is_none() {
                Some("DocumentSymbol missing name or range".to_string())
            } else {
                None
            };
            entries.push(DocSymbolEntry {
                range_id: None,
                parent,
                name,
                detail: opt_string(obj, "detail"),
                kind_id: obj.get("kind").and_then(Value::as_i64),
                deprecated: is_deprecated(obj),
                range,
                selection_range: selection_range.or(range),
                invalid,
            });
        }

        if let Some(children) = obj.get("children").and_then(Value::as_array) {
            for child in children.iter().rev() {
                stack.push((child, depth + 1, Some(my_idx)));
            }
        }
    }
    if depth_limit_hit {
        b.truncated = true;
        b.diag.emit(
            DiagnosticSeverity::Warning,
            codes::LSIF_INVALID_HIERARCHY,
            format!("documentSymbol nesting exceeds max_document_symbol_depth {max_depth}; deeper levels skipped"),
            None,
            Some(format!("line {line_no}")),
        );
    }
    entries
}

fn parse_vertex(
    obj: &serde_json::Map<String, Value>,
    label: &str,
    b: &mut IndexBuilder,
    line_no: usize,
) -> Option<Vertex> {
    let line_rec = || Some(format!("line {line_no}"));
    match label {
        "metaData" => {
            let version = opt_string(obj, "version").unwrap_or_default();
            let position_encoding = match opt_string(obj, "positionEncoding") {
                Some(pe) => pe,
                None => {
                    b.diag.info(
                        codes::LSIF_UNSUPPORTED_POSITION_ENCODING,
                        "metaData.positionEncoding missing; assuming 'utf-16'",
                        None,
                        None,
                    );
                    "utf-16".to_string()
                }
            };
            let tool = obj.get("toolInfo").and_then(|ti| {
                let name = ti.get("name")?.as_str()?.to_string();
                let version = ti.get("version").and_then(Value::as_str).map(str::to_string);
                let arguments = ti
                    .get("args")
                    .and_then(Value::as_array)
                    .map(|arr| {
                        arr.iter()
                            .filter_map(Value::as_str)
                            .map(str::to_string)
                            .collect()
                    })
                    .unwrap_or_default();
                Some(ToolInfo {
                    name,
                    version,
                    arguments,
                })
            });
            Some(Vertex::MetaData {
                version,
                position_encoding,
                project_root: opt_string(obj, "projectRoot"),
                tool,
            })
        }
        "project" => Some(Vertex::Project {
            kind: opt_string(obj, "kind"),
            name: opt_string(obj, "name"),
            resource: opt_string(obj, "resource"),
        }),
        "source" => {
            let workspace_root = opt_string(obj, "workspaceRoot");
            match workspace_root {
                Some(wr) => Some(Vertex::Source {
                    workspace_root: wr,
                    repository: obj.get("repository").and_then(parse_repository),
                }),
                None => {
                    b.diag.error(
                        codes::LSIF_INVALID_VERTEX,
                        "source vertex missing string workspaceRoot; skipped",
                        None,
                        line_rec(),
                    );
                    None
                }
            }
        }
        "document" => {
            let uri = opt_string(obj, "uri");
            match uri {
                Some(uri) => {
                    let language_id = opt_string(obj, "languageId").unwrap_or_else(|| {
                        b.diag.warning(
                            codes::LSIF_INVALID_VERTEX,
                            "document vertex missing string languageId; using empty language",
                            None,
                            line_rec(),
                        );
                        String::new()
                    });
                    let contents = decode_document_contents(
                        obj,
                        b.options.limits.max_embedded_text_bytes,
                        b,
                        line_no,
                    );
                    Some(Vertex::Document {
                        uri,
                        language_id,
                        contents,
                    })
                }
                None => {
                    b.diag.error(
                        codes::LSIF_INVALID_VERTEX,
                        "document vertex missing string uri; skipped",
                        None,
                        line_rec(),
                    );
                    None
                }
            }
        }
        "range" => match parse_raw_coords_obj(obj) {
            Ok(coords) => {
                let tag = obj
                    .get("tag")
                    .filter(|t| !t.is_null())
                    .and_then(|t| parse_range_tag(t, b, None, line_no));
                Some(Vertex::Range { coords, tag })
            }
            Err(e) => {
                b.diag.error(
                    codes::LSIF_INVALID_RANGE,
                    format!("range vertex has invalid start/end: {e}"),
                    None,
                    line_rec(),
                );
                None
            }
        },
        "location" => match obj.get("range").and_then(|r| parse_raw_coords(r).ok()) {
            Some(coords) => Some(Vertex::Location {
                coords,
                uri: opt_string(obj, "uri"),
            }),
            None => {
                b.diag.error(
                    codes::LSIF_INVALID_RANGE,
                    "location vertex has missing or invalid range; skipped",
                    None,
                    line_rec(),
                );
                None
            }
        },
        "moniker" => {
            let scheme = opt_string(obj, "scheme");
            let identifier = opt_string(obj, "identifier");
            let unique = opt_string(obj, "unique");
            match (scheme, identifier, unique) {
                (Some(scheme), Some(identifier), Some(unique)) => {
                    if !matches!(
                        unique.as_str(),
                        "document" | "project" | "workspace" | "scheme" | "global"
                    ) {
                        b.diag.warning(
                            codes::LSIF_INVALID_VERTEX,
                            format!("moniker uniqueness {unique:?} is not a standard LSIF level"),
                            None,
                            line_rec(),
                        );
                    }
                    Some(Vertex::Moniker {
                        scheme,
                        identifier,
                        unique,
                        kind: opt_string(obj, "kind"),
                    })
                }
                _ => {
                    b.diag.error(
                        codes::LSIF_INVALID_VERTEX,
                        "moniker vertex missing string scheme, identifier, or unique; skipped",
                        None,
                        line_rec(),
                    );
                    None
                }
            }
        }
        "packageInformation" => {
            let name = opt_string(obj, "name");
            let manager = opt_string(obj, "manager");
            match (name, manager) {
                (Some(name), Some(manager)) => {
                    let repository = obj.get("repository").and_then(parse_repository);
                    Some(Vertex::PackageInformation {
                        name,
                        manager,
                        version: opt_string(obj, "version").unwrap_or_default(),
                        uri: opt_string(obj, "uri"),
                        repository,
                    })
                }
                _ => {
                    b.diag.error(
                        codes::LSIF_INVALID_VERTEX,
                        "packageInformation vertex missing name or manager; skipped",
                        None,
                        line_rec(),
                    );
                    None
                }
            }
        }
        "resultSet" => Some(Vertex::ResultSet),
        "hoverResult" => match obj.get("result").and_then(parse_hover_parts) {
            Some(parts) => Some(Vertex::Hover(parts)),
            None => {
                b.diag.error(
                    codes::LSIF_INVALID_VERTEX,
                    "hoverResult vertex has missing or unsupported result.contents; skipped",
                    None,
                    line_rec(),
                );
                None
            }
        },
        "definitionResult" => Some(Vertex::Result(ResultKind::Definition)),
        "declarationResult" => Some(Vertex::Result(ResultKind::Declaration)),
        "typeDefinitionResult" => Some(Vertex::Result(ResultKind::TypeDefinition)),
        "referenceResult" => Some(Vertex::Result(ResultKind::Reference)),
        "implementationResult" => Some(Vertex::Result(ResultKind::Implementation)),
        "documentSymbolResult" => match obj.get("result") {
            Some(result) => Some(Vertex::DocumentSymbols(flatten_doc_symbols(
                result, b, line_no,
            ))),
            None => {
                b.diag.error(
                    codes::LSIF_INVALID_VERTEX,
                    "documentSymbolResult vertex missing result array; skipped",
                    None,
                    line_rec(),
                );
                None
            }
        },
        other => {
            b.diag.error(
                codes::LSIF_INVALID_VERTEX,
                format!("unhandled internal vertex label '{other}'"),
                None,
                line_rec(),
            );
            None
        }
    }
}

pub(crate) fn parse_lsif_graph<R: Read>(
    b: &mut IndexBuilder,
    reader: R,
) -> Result<RawGraph, LoadError> {
    let input_limit = b.options.limits.max_input_bytes;
    let line_limit = b.options.limits.max_lsif_line_bytes;
    let max_elements = b.options.limits.max_lsif_elements;
    let max_string_bytes = b.options.limits.max_string_bytes;

    let mut bounded = BoundedReader::new(reader, input_limit);
    let mut buf_reader = BufReader::with_capacity(64 * 1024, &mut bounded);
    let mut line_buf: Vec<u8> = Vec::new();

    let mut vertices: BTreeMap<ElementId, Vertex> = BTreeMap::new();
    let mut edge_map: BTreeMap<ElementId, EdgeRec> = BTreeMap::new();
    let mut used_ids: BTreeSet<ElementId> = BTreeSet::new();
    let mut elements_seen = 0usize;
    let mut unsupported_vertex_labels: BTreeMap<String, u64> = BTreeMap::new();
    let mut unsupported_edge_labels: BTreeMap<String, u64> = BTreeMap::new();
    let mut unknown_vertex_labels: BTreeMap<String, u64> = BTreeMap::new();
    let mut unknown_edge_labels: BTreeMap<String, u64> = BTreeMap::new();

    let mut line_no = 0usize;
    loop {
        let outcome = match read_line_bounded(&mut buf_reader, &mut line_buf, line_limit) {
            Ok(o) => o,
            Err(e) => {
                if bounded.exceeded || e.kind() == std::io::ErrorKind::InvalidData {
                    return Err(LoadError::InputTooLarge { limit: input_limit });
                }
                return Err(LoadError::Io(e));
            }
        };
        match outcome {
            LineOutcome::Eof => break,
            LineOutcome::TooLong => {
                line_no += 1;
                b.truncated = true;
                b.diag.emit(
                    DiagnosticSeverity::Error,
                    codes::LSIF_LINE_TOO_LONG,
                    format!(
                        "LSIF line exceeds max_lsif_line_bytes ({line_limit}); line skipped without buffering"
                    ),
                    None,
                    Some(format!("line {line_no}")),
                );
                continue;
            }
            LineOutcome::Complete => {
                line_no += 1;
                if line_buf.iter().all(|c| c.is_ascii_whitespace()) {
                    continue;
                }
                if elements_seen >= max_elements {
                    b.truncated = true;
                    b.diag.emit(
                        DiagnosticSeverity::Warning,
                        codes::LIMIT_COUNT,
                        format!("LSIF element limit of {max_elements} reached; remaining input skipped"),
                        None,
                        None,
                    );
                    break;
                }
                let json_bytes: &[u8] = if line_buf.starts_with(&[0xEF, 0xBB, 0xBF]) {
                    &line_buf[3..]
                } else {
                    &line_buf[..]
                };
                if std::str::from_utf8(json_bytes).is_err() {
                    b.diag.error(
                        codes::LSIF_INVALID_UTF8,
                        "LSIF line is not valid UTF-8; line skipped",
                        None,
                        Some(format!("line {line_no}")),
                    );
                    continue;
                }
                let val: Value = match serde_json::from_slice(json_bytes) {
                    Ok(v) => v,
                    Err(e) => {
                        b.diag.error(
                            codes::LSIF_INVALID_JSON,
                            format!("invalid JSON on LSIF line: {e}"),
                            None,
                            Some(format!("line {line_no}")),
                        );
                        continue;
                    }
                };
                let Some(obj) = val.as_object() else {
                    b.diag.error(
                        codes::LSIF_INVALID_JSON,
                        "LSIF JSON line is not an object".to_string(),
                        None,
                        Some(format!("line {line_no}")),
                    );
                    continue;
                };

                let id = match obj.get("id").and_then(|v| parse_id(v, max_string_bytes).ok()) {
                    Some(id) => id,
                    None => {
                        b.diag.error(
                            codes::LSIF_INVALID_ID,
                            format!("LSIF element has missing or invalid id at line {line_no}"),
                            None,
                            Some(format!("line {line_no}")),
                        );
                        continue;
                    }
                };
                let elem_type = obj.get("type").and_then(Value::as_str);
                if elem_type != Some("vertex") && elem_type != Some("edge") {
                    b.diag.error(
                        codes::LSIF_INVALID_ELEMENT_TYPE,
                        format!(
                            "LSIF element id {id} has missing or invalid type (expected 'vertex' or 'edge')"
                        ),
                        None,
                        Some(format!("line {line_no}")),
                    );
                    continue;
                }
                if !used_ids.insert(id.clone()) {
                    b.diag.warning(
                        codes::LSIF_DUPLICATE_ID,
                        format!("duplicate LSIF element id {id}; keeping first occurrence"),
                        None,
                        Some(format!("line {line_no}")),
                    );
                    continue;
                }

                elements_seen += 1;
                let label = match obj.get("label").and_then(Value::as_str) {
                    Some(l) => l.to_string(),
                    None => {
                        b.diag.error(
                            codes::LSIF_INVALID_VERTEX,
                            format!("LSIF element {id} missing string label; skipped"),
                            None,
                            Some(format!("line {line_no}")),
                        );
                        continue;
                    }
                };

                if elem_type == Some("vertex") {
                    let parsed = if is_handled_vertex_label(&label) {
                        parse_vertex(obj, &label, b, line_no)
                    } else {
                        if is_known_unsupported_vertex_label(&label) {
                            *unsupported_vertex_labels.entry(label.clone()).or_insert(0) += 1;
                        } else {
                            *unknown_vertex_labels.entry(label.clone()).or_insert(0) += 1;
                        }
                        Some(Vertex::Unsupported)
                    };
                    if let Some(v) = parsed {
                        vertices.insert(id, v);
                    }
                } else {
                    if !is_handled_edge_label(&label) {
                        if is_known_unsupported_edge_label(&label) {
                            *unsupported_edge_labels.entry(label.clone()).or_insert(0) += 1;
                        } else {
                            *unknown_edge_labels.entry(label.clone()).or_insert(0) += 1;
                        }
                        continue;
                    }
                    let out_v = match obj.get("outV").and_then(|v| parse_id(v, max_string_bytes).ok()) {
                        Some(o) => o,
                        None => {
                            b.diag.error(
                                codes::LSIF_INVALID_EDGE,
                                format!("edge {id} ({label}) has missing or invalid outV; skipped"),
                                None,
                                Some(format!("line {line_no}")),
                            );
                            continue;
                        }
                    };
                    let mut in_vs = Vec::new();
                    if let Some(in_vs_val) = obj.get("inVs") {
                        match in_vs_val.as_array() {
                            Some(arr) => {
                                let max_fanout = b.options.limits.max_edge_fanout;
                                if arr.len() > max_fanout {
                                    b.truncated = true;
                                    b.diag.emit(
                                        DiagnosticSeverity::Warning,
                                        codes::LIMIT_COUNT,
                                        format!("edge inVs length {} exceeds max_edge_fanout {max_fanout}; truncated", arr.len()),
                                        None,
                                        Some(format!("line {line_no}")),
                                    );
                                }
                                for tv in arr.iter().take(max_fanout) {
                                    match parse_id(tv, max_string_bytes) {
                                        Ok(tid) => in_vs.push(tid),
                                        Err(e) => {
                                            b.diag.warning(
                                                codes::LSIF_INVALID_EDGE,
                                                format!("edge {id} has invalid target id: {e}"),
                                                None,
                                                Some(format!("line {line_no}")),
                                            );
                                        }
                                    }
                                }
                            }
                            None => {
                                b.diag.error(
                                    codes::LSIF_INVALID_EDGE,
                                    format!("edge {id} ({label}) inVs is not an array; skipped"),
                                    None,
                                    Some(format!("line {line_no}")),
                                );
                                continue;
                            }
                        }
                    } else if let Some(in_v_val) = obj.get("inV") {
                        match parse_id(in_v_val, max_string_bytes) {
                            Ok(tid) => in_vs.push(tid),
                            Err(e) => {
                                b.diag.error(
                                    codes::LSIF_INVALID_EDGE,
                                    format!("edge {id} ({label}) has invalid inV: {e}; skipped"),
                                    None,
                                    Some(format!("line {line_no}")),
                                );
                                continue;
                            }
                        }
                    } else {
                        b.diag.error(
                            codes::LSIF_INVALID_EDGE,
                            format!("edge {id} ({label}) has neither inVs nor inV; skipped"),
                            None,
                            Some(format!("line {line_no}")),
                        );
                        continue;
                    }
                    edge_map.insert(
                        id.clone(),
                        EdgeRec {
                            id,
                            label,
                            out_v,
                            in_vs,
                            property: opt_string(obj, "property"),
                        },
                    );
                }
            }
        }
    }

    drop(buf_reader);
    if bounded.exceeded {
        return Err(LoadError::InputTooLarge { limit: input_limit });
    }

    for (label, count) in &unsupported_vertex_labels {
        b.diag.emit(
            DiagnosticSeverity::Info,
            codes::LSIF_UNSUPPORTED_VERTEX_LABEL,
            format!("LSIF vertex label '{label}' is not mapped into the symbol graph (count={count})"),
            None,
            None,
        );
    }
    for (label, count) in &unsupported_edge_labels {
        b.diag.emit(
            DiagnosticSeverity::Info,
            codes::LSIF_UNSUPPORTED_EDGE_LABEL,
            format!("LSIF edge label '{label}' is not mapped into the symbol graph (count={count})"),
            None,
            None,
        );
    }
    for (label, count) in &unknown_vertex_labels {
        b.diag.warning(
            codes::LSIF_UNKNOWN_VERTEX_LABEL,
            format!("unknown LSIF vertex label '{label}' skipped (count={count})"),
            None,
            None,
        );
    }
    for (label, count) in &unknown_edge_labels {
        b.diag.warning(
            codes::LSIF_UNKNOWN_EDGE_LABEL,
            format!("unknown LSIF edge label '{label}' skipped (count={count})"),
            None,
            None,
        );
    }

    let edges = edge_map.into_values().collect();
    Ok(RawGraph { vertices, edges })
}
