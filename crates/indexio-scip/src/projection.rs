//! Indexio-shaped graph projection without a dependency on `indexio-types`.
//!
//! Field names, field types, line conventions (1-based `start_line`/`end_line`/
//! `line`), enum `u8` discriminants, and flag bit values mirror
//! `indexio_types::graph::{FileGraph, GraphNode, GraphRef, GraphImport}` and
//! `indexio_types::{SymbolKind, RefKind}` exactly, so main's integration adapter
//! is a direct field-for-field conversion. Alongside the graph, projections
//! return parallel vectors of canonical compiler `symbol_key`s so cross-file
//! and cross-package identities are not lost when indexio's `target_local` is
//! only populated for same-file targets.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::model::{NormalizedIndex, SymbolKind};

/// Mirrors `indexio_types::SymbolKind` (`from_u8` / `as_u8` compatible).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Serialize, Deserialize)]
#[repr(u8)]
pub enum IndexioSymbolKind {
    Fn = 0,
    Struct = 1,
    Class = 2,
    Enum = 3,
    Trait = 4,
    Impl = 5,
    Mod = 6,
    Const = 7,
    Type = 8,
    Method = 9,
    Var = 10,
    Interface = 11,
    Section = 12,
}

impl IndexioSymbolKind {
    pub fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::Fn,
            1 => Self::Struct,
            2 => Self::Class,
            3 => Self::Enum,
            4 => Self::Trait,
            5 => Self::Impl,
            6 => Self::Mod,
            7 => Self::Const,
            8 => Self::Type,
            9 => Self::Method,
            10 => Self::Var,
            12 => Self::Section,
            _ => Self::Interface,
        }
    }

    pub fn as_u8(self) -> u8 {
        self as u8
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Fn => "fn",
            Self::Struct => "struct",
            Self::Class => "class",
            Self::Enum => "enum",
            Self::Trait => "trait",
            Self::Impl => "impl",
            Self::Mod => "mod",
            Self::Const => "const",
            Self::Type => "type",
            Self::Method => "method",
            Self::Var => "var",
            Self::Interface => "interface",
            Self::Section => "section",
        }
    }
}

/// Mirrors `indexio_types::graph::RefKind` (`from_u8` / `as_u8` compatible).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Serialize, Deserialize)]
#[repr(u8)]
pub enum IndexioRefKind {
    Call = 0,
    Type = 1,
    Value = 2,
    Inherit = 3,
    Implement = 4,
}

impl IndexioRefKind {
    pub fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Type,
            2 => Self::Value,
            3 => Self::Inherit,
            4 => Self::Implement,
            _ => Self::Call,
        }
    }

    pub fn as_u8(self) -> u8 {
        self as u8
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Call => "call",
            Self::Type => "type",
            Self::Value => "value",
            Self::Inherit => "inherit",
            Self::Implement => "implement",
        }
    }
}

pub const NODE_FLAG_EXPORTED: u32 = 1 << 0;
pub const NODE_FLAG_TEST: u32 = 1 << 1;
pub const NODE_FLAG_ASYNC: u32 = 1 << 2;
pub const NODE_FLAG_GENERIC: u32 = 1 << 3;
pub const NODE_FLAG_IMPL_BLOCK: u32 = 1 << 4;
pub const NODE_FLAG_TRAIT_IMPL: u32 = 1 << 5;
pub const NODE_FLAG_STATIC: u32 = 1 << 6;

pub const REF_FLAG_CONSTRUCTOR: u32 = 1 << 0;
pub const REF_FLAG_MACRO: u32 = 1 << 1;
pub const REF_FLAG_JSX: u32 = 1 << 2;
pub const REF_FLAG_METHOD: u32 = 1 << 3;
pub const REF_FLAG_SELF: u32 = 1 << 4;

pub const IMPORT_FLAG_REEXPORT: u32 = 1 << 0;
pub const IMPORT_FLAG_WILDCARD: u32 = 1 << 1;
pub const IMPORT_FLAG_DEFAULT: u32 = 1 << 2;
pub const IMPORT_FLAG_NAMESPACE: u32 = 1 << 3;
pub const IMPORT_FLAG_TYPE_ONLY: u32 = 1 << 4;
pub const IMPORT_FLAG_SIDE_EFFECT: u32 = 1 << 5;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct IndexioGraphNode {
    pub parent: Option<u32>,
    pub name: String,
    pub qualified_name: String,
    pub kind: IndexioSymbolKind,
    pub start_byte: u32,
    pub end_byte: u32,
    pub start_line: u32,
    pub end_line: u32,
    pub col: u32,
    pub end_col: u32,
    pub signature: String,
    pub param_count: u32,
    pub flags: u32,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct IndexioGraphRef {
    pub kind: IndexioRefKind,
    pub from_local: Option<u32>,
    pub name: String,
    pub qualifier: String,
    pub import_alias: Option<u32>,
    pub target_local: Option<u32>,
    pub line: u32,
    pub col: u32,
    pub end_col: u32,
    pub arg_count: u32,
    pub flags: u32,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct IndexioGraphImport {
    pub module: String,
    pub imported_name: String,
    pub local_alias: String,
    pub line: u32,
    pub col: u32,
    pub flags: u32,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct IndexioFileGraph {
    pub nodes: Vec<IndexioGraphNode>,
    pub refs: Vec<IndexioGraphRef>,
    pub imports: Vec<IndexioGraphImport>,
}

/// `IndexioFileGraph` plus compiler-exact identity side channels.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct IndexioFileProjection {
    pub path: String,
    pub graph: IndexioFileGraph,
    /// `node_symbol_keys[i]` is the canonical `SymbolRecord::key` for
    /// `graph.nodes[i]`.
    pub node_symbol_keys: Vec<String>,
    /// `ref_symbol_keys[i]` is the compiler-resolved target `SymbolRecord::key`
    /// for `graph.refs[i]` (exact even for cross-file / external targets).
    pub ref_symbol_keys: Vec<String>,
    /// False if any emitted range lacked exact UTF-8 byte columns or absolute
    /// byte offsets (for example non-UTF-8 position encoding without text).
    pub byte_offsets_exact: bool,
}

pub fn to_indexio_symbol_kind(kind: SymbolKind) -> IndexioSymbolKind {
    match kind {
        SymbolKind::Function
        | SymbolKind::Macro
        | SymbolKind::Operator
        | SymbolKind::Assertion
        | SymbolKind::Axiom
        | SymbolKind::Theorem
        | SymbolKind::Lemma
        | SymbolKind::Concept => IndexioSymbolKind::Fn,
        SymbolKind::Method
        | SymbolKind::Constructor
        | SymbolKind::AbstractMethod
        | SymbolKind::TraitMethod
        | SymbolKind::ProtocolMethod
        | SymbolKind::StaticMethod
        | SymbolKind::MethodSpecification
        | SymbolKind::Accessor
        | SymbolKind::Getter
        | SymbolKind::Setter => IndexioSymbolKind::Method,
        SymbolKind::Struct => IndexioSymbolKind::Struct,
        SymbolKind::Class
        | SymbolKind::SingletonClass
        | SymbolKind::Object
        | SymbolKind::Instance
        | SymbolKind::Contract
        | SymbolKind::Extension
        | SymbolKind::Mixin => IndexioSymbolKind::Class,
        SymbolKind::Enum => IndexioSymbolKind::Enum,
        SymbolKind::EnumMember => IndexioSymbolKind::Const,
        SymbolKind::Trait | SymbolKind::TypeClass | SymbolKind::Protocol => {
            IndexioSymbolKind::Trait
        }
        SymbolKind::Interface => IndexioSymbolKind::Interface,
        SymbolKind::Module
        | SymbolKind::Namespace
        | SymbolKind::Package
        | SymbolKind::Library
        | SymbolKind::File => IndexioSymbolKind::Mod,
        SymbolKind::Constant => IndexioSymbolKind::Const,
        SymbolKind::Type
        | SymbolKind::TypeAlias
        | SymbolKind::AssociatedType
        | SymbolKind::TypeParameter
        | SymbolKind::DataFamily
        | SymbolKind::TypeFamily
        | SymbolKind::Union
        | SymbolKind::Array
        | SymbolKind::Signature => IndexioSymbolKind::Type,
        SymbolKind::Variable
        | SymbolKind::Field
        | SymbolKind::StaticField
        | SymbolKind::Property
        | SymbolKind::StaticProperty
        | SymbolKind::Parameter
        | SymbolKind::SelfParameter
        | SymbolKind::MethodReceiver
        | SymbolKind::Value
        | SymbolKind::Message
        | SymbolKind::Delegate
        | SymbolKind::Event
        | SymbolKind::Unknown => IndexioSymbolKind::Var,
    }
}

fn is_type_like(kind: SymbolKind) -> bool {
    matches!(
        to_indexio_symbol_kind(kind),
        IndexioSymbolKind::Struct
            | IndexioSymbolKind::Class
            | IndexioSymbolKind::Enum
            | IndexioSymbolKind::Trait
            | IndexioSymbolKind::Interface
            | IndexioSymbolKind::Type
    )
}

fn clean_signature(sig: &str) -> String {
    let normalized: String = sig.split_whitespace().collect::<Vec<_>>().join(" ");
    if normalized.len() <= 240 {
        normalized
    } else {
        let mut end = 240;
        while end > 0 && !normalized.is_char_boundary(end) {
            end -= 1;
        }
        normalized[..end].to_string()
    }
}

/// Best-effort parameter count from signature text, excluding `self`/`this`
/// receivers. Returns 0 when signature or parameter list is unknown.
pub fn param_count_from_signature(sig: &str, kind: IndexioSymbolKind) -> u32 {
    if !matches!(kind, IndexioSymbolKind::Fn | IndexioSymbolKind::Method) {
        return 0;
    }
    let start = match sig.find('(') {
        Some(i) => i + 1,
        None => return 0,
    };
    let bytes = sig.as_bytes();
    let mut depth = 1usize;
    let mut angle_depth = 0usize;
    let mut bracket_depth = 0usize;
    let mut parts: Vec<&str> = Vec::new();
    let mut seg_start = start;
    let mut i = start;
    while i < bytes.len() {
        let c = bytes[i];
        match c {
            b'(' => depth += 1,
            b')' => {
                depth -= 1;
                if depth == 0 {
                    parts.push(&sig[seg_start..i]);
                    break;
                }
            }
            b'<' => angle_depth += 1,
            b'>' if angle_depth > 0 => angle_depth -= 1,
            b'[' => bracket_depth += 1,
            b']' if bracket_depth > 0 => bracket_depth -= 1,
            b',' if depth == 1 && angle_depth == 0 && bracket_depth == 0 => {
                parts.push(&sig[seg_start..i]);
                seg_start = i + 1;
            }
            _ => {}
        }
        i += 1;
    }
    let mut params: Vec<String> = parts
        .into_iter()
        .map(|p| p.trim().to_string())
        .filter(|p| !p.is_empty())
        .collect();
    if params.is_empty() {
        return 0;
    }
    let first = params[0].replace(' ', "");
    if first == "self" || first == "&self" || first == "&mutself" || first == "mutself"
        || first == "this" || first.starts_with("self:") || first.starts_with("&self")
    {
        params.remove(0);
    }
    params.len().min(u32::MAX as usize) as u32
}

fn node_qualifier(key: &str, symbol: Option<&crate::model::SymbolRecord>) -> String {
    if let Some(s) = symbol {
        if let Some(scip) = &s.scip_symbol {
            for d in scip.descriptors.iter().rev().skip(1) {
                if d.name != s.display_name {
                    return d.name.clone();
                }
            }
            if let Some(p) = &scip.package {
                if !p.name.is_empty() {
                    return p.name.clone();
                }
            }
        }
        if let Some(parent_key) = &s.enclosing_symbol {
            return moniker_like_tail(parent_key);
        }
    }
    let _ = key;
    String::new()
}

fn moniker_like_tail(key: &str) -> String {
    key.rsplit(['/', '#', '.', ':'])
        .find(|s| !s.is_empty())
        .unwrap_or(key)
        .trim_matches('`')
        .to_string()
}

fn position_le(a_l: u32, a_c: u32, b_l: u32, b_c: u32) -> bool {
    (a_l, a_c) <= (b_l, b_c)
}

impl NormalizedIndex {
    /// Project one file into `IndexioFileGraph`-compatible shapes plus exact
    /// compiler symbol keys. Returns `None` if `path` is not in `self.files`.
    pub fn to_indexio_file_graph(&self, path: &str) -> Option<IndexioFileProjection> {
        let file = self.file(path)?;
        let mut byte_offsets_exact = true;
        let mut nodes = Vec::new();
        let mut node_symbol_keys: Vec<String> = Vec::new();
        let mut node_full_bounds: Vec<(u32, u32, u32, u32)> = Vec::new();
        let mut def_span_for_parent: Vec<Option<String>> = Vec::new();

        for occ in &file.occurrences {
            if !occ.roles.is_definition || occ.symbol_key.is_empty() {
                continue;
            }
            let sym = self.symbol(&occ.symbol_key);
            let name = sym
                .map(|s| s.display_name.clone())
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| moniker_like_tail(&occ.symbol_key));
            let qualified_name = sym
                .map(|s| s.qualified_name.clone())
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| name.clone());
            let kind = sym
                .map(|s| to_indexio_symbol_kind(s.kind))
                .unwrap_or(IndexioSymbolKind::Var);
            let sig = sym
                .and_then(|s| s.signature.as_deref().or(s.detail.as_deref()))
                .map(clean_signature)
                .unwrap_or_default();
            let param_count = param_count_from_signature(&sig, kind);

            let mut flags = 0u32;
            if sym.and_then(|s| s.scip_symbol.as_ref()).is_some_and(|sc| !sc.is_local) {
                flags |= NODE_FLAG_EXPORTED;
            }
            if occ.roles.is_test {
                flags |= NODE_FLAG_TEST;
            }
            if sig.starts_with("async ") || sig.contains(" async ") {
                flags |= NODE_FLAG_ASYNC;
            }
            if (matches!(kind, IndexioSymbolKind::Fn | IndexioSymbolKind::Method))
                && sig.contains('<')
            {
                flags |= NODE_FLAG_GENERIC;
            }
            if matches!(
                sym.map(|s| s.kind),
                Some(
                    SymbolKind::StaticMethod
                        | SymbolKind::StaticField
                        | SymbolKind::StaticProperty
                        | SymbolKind::Constant
                )
            ) {
                flags |= NODE_FLAG_STATIC;
            }

            let r = &occ.range;
            let start_byte = match r.start_byte {
                Some(b) => b,
                None => {
                    byte_offsets_exact = false;
                    0
                }
            };
            let end_byte = match r.end_byte {
                Some(b) => b,
                None => {
                    byte_offsets_exact = false;
                    r.end_col.saturating_sub(r.start_col)
                }
            };
            if r.column_unit != crate::model::ColumnUnit::Utf8Byte {
                byte_offsets_exact = false;
            }

            let enclosing_key = sym.and_then(|s| s.enclosing_symbol.clone());
            let bounds = occ.enclosing_range.unwrap_or(*r);
            node_full_bounds.push((
                bounds.start_line,
                bounds.start_col,
                bounds.end_line,
                bounds.end_col,
            ));
            def_span_for_parent.push(enclosing_key);

            nodes.push(IndexioGraphNode {
                parent: None,
                name,
                qualified_name,
                kind,
                start_byte,
                end_byte,
                start_line: r.start_line_1based(),
                end_line: r.end_line_1based(),
                col: r.start_col,
                end_col: r.end_col,
                signature: sig,
                param_count,
                flags,
            });
            node_symbol_keys.push(occ.symbol_key.clone());
        }

        // Map first definition node index per symbol key (nodes in position order).
        let mut first_node_by_key: BTreeMap<String, u32> = BTreeMap::new();
        for (i, key) in node_symbol_keys.iter().enumerate() {
            first_node_by_key.entry(key.clone()).or_insert(i as u32);
        }
        for i in 0..nodes.len() {
            if let Some(enclosing) = &def_span_for_parent[i] {
                if let Some(&p) = first_node_by_key.get(enclosing) {
                    if p != i as u32 {
                        nodes[i].parent = Some(p);
                    }
                }
            }
        }

        // Sort node intervals for sweep-line enclosing lookup of references.
        let mut interval_order: Vec<usize> = (0..nodes.len()).collect();
        interval_order.sort_by_key(|&i| {
            (node_full_bounds[i].0, node_full_bounds[i].1, -(node_full_bounds[i].2 as i64), -(node_full_bounds[i].3 as i64))
        });

        let mut refs = Vec::new();
        let mut ref_symbol_keys = Vec::new();
        let mut imports = Vec::new();

        for occ in &file.occurrences {
            let r = &occ.range;
            if r.column_unit != crate::model::ColumnUnit::Utf8Byte {
                byte_offsets_exact = false;
            }
            let sym = self.symbol(&occ.symbol_key);

            if occ.roles.is_import && !occ.roles.is_definition {
                let (module, imported_name) = match sym {
                    Some(s) => {
                        let module = s
                            .package_key
                            .as_ref()
                            .and_then(|pk| self.package(pk))
                            .map(|p| p.name.clone())
                            .unwrap_or_else(|| node_qualifier(&occ.symbol_key, sym));
                        (module, s.display_name.clone())
                    }
                    None => (String::new(), moniker_like_tail(&occ.symbol_key)),
                };
                imports.push(IndexioGraphImport {
                    module,
                    imported_name: imported_name.clone(),
                    local_alias: imported_name,
                    line: r.start_line_1based(),
                    col: r.start_col,
                    flags: 0,
                });
            }

            if occ.roles.is_definition || occ.roles.is_declaration || occ.symbol_key.is_empty() {
                continue;
            }
            let mut ref_flags = 0u32;
            let (target_kind_enum, name, qualifier) = match sym {
                Some(s) => {
                    let rk = match s.kind {
                        SymbolKind::Macro => {
                            ref_flags |= REF_FLAG_MACRO;
                            IndexioRefKind::Value
                        }
                        SymbolKind::Constructor => {
                            ref_flags |= REF_FLAG_CONSTRUCTOR;
                            IndexioRefKind::Value
                        }
                        k if is_type_like(k) => IndexioRefKind::Type,
                        _ => IndexioRefKind::Value,
                    };
                    let q = node_qualifier(&occ.symbol_key, Some(s));
                    (rk, s.display_name.clone(), q)
                }
                None => (
                    IndexioRefKind::Value,
                    moniker_like_tail(&occ.symbol_key),
                    String::new(),
                ),
            };

            // Find innermost enclosing definition node by range containment.
            let mut from_local: Option<u32> = None;
            for &idx in interval_order.iter().rev() {
                let (sl, sc, el, ec) = node_full_bounds[idx];
                let inside = position_le(sl, sc, r.start_line, r.start_col)
                    && position_le(r.end_line, r.end_col, el, ec);
                if inside {
                    from_local = Some(idx as u32);
                    break;
                }
            }

            let target_local = first_node_by_key.get(&occ.symbol_key).copied();
            refs.push(IndexioGraphRef {
                kind: target_kind_enum,
                from_local,
                name,
                qualifier,
                import_alias: None,
                target_local,
                line: r.start_line_1based(),
                col: r.start_col,
                end_col: r.end_col,
                arg_count: 0,
                flags: ref_flags,
            });
            ref_symbol_keys.push(occ.symbol_key.clone());
        }

        Some(IndexioFileProjection {
            path: file.path.clone(),
            graph: IndexioFileGraph {
                nodes,
                refs,
                imports,
            },
            node_symbol_keys,
            ref_symbol_keys,
            byte_offsets_exact,
        })
    }

    /// Project every file in deterministic path order.
    pub fn to_indexio_file_graphs(&self) -> Vec<IndexioFileProjection> {
        self.files
            .iter()
            .filter_map(|f| self.to_indexio_file_graph(&f.path))
            .collect()
    }
}
