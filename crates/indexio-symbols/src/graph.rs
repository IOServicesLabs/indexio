//! Per-file property graph extraction from an already-parsed tree-sitter AST.
//!
//! [`build_graph`] is called by the crate's single-parse entry point so
//! legacy `SymbolRec`/`CallRec` output and graph facts come from one parse.
//! Nodes mirror the deduped legacy definitions one-to-one (node index = local
//! ID = index of the corresponding `SymbolRec`), with containment `parent`
//! links taken from real AST ancestor graph nodes rather than string scope
//! splitting. Reference edges carry real name spans, qualifiers, argument
//! counts, import binding links, and conservative same-file target links:
//! `target_local` is only `Some` when exactly one compatible same-file node
//! matches, never a guess among same-named methods.

use crate::{go_receiver_type, text, CallSite};
use indexio_types::{
    FileGraph, GraphImport, GraphNode, GraphRef, Lang, RefKind, SymbolKind, SymbolRec,
    IMPORT_FLAG_DEFAULT, IMPORT_FLAG_NAMESPACE, IMPORT_FLAG_REEXPORT, IMPORT_FLAG_SIDE_EFFECT,
    IMPORT_FLAG_TYPE_ONLY, IMPORT_FLAG_WILDCARD, NODE_FLAG_ASYNC, NODE_FLAG_EXPORTED,
    NODE_FLAG_GENERIC, NODE_FLAG_IMPL_BLOCK, NODE_FLAG_STATIC, NODE_FLAG_TEST,
    NODE_FLAG_TRAIT_IMPL, REF_FLAG_CONSTRUCTOR, REF_FLAG_JSX, REF_FLAG_MACRO, REF_FLAG_METHOD,
    REF_FLAG_SELF,
};
use std::collections::HashMap;
use tree_sitter::Node;

const TYPE_CONTAINERS: &[SymbolKind] = &[
    SymbolKind::Struct,
    SymbolKind::Class,
    SymbolKind::Impl,
    SymbolKind::Trait,
    SymbolKind::Interface,
];

const MAX_SIGNATURE_BYTES: usize = 240;

/// Build the graph for `lang` given deduped, line-sorted legacy `defs` and the
/// already-collected legacy call sites.
pub(crate) fn build_graph(
    lang: Lang,
    root: Node,
    content: &[u8],
    defs: &[(SymbolRec, Node<'_>)],
    calls: &[CallSite<'_>],
) -> FileGraph {
    let mut node_map: HashMap<usize, u32> = HashMap::with_capacity(defs.len());
    for (i, (_, def_node)) in defs.iter().enumerate() {
        node_map.entry(def_node.id()).or_insert(i as u32);
        if def_node.kind() == "function_declarator" {
            if let Some(fd) = def_node
                .parent()
                .filter(|p| p.kind() == "function_definition")
            {
                node_map.entry(fd.id()).or_insert(i as u32);
            }
        }
    }

    // Pass 1: containment parents and basic node records.
    let mut extra_scope: Vec<Option<String>> = Vec::with_capacity(defs.len());
    let mut nodes: Vec<GraphNode> = Vec::with_capacity(defs.len());

    for (i, (s, def_node)) in defs.iter().enumerate() {
        let parent = nearest_node_ancestor_except(*def_node, i as u32, &node_map);
        let mut qprefix: Option<String> = None;

        if lang == Lang::Go && s.kind == SymbolKind::Method {
            if let Some(rt) = go_receiver_type(content, *def_node) {
                qprefix = Some(rt);
            }
        }

        if lang == Lang::Cpp
            && matches!(
                def_node.kind(),
                "function_definition" | "function_declarator"
            )
        {
            if let Some(scope) = cpp_declarator_scope(*def_node, content) {
                qprefix = Some(scope);
            }
        }

        extra_scope.push(qprefix);

        let pos = def_node.start_position();
        let end = def_node.end_position();
        nodes.push(GraphNode {
            parent,
            name: s.name.clone(),
            qualified_name: String::new(),
            kind: s.kind,
            start_byte: def_node.start_byte() as u32,
            end_byte: def_node.end_byte() as u32,
            start_line: pos.row as u32 + 1,
            end_line: end.row as u32 + 1,
            col: pos.column as u32,
            end_col: end.column as u32,
            signature: signature_of(*def_node, content),
            param_count: param_count_of(lang, *def_node, content),
            flags: node_flags(lang, *def_node, s, content),
        });
    }

    // Pass 2: memoized qualified names (independent of node order).
    let mut qnames: Vec<Option<String>> = vec![None; nodes.len()];
    for i in 0..nodes.len() {
        let qn = node_qname(i, &nodes, &extra_scope, &mut qnames);
        nodes[i].qualified_name = qn;
    }

    let mut imports = collect_imports(lang, root, content);
    imports.sort_by_key(|im| (im.line, im.col));
    let binding_to_import = build_binding_map(lang, &imports);

    // Index names for O(1) typical same-file target lookup.
    let mut by_name: HashMap<&str, Vec<u32>> = HashMap::with_capacity(nodes.len());
    for (i, n) in nodes.iter().enumerate() {
        by_name.entry(n.name.as_str()).or_default().push(i as u32);
    }
    let mut const_by_name: HashMap<String, Vec<u32>> = HashMap::new();
    for (i, n) in nodes.iter().enumerate() {
        if n.kind == SymbolKind::Const {
            const_by_name
                .entry(n.name.clone())
                .or_default()
                .push(i as u32);
        }
    }

    let mut out_refs: Vec<GraphRef> = Vec::with_capacity(calls.len() + defs.len());

    // Call references from the shared legacy call sites.
    for site in calls {
        let mut ident = callee_ident_node(site.callee_node);
        if text(content, ident) != site.callee {
            ident = site.callee_node;
        }
        let base_callee = call_base_callee(site.call_node, site.callee_node);
        let qualifier = prefix_qualifier(base_callee, ident, content);
        let line = ident.start_position().row as u32 + 1;
        let col = ident.start_position().column as u32;
        let end_col = span_end_col(ident, line, col);
        let mut flags = 0u32;
        let kind = site.call_node.kind();
        if kind == "macro_invocation" {
            flags |= REF_FLAG_MACRO;
        }
        if is_constructor_call(site.call_node) {
            flags |= REF_FLAG_CONSTRUCTOR;
        }
        if matches!(kind, "jsx_opening_element" | "jsx_self_closing_element") {
            flags |= REF_FLAG_JSX;
        }
        if !qualifier.is_empty() {
            flags |= REF_FLAG_METHOD;
        }
        if is_self_qualifier(&qualifier) {
            flags |= REF_FLAG_SELF;
        }

        let from_local = enclosing_local(site.call_node, &node_map);
        let import_alias = find_import_alias(&binding_to_import, &qualifier, &site.callee);
        let target_qualifier =
            effective_target_qualifier(lang, &qualifier, from_local, &defs, content);
        let target_local = resolve_target_local(
            RefKind::Call,
            &site.callee,
            &target_qualifier,
            from_local,
            &nodes,
            &by_name,
            flags & REF_FLAG_CONSTRUCTOR != 0 || qualifier.is_empty(),
        );
        let arg_count = arg_count_of(site.call_node);

        out_refs.push(GraphRef {
            kind: RefKind::Call,
            from_local,
            name: site.callee.clone(),
            qualifier,
            import_alias,
            target_local,
            line,
            col,
            end_col,
            arg_count,
            flags,
        });
    }

    // AST walk for imports-driven edges (heritage), type refs, and value refs.
    let mut ctx = RefContext {
        lang,
        content,
        node_map: &node_map,
        by_name: &by_name,
        nodes: &nodes,
        const_by_name: &const_by_name,
        binding_to_import: &binding_to_import,
        refs: &mut out_refs,
    };
    walk_refs(root, &mut ctx);

    out_refs.sort_by_key(|r| (r.line, r.col, r.kind.as_u8()));
    FileGraph {
        nodes,
        refs: out_refs,
        imports,
    }
}

// ---------------------------------------------------------------------------
// Qualified names and containment
// ---------------------------------------------------------------------------

fn node_qname(
    idx: usize,
    nodes: &[GraphNode],
    extra_scope: &[Option<String>],
    memo: &mut [Option<String>],
) -> String {
    if let Some(Some(q)) = memo.get(idx) {
        return q.clone();
    }
    let n = &nodes[idx];
    let parent_q = n
        .parent
        .map(|p| node_qname(p as usize, nodes, extra_scope, memo));
    let mut comps: Vec<String> = Vec::new();
    if let Some(pq) = parent_q {
        if !pq.is_empty() {
            comps.push(pq);
        }
    }
    if let Some(es) = &extra_scope[idx] {
        // Only add extra scope when it is not already the tail of the parent path.
        let tail_ok = comps.last().map_or(true, |last| last != es);
        if tail_ok {
            comps.push(es.clone());
        }
    }
    comps.push(n.name.clone());
    let q = comps.join("::");
    memo[idx] = Some(q.clone());
    q
}

fn nearest_node_ancestor(node: Node, node_map: &HashMap<usize, u32>) -> Option<u32> {
    nearest_node_ancestor_except(node, u32::MAX, node_map)
}

fn nearest_node_ancestor_except(
    node: Node,
    self_idx: u32,
    node_map: &HashMap<usize, u32>,
) -> Option<u32> {
    let mut cur = node.parent();
    while let Some(n) = cur {
        if let Some(&idx) = node_map.get(&n.id()) {
            if idx != self_idx {
                return Some(idx);
            }
        }
        cur = n.parent();
    }
    None
}

fn enclosing_local(node: Node, node_map: &HashMap<usize, u32>) -> Option<u32> {
    nearest_node_ancestor(node, node_map)
}

fn cpp_declarator_scope(def_node: Node, content: &[u8]) -> Option<String> {
    let mut cur = if def_node.kind() == "function_declarator" {
        def_node
    } else {
        def_node.child_by_field_name("declarator")?
    };
    while cur.kind() != "function_declarator" {
        cur = cur.child_by_field_name("declarator")?;
    }
    let d = cur.child_by_field_name("declarator")?;
    if d.kind() == "qualified_identifier" {
        if let Some(scope) = d.child_by_field_name("scope") {
            let s = text(content, scope);
            if !s.is_empty() {
                return Some(s);
            }
        }
        // Fallback: everything before the final identifier.
        return strip_last_segment(&text(content, d));
    }
    None
}

// ---------------------------------------------------------------------------
// Signatures, parameter counts, flags
// ---------------------------------------------------------------------------

fn signature_of(def_node: Node, content: &[u8]) -> String {
    let start = def_node.start_byte();
    let max_end = def_node.end_byte().min(start + 4096);
    let mut end = def_node
        .child_by_field_name("body")
        .map(|b| b.start_byte())
        .unwrap_or(0);
    if end <= start || end > max_end {
        if def_node.kind() == "variable_declarator" {
            if let Some(v) = def_node.child_by_field_name("value") {
                end = v.start_byte();
            }
        }
        if end <= start || end > max_end {
            let raw = &content[start..max_end];
            let slice = match std::str::from_utf8(raw) {
                Ok(s) => s,
                Err(_) => return String::new(),
            };
            let cut = slice
                .find(['\n', '\r', '{', ';', '='])
                .map(|i| start + i)
                .unwrap_or(max_end);
            end = cut;
        }
    }
    let raw = String::from_utf8_lossy(&content[start..end.max(start).min(max_end)]);
    let collapsed = raw.split_whitespace().collect::<Vec<_>>().join(" ");
    truncate_bytes(&collapsed, MAX_SIGNATURE_BYTES)
}

fn truncate_bytes(s: &str, max: usize) -> String {
    if s.len() <= max {
        return s.to_string();
    }
    let mut end = max;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    s[..end].to_string()
}

fn params_node_of(lang: Lang, def_node: Node) -> Option<Node> {
    if let Some(p) = def_node.child_by_field_name("parameters") {
        return Some(p);
    }
    if lang == Lang::Cpp && def_node.kind() == "function_definition" {
        let mut cur = def_node.child_by_field_name("declarator");
        while let Some(c) = cur {
            if let Some(p) = c.child_by_field_name("parameters") {
                return Some(p);
            }
            cur = c.child_by_field_name("declarator");
        }
        return None;
    }
    if lang == Lang::TsJs && def_node.kind() == "variable_declarator" {
        return find_fn_value_params(def_node.child_by_field_name("value")?, 0);
    }
    None
}

fn find_fn_value_params(node: Node, depth: u32) -> Option<Node> {
    if depth > 6 {
        return None;
    }
    if matches!(
        node.kind(),
        "arrow_function" | "function_expression" | "function"
    ) {
        return node
            .child_by_field_name("parameters")
            .or_else(|| first_named_param_child(node));
    }
    for i in 0..node.named_child_count() {
        if let Some(ch) = node.named_child(i) {
            if matches!(
                ch.kind(),
                "arguments" | "parenthesized_expression" | "call_expression" | "identifier"
            ) {
                continue;
            }
            if let Some(p) = find_fn_value_params(ch, depth + 1) {
                return Some(p);
            }
        }
    }
    None
}

fn first_named_param_child(node: Node) -> Option<Node> {
    for i in 0..node.named_child_count() {
        let c = node.named_child(i)?;
        if c.kind() == "identifier" {
            return Some(c);
        }
    }
    None
}

fn param_count_of(lang: Lang, def_node: Node, content: &[u8]) -> u32 {
    if def_node.kind() == "variable_declarator" && lang == Lang::TsJs {
        if let Some(v) = def_node.child_by_field_name("value") {
            if let Some(p) = find_fn_value_params(v, 0) {
                return count_param_nodes(p, content);
            }
        }
        // Non-function const initializers have no parameters.
        return 0;
    }
    match params_node_of(lang, def_node) {
        Some(p) => count_param_nodes(p, content),
        None => 0,
    }
}

fn count_param_nodes(params: Node, content: &[u8]) -> u32 {
    match params.kind() {
        "parameters" => {
            // Rust `parameters`, Python `parameters`, TS `formal_parameters`.
            let mut count = 0u32;
            let mut seen_first = false;
            for i in 0..params.named_child_count() {
                let Some(c) = params.named_child(i) else {
                    continue;
                };
                if c.kind() == "comment" {
                    continue;
                }
                if matches!(
                    c.kind(),
                    "identifier"
                        | "self_parameter"
                        | "parameter"
                        | "typed_parameter"
                        | "default_parameter"
                        | "typed_default_parameter"
                        | "required_parameter"
                        | "optional_parameter"
                        | "assignment_pattern"
                        | "rest_pattern"
                        | "list_splat_pattern"
                        | "dictionary_splat_pattern"
                ) {
                    if c.kind() == "self_parameter" {
                        seen_first = true;
                        continue;
                    }
                    if lang_py_self_like(c, content) && !seen_first {
                        seen_first = true;
                        continue;
                    }
                    seen_first = true;
                    count += 1;
                }
            }
            count
        }
        "parameter_list" => {
            // Go `parameter_list` or C++ `parameter_list`.
            let mut count = 0u32;
            for i in 0..params.named_child_count() {
                let Some(c) = params.named_child(i) else {
                    continue;
                };
                if c.kind() == "comment" {
                    continue;
                }
                if c.kind() == "parameter_declaration" {
                    let mut names = 0u32;
                    for j in 0..c.child_count() {
                        if c.field_name_for_child(j as u32) == Some("name") {
                            names += 1;
                        }
                    }
                    count += names.max(1);
                } else {
                    count += 1;
                }
            }
            count
        }
        "formal_parameters" => {
            // Java formal_parameters (or TS if reached via another route).
            let mut count = 0;
            for i in 0..params.named_child_count() {
                if let Some(c) = params.named_child(i) {
                    if c.kind() != "comment" {
                        count += 1;
                    }
                }
            }
            count
        }
        // Single identifier parameter (arrow `x => ...`).
        "identifier" | "required_parameter" | "optional_parameter" => 1,
        _ => 0,
    }
}

fn lang_py_self_like(param: Node, content: &[u8]) -> bool {
    let first_ident = if param.kind() == "identifier" {
        Some(param)
    } else {
        (0..param.named_child_count()).find_map(|i| {
            let c = param.named_child(i)?;
            (c.kind() == "identifier").then_some(c)
        })
    };
    first_ident
        .map(|id| {
            let t = text(content, id);
            t == "self" || t == "cls"
        })
        .unwrap_or(false)
}

fn node_flags(lang: Lang, def_node: Node, sym: &SymbolRec, content: &[u8]) -> u32 {
    let mut flags = 0u32;
    let name = &sym.name;

    let has_child_kind = |k: &str| -> bool {
        (0..def_node.child_count()).any(|i| def_node.child(i).is_some_and(|c| c.kind() == k))
    };
    let modifier_text = || -> String {
        (0..def_node.named_child_count())
            .filter_map(|i| def_node.named_child(i))
            .filter(|c| c.kind() == "modifiers" || c.kind() == "function_modifiers")
            .map(|m| text(content, m))
            .collect::<Vec<_>>()
            .join(" ")
    };
    let mods = modifier_text();

    match lang {
        Lang::Rust => {
            let is_pub = (0..def_node.child_count()).any(|i| {
                def_node
                    .child(i)
                    .is_some_and(|c| c.kind() == "visibility_modifier")
            });
            if is_pub {
                flags |= NODE_FLAG_EXPORTED;
            }
            let fmods = def_node
                .child_by_field_name("function_modifiers")
                .or_else(|| {
                    (0..def_node.named_child_count())
                        .filter_map(|i| def_node.named_child(i))
                        .find(|c| c.kind() == "function_modifiers")
                })
                .map(|m| text(content, m))
                .unwrap_or_default();
            if fmods.split_whitespace().any(|w| w == "async") {
                flags |= NODE_FLAG_ASYNC;
            }
            if has_test_attr_rust(def_node, content) {
                flags |= NODE_FLAG_TEST;
            }
            if def_node.kind() == "impl_item" {
                flags |= NODE_FLAG_IMPL_BLOCK;
                if def_node.child_by_field_name("trait").is_some() {
                    flags |= NODE_FLAG_TRAIT_IMPL;
                }
            }
        }
        Lang::Python => {
            if !name.starts_with('_') {
                flags |= NODE_FLAG_EXPORTED;
            }
            if has_child_kind("async") {
                flags |= NODE_FLAG_ASYNC;
            }
            let decorated = def_node
                .parent()
                .filter(|p| p.kind() == "decorated_definition")
                .map(|p| text(content, p))
                .unwrap_or_default();
            if name.starts_with("test_") || decorated.contains("test") && decorated.contains('@') {
                flags |= NODE_FLAG_TEST;
            }
        }
        Lang::Go => {
            if name.chars().next().is_some_and(|c| c.is_uppercase()) {
                flags |= NODE_FLAG_EXPORTED;
            }
        }
        Lang::TsJs => {
            if is_ts_exported(def_node) {
                flags |= NODE_FLAG_EXPORTED;
            }
            if has_child_kind("async") {
                flags |= NODE_FLAG_ASYNC;
            }
            if name.starts_with("test") {
                flags |= NODE_FLAG_TEST;
            }
            if has_child_kind("static") {
                flags |= NODE_FLAG_STATIC;
            }
        }
        Lang::Java => {
            if mods.split_whitespace().any(|w| w == "public") {
                flags |= NODE_FLAG_EXPORTED;
            }
            if mods.split_whitespace().any(|w| w == "static") {
                flags |= NODE_FLAG_STATIC;
            }
            if mods.split_whitespace().any(|w| w == "async") || has_child_kind("async") {
                flags |= NODE_FLAG_ASYNC;
            }
            if mods.contains("Test") || name.starts_with("test") {
                flags |= NODE_FLAG_TEST;
            }
        }
        Lang::Cpp => {
            if !mods.contains("static") {
                flags |= NODE_FLAG_EXPORTED;
            }
            if mods.contains("static") {
                flags |= NODE_FLAG_STATIC;
            }
        }
        Lang::Unknown | Lang::Text => {}
    }

    if def_node.child_by_field_name("type_parameters").is_some() {
        flags |= NODE_FLAG_GENERIC;
    }
    flags
}

fn has_test_attr_rust(def_node: Node, content: &[u8]) -> bool {
    let mut cur = def_node.prev_named_sibling();
    while let Some(n) = cur {
        if n.kind() == "attribute_item" || n.kind() == "inner_attribute_item" {
            if text(content, n).contains("test") {
                return true;
            }
            cur = n.prev_named_sibling();
        } else {
            break;
        }
    }
    false
}

fn is_ts_exported(def_node: Node) -> bool {
    let mut cur = def_node.parent();
    let mut hops = 0;
    while let Some(p) = cur {
        if p.kind() == "export_statement" {
            return true;
        }
        if !matches!(p.kind(), "lexical_declaration" | "variable_declaration") {
            break;
        }
        hops += 1;
        if hops > 2 {
            break;
        }
        cur = p.parent();
    }
    false
}

// ---------------------------------------------------------------------------
// Imports
// ---------------------------------------------------------------------------

fn string_literal_inner(content: &[u8], node: Node) -> String {
    if node.kind() == "string" || node.kind() == "string_literal" {
        for i in 0..node.named_child_count() {
            if let Some(c) = node.named_child(i) {
                if c.kind() == "string_fragment" || c.kind() == "interpreted_string_literal_content"
                {
                    return text(content, c);
                }
            }
        }
    }
    let raw = text(content, node);
    let t = raw.trim();
    t.trim_matches(|c| c == '"' || c == '\'' || c == '`')
        .to_string()
}

fn unquote_module(s: &str) -> String {
    let t = s.trim();
    if (t.starts_with('<') && t.ends_with('>')) || (t.starts_with('"') && t.ends_with('"')) {
        if t.len() >= 2 {
            return t[1..t.len() - 1].to_string();
        }
    }
    t.to_string()
}

fn import_pos(node: Node) -> (u32, u32) {
    let p = node.start_position();
    (p.row as u32 + 1, p.column as u32)
}

fn collect_imports(lang: Lang, root: Node, content: &[u8]) -> Vec<GraphImport> {
    let mut out = Vec::new();
    let mut stack = vec![root];
    while let Some(n) = stack.pop() {
        match (lang, n.kind()) {
            (Lang::Rust, "use_declaration") => {
                let reexport = (0..n.child_count()).any(|i| {
                    n.child(i)
                        .is_some_and(|c| c.kind() == "visibility_modifier")
                });
                if let Some(arg) = n.child_by_field_name("argument") {
                    let flags = if reexport { IMPORT_FLAG_REEXPORT } else { 0 };
                    collect_rust_use(arg, "", flags, content, &mut out);
                }
            }
            (Lang::Python, "import_statement") => {
                for i in 0..n.named_child_count() {
                    let Some(c) = n.named_child(i) else { continue };
                    match c.kind() {
                        "dotted_name" => {
                            let module = text(content, c);
                            let local = module.split('.').next().unwrap_or(&module).to_string();
                            let (line, col) = import_pos(c);
                            out.push(GraphImport {
                                module,
                                imported_name: String::new(),
                                local_alias: local,
                                line,
                                col,
                                flags: 0,
                            });
                        }
                        "aliased_import" => {
                            let module = c
                                .child_by_field_name("name")
                                .map(|p| text(content, p))
                                .unwrap_or_default();
                            let local = c
                                .child_by_field_name("alias")
                                .map(|a| text(content, a))
                                .unwrap_or_default();
                            let (line, col) = import_pos(c);
                            out.push(GraphImport {
                                module,
                                imported_name: String::new(),
                                local_alias: local,
                                line,
                                col,
                                flags: 0,
                            });
                        }
                        _ => {}
                    }
                }
            }
            (Lang::Python, "import_from_statement") => {
                let module = n
                    .child_by_field_name("module_name")
                    .map(|m| text(content, m))
                    .unwrap_or_default();
                for i in 0..n.child_count() {
                    if n.field_name_for_child(i as u32) == Some("module_name") {
                        continue;
                    }
                    let Some(c) = n.child(i) else { continue };
                    if !c.is_named() {
                        continue;
                    }
                    let (line, col) = import_pos(c);
                    match c.kind() {
                        "dotted_name" | "identifier" => {
                            let name = text(content, c);
                            out.push(GraphImport {
                                module: module.clone(),
                                imported_name: name.clone(),
                                local_alias: name,
                                line,
                                col,
                                flags: 0,
                            });
                        }
                        "aliased_import" => {
                            let name = c
                                .child_by_field_name("name")
                                .map(|p| text(content, p))
                                .unwrap_or_default();
                            let local = c
                                .child_by_field_name("alias")
                                .map(|a| text(content, a))
                                .unwrap_or_else(|| name.clone());
                            out.push(GraphImport {
                                module: module.clone(),
                                imported_name: name,
                                local_alias: local,
                                line,
                                col,
                                flags: 0,
                            });
                        }
                        "wildcard_import" => {
                            out.push(GraphImport {
                                module: module.clone(),
                                imported_name: "*".into(),
                                local_alias: String::new(),
                                line,
                                col,
                                flags: IMPORT_FLAG_WILDCARD,
                            });
                        }
                        _ => {}
                    }
                }
            }
            (Lang::TsJs, "import_statement") => {
                let Some(src) = n.child_by_field_name("source") else {
                    continue;
                };
                let module = string_literal_inner(content, src);
                let mut base_flags = 0u32;
                if (0..n.child_count()).any(|i| n.child(i).is_some_and(|c| c.kind() == "type")) {
                    base_flags |= IMPORT_FLAG_TYPE_ONLY;
                }
                let clause = (0..n.named_child_count())
                    .filter_map(|i| n.named_child(i))
                    .find(|c| c.kind() == "import_clause");
                let mut pushed = false;
                if let Some(cl) = clause {
                    for i in 0..cl.named_child_count() {
                        let Some(ch) = cl.named_child(i) else {
                            continue;
                        };
                        match ch.kind() {
                            "identifier" => {
                                let (line, col) = import_pos(ch);
                                out.push(GraphImport {
                                    module: module.clone(),
                                    imported_name: "default".into(),
                                    local_alias: text(content, ch),
                                    line,
                                    col,
                                    flags: base_flags | IMPORT_FLAG_DEFAULT,
                                });
                                pushed = true;
                            }
                            "namespace_import" => {
                                let local = (0..ch.named_child_count())
                                    .filter_map(|k| ch.named_child(k))
                                    .find(|c| c.kind() == "identifier")
                                    .map(|id| text(content, id))
                                    .unwrap_or_default();
                                let (line, col) = import_pos(ch);
                                out.push(GraphImport {
                                    module: module.clone(),
                                    imported_name: "*".into(),
                                    local_alias: local,
                                    line,
                                    col,
                                    flags: base_flags
                                        | IMPORT_FLAG_WILDCARD
                                        | IMPORT_FLAG_NAMESPACE,
                                });
                                pushed = true;
                            }
                            "named_imports" => {
                                for k in 0..ch.named_child_count() {
                                    let Some(spec) = ch.named_child(k) else {
                                        continue;
                                    };
                                    if spec.kind() != "import_specifier" {
                                        continue;
                                    }
                                    let orig = spec
                                        .child_by_field_name("name")
                                        .map(|x| text(content, x))
                                        .unwrap_or_default();
                                    if orig.is_empty() {
                                        continue;
                                    }
                                    let local = spec
                                        .child_by_field_name("alias")
                                        .map(|x| text(content, x))
                                        .unwrap_or_else(|| orig.clone());
                                    let mut f = base_flags;
                                    if (0..spec.child_count())
                                        .any(|m| spec.child(m).is_some_and(|c| c.kind() == "type"))
                                    {
                                        f |= IMPORT_FLAG_TYPE_ONLY;
                                    }
                                    let (line, col) = import_pos(spec);
                                    out.push(GraphImport {
                                        module: module.clone(),
                                        imported_name: orig,
                                        local_alias: local,
                                        line,
                                        col,
                                        flags: f,
                                    });
                                }
                                pushed = true;
                            }
                            _ => {}
                        }
                    }
                }
                if !pushed {
                    let (line, col) = import_pos(n);
                    out.push(GraphImport {
                        module,
                        imported_name: String::new(),
                        local_alias: String::new(),
                        line,
                        col,
                        flags: base_flags | IMPORT_FLAG_SIDE_EFFECT,
                    });
                }
            }
            (Lang::TsJs, "export_statement") => {
                if let Some(src) = n.child_by_field_name("source") {
                    let module = string_literal_inner(content, src);
                    let mut base = IMPORT_FLAG_REEXPORT;
                    if (0..n.child_count()).any(|i| n.child(i).is_some_and(|c| c.kind() == "type"))
                    {
                        base |= IMPORT_FLAG_TYPE_ONLY;
                    }
                    if let Some(cl) = (0..n.named_child_count())
                        .filter_map(|i| n.named_child(i))
                        .find(|c| c.kind() == "export_clause")
                    {
                        for k in 0..cl.named_child_count() {
                            let Some(spec) = cl.named_child(k) else {
                                continue;
                            };
                            if spec.kind() != "export_specifier" {
                                continue;
                            }
                            let orig = spec
                                .child_by_field_name("name")
                                .map(|x| text(content, x))
                                .unwrap_or_default();
                            if orig.is_empty() {
                                continue;
                            }
                            let exported = spec
                                .child_by_field_name("alias")
                                .map(|x| text(content, x))
                                .unwrap_or_else(|| orig.clone());
                            let (line, col) = import_pos(spec);
                            out.push(GraphImport {
                                module: module.clone(),
                                imported_name: orig,
                                local_alias: exported,
                                line,
                                col,
                                flags: base,
                            });
                        }
                    } else if let Some(ns) = (0..n.named_child_count())
                        .filter_map(|i| n.named_child(i))
                        .find(|c| c.kind() == "namespace_export")
                    {
                        let local = (0..ns.named_child_count())
                            .filter_map(|k| ns.named_child(k))
                            .find(|c| c.kind() == "identifier")
                            .map(|id| text(content, id))
                            .unwrap_or_default();
                        let (line, col) = import_pos(ns);
                        out.push(GraphImport {
                            module,
                            imported_name: "*".into(),
                            local_alias: local,
                            line,
                            col,
                            flags: base | IMPORT_FLAG_WILDCARD | IMPORT_FLAG_NAMESPACE,
                        });
                    } else {
                        let (line, col) = import_pos(n);
                        out.push(GraphImport {
                            module,
                            imported_name: "*".into(),
                            local_alias: String::new(),
                            line,
                            col,
                            flags: base | IMPORT_FLAG_WILDCARD,
                        });
                    }
                }
            }
            (Lang::Go, "import_spec") => {
                if let Some(p) = n.child_by_field_name("path") {
                    let module = text(content, p)
                        .trim()
                        .trim_matches(|c| c == '"' || c == '`')
                        .to_string();
                    let (line, col) = import_pos(n);
                    let name_node = n.child_by_field_name("name");
                    match name_node {
                        None => {
                            let local = module.rsplit('/').next().unwrap_or(&module).to_string();
                            out.push(GraphImport {
                                module,
                                imported_name: String::new(),
                                local_alias: local,
                                line,
                                col,
                                flags: 0,
                            });
                        }
                        Some(nm) if nm.kind() == "dot" || text(content, nm) == "." => {
                            out.push(GraphImport {
                                module,
                                imported_name: "*".into(),
                                local_alias: String::new(),
                                line,
                                col,
                                flags: IMPORT_FLAG_WILDCARD,
                            });
                        }
                        Some(nm) if nm.kind() == "blank_identifier" || text(content, nm) == "_" => {
                            out.push(GraphImport {
                                module,
                                imported_name: String::new(),
                                local_alias: String::new(),
                                line,
                                col,
                                flags: IMPORT_FLAG_SIDE_EFFECT,
                            });
                        }
                        Some(nm) => {
                            out.push(GraphImport {
                                module,
                                imported_name: String::new(),
                                local_alias: text(content, nm),
                                line,
                                col,
                                flags: 0,
                            });
                        }
                    }
                }
            }
            (Lang::Java, "import_declaration") => {
                let scoped = (0..n.named_child_count())
                    .filter_map(|i| n.named_child(i))
                    .find(|c| c.kind() == "scoped_identifier" || c.kind() == "identifier");
                if let Some(sc) = scoped {
                    let (line, col) = import_pos(sc);
                    let is_wild = (0..n.named_child_count())
                        .filter_map(|i| n.named_child(i))
                        .any(|c| c.kind() == "asterisk")
                        || text(content, n).contains(".*");
                    if is_wild {
                        out.push(GraphImport {
                            module: text(content, sc),
                            imported_name: "*".into(),
                            local_alias: String::new(),
                            line,
                            col,
                            flags: IMPORT_FLAG_WILDCARD,
                        });
                    } else {
                        let full = text(content, sc);
                        let name = sc
                            .child_by_field_name("name")
                            .map(|x| text(content, x))
                            .unwrap_or_else(|| full.clone());
                        let module = strip_last_segment(&full).unwrap_or_default();
                        out.push(GraphImport {
                            module,
                            imported_name: name.clone(),
                            local_alias: name,
                            line,
                            col,
                            flags: 0,
                        });
                    }
                }
            }
            (Lang::Cpp, "preproc_include") => {
                if let Some(p) = n.child_by_field_name("path") {
                    let module = unquote_module(&text(content, p));
                    let (line, col) = import_pos(n);
                    out.push(GraphImport {
                        module,
                        imported_name: String::new(),
                        local_alias: String::new(),
                        line,
                        col,
                        flags: 0,
                    });
                }
            }
            _ => {}
        }

        for i in (0..n.named_child_count()).rev() {
            if let Some(c) = n.named_child(i) {
                stack.push(c);
            }
        }
    }
    out
}

fn collect_rust_use(
    node: Node,
    prefix: &str,
    flags: u32,
    content: &[u8],
    out: &mut Vec<GraphImport>,
) {
    match node.kind() {
        "scoped_use_list" => {
            if let Some(p) = node.child_by_field_name("path") {
                let np = join_rust_path(prefix, &text(content, p));
                if let Some(list) = node.child_by_field_name("list") {
                    collect_rust_use(list, &np, flags, content, out);
                } else {
                    for i in 0..node.named_child_count() {
                        if let Some(c) = node.named_child(i) {
                            if c.kind() == "use_list" {
                                collect_rust_use(c, &np, flags, content, out);
                            }
                        }
                    }
                }
            }
        }
        "use_list" => {
            for i in 0..node.named_child_count() {
                if let Some(c) = node.named_child(i) {
                    collect_rust_use(c, prefix, flags, content, out);
                }
            }
        }
        "use_as_clause" => {
            let p = node
                .child_by_field_name("path")
                .map(|x| text(content, x))
                .unwrap_or_default();
            let alias = node
                .child_by_field_name("alias")
                .map(|x| text(content, x))
                .unwrap_or_default();
            let full = join_rust_path(prefix, &p);
            let (module, imported) = split_rust_path(&full);
            let (line, col) = import_pos(node);
            out.push(GraphImport {
                module,
                imported_name: imported,
                local_alias: alias,
                line,
                col,
                flags,
            });
        }
        "use_wildcard" => {
            let raw = text(content, node);
            let clean = raw
                .trim()
                .strip_suffix('*')
                .unwrap_or(raw.trim())
                .trim_end_matches("::")
                .to_string();
            let module = join_rust_path(prefix, &clean);
            let (line, col) = import_pos(node);
            out.push(GraphImport {
                module,
                imported_name: "*".into(),
                local_alias: String::new(),
                line,
                col,
                flags: flags | IMPORT_FLAG_WILDCARD,
            });
        }
        "self" => {
            let (module, imported) = split_rust_path(prefix);
            let (line, col) = import_pos(node);
            out.push(GraphImport {
                module,
                imported_name: imported.clone(),
                local_alias: imported,
                line,
                col,
                flags,
            });
        }
        "identifier" | "scoped_identifier" => {
            let full = join_rust_path(prefix, &text(content, node));
            let (module, imported) = split_rust_path(&full);
            let (line, col) = import_pos(node);
            out.push(GraphImport {
                module,
                imported_name: imported.clone(),
                local_alias: imported,
                line,
                col,
                flags,
            });
        }
        _ => {
            // Fallback for braced/qualified leaves we didn't special-case.
            if !node.is_missing() {
                let full = join_rust_path(prefix, &text(content, node));
                let (module, imported) = split_rust_path(&full);
                if !imported.is_empty() {
                    let (line, col) = import_pos(node);
                    out.push(GraphImport {
                        module,
                        imported_name: imported.clone(),
                        local_alias: imported,
                        line,
                        col,
                        flags,
                    });
                }
            }
        }
    }
}

fn join_rust_path(prefix: &str, part: &str) -> String {
    let part = part.trim();
    if prefix.is_empty() {
        part.to_string()
    } else if part.is_empty() {
        prefix.to_string()
    } else {
        format!("{prefix}::{part}")
    }
}

fn split_rust_path(full: &str) -> (String, String) {
    match full.rfind("::") {
        Some(i) if i + 2 < full.len() => (full[..i].to_string(), full[i + 2..].to_string()),
        _ => (full.to_string(), full.to_string()),
    }
}

/// Maps local binding name -> Some(import index) when unique, None when
/// multiple imports bind the same local name (never resolve ambiguously).
fn build_binding_map(lang: Lang, imports: &[GraphImport]) -> HashMap<&str, Option<u32>> {
    let mut map: HashMap<&str, Option<u32>> = HashMap::new();
    for (i, im) in imports.iter().enumerate() {
        // Rust `pub use` both binds locally and re-exports; TS `export { x } from`
        // only re-exports and does not bind locally.
        let skip_reexport = lang == Lang::TsJs && im.flags & IMPORT_FLAG_REEXPORT != 0;
        if skip_reexport || im.local_alias.is_empty() {
            continue;
        }
        let key = im.local_alias.as_str();
        map.entry(key)
            .and_modify(|e| {
                if *e != Some(i as u32) {
                    *e = None;
                }
            })
            .or_insert(Some(i as u32));
    }
    map
}

fn find_import_alias(
    map: &HashMap<&str, Option<u32>>,
    qualifier: &str,
    bare_name: &str,
) -> Option<u32> {
    if !qualifier.is_empty() {
        let root = qualifier
            .split("::")
            .next()
            .unwrap_or(qualifier)
            .split('.')
            .next()
            .unwrap_or(qualifier);
        if let Some(Some(idx)) = map.get(root) {
            return Some(*idx);
        }
    }
    map.get(bare_name).copied().flatten()
}

// ---------------------------------------------------------------------------
// Reference helpers
// ---------------------------------------------------------------------------

const CALLEE_FIELDS: [&str; 7] = [
    "field",
    "property",
    "attribute",
    "name",
    "function",
    "macro",
    "type",
];

fn callee_ident_node(callee: Node) -> Node {
    let mut cur = callee;
    'outer: loop {
        for f in CALLEE_FIELDS {
            if let Some(c) = cur.child_by_field_name(f) {
                cur = c;
                continue 'outer;
            }
        }
        break;
    }
    // `scoped_type_identifier` etc. may have left a composite node: descend
    // to its last identifier-like named child.
    while !is_ident_kind(cur.kind()) {
        let mut next = None;
        for i in (0..cur.named_child_count()).rev() {
            if let Some(c) = cur.named_child(i) {
                if is_ident_kind(c.kind()) || c.kind().contains("identifier") {
                    next = Some(c);
                    break;
                }
            }
        }
        match next {
            Some(n) => cur = n,
            None => break,
        }
    }
    cur
}

fn is_ident_kind(k: &str) -> bool {
    matches!(
        k,
        "identifier"
            | "type_identifier"
            | "field_identifier"
            | "property_identifier"
            | "namespace_identifier"
            | "package_identifier"
            | "shorthand_property_identifier"
    )
}

fn call_base_callee<'a>(call_node: Node<'a>, callee_node: Node<'a>) -> Node<'a> {
    if call_node.kind() == "method_invocation" {
        return call_node;
    }
    if call_node.kind() == "object_creation_expression" {
        if let Some(t) = call_node.child_by_field_name("type") {
            return t;
        }
    }
    if call_node.kind() == "new_expression" {
        if let Some(c) = call_node.child_by_field_name("constructor") {
            return c;
        }
    }
    callee_node
}

/// Prefix of `base` before `ident`, stripped of trailing `.`/`::`/`->`.
fn prefix_qualifier(base: Node, ident: Node, content: &[u8]) -> String {
    if ident.start_byte() <= base.start_byte() || ident.start_byte() > base.end_byte() {
        return String::new();
    }
    let raw = String::from_utf8_lossy(&content[base.start_byte()..ident.start_byte()]);
    let t = raw.trim_end();
    let t = t
        .strip_suffix("::")
        .or_else(|| t.strip_suffix("->"))
        .or_else(|| t.strip_suffix('.'))
        .unwrap_or(t);
    t.trim_end().to_string()
}

fn strip_last_segment(s: &str) -> Option<String> {
    let t = s.trim();
    if let Some(i) = t.rfind("::") {
        return Some(t[..i].to_string());
    }
    if let Some(i) = t.rfind('.') {
        return Some(t[..i].to_string());
    }
    None
}

fn span_end_col(ident: Node, line: u32, col: u32) -> u32 {
    let end = ident.end_position();
    if end.row as u32 + 1 == line {
        end.column as u32
    } else {
        col + (ident.end_byte() - ident.start_byte()) as u32
    }
}

fn arg_count_of(call_node: Node) -> u32 {
    if matches!(
        call_node.kind(),
        "jsx_opening_element" | "jsx_self_closing_element"
    ) {
        let mut count = 0u32;
        for i in 0..call_node.named_child_count() {
            if let Some(c) = call_node.named_child(i) {
                if c.kind() == "jsx_attribute" {
                    count += 1;
                }
            }
        }
        return count;
    }
    if let Some(args) = call_node.child_by_field_name("arguments") {
        let mut count = 0u32;
        for i in 0..args.named_child_count() {
            if let Some(c) = args.named_child(i) {
                if c.kind() != "comment" {
                    count += 1;
                }
            }
        }
        return count;
    }
    if call_node.kind() == "macro_invocation" {
        let tt = call_node.child_by_field_name("token_tree").or_else(|| {
            (0..call_node.named_child_count())
                .filter_map(|i| call_node.named_child(i))
                .find(|c| c.kind() == "token_tree")
        });
        if let Some(tt) = tt {
            let mut count = 0u32;
            for i in 0..tt.named_child_count() {
                if let Some(c) = tt.named_child(i) {
                    if c.kind() != "comment" {
                        count += 1;
                    }
                }
            }
            return count;
        }
    }
    0
}

fn is_constructor_call(call_node: Node) -> bool {
    matches!(
        call_node.kind(),
        "new_expression" | "object_creation_expression"
    )
}

fn is_self_qualifier(q: &str) -> bool {
    matches!(q, "self" | "Self" | "this")
}

struct RefContext<'a> {
    lang: Lang,
    content: &'a [u8],
    node_map: &'a HashMap<usize, u32>,
    by_name: &'a HashMap<&'a str, Vec<u32>>,
    nodes: &'a [GraphNode],
    const_by_name: &'a HashMap<String, Vec<u32>>,
    binding_to_import: &'a HashMap<&'a str, Option<u32>>,
    refs: &'a mut Vec<GraphRef>,
}

fn walk_refs(root: Node, ctx: &mut RefContext) {
    let mut stack = vec![root];
    while let Some(n) = stack.pop() {
        // 1. Inheritance / implementation edges.
        match (ctx.lang, n.kind()) {
            (Lang::Rust, "impl_item") => {
                if let Some(tr) = n.child_by_field_name("trait") {
                    emit_trait_impl(tr, ctx);
                }
            }
            (Lang::Python, "class_definition") => {
                if let Some(sups) = n.child_by_field_name("superclasses") {
                    if let Some(&from) = ctx.node_map.get(&n.id()) {
                        for i in 0..sups.named_child_count() {
                            if let Some(s) = sups.named_child(i) {
                                if s.kind() == "keyword_argument" {
                                    continue;
                                }
                                emit_heritage(s, RefKind::Inherit, from, ctx);
                            }
                        }
                    }
                }
            }
            (Lang::TsJs, "class_declaration") => {
                if let Some(&from) = ctx.node_map.get(&n.id()) {
                    for i in 0..n.named_child_count() {
                        let Some(h) = n.named_child(i) else { continue };
                        if h.kind() == "class_heritage" {
                            for j in 0..h.named_child_count() {
                                if let Some(cl) = h.named_child(j) {
                                    if cl.kind() == "extends_clause" {
                                        if let Some(val) =
                                            cl.child_by_field_name("value").or_else(|| {
                                                (0..cl.named_child_count())
                                                    .find_map(|k| cl.named_child(k))
                                            })
                                        {
                                            emit_heritage(val, RefKind::Inherit, from, ctx);
                                        }
                                    } else if cl.kind() == "implements_clause" {
                                        for k in 0..cl.named_child_count() {
                                            if let Some(t) = cl.named_child(k) {
                                                emit_heritage(t, RefKind::Implement, from, ctx);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            (Lang::TsJs, "interface_declaration") => {
                if let Some(&from) = ctx.node_map.get(&n.id()) {
                    for i in 0..n.named_child_count() {
                        let Some(etc) = n.named_child(i) else {
                            continue;
                        };
                        if etc.kind() == "extends_type_clause" {
                            for j in 0..etc.named_child_count() {
                                if let Some(t) = etc.named_child(j) {
                                    emit_heritage(t, RefKind::Inherit, from, ctx);
                                }
                            }
                        }
                    }
                }
            }
            (Lang::Java, "class_declaration") => {
                if let Some(&from) = ctx.node_map.get(&n.id()) {
                    if let Some(sup) = n.child_by_field_name("superclass") {
                        for i in 0..sup.named_child_count() {
                            if let Some(t) = sup.named_child(i) {
                                emit_heritage(t, RefKind::Inherit, from, ctx);
                            }
                        }
                    }
                    emit_java_interfaces(n, from, RefKind::Implement, ctx);
                }
            }
            (Lang::Java, "enum_declaration") => {
                if let Some(&from) = ctx.node_map.get(&n.id()) {
                    emit_java_interfaces(n, from, RefKind::Implement, ctx);
                }
            }
            (Lang::Java, "interface_declaration") => {
                if let Some(&from) = ctx.node_map.get(&n.id()) {
                    for i in 0..n.named_child_count() {
                        if let Some(ei) = n.named_child(i) {
                            if ei.kind() == "extends_interfaces" {
                                emit_types_in_container(ei, RefKind::Inherit, from, ctx);
                            }
                        }
                    }
                }
            }
            (Lang::Go, "type_declaration") => {
                for i in 0..n.named_child_count() {
                    if let Some(ts) = n.named_child(i) {
                        if ts.kind() != "type_spec" {
                            continue;
                        }
                        if let Some(&from) = ctx.node_map.get(&ts.id()) {
                            if ctx
                                .nodes
                                .get(from as usize)
                                .is_some_and(|g| g.kind == SymbolKind::Interface)
                            {
                                emit_go_embedded_interfaces(n, from, ctx);
                            }
                        }
                    }
                }
            }
            (Lang::Cpp, "class_specifier" | "struct_specifier") => {
                if let Some(&from) = ctx.node_map.get(&n.id()) {
                    for i in 0..n.named_child_count() {
                        if let Some(bcc) = n.named_child(i) {
                            if bcc.kind() == "base_class_clause" {
                                for j in 0..bcc.named_child_count() {
                                    if let Some(t) = bcc.named_child(j) {
                                        if t.kind() == "access_specifier" || t.kind() == "virtual" {
                                            continue;
                                        }
                                        emit_heritage(t, RefKind::Inherit, from, ctx);
                                    }
                                }
                            }
                        }
                    }
                }
            }
            _ => {}
        }

        // 2. Type and value references (only where grammars are reliable).
        if is_type_ref_candidate(ctx.lang, n, ctx.content) {
            emit_type_ref(n, ctx);
        }
        if ctx.lang == Lang::Python && n.kind() == "type" {
            emit_python_type_node(n, ctx);
        }
        if is_value_ref_candidate(n, ctx) {
            emit_value_ref(n, ctx);
        }
        for i in (0..n.named_child_count()).rev() {
            if let Some(c) = n.named_child(i) {
                stack.push(c);
            }
        }
    }
}

fn emit_java_interfaces(n: Node, from: u32, kind: RefKind, ctx: &mut RefContext) {
    if let Some(si) = n.child_by_field_name("interfaces") {
        emit_types_in_container(si, kind, from, ctx);
    }
}

fn emit_types_in_container(container: Node, kind: RefKind, from: u32, ctx: &mut RefContext) {
    let mut stack = vec![container];
    while let Some(c) = stack.pop() {
        if is_type_ref_base_kind(c.kind()) {
            emit_heritage(c, kind, from, ctx);
            continue;
        }
        for i in 0..c.named_child_count() {
            if let Some(ch) = c.named_child(i) {
                stack.push(ch);
            }
        }
    }
}

fn is_type_ref_base_kind(kind: &str) -> bool {
    matches!(
        kind,
        "type_identifier" | "scoped_type_identifier" | "generic_type" | "nested_type_identifier"
    )
}

fn emit_go_embedded_interfaces(type_decl: Node, from: u32, ctx: &mut RefContext) {
    for i in 0..type_decl.named_child_count() {
        let Some(ts) = type_decl.named_child(i) else {
            continue;
        };
        if ts.kind() != "type_spec" {
            continue;
        }
        let Some(it) = ts.child_by_field_name("type") else {
            continue;
        };
        if it.kind() != "interface_type" {
            continue;
        }
        for j in 0..it.named_child_count() {
            let Some(el) = it.named_child(j) else {
                continue;
            };
            if el.kind() == "type_elem" {
                for k in 0..el.named_child_count() {
                    if let Some(t) = el.named_child(k) {
                        if t.kind() != "type_term" {
                            emit_heritage(t, RefKind::Inherit, from, ctx);
                            break;
                        }
                    }
                }
            } else if matches!(
                el.kind(),
                "type_identifier" | "qualified_type" | "generic_type"
            ) {
                emit_heritage(el, RefKind::Inherit, from, ctx);
            }
        }
    }
}

fn emit_heritage(type_node: Node, kind: RefKind, from: u32, ctx: &mut RefContext) {
    if type_node.kind() == "call_expression" || type_node.kind() == "keyword_argument" {
        return;
    }
    let Some((name, qualifier, ident)) = type_ref_parts(type_node, ctx.content) else {
        return;
    };
    if name.is_empty() || name == "Self" {
        return;
    }
    let line = ident.start_position().row as u32 + 1;
    let col = ident.start_position().column as u32;
    let end_col = span_end_col(ident, line, col);
    let import_alias = find_import_alias(ctx.binding_to_import, &qualifier, &name);
    let target_local = resolve_target_local(
        kind,
        &name,
        &qualifier,
        Some(from),
        ctx.nodes,
        ctx.by_name,
        false,
    );
    ctx.refs.push(GraphRef {
        kind,
        from_local: Some(from),
        name,
        qualifier,
        import_alias,
        target_local,
        line,
        col,
        end_col,
        arg_count: 0,
        flags: 0,
    });
}

fn emit_trait_impl(tr: Node, ctx: &mut RefContext) {
    let mut p = tr.parent();
    while let Some(anc) = p {
        if anc.kind() == "impl_item" {
            if let Some(&from) = ctx.node_map.get(&anc.id()) {
                emit_heritage(tr, RefKind::Implement, from, ctx);
            }
            return;
        }
        p = anc.parent();
    }
}

fn type_ref_parts<'a>(node: Node<'a>, content: &[u8]) -> Option<(String, String, Node<'a>)> {
    match node.kind() {
        "type_identifier" | "identifier" | "field_identifier" => {
            Some((text(content, node), String::new(), node))
        }
        "scoped_type_identifier"
        | "scoped_identifier"
        | "nested_type_identifier"
        | "qualified_identifier"
        | "qualified_type"
        | "attribute" => {
            let ident = node
                .child_by_field_name("name")
                .or_else(|| node.child_by_field_name("attribute"))
                .or_else(|| last_ident_descendant(node))?;
            let name = text(content, ident);
            let q = prefix_qualifier(node, ident, content);
            Some((name, q, ident))
        }
        "generic_type" => {
            let base = node.child_by_field_name("type").or_else(|| {
                (0..node.named_child_count())
                    .filter_map(|i| node.named_child(i))
                    .find(|c| c.kind() != "type_arguments" && c.kind() != "comment")
            })?;
            type_ref_parts(base, content)
        }
        "template_type" | "template_instantiation" => {
            let base = node
                .child_by_field_name("name")
                .or_else(|| node.child_by_field_name("type"))
                .or_else(|| last_ident_descendant(node))?;
            type_ref_parts(base, content)
        }
        _ => {
            let ident = last_ident_descendant(node)?;
            let name = text(content, ident);
            let q = prefix_qualifier(node, ident, content);
            Some((name, q, ident))
        }
    }
}

fn last_ident_descendant(node: Node) -> Option<Node> {
    for i in (0..node.named_child_count()).rev() {
        if let Some(c) = node.named_child(i) {
            if is_ident_kind(c.kind()) {
                return Some(c);
            }
            if !matches!(c.kind(), "type_arguments" | "arguments" | "argument_list") {
                if let Some(found) = last_ident_descendant(c) {
                    return Some(found);
                }
            }
        }
    }
    None
}

fn emit_python_type_node(type_node: Node, ctx: &mut RefContext) {
    for i in 0..type_node.named_child_count() {
        let Some(c) = type_node.named_child(i) else {
            continue;
        };
        match c.kind() {
            "identifier" | "attribute" => {
                if let Some((name, qualifier, ident)) = type_ref_parts(c, ctx.content) {
                    push_type_ref(name, qualifier, ident, ctx);
                }
            }
            _ => {}
        }
    }
}

const TYPE_SKIP_ANCESTORS: &[&str] = &[
    "use_declaration",
    "import_statement",
    "import_from_statement",
    "import_declaration",
    "export_statement",
    "preproc_include",
    "type_parameters",
    "type_parameter",
    "type_parameter_list",
    "type_parameter_declaration",
    "class_heritage",
    "extends_type_clause",
    "extends_interfaces",
    "super_interfaces",
    "superclass",
    "base_class_clause",
    "superclasses",
    "type_elem",
    "attribute_item",
    "decorator",
    "where_clause",
    "function_signature_item",
];

fn is_type_ref_candidate(lang: Lang, n: Node, content: &[u8]) -> bool {
    if lang == Lang::Python {
        return false;
    }
    let k = n.kind();
    let cpp_qualified_type = k == "qualified_identifier"
        && n.child_by_field_name("name")
            .is_some_and(|nm| nm.kind() == "type_identifier");
    let outer_scoped = matches!(
        k,
        "scoped_type_identifier" | "nested_type_identifier" | "qualified_type"
    ) || cpp_qualified_type;
    if k != "type_identifier" && !outer_scoped {
        return false;
    }
    // Inner `type_identifier`s of a scoped type are emitted once at the outer node.
    if k == "type_identifier" {
        if let Some(p) = n.parent() {
            if matches!(
                p.kind(),
                "scoped_type_identifier"
                    | "nested_type_identifier"
                    | "qualified_type"
                    | "qualified_identifier"
            ) {
                return false;
            }
        }
    }
    if let Some(parent) = n.parent() {
        if parent.child_by_field_name("name") == Some(n) {
            return false;
        }
    }
    if has_ancestor_kind(n, TYPE_SKIP_ANCESTORS) {
        return false;
    }
    if lang == Lang::Rust {
        if inside_impl_header(n) || inside_rust_type_def_name(n) {
            return false;
        }
    }
    let name = if outer_scoped {
        type_ref_parts(n, content).map(|t| t.0).unwrap_or_default()
    } else {
        text(content, n)
    };
    if name.is_empty() || name == "Self" {
        return false;
    }
    if lang == Lang::Go && is_go_predeclared_type(&name) {
        return false;
    }
    true
}

fn inside_rust_type_def_name(n: Node) -> bool {
    if let Some(p) = n.parent() {
        if matches!(
            p.kind(),
            "struct_item" | "enum_item" | "trait_item" | "type_item" | "union_item" | "mod_item"
        ) {
            return true;
        }
    }
    false
}

fn inside_impl_header(n: Node) -> bool {
    let mut cur = n.parent();
    while let Some(p) = cur {
        if p.kind() == "impl_item" {
            if let Some(body) = p.child_by_field_name("body") {
                return n.end_byte() <= body.start_byte();
            }
            return true;
        }
        cur = p.parent();
    }
    false
}

fn emit_type_ref(n: Node, ctx: &mut RefContext) {
    let Some((name, qualifier, ident)) = type_ref_parts(n, ctx.content) else {
        return;
    };
    push_type_ref(name, qualifier, ident, ctx);
}

fn push_type_ref(name: String, qualifier: String, ident: Node, ctx: &mut RefContext) {
    if name.is_empty() {
        return;
    }
    let line = ident.start_position().row as u32 + 1;
    let col = ident.start_position().column as u32;
    let end_col = span_end_col(ident, line, col);
    let import_alias = find_import_alias(ctx.binding_to_import, &qualifier, &name);
    let target_local = resolve_target_local(
        RefKind::Type,
        &name,
        &qualifier,
        enclosing_local(ident, ctx.node_map),
        ctx.nodes,
        ctx.by_name,
        false,
    );
    ctx.refs.push(GraphRef {
        kind: RefKind::Type,
        from_local: enclosing_local(ident, ctx.node_map),
        name,
        qualifier,
        import_alias,
        target_local,
        line,
        col,
        end_col,
        arg_count: 0,
        flags: 0,
    });
}

fn is_go_predeclared_type(s: &str) -> bool {
    matches!(
        s,
        "bool"
            | "byte"
            | "rune"
            | "string"
            | "int"
            | "int8"
            | "int16"
            | "int32"
            | "int64"
            | "uint"
            | "uint8"
            | "uint16"
            | "uint32"
            | "uint64"
            | "uintptr"
            | "float32"
            | "float64"
            | "complex64"
            | "complex128"
            | "any"
            | "error"
            | "comparable"
    )
}

fn is_value_ref_candidate(n: Node, ctx: &RefContext) -> bool {
    if n.kind() != "identifier" {
        return false;
    }
    let name = text(ctx.content, n);
    if !ctx.const_by_name.contains_key(&name) {
        return false;
    }
    if let Some(parent) = n.parent() {
        if parent.child_by_field_name("name") == Some(n) {
            return false;
        }
        if matches!(
            parent.kind(),
            "scoped_identifier"
                | "field_expression"
                | "member_expression"
                | "attribute"
                | "selector_expression"
                | "qualified_identifier"
                | "use_declaration"
                | "import_statement"
                | "import_from_statement"
                | "import_declaration"
                | "type"
                | "type_annotation"
                | "attribute_item"
                | "decorator"
        ) {
            return false;
        }
        for i in 0..parent.child_count() {
            if parent.child(i) == Some(n) {
                if matches!(
                    parent.field_name_for_child(i as u32),
                    Some(
                        "name" | "function" | "field" | "property" | "attribute" | "macro" | "type"
                    )
                ) {
                    return false;
                }
                break;
            }
        }
    }
    !has_ancestor_kind(n, TYPE_SKIP_ANCESTORS)
}

fn emit_value_ref(n: Node, ctx: &mut RefContext) {
    let name = text(ctx.content, n);
    let line = n.start_position().row as u32 + 1;
    let col = n.start_position().column as u32;
    let end_col = span_end_col(n, line, col);
    let from_local = enclosing_local(n, ctx.node_map);
    let target_local = ctx
        .const_by_name
        .get(&name)
        .filter(|v| v.len() == 1)
        .map(|v| v[0]);
    ctx.refs.push(GraphRef {
        kind: RefKind::Value,
        from_local,
        name,
        qualifier: String::new(),
        import_alias: None,
        target_local,
        line,
        col,
        end_col,
        arg_count: 0,
        flags: 0,
    });
}

fn has_ancestor_kind(node: Node, kinds: &[&str]) -> bool {
    let mut cur = node.parent();
    while let Some(n) = cur {
        if kinds.contains(&n.kind()) {
            return true;
        }
        cur = n.parent();
    }
    false
}

fn effective_target_qualifier(
    lang: Lang,
    qualifier: &str,
    from_local: Option<u32>,
    defs: &[(SymbolRec, Node<'_>)],
    content: &[u8],
) -> String {
    if lang != Lang::Go
        || qualifier.is_empty()
        || qualifier.contains("::")
        || qualifier.contains('.')
    {
        return qualifier.to_string();
    }
    let Some(fl) = from_local else {
        return qualifier.to_string();
    };
    let Some((_, def_node)) = defs.get(fl as usize) else {
        return qualifier.to_string();
    };
    if def_node.kind() != "method_declaration" {
        return qualifier.to_string();
    }
    let Some(recv) = def_node.child_by_field_name("receiver") else {
        return qualifier.to_string();
    };
    let mut param_name = None;
    for i in 0..recv.named_child_count() {
        if let Some(pd) = recv.named_child(i) {
            if pd.kind() == "parameter_declaration" {
                param_name = pd.child_by_field_name("name").map(|n| text(content, n));
                break;
            }
        }
    }
    if param_name.as_deref() == Some(qualifier) {
        if let Some(rt) = go_receiver_type(content, *def_node) {
            return rt;
        }
    }
    qualifier.to_string()
}

// ---------------------------------------------------------------------------
// Conservative same-file target resolution
// ---------------------------------------------------------------------------

fn kind_matches_ref(ref_kind: RefKind, k: SymbolKind, allow_ctor: bool) -> bool {
    match ref_kind {
        RefKind::Call => match k {
            SymbolKind::Fn | SymbolKind::Method => true,
            SymbolKind::Class | SymbolKind::Struct if allow_ctor => true,
            _ => false,
        },
        RefKind::Type => matches!(
            k,
            SymbolKind::Struct
                | SymbolKind::Class
                | SymbolKind::Enum
                | SymbolKind::Trait
                | SymbolKind::Interface
                | SymbolKind::Type
        ),
        RefKind::Value => matches!(k, SymbolKind::Const | SymbolKind::Var),
        RefKind::Inherit => matches!(
            k,
            SymbolKind::Class
                | SymbolKind::Struct
                | SymbolKind::Interface
                | SymbolKind::Trait
                | SymbolKind::Enum
                | SymbolKind::Type
        ),
        RefKind::Implement => matches!(k, SymbolKind::Trait | SymbolKind::Interface),
    }
}

fn type_container_of(nodes: &[GraphNode], idx: u32) -> Option<u32> {
    let mut cur = nodes.get(idx as usize)?.parent;
    while let Some(p) = cur {
        let n = nodes.get(p as usize)?;
        if TYPE_CONTAINERS.contains(&n.kind) {
            return Some(p);
        }
        cur = n.parent;
    }
    None
}

fn only_one<I: Iterator<Item = u32>>(mut it: I) -> Option<u32> {
    let first = it.next()?;
    if it.next().is_some() {
        return None;
    }
    Some(first)
}

fn resolve_target_local(
    ref_kind: RefKind,
    name: &str,
    qualifier: &str,
    from_local: Option<u32>,
    nodes: &[GraphNode],
    by_name: &HashMap<&str, Vec<u32>>,
    allow_ctor: bool,
) -> Option<u32> {
    let raw = by_name.get(name)?;
    let kind_ok = |i: u32| kind_matches_ref(ref_kind, nodes[i as usize].kind, allow_ctor);

    if qualifier.is_empty() {
        if ref_kind == RefKind::Call {
            let is_free = |i: u32| {
                let n = &nodes[i as usize];
                n.kind == SymbolKind::Fn
                    && n.parent
                        .map(|p| !TYPE_CONTAINERS.contains(&nodes[p as usize].kind))
                        .unwrap_or(true)
            };
            let mut free = raw.iter().copied().filter(|&i| kind_ok(i) && is_free(i));
            if let Some(first) = free.next() {
                return if free.next().is_none() {
                    Some(first)
                } else {
                    None
                };
            }
        }
        return only_one(raw.iter().copied().filter(|&i| kind_ok(i)));
    }

    if is_self_qualifier(qualifier) {
        let my_cont = from_local.and_then(|fl| type_container_of(nodes, fl))?;
        return only_one(
            raw.iter()
                .copied()
                .filter(|&i| kind_matches_ref(ref_kind, nodes[i as usize].kind, allow_ctor))
                .filter(|&i| type_container_of(nodes, i) == Some(my_cont)),
        );
    }

    let q_last = qualifier
        .rsplit("::")
        .next()
        .unwrap_or(qualifier)
        .rsplit('.')
        .next()
        .unwrap_or(qualifier);
    let expected = format!("{qualifier}::{name}");
    let suffix = format!("::{expected}");
    only_one(
        raw.iter()
            .copied()
            .filter(|&i| kind_matches_ref(ref_kind, nodes[i as usize].kind, allow_ctor))
            .filter(|&i| {
                let n = &nodes[i as usize];
                let qn_match = n.qualified_name == expected || n.qualified_name.ends_with(&suffix);
                let parent_name_match = n
                    .parent
                    .and_then(|p| nodes.get(p as usize))
                    .is_some_and(|pn| pn.name == q_last);
                qn_match || parent_name_match
            }),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{extract, extract_with_graph, generation, GENERATION};

    const CODE_LANGS: [Lang; 6] = [
        Lang::Rust,
        Lang::Python,
        Lang::Go,
        Lang::TsJs,
        Lang::Java,
        Lang::Cpp,
    ];

    fn node_idx(g: &FileGraph, qualified_name: &str) -> u32 {
        g.nodes
            .iter()
            .position(|n| n.qualified_name == qualified_name)
            .unwrap_or_else(|| {
                panic!(
                    "no node {qualified_name:?}; got {:?}",
                    g.nodes
                        .iter()
                        .map(|n| &n.qualified_name)
                        .collect::<Vec<_>>()
                )
            }) as u32
    }

    fn call_refs<'a>(g: &'a FileGraph, name: &str) -> Vec<&'a GraphRef> {
        g.refs
            .iter()
            .filter(|r| r.kind == RefKind::Call && r.name == name)
            .collect()
    }

    fn line_bytes(content: &[u8], one_based_line: u32) -> &[u8] {
        content
            .split(|b| *b == b'\n')
            .nth(one_based_line as usize - 1)
            .unwrap()
    }

    fn assert_spans_sane(g: &FileGraph, content: &[u8]) {
        for (i, n) in g.nodes.iter().enumerate() {
            assert!(n.start_byte < n.end_byte, "node {i} empty byte span");
            assert!((n.end_byte as usize) <= content.len(), "node {i} past EOF");
            assert!(n.start_line <= n.end_line, "node {i} inverted lines");
            assert!(
                !n.signature.is_empty(),
                "node {} empty signature",
                n.qualified_name
            );
            assert!(n.signature.len() <= 240);
            if let Some(p) = n.parent {
                assert!((p as usize) < g.nodes.len(), "parent out of bounds");
                assert_ne!(p as usize, i, "self parent");
                let pn = &g.nodes[p as usize];
                assert!(
                    pn.start_byte <= n.start_byte && n.end_byte <= pn.end_byte,
                    "parent {} ({}) does not enclose child {} ({})",
                    pn.qualified_name,
                    pn.start_byte,
                    n.qualified_name,
                    n.start_byte
                );
            }
        }
        for r in &g.refs {
            if let Some(fl) = r.from_local {
                assert!((fl as usize) < g.nodes.len(), "from_local out of bounds");
            }
            if let Some(tl) = r.target_local {
                assert!((tl as usize) < g.nodes.len(), "target_local out of bounds");
            }
            if let Some(ia) = r.import_alias {
                assert!(
                    (ia as usize) < g.imports.len(),
                    "import_alias out of bounds"
                );
            }
            assert!(r.end_col >= r.col, "ref {} inverted end_col", r.name);
            let lb = line_bytes(content, r.line);
            if (r.end_col as usize) <= lb.len() {
                let slice = String::from_utf8_lossy(&lb[r.col as usize..r.end_col as usize]);
                assert_eq!(
                    slice,
                    r.name,
                    "ref span must cover bare name on line {} (got slice {:?} from {:?})",
                    r.line,
                    slice,
                    String::from_utf8_lossy(lb)
                );
            }
        }
    }

    #[test]
    fn generations_bumped_for_all_code_languages() {
        assert_eq!(GENERATION, 2);
        for lang in CODE_LANGS {
            assert_eq!(generation(lang), 2, "{lang:?}");
        }
        assert_eq!(generation(Lang::Text), 0);
        assert_eq!(generation(Lang::Unknown), 0);
    }

    #[test]
    fn unsupported_languages_return_safe_defaults() {
        for lang in [Lang::Unknown, Lang::Text] {
            let (s, c, g) = extract_with_graph(lang, b"fn main() { foo(); }");
            assert!(s.is_empty() && c.is_empty());
            assert_eq!(g, FileGraph::default());
            let (s2, c2) = extract(lang, b"fn main() { foo(); }");
            assert!(s2.is_empty() && c2.is_empty());
        }
    }

    #[test]
    fn legacy_output_matches_extract_and_nodes_align_with_symbols() {
        let cases: [(Lang, &str); 6] = [
            (
                Lang::Rust,
                "pub struct A;\nimpl A { pub fn go(&self, x: i32) { f(x); } }\nfn f(a: i32) {}",
            ),
            (
                Lang::Python,
                "import os\nclass A:\n    def go(self, x):\n        os.stat(x)\n",
            ),
            (
                Lang::Go,
                "package p\nfunc (s *S) Go(x int) { f(x) }\nfunc f(x int) {}\n",
            ),
            (
                Lang::TsJs,
                "export const N = 1;\nclass A { go() { f(); } }\nfunction f() {}\n",
            ),
            (
                Lang::Java,
                "class A { void go() { f(1); } static final int X = 2; }",
            ),
            (Lang::Cpp, "struct A { void go() { f(); } };\nvoid f() {}\n"),
        ];
        for (lang, src) in cases {
            let (s1, c1) = extract(lang, src.as_bytes());
            let (s2, c2, g) = extract_with_graph(lang, src.as_bytes());
            fn key(s: &SymbolRec) -> (&str, u8, u32, u32, &str) {
                (
                    s.name.as_str(),
                    s.kind.as_u8(),
                    s.line,
                    s.col,
                    s.scope.as_str(),
                )
            }
            let k1: Vec<_> = s1.iter().map(key).collect();
            let k2: Vec<_> = s2.iter().map(key).collect();
            assert_eq!(k1, k2, "{lang:?} symbols changed");
            assert_eq!(c1.len(), c2.len(), "{lang:?} calls changed");
            for (a, b) in c1.iter().zip(&c2) {
                assert_eq!(
                    (a.callee.as_str(), a.caller.as_str(), a.line),
                    (b.callee.as_str(), b.caller.as_str(), b.line)
                );
            }
            assert_eq!(g.nodes.len(), s2.len(), "{lang:?} nodes != symbols");
            for (n, s) in g.nodes.iter().zip(&s2) {
                assert_eq!(n.name, s.name);
                assert_eq!(n.kind, s.kind);
            }
            assert_spans_sane(&g, src.as_bytes());
        }
    }

    #[test]
    fn rust_foo_vs_bar_run_qualifiers_and_local_targets() {
        let src = concat!(
            "mod util { pub fn helper(x: u32) -> u32 { x } }\n", // 1
            "struct Foo;\n",                                     // 2
            "struct Bar;\n",                                     // 3
            "impl Foo {\n",                                      // 4
            "    pub fn run(&self, n: u32) -> u32 { self.helper(n); util::helper(n); 0 }\n", // 5
            "    fn helper(&self, x: u32) -> u32 { x }\n",       // 6
            "}\n",                                               // 7
            "impl Bar {\n",                                      // 8
            "    pub fn run(&self) { self.helper(); }\n",        // 9
            "    fn helper(&self) {}\n",                         // 10
            "}\n",                                               // 11
            "fn top(f: &Foo) { Foo::run(f, 2); }\n",             // 12
        );
        let (_, _, g) = extract_with_graph(Lang::Rust, src.as_bytes());
        assert_spans_sane(&g, src.as_bytes());

        let foo_run = node_idx(&g, "Foo::run");
        let bar_run = node_idx(&g, "Bar::run");
        let foo_helper = node_idx(&g, "Foo::helper");
        let bar_helper = node_idx(&g, "Bar::helper");
        let foo_impl = g
            .nodes
            .iter()
            .position(|n| n.kind == SymbolKind::Impl && n.name == "Foo" && n.start_line == 4)
            .unwrap() as u32;

        assert_eq!(g.nodes[foo_run as usize].parent, Some(foo_impl));
        assert_eq!(g.nodes[foo_run as usize].name, "run");
        assert_eq!(g.nodes[foo_run as usize].param_count, 1);
        assert!(g.nodes[foo_run as usize].flags & NODE_FLAG_EXPORTED != 0);
        assert!(g.nodes[foo_run as usize]
            .signature
            .starts_with("pub fn run(&self, n: u32) -> u32"));
        assert_eq!(g.nodes[bar_run as usize].start_line, 9);
        assert_eq!(g.nodes[bar_run as usize].end_line, 9);

        // self.helper inside Foo::run resolves ONLY to Foo::helper.
        let self_helpers: Vec<_> = g
            .refs
            .iter()
            .filter(|r| r.kind == RefKind::Call && r.qualifier == "self" && r.name == "helper")
            .collect();
        assert_eq!(self_helpers.len(), 2);
        assert_eq!(self_helpers[0].from_local, Some(foo_run));
        assert_eq!(self_helpers[0].target_local, Some(foo_helper));
        assert_ne!(self_helpers[0].target_local, Some(bar_helper));
        assert_eq!(self_helpers[1].target_local, Some(bar_helper));
        assert!(self_helpers[0].flags & REF_FLAG_SELF != 0);

        // Foo::run(f, 2) has qualifier Foo and resolves to Foo::run.
        let foo_qual_calls: Vec<_> = call_refs(&g, "run")
            .into_iter()
            .filter(|r| r.qualifier == "Foo")
            .collect();
        assert_eq!(foo_qual_calls.len(), 1);
        assert_eq!(foo_qual_calls[0].target_local, Some(foo_run));
        assert_eq!(foo_qual_calls[0].arg_count, 2);

        // util::helper(n): qualifier "util", real column span on line 5.
        let uh = call_refs(&g, "helper")
            .into_iter()
            .find(|r| r.qualifier == "util")
            .expect("util::helper ref");
        assert_eq!(uh.line, 5);
        assert_eq!((uh.col, uh.end_col), {
            let lb = line_bytes(src.as_bytes(), 5);
            let off = lb.windows(12).position(|w| w == b"util::helper").unwrap() as u32 + 6;
            (off, off + 6)
        });
        assert_eq!(uh.arg_count, 1);
        let util_helper_fn = node_idx(&g, "util::helper");
        assert_eq!(uh.target_local, Some(util_helper_fn));
    }

    #[test]
    fn rust_imports_aliases_reexports_wildcards_and_macros() {
        let src = concat!(
            "use std::io::{self, Read as R, Write};\n",
            "pub use crate::util::helper as h;\n",
            "use a::b::*;\n",
            "fn go() { h(1); println!(\"x\", 1, 2); }\n",
        );
        let (_, _, g) = extract_with_graph(Lang::Rust, src.as_bytes());
        assert_spans_sane(&g, src.as_bytes());

        let has_imp = |module: &str, imported: &str, local: &str, flag: u32| {
            g.imports.iter().any(|im| {
                im.module == module
                    && im.imported_name == imported
                    && im.local_alias == local
                    && im.flags & flag == flag
            })
        };
        assert!(has_imp("std", "io", "io", 0), "self use: {:?}", g.imports);
        assert!(
            has_imp("std::io", "Read", "R", 0),
            "Read as R: {:?}",
            g.imports
        );
        assert!(
            has_imp("std::io", "Write", "Write", 0),
            "Write: {:?}",
            g.imports
        );
        assert!(
            has_imp("crate::util", "helper", "h", IMPORT_FLAG_REEXPORT),
            "pub use: {:?}",
            g.imports
        );
        assert!(
            has_imp("a::b", "*", "", IMPORT_FLAG_WILDCARD),
            "wildcard: {:?}",
            g.imports
        );

        let h_idx = g
            .imports
            .iter()
            .position(|im| im.local_alias == "h")
            .unwrap() as u32;
        let h_calls = call_refs(&g, "h");
        assert_eq!(h_calls.len(), 1);
        assert_eq!(h_calls[0].import_alias, Some(h_idx));
        assert_eq!(h_calls[0].arg_count, 1);
        assert_eq!(h_calls[0].from_local, Some(node_idx(&g, "go")));

        let mac = g
            .refs
            .iter()
            .find(|r| r.name == "println")
            .expect("macro ref");
        assert!(mac.flags & REF_FLAG_MACRO != 0);
        assert_eq!(mac.arg_count, 3);
    }

    #[test]
    fn python_imports_aliases_inheritance_and_types() {
        let src = concat!(
            "import os.path as osp\n",
            "import collections\n",
            "from ..pkg.mod import Base as B, helper\n",
            "from . import sibling\n",
            "class Animal:\n",
            "    pass\n",
            "class Dog(Animal, mixins.Base):\n",
            "    def speak(self, msg: str, times: int) -> str:\n",
            "        helper(msg)\n",
            "        self.voice()\n",
            "        return osp.join(msg, str(times))\n",
            "def make() -> Animal:\n",
            "    return Animal()\n",
        );
        let (_, _, g) = extract_with_graph(Lang::Python, src.as_bytes());
        assert_spans_sane(&g, src.as_bytes());

        let imp_by_local = |l: &str| g.imports.iter().find(|i| i.local_alias == l).unwrap();
        assert_eq!(imp_by_local("osp").module, "os.path");
        assert_eq!(imp_by_local("osp").imported_name, "");
        assert_eq!(imp_by_local("collections").module, "collections");
        assert_eq!(imp_by_local("collections").imported_name, "");
        assert_eq!(imp_by_local("B").module, "..pkg.mod");
        assert_eq!(imp_by_local("B").imported_name, "Base");
        assert_eq!(imp_by_local("helper").imported_name, "helper");
        assert_eq!(imp_by_local("sibling").module, ".");
        assert_eq!(imp_by_local("sibling").imported_name, "sibling");

        let dog = node_idx(&g, "Dog");
        let animal = node_idx(&g, "Animal");
        let speak = node_idx(&g, "Dog::speak");
        assert_eq!(g.nodes[speak as usize].parent, Some(dog));
        assert_eq!(g.nodes[speak as usize].param_count, 2);
        assert_eq!(g.nodes[speak as usize].kind, SymbolKind::Method);

        let inh: Vec<_> = g
            .refs
            .iter()
            .filter(|r| r.kind == RefKind::Inherit && r.from_local == Some(dog))
            .collect();
        assert!(
            inh.iter()
                .any(|r| r.name == "Animal" && r.target_local == Some(animal)),
            "Dog inherits Animal: {inh:?}"
        );
        assert!(
            inh.iter()
                .any(|r| r.name == "Base" && r.qualifier == "mixins"),
            "Dog inherits mixins.Base: {inh:?}"
        );

        let helper_call = call_refs(&g, "helper").into_iter().next().unwrap();
        let helper_imp_idx = g
            .imports
            .iter()
            .position(|i| i.local_alias == "helper")
            .unwrap() as u32;
        assert_eq!(helper_call.import_alias, Some(helper_imp_idx));
        assert_eq!(helper_call.from_local, Some(speak));

        let join_ref = call_refs(&g, "join").into_iter().next().unwrap();
        assert_eq!(join_ref.qualifier, "osp");
        assert_eq!(
            join_ref.import_alias,
            Some(
                g.imports
                    .iter()
                    .position(|i| i.local_alias == "osp")
                    .unwrap() as u32
            )
        );

        // Return/param type refs to Animal exist and resolve to the class.
        assert!(g.refs.iter().any(|r| {
            r.kind == RefKind::Type && r.name == "Animal" && r.target_local == Some(animal)
        }));
    }

    #[test]
    fn tsjs_imports_reexports_heritage_this_and_jsx() {
        let src = concat!(
            "import def, { run as r, helper } from \"./foo\";\n",
            "import * as ns from \"./ns\";\n",
            "import type { Shape } from \"./types\";\n",
            "import \"./side-effect\";\n",
            "export { run as reRun } from \"./foo\";\n",
            "export * from \"./star\";\n",
            "class Base { run(x: number): void {} }\n",
            "interface Logger { run(x: number): void; }\n",
            "class Foo extends Base implements Logger {\n",
            "    run(x: number): void { r(1, 2); ns.go(3); this.run(x); }\n",
            "}\n",
            "const App = () => <Widget size={1} />;\n",
        );
        let (_, _, g) = extract_with_graph(Lang::TsJs, src.as_bytes());
        assert_spans_sane(&g, src.as_bytes());

        assert!(g.imports.iter().any(|i| i.imported_name == "default"
            && i.local_alias == "def"
            && i.flags & IMPORT_FLAG_DEFAULT != 0
            && i.module == "./foo"));
        assert!(g
            .imports
            .iter()
            .any(|i| i.imported_name == "run" && i.local_alias == "r" && i.module == "./foo"));
        assert!(g.imports.iter().any(|i| i.local_alias == "ns"
            && i.flags & IMPORT_FLAG_NAMESPACE != 0
            && i.flags & IMPORT_FLAG_WILDCARD != 0));
        assert!(g
            .imports
            .iter()
            .any(|i| i.local_alias == "Shape" && i.flags & IMPORT_FLAG_TYPE_ONLY != 0));
        assert!(g
            .imports
            .iter()
            .any(|i| i.module == "./side-effect" && i.flags & IMPORT_FLAG_SIDE_EFFECT != 0));
        assert!(g.imports.iter().any(|i| i.imported_name == "run"
            && i.local_alias == "reRun"
            && i.flags & IMPORT_FLAG_REEXPORT != 0));
        assert!(g.imports.iter().any(|i| i.module == "./star"
            && i.imported_name == "*"
            && i.flags & IMPORT_FLAG_REEXPORT != 0));

        let foo_run = node_idx(&g, "Foo::run");
        let base_run = node_idx(&g, "Base::run");
        let base = node_idx(&g, "Base");
        let logger = node_idx(&g, "Logger");
        let foo = node_idx(&g, "Foo");

        let this_run = call_refs(&g, "run")
            .into_iter()
            .find(|r| r.qualifier == "this")
            .expect("this.run ref");
        assert_eq!(this_run.target_local, Some(foo_run));
        assert_ne!(this_run.target_local, Some(base_run));
        assert_eq!(this_run.arg_count, 1);

        let r_call = call_refs(&g, "r").into_iter().next().unwrap();
        assert_eq!(r_call.arg_count, 2);
        assert_eq!(
            r_call.import_alias,
            Some(g.imports.iter().position(|i| i.local_alias == "r").unwrap() as u32)
        );
        assert_eq!(r_call.from_local, Some(foo_run));

        let ns_go = call_refs(&g, "go").into_iter().next().unwrap();
        assert_eq!(ns_go.qualifier, "ns");
        assert_eq!(ns_go.arg_count, 1);

        assert!(g.refs.iter().any(|r| r.kind == RefKind::Inherit
            && r.from_local == Some(foo)
            && r.name == "Base"
            && r.target_local == Some(base)));
        assert!(g.refs.iter().any(|r| r.kind == RefKind::Implement
            && r.from_local == Some(foo)
            && r.name == "Logger"
            && r.target_local == Some(logger)));

        let app = node_idx(&g, "App");
        let jsx = call_refs(&g, "Widget")
            .into_iter()
            .next()
            .expect("Widget JSX call");
        assert!(jsx.flags & REF_FLAG_JSX != 0);
        assert_eq!(jsx.from_local, Some(app));
        assert_eq!(jsx.arg_count, 1);
    }

    #[test]
    fn go_imports_receiver_parent_methods_and_embedded_interfaces() {
        let src = concat!(
            "package main\n",
            "import (\n",
            "    \"fmt\"\n",
            "    f \"fmt\"\n",
            "    . \"math\"\n",
            "    _ \"image/png\"\n",
            ")\n",
            "type Server struct { port int }\n",
            "type Named interface { Base }\n",
            "type Base interface { Name() string }\n",
            "func (s *Server) Start(port int) error { s.listen(); fmt.Println(port); f.Println(port); return nil }\n",
            "func (s *Server) listen() error { return nil }\n",
        );
        let (_, _, g) = extract_with_graph(Lang::Go, src.as_bytes());
        assert_spans_sane(&g, src.as_bytes());

        assert!(g
            .imports
            .iter()
            .any(|i| i.module == "fmt" && i.local_alias == "fmt" && i.imported_name.is_empty()));
        assert!(g
            .imports
            .iter()
            .any(|i| i.module == "fmt" && i.local_alias == "f"));
        assert!(g
            .imports
            .iter()
            .any(|i| i.module == "math" && i.flags & IMPORT_FLAG_WILDCARD != 0));
        assert!(g.imports.iter().any(|i| i.module == "image/png"
            && i.flags & IMPORT_FLAG_SIDE_EFFECT != 0
            && i.local_alias.is_empty()));

        let start = node_idx(&g, "Server::Start");
        let listen = node_idx(&g, "Server::listen");
        let s_node = node_idx(&g, "Server");
        assert_eq!(g.nodes[s_node as usize].kind, SymbolKind::Struct);
        assert_eq!(g.nodes[start as usize].parent, None); // AST containment: methods are top-level
        assert_eq!(g.nodes[start as usize].param_count, 1);

        let s_listen = call_refs(&g, "listen")
            .into_iter()
            .find(|r| r.qualifier == "s")
            .expect("s.listen ref");
        assert_eq!(s_listen.from_local, Some(start));
        assert_eq!(
            s_listen.target_local,
            Some(listen),
            "Go receiver type resolves s.listen"
        );

        let fmt_imp = g
            .imports
            .iter()
            .position(|i| i.module == "fmt" && i.local_alias == "fmt")
            .unwrap() as u32;
        let f_imp = g
            .imports
            .iter()
            .position(|i| i.module == "fmt" && i.local_alias == "f")
            .unwrap() as u32;
        let prints: Vec<_> = call_refs(&g, "Println");
        assert_eq!(prints.len(), 2);
        assert!(prints.iter().any(|p| p.import_alias == Some(fmt_imp)));
        assert!(prints.iter().any(|p| p.import_alias == Some(f_imp)));

        let named = node_idx(&g, "Named");
        let base_iface = g
            .nodes
            .iter()
            .position(|n| n.name == "Base" && n.kind == SymbolKind::Interface)
            .unwrap() as u32;
        assert!(
            g.refs.iter().any(|r| {
                r.kind == RefKind::Inherit
                    && r.from_local == Some(named)
                    && r.name == "Base"
                    && r.target_local == Some(base_iface)
            }),
            "Go embedded interface ref: {:#?}",
            g.refs
                .iter()
                .filter(|r| r.from_local == Some(named))
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn java_imports_inheritance_self_target_and_constructor() {
        let src = concat!(
            "import java.util.List;\n",
            "import java.util.*;\n",
            "public class Foo extends Base implements Runnable, Closeable {\n",
            "    public void run(String a, int b) { Helper.assist(a, b); this.run(a, b); new Foo(); }\n",
            "}\n",
            "class Base {}\n",
            "class Bar { void run() {} }\n",
            "interface Closeable {}\n",
        );
        let (_, _, g) = extract_with_graph(Lang::Java, src.as_bytes());
        assert_spans_sane(&g, src.as_bytes());

        assert!(g.imports.iter().any(|i| i.module == "java.util"
            && i.imported_name == "List"
            && i.local_alias == "List"));
        assert!(g.imports.iter().any(|i| i.module == "java.util"
            && i.imported_name == "*"
            && i.flags & IMPORT_FLAG_WILDCARD != 0));

        let foo = node_idx(&g, "Foo");
        let base = node_idx(&g, "Base");
        let closeable = node_idx(&g, "Closeable");
        let foo_run = node_idx(&g, "Foo::run");
        let bar_run = node_idx(&g, "Bar::run");

        assert!(g.refs.iter().any(|r| r.kind == RefKind::Inherit
            && r.from_local == Some(foo)
            && r.name == "Base"
            && r.target_local == Some(base)));
        assert!(g.refs.iter().any(|r| r.kind == RefKind::Implement
            && r.from_local == Some(foo)
            && r.name == "Closeable"
            && r.target_local == Some(closeable)));
        assert!(g.refs.iter().any(|r| r.kind == RefKind::Implement
            && r.from_local == Some(foo)
            && r.name == "Runnable"));

        let this_run = call_refs(&g, "run")
            .into_iter()
            .find(|r| r.qualifier == "this")
            .unwrap();
        assert_eq!(this_run.target_local, Some(foo_run));
        assert_ne!(this_run.target_local, Some(bar_run));
        assert_eq!(this_run.arg_count, 2);

        let new_foo = call_refs(&g, "Foo")
            .into_iter()
            .next()
            .expect("new Foo ref");
        assert!(new_foo.flags & REF_FLAG_CONSTRUCTOR != 0);
        assert_eq!(new_foo.target_local, Some(foo));

        let assist = call_refs(&g, "assist").into_iter().next().unwrap();
        assert_eq!(assist.qualifier, "Helper");
        assert_eq!(assist.line, 4);
    }

    #[test]
    fn cpp_includes_inheritance_namespaces_and_out_of_line() {
        let src = concat!(
            "#include <cstdio>\n",
            "#include \"util/geom.h\"\n",
            "namespace ns {\n",
            "struct Base { virtual int run(int x) { return x; } };\n",
            "struct Impl : public Base { int run(int x) { return ns::helper(x); } };\n",
            "int helper(int v) { return v; }\n",
            "}\n",
            "int Base::out_of_line(int a, int b) { printf(\"%d\", a + b); return ns::helper(a); }\n",
        );
        let (_, _, g) = extract_with_graph(Lang::Cpp, src.as_bytes());
        assert_spans_sane(&g, src.as_bytes());

        assert!(g.imports.iter().any(|i| i.module == "cstdio"));
        assert!(g.imports.iter().any(|i| i.module == "util/geom.h"));

        let base = g
            .nodes
            .iter()
            .position(|n| n.name == "Base" && n.kind == SymbolKind::Struct)
            .unwrap() as u32;
        let imp = g
            .nodes
            .iter()
            .position(|n| n.name == "Impl" && n.kind == SymbolKind::Struct)
            .unwrap() as u32;
        assert!(g.refs.iter().any(|r| r.kind == RefKind::Inherit
            && r.from_local == Some(imp)
            && r.name == "Base"
            && r.target_local == Some(base)));

        let ns_helper_ref = call_refs(&g, "helper")
            .into_iter()
            .find(|r| r.qualifier == "ns")
            .unwrap();
        let ns_helper_fn = node_idx(&g, "ns::helper");
        assert_eq!(ns_helper_ref.target_local, Some(ns_helper_fn));
        assert_eq!(ns_helper_ref.arg_count, 1);

        let out = node_idx(&g, "Base::out_of_line");
        assert_eq!(g.nodes[out as usize].param_count, 2);
        let printf_ref = call_refs(&g, "printf").into_iter().next().unwrap();
        assert_eq!(printf_ref.from_local, Some(out));
        assert_eq!(printf_ref.arg_count, 2);
    }

    #[test]
    fn ambiguous_bare_calls_are_not_resolved_to_guesses() {
        let src = concat!(
            "struct A; struct B;
",
            "impl A { fn run(&self) {} }
",
            "impl B { fn run(&self) {} }
",
            "fn call_it(f: &A, b: &B) { run(); f.run(); }
",
        );
        let (_, _, g) = extract_with_graph(Lang::Rust, src.as_bytes());
        assert_spans_sane(&g, src.as_bytes());
        let f_run = call_refs(&g, "run")
            .into_iter()
            .find(|r| r.qualifier == "f")
            .unwrap();
        assert_eq!(
            f_run.target_local, None,
            "untyped local receiver must not guess a method"
        );
        let bare_run = call_refs(&g, "run")
            .into_iter()
            .find(|r| r.qualifier.is_empty())
            .unwrap();
        assert_eq!(
            bare_run.target_local, None,
            "bare run must not guess among A::run and B::run"
        );
    }

    #[test]
    fn value_refs_to_same_file_consts_resolve() {
        let src = concat!(
            "const LIMIT: usize = 10;\n",
            "fn use_it() -> usize { LIMIT }\n",
        );
        let (_, _, g) = extract_with_graph(Lang::Rust, src.as_bytes());
        let lim = node_idx(&g, "LIMIT");
        let vrefs: Vec<_> = g.refs.iter().filter(|r| r.kind == RefKind::Value).collect();
        assert_eq!(vrefs.len(), 1, "value refs: {vrefs:?}");
        assert_eq!(vrefs[0].target_local, Some(lim));
        assert_eq!(vrefs[0].from_local, Some(node_idx(&g, "use_it")));
    }

    #[test]
    fn determinism_across_runs() {
        let src = b"import os\nclass A:\n    def m(self):\n        return os.getcwd()\n";
        let (_, _, g1) = extract_with_graph(Lang::Python, src);
        let (_, _, g2) = extract_with_graph(Lang::Python, src);
        assert_eq!(g1, g2);
    }

    #[test]
    fn malformed_truncated_and_binary_inputs_never_panic() {
        let cases: [(Lang, &[u8]); 6] = [
            (Lang::Rust, b"fn ((( broken {{{ use a::{ b as c, "),
            (Lang::Python, b"def f(:\nclass Dog(:\nimport \xff\xfe\n"),
            (Lang::Go, b"package\nfunc 123(\nimport (\n\""),
            (
                Lang::TsJs,
                b"import { x as from './x\nclass { function ( ) enum }",
            ),
            (Lang::Java, b"public class { void ((( ; import \x00\xff"),
            (Lang::Cpp, b"#include \"unterminated\nclass { : public {{{"),
        ];
        for (lang, src) in cases {
            let (s1, c1, g) = extract_with_graph(lang, src);
            let (s2, c2) = extract(lang, src);
            assert_eq!(s1.len(), s2.len());
            assert_eq!(c1.len(), c2.len());
            // Even on partial parses every emitted index must be in bounds.
            assert_spans_sane(&g, src);
        }
        for lang in CODE_LANGS {
            let (s, c, g) = extract_with_graph(lang, b"");
            assert!(s.is_empty() && c.is_empty() && g.nodes.is_empty());
            let (_, _, g2) = extract_with_graph(lang, b"fn caf\xc3");
            assert!(g2.nodes.iter().all(|n| (n.end_byte as usize) <= 7));
            let (_, _, g3) = extract_with_graph(lang, b"\xff\xfe\x00binary-ish");
            let _ = g3;
            // Deeply nested brackets: must not stack-overflow or panic.
            let deep = vec![b'('; 500];
            let (_, _, _) = extract_with_graph(lang, &deep);
        }
    }
}
