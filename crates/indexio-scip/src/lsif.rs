use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::io::Read;

use crate::builder::{FileInput, IndexBuilder, SymbolInput};
use crate::diagnostic::{codes, DiagnosticSeverity};
use crate::error::LoadError;
use crate::limits::ReadOptions;
use crate::lsif_parse::{
    parse_lsif_graph, EdgeRec, ElementId, HoverPart, RawGraph, ResultKind, TagType, Vertex,
};
use crate::model::{
    IndexFormat, LoadOutput, Moniker, OccurrenceRecord, OccurrenceRole, PositionEncoding,
    ProjectInfo, SymbolKind, SymbolLocation, SymbolRelationship, ToolInfo,
};
use crate::range::{convert_range, LineIndex};
use crate::scip::blake3_hex16;

struct LsifDoc {
    path: String,
    encoding: PositionEncoding,
    text: Option<String>,
    line_index: Option<LineIndex>,
}

impl LsifDoc {
    fn line_src(&self) -> Option<(&str, &LineIndex)> {
        match (&self.text, &self.line_index) {
            (Some(t), Some(li)) => Some((t.as_str(), li)),
            _ => None,
        }
    }
}

struct GraphIndex<'a> {
    vertices: &'a BTreeMap<ElementId, Vertex>,
    edges: Vec<&'a EdgeRec>,
    out_adj: BTreeMap<ElementId, Vec<usize>>,
    in_adj: BTreeMap<ElementId, Vec<usize>>,
}

impl<'a> GraphIndex<'a> {
    fn new(graph: &'a RawGraph, b: &mut IndexBuilder) -> Self {
        let mut edges = Vec::with_capacity(graph.edges.len());
        let mut out_adj: BTreeMap<ElementId, Vec<usize>> = BTreeMap::new();
        let mut in_adj: BTreeMap<ElementId, Vec<usize>> = BTreeMap::new();

        for edge in &graph.edges {
            if !graph.vertices.contains_key(&edge.out_v) {
                b.diag.warning(
                    codes::LSIF_DANGLING_EDGE,
                    format!("edge outV {} does not exist; edge ignored", edge.out_v),
                    None,
                    Some(format!("edge {} ({})", edge.id, edge.label)),
                );
                continue;
            }
            let mut missing = 0usize;
            let idx = edges.len();
            for tid in &edge.in_vs {
                if graph.vertices.contains_key(tid) {
                    in_adj.entry(tid.clone()).or_default().push(idx);
                } else {
                    missing += 1;
                }
            }
            if missing > 0 {
                b.diag.warning(
                    codes::LSIF_DANGLING_EDGE,
                    format!("edge has {missing} target id(s) that do not exist; missing targets ignored"),
                    None,
                    Some(format!("edge {} ({})", edge.id, edge.label)),
                );
            }
            edges.push(edge);
            out_adj.entry(edge.out_v.clone()).or_default().push(idx);
        }
        for indices in out_adj.values_mut() {
            indices.sort_unstable();
        }
        for indices in in_adj.values_mut() {
            indices.sort_unstable();
            indices.dedup();
        }

        Self {
            vertices: &graph.vertices,
            edges,
            out_adj,
            in_adj,
        }
    }

    fn vertex(&self, id: &ElementId) -> Option<&Vertex> {
        self.vertices.get(id)
    }

    fn is_result_kind(&self, id: &ElementId, kind: ResultKind) -> bool {
        matches!(self.vertex(id), Some(Vertex::Result(k)) if *k == kind)
    }

    fn is_range(&self, id: &ElementId) -> bool {
        matches!(self.vertex(id), Some(Vertex::Range { .. }))
    }

    fn is_moniker(&self, id: &ElementId) -> bool {
        matches!(self.vertex(id), Some(Vertex::Moniker { .. }))
    }

    fn out_targets(&self, from: &ElementId, label: &str) -> BTreeSet<ElementId> {
        let mut out = BTreeSet::new();
        if let Some(indices) = self.out_adj.get(from) {
            for &i in indices {
                let e = self.edges[i];
                if e.label == label {
                    for t in &e.in_vs {
                        if self.vertices.contains_key(t) {
                            out.insert(t.clone());
                        }
                    }
                }
            }
        }
        out
    }

    fn item_targets(&self, from: &ElementId) -> BTreeSet<ElementId> {
        self.out_targets(from, "item")
    }

    /// Targets of `item` edges, filtering `property` values to direct items
    /// (excludes linked-result properties when `direct_only` is true).
    fn direct_item_targets(&self, from: &ElementId, direct_only: bool) -> BTreeSet<ElementId> {
        let mut out = BTreeSet::new();
        if let Some(indices) = self.out_adj.get(from) {
            for &i in indices {
                let e = self.edges[i];
                if e.label != "item" {
                    continue;
                }
                if direct_only {
                    if let Some(p) = e.property.as_deref() {
                        if matches!(
                            p,
                            "referenceResults"
                                | "referenceLinks"
                                | "implementationResults"
                                | "implementationLinks"
                        ) {
                            continue;
                        }
                    }
                }
                for t in &e.in_vs {
                    if self.vertices.contains_key(t) {
                        out.insert(t.clone());
                    }
                }
            }
        }
        out
    }

    fn incoming_edges(&self, target: &ElementId, label: &str) -> Vec<&'a EdgeRec> {
        let mut out = Vec::new();
        if let Some(indices) = self.in_adj.get(target) {
            for &i in indices {
                let e = self.edges[i];
                if e.label == label {
                    out.push(e);
                }
            }
        }
        out
    }
}

fn percent_decode(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            let h1 = (bytes[i + 1] as char).to_digit(16);
            let h2 = (bytes[i + 2] as char).to_digit(16);
            if let (Some(h1), Some(h2)) = (h1, h2) {
                out.push((h1 * 16 + h2) as u8);
                i += 3;
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn uri_to_fs_path(uri_or_path: &str) -> String {
    let raw = uri_or_path.replace('\\', "/");
    if let Some(rest) = raw.strip_prefix("file://") {
        let mut path_part = percent_decode(rest).replace('\\', "/");
        // file:///C:/... -> rest is /C:/... ; file://localhost/C:/... -> localhost/C:/...
        if let Some(stripped) = path_part.strip_prefix("localhost/") {
            path_part = format!("/{stripped}");
        }
        let b = path_part.as_bytes();
        if b.len() >= 3 && b[0] == b'/' && b[1].is_ascii_alphabetic() && b[2] == b':' {
            path_part.remove(0);
        }
        path_part
    } else if raw.starts_with("file:") {
        percent_decode(raw.trim_start_matches("file:")).replace('\\', "/")
    } else {
        raw
    }
}

fn normalize_slashes(p: &str) -> String {
    let mut out = String::with_capacity(p.len());
    let mut prev_slash = false;
    for ch in p.chars() {
        if ch == '/' {
            if prev_slash {
                continue;
            }
            prev_slash = true;
        } else {
            prev_slash = false;
        }
        out.push(ch);
    }
    out
}

fn relativize_path(fs_path: &str, roots: &[String]) -> Option<String> {
    let norm = normalize_slashes(fs_path);
    for root in roots {
        if root.is_empty() {
            continue;
        }
        let r = root.trim_end_matches('/');
        if let Some(stripped) = norm.strip_prefix(r) {
            if stripped.starts_with('/') && stripped.len() > 1 {
                return Some(stripped.trim_start_matches('/').to_string());
            }
        }
        // Case-insensitive drive-letter comparison on Windows-style roots.
        if r.len() >= 2 && r.as_bytes()[1] == b':' {
            let norm_low = norm.to_lowercase();
            let r_low = r.to_lowercase();
            if let Some(stripped) = norm_low.strip_prefix(&r_low) {
                if stripped.starts_with('/') && stripped.len() > 1 {
                    let offset = norm.len() - stripped.len() + 1;
                    return Some(norm[offset..].to_string());
                }
            }
        }
    }
    None
}

fn lsp_symbol_kind(id: i64) -> (SymbolKind, String) {
    let (k, name) = match id {
        1 => (SymbolKind::File, "File"),
        2 => (SymbolKind::Module, "Module"),
        3 => (SymbolKind::Namespace, "Namespace"),
        4 => (SymbolKind::Package, "Package"),
        5 => (SymbolKind::Class, "Class"),
        6 => (SymbolKind::Method, "Method"),
        7 => (SymbolKind::Property, "Property"),
        8 => (SymbolKind::Field, "Field"),
        9 => (SymbolKind::Constructor, "Constructor"),
        10 => (SymbolKind::Enum, "Enum"),
        11 => (SymbolKind::Interface, "Interface"),
        12 => (SymbolKind::Function, "Function"),
        13 => (SymbolKind::Variable, "Variable"),
        14 => (SymbolKind::Constant, "Constant"),
        15 => (SymbolKind::Value, "String"),
        16 => (SymbolKind::Value, "Number"),
        17 => (SymbolKind::Value, "Boolean"),
        18 => (SymbolKind::Array, "Array"),
        19 => (SymbolKind::Object, "Object"),
        20 => (SymbolKind::Property, "Key"),
        21 => (SymbolKind::Value, "Null"),
        22 => (SymbolKind::EnumMember, "EnumMember"),
        23 => (SymbolKind::Struct, "Struct"),
        24 => (SymbolKind::Event, "Event"),
        25 => (SymbolKind::Operator, "Operator"),
        26 => (SymbolKind::TypeParameter, "TypeParameter"),
        _ => (SymbolKind::Unknown, "Unknown"),
    };
    (k, format!("{name}({id})"))
}

fn moniker_tail(identifier: &str) -> String {
    let normalized = identifier.replace("::", ".");
    normalized
        .split(['.', '#', '/', '!', ':']).rfind(|s| !s.is_empty())
        .map(|s| {
            s.trim_matches(|c: char| {
                !c.is_alphanumeric() && c != '_' && c != '$' && c != '+' && c != '-'
            })
            .to_string()
        })
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| identifier.to_string())
}

struct MonikerGroup {
    members: Vec<ElementId>,
}

struct UnionFind {
    parent: Vec<usize>,
}

impl UnionFind {
    fn new(n: usize) -> Self {
        Self {
            parent: (0..n).collect(),
        }
    }

    fn find(&mut self, mut x: usize) -> usize {
        while self.parent[x] != x {
            self.parent[x] = self.parent[self.parent[x]];
            x = self.parent[x];
        }
        x
    }

    fn union(&mut self, a: usize, b: usize) {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra != rb {
            if ra < rb {
                self.parent[rb] = ra;
            } else {
                self.parent[ra] = rb;
            }
        }
    }
}

fn rep_preference_cmp(a: &MonikerView<'_>, b: &MonikerView<'_>) -> std::cmp::Ordering {
    fn unique_rank(u: &str) -> u8 {
        match u {
            "global" => 5,
            "scheme" => 4,
            "workspace" => 3,
            "project" => 2,
            "document" => 1,
            _ => 0,
        }
    }
    fn kind_rank(k: Option<&str>) -> u8 {
        match k {
            Some("export") => 3,
            Some("import") => 2,
            Some("local") => 1,
            _ => 0,
        }
    }
    kind_rank(b.kind)
        .cmp(&kind_rank(a.kind))
        .then_with(|| unique_rank(b.unique).cmp(&unique_rank(a.unique)))
        .then_with(|| a.scheme.cmp(b.scheme))
        .then_with(|| a.identifier.cmp(b.identifier))
        .then_with(|| a.unique.cmp(b.unique))
        .then_with(|| a.kind.cmp(&b.kind))
}

struct MonikerView<'a> {
    scheme: &'a str,
    identifier: &'a str,
    unique: &'a str,
    kind: Option<&'a str>,
}

fn view_of_moniker<'a>(v: &'a Vertex) -> Option<MonikerView<'a>> {
    match v {
        Vertex::Moniker {
            scheme,
            identifier,
            unique,
            kind,
        } => Some(MonikerView {
            scheme,
            identifier,
            unique,
            kind: kind.as_deref(),
        }),
        _ => None,
    }
}

fn canonical_key_for_moniker_view(v: &MonikerView<'_>, doc_scope: Option<&str>, proj_scope: &str) -> String {
    match v.unique {
        "document" => format!(
            "lsif:doc:{}:{}:{}",
            doc_scope.unwrap_or("<document>"),
            v.scheme,
            v.identifier
        ),
        "project" => format!("lsif:proj:{}:{}:{}", proj_scope, v.scheme, v.identifier),
        _ => format!("lsif:{}:{}", v.scheme, v.identifier),
    }
}

fn format_range_span_key(prefix: &str, path_or_uri: &str, c: (u32, u32, u32, u32)) -> String {
    format!("{prefix}:{path_or_uri}:{}:{}-{}:{}", c.0, c.1, c.2, c.3)
}

pub(crate) fn read_lsif_from_reader<R: Read>(
    reader: R,
    options: ReadOptions,
) -> Result<LoadOutput, LoadError> {
    let mut b = IndexBuilder::new(IndexFormat::Lsif, options);
    let graph = parse_lsif_graph(&mut b, reader)?;
    normalize_lsif(&graph, &mut b);
    Ok(b.finish())
}

fn normalize_lsif(graph: &RawGraph, b: &mut IndexBuilder) {
    let g = GraphIndex::new(graph, b);

    // 1. Metadata, tool info, repositories, projects, roots.
    let mut meta_vertices = Vec::new();
    let mut roots_raw = Vec::new();
    let mut projects_for_scope = Vec::new();
    for (id, v) in &graph.vertices {
        match v {
            Vertex::MetaData { .. } => meta_vertices.push(id.clone()),
            Vertex::Source {
                workspace_root,
                repository,
            } => {
                roots_raw.push(workspace_root.clone());
                b.metadata.project_root.get_or_insert_with(|| workspace_root.clone());
                if let Some(repo) = repository {
                    b.add_repository(repo.clone());
                }
            }
            Vertex::Project {
                kind,
                name,
                resource,
            } => {
                b.add_project(ProjectInfo {
                    kind: kind.clone(),
                    name: name.clone(),
                    resource: resource.clone(),
                });
                projects_for_scope.push((resource.clone(), name.clone()));
            }
            _ => {}
        }
    }

    let mut position_encoding_str = "utf-16".to_string();
    if let Some(first_meta_id) = meta_vertices.first() {
        if meta_vertices.len() > 1 {
            b.diag.info(
                codes::LSIF_INVALID_VERTEX,
                "multiple metaData vertices present; using first in sorted element ID order",
                None,
                None,
            );
        }
        if let Some(Vertex::MetaData {
            version,
            position_encoding,
            project_root,
            tool,
        }) = graph.vertices.get(first_meta_id)
        {
            if !version.is_empty() {
                b.metadata.protocol_version = Some(version.clone());
                if !(version.starts_with("0.4")
                    || version.starts_with("0.5")
                    || version.starts_with("0.6"))
                {
                    b.diag.warning(
                        codes::LSIF_UNSUPPORTED_VERSION,
                        format!(
                            "LSIF version '{version}' is outside commonly tested 0.4/0.5/0.6 series; attempting best-effort parse"
                        ),
                        None,
                        None,
                    );
                }
            }
            position_encoding_str = position_encoding.clone();
            if project_root.is_some() {
                b.metadata.project_root = project_root.clone();
            }
            if let Some(tool) = tool {
                let mut args = Vec::new();
                for a in tool.arguments.iter().take(1024) {
                    args.push(b.string_cap(a, "tool argument"));
                }
                let name = b.string_cap(&tool.name, "tool name");
                let version = tool.version.as_ref().map(|v| b.string_cap(v, "tool version"));
                b.set_tool(ToolInfo {
                    name,
                    version,
                    arguments: args,
                });
            }
        }
    }

    let encoding = match position_encoding_str.as_str() {
        "utf-8" => PositionEncoding::Utf8,
        "utf-16" => PositionEncoding::Utf16,
        "utf-32" => PositionEncoding::Utf32,
        other => {
            b.diag.warning(
                codes::LSIF_UNSUPPORTED_POSITION_ENCODING,
                format!("unsupported LSIF positionEncoding '{other}'; using 'utf-16'"),
                None,
                None,
            );
            PositionEncoding::Utf16
        }
    };

    let project_scope = projects_for_scope
        .iter()
        .find_map(|(res, name)| res.clone().or_else(|| name.clone()))
        .or_else(|| b.metadata.project_root.clone())
        .unwrap_or_else(|| "project".to_string());

    let mut roots_fs: BTreeSet<String> = BTreeSet::new();
    if let Some(pr) = &b.metadata.project_root {
        roots_fs.insert(normalize_slashes(&uri_to_fs_path(pr)));
    }
    for r in &roots_raw {
        roots_fs.insert(normalize_slashes(&uri_to_fs_path(r)));
    }
    let roots_fs: Vec<String> = roots_fs.into_iter().collect();

    // 2. Document contexts and containment maps.
    let mut docs: BTreeMap<ElementId, LsifDoc> = BTreeMap::new();
    for (id, v) in &graph.vertices {
        if let Vertex::Document {
            uri,
            language_id,
            contents,
        } = v
        {
            let uri_path = uri_to_fs_path(uri);
            let is_file_uri = uri.starts_with("file:");
            let (path, uri_field) = if is_file_uri {
                match relativize_path(&uri_path, &roots_fs) {
                    Some(rel) => (rel, Some(uri.clone())),
                    None => {
                        b.diag.info(
                            codes::LSIF_DOCUMENT_OUTSIDE_ROOT,
                            "document URI is outside project root/workspaceRoot; path uses full filesystem path",
                            None,
                            None,
                        );
                        (normalize_slashes(&uri_path), Some(uri.clone()))
                    }
                }
            } else {
                b.diag.info(
                    codes::LSIF_INVALID_URI,
                    "document URI does not use file:// scheme; path derived from URI verbatim",
                    None,
                    None,
                );
                (normalize_slashes(&uri_path), Some(uri.clone()))
            };
            let text = contents.clone();
            let line_index = text.as_ref().map(|t| LineIndex::new(t));
            let blob_id = text
                .as_ref()
                .map(|t| blake3_hex16(t.as_bytes()));
            let byte_len = text.as_ref().map(|t| t.len() as u64);
            let line_count = line_index.as_ref().map(LineIndex::line_count_u32);
            if text.is_none() && encoding != PositionEncoding::Utf8 {
                b.diag.info(
                    codes::LSIF_POSITION_WITHOUT_TEXT,
                    "LSIF positions are UTF-16/UTF-32 without document contents; columns kept in native code units",
                    None,
                    None,
                );
            }
            b.add_file_metadata(FileInput {
                path: path.clone(),
                uri: uri_field.clone(),
                language: language_id.clone(),
                position_encoding: encoding,
                text: if b.options.retain_source_text {
                    text.clone()
                } else {
                    None
                },
                blob_id: blob_id.clone(),
                line_count,
                byte_len,
                skipped_syntax_only: 0,
            });
            docs.insert(
                id.clone(),
                LsifDoc {
                    path,
                    encoding,
                    text,
                    line_index,
                },
            );
        }
    }

    let mut range_doc: BTreeMap<ElementId, ElementId> = BTreeMap::new();
    for doc_id in docs.keys() {
        for target in g.out_targets(doc_id, "contains") {
            if g.is_range(&target) {
                if range_doc.get(&target).is_none_or(|prev| doc_id < prev) {
                    range_doc.insert(target, doc_id.clone());
                } else {
                    b.diag.warning(
                        codes::LSIF_INVALID_VERTEX,
                        "range is contained by multiple documents; associating with first by document ID",
                        None,
                        None,
                    );
                }
            }
        }
    }
    let unattached_count = graph
        .vertices
        .keys()
        .filter(|id| g.is_range(id) && !range_doc.contains_key(*id))
        .count();
    if unattached_count > 0 {
        b.diag.warning(
            codes::LSIF_UNATTACHED_RANGE,
            format!(
                "{unattached_count} range vertex(es) lack a 'contains' edge from a document; file occurrences skipped for them"
            ),
            None,
            None,
        );
    }

    type SpanKey = (ElementId, (u32, u32, u32, u32));
    let mut span_to_range: BTreeMap<SpanKey, ElementId> = BTreeMap::new();
    for (range_id, doc_id) in &range_doc {
        if let Some(Vertex::Range { coords, .. }) = graph.vertices.get(range_id) {
            span_to_range
                .entry((doc_id.clone(), *coords))
                .or_insert_with(|| range_id.clone());
        }
    }

    // 3. Moniker attach groups, packages, canonical keys.
    let moniker_ids: Vec<ElementId> = graph
        .vertices
        .keys()
        .filter(|id| g.is_moniker(id))
        .cloned()
        .collect();
    let mut moniker_index: BTreeMap<ElementId, usize> = BTreeMap::new();
    for (i, id) in moniker_ids.iter().enumerate() {
        moniker_index.insert(id.clone(), i);
    }
    let mut uf = UnionFind::new(moniker_ids.len());
    for edge in &g.edges {
        if edge.label == "attach" {
            for t in &edge.in_vs {
                if let (Some(&ai), Some(&bi)) = (moniker_index.get(&edge.out_v), moniker_index.get(t)) {
                    uf.union(ai, bi);
                }
            }
        }
    }
    let mut root_groups: BTreeMap<usize, Vec<ElementId>> = BTreeMap::new();
    for (i, id) in moniker_ids.iter().enumerate() {
        let root = uf.find(i);
        root_groups.entry(root).or_default().push(id.clone());
    }

    let mut group_rep_of: BTreeMap<ElementId, ElementId> = BTreeMap::new();
    let mut groups_by_rep: BTreeMap<ElementId, MonikerGroup> = BTreeMap::new();
    for members in root_groups.into_values() {
        let mut sorted_members = members;
        sorted_members.sort_by(|a, b| {
            let va = view_of_moniker(&graph.vertices[a]).unwrap();
            let vb = view_of_moniker(&graph.vertices[b]).unwrap();
            rep_preference_cmp(&va, &vb)
        });
        let rep_id = sorted_members[0].clone();
        for m in &sorted_members {
            group_rep_of.insert(m.clone(), rep_id.clone());
        }
        groups_by_rep.insert(
            rep_id.clone(),
            MonikerGroup {
                members: sorted_members,
            },
        );
    }

    let mut group_package_keys: BTreeMap<ElementId, BTreeSet<String>> = BTreeMap::new();
    for (rep_id, group) in &groups_by_rep {
        let mut pkg_keys = BTreeSet::new();
        for m in &group.members {
            for p_id in g.out_targets(m, "packageInformation") {
                if let Some(Vertex::PackageInformation {
                    name,
                    manager,
                    version,
                    uri,
                    repository,
                }) = g.vertex(&p_id)
                {
                    let name_c = b.string_cap(name, "package name");
                    let manager_c = b.string_cap(manager, "package manager");
                    let version_c = b.string_cap(version, "package version");
                    let key = b.add_package(
                        &manager_c,
                        &name_c,
                        &version_c,
                        uri.clone(),
                        repository.clone(),
                    );
                    pkg_keys.insert(key);
                }
            }
        }
        group_package_keys.insert(rep_id.clone(), pkg_keys);
    }

    let mut rep_default_doc_scope: BTreeMap<ElementId, Option<String>> = BTreeMap::new();
    for rep_id in groups_by_rep.keys() {
        let mut docs_set = BTreeSet::new();
        if let Some(group) = groups_by_rep.get(rep_id) {
            for m in &group.members {
                for edge in g.incoming_edges(m, "moniker") {
                    if let Some(doc_id) = range_doc.get(&edge.out_v) {
                        if let Some(doc) = docs.get(doc_id) {
                            docs_set.insert(doc.path.clone());
                        }
                    }
                }
            }
        }
        rep_default_doc_scope.insert(rep_id.clone(), docs_set.into_iter().next());
    }

    let mut key_to_raw: BTreeMap<String, String> = BTreeMap::new();
    let mut group_monikers_public: BTreeMap<ElementId, Vec<Moniker>> = BTreeMap::new();

    let canonical_key_for_rep = |rep_id: &ElementId, doc_scope: Option<&str>, proj_scope: &str| -> String {
        match graph.vertices.get(rep_id).and_then(view_of_moniker) {
            Some(v) => canonical_key_for_moniker_view(&v, doc_scope, proj_scope),
            None => format!("lsif-unknown-moniker:{rep_id}"),
        }
    };

    for (rep_id, group) in &groups_by_rep {
        let mut mons = Vec::new();
        for m in &group.members {
            if let Some(Vertex::Moniker {
                scheme,
                identifier,
                unique,
                kind,
            }) = g.vertex(m)
            {
                mons.push(Moniker {
                    scheme: scheme.clone(),
                    identifier: identifier.clone(),
                    uniqueness: unique.clone(),
                    kind: kind.clone(),
                });
            }
        }
        mons.sort();
        mons.dedup();
        group_monikers_public.insert(rep_id.clone(), mons);
    }

    // Fallback moniker registration uses document default scope so keys match
    // range-level resolution for document/project uniqueness monikers.
    for (rep_id, group) in &groups_by_rep {
        let scope = rep_default_doc_scope.get(rep_id).cloned().flatten();
        let key = canonical_key_for_rep(rep_id, scope.as_deref(), &project_scope);
        if let Some(rep_view) = graph.vertices.get(rep_id).and_then(view_of_moniker) {
            key_to_raw
                .entry(key.clone())
                .or_insert_with(|| rep_view.identifier.to_string());
        }
        let package_key = group_package_keys
            .get(rep_id)
            .and_then(|s| s.iter().next().cloned());
        b.add_symbol(SymbolInput {
            key,
            raw_symbol: rep_id_display_raw(graph, rep_id),
            derived_name: Some(moniker_tail(&rep_id_display_raw(graph, rep_id))),
            package_key,
            monikers: group_monikers_public.get(rep_id).cloned().unwrap_or_default(),
            ..Default::default()
        });
        let _ = group;
    }

    let symbol_monikers_of = |id: &ElementId| -> BTreeSet<ElementId> {
        let mut out = g.out_targets(id, "moniker");
        for t in g.item_targets(id) {
            if g.is_moniker(&t) {
                out.insert(t);
            }
        }
        out
    };

    // Ranges linked to ResultSets via next edges (incoming next from ranges).
    let mut ranges_with_next_to: BTreeMap<ElementId, BTreeSet<ElementId>> = BTreeMap::new();
    for e in &g.edges {
        if e.label == "next"
            && g.is_range(&e.out_v) {
                for t in &e.in_vs {
                    if matches!(g.vertex(t), Some(Vertex::ResultSet)) {
                        ranges_with_next_to
                            .entry(t.clone())
                            .or_default()
                            .insert(e.out_v.clone());
                    }
                }
            }
    }

    // Reachable ResultSets for a range via next chains.
    let next_walk_budget = b.options.limits.max_graph_traversal_nodes;
    let reachable_result_sets = |r_id: &ElementId| -> BTreeSet<ElementId> {
        let mut visited = BTreeSet::new();
        let mut queue: VecDeque<ElementId> = VecDeque::new();
        for t in g.out_targets(r_id, "next") {
            if matches!(g.vertex(&t), Some(Vertex::ResultSet)) && visited.insert(t.clone()) {
                queue.push_back(t);
            }
        }
        let budget = next_walk_budget;
        let mut visited_count = 0usize;
        while let Some(rs) = queue.pop_front() {
            visited_count += 1;
            if visited_count > budget {
                break;
            }
            for nxt in g.out_targets(&rs, "next") {
                if matches!(g.vertex(&nxt), Some(Vertex::ResultSet)) && visited.insert(nxt.clone()) {
                    queue.push_back(nxt);
                }
            }
        }
        visited
    };

    // Document scope helper for vertices (range or result set/result).
    let doc_scope_for_vertex = |id: &ElementId| -> Option<String> {
        if let Some(doc_id) = range_doc.get(id) {
            return docs.get(doc_id).map(|d| d.path.clone());
        }
        let mut best: Option<String> = None;
        for e in g.incoming_edges(id, "item") {
            if let Some(doc_id) = range_doc.get(&e.out_v) {
                if let Some(d) = docs.get(doc_id) {
                    if best.as_ref().is_none_or(|b| d.path < *b) {
                        best = Some(d.path.clone());
                    }
                }
            }
        }
        if best.is_none() {
            if let Some(rset) = ranges_with_next_to.get(id) {
                for r in rset {
                    if let Some(doc_id) = range_doc.get(r) {
                        if let Some(d) = docs.get(doc_id) {
                            if best.as_ref().is_none_or(|b| d.path < *b) {
                                best = Some(d.path.clone());
                            }
                        }
                    }
                }
            }
        }
        best
    };

    let keys_from_monikers = |mon_ids: &BTreeSet<ElementId>, doc_scope: Option<&str>| -> BTreeSet<String> {
        let mut reps = BTreeSet::new();
        for m in mon_ids {
            if let Some(rep) = group_rep_of.get(m) {
                reps.insert(rep.clone());
            }
        }
        reps.iter()
            .map(|rep| canonical_key_for_rep(rep, doc_scope, &project_scope))
            .collect()
    };

    let fallback_key_of_range = |r_id: &ElementId| -> Option<String> {
        let coords = match graph.vertices.get(r_id) {
            Some(Vertex::Range { coords, .. }) => *coords,
            _ => return None,
        };
        let doc_id = range_doc.get(r_id)?;
        let doc = docs.get(doc_id)?;
        Some(format_range_span_key("lsif-range", &doc.path, coords))
    };

    let mut range_keys: BTreeMap<ElementId, BTreeSet<String>> = BTreeMap::new();
    for r_id in graph.vertices.keys().filter(|id| g.is_range(id)) {
        let doc_scope = doc_scope_for_vertex(r_id);
        let own = keys_from_monikers(&symbol_monikers_of(r_id), doc_scope.as_deref());
        if !own.is_empty() {
            range_keys.insert(r_id.clone(), own);
            continue;
        }
        let mut chain_keys = BTreeSet::new();
        for rs in reachable_result_sets(r_id) {
            for k in keys_from_monikers(&symbol_monikers_of(&rs), doc_scope.as_deref()) {
                chain_keys.insert(k);
            }
        }
        if !chain_keys.is_empty() {
            range_keys.insert(r_id.clone(), chain_keys);
        }
    }

    let primary_keys_for_range = |r_id: &ElementId| -> BTreeSet<String> {
        if let Some(ks) = range_keys.get(r_id).filter(|s| !s.is_empty()) {
            return ks.clone();
        }
        fallback_key_of_range(r_id).into_iter().collect()
    };

    let primary_key_of_range_single = |r_id: &ElementId| -> Option<String> {
        primary_keys_for_range(r_id).into_iter().next()
    };

    // Populate key_to_raw from all monikers on ranges/results too.
    for (m_id, rep_id) in &group_rep_of {
        if let Some(Vertex::Moniker { identifier, .. }) = g.vertex(m_id) {
            let scope = rep_default_doc_scope.get(rep_id).cloned().flatten();
            let key = canonical_key_for_rep(rep_id, scope.as_deref(), &project_scope);
            key_to_raw.entry(key).or_insert_with(|| identifier.clone());
        }
    }

    let raw_for_key = |key: &str, map: &BTreeMap<String, String>| -> String {
        map.get(key).cloned().unwrap_or_else(|| key.to_string())
    };

    // 4. ReferenceResult symbol keys and monotonic propagation over item links.
    let mut rr_keys: BTreeMap<ElementId, BTreeSet<String>> = BTreeMap::new();
    for rr_id in graph
        .vertices
        .keys()
        .filter(|id| g.is_result_kind(id, ResultKind::Reference))
    {
        let scope = doc_scope_for_vertex(rr_id);
        let mut keys = keys_from_monikers(&symbol_monikers_of(rr_id), scope.as_deref());
        for e in g.incoming_edges(rr_id, "textDocument/references") {
            for k in keys_from_monikers(&symbol_monikers_of(&e.out_v), scope.as_deref()) {
                keys.insert(k);
            }
            for r in ranges_with_next_to.get(&e.out_v).into_iter().flatten() {
                if let Some(rk) = range_keys.get(r) {
                    for k in rk {
                        keys.insert(k.clone());
                    }
                }
            }
        }
        rr_keys.insert(rr_id.clone(), keys);
    }

    let mut rr_links_map: BTreeMap<ElementId, BTreeSet<ElementId>> = BTreeMap::new();
    for e in &g.edges {
        if e.label == "item" && g.is_result_kind(&e.out_v, ResultKind::Reference) {
            let set = rr_links_map.entry(e.out_v.clone()).or_default();
            for t in &e.in_vs {
                if g.vertices.contains_key(t)
                    && (g.is_range(t) || g.is_result_kind(t, ResultKind::Reference))
                {
                    set.insert(t.clone());
                }
            }
        }
    }

    let mut queue: VecDeque<ElementId> = propagated_keys_init_queue(&rr_keys);
    let mut in_queue: BTreeSet<ElementId> = rr_keys.keys().cloned().collect();
    let mut range_item_keys: BTreeMap<ElementId, BTreeSet<String>> = BTreeMap::new();
    let mut propagated_keys = rr_keys.clone();
    let propagation_budget =
        b.options.limits.max_lsif_elements.saturating_mul(4) as u64;
    let mut propagation_steps = 0u64;
    let mut propagation_over_budget = false;
    let max_targets_per_rr = b.options.limits.max_targets_per_reference;

    while let Some(rr) = queue.pop_front() {
        in_queue.remove(&rr);
        propagation_steps += 1;
        if propagation_steps > propagation_budget {
            propagation_over_budget = true;
            break;
        }
        let keys_snapshot: BTreeSet<String> = match propagated_keys.get(&rr) {
            Some(s) if !s.is_empty() => s.clone(),
            _ => continue,
        };
        let Some(dst_list) = rr_links_map.get(&rr) else {
            continue;
        };
        for dst in dst_list {
            let dst_keys: &mut BTreeSet<String> = if g.is_range(dst) {
                range_item_keys.entry(dst.clone()).or_default()
            } else {
                propagated_keys.entry(dst.clone()).or_default()
            };
            let before = dst_keys.len();
            for k in &keys_snapshot {
                dst_keys.insert(k.clone());
            }
            if dst_keys.len() > max_targets_per_rr {
                *dst_keys = dst_keys.iter().take(max_targets_per_rr).cloned().collect();
            }
            if dst_keys.len() != before
                && g.is_result_kind(dst, ResultKind::Reference) && in_queue.insert(dst.clone()) {
                    queue.push_back(dst.clone());
                }
        }
    }
    if propagation_over_budget {
        b.truncated = true;
        b.diag.emit(
            DiagnosticSeverity::Warning,
            codes::LSIF_TRAVERSAL_BUDGET_EXCEEDED,
            "referenceResult link propagation budget exceeded; some linked references omitted",
            None,
            None,
        );
    }

    // 5. Hover documentation -> SymbolRecords.
    for e in &g.edges {
        if e.label != "textDocument/hover" {
            continue;
        }
        let mut subject_keys = BTreeSet::new();
        if g.is_range(&e.out_v) {
            subject_keys.extend(primary_keys_for_range(&e.out_v));
        } else {
            let scope = doc_scope_for_vertex(&e.out_v);
            subject_keys.extend(keys_from_monikers(&symbol_monikers_of(&e.out_v), scope.as_deref()));
            if subject_keys.is_empty() {
                for r in ranges_with_next_to.get(&e.out_v).into_iter().flatten() {
                    subject_keys.extend(primary_keys_for_range(r));
                }
            }
        }
        let mut docs_md: Vec<String> = Vec::new();
        let mut signature: Option<String> = None;
        let mut signature_language: Option<String> = None;
        for hv_id in &e.in_vs {
            if let Some(Vertex::Hover(parts)) = g.vertex(hv_id) {
                for p in parts {
                    match p {
                        HoverPart::Markup(s) => {
                            if !s.is_empty() {
                                docs_md.push(s.clone());
                            }
                        }
                        HoverPart::Code { language, value } => {
                            let better = match &signature {
                                None => true,
                                Some(cur) => value.len() > cur.len(),
                            };
                            if better {
                                signature = Some(value.clone());
                                signature_language = Some(language.clone());
                            }
                        }
                    }
                }
            }
        }
        for key in subject_keys {
            b.add_symbol(SymbolInput {
                key: key.clone(),
                raw_symbol: raw_for_key(&key, &key_to_raw),
                documentation: docs_md.clone(),
                doc_rank: 3,
                signature: signature.clone(),
                signature_language: signature_language.clone(),
                signature_rank: 4,
                ..Default::default()
            });
        }
    }

    // 6. Range-level metadata, tags, occurrences, definitions, references.
    let mut range_occ_emitted: BTreeMap<ElementId, BTreeSet<String>> = BTreeMap::new();

    for (r_id, v) in &graph.vertices {
        let Vertex::Range { coords, tag } = v else { continue };
        let doc_opt = range_doc.get(r_id).and_then(|d| docs.get(d));
        let (encoding, line_src, path_opt) = match doc_opt {
            Some(d) => (d.encoding, d.line_src(), Some(d.path.as_str())),
            None => (encoding, None, None),
        };

        let range = convert_range(*coords, encoding, line_src);
        let range = match range {
            Ok(r) => r,
            Err(e) => {
                b.diag.warning(
                    codes::LSIF_INVALID_RANGE,
                    format!("range position cannot be converted to document coordinates: {}", e.message()),
                    path_opt.map(str::to_string),
                    Some(format!("range {r_id}")),
                );
                continue;
            }
        };

        let own_keys = range_keys.get(r_id).cloned().unwrap_or_default();
        let fallback_key = fallback_key_of_range(r_id);
        let self_keys: BTreeSet<String> = if !own_keys.is_empty() {
            own_keys.clone()
        } else {
            fallback_key.clone().into_iter().collect()
        };

        let full_range = tag
            .as_ref()
            .and_then(|t| t.full_range)
            .and_then(|fr| match convert_range(fr, encoding, line_src) {
                Ok(r) => Some(r),
                Err(e) => {
                    b.diag.warning(
                        codes::LSIF_INVALID_FULL_RANGE,
                        format!("tag fullRange out of bounds in document text: {}", e.message()),
                        path_opt.map(str::to_string),
                        Some(format!("range {r_id}")),
                    );
                    None
                }
            });

        // Definition / declaration target keys via textDocument/definition and declaration.
        let rs_set = reachable_result_sets(r_id);
        let mut query_sources: BTreeSet<ElementId> = BTreeSet::new();
        query_sources.insert(r_id.clone());
        query_sources.extend(rs_set.iter().cloned());

        let mut def_targets: BTreeSet<String> = BTreeSet::new();
        let mut type_def_targets: BTreeSet<String> = BTreeSet::new();
        let mut ref_result_ids: BTreeSet<ElementId> = BTreeSet::new();
        for src in &query_sources {
            for lbl in ["textDocument/definition", "textDocument/declaration"] {
                for res_id in g.out_targets(src, lbl) {
                    for item_id in g.direct_item_targets(&res_id, true) {
                        if g.is_range(&item_id) {
                            def_targets.extend(primary_keys_for_range(&item_id));
                        } else if let Some(Vertex::Location { coords: lc, uri }) = g.vertex(&item_id) {
                            let loc_key = match uri {
                                Some(u) => format_range_span_key("lsif-loc", u, *lc),
                                None => format!("lsif-loc-vertex:{item_id}"),
                            };
                            def_targets.insert(loc_key);
                        }
                    }
                }
            }
            for tdr in g.out_targets(src, "textDocument/typeDefinition") {
                for item_id in g.direct_item_targets(&tdr, true) {
                    if g.is_range(&item_id) {
                        type_def_targets.extend(primary_keys_for_range(&item_id));
                    }
                }
            }
            for rr in g.out_targets(src, "textDocument/references") {
                ref_result_ids.insert(rr);
            }
        }

        // Incoming item role hints for untagged ranges.
        let mut hint_def = false;
        let mut hint_decl = false;
        let mut hint_impl_def = false;
        let mut hint_ref = false;
        for e in g.incoming_edges(r_id, "item") {
            if let Some(Vertex::Result(rk)) = g.vertex(&e.out_v) {
                match rk {
                    ResultKind::Definition => hint_def = true,
                    ResultKind::Declaration => hint_decl = true,
                    ResultKind::Implementation => {
                        if !matches!(
                            e.property.as_deref(),
                            Some("implementationResults") | Some("implementationLinks")
                        ) {
                            hint_impl_def = true;
                        }
                    }
                    ResultKind::Reference => {
                        if !matches!(
                            e.property.as_deref(),
                            Some("referenceResults") | Some("referenceLinks")
                        ) {
                            hint_ref = true;
                        }
                    }
                    ResultKind::TypeDefinition => {}
                }
            }
        }

        let tag_type = tag.as_ref().map(|t| t.tag_type);
        let is_def = matches!(tag_type, Some(TagType::Definition))
            || (tag_type.is_none() && (hint_def || hint_impl_def));
        let is_decl = !is_def
            && (matches!(tag_type, Some(TagType::Declaration))
                || (tag_type.is_none() && hint_decl));
        let is_ref = !is_def
            && !is_decl
            && (matches!(tag_type, Some(TagType::Reference))
                || hint_ref
                || tag_type.is_none()
                || matches!(tag_type, Some(TagType::Unknown)));

        let mut roles = OccurrenceRole {
            is_definition: is_def,
            is_reference: is_ref,
            is_declaration: is_decl,
            is_write: false,
            is_read: false,
            is_import: false,
            is_generated: false,
            is_test: false,
            is_forward_definition: is_decl,
            raw_symbol_roles: 0,
        };
        if is_def {
            roles.is_reference = false;
        }

        let mut targets_for_occ = self_keys.clone();
        if !is_def && !is_decl {
            let mut candidates: BTreeSet<String> = BTreeSet::new();
            if !own_keys.is_empty() {
                candidates.extend(own_keys.iter().cloned());
            } else if !def_targets.is_empty() {
                candidates.extend(def_targets.iter().cloned());
            } else {
                if let Some(item_keys) = range_item_keys.get(r_id) {
                    candidates.extend(item_keys.iter().cloned());
                }
                for rr in &ref_result_ids {
                    if let Some(ks) = propagated_keys.get(rr) {
                        candidates.extend(ks.iter().cloned());
                    }
                }
            }
            if candidates.is_empty() {
                if let Some(fk) = &fallback_key {
                    candidates.insert(fk.clone());
                }
                if tag_type == Some(TagType::Reference) || is_ref {
                    b.diag.info(
                        codes::LSIF_AMBIGUOUS_SYMBOL,
                        "reference range has no moniker, definition result, or ReferenceResult symbol; keyed by range span",
                        path_opt.map(str::to_string),
                        None,
                    );
                }
            }
            let max_t = b.options.limits.max_targets_per_reference;
            if candidates.len() > max_t {
                b.truncated = true;
                b.diag.emit(
                    DiagnosticSeverity::Warning,
                    codes::LIMIT_COUNT,
                    format!("reference range target count exceeds max_targets_per_reference {max_t}; truncated"),
                    path_opt.map(str::to_string),
                    None,
                );
                targets_for_occ = candidates.into_iter().take(max_t).collect();
            } else {
                targets_for_occ = candidates;
            }
        }

        let (kind, raw_kind, kind_rank) = match tag.as_ref().and_then(|t| t.kind_id) {
            Some(kid) => {
                let (k, label) = lsp_symbol_kind(kid);
                if k == SymbolKind::Unknown {
                    b.diag.warning(
                        codes::LSIF_INVALID_VERTEX,
                        format!("unknown LSP SymbolKind {kid}"),
                        path_opt.map(str::to_string),
                        None,
                    );
                }
                (k, Some(label), 3)
            }
            None => (SymbolKind::Unknown, None, 0),
        };

        // Symbol metadata from tag: attach to definition/declaration identities
        // or moniker-backed range identities (never reference fallback spans).
        let tag_doc_meta_targets: BTreeSet<String> = if is_def || is_decl {
            self_keys.clone()
        } else {
            own_keys.clone()
        };
        for skey in &tag_doc_meta_targets {
            b.add_symbol(SymbolInput {
                key: skey.clone(),
                raw_symbol: raw_for_key(skey, &key_to_raw),
                display_name: tag.as_ref().and_then(|t| (!t.text.is_empty()).then(|| t.text.clone())),
                display_rank: 5,
                kind,
                kind_rank,
                raw_kind: raw_kind.clone(),
                detail: tag.as_ref().and_then(|t| t.detail.clone()),
                signature: tag.as_ref().and_then(|t| t.detail.clone()),
                signature_rank: 2,
                deprecated: tag.as_ref().is_some_and(|t| t.deprecated),
                monikers: Vec::new(),
                ..Default::default()
            });
        }

        // Type-definition relationships.
        if !type_def_targets.is_empty() {
            let rels: Vec<SymbolRelationship> = type_def_targets
                .iter()
                .filter(|t| !self_keys.contains(*t))
                .map(|t| SymbolRelationship {
                    target: t.clone(),
                    is_reference: false,
                    is_implementation: false,
                    is_type_definition: true,
                    is_definition: false,
                })
                .collect();
            if !rels.is_empty() {
                for skey in &self_keys {
                    b.add_symbol(SymbolInput {
                        key: skey.clone(),
                        raw_symbol: raw_for_key(skey, &key_to_raw),
                        relationships: rels.clone(),
                        ..Default::default()
                    });
                }
            }
        }

        // Declarations pointing at definitions via textDocument/definition.
        if is_decl && !def_targets.is_empty() {
            let rels: Vec<SymbolRelationship> = def_targets
                .iter()
                .filter(|t| !self_keys.contains(*t))
                .map(|t| SymbolRelationship {
                    target: t.clone(),
                    is_reference: true,
                    is_implementation: false,
                    is_type_definition: false,
                    is_definition: true,
                })
                .collect();
            if !rels.is_empty() {
                for skey in &self_keys {
                    b.add_symbol(SymbolInput {
                        key: skey.clone(),
                        raw_symbol: raw_for_key(skey, &key_to_raw),
                        relationships: rels.clone(),
                        ..Default::default()
                    });
                }
            }
        }

        if let Some(p) = path_opt {
            let occ_keys: BTreeSet<String> = if is_def || is_decl {
                self_keys.clone()
            } else {
                targets_for_occ.clone()
            };
            for skey in &occ_keys {
                b.add_occurrence(
                    p,
                    OccurrenceRecord {
                        symbol_key: skey.clone(),
                        range,
                        enclosing_range: full_range,
                        roles,
                        override_documentation: Vec::new(),
                        syntax_kind: None,
                    },
                );
            }
            if is_def {
                for skey in &self_keys {
                    b.add_definition_location(
                        skey,
                        SymbolLocation {
                            path: p.to_string(),
                            range,
                            full_range,
                        },
                        false,
                    );
                }
            } else if is_decl {
                for skey in &self_keys {
                    b.add_definition_location(
                        skey,
                        SymbolLocation {
                            path: p.to_string(),
                            range,
                            full_range,
                        },
                        true,
                    );
                }
            }
            range_occ_emitted
                .entry(r_id.clone())
                .or_default()
                .extend(occ_keys);
        }
    }

    // Ranges referenced by definition/typeDefinition/implementation result item
    // edges that had no tag/hint and are still external targets: ensure their
    // symbols exist (definitions of ranges without tags handled by hints above).
    for e in &g.edges {
        if e.label == "item" {
            if let Some(Vertex::Result(rk)) = g.vertex(&e.out_v) {
                if matches!(
                    rk,
                    ResultKind::Definition | ResultKind::TypeDefinition | ResultKind::Implementation
                ) {
                    for item in &e.in_vs {
                        if g.is_range(item) {
                            for k in primary_keys_for_range(item) {
                                let raw = raw_for_key(&k, &key_to_raw);
                                b.ensure_symbol_stub(&k, &raw, None);
                            }
                        }
                    }
                }
            }
        }
    }

    // 7. Implementation links: emit SCIP-direction relationships (implementor -> interface).
    for e in &g.edges {
        if e.label != "textDocument/implementation" {
            continue;
        }
        let mut iface_keys = BTreeSet::new();
        if g.is_range(&e.out_v) {
            iface_keys.extend(primary_keys_for_range(&e.out_v));
        } else {
            let scope = doc_scope_for_vertex(&e.out_v);
            iface_keys.extend(keys_from_monikers(&symbol_monikers_of(&e.out_v), scope.as_deref()));
            if iface_keys.is_empty() {
                for r in ranges_with_next_to.get(&e.out_v).into_iter().flatten() {
                    iface_keys.extend(primary_keys_for_range(r));
                }
            }
        }

        let mut visited_ir: BTreeSet<ElementId> = BTreeSet::new();
        let mut queue: VecDeque<ElementId> = VecDeque::new();
        for t in &e.in_vs {
            if g.is_result_kind(t, ResultKind::Implementation) {
                queue.push_back(t.clone());
            }
        }
        let mut impl_ranges: BTreeSet<ElementId> = BTreeSet::new();
        let mut budget_hit = false;
        let budget = b.options.limits.max_graph_traversal_nodes;
        let mut visited_count = 0usize;

        // Also allow implementation edges targeting ranges directly.
        for t in &e.in_vs {
            if g.is_range(t) {
                impl_ranges.insert(t.clone());
            }
        }

        while let Some(ir) = queue.pop_front() {
            if !visited_ir.insert(ir.clone()) {
                continue;
            }
            visited_count += 1;
            if visited_count > budget {
                budget_hit = true;
                break;
            }
            let scope = doc_scope_for_vertex(&ir);
            iface_keys.extend(keys_from_monikers(&symbol_monikers_of(&ir), scope.as_deref()));
            for item in g.direct_item_targets(&ir, true) {
                if g.is_range(&item) {
                    impl_ranges.insert(item);
                } else if g.is_result_kind(&item, ResultKind::Implementation)
                    && !visited_ir.contains(&item) {
                        queue.push_back(item);
                    }
            }
        }
        if budget_hit {
            b.truncated = true;
            b.diag.emit(
                DiagnosticSeverity::Warning,
                codes::LSIF_TRAVERSAL_BUDGET_EXCEEDED,
                "implementationResult traversal budget exceeded; some linked implementations omitted",
                None,
                None,
            );
        }

        for ir_id in &impl_ranges {
            let impl_keys = primary_keys_for_range(ir_id);
            let impl_coords = match graph.vertices.get(ir_id) {
                Some(Vertex::Range { coords, .. }) => *coords,
                _ => continue,
            };
            for impl_key in &impl_keys {
                // Ensure definition location for implementation range when present.
                if let Some(doc_id) = range_doc.get(ir_id) {
                    if let Some(doc) = docs.get(doc_id) {
                        let li_src = doc.line_src();
                        if let Ok(r) = convert_range(impl_coords, doc.encoding, li_src) {
                            b.add_definition_location(
                                impl_key,
                                SymbolLocation {
                                    path: doc.path.clone(),
                                    range: r,
                                    full_range: None,
                                },
                                false,
                            );
                        }
                    }
                }
                for iface_key in &iface_keys {
                    if iface_key != impl_key {
                        b.add_symbol(SymbolInput {
                            key: impl_key.clone(),
                            raw_symbol: raw_for_key(impl_key, &key_to_raw),
                            relationships: vec![SymbolRelationship {
                                target: iface_key.clone(),
                                is_reference: false,
                                is_implementation: true,
                                is_type_definition: false,
                                is_definition: false,
                            }],
                            ..Default::default()
                        });
                    }
                }
            }
        }
    }

    // 8. Document symbols: containment (enclosing_symbol) and qualified names.
    for (ds_id, v) in &graph.vertices {
        let Vertex::DocumentSymbols(entries) = v else { continue };
        // Find owning document via incoming textDocument/documentSymbol edges.
        let mut owner_docs = Vec::new();
        for e in g.incoming_edges(ds_id, "textDocument/documentSymbol") {
            if matches!(g.vertex(&e.out_v), Some(Vertex::Document { .. })) {
                owner_docs.push(e.out_v.clone());
            }
        }
        let doc_id_opt = owner_docs.into_iter().min();
        let doc_opt = doc_id_opt.as_ref().and_then(|d| docs.get(d));
        let doc_id_opt2 = doc_id_opt.clone();

        let mut sym_keys_of_entry: Vec<Option<String>> = vec![None; entries.len()];
        let mut qual_names: Vec<String> = vec![String::new(); entries.len()];
        let mut nearest_parent_sym: Vec<Option<String>> = vec![None; entries.len()];

        for (i, entry) in entries.iter().enumerate() {
            if let Some(p) = entry.parent {
                if p < i {
                    if sym_keys_of_entry[p].is_some() {
                        nearest_parent_sym[i] = sym_keys_of_entry[p].clone();
                    } else {
                        nearest_parent_sym[i] = nearest_parent_sym[p].clone();
                    }
                }
            }

            if let Some(reason) = &entry.invalid {
                b.diag.warning(
                    codes::LSIF_INVALID_HIERARCHY,
                    format!("documentSymbol entry skipped: {reason}"),
                    doc_opt.map(|d| d.path.clone()),
                    None,
                );
                qual_names[i] = parent_qual(&qual_names, entry.parent).to_string();
                continue;
            }

            let mut entry_name = entry.name.clone();
            let mut entry_kind_id = entry.kind_id;
            let mut entry_deprecated = entry.deprecated;

            let mut resolved_key: Option<String> = None;
            if let Some(rid) = &entry.range_id {
                if let Some(Vertex::Range { tag, .. }) = g.vertex(rid) {
                    resolved_key = primary_key_of_range_single(rid);
                    if let Some(t) = tag {
                        if entry_name.is_empty() && !t.text.is_empty() {
                            entry_name = t.text.clone();
                        }
                        if entry_kind_id.is_none() {
                            entry_kind_id = t.kind_id;
                        }
                        entry_deprecated |= t.deprecated;
                    }
                } else {
                    b.diag.warning(
                        codes::LSIF_INVALID_HIERARCHY,
                        format!("RangeBasedDocumentSymbol references non-existent range {rid}"),
                        doc_opt.map(|d| d.path.clone()),
                        None,
                    );
                }
            } else if let (Some(doc_id), Some(doc)) = (&doc_id_opt2, doc_opt) {
                let sel = entry.selection_range.or(entry.range);
                if let Some(sel_coords) = sel {
                    let existing_range_id = span_to_range
                        .get(&(doc_id.clone(), sel_coords))
                        .cloned();
                    if let Some(rid) = existing_range_id {
                        resolved_key = primary_key_of_range_single(&rid);
                    } else {
                        resolved_key = Some(format_range_span_key("lsif-range", &doc.path, sel_coords));
                        // Emit definition occurrence for synthesized DocumentSymbol range.
                        if let Ok(sel_r) = convert_range(sel_coords, doc.encoding, doc.line_src()) {
                            let full_r = entry
                                .range
                                .and_then(|fr| convert_range(fr, doc.encoding, doc.line_src()).ok());
                            let roles = OccurrenceRole {
                                is_definition: true,
                                is_reference: false,
                                raw_symbol_roles: 0,
                                ..Default::default()
                            };
                            if let Some(key) = &resolved_key {
                                b.add_occurrence(
                                    &doc.path,
                                    OccurrenceRecord {
                                        symbol_key: key.clone(),
                                        range: sel_r,
                                        enclosing_range: full_r,
                                        roles,
                                        override_documentation: Vec::new(),
                                        syntax_kind: None,
                                    },
                                );
                                b.add_definition_location(
                                    key,
                                    SymbolLocation {
                                        path: doc.path.clone(),
                                        range: sel_r,
                                        full_range: full_r,
                                    },
                                    false,
                                );
                            }
                        }
                    }
                }
            }

            let parent_q = parent_qual(&qual_names, entry.parent).to_string();
            let qual_name = if !parent_q.is_empty() && !entry_name.is_empty() {
                format!("{parent_q}::{entry_name}")
            } else {
                entry_name.clone()
            };
            qual_names[i] = qual_name.clone();

            if let Some(skey) = &resolved_key {
                let (kind, raw_kind, kind_rank) = match entry_kind_id {
                    Some(kid) => {
                        let (k, lbl) = lsp_symbol_kind(kid);
                        (k, Some(lbl), 3)
                    }
                    None => (SymbolKind::Unknown, None, 0),
                };
                let display_name = if entry_name.is_empty() {
                    None
                } else {
                    Some(entry_name.clone())
                };
                b.add_symbol(SymbolInput {
                    key: skey.clone(),
                    raw_symbol: raw_for_key(skey, &key_to_raw),
                    display_name: display_name.clone(),
                    display_rank: 4,
                    derived_name: display_name,
                    kind,
                    kind_rank,
                    raw_kind,
                    qualified_name: if qual_name.is_empty() { None } else { Some(qual_name) },
                    qualified_rank: 4,
                    enclosing_key: nearest_parent_sym[i].clone(),
                    enclosing_rank: 3,
                    detail: entry.detail.clone(),
                    signature: entry.detail.clone(),
                    signature_rank: 2,
                    deprecated: entry_deprecated,
                    ..Default::default()
                });
            }
            sym_keys_of_entry[i] = resolved_key;
        }
    }
}

fn propagated_keys_init_queue(
    m: &BTreeMap<ElementId, BTreeSet<String>>,
) -> VecDeque<ElementId> {
    m.keys().cloned().collect()
}

fn parent_qual(qual_names: &[String], parent: Option<usize>) -> &str {
    parent
        .and_then(|p| qual_names.get(p))
        .map(|s| s.as_str())
        .unwrap_or("")
}

fn rep_id_display_raw(graph: &RawGraph, rep_id: &ElementId) -> String {
    match graph.vertices.get(rep_id) {
        Some(Vertex::Moniker { identifier, .. }) => identifier.clone(),
        _ => rep_id.to_string(),
    }
}
