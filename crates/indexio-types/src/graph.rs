//! Per-file code property graph facts stored in `ExtractedArtifact`.
//!
//! All cross-record links inside a `FileGraph` are local indices into its
//! `Vec`s (`nodes` indices for nodes, `imports` indices for imports), never
//! shard docids or global positions. Content-only: nothing here depends on a
//! repository name or file path, so artifacts remain safe to share through
//! the content-addressed CAS.

use crate::SymbolKind;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Definition is publicly visible / exported from its module or package.
pub const NODE_FLAG_EXPORTED: u32 = 1 << 0;
/// Test definition (`#[test]`, `test*` function/method, `@Test`, test decorator).
pub const NODE_FLAG_TEST: u32 = 1 << 1;
/// Async function or method.
pub const NODE_FLAG_ASYNC: u32 = 1 << 2;
/// Generic type/parameter declarations (`<T>`, `[T]` in Go is not marked).
pub const NODE_FLAG_GENERIC: u32 = 1 << 3;
/// Rust `impl` block node (`kind == SymbolKind::Impl`).
pub const NODE_FLAG_IMPL_BLOCK: u32 = 1 << 4;
/// Rust `impl Trait for Type` block (implies `NODE_FLAG_IMPL_BLOCK`).
pub const NODE_FLAG_TRAIT_IMPL: u32 = 1 << 5;
/// Static method or static item.
pub const NODE_FLAG_STATIC: u32 = 1 << 6;

/// Constructor invocation (`new Foo()`, Java `object_creation_expression`).
pub const REF_FLAG_CONSTRUCTOR: u32 = 1 << 0;
/// Rust macro invocation (`println!`).
pub const REF_FLAG_MACRO: u32 = 1 << 1;
/// TS/JSX component render site (`<Board />`).
pub const REF_FLAG_JSX: u32 = 1 << 2;
/// Qualified / method call with a non-empty receiver (`qualifier`).
pub const REF_FLAG_METHOD: u32 = 1 << 3;
/// Receiver is `self`, `Self`, or `this`.
pub const REF_FLAG_SELF: u32 = 1 << 4;

/// Import is re-exported (`pub use`, `export { x } from ...`, `export * from ...`).
pub const IMPORT_FLAG_REEXPORT: u32 = 1 << 0;
/// Wildcard import (`*`, `::*`, `.` import in Go).
pub const IMPORT_FLAG_WILDCARD: u32 = 1 << 1;
/// Default import (`import foo from "./foo"`).
pub const IMPORT_FLAG_DEFAULT: u32 = 1 << 2;
/// Namespace import (`import * as ns from "./x"`).
pub const IMPORT_FLAG_NAMESPACE: u32 = 1 << 3;
/// Type-only import (`import type { ... }`).
pub const IMPORT_FLAG_TYPE_ONLY: u32 = 1 << 4;
/// Side-effect-only import (`import "./polyfill"`).
pub const IMPORT_FLAG_SIDE_EFFECT: u32 = 1 << 5;

/// Kind of a graph reference edge.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Serialize, Deserialize)]
#[repr(u8)]
pub enum RefKind {
    Call = 0,
    Type = 1,
    Value = 2,
    Inherit = 3,
    Implement = 4,
}

impl Default for RefKind {
    fn default() -> Self {
        RefKind::Call
    }
}

impl RefKind {
    pub fn from_u8(v: u8) -> RefKind {
        match v {
            1 => RefKind::Type,
            2 => RefKind::Value,
            3 => RefKind::Inherit,
            4 => RefKind::Implement,
            _ => RefKind::Call,
        }
    }

    pub fn as_u8(self) -> u8 {
        self as u8
    }

    pub fn name(self) -> &'static str {
        match self {
            RefKind::Call => "call",
            RefKind::Type => "type",
            RefKind::Value => "value",
            RefKind::Inherit => "inherit",
            RefKind::Implement => "implement",
        }
    }
}

/// Graph facts extracted from one source file.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileGraph {
    /// Definition/containment nodes. A node's local ID is its index in
    /// `nodes`. Node `i` corresponds to the file's `i`-th legacy symbol
    /// (`extract` output order).
    pub nodes: Vec<GraphNode>,
    /// Call, type, value, inheritance, and implementation reference sites.
    pub refs: Vec<GraphRef>,
    /// Import and re-export bindings.
    pub imports: Vec<GraphImport>,
}

/// One definition or container in a file. Local ID = index in `FileGraph::nodes`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct GraphNode {
    /// Enclosing definition node (local ID) from AST containment, or `None`
    /// at file/module scope (Go methods have `parent: None` because their
    /// receiver type is only in the signature; `qualified_name` is still
    /// `Type::method`).
    pub parent: Option<u32>,
    pub name: String,
    /// Normalized container path + `::` + `name`. Methods of a type use
    /// `Type::method` (Rust included; `impl` nodes use the target type name).
    pub qualified_name: String,
    pub kind: SymbolKind,
    pub start_byte: u32,
    pub end_byte: u32,
    /// 1-based inclusive first line of the definition node.
    pub start_line: u32,
    /// 1-based inclusive last line of the definition node.
    pub end_line: u32,
    /// 0-based start column (in bytes) of the definition node.
    pub col: u32,
    /// 0-based exclusive end column of the definition node.
    pub end_col: u32,
    /// Header signature before the body (`{`/`:`), whitespace-normalized,
    /// capped at ~240 bytes.
    pub signature: String,
    /// Declared parameter count excluding self/this receivers, so it aligns
    /// with a call's `arg_count` (0 for non-callables).
    pub param_count: u32,
    pub flags: u32,
}

/// Compiler symbol identities (e.g. SCIP/LSIF symbol keys) aligned with a
/// file's `FileGraph` local indices. Content-independent of shard layout;
/// stored in shards as opaque per-doc facts by `indexio-index`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompilerDoc {
    /// One entry per `FileGraph::nodes` index: exact compiler symbol key for
    /// that node, or `""` when the node has no compiler identity. Non-empty
    /// entries are posted into COMPILER_SYMBOL_FST/POST as `(docid, node_idx)`.
    pub node_keys: Vec<String>,
    /// One entry per `FileGraph::refs` index: exact compiler symbol key of the
    /// reference target (including external symbol keys), `""` when unknown.
    /// Preserved verbatim in `compiler_doc`; not indexed as node postings.
    pub ref_keys: Vec<String>,
}

/// One reference site in a file.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct GraphRef {
    pub kind: RefKind,
    /// Enclosing definition node (local ID), `None` for top-level/module scope.
    pub from_local: Option<u32>,
    /// Bare target name (last identifier segment; used for FST keys).
    pub name: String,
    /// Qualifier / receiver text without the final segment (e.g. `"Foo"`,
    /// `"util"`, `"self"`, `"tokio::task"`), `""` for bare references.
    pub qualifier: String,
    /// Index into `FileGraph::imports` when the reference root or bare name
    /// binds to an unambiguous import in this file.
    pub import_alias: Option<u32>,
    /// Local node ID when same-file resolution finds exactly one matching
    /// target; `None` when ambiguous or external/unresolved.
    pub target_local: Option<u32>,
    /// 1-based line of the referenced name identifier.
    pub line: u32,
    /// 0-based start column of the referenced name identifier.
    pub col: u32,
    /// 0-based exclusive end column of the referenced name on `line`.
    pub end_col: u32,
    /// Number of call arguments for `RefKind::Call`; 0 otherwise.
    pub arg_count: u32,
    pub flags: u32,
}

/// One import or re-export binding.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct GraphImport {
    /// Raw module specifier (string delimiters stripped): e.g. `"crate::net"`,
    /// `"./util"`, `"os.path"`, `"java.util"`, `"github.com/x/y"`, `"cstdio"`.
    /// For grouped imports the module is the common prefix (`"a::b"` for
    /// `use a::b::{C, D};`).
    pub module: String,
    /// Imported symbol name (`"C"`), `"*"` for wildcards, `"default"` for
    /// default imports; `""` for whole-module imports (`import a.b`).
    pub imported_name: String,
    /// Local name bound in this file: explicit alias when present, else the
    /// imported/bound name. `""` when nothing nameable is bound locally
    /// (wildcards, side-effect imports).
    pub local_alias: String,
    /// 1-based line of the import entry.
    pub line: u32,
    /// 0-based column of the import entry.
    pub col: u32,
    pub flags: u32,
}

/// Normalize a qualified name by trimming segments and dropping empty ones
/// (`" a :: b "` -> `"a::b"`). Shared with the query graph layer so persisted
/// symbol IDs and query-computed IDs hash the same string.
pub fn norm_qname(q: &str) -> String {
    q.split("::")
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .collect::<Vec<_>>()
        .join("::")
}

/// Stable graph symbol handle: `"s"` + first 16 bytes (32 lowercase hex chars)
/// of `blake3(repo\0path\0kind\0qname\0ordinal)`. `param_count` is excluded so
/// legacy outline symbols and graph nodes share handles across backfill;
/// `qname` passed here is the normalized qualified name from [`graph_qnames`].
pub fn compute_stable_id(
    repo: &str,
    path: &str,
    kind: &str,
    qname: &str,
    ordinal: u32,
) -> String {
    let key = format!("{repo}\0{path}\0{kind}\0{qname}\0{ordinal}");
    let hex = blake3::hash(key.as_bytes()).to_hex();
    format!("s{}", &hex[..32])
}

/// Normalized qualified name of every node in `g` (indexed by local node id):
/// `norm_qname(qualified_name)` when non-empty, else `name` prefixed by the
/// non-`Impl` ancestor names walked up `parent` links.
pub fn graph_qnames(g: &FileGraph) -> Vec<String> {
    let mut qnames = Vec::with_capacity(g.nodes.len());
    for n in &g.nodes {
        let mut q = norm_qname(&n.qualified_name);
        if q.is_empty() {
            q = n.name.clone();
            let mut cur = n.parent;
            let mut prefix = Vec::new();
            let mut hops = 0;
            while hops < g.nodes.len() {
                let Some(p) = cur.filter(|p| (*p as usize) < g.nodes.len()) else {
                    break;
                };
                let pn = &g.nodes[p as usize];
                if pn.kind != SymbolKind::Impl {
                    prefix.push(pn.name.clone());
                }
                cur = pn.parent;
                hops += 1;
            }
            for p in prefix.into_iter().rev() {
                q = format!("{p}::{q}");
            }
        }
        qnames.push(q);
    }
    qnames
}

/// Stable IDs of all graph nodes in node-index order. Overload ordinals are
/// assigned by `(start_line, end_line, node_index)` per `(kind, qname)`, matching
/// the legacy outline ordinal rule. `qnames` must be `graph_qnames(g)`.
pub fn graph_ids(repo: &str, path: &str, g: &FileGraph, qnames: &[String]) -> Vec<String> {
    let mut order: Vec<usize> = (0..g.nodes.len()).collect();
    order.sort_by_key(|&i| (g.nodes[i].start_line, g.nodes[i].end_line, i));
    let mut seen: HashMap<(u8, String), u32> = HashMap::new();
    let mut ords = vec![0u32; g.nodes.len()];
    for i in order {
        let k = (g.nodes[i].kind.as_u8(), qnames[i].clone());
        let e = seen.entry(k).or_insert(0);
        ords[i] = *e;
        *e += 1;
    }
    g.nodes
        .iter()
        .enumerate()
        .map(|(i, n)| compute_stable_id(repo, path, n.kind.name(), &qnames[i], ords[i]))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bincode_roundtrip_and_defaults() {
        let g = FileGraph {
            nodes: vec![GraphNode {
                parent: None,
                name: "run".into(),
                qualified_name: "Foo::run".into(),
                kind: SymbolKind::Method,
                start_byte: 10,
                end_byte: 40,
                start_line: 2,
                end_line: 2,
                col: 4,
                end_col: 38,
                signature: "pub fn run(&self, x: u8)".into(),
                param_count: 1,
                flags: NODE_FLAG_EXPORTED,
            }],
            refs: vec![GraphRef {
                kind: RefKind::Call,
                from_local: Some(0),
                name: "helper".into(),
                qualifier: "util".into(),
                import_alias: Some(0),
                target_local: None,
                line: 2,
                col: 14,
                end_col: 20,
                arg_count: 2,
                flags: REF_FLAG_METHOD,
            }],
            imports: vec![GraphImport {
                module: "util".into(),
                imported_name: "helper".into(),
                local_alias: "h".into(),
                line: 1,
                col: 0,
                flags: IMPORT_FLAG_REEXPORT,
            }],
        };
        let bytes = bincode::serialize(&g).unwrap();
        let back: FileGraph = bincode::deserialize(&bytes).unwrap();
        assert_eq!(g, back);
        assert_eq!(FileGraph::default(), FileGraph::default());
        let cd = CompilerDoc {
            node_keys: vec!["scip sym".into(), String::new()],
            ref_keys: vec!["ext sym".into()],
        };
        let cb = bincode::serialize(&cd).unwrap();
        assert_eq!(bincode::deserialize::<CompilerDoc>(&cb).unwrap(), cd);
        assert_eq!(CompilerDoc::default().node_keys.len(), 0);
        assert_eq!(RefKind::Implement.name(), "implement");
        assert_eq!(RefKind::from_u8(RefKind::Inherit.as_u8()), RefKind::Inherit);
    }

    #[test]
    fn stable_id_matches_blake3_formula() {
        let got = compute_stable_id("repo", "src/a.rs", "fn", "Foo::bar", 2);
        assert!(got.starts_with('s'));
        assert_eq!(got.len(), 33);
        assert!(got[1..].chars().all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase()));
        let expect = blake3::hash(b"repo\0src/a.rs\0fn\0Foo::bar\0\x32");
        assert_eq!(got, format!("s{}", &expect.to_hex()[..32]));
        assert_ne!(
            got,
            compute_stable_id("repo", "src/a.rs", "fn", "Foo::bar", 1)
        );
    }

    #[test]
    fn graph_ids_overload_ordinals_qname_fallback_and_param_independence() {
        let mk = |name: &str, q: &str, kind: SymbolKind, sl: u32, el: u32, parent: Option<u32>, pc: u32| {
            GraphNode {
                parent,
                name: name.into(),
                qualified_name: q.into(),
                kind,
                start_byte: sl * 10,
                end_byte: el * 10,
                start_line: sl,
                end_line: el,
                col: 0,
                end_col: 1,
                signature: String::new(),
                param_count: pc,
                flags: 0,
            }
        };
        let g1 = FileGraph {
            nodes: vec![
                mk("over", " A :: over ", SymbolKind::Fn, 30, 35, None, 5),
                mk("over", "A::over", SymbolKind::Fn, 10, 15, None, 1),
                mk("over", "A::over", SymbolKind::Fn, 10, 15, None, 9),
                mk("implfn", "", SymbolKind::Method, 20, 22, Some(4), 2),
                mk("ImplTarget", "ImplTarget", SymbolKind::Impl, 1, 50, None, 0),
                mk("cyc", "", SymbolKind::Fn, 60, 60, Some(5), 0),
                mk("orphan", "   ", SymbolKind::Fn, 61, 61, Some(99), 0),
            ],
            refs: vec![],
            imports: vec![],
        };
        assert_eq!(norm_qname(" :: a ::  b :: "), "a::b");
        let q1 = graph_qnames(&g1);
        assert_eq!(q1[0], "A::over");
        // Impl ancestors are skipped in the fallback parent chain
        assert_eq!(q1[3], "implfn");
        // self-parent cycle (5 -> 5) terminates via the hops bound
        assert_eq!(
            q1[5],
            std::iter::repeat("cyc")
                .take(1 + g1.nodes.len())
                .collect::<Vec<_>>()
                .join("::")
        );
        assert_eq!(q1[6], "orphan");

        let ids1 = graph_ids("r", "p.rs", &g1, &q1);
        // nodes 1 and 2 tie on (10, 15): node index breaks the tie -> node1 ord0, node2 ord1
        assert_eq!(ids1[1], compute_stable_id("r", "p.rs", "fn", "A::over", 0));
        assert_eq!(ids1[2], compute_stable_id("r", "p.rs", "fn", "A::over", 1));
        assert_eq!(ids1[0], compute_stable_id("r", "p.rs", "fn", "A::over", 2));

        // changing param_count only must not change IDs
        let mut g2 = g1.clone();
        for n in &mut g2.nodes {
            n.param_count = n.param_count.wrapping_add(100);
        }
        assert_eq!(ids1, graph_ids("r", "p.rs", &g2, &graph_qnames(&g2)));

        // legacy-style scope::name produces the same handle for same kind/ordinal
        let legacy_key_id = compute_stable_id("r", "p.rs", "fn", &norm_qname("A::over"), 0);
        assert_eq!(ids1[1], legacy_key_id);
    }
}
