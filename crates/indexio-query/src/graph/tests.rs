use std::path::Path;

use indexio_core::grams;
use indexio_core::grams::CommonGrams;
use indexio_index::{ShardSet, ShardWriter, Visibility};
use indexio_types::{BlobId, ExtractedArtifact, FileGraph};

use super::*;

struct FixtureFile {
    repo: &'static str,
    path: &'static str,
    lang: Lang,
    src: String,
    legacy: bool,
}

impl FixtureFile {
    fn graph(repo: &'static str, path: &'static str, lang: Lang, src: &str) -> Self {
        FixtureFile {
            repo,
            path,
            lang,
            src: src.to_string(),
            legacy: false,
        }
    }

    fn legacy(repo: &'static str, path: &'static str, lang: Lang, src: &str) -> Self {
        FixtureFile {
            repo,
            path,
            lang,
            src: src.to_string(),
            legacy: true,
        }
    }
}

fn write_shard_files(dir: &Path, files: &[FixtureFile]) {
    std::fs::create_dir_all(dir).unwrap();
    let mut repos: Vec<String> = files
        .iter()
        .map(|f| f.repo.to_string())
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    repos.sort();
    let mut w = ShardWriter::new(dir).unwrap();
    for f in files {
        let bytes = f.src.as_bytes();
        let (symbols, calls, graph) = indexio_symbols::extract_with_graph(f.lang, bytes);
        let graph_field = if f.legacy {
            FileGraph::default()
        } else {
            graph
        };
        let art = ExtractedArtifact {
            ngrams: grams::extract(bytes, &CommonGrams::empty()),
            symbols,
            calls,
            raw_len: bytes.len() as u32,
            lang: f.lang,
            graph: graph_field,
        };
        let repo_id = repos.iter().position(|r| r == f.repo).unwrap() as u32;
        let meta = indexio_types::DocMeta {
            blob: BlobId::from_content(bytes),
            repo_id,
            path: f.path.to_string(),
            lang: f.lang,
            raw_len: bytes.len() as u32,
        };
        w.add_doc(&meta, bytes, &art).unwrap();
    }
    w.finish(&repos).unwrap();
}

fn engine_from_dir(tmp: &Path, files: &[FixtureFile]) -> (tempfile::TempDir, Engine) {
    let _ = tmp;
    let dir = tempfile::tempdir().unwrap();
    let shards = dir.path().join("shards");
    write_shard_files(&shards, files);
    let engine = Engine::open(dir.path()).unwrap();
    (dir, engine)
}

fn main_files() -> Vec<FixtureFile> {
    vec![
        FixtureFile::graph(
            "alpha",
            "src/util.rs",
            Lang::Rust,
            r#"pub struct Foo;
pub struct Bar;

pub fn helper(v: u32) -> u32 {
    v + 1
}

impl Foo {
    pub fn run(&self) -> u32 {
        self.local_helper()
    }
    fn local_helper(&self) -> u32 { 1 }
}

impl Bar {
    pub fn run(&self) -> u32 {
        helper(2)
    }
}
"#,
        ),
        FixtureFile::graph(
            "alpha",
            "src/caller_a.rs",
            Lang::Rust,
            r#"use crate::util::Foo;
use crate::util::helper as h;

pub fn from_a(f: Foo) -> u32 {
    let r = f.run();
    h(3) + r
}
"#,
        ),
        FixtureFile::graph(
            "alpha",
            "src/caller_b.rs",
            Lang::Rust,
            r#"use crate::util::Bar;

pub fn from_b() -> u32 {
    let b = Bar;
    b.run()
}
"#,
        ),
    ]
}

#[test]
fn options_defaults_and_serde_contracts() {
    let ro = GraphReferenceOptions::default();
    assert_eq!(ro.scope, "repo");
    assert!(ro.ref_kinds.is_empty());
    assert!(!ro.include_heuristic);
    assert_eq!((ro.offset, ro.limit), (0, 100));

    let to = GraphTraverseOptions::default();
    assert_eq!(to.edge_types, vec!["calls".to_string()]);
    assert_eq!(to.direction, "in");
    assert_eq!(to.depth, 2);
    assert_eq!(to.scope, "start_repos");
    assert!(!to.include_heuristic);
    assert_eq!((to.max_nodes, to.max_edges, to.max_fanout), (100, 300, 100));
    assert_eq!((to.offset, to.limit), (0, 100));

    let partial: GraphTraverseOptions = serde_json::from_str(r#"{"depth":4}"#).unwrap();
    assert_eq!(partial.depth, 4);
    assert_eq!(partial.max_fanout, 100);
    assert_eq!(partial.edge_types, vec!["calls".to_string()]);

    let sel: GraphSelector = serde_json::from_str(r#"{"ref":"alpha:src/lib.rs:1-3"}"#).unwrap();
    assert_eq!(sel.reference.as_deref(), Some("alpha:src/lib.rs:1-3"));
    assert!(sel.id.is_none());

    let (_d, eng) = engine_from_dir(Path::new(""), &main_files());
    let res = eng.graph_resolve(&GraphSelector::by_symbol("Foo::run"), Some("alpha"), 10);
    assert!(res.resolved, "{res:?}");
    let sn = res.symbol.as_ref().unwrap();
    assert_eq!(sn.kind, "method");
    assert_eq!(sn.param_count, 0);
    let json = serde_json::to_value(sn).unwrap();
    assert!(json.get("ref").is_some());
    assert!(json.get("reference").is_none());
    assert_eq!(json["ref"], sn.reference);
    assert!(json["id"].as_str().unwrap().len() >= 16);
}

#[test]
fn resolve_by_name_id_ref_and_disambiguation() {
    let (_d, eng) = engine_from_dir(Path::new(""), &main_files());

    let by_q = eng.graph_resolve(&GraphSelector::by_symbol("Foo::run"), None, 10);
    assert!(by_q.resolved && !by_q.ambiguous, "{by_q:?}");
    assert!(by_q.graph_backed && !by_q.fallback_used);
    let foo = by_q.symbol.unwrap();
    assert_eq!(foo.qualified_name, "Foo::run");
    assert_eq!(foo.path, "src/util.rs");
    assert_eq!(foo.repo, "alpha");
    assert_eq!(foo.module, "util");

    let by_id = eng.graph_resolve(&GraphSelector::by_id(&foo.id), None, 10);
    assert!(by_id.resolved, "{by_id:?}");
    assert_eq!(by_id.symbol.as_ref().unwrap().id, foo.id);
    assert_eq!(by_id.symbol.as_ref().unwrap().path, foo.path);

    let by_ref = eng.graph_resolve(&GraphSelector::by_ref(&foo.reference), None, 10);
    assert!(by_ref.resolved, "{by_ref:?}");
    assert_eq!(by_ref.symbol.as_ref().unwrap().id, foo.id);

    // Round trip `ref` through read_span.
    let (text, last) = eng
        .read_span(&foo.repo, &foo.path, foo.start_line, foo.end_line)
        .unwrap();
    assert!(text.contains("fn run(&self)"), "{text}");
    assert_eq!(last, foo.end_line);

    let kind_filter = eng.graph_resolve(
        &GraphSelector::by_symbol("Foo").of_kind("struct"),
        Some("alpha"),
        10,
    );
    assert!(kind_filter.resolved, "{kind_filter:?}");
    assert_eq!(kind_filter.symbol.as_ref().unwrap().kind, "struct");

    // Unresolved selector: clean empty result, never guesses.
    let miss = eng.graph_resolve(
        &GraphSelector::by_symbol("definitely_missing_xyz"),
        None,
        10,
    );
    assert!(!miss.resolved && !miss.ambiguous && miss.symbol.is_none() && miss.total == 0);

    let miss_id = eng.graph_resolve(&GraphSelector::by_id("sdeadbeef"), None, 10);
    assert!(!miss_id.resolved && miss_id.symbol.is_none());
}

#[test]
fn ambiguous_bare_name_returns_candidates_without_guessing() {
    let (_d, eng) = engine_from_dir(Path::new(""), &main_files());
    let res = eng.graph_resolve(&GraphSelector::by_symbol("run"), Some("alpha"), 1);
    assert!(!res.resolved && res.ambiguous, "{res:?}");
    assert!(res.symbol.is_none());
    assert_eq!(res.total, 2);
    assert_eq!(res.returned, 1);
    assert_eq!(res.candidates.len(), 1);

    // With larger limit both candidates appear, deterministically ordered.
    let res2 = eng.graph_resolve(&GraphSelector::by_symbol("run"), Some("alpha"), 10);
    let qnames: Vec<&str> = res2
        .candidates
        .iter()
        .map(|c| c.qualified_name.as_str())
        .collect();
    assert_eq!(qnames, vec!["Foo::run", "Bar::run"]);

    // Passing an ambiguous selector to references never guesses a target.
    let refs = eng.graph_references(
        &GraphSelector::by_symbol("run"),
        Some("alpha"),
        &GraphReferenceOptions::default(),
    );
    assert!(!refs.resolved && refs.ambiguous && refs.symbol.is_none());
    assert!(refs.references.is_empty() && refs.candidates.len() == 2);
}

#[test]
fn same_named_methods_and_aliased_imports_resolve_precisely() {
    let (_d, eng) = engine_from_dir(Path::new(""), &main_files());
    let foo_ref = eng.graph_references(
        &GraphSelector::by_symbol("Foo::run"),
        Some("alpha"),
        &GraphReferenceOptions::default(),
    );
    assert!(foo_ref.resolved, "{foo_ref:?}");
    assert_eq!(foo_ref.total, 1, "{foo_ref:#?}");
    assert_eq!(foo_ref.references.len(), 1);
    let r0 = &foo_ref.references[0];
    assert_eq!(r0.path, "src/caller_a.rs");
    assert_eq!(r0.line, 5);
    assert!(r0.col > 0 && r0.end_col > r0.col);
    assert_eq!(r0.ref_kind, "call");
    assert!(r0.enclosing.contains("from_a"), "{r0:#?}");
    assert!(r0.enclosing_symbol.is_some());
    assert!(r0.snippet.contains("f.run()"));
    assert!(r0.resolved_by != "heuristic" && r0.confidence > 0.7);
    assert!(!foo_ref.fallback_used);
    assert_eq!(foo_ref.legacy_candidate_files, 0);

    let bar_ref = eng.graph_references(
        &GraphSelector::by_symbol("Bar::run"),
        Some("alpha"),
        &GraphReferenceOptions::default(),
    );
    assert!(bar_ref.resolved);
    assert_eq!(bar_ref.total, 1, "{bar_ref:#?}");
    assert_eq!(bar_ref.references[0].path, "src/caller_b.rs");
    assert!(bar_ref.references[0].snippet.contains("b.run()"));

    // Aliased import `h(3)` + same-file `helper(2)`.
    let helper_ref = eng.graph_references(
        &GraphSelector::by_symbol("helper").of_kind("fn"),
        Some("alpha"),
        &GraphReferenceOptions::default(),
    );
    assert!(helper_ref.resolved, "{helper_ref:?}");
    assert_eq!(helper_ref.total, 2, "{helper_ref:#?}");
    let import_refs: Vec<_> = helper_ref
        .references
        .iter()
        .filter(|r| r.resolved_by == "import")
        .collect();
    assert_eq!(import_refs.len(), 1, "{helper_ref:#?}");
    assert_eq!(import_refs[0].path, "src/caller_a.rs");
    assert_eq!(import_refs[0].line, 6);
    assert!(import_refs[0].snippet.contains("h(3)"));
    assert_eq!(
        import_refs[0].end_col - import_refs[0].col,
        1,
        "column span points at alias identifier h"
    );

    // Pagination of references.
    let p2 = eng.graph_references(
        &GraphSelector::by_symbol("helper").of_kind("fn"),
        Some("alpha"),
        &GraphReferenceOptions {
            offset: 1,
            limit: 1,
            ..Default::default()
        },
    );
    assert_eq!(p2.total, 2);
    assert_eq!(p2.returned, 1);
    assert!(!p2.has_more && p2.next_offset.is_none());
    assert_eq!(p2.references[0], helper_ref.references[1]);
    let p1 = eng.graph_references(
        &GraphSelector::by_symbol("helper").of_kind("fn"),
        Some("alpha"),
        &GraphReferenceOptions {
            offset: 0,
            limit: 1,
            ..Default::default()
        },
    );
    assert!(p1.has_more && p1.next_offset == Some(1));
    assert_eq!(p1.references[0], helper_ref.references[0]);

    // Traversal outgoing from `from_a` reaches `Foo::run` and `helper`, never `Bar::run`.
    let tr = eng.graph_traverse(
        &[GraphSelector::by_symbol("from_a")],
        Some("alpha"),
        &GraphTraverseOptions {
            direction: "out".into(),
            edge_types: vec!["calls".into()],
            depth: 1,
            ..Default::default()
        },
    );
    assert_eq!(tr.unresolved_starts.len(), 0, "{tr:?}");
    assert_eq!(tr.starts.len(), 1);
    let mut names: Vec<&str> = tr
        .nodes
        .iter()
        .filter(|n| n.depth > 0)
        .map(|n| n.qualified_name.as_str())
        .collect();
    names.sort_unstable();
    assert!(names.contains(&"Foo::run"), "{names:?}");
    assert!(names.contains(&"helper"), "{names:?}");
    assert!(
        !names.contains(&"Bar::run"),
        "must not cross-wire Foo::run and Bar::run: {names:?}"
    );
    assert!(tr
        .edges
        .iter()
        .all(|e| !e.src.is_empty() && !e.dst.is_empty()));
}

#[test]
fn external_packages_and_unresolved_imports_never_bind() {
    let files = vec![
        FixtureFile::graph(
            "alpha",
            "src/local.rs",
            Lang::Rust,
            "pub fn spawn() {}\npub fn exit() {}\npub fn run() {}\npub fn use_state() {}\n",
        ),
        FixtureFile::graph(
            "alpha",
            "src/ext.rs",
            Lang::Rust,
            r#"pub fn call_ext() {
    tokio::spawn(1);
    std::process::exit(1);
}
"#,
        ),
        FixtureFile::graph(
            "alpha",
            "src/other.rs",
            Lang::Rust,
            "pub fn imported_only() {}\n",
        ),
        FixtureFile::graph(
            "alpha",
            "src/ext_import.rs",
            Lang::Rust,
            "use external_crate::sub::imported_only;\npub fn go() { imported_only(); }\n",
        ),
        FixtureFile::graph(
            "alpha",
            "src/react_like.rs",
            Lang::Rust,
            "pub fn use_state() {}\n",
        ),
    ];
    let (_d, eng) = engine_from_dir(Path::new(""), &files);

    for name in ["spawn", "exit", "run"] {
        let r = eng.graph_references(
            &GraphSelector::by_symbol(name).of_kind("fn"),
            Some("alpha"),
            &GraphReferenceOptions::default(),
        );
        assert_eq!(
            r.total, 0,
            "external call must not bind local {name}: {r:#?}"
        );
    }

    // Unresolved external module import must not bind same-named symbol in another local file.
    let r = eng.graph_references(
        &GraphSelector::by_symbol("imported_only"),
        Some("alpha"),
        &GraphReferenceOptions::default(),
    );
    assert_eq!(
        r.total, 0,
        "external import must not bind local imported_only: {r:#?}"
    );

    let tr = eng.graph_traverse(
        &[GraphSelector::by_symbol("call_ext")],
        Some("alpha"),
        &GraphTraverseOptions {
            direction: "out".into(),
            edge_types: vec!["calls".into()],
            depth: 2,
            ..Default::default()
        },
    );
    assert_eq!(
        tr.counts.total_edges, 0,
        "external calls produce no local graph edges: {tr:#?}"
    );
}

#[test]
fn stable_ids_survive_line_shift_and_body_edit() {
    let base_src = r#"pub struct Foo;
impl Foo {
    pub fn run(&self, x: u32) -> u32 {
        x + 1
    }
}
"#;
    let shifted_src = r#"// new line 1
// new line 2
// new line 3
pub struct Foo;
impl Foo {
    pub fn run(&self, x: u32) -> u32 {
        x + 42
    }
}
"#;
    let d1 = tempfile::tempdir().unwrap();
    let d2 = tempfile::tempdir().unwrap();
    write_shard_files(
        &d1.path().join("shards"),
        &[FixtureFile::graph(
            "alpha",
            "src/foo.rs",
            Lang::Rust,
            base_src,
        )],
    );
    write_shard_files(
        &d2.path().join("shards"),
        &[FixtureFile::graph(
            "alpha",
            "src/foo.rs",
            Lang::Rust,
            shifted_src,
        )],
    );

    let eng1 = Engine::open(d1.path()).unwrap();
    let set_layers = ShardSet::open_layers(
        &[d2.path().join("shards"), d1.path().join("shards")],
        Visibility::default(),
    )
    .unwrap();
    let eng2 = Engine::from_shard_set(set_layers);

    let r1 = eng1.graph_resolve(&GraphSelector::by_symbol("Foo::run"), None, 5);
    let r2 = eng2.graph_resolve(&GraphSelector::by_symbol("Foo::run"), None, 5);
    assert!(r1.resolved && r2.resolved);
    let s1 = r1.symbol.unwrap();
    let s2 = r2.symbol.unwrap();
    assert_eq!(
        s1.id, s2.id,
        "stable ID must not depend on line number or body"
    );
    assert_eq!(s2.start_line, s1.start_line + 3);
    assert_ne!(s1.reference, s2.reference);
    assert_eq!(
        s2.reference,
        format!("alpha:src/foo.rs:{}-{}", s2.start_line, s2.end_line)
    );
    // Layered view returns only the newest version (by id/ref lookup and line).
    assert_eq!(
        eng2.outline("alpha", "src/foo.rs")
            .unwrap()
            .iter()
            .filter(|o| o.name == "run")
            .count(),
        1
    );
}

#[test]
fn ids_and_edges_stable_after_compaction() {
    let tmp = tempfile::tempdir().unwrap();
    let shards_dir = tmp.path().join("shards");
    write_shard_files(
        &shards_dir,
        &[FixtureFile::graph(
            "alpha",
            "src/util.rs",
            Lang::Rust,
            "pub fn target(v: u32) -> u32 { v }\n",
        )],
    );
    write_shard_files(
        &shards_dir,
        &[FixtureFile::graph(
            "alpha",
            "src/caller.rs",
            Lang::Rust,
            "use crate::util::target;\npub fn caller() -> u32 { target(9) }\n",
        )],
    );
    let eng_before = Engine::open(tmp.path()).unwrap();
    let target_id_before = {
        let r = eng_before.graph_resolve(&GraphSelector::by_symbol("target"), Some("alpha"), 5);
        assert!(r.resolved);
        r.symbol.unwrap().id
    };
    let refs_before = eng_before.graph_references(
        &GraphSelector::by_id(&target_id_before),
        Some("alpha"),
        &GraphReferenceOptions::default(),
    );
    assert_eq!(refs_before.total, 1);

    // Two separate shard files in the same directory.
    {
        let mut set = ShardSet::open_dir(&shards_dir).unwrap();
        assert!(
            set.len() >= 2,
            "expected two shards before compaction, got {}",
            set.len()
        );
        set.merge(&shards_dir, 1).unwrap();
        assert_eq!(set.len(), 1);
    }
    drop(eng_before);
    let eng_after = Engine::open(tmp.path()).unwrap();

    let by_ref_again =
        eng_after.graph_resolve(&GraphSelector::by_symbol("target"), Some("alpha"), 5);
    assert_eq!(by_ref_again.symbol.unwrap().id, target_id_before);

    let refs = eng_after.graph_references(
        &GraphSelector::by_id(&target_id_before),
        Some("alpha"),
        &GraphReferenceOptions::default(),
    );
    assert_eq!(refs.total, 1, "{refs:#?}");
    assert_eq!(refs.references[0].line, 2);
    assert_eq!(refs.references[0].repo, refs_before.references[0].repo);
    assert_eq!(refs.references[0].path, refs_before.references[0].path);

    let tr = eng_after.graph_traverse(
        &[GraphSelector::by_id(&target_id_before)],
        Some("alpha"),
        &GraphTraverseOptions::default(),
    );
    assert_eq!(tr.edges.len(), 1, "{tr:#?}");
    assert_eq!(tr.edges[0].dst, target_id_before);
    assert_eq!(tr.starts.len(), 1);
}

#[test]
fn traverse_incoming_outgoing_cycles_caps_and_pagination() {
    let files = vec![
        FixtureFile::graph(
            "alpha",
            "src/cyc.rs",
            Lang::Rust,
            "pub fn a() { b(); }\npub fn b() { a(); b(); }\n",
        ),
        FixtureFile::graph(
            "alpha",
            "src/star.rs",
            Lang::Rust,
            r#"pub fn hub() {
    t1();
    t2();
    t3();
    t4();
    t5();
}
pub fn t1() {}
pub fn t2() {}
pub fn t3() {}
pub fn t4() {}
pub fn t5() {}
"#,
        ),
    ];
    let (_d, eng) = engine_from_dir(Path::new(""), &files);

    let out = eng.graph_traverse(
        &[GraphSelector::by_symbol("a")],
        Some("alpha"),
        &GraphTraverseOptions {
            direction: "out".into(),
            edge_types: vec!["calls".into()],
            depth: 6,
            ..Default::default()
        },
    );
    assert_eq!(out.starts.len(), 1);
    assert_eq!(out.unresolved_starts.len(), 0);
    assert_eq!(
        out.nodes.len(),
        2,
        "cycle + self-recursion must not duplicate nodes: {out:#?}"
    );
    assert!(out.edges.iter().any(|e| e.src != e.dst && e.depth == 1));
    assert!(out.edges.iter().any(|e| e.ref_kind == "call"));
    assert!(
        !out.truncated,
        "depth/cycle traversal is not truncation: {out:#?}"
    );
    // Every edge endpoint is present in nodes.
    let node_ids: HashSet<&str> = out.nodes.iter().map(|n| n.id.as_str()).collect();
    assert!(out
        .edges
        .iter()
        .all(|e| node_ids.contains(e.src.as_str()) && node_ids.contains(e.dst.as_str())));

    // Incoming callers of `a` include `b`.
    let inc = eng.graph_traverse(
        &[GraphSelector::by_symbol("a")],
        Some("alpha"),
        &GraphTraverseOptions {
            direction: "in".into(),
            depth: 2,
            ..Default::default()
        },
    );
    assert!(
        inc.nodes
            .iter()
            .any(|n| n.qualified_name == "b" && n.depth == 1),
        "{inc:#?}"
    );
    assert!(inc.edges.iter().any(|e| e.line == 2));

    // Fanout, node, and edge caps report truncation truthfully.
    let fan_cap = eng.graph_traverse(
        &[GraphSelector::by_symbol("hub")],
        Some("alpha"),
        &GraphTraverseOptions {
            direction: "out".into(),
            max_fanout: 2,
            max_edges: 100,
            depth: 1,
            ..Default::default()
        },
    );
    assert!(fan_cap.truncated);
    assert_eq!(fan_cap.edges.len(), 2);

    let node_cap = eng.graph_traverse(
        &[GraphSelector::by_symbol("hub")],
        Some("alpha"),
        &GraphTraverseOptions {
            direction: "out".into(),
            max_nodes: 2,
            depth: 1,
            ..Default::default()
        },
    );
    assert!(node_cap.truncated);
    assert_eq!(node_cap.nodes.len(), 2);

    let edge_cap = eng.graph_traverse(
        &[GraphSelector::by_symbol("hub")],
        Some("alpha"),
        &GraphTraverseOptions {
            direction: "out".into(),
            max_edges: 3,
            depth: 1,
            ..Default::default()
        },
    );
    assert!(edge_cap.truncated);
    assert_eq!(edge_cap.edges.len(), 3);

    // Deterministic pagination over the full edge list.
    let full = eng.graph_traverse(
        &[GraphSelector::by_symbol("hub")],
        Some("alpha"),
        &GraphTraverseOptions {
            direction: "out".into(),
            depth: 1,
            limit: 50,
            ..Default::default()
        },
    );
    assert_eq!(full.edges.len(), 5);
    assert!(!full.has_more && !full.truncated);
    assert_eq!(full.counts.total_edges, 5);
    assert_eq!(full.counts.edges, 5);

    let mut paged_edges = Vec::new();
    let mut offset = 0usize;
    loop {
        let page = eng.graph_traverse(
            &[GraphSelector::by_symbol("hub")],
            Some("alpha"),
            &GraphTraverseOptions {
                direction: "out".into(),
                depth: 1,
                offset,
                limit: 2,
                ..Default::default()
            },
        );
        assert_eq!(
            page.edges,
            full.edges[offset..(offset + page.counts.edges).min(5)].to_vec()
        );
        paged_edges.extend(page.edges.iter().cloned());
        if !page.has_more {
            assert!(page.next_offset.is_none());
            break;
        }
        offset = page.next_offset.unwrap();
    }
    assert_eq!(paged_edges, full.edges);
}

#[test]
fn containment_inheritance_and_import_edges() {
    let files = vec![
        FixtureFile::graph(
            "alpha",
            "src/animals.rs",
            Lang::Rust,
            "pub trait Speak {}\npub struct Dog;\nimpl Speak for Dog {}\nimpl Dog {\n    pub fn speak(&self) {}\n}\n",
        ),
        FixtureFile::graph(
            "alpha",
            "src/py_base.py",
            Lang::Python,
            "class Base:\n    def run(self):\n        return 1\n\nclass Sub(Base):\n    def run(self):\n        return 2\n",
        ),
        FixtureFile::graph(
            "alpha",
            "src/dep_a.rs",
            Lang::Rust,
            "pub fn shared_dep() -> u32 { 7 }\n",
        ),
        FixtureFile::graph(
            "alpha",
            "src/dep_b.rs",
            Lang::Rust,
            "use crate::dep_a::shared_dep;\npub fn use_dep() -> u32 { shared_dep() }\n",
        ),
    ];
    let (_d, eng) = engine_from_dir(Path::new(""), &files);

    // Containment out from struct Dog reaches its method; in from method reaches Dog.
    let c_out = eng.graph_traverse(
        &[GraphSelector::by_symbol("Dog").of_kind("struct")],
        Some("alpha"),
        &GraphTraverseOptions {
            direction: "out".into(),
            edge_types: vec!["containment".into()],
            depth: 1,
            ..Default::default()
        },
    );
    assert!(
        c_out.nodes.iter().any(|n| n.qualified_name == "Dog::speak"),
        "{c_out:#?}"
    );
    assert!(c_out.edges.iter().any(|e| e.edge_type == "containment"));

    let c_in = eng.graph_traverse(
        &[GraphSelector::by_symbol("Dog::speak")],
        Some("alpha"),
        &GraphTraverseOptions {
            direction: "in".into(),
            edge_types: vec!["containment".into()],
            depth: 1,
            ..Default::default()
        },
    );
    assert!(
        c_in.nodes
            .iter()
            .any(|n| n.kind == "struct" && n.name == "Dog"),
        "{c_in:#?}"
    );

    // Inheritance: Python Sub inherits Base (out Sub->Base, in Base->Sub).
    let py_out = eng.graph_traverse(
        &[GraphSelector::by_symbol("Sub").of_kind("class")],
        Some("alpha"),
        &GraphTraverseOptions {
            direction: "out".into(),
            edge_types: vec!["inheritance".into()],
            depth: 1,
            ..Default::default()
        },
    );
    assert!(
        py_out.nodes.iter().any(|n| n.name == "Base"),
        "Sub -> Base expected: {py_out:#?}"
    );

    let py_in = eng.graph_traverse(
        &[GraphSelector::by_symbol("Base").of_kind("class")],
        Some("alpha"),
        &GraphTraverseOptions {
            direction: "in".into(),
            edge_types: vec!["inheritance".into()],
            depth: 1,
            ..Default::default()
        },
    );
    assert!(
        py_in.nodes.iter().any(|n| n.name == "Sub"),
        "Base <- Sub expected: {py_in:#?}"
    );

    // Rust trait implementation edges.
    let rust_impl_in = eng.graph_traverse(
        &[GraphSelector::by_symbol("Speak")],
        Some("alpha"),
        &GraphTraverseOptions {
            direction: "in".into(),
            edge_types: vec!["inheritance".into(), "implements".into()],
            depth: 1,
            ..Default::default()
        },
    );
    assert!(
        rust_impl_in.nodes.iter().any(|n| n.name == "Dog"),
        "Speak <- Dog expected: {rust_impl_in:#?}"
    );

    // Module dependency edges (imports).
    let imp_out = eng.graph_traverse(
        &[GraphSelector::by_symbol("use_dep")],
        Some("alpha"),
        &GraphTraverseOptions {
            direction: "out".into(),
            edge_types: vec!["imports".into()],
            depth: 1,
            ..Default::default()
        },
    );
    assert!(
        imp_out
            .nodes
            .iter()
            .any(|n| n.path == "src/dep_a.rs" && n.kind == "module"),
        "{imp_out:#?}"
    );

    let imp_in = eng.graph_traverse(
        &[GraphSelector::by_symbol("shared_dep")],
        Some("alpha"),
        &GraphTraverseOptions {
            direction: "in".into(),
            edge_types: vec!["imports".into()],
            depth: 1,
            ..Default::default()
        },
    );
    assert!(
        imp_in
            .nodes
            .iter()
            .any(|n| n.path == "src/dep_b.rs" && n.kind == "module"),
        "{imp_in:#?}"
    );
}

#[test]
fn legacy_fallback_reports_metadata_and_never_false_empty() {
    let files = vec![
        FixtureFile::graph(
            "alpha",
            "src/graph_target.rs",
            Lang::Rust,
            "pub fn modern() {}\npub fn modern_caller() { modern(); }\n",
        ),
        FixtureFile::legacy(
            "alpha",
            "src/old.rs",
            Lang::Rust,
            "pub fn legacy_run(x: u32) -> u32 {\n    x + 1\n}\n\npub fn legacy_caller() -> u32 {\n    legacy_run(5)\n}\n",
        ),
        FixtureFile::legacy(
            "alpha",
            "src/old_caller.rs",
            Lang::Rust,
            "pub fn legacy_for_modern() {\n    modern();\n}\n",
        ),
    ];
    let (_d, eng) = engine_from_dir(Path::new(""), &files);

    // Legacy symbol resolution: explicit graph_backed=false and fallback_used=true, stable ID/ref work.
    let lr = eng.graph_resolve(&GraphSelector::by_symbol("legacy_run"), Some("alpha"), 5);
    assert!(lr.resolved, "{lr:?}");
    assert!(lr.fallback_used && !lr.graph_backed);
    let lsn = lr.symbol.as_ref().unwrap();
    assert!(!lsn.graph_backed && lsn.param_count == 1);
    assert!(
        eng.graph_resolve(&GraphSelector::by_id(&lsn.id), None, 5)
            .resolved
    );

    let lrefs = eng.graph_references(
        &GraphSelector::by_symbol("legacy_run"),
        Some("alpha"),
        &GraphReferenceOptions::default(),
    );
    assert!(lrefs.resolved);
    assert_eq!(
        lrefs.total, 1,
        "legacy fallback must not report false zero: {lrefs:#?}"
    );
    assert!(lrefs.fallback_used && lrefs.legacy_candidate_files == 1);
    assert_eq!(lrefs.references[0].line, 6);
    assert_eq!(lrefs.references[0].resolved_by, "legacy");
    assert!(lrefs.references[0].enclosing.contains("legacy_caller"));

    // Graph-backed target called from a legacy file: graph refs + explicit legacy fallback refs.
    let mixed = eng.graph_references(
        &GraphSelector::by_symbol("modern"),
        Some("alpha"),
        &GraphReferenceOptions::default(),
    );
    assert!(mixed.resolved);
    assert_eq!(mixed.total, 2, "{mixed:#?}");
    assert!(mixed.fallback_used && mixed.legacy_candidate_files == 1);
    assert!(mixed
        .references
        .iter()
        .any(|r| r.resolved_by == "legacy" && r.path == "src/old_caller.rs"));
    assert!(mixed
        .references
        .iter()
        .any(|r| r.resolved_by != "legacy" && r.path == "src/graph_target.rs"));

    // Pure graph target with no legacy callers reports fallback_used=false.
    let clean = eng.graph_references(
        &GraphSelector::by_symbol("modern_caller"),
        Some("alpha"),
        &GraphReferenceOptions::default(),
    );
    assert_eq!(clean.total, 0);
    assert!(!clean.fallback_used && clean.legacy_candidate_files == 0);

    // Legacy outgoing traversal also works and marks fallback_used.
    let tr = eng.graph_traverse(
        &[GraphSelector::by_symbol("legacy_caller")],
        Some("alpha"),
        &GraphTraverseOptions {
            direction: "out".into(),
            edge_types: vec!["calls".into()],
            depth: 1,
            ..Default::default()
        },
    );
    assert!(tr.fallback_used);
    assert!(tr.nodes.iter().any(|n| n.name == "legacy_run"), "{tr:#?}");
}

#[test]
fn repo_isolation_and_cross_repo_opt_in() {
    let files = vec![
        FixtureFile::graph(
            "alpha",
            "src/util.rs",
            Lang::Rust,
            "pub struct Foo;\npub struct AlphaOnly;\nimpl Foo {\n    pub fn run(&self) -> u32 { 1 }\n}\nimpl AlphaOnly {\n    pub fn run(&self) -> u32 { 3 }\n}\npub fn alpha_only() {}\n",
        ),
        FixtureFile::graph(
            "alpha",
            "src/a_caller.rs",
            Lang::Rust,
            "use crate::util::Foo;\npub fn call_a(f: Foo) -> u32 { f.run() }\n",
        ),
        FixtureFile::graph(
            "beta",
            "src/util.rs",
            Lang::Rust,
            "pub struct Foo;\nimpl Foo {\n    pub fn run(&self) -> u32 { 2 }\n}\n",
        ),
        FixtureFile::graph(
            "beta",
            "src/b_caller.rs",
            Lang::Rust,
            "pub fn call_b(f: Foo) -> u32 { f.run() }\npub fn call_cross(f: AlphaOnly) -> u32 { f.run() }\n",
        ),
    ];
    let (_d, eng) = engine_from_dir(Path::new(""), &files);

    // Bare Foo::run with no current repo is ambiguous across repos; current repo prefers local match.
    let amb = eng.graph_resolve(&GraphSelector::by_symbol("Foo::run"), None, 10);
    assert!(amb.ambiguous, "{amb:#?}");
    let repos: HashSet<&str> = amb.candidates.iter().map(|c| c.repo.as_str()).collect();
    assert_eq!(repos.len(), 2);

    let cur_beta = eng.graph_resolve(&GraphSelector::by_symbol("Foo::run"), Some("beta"), 10);
    assert!(
        cur_beta.resolved && cur_beta.symbol.as_ref().unwrap().repo == "beta",
        "{cur_beta:#?}"
    );

    // Explicit repo filter + default scope repo: only alpha refs returned.
    let alpha_foo = eng.graph_resolve(
        &GraphSelector::by_symbol("Foo::run").in_repo("alpha"),
        None,
        10,
    );
    assert!(alpha_foo.resolved && alpha_foo.symbol.as_ref().unwrap().repo == "alpha");
    let a_id = alpha_foo.symbol.as_ref().unwrap().id.clone();

    let r_repo = eng.graph_references(
        &GraphSelector::by_id(&a_id),
        None,
        &GraphReferenceOptions::default(),
    );
    assert!(
        r_repo.references.iter().all(|r| r.repo == "alpha"),
        "{r_repo:#?}"
    );
    assert_eq!(r_repo.total, 1, "{r_repo:#?}");

    // Default traversal scope `start_repos` never crosses into beta even on `all`-visible set.
    let tr_def = eng.graph_traverse(
        &[GraphSelector::by_id(&a_id)],
        None,
        &GraphTraverseOptions::default(),
    );
    assert!(
        tr_def.nodes.iter().all(|n| n.repo == "alpha"),
        "{tr_def:#?}"
    );

    // Cross-repo opt-in: beta caller with param `Foo` and no local `Foo` resolves via receiver evidence
    // only when scope is `all` on references or traversal crosses scope.
    let alpha_only = eng.graph_resolve(
        &GraphSelector::by_symbol("AlphaOnly::run").in_repo("alpha"),
        None,
        10,
    );
    assert!(alpha_only.resolved, "{alpha_only:#?}");
    let ao_id = alpha_only.symbol.unwrap().id;

    let r_iso = eng.graph_references(
        &GraphSelector::by_id(&ao_id),
        None,
        &GraphReferenceOptions::default(),
    );
    assert_eq!(
        r_iso.total, 0,
        "default repo scope excludes cross-repo caller: {r_iso:#?}"
    );
    let r_all = eng.graph_references(
        &GraphSelector::by_id(&ao_id),
        None,
        &GraphReferenceOptions {
            scope: "all".into(),
            ..Default::default()
        },
    );
    assert!(
        r_all.references.iter().any(|r| r.repo == "beta"),
        "scope=all includes cross-repo refs: {r_all:#?}"
    );

    let t_iso = eng.graph_traverse(
        &[GraphSelector::by_id(&ao_id)],
        None,
        &GraphTraverseOptions {
            direction: "in".into(),
            depth: 1,
            ..Default::default()
        },
    );
    assert!(t_iso.nodes.iter().all(|n| n.repo == "alpha"), "{t_iso:#?}");
    let t_all = eng.graph_traverse(
        &[GraphSelector::by_id(&ao_id)],
        None,
        &GraphTraverseOptions {
            direction: "in".into(),
            scope: "all".into(),
            depth: 1,
            ..Default::default()
        },
    );
    assert!(
        t_all.nodes.iter().any(|n| n.repo == "beta"),
        "traverse scope=all includes beta caller: {t_all:#?}"
    );

    // Repo filter on selector must be honored even when current differs.
    let f_alpha = eng.graph_resolve(
        &GraphSelector::by_symbol("Foo::run").in_repo("alpha"),
        Some("beta"),
        10,
    );
    assert!(f_alpha.resolved && f_alpha.symbol.as_ref().unwrap().repo == "alpha");
}

#[test]
fn acl_hidden_tombstones_and_overlays_apply_everywhere() {
    let files = vec![
        FixtureFile::graph(
            "alpha",
            "src/ok.rs",
            Lang::Rust,
            "pub fn public_fn() {}\npub fn caller() { public_fn(); }\n",
        ),
        FixtureFile::graph(
            "alpha",
            "src/hidden.rs",
            Lang::Rust,
            "pub fn hidden_fn() {}\n",
        ),
        FixtureFile::graph(
            "secret",
            "src/sec.rs",
            Lang::Rust,
            "pub fn secret_fn() { public_fn(); }\n",
        ),
    ];
    let tmp = tempfile::tempdir().unwrap();
    let shards = tmp.path().join("shards");
    write_shard_files(&shards, &files);

    let vis = Visibility {
        hidden: HashSet::from([("alpha".to_string(), "src/hidden.rs".to_string())]),
        allow: Some(std::sync::Arc::new(|repo: &str| repo != "secret")),
    };
    let set = ShardSet::open_layers(&[shards], vis).unwrap();
    let eng = Engine::from_shard_set(set);

    let s = eng.graph_resolve(&GraphSelector::by_symbol("secret_fn"), None, 10);
    assert!(
        !s.resolved && s.symbol.is_none(),
        "ACL-hidden repo must not resolve: {s:#?}"
    );
    let h = eng.graph_resolve(&GraphSelector::by_symbol("hidden_fn"), None, 10);
    assert!(!h.resolved, "overlay-hidden path must not resolve: {h:#?}");

    // Even with scope=all traversal and references, hidden repos never leak into nodes/edges/candidates.
    let pub_id = eng
        .graph_resolve(&GraphSelector::by_symbol("public_fn"), None, 5)
        .symbol
        .unwrap()
        .id;
    let refs_all = eng.graph_references(
        &GraphSelector::by_id(&pub_id),
        None,
        &GraphReferenceOptions {
            scope: "all".into(),
            ..Default::default()
        },
    );
    assert!(
        refs_all.references.iter().all(|r| r.repo == "alpha"),
        "ACL filters refs: {refs_all:#?}"
    );
    assert_eq!(refs_all.total, 1);

    let tr_all = eng.graph_traverse(
        &[GraphSelector::by_id(&pub_id)],
        None,
        &GraphTraverseOptions {
            direction: "in".into(),
            scope: "all".into(),
            ..Default::default()
        },
    );
    assert!(
        tr_all.nodes.iter().all(|n| n.repo == "alpha"),
        "ACL filters traversal nodes: {tr_all:#?}"
    );
    assert!(tr_all.edges.iter().all(|e| e.repo == "alpha"));

    // Tombstone / newest-wins deletion of a caller via mutable ShardSet.
    let mut set2 = ShardSet::open_dir(&tmp.path().join("shards")).unwrap();
    let (si, docid) = set2.locate("alpha", "src/ok.rs").unwrap();
    // Find which shard doc is caller.rs (src/ok.rs has both public_fn and caller in one file).
    set2.delete_docs(si, &[docid]).unwrap();
    let eng2 = Engine::from_shard_set(set2);
    let r = eng2.graph_resolve(&GraphSelector::by_symbol("public_fn"), Some("alpha"), 5);
    assert!(!r.resolved, "tombstoned doc must not resolve");
}

#[test]
fn ts_and_python_aliased_relative_imports_resolve() {
    let files = vec![
        FixtureFile::graph("tsrepo", "src/util.ts", Lang::TsJs, "export function helper(x: number): number {\n    return x + 1;\n}\n"),
        FixtureFile::graph(
            "tsrepo",
            "src/caller.ts",
            Lang::TsJs,
            "import { helper as h } from './util';\nexport function run_caller(): number {\n    return h(4);\n}\n",
        ),
        FixtureFile::graph(
            "tsrepo",
            "src/ns_caller.ts",
            Lang::TsJs,
            "import * as u from './util';\nexport function run_ns(): number {\n    return u.helper(5);\n}\n",
        ),
        FixtureFile::graph("pyrepo", "pkg/__init__.py", Lang::Python, ""),
        FixtureFile::graph("pyrepo", "pkg/util.py", Lang::Python, "def helper(x):\n    return x + 1\n"),
        FixtureFile::graph(
            "pyrepo",
            "pkg/caller.py",
            Lang::Python,
            "from .util import helper as h\n\ndef call_py():\n    return h(6)\n",
        ),
        FixtureFile::graph(
            "pyrepo",
            "pkg/abs_caller.py",
            Lang::Python,
            "from pkg.util import helper as ah\n\ndef call_abs():\n    return ah(7)\n",
        ),
    ];
    let (_d, eng) = engine_from_dir(Path::new(""), &files);

    let ts_sel = GraphSelector::by_symbol("helper")
        .in_repo("tsrepo")
        .of_kind("fn");
    let ts_refs = eng.graph_references(&ts_sel, Some("tsrepo"), &GraphReferenceOptions::default());
    assert!(ts_refs.resolved, "{ts_refs:?}");
    assert_eq!(
        ts_refs.total, 2,
        "both h(4) alias and u.helper(5) namespace refs expected: {ts_refs:#?}"
    );
    let ts_paths: HashSet<&str> = ts_refs.references.iter().map(|r| r.path.as_str()).collect();
    assert!(
        ts_paths.contains("src/caller.ts") && ts_paths.contains("src/ns_caller.ts"),
        "{ts_refs:#?}"
    );
    assert!(ts_refs
        .references
        .iter()
        .all(|r| r.col > 0 && r.end_col >= r.col));

    // Also resolve via id selector to exercise id-based find_references.
    let ts_id = ts_refs.symbol.as_ref().unwrap().id.clone();
    let ts_by_id = eng.graph_references(
        &GraphSelector::by_id(&ts_id),
        Some("tsrepo"),
        &GraphReferenceOptions::default(),
    );
    assert_eq!(ts_by_id.total, 2);

    let py_refs = eng.graph_references(
        &GraphSelector::by_symbol("helper")
            .in_repo("pyrepo")
            .of_kind("fn"),
        Some("pyrepo"),
        &GraphReferenceOptions::default(),
    );
    assert!(py_refs.resolved);
    assert_eq!(
        py_refs.total, 2,
        "both Python aliased callers expected: {py_refs:#?}"
    );
    let py_paths: HashSet<&str> = py_refs.references.iter().map(|r| r.path.as_str()).collect();
    assert!(
        py_paths.contains("pkg/caller.py") && py_paths.contains("pkg/abs_caller.py"),
        "{py_refs:#?}"
    );
}

#[test]
fn rust_reexport_barrel_resolves_and_type_value_kind_filters_apply() {
    let files = vec![
        FixtureFile::graph("alpha", "src/inner.rs", Lang::Rust, "pub fn helper() -> u32 { 1 }\npub struct Config;\n"),
        FixtureFile::graph("alpha", "src/lib.rs", Lang::Rust, "pub mod inner;\npub use crate::inner::helper;\n"),
        FixtureFile::graph(
            "alpha",
            "src/user.rs",
            Lang::Rust,
            "use crate::helper;\npub fn call_user() -> u32 { helper() }\n",
        ),
        FixtureFile::graph(
            "alpha",
            "src/typed.rs",
            Lang::Rust,
            "use crate::inner::Config;\npub fn takes_cfg(c: Config) -> u32 { let _x: Config = c; 1 }\n",
        ),
    ];
    let (_d, eng) = engine_from_dir(Path::new(""), &files);

    let hr = eng.graph_references(
        &GraphSelector::by_symbol("helper"),
        Some("alpha"),
        &GraphReferenceOptions::default(),
    );
    assert!(hr.resolved, "{hr:?}");
    assert_eq!(hr.total, 1, "re-exported helper caller found once: {hr:#?}");
    assert_eq!(hr.references[0].path, "src/user.rs");
    assert_eq!(hr.references[0].resolved_by, "import");

    let cfg_sym = eng.graph_resolve(&GraphSelector::by_symbol("Config"), Some("alpha"), 5);
    assert!(cfg_sym.resolved);
    let type_refs = eng.graph_references(
        &GraphSelector::by_symbol("Config"),
        Some("alpha"),
        &GraphReferenceOptions {
            ref_kinds: vec!["type".to_string()],
            ..Default::default()
        },
    );
    assert!(type_refs.resolved);
    assert!(
        type_refs.references.iter().all(|r| r.ref_kind == "type"),
        "ref_kinds filter: {type_refs:#?}"
    );
    let only_calls = eng.graph_references(
        &GraphSelector::by_symbol("Config"),
        Some("alpha"),
        &GraphReferenceOptions {
            ref_kinds: vec!["call".to_string()],
            ..Default::default()
        },
    );
    assert!(only_calls.references.is_empty());
}

#[test]
fn multi_start_traversal_dedups_starts_and_reports_unresolved() {
    let (_d, eng) = engine_from_dir(Path::new(""), &main_files());
    let tr = eng.graph_traverse(
        &[
            GraphSelector::by_symbol("from_a"),
            GraphSelector::by_symbol("from_a"),
            GraphSelector::by_symbol("nonexistent_start_symbol"),
        ],
        Some("alpha"),
        &GraphTraverseOptions {
            direction: "out".into(),
            depth: 1,
            ..Default::default()
        },
    );
    assert_eq!(
        tr.starts.len(),
        1,
        "duplicate starts deduplicated by node identity"
    );
    assert_eq!(tr.unresolved_starts.len(), 1);
    assert!(tr.nodes.iter().any(|n| n.depth == 0));
}

#[test]
fn open_over_overlay_shadows_base_graph_and_refs() {
    let base_dir = tempfile::tempdir().unwrap();
    let upper_dir = tempfile::tempdir().unwrap();
    write_shard_files(
        &base_dir.path().join("shards"),
        &[
            FixtureFile::graph(
                "alpha",
                "src/lib.rs",
                Lang::Rust,
                "pub fn base_only() {}\npub fn target() -> u32 { 1 }\n",
            ),
            FixtureFile::graph(
                "alpha",
                "src/old_caller.rs",
                Lang::Rust,
                "use crate::lib::target;\npub fn old_caller() -> u32 { target() }\n",
            ),
        ],
    );
    write_shard_files(
        &upper_dir.path().join("shards"),
        &[FixtureFile::graph(
            "alpha",
            "src/old_caller.rs",
            Lang::Rust,
            "// overlay edit shifts lines\nuse crate::lib::target;\npub fn new_caller() -> u32 { target() }\n",
        )],
    );
    let base_engine = Engine::open(base_dir.path()).unwrap();
    let eng = Engine::open_over(
        &base_engine,
        &[upper_dir.path().join("shards")],
        Visibility::default(),
    )
    .unwrap();

    let tr = eng.graph_resolve(&GraphSelector::by_symbol("target"), Some("alpha"), 5);
    assert!(tr.resolved);
    let tid = tr.symbol.unwrap().id;
    let refs = eng.graph_references(
        &GraphSelector::by_id(&tid),
        Some("alpha"),
        &GraphReferenceOptions::default(),
    );
    assert_eq!(
        refs.total, 1,
        "shadowed base caller must not produce duplicate ref: {refs:#?}"
    );
    assert_eq!(refs.references[0].path, "src/old_caller.rs");
    assert_eq!(refs.references[0].line, 3, "overlay line position used");
    assert!(refs.references[0].enclosing.contains("new_caller"));
    assert!(refs.references[0]
        .enclosing_symbol
        .as_ref()
        .is_some_and(|s| s.graph_backed));

    // Stable symbol ID across overlay body edit when line/key unchanged.
    let before = base_engine
        .graph_resolve(&GraphSelector::by_symbol("target"), Some("alpha"), 5)
        .symbol
        .unwrap();
    assert_eq!(before.id, tid);

    // Overlay hiding a base file removes its symbols from graph view.
    let mut view = Visibility::default();
    view.hidden
        .insert(("alpha".to_string(), "src/lib.rs".to_string()));
    let eng2 = Engine::open_over(&base_engine, &[upper_dir.path().join("shards")], view).unwrap();
    let hidden_target = eng2.graph_resolve(&GraphSelector::by_symbol("target"), Some("alpha"), 5);
    assert!(!hidden_target.resolved);
}

#[test]
fn ab_multi_repo_oracle_alignment() {
    let lib_a = "pub mod engine;\npub mod types;\npub mod util;\n\npub use types::Foo;\n";
    let types = "pub struct Foo {\n    pub base: u32,\n}\n\npub struct Bar {\n    pub factor: u32,\n}\n\npub trait Runner {\n    fn execute(&self) -> u32;\n}\n\nimpl Foo {\n    pub fn new(base: u32) -> Self {\n        Foo { base }\n    }\n\n    pub fn run(&self, n: u32) -> u32 {\n        self.base + n\n    }\n}\n\nimpl Bar {\n    pub fn new(factor: u32) -> Self {\n        Bar { factor }\n    }\n\n    pub fn run(&self, n: u32) -> u32 {\n        self.factor * n\n    }\n}\n\nimpl Runner for Foo {\n    fn execute(&self) -> u32 {\n        self.run(1)\n    }\n}\n\nimpl Runner for Bar {\n    fn execute(&self) -> u32 {\n        self.run(2)\n    }\n}\n";
    let util = "pub fn level_two() -> u32 {\n    level_three()\n}\n\npub fn level_three() -> u32 {\n    shared_seed()\n}\n\npub fn shared_seed() -> u32 {\n    11\n}\n\npub fn parse_config(text: &str) -> u32 {\n    text.len() as u32\n}\n";
    let engine = "use crate::types::{Bar, Foo};\nuse crate::util::level_two;\n\npub fn level_one() -> u32 {\n    level_two() + 1\n}\n\npub fn calls_foo_run(f: &Foo) -> u32 {\n    f.run(3)\n}\n\npub fn calls_bar_run(b: &Bar) -> u32 {\n    b.run(4)\n}\n\npub fn calls_both_methods(f: &Foo, b: &Bar) -> u32 {\n    let x = f.run(1);\n    let y = b.run(2);\n    x + y\n}\n\npub fn local_chain_runner() -> u32 {\n    let f = Foo::new(5);\n    f.run(6)\n}\n\npub fn foo_chain_with_parse() -> u32 {\n    let f = Foo::new(7);\n    f.run(8) + crate::util::parse_config(\"abc\")\n}\n\npub fn alpha_cycle_a(n: u32) -> u32 {\n    if n == 0 { 0 } else { alpha_cycle_b(n - 1) }\n}\n\npub fn alpha_cycle_b(n: u32) -> u32 {\n    alpha_cycle_a(n)\n}\n";
    let client_b = "use alpha::engine::calls_foo_run;\nuse alpha::types::Foo as AliasedFoo;\nuse alpha::types::{Bar, Foo};\nuse alpha::util::level_three as aliased_level_three;\nuse alpha::util::parse_config;\n\npub fn cross_file_chain_entry(text: &str) -> u32 {\n    parse_config(text) + alpha::util::level_three()\n}\n\npub fn call_aliased_util() -> u32 {\n    aliased_level_three()\n}\n\npub fn call_aliased_foo_new() -> u32 {\n    let f: AliasedFoo = AliasedFoo::new(2);\n    f.run(7)\n}\n\npub fn remote_foo_caller(f: &Foo) -> u32 {\n    f.run(10)\n}\n\npub fn remote_bar_caller(b: &Bar) -> u32 {\n    b.run(20)\n}\n\npub fn beta_uses_foo_caller(f: &Foo) -> u32 {\n    calls_foo_run(f) + remote_foo_caller(f)\n}\n";
    let gamma_lib = "pub fn gamma_entry() -> u32 {\n    alpha::util::parse_config(\"gamma\")\n}\n";

    let line_of = |text: &str, needle: &str, from: usize| -> u32 {
        let sub = &text[from.min(text.len())..];
        let byte_off = from.min(text.len())
            + sub
                .find(needle)
                .unwrap_or_else(|| panic!("missing {needle}"));
        text[..byte_off].bytes().filter(|&b| b == b'\n').count() as u32 + 1
    };

    let files = vec![
        FixtureFile::graph("alpha", "src/lib.rs", Lang::Rust, lib_a),
        FixtureFile::graph("alpha", "src/types.rs", Lang::Rust, types),
        FixtureFile::graph("alpha", "src/util.rs", Lang::Rust, util),
        FixtureFile::graph("alpha", "src/engine.rs", Lang::Rust, engine),
        FixtureFile::graph("beta", "src/lib.rs", Lang::Rust, "pub mod client;\n"),
        FixtureFile::graph("beta", "src/client.rs", Lang::Rust, client_b),
        FixtureFile::graph("gamma", "src/lib.rs", Lang::Rust, gamma_lib),
    ];
    let (_d, eng) = engine_from_dir(Path::new(""), &files);

    let foo_run_line = line_of(types, "    pub fn run(&self, n: u32)", 0);
    let foo = eng.graph_resolve(
        &GraphSelector::by_symbol("run")
            .in_repo("alpha")
            .at_path("src/types.rs")
            .at_line(foo_run_line),
        None,
        20,
    );
    assert!(foo.resolved, "{foo:#?}");
    let foo_id = foo.symbol.as_ref().unwrap().id.clone();
    let foo_ref = foo.symbol.as_ref().unwrap().reference.clone();
    let bar = eng.graph_resolve(
        &GraphSelector::by_symbol("Bar::run").in_repo("alpha"),
        None,
        10,
    );
    let bar_id = bar.symbol.unwrap().id;

    // Default Foo refs: all foo_pos_same_repo present, no foo_decoys, fallback_used == false.
    let frefs = eng.graph_references(
        &GraphSelector::by_id(&foo_id),
        None,
        &GraphReferenceOptions {
            limit: 100,
            ..Default::default()
        },
    );
    assert!(
        !frefs.fallback_used
            && frefs
                .references
                .iter()
                .all(|r| r.resolved_by != "heuristic"),
        "{frefs:#?}"
    );
    for (ln, enclosing, snippet) in [
        (line_of(engine, "f.run(3)", 0), "calls_foo_run", "f.run(3)"),
        (
            line_of(engine, "f.run(1)", 0),
            "calls_both_methods",
            "f.run(1)",
        ),
        (line_of(types, "self.run(1)", 0), "execute", "self.run(1)"),
    ] {
        let m: Vec<_> = frefs
            .references
            .iter()
            .filter(|r| r.path == "src/types.rs" || r.path == "src/engine.rs")
            .filter(|r| r.line == ln && r.repo == "alpha")
            .collect();
        assert_eq!(
            m.len(),
            1,
            "missing Foo true caller {snippet} at {ln}: {frefs:#?}"
        );
        assert_eq!(m[0].ref_kind, "call");
        assert!(
            m[0].enclosing == enclosing || m[0].enclosing.ends_with(&format!("::{enclosing}")),
            "enclosing mismatch: {} != {enclosing}",
            m[0].enclosing
        );
    }
    for bad_ln in [
        line_of(engine, "b.run(4)", 0),
        line_of(engine, "b.run(2)", 0),
    ] {
        assert!(
            !frefs
                .references
                .iter()
                .any(|r| r.line == bad_ln && r.path == "src/engine.rs"),
            "Bar ref leaked: {bad_ln}"
        );
    }
    assert!(!frefs
        .references
        .iter()
        .any(|r| r.path == "src/types.rs" && r.line == line_of(types, "self.run(2)", 0)));
    assert!(!frefs
        .references
        .iter()
        .any(|r| r.path == "src/engine.rs" && r.line == line_of(types, "self.run(1)", 0)));

    // By ref consistency.
    let frefs2 = eng.graph_references(
        &GraphSelector::by_ref(&foo_ref),
        None,
        &GraphReferenceOptions {
            limit: 100,
            ..Default::default()
        },
    );
    let locs_a: BTreeSet<_> = frefs
        .references
        .iter()
        .map(|r| (&r.repo, &r.path, r.line))
        .collect();
    let locs_b: BTreeSet<_> = frefs2
        .references
        .iter()
        .map(|r| (&r.repo, &r.path, r.line))
        .collect();
    assert_eq!(locs_a, locs_b);

    // Bar refs precision.
    let brefs = eng.graph_references(
        &GraphSelector::by_id(&bar_id),
        None,
        &GraphReferenceOptions {
            limit: 100,
            ..Default::default()
        },
    );
    for ln in [
        line_of(engine, "b.run(4)", 0),
        line_of(engine, "b.run(2)", 0),
    ] {
        assert!(
            brefs
                .references
                .iter()
                .any(|r| r.line == ln && r.repo == "alpha"),
            "missing Bar caller {ln}: {brefs:#?}"
        );
    }
    assert!(!brefs
        .references
        .iter()
        .any(|r| r.line == line_of(engine, "f.run(3)", 0) && r.repo == "alpha"));

    // Cross-repo scope=all: Foo gets beta_foo and not beta_bar.
    let fx = eng.graph_references(
        &GraphSelector::by_id(&foo_id),
        None,
        &GraphReferenceOptions {
            scope: "all".into(),
            include_heuristic: false,
            limit: 100,
            ..Default::default()
        },
    );
    assert!(
        fx.references.iter().any(|r| r.repo == "beta"
            && r.path == "src/client.rs"
            && r.line == line_of(client_b, "f.run(10)", 0)),
        "beta_foo missing: {fx:#?}"
    );
    assert!(
        !fx.references
            .iter()
            .any(|r| r.repo == "beta" && r.line == line_of(client_b, "b.run(20)", 0)),
        "beta_bar leaked: {fx:#?}"
    );

    // level_three refs via scope=all: chain_l2_l3, beta_qual_l3, beta_alias_l3.
    let l3 = eng.graph_resolve(&GraphSelector::by_symbol("level_three"), None, 10);
    assert!(l3.resolved);
    let l3id = l3.symbol.unwrap().id;
    let l3refs = eng.graph_references(
        &GraphSelector::by_id(&l3id),
        None,
        &GraphReferenceOptions {
            scope: "all".into(),
            include_heuristic: false,
            limit: 100,
            ..Default::default()
        },
    );
    for (rpath, rrepo, ln, label) in [
        (
            "src/util.rs",
            "alpha",
            line_of(
                util,
                "level_three()",
                line_of(util, "pub fn level_two", 0) as usize,
            ),
            "chain_l2_l3",
        ),
        (
            "src/client.rs",
            "beta",
            line_of(client_b, "alpha::util::level_three()", 0),
            "beta_qual_l3",
        ),
        (
            "src/client.rs",
            "beta",
            line_of(
                client_b,
                "aliased_level_three()",
                line_of(client_b, "pub fn call_aliased_util", 0) as usize,
            ),
            "beta_alias_l3",
        ),
    ] {
        let m: Vec<_> = l3refs
            .references
            .iter()
            .filter(|r| r.repo == rrepo && r.path == rpath && r.line == ln)
            .collect();
        assert_eq!(m.len(), 1, "level_three missing {label}: {l3refs:#?}");
        if label == "beta_alias_l3" {
            assert!(m[0].resolved_by == "import" || m[0].resolved_by == "module");
            assert_eq!(m[0].ref_kind, "call");
        }
    }

    // parse_config refs via scope=all: parse_in_chain, beta_parse, gamma_parse.
    let pc = eng.graph_resolve(&GraphSelector::by_symbol("parse_config"), None, 10);
    let pcid = pc.symbol.unwrap().id;
    let pcrefs = eng.graph_references(
        &GraphSelector::by_id(&pcid),
        None,
        &GraphReferenceOptions {
            scope: "all".into(),
            include_heuristic: false,
            limit: 100,
            ..Default::default()
        },
    );
    for (rrepo, rpath, ln) in [
        (
            "alpha",
            "src/engine.rs",
            line_of(engine, "crate::util::parse_config(\"abc\")", 0),
        ),
        (
            "beta",
            "src/client.rs",
            line_of(
                client_b,
                "parse_config(text)",
                line_of(client_b, "pub fn cross_file_chain_entry", 0) as usize,
            ),
        ),
        (
            "gamma",
            "src/lib.rs",
            line_of(gamma_lib, "alpha::util::parse_config", 0),
        ),
    ] {
        assert!(
            pcrefs
                .references
                .iter()
                .any(|r| r.repo == rrepo && r.path == rpath && r.line == ln),
            "parse_config missing {rrepo} {ln}: {pcrefs:#?}"
        );
    }

    // Incoming callers traverse: no Bar callers, fallback_used=false, truncated=false.
    let tr = eng.graph_traverse(
        &[GraphSelector::by_id(&foo_id)],
        None,
        &GraphTraverseOptions {
            direction: "in".into(),
            edge_types: vec!["calls".into()],
            depth: 1,
            ..Default::default()
        },
    );
    assert!(!tr.fallback_used && !tr.truncated, "{tr:#?}");
    assert!(tr.nodes.iter().any(|n| n.name == "calls_foo_run"));
    assert!(tr.nodes.iter().any(|n| n.name == "calls_both_methods"));
    assert!(!tr.nodes.iter().any(|n| n.name == "calls_bar_run"));
    assert!(!tr.nodes.iter().any(|n| n.name == "remote_bar_caller"));

    // Chain depth bounds.
    let l1 = eng
        .graph_resolve(
            &GraphSelector::by_symbol("level_one").in_repo("alpha"),
            None,
            5,
        )
        .symbol
        .unwrap()
        .id;
    let c1 = eng.graph_traverse(
        &[GraphSelector::by_id(&l1)],
        None,
        &GraphTraverseOptions {
            direction: "out".into(),
            edge_types: vec!["calls".into()],
            depth: 1,
            ..Default::default()
        },
    );
    assert!(c1.nodes.iter().any(|n| n.name == "level_two"));
    assert!(!c1.nodes.iter().any(|n| n.name == "level_three"));
    let c3 = eng.graph_traverse(
        &[GraphSelector::by_id(&l1)],
        None,
        &GraphTraverseOptions {
            direction: "out".into(),
            edge_types: vec!["calls".into()],
            depth: 3,
            ..Default::default()
        },
    );
    assert!(
        c3.nodes
            .iter()
            .any(|n| n.name == "level_three" && n.depth == 2),
        "{c3:#?}"
    );

    // Cycles and budgets.
    let ca = eng
        .graph_resolve(&GraphSelector::by_symbol("alpha_cycle_a"), None, 5)
        .symbol
        .unwrap()
        .id;
    let cyc = eng.graph_traverse(
        &[GraphSelector::by_id(&ca)],
        None,
        &GraphTraverseOptions {
            direction: "out".into(),
            edge_types: vec!["calls".into()],
            depth: 20,
            ..Default::default()
        },
    );
    assert!(cyc.nodes.iter().any(|n| n.name == "alpha_cycle_b") && cyc.nodes.len() < 20);

    // max_edges=1 on multi-caller Foo::run must set truncated=true.
    let me1 = eng.graph_traverse(
        &[GraphSelector::by_id(&foo_id)],
        None,
        &GraphTraverseOptions {
            direction: "in".into(),
            edge_types: vec!["calls".into()],
            max_edges: 1,
            depth: 1,
            ..Default::default()
        },
    );
    assert!(me1.edges.len() <= 1 && me1.truncated, "{me1:#?}");

    // max_nodes=2 on chain l1 out depth 3 must set truncated=true and <=2 nodes.
    let mn2 = eng.graph_traverse(
        &[GraphSelector::by_id(&l1)],
        None,
        &GraphTraverseOptions {
            direction: "out".into(),
            edge_types: vec!["calls".into()],
            max_nodes: 2,
            depth: 3,
            ..Default::default()
        },
    );
    assert!(mn2.nodes.len() <= 2 && mn2.truncated, "{mn2:#?}");

    // Pagination limit=1 bounded.
    let p1 = eng.graph_traverse(
        &[GraphSelector::by_id(&foo_id)],
        None,
        &GraphTraverseOptions {
            direction: "in".into(),
            edge_types: vec!["calls".into()],
            limit: 1,
            offset: 0,
            depth: 1,
            ..Default::default()
        },
    );
    assert!(p1.nodes.len() <= 1 || p1.edges.len() <= 1);
}

// ---------------------------------------------------------------------------
// Independent validator regressions (findings 1, 2, 3, 4, 5, 8)
// ---------------------------------------------------------------------------

#[test]
fn finding1_line_selector_requires_range_containment() {
    let src = "pub struct Foo {}\npub struct Bar {}\n\nimpl Foo {\n    pub fn run(&self) -> u32 {\n        1\n    }\n}\n\nimpl Bar {\n    pub fn run(&self) -> u32 {\n        2\n    }\n}\n";
    let (_d, eng) = engine_from_dir(
        Path::new(""),
        &[FixtureFile::graph("alpha", "src/types.rs", Lang::Rust, src)],
    );

    let bar_line = eng.graph_resolve(
        &GraphSelector::by_symbol("run")
            .in_repo("alpha")
            .at_path("src/types.rs")
            .at_line(11),
        None,
        10,
    );
    assert!(bar_line.resolved && !bar_line.ambiguous, "{bar_line:#?}");
    assert_eq!(bar_line.symbol.as_ref().unwrap().qualified_name, "Bar::run");
    assert_eq!(bar_line.symbol.as_ref().unwrap().start_line, 11);

    // Line inside the body still resolves the enclosing definition.
    let body_line = eng.graph_resolve(
        &GraphSelector::by_symbol("run")
            .in_repo("alpha")
            .at_path("src/types.rs")
            .at_line(6),
        None,
        10,
    );
    assert!(body_line.resolved);
    assert_eq!(
        body_line.symbol.as_ref().unwrap().qualified_name,
        "Foo::run"
    );

    // Line after Foo::run's end but before Bar::run must NOT match Foo::run (old bug matched start<=line only).
    let gap = eng.graph_resolve(
        &GraphSelector::by_symbol("run")
            .in_repo("alpha")
            .at_path("src/types.rs")
            .at_line(9),
        None,
        10,
    );
    assert!(
        !gap.resolved && !gap.ambiguous && gap.symbol.is_none(),
        "{gap:#?}"
    );

    // Explicit id + non-containing line filter fails instead of ignoring range end.
    let foo_id = body_line.symbol.as_ref().unwrap().id.clone();
    let wrong_line = eng.graph_resolve(&GraphSelector::by_id(&foo_id).at_line(11), None, 10);
    assert!(!wrong_line.resolved, "{wrong_line:#?}");

    // Same range semantics on legacy docs.
    let (_d2, leg) = engine_from_dir(
        Path::new(""),
        &[FixtureFile::legacy(
            "alpha",
            "src/types.rs",
            Lang::Rust,
            src,
        )],
    );
    let lbar = leg.graph_resolve(
        &GraphSelector::by_symbol("run")
            .in_repo("alpha")
            .at_path("src/types.rs")
            .at_line(11),
        None,
        10,
    );
    assert!(
        lbar.resolved && lbar.symbol.as_ref().unwrap().qualified_name == "Bar::run",
        "{lbar:#?}"
    );
    let lgap = leg.graph_resolve(
        &GraphSelector::by_symbol("run")
            .in_repo("alpha")
            .at_path("src/types.rs")
            .at_line(9),
        None,
        10,
    );
    assert!(!lgap.resolved, "{lgap:#?}");
}

#[test]
fn finding2_id_index_is_lazy_reused_and_view_isolated() {
    let mut files = Vec::new();
    for i in 0..80 {
        let path: &'static str = Box::leak(format!("src/m{i:03}.rs").into_boxed_str());
        let src: String = (0..5)
            .map(|j| format!("pub fn fn_{i}_{j}(x: u32) -> u32 {{ x + {} }}\n", i * 5 + j))
            .collect();
        // Leak a handful of small test strings (test-only, bounded ~400 files).
        files.push(FixtureFile::graph(
            "alpha",
            path,
            Lang::Rust,
            Box::leak(src.into_boxed_str()),
        ));
    }
    let _ = files.len();
    let dir = tempfile::tempdir().unwrap();
    let shards = dir.path().join("shards");
    write_shard_files(&shards, &files);
    // Add beta file separately for ACL test.
    write_shard_files(
        &shards,
        &[FixtureFile::graph(
            "beta",
            "src/secret.rs",
            Lang::Rust,
            "pub fn beta_secret_fn() {}\n",
        )],
    );

    let eng = Engine::open(dir.path()).unwrap();
    assert!(eng.graph_id_index.get().is_none(), "index must be lazy");
    let by_name = eng.graph_resolve(
        &GraphSelector::by_symbol("fn_3_2").in_repo("alpha"),
        None,
        5,
    );
    assert!(by_name.resolved);
    assert!(
        eng.graph_id_index.get().is_none(),
        "name lookup must not build ID index"
    );

    let id = by_name.symbol.as_ref().unwrap().id.clone();
    let t0 = Instant::now();
    let first = eng.graph_resolve(&GraphSelector::by_id(&id), None, 10);
    let first_ms = t0.elapsed().as_secs_f64() * 1000.0;
    assert!(first.resolved && first.symbol.as_ref().unwrap().id == id);
    assert!(
        eng.graph_id_index.get().is_none(),
        "graph ID resolved via persisted postings without building full ID index"
    );

    // Module IDs are not in SYMBOL_ID postings: they trigger the lazy fallback
    // reverse index, which is then reused across calls.
    let module_id = module_node_id("alpha", "src/m000.rs");
    let m_first = eng.graph_resolve(&GraphSelector::by_id(&module_id), None, 10);
    assert!(m_first.resolved);
    assert!(eng.graph_id_index.get().is_some());
    let map_ptr = eng.graph_id_index.get().unwrap() as *const _;
    let m_second = eng.graph_resolve(&GraphSelector::by_id(&module_id), None, 10);
    assert!(m_second.resolved);
    assert_eq!(
        eng.graph_id_index.get().unwrap() as *const _,
        map_ptr,
        "ID index reused across calls"
    );

    let second = eng.graph_resolve(&GraphSelector::by_id(&id), None, 10);
    assert!(
        second.resolved
            && second.symbol.as_ref().unwrap().path == first.symbol.as_ref().unwrap().path
    );

    // `read_span` and `find_references` by ID work using the index.
    let sn = second.symbol.unwrap();
    let (text, _) = eng
        .read_span(&sn.repo, &sn.path, sn.start_line, sn.end_line)
        .unwrap();
    assert!(text.contains("fn fn_3_2"), "{text}");
    let frefs = eng.graph_references(
        &GraphSelector::by_id(&id),
        None,
        &GraphReferenceOptions::default(),
    );
    assert!(frefs.resolved && frefs.symbol.as_ref().unwrap().id.as_str() == id);

    // View isolation: an `open_over` ACL view must not share or leak base index entries.
    let beta_res = eng.graph_resolve(&GraphSelector::by_symbol("beta_secret_fn"), Some("beta"), 5);
    let beta_id = beta_res.symbol.as_ref().unwrap().id.clone();
    assert!(
        eng.graph_resolve(&GraphSelector::by_id(&beta_id), None, 5)
            .resolved
    );

    let upper = tempfile::tempdir().unwrap();
    write_shard_files(
        &upper.path().join("shards"),
        &[FixtureFile::graph(
            "alpha",
            "src/m000.rs",
            Lang::Rust,
            "pub fn replacement_fn() -> u32 { 99 }\n",
        )],
    );
    let over = Engine::open_over(
        &eng,
        &[upper.path().join("shards")],
        Visibility {
            hidden: HashSet::new(),
            allow: Some(std::sync::Arc::new(|r: &str| r != "beta")),
        },
    )
    .unwrap();
    assert!(over.graph_id_index.get().is_none());
    assert!(
        !over
            .graph_resolve(&GraphSelector::by_id(&beta_id), None, 5)
            .resolved,
        "ACL hides beta id on overlay engine"
    );
    // m000.rs in base had fn_0_* nodes; overlay replaced m000.rs with replacement_fn -> old IDs must not resolve.
    let old_m0_id = eng
        .graph_resolve(
            &GraphSelector::by_symbol("fn_0_0").in_repo("alpha"),
            None,
            5,
        )
        .symbol
        .unwrap()
        .id;
    assert!(
        eng.graph_resolve(&GraphSelector::by_id(&old_m0_id), None, 5)
            .resolved
    );
    assert!(
        !over
            .graph_resolve(&GraphSelector::by_id(&old_m0_id), None, 5)
            .resolved,
        "overlay shadowed old node ID must not resolve"
    );
    let new_rep = over.graph_resolve(
        &GraphSelector::by_symbol("replacement_fn"),
        Some("alpha"),
        5,
    );
    assert!(new_rep.resolved);
    assert_eq!(new_rep.symbol.as_ref().unwrap().start_line, 1);

    let _ = first_ms;
}

#[test]
fn finding3_legacy_and_graph_ids_identical_across_backfill_with_overloads() {
    let rust_src = "pub trait Runner { fn execute(&self) -> u32; }\npub struct Foo;\nimpl Foo {\n    pub fn run(&self, n: u32) -> u32 {\n        n + 1\n    }\n    pub fn multi(\n        &self,\n        a: u32,\n        b: u32,\n    ) -> u32 {\n        a + b\n    }\n}\nimpl Runner for Foo {\n    fn execute(&self) -> u32 {\n        self.run(1)\n    }\n}\npub fn level_two() -> u32 {\n    2\n}\n";
    let py_src = "def run(a):\n    return a\n\ndef run(a, b):\n    return a + b\n";

    let legacy_files = vec![
        FixtureFile::legacy("alpha", "src/lib.rs", Lang::Rust, rust_src),
        FixtureFile::legacy("alpha", "src/ov.py", Lang::Python, py_src),
    ];
    let graph_files = vec![
        FixtureFile::graph("alpha", "src/lib.rs", Lang::Rust, rust_src),
        FixtureFile::graph("alpha", "src/ov.py", Lang::Python, py_src),
    ];
    let (_ld, leg_eng) = engine_from_dir(Path::new(""), &legacy_files);
    let (_gd, graph_eng) = engine_from_dir(Path::new(""), &graph_files);

    // Legacy receiver-excluding param counts and full multiline signatures.
    for (name, expected_pc) in [
        ("Foo::run", 1u32),
        ("Foo::multi", 2u32),
        ("Foo::execute", 0u32),
    ] {
        let l = leg_eng.graph_resolve(&GraphSelector::by_symbol(name).in_repo("alpha"), None, 5);
        assert!(l.resolved, "legacy {name} resolve failed: {l:#?}");
        let sn = l.symbol.unwrap();
        assert_eq!(
            sn.param_count, expected_pc,
            "legacy {name} param_count: {}",
            sn.param_count
        );
        assert!(!sn.graph_backed);

        // Old legacy handle resolves on graph-backed engine after backfill.
        let back_by_id = graph_eng.graph_resolve(&GraphSelector::by_id(&sn.id), None, 5);
        assert!(
            back_by_id.resolved,
            "legacy id for {name} failed after backfill: {back_by_id:#?}"
        );
        let after = back_by_id.symbol.as_ref().unwrap();
        assert_eq!(after.id, sn.id);
        assert_eq!(after.qualified_name, sn.qualified_name);
        assert_eq!(after.path, sn.path);
        assert!(after.graph_backed);
    }

    // Python same-name overloads with different param counts: ordinals separate IDs and survive backfill.
    let l_over = leg_eng.graph_resolve(
        &GraphSelector::by_symbol("run")
            .in_repo("alpha")
            .at_path("src/ov.py"),
        None,
        10,
    );
    assert!(l_over.ambiguous && l_over.total == 2, "{l_over:#?}");
    let g_over = graph_eng.graph_resolve(
        &GraphSelector::by_symbol("run")
            .in_repo("alpha")
            .at_path("src/ov.py"),
        None,
        10,
    );
    assert!(g_over.ambiguous && g_over.total == 2);

    let lid_to_line: std::collections::BTreeMap<String, u32> = l_over
        .candidates
        .iter()
        .map(|c| (c.id.clone(), c.start_line))
        .collect();
    let gid_to_line: std::collections::BTreeMap<String, u32> = g_over
        .candidates
        .iter()
        .map(|c| (c.id.clone(), c.start_line))
        .collect();
    assert_eq!(
        lid_to_line.len(),
        2,
        "overload ordinals must produce distinct IDs"
    );
    assert_eq!(
        lid_to_line, gid_to_line,
        "overload IDs must match legacy and graph identically"
    );

    // Reverse direction: graph ID resolves on legacy engine too.
    for (id, line) in &lid_to_line {
        let on_leg = leg_eng.graph_resolve(&GraphSelector::by_id(id), None, 5);
        assert!(on_leg.resolved && on_leg.symbol.as_ref().unwrap().start_line == *line);
    }
}

#[test]
fn finding4_module_handles_resolve_and_work_in_all_followups() {
    let files = vec![
        FixtureFile::graph(
            "alpha",
            "src/a.rs",
            Lang::Rust,
            "use crate::b::target;\npub fn caller() -> u32 {\n    target()\n}\n",
        ),
        FixtureFile::graph(
            "alpha",
            "src/b.rs",
            Lang::Rust,
            "pub fn target() -> u32 {\n    7\n}\npub fn helper() -> u32 {\n    8\n}\n",
        ),
    ];
    let (_d, eng) = engine_from_dir(Path::new(""), &files);

    let tr = eng.graph_traverse(
        &[GraphSelector::by_symbol("caller")],
        Some("alpha"),
        &GraphTraverseOptions {
            direction: "out".into(),
            edge_types: vec!["imports".into()],
            depth: 1,
            ..Default::default()
        },
    );
    let mod_node = tr
        .nodes
        .iter()
        .find(|n| n.kind == "module" && n.path == "src/b.rs")
        .expect("imports traversal emits target module node");
    let mid = mod_node.id.clone();
    let mref = mod_node.reference.clone();
    assert!(mid.starts_with('m'), "{mid}");

    let by_id = eng.graph_resolve(&GraphSelector::by_id(&mid), None, 10);
    assert!(by_id.resolved && !by_id.ambiguous, "{by_id:#?}");
    let msym = by_id.symbol.as_ref().unwrap();
    assert_eq!(msym.id, mid);
    assert_eq!(msym.kind, "module");
    assert_eq!(msym.path, "src/b.rs");
    assert_eq!(msym.start_line, 1);
    assert!(msym.end_line >= 5);

    let by_ref = eng.graph_resolve(&GraphSelector::by_ref(&mref), None, 10);
    assert!(by_ref.resolved, "{by_ref:#?}");
    assert_eq!(by_ref.symbol.as_ref().unwrap().id, mid);

    // Back-compat `repo:path:1-end` module ref also resolves to the module node.
    let range_ref = format!("alpha:src/b.rs:1-{}", msym.end_line);
    let by_old_ref = eng.graph_resolve(&GraphSelector::by_ref(&range_ref), None, 10);
    assert!(
        by_old_ref.resolved && by_old_ref.symbol.as_ref().unwrap().id == mid,
        "{by_old_ref:#?}"
    );

    // MCP read_span handle path uses start_line/end_line from graph_resolve.
    let (span_text, last_line) = eng
        .read_span(&msym.repo, &msym.path, msym.start_line, msym.end_line)
        .unwrap();
    assert!(span_text.contains("pub fn target"), "{span_text}");
    assert_eq!(last_line, msym.end_line);

    // find_references on module handle returns incoming module imports.
    let mrefs = eng.graph_references(
        &GraphSelector::by_id(&mid),
        Some("alpha"),
        &GraphReferenceOptions::default(),
    );
    assert!(mrefs.resolved, "{mrefs:#?}");
    assert!(
        mrefs.references.iter().any(|r| r.repo == "alpha"
            && r.path == "src/a.rs"
            && r.ref_kind == "import"
            && r.resolved_by == "import"),
        "{mrefs:#?}"
    );

    // Module handle works as a traversal start.
    let mtr = eng.graph_traverse(
        &[GraphSelector::by_id(&mid)],
        Some("alpha"),
        &GraphTraverseOptions {
            direction: "out".into(),
            edge_types: vec!["containment".into()],
            depth: 1,
            ..Default::default()
        },
    );
    assert_eq!(mtr.unresolved_starts.len(), 0, "{mtr:#?}");
    assert_eq!(mtr.starts.len(), 1);
    assert_eq!(mtr.starts[0].id, mid);
    assert!(
        mtr.nodes.iter().any(|n| n.name == "target" && n.depth == 1),
        "{mtr:#?}"
    );
}

#[test]
fn finding5_scope_current_and_all_mixed_legacy_never_leak_cross_repo() {
    let files = vec![
        FixtureFile::graph(
            "alpha",
            "src/types.rs",
            Lang::Rust,
            "pub struct Foo;\nimpl Foo {\n    pub fn run(&self) -> u32 { 1 }\n}\n",
        ),
        FixtureFile::graph(
            "alpha",
            "src/graph_caller.rs",
            Lang::Rust,
            "use crate::types::Foo;\npub fn graph_caller(f: Foo) -> u32 {\n    f.run()\n}\n",
        ),
        FixtureFile::legacy(
            "alpha",
            "src/legacy_same.rs",
            Lang::Rust,
            "pub fn alpha_legacy_caller() -> u32 {\n    run()\n}\n",
        ),
        FixtureFile::legacy(
            "beta",
            "src/lib.rs",
            Lang::Rust,
            "pub struct Bar;\npub fn call_bar(b: &Bar) -> u32 {\n    b.run(5)\n}\n",
        ),
        FixtureFile::legacy(
            "beta",
            "src/explicit.rs",
            Lang::Rust,
            "pub fn cross_explicit(f: Foo) -> u32 {\n    Foo::run(f)\n}\n",
        ),
    ];
    let (_d, eng) = engine_from_dir(Path::new(""), &files);

    let foo = eng.graph_resolve(
        &GraphSelector::by_symbol("Foo::run").in_repo("alpha"),
        None,
        5,
    );
    assert!(foo.resolved);
    let fid = foo.symbol.unwrap().id;

    // Default repo scope: graph ref + same-repo legacy ref, fallback_used=true, zero beta files.
    let r_repo = eng.graph_references(
        &GraphSelector::by_id(&fid),
        None,
        &GraphReferenceOptions::default(),
    );
    assert!(r_repo.resolved);
    assert!(r_repo
        .references
        .iter()
        .any(|r| r.path == "src/graph_caller.rs" && r.resolved_by != "legacy"));
    assert!(r_repo
        .references
        .iter()
        .any(|r| r.path == "src/legacy_same.rs" && r.resolved_by == "legacy"));
    assert!(r_repo.references.iter().all(|r| r.repo == "alpha"));
    assert!(r_repo.fallback_used && r_repo.legacy_candidate_files >= 1);

    // scope=current with session repo = beta (legacy): cross-repo unqualified `b.run(5)` must NOT leak.
    let r_cur_beta = eng.graph_references(
        &GraphSelector::by_id(&fid),
        Some("beta"),
        &GraphReferenceOptions {
            scope: "current".into(),
            ..Default::default()
        },
    );
    assert!(
        r_cur_beta.references.iter().all(|r| r.repo == "beta"),
        "{r_cur_beta:#?}"
    );
    assert!(
        !r_cur_beta
            .references
            .iter()
            .any(|r| r.path == "src/lib.rs" && r.line == 3),
        "cross-repo legacy b.run(5) leaked under scope=current: {r_cur_beta:#?}"
    );
    assert!(
        r_cur_beta
            .references
            .iter()
            .any(|r| r.path == "src/explicit.rs"),
        "explicit qualified Foo::run still allowed: {r_cur_beta:#?}"
    );

    // scope=current with current=None falls back to target repo alpha -> beta never appears.
    let r_cur_none = eng.graph_references(
        &GraphSelector::by_id(&fid),
        None,
        &GraphReferenceOptions {
            scope: "current".into(),
            ..Default::default()
        },
    );
    assert!(r_cur_none.references.iter().all(|r| r.repo == "alpha"));

    // scope=all also excludes unqualified cross-repo legacy but keeps explicit qualified.
    let r_all = eng.graph_references(
        &GraphSelector::by_id(&fid),
        Some("beta"),
        &GraphReferenceOptions {
            scope: "all".into(),
            include_heuristic: false,
            ..Default::default()
        },
    );
    assert!(
        !r_all
            .references
            .iter()
            .any(|r| r.path == "src/lib.rs" && r.line == 3),
        "{r_all:#?}"
    );
    assert!(r_all.references.iter().any(|r| r.path == "src/explicit.rs"));
    assert!(r_all
        .references
        .iter()
        .any(|r| r.path == "src/graph_caller.rs"));
    assert!(r_all
        .references
        .iter()
        .all(|r| r.resolved_by != "heuristic"));
}

#[test]
fn finding8_module_cache_caches_records_and_handles_fanout() {
    // Many files importing the same module; repeated module resolution within
    // one query context reuses cached Vec<IndexedPath> records directly.
    let mut files = vec![FixtureFile::graph(
        "alpha",
        "src/shared_mod.rs",
        Lang::Rust,
        "pub fn target_fn() -> u32 { 1 }\n",
    )];
    for i in 0..120 {
        let p: &'static str = Box::leak(format!("src/caller_{i:03}.rs").into_boxed_str());
        let s =
            format!("use crate::shared_mod::target_fn;\npub fn c{i}() -> u32 {{ target_fn() }}\n");
        files.push(FixtureFile::graph(
            "alpha",
            p,
            Lang::Rust,
            Box::leak(s.into_boxed_str()),
        ));
    }
    let (_d, eng) = engine_from_dir(Path::new(""), &files);

    {
        let mut ctx = GraphCtx::new(&eng);
        let first = ctx.module_docs_cached(
            "alpha",
            "src/caller_000.rs",
            Lang::Rust,
            "crate::shared_mod",
            "target_fn",
            false,
        );
        assert_eq!(first.len(), 1);
        let second = ctx.module_docs_cached(
            "alpha",
            "src/caller_000.rs",
            Lang::Rust,
            "crate::shared_mod",
            "target_fn",
            false,
        );
        assert_eq!(
            first, second,
            "module cache hit returns identical cached IndexedPath records"
        );
        assert_eq!(ctx.module_cache.len(), 1);
    }

    // Large fanout reference query resolves all graph callers without false truncation.
    let t = eng.graph_resolve(&GraphSelector::by_symbol("target_fn"), Some("alpha"), 5);
    assert!(t.resolved);
    let tid = t.symbol.unwrap().id;
    let refs = eng.graph_references(
        &GraphSelector::by_id(&tid),
        Some("alpha"),
        &GraphReferenceOptions {
            limit: 200,
            ..Default::default()
        },
    );
    assert_eq!(
        refs.total, 120,
        "all 120 cross-file callers found: got {}",
        refs.total
    );
    assert_eq!(refs.references.len(), 120);
    assert!(
        !refs.truncated,
        "must not hit candidate budget on importer aliases"
    );
    assert!(!refs.fallback_used);
}

fn strip_took(mut r: GraphReferenceResult) -> GraphReferenceResult {
    r.took_ms = 0;
    r
}

#[test]
fn graph_view_caches_reused_across_repeats_and_pages() {
    let mut files = vec![FixtureFile::graph(
        "alpha",
        "src/target.rs",
        Lang::Rust,
        "pub fn shared_target(x: u32) -> u32 { x }\n",
    )];
    for i in 0..30 {
        let p: &'static str = Box::leak(format!("src/sub/caller_{i:02}.rs").into_boxed_str());
        let s = format!(
            "use crate::target::shared_target;\npub fn call_{i}(x: u32) -> u32 {{ shared_target(x) }}\n"
        );
        files.push(FixtureFile::graph(
            "alpha",
            p,
            Lang::Rust,
            Box::leak(s.into_boxed_str()),
        ));
    }
    let (_d, eng) = engine_from_dir(Path::new(""), &files);
    assert!(eng.graph_caches.path_index.get().is_none());

    let tid = eng
        .graph_resolve(&GraphSelector::by_symbol("shared_target").in_repo("alpha"), None, 5)
        .symbol
        .unwrap()
        .id;
    let sel = GraphSelector::by_id(&tid);
    let opts = GraphReferenceOptions {
        limit: 4,
        offset: 0,
        ..Default::default()
    };
    let r1 = eng.graph_references(&sel, None, &opts);
    assert_eq!(r1.total, 30);

    let caches = &eng.graph_caches;
    let pi_ptr = Arc::as_ptr(caches.path_index.get().expect("module map built"));
    assert!(caches.docs.lock().unwrap().len() > 0);
    assert!(caches.modules.lock().unwrap().len() > 0);
    let refs_len_after_first = caches.refs.lock().unwrap().len();
    assert!(refs_len_after_first > 0);
    assert_eq!(caches.incoming.lock().unwrap().new.len(), 1);
    let summary_ptr = caches.incoming.lock().unwrap().new.values().next().map(|s| Arc::as_ptr(s));

    let r2 = eng.graph_references(&sel, None, &opts);
    assert_eq!(strip_took(r1.clone()), strip_took(r2));
    assert_eq!(
        Arc::as_ptr(caches.path_index.get().unwrap()),
        pi_ptr,
        "module map reused across calls"
    );
    assert_eq!(
        caches.incoming.lock().unwrap().new.values().next().map(|s| Arc::as_ptr(s)),
        summary_ptr,
        "repeat call reuses cached incoming summary without rescanning"
    );

    let page2 = eng.graph_references(
        &sel,
        None,
        &GraphReferenceOptions {
            limit: 4,
            offset: 4,
            ..opts.clone()
        },
    );
    let full = eng.graph_references(
        &sel,
        None,
        &GraphReferenceOptions {
            limit: 100,
            ..opts.clone()
        },
    );
    assert_eq!(page2.references, full.references[4..8].to_vec());
    assert_eq!(caches.incoming.lock().unwrap().new.len(), 1);
    assert_eq!(
        caches.incoming.lock().unwrap().new.values().next().map(|s| Arc::as_ptr(s)),
        summary_ptr,
        "different offset/limit shares the same cached incoming hits"
    );
    assert_eq!(
        caches.refs.lock().unwrap().len(),
        refs_len_after_first,
        "paginated repeat resolves no new references"
    );
    assert_ne!(page2.references, r1.references);
}

#[test]
fn gen_cache_stays_within_two_generation_bound() {
    let mut c: GenCache<u32, u32, 2> = GenCache::default();
    for i in 0..50u32 {
        c.put(i, i * 10);
        assert!(c.new.len() + c.old.len() <= 4);
        if i % 2 == 0 {
            c.get(&(i.saturating_sub(1)));
            assert!(c.new.len() + c.old.len() <= 4);
        }
    }
}

#[test]
fn graph_references_pagination_matches_cold_pages() {
    let mut files = vec![FixtureFile::graph(
        "alpha",
        "src/target.rs",
        Lang::Rust,
        "pub fn page_target(x: u32) -> u32 { x }\n",
    )];
    for i in 0..37 {
        let p: &'static str = Box::leak(format!("src/caller_{i:03}.rs").into_boxed_str());
        let s = format!(
            "use crate::target::page_target;\npub fn caller_{i}(x: u32) -> u32 {{ page_target(x) + {i} }}\n"
        );
        files.push(FixtureFile::graph(
            "alpha",
            p,
            Lang::Rust,
            Box::leak(s.into_boxed_str()),
        ));
    }
    for i in 0..3 {
        let p: &'static str = Box::leak(format!("src/legacy_{i}.rs").into_boxed_str());
        let s = format!(
            "use crate::target::page_target;\npub fn legacy_caller_{i}(x: u32) -> u32 {{ page_target(x) }}\n"
        );
        files.push(FixtureFile::legacy(
            "alpha",
            p,
            Lang::Rust,
            Box::leak(s.into_boxed_str()),
        ));
    }
    let (dir, eng) = engine_from_dir(Path::new(""), &files);
    let tid = eng
        .graph_resolve(&GraphSelector::by_symbol("page_target").in_repo("alpha"), None, 5)
        .symbol
        .unwrap()
        .id;
    let sel = GraphSelector::by_id(&tid);

    for opts in [
        GraphReferenceOptions {
            ref_kinds: vec!["import".into()],
            ..Default::default()
        },
        GraphReferenceOptions::default(),
    ] {
        let full_cold = Engine::open(dir.path())
            .unwrap()
            .graph_references(&sel, Some("alpha"), &opts);
        assert!(full_cold.total >= 37);
        let mut all_opts = opts.clone();
        all_opts.offset = 0;
        all_opts.limit = 10_000;
        let all_refs = Engine::open(dir.path())
            .unwrap()
            .graph_references(&sel, Some("alpha"), &all_opts)
            .references;
        assert_eq!(all_refs.len(), full_cold.total);

        // Warm pages out of order on one cached engine.
        let warm = Engine::open(dir.path()).unwrap();
        let page_specs = [
            (20, 5),
            (0, 1),
            (7, 7),
            (0, 0),
            (5, 0),
            (full_cold.total.saturating_sub(2), 10),
            (full_cold.total, 5),
            (full_cold.total + 50, 5),
        ];
        for (offset, limit) in page_specs {
            let mut o = opts.clone();
            o.offset = offset;
            o.limit = limit;
            let cold = Engine::open(dir.path())
                .unwrap()
                .graph_references(&sel, Some("alpha"), &o);
            let warm_res = warm.graph_references(&sel, Some("alpha"), &o);
            assert_eq!(
                strip_took(warm_res.clone()),
                strip_took(cold.clone()),
                "warm page ({offset},{limit}) diverged from cold page"
            );
            let start = offset.min(all_refs.len());
            let end = (start + limit).min(all_refs.len());
            let expected_refs = if limit == 0 {
                Vec::new()
            } else {
                all_refs[start..end].to_vec()
            };
            assert_eq!(warm_res.references, expected_refs, "page refs ({offset},{limit})");
            assert_eq!(warm_res.total, all_refs.len());
            assert_eq!(warm_res.returned, expected_refs.len());
            let exp_more = limit > 0 && start + expected_refs.len() < all_refs.len();
            assert_eq!(warm_res.has_more, exp_more);
            assert_eq!(
                warm_res.next_offset,
                if exp_more {
                    Some(start + expected_refs.len())
                } else {
                    None
                }
            );
        }
        // Offset/limit itself must not be part of the incoming-hit cache key:
        // every page above reused one summary entry per kind filter.
        assert!(warm.graph_caches.incoming.lock().unwrap().new.len() <= 2);
        let _ = full_cold;
    }
}

#[test]
fn graph_view_caches_isolated_across_acl_overlay_and_reload() {
    let base_files = vec![
        FixtureFile::graph("alpha", "src/lib.rs", Lang::Rust, "pub fn target() -> u32 { 1 }\n"),
        FixtureFile::graph(
            "alpha",
            "src/caller.rs",
            Lang::Rust,
            "use crate::lib::target;\npub fn base_caller() -> u32 { target() }\n",
        ),
        FixtureFile::graph(
            "beta",
            "src/lib.rs",
            Lang::Rust,
            "pub fn target() -> u32 { 2 }\n",
        ),
        FixtureFile::graph(
            "beta",
            "src/caller.rs",
            Lang::Rust,
            "use alpha::lib::target as alpha_target;\nuse crate::lib::target;\npub fn beta_caller() -> u32 { target() + alpha_target() }\n",
        ),
    ];
    let (dir, eng) = engine_from_dir(Path::new(""), &base_files);
    let tid = eng
        .graph_resolve(&GraphSelector::by_symbol("target").in_repo("alpha"), None, 5)
        .symbol
        .unwrap()
        .id;
    let sel = GraphSelector::by_id(&tid);
    let all_opts = GraphReferenceOptions {
        scope: "all".to_string(),
        limit: 100,
        ..Default::default()
    };
    let base_before = eng.graph_references(&sel, Some("alpha"), &all_opts);
    assert!(base_before.references.iter().any(|r| r.repo == "alpha" && r.line == 2));

    let upper = tempfile::tempdir().unwrap();
    write_shard_files(
        &upper.path().join("shards"),
        &[FixtureFile::graph(
            "alpha",
            "src/caller.rs",
            Lang::Rust,
            "// overlay shift 1\n// overlay shift 2\nuse crate::lib::target;\npub fn overlay_caller() -> u32 { target() }\n",
        )],
    );
    let over = Engine::open_over(
        &eng,
        &[upper.path().join("shards")],
        Visibility {
            hidden: HashSet::new(),
            allow: Some(std::sync::Arc::new(|r: &str| r == "alpha")),
        },
    )
    .unwrap();
    {
        let oc = &over.graph_caches;
        assert!(oc.path_index.get().is_none(), "overlay starts with no module map");
        assert_eq!(oc.docs.lock().unwrap().len(), 0, "overlay does not inherit base docs");
        assert_eq!(oc.incoming.lock().unwrap().new.len(), 0, "overlay does not inherit incoming hits");
        assert_eq!(oc.modules.lock().unwrap().len(), 0);
    }

    let over_res = over.graph_references(&sel, Some("alpha"), &all_opts);
    assert!(over_res.references.iter().all(|r| r.repo == "alpha"), "ACL hides beta: {over_res:#?}");
    let over_alpha_hit = over_res
        .references
        .iter()
        .find(|r| r.path == "src/caller.rs")
        .expect("overlay caller hit");
    assert_eq!(over_alpha_hit.line, 4, "overlay line shift respected, not cached base hit");
    assert!(over_alpha_hit.snippet.contains("target()"));
    assert_eq!(over_alpha_hit.enclosing, "overlay_caller");

    // Base engine caches were not polluted by the restricted overlay view.
    let base_after = eng.graph_references(&sel, Some("alpha"), &all_opts);
    assert_eq!(strip_took(base_before.clone()), strip_took(base_after.clone()));

    // Fresh reload over updated shards must not inherit graph view caches via inherit_caches.
    write_shard_files(
        &dir.path().join("shards"),
        &[FixtureFile::graph(
            "alpha",
            "src/extra.rs",
            Lang::Rust,
            "use crate::lib::target;\npub fn extra_caller() -> u32 { target() }\n",
        )],
    );
    let reloaded = Engine::open(dir.path()).unwrap();
    reloaded.inherit_caches(&eng);
    assert!(reloaded.graph_caches.path_index.get().is_none());
    assert_eq!(reloaded.graph_caches.docs.lock().unwrap().len(), 0);
    assert_eq!(reloaded.graph_caches.incoming.lock().unwrap().new.len(), 0);
    let after_reload = reloaded.graph_references(&sel, Some("alpha"), &all_opts);
    assert!(after_reload.references.iter().any(|r| r.path == "src/extra.rs"));
    assert!(!base_after.references.iter().any(|r| r.path == "src/extra.rs"));
}

fn brute_module_docs(
    pi: &PathIndex,
    repo: &str,
    importer_path: &str,
    lang: Lang,
    spec: &str,
    imported_name: &str,
    allow_cross: bool,
) -> Vec<IndexedPath> {
    fn mm(rel: &str, stem: &str, lang: Lang, cross: bool) -> u8 {
        let alias = strip_mod_alias(stem, lang);
        if !rel.is_empty() && stem == rel {
            1
        } else if !rel.is_empty() && alias == rel {
            2
        } else if (rel.contains('/') || !cross)
            && (stem.ends_with(&format!("/{rel}")) || alias.ends_with(&format!("/{rel}")))
        {
            3
        } else {
            0
        }
    }
    let s = clean_spec(spec);
    let root_probe = s.trim_start_matches(['.', ':', '/', ' ']);
    let (root, _) = split_root_and_rest(root_probe, &[':', '.', '/']);
    let explicit_local = s.starts_with('.')
        || s.starts_with("crate::")
        || s.starts_with("self::")
        || s.starts_with("super::");
    if !explicit_local && is_external_root(root) {
        return Vec::new();
    }
    let mut rels = rel_candidates(lang, importer_path, &s, imported_name);
    let candidates: Vec<&IndexedPath> = pi.all.iter().filter(|p| p.repo == repo).collect();
    if lang == Lang::Rust {
        let (first, rest) = s.split_once("::").unwrap_or((s.as_str(), ""));
        if !matches!(first, "crate" | "self" | "super") && !first.is_empty() && !rest.is_empty() {
            let cross_rels = rel_candidates(lang, importer_path, &format!("crate::{rest}"), "");
            if allow_cross && first != repo {
                let other_cands: Vec<&IndexedPath> =
                    pi.all.iter().filter(|p| p.repo == first).collect();
                let mut extra_scored: Vec<(u8, usize, &IndexedPath)> = Vec::new();
                for (ri, rel) in cross_rels.iter().enumerate() {
                    for p in &other_cands {
                        let t = mm(rel, &p.stem, lang, false);
                        if t > 0 {
                            extra_scored.push((t, ri, p));
                        }
                    }
                }
                if !extra_scored.is_empty() {
                    let best_tier = extra_scored.iter().map(|x| x.0).min().unwrap_or(9);
                    let best_rel = extra_scored
                        .iter()
                        .filter(|x| x.0 == best_tier)
                        .map(|x| x.1)
                        .min()
                        .unwrap_or(0);
                    let mut chosen_cross: Vec<IndexedPath> = extra_scored
                        .into_iter()
                        .filter(|x| x.0 == best_tier && x.1 == best_rel)
                        .map(|x| x.2.clone())
                        .collect();
                    chosen_cross.sort_by(|a, b| a.path.cmp(&b.path));
                    chosen_cross.dedup_by(|a, b| a.path == b.path);
                    return chosen_cross;
                }
            }
            for r in &cross_rels {
                let r1 = r.strip_prefix("src/").unwrap_or(r);
                rels.push(format!("crates/{first}/src/{r1}"));
                rels.push(format!("{first}/src/{r1}"));
            }
        }
    }
    let mut scored: Vec<(u8, usize, &IndexedPath)> = Vec::new();
    for (ri, rel) in rels.iter().enumerate() {
        for p in &candidates {
            if lang == Lang::Go {
                let dir = p.path.rsplit_once('/').map(|(d, _)| d).unwrap_or("");
                if dir == rel || dir.ends_with(&format!("/{rel}")) {
                    scored.push((if dir == rel { 1 } else { 3 }, ri, p));
                }
            } else {
                let tier = mm(rel, &p.stem, lang, false);
                if tier > 0 {
                    scored.push((tier, ri, p));
                }
            }
        }
    }
    let mut chosen: Vec<IndexedPath> = Vec::new();
    if !scored.is_empty() {
        let best_tier = scored.iter().map(|x| x.0).min().unwrap_or(9);
        let best_rel = scored
            .iter()
            .filter(|x| x.0 == best_tier)
            .map(|x| x.1)
            .min()
            .unwrap_or(0);
        let mut pairs: Vec<(&str, &str)> = scored
            .iter()
            .filter(|x| x.0 == best_tier && x.1 == best_rel)
            .map(|x| (x.2.repo.as_str(), x.2.path.as_str()))
            .collect();
        pairs.sort_unstable();
        pairs.dedup();
        if lang == Lang::Go {
            let dirs: BTreeSet<String> = pairs
                .iter()
                .map(|(_, p)| p.rsplit_once('/').map(|(d, _)| d).unwrap_or("").to_string())
                .collect();
            for p in &candidates {
                let d = p.path.rsplit_once('/').map(|(d, _)| d).unwrap_or("");
                if dirs.contains(d) {
                    chosen.push((*p).clone());
                }
            }
        } else {
            for (_, p) in pairs {
                if let Some(orig) = candidates.iter().find(|c| c.path == p) {
                    chosen.push((*orig).clone());
                }
            }
        }
    }
    if chosen.is_empty() {
        for drop_n in 1..=2usize {
            let mut cur = s.clone();
            for _ in 0..drop_n {
                let pos = cur
                    .rfind("::")
                    .or_else(|| cur.rfind('.'))
                    .or_else(|| cur.rfind('/'));
                match pos {
                    Some(i) => cur = cur[..i].to_string(),
                    None => {
                        cur.clear();
                        break;
                    }
                }
            }
            if cur.is_empty() {
                break;
            }
            let drop_rels = rel_candidates(lang, importer_path, &cur, "");
            let mut best: Option<u8> = None;
            let mut hits: Vec<&IndexedPath> = Vec::new();
            for rel in &drop_rels {
                for p in &candidates {
                    let t = mm(rel, &p.stem, lang, false);
                    if t > 0 && best.is_none_or(|b| t < b) {
                        best = Some(t);
                        hits.clear();
                        hits.push(p);
                    } else if t > 0 && best == Some(t) {
                        hits.push(p);
                    }
                }
                if best.is_some() {
                    break;
                }
            }
            if !hits.is_empty() {
                hits.sort_by(|a, b| a.path.cmp(&b.path));
                hits.dedup_by(|a, b| a.path == b.path);
                chosen = hits.into_iter().cloned().collect();
                break;
            }
        }
    }
    if chosen.is_empty() && allow_cross {
        for rel in &rels {
            if rel.matches('/').count() < 1 {
                continue;
            }
            let mut best: Option<u8> = None;
            let mut hits: Vec<&IndexedPath> = Vec::new();
            for p in pi.all.iter().filter(|p| p.repo != repo) {
                let t = mm(rel, &p.stem, lang, true);
                if t > 0 && best.is_none_or(|b| t < b) {
                    best = Some(t);
                    hits.clear();
                    hits.push(p);
                } else if t > 0 && best == Some(t) {
                    hits.push(p);
                }
            }
            if !hits.is_empty() {
                hits.sort_by(|a, b| (&a.repo, &a.path).cmp(&(&b.repo, &b.path)));
                hits.dedup_by(|a, b| a.repo == b.repo && a.path == b.path);
                chosen = hits.into_iter().cloned().collect();
                break;
            }
        }
    }
    chosen
}

#[test]
fn module_map_direct_lookup_matches_brute_force_across_languages() {
    let files = vec![
        FixtureFile::graph("alpha", "src/lib.rs", Lang::Rust, "pub fn top() {}\n"),
        FixtureFile::graph("alpha", "src/util.rs", Lang::Rust, "pub fn helper() {}\npub struct Foo;\n"),
        FixtureFile::graph("alpha", "src/util/mod.rs", Lang::Rust, "pub fn in_mod() {}\n"),
        FixtureFile::graph("alpha", "src/a/b/mod.rs", Lang::Rust, "pub fn deep() {}\n"),
        FixtureFile::graph("alpha", "src/a/b/c.rs", Lang::Rust, "pub fn cfn() {}\n"),
        FixtureFile::graph("alpha", "src/a/x.rs", Lang::Rust, "pub fn xfn() {}\n"),
        FixtureFile::graph("alpha", "crates/beta/src/foo.rs", Lang::Rust, "pub fn bfoo() {}\n"),
        FixtureFile::graph("alpha", "crates/beta/src/lib.rs", Lang::Rust, "pub fn blib() {}\n"),
        FixtureFile::graph("alpha", "pkg/__init__.py", Lang::Python, "def init_fn():\n    pass\n"),
        FixtureFile::graph("alpha", "pkg/sub/__init__.py", Lang::Python, "def sinit():\n    pass\n"),
        FixtureFile::graph("alpha", "pkg/sub/mod.py", Lang::Python, "def pyfn():\n    pass\n"),
        FixtureFile::graph("alpha", "pkg/other.py", Lang::Python, "def other_fn():\n    pass\n"),
        FixtureFile::graph("alpha", "cmd/app/main.go", Lang::Go, "package main\nfunc main() {}\n"),
        FixtureFile::graph("alpha", "pkg/net/a.go", Lang::Go, "package net\nfunc A() {}\n"),
        FixtureFile::graph("alpha", "pkg/net/b.go", Lang::Go, "package net\nfunc B() {}\n"),
        FixtureFile::graph("alpha", "internal/pkg/net/b.go", Lang::Go, "package net\nfunc B2() {}\n"),
        FixtureFile::graph("alpha", "src/index.ts", Lang::TsJs, "export function rootFn() {}\n"),
        FixtureFile::graph("alpha", "src/lib.ts", Lang::TsJs, "export function libFn() {}\n"),
        FixtureFile::graph("alpha", "src/components/Button.tsx", Lang::TsJs, "export function Button() {}\n"),
        FixtureFile::graph("alpha", "src/components/index.ts", Lang::TsJs, "export * from './Button';\n"),
        FixtureFile::graph("alpha", "src/utils/index.ts", Lang::TsJs, "export function utilIdx() {}\n"),
        FixtureFile::graph("alpha", "src/utils/helper.ts", Lang::TsJs, "export function tsHelper() {}\n"),
        FixtureFile::graph("alpha", "com/example/Foo.java", Lang::Java, "package com.example; public class Foo {}\n"),
        FixtureFile::graph("alpha", "src/main/java/com/example/Bar.java", Lang::Java, "package com.example; public class Bar {}\n"),
        FixtureFile::graph("beta", "src/util.rs", Lang::Rust, "pub fn beta_helper() {}\n"),
        FixtureFile::graph("beta", "src/shared/common.rs", Lang::Rust, "pub fn shared_fn() {}\n"),
        FixtureFile::graph("beta", "src/shared/mod.rs", Lang::Rust, "pub fn beta_mod() {}\n"),
    ];
    let (_d, eng) = engine_from_dir(Path::new(""), &files);
    let mut ctx = GraphCtx::new(&eng);
    let pi = ctx.path_index_arc();

    let cases: Vec<(&str, &str, Lang, &str, &str, bool)> = vec![
        ("alpha", "src/a/b/c.rs", Lang::Rust, "crate::util", "helper", false),
        ("alpha", "src/a/b/c.rs", Lang::Rust, "crate::util::Foo", "", false),
        ("alpha", "src/a/b/c.rs", Lang::Rust, "self::deep", "", false),
        ("alpha", "src/a/b/c.rs", Lang::Rust, "super::x", "xfn", false),
        ("alpha", "src/a/b/mod.rs", Lang::Rust, "super::util", "", false),
        ("alpha", "src/lib.rs", Lang::Rust, "crate", "", false),
        ("alpha", "src/lib.rs", Lang::Rust, "::util::Foo", "", false),
        ("alpha", "src/lib.rs", Lang::Rust, "util", "", false),
        ("alpha", "src/lib.rs", Lang::Rust, "std::fmt", "", true),
        ("alpha", "src/lib.rs", Lang::Rust, "beta::foo::bfoo", "", true),
        ("alpha", "src/lib.rs", Lang::Rust, "beta::foo::bfoo", "", false),
        ("alpha", "src/lib.rs", Lang::Rust, "alpha::shared::common::shared_fn", "", true),
        ("alpha", "src/lib.rs", Lang::Rust, "beta::util", "", true),
        ("alpha", "src/lib.rs", Lang::Rust, "beta::util", "", false),
        ("alpha", "src/lib.rs", Lang::Rust, "shared::common::shared_fn", "", true),
        ("alpha", "src/lib.rs", Lang::Rust, "util::Foo::nested::more", "", false),
        ("alpha", "pkg/sub/mod.py", Lang::Python, ".", "", false),
        ("alpha", "pkg/sub/mod.py", Lang::Python, "..other", "other_fn", false),
        ("alpha", "pkg/sub/mod.py", Lang::Python, ".other", "other_fn", false),
        ("alpha", "pkg/sub/mod.py", Lang::Python, "pkg.other", "", false),
        ("alpha", "pkg/sub/mod.py", Lang::Python, "pkg.sub", "pyfn", false),
        ("alpha", "pkg/sub/mod.py", Lang::Python, "json", "", false),
        ("alpha", "cmd/app/main.go", Lang::Go, "../pkg/net", "", false),
        ("alpha", "cmd/app/main.go", Lang::Go, "pkg/net", "", false),
        ("alpha", "cmd/app/main.go", Lang::Go, "net", "", false),
        ("alpha", "cmd/app/main.go", Lang::Go, "net", "", true),
        ("alpha", "cmd/app/main.go", Lang::Go, "./pkg/net", "", false),
        ("alpha", "src/components/Button.tsx", Lang::TsJs, "./", "", false),
        ("alpha", "src/components/Button.tsx", Lang::TsJs, "./Button", "", false),
        ("alpha", "src/components/Button.tsx", Lang::TsJs, "../utils/helper", "tsHelper", false),
        ("alpha", "src/components/Button.tsx", Lang::TsJs, "../utils", "utilIdx", false),
        ("alpha", "src/components/Button.tsx", Lang::TsJs, "@/utils/helper", "tsHelper", false),
        ("alpha", "src/components/Button.tsx", Lang::TsJs, "~/components", "", false),
        ("alpha", "src/components/Button.tsx", Lang::TsJs, "react", "useState", false),
        ("alpha", "src/main/java/com/example/Bar.java", Lang::Java, "com.example.Foo", "", false),
        ("alpha", "src/main/java/com/example/Bar.java", Lang::Java, "Foo.java", "", false),
        ("alpha", "src/main/java/com/example/Bar.java", Lang::Java, "java.util.List", "", false),
    ];

    for &(repo, imp, lang, spec, name, cross) in &cases {
        let expected = brute_module_docs(&pi, repo, imp, lang, spec, name, cross);
        let uncached = ctx.resolve_module_uncached(repo, imp, lang, spec, name, cross);
        let desc = format!("({repo}, {imp}, {lang:?}, {spec}, {name}, {cross})");
        assert_eq!(uncached, expected, "uncached mismatch for {desc}");
        let cached = ctx.module_docs_cached(repo, imp, lang, spec, name, cross);
        assert_eq!(&*cached, &expected[..], "cached mismatch for {desc}");
    }
}

#[test]
fn module_cache_shares_directory_importers_and_builds_map_once() {
    let mut files = vec![FixtureFile::graph(
        "alpha",
        "pkg/target.py",
        Lang::Python,
        "def py_target():\n    return 1\n",
    )];
    for i in 0..10 {
        let p: &'static str = Box::leak(format!("pkg/caller_{i}.py").into_boxed_str());
        files.push(FixtureFile::graph(
            "alpha",
            p,
            Lang::Python,
            "from . import target\n",
        ));
    }
    let (_d, eng) = engine_from_dir(Path::new(""), &files);
    let mut ctx = GraphCtx::new(&eng);
    for i in 0..10 {
        let imp = format!("pkg/caller_{i}.py");
        let mods = ctx.module_docs_cached("alpha", &imp, Lang::Python, ".", "target", false);
        assert_eq!(mods.len(), 1);
    }
    // All 10 importers share parent dir `pkg`, so the Engine module cache holds
    // one resolution entry even though ctx.module_cache saw one spec key.
    assert_eq!(ctx.module_cache.len(), 1);
    assert_eq!(eng.graph_caches.modules.lock().unwrap().len(), 1);

    // Fresh context reuses both the per-Engine module map and module cache.
    let mut ctx2 = GraphCtx::new(&eng);
    let m2 = ctx2.module_docs_cached("alpha", "pkg/other.py", Lang::Python, ".", "target", false);
    assert_eq!(m2.len(), 1);
    let ctx1_cached = ctx.module_cache.values().next().unwrap();
    assert!(Arc::ptr_eq(&m2, ctx1_cached));
    assert_eq!(eng.graph_caches.modules.lock().unwrap().len(), 1);
}

#[test]
#[ignore = "synthetic perf audit; run explicitly"]
fn perf_audit_4001_files_4000_callers() {
    let mut files = Vec::with_capacity(4001);
    files.push(FixtureFile::graph(
        "alpha",
        "src/lib.rs",
        Lang::Rust,
        "pub fn hub_target(x: u32) -> u32 { x + 1 }\n",
    ));
    for i in 0..4000 {
        let p: &'static str = Box::leak(format!("src/caller_{i:04}.rs").into_boxed_str());
        let s = format!("use crate::lib::hub_target;\npub fn caller_{i}(x: u32) -> u32 {{ hub_target(x) }}\n");
        files.push(FixtureFile::graph(
            "alpha",
            p,
            Lang::Rust,
            Box::leak(s.into_boxed_str()),
        ));
    }
    let (_d, eng) = engine_from_dir(Path::new(""), &files);
    let t0 = Instant::now();
    let r = eng.graph_resolve(&GraphSelector::by_symbol("hub_target").in_repo("alpha"), None, 5);
    let resolve_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let id = r.symbol.unwrap().id;
    let sel = GraphSelector::by_id(&id);
    let t_id = Instant::now();
    let id_first = eng.graph_resolve(&sel, None, 5);
    let id_first_ms = t_id.elapsed().as_secs_f64() * 1000.0;
    assert!(id_first.resolved);
    assert!(
        eng.graph_id_index.get().is_none(),
        "persisted ID postings must serve fresh-shard ID lookups without full index"
    );
    let t_id2 = Instant::now();
    let id_warm = eng.graph_resolve(&sel, None, 5);
    let id_warm_ms = t_id2.elapsed().as_secs_f64() * 1000.0;
    assert!(id_warm.resolved);

    let opts = |limit, offset| GraphReferenceOptions {
        limit,
        offset,
        ..Default::default()
    };
    for (label, l, off) in [
        ("limit=1 first", 1, 0),
        ("limit=1 repeat1", 1, 0),
        ("limit=1 repeat2", 1, 0),
        ("limit=1 repeat3", 1, 0),
        ("limit=100 repeat", 100, 0),
        ("page offset=3990 limit=10", 10, 3990),
    ] {
        let t = Instant::now();
        let res = eng.graph_references(&sel, None, &opts(l, off));
        let ms = t.elapsed().as_secs_f64() * 1000.0;
        println!(
            "PERF {label}: {ms:.3} ms (total={}, returned={}, truncated={})",
            res.total, res.returned, res.truncated
        );
        assert_eq!(res.total, 4000);
    }
    println!("PERF resolve by name: {resolve_ms:.3} ms");
    println!("PERF resolve by ID first: {id_first_ms:.3} ms, warm: {id_warm_ms:.4} ms");
}


// --- Persisted SYMBOL_ID postings integration -----------------------------

fn strip_symbol_id_sections(src_shards: &Path, dst_shards: &Path) {
    std::fs::create_dir_all(dst_shards).unwrap();
    for entry in std::fs::read_dir(src_shards).unwrap() {
        let entry = entry.unwrap();
        let p = entry.path();
        if p.extension().and_then(|s| s.to_str()) != Some("cidx") {
            continue;
        }
        let data = std::fs::read(&p).unwrap();
        assert_eq!(&data[0..8], b"CIDXSHD1");
        let sc = u32::from_le_bytes(data[12..16].try_into().unwrap()) as usize;
        let dc = u64::from_le_bytes(data[16..24].try_into().unwrap());
        let created = u64::from_le_bytes(data[24..32].try_into().unwrap());
        let flags = u32::from_le_bytes(data[32..36].try_into().unwrap());
        let mut sections: Vec<(u32, Vec<u8>)> = Vec::new();
        for i in 0..sc {
            let e = 64 + i * 24;
            let k = u32::from_le_bytes(data[e..e + 4].try_into().unwrap());
            let off = u64::from_le_bytes(data[e + 8..e + 16].try_into().unwrap()) as usize;
            let len = u64::from_le_bytes(data[e + 16..e + 24].try_into().unwrap()) as usize;
            if k != indexio_index::kind::SYMBOL_ID_FST && k != indexio_index::kind::SYMBOL_ID_POST {
                sections.push((k, data[off..off + len].to_vec()));
            }
        }
        let mut out = vec![0u8; 64];
        out[0..8].copy_from_slice(b"CIDXSHD1");
        out[8..12].copy_from_slice(&1u32.to_le_bytes());
        out[12..16].copy_from_slice(&(sections.len() as u32).to_le_bytes());
        out[16..24].copy_from_slice(&dc.to_le_bytes());
        out[24..32].copy_from_slice(&created.to_le_bytes());
        out[32..36].copy_from_slice(&flags.to_le_bytes());
        let mut off = (64 + sections.len() * 24) as u64;
        for (k, body) in &sections {
            off = (off + 7) & !7;
            out.extend_from_slice(&k.to_le_bytes());
            out.extend_from_slice(&0u32.to_le_bytes());
            out.extend_from_slice(&off.to_le_bytes());
            out.extend_from_slice(&(body.len() as u64).to_le_bytes());
            off += body.len() as u64;
        }
        for (_, body) in &sections {
            while out.len() % 8 != 0 {
                out.push(0);
            }
            out.extend_from_slice(body);
        }
        std::fs::write(dst_shards.join(entry.file_name()), out).unwrap();
    }
}

fn sorted_matches(mut m: Vec<ResolvedMatch>) -> Vec<ResolvedMatch> {
    m.sort_by(|a, b| a.key.cmp(&b.key));
    m.dedup_by(|a, b| a.key == b.key);
    m
}

#[test]
fn symbol_id_postings_fast_path_skips_full_index_and_matches_it() {
    let files = vec![
        FixtureFile::graph(
            "alpha",
            "src/a.rs",
            Lang::Rust,
            "pub fn top_fn() -> u32 { 1 }\n\npub struct S;\nimpl S {\n    pub fn multi(&self, a: u32) -> u32 { a }\n    pub fn multi(&self, a: u32, b: u32) -> u32 { a + b }\n}\n",
        ),
        FixtureFile::graph(
            "alpha",
            "src/b.rs",
            Lang::Rust,
            "use crate::a::top_fn;\npub fn b_caller() -> u32 { top_fn() }\n",
        ),
        FixtureFile::legacy(
            "alpha",
            "src/legacy.rs",
            Lang::Rust,
            "pub fn legacy_fn(x: u32) -> u32 { x + 1 }\n",
        ),
    ];
    let (dir, eng) = engine_from_dir(Path::new(""), &files);
    let ref_eng = Engine::open(dir.path()).unwrap();
    assert!(eng.shard_set().symbol_id_index_complete());
    assert!(eng.graph_id_index.get().is_none());

    let top_sel = GraphSelector::by_symbol("top_fn").in_repo("alpha");
    let multi_sel = GraphSelector::by_symbol("multi").in_repo("alpha").at_path("src/a.rs");
    let b_sel = GraphSelector::by_symbol("b_caller").in_repo("alpha");

    let mut ids = Vec::new();
    for s in [&top_sel, &multi_sel, &b_sel] {
        let r = ref_eng.graph_resolve(s, None, 10);
        if r.ambiguous {
            for c in &r.candidates {
                let mut by_line = s.clone();
                by_line.line = Some(c.start_line);
                let one = ref_eng.graph_resolve(&by_line, None, 10);
                assert!(one.resolved, "line selector disambiguates overload: {one:?}");
                ids.push(one.symbol.unwrap().id);
            }
        } else {
            ids.push(r.symbol.unwrap().id);
        }
    }
    assert!(ids.len() >= 4);

    for id in &ids {
        let sel = GraphSelector::by_id(id);
        let expected = sorted_matches(collect_id_matches_full_index(
            &mut GraphCtx::new(&ref_eng),
            &sel,
            &id,
        ));
        assert!(!expected.is_empty(), "fixture ID must exist: {id}");
        let got = sorted_matches(collect_id_matches(&mut GraphCtx::new(&eng), &sel, &id));
        assert_eq!(got, expected, "postings result equals full-index result");
        assert!(eng.graph_id_index.get().is_none());

        let resolved = eng.graph_resolve(&sel, None, 10);
        assert!(resolved.resolved && resolved.symbol.as_ref().unwrap().id.as_str() == id);
        assert!(eng.graph_id_index.get().is_none());

        let refs = eng.graph_references(&sel, None, &GraphReferenceOptions::default());
        assert!(refs.resolved && refs.symbol.as_ref().unwrap().id.as_str() == id);
        assert!(eng.graph_id_index.get().is_none());
    }

    let other_repo = GraphSelector::by_id(ids[0].clone()).in_repo("beta");
    let got_filtered = sorted_matches(collect_id_matches(
        &mut GraphCtx::new(&eng),
        &other_repo,
        &ids[0],
    ));
    let exp_filtered = sorted_matches(collect_id_matches_full_index(
        &mut GraphCtx::new(&ref_eng),
        &other_repo,
        &ids[0],
    ));
    assert!(got_filtered.is_empty() && got_filtered == exp_filtered);
}

#[test]
fn symbol_id_empty_legacy_and_module_ids_fall_back_exactly() {
    let files = vec![
        FixtureFile::graph("alpha", "src/a.rs", Lang::Rust, "pub fn graph_fn() -> u32 { 1 }\n"),
        FixtureFile::legacy(
            "alpha",
            "src/legacy.rs",
            Lang::Rust,
            "pub fn legacy_fn(x: u32) -> u32 { x + 1 }\n",
        ),
    ];
    let (dir, eng) = engine_from_dir(Path::new(""), &files);
    let ref_eng = Engine::open(dir.path()).unwrap();
    assert!(eng.shard_set().symbol_id_lookup("s00000000000000000000000000000000").is_some());

    let legacy_id = eng
        .graph_resolve(&GraphSelector::by_symbol("legacy_fn"), None, 5)
        .symbol
        .unwrap()
        .id;
    assert_eq!(
        eng.shard_set().symbol_id_lookup(&legacy_id),
        Some(Vec::new()),
        "legacy outline IDs are absent from SYMBOL_ID postings"
    );
    let module_id = module_node_id("alpha", "src/a.rs");
    assert_eq!(eng.shard_set().symbol_id_lookup(&module_id), Some(Vec::new()));
    let missing_id = "s00000000000000000000000000000000".to_string();

    for (id, expect_kind, expect_ok) in [
        (legacy_id, "fn", true),
        (module_id, "module", true),
        (missing_id, "", false),
    ] {
        let sel = GraphSelector::by_id(&id);
        let expected = sorted_matches(collect_id_matches_full_index(
            &mut GraphCtx::new(&ref_eng),
            &sel,
            &id,
        ));
        let got = sorted_matches(collect_id_matches(&mut GraphCtx::new(&eng), &sel, &id));
        assert_eq!(got, expected, "fallback result matches full index for {id}");
        assert_eq!(!got.is_empty(), expect_ok);
        if expect_ok {
            assert!(got[0].node.kind == expect_kind, "{:?}", got[0].node);
        }
        let r = eng.graph_resolve(&sel, None, 10);
        assert_eq!(r.resolved, expect_ok, "end-to-end resolve for {id}");
    }
    assert!(
        eng.graph_id_index.get().is_some(),
        "empty postings fell back to and built the full ID index"
    );
}

#[test]
fn symbol_id_old_shards_fall_back_and_mixed_hits_use_partial_postings() {
    let base_files = vec![
        FixtureFile::graph("alpha", "src/a.rs", Lang::Rust, "pub fn base_fn() -> u32 { 1 }\n"),
        FixtureFile::graph("alpha", "src/keep.rs", Lang::Rust, "pub fn keep_fn() -> u32 { 2 }\n"),
    ];
    let (dir, fresh_eng) = engine_from_dir(Path::new(""), &base_files);
    let base_id = fresh_eng
        .graph_resolve(&GraphSelector::by_symbol("base_fn"), None, 5)
        .symbol
        .unwrap()
        .id;

    // 1. Whole view made of old shards without SYMBOL_ID sections.
    let old_root = tempfile::tempdir().unwrap();
    let old_shards = old_root.path().join("shards");
    strip_symbol_id_sections(&dir.path().join("shards"), &old_shards);
    let old_eng = Engine::open(old_root.path()).unwrap();
    assert!(!old_eng.shard_set().symbol_id_index_complete());
    assert_eq!(old_eng.shard_set().symbol_id_lookup(&base_id), None);
    assert!(old_eng.graph_id_index.get().is_none());
    let r_old = old_eng.graph_resolve(&GraphSelector::by_id(&base_id), None, 10);
    assert!(r_old.resolved && r_old.symbol.as_ref().unwrap().id == base_id);
    assert!(old_eng.graph_id_index.get().is_some(), "old shard used full index fallback");
    let r_fresh = fresh_eng.graph_resolve(&GraphSelector::by_id(&base_id), None, 10);
    assert_eq!(r_old.symbol, r_fresh.symbol);
    assert_eq!(r_old.total, r_fresh.total);

    // 2. Mixed view: new upper shard has ID postings, base old shard does not.
    // A verified non-empty partial hit is unambiguous by stable identity and
    // liveness, so both resolution and references avoid the full fleet index.
    let upper_root = tempfile::tempdir().unwrap();
    write_shard_files(
        &upper_root.path().join("shards"),
        &[
            FixtureFile::graph(
                "alpha",
                "src/added.rs",
                Lang::Rust,
                "pub fn added_fn() -> u32 { 3 }\n",
            ),
            FixtureFile::graph(
                "alpha",
                "src/caller.rs",
                Lang::Rust,
                "use crate::added::added_fn;\npub fn call_added() -> u32 { added_fn() }\n",
            ),
        ],
    );
    let open_mixed = || {
        Engine::open_over(
            &Engine::open(old_root.path()).unwrap(),
            &[upper_root.path().join("shards")],
            Visibility::default(),
        )
        .unwrap()
    };
    let mixed = open_mixed();
    assert!(!mixed.shard_set().symbol_id_index_complete());
    let added_id = mixed
        .graph_resolve(&GraphSelector::by_symbol("added_fn"), None, 5)
        .symbol
        .unwrap()
        .id;
    assert!(!mixed.shard_set().symbol_id_postings(&added_id).is_empty());
    assert_eq!(mixed.shard_set().symbol_id_lookup(&added_id), None);
    assert!(mixed.graph_id_index.get().is_none());
    let m_added = mixed.graph_resolve(&GraphSelector::by_id(&added_id), None, 10);
    assert!(m_added.resolved, "partial postings found added_fn");
    assert!(
        mixed.graph_id_index.get().is_none(),
        "verified partial ID hit must not build the full index"
    );
    assert_eq!(m_added.symbol.as_ref().unwrap().path, "src/added.rs");
    let refs = mixed.graph_references(
        &GraphSelector::by_id(&added_id),
        None,
        &GraphReferenceOptions::default(),
    );
    assert_eq!(refs.total, 1);
    assert_eq!(refs.references[0].path, "src/caller.rs");
    assert!(mixed.graph_id_index.get().is_none());

    let mixed_filtered = open_mixed();
    let filtered = mixed_filtered.graph_resolve(
        &GraphSelector::by_id(&added_id).in_repo("beta"),
        None,
        10,
    );
    assert!(!filtered.resolved);
    assert!(
        mixed_filtered.graph_id_index.get().is_some(),
        "filter-rejected partial hits still use the exact full fallback"
    );

    let mixed2 = open_mixed();
    let m_base = mixed2.graph_resolve(&GraphSelector::by_id(&base_id), None, 10);
    assert!(m_base.resolved && m_base.symbol.as_ref().unwrap().id == base_id);
    assert!(
        mixed2.graph_id_index.get().is_some(),
        "old-only IDs still require the full fallback"
    );
    let m_base_ref = fresh_eng.graph_resolve(&GraphSelector::by_id(&base_id), None, 10);
    assert_eq!(m_base.symbol, m_base_ref.symbol);
}

#[test]
fn symbol_id_postings_respect_acl_overlay_and_liveness() {
    let files = vec![
        FixtureFile::graph(
            "alpha",
            "src/a.rs",
            Lang::Rust,
            "pub fn base_only() {}\npub fn target() -> u32 { 1 }\n",
        ),
        FixtureFile::graph("beta", "src/secret.rs", Lang::Rust, "pub fn beta_secret_fn() {}\n"),
    ];
    let (_d, eng) = engine_from_dir(Path::new(""), &files);
    let base_only_id = eng
        .graph_resolve(&GraphSelector::by_symbol("base_only"), None, 5)
        .symbol
        .unwrap()
        .id;
    let beta_id = eng
        .graph_resolve(&GraphSelector::by_symbol("beta_secret_fn"), None, 5)
        .symbol
        .unwrap()
        .id;

    let upper = tempfile::tempdir().unwrap();
    write_shard_files(
        &upper.path().join("shards"),
        &[FixtureFile::graph(
            "alpha",
            "src/a.rs",
            Lang::Rust,
            "// shifted\npub fn replacement_fn() -> u32 { 99 }\n",
        )],
    );
    let view_vis = || Visibility {
        hidden: HashSet::new(),
        allow: Some(std::sync::Arc::new(|r: &str| r != "beta")),
    };
    let over = Engine::open_over(&eng, &[upper.path().join("shards")], view_vis()).unwrap();
    assert!(over.shard_set().symbol_id_index_complete());
    assert_eq!(over.shard_set().symbol_id_lookup(&beta_id), Some(Vec::new()));
    assert_eq!(over.shard_set().symbol_id_lookup(&base_only_id), Some(Vec::new()));
    assert!(!over.graph_resolve(&GraphSelector::by_id(&beta_id), None, 5).resolved);
    assert!(!over.graph_resolve(&GraphSelector::by_id(&base_only_id), None, 5).resolved);

    let over2 = Engine::open_over(&eng, &[upper.path().join("shards")], view_vis()).unwrap();
    let rep_id = over2
        .graph_resolve(&GraphSelector::by_symbol("replacement_fn"), None, 5)
        .symbol
        .unwrap()
        .id;
    let rep_res = over2.graph_resolve(&GraphSelector::by_id(&rep_id), None, 5);
    assert!(rep_res.resolved && rep_res.symbol.as_ref().unwrap().start_line == 2);
    assert!(over2.graph_id_index.get().is_none());
}

// --- Compiler-exact edge and selector resolution tests ---------------------

use indexio_index::{DocWriteOptions, ShardWriter as CompShardWriter};
use indexio_types::{GraphImport, SymbolRec};

struct CompSpec {
    repo: &'static str,
    path: &'static str,
    graph: FileGraph,
    compiler: Option<CompilerDoc>,
    compress_compiler: bool,
}

impl CompSpec {
    fn new(repo: &'static str, path: &'static str, graph: FileGraph, compiler: Option<CompilerDoc>) -> Self {
        CompSpec {
            repo,
            path,
            graph,
            compiler,
            compress_compiler: true,
        }
    }
}

fn cn(name: &str, qname: &str, kind: SymbolKind, start: u32, end: u32) -> GraphNode {
    GraphNode {
        parent: None,
        name: name.to_string(),
        qualified_name: qname.to_string(),
        kind,
        start_byte: start * 20,
        end_byte: end * 20,
        start_line: start,
        end_line: end,
        col: 0,
        end_col: 10,
        signature: format!("{kind_str} {name}", kind_str = kind.name()),
        param_count: 0,
        flags: NODE_FLAG_EXPORTED,
    }
}

fn cr(kind: RefKind, name: &str, from: Option<u32>, target_local: Option<u32>, line: u32) -> GraphRef {
    GraphRef {
        kind,
        from_local: from,
        name: name.to_string(),
        qualifier: String::new(),
        import_alias: None,
        target_local,
        line,
        col: 4,
        end_col: 4 + name.len() as u32,
        arg_count: 0,
        flags: 0,
    }
}

fn comp_content(graph: &FileGraph) -> Vec<u8> {
    let max_line = graph
        .nodes
        .iter()
        .map(|n| n.end_line)
        .chain(graph.refs.iter().map(|r| r.line))
        .max()
        .unwrap_or(10)
        .max(30);
    let mut s = String::new();
    for i in 1..=max_line + 5 {
        s.push_str(&format!("// synthetic source line {i}\n"));
    }
    s.into_bytes()
}

fn write_comp_shard(dir: &Path, specs: &[CompSpec], repos: &[String], spill: Option<(usize, usize)>) {
    std::fs::create_dir_all(dir).unwrap();
    let mut w = CompShardWriter::new(dir).unwrap();
    w.set_created_unix(1_700_000_000);
    if let Some((bytes, max_docs)) = spill {
        w.set_spill_threshold_bytes(bytes);
        w.set_spill_max_docs(max_docs);
        w.set_spill_threads(2);
    }
    for s in specs {
        let bytes = comp_content(&s.graph);
        let symbols: Vec<SymbolRec> = s
            .graph
            .nodes
            .iter()
            .map(|n| SymbolRec {
                name: n.name.clone(),
                kind: n.kind,
                line: n.start_line,
                col: n.col,
                scope: String::new(),
            })
            .collect();
        let art = ExtractedArtifact {
            ngrams: grams::extract(&bytes, &CommonGrams::empty()),
            symbols,
            calls: Vec::new(),
            raw_len: bytes.len() as u32,
            lang: Lang::Rust,
            graph: s.graph.clone(),
        };
        let meta = indexio_types::DocMeta {
            blob: BlobId::from_content(&bytes),
            repo_id: repos.iter().position(|r| *r == s.repo).unwrap() as u32,
            path: s.path.to_string(),
            lang: Lang::Rust,
            raw_len: bytes.len() as u32,
        };
        let opts = DocWriteOptions {
            has_graph: Some(true),
            compiler: s.compiler.clone(),
            service_json: None,
            compress_compiler: s.compress_compiler,
            compress_service: true,
        };
        w.add_doc_with_options(&meta, &bytes, &art, &opts).unwrap();
    }
    w.finish(&repos.to_vec()).unwrap();
}

fn eng_from_specs(specs: &[CompSpec]) -> (tempfile::TempDir, Engine) {
    let dir = tempfile::tempdir().unwrap();
    let repos: Vec<String> = specs
        .iter()
        .map(|s| s.repo.to_string())
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    write_comp_shard(&dir.path().join("shards"), specs, &repos, None);
    let eng = Engine::open(dir.path()).unwrap();
    (dir, eng)
}

fn strip_compiler_sections(src_shards: &Path, dst_shards: &Path) {
    std::fs::create_dir_all(dst_shards).unwrap();
    for entry in std::fs::read_dir(src_shards).unwrap() {
        let entry = entry.unwrap();
        let p = entry.path();
        if p.extension().and_then(|s| s.to_str()) != Some("cidx") {
            continue;
        }
        let data = std::fs::read(&p).unwrap();
        let sc = u32::from_le_bytes(data[12..16].try_into().unwrap()) as usize;
        let dc = u64::from_le_bytes(data[16..24].try_into().unwrap());
        let created = u64::from_le_bytes(data[24..32].try_into().unwrap());
        let flags = u32::from_le_bytes(data[32..36].try_into().unwrap());
        let mut sections: Vec<(u32, Vec<u8>)> = Vec::new();
        for i in 0..sc {
            let e = 64 + i * 24;
            let k = u32::from_le_bytes(data[e..e + 4].try_into().unwrap());
            let off = u64::from_le_bytes(data[e + 8..e + 16].try_into().unwrap()) as usize;
            let len = u64::from_le_bytes(data[e + 16..e + 24].try_into().unwrap()) as usize;
            if k != indexio_index::kind::COMPILER_DOC
                && k != indexio_index::kind::COMPILER_SYMBOL_FST
                && k != indexio_index::kind::COMPILER_SYMBOL_POST
            {
                sections.push((k, data[off..off + len].to_vec()));
            }
        }
        let mut out = vec![0u8; 64];
        out[0..8].copy_from_slice(b"CIDXSHD1");
        out[8..12].copy_from_slice(&1u32.to_le_bytes());
        out[12..16].copy_from_slice(&(sections.len() as u32).to_le_bytes());
        out[16..24].copy_from_slice(&dc.to_le_bytes());
        out[24..32].copy_from_slice(&created.to_le_bytes());
        out[32..36].copy_from_slice(&flags.to_le_bytes());
        let mut off = (64 + sections.len() * 24) as u64;
        for (k, body) in &sections {
            off = (off + 7) & !7;
            out.extend_from_slice(&k.to_le_bytes());
            out.extend_from_slice(&0u32.to_le_bytes());
            out.extend_from_slice(&off.to_le_bytes());
            out.extend_from_slice(&(body.len() as u64).to_le_bytes());
            off += body.len() as u64;
        }
        for (_, body) in &sections {
            while out.len() % 8 != 0 {
                out.push(0);
            }
            out.extend_from_slice(body);
        }
        std::fs::write(dst_shards.join(entry.file_name()), out).unwrap();
    }
}

const K_OVER_1: &str = "scip-rust cargo mypkg 0.1.0 src/lib.rs/Over#foo(1).";
const K_OVER_2: &str = "scip-rust cargo mypkg 0.1.0 src/lib.rs/Over#foo(2).";
const K_HELPER: &str = "scip-rust cargo mypkg 0.1.0 src/util.rs/helper#";
const K_TRAIT_RUN: &str = "scip-rust cargo mypkg 0.1.0 src/util.rs/Runner#run().";
const K_IMPL_RUN: &str = "scip-rust cargo mypkg 0.1.0 src/util.rs/ImplRunner#run().";
const K_EXT: &str = "scip-typescript npm external-lib 2.3.4 index.ts/externalThing#";

fn compiler_base_specs() -> Vec<CompSpec> {
    // src/lib.rs: two overloads of `foo` (nodes 0 and 1) + caller of overload 2.
    let mut lib_over2 = cn("foo", "Over::foo", SymbolKind::Method, 5, 8);
    lib_over2.param_count = 1;
    let mut lib_over1 = cn("foo", "Over::foo", SymbolKind::Method, 1, 3);
    lib_over1.param_count = 1;
    let lib_graph = FileGraph {
        nodes: vec![lib_over1, lib_over2],
        refs: Vec::new(),
        imports: Vec::new(),
    };
    let lib_cd = CompilerDoc {
        node_keys: vec![K_OVER_1.to_string(), K_OVER_2.to_string()],
        ref_keys: Vec::new(),
    };

    // src/util.rs: helper (node 0), trait method run (node 1), impl run (node 2).
    let mut helper = cn("helper", "helper", SymbolKind::Fn, 2, 4);
    helper.param_count = 0;
    let trait_node = cn("run", "Runner::run", SymbolKind::Method, 6, 8);
    let impl_node = cn("run", "Runner::run", SymbolKind::Method, 12, 15);
    let util_graph = FileGraph {
        nodes: vec![helper, trait_node, impl_node],
        refs: Vec::new(),
        imports: Vec::new(),
    };
    let util_cd = CompilerDoc {
        node_keys: vec![K_HELPER.to_string(), K_TRAIT_RUN.to_string(), K_IMPL_RUN.to_string()],
        ref_keys: Vec::new(),
    };

    // src/caller.rs: caller fn (node 0) plus:
    // - ref 0: calls overload 2 (compiler key K_OVER_2) but target_local points to overload 1 (stale heuristic)!
    // - ref 1: calls helper (K_HELPER) target_local None
    // - ref 2: implementation ref to trait method run (K_TRAIT_RUN) kind Implement, r.name = "different_display_name" (exercises pre-check bypass; source in all_docs via ref 4 below)
    // - ref 3: ref to external K_EXT (same name decoy `externalThing` exists in ext_decoy.rs? Put decoy named externalThing in caller file itself as node 1 so dynamic heuristic WOULD find local decoy!)
    // - ref 4: empty compiler key ref to local helper (target_local Some(0)? Use None to exercise dynamic import/local) with r.name = "helper"
    let caller_fn = cn("caller_fn", "caller_fn", SymbolKind::Fn, 1, 25);
    let decoy_ext = cn("externalThing", "externalThing", SymbolKind::Fn, 27, 29);
    let mut r0 = cr(RefKind::Call, "foo", Some(0), Some(0), 3);
    r0.arg_count = 1;
    let r1 = cr(RefKind::Call, "helper", Some(0), None, 4);
    let r2 = cr(RefKind::Implement, "different_display_name", Some(0), None, 5);
    let mut r3 = cr(RefKind::Call, "externalThing", Some(0), None, 6);
    r3.arg_count = 0;
    let r4 = cr(RefKind::Call, "helper", Some(0), None, 7);
    let r5 = cr(RefKind::Implement, "run", Some(0), None, 8);
    let caller_graph = FileGraph {
        nodes: vec![caller_fn, decoy_ext],
        refs: vec![r0, r1, r2, r3, r4, r5],
        imports: vec![GraphImport {
            module: "crate::util".to_string(),
            imported_name: "helper".to_string(),
            local_alias: "helper".to_string(),
            line: 1,
            col: 0,
            flags: 0,
        }],
    };
    let caller_cd = CompilerDoc {
        node_keys: vec![String::new(), String::new()],
        ref_keys: vec![
            K_OVER_2.to_string(),
            K_HELPER.to_string(),
            K_TRAIT_RUN.to_string(),
            K_EXT.to_string(),
            String::new(), // empty compiler key -> dynamic path
            K_TRAIT_RUN.to_string(),
        ],
    };

    vec![
        CompSpec::new("alpha", "src/lib.rs", lib_graph, Some(lib_cd)),
        CompSpec::new("alpha", "src/util.rs", util_graph, Some(util_cd)),
        CompSpec::new("alpha", "src/caller.rs", caller_graph, Some(caller_cd)),
    ]
}

#[test]
fn compiler_selector_exact_filters_and_serde() {
    let specs = compiler_base_specs();
    let (_d, eng) = eng_from_specs(&specs);

    // Serde field + alias.
    let s1: GraphSelector = serde_json::from_str(&format!(r#"{{"compiler":"{K_OVER_1}"}}"#)).unwrap();
    assert_eq!(s1.compiler.as_deref(), Some(K_OVER_1));
    let s2: GraphSelector = serde_json::from_str(&format!(r#"{{"external_symbol":"{K_OVER_1}"}}"#)).unwrap();
    assert_eq!(s2, s1);
    assert_eq!(GraphSelector::by_compiler(K_OVER_1).compiler.as_deref(), Some(K_OVER_1));

    // by_compiler does not disturb id/ref/name selectors.
    let over1 = eng.graph_resolve(&GraphSelector::by_compiler(K_OVER_1), None, 10);
    assert!(over1.resolved && !over1.ambiguous, "{over1:?}");
    let sn = over1.symbol.as_ref().unwrap();
    assert_eq!(sn.path, "src/lib.rs");
    assert_eq!(sn.start_line, 1, "overload 1 selected, not overload 2");
    assert_eq!(sn.kind, "method");

    // Filters: kind/path/repo/line.
    assert!(eng
        .graph_resolve(&GraphSelector::by_compiler(K_OVER_1).of_kind("method"), None, 10)
        .resolved);
    assert!(!eng
        .graph_resolve(&GraphSelector::by_compiler(K_OVER_1).of_kind("struct"), None, 10)
        .resolved);
    assert!(eng
        .graph_resolve(&GraphSelector::by_compiler(K_OVER_1).at_path("src/lib.rs"), None, 10)
        .resolved);
    assert!(!eng
        .graph_resolve(&GraphSelector::by_compiler(K_OVER_1).at_path("src/other.rs"), None, 10)
        .resolved);
    assert!(!eng
        .graph_resolve(&GraphSelector::by_compiler(K_OVER_1).in_repo("beta"), None, 10)
        .resolved);
    assert!(eng
        .graph_resolve(&GraphSelector::by_compiler(K_OVER_1).at_line(2), None, 10)
        .resolved);
    assert!(!eng
        .graph_resolve(&GraphSelector::by_compiler(K_OVER_1).at_line(20), None, 10)
        .resolved);

    // Unknown compiler key: exact unresolved (no fallback to same-name search).
    let unknown = eng.graph_resolve(&GraphSelector::by_compiler("scip unknown symbol"), None, 10);
    assert!(!unknown.resolved && !unknown.ambiguous && unknown.total == 0);
    assert!(eng.graph_id_index.get().is_none(), "compiler selector never builds full ID index");
}

#[test]
fn compiler_refs_overloads_local_cross_file_implement_and_dynamic_empty_key() {
    let (_d, eng) = eng_from_specs(&compiler_base_specs());
    let mut ctx = GraphCtx::new(&eng);

    // Ref 0: compiler key overrides stale target_local (Some(0) = overload 1).
    let caller_doc = ctx.doc_at("alpha", "src/caller.rs").unwrap();
    let g = caller_doc.graph.as_ref().unwrap();
    let allowed_alpha = Some(HashSet::from(["alpha".to_string()]));
    let r0_res = ctx.resolve_ref(&caller_doc, 0, &g.refs[0], &allowed_alpha, false, false, "t");
    assert_eq!(r0_res.len(), 1);
    assert_eq!(r0_res[0].1, "compiler");
    assert_eq!(r0_res[0].2, 1.0);
    assert_eq!(r0_res[0].0.path, "src/lib.rs");
    assert_eq!(r0_res[0].0.local, 1, "compiler key selected overload 2 over target_local=0");

    // Multiple exact compiler ref targets for overloads remain distinct.
    let over1_res = eng.graph_resolve(&GraphSelector::by_compiler(K_OVER_1), None, 5);
    let over2_res = eng.graph_resolve(&GraphSelector::by_compiler(K_OVER_2), None, 5);
    assert_ne!(over1_res.symbol.as_ref().unwrap().id, over2_res.symbol.as_ref().unwrap().id);

    // Overload 2 references: exactly ref 0 (line 3), resolved_by compiler, precise metadata.
    let id2 = over2_res.symbol.as_ref().unwrap().id.clone();
    for inc_h in [false, true] {
        let rr = eng.graph_references(
            &GraphSelector::by_id(&id2),
            None,
            &GraphReferenceOptions { include_heuristic: inc_h, limit: 50, ..Default::default() },
        );
        assert!(rr.resolved && !rr.fallback_used, "{rr:?}");
        assert_eq!(rr.total, 1, "overload 2 has exactly one incoming ref: {rr:?}");
        assert_eq!(rr.references[0].line, 3);
        assert_eq!(rr.references[0].resolved_by, "compiler");
        assert_eq!(rr.references[0].confidence, 1.0);
        assert_eq!(rr.references[0].enclosing, "caller_fn");
        assert!(rr.references[0].enclosing_symbol.is_some());
    }
    // Overload 1 has zero incoming refs (not confused with overload 2).
    let id1 = over1_res.symbol.as_ref().unwrap().id.clone();
    let r1_in = eng.graph_references(&GraphSelector::by_id(&id1), None, &GraphReferenceOptions::default());
    assert_eq!(r1_in.total, 0, "overload 1 must not get overload 2 compiler refs");

    // Cross-file helper refs: ref 1 (compiler) + ref 4 (empty key -> dynamic import).
    let h_id = eng
        .graph_resolve(&GraphSelector::by_compiler(K_HELPER), None, 5)
        .symbol
        .unwrap()
        .id;
    let h_refs = eng.graph_references(&GraphSelector::by_id(&h_id), None, &GraphReferenceOptions::default());
    assert_eq!(h_refs.total, 2, "compiler ref + dynamic helper ref both found: {h_refs:?}");
    let comp_hit = h_refs.references.iter().find(|r| r.line == 4).unwrap();
    assert_eq!(comp_hit.resolved_by, "compiler");
    assert_eq!(comp_hit.confidence, 1.0);
    let dyn_hit = h_refs.references.iter().find(|r| r.line == 7).unwrap();
    assert_ne!(dyn_hit.resolved_by, "compiler", "empty compiler key uses dynamic path");
    assert!(!h_refs.fallback_used);

    // Compiler ref with mismatched r.name ("different_display_name") resolves via key directly.
    let r2_res = ctx.resolve_ref(&caller_doc, 2, &g.refs[2], &allowed_alpha, false, false, "t");
    assert_eq!(r2_res.len(), 1);
    assert_eq!(r2_res[0].0.local, 1, "trait run is node 1 of util.rs");
    assert_eq!(r2_res[0].1, "compiler");

    // Trait `run` (K_TRAIT_RUN) incoming refs vs impl `run` (K_IMPL_RUN) incoming refs:
    // implement compiler refs with key K_TRAIT_RUN point ONLY to trait method node, never impl run node.
    let tr_id = eng.graph_resolve(&GraphSelector::by_compiler(K_TRAIT_RUN), None, 5).symbol.unwrap().id;
    let tr_refs = eng.graph_references(&GraphSelector::by_id(&tr_id), None, &GraphReferenceOptions {
        ref_kinds: vec!["implement".to_string()],
        ..Default::default()
    });
    assert!(tr_refs.total >= 1, "implement compiler ref to trait found: {tr_refs:?}");
    assert!(tr_refs.references.iter().all(|r| r.resolved_by == "compiler" && r.confidence == 1.0));
    let impl_node_sel = GraphSelector::by_compiler(K_IMPL_RUN);
    let impl_id = eng.graph_resolve(&impl_node_sel, None, 5).symbol.unwrap().id;
    let impl_refs = eng.graph_references(&GraphSelector::by_id(&impl_id), None, &GraphReferenceOptions {
        ref_kinds: vec!["implement".to_string()],
        ..Default::default()
    });
    assert_eq!(impl_refs.total, 0, "compiler identity never binds impl to trait's key or vice versa");

    // Incoming traversal from overload 2 and outgoing traversal from caller.
    let t_in = eng.graph_traverse(
        &[GraphSelector::by_compiler(K_OVER_2)],
        None,
        &GraphTraverseOptions { direction: "in".into(), edge_types: vec!["calls".into()], ..Default::default() },
    );
    assert!(!t_in.fallback_used, "{t_in:#?}");
    assert_eq!(t_in.edges.len(), 1);
    assert_eq!(t_in.edges[0].resolved_by, "compiler");
    assert_eq!(t_in.edges[0].confidence, 1.0);

    let t_out = eng.graph_traverse(
        &[GraphSelector::by_ref("alpha:src/caller.rs:1-25")],
        None,
        &GraphTraverseOptions { direction: "out".into(), edge_types: vec!["calls".into()], depth: 1, ..Default::default() },
    );
    assert!(!t_out.fallback_used, "{t_out:#?}");
    assert!(t_out.edges.iter().any(|e| e.dst == id2 && e.resolved_by == "compiler" && e.confidence == 1.0));
    // External ref (K_EXT) has no visible target: decoy `externalThing` must NOT be reached.
    let decoy_id = t_out
        .nodes
        .iter()
        .find(|n| n.name == "externalThing")
        .map(|n| n.id.clone());
    assert!(decoy_id.is_none(), "external compiler key must not reach same-name decoy: {t_out:#?}");
}

#[test]
fn compiler_external_and_acl_hidden_never_fall_back_to_name_heuristic() {
    // Add a cross-repo target in beta and a cross-repo caller in alpha referencing it.
    let mut specs = compiler_base_specs();
    let beta_target = FileGraph {
        nodes: vec![cn("beta_only_fn", "beta_only_fn", SymbolKind::Fn, 2, 4)],
        refs: Vec::new(),
        imports: Vec::new(),
    };
    let beta_key = "scip-rust cargo beta_pkg 0.1.0 src/b.rs/beta_only_fn#";
    let alpha_xcall = cn("alpha_caller", "alpha_caller", SymbolKind::Fn, 1, 10);
    let cross_graph = FileGraph {
        nodes: vec![alpha_xcall, cn("beta_only_fn", "beta_only_fn", SymbolKind::Fn, 12, 14)],
        refs: vec![
            cr(RefKind::Call, "beta_only_fn", Some(0), None, 4), // -> beta key (cross repo)
            cr(RefKind::Call, "beta_only_fn", Some(0), None, 5), // -> local decoy compiler key (same file node 1!)
            cr(RefKind::Call, "beta_only_fn", Some(0), None, 6), // -> ACL-hidden key? tested below via K_SEC
        ],
        imports: Vec::new(),
    };
    let local_decoy_key = "scip-rust cargo mypkg 0.1.0 src/x.rs/beta_only_fn#";
    let cross_cd = CompilerDoc {
        node_keys: vec![String::new(), local_decoy_key.to_string()],
        ref_keys: vec![beta_key.to_string(), local_decoy_key.to_string(), K_HELPER.to_string()],
    };
    specs.push(CompSpec::new("beta", "src/b.rs", beta_target, Some(CompilerDoc {
        node_keys: vec![beta_key.to_string()],
        ref_keys: Vec::new(),
    })));
    specs.push(CompSpec::new("alpha", "src/x.rs", cross_graph, Some(cross_cd)));

    let (_d, eng) = eng_from_specs(&specs);
    let x_doc_sel = GraphSelector::by_ref("alpha:src/x.rs:1-10");

    // Scope=all: cross-repo ref line 4 resolves to beta target via compiler.
    let all_out = eng.graph_traverse(
        std::slice::from_ref(&x_doc_sel),
        None,
        &GraphTraverseOptions {
            direction: "out".into(),
            edge_types: vec!["calls".into()],
            scope: "all".into(),
            depth: 1,
            ..Default::default()
        },
    );
    let beta_dst: Vec<_> = all_out.edges.iter().filter(|e| e.path == "src/x.rs" && e.line == 4).collect();
    assert_eq!(beta_dst.len(), 1, "{all_out:#?}");
    assert_eq!(beta_dst[0].resolved_by, "compiler");
    assert_eq!(beta_dst[0].confidence, 1.0);
    assert_eq!(all_out.nodes.iter().find(|n| n.id == beta_dst[0].dst).unwrap().repo, "beta");

    // Direct resolve_ref: allowed={alpha} (repo-scoped target allowed set) rejects cross-repo beta
    // compiler target and must NOT fall back to local same-name decoy node 1. Scope=all allowed=None finds beta.
    let mut cctx = GraphCtx::new(&eng);
    let xdoc_c = cctx.doc_at("alpha", "src/x.rs").unwrap();
    let xr0 = xdoc_c.graph.as_ref().unwrap().refs[0].clone();
    let scoped_repo = cctx.resolve_ref(&xdoc_c, 0, &xr0, &Some(HashSet::from(["alpha".to_string()])), false, true, "repo");
    assert!(scoped_repo.is_empty(), "disallowed cross-repo compiler key returns no target: {scoped_repo:?}");
    let scoped_all = cctx.resolve_ref(&xdoc_c, 0, &xr0, &None, true, true, "all");
    assert_eq!(scoped_all.len(), 1);
    assert_eq!(scoped_all[0].1, "compiler");
    let beta_key_id = eng.graph_resolve(&GraphSelector::by_compiler(beta_key), None, 5).symbol.unwrap().id;
    assert_eq!(cctx.symbol_node(&scoped_all[0].0).unwrap().id, beta_key_id);

    // ACL-hidden target: hide beta repo in overlay view; compiler key K_HELPER (alpha, visible) vs beta_key (hidden).
    // Also make a ref in alpha/src/x.rs pointing to K_HELPER which we then shadow away in another view.
    let over_acl = Engine::open_over(
        &eng,
        &[],
        Visibility {
            hidden: HashSet::new(),
            allow: Some(std::sync::Arc::new(|r: &str| r == "alpha")),
        },
    )
    .unwrap();
    let sel_beta = GraphSelector::by_compiler(beta_key);
    let r_acl = over_acl.graph_resolve(&sel_beta, Some("alpha"), 5);
    assert!(!r_acl.resolved, "ACL-hidden compiler target never resolves on restricted view");
    let beta_node_id_on_base = eng.graph_resolve(&sel_beta, None, 5).symbol.unwrap().id;
    assert!(!over_acl
        .graph_resolve(&GraphSelector::by_id(&beta_node_id_on_base), Some("alpha"), 5)
        .resolved);

    // Ref with hidden compiler target: direct resolve_ref under allowed={alpha} returns [] (no heuristic fallback
    // to the local `beta_only_fn` decoy node 1 in the same file, which dynamic name search would find).
    let mut ctx = GraphCtx::new(&over_acl);
    let xdoc = ctx.doc_at("alpha", "src/x.rs").unwrap();
    let xr = &xdoc.graph.as_ref().unwrap().refs[0];
    let out_hidden = ctx.resolve_ref(&xdoc, 0, xr, &Some(HashSet::from(["alpha".to_string()])), true, true, "acl");
    assert!(out_hidden.is_empty(), "hidden compiler target returns no target, got {out_hidden:?}");
    // Contrast: same ref slot WITHOUT compiler key would find a target dynamically (node 1 local decoy or heuristic).
    let xdoc_dyn = xdoc.clone_shallow_without_compiler();
    let out_dyn = ctx.resolve_ref_uncached(&xdoc_dyn, 0, xr, &Some(HashSet::from(["alpha".to_string()])), true, true);
    assert!(!out_dyn.is_empty(), "fixture sanity: dynamic path would find a same-name candidate");
}

trait ShallowComp {
    fn clone_shallow_without_compiler(&self) -> DocData;
}
impl ShallowComp for Arc<DocData> {
    fn clone_shallow_without_compiler(&self) -> DocData {
        DocData {
            si: self.si,
            docid: self.docid,
            repo: self.repo.clone(),
            path: self.path.clone(),
            lang: self.lang,
            has_graph: self.has_graph,
            graph: self.graph.clone(),
            qnames: self.qnames.clone(),
            containers: self.containers.clone(),
            ids: self.ids.clone(),
            outline: self.outline.clone(),
            legacy_qnames: self.legacy_qnames.clone(),
            legacy_ids: self.legacy_ids.clone(),
            legacy_sigs: self.legacy_sigs.clone(),
            legacy_params: self.legacy_params.clone(),
            compiler: None,
        }
    }
}

const K_DUP: &str = "scip-rust cargo dup_pkg 0.1.0 src/lib.rs/dup_sym#";

fn strip_took_tr(mut r: GraphTraverseResult) -> GraphTraverseResult {
    r.took_ms = 0;
    r
}

fn strip_took_rs(mut r: GraphResolveResult) -> GraphResolveResult {
    r.took_ms = 0;
    r
}

#[test]
fn compiler_multiple_exact_targets_and_cache_determinism() {
    let d1 = FileGraph {
        nodes: vec![cn("dup_sym", "dup_sym", SymbolKind::Fn, 2, 4)],
        refs: Vec::new(),
        imports: Vec::new(),
    };
    let mut d2 = d1.clone();
    d2.nodes[0].start_line = 6;
    d2.nodes[0].end_line = 9;
    let c = FileGraph {
        nodes: vec![cn("caller", "caller", SymbolKind::Fn, 1, 12)],
        refs: vec![cr(RefKind::Call, "dup_sym", Some(0), None, 3)],
        imports: Vec::new(),
    };
    let specs = vec![
        CompSpec::new("alpha", "src/d1.rs", d1, Some(CompilerDoc {
            node_keys: vec![K_DUP.to_string()],
            ref_keys: Vec::new(),
        })),
        CompSpec::new("alpha", "src/d2.rs", d2, Some(CompilerDoc {
            node_keys: vec![K_DUP.to_string()],
            ref_keys: Vec::new(),
        })),
        CompSpec::new("alpha", "src/c.rs", c, Some(CompilerDoc {
            node_keys: vec![String::new()],
            ref_keys: vec![K_DUP.to_string()],
        })),
    ];
    let (_d, eng) = eng_from_specs(&specs);

    // Selector keeps multiple exact targets as ambiguous candidates, never guesses.
    let r = eng.graph_resolve(&GraphSelector::by_compiler(K_DUP), None, 10);
    assert!(r.ambiguous && !r.resolved && r.symbol.is_none(), "{r:?}");
    assert_eq!(r.total, 2);
    assert_eq!(r.candidates.len(), 2);
    assert!(eng.graph_id_index.get().is_none());

    // Narrowing filter disambiguates.
    let r_one = eng.graph_resolve(&GraphSelector::by_compiler(K_DUP).at_path("src/d2.rs"), None, 10);
    assert!(r_one.resolved && r_one.symbol.as_ref().unwrap().path == "src/d2.rs");

    // Ref resolution returns ALL exact visible targets in deterministic order and caches them.
    let mut ctx = GraphCtx::new(&eng);
    let cdoc = ctx.doc_at("alpha", "src/c.rs").unwrap();
    let cr0 = cdoc.graph.as_ref().unwrap().refs[0].clone();
    let first = ctx.resolve_ref(&cdoc, 0, &cr0, &None, true, false, "all");
    assert_eq!(first.len(), 2, "both exact visible targets returned: {first:?}");
    assert!(first[0].0 < first[1].0, "deterministic NodeKey sort order");
    assert!(first.iter().all(|(_, by, conf)| by == "compiler" && *conf == 1.0));
    for _ in 0..5 {
        let again = ctx.resolve_ref(&cdoc, 0, &cr0, &None, true, false, "all");
        assert!(Arc::ptr_eq(&first, &again), "repeat resolve_ref reuses cached Arc");
    }
    // Fresh context with different allowed scope must not cross-contaminate cache.
    let ctx2_res = {
        let mut ctx2 = GraphCtx::new(&eng);
        ctx2.resolve_ref(&cdoc, 0, &cr0, &Some(HashSet::from(["alpha".to_string()])), false, false, "other")
    };
    assert_eq!(ctx2_res.as_ref(), first.as_ref());

    // Outgoing traversal reaches both exact targets without heuristic.
    let tr = eng.graph_traverse(
        &[GraphSelector::by_ref("alpha:src/c.rs:1-12")],
        None,
        &GraphTraverseOptions {
            direction: "out".into(),
            edge_types: vec!["calls".into()],
            depth: 1,
            scope: "all".into(),
            ..Default::default()
        },
    );
    assert!(!tr.fallback_used);
    assert!(tr.edges.len() >= 2 && tr.edges.iter().all(|e| e.resolved_by == "compiler" && e.confidence == 1.0), "{tr:#?}");
    let hit_paths: BTreeSet<&str> = tr.nodes.iter().map(|n| n.path.as_str()).collect();
    assert!(hit_paths.contains("src/d1.rs") && hit_paths.contains("src/d2.rs"));

    // Pagination determinism on repeated compiler-resolved references (use overload fixture).
    let (_d2, eng2) = eng_from_specs(&compiler_base_specs());
    let oid = eng2.graph_resolve(&GraphSelector::by_compiler(K_OVER_2), None, 5).symbol.unwrap().id;
    let full = eng2.graph_references(&GraphSelector::by_compiler(K_OVER_2), None, &GraphReferenceOptions {
        limit: 100, ..Default::default()
    });
    for off in 0..full.total {
        let p1 = eng2.graph_references(&GraphSelector::by_compiler(K_OVER_2), None, &GraphReferenceOptions {
            limit: 1, offset: off, ..Default::default()
        });
        let cold_eng = Engine::open(_d2.path()).unwrap();
        let p_cold = cold_eng.graph_references(&GraphSelector::by_compiler(K_OVER_2), None, &GraphReferenceOptions {
            limit: 1, offset: off, ..Default::default()
        });
        assert_eq!(strip_took(p1.clone()), strip_took(p_cold), "compiler page offset {off} cold vs warm");
        assert_eq!(p1.references.as_slice(), &full.references[off..off + 1]);
    }
    let _ = oid;
}

#[test]
fn compiler_malformed_alignment_and_empty_keys_safe() {
    // a) Short node_keys (len 1 != nodes 2): posting exists for index 0 but alignment invalid.
    let g_short = FileGraph {
        nodes: vec![cn("short_tgt", "short_tgt", SymbolKind::Fn, 2, 4), cn("other", "other", SymbolKind::Fn, 6, 8)],
        refs: Vec::new(),
        imports: Vec::new(),
    };
    // b) Long node_keys (len 3 != nodes 1): posting at node_idx 2 out of graph bounds.
    let g_long = FileGraph {
        nodes: vec![cn("long_tgt", "long_tgt", SymbolKind::Fn, 2, 4)],
        refs: Vec::new(),
        imports: Vec::new(),
    };
    // c) Source with ref_keys misaligned (len 2 != refs 1) and source with no CompilerDoc.
    let g_src_mis = FileGraph {
        nodes: vec![cn("cfn", "cfn", SymbolKind::Fn, 1, 20)],
        refs: vec![cr(RefKind::Call, "short_tgt", Some(0), None, 5)],
        imports: Vec::new(),
    };
    let mut r_src2 = cr(RefKind::Call, "short_tgt", Some(0), None, 6);
    r_src2.name = "short_tgt".to_string();
    let mut g_src_empty_cd = g_src_mis.clone();
    g_src_empty_cd.refs = vec![r_src2];

    let specs = vec![
        CompSpec::new("alpha", "src/short.rs", g_short, Some(CompilerDoc {
            node_keys: vec!["scip short key".to_string()],
            ref_keys: Vec::new(),
        })),
        CompSpec::new("alpha", "src/long.rs", g_long, Some(CompilerDoc {
            node_keys: vec!["".to_string(), "".to_string(), "scip tail oob key".to_string()],
            ref_keys: Vec::new(),
        })),
        CompSpec::new("alpha", "src/mis_ref.rs", g_src_mis, Some(CompilerDoc {
            node_keys: vec![String::new()],
            ref_keys: vec!["scip short key".to_string(), K_OVER_1.to_string()],
        })),
        CompSpec::new("alpha", "src/no_comp.rs", g_src_empty_cd, None),
    ];
    let (_d, eng) = eng_from_specs(&specs);

    // Malformed target postings must never resolve via compiler selector, never panic.
    for key in ["scip short key", "scip tail oob key"] {
        let r = eng.graph_resolve(&GraphSelector::by_compiler(key), None, 10);
        assert!(!r.resolved, "misaligned compiler node must be rejected: {key}");
        assert_eq!(r.candidates.len(), 0);
    }

    // Target doc itself has malformed node_keys -> compiler_node_key None for every node.
    {
        let mut cctx0 = GraphCtx::new(&eng);
        let sdoc = cctx0.doc_at("alpha", "src/short.rs").unwrap();
        assert!(sdoc.compiler_node_key(0).is_none());
        assert_eq!(sdoc.compiler_ref_key(0), "");
    }

    // Source with misaligned ref_keys uses dynamic path (compiler_ref_key == "" despite non-empty entry at 0).
    let mut ctx2 = GraphCtx::new(&eng);
    let mdoc2 = ctx2.doc_at("alpha", "src/mis_ref.rs").unwrap();
    assert_eq!(mdoc2.compiler_ref_key(0), "");
    let mref = mdoc2.graph.as_ref().unwrap().refs[0].clone();
    let out_mis = ctx2.resolve_ref(&mdoc2, 0, &mref, &Some(HashSet::from(["alpha".to_string()])), false, false, "m");
    assert!(out_mis.iter().all(|(_, by, _)| by != "compiler"), "unaligned ref_keys must not produce compiler edges: {out_mis:?}");

    // Source with no compiler facts: compiler_ref_key empty, dynamic path only.
    let mut ctx3 = GraphCtx::new(&eng);
    let ndoc = ctx3.doc_at("alpha", "src/no_comp.rs").unwrap();
    assert!(ndoc.compiler.is_none());
    assert_eq!(ndoc.compiler_ref_key(0), "");
}

fn snapshot_compiler_queries(eng: &Engine) -> (Vec<GraphResolveResult>, Vec<GraphReferenceResult>, Vec<GraphTraverseResult>) {
    let keys = [K_OVER_2, K_HELPER, K_TRAIT_RUN];
    let mut res = Vec::new();
    let mut refs = Vec::new();
    for k in keys {
        let sel = GraphSelector::by_compiler(k);
        res.push(eng.graph_resolve(&sel, None, 5));
        refs.push(eng.graph_references(&sel, None, &GraphReferenceOptions {
            limit: 1, offset: 0, ..Default::default()
        }));
        refs.push(eng.graph_references(&sel, None, &GraphReferenceOptions {
            limit: 100, offset: 0, ..Default::default()
        }));
    }
    let caller_sel = GraphSelector::by_ref("alpha:src/caller.rs:1-25");
    let traversals = vec![
        eng.graph_traverse(
            std::slice::from_ref(&caller_sel),
            None,
            &GraphTraverseOptions {
                direction: "out".into(), edge_types: vec!["calls".into(), "inheritance".into()], depth: 1, ..Default::default()
            },
        ),
        eng.graph_traverse(
            &[GraphSelector::by_compiler(K_HELPER)],
            None,
            &GraphTraverseOptions {
                direction: "in".into(), edge_types: vec!["calls".into()], depth: 1, ..Default::default()
            },
        ),
    ];
    (res, refs, traversals)
}

fn assert_snap_eq(
    a: &(Vec<GraphResolveResult>, Vec<GraphReferenceResult>, Vec<GraphTraverseResult>),
    b: &(Vec<GraphResolveResult>, Vec<GraphReferenceResult>, Vec<GraphTraverseResult>),
) {
    assert_eq!(a.0.iter().map(|x| strip_took_rs(x.clone())).collect::<Vec<_>>(), b.0.iter().map(|x| strip_took_rs(x.clone())).collect::<Vec<_>>(), "resolve results differ");
    assert_eq!(a.1.iter().map(|x| strip_took(x.clone())).collect::<Vec<_>>(), b.1.iter().map(|x| strip_took(x.clone())).collect::<Vec<_>>(), "reference results differ");
    assert_eq!(a.2.iter().map(|x| strip_took_tr(x.clone())).collect::<Vec<_>>(), b.2.iter().map(|x| strip_took_tr(x.clone())).collect::<Vec<_>>(), "traverse results differ");
}

#[test]
fn compiler_old_shards_fall_back_to_dynamic_resolution() {
    let specs = compiler_base_specs();
    let (dir, _fresh) = eng_from_specs(&specs);
    let old_root = tempfile::tempdir().unwrap();
    strip_compiler_sections(&dir.path().join("shards"), &old_root.path().join("shards"));
    let old_eng = Engine::open(old_root.path()).unwrap();

    let plain_specs: Vec<CompSpec> = specs
        .into_iter()
        .map(|mut s| {
            s.compiler = None;
            s
        })
        .collect();
    let (_pdir, plain_eng) = eng_from_specs(&plain_specs);

    for (si, docid, _) in old_eng.shard_set().visible_iter() {
        assert!(!old_eng.shard_set().has_compiler(si, docid));
        assert!(old_eng.shard_set().compiler_doc(si, docid).is_none());
    }
    assert!(old_eng.shard_set().compiler_symbol_postings(K_OVER_2).is_empty());
    assert!(!old_eng
        .graph_resolve(&GraphSelector::by_compiler(K_OVER_2), None, 5)
        .resolved);

    // Dynamic resolution on old shards equals shards written with compiler=None.
    assert_snap_eq(&snapshot_compiler_queries(&old_eng), &snapshot_compiler_queries(&plain_eng));
}

#[test]
fn compiler_compaction_and_spill_preserve_results() {
    let mut base = compiler_base_specs();
    base[2].compress_compiler = false; // raw compiler slot alongside zstd slots
    let extra = CompSpec::new(
        "alpha",
        "src/extra.rs",
        FileGraph {
            nodes: vec![cn("extra_caller", "extra_caller", SymbolKind::Fn, 1, 10)],
            refs: vec![cr(RefKind::Call, "helper", Some(0), None, 4)],
            imports: Vec::new(),
        },
        Some(CompilerDoc {
            node_keys: vec![String::new()],
            ref_keys: vec![K_HELPER.to_string()],
        }),
    );

    // 1) Compaction across 4 separate shards with a pre-existing tombstone.
    let root = tempfile::tempdir().unwrap();
    let shards = root.path().join("shards");
    let repos = vec!["alpha".to_string()];
    write_comp_shard(&shards, &base[0..1], &repos, None);
    write_comp_shard(&shards, &base[1..2], &repos, None);
    write_comp_shard(&shards, &base[2..3], &repos, None);
    write_comp_shard(&shards, std::slice::from_ref(&extra), &repos, None);

    {
        let mut s = ShardSet::open_dir(&shards).unwrap();
        assert_eq!(s.shards().len(), 4);
        let (si, d) = s.locate("alpha", "src/extra.rs").unwrap();
        s.delete_docs(si, &[d]).unwrap();
    }
    let eng_pre = Engine::open(root.path()).unwrap();
    let pre_snap = snapshot_compiler_queries(&eng_pre);

    let mut mset = ShardSet::open_dir(&shards).unwrap();
    mset.merge(&shards, 1).unwrap();
    assert_eq!(mset.shards().len(), 1, "compacted to one compound shard");
    let mut found_comp_docs = 0;
    for (si, docid, _) in mset.visible_iter() {
        if mset.has_compiler(si, docid) {
            assert!(mset.compiler_doc(si, docid).is_some());
            found_comp_docs += 1;
        }
    }
    assert_eq!(found_comp_docs, 3, "three surviving compiler docs preserved through merge");
    assert!(!mset.compiler_symbol_postings(K_HELPER).is_empty());
    assert!(mset.locate("alpha", "src/extra.rs").is_none(), "tombstone applied by merge");
    let eng_post = Engine::from_shard_set(mset);
    let post_snap = snapshot_compiler_queries(&eng_post);
    assert_snap_eq(&pre_snap, &post_snap);

    // 2) Forced spill writer vs unspilled writer -> identical bytes and query results.
    let mut all_specs: Vec<CompSpec> = Vec::new();
    for item in &base {
        all_specs.push(CompSpec {
            repo: item.repo,
            path: item.path,
            graph: item.graph.clone(),
            compiler: item.compiler.clone(),
            compress_compiler: item.compress_compiler,
        });
    }
    all_specs.push(CompSpec {
        repo: extra.repo,
        path: extra.path,
        graph: extra.graph.clone(),
        compiler: extra.compiler.clone(),
        compress_compiler: false,
    });
    let spill_root = tempfile::tempdir().unwrap();
    let unspill_root = tempfile::tempdir().unwrap();
    write_comp_shard(&spill_root.path().join("shards"), &all_specs, &repos, Some((128, 2)));
    write_comp_shard(&unspill_root.path().join("shards"), &all_specs, &repos, None);

    let sp_files: Vec<_> = std::fs::read_dir(spill_root.path().join("shards"))
        .unwrap().flatten().filter(|e| e.path().extension().and_then(|x| x.to_str()) == Some("cidx")).collect();
    let unsp_files: Vec<_> = std::fs::read_dir(unspill_root.path().join("shards"))
        .unwrap().flatten().filter(|e| e.path().extension().and_then(|x| x.to_str()) == Some("cidx")).collect();
    assert_eq!(sp_files.len(), 1);
    assert_eq!(unsp_files.len(), 1);
    assert_eq!(std::fs::read(sp_files[0].path()).unwrap(), std::fs::read(unsp_files[0].path()).unwrap(), "spilled shard byte-identical to unspilled shard");

    let eng_spill = Engine::open(spill_root.path()).unwrap();
    let eng_unspill = Engine::open(unspill_root.path()).unwrap();
    assert_snap_eq(&snapshot_compiler_queries(&eng_spill), &snapshot_compiler_queries(&eng_unspill));
}

#[test]
fn compiler_cross_package_refs_same_repo_precise() {
    // Two packages in the same repo (`packages/a`, `packages/b`): compiler keys carry package identity.
    let key_b_fn = "scip-typescript npm pkg-b 2.0.0 packages/b/src/mod.ts/ExportedFn#";
    let key_a_caller_type = "scip-typescript npm pkg-b 2.0.0 packages/b/src/mod.ts/BConfig#";
    let a_graph = FileGraph {
        nodes: vec![cn("runA", "runA", SymbolKind::Fn, 2, 6)],
        refs: vec![
            cr(RefKind::Call, "ExportedFn", Some(0), None, 3),
            cr(RefKind::Type, "BConfig", Some(0), None, 4),
        ],
        imports: Vec::new(),
    };
    let a_cd = CompilerDoc {
        node_keys: vec![String::new()],
        ref_keys: vec![key_b_fn.to_string(), key_a_caller_type.to_string()],
    };
    let b_graph = FileGraph {
        nodes: vec![
            cn("ExportedFn", "ExportedFn", SymbolKind::Fn, 1, 3),
            cn("BConfig", "BConfig", SymbolKind::Struct, 5, 9),
        ],
        refs: Vec::new(),
        imports: Vec::new(),
    };
    let b_cd = CompilerDoc {
        node_keys: vec![key_b_fn.to_string(), key_a_caller_type.to_string()],
        ref_keys: Vec::new(),
    };
    let (_d, eng) = eng_from_specs(&[
        CompSpec::new("mono", "packages/a/src/a.ts", a_graph, Some(a_cd)),
        CompSpec::new("mono", "packages/b/src/mod.ts", b_graph, Some(b_cd)),
    ]);

    // scope="repo" (default) still crosses package boundaries via compiler identity.
    let r_fn = eng.graph_references(&GraphSelector::by_compiler(key_b_fn), None, &GraphReferenceOptions {
        scope: "repo".into(),
        ..Default::default()
    });
    assert_eq!(r_fn.total, 1, "{r_fn:?}");
    assert_eq!(r_fn.references[0].path, "packages/a/src/a.ts");
    assert_eq!(r_fn.references[0].line, 3);
    assert_eq!(r_fn.references[0].resolved_by, "compiler");
    assert_eq!(r_fn.references[0].confidence, 1.0);
    assert!(!r_fn.fallback_used);

    let r_ty = eng.graph_references(&GraphSelector::by_compiler(key_a_caller_type), None, &GraphReferenceOptions {
        ref_kinds: vec!["type".to_string()],
        ..Default::default()
    });
    assert_eq!(r_ty.total, 1);
    assert_eq!(r_ty.references[0].line, 4);
    assert_eq!(r_ty.references[0].resolved_by, "compiler");
}

const K_REV_TGT: &str = "scip-rust cargo revpkg 1.0.0 src/target.rs/target_actual_name#";
const K_REV_OTHER: &str = "scip-rust cargo revpkg 1.0.0 src/target.rs/other_fn#";

fn reverse_ref_fixture() -> Vec<CompSpec> {
    let tgt_graph = FileGraph {
        nodes: vec![
            cn("target_actual_name", "target_actual_name", SymbolKind::Fn, 2, 4),
            cn("other_fn", "other_fn", SymbolKind::Fn, 6, 8),
        ],
        refs: Vec::new(),
        imports: Vec::new(),
    };
    let s1_graph = FileGraph {
        nodes: vec![cn("caller_one", "caller_one", SymbolKind::Fn, 1, 20)],
        refs: vec![
            cr(RefKind::Call, "zz_alias_display_a", Some(0), None, 3),
            cr(RefKind::Call, "totally_unrelated_token", Some(0), None, 5),
            cr(RefKind::Call, "zz_alias_display_a", Some(0), None, 7),
        ],
        imports: Vec::new(),
    };
    let s2_graph = FileGraph {
        nodes: vec![cn("caller_two", "caller_two", SymbolKind::Fn, 1, 20)],
        refs: vec![
            cr(RefKind::Call, "target_actual_name", Some(0), None, 4),
            cr(RefKind::Call, "target_actual_name", Some(0), None, 9),
        ],
        imports: Vec::new(),
    };
    let s3_graph = FileGraph {
        nodes: vec![cn("caller_dyn", "caller_dyn", SymbolKind::Fn, 1, 20)],
        refs: vec![cr(RefKind::Call, "target_actual_name", Some(0), None, 6)],
        imports: vec![GraphImport {
            module: "crate::target".to_string(),
            imported_name: "target_actual_name".to_string(),
            local_alias: "target_actual_name".to_string(),
            line: 1,
            col: 0,
            flags: 0,
        }],
    };
    vec![
        CompSpec::new("alpha", "src/target.rs", tgt_graph, Some(CompilerDoc {
            node_keys: vec![K_REV_TGT.to_string(), K_REV_OTHER.to_string()],
            ref_keys: Vec::new(),
        })),
        CompSpec::new("alpha", "src/s1.rs", s1_graph, Some(CompilerDoc {
            node_keys: vec![String::new()],
            ref_keys: vec![K_REV_TGT.to_string(), K_REV_TGT.to_string(), K_REV_TGT.to_string()],
        })),
        CompSpec::new("alpha", "src/s2.rs", s2_graph, Some(CompilerDoc {
            node_keys: vec![String::new()],
            ref_keys: vec![K_REV_TGT.to_string(), K_REV_OTHER.to_string()],
        })),
        CompSpec::new("alpha", "src/s3_dyn.rs", s3_graph, None),
    ]
}

#[test]
fn compiler_ref_reverse_discovers_renamed_refs_and_dedups_dynamic_legs() {
    let (_d, eng) = eng_from_specs(&reverse_ref_fixture());
    let sel = GraphSelector::by_compiler(K_REV_TGT);
    let rr = eng.graph_references(&sel, None, &GraphReferenceOptions {
        limit: 50, ..Default::default()
    });
    assert!(rr.resolved && !rr.truncated && !rr.fallback_used, "{rr:#?}");
    assert_eq!(rr.legacy_candidate_files, 0);
    assert_eq!(rr.total, 5, "3 hidden-name refs from s1 + 1 deduped from s2 + 1 dynamic from s3: {rr:#?}");
    assert_eq!(rr.returned, 5);

    let mut comp_sites: Vec<(String, u32)> = rr
        .references
        .iter()
        .filter(|r| r.resolved_by == "compiler")
        .map(|r| (r.path.clone(), r.line))
        .collect();
    comp_sites.sort();
    assert_eq!(
        comp_sites,
        vec![
            ("src/s1.rs".to_string(), 3),
            ("src/s1.rs".to_string(), 5),
            ("src/s1.rs".to_string(), 7),
            ("src/s2.rs".to_string(), 4),
        ]
    );
    assert!(rr.references.iter().filter(|r| r.resolved_by == "compiler").all(|r| r.confidence == 1.0));
    let dyn_hits: Vec<_> = rr.references.iter().filter(|r| r.resolved_by != "compiler").collect();
    assert_eq!(dyn_hits.len(), 1);
    assert_eq!(dyn_hits[0].path, "src/s3_dyn.rs");
    assert_eq!(dyn_hits[0].line, 6);
    assert!(rr.references.iter().all(|r| !(r.path == "src/s2.rs" && r.line == 9)));

    let other_refs = eng.graph_references(&GraphSelector::by_compiler(K_REV_OTHER), None, &GraphReferenceOptions::default());
    assert_eq!(other_refs.total, 1, "{other_refs:#?}");
    assert_eq!(other_refs.references[0].path, "src/s2.rs");
    assert_eq!(other_refs.references[0].line, 9);
    assert_eq!(other_refs.references[0].resolved_by, "compiler");

    for _ in 0..5 {
        let rep = eng.graph_references(&sel, None, &GraphReferenceOptions {
            limit: 50, ..Default::default()
        });
        assert_eq!(strip_took(rep), strip_took(rr.clone()));
    }
    let cold = Engine::open(_d.path()).unwrap();
    let mut offset = 0;
    let mut seen_pages = Vec::new();
    loop {
        let page = eng.graph_references(&sel, None, &GraphReferenceOptions {
            limit: 2, offset, ..Default::default()
        });
        let cold_page = cold.graph_references(&sel, None, &GraphReferenceOptions {
            limit: 2, offset, ..Default::default()
        });
        assert_eq!(strip_took(page.clone()), strip_took(cold_page));
        assert_eq!(page.total, 5);
        seen_pages.extend(page.references.clone());
        if !page.has_more {
            assert_eq!(page.next_offset, None);
            break;
        }
        offset = page.next_offset.unwrap();
    }
    assert_eq!(seen_pages, rr.references);
}

#[test]
fn compiler_ref_reverse_multiple_shared_key_nodes_filter_to_current_target() {
    let k_t1 = "scip-rust cargo m 1.0.0 src/a.rs/impl1#f().";
    let k_t2 = "scip-rust cargo m 1.0.0 src/b.rs/impl2#f().";
    let g_a = FileGraph {
        nodes: vec![cn("f", "A::f", SymbolKind::Method, 2, 5)],
        refs: Vec::new(),
        imports: Vec::new(),
    };
    let g_b = FileGraph {
        nodes: vec![cn("f", "B::f", SymbolKind::Method, 3, 6)],
        refs: Vec::new(),
        imports: Vec::new(),
    };
    let g_src = FileGraph {
        nodes: vec![cn("caller", "caller", SymbolKind::Fn, 1, 20)],
        refs: vec![
            cr(RefKind::Call, "method_alias_x", Some(0), None, 3),
            cr(RefKind::Call, "method_alias_x", Some(0), None, 8),
        ],
        imports: Vec::new(),
    };
    let specs = vec![
        CompSpec::new("alpha", "src/a.rs", g_a, Some(CompilerDoc { node_keys: vec![k_t1.into()], ref_keys: vec![] })),
        CompSpec::new("alpha", "src/b.rs", g_b, Some(CompilerDoc { node_keys: vec![k_t2.into()], ref_keys: vec![] })),
        CompSpec::new("alpha", "src/s.rs", g_src, Some(CompilerDoc {
            node_keys: vec![String::new()],
            ref_keys: vec![k_t1.into(), k_t2.into()],
        })),
    ];
    let (_d, eng) = eng_from_specs(&specs);
    let t1_id = eng.graph_resolve(&GraphSelector::by_compiler(k_t1), None, 5).symbol.unwrap().id;
    let t2_id = eng.graph_resolve(&GraphSelector::by_compiler(k_t2), None, 5).symbol.unwrap().id;

    let r1 = eng.graph_references(&GraphSelector::by_id(&t1_id), None, &GraphReferenceOptions::default());
    assert_eq!(r1.total, 1, "only ref with k_t1 returned for t1: {r1:#?}");
    assert_eq!(r1.references[0].line, 3);
    assert_eq!(r1.references[0].resolved_by, "compiler");

    let r2 = eng.graph_references(&GraphSelector::by_id(&t2_id), None, &GraphReferenceOptions::default());
    assert_eq!(r2.total, 1);
    assert_eq!(r2.references[0].line, 8);

    let tr = eng.graph_traverse(
        &[GraphSelector::by_id(&t1_id)],
        None,
        &GraphTraverseOptions { direction: "in".into(), edge_types: vec!["calls".into()], ..Default::default() },
    );
    assert_eq!(tr.edges.len(), 1, "{tr:#?}");
    assert_eq!(tr.edges[0].dst, t1_id);
    assert_eq!(tr.edges[0].line, 3);
    assert_eq!(tr.edges[0].resolved_by, "compiler");
    assert_eq!(tr.edges[0].confidence, 1.0);
}

#[test]
fn compiler_ref_reverse_scopes_acl_overlay_and_deletion() {
    // Target K_SEC_T in repo alpha; callers in alpha (renamed ref) and beta (renamed ref).
    let k_sec_t = "scip-rust cargo sect 1.0.0 src/sec.rs/sec_target#";
    let t_spec = CompSpec::new("alpha", "src/sec.rs", FileGraph {
        nodes: vec![cn("sec_target", "sec_target", SymbolKind::Fn, 2, 4)],
        refs: Vec::new(),
        imports: Vec::new(),
    }, Some(CompilerDoc { node_keys: vec![k_sec_t.into()], ref_keys: vec![] }));
    let mk_caller = |name: &'static str, line: u32| FileGraph {
        nodes: vec![cn(name, name, SymbolKind::Fn, 1, 20)],
        refs: vec![cr(RefKind::Call, "alias_not_target_name", Some(0), None, line)],
        imports: Vec::new(),
    };
    let a_spec = CompSpec::new("alpha", "src/a_caller.rs", mk_caller("a_caller", 5), Some(CompilerDoc {
        node_keys: vec![String::new()],
        ref_keys: vec![k_sec_t.into()],
    }));
    let b_spec = CompSpec::new("beta", "src/b_caller.rs", mk_caller("b_caller", 7), Some(CompilerDoc {
        node_keys: vec![String::new()],
        ref_keys: vec![k_sec_t.into()],
    }));
    let (dir, _b) = eng_from_specs(&[t_spec, a_spec, b_spec]);
    let base = Engine::open(dir.path()).unwrap();
    let sel = GraphSelector::by_compiler(k_sec_t);

    let all = base.graph_references(&sel, None, &GraphReferenceOptions { scope: "all".into(), ..Default::default() });
    assert_eq!(all.total, 2, "alpha + beta callers via exact postings: {all:#?}");
    assert!(all.references.iter().all(|r| r.resolved_by == "compiler"));

    // scope=repo restricts source_repos to target repo alpha -> beta caller excluded by compiler leg scope filter.
    let repo_scoped = base.graph_references(&sel, None, &GraphReferenceOptions { scope: "repo".into(), ..Default::default() });
    assert_eq!(repo_scoped.total, 1);
    assert_eq!(repo_scoped.references[0].repo, "alpha");
    assert_eq!(repo_scoped.references[0].line, 5);

    // Overlay shadows alpha caller with a version that drops the ref, and ACL hides beta repo.
    let upper = tempfile::tempdir().unwrap();
    let ov_graph = FileGraph {
        nodes: vec![cn("a_caller", "a_caller", SymbolKind::Fn, 1, 20)],
        refs: Vec::new(), // no refs anymore
        imports: Vec::new(),
    };
    let ov_spec = CompSpec::new("alpha", "src/a_caller.rs", ov_graph, Some(CompilerDoc {
        node_keys: vec![String::new()],
        ref_keys: Vec::new(),
    }));
    write_comp_shard(&upper.path().join("shards"), std::slice::from_ref(&ov_spec), &["alpha".to_string()], None);

    let over = Engine::open_over(
        &base,
        &[upper.path().join("shards")],
        Visibility {
            hidden: HashSet::new(),
            allow: Some(std::sync::Arc::new(|r: &str| r != "beta")),
        },
    )
    .unwrap();
    // Shadowed base caller excluded from is_live -> compiler_ref_postings skips it; beta ACL-hidden -> skipped.
    assert_eq!(
        over.shard_set().compiler_ref_postings(k_sec_t).len(),
        0,
        "shadowed and ACL-hidden sources excluded from live reverse postings"
    );
    let over_target_sel = GraphSelector::by_compiler(k_sec_t).in_repo("alpha");
    let over_res = over.graph_references(&over_target_sel, None, &GraphReferenceOptions { scope: "all".into(), ..Default::default() });
    assert!(over_res.resolved && over_res.total == 0, "{over_res:#?}");

    // Deletion (tombstone) on base caller file -> compiler_ref_postings excludes tombstoned doc.
    let mut set_del = ShardSet::open_dir(&dir.path().join("shards")).unwrap();
    let (si, docid) = set_del.locate("alpha", "src/a_caller.rs").unwrap();
    set_del.delete_docs(si, &[docid]).unwrap();
    drop(set_del);
    let after_del = Engine::open(dir.path()).unwrap();
    let refs_del = after_del.graph_references(&sel, None, &GraphReferenceOptions { scope: "all".into(), ..Default::default() });
    assert_eq!(refs_del.total, 1, "deleted caller's compiler ref excluded: {refs_del:#?}");
    assert_eq!(refs_del.references[0].repo, "beta");
}

fn strip_comp_ref_sections_file(src: &Path, dst: &Path) {
    let data = std::fs::read(src).unwrap();
    let sc = u32::from_le_bytes(data[12..16].try_into().unwrap()) as usize;
    let dc = u64::from_le_bytes(data[16..24].try_into().unwrap());
    let created = u64::from_le_bytes(data[24..32].try_into().unwrap());
    let flags = u32::from_le_bytes(data[32..36].try_into().unwrap());
    let mut sections: Vec<(u32, Vec<u8>)> = Vec::new();
    for i in 0..sc {
        let e = 64 + i * 24;
        let k = u32::from_le_bytes(data[e..e + 4].try_into().unwrap());
        let off = u64::from_le_bytes(data[e + 8..e + 16].try_into().unwrap()) as usize;
        let len = u64::from_le_bytes(data[e + 16..e + 24].try_into().unwrap()) as usize;
        if k != indexio_index::kind::COMPILER_REF_FST && k != indexio_index::kind::COMPILER_REF_POST {
            sections.push((k, data[off..off + len].to_vec()));
        }
    }
    let mut out = vec![0u8; 64];
    out[0..8].copy_from_slice(b"CIDXSHD1");
    out[8..12].copy_from_slice(&1u32.to_le_bytes());
    out[12..16].copy_from_slice(&(sections.len() as u32).to_le_bytes());
    out[16..24].copy_from_slice(&dc.to_le_bytes());
    out[24..32].copy_from_slice(&created.to_le_bytes());
    out[32..36].copy_from_slice(&flags.to_le_bytes());
    let mut off = (64 + sections.len() * 24) as u64;
    for (k, body) in &sections {
        off = (off + 7) & !7;
        out.extend_from_slice(&k.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&off.to_le_bytes());
        out.extend_from_slice(&(body.len() as u64).to_le_bytes());
        off += body.len() as u64;
    }
    for (_, body) in &sections {
        while out.len() % 8 != 0 {
            out.push(0);
        }
        out.extend_from_slice(body);
    }
    std::fs::write(dst, out).unwrap();
}

#[test]
fn compiler_ref_reverse_mixed_old_shards_compaction_and_spill() {
    let specs = reverse_ref_fixture();
    // Part 1: target + s1 (3 renamed compiler refs) -> keep 25/26.
    let p1 = tempfile::tempdir().unwrap();
    let s1_specs = vec![specs[0].clone_fields(), specs[1].clone_fields()];
    write_comp_shard(&p1.path().join("shards"), &s1_specs, &["alpha".to_string()], None);

    // Part 2: dynamic-named compiler caller (name leg) + dynamic non-compiler caller -> strip 25/26.
    let s2b_spec = CompSpec::new("alpha", "src/s1b.rs", FileGraph {
        nodes: vec![cn("c1b", "c1b", SymbolKind::Fn, 1, 20)],
        refs: vec![cr(RefKind::Call, "target_actual_name", Some(0), None, 11)],
        imports: Vec::new(),
    }, Some(CompilerDoc {
        node_keys: vec![String::new()],
        ref_keys: vec![K_REV_TGT.to_string()],
    }));
    let p2_clean = tempfile::tempdir().unwrap();
    let part2_clean = vec![s2b_spec, specs[3].clone_fields()];
    write_comp_shard(&p2_clean.path().join("shards"), &part2_clean, &["alpha".to_string()], None);

    let mix_root = tempfile::tempdir().unwrap();
    let mix_shards = mix_root.path().join("shards");
    std::fs::create_dir_all(&mix_shards).unwrap();
    for e in std::fs::read_dir(p1.path().join("shards")).unwrap().flatten() {
        if e.path().extension().and_then(|x| x.to_str()) == Some("cidx") {
            std::fs::copy(e.path(), mix_shards.join(e.file_name())).unwrap();
        }
    }
    for e in std::fs::read_dir(p2_clean.path().join("shards")).unwrap().flatten() {
        if e.path().extension().and_then(|x| x.to_str()) == Some("cidx") {
            strip_comp_ref_sections_file(&e.path(), &mix_shards.join(e.file_name()));
        }
    }

    let mix_eng = Engine::open(mix_root.path()).unwrap();
    assert_eq!(mix_eng.shard_set().shards().len(), 2);
    // Reverse postings only come from shard 1 (part 2 lacks sections 25/26).
    let rev_hits = mix_eng.shard_set().compiler_ref_postings(K_REV_TGT);
    assert_eq!(rev_hits.len(), 3, "only 3 refs from shard with 25/26 sections: {rev_hits:?}");
    // Compiler doc on stripped shard still present (section 21 intact).
    let has_comp_no_rev = mix_eng
        .shard_set()
        .visible_iter()
        .any(|(si, d, dm)| dm.path == "src/s1b.rs" && mix_eng.shard_set().has_compiler(si, d) && mix_eng.shard_set().compiler_doc(si, d).is_some());
    assert!(has_comp_no_rev);

    let mix_refs = mix_eng.graph_references(&GraphSelector::by_compiler(K_REV_TGT), None, &GraphReferenceOptions::default());
    // s1 3 renamed refs via reverse postings + s1b name-matching compiler ref via name leg + s3_dyn via dynamic leg -> 5.
    assert_eq!(mix_refs.total, 5, "mixed old/new shard union of reverse + dynamic legs: {mix_refs:#?}");
    let mut lines: Vec<u32> = mix_refs.references.iter().map(|r| r.line).collect();
    lines.sort_unstable();
    assert_eq!(lines, vec![3, 5, 6, 7, 11]);
    assert_eq!(mix_refs.references.iter().filter(|r| r.resolved_by == "compiler").count(), 4);
    assert!(mix_refs.references.iter().filter(|r| r.line != 6).all(|r| r.resolved_by == "compiler"));



    // Compaction preserves reverse compiler postings and query results.
    let comp_root = tempfile::tempdir().unwrap();
    let comp_shards = comp_root.path().join("shards");
    write_comp_shard(&comp_shards, &specs[0..2], &["alpha".to_string()], None);
    write_comp_shard(&comp_shards, &specs[2..4], &["alpha".to_string()], None);
    write_comp_shard(&comp_shards, std::slice::from_ref(&part2_clean[0]), &["alpha".to_string()], None);
    let rev_before = {
        let s = ShardSet::open_dir(&comp_shards).unwrap();
        assert_eq!(s.shards().len(), 3);
        s.compiler_ref_postings(K_REV_TGT).len()
    };
    let eng_pre = Engine::open(comp_root.path()).unwrap();
    let sel_t = GraphSelector::by_compiler(K_REV_TGT);
    let pre_full = eng_pre.graph_references(&sel_t, None, &GraphReferenceOptions { limit: 100, ..Default::default() });
    let pre_p1 = eng_pre.graph_references(&sel_t, None, &GraphReferenceOptions { limit: 2, offset: 1, ..Default::default() });

    let mut mset = ShardSet::open_dir(&comp_shards).unwrap();
    mset.merge(&comp_shards, 1).unwrap();
    assert_eq!(mset.shards().len(), 1);
    assert_eq!(mset.compiler_ref_postings(K_REV_TGT).len(), rev_before, "reverse compiler postings preserved by merge");
    let eng_post = Engine::from_shard_set(mset);
    assert_eq!(
        strip_took(eng_post.graph_references(&sel_t, None, &GraphReferenceOptions { limit: 100, ..Default::default() })),
        strip_took(pre_full.clone())
    );
    assert_eq!(
        strip_took(eng_post.graph_references(&sel_t, None, &GraphReferenceOptions { limit: 2, offset: 1, ..Default::default() })),
        strip_took(pre_p1)
    );

    // Spill writer produces byte-identical shard with sections 25/26 and identical query results.
    let sp_dir = tempfile::tempdir().unwrap();
    let un_dir = tempfile::tempdir().unwrap();
    write_comp_shard(&sp_dir.path().join("shards"), &specs, &["alpha".to_string()], Some((96, 1)));
    write_comp_shard(&un_dir.path().join("shards"), &specs, &["alpha".to_string()], None);
    let sp_cidx = std::fs::read_dir(sp_dir.path().join("shards")).unwrap().flatten().map(|e| e.path()).find(|p| p.extension().and_then(|x| x.to_str()) == Some("cidx")).unwrap();
    let un_cidx = std::fs::read_dir(un_dir.path().join("shards")).unwrap().flatten().map(|e| e.path()).find(|p| p.extension().and_then(|x| x.to_str()) == Some("cidx")).unwrap();
    assert_eq!(std::fs::read(sp_cidx).unwrap(), std::fs::read(un_cidx).unwrap(), "spill shard with 25/26 byte-identical");
    let eng_sp = Engine::open(sp_dir.path()).unwrap();
    let eng_un = Engine::open(un_dir.path()).unwrap();
    assert_eq!(
        strip_took(eng_sp.graph_references(&sel_t, None, &GraphReferenceOptions { limit: 100, ..Default::default() })),
        strip_took(eng_un.graph_references(&sel_t, None, &GraphReferenceOptions { limit: 100, ..Default::default() }))
    );
}

trait CloneFields {
    fn clone_fields(&self) -> CompSpec;
}
impl CloneFields for CompSpec {
    fn clone_fields(&self) -> CompSpec {
        CompSpec {
            repo: self.repo,
            path: self.path,
            graph: self.graph.clone(),
            compiler: self.compiler.clone(),
            compress_compiler: self.compress_compiler,
        }
    }
}

#[test]
#[ignore = "reverse compiler-ref perf audit; run in release explicitly"]
fn bench_compiler_ref_reverse_recall_and_latency() {
    let k = "scip-rust cargo bigpkg 1.0.0 src/target.rs/hub_fn#";
    let mut specs = vec![CompSpec::new("alpha", "src/target.rs", FileGraph {
        nodes: vec![cn("hub_fn", "hub_fn", SymbolKind::Fn, 2, 4)],
        refs: Vec::new(),
        imports: Vec::new(),
    }, Some(CompilerDoc { node_keys: vec![k.to_string()], ref_keys: Vec::new() }))];
    for i in 0..1000u32 {
        let p: &'static str = Box::leak(format!("src/c_{i:04}.rs").into_boxed_str());
        let cname: &'static str = Box::leak(format!("caller_{i}").into_boxed_str());
        specs.push(CompSpec::new("alpha", p, FileGraph {
            nodes: vec![cn(cname, cname, SymbolKind::Fn, 1, 10)],
            refs: vec![cr(RefKind::Call, "mismatched_display_alias", Some(0), None, 5)],
            imports: Vec::new(),
        }, Some(CompilerDoc {
            node_keys: vec![String::new()],
            ref_keys: vec![k.to_string()],
        })));
    }
    let (_d, eng) = eng_from_specs(&specs);
    assert!(eng.shard_set().compiler_ref_postings(k).len() == 1000);
    let sel = GraphSelector::by_compiler(k);
    let opts = |limit| GraphReferenceOptions { limit, ..Default::default() };

    let t0 = Instant::now();
    let cold = eng.graph_references(&sel, None, &opts(1));
    let cold_ms = t0.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(cold.total, 1000);

    let mut times = Vec::new();
    for _ in 0..20 {
        let t = Instant::now();
        let r = eng.graph_references(&sel, None, &opts(1));
        times.push(t.elapsed().as_secs_f64() * 1000.0);
        assert_eq!(r.total, 1000);
    }
    times.sort_by(|a, b| a.partial_cmp(b).unwrap());

    // Second fresh Engine, limit=1000 page.
    let t = Instant::now();
    let full_first = eng.graph_references(&sel, None, &opts(1000));
    let full_ms = t.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(full_first.total, 1000);
    assert_eq!(full_first.references.len(), 1000);

    println!("REV_BENCH cold_first_limit1_ms={cold_ms:.3} warm_limit1_median_ms={:.3} first_limit1000_ms={full_ms:.3}", times[10]);
}

// --- Traversal ceilings and byte-weighted doc cache tests -------------------

#[test]
fn graph_traverse_hard_ceilings_constants_and_clamps() {
    assert!(MAX_TRAVERSE_DEPTH >= GraphTraverseOptions::default().depth);
    assert!(MAX_TRAVERSE_NODES >= GraphTraverseOptions::default().max_nodes);
    assert!(MAX_TRAVERSE_EDGES >= GraphTraverseOptions::default().max_edges);
    assert!(MAX_TRAVERSE_FANOUT >= GraphTraverseOptions::default().max_fanout);
    assert!(MAX_TRAVERSE_LIMIT >= GraphTraverseOptions::default().limit);

    // Small chain graph (10 nodes, ~18 call edges): clamps mark truncated even
    // when the graph itself is tiny and nothing else truncates.
    let mut nodes = vec![cn("root_fn", "root_fn", SymbolKind::Fn, 1, 3)];
    let mut refs = Vec::new();
    for i in 1..10u32 {
        nodes.push(cn(&format!("f{i}"), &format!("f{i}"), SymbolKind::Fn, 2 + i * 2, 3 + i * 2));
    }
    for i in 0..9u32 {
        let mut r = cr(RefKind::Call, &format!("f{}", i + 1), Some(i), Some(i + 1), i + 1);
        r.arg_count = 0;
        refs.push(r);
    }
    let specs = vec![CompSpec::new("alpha", "src/chain.rs", FileGraph {
        nodes,
        refs,
        imports: Vec::new(),
    }, None)];
    let (_d, eng) = eng_from_specs(&specs);
    let start = GraphSelector::by_symbol("root_fn").in_repo("alpha");

    let normal = eng.graph_traverse(std::slice::from_ref(&start), None, &GraphTraverseOptions { direction: "out".into(), ..Default::default() });
    assert!(!normal.truncated, "default small traversal must not truncate: {normal:#?}");

    // Exact boundary values (== constants) are NOT clamped.
    let boundary = eng.graph_traverse(std::slice::from_ref(&start), None, &GraphTraverseOptions {
        depth: MAX_TRAVERSE_DEPTH,
        max_nodes: MAX_TRAVERSE_NODES,
        max_edges: MAX_TRAVERSE_EDGES,
        max_fanout: MAX_TRAVERSE_FANOUT,
        limit: MAX_TRAVERSE_LIMIT,
        direction: "out".into(),
        ..Default::default()
    });
    assert!(!boundary.truncated, "boundary equal to ceilings not marked clamped: {boundary:#?}");

    let d = GraphTraverseOptions { direction: "out".into(), ..Default::default() };
    let cases: Vec<(GraphTraverseOptions, GraphTraverseOptions)> = vec![
        (
            GraphTraverseOptions { depth: MAX_TRAVERSE_DEPTH, ..d.clone() },
            GraphTraverseOptions { depth: u32::MAX, ..d.clone() },
        ),
        (
            GraphTraverseOptions { max_nodes: MAX_TRAVERSE_NODES, ..d.clone() },
            GraphTraverseOptions { max_nodes: usize::MAX, ..d.clone() },
        ),
        (
            GraphTraverseOptions { max_edges: MAX_TRAVERSE_EDGES, ..d.clone() },
            GraphTraverseOptions { max_edges: usize::MAX, ..d.clone() },
        ),
        (
            GraphTraverseOptions { max_fanout: MAX_TRAVERSE_FANOUT, ..d.clone() },
            GraphTraverseOptions { max_fanout: usize::MAX, ..d.clone() },
        ),
        (
            GraphTraverseOptions { limit: MAX_TRAVERSE_LIMIT, ..d.clone() },
            GraphTraverseOptions { limit: usize::MAX, ..d },
        ),
    ];
    for (expected_opts, huge_opts) in cases {
        let r = eng.graph_traverse(std::slice::from_ref(&start), None, &huge_opts);
        assert!(r.truncated, "clamp must set truncated even when BFS finishes early: {huge_opts:?}");
        let expected = eng.graph_traverse(std::slice::from_ref(&start), None, &expected_opts);
        assert!(!expected.truncated);
        let mut r_cmp = strip_took_tr(r);
        r_cmp.truncated = false;
        assert_eq!(
            r_cmp,
            strip_took_tr(expected),
            "single-field clamp resolves to exact ceiling-only effective options"
        );
    }

    // Combined adversarial huge args stay bounded in work and returned sizes.
    let huge = eng.graph_traverse(&[start.clone()], None, &GraphTraverseOptions {
        direction: "out".into(),
        depth: u32::MAX,
        max_nodes: usize::MAX,
        max_edges: usize::MAX,
        max_fanout: usize::MAX,
        limit: usize::MAX,
        offset: usize::MAX - 5,
        ..Default::default()
    });
    assert!(huge.truncated);
    assert!(huge.edges.len() <= MAX_TRAVERSE_LIMIT);
    assert!(huge.nodes.len() <= MAX_TRAVERSE_NODES);

    // Too many starts also bounded and marked truncated.
    let many_starts: Vec<GraphSelector> = (0..MAX_TRAVERSE_STARTS + 250)
        .map(|i| GraphSelector::by_symbol(format!("nonexistent_symbol_{i}")))
        .collect();
    let r_many = eng.graph_traverse(&many_starts, None, &GraphTraverseOptions {
        depth: 1, limit: 10, ..Default::default()
    });
    assert!(r_many.truncated);
    assert_eq!(r_many.unresolved_starts.len(), MAX_TRAVERSE_STARTS);

    // Exact-impact-style options (direction in, max_nodes = max_sites*2, etc.)
    // with adversarial max_sites/max_fanout inherit the same ceilings.
    let iopts_depth = u32::MAX;
    let max_sites = usize::MAX / 2;
    let impact_like = GraphTraverseOptions {
        direction: "in".into(),
        depth: iopts_depth,
        scope: "all".into(),
        max_nodes: max_sites.saturating_mul(2).max(100),
        max_edges: max_sites,
        max_fanout: usize::MAX,
        limit: max_sites,
        ..Default::default()
    };
    let r_imp = eng.graph_traverse(&[start], None, &impact_like);
    assert!(r_imp.truncated);
    assert!(r_imp.edges.len() <= MAX_TRAVERSE_LIMIT);
    assert!(r_imp.nodes.len() <= MAX_TRAVERSE_NODES);
}

#[test]
fn graph_traverse_import_hub_bounded_before_out_pushes() {
    // Target module src/hub.rs imported by 6,000 callers -> large import postings fanout.
    let mut files = vec![FixtureFile::graph(
        "alpha",
        "src/hub.rs",
        Lang::Rust,
        "pub fn hub_target() -> u32 { 1 }\n",
    )];
    for i in 0..6000u32 {
        let p: &'static str = Box::leak(format!("src/caller_{i:04}.rs").into_boxed_str());
        let s = format!("use crate::hub::hub_target;\npub fn c{i}() -> u32 {{ hub_target() }}\n");
        files.push(FixtureFile::graph("alpha", p, Lang::Rust, Box::leak(s.into_boxed_str())));
    }
    let (_d, eng) = engine_from_dir(Path::new(""), &files);
    let hub_sel = GraphSelector::by_ref("alpha:src/hub.rs");

    // 1. Normal fanout well below max_fanout: complete result, no truncation.
    // (Run on a 60-caller subset engine for normal non-truncation check below.)

    // 2. Small max_fanout on a 6,000-importer hub: bounded fanout and exact canonical top-K.
    let t0 = Instant::now();
    let f10 = eng.graph_traverse(&[hub_sel.clone()], None, &GraphTraverseOptions {
        direction: "in".into(),
        edge_types: vec!["imports".into()],
        depth: 1,
        scope: "repo".into(),
        max_fanout: 10,
        max_nodes: 1000,
        max_edges: 5000,
        limit: 1000,
        ..Default::default()
    });
    let f10_ms = t0.elapsed().as_secs_f64() * 1000.0;
    assert!(f10.truncated, "hub fanout 6000 > 10 must mark truncated: starts={:?} unresolved={} edges={} cands_total_nodes={}", f10.starts.len(), f10.unresolved_starts.len(), f10.edges.len(), f10.counts.total_nodes);
    assert_eq!(f10.edges.len(), 10, "fanout cap 10 bounds hub edges to 10: got {}", f10.edges.len());
    assert!(f10.nodes.len() <= 1000);

    // Reference top-10 subset equality vs a generous fanout run on a smaller hub.
    let files_small: Vec<FixtureFile> = (0..40u32)
        .map(|i| {
            let p: &'static str = Box::leak(format!("src/caller_{i:04}.rs").into_boxed_str());
            let s = format!("use crate::hub::hub_target;\npub fn c{i}() -> u32 {{ hub_target() }}\n");
            FixtureFile::graph("alpha", p, Lang::Rust, Box::leak(s.into_boxed_str()))
        })
        .chain(std::iter::once(FixtureFile::graph(
            "alpha", "src/hub.rs", Lang::Rust, "pub fn hub_target() -> u32 { 1 }\n",
        )))
        .collect();
    let (_d2, eng_small) = engine_from_dir(Path::new(""), &files_small);
    let small_full = eng_small.graph_traverse(&[hub_sel.clone()], None, &GraphTraverseOptions {
        direction: "in".into(),
        edge_types: vec!["imports".into()],
        depth: 1,
        scope: "repo".into(),
        max_fanout: 200,
        max_nodes: 1000,
        max_edges: 5000,
        limit: 1000,
        ..Default::default()
    });
    assert!(!small_full.truncated && small_full.edges.len() == 40, "{small_full:#?}");
    let small_top10_b = eng_small.graph_traverse(&[hub_sel.clone()], None, &GraphTraverseOptions {
        direction: "in".into(),
        edge_types: vec!["imports".into()],
        depth: 1,
        scope: "repo".into(),
        max_fanout: 10,
        max_nodes: 1000,
        max_edges: 5000,
        limit: 1000,
        ..Default::default()
    });
    assert_eq!(small_top10_b.edges.len(), 10);
    let mut a = small_top10_b.edges.clone();
    a.sort_by(|x, y| (&x.path, x.line, x.col).cmp(&(&y.path, y.line, y.col)));
    let mut b = small_full.edges.clone();
    b.sort_by(|x, y| (&x.path, x.line, x.col).cmp(&(&y.path, y.line, y.col)));
    assert_eq!(a, b[..10].to_vec(), "bounded CappedEdges preserves exact canonical top-10 fanout");
    assert!(small_top10_b.truncated);

    // Huge max_fanout (usize::MAX -> clamped to MAX_TRAVERSE_FANOUT=5000): per-node
    // candidate buffer bounded to 5000 even though 6000 importers exist.
    let t1 = Instant::now();
    let huge_fan = eng.graph_traverse(&[hub_sel], None, &GraphTraverseOptions {
        direction: "in".into(),
        edge_types: vec!["imports".into()],
        depth: 1,
        scope: "repo".into(),
        max_fanout: usize::MAX,
        max_nodes: MAX_TRAVERSE_NODES,
        max_edges: MAX_TRAVERSE_EDGES,
        limit: MAX_TRAVERSE_LIMIT,
        ..Default::default()
    });
    let huge_fan_ms = t1.elapsed().as_secs_f64() * 1000.0;
    assert!(huge_fan.truncated, "clamped fanout must mark truncated");
    assert_eq!(huge_fan.edges.len(), MAX_TRAVERSE_FANOUT, "per-node fanout bounded at MAX_TRAVERSE_FANOUT");
    let docs_bytes = eng.graph_caches.docs.lock().unwrap().retained_bytes();
    assert!(docs_bytes <= GRAPH_DOC_CACHE_BYTES);
    let _ = (f10_ms, huge_fan_ms);
}


fn synth_doc_data(repo: &str, path: &str, sig_bytes: usize, n_fields: usize, graph_nodes: usize) -> DocData {
    let sig = "s".repeat(sig_bytes);
    let legacy_sigs = vec![sig.clone(); n_fields];
    let graph = if graph_nodes == 0 {
        None
    } else {
        Some(FileGraph {
            nodes: (0..graph_nodes)
                .map(|i| {
                    let mut n = cn("node", "node", SymbolKind::Fn, 1, 2);
                    n.signature = "g".repeat(sig_bytes);
                    n.name = format!("n{i}");
                    n
                })
                .collect(),
            refs: Vec::new(),
            imports: Vec::new(),
        })
    };
    let node_count = graph.as_ref().map_or(0, |g| g.nodes.len());
    DocData {
        si: 0,
        docid: 0,
        repo: repo.to_string(),
        path: path.to_string(),
        lang: Lang::Rust,
        has_graph: graph.is_some(),
        graph,
        qnames: (0..node_count).map(|i| format!("q{i}")).collect(),
        containers: vec![String::new(); node_count],
        ids: (0..node_count).map(|_| "s1234567890abcdef1234567890abcdef".to_string()).collect(),
        outline: Vec::new(),
        legacy_qnames: Vec::new(),
        legacy_ids: Vec::new(),
        legacy_sigs,
        legacy_params: Vec::new(),
        compiler: None,
    }
}

#[test]
fn weighted_doc_cache_byte_budget_oversize_and_scan_protection() {
    let budget = 1 << 20; // 1 MiB
    let mut c = WeightedDocCache::new(budget);
    assert_eq!(c.max_entry_bytes, budget / 8);
    assert!(approx_doc_data_bytes(&synth_doc_data("a", "p.rs", 1024, 10, 0)) > 10 * 1024);

    // Many medium docs (~24 KiB estimated each) inserted far beyond budget:
    // retained bytes and segment byte caps never exceeded, queues stay bounded.
    let mut max_seen = 0usize;
    for i in 0..500u32 {
        let key = (0usize, i);
        c.put(key, Arc::new(synth_doc_data("alpha", "f.rs", 1024, 20, 4)));
        assert!(c.retained_bytes() <= budget, "retained {} > budget {}", c.retained_bytes(), budget);
        assert!(c.prob_bytes <= c.prob_cap);
        assert!(c.prot_bytes <= c.prot_cap);
        assert!(c.prob_q.len() <= 4 * c.prob.len() + 200);
        assert!(c.prot_q.len() <= 4 * c.prot.len() + 200);
        max_seen = max_seen.max(c.retained_bytes());
    }
    assert!(max_seen >= c.prob_cap.saturating_sub(64 * 1024) && max_seen <= c.prob_cap, "probation filled toward its quarter-byte cap: max_seen={max_seen} prob_cap={}", c.prob_cap);

    // Hot docs promoted to protected survive a broad one-touch candidate scan.
    let mut hot_keys = Vec::new();
    for i in 0..20u32 {
        let key = (9usize, i);
        c.put(key, Arc::new(synth_doc_data("hot", &format!("h{i}.rs"), 1024, 20, 2)));
        assert!(c.get(&key).is_some(), "second touch hits probation and promotes");
        hot_keys.push(key);
    }
    assert!(c.prot_bytes > 0, "promoted hot docs sit in protected segment");
    for i in 0..2000u32 {
        let key = (77usize, i);
        c.put(key, Arc::new(synth_doc_data("scan", &format!("s{i}.rs"), 1024, 20, 2)));
        assert!(c.retained_bytes() <= budget);
    }
    for k in &hot_keys {
        assert!(c.get(k).is_some(), "hot protected doc must survive one-touch broad scan");
    }

    // Oversize doc (> max_entry_bytes) bypasses long-lived cache without evicting hot entries.
    let bytes_before = c.retained_bytes();
    let prot_before = c.prot.len();
    let big_doc = Arc::new(synth_doc_data("big", "big.rs", 64 * 1024, 4, 0)); // ~256 KiB > 128 KiB max entry
    assert!(approx_doc_data_bytes(&big_doc) > c.max_entry_bytes);
    c.put((555usize, 1), big_doc);
    assert!(!c.contains_key(&(555usize, 1)), "oversize doc bypassed engine doc cache");
    assert_eq!(c.retained_bytes(), bytes_before, "oversize bypass evicts nothing");
    assert_eq!(c.prot.len(), prot_before);

    // Huge budget real cache defaults are coherent.
    let def_c = WeightedDocCache::default();
    assert_eq!(GRAPH_DOC_CACHE_BYTES, 16 * 1024 * 1024);
    assert_eq!(def_c.prob_cap, 4 * 1024 * 1024);
    assert_eq!(def_c.prot_cap, 12 * 1024 * 1024);
    assert_eq!(def_c.prob_cap + def_c.prot_cap, GRAPH_DOC_CACHE_BYTES);
    assert_eq!(def_c.max_entry_bytes, 2 * 1024 * 1024);

    // A ~5 MiB hot working set (matching the measured 5.06 MiB hub set) fits
    // in `prot` (12 MiB) without any eviction of promoted hot entries.
    let mut hot5 = WeightedDocCache::default();
    let mut keys5 = Vec::new();
    for i in 0..250u32 {
        let k = (1usize, i);
        hot5.put(k, Arc::new(synth_doc_data("hot", &format!("{i}.rs"), 2048, 8, 4)));
        keys5.push(k);
    }
    // Simulate repeated query passes: probation-miss evictions rebuild and
    // re-put, probation hits promote to `prot`, until all ~5 MiB is hot.
    for _ in 0..4 {
        for (i, k) in keys5.iter().enumerate() {
            if !hot5.contains_key(k) {
                hot5.put(*k, Arc::new(synth_doc_data("hot", &format!("{i}.rs"), 1400, 8, 4)));
            }
            assert!(hot5.get(k).is_some());
        }
    }
    assert!(hot5.prot_bytes >= 4 * 1024 * 1024 && hot5.prot_bytes <= 6 * 1024 * 1024, "simulated working set ~5 MiB: {}", hot5.prot_bytes);
    for k in &keys5 {
        assert!(hot5.contains_key(k), "all ~5 MiB hot entries fit inside 12 MiB prot segment");
    }
}

#[test]
fn graph_doc_cache_real_large_graphs_byte_bound_and_multi_view_isolation() {
    // Many graph-heavy files plus an oversize (> budget/8) DocData unit check below.
    let mut files = Vec::new();
    for f in 0..30u32 {
        let mut s = String::new();
        for j in 0..120u32 {
            s.push_str(&format!("pub fn fn_{f}_{j}(x: u32) -> u32 {{ x + {} }}\n", f + j));
        }
        let p: &'static str = Box::leak(format!("src/g_{f:02}.rs").into_boxed_str());
        let s_static: &'static str = Box::leak(s.into_boxed_str());
        files.push(FixtureFile::graph("alpha", p, Lang::Rust, s_static));
    }
    // Oversize via direct cache unit check below uses real graph DocData; for shard-level test
    // use many normal files and assert engine byte budget and multi-view isolation.
    let dir = tempfile::tempdir().unwrap();
    write_shard_files(&dir.path().join("shards"), &files);

    // Real engine with custom tiny budget on docs cache to test end-to-end bypass + per-query correctness:
    // swap default WeightedDocCache with a small 256 KiB budget cache.
    let eng = Engine::open(dir.path()).unwrap();
    {
        let mut guard = eng.graph_caches.docs.lock().unwrap();
        *guard = WeightedDocCache::new(256 * 1024);
    }
    let t_sym = eng.graph_resolve(&GraphSelector::by_symbol("fn_3_5").in_repo("alpha"), None, 5);
    assert!(t_sym.resolved);
    let tid = t_sym.symbol.as_ref().unwrap().id.clone();
    let r1 = eng.graph_references(&GraphSelector::by_id(&tid), None, &GraphReferenceOptions {
        limit: 500, ..Default::default()
    });
    assert!(r1.resolved);
    {
        let g = eng.graph_caches.docs.lock().unwrap();
        assert!(g.retained_bytes() <= 256 * 1024, "retained {} > small budget", g.retained_bytes());
    }

    // Oversize real graph DocData: build a huge FileGraph directly through DocData approximation + put.
    let mut huge_g = FileGraph {
        nodes: Vec::new(),
        refs: Vec::new(),
        imports: Vec::new(),
    };
    for i in 0..4000u32 {
        let mut n = cn("big_node", "big_node", SymbolKind::Fn, 1, 5);
        n.signature = "x".repeat(8192); // ~8 KiB per node -> 4000 nodes ~32 MiB
        n.name = format!("big_node_{i}");
        huge_g.nodes.push(n);
    }
    let g_arc = Arc::new(DocData {
        si: 999,
        docid: 999,
        repo: "alpha".into(),
        path: "src/huge.rs".into(),
        lang: Lang::Rust,
        has_graph: true,
        graph: Some(huge_g),
        qnames: vec!["q".to_string(); 4000],
        containers: vec![String::new(); 4000],
        ids: vec!["id".to_string(); 4000],
        outline: Vec::new(),
        legacy_qnames: Vec::new(),
        legacy_ids: Vec::new(),
        legacy_sigs: Vec::new(),
        legacy_params: Vec::new(),
        compiler: None,
    });
    let w_big = approx_doc_data_bytes(&g_arc);
    assert!(w_big > GRAPH_DOC_CACHE_BYTES / 8, "realistic large FileGraph weight {w_big} exceeds max entry");
    eng.graph_caches.doc_put((999, 999), g_arc);
    {
        let g = eng.graph_caches.docs.lock().unwrap();
        assert!(!g.contains_key(&(999, 999)), "oversize real DocData bypassed cache");
        assert!(g.retained_bytes() <= 256 * 1024);
    }

    // Per-query correctness: repeated ctx.doc on an uncached/oversize entry returns identical Arc within query.
    let mut ctx = GraphCtx::new(&eng);
    let (si, docid) = eng.shard_set().locate("alpha", "src/g_00.rs").unwrap();
    // Even for uncached/bypassed doc in engine cache, per-query ctx.docs memoizes:
    let d1 = ctx.doc(si, docid).unwrap();
    let d2 = ctx.doc(si, docid).unwrap();
    assert!(Arc::ptr_eq(&d1, &d2), "per-query memoization always holds");

    // Multi-view isolation: warm base on default budget, overlay has independent empty docs cache and own budget.
    let base_def = Engine::open(dir.path()).unwrap();
    let r_base = base_def.graph_references(&GraphSelector::by_id(&tid), None, &GraphReferenceOptions {
        limit: 500, ..Default::default()
    });
    let base_bytes = base_def.graph_caches.docs.lock().unwrap().retained_bytes();
    assert!(base_bytes <= GRAPH_DOC_CACHE_BYTES);

    let over = Engine::open_over(&base_def, &[], Visibility {
        hidden: HashSet::new(),
        allow: Some(std::sync::Arc::new(|r: &str| r == "alpha")),
    })
    .unwrap();
    assert_eq!(over.graph_caches.docs.lock().unwrap().retained_bytes(), 0, "overlay docs cache independent");
    assert_eq!(over.graph_caches.docs.lock().unwrap().len(), 0);
    let r_over = over.graph_references(&GraphSelector::by_id(&tid), None, &GraphReferenceOptions {
        limit: 500, ..Default::default()
    });
    assert_eq!(strip_took(r_base), strip_took(r_over));
    assert!(over.graph_caches.docs.lock().unwrap().retained_bytes() <= GRAPH_DOC_CACHE_BYTES);
}

#[test]
#[ignore = "import hub and warm ref release benchmark; run explicitly"]
fn bench_import_hub_traverse_and_doc_cache_release() {
    let mut files = vec![FixtureFile::graph(
        "alpha", "src/hub.rs", Lang::Rust, "pub fn hub_target() -> u32 { 1 }\n",
    )];
    for i in 0..6000u32 {
        let p: &'static str = Box::leak(format!("src/caller_{i:04}.rs").into_boxed_str());
        let s = format!("use crate::hub::hub_target;\npub fn c{i}() -> u32 {{ hub_target() }}\n");
        files.push(FixtureFile::graph("alpha", p, Lang::Rust, Box::leak(s.into_boxed_str())));
    }
    let (_d, eng) = engine_from_dir(Path::new(""), &files);
    let hub_sel = GraphSelector::by_ref("alpha:src/hub.rs");
    let opts = |mf: usize| GraphTraverseOptions {
        direction: "in".into(), edge_types: vec!["imports".into()], depth: 1, scope: "repo".into(),
        max_fanout: mf, max_nodes: MAX_TRAVERSE_NODES, max_edges: MAX_TRAVERSE_EDGES, limit: MAX_TRAVERSE_LIMIT,
        ..Default::default()
    };
    let t0 = Instant::now();
    let cold_def = eng.graph_traverse(&[hub_sel.clone()], None, &opts(GraphTraverseOptions::default().max_fanout));
    let cold_def_ms = t0.elapsed().as_secs_f64() * 1000.0;
    assert!(cold_def.truncated && cold_def.edges.len() == GraphTraverseOptions::default().max_fanout);

    let t1 = Instant::now();
    let first_5k = eng.graph_traverse(&[hub_sel.clone()], None, &opts(usize::MAX));
    let first_5k_ms = t1.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(first_5k.edges.len(), MAX_TRAVERSE_FANOUT);

    let mut warm_5k = Vec::new();
    for _ in 0..10 {
        let t = Instant::now();
        let r = eng.graph_traverse(&[hub_sel.clone()], None, &opts(usize::MAX));
        warm_5k.push(t.elapsed().as_secs_f64() * 1000.0);
        assert_eq!(r.edges.len(), MAX_TRAVERSE_FANOUT);
    }
    warm_5k.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let bytes_after_traverse = eng.graph_caches.docs.lock().unwrap().retained_bytes();

    // Warm hub graph_references on hub_target.
    let tid = eng.graph_resolve(&GraphSelector::by_symbol("hub_target").in_repo("alpha"), None, 5).symbol.unwrap().id;
    let idsel = GraphSelector::by_id(&tid);
    let ropts = GraphReferenceOptions { limit: 100, ..Default::default() };
    let rrefs = eng.graph_references(&idsel, None, &ropts);
    assert_eq!(rrefs.total, 6000);
    let mut ref_warm = Vec::new();
    for _ in 0..20 {
        let t = Instant::now();
        let _ = eng.graph_references(&idsel, None, &ropts);
        ref_warm.push(t.elapsed().as_secs_f64() * 1000.0);
    }
    ref_warm.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let bytes_final = eng.graph_caches.docs.lock().unwrap().retained_bytes();

    println!(
        "HUB_PERF cold_import_default_fanout_ms={cold_def_ms:.2} first_clamped_5k_fanout_ms={first_5k_ms:.2} warm_5k_median_ms={:.2} docs_cache_bytes_after_traverse={} warm_ref_median_ms={:.3} docs_cache_bytes_final={} budget={}",
        warm_5k[5], bytes_after_traverse, ref_warm[10], bytes_final, GRAPH_DOC_CACHE_BYTES
    );
}
