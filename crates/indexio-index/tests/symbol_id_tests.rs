//! Stable symbol-ID postings (SYMBOL_ID_FST=17 / SYMBOL_ID_POST=18):
//! reference parity with query's ID algorithm, writer encodings, live
//! filtering, overlays, compaction, mixed old/new shards, and fallback.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs;
use std::path::Path;
use std::sync::Arc;

use indexio_index::{
    kind, Shard, ShardSet, ShardWriter, Visibility, DOC_FLAG_GRAPH_ZSTD, DOC_FLAG_HAS_GRAPH,
};
use indexio_types::{
    BlobId, CallRec, DocMeta, ExtractedArtifact, FileGraph, GraphImport, GraphNode, GraphRef, Lang,
    RefKind, SymbolKind, SymbolRec,
};

// ---------------------------------------------------------------------------
// Independent reference implementation, mirroring crates/indexio-query/src/graph.rs
// ---------------------------------------------------------------------------

fn ref_norm_qname(q: &str) -> String {
    q.split("::")
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .collect::<Vec<_>>()
        .join("::")
}

fn ref_compute_stable_id(
    repo: &str,
    path: &str,
    kind: &str,
    qname: &str,
    ordinal: u32,
) -> String {
    // The raw blake3 hex formula is verified directly against blake3::hash in
    // indexio-types' unit tests; qname and ordinal rules are re-derived here
    // independently from query's reference code.
    indexio_types::compute_stable_id(repo, path, kind, qname, ordinal)
}

fn ref_graph_qnames(g: &FileGraph) -> Vec<String> {
    let mut qnames = Vec::with_capacity(g.nodes.len());
    for n in &g.nodes {
        let mut q = ref_norm_qname(&n.qualified_name);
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

fn ref_graph_ids(repo: &str, path: &str, g: &FileGraph) -> Vec<String> {
    let qnames = ref_graph_qnames(g);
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
        .map(|(i, n)| ref_compute_stable_id(repo, path, n.kind.name(), &qnames[i], ords[i]))
        .collect()
}

fn ref_legacy_qname_of(name: &str, scope: &str) -> String {
    if scope.is_empty() {
        name.to_string()
    } else if scope == name || scope.ends_with(&format!("::{name}")) {
        scope.to_string()
    } else {
        format!("{scope}::{name}")
    }
}

fn ref_legacy_ids(repo: &str, path: &str, items: &[(String, SymbolKind, u32, u32, String)]) -> Vec<String> {
    let qnames: Vec<String> = items
        .iter()
        .map(|(name, _, _, _, scope)| ref_legacy_qname_of(name, scope))
        .collect();
    let mut order: Vec<usize> = (0..items.len()).collect();
    order.sort_by_key(|&i| (items[i].2, items[i].3, i));
    let mut seen: HashMap<(u8, String), u32> = HashMap::new();
    let mut ords = vec![0u32; items.len()];
    for i in order {
        let k = (items[i].1.as_u8(), qnames[i].clone());
        let e = seen.entry(k).or_insert(0);
        ords[i] = *e;
        *e += 1;
    }
    items
        .iter()
        .enumerate()
        .map(|(i, it)| ref_compute_stable_id(repo, path, it.1.name(), &qnames[i], ords[i]))
        .collect()
}

// ---------------------------------------------------------------------------
// Fixture builders and raw section helpers
// ---------------------------------------------------------------------------

fn node(
    name: &str,
    qname: &str,
    kind: SymbolKind,
    parent: Option<u32>,
    start_line: u32,
    end_line: u32,
    param_count: u32,
) -> GraphNode {
    GraphNode {
        parent,
        name: name.to_string(),
        qualified_name: qname.to_string(),
        kind,
        start_byte: start_line * 16,
        end_byte: end_line * 16 + 8,
        start_line,
        end_line,
        col: 2,
        end_col: 40,
        signature: format!("fn {name}()"),
        param_count,
        flags: 0,
    }
}

fn gref(name: &str, from: Option<u32>) -> GraphRef {
    GraphRef {
        kind: RefKind::Call,
        from_local: from,
        name: name.to_string(),
        qualifier: String::new(),
        import_alias: None,
        target_local: None,
        line: 2,
        col: 1,
        end_col: 5,
        arg_count: 0,
        flags: 0,
    }
}

fn gimport(module: &str) -> GraphImport {
    GraphImport {
        module: module.to_string(),
        imported_name: "*".into(),
        local_alias: String::new(),
        line: 1,
        col: 0,
        flags: 0,
    }
}

fn tricky_graph(seed: u32) -> FileGraph {
    let base = seed * 100;
    let nodes = match seed % 4 {
        0 => vec![
            // overloads out of line order and tied (start_line, end_line)
            node("over", " A :: over ", SymbolKind::Fn, None, base + 30, base + 35, 3),
            node("over", "A::over", SymbolKind::Fn, None, base + 10, base + 15, 0),
            node("over", "A::over", SymbolKind::Fn, None, base + 10, base + 15, 9),
            node("over", "A::over", SymbolKind::Fn, None, base + 10, base + 15, 9),
            // Impl parent skipped in fallback; spaces normalized
            node("method", "  ", SymbolKind::Method, Some(4), base + 5, base + 6, 1),
            node("ImplX", "ImplX", SymbolKind::Impl, None, base + 1, base + 40, 0),
            // out-of-range parent
            node("孤児", "", SymbolKind::Fn, Some(999), base + 50, base + 52, 0),
            // distinct kind, same qname
            node("over", "A::over", SymbolKind::Struct, None, base + 20, base + 21, 0),
        ],
        1 => vec![
            node("f", "m::f", SymbolKind::Fn, None, base + 2, base + 4, 2),
            node("f", "m::f", SymbolKind::Fn, None, base + 2, base + 4, 4),
        ],
        2 => Vec::new(), // present empty graph (HAS_GRAPH set, 0 nodes)
        _ => vec![node("single", "S::single", SymbolKind::Method, None, base + 1, base + 9, 1)],
    };
    FileGraph {
        nodes,
        refs: vec![gref("target", Some(0))],
        imports: vec![gimport("crate::util")],
    }
}

fn make_art(path: &str, graph: FileGraph) -> (DocMeta, Vec<u8>, ExtractedArtifact) {
    let content = format!("fn body_{}() {{}}\n", path.len()).into_bytes();
    let art = ExtractedArtifact {
        ngrams: Vec::new(),
        symbols: vec![SymbolRec {
            name: "leg".into(),
            kind: SymbolKind::Fn,
            line: 1,
            col: 0,
            scope: String::new(),
        }],
        calls: vec![CallRec {
            callee: "leg".into(),
            caller: "caller".into(),
            line: 3,
        }],
        raw_len: content.len() as u32,
        lang: Lang::Rust,
        graph,
    };
    let meta = DocMeta {
        blob: BlobId::from_content(&content),
        repo_id: 0,
        path: path.to_string(),
        lang: Lang::Rust,
        raw_len: content.len() as u32,
    };
    (meta, content, art)
}

fn dir_entries(path: &Path) -> Vec<(u32, u64, u64)> {
    let data = fs::read(path).unwrap();
    let sc = u32::from_le_bytes(data[12..16].try_into().unwrap()) as usize;
    (0..sc)
        .map(|i| {
            let e = 64 + i * 24;
            (
                u32::from_le_bytes(data[e..e + 4].try_into().unwrap()),
                u64::from_le_bytes(data[e + 8..e + 16].try_into().unwrap()),
                u64::from_le_bytes(data[e + 16..e + 24].try_into().unwrap()),
            )
        })
        .collect()
}

fn read_sections(path: &Path) -> (u64, u64, u32, Vec<(u32, Vec<u8>)>) {
    let data = fs::read(path).unwrap();
    let sc = u32::from_le_bytes(data[12..16].try_into().unwrap()) as usize;
    let dc = u64::from_le_bytes(data[16..24].try_into().unwrap());
    let created = u64::from_le_bytes(data[24..32].try_into().unwrap());
    let flags = u32::from_le_bytes(data[32..36].try_into().unwrap());
    let mut out = Vec::new();
    for i in 0..sc {
        let e = 64 + i * 24;
        let k = u32::from_le_bytes(data[e..e + 4].try_into().unwrap());
        let off = u64::from_le_bytes(data[e + 8..e + 16].try_into().unwrap()) as usize;
        let len = u64::from_le_bytes(data[e + 16..e + 24].try_into().unwrap()) as usize;
        out.push((k, data[off..off + len].to_vec()));
    }
    (dc, created, flags, out)
}

/// Overwrite specific GRAPH_DOC slots with given verbatim bytes and DOCS
/// flags (used to write raw `HAS_GRAPH` slots, which public `add_doc` compresses).
fn rewrite_slots(path: &Path, changes: &[(u32, u16, Vec<u8>)]) {
    let (dc, created, hflags, mut sections) = read_sections(path);
    let gd_pos = sections.iter().position(|(k, _)| *k == kind::GRAPH_DOC).unwrap();
    let docs_pos = sections.iter().position(|(k, _)| *k == kind::DOCS).unwrap();
    let n = dc as usize;
    let gd = &sections[gd_pos].1;
    let mut slots: Vec<Vec<u8>> = (0..n)
        .map(|i| {
            let a = u64::from_le_bytes(gd[i * 8..i * 8 + 8].try_into().unwrap()) as usize;
            let b = u64::from_le_bytes(gd[(i + 1) * 8..(i + 1) * 8 + 8].try_into().unwrap()) as usize;
            gd[a..b].to_vec()
        })
        .collect();
    for (d, flags, bytes) in changes {
        let d = *d as usize;
        slots[d] = bytes.clone();
        sections[docs_pos].1[d * 48 + 30..d * 48 + 32].copy_from_slice(&flags.to_le_bytes());
    }
    let mut body = Vec::new();
    let mut cur = ((n + 1) * 8) as u64;
    body.extend_from_slice(&cur.to_le_bytes());
    for s in &slots {
        cur += s.len() as u64;
        body.extend_from_slice(&cur.to_le_bytes());
    }
    for s in &slots {
        body.extend_from_slice(s);
    }
    sections[gd_pos].1 = body;
    write_sections(path, dc, created, hflags, &sections);
}

fn write_sections(path: &Path, dc: u64, created: u64, flags: u32, sections: &[(u32, Vec<u8>)]) {
    let mut out = vec![0u8; 64];
    out[0..8].copy_from_slice(b"CIDXSHD1");
    out[8..12].copy_from_slice(&1u32.to_le_bytes()); // VERSION 1
    out[12..16].copy_from_slice(&(sections.len() as u32).to_le_bytes());
    out[16..24].copy_from_slice(&dc.to_le_bytes());
    out[24..32].copy_from_slice(&created.to_le_bytes());
    out[32..36].copy_from_slice(&flags.to_le_bytes());
    let mut off = (64 + sections.len() * 24) as u64;
    for (k, body) in sections {
        off = (off + 7) & !7;
        out.extend_from_slice(&k.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&off.to_le_bytes());
        out.extend_from_slice(&(body.len() as u64).to_le_bytes());
        off += body.len() as u64;
    }
    for (_, body) in sections {
        while out.len() % 8 != 0 {
            out.push(0);
        }
        out.extend_from_slice(body);
    }
    fs::write(path, out).unwrap();
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[test]
fn format_kinds_section_layout_and_version() {
    assert_eq!(kind::SYMBOL_ID_FST, 17);
    assert_eq!(kind::SYMBOL_ID_POST, 18);
    assert_eq!(kind::CASEFOLD_NGRAM_FST, 19);
    assert_eq!(kind::CASEFOLD_NGRAM_POST, 20);
    assert_eq!(kind::COMPILER_DOC, 21);
    assert_eq!(kind::COMPILER_SYMBOL_FST, 22);
    assert_eq!(kind::COMPILER_SYMBOL_POST, 23);
    assert_eq!(kind::SERVICE_DOC, 24);
    assert_eq!(kind::COMPILER_REF_FST, 25);
    assert_eq!(kind::COMPILER_REF_POST, 26);
    assert_eq!(kind::COUNT, 27);

    let dir = tempfile::tempdir().unwrap();
    let mut w = ShardWriter::new(dir.path()).unwrap();
    let (m, c, a) = make_art("src/a.rs", tricky_graph(0));
    w.add_doc(&m, &c, &a).unwrap();
    let p = w.finish(&["r".into()]).unwrap();

    let raw = fs::read(&p).unwrap();
    assert_eq!(&raw[0..8], b"CIDXSHD1");
    assert_eq!(u32::from_le_bytes(raw[8..12].try_into().unwrap()), 1, "VERSION stays 1");
    let entries = dir_entries(&p);
    assert_eq!(entries.len(), 26);
    let kinds: BTreeSet<u32> = entries.iter().map(|e| e.0).collect();
    assert_eq!(kinds, (1..=26).collect::<BTreeSet<u32>>());
    for &(_, off, len) in &entries {
        assert_eq!(off % 8, 0, "sections remain 8-byte aligned");
        assert!(off + len <= raw.len() as u64);
    }

    // Simulate an older binary that only indexes kinds < 17: its sections table
    // simply never records 17/18, and unknown kinds (e.g. 21, 99) are ignored.
    let (dc, created, flags, mut secs) = read_sections(&p);
    let mut legacy_view: Vec<_> = secs
        .iter()
        .filter(|(k, _)| *k < 17)
        .cloned()
        .collect();
    legacy_view.push((99, vec![1, 2, 3, 4, 5, 6, 7]));
    let legacy_path = dir.path().join("older-binary-view.cidx");
    write_sections(&legacy_path, dc, created, flags, &legacy_view);
    {
        let s = Shard::open(&legacy_path).unwrap();
        assert!(!s.has_symbol_id_index());
        assert!(s.has_graph(0));
        assert_eq!(s.file_graph(0), Some(tricky_graph(0)));
        assert_eq!(s.symbol_id_postings(&indexio_types::compute_stable_id("r", "src/a.rs", "fn", "A::over", 0)), Vec::new());
    }

    // Unknown sections added on top of all 20 must also be ignored.
    secs.push((250, b"future section payload".to_vec()));
    let future_path = dir.path().join("future.cidx");
    write_sections(&future_path, dc, created, flags, &secs);
    let s = Shard::open(&future_path).unwrap();
    assert!(s.has_symbol_id_index());
    assert_eq!(s.symbol_id_postings("missing").len(), 0);
}

#[test]
fn writer_shard_postings_match_query_reference_across_raw_zstd_and_empty() {
    let dir = tempfile::tempdir().unwrap();
    let repos = vec!["repo-a".to_string(), "repo/b".to_string()];
    let mut w = ShardWriter::new(dir.path()).unwrap();

    // Per-doc expected IDs from independent reference: docid -> ids per node
    let mut expected_per_doc: Vec<Option<Vec<String>>> = Vec::new();
    let mut expected_graphs: Vec<Option<FileGraph>> = Vec::new();

    for d in 0..16u32 {
        let repo_id = (d % 2) as u32;
        let path = format!("src/mod_{d}/\\sub\\file {d}.rs");
        let mut g = tricky_graph(d);
        if d % 5 == 0 && !g.nodes.is_empty() {
            // scramble param_count only: IDs must be unchanged
            for n in &mut g.nodes {
                n.param_count = 77;
            }
        }
        let (mut m, c, a) = make_art(&path, g.clone());
        m.repo_id = repo_id;
        match d % 6 {
            0 => {
                w.add_doc(&m, &c, &a).unwrap();
                expected_per_doc.push(Some(ref_graph_ids(&repos[repo_id as usize], &path, &g)));
                expected_graphs.push(Some(g));
            }
            1 => {
                w.add_doc_with_graph(&m, &c, &a, true).unwrap();
                expected_per_doc.push(Some(ref_graph_ids(&repos[repo_id as usize], &path, &g)));
                expected_graphs.push(Some(g));
            }
            2 => {
                // rewritten to a raw (uncompressed) slot after finish
                w.add_doc_with_graph(&m, &c, &a, true).unwrap();
                expected_per_doc.push(Some(ref_graph_ids(&repos[repo_id as usize], &path, &g)));
                expected_graphs.push(Some(g));
            }
            3 => {
                // Empty graph explicitly marked HAS_GRAPH, rewritten to raw slot
                let mut a_empty = a.clone();
                a_empty.graph = FileGraph::default();
                w.add_doc_with_graph(&m, &c, &a_empty, true).unwrap();
                expected_per_doc.push(Some(Vec::new()));
                expected_graphs.push(Some(FileGraph::default()));
            }
            4 => {
                // Non-empty art.graph but HAS_GRAPH cleared: legacy semantics,
                // must NOT contribute node IDs to the index.
                w.add_doc_with_graph(&m, &c, &a, false).unwrap();
                expected_per_doc.push(None);
                expected_graphs.push(None);
            }
            _ => {
                // Empty graph via add_doc_with_graph (zstd HAS_GRAPH | GRAPH_ZSTD)
                let mut a_empty = a.clone();
                a_empty.graph = FileGraph::default();
                w.add_doc_with_graph(&m, &c, &a_empty, true).unwrap();
                expected_per_doc.push(Some(Vec::new()));
                expected_graphs.push(Some(FileGraph::default()));
            }
        }
    }

    let p = w.finish(&repos).unwrap();
    let raw_changes: Vec<(u32, u16, Vec<u8>)> = (0..16u32)
        .filter(|d| matches!(d % 6, 2 | 3))
        .map(|d| {
            (
                d,
                DOC_FLAG_HAS_GRAPH,
                bincode::serialize(&expected_graphs[d as usize].clone().unwrap()).unwrap(),
            )
        })
        .collect();
    rewrite_slots(&p, &raw_changes);
    let shard = Shard::open(&p).unwrap();
    assert!(shard.meta().symbol_id_complete);
    assert!(shard.has_symbol_id_index());
    assert_eq!(shard.doc_count(), 16);

    // Collect expected (docid, node_idx) per ID and verify exact agreement.
    let mut want_by_id: BTreeMap<String, Vec<(u32, u32)>> = BTreeMap::new();
    for (d, per_node) in expected_per_doc.iter().enumerate() {
        assert_eq!(
            shard.has_graph(d as u32),
            per_node.is_some(),
            "HAS_GRAPH doc {d}"
        );
        if let Some(ids) = per_node {
            let expect_zstd = !matches!(d % 6, 2 | 3);
            assert_eq!(shard.doc_flags(d as u32) & DOC_FLAG_GRAPH_ZSTD != 0, expect_zstd);
            let g = shard.file_graph(d as u32).unwrap();
            assert_eq!(Some(g.clone()), expected_graphs[d]);
            for (ni, id) in ids.iter().enumerate() {
                want_by_id
                    .entry(id.clone())
                    .or_default()
                    .push((d as u32, ni as u32));
            }
        }
    }

    let mut all_hit_pairs = BTreeSet::new();
    for (id, want) in &want_by_id {
        let mut got = shard.symbol_id_postings(id);
        got.sort_unstable();
        assert_eq!(&got, want, "postings for {id}");
        for &(d, ni) in &got {
            let g = shard.file_graph(d).unwrap();
            let node_ref = &g.nodes[ni as usize];
            // recompute reference IDs of that doc and confirm node ni hashes to id
            let dm = shard.doc(d).unwrap();
            let repo = &shard.meta().repos[dm.repo_id as usize];
            let ids = ref_graph_ids(repo, &dm.path, &g);
            assert_eq!(&ids[ni as usize], id, "node {ni} name={} maps to its own ID", node_ref.name);
            all_hit_pairs.insert((id.clone(), d, ni));
        }
    }
    // No postings exist for any unrequested key: count total pairs via a stream
    // of all FST keys is crate-private, so cross-check that total expected hits
    // cover every graph node and that legacy docs contributed zero entries.
    let total_graph_nodes: usize = expected_graphs
        .iter()
        .map(|g| g.as_ref().map_or(0, |g| g.nodes.len()))
        .sum();
    assert_eq!(all_hit_pairs.len(), total_graph_nodes);

    // Also verify the shared indexio-types helpers agree with the reference.
    for g in expected_graphs.iter().flatten() {
        let qnames = indexio_types::graph_qnames(g);
        let got = indexio_types::graph_ids("repo-a", "p.rs", g, &qnames);
        let want = ref_graph_ids("repo-a", "p.rs", g);
        assert_eq!(got, want);
    }

    // Shared ID across repos must stay distinct, while same ID in two docs lists both.
    let set = ShardSet::open_dir(dir.path()).unwrap();
    assert!(set.symbol_id_index_complete());
    for (id, want) in &want_by_id {
        let mut got = set.symbol_id_lookup(id).unwrap();
        got.sort_unstable();
        let pairs: Vec<(u32, u32)> = got.iter().map(|&(_, d, ni)| (d, ni)).collect();
        assert_eq!(&pairs, want);
        assert!(got.iter().all(|&(si, _, _)| si == 0));
        for (d, ni) in pairs {
            let si = 0usize;
            assert!(set.has_graph(si, d));
            let g = set.file_graph(si, d).unwrap();
            assert!(g.nodes.get(ni as usize).is_some());
        }
    }
    assert_eq!(
        set.symbol_id_lookup("s00000000000000000000000000000000"),
        Some(Vec::new())
    );
}

#[test]
fn legacy_backfill_ids_match_graph_ids_even_with_param_changes() {
    let dir = tempfile::tempdir().unwrap();
    // (name, kind, start_line, end_line, scope, param_count_legacy, param_count_graph)
    let items = [
        ("run", SymbolKind::Method, 4u32, 8u32, "Foo", 1u32, 5u32),
        ("run", SymbolKind::Method, 12, 16, "Foo", 2, 0),
        ("run", SymbolKind::Method, 12, 16, "Foo", 0, 3),
        ("new", SymbolKind::Fn, 20, 22, "", 3, 1),
    ];
    let mut w = ShardWriter::new(dir.path()).unwrap();
    let mut expected_by_path: Vec<Vec<String>> = Vec::new();

    for d in 0..4u32 {
        let path = format!("src/backfill_{d}.rs");
        let legacy_items: Vec<(String, SymbolKind, u32, u32, String)> = items
            .iter()
            .map(|(n, k, sl, el, sc, _, _)| (n.to_string(), *k, *sl, *el, sc.to_string()))
            .collect();
        let legacy_ids = ref_legacy_ids("r", &path, &legacy_items);
        // Graph nodes with normalized/messy qnames and DIFFERENT param_count:
        // backfill IDs must be identical to the legacy IDs.
        let nodes: Vec<GraphNode> = items
            .iter()
            .enumerate()
            .map(|(_i, (n, k, sl, el, sc, _, pc_graph))| {
                let q = ref_legacy_qname_of(n, sc);
                let messy = if d % 2 == 0 {
                    format!(" :: {} ", q.replace("::", " :: "))
                } else {
                    q.clone()
                };
                node(n, &messy, *k, None, *sl, *el, *pc_graph)
            })
            .collect();
        let g = FileGraph {
            nodes,
            refs: Vec::new(),
            imports: Vec::new(),
        };
        assert_eq!(ref_graph_ids("r", &path, &g), legacy_ids);
        let (m, c, a) = make_art(&path, g);
        w.add_doc(&m, &c, &a).unwrap();
        expected_by_path.push(legacy_ids);
    }
    let p = w.finish(&["r".into()]).unwrap();
    let shard = Shard::open(&p).unwrap();
    for (d, ids) in expected_by_path.iter().enumerate() {
        for (ni, id) in ids.iter().enumerate() {
            assert_eq!(
                shard.symbol_id_postings(id),
                vec![(d as u32, ni as u32)],
                "doc {d} node {ni}"
            );
        }
    }
}

#[test]
fn live_filtering_tombstones_supersession_and_visibility() {
    let dir = tempfile::tempdir().unwrap();
    let p_old;
    let mut w = ShardWriter::new(dir.path()).unwrap();
    w.set_created_unix(1_700_000_000);
    let (m1, c1, a1) = make_art("src/dup.rs", tricky_graph(0));
    let (m2, c2, a2) = make_art("src/keep.rs", tricky_graph(3));
    w.add_doc(&m1, &c1, &a1).unwrap();
    w.add_doc(&m2, &c2, &a2).unwrap();
    p_old = w.finish(&["r".into()]).unwrap();

    let old = Shard::open(&p_old).unwrap();
    let old_dup_ids = ref_graph_ids("r", "src/dup.rs", &tricky_graph(0));
    let old_keep_id = ref_graph_ids("r", "src/keep.rs", &tricky_graph(3))[0].clone();
    // Node 0 of old doc 0: its stable ID is absent from the superseding doc's graph.
    let old_dup_unique = old_dup_ids[0].clone();
    assert_eq!(
        old.symbol_id_postings(&old_dup_unique),
        vec![(0, 0)],
        "doc 0 node 0 holds node 0's ID"
    );
    drop(old);

    let mut w = ShardWriter::new(dir.path()).unwrap();
    w.set_created_unix(1_700_000_100);
    let (mn, cn, an) = make_art("src/dup.rs", tricky_graph(3));
    w.add_doc(&mn, &cn, &an).unwrap();
    w.finish(&["r".into()]).unwrap();

    let mut set = ShardSet::open_dir(dir.path()).unwrap();
    assert!(set.symbol_id_index_complete());
    assert_eq!(set.len(), 2);
    // Raw Shard postings still include the superseded doc; ShardSet excludes it.
    let si_old = set.shards().iter().position(|s| s.path() == p_old).unwrap();
    assert_eq!(
        set.shards()[si_old].symbol_id_postings(&old_dup_unique),
        vec![(0, 0)]
    );
    assert!(set.symbol_id_postings(&old_dup_unique).is_empty());
    assert_eq!(set.symbol_id_lookup(&old_dup_unique), Some(Vec::new()));

    // Live lookup for keep.rs resolves to a real node with matching ID.
    let hits = set.symbol_id_lookup(&old_keep_id).unwrap();
    assert_eq!(hits.len(), 1);
    let (si, d, ni) = hits[0];
    assert!(set.is_live(si, d));
    assert_eq!(set.has_graph(si, d), true);
    // node_idx in bounds and re-hash matches queried ID
    let g = set.file_graph(si, d).unwrap();
    let repo = &set.shard(si).unwrap().meta().repos[set.doc(si, d).unwrap().repo_id as usize];
    assert_eq!(&ref_graph_ids(repo, &set.doc(si, d).unwrap().path, &g)[ni as usize], &old_keep_id);

    // Tombstone through ShardSet: cache invalidated, then persisted on reopen.
    let old_keep_hits_before = set.symbol_id_postings(&old_keep_id);
    assert_eq!(old_keep_hits_before.len(), 1);
    set.delete_docs(si, &[d]).unwrap();
    assert!(set.symbol_id_lookup(&old_keep_id).unwrap().is_empty());
    drop(set);
    let set = ShardSet::open_dir(dir.path()).unwrap();
    assert!(set.symbol_id_lookup(&old_keep_id).unwrap().is_empty());
    // superseded doc still excluded after reopen
    assert!(set.symbol_id_lookup(&old_dup_unique).unwrap().is_empty());

    // Visibility: hidden path and repo ACL filter ID lookup.
    let mut hidden = std::collections::HashSet::new();
    hidden.insert(("r".to_string(), "src/dup.rs".to_string()));
    let view = Visibility {
        hidden,
        allow: Some(Arc::new(|repo: &str| repo == "r")),
    };
    let hidden_set = ShardSet::open_layers(&[dir.path().to_path_buf()], view).unwrap();
    let dup_new_ids = ref_graph_ids("r", "src/dup.rs", &tricky_graph(3));
    for id in dup_new_ids {
        assert!(hidden_set.symbol_id_lookup(&id).unwrap().is_empty());
    }
    assert!(!hidden_set.symbol_id_index_complete() || hidden_set.symbol_id_lookup("s1").is_some());

    // Base + upper overlay: base has keep2.rs (live) and dup.rs (shadowed by upper).
    let base_dir = tempfile::tempdir().unwrap();
    let upper_dir = tempfile::tempdir().unwrap();
    let mut wb = ShardWriter::new(base_dir.path()).unwrap();
    wb.set_created_unix(1_700_000_000);
    let (mb1, cb1, ab1) = make_art("src/base_only.rs", tricky_graph(3));
    let (mb2, cb2, ab2) = make_art("src/dup.rs", tricky_graph(1));
    wb.add_doc(&mb1, &cb1, &ab1).unwrap();
    wb.add_doc(&mb2, &cb2, &ab2).unwrap();
    wb.finish(&["r".into()]).unwrap();

    let mut wu = ShardWriter::new(upper_dir.path()).unwrap();
    wu.set_created_unix(1_700_000_500);
    let (mu, cu, au) = make_art("src/dup.rs", tricky_graph(0));
    wu.add_doc(&mu, &cu, &au).unwrap();
    wu.finish(&["r".into()]).unwrap();

    let base = Arc::new(ShardSet::open_dir(base_dir.path()).unwrap());
    let over = ShardSet::open_over(
        &[upper_dir.path().to_path_buf()],
        base,
        Visibility::default(),
    )
    .unwrap();
    assert!(over.symbol_id_index_complete());
    let base_only_id = ref_graph_ids("r", "src/base_only.rs", &tricky_graph(3))[0].clone();
    let base_dup_ids = ref_graph_ids("r", "src/dup.rs", &tricky_graph(1));
    let got_base_only = over.symbol_id_lookup(&base_only_id).unwrap();
    assert_eq!(got_base_only.len(), 1);
    // base shards start at global shard index >= over.shards().len()
    assert!(got_base_only[0].0 >= over.shards().len());
    assert_eq!(over.file_graph(got_base_only[0].0, got_base_only[0].1).unwrap().nodes[got_base_only[0].2 as usize].name, "single");
    for id in base_dup_ids {
        let got = over.symbol_id_lookup(&id).unwrap();
        assert!(got.iter().all(|&(si, _, _)| si < over.shards().len()));
    }
}

#[test]
fn merge_preserves_live_id_resolution_and_old_shards_keep_fallback_signal() {
    // 1) Full ID coverage merges preserve exact live ID -> (repo, path, node_idx)
    let dir = tempfile::tempdir().unwrap();
    for k in 0..4u64 {
        let mut w = ShardWriter::new(dir.path()).unwrap();
        w.set_created_unix(1_700_000_000 + k * 10);
        let repos = vec!["r1".to_string(), "r2".to_string()];
        for i in 0..20u32 {
            let rid = ((k + u64::from(i)) % 2) as u32;
            let path = format!("src/{}/p{}.rs", repos[rid as usize], i % 12);
            let (mut m, c, a) = make_art(&path, tricky_graph((k as u32 + i) % 4));
            m.repo_id = rid;
            let hg = i % 5 != 0;
            w.add_doc_with_graph(&m, &c, &a, hg).unwrap();
        }
        let p = w.finish(&repos).unwrap();
        {
            let s = Shard::open(&p).unwrap();
            let mut rw = Vec::new();
            for d in 0..s.doc_count() as u32 {
                if s.has_graph(d) && d % 2 == 1 {
                    if let Some(g) = s.file_graph(d) {
                        rw.push((d, DOC_FLAG_HAS_GRAPH, bincode::serialize(&g).unwrap()));
                    }
                }
            }
            assert!(!rw.is_empty());
            drop(s);
            rewrite_slots(&p, &rw);
        }
        Shard::open(&p).unwrap().delete_docs(&[0, 3]).unwrap();
    }
    let mut set = ShardSet::open_dir(dir.path()).unwrap();

    // Snapshot expected live IDs via full graph scan (independent of ID postings).
    let expected_live = |set: &ShardSet| -> BTreeMap<String, BTreeSet<(String, String, u32)>> {
        let mut map: BTreeMap<String, BTreeSet<(String, String, u32)>> = BTreeMap::new();
        for (si, d, dm) in set.visible_docs() {
            if !set.has_graph(si, d) {
                continue;
            }
            let repo = &set.shard(si).unwrap().meta().repos[dm.repo_id as usize];
            let g = set.file_graph(si, d).unwrap();
            for (ni, id) in ref_graph_ids(repo, &dm.path, &g).into_iter().enumerate() {
                map.entry(id).or_default().insert((repo.clone(), dm.path.clone(), ni as u32));
            }
        }
        map
    };
    let before = expected_live(&set);
    assert!(before.len() > 30);
    for (id, want) in &before {
        let mut got = BTreeSet::new();
        for (si, d, ni) in set.symbol_id_lookup(id).unwrap() {
            let dm = set.doc(si, d).unwrap();
            let repo = &set.shard(si).unwrap().meta().repos[dm.repo_id as usize];
            got.insert((repo.clone(), dm.path.clone(), ni));
        }
        assert_eq!(&got, want, "pre-merge ID {id}");
    }

    set.merge(dir.path(), 1).unwrap();
    assert_eq!(set.len(), 1);
    assert!(set.symbol_id_index_complete());
    let after = expected_live(&set);
    assert_eq!(after, before, "merge preserved live graph docs and node IDs");
    for (id, want) in &after {
        let mut got = BTreeSet::new();
        for (si, d, ni) in set.symbol_id_lookup(id).unwrap() {
            let dm = set.doc(si, d).unwrap();
            let repo = &set.shard(si).unwrap().meta().repos[dm.repo_id as usize];
            got.insert((repo.clone(), dm.path.clone(), ni));
        }
        assert_eq!(&got, want, "post-merge ID {id}");
    }
    assert_eq!(set.symbol_id_lookup(&"s".to_string()).unwrap(), Vec::new());

    // 2) Merge in an old graph shard lacking sections 17/18 -> lookup falls back
    // with None, while graph/ref APIs and partial postings remain safe.
    let old_dir = tempfile::tempdir().unwrap();
    let mut w = ShardWriter::new(old_dir.path()).unwrap();
    w.set_created_unix(1_600_000_000);
    let (mo, co, ao) = make_art("src/old_only.rs", tricky_graph(3));
    w.add_doc(&mo, &co, &ao).unwrap();
    let old_p = w.finish(&["r1".into()]).unwrap();

    let (dc, created, flags, secs) = read_sections(&old_p);
    let stripped: Vec<_> = secs
        .into_iter()
        .filter(|(k, _)| *k != kind::SYMBOL_ID_FST && *k != kind::SYMBOL_ID_POST)
        .map(|(k, mut body)| {
            if k == kind::META {
                let mut v: serde_json::Value = serde_json::from_slice(&body).unwrap();
                v.as_object_mut().unwrap().remove("symbol_id_complete");
                body = serde_json::to_vec(&v).unwrap();
            }
            (k, body)
        })
        .collect();
    let stripped_path = old_dir.path().join("pre-id.cidx");
    write_sections(&stripped_path, dc, created, flags, &stripped);
    fs::remove_file(&old_p).unwrap();
    fs::rename(&stripped_path, &old_p).unwrap();

    let layered_old = ShardSet::open_dir(old_dir.path()).unwrap();
    assert_eq!(layered_old.len(), 1);
    assert!(!layered_old.symbol_id_index_complete());
    assert_eq!(layered_old.symbol_id_lookup("anything"), None);
    let old_only_id = ref_graph_ids("r1", "src/old_only.rs", &tricky_graph(3))[0].clone();
    assert!(layered_old.symbol_id_postings(&old_only_id).is_empty());
    assert!(layered_old.shards()[0].has_symbol_id_index() == false);
    assert!(layered_old.file_graph(0, 0).is_some());

    // Copy the ID-complete merged shard alongside the pre-ID shard and compact.
    let comp_path = set.shards()[0].path().to_path_buf();
    fs::copy(&comp_path, old_dir.path().join("newer-full.cidx")).unwrap();
    // ensure created order: copy preserves created_unix, which is newer than 1.6e9
    drop(set);
    let mut mixed = ShardSet::open_dir(old_dir.path()).unwrap();
    assert_eq!(mixed.len(), 2);
    assert!(!mixed.symbol_id_index_complete());
    assert!(mixed.symbol_id_lookup(&old_only_id).is_none());
    // Partial fan-out from complete shards still works and is live-filtered
    assert!(!mixed.symbol_id_postings(&after.keys().next().unwrap().clone()).is_empty());

    mixed.merge(old_dir.path(), 1).unwrap();
    assert_eq!(mixed.len(), 1);
    let compound = &mixed.shards()[0];
    assert!(!compound.has_symbol_id_index());
    assert!(!compound.meta().symbol_id_complete);
    assert_eq!(mixed.symbol_id_lookup(&old_only_id), None);
    let (si, d) = mixed.locate("r1", "src/old_only.rs").unwrap();
    assert!(mixed.file_graph(si, d).is_some());
    assert!(mixed.has_graph(si, d));
}

#[test]
fn corrupt_or_missing_id_sections_fall_back_without_panicking() {
    let dir = tempfile::tempdir().unwrap();
    let repos = vec!["rA".to_string(), "rB".to_string()];
    let mut w = ShardWriter::new(dir.path()).unwrap();
    for rid in 0..2u32 {
        let (mut m, c, a) = make_art("src/same.rs", tricky_graph(3));
        m.repo_id = rid;
        w.add_doc(&m, &c, &a).unwrap();
    }
    let p = w.finish(&repos).unwrap();

    // Repo/path included in hash: same qname/kind/ordinal in different repos differs.
    let id_a = ref_graph_ids("rA", "src/same.rs", &tricky_graph(3))[0].clone();
    let id_b = ref_graph_ids("rB", "src/same.rs", &tricky_graph(3))[0].clone();
    assert_ne!(id_a, id_b);
    let s = Shard::open(&p).unwrap();
    assert_eq!(s.symbol_id_postings(&id_a), vec![(0, 0)]);
    assert_eq!(s.symbol_id_postings(&id_b), vec![(1, 0)]);
    drop(s);

    // 1) Truncated / garbage FST in section 17 -> has_symbol_id_index false.
    {
        let (dc, created, hflags, mut secs) = read_sections(&p);
        let pos = secs.iter().position(|(k, _)| *k == kind::SYMBOL_ID_FST).unwrap();
        secs[pos].1 = b"not an fst".to_vec();
        let bad = dir.path().join("bad-fst.cidx");
        write_sections(&bad, dc, created, hflags, &secs);
        let s = Shard::open(&bad).unwrap();
        assert!(!s.has_symbol_id_index());
        assert!(s.symbol_id_postings(&id_a).is_empty());
        assert!(s.file_graph(0).is_some());
        fs::remove_file(&bad).unwrap();
    }

    // 2) Missing POST section only, with META flag still true -> incomplete.
    {
        let (dc, created, hflags, secs) = read_sections(&p);
        let secs: Vec<_> = secs.into_iter().filter(|(k, _)| *k != kind::SYMBOL_ID_POST).collect();
        let no_post = dir.path().join("no-post.cidx");
        write_sections(&no_post, dc, created, hflags, &secs);
        let s = Shard::open(&no_post).unwrap();
        assert!(s.meta().symbol_id_complete);
        assert!(!s.has_symbol_id_index());
        assert!(s.symbol_id_postings(&id_a).is_empty());
        fs::remove_file(&no_post).unwrap();
    }

    // 3) Corrupt posting payload bytes (truncated varints / out-of-bounds offset):
    //    reader truncates cleanly and never panics, live filtering still applies.
    {
        let (dc, created, hflags, mut secs) = read_sections(&p);
        let post_pos = secs.iter().position(|(k, _)| *k == kind::SYMBOL_ID_POST).unwrap();
        // Corrupt first payload's varint bytes to unterminated continuation bytes.
        let plen = u32::from_le_bytes(secs[post_pos].1[0..4].try_into().unwrap()) as usize;
        if plen > 0 {
            for b in &mut secs[post_pos].1[4..4 + plen] {
                *b = 0x80;
            }
        }
        // Also corrupt last payload's length prefix to huge value (out of bounds).
        let last_off = secs[post_pos].1.len() - 4;
        secs[post_pos].1[last_off..last_off + 4].copy_from_slice(&u32::MAX.to_le_bytes());
        let bad_dir = tempfile::tempdir().unwrap();
        let bad_post = bad_dir.path().join("bad-post.cidx");
        write_sections(&bad_post, dc, created, hflags, &secs);
        let s = Shard::open(&bad_post).unwrap();
        assert!(s.has_symbol_id_index());
        let _ = s.symbol_id_postings(&id_a);
        let _ = s.symbol_id_postings(&id_b);
        let _ = s.symbol_id_postings("szzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzz");
        drop(s);
        let set = ShardSet::open_dir(bad_dir.path()).unwrap();
        assert_eq!(set.len(), 1);
        assert!(set.symbol_id_lookup(&id_a).is_some());
        drop(set);
    }
}
