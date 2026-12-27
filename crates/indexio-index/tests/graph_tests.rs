//! Graph sections: roundtrip, postings, absent vs empty graph, legacy
//! compatibility, mixed shards, tombstones, merge and overlays.

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use indexio_index::{
    kind, Shard, ShardSet, ShardWriter, Visibility, DOC_FLAG_GRAPH_ZSTD, DOC_FLAG_HAS_GRAPH,
};
use indexio_types::{
    BlobId, CallRec, DocMeta, ExtractedArtifact, FileGraph, GraphImport, GraphNode, GraphRef, Lang,
    RefKind, SymbolKind, SymbolRec,
};

fn node(i: u32, name: &str, qual: &str) -> GraphNode {
    GraphNode {
        parent: if i == 0 { None } else { Some(i - 1) },
        name: name.to_string(),
        qualified_name: qual.to_string(),
        kind: SymbolKind::Method,
        start_byte: i * 40,
        end_byte: i * 40 + 38,
        start_line: i * 4 + 1,
        end_line: i * 4 + 3,
        col: 4,
        end_col: 30,
        signature: format!("pub fn {name}(x: u8) -> u8"),
        param_count: 1,
        flags: 1,
    }
}

fn gref(
    name: &str,
    qual: &str,
    from: Option<u32>,
    line: u32,
    import_alias: Option<u32>,
) -> GraphRef {
    GraphRef {
        kind: RefKind::Call,
        from_local: from,
        name: name.to_string(),
        qualifier: qual.to_string(),
        import_alias,
        target_local: None,
        line,
        col: 8,
        end_col: 8 + name.len() as u32,
        arg_count: 1,
        flags: 0,
    }
}

fn gimport(module: &str, name: &str, alias: &str, line: u32) -> GraphImport {
    GraphImport {
        module: module.to_string(),
        imported_name: name.to_string(),
        local_alias: alias.to_string(),
        line,
        col: 0,
        flags: 0,
    }
}

fn sample_graph(seed: u32) -> FileGraph {
    FileGraph {
        nodes: vec![
            node(0, &format!("Foo_{seed}"), &format!("Foo_{seed}")),
            node(1, "run", &format!("Foo_{seed}::run")),
        ],
        refs: vec![
            gref("helper", "util", Some(1), 3, Some(0)),
            gref("helper", "other", Some(1), 5, None),
            gref("run", "Bar", Some(1), 7, None),
        ],
        imports: vec![
            gimport("crate::net", "helper", "util", 1),
            gimport("./util.rs", "helper", "other", 2),
            gimport("os.path", "join", "pjoin", 3),
        ],
    }
}

fn make_doc(
    repo_id: u32,
    path: &str,
    graph: FileGraph,
    with_legacy: bool,
) -> (DocMeta, Vec<u8>, ExtractedArtifact) {
    let content = format!(
        "// content of {path} seed {}\n",
        graph.nodes.first().map_or(0, |n| n.start_byte)
    )
    .into_bytes();
    let mut symbols = Vec::new();
    let mut calls = Vec::new();
    if with_legacy {
        symbols.push(SymbolRec {
            name: "legacy_sym".into(),
            kind: SymbolKind::Fn,
            line: 1,
            col: 0,
            scope: String::new(),
        });
        calls.push(CallRec {
            callee: "legacy_call".into(),
            caller: "legacy_sym".into(),
            line: 2,
        });
    }
    let art = ExtractedArtifact {
        ngrams: Vec::new(),
        symbols,
        calls,
        raw_len: content.len() as u32,
        lang: Lang::Rust,
        graph,
    };
    let meta = DocMeta {
        blob: BlobId::from_content(&content),
        repo_id,
        path: path.to_string(),
        lang: Lang::Rust,
        raw_len: content.len() as u32,
    };
    (meta, content, art)
}

/// Drop sections with kind >= 12, optionally clear DOCS flags, and write a
/// fresh legacy-format shard into `out_dir` (the exact 11-section file an
/// older compactor produces). Header VERSION stays 1.
fn write_stripped_shard(src: &Path, out_dir: &Path, clear_flags: bool) -> PathBuf {
    const HEADER_LEN: usize = 64;
    const DIR_ENTRY_LEN: usize = 24;
    let data = fs::read(src).unwrap();
    assert_eq!(&data[0..8], b"CIDXSHD1");
    assert_eq!(
        u32::from_le_bytes(data[8..12].try_into().unwrap()),
        1,
        "VERSION stays 1"
    );
    let section_count = u32::from_le_bytes(data[12..16].try_into().unwrap()) as usize;
    let doc_count = u64::from_le_bytes(data[16..24].try_into().unwrap());
    let created = u64::from_le_bytes(data[24..32].try_into().unwrap());
    let flags = u32::from_le_bytes(data[32..36].try_into().unwrap());

    let mut sections: Vec<(u32, Vec<u8>)> = Vec::new();
    for i in 0..section_count {
        let e = HEADER_LEN + i * DIR_ENTRY_LEN;
        let k = u32::from_le_bytes(data[e..e + 4].try_into().unwrap());
        if k >= kind::GRAPH_DOC {
            continue;
        }
        let off = u64::from_le_bytes(data[e + 8..e + 16].try_into().unwrap()) as usize;
        let len = u64::from_le_bytes(data[e + 16..e + 24].try_into().unwrap()) as usize;
        let mut body = data[off..off + len].to_vec();
        if clear_flags && k == 1 {
            for rec in body.chunks_exact_mut(48) {
                rec[30] = 0;
                rec[31] = 0;
            }
        }
        sections.push((k, body));
    }

    let mut out = vec![0u8; HEADER_LEN];
    out[0..8].copy_from_slice(b"CIDXSHD1");
    out[8..12].copy_from_slice(&1u32.to_le_bytes());
    out[12..16].copy_from_slice(&(sections.len() as u32).to_le_bytes());
    out[16..24].copy_from_slice(&doc_count.to_le_bytes());
    out[24..32].copy_from_slice(&created.to_le_bytes());
    out[32..36].copy_from_slice(&flags.to_le_bytes());

    let mut dir = Vec::new();
    let mut off = (HEADER_LEN + sections.len() * DIR_ENTRY_LEN) as u64;
    for (k, body) in &sections {
        off = (off + 7) & !7;
        dir.extend_from_slice(&k.to_le_bytes());
        dir.extend_from_slice(&0u32.to_le_bytes());
        dir.extend_from_slice(&off.to_le_bytes());
        dir.extend_from_slice(&(body.len() as u64).to_le_bytes());
        off += body.len() as u64;
    }
    out.extend_from_slice(&dir);
    for (_, body) in &sections {
        while out.len() % 8 != 0 {
            out.push(0);
        }
        out.extend_from_slice(body);
    }
    let path = out_dir.join(format!("legacy-{}.cidx", unique_tag()));
    fs::write(&path, out).unwrap();
    path
}

fn unique_tag() -> String {
    static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let t = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    format!("{t:x}-{n:x}")
}

#[test]
fn graph_roundtrip_flags_and_postings() {
    let dir = tempfile::tempdir().unwrap();
    let mut w = ShardWriter::new(dir.path()).unwrap();
    let mut expected: Vec<FileGraph> = Vec::new();
    for i in 0..8u32 {
        let mut g = sample_graph(i);
        g.imports
            .push(gimport("<vector>", "push_back", "vb", 10 + i));
        g.imports
            .push(gimport("tokio::task", "spawn", "spawn_task", 20 + i));
        let (m, c, a) = make_doc(0, &format!("src/f{i}.rs"), g.clone(), true);
        w.add_doc(&m, &c, &a).unwrap();
        expected.push(g);
    }
    let (m, c, a) = make_doc(0, "src/legacy.rs", FileGraph::default(), true);
    w.add_doc(&m, &c, &a).unwrap();
    let path = w.finish(&["repo-a".into()]).unwrap();
    assert_eq!(
        &fs::read(&path).unwrap()[8..12],
        &1u32.to_le_bytes(),
        "VERSION == 1"
    );

    let shard = Shard::open(&path).unwrap();
    assert_eq!(shard.doc_count(), 9);
    for i in 0..8u32 {
        assert!(shard.has_graph(i));
        assert_ne!(shard.doc_flags(i) & DOC_FLAG_HAS_GRAPH, 0);
        assert_ne!(
            shard.doc_flags(i) & DOC_FLAG_GRAPH_ZSTD,
            0,
            "new writer compresses graph slots"
        );
        assert_eq!(shard.file_graph(i), Some(expected[i as usize].clone()));
    }
    assert!(!shard.has_graph(8));
    assert_eq!(shard.doc_flags(8) & DOC_FLAG_HAS_GRAPH, 0);
    assert_eq!(shard.file_graph(8), None);
    assert_eq!(shard.file_graph(99), None);
    assert_eq!(shard.file_graph(u32::MAX), None);
    assert!(!shard.has_graph(u32::MAX));

    assert_eq!(shard.symbol_postings("legacy_sym").len(), 9);
    assert_eq!(shard.call_postings("legacy_call").len(), 9);

    let rp = shard.ref_postings("helper");
    assert_eq!(rp.len(), 16);
    for (docid, ri) in &rp {
        assert!(*docid < 8);
        assert!(*ri == 0 || *ri == 1, "ref_idx indexes graph.refs");
        assert_eq!(
            shard.file_graph(*docid).unwrap().refs[*ri as usize].name,
            "helper"
        );
    }
    assert!(rp.contains(&(3, 0)) && rp.contains(&(3, 1)));

    assert_eq!(shard.import_postings("crate::net").len(), 8);
    assert!(shard
        .import_postings("crate::net")
        .iter()
        .all(|(d, ii)| *ii == 0 && *d < 8));
    assert_eq!(shard.import_postings("crate/net").len(), 8);
    assert!(
        shard.import_postings("util").len() >= 8,
        "./util.rs stem variant indexed"
    );
    assert_eq!(shard.import_postings("vector").len(), 8);
    assert_eq!(shard.import_postings("tokio/task").len(), 8);
    assert!(shard.ref_postings("does_not_exist").is_empty());
    assert!(shard.import_postings("no::such::mod").is_empty());

    let set = ShardSet::open_dir(dir.path()).unwrap();
    let mut want_runs: Vec<_> = (0..8u32).map(|d| (0usize, d, 2u32)).collect();
    want_runs.sort();
    assert_eq!(set.ref_postings("run"), want_runs);
    for (si, d, ri) in set.ref_postings("helper") {
        assert!(set.has_graph(si, d));
        assert_eq!(
            set.file_graph(si, d).unwrap().refs[ri as usize].name,
            "helper"
        );
    }
    assert_eq!(set.import_postings("crate::net").len(), 8);
    assert_eq!(set.import_postings("crate/net").len(), 8);
}

#[test]
fn absent_graph_is_distinguished_from_empty_graph() {
    let dir = tempfile::tempdir().unwrap();
    let mut w = ShardWriter::new(dir.path()).unwrap();

    let (m, c, a) = make_doc(0, "empty.rs", FileGraph::default(), false);
    w.add_doc_with_graph(&m, &c, &a, true).unwrap();
    let (m, c, a) = make_doc(0, "legacy_default.rs", FileGraph::default(), false);
    w.add_doc(&m, &c, &a).unwrap();
    let (m, c, a) = make_doc(0, "legacy_forced.rs", sample_graph(42), false);
    w.add_doc_with_graph(&m, &c, &a, false).unwrap();
    w.finish(&["r".into()]).unwrap();

    let mut set = ShardSet::open_dir(dir.path()).unwrap();
    let (s0, d0) = set.locate("r", "empty.rs").unwrap();
    let (s1, d1) = set.locate("r", "legacy_default.rs").unwrap();
    let (s2, d2) = set.locate("r", "legacy_forced.rs").unwrap();

    assert!(set.has_graph(s0, d0));
    assert_eq!(set.file_graph(s0, d0), Some(FileGraph::default()));
    assert!(set.file_graph(s0, d0).unwrap().refs.is_empty());

    assert!(!set.has_graph(s1, d1));
    assert_eq!(set.file_graph(s1, d1), None);
    assert!(!set.has_graph(s2, d2));
    assert_eq!(set.file_graph(s2, d2), None);
    assert!(set.ref_postings("helper").is_empty());
    assert!(set.import_postings("crate::net").is_empty());

    set.delete_docs(s0, &[d0]).unwrap();
    assert!(!set.has_graph(s0, d0));
    assert_eq!(set.file_graph(s0, d0), None);
    assert_eq!(set.file_graph(s0, 999), None);
    assert!(!set.has_graph(s0, 999));
    assert!(!set.has_graph(99, 0));
    assert_eq!(set.file_graph(99, 0), None);

    let reopened = ShardSet::open_dir(dir.path()).unwrap();
    assert_eq!(
        reopened.locate("r", "empty.rs"),
        None,
        "tombstone persisted"
    );
    let (rs, rd) = reopened.locate("r", "legacy_default.rs").unwrap();
    assert_eq!((rs, rd), (s1, d1));
    assert!(!reopened.has_graph(rs, rd));
}

#[test]
fn missing_and_corrupt_graph_sections_are_safe() {
    let base_dir = tempfile::tempdir().unwrap();
    let legacy_dir = tempfile::tempdir().unwrap();
    let legacy_flag_dir = tempfile::tempdir().unwrap();
    let shard_path = {
        let mut w = ShardWriter::new(base_dir.path()).unwrap();
        for i in 0..5u32 {
            let (m, c, a) = make_doc(0, &format!("f{i}.rs"), sample_graph(i), true);
            w.add_doc(&m, &c, &a).unwrap();
        }
        w.finish(&["r".into()]).unwrap()
    };

    write_stripped_shard(&shard_path, legacy_dir.path(), true);
    let stripped = ShardSet::open_dir(legacy_dir.path()).unwrap();
    for d in 0..5u32 {
        assert!(!stripped.has_graph(0, d));
        assert_eq!(stripped.file_graph(0, d), None);
        assert_eq!(stripped.doc(0, d).unwrap().path, format!("f{d}.rs"));
        assert!(!stripped.content(0, d).unwrap().is_empty());
    }
    assert_eq!(stripped.symbol_postings("legacy_sym").len(), 5);
    assert_eq!(stripped.call_postings("legacy_call").len(), 5);
    assert!(stripped.ref_postings("helper").is_empty());
    assert!(stripped.import_postings("crate::net").is_empty());
    assert_eq!(stripped.locate("r", "f3.rs"), Some((0, 3)));
    drop(stripped);

    // stripped sections but HAS_GRAPH flags left set in DOCS: still absent
    write_stripped_shard(&shard_path, legacy_flag_dir.path(), false);
    let sflags = ShardSet::open_dir(legacy_flag_dir.path()).unwrap();
    for d in 0..5u32 {
        assert!(!sflags.has_graph(0, d));
        assert_eq!(sflags.file_graph(0, d), None);
    }
    assert!(sflags.ref_postings("helper").is_empty());
    drop(sflags);

    let raw = fs::read(&shard_path).unwrap();
    let sc = u32::from_le_bytes(raw[12..16].try_into().unwrap()) as usize;
    let mut gd_dir = None;
    for i in 0..sc {
        let e = 64 + i * 24;
        let k = u32::from_le_bytes(raw[e..e + 4].try_into().unwrap());
        if k == kind::GRAPH_DOC {
            gd_dir = Some(e);
        }
    }
    let gd_dir = gd_dir.unwrap();
    let gd_off = u64::from_le_bytes(raw[gd_dir + 8..gd_dir + 16].try_into().unwrap()) as usize;
    let gd_len = u64::from_le_bytes(raw[gd_dir + 16..gd_dir + 24].try_into().unwrap()) as usize;

    let mut variants = Vec::new();
    let mut v1 = raw.clone();
    v1[gd_off..gd_off + 8].copy_from_slice(&((gd_len + 100) as u64).to_le_bytes());
    variants.push(v1);
    let mut v2 = raw.clone();
    v2[gd_off + 8..gd_off + 16].copy_from_slice(&16u64.to_le_bytes());
    variants.push(v2);
    let mut v3 = raw.clone();
    v3[gd_dir + 16..gd_dir + 24].copy_from_slice(&16u64.to_le_bytes());
    variants.push(v3);
    let mut v4 = raw.clone();
    v4[gd_dir + 16..gd_dir + 24].copy_from_slice(&12u64.to_le_bytes());
    variants.push(v4);
    let mut v5 = raw.clone();
    let first_end = u64::from_le_bytes(v5[gd_off + 8..gd_off + 16].try_into().unwrap()) as usize;
    for b in &mut v5[gd_off + 48..gd_off + first_end] {
        *b = 0xff;
    }
    variants.push(v5);

    for (i, bytes) in variants.into_iter().enumerate() {
        let cdir = tempfile::tempdir().unwrap();
        let p = cdir.path().join("corrupt.cidx");
        fs::write(&p, &bytes).unwrap();
        let s = Shard::open(&p).unwrap();
        if i == 4 {
            assert!(s.has_graph(0), "bounds are still valid in variant 4");
        } else {
            assert!(!s.has_graph(0), "variant {i}: doc 0 bounds rejected");
        }
        assert_eq!(s.file_graph(0), None, "variant {i}");
        let _ = s.ref_postings("helper");
        assert!(!s.content(0).unwrap().is_empty());
    }
}

#[test]
fn mixed_legacy_and_new_shards_newest_wins_and_tombstones() {
    let oldest_dir = tempfile::tempdir().unwrap();
    {
        let mut w = ShardWriter::new(oldest_dir.path()).unwrap();
        let mut g = sample_graph(1);
        g.refs.push(gref("unique_old_ref", "", None, 99, None));
        let (m, c, a) = make_doc(0, "shadowed.rs", g, true);
        w.add_doc(&m, &c, &a).unwrap();
        let (m, c, a) = make_doc(0, "new_wins.rs", sample_graph(2), true);
        w.add_doc_with_graph(&m, &c, &a, false).unwrap();
        w.finish(&["r".into()]).unwrap();
    }

    let mid_src_dir = tempfile::tempdir().unwrap();
    let mid_stripped_dir = tempfile::tempdir().unwrap();
    {
        let mut w = ShardWriter::new(mid_src_dir.path()).unwrap();
        let (m, c, a) = make_doc(0, "shadowed.rs", FileGraph::default(), true);
        w.add_doc(&m, &c, &a).unwrap();
        let (m, c, a) = make_doc(0, "legacy_only.rs", FileGraph::default(), true);
        w.add_doc(&m, &c, &a).unwrap();
        let p = w.finish(&["r".into()]).unwrap();
        write_stripped_shard(&p, mid_stripped_dir.path(), true);
    }

    let newest_dir = tempfile::tempdir().unwrap();
    {
        let mut w = ShardWriter::new(newest_dir.path()).unwrap();
        let mut g = sample_graph(9);
        g.refs.push(gref("unique_new_ref", "", None, 50, None));
        let (m, c, a) = make_doc(0, "new_wins.rs", g, true);
        w.add_doc(&m, &c, &a).unwrap();
        let (m, c, a) = make_doc(0, "tomb.rs", sample_graph(10), true);
        w.add_doc(&m, &c, &a).unwrap();
        w.finish(&["r".into()]).unwrap();
    }

    let layers: Vec<PathBuf> = vec![
        newest_dir.path().to_path_buf(),
        mid_stripped_dir.path().to_path_buf(),
        oldest_dir.path().to_path_buf(),
    ];
    let mut set = ShardSet::open_layers(&layers, Visibility::default()).unwrap();
    assert_eq!(set.len(), 3);

    let (si, d) = set.locate("r", "new_wins.rs").unwrap();
    assert_eq!(si, 0);
    assert!(set.has_graph(si, d));
    assert!(set
        .file_graph(si, d)
        .unwrap()
        .refs
        .iter()
        .any(|r| r.name == "unique_new_ref"));
    assert_eq!(set.ref_postings("unique_new_ref").len(), 1);

    let (si_s, d_s) = set.locate("r", "shadowed.rs").unwrap();
    assert_eq!(si_s, 1, "middle legacy shard shadows oldest graph version");
    assert!(!set.has_graph(si_s, d_s));
    assert_eq!(set.file_graph(si_s, d_s), None);
    assert!(
        set.ref_postings("unique_old_ref").is_empty(),
        "shadowed graph version excluded from ref fan-out"
    );

    let (si_l, d_l) = set.locate("r", "legacy_only.rs").unwrap();
    assert!(!set.has_graph(si_l, d_l));
    assert_eq!(set.file_graph(si_l, d_l), None);

    let (t_si, t_d) = set.locate("r", "tomb.rs").unwrap();
    assert!(set.has_graph(t_si, t_d));
    assert_eq!(
        set.import_postings("crate::net").len(),
        2,
        "new_wins and tomb; legacy_only is legacy"
    );
    set.delete_docs(t_si, &[t_d]).unwrap();
    assert!(!set.has_graph(t_si, t_d));
    assert_eq!(set.file_graph(t_si, t_d), None);
    assert_eq!(
        set.import_postings("crate::net").len(),
        1,
        "tombstoned doc excluded from import postings"
    );
    assert!(set
        .ref_postings("run")
        .iter()
        .all(|&(s, d, _)| !(s == t_si && d == t_d)));
}

#[test]
fn overlay_and_acl_filter_graph_reads_and_postings() {
    let base_dir = tempfile::tempdir().unwrap();
    let upper_dir = tempfile::tempdir().unwrap();
    let repos = ["alpha".to_string(), "beta".to_string()];
    {
        let mut w = ShardWriter::new(base_dir.path()).unwrap();
        for (rid, name) in [(0u32, "f.rs"), (0, "gone.rs"), (1, "other_repo.rs")] {
            let mut g = sample_graph(rid + 20);
            g.refs
                .push(gref(&format!("base_only_{rid}_{name}"), "", None, 11, None));
            let (m, c, a) = make_doc(rid, name, g, true);
            w.add_doc(&m, &c, &a).unwrap();
        }
        w.finish(&repos).unwrap();
    }
    {
        let mut w = ShardWriter::new(upper_dir.path()).unwrap();
        let mut g = sample_graph(77);
        g.refs.push(gref("overlay_marker", "", None, 12, None));
        let (m, c, a) = make_doc(0, "f.rs", g, true);
        w.add_doc(&m, &c, &a).unwrap();
        w.finish(&["alpha".to_string()]).unwrap();
    }

    let base = Arc::new(ShardSet::open_dir(base_dir.path()).unwrap());
    let hidden: BTreeSet<(String, String)> = [("alpha".to_string(), "gone.rs".to_string())]
        .into_iter()
        .collect();
    let allow_alpha: Arc<dyn Fn(&str) -> bool + Send + Sync> = Arc::new(|r: &str| r == "alpha");
    let upper = vec![upper_dir.path().to_path_buf()];
    let both = vec![
        upper_dir.path().to_path_buf(),
        base_dir.path().to_path_buf(),
    ];

    for view in [
        Visibility {
            hidden: hidden.iter().map(|(r, p)| (r.clone(), p.clone())).collect(),
            allow: None,
        },
        Visibility {
            hidden: hidden.iter().map(|(r, p)| (r.clone(), p.clone())).collect(),
            allow: Some(allow_alpha.clone()),
        },
    ] {
        let a = ShardSet::open_layers(&both, view.clone()).unwrap();
        let b = ShardSet::open_over(&upper, base.clone(), view.clone()).unwrap();
        for set in [&a, &b] {
            let want_imports = if view.allow.is_some() { 1 } else { 2 };
            assert_eq!(
                set.import_postings("crate::net").len(),
                want_imports,
                "overlay f.rs plus visible base docs"
            );
            assert_eq!(set.ref_postings("overlay_marker").len(), 1);
            for (si, d, _) in set.ref_postings("run") {
                assert!(set.has_graph(si, d));
            }
            let (_, _, dm) = set
                .visible_docs()
                .into_iter()
                .find(|(_, _, dm)| dm.path == "f.rs")
                .unwrap();
            let repo = set.shard(0).unwrap().meta().repos[0].clone();
            let (si, d) = set.locate(&repo, &dm.path).unwrap();
            assert!(set
                .file_graph(si, d)
                .unwrap()
                .refs
                .iter()
                .any(|r| r.name == "overlay_marker"));
            if view.allow.is_some() {
                assert!(set.locate("beta", "other_repo.rs").is_none());
            }
        }
        assert_eq!(a.ref_postings("run"), b.ref_postings("run"));
        assert_eq!(
            a.import_postings("crate::net"),
            b.import_postings("crate::net")
        );
    }
}

/// Canonical description of all live graph facts and fan-out lookups, keyed
/// by (repo, path) rather than (shard_idx, docid), so merged and unmerged sets
/// can be compared directly.
fn graph_view(set: &ShardSet) -> Vec<String> {
    let mut out = Vec::new();
    let key_of = |si: usize, d: u32| {
        let dm = set.doc(si, d).unwrap();
        let repo = set.shard(si).unwrap().meta().repos[dm.repo_id as usize].clone();
        format!("{repo}:{}", dm.path)
    };
    for (si, d, dm) in set.visible_iter() {
        let hg = set.has_graph(si, d);
        let g = set.file_graph(si, d);
        assert_eq!(hg, g.is_some());
        let repo = &set.shard(si).unwrap().meta().repos[dm.repo_id as usize];
        out.push(format!(
            "doc {repo}:{} hg={hg} g={:?}",
            dm.path,
            g.map(|gr| bincode::serialize(&gr).unwrap())
        ));
    }
    for name in ["helper", "run", "shared_target", "hot_ref"] {
        let mut v: Vec<String> = set
            .ref_postings(name)
            .into_iter()
            .map(|(si, d, ri)| {
                let g = set
                    .file_graph(si, d)
                    .expect("live ref posting doc has graph");
                let r = g.refs.get(ri as usize).expect("ref_idx within refs");
                assert_eq!(r.name, name);
                format!(
                    "{} #{ri} {} {} {:?}",
                    key_of(si, d),
                    r.line,
                    r.col,
                    r.qualifier
                )
            })
            .collect();
        v.sort();
        out.push(format!("ref {name}: {v:?}"));
    }
    for key in ["crate::net", "crate/net", "shared/mod", "os.path"] {
        let mut v: Vec<String> = set
            .import_postings(key)
            .into_iter()
            .map(|(si, d, ii)| {
                let g = set
                    .file_graph(si, d)
                    .expect("live import posting doc has graph");
                let imp = g
                    .imports
                    .get(ii as usize)
                    .expect("import_idx within imports");
                format!("{} #{ii} {}", key_of(si, d), imp.module)
            })
            .collect();
        v.sort();
        out.push(format!("imp {key}: {v:?}"));
    }
    out.sort();
    out
}

#[test]
fn multi_repo_merge_tombstones_and_merged_vs_unmerged_graph_results() {
    let dir = tempfile::tempdir().unwrap();
    let twin_dir = tempfile::tempdir().unwrap();
    let strip_tmp = tempfile::tempdir().unwrap();
    let repos_a = vec!["alpha".to_string(), "beta".to_string()];
    let repos_b = vec!["gamma".to_string(), "alpha".to_string()];

    // Oldest shard: repos [alpha, beta].
    let mut w = ShardWriter::new(dir.path()).unwrap();
    w.set_created_unix(1_700_000_000);
    for i in 0..12u32 {
        let mut g = sample_graph(i);
        g.refs.push(gref("hot_ref", "", None, i * 2 + 1, None));
        g.imports.push(gimport("shared/mod", "x", "x", 4));
        let path = format!("src/common_{}.rs", i % 6);
        let (m, c, a) = make_doc(i % 2, &path, g, true);
        w.add_doc(&m, &c, &a).unwrap();
    }
    let (m, c, a) = make_doc(1, "src/legacy_a.rs", FileGraph::default(), true);
    w.add_doc(&m, &c, &a).unwrap();
    w.finish(&repos_a).unwrap();

    // Middle shard: repos [gamma, alpha].
    let mut w = ShardWriter::new(dir.path()).unwrap();
    w.set_created_unix(1_700_000_100);
    for i in 0..8u32 {
        let mut g = sample_graph(100 + i);
        g.refs.push(gref("shared_target", "", None, 30 + i, None));
        let (m, c, a) = make_doc(i % 2, &format!("src/common_{}.rs", i % 6), g, true);
        w.add_doc(&m, &c, &a).unwrap();
    }
    w.finish(&repos_b).unwrap();

    // Newest shard: graph docs for alpha, then stripped to legacy on disk so
    // alpha:src/common_2.rs ends up shadowed by a graph-less newest version.
    let mut w = ShardWriter::new(dir.path()).unwrap();
    w.set_created_unix(1_700_000_200);
    let mut g = sample_graph(500);
    g.refs.push(gref("hot_ref", "", None, 777, None));
    let (m, c, a) = make_doc(0, "src/common_2.rs", g, true);
    w.add_doc(&m, &c, &a).unwrap();
    let newest_plain = w.finish(&["alpha".to_string()]).unwrap();
    let stripped = write_stripped_shard(&newest_plain, strip_tmp.path(), true);
    fs::remove_file(&newest_plain).unwrap();
    fs::rename(&stripped, dir.path().join("shard-newest-legacy.cidx")).unwrap();

    let mut set = ShardSet::open_dir(dir.path()).unwrap();
    assert_eq!(set.len(), 3);
    // pre-merge tombstones on two docs of shard 0
    set.delete_docs(2, &[0, 7]).unwrap(); // oldest shard is index 2 (newest first)
    drop(set);

    // Snapshot the pre-merge input files into twin_dir (same ages, tombstones).
    let input_paths: Vec<PathBuf> = fs::read_dir(dir.path())
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("cidx"))
        .collect();
    for p in &input_paths {
        fs::copy(p, twin_dir.path().join(p.file_name().unwrap())).unwrap();
    }

    // Late tombstones: written on `dir` by separate handles after `set` has
    // already loaded its bitmaps, and directly before opening `twin_set`.
    let mut set = ShardSet::open_dir(dir.path()).unwrap();
    let pre_merge_view = graph_view(&set);
    assert!(pre_merge_view.len() > 15);

    // Pick the oldest (repos_a) and middle (repos_b) shard filenames and
    // tombstone one doc in each behind `set`'s back (and on disk in twin_dir).
    let target_files: Vec<PathBuf> = {
        let mut v = Vec::new();
        for p in &input_paths {
            let s = Shard::open(p).unwrap();
            if s.meta().repos == repos_a || s.meta().repos == repos_b {
                v.push(PathBuf::from(p.file_name().unwrap()));
            }
        }
        v
    };
    assert_eq!(target_files.len(), 2);
    let late_docids = [3u32, 2u32];
    for (fname, docid) in target_files.iter().zip(late_docids) {
        for base in [dir.path(), twin_dir.path()] {
            Shard::open(&base.join(fname))
                .unwrap()
                .delete_docs(&[docid])
                .unwrap();
        }
    }

    // `set` still holds its pre-late-tombstone bitmaps: merge must forward them.
    let twin_set = ShardSet::open_dir(twin_dir.path()).unwrap();
    let before_merge = graph_view(&twin_set);

    set.merge(dir.path(), 1).unwrap();
    assert_eq!(set.len(), 1);
    assert_eq!(
        graph_view(&set),
        before_merge,
        "merged live graph view == unmerged live graph view"
    );
    assert_eq!(
        graph_view(&ShardSet::open_dir(dir.path()).unwrap()),
        before_merge,
        "reopened compound matches"
    );
    assert_eq!(graph_view(&twin_set), before_merge);

    let (lsi, ld) = set.locate("alpha", "src/common_2.rs").unwrap();
    assert!(
        !set.has_graph(lsi, ld),
        "newest stripped legacy shard wins and reports no graph"
    );
    assert_eq!(set.file_graph(lsi, ld), None);
    assert!(set.locate("beta", "src/legacy_a.rs").is_some());
    assert!(set
        .import_postings("shared/mod")
        .iter()
        .all(|&(s, d, _)| set.has_graph(s, d)));
}

#[test]
fn newest_stripped_legacy_shard_alone_shadows_graph_doc() {
    // Direct check without tombstone forwarding noise on common_2.rs.
    let dir = tempfile::tempdir().unwrap();
    let strip_dir = tempfile::tempdir().unwrap();
    {
        let mut w = ShardWriter::new(dir.path()).unwrap();
        w.set_created_unix(10);
        let (m, c, a) = make_doc(0, "src/common_2.rs", sample_graph(500), true);
        w.add_doc(&m, &c, &a).unwrap();
        w.finish(&["alpha".to_string()]).unwrap();
    }
    let older_p: PathBuf = fs::read_dir(dir.path())
        .unwrap()
        .next()
        .unwrap()
        .unwrap()
        .path();
    let mut w = ShardWriter::new(dir.path()).unwrap();
    w.set_created_unix(20);
    let (m, c, a) = make_doc(0, "src/common_2.rs", sample_graph(501), true);
    w.add_doc(&m, &c, &a).unwrap();
    let newer_p = w.finish(&["alpha".to_string()]).unwrap();
    let leg = write_stripped_shard(&newer_p, strip_dir.path(), true);
    fs::rename(leg, dir.path().join("shard-zz-newest-legacy.cidx")).unwrap();

    let set = ShardSet::open_dir(dir.path()).unwrap();
    let (si, d) = set.locate("alpha", "src/common_2.rs").unwrap();
    assert_eq!(
        set.shard(si).unwrap().path(),
        dir.path().join("shard-zz-newest-legacy.cidx")
    );
    assert!(d < 1);
    assert!(!set.has_graph(si, d));
    assert_eq!(set.file_graph(si, d), None);
    // the older graph version's specific graph is shadowed
    let older_g = set
        .shards()
        .iter()
        .find(|s| s.path() == older_p)
        .and_then(|s| s.file_graph(0))
        .unwrap();
    assert_eq!(older_g.nodes[0].name, "Foo_500");
}

type SectionList = Vec<(u32, Vec<u8>)>;

fn read_shard_sections(path: &Path) -> (u64, u64, u32, SectionList) {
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

fn write_section_list(path: &Path, dc: u64, created: u64, flags: u32, sections: &[(u32, Vec<u8>)]) {
    let mut out = vec![0u8; 64];
    out[0..8].copy_from_slice(b"CIDXSHD1");
    out[8..12].copy_from_slice(&1u32.to_le_bytes());
    out[12..16].copy_from_slice(&(sections.len() as u32).to_le_bytes());
    out[16..24].copy_from_slice(&dc.to_le_bytes());
    out[24..32].copy_from_slice(&created.to_le_bytes());
    out[32..36].copy_from_slice(&flags.to_le_bytes());
    let mut dir = Vec::new();
    let mut off = (64 + sections.len() * 24) as u64;
    for (k, body) in sections {
        off = (off + 7) & !7;
        dir.extend_from_slice(&k.to_le_bytes());
        dir.extend_from_slice(&0u32.to_le_bytes());
        dir.extend_from_slice(&off.to_le_bytes());
        dir.extend_from_slice(&(body.len() as u64).to_le_bytes());
        off += body.len() as u64;
    }
    out.extend_from_slice(&dir);
    for (_, body) in sections {
        while out.len() % 8 != 0 {
            out.push(0);
        }
        out.extend_from_slice(body);
    }
    fs::write(path, out).unwrap();
}

fn build_slots_section(slots: &[Vec<u8>]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut cur = ((slots.len() + 1) * 8) as u64;
    out.extend_from_slice(&cur.to_le_bytes());
    for s in slots {
        cur += s.len() as u64;
        out.extend_from_slice(&cur.to_le_bytes());
    }
    for s in slots {
        out.extend_from_slice(s);
    }
    out
}

fn slots_of(gd: &[u8], n: usize) -> Vec<Vec<u8>> {
    (0..n)
        .map(|i| {
            let start = u64::from_le_bytes(gd[i * 8..i * 8 + 8].try_into().unwrap()) as usize;
            let end =
                u64::from_le_bytes(gd[(i + 1) * 8..(i + 1) * 8 + 8].try_into().unwrap()) as usize;
            gd[start..end].to_vec()
        })
        .collect()
}

fn set_doc_flags(docs_sect: &mut [u8], docid: usize, flags: u16) {
    docs_sect[docid * 48 + 30..docid * 48 + 32].copy_from_slice(&flags.to_le_bytes());
}

#[test]
fn mixed_raw_and_zstd_slots_read_and_merge_transparently() {
    let dir = tempfile::tempdir().unwrap();
    let mixed_dir = tempfile::tempdir().unwrap();
    let mut expected = Vec::new();
    let mut w = ShardWriter::new(dir.path()).unwrap();
    for i in 0..6u32 {
        let g = sample_graph(i);
        let (m, c, a) = make_doc(0, &format!("src/g{i}.rs"), g.clone(), true);
        w.add_doc(&m, &c, &a).unwrap();
        expected.push(g);
    }
    for i in 6..8u32 {
        let (m, c, a) = make_doc(0, &format!("src/legacy{i}.rs"), FileGraph::default(), true);
        w.add_doc(&m, &c, &a).unwrap();
    }
    let src_path = w.finish(&["r".into()]).unwrap();
    drop(Shard::open(&src_path).unwrap());

    let (dc, created, hflags, mut sections) = read_shard_sections(&src_path);
    let gd_idx = sections
        .iter()
        .position(|(k, _)| *k == kind::GRAPH_DOC)
        .unwrap();
    let docs_idx = sections.iter().position(|(k, _)| *k == kind::DOCS).unwrap();
    let old_slots = slots_of(&sections[gd_idx].1, dc as usize);

    let mut new_slots = Vec::new();
    for d in 0..(dc as usize) {
        if d < 6 && d % 2 == 0 {
            // raw bincode slot with HAS_GRAPH only (no GRAPH_ZSTD)
            new_slots.push(bincode::serialize(&expected[d]).unwrap());
            set_doc_flags(&mut sections[docs_idx].1, d, DOC_FLAG_HAS_GRAPH);
        } else if d < 6 {
            // keep original zstd slot and flags
            new_slots.push(old_slots[d].clone());
        } else {
            new_slots.push(old_slots[d].clone());
            set_doc_flags(&mut sections[docs_idx].1, d, 0);
        }
    }
    sections[gd_idx].1 = build_slots_section(&new_slots);
    let mixed_path = mixed_dir.path().join("mixed.cidx");
    write_section_list(&mixed_path, dc, created, hflags, &sections);

    let shard = Shard::open(&mixed_path).unwrap();
    for d in 0..6u32 {
        assert!(shard.has_graph(d));
        assert_eq!(shard.file_graph(d), Some(expected[d as usize].clone()));
        let is_zstd = d % 2 == 1;
        assert_eq!(shard.doc_flags(d) & DOC_FLAG_GRAPH_ZSTD != 0, is_zstd);
        assert_ne!(shard.doc_flags(d) & DOC_FLAG_HAS_GRAPH, 0);
    }
    assert_eq!(shard.ref_postings("helper").len(), 12);
    assert_eq!(shard.import_postings("crate::net").len(), 6);

    // Merge the mixed-encoding shard with a zstd-only shard and verify all
    // live graphs and postings survive identically.
    let merge_dir = tempfile::tempdir().unwrap();
    fs::copy(&mixed_path, merge_dir.path().join("a-mixed.cidx")).unwrap();
    {
        let mut w2 = ShardWriter::new(merge_dir.path()).unwrap();
        w2.set_created_unix(created + 1000);
        let (m, c, a) = make_doc(0, "src/extra.rs", sample_graph(99), true);
        w2.add_doc(&m, &c, &a).unwrap();
        w2.finish(&["r".to_string()]).unwrap();
    }
    let mut set = ShardSet::open_dir(merge_dir.path()).unwrap();
    assert_eq!(set.len(), 2);
    set.merge(merge_dir.path(), 1).unwrap();
    assert_eq!(set.len(), 1);
    for d in 0..6u32 {
        let (si, dd) = set.locate("r", &format!("src/g{d}.rs")).unwrap();
        assert!(set.has_graph(si, dd));
        assert_eq!(set.file_graph(si, dd), Some(expected[d as usize].clone()));
        assert_eq!(
            set.shard(si).unwrap().doc_flags(dd) & DOC_FLAG_GRAPH_ZSTD != 0,
            d % 2 == 1
        );
    }
    assert_eq!(set.ref_postings("helper").len(), 14);
}

#[test]
fn corrupt_zstd_graph_slots_fail_per_doc_without_panic_or_affecting_others() {
    let dir = tempfile::tempdir().unwrap();
    let mut w = ShardWriter::new(dir.path()).unwrap();
    for i in 0..4u32 {
        let (m, c, a) = make_doc(0, &format!("f{i}.rs"), sample_graph(10 + i), true);
        w.add_doc(&m, &c, &a).unwrap();
    }
    let src_path = w.finish(&["r".into()]).unwrap();
    drop(Shard::open(&src_path).unwrap());
    let (dc, created, hflags, sections) = read_shard_sections(&src_path);

    let gd_pos = sections
        .iter()
        .position(|(k, _)| *k == kind::GRAPH_DOC)
        .unwrap();
    let docs_pos = sections.iter().position(|(k, _)| *k == kind::DOCS).unwrap();
    let gd = &sections[gd_pos].1;

    type VariantFn<'a> = &'a dyn Fn(&mut SectionList);
    type KeptShard = (Shard, tempfile::TempDir);
    let run_variant = |mutate: VariantFn<'_>| -> KeptShard {
        let mut secs = sections.clone();
        mutate(&mut secs);
        let d = tempfile::tempdir().unwrap();
        let p = d.path().join("corrupt.cidx");
        write_section_list(&p, dc, created, hflags, &secs);
        let s = Shard::open(&p).unwrap();
        (s, d)
    };

    // 1. Corrupt zstd frame magic of slot 0: only doc 0 fails.
    let (s, _keep_dir) = run_variant(&|secs: &mut SectionList| {
        let slot_start = u64::from_le_bytes(gd[0..8].try_into().unwrap()) as usize;
        secs[gd_pos].1[slot_start..slot_start + 4].copy_from_slice(&[0, 0, 0, 0]);
    });
    assert!(s.has_graph(0));
    assert_eq!(s.file_graph(0), None);
    for d in 1..4u32 {
        assert_eq!(s.file_graph(d), Some(sample_graph(10 + d)));
    }
    assert_eq!(s.symbol_postings("legacy_sym").len(), 4);
    assert!(s.content(0).is_ok());
    drop(s);

    // 2. Truncate slot 0 from the start by moving its start offset forward
    // 3 bytes (slot 1's start offset[1] is untouched): decode fails cleanly.
    let (s, _keep_dir) = run_variant(&|secs: &mut SectionList| {
        let o0 = u64::from_le_bytes(gd[0..8].try_into().unwrap());
        secs[gd_pos].1[0..8].copy_from_slice(&(o0 + 3).to_le_bytes());
    });
    assert!(s.has_graph(0));
    assert_eq!(s.file_graph(0), None);
    assert_eq!(s.file_graph(1), Some(sample_graph(11)));
    drop(s);

    // 3. Mislabel raw bincode as zstd (HAS_GRAPH | GRAPH_ZSTD on raw slot).
    let (s, _keep_dir) = run_variant(&|secs: &mut SectionList| {
        let raw = bincode::serialize(&sample_graph(10)).unwrap();
        let mut slots = slots_of(gd, dc as usize);
        slots[0] = raw;
        secs[gd_pos].1 = build_slots_section(&slots);
        set_doc_flags(
            &mut secs[docs_pos].1,
            0,
            DOC_FLAG_HAS_GRAPH | DOC_FLAG_GRAPH_ZSTD,
        );
    });
    assert_eq!(s.file_graph(0), None);
    assert_eq!(s.file_graph(1), Some(sample_graph(11)));
    drop(s);

    // 4. Mislabel a zstd slot as raw bincode (clear GRAPH_ZSTD): fails decode.
    let (s, _keep_dir) = run_variant(&|secs: &mut SectionList| {
        set_doc_flags(&mut secs[docs_pos].1, 0, DOC_FLAG_HAS_GRAPH);
    });
    assert!(s.has_graph(0));
    assert_eq!(s.file_graph(0), None);
    assert_eq!(s.file_graph(1), Some(sample_graph(11)));
    drop(s);

    // 5. Out-of-bounds slot offsets with GRAPH_ZSTD set: has_graph false too.
    let (s, _keep_dir) = run_variant(&|secs: &mut SectionList| {
        secs[gd_pos].1[0..8].copy_from_slice(&u64::MAX.to_le_bytes());
    });
    assert!(!s.has_graph(0));
    assert_eq!(s.file_graph(0), None);
}
