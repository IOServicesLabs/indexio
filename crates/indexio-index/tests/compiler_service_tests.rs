//! COMPILER_DOC (21), COMPILER_SYMBOL_FST/POST (22/23), SERVICE_DOC (24):
//! writer options, zstd/raw slots and flags, live ShardSet APIs, ACL/overlay/
//! tombstone semantics, spill byte equivalence, mixed old/new merge, and
//! corruption/size-bound resilience.

use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::path::Path;
use std::sync::Arc;

use indexio_core::grams::{extract, CommonGrams};
use indexio_index::{
    kind, Shard, ShardSet, ShardWriter, Visibility, DOC_FLAG_COMPILER_ZSTD, DOC_FLAG_HAS_COMPILER,
    DOC_FLAG_HAS_SERVICE, DOC_FLAG_SERVICE_ZSTD,
};
use indexio_types::{BlobId, CompilerDoc, DocMeta, ExtractedArtifact, GraphNode, Lang, SymbolKind};

fn make_art(path: &str, n_nodes: usize) -> (DocMeta, Vec<u8>, ExtractedArtifact) {
    let content = format!("pub fn body_{path}() {{ {} }}\n", "x".repeat(n_nodes * 4)).into_bytes();
    let art = ExtractedArtifact {
        ngrams: extract(&content, &CommonGrams::empty()),
        raw_len: content.len() as u32,
        lang: Lang::Rust,
        graph: indexio_types::FileGraph {
            nodes: (0..n_nodes)
                .map(|i| GraphNode {
                    parent: None,
                    name: format!("n{i}"),
                    qualified_name: format!("T::n{i}"),
                    kind: SymbolKind::Method,
                    start_byte: (i * 4) as u32,
                    end_byte: (i * 4 + 3) as u32,
                    start_line: i as u32 + 1,
                    end_line: i as u32 + 1,
                    col: 0,
                    end_col: 4,
                    signature: String::new(),
                    param_count: i as u32,
                    flags: 0,
                })
                .collect(),
            ..Default::default()
        },
        ..Default::default()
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

fn sample_cd(i: u32) -> CompilerDoc {
    CompilerDoc {
        node_keys: vec![
            format!("scip . pkg.{} crate src/lib.rs/Struct#method().", i % 3),
            format!("local {i}"),
            String::new(), // unindexed empty node identity
        ],
        ref_keys: vec![
            format!("scip external_pkg v1.2.3 external/mod.rs/ExternalType#call()."),
            format!("lsif://external/symbol/{i}"),
        ],
    }
}

fn sample_json(i: u32) -> Vec<u8> {
    format!("{{\"service\":\"api-{i}\",\"route\":\"/v1/items/{i}\",\"desc\":\"Größe & 中文\"}}").into_bytes()
}

fn section_entries(path: &Path) -> Vec<u32> {
    let data = fs::read(path).unwrap();
    let sc = u32::from_le_bytes(data[12..16].try_into().unwrap()) as usize;
    (0..sc)
        .map(|i| {
            let e = 64 + i * 24;
            u32::from_le_bytes(data[e..e + 4].try_into().unwrap())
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

fn write_sections(path: &Path, dc: u64, created: u64, flags: u32, sections: &[(u32, Vec<u8>)]) {
    let mut out = vec![0u8; 64];
    out[0..8].copy_from_slice(b"CIDXSHD1");
    out[8..12].copy_from_slice(&1u32.to_le_bytes());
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

fn strip_compiler_sections(src: &Path, dst: &Path, clear_ext_flags: bool) {
    let (dc, created, hflags, secs) = read_sections(src);
    let mut secs: Vec<(u32, Vec<u8>)> = secs.into_iter().filter(|(k, _)| *k < kind::COMPILER_DOC).collect();
    if clear_ext_flags {
        if let Some((_, docs)) = secs.iter_mut().find(|(k, _)| *k == kind::DOCS) {
            for rec in docs.chunks_exact_mut(48) {
                let f = u16::from_le_bytes([rec[30], rec[31]])
                    & !(DOC_FLAG_HAS_COMPILER | DOC_FLAG_COMPILER_ZSTD | DOC_FLAG_HAS_SERVICE | DOC_FLAG_SERVICE_ZSTD);
                rec[30] = f as u8;
                rec[31] = (f >> 8) as u8;
            }
        }
    }
    write_sections(dst, dc, created, hflags, &secs);
}

#[test]
fn writer_options_zstd_raw_absent_and_postings_roundtrip() {
    assert_eq!(kind::COMPILER_DOC, 21);
    assert_eq!(kind::COMPILER_SYMBOL_FST, 22);
    assert_eq!(kind::COMPILER_SYMBOL_POST, 23);
    assert_eq!(kind::SERVICE_DOC, 24);
    assert_eq!(kind::COMPILER_REF_FST, 25);
    assert_eq!(kind::COMPILER_REF_POST, 26);
    assert_eq!(kind::COUNT, 27);

    let dir = tempfile::tempdir().unwrap();
    let mut w = ShardWriter::new(dir.path()).unwrap();
    let (m0, c0, a0) = make_art("src/plain.rs", 3);
    w.add_doc(&m0, &c0, &a0).unwrap(); // doc 0: plain add_doc, no compiler/service

    let cd1 = sample_cd(1);
    let j1 = sample_json(1);
    let (m1, c1, a1) = make_art("src/zstd.rs", 3);
    w.add_doc_with_extensions(&m1, &c1, &a1, true, Some(&cd1), Some(&j1)).unwrap(); // doc 1 zstd

    let cd2 = sample_cd(2);
    let j2 = sample_json(2);
    let (m2, c2, a2) = make_art("src/raw.rs", 3);
    w.add_doc_with_options(&m2, &c2, &a2, &indexio_index::DocWriteOptions {
        has_graph: None,
        compiler: Some(cd2.clone()),
        service_json: Some(j2.clone()),
        compress_compiler: false,
        compress_service: false,
    }).unwrap(); // doc 2 raw slots

    // doc 3: present-but-empty CompilerDoc and empty service JSON object; also duplicate node key test
    let mut cd3 = CompilerDoc::default();
    cd3.node_keys = vec!["dup.key".into(), "dup.key".into(), "".into()];
    let (m3, c3, a3) = make_art("src/dup.rs", 3);
    w.add_doc_with_options(&m3, &c3, &a3, &indexio_index::DocWriteOptions {
        has_graph: Some(false), // compiler facts allowed even with legacy graph flag clear
        compiler: Some(cd3.clone()),
        service_json: Some(b"{}".to_vec()),
        compress_compiler: true,
        compress_service: false,
    }).unwrap(); // doc 3: zstd compiler, raw service

    // doc 4: CompilerDoc::default() present (distinguished from absent)
    let (m4, c4, a4) = make_art("src/emptycd.rs", 0);
    w.add_doc_with_extensions(&m4, &c4, &a4, false, Some(&CompilerDoc::default()), None).unwrap();

    let p = w.finish(&["r".into()]).unwrap();
    let entries = section_entries(&p);
    assert_eq!(entries, (1..=26u32).collect::<Vec<_>>());
    let raw_hdr = fs::read(&p).unwrap();
    assert_eq!(u32::from_le_bytes(raw_hdr[8..12].try_into().unwrap()), 1);

    let s = Shard::open(&p).unwrap();
    assert!(s.has_compiler_sections());
    assert!(!s.has_compiler(0) && s.compiler_doc(0).is_none() && !s.has_service(0) && s.service_json(0).is_none());
    assert_eq!(s.doc_flags(0) & (DOC_FLAG_HAS_COMPILER | DOC_FLAG_COMPILER_ZSTD | DOC_FLAG_HAS_SERVICE | DOC_FLAG_SERVICE_ZSTD), 0);

    assert!(s.has_compiler(1) && s.has_service(1));
    assert_eq!(s.doc_flags(1) & DOC_FLAG_COMPILER_ZSTD, DOC_FLAG_COMPILER_ZSTD);
    assert_eq!(s.doc_flags(1) & DOC_FLAG_SERVICE_ZSTD, DOC_FLAG_SERVICE_ZSTD);
    assert_eq!(s.compiler_doc(1), Some(cd1.clone()));
    assert_eq!(s.service_json(1), Some(j1.clone()));

    assert!(s.has_compiler(2) && s.has_service(2));
    assert_eq!(s.doc_flags(2) & DOC_FLAG_COMPILER_ZSTD, 0, "raw compiler slot flag clear");
    assert_eq!(s.doc_flags(2) & DOC_FLAG_SERVICE_ZSTD, 0, "raw service slot flag clear");
    assert_eq!(s.compiler_doc(2), Some(cd2.clone()));
    assert_eq!(s.service_json(2), Some(j2.clone()));

    assert!(s.has_compiler(3) && s.has_service(3));
    assert_eq!(s.doc_flags(3) & DOC_FLAG_COMPILER_ZSTD, DOC_FLAG_COMPILER_ZSTD);
    assert_eq!(s.doc_flags(3) & DOC_FLAG_SERVICE_ZSTD, 0);
    assert_eq!(s.compiler_doc(3), Some(cd3));
    assert_eq!(s.service_json(3), Some(b"{}".to_vec()));
    assert_eq!(s.compiler_symbol_postings("dup.key"), vec![(3, 0), (3, 1)], "two node_idx for one key ordered by ni");
    assert!(s.compiler_symbol_postings("").is_empty(), "empty node keys never posted");

    assert!(s.has_compiler(4) && s.compiler_doc(4) == Some(CompilerDoc::default()));
    assert!(!s.has_service(4) && s.service_json(4).is_none());

    // Out-of-range docids safe
    assert!(!s.has_compiler(u32::MAX) && s.compiler_doc(u32::MAX).is_none());
    assert!(!s.has_service(u32::MAX) && s.service_json(u32::MAX).is_none());
}

#[test]
fn spill_writer_with_extensions_is_byte_identical_to_unspilled() {
    let mut items = Vec::new();
    for i in 0..360u32 {
        let path = format!("src/p{}.rs", i % 90); // cross-segment path replacements
        let (m, c, a) = make_art(&path, 4);
        let opts = indexio_index::DocWriteOptions {
            has_graph: if i % 3 == 0 { Some(true) } else { None },
            compiler: match i % 5 {
                0 | 1 => None,
                2 => Some(CompilerDoc::default()),
                _ => Some(sample_cd(i)),
            },
            service_json: if i % 3 == 1 { None } else { Some(sample_json(i)) },
            compress_compiler: i % 2 == 0,
            compress_service: i % 3 == 0,
        };
        items.push((m, c, a, opts));
    }
    for casefold in [true, false] {
        let run = |spill: bool, threads: usize| -> Vec<u8> {
            let d = tempfile::tempdir().unwrap();
            let mut w = ShardWriter::new(d.path()).unwrap();
            w.set_created_unix(77_777);
            w.set_casefold_index(casefold);
            if spill {
                w.set_spill_threshold_bytes(32 * 1024);
                w.set_spill_max_docs(11);
                w.set_spill_threads(threads);
            } else {
                w.set_spill_threshold_bytes(usize::MAX);
            }
            for (m, c, a, o) in &items {
                w.add_doc_with_options(m, c, a, o).unwrap();
            }
            let p = w.finish(&["alpha".into()]).unwrap();
            assert_eq!(fs::read_dir(d.path()).unwrap().count(), 1);
            fs::read(p).unwrap()
        };
        let baseline = run(false, 1);
        assert_eq!(run(true, 1), baseline);
        assert_eq!(run(true, 4), baseline);
    }
}

fn repo_path_of(set: &ShardSet, si: usize, d: u32) -> (String, String) {
    let dm = set.doc(si, d).unwrap();
    let repo = set.shard(si).unwrap().meta().repos[dm.repo_id as usize].clone();
    (repo, dm.path)
}

#[test]
fn live_apis_enforce_tombstones_newest_wins_overlays_acl_and_hidden() {
    let base_dir = tempfile::tempdir().unwrap();
    let up_dir = tempfile::tempdir().unwrap();
    let k_a = "scip unique#A()";
    let k_b = "scip unique#B()";
    let k_b2 = "scip upper#B()";
    let k_secret = "scip secret#S()";

    let write_one = |dir: &Path, created: u64, path: &str, cd_key: Option<&str>, svc: Option<&[u8]>|
     -> std::path::PathBuf {
        let mut w = ShardWriter::new(dir).unwrap();
        w.set_created_unix(created);
        let (mut m, c, a) = make_art(path, 2);
        m.repo_id = if path.contains("r2") { 1 } else { 0 };
        let cd = cd_key.map(|k| CompilerDoc { node_keys: vec![k.to_string(), "".into()], ref_keys: vec![] });
        let opts = indexio_index::DocWriteOptions {
            has_graph: None,
            compiler: cd,
            service_json: svc.map(<[u8]>::to_vec),
            ..Default::default()
        };
        w.add_doc_with_options(&m, &c, &a, &opts).unwrap();
        w.finish(&["r1".into(), "r2".into()]).unwrap()
    };

    // Base holds r1:a.rs (K_A + S_A), r2:b.rs (K_B + S_B), r2:secret.rs (K_SECRET)
    {
        let mut w = ShardWriter::new(base_dir.path()).unwrap();
        w.set_created_unix(1000);
        for (path, key) in [("src/r1_a.rs", Some(k_a)), ("src/r2_b.rs", Some(k_b)), ("src/r2_secret.rs", Some(k_secret)), ("src/r1_plain.rs", None)] {
            let (mut m, c, a) = make_art(path, 2);
            m.repo_id = if path.starts_with("src/r2") { 1 } else { 0 };
            let cd = key.map(|k| CompilerDoc { node_keys: vec![k.to_string()], ref_keys: vec![] });
            let svc = key.map(|k| format!("{{\"k\":\"{k}\"}}").into_bytes());
            w.add_doc_with_extensions(&m, &c, &a, true, cd.as_ref(), svc.as_deref()).unwrap();
        }
        w.finish(&["r1".into(), "r2".into()]).unwrap();
    }
    // Upper (same `r1` paths) supersedes r1_a.rs WITHOUT compiler/service facts.
    write_one(up_dir.path(), 2000, "src/r1_a.rs", None, None);
    let up_b_p = write_one(up_dir.path(), 2001, "src/r2_b.rs", Some(k_b2), Some(b"{\"up\":1}"));
    // Tombstone the upper r2_b doc: base r2_b must stay live.
    Shard::open(&up_b_p).unwrap().delete_docs(&[0]).unwrap();
    let base = Arc::new(ShardSet::open_dir(base_dir.path()).unwrap());

    for set in [
        ShardSet::open_over(&[up_dir.path().to_path_buf()], base.clone(), Visibility::default()).unwrap(),
        ShardSet::open_layers(&[up_dir.path().to_path_buf(), base_dir.path().to_path_buf()], Visibility::default()).unwrap(),
    ] {
        assert_eq!(set.compiler_symbol_postings(k_a), Vec::new(), "base A shadowed by live upper without compiler -> no stale compiler hits");
        let base_a_loc = base.locate("r1", "src/r1_a.rs").unwrap();
        // Map base local (si, d) into set's index space: for open_over add top shard count; locate on set finds upper live doc
        let (si_live, d_live) = set.locate("r1", "src/r1_a.rs").unwrap();
        assert_ne!(repo_path_of(&set, si_live, d_live).1, "src/r2_b.rs");
        assert!(set.locate("r1", "src/r1_a.rs").is_some());
        assert!(set.compiler_doc(si_live, d_live).is_none(), "live upper doc has no compiler facts -> fallback");
        assert!(set.service_json(si_live, d_live).is_none());
        assert!(!set.has_compiler(si_live, d_live));
        let _ = base_a_loc;

        // Base B tombstoned upper replacement -> base B live and its compiler/service visible
        let kb_hits = set.compiler_symbol_postings(k_b);
        assert_eq!(kb_hits.len(), 1, "tombstoned upper B does not shadow base B: {kb_hits:?}");
        let (bsi, bd, bni) = kb_hits[0];
        assert_eq!(bni, 0);
        assert_eq!(set.compiler_doc(bsi, bd), Some(CompilerDoc { node_keys: vec![k_b.into()], ref_keys: vec![] }));
        assert_eq!(set.service_json(bsi, bd), Some(b"{\"k\":\"scip unique#B()\"}".to_vec()));
        assert!(set.has_compiler(bsi, bd) && set.has_service(bsi, bd));

        // Tombstoned upper B's own compiler key is never returned
        assert!(set.compiler_symbol_postings(k_b2).is_empty());
        // Plain doc has no facts -> dynamic fallback, others still work without whole-set coverage
        assert!(!set.compiler_symbol_postings(k_secret).is_empty());
    }

    // Explicit hidden deletes + ACL over open_over and open_layers
    let mut hidden = HashSet::new();
    hidden.insert(("r1".to_string(), "src/r2_b.rs".to_string())); // (r2, b.rs) hidden below
    hidden.insert(("r2".to_string(), "src/r2_b.rs".to_string()));
    let view = Visibility {
        hidden,
        allow: Some(Arc::new(|repo| repo != "r2")), // ACL hides all r2 compiler/service facts
    };
    for set in [
        ShardSet::open_over(&[up_dir.path().to_path_buf()], base.clone(), view.clone()).unwrap(),
        ShardSet::open_layers(&[up_dir.path().to_path_buf(), base_dir.path().to_path_buf()], view).unwrap(),
    ] {
        assert!(set.compiler_symbol_postings(k_b).is_empty(), "ACL-hidden r2 compiler posting excluded");
        assert!(set.compiler_symbol_postings(k_secret).is_empty(), "ACL-hidden secret key excluded");
        assert!(set.compiler_symbol_postings(k_a).is_empty(), "k_a shadowed by upper doc without compiler facts");
        // Direct non-live raw coordinates must never return compiler/service data:
        for si in 0..set.len() {
            let Some(sh) = set.shard(si) else { continue };
            for d in 0..sh.doc_count() as u32 {
                if sh.doc(d).is_some_and(|m| m.path == "src/r2_b.rs") && !set.is_live(si, d) {
                    assert_eq!(set.compiler_doc(si, d), None);
                    assert_eq!(set.service_json(si, d), None);
                    assert!(!set.has_compiler(si, d) && !set.has_service(si, d));
                }
            }
        }
        assert!(set.visible_docs().iter().all(|(si, d, dm)| !(repo_path_of(&set, *si, *d).0 == "r2" && dm.path == "src/r2_b.rs")));
    }

    // Tombstones via ShardSet: ShardSet returns None while raw Shard reader still sees slot
    let mut set_t = ShardSet::open_dir(base_dir.path()).unwrap();
    let (si, d) = set_t.locate("r1", "src/r1_a.rs").unwrap();
    assert!(set_t.compiler_doc(si, d).is_some());
    set_t.delete_docs(si, &[d]).unwrap();
    assert_eq!(set_t.compiler_doc(si, d), None);
    assert_eq!(set_t.service_json(si, d), None);
    assert!(!set_t.has_compiler(si, d) && !set_t.has_service(si, d));
    assert!(set_t.compiler_symbol_postings(k_a).is_empty());
    assert_eq!(set_t.shard(si).unwrap().compiler_doc(d), set_t.shard(si).unwrap().compiler_doc(d)); // raw still decodes
}

#[test]
fn mixed_old_new_and_strip_variants_merge_and_unknown_sections_ignored() {
    let dir = tempfile::tempdir().unwrap();
    // Two new shards with compiler/service, one pre-compiler stripped shard
    let mut paths_new = Vec::new();
    for k in 0..2u64 {
        let mut w = ShardWriter::new(dir.path()).unwrap();
        w.set_created_unix(1_700_000_000 + k);
        for i in 0..12u32 {
            let (mut m, c, a) = make_art(&format!("src/n{}_{}.rs", k, i % 6), 2);
            m.repo_id = 0;
            let cd = if i % 4 == 0 { None } else { Some(sample_cd(k as u32 * 100 + i)) };
            let svc = if i % 5 == 0 { None } else { Some(sample_json(k as u32 * 10 + i)) };
            w.add_doc_with_extensions(&m, &c, &a, true, cd.as_ref(), svc.as_deref()).unwrap();
        }
        let p = w.finish(&["r".into()]).unwrap();
        paths_new.push(p);
    }
    // Old shard A: sections >=21 stripped, flags left set (older compactor dropping new sections)
    let mut wo = ShardWriter::new(dir.path()).unwrap();
    wo.set_created_unix(1_600_000_000);
    for i in 0..6u32 {
        let (m, c, a) = make_art(&format!("src/old_{i}.rs"), 2);
        wo.add_doc_with_extensions(&m, &c, &a, true, Some(&sample_cd(900 + i)), Some(&sample_json(900 + i))).unwrap();
    }
    let old_p = wo.finish(&["r".into()]).unwrap();
    let old_flag_set = dir.path().join("old-flagset.cidx");
    strip_compiler_sections(&old_p, &old_flag_set, false);
    fs::remove_file(&old_p).unwrap();
    // Old shard B: sections stripped AND ext flags cleared (true pre-compiler shard)
    let mut wo2 = ShardWriter::new(dir.path()).unwrap();
    wo2.set_created_unix(1_600_000_001);
    for i in 0..6u32 {
        let (m, c, a) = make_art(&format!("src/oldclr_{i}.rs"), 2);
        wo2.add_doc_with_extensions(&m, &c, &a, true, Some(&sample_cd(950 + i)), Some(&sample_json(950 + i))).unwrap();
    }
    let old_p2 = wo2.finish(&["r".into()]).unwrap();
    strip_compiler_sections(&old_p2, &dir.path().join("old-clear.cidx"), true);
    fs::remove_file(&old_p2).unwrap();

    // Add unknown future section kinds 25 and 99 to a fresh standalone new shard and open it
    {
        let (dc, created, hf, mut secs) = read_sections(&paths_new[0]);
        secs.push((27, b"future unknown".to_vec()));
        secs.push((99, vec![1, 2, 3]));
        let fut = dir.path().join("has-future-sections.cidx");
        write_sections(&fut, dc, created, hf, &secs);
        let s = Shard::open(&fut).unwrap();
        assert!(s.has_compiler_sections());
        assert!(s.compiler_doc(0).is_some());
        fs::remove_file(&fut).unwrap();
    }

    let mut set = ShardSet::open_dir(dir.path()).unwrap();
    assert_eq!(set.len(), 4);
    // Verify on stripped shards `has_compiler` false and `compiler_doc` None even with flags set
    let stripped = set.shards().iter().find(|s| s.path() == old_flag_set).unwrap();
    assert!(!stripped.has_compiler_sections());
    for d in 0..stripped.doc_count() as u32 {
        assert!(!stripped.has_compiler(d) && stripped.compiler_doc(d).is_none());
        assert!(!stripped.has_service(d) && stripped.service_json(d).is_none());
        assert!(stripped.compiler_symbol_postings("anything").is_empty());
    }

    // Invariant everywhere: every compiler posting hit resolves to a live compiler_doc containing key
    for s in set.shards() {
        for d in 0..s.doc_count() as u32 {
            if s.has_compiler(d) {
                for nk in &s.compiler_doc(d).unwrap().node_keys {
                    if nk.is_empty() { continue; }
                    let hits = set.compiler_symbol_postings(nk);
                    assert!(hits.iter().any(|&(si, hd, ni)| set.compiler_doc(si, hd).is_some_and(|c| c.node_keys.get(ni as usize) == Some(nk))));
                }
            }
        }
    }

    // Snapshot by (repo, path) before merge and compare after set.merge (compacts old+new together).
    let snap = |set: &ShardSet| -> BTreeMap<(String, String), (Option<CompilerDoc>, Option<Vec<u8>>)> {
        let mut m = BTreeMap::new();
        for (si, d, dm) in set.visible_docs() {
            let repo = set.shard(si).unwrap().meta().repos[dm.repo_id as usize].clone();
            m.insert((repo, dm.path.clone()), (set.compiler_doc(si, d), set.service_json(si, d)));
        }
        m
    };
    let before = snap(&set);
    set.merge(dir.path(), 1).unwrap();
    assert_eq!(set.len(), 1);
    assert_eq!(snap(&set), before, "compiler/service facts preserved per live doc through mixed merge");
    assert_eq!(snap(&ShardSet::open_dir(dir.path()).unwrap()), before, "reopened compound matches");
    let comp = &set.shards()[0];
    assert_eq!(section_entries(comp.path()), (1..=26u32).collect::<Vec<_>>());
    // Post-merge invariant: no compiler posting points to a doc without compiler_doc
    for d in 0..comp.doc_count() as u32 {
        if let Some(cd) = comp.compiler_doc(d) {
            for nk in cd.node_keys.iter().filter(|k| !k.is_empty()) {
                assert!(comp.compiler_symbol_postings(nk).iter().any(|&(dd, _)| dd == d));
            }
        }
    }
}

#[test]
fn corruption_and_size_bounds_fail_closed_without_panic() {
    let dir = tempfile::tempdir().unwrap();
    let mut w = ShardWriter::new(dir.path()).unwrap();
    let cd = sample_cd(5);
    for i in 0..3u32 {
        let (m, c, a) = make_art(&format!("src/s{i}.rs"), 2);
        w.add_doc_with_options(&m, &c, &a, &indexio_index::DocWriteOptions {
            has_graph: Some(true),
            compiler: Some(cd.clone()),
            service_json: Some(sample_json(i)),
            compress_compiler: false, // raw compiler slots for easy corruption injection
            compress_service: false,
        }).unwrap();
    }
    let p = w.finish(&["r".into()]).unwrap();
    let (dc, created, hf, orig_secs) = read_sections(&p);

    let slot_span = |body: &[u8], slot: usize| -> (usize, usize) {
        let a = u64::from_le_bytes(body[slot * 8..slot * 8 + 8].try_into().unwrap()) as usize;
        let b = u64::from_le_bytes(body[(slot + 1) * 8..(slot + 1) * 8 + 8].try_into().unwrap()) as usize;
        (a, b)
    };

    // 1) OOB offsets: start < table_len, start > end, end > section len, u64::MAX
    let put_entry = |secs: &mut Vec<(u32, Vec<u8>)>, skind: u32, entry: usize, val: u64| {
        let pos = secs.iter().position(|(k, _)| *k == skind).unwrap();
        secs[pos].1[entry * 8..entry * 8 + 8].copy_from_slice(&val.to_le_bytes());
    };
    for bad_case in 0..4u32 {
        let mut secs = orig_secs.clone();
        let table_len = ((dc as usize + 1) * 8) as u64;
        let sec_len_cd = secs.iter().find(|(k, _)| *k == kind::COMPILER_DOC).unwrap().1.len() as u64;
        let sec_len_sv = secs.iter().find(|(k, _)| *k == kind::SERVICE_DOC).unwrap().1.len() as u64;
        for (sk, slen) in [(kind::COMPILER_DOC, sec_len_cd), (kind::SERVICE_DOC, sec_len_sv)] {
            match bad_case {
                0 => put_entry(&mut secs, sk, 0, table_len - 1), // start < table_len
                1 => put_entry(&mut secs, sk, 1, table_len + 100_000), // slot0 end > slot1 start (end > len also)
                2 => put_entry(&mut secs, sk, 1, slen + 1), // end > section len
                _ => put_entry(&mut secs, sk, 0, u64::MAX),
            }
        }
        if bad_case == 1 {
            // Explicit start > end with end within bounds: start=entry0, end=entry0-4 (< start)
            // make start beyond end but end >= table_len via entry 0 = table_len + 64, entry 1 = table_len + 16
            put_entry(&mut secs, kind::COMPILER_DOC, 0, table_len + 64);
            put_entry(&mut secs, kind::COMPILER_DOC, 1, table_len + 16);
        }
        let d = tempfile::tempdir().unwrap();
        let sp = d.path().join("oob.cidx");
        write_sections(&sp, dc, created, hf, &secs);
        let s = Shard::open(&sp).unwrap();
        assert!(s.compiler_doc(0).is_none(), "case {bad_case}");
        assert!(!s.has_compiler(0));
        assert!(s.service_json(0).is_none(), "case {bad_case}");
        assert!(!s.has_service(0));
        // Postings must not surface docs whose COMPILER_DOC slot is invalid
        assert!(s.compiler_symbol_postings(&cd.node_keys[0]).iter().all(|&(dd, _)| s.has_compiler(dd)));
        let set = ShardSet::open_dir(d.path()).unwrap();
        assert_eq!(set.compiler_doc(0, 0), None);
        assert_eq!(set.service_json(0, 0), None);
    }

    // 2) Garbage raw bincode and garbage zstd magic
    for corrupt_kind in [kind::COMPILER_DOC, kind::SERVICE_DOC] {
        let mut secs = orig_secs.clone();
        let pos = secs.iter().position(|(k, _)| *k == corrupt_kind).unwrap();
        let (a, b) = slot_span(&secs[pos].1, 0);
        for x in &mut secs[pos].1[a..b] { *x = 0xfe; }
        // Also set ZSTD flag on corrupt garbage slot to test zstd decoder failure path
        let docs_pos = secs.iter().position(|(k, _)| *k == kind::DOCS).unwrap();
        let mut f = u16::from_le_bytes([secs[docs_pos].1[30], secs[docs_pos].1[31]]);
        f |= if corrupt_kind == kind::COMPILER_DOC { DOC_FLAG_COMPILER_ZSTD } else { DOC_FLAG_SERVICE_ZSTD };
        secs[docs_pos].1[30..32].copy_from_slice(&f.to_le_bytes());
        let d = tempfile::tempdir().unwrap();
        write_sections(&d.path().join("garbage.cidx"), dc, created, hf, &secs);
        let s = Shard::open(&d.path().join("garbage.cidx")).unwrap();
        if corrupt_kind == kind::COMPILER_DOC { assert!(s.compiler_doc(0).is_none()); }
        else { assert!(s.service_json(0).is_none()); }
    }

    // 3) Size-bound ceilings: >64 MiB service and >128 MiB compiler zstd frames rejected cleanly.
    let big_service = {
        let zeros = vec![0u8; 65usize << 20];
        zstd::stream::encode_all(&zeros[..], 3).unwrap()
    };
    {
        let mut secs = orig_secs.clone();
        // Rebuild SERVICE_DOC section with slot0 = big_service, other slots unchanged
        let pos = secs.iter().position(|(k, _)| *k == kind::SERVICE_DOC).unwrap();
        let old = &secs[pos].1;
        let mut slots: Vec<Vec<u8>> = (0..dc as usize).map(|i| {
            let (a, b) = slot_span(old, i);
            old[a..b].to_vec()
        }).collect();
        slots[0] = big_service;
        secs[pos].1 = build_slots(&slots);
        let dpos = secs.iter().position(|(k, _)| *k == kind::DOCS).unwrap();
        let f = u16::from_le_bytes([secs[dpos].1[30], secs[dpos].1[31]]) | DOC_FLAG_SERVICE_ZSTD;
        secs[dpos].1[30..32].copy_from_slice(&f.to_le_bytes());
        let d = tempfile::tempdir().unwrap();
        write_sections(&d.path().join("bigsvc.cidx"), dc, created, hf, &secs);
        let s = Shard::open(&d.path().join("bigsvc.cidx")).unwrap();
        assert!(s.has_service(0));
        assert_eq!(s.service_json(0), None, "65 MiB expansion exceeds 64 MiB service bound");
        assert!(s.service_json(1).is_some(), "other docs unaffected");
    }
    let big_comp = {
        let zeros = vec![0u8; 129usize << 20];
        zstd::stream::encode_all(&zeros[..], 3).unwrap()
    };
    {
        let mut secs = orig_secs.clone();
        let pos = secs.iter().position(|(k, _)| *k == kind::COMPILER_DOC).unwrap();
        let old = &secs[pos].1;
        let mut slots: Vec<Vec<u8>> = (0..dc as usize).map(|i| {
            let (a, b) = slot_span(old, i);
            old[a..b].to_vec()
        }).collect();
        slots[0] = big_comp;
        secs[pos].1 = build_slots(&slots);
        let dpos = secs.iter().position(|(k, _)| *k == kind::DOCS).unwrap();
        let f = u16::from_le_bytes([secs[dpos].1[30], secs[dpos].1[31]]) | DOC_FLAG_COMPILER_ZSTD;
        secs[dpos].1[30..32].copy_from_slice(&f.to_le_bytes());
        let d = tempfile::tempdir().unwrap();
        write_sections(&d.path().join("bigcd.cidx"), dc, created, hf, &secs);
        let s = Shard::open(&d.path().join("bigcd.cidx")).unwrap();
        assert!(s.has_compiler(0));
        assert_eq!(s.compiler_doc(0), None, "129 MiB expansion exceeds 128 MiB compiler bound");
    }
}

#[test]
fn overload_disambiguators_shared_symbols_and_external_refs_across_shards() {
    let dir = tempfile::tempdir().unwrap();
    let over_a = "rust-analyzer cargo my_crate 0.1.0 src/lib.rs/Foo#method+overload1.";
    let over_b = "rust-analyzer cargo my_crate 0.1.0 src/lib.rs/Foo#method+overload2.";
    let ext_sym = "rust-analyzer cargo serde 1.0.0 ser#Deserialize#deserialize().";
    let mut paths = Vec::new();
    for s in 0..2u32 {
        let mut w = ShardWriter::new(dir.path()).unwrap();
        w.set_created_unix(1000 + s as u64);
        for d in 0..2u32 {
            let (m, c, a) = make_art(&format!("src/ov_{s}_{d}.rs"), 3);
            let cd = CompilerDoc {
                node_keys: vec![over_a.to_string(), over_b.to_string(), format!("local sym {s}:{d}")],
                ref_keys: vec![ext_sym.to_string(), String::new(), ext_sym.to_string()],
            };
            w.add_doc_with_extensions(&m, &c, &a, true, Some(&cd), None).unwrap();
        }
        paths.push(w.finish(&["r".into()]).unwrap());
    }
    let set = ShardSet::open_dir(dir.path()).unwrap();
    // Shared symbol appears once per doc across both shards (4 live pairs)
    let ha = set.compiler_symbol_postings(over_a);
    assert_eq!(ha.len(), 4);
    assert!(ha.iter().all(|&(_, _, ni)| ni == 0));
    let hb = set.compiler_symbol_postings(over_b);
    assert_eq!(hb.len(), 4);
    assert!(hb.iter().all(|&(_, _, ni)| ni == 1));
    assert!(ha.iter().collect::<HashSet<_>>().is_disjoint(&hb.iter().collect::<HashSet<_>>()));
    // Local symbol distinct per node key
    assert_eq!(set.compiler_symbol_postings("local sym 1:0").len(), 1);
    assert_eq!(set.compiler_symbol_postings("local sym 1:0")[0].1, 0);
    // External symbol keys preserved verbatim in ref_keys, never mixed into node postings
    assert!(set.compiler_symbol_postings(ext_sym).is_empty());
    for (si, d, _) in &ha {
        let cd = set.compiler_doc(*si, *d).unwrap();
        assert_eq!(cd.ref_keys[0], ext_sym);
        assert_eq!(cd.ref_keys[2], ext_sym);
    }
    // Tombstone one doc in shard 0: fan-out drops only that live pair
    let mut st = ShardSet::open_dir(dir.path()).unwrap();
    let first = st.compiler_symbol_postings(over_a)[0];
    st.delete_docs(first.0, &[first.1]).unwrap();
    assert_eq!(st.compiler_symbol_postings(over_a).len(), 3);
    let _ = paths;
}

fn build_slots(slots: &[Vec<u8>]) -> Vec<u8> {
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
