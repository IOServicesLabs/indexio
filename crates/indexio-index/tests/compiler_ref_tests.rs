//! Reverse compiler reference plane COMPILER_REF_FST=25 / COMPILER_REF_POST=26:
//! exact target compiler key -> (docid, ref_idx), display aliases vs bare names,
//! overload/external keys, multiple refs per doc/key, malformed alignment,
//! raw/zstd slots, live filtering, mixed old/new compaction, forced spill and
//! corruption bounds.

use std::collections::HashSet;
use std::fs;
use std::path::Path;
use std::sync::Arc;

use indexio_core::grams::{extract, CommonGrams};
use indexio_index::{
    kind, Shard, ShardSet, ShardWriter, Visibility, DOC_FLAG_COMPILER_ZSTD, DOC_FLAG_HAS_COMPILER,
};
use indexio_types::{
    BlobId, CompilerDoc, DocMeta, ExtractedArtifact, FileGraph, GraphNode, GraphRef, Lang, RefKind,
    SymbolKind,
};

fn make_graph_and_art(refs: &[(String, u32)], n_nodes: usize) -> (Vec<u8>, ExtractedArtifact) {
    let content = format!("source body {}\n", "z".repeat(refs.len() * 10)).into_bytes();
    let art = ExtractedArtifact {
        ngrams: extract(&content, &CommonGrams::empty()),
        raw_len: content.len() as u32,
        lang: Lang::Rust,
        symbols: Vec::new(),
        calls: Vec::new(),
        graph: FileGraph {
            nodes: (0..n_nodes)
                .map(|i| GraphNode {
                    parent: None,
                    name: format!("node{i}"),
                    qualified_name: format!("T::node{i}"),
                    kind: SymbolKind::Method,
                    start_byte: 0,
                    end_byte: 4,
                    start_line: i as u32 + 1,
                    end_line: i as u32 + 1,
                    col: 0,
                    end_col: 4,
                    signature: String::new(),
                    param_count: 0,
                    flags: 0,
                })
                .collect(),
            refs: refs
                .iter()
                .map(|(name, line)| GraphRef {
                    kind: RefKind::Call,
                    from_local: None,
                    name: name.clone(),
                    qualifier: "display_alias".to_string(),
                    import_alias: None,
                    target_local: None,
                    line: *line,
                    col: 2,
                    end_col: 2 + name.len() as u32,
                    arg_count: 0,
                    flags: 0,
                })
                .collect(),
            imports: Vec::new(),
        },
    };
    (content, art)
}

fn make_meta(path: &str, repo_id: u32, content: &[u8]) -> DocMeta {
    DocMeta {
        blob: BlobId::from_content(content),
        repo_id,
        path: path.to_string(),
        lang: Lang::Rust,
        raw_len: content.len() as u32,
    }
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

#[test]
fn section_ids_format_and_exact_keys_vs_display_aliases_and_multirefs() {
    assert_eq!(kind::SERVICE_DOC, 24);
    assert_eq!(kind::COMPILER_REF_FST, 25);
    assert_eq!(kind::COMPILER_REF_POST, 26);
    assert_eq!(kind::COUNT, 27);

    let dir = tempfile::tempdir().unwrap();
    let mut w = ShardWriter::new(dir.path()).unwrap();

    // Display/bare name is the alias `alias_call`, while compiler target key
    // points to a completely different original symbol `real_symbol`. Also
    // two separate refs to the same compiler key (ref_idx 0 and 2) and one to
    // an overload-disambiguated key and one external key and empty keys.
    let refs = vec![
        ("alias_call".to_string(), 10u32),
        ("other_bare".to_string(), 11),
        ("alias_call".to_string(), 25),
        ("fmt".to_string(), 30),
        ("external_ext".to_string(), 31),
        ("unresolved".to_string(), 32),
    ];
    let (c0, a0) = make_graph_and_art(&refs, 2);
    let k_real = "rust-analyzer cargo mycrate 1.0.0 src/lib.rs/real_symbol().";
    let k_over_a = "rust-analyzer cargo mycrate 1.0.0 src/lib.rs/over+1().";
    let k_over_b = "rust-analyzer cargo mycrate 1.0.0 src/lib.rs/over+2().";
    let k_ext = "scip-python pypi external-pkg 2.0 foo/bar.py#ExtSymbol#";
    let cd0 = CompilerDoc {
        node_keys: vec!["nodeA".into(), "nodeB".into()],
        ref_keys: vec![
            k_real.to_string(),        // ref 0 (bare name alias_call)
            String::new(),             // ref 1: unknown compiler target -> not posted
            k_real.to_string(),        // ref 2: second ref to same target key (ref_idx 2)
            k_over_a.to_string(),      // ref 3 (bare name fmt)
            k_ext.to_string(),         // ref 4 external symbol key
            String::new(),             // ref 5 empty -> not posted
        ],
    };
    let m0 = make_meta("src/a.rs", 0, &c0);
    w.add_doc_with_extensions(&m0, &c0, &a0, true, Some(&cd0), None).unwrap(); // doc 0 zstd

    // Doc 1: raw compiler slot, overload key b and shared k_real in a different doc.
    let (c1, a1) = make_graph_and_art(&[("fmt".into(), 5), ("other".into(), 8)], 2);
    let cd1 = CompilerDoc {
        node_keys: vec![],
        ref_keys: vec![k_over_b.to_string(), k_real.to_string()],
    };
    let m1 = make_meta("src/b.rs", 0, &c1);
    w.add_doc_with_options(&m1, &c1, &a1, &indexio_index::DocWriteOptions {
        has_graph: Some(true),
        compiler: Some(cd1.clone()),
        service_json: None,
        compress_compiler: false, // raw compiler slot
        compress_service: true,
    }).unwrap(); // doc 1 raw compiler slot

    // Doc 2: plain add_doc (no compiler facts) -> no ref postings, fallback
    let (c2, a2) = make_graph_and_art(&[("real_symbol".into(), 1)], 1);
    let m2 = make_meta("src/plain.rs", 0, &c2);
    w.add_doc(&m2, &c2, &a2).unwrap();

    let p = w.finish(&["r".into()]).unwrap();
    let data = fs::read(&p).unwrap();
    assert_eq!(u32::from_le_bytes(data[12..16].try_into().unwrap()), 26, "26 sections 1..=26");
    assert_eq!(u32::from_le_bytes(data[8..12].try_into().unwrap()), 1, "VERSION stays 1");

    let s = Shard::open(&p).unwrap();
    assert_eq!(s.doc_flags(1) & DOC_FLAG_HAS_COMPILER, DOC_FLAG_HAS_COMPILER);
    assert_eq!(s.doc_flags(1) & DOC_FLAG_COMPILER_ZSTD, 0, "doc 1 raw slot");

    // Reverse compiler key k_real -> ref_idx 0 and 2 of doc 0, and ref_idx 1 of doc 1.
    let got_real = s.compiler_ref_postings(k_real);
    assert_eq!(got_real, vec![(0, 0), (0, 2), (1, 1)], "exact target key hits all refs with ref_idx in ref_keys");
    // Bare display names do NOT collide with compiler keys: alias_call is not a compiler key
    assert!(s.compiler_ref_postings("alias_call").is_empty());
    assert!(s.compiler_ref_postings("fmt").is_empty());
    assert!(s.compiler_ref_postings("").is_empty(), "empty ref_keys entries never posted");

    assert_eq!(s.compiler_ref_postings(k_over_a), vec![(0, 3)]);
    assert_eq!(s.compiler_ref_postings(k_over_b), vec![(1, 0)]);
    assert_eq!(s.compiler_ref_postings(k_ext), vec![(0, 4)]);

    // Every hit maps back to exact ref_keys[ref_idx] and source ref at same index
    for key in [k_real, k_over_a, k_over_b, k_ext] {
        for (d, ri) in s.compiler_ref_postings(key) {
            let cd = s.compiler_doc(d).unwrap();
            assert_eq!(cd.ref_keys[ri as usize], key);
            if let Some(g) = s.file_graph(d) {
                assert!(g.refs.get(ri as usize).is_some());
            }
        }
    }
    // Doc 2 has no compiler facts -> compiler_ref_postings only lists docs with compiler facts
    assert!(s.compiler_ref_postings("real_symbol").is_empty());
}

#[test]
fn malformed_alignment_ref_idx_bounded_by_ref_keys_not_graph_refs() {
    let dir = tempfile::tempdir().unwrap();
    let mut w = ShardWriter::new(dir.path()).unwrap();
    let target_key = "compiler#malformed#alignment";
    // ref_keys longer than graph.refs (3 ref_keys vs 1 graph ref): ref_idx 1 and 2
    // exceed graph.refs.len(), but are valid positions in ref_keys and carry exact key.
    let (c0, a0) = make_graph_and_art(&[("r0".into(), 1)], 1);
    let cd_long = CompilerDoc {
        node_keys: vec![],
        ref_keys: vec![target_key.into(), target_key.into(), target_key.into()],
    };
    let m0 = make_meta("src/long.rs", 0, &c0);
    w.add_doc_with_extensions(&m0, &c0, &a0, true, Some(&cd_long), None).unwrap();

    // ref_keys shorter than graph.refs (1 ref_key vs 4 graph refs): only ref_idx 0 posted.
    let (c1, a1) = make_graph_and_art(&[("a".into(), 1), ("b".into(), 2), ("c".into(), 3), ("d".into(), 4)], 1);
    let cd_short = CompilerDoc { node_keys: vec![], ref_keys: vec![target_key.into()] };
    let m1 = make_meta("src/short.rs", 0, &c1);
    w.add_doc_with_extensions(&m1, &c1, &a1, true, Some(&cd_short), None).unwrap();

    let p = w.finish(&["r".into()]).unwrap();
    let s = Shard::open(&p).unwrap();
    let mut hits = s.compiler_ref_postings(target_key);
    hits.sort_unstable();
    assert_eq!(hits, vec![(0, 0), (0, 1), (0, 2), (1, 0)]);
    for (d, ri) in &hits {
        let cd = s.compiler_doc(*d).unwrap();
        assert_eq!(cd.ref_keys.get(*ri as usize).map(String::as_str), Some(target_key), "ref_idx always indexes ref_keys safely");
        if let Some(g) = s.file_graph(*d) {
            // Consumer-side bounds check on refs handles longer ref_keys gracefully:
            if g.refs.get(*ri as usize).is_none() { assert_eq!(*d, 0); }
        }
    }
}

#[test]
fn live_filtering_acl_hidden_overlay_supersession_and_tombstones() {
    let dir = tempfile::tempdir().unwrap();
    let k = "scip shared target#fn().";
    // Base has docs a.rs and b.rs in repo r1 (both ref to k); upper shadows a.rs without compiler facts.
    let mut wb = ShardWriter::new(dir.path()).unwrap();
    wb.set_created_unix(1000);
    let (c1, a1) = make_graph_and_art(&[("call".into(), 1)], 1);
    let m1 = make_meta("src/a.rs", 0, &c1);
    let (c2, a2) = make_graph_and_art(&[("call".into(), 1)], 1);
    let m2 = make_meta("src/b.rs", 0, &c2);
    wb.add_doc_with_extensions(&m1, &c1, &a1, true, Some(&CompilerDoc { node_keys: vec![], ref_keys: vec![k.into()] }), None).unwrap();
    wb.add_doc_with_extensions(&m2, &c2, &a2, true, Some(&CompilerDoc { node_keys: vec![], ref_keys: vec![k.into()] }), None).unwrap();
    wb.finish(&["r1".into()]).unwrap();

    let other_dir = tempfile::tempdir().unwrap();
    let mut wo = ShardWriter::new(other_dir.path()).unwrap();
    wo.set_created_unix(900);
    let (c3, a3) = make_graph_and_art(&[("call".into(), 1)], 1);
    let m3 = make_meta("src/secret.rs", 0, &c3);
    wo.add_doc_with_extensions(&m3, &c3, &a3, true, Some(&CompilerDoc { node_keys: vec![], ref_keys: vec![k.into()] }), None).unwrap();
    wo.finish(&["r2".into()]).unwrap();

    // Upper shadow doc at src/a.rs WITHOUT compiler facts + tombstone it? Test both:
    // 1) Live upper without compiler facts shadows base a.rs -> base a refs excluded.
    let up_dir = tempfile::tempdir().unwrap();
    {
        let mut wu = ShardWriter::new(up_dir.path()).unwrap();
        wu.set_created_unix(2000);
        let (cu, au) = make_graph_and_art(&[("call".into(), 1)], 1);
        let mu = make_meta("src/a.rs", 0, &cu);
        wu.add_doc(&mu, &cu, &au).unwrap(); // no compiler facts
        wu.finish(&["r1".into()]).unwrap();
    }
    let base = Arc::new(ShardSet::open_dir(dir.path()).unwrap());
    let over = ShardSet::open_over(&[up_dir.path().to_path_buf()], base.clone(), Visibility::default()).unwrap();
    let over_hits = over.compiler_ref_postings(k);
    assert_eq!(over_hits.len(), 1, "only unshadowed base b.rs ref live: {over_hits:?}");
    let (si, d, ri) = over_hits[0];
    assert_eq!(set_path(&over, si, d), "src/b.rs");
    assert_eq!(over.compiler_doc(si, d).unwrap().ref_keys[ri as usize], k);

    // Tombstone base b.rs via a mutable ShardSet -> 0 live refs while raw shard still has it
    let mut live_base = ShardSet::open_dir(dir.path()).unwrap();
    let raw_b = live_base.locate("r1", "src/b.rs").unwrap();
    assert_eq!(live_base.compiler_ref_postings(k).len(), 2);
    live_base.delete_docs(raw_b.0, &[raw_b.1]).unwrap();
    let after_del = live_base.compiler_ref_postings(k);
    assert_eq!(after_del.len(), 1, "one of two base refs tombstoned -> one left");
    assert_eq!(set_path(&live_base, after_del[0].0, after_del[0].1), "src/a.rs");
    assert!(live_base.compiler_ref_postings("other").is_empty());
    drop(live_base);
    let reopened = ShardSet::open_dir(dir.path()).unwrap();
    assert_eq!(reopened.compiler_ref_postings(k).len(), 1, "reopen honors persisted tombstone");
    // Raw Shard reader on unfiltered shard still sees both original postings for tombstoned doc:
    assert!(reopened.all_shards().any(|s| !s.compiler_ref_postings(k).is_empty()));

    // ACL + hidden across layered set (r2 hidden by ACL, b.rs hidden explicitly)
    let mut hidden = HashSet::new();
    hidden.insert(("r1".to_string(), "src/b.rs".to_string()));
    let view = Visibility { hidden, allow: Some(Arc::new(|repo| repo != "r2")) };
    let layered = ShardSet::open_layers(&[up_dir.path().to_path_buf(), other_dir.path().to_path_buf(), dir.path().to_path_buf()], view).unwrap();
    assert!(layered.compiler_ref_postings(k).is_empty(), "ACL-hidden r2 and hidden b.rs and shadowed a.rs all excluded");
    let _ = over.compiler_ref_postings("missing key");
}

fn set_path(set: &ShardSet, si: usize, d: u32) -> String {
    set.doc(si, d).unwrap().path
}

#[test]
fn mixed_old_partial_and_new_shards_compaction_and_spill_byte_equivalence() {
    let dir = tempfile::tempdir().unwrap();
    let target = "exact#compiler#target#sym";
    // Shard A: full new (26 sections) with ref_keys; Shard B: intermediate (sections 1..=24, no 25/26)
    // with compiler symbols present; Shard C: pre-compiler (sections 1..=20 only).
    let mut w_new = ShardWriter::new(dir.path()).unwrap();
    w_new.set_created_unix(3000);
    for i in 0..10u32 {
        let (c, a) = make_graph_and_art(&[("alias".into(), i + 1), ("other".into(), i + 50)], 2);
        let cd = CompilerDoc {
            node_keys: vec!["n".into(), "".into()],
            ref_keys: vec![target.to_string(), String::new()],
        };
        let m = make_meta(&format!("src/new_{i}.rs"), 0, &c);
        w_new.add_doc_with_options(&m, &c, &a, &indexio_index::DocWriteOptions {
            has_graph: Some(true), compiler: Some(cd), service_json: None,
            compress_compiler: i % 2 == 0, compress_service: true,
        }).unwrap();
    }
    w_new.finish(&["r".into()]).unwrap();

    let tmp_inter = tempfile::tempdir().unwrap();
    let mut wi = ShardWriter::new(tmp_inter.path()).unwrap();
    wi.set_created_unix(2000);
    for i in 0..6u32 {
        let (c, a) = make_graph_and_art(&[("alias".into(), i + 1)], 2);
        let cd = CompilerDoc { node_keys: vec!["n".into()], ref_keys: vec![target.to_string()] };
        let m = make_meta(&format!("src/inter_{i}.rs"), 0, &c);
        wi.add_doc_with_extensions(&m, &c, &a, true, Some(&cd), None).unwrap();
    }
    let p_inter_full = wi.finish(&["r".into()]).unwrap();
    let (dc, cr, hf, secs) = read_sections(&p_inter_full);
    let inter_only_24: Vec<_> = secs.iter().filter(|(k, _)| *k <= 24).cloned().collect();
    // Overwrite tmp_inter shard in place to be a 24-section intermediate shard too
    write_sections(&p_inter_full, dc, cr, hf, &inter_only_24);
    let p_inter = dir.path().join("intermediate-24.cidx");
    write_sections(&p_inter, dc, cr, hf, &inter_only_24);

    // Intermediate reader: compiler facts present, reverse refs section absent -> empty fallback
    {
        let s = Shard::open(&p_inter).unwrap();
        assert!(s.has_compiler(0));
        assert_eq!(s.compiler_symbol_postings("n").len(), 6, "symbol postings still work");
        assert!(s.compiler_ref_postings(target).is_empty(), "absent COMPILER_REF sections -> empty fallback");
    }

    {
        let mut set = ShardSet::open_dir(dir.path()).unwrap();
        assert_eq!(set.len(), 2); // new + intermediate
        assert_eq!(set.compiler_ref_postings(target).len(), 10, "only 10 refs from new shard live before merge");
        // Merge 2 shards into 1 compound via ShardSet::merge
        set.merge(dir.path(), 1).unwrap();
        assert_eq!(set.len(), 1);
        let after = set.compiler_ref_postings(target);
        assert_eq!(after.len(), 10, "compaction remaps new refs and leaves intermediate uncovered: {after:?}");
        for (si, d, ri) in &after {
            assert_eq!(set.compiler_doc(*si, *d).unwrap().ref_keys[*ri as usize], target);
            assert_eq!(set.doc(*si, *d).unwrap().path.starts_with("src/new_"), true);
        }
        // Also verify a compound with only the 2 intermediate shards (all old-intermediate)
        // compacts to 0 reverse-ref hits and still merges cleanly:
        let mut set2 = ShardSet::open_dir(tmp_inter.path()).unwrap();
        let _ = set2.merge(tmp_inter.path(), 1).unwrap();
        assert!(set2.compiler_ref_postings(target).is_empty());
        assert_dirs_clean(dir.path(), 1);
    }

    // Forced tiny spill vs unspilled byte equality on compiler ref_keys payloads
    let items: Vec<_> = (0..160u32).map(|i| {
        let (c, a) = make_graph_and_art(&[("x".into(), i + 1), ("y".into(), i + 2)], 2);
        let cd = CompilerDoc {
            node_keys: vec!["node".into()],
            ref_keys: vec![format!("key#{}", i % 9), String::new(), target.to_string()],
        };
        let m = make_meta(&format!("src/s{}.rs", i % 50), (i % 2) as u32, &c);
        let opts = indexio_index::DocWriteOptions {
            has_graph: Some(true), compiler: Some(cd), service_json: None,
            compress_compiler: i % 2 == 0, compress_service: true,
        };
        (m, c, a, opts)
    }).collect();
    let repos = vec!["r0".into(), "r1".into()];
    let run = |spill: bool, threads: usize| -> Vec<u8> {
        let d = tempfile::tempdir().unwrap();
        let mut w = ShardWriter::new(d.path()).unwrap();
        w.set_created_unix(777);
        if spill {
            w.set_spill_max_docs(4);
            w.set_spill_threshold_bytes(512);
            w.set_spill_threads(threads);
        } else {
            w.set_spill_threshold_bytes(usize::MAX);
        }
        for (m, c, a, o) in &items {
            w.add_doc_with_options(m, c, a, o).unwrap();
        }
        let p = w.finish(&repos).unwrap();
        assert_dirs_clean(d.path(), 1);
        fs::read(p).unwrap()
    };
    let base = run(false, 1);
    assert_eq!(run(true, 1), base);
    assert_eq!(run(true, 4), base);
}

fn assert_dirs_clean(dir: &Path, expected_cidx: usize) {
    let mut n = 0;
    for e in fs::read_dir(dir).unwrap() {
        let p = e.unwrap().path();
        assert_eq!(p.extension().and_then(|s| s.to_str()), Some("cidx"), "leftover non-cidx in {dir:?}");
        n += 1;
    }
    assert_eq!(n, expected_cidx);
}

#[test]
fn corrupted_and_stripped_compiler_ref_sections_fail_safely() {
    let dir = tempfile::tempdir().unwrap();
    let mut w = ShardWriter::new(dir.path()).unwrap();
    for i in 0..4u32 {
        let (c, a) = make_graph_and_art(&[("alias".into(), i + 1)], 1);
        let m = make_meta(&format!("src/f{i}.rs"), 0, &c);
        let cd = CompilerDoc { node_keys: vec!["node".into()], ref_keys: vec![format!("rk#{i}")], };
        w.add_doc_with_extensions(&m, &c, &a, true, Some(&cd), None).unwrap();
    }
    let p = w.finish(&["r".into()]).unwrap();

    // 1) Strip ONLY sections 25 and 26 (shard otherwise complete with COMPILER_DOC and symbol postings)
    {
        let (dc, cr, hf, secs) = read_sections(&p);
        let stripped: Vec<_> = secs.into_iter().filter(|(k, _)| *k < 25).collect();
        let sp = dir.path().join("no-ref-sections.cidx");
        write_sections(&sp, dc, cr, hf, &stripped);
        let s = Shard::open(&sp).unwrap();
        assert!(s.has_compiler(0));
        assert_eq!(s.compiler_symbol_postings("node").len(), 4);
        assert!(s.compiler_ref_postings("rk#1").is_empty());
        fs::remove_file(&sp).unwrap();
    }

    // 2) Missing POST section while FST present + corrupt FST bytes -> clean empty/no panic
    for mode in 0..2u32 {
        let (dc, cr, hf, secs) = read_sections(&p);
        let mut s2 = secs;
        if mode == 0 {
            s2.retain(|(k, _)| *k != kind::COMPILER_REF_POST);
        } else {
            let pos = s2.iter().position(|(k, _)| *k == kind::COMPILER_REF_FST).unwrap();
            s2[pos].1 = b"bad fst data".to_vec();
        }
        let d = tempfile::tempdir().unwrap();
        let sp = d.path().join("bad.cidx");
        write_sections(&sp, dc, cr, hf, &s2);
        let s = Shard::open(&sp).unwrap();
        assert!(s.compiler_ref_postings("rk#1").is_empty());
        let set = ShardSet::open_dir(d.path()).unwrap();
        assert!(set.compiler_ref_postings("rk#1").is_empty());
        assert!(set.compiler_symbol_postings("node").len() >= 1);
    }

    // 3) Garbage COMPILER_REF_POST payloads: decode stops cleanly, and even a crafted hit for
    //    an invalid compiler slot is filtered by has_compiler. Corrupt OOB slot of doc 1 in COMPILER_DOC.
    {
        let (dc, cr, hf, mut s2) = read_sections(&p);
        // Corrupt doc 1's COMPILER_DOC end offset to u64::MAX -> has_compiler(1) false
        let cd_pos = s2.iter().position(|(k, _)| *k == kind::COMPILER_DOC).unwrap();
        s2[cd_pos].1[16..24].copy_from_slice(&u64::MAX.to_le_bytes());
        // Corrupt first COMPILER_REF_POST payload bytes with 0xff unterminated varints
        let pr_pos = s2.iter().position(|(k, _)| *k == kind::COMPILER_REF_POST).unwrap();
        let plen = u32::from_le_bytes(s2[pr_pos].1[0..4].try_into().unwrap()) as usize;
        for b in &mut s2[pr_pos].1[4..4 + plen] { *b = 0xff; }
        let d = tempfile::tempdir().unwrap();
        write_sections(&d.path().join("corrupt.cidx"), dc, cr, hf, &s2);
        let s = Shard::open(&d.path().join("corrupt.cidx")).unwrap();
        let _ = s.compiler_ref_postings("rk#0");
        let set = ShardSet::open_dir(d.path()).unwrap();
        assert!(set.compiler_ref_postings("rk#1").iter().all(|&(si, d, ri)| {
            set.compiler_doc(si, d).is_some_and(|cd| cd.ref_keys.get(ri as usize).is_some())
        }));
    }
}
