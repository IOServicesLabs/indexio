//! Segmented spill ShardWriter: byte-for-byte parity with the legacy
//! unspilled writer across tiny forced segments, thread counts, casefold
//! planes and dict/no-dict corpora; cleanup; subsequent compaction; and
//! write throughput measurements.

use std::collections::{BTreeSet, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use fs2::FileExt;
use indexio_core::grams::{extract, CommonGrams};
use indexio_index::{Shard, ShardSet, ShardWriter};
use indexio_types::{
    BlobId, CallRec, DocMeta, ExtractedArtifact, FileGraph, GraphImport, GraphNode, GraphRef, Lang,
    RefKind, SymbolKind, SymbolRec,
};

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0 >> 33
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n.max(1) as u64) as usize
    }
}

const WORDS: [&str; 30] = [
    "fn", "pub", "struct", "impl", "return", "Result", "HashMap", "tokio", "spawn", "Vec",
    "String", "usize", "match", "Some", "None", "Error", "async", "await", "crate", "module",
    "Größe", "Straße", "中文", "café", "Delta", "OVERLOAD", "Overload", "sigma", "SIGMA", "x",
];

fn rich_item(rng: &mut Lcg, idx: usize, n_slots: usize) -> (DocMeta, Vec<u8>, ExtractedArtifact, bool) {
    let repo_id = rng.below(4) as u32;
    let slot = rng.below(n_slots);
    let path = format!("src/mod{}/file_{slot:03}.rs", slot % 7);
    let mut text = String::new();
    let target_words = 80 + rng.below(900);
    for i in 0..target_words {
        text.push_str(WORDS[rng.below(WORDS.len())]);
        text.push(if i % 11 == 0 { '\n' } else { ' ' });
    }
    text.push_str(&format!(" unique_tag_{} {}", idx, rng.next()));
    // A few docs in the first 512 are > 64 KiB to exercise DICT_SAMPLE_BYTES caps.
    let content = if idx < 8 {
        let mut big = text.into_bytes();
        while big.len() < 80 * 1024 {
            big.extend_from_slice(b"BIG_SAMPLE_BLOCK abcdefghijklmnopqrstuvwxyz\n");
        }
        big
    } else if idx % 97 == 0 {
        Vec::new() // empty file -> no grams
    } else {
        text.into_bytes()
    };

    let mut ngrams = extract(&content, &CommonGrams::empty());
    if !ngrams.is_empty() && idx % 4 == 0 {
        // duplicate gram (non-adjacent in the original artifact list)
        let g = ngrams[ngrams.len() / 2].clone();
        ngrams.insert(0, g);
    }
    if ngrams.len() > 3 {
        // unsorted artifact gram list (writer groups by key anyway)
        let k = ngrams.len() % 3 + 1;
        ngrams.rotate_left(k);
    }

    let mut symbols = Vec::new();
    let n_sym = rng.below(14);
    for k in 0..n_sym {
        let base = ["run", "open", "Foo", "bar", "implFn", "Zebra", "alpha", "größe", "über"][rng.below(9)];
        symbols.push(SymbolRec {
            name: base.to_string(),
            kind: SymbolKind::from_u8((k + idx % 7) as u8 % 13),
            line: (k * 3 + 1) as u32,
            col: (k % 4) as u32,
            scope: ["Zoo", "Alpha", "Beta::Inner", "", "Γ::Δ", "Alpha"][rng.below(6)].to_string(),
        });
    }
    let calls: Vec<CallRec> = (0..rng.below(20))
        .map(|k| CallRec {
            callee: WORDS[rng.below(WORDS.len())].to_string(),
            caller: ["Zoo::run", "Alpha::open", "caller_x", "", "caller_x"][rng.below(5)].to_string(),
            line: (k * 2 + 2) as u32,
        })
        .collect();

    // Graph: overloads with same (kind, qname) and different param_count,
    // out-of-order lines, messy qnames, unicode names.
    let mut graph = FileGraph::default();
    if idx % 7 != 6 {
        for n in 0..(idx % 6 + 1) {
            let q = match n % 3 {
                0 => " A :: over ".to_string(),
                1 => "A::over".to_string(),
                _ => format!("T{}::method_{}", idx % 4, n),
            };
            graph.nodes.push(GraphNode {
                parent: if n == 0 { None } else { Some((n - 1) as u32) },
                name: format!("m{n}"),
                qualified_name: q,
                kind: if n % 3 == 0 { SymbolKind::Fn } else { SymbolKind::Method },
                start_byte: (n * 20) as u32,
                end_byte: (n * 20 + 18) as u32,
                start_line: ((n % 3) * 5 + 1) as u32,
                end_line: ((n % 3) * 5 + 4) as u32,
                col: 0,
                end_col: 18,
                signature: format!("fn m{n}(x: u8, y: u8)"),
                param_count: (idx + n) as u32 % 4,
                flags: 0,
            });
        }
        for r in 0..12 {
            graph.refs.push(GraphRef {
                kind: RefKind::from_u8((r % 5) as u8),
                from_local: Some((r % graph.nodes.len().max(1)) as u32),
                name: if r % 5 == 0 { String::new() } else { WORDS[r % WORDS.len()].to_string() },
                qualifier: format!("q{r}"),
                import_alias: None,
                target_local: None,
                line: r as u32 + 1,
                col: 2,
                end_col: 6,
                arg_count: (r % 3) as u32,
                flags: 0,
            });
        }
        for im in ["crate::net", "./util.rs", "os.path", "<vector>", "tokio::task"] {
            graph.imports.push(GraphImport {
                module: im.to_string(),
                imported_name: "X".into(),
                local_alias: "y".into(),
                line: 1,
                col: 0,
                flags: 0,
            });
        }
    }
    let has_graph = match idx % 8 {
        0 | 7 => false, // legacy flag clear (may even carry non-empty art.graph)
        _ => true,      // includes HAS_GRAPH empty graphs (e.g. idx % 7 == 6)
    };
    let art = ExtractedArtifact {
        ngrams,
        symbols,
        calls,
        raw_len: content.len() as u32,
        lang: Lang::Rust,
        graph,
    };
    let meta = DocMeta {
        blob: BlobId::from_content(&content),
        repo_id,
        path,
        lang: Lang::Rust,
        raw_len: content.len() as u32,
    };
    (meta, content, art, has_graph)
}

fn build_corpus(seed: u64, n: usize, slots: usize) -> Vec<(DocMeta, Vec<u8>, ExtractedArtifact, bool)> {
    let mut rng = Lcg(seed);
    (0..n).map(|i| rich_item(&mut rng, i, slots)).collect()
}

fn write_with_config(
    dir: &Path,
    items: &[(DocMeta, Vec<u8>, ExtractedArtifact, bool)],
    created: u64,
    casefold: bool,
    threshold: usize,
    max_docs: usize,
    threads: usize,
) -> PathBuf {
    let mut w = ShardWriter::new(dir).unwrap();
    w.set_created_unix(created);
    w.set_casefold_index(casefold);
    w.set_spill_threshold_bytes(threshold);
    w.set_spill_max_docs(max_docs);
    w.set_spill_threads(threads);
    for (m, c, a, hg) in items {
        w.add_doc_with_graph(m, c, a, *hg).unwrap();
    }
    w.finish(&["alpha".into(), "beta".into(), "gamma".into(), "delta".into()]).unwrap()
}

fn assert_dirs_only_cidx(dir: &Path, expected: usize) {
    let mut cidx = 0;
    for e in fs::read_dir(dir).unwrap() {
        let p = e.unwrap().path();
        let name = p.file_name().unwrap().to_string_lossy().to_string();
        assert_eq!(p.extension().and_then(|s| s.to_str()), Some("cidx"), "unexpected leftover in shard dir: {name}");
        cidx += 1;
    }
    assert_eq!(cidx, expected, "expected {expected} .cidx files in {dir:?}");
}

#[test]
fn tiny_spilled_segments_are_byte_identical_to_unspilled_writer() {
    // 1) Larger corpus with dictionary (>512 live kept docs, >64KiB samples)
    //    and cross-segment replace-by-latest duplicates, casefold on and off.
    let items = build_corpus(42, 1400, 620);
    for casefold in [true, false] {
        let d_un = tempfile::tempdir().unwrap();
        let p_un = write_with_config(d_un.path(), &items, 1_700_000_000, casefold, usize::MAX, 1, 1);
        let bytes_un = fs::read(&p_un).unwrap();

        // Configs: ~1 MiB byte threshold (many segments), 25-doc segments,
        // sequential vs parallel segment builds.
        let configs: Vec<(usize, usize, usize)> = vec![
            (1 << 20, usize::MAX, 1),
            (1 << 20, usize::MAX, 4),
            (usize::MAX, 25, 4),
            (usize::MAX, 25, 1),
        ];
        for (th, md, threads) in configs {
            let d_sp = tempfile::tempdir().unwrap();
            let p_sp = write_with_config(d_sp.path(), &items, 1_700_000_000, casefold, th, md, threads);
            let bytes_sp = fs::read(&p_sp).unwrap();
            assert_eq!(
                bytes_sp, bytes_un,
                "byte mismatch for casefold={casefold} threshold={th} max_docs={md} threads={threads} (len {} vs {})",
                bytes_sp.len(), bytes_un.len()
            );
            assert_dirs_only_cidx(d_sp.path(), 1);
        }
    }
}

#[test]
fn one_doc_per_segment_spill_matches_unspilled_bytes() {
    // 200 docs, threshold 0 -> every add_doc spills its own single-doc batch
    // (200 tiny segments), cross-segment duplicates and symbol/call strings.
    let items = build_corpus(99, 200, 70);
    let d_un = tempfile::tempdir().unwrap();
    let p_un = write_with_config(d_un.path(), &items, 555, true, usize::MAX, 1, 1);
    for threads in [1, 4] {
        let d_sp = tempfile::tempdir().unwrap();
        let p_sp = write_with_config(d_sp.path(), &items, 555, true, 0, usize::MAX, threads);
        assert_eq!(fs::read(&p_sp).unwrap(), fs::read(&p_un).unwrap(), "threads={threads}");
        assert_dirs_only_cidx(d_sp.path(), 1);
    }
}

#[test]
fn small_no_dict_spilled_shards_match_and_empty_shards_match() {
    let items = build_corpus(7, 80, 300);
    let d_un = tempfile::tempdir().unwrap();
    let p_un = write_with_config(d_un.path(), &items, 12345, true, usize::MAX, 1, 1);
    let d_sp = tempfile::tempdir().unwrap();
    let p_sp = write_with_config(d_sp.path(), &items, 12345, true, 4096, 4, 2);
    assert_eq!(fs::read(&p_sp).unwrap(), fs::read(&p_un).unwrap());
    let s = Shard::open(&p_sp).unwrap();
    assert!(s.meta().zstd_dict.is_none(), "80 docs must not train dict");
    assert_eq!(s.doc_count() as usize, {
        let mut u = 0; let mut keys = HashSet::new();
        for (m, _, _, _) in &items { if keys.insert((m.repo_id, m.path.clone())) { u += 1; } }
        u
    });

    // Empty shard (never spills) and empty-casefold shard stay byte-identical.
    for cf in [true, false] {
        let mut a = ShardWriter::new(d_un.path()).unwrap();
        a.set_casefold_index(cf);
        a.set_created_unix(777);
        let pa = a.finish(&["alpha".into()]).unwrap();
        let mut b = ShardWriter::new(d_sp.path()).unwrap();
        b.set_casefold_index(cf);
        b.set_spill_threshold_bytes(1);
        b.set_created_unix(777);
        let pb = b.finish(&["alpha".into()]).unwrap();
        assert_eq!(fs::read(&pa).unwrap(), fs::read(&pb).unwrap());
    }
}

#[test]
fn raw_graph_slots_via_verbatim_writer_survive_spill_identically() {
    // Internal-only cfg(test) path exercised in writer unit tests too; here verify
    // that legacy docs with non-empty art.graph and empty HAS_GRAPH graphs work.
    let dir = tempfile::tempdir().unwrap();
    let mut w = ShardWriter::new(dir.path()).unwrap();
    w.set_spill_max_docs(2);
    w.set_spill_threshold_bytes(500);
    for i in 0..40u32 {
        let content = format!("pub fn f{i}() -> u32 {{ {i} }}\n").into_bytes();
        let mut art = ExtractedArtifact::default();
        art.ngrams = extract(&content, &CommonGrams::empty());
        art.raw_len = content.len() as u32;
        art.lang = Lang::Rust;
        let m = DocMeta {
            blob: BlobId::from_content(&content),
            repo_id: 0,
            path: format!("src/f{}.rs", i % 10),
            lang: Lang::Rust,
            raw_len: content.len() as u32,
        };
        if i % 3 == 0 {
            art.graph.nodes.push(GraphNode {
                parent: None, name: format!("f{i}"), qualified_name: format!("f{i}"),
                kind: SymbolKind::Fn, start_byte: 0, end_byte: 10, start_line: 1, end_line: 1,
                col: 0, end_col: 10, signature: String::new(), param_count: 0, flags: 0,
            });
            art.graph.refs.push(GraphRef {
                kind: RefKind::Call, from_local: None, name: "helper".into(), qualifier: String::new(),
                import_alias: None, target_local: None, line: 1, col: 0, end_col: 6, arg_count: 0, flags: 0,
            });
        }
        w.add_doc(&m, &content, &art).unwrap();
    }
    let p = w.finish(&["r".into()]).unwrap();
    assert_dirs_only_cidx(dir.path(), 1);
    let s = Shard::open(&p).unwrap();
    let mut ids = 0usize;
    for d in 0..s.doc_count() as u32 {
        if s.has_graph(d) {
            assert!(s.file_graph(d).is_some());
            ids += 1;
        } else {
            assert!(s.file_graph(d).is_none());
        }
    }
    assert!(ids > 0 && ids < s.doc_count() as usize);
}

#[test]
fn subsequent_compaction_of_spilled_and_unspilled_shards_preserves_results() {
    let dir = tempfile::tempdir().unwrap();
    for k in 0..3u64 {
        let items = build_corpus(100 + k, 200, 120);
        write_with_config(
            dir.path(), &items, 1_700_000_000 + k * 10, true,
            if k == 1 { 3000 } else { usize::MAX }, usize::MAX, 3,
        );
    }
    let mut set = ShardSet::open_dir(dir.path()).unwrap();
    assert_eq!(set.len(), 3);
    let before: BTreeSet<(String, String, Vec<u8>)> = set.visible_docs().into_iter()
        .map(|(si, d, dm)| {
            let repo = set.shard(si).unwrap().meta().repos[dm.repo_id as usize].clone();
            (repo, dm.path.clone(), set.content(si, d).unwrap())
        }).collect();
    let cf_before = set.casefold_posting_doc_ids_complete(b"ov").unwrap().len();
    set.merge(dir.path(), 1).unwrap();
    assert_eq!(set.len(), 1);
    let after: BTreeSet<(String, String, Vec<u8>)> = set.visible_docs().into_iter()
        .map(|(si, d, dm)| {
            let repo = set.shard(si).unwrap().meta().repos[dm.repo_id as usize].clone();
            (repo, dm.path.clone(), set.content(si, d).unwrap())
        }).collect();
    assert_eq!(after, before);
    assert_eq!(set.casefold_posting_doc_ids_complete(b"ov").unwrap().len(), cf_before);
    assert_dirs_only_cidx(dir.path(), 1);
}

#[test]
fn dropping_spilling_writer_cleans_scratch_dir_and_leaves_shard_dir_empty() {
    let dir = tempfile::tempdir().unwrap();
    {
        let mut w = ShardWriter::new(dir.path()).unwrap();
        w.set_spill_max_docs(3);
        for i in 0..40u32 {
            let content = format!("content {i} with enough trigrams to spill\n").into_bytes();
            let mut art = ExtractedArtifact::default();
            art.ngrams = extract(&content, &CommonGrams::empty());
            art.raw_len = content.len() as u32;
            let m = DocMeta {
                blob: BlobId::from_content(&content),
                repo_id: 0,
                path: format!("src/{i}.rs"),
                lang: Lang::Rust,
                raw_len: content.len() as u32,
            };
            w.add_doc(&m, &content, &art).unwrap();
        }
        // Scratch spill dir exists on disk while writer is mid-flight, and
        // ShardSet ignores it (no `.cidx` written yet).
        let names: Vec<String> = fs::read_dir(dir.path()).unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().to_string())
            .collect();
        assert!(names.iter().any(|n| n.starts_with(".cidx-spill-")), "{names:?}");
        assert_eq!(ShardSet::open_dir(dir.path()).unwrap().len(), 0);
    } // Drop here
    assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 0, "Drop left scratch files behind");
}

#[test]
fn write_throughput_unspilled_vs_spilled_threads() {
    let items = build_corpus(2024, 3200, 3200); // all unique paths
    let runs: Vec<(&str, usize, Option<usize>)> = vec![
        ("unspilled", usize::MAX, None),
        ("spill_1_thread", 2 << 20, Some(1)),
        ("spill_4_threads", 2 << 20, Some(4)),
        ("spill_default_threads", 2 << 20, None),
    ];
    let mut results = Vec::new();
    for (label, th, threads) in runs {
        let dir = tempfile::tempdir().unwrap();
        let t0 = Instant::now();
        let mut w = ShardWriter::new(dir.path()).unwrap();
        w.set_casefold_index(true);
        w.set_created_unix(1_700_000_000);
        w.set_spill_threshold_bytes(th);
        if let Some(t) = threads {
            w.set_spill_threads(t);
        }
        for (m, c, a, _) in &items {
            w.add_doc_with_graph(m, c, a, true).unwrap();
        }
        let t_add = t0.elapsed();
        let p = w.finish(&["alpha".into(), "beta".into(), "gamma".into(), "delta".into()]).unwrap();
        let t_total = t0.elapsed();
        assert_dirs_only_cidx(dir.path(), 1);
        let digest = BlobId::from_content(&fs::read(&p).unwrap()).0;
        let raw: u64 = items.iter().map(|(_, c, _, _)| c.len() as u64).sum();
        results.push((label, t_add, t_total - t_add, t_total, digest, raw));
    }
    let mut ref_digest = None;
    for (label, t_add, t_fin, t_tot, digest, raw) in &results {
        if *label == "unspilled" { ref_digest = Some(*digest); }
        assert_eq!(Some(*digest), ref_digest, "{label} bytes differ from unspilled");
        let mbs = |dur: std::time::Duration| (*raw as f64 / (1 << 20) as f64) / dur.as_secs_f64();
        eprintln!(
            "WRITE_THROUGHPUT {label}: add={t_add:?} finish={t_fin:?} total={t_tot:?} ({:.1} MiB/s add+finish on {:.1} MiB raw)",
            mbs(*t_tot), *raw as f64 / (1 << 20) as f64
        );
    }
}

fn backdate_dir_mtime(p: &Path, secs_ago: u64) {
    let mut opts = std::fs::OpenOptions::new();
    opts.read(true).write(true);
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        opts.custom_flags(0x0200_0000); // FILE_FLAG_BACKUP_SEMANTICS
    }
    let f = opts.open(p).unwrap();
    let old = std::time::SystemTime::now() - std::time::Duration::from_secs(secs_ago);
    f.set_times(std::fs::FileTimes::new().set_modified(old)).unwrap();
}

fn find_spill_dir(dir: &Path) -> PathBuf {
    let mut dirs: Vec<PathBuf> = fs::read_dir(dir).unwrap().flatten()
        .map(|e| e.path())
        .filter(|p| p.is_dir() && p.file_name().and_then(|s| s.to_str()).is_some_and(|n| n.starts_with(".cidx-spill-")))
        .collect();
    assert_eq!(dirs.len(), 1, "expected one active spill dir in {dir:?}: {dirs:?}");
    dirs.pop().unwrap()
}

#[test]
fn artificially_old_active_spill_survives_all_readers_and_sweep_and_finishes_byte_identical() {
    use indexio_types::{BlobId, DocMeta, ExtractedArtifact, Lang};

    let base_dir = tempfile::tempdir().unwrap();
    // Base shard for open_over so open_over also runs load_dir on our shard dir as upper
    {
        let mut w = ShardWriter::new(base_dir.path()).unwrap();
        w.set_created_unix(1_700_000_000);
        let (m, c, a) = simple_fixture_doc("src/base.rs", 0);
        w.add_doc(&m, &c, &a).unwrap();
        w.finish(&["r".into()]).unwrap();
    }

    let items: Vec<(DocMeta, Vec<u8>, ExtractedArtifact)> = (0..120u32).map(|i| {
        let content = format!("pub fn function_{i}() -> u32 {{ let x = {}; x * 2 + 1 }}\n// {i} trailing words\n", i * 37).into_bytes();
        let mut a = ExtractedArtifact::default();
        a.ngrams = indexio_core::grams::extract(&content, &indexio_core::grams::CommonGrams::empty());
        a.raw_len = content.len() as u32;
        a.lang = Lang::Rust;
        let m = DocMeta {
            blob: BlobId::from_content(&content), repo_id: 0,
            path: format!("src/f{:03}.rs", i % 70), lang: Lang::Rust, raw_len: content.len() as u32,
        };
        (m, content, a)
    }).collect();

    let repos = vec!["r".to_string()];
    // Unspilled baseline
    let d_un = tempfile::tempdir().unwrap();
    let mut w_un = ShardWriter::new(d_un.path()).unwrap();
    w_un.set_created_unix(55_555);
    w_un.set_spill_threshold_bytes(usize::MAX);
    for (m, c, a) in &items {
        w_un.add_doc(m, c, a).unwrap();
    }
    let p_un = w_un.finish(&repos).unwrap();
    let baseline_bytes = fs::read(&p_un).unwrap();

    // Spilling writer that pauses after first half and gets its scratch dir backdated > 1h
    let d_sp = tempfile::tempdir().unwrap();
    let mut w = ShardWriter::new(d_sp.path()).unwrap();
    w.set_created_unix(55_555);
    w.set_spill_max_docs(4);
    w.set_spill_threshold_bytes(4096);
    w.set_spill_threads(4);
    for (m, c, a) in &items[..50] {
        w.add_doc(m, c, a).unwrap();
    }
    let active_spill = find_spill_dir(d_sp.path());
    assert!(active_spill.join("owner.lock").exists(), "spill dir carries owner.lock before batches");
    backdate_dir_mtime(&active_spill, 3 * 3600);
    assert!(indexio_index::is_abandoned(&active_spill), "test precondition: dir mtime is ancient");

    // Run all three reader constructors and an explicit maintenance sweep:
    // none may reap or damage the active writer's scratch.
    {
        let s1 = ShardSet::open_dir(d_sp.path()).unwrap();
        assert_eq!(s1.len(), 0);
    }
    {
        let s2 = ShardSet::open_layers(&[d_sp.path().to_path_buf()], indexio_index::Visibility::default()).unwrap();
        assert_eq!(s2.len(), 0);
    }
    {
        let base = std::sync::Arc::new(ShardSet::open_dir(base_dir.path()).unwrap());
        let s3 = ShardSet::open_over(&[d_sp.path().to_path_buf()], base, indexio_index::Visibility::default()).unwrap();
        assert_eq!(s3.shards().len(), 0); // `d_sp` passed as upper has no .cidx yet; base has 1
        assert_eq!(s3.len(), 1);
    }
    indexio_index::cleanup_stale_spill_dirs(d_sp.path());

    assert!(active_spill.exists(), "ancient active spill dir was reaped by a reader or maintenance sweep");
    // Simulate long additional idle interval with another backdate + sweep:
    backdate_dir_mtime(&active_spill, 24 * 3600);
    indexio_index::cleanup_stale_spill_dirs(d_sp.path());
    assert!(active_spill.exists(), "active spill reaped after 24h simulated idle");

    // Finish remaining half -> must produce byte-identical shard to unspilled baseline.
    for (m, c, a) in &items[50..] {
        w.add_doc(m, c, a).unwrap();
    }
    let p_sp = w.finish(&repos).unwrap();
    assert_eq!(fs::read(&p_sp).unwrap(), baseline_bytes, "spilled output after long idle/readers not byte-identical");
    assert!(!active_spill.exists(), "writer cleaned up its own scratch on finish");
    assert_dirs_only_cidx(d_sp.path(), 1);
}

fn simple_fixture_doc(path: &str, seed: u32) -> (indexio_types::DocMeta, Vec<u8>, ExtractedArtifact) {
    let content = format!("fn base_{seed}() {{ println!(\"hello {seed}\"); }}\n").into_bytes();
    let mut a = ExtractedArtifact::default();
    a.ngrams = indexio_core::grams::extract(&content, &indexio_core::grams::CommonGrams::empty());
    a.raw_len = content.len() as u32;
    a.lang = indexio_types::Lang::Rust;
    let m = indexio_types::DocMeta {
        blob: indexio_types::BlobId::from_content(&content), repo_id: 0,
        path: path.to_string(), lang: indexio_types::Lang::Rust, raw_len: content.len() as u32,
    };
    (m, content, a)
}

#[test]
fn spill_lock_crash_child_helper() {
    // Helper test spawned as a subprocess by lock_probed_cleanup test; no-op normally.
    let Ok(dir) = std::env::var("INDEXIO_TEST_SPILL_LOCK_DIR") else {
        return;
    };
    let dir = PathBuf::from(dir);
    fs::create_dir_all(&dir).unwrap();
    let lock_path = dir.join("owner.lock");
    let f = std::fs::OpenOptions::new().read(true).write(true).create_new(true).open(&lock_path).unwrap();
    FileExt::lock_exclusive(&f).unwrap(); // OS exclusive lock held until this process dies
    fs::write(dir.join("ready"), b"locked").unwrap();
    fs::write(dir.join("batch-00000000.bin"), b"pretend partial scratch batch").unwrap();
    std::thread::sleep(std::time::Duration::from_secs(120));
}

#[test]
fn lock_probed_stale_cleanup_handles_lock_held_lock_free_and_crashed_child() {
    use std::process::{Command, Stdio};
    use std::time::Duration;

    // Part A: in-process lock-held vs released lock file, plus lock-less fresh/old dirs.
    let dir = tempfile::tempdir().unwrap();
    let locked_dir = dir.path().join(".cidx-spill-lockheld");
    fs::create_dir(&locked_dir).unwrap();
    fs::write(locked_dir.join("batch-00000000.bin"), b"data").unwrap();
    let lock_file = std::fs::OpenOptions::new().read(true).write(true).create_new(true).open(locked_dir.join("owner.lock")).unwrap();
    FileExt::lock_exclusive(&lock_file).unwrap();
    backdate_dir_mtime(&locked_dir, 48 * 3600);

    indexio_index::cleanup_stale_spill_dirs(dir.path());
    assert!(locked_dir.exists(), "lock-held dir must not be reaped even if 48h old");

    drop(lock_file); // close handle -> OS releases lock (same mechanism as process exit)
    indexio_index::cleanup_stale_spill_dirs(dir.path());
    assert!(!locked_dir.exists(), "released lock dir reaped immediately by maintenance sweep");

    // Lock-less fresh vs ancient dirs (creation window guard)
    let fresh_no_lock = dir.path().join(".cidx-spill-freshnolock");
    let old_no_lock = dir.path().join(".cidx-spill-oldnolock");
    fs::create_dir(&fresh_no_lock).unwrap();
    fs::create_dir(&old_no_lock).unwrap();
    backdate_dir_mtime(&old_no_lock, 2 * 3600);
    indexio_index::cleanup_stale_spill_dirs(dir.path());
    assert!(fresh_no_lock.exists(), "fresh lock-less dir inside creation window preserved");
    assert!(!old_no_lock.exists(), "ancient lock-less crashed-before-lock dir reaped");

    // Part B: real child process holds spill lock then is killed (crash simulation).
    let root = tempfile::tempdir().unwrap();
    let child_spill = root.path().join(".cidx-spill-killedchild");
    let exe = std::env::current_exe().unwrap();
    let mut child = Command::new(&exe)
        .args(["spill_lock_crash_child_helper", "--exact", "--test-threads=1"])
        .env("INDEXIO_TEST_SPILL_LOCK_DIR", &child_spill)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    let ready = child_spill.join("ready");
    let mut waited = Duration::ZERO;
    while !ready.exists() {
        std::thread::sleep(Duration::from_millis(25));
        waited += Duration::from_millis(25);
        if waited > Duration::from_secs(20) {
            let _ = child.kill();
            let _ = child.wait();
            panic!("child lock holder failed to acquire lock within 20s");
        }
    }
    backdate_dir_mtime(&child_spill, 72 * 3600);
    indexio_index::cleanup_stale_spill_dirs(root.path());
    assert!(child_spill.exists(), "live child process holding lock protected its scratch from sweep");

    child.kill().expect("kill lock-holder child");
    let _ = child.wait();
    // OS has released child's file lock on process termination; sweep must now reclaim immediately.
    indexio_index::cleanup_stale_spill_dirs(root.path());
    assert!(!child_spill.exists(), "crashed/killed writer scratch must be reaped after OS lock release");

    // ShardWriter::new also runs opportunistic lock-probed cleanup in its dir:
    let orphan = root.path().join(".cidx-spill-orphanwriter");
    fs::create_dir(&orphan).unwrap();
    std::fs::OpenOptions::new().write(true).create_new(true).open(orphan.join("owner.lock")).unwrap();
    let w = ShardWriter::new(root.path()).unwrap();
    drop(w);
    assert!(!orphan.exists(), "ShardWriter::new reaped unlocked orphan spill dir");
    assert!(fs::read_dir(root.path()).unwrap().flatten().all(|e| !e.path().is_dir()));
}
