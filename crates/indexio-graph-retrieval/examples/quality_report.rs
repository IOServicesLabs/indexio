//! Reproducible quality/latency measurement for graph-aware hybrid retrieval.
//!
//! Run: `cargo run --manifest-path crates/indexio-graph-retrieval/Cargo.toml --example quality_report`
//! (append `--release` for optimized timings). Prints a JSON report to stdout.

use std::collections::BTreeSet;
use std::time::Instant;

use indexio_core::grams::{self, CommonGrams};
use indexio_embed::bm25::ChunkBm25;
use indexio_embed::embed::{Embedder, HashEmbedder};
use indexio_embed::index::{VecIndex, VecRowMeta};
use indexio_graph_retrieval::{search_graph_hybrid, GraphRetrievalOptions, GraphScope};
use indexio_index::ShardWriter;
use indexio_query::{Engine, FusionAlgo};
use indexio_types::{BlobId, ExtractedArtifact, Lang};
use serde_json::{json, Value};

struct FileSpec {
    repo: String,
    path: String,
    src: String,
}

type CorpusSpec = (
    Vec<FileSpec>,
    Vec<(String, String)>,
    Vec<String>,
    Vec<String>,
);

fn build_corpus() -> CorpusSpec {
    let triples = [
        ("invoice", "settlement", "reconcile"),
        ("session", "credential", "rotation"),
        ("cache", "eviction", "ttl"),
        ("payment", "gateway", "retry"),
        ("order", "fulfillment", "shipment"),
        ("password", "argon", "salt"),
        ("subscription", "renewal", "billing"),
        ("inventory", "warehouse", "restock"),
        ("telemetry", "metrics", "histogram"),
        ("notification", "digest", "batch"),
        ("document", "compression", "archive"),
        ("audit", "compliance", "trail"),
        ("ledger", "reconciliation", "balance"),
        ("catalog", "pricing", "discount"),
        ("shipment", "tracking", "courier"),
        ("recipe", "ingredient", "portion"),
        ("playlist", "curated", "tracklist"),
        ("article", "headline", "byline"),
        ("customer", "onboarding", "verification"),
        ("warehouse", "robot", "picklist"),
    ];
    let mut files = Vec::new();
    let mut nl_targets_1hop = Vec::new();
    let mut nl_targets_2hop = Vec::new();
    for (i, (a, b, c)) in triples.iter().enumerate() {
        files.push(FileSpec {
            repo: "alpha".into(),
            path: format!("src/seed_{i}.rs"),
            src: format!(
                "/// {a} {b} {c} processing context.\npub fn step_handle_{i}(x: u32) -> u32 {{\n    x + {i}\n}}\n"
            ),
        });
        files.push(FileSpec {
            repo: "alpha".into(),
            path: format!("src/worker_{i}.rs"),
            src: format!(
                "use crate::seed_{i}::step_handle_{i};\npub fn worker_fn_{i}(x: u32) -> u32 {{\n    step_handle_{i}(x) + 1\n}}\n"
            ),
        });
        files.push(FileSpec {
            repo: "alpha".into(),
            path: format!("src/report_{i}.rs"),
            src: format!(
                "use crate::worker_{i}::worker_fn_{i};\npub fn summary_view_{i}(x: u32) -> u32 {{\n    worker_fn_{i}(x)\n}}\n"
            ),
        });
        nl_targets_1hop.push((format!("{a} {b} {c}"), format!("src/worker_{i}.rs")));
        nl_targets_2hop.push(format!("src/report_{i}.rs"));
    }

    for j in 0..12 {
        files.push(FileSpec {
            repo: "alpha".into(),
            path: format!("src/exact_{j}.rs"),
            src: format!(
                "use crate::inner_{j}::inner_calc_{j};\npub fn exact_lookup_{j}(v: u32) -> u32 {{\n    inner_calc_{j}(v)\n}}\n"
            ),
        });
        files.push(FileSpec {
            repo: "alpha".into(),
            path: format!("src/inner_{j}.rs"),
            src: format!("pub fn inner_calc_{j}(v: u32) -> u32 {{\n    v * {j} + 3\n}}\n"),
        });
    }

    for path in ["src/dup_a.rs", "src/dup_b.rs"] {
        files.push(FileSpec {
            repo: "alpha".into(),
            path: path.into(),
            src: "pub fn dup_shared_fn(v: u32) -> u32 { v + 1 }\n".to_string(),
        });
    }

    for n in 0..150 {
        files.push(FileSpec {
            repo: if n % 5 == 0 { "beta" } else { "alpha" }.into(),
            path: format!("src/noise_{n}.rs"),
            src: format!(
                "pub fn compute_value_{n}(a: u32, b: u32) -> u32 {{\n    a.wrapping_mul(b).wrapping_add({n})\n}}\n"
            ),
        });
    }
    let exact_queries = (0..12).map(|j| format!("exact_lookup_{j}")).collect();
    (files, nl_targets_1hop, nl_targets_2hop, exact_queries)
}

fn write_engine(files: &[FileSpec]) -> (tempfile::TempDir, Engine, HashEmbedder) {
    let dir = tempfile::tempdir().unwrap();
    let shards = dir.path().join("shards");
    std::fs::create_dir_all(&shards).unwrap();
    let mut repos: Vec<String> = files
        .iter()
        .map(|f| f.repo.clone())
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    repos.sort();
    let mut w = ShardWriter::new(&shards).unwrap();
    for f in files {
        let bytes = f.src.as_bytes();
        let (symbols, calls, graph) = indexio_symbols::extract_with_graph(Lang::Rust, bytes);
        let art = ExtractedArtifact {
            ngrams: grams::extract(bytes, &CommonGrams::empty()),
            symbols,
            calls,
            raw_len: bytes.len() as u32,
            lang: Lang::Rust,
            graph,
        };
        let repo_id = repos.iter().position(|r| r == &f.repo).unwrap() as u32;
        let meta = indexio_types::DocMeta {
            blob: BlobId::from_content(bytes),
            repo_id,
            path: f.path.clone(),
            lang: Lang::Rust,
            raw_len: bytes.len() as u32,
        };
        w.add_doc(&meta, bytes, &art).unwrap();
    }
    w.finish(&repos).unwrap();

    // Populate aligned vector + BM25 sidecars (one file chunk per doc).
    let hash = HashEmbedder::default();
    let mut vec_rows = Vec::new();
    let mut bm25_rows = Vec::new();
    for f in files {
        let v = hash.embed(std::slice::from_ref(&f.src)).unwrap().remove(0);
        vec_rows.push((
            VecRowMeta {
                chunk_hash: BlobId::from_content(f.src.as_bytes()).0,
                repo: f.repo.clone(),
                path: f.path.clone(),
                start_line: 1,
                end_line: f.src.lines().count() as u32,
            },
            v,
        ));
        bm25_rows.push((f.path.clone(), f.src.clone()));
    }
    VecIndex::create(&dir.path().join("vec"), "hash-v1", hash.dim(), vec_rows).unwrap();
    ChunkBm25::create(&dir.path().join("bm25"), "hash-v1", &bm25_rows).unwrap();

    let eng = Engine::open(dir.path()).unwrap();
    eng.warm();
    (dir, eng, hash)
}

fn recall(hits_paths: &[String], target: &str, k: usize) -> f64 {
    if hits_paths.iter().take(k).any(|p| p == target) {
        1.0
    } else {
        0.0
    }
}

fn rr(hits_paths: &[String], target: &str, k: usize) -> f64 {
    for (i, p) in hits_paths.iter().take(k).enumerate() {
        if p == target {
            return 1.0 / (i as f64 + 1.0);
        }
    }
    0.0
}

fn mean(v: &[f64]) -> f64 {
    v.iter().sum::<f64>() / v.len().max(1) as f64
}

fn stats_ms(samples: &mut [f64]) -> Value {
    samples.sort_by(|a, b| a.total_cmp(b));
    let mean_ms = mean(samples);
    let idx = |q: f64| ((samples.len() as f64 * q) as usize).min(samples.len() - 1);
    let r3 = |v: f64| (v * 1000.0).round() / 1000.0;
    json!({
        "mean_ms": r3(mean_ms),
        "p50_ms": r3(samples[idx(0.50)]),
        "p95_ms": r3(samples[idx(0.95)]),
    })
}

fn main() {
    let (files, nl_1, nl_2, exact_q) = build_corpus();
    let (_dir, eng, hash) = write_engine(&files);

    // Warm sidecars and graph ID index.
    let _ = eng.search_hybrid_in(
        "invoice settlement reconcile",
        10,
        &hash,
        FusionAlgo::Rrf,
        None,
    );
    let _ = search_graph_hybrid(
        &eng,
        "invoice settlement reconcile",
        Some(&hash),
        &Default::default(),
    );

    let d0 = GraphRetrievalOptions {
        limit: 10,
        expansion_depth: 0,
        scope: GraphScope::SeedRepos,
        ..Default::default()
    };
    let d1 = GraphRetrievalOptions {
        expansion_depth: 1,
        ..d0.clone()
    };
    let d2 = GraphRetrievalOptions {
        expansion_depth: 2,
        ..d0.clone()
    };

    let mut engine_hits_1: Vec<Vec<String>> = Vec::new();
    let mut our_d0_hits: Vec<Vec<String>> = Vec::new();
    let mut our_d1_hits: Vec<Vec<String>> = Vec::new();
    let mut our_d2_hits: Vec<Vec<String>> = Vec::new();
    let mut our_d1_2hop: Vec<Vec<String>> = Vec::new();
    let mut our_d2_2hop: Vec<Vec<String>> = Vec::new();
    let mut det_ok = true;

    for (q, _) in &nl_1 {
        engine_hits_1.push(
            eng.search_hybrid_in(q, 10, &hash, FusionAlgo::Rrf, None)
                .unwrap()
                .into_iter()
                .map(|h| h.hit.path)
                .collect(),
        );
        let a0 = search_graph_hybrid(&eng, q, Some(&hash), &d0).unwrap();
        let a1 = search_graph_hybrid(&eng, q, Some(&hash), &d1).unwrap();
        let a2 = search_graph_hybrid(&eng, q, Some(&hash), &d2).unwrap();
        let again = search_graph_hybrid(&eng, q, Some(&hash), &d1).unwrap();
        det_ok &= a1.deterministic_eq(&again)
            && serde_json::to_string(&a1.hits).unwrap()
                == serde_json::to_string(&again.hits).unwrap();
        our_d0_hits.push(a0.hits.iter().map(|h| h.path.clone()).collect());
        our_d1_hits.push(a1.hits.iter().map(|h| h.path.clone()).collect());
        our_d2_hits.push(a2.hits.iter().map(|h| h.path.clone()).collect());
        our_d1_2hop.push(a1.hits.iter().map(|h| h.path.clone()).collect());
        our_d2_2hop.push(a2.hits.iter().map(|h| h.path.clone()).collect());
    }

    let targets_1: Vec<&str> = nl_1.iter().map(|(_, t)| t.as_str()).collect();
    let targets_2: Vec<&str> = nl_2.iter().map(String::as_str).collect();

    let metric_row = |name: &str, sets: &[Vec<String>], targets: &[&str]| {
        let r1 = mean(
            &sets
                .iter()
                .zip(targets)
                .map(|(h, t)| recall(h, t, 1))
                .collect::<Vec<_>>(),
        );
        let r5 = mean(
            &sets
                .iter()
                .zip(targets)
                .map(|(h, t)| recall(h, t, 5))
                .collect::<Vec<_>>(),
        );
        let r10 = mean(
            &sets
                .iter()
                .zip(targets)
                .map(|(h, t)| recall(h, t, 10))
                .collect::<Vec<_>>(),
        );
        let mrr10 = mean(
            &sets
                .iter()
                .zip(targets)
                .map(|(h, t)| rr(h, t, 10))
                .collect::<Vec<_>>(),
        );
        json!({
            "config": name,
            "recall_at_1": (r1 * 1000.0).round() / 1000.0,
            "recall_at_5": (r5 * 1000.0).round() / 1000.0,
            "recall_at_10": (r10 * 1000.0).round() / 1000.0,
            "mrr_at_10": (mrr10 * 1000.0).round() / 1000.0,
        })
    };

    let known_answer_1hop = vec![
        metric_row("engine_search_hybrid_in", &engine_hits_1, &targets_1),
        metric_row("graph_mode_depth_0", &our_d0_hits, &targets_1),
        metric_row("graph_mode_depth_1", &our_d1_hits, &targets_1),
        metric_row("graph_mode_depth_2", &our_d2_hits, &targets_1),
    ];
    let known_answer_2hop = vec![
        metric_row("graph_mode_depth_0", &our_d0_hits, &targets_2),
        metric_row("graph_mode_depth_1", &our_d1_2hop, &targets_2),
        metric_row("graph_mode_depth_2", &our_d2_2hop, &targets_2),
    ];

    // Exact identifier top-1 stability at depth 2 with aggressive graph weight.
    let mut exact_top1_same = 0usize;
    let mut inner_files_surfaced = 0usize;
    let exact_base = search_graph_hybrid(&eng, &exact_q[0], Some(&hash), &d0).unwrap();
    let _ = exact_base;
    for (j, q) in exact_q.iter().enumerate() {
        let b = search_graph_hybrid(&eng, q, Some(&hash), &d0).unwrap();
        let e = search_graph_hybrid(
            &eng,
            q,
            Some(&hash),
            &GraphRetrievalOptions {
                expansion_depth: 2,
                graph_weight: 5.0,
                ..d0.clone()
            },
        )
        .unwrap();
        if b.hits.first().map(|h| &h.path) == e.hits.first().map(|h| &h.path) {
            exact_top1_same += 1;
        }
        if e.hits.iter().any(|h| h.path == format!("src/inner_{j}.rs")) {
            inner_files_surfaced += 1;
        }
    }

    let amb_res = search_graph_hybrid(&eng, "dup_shared_fn", Some(&hash), &d1).unwrap();
    let ambiguity_safety = json!({
        "ambiguous_flagged": amb_res.coverage.ambiguous_query_symbols,
        "candidates_returned": amb_res.ambiguous_candidates.len(),
        "guessed_exact_seed": amb_res.coverage.exact_symbol_seed,
        "pinned_hits_from_guess": amb_res.hits.iter().filter(|h| h.pinned_exact).count(),
    });

    // Latency measurements (30 repetitions over 20 NL queries = 600 timed calls per config).
    let iters = 30;
    let mut t_engine = Vec::new();
    let mut t_d0 = Vec::new();
    let mut t_d1 = Vec::new();
    let mut t_d2 = Vec::new();
    for _ in 0..iters {
        for (q, _) in &nl_1 {
            let t = Instant::now();
            let _ = eng
                .search_hybrid_in(q, 10, &hash, FusionAlgo::Rrf, None)
                .unwrap();
            t_engine.push(t.elapsed().as_secs_f64() * 1000.0);

            let t = Instant::now();
            let _ = search_graph_hybrid(&eng, q, Some(&hash), &d0).unwrap();
            t_d0.push(t.elapsed().as_secs_f64() * 1000.0);

            let t = Instant::now();
            let _ = search_graph_hybrid(&eng, q, Some(&hash), &d1).unwrap();
            t_d1.push(t.elapsed().as_secs_f64() * 1000.0);

            let t = Instant::now();
            let _ = search_graph_hybrid(&eng, q, Some(&hash), &d2).unwrap();
            t_d2.push(t.elapsed().as_secs_f64() * 1000.0);
        }
    }

    let report = json!({
        "corpus_files": files.len(),
        "sidecars": "populated BM25 + vector (hash-v1, 1 file chunk/doc)",
        "known_answer_recall_1hop_targets": known_answer_1hop,
        "known_answer_recall_2hop_targets": known_answer_2hop,
        "exact_identifier_stability": {
            "queries": exact_q.len(),
            "top1_unchanged_at_depth2_weight5": exact_top1_same,
            "inner_callee_files_surfaced": inner_files_surfaced,
        },
        "deterministic_repeats_identical": det_ok,
        "ambiguity_safety": ambiguity_safety,
        "latency_600_calls_per_config": {
            "engine_search_hybrid_in": stats_ms(&mut t_engine),
            "graph_mode_depth_0": stats_ms(&mut t_d0),
            "graph_mode_depth_1": stats_ms(&mut t_d1),
            "graph_mode_depth_2": stats_ms(&mut t_d2),
        },
    });
    println!("{}", serde_json::to_string_pretty(&report).unwrap());
}
