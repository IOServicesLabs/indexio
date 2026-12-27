use std::collections::{BTreeSet, HashMap, HashSet};
use std::path::Path;
use std::sync::Arc;

use indexio_core::grams::{self, CommonGrams};
use indexio_embed::embed::HashEmbedder;
use indexio_graph_retrieval::{
    search_graph_hybrid, FusionMethod, GraphRelation, GraphRetrievalExt, GraphRetrievalOptions,
    GraphScope, ProvenanceKind,
};
use indexio_index::{ShardSet, ShardWriter, Visibility};
use indexio_query::Engine;
use indexio_types::{BlobId, ExtractedArtifact, FileGraph, Lang};

struct FixtureFile {
    repo: String,
    path: String,
    lang: Lang,
    src: String,
    legacy: bool,
}

impl FixtureFile {
    fn graph(repo: &str, path: &str, lang: Lang, src: &str) -> Self {
        Self {
            repo: repo.to_string(),
            path: path.to_string(),
            lang,
            src: src.to_string(),
            legacy: false,
        }
    }

    fn legacy(repo: &str, path: &str, lang: Lang, src: &str) -> Self {
        Self {
            legacy: true,
            ..Self::graph(repo, path, lang, src)
        }
    }
}

fn write_shard_files(dir: &Path, files: &[FixtureFile]) {
    std::fs::create_dir_all(dir).unwrap();
    let mut repos: Vec<String> = files
        .iter()
        .map(|f| f.repo.clone())
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    repos.sort();
    let mut w = ShardWriter::new(dir).unwrap();
    for f in files {
        let bytes = f.src.as_bytes();
        let (symbols, calls, graph) = indexio_symbols::extract_with_graph(f.lang, bytes);
        let art = ExtractedArtifact {
            ngrams: grams::extract(bytes, &CommonGrams::empty()),
            symbols,
            calls,
            raw_len: bytes.len() as u32,
            lang: f.lang,
            graph: if f.legacy {
                FileGraph::default()
            } else {
                graph
            },
        };
        let repo_id = repos.iter().position(|r| r == &f.repo).unwrap() as u32;
        let meta = indexio_types::DocMeta {
            blob: BlobId::from_content(bytes),
            repo_id,
            path: f.path.clone(),
            lang: f.lang,
            raw_len: bytes.len() as u32,
        };
        w.add_doc(&meta, bytes, &art).unwrap();
    }
    w.finish(&repos).unwrap();
}

fn engine_for(files: &[FixtureFile]) -> (tempfile::TempDir, Engine) {
    let dir = tempfile::tempdir().unwrap();
    write_shard_files(&dir.path().join("shards"), files);
    let engine = Engine::open(dir.path()).unwrap();
    (dir, engine)
}

fn paths(res: &indexio_graph_retrieval::GraphRetrievalResponse) -> Vec<&str> {
    res.hits.iter().map(|h| h.hit.path.as_str()).collect()
}

fn has_path(res: &indexio_graph_retrieval::GraphRetrievalResponse, path: &str) -> bool {
    res.hits.iter().any(|h| h.hit.path == path)
}

fn recall_at_k(res: &indexio_graph_retrieval::GraphRetrievalResponse, path: &str, k: usize) -> f64 {
    if res.hits.iter().take(k).any(|h| h.hit.path == path) {
        1.0
    } else {
        0.0
    }
}

fn cursor_fixture() -> Vec<FixtureFile> {
    vec![
        FixtureFile::graph(
            "alpha",
            "src/cursor.rs",
            Lang::Rust,
            "/// Cursor position tracking for diagnostics.\npub fn track_cursor_position(pos: &mut u32) -> u32 {\n    *pos += 1;\n    *pos\n}\n",
        ),
        FixtureFile::graph(
            "alpha",
            "src/diagnostic.rs",
            Lang::Rust,
            "use crate::cursor::track_cursor_position;\npub fn emit_highlight_span(p: &mut u32) -> u32 {\n    let v = track_cursor_position(p);\n    v + 7\n}\n",
        ),
        FixtureFile::graph(
            "alpha",
            "src/ui.rs",
            Lang::Rust,
            "use crate::diagnostic::emit_highlight_span;\npub fn render_highlight_bar(p: &mut u32) -> u32 {\n    emit_highlight_span(p)\n}\n",
        ),
    ]
}

#[test]
fn graph_expansion_improves_known_answer_recall() {
    let (_d, eng) = engine_for(&cursor_fixture());
    let base = GraphRetrievalOptions {
        limit: 10,
        expansion_depth: 0,
        ..Default::default()
    };
    let baseline = search_graph_hybrid(&eng, "cursor position tracking", None, &base).unwrap();
    assert!(has_path(&baseline, "src/cursor.rs"), "{baseline:#?}");
    assert!(
        !has_path(&baseline, "src/diagnostic.rs"),
        "target file lacks query words so lexical alone misses it: {baseline:#?}"
    );

    let expanded =
        search_graph_hybrid(&eng, "cursor position tracking", None, &base_with_depth(1)).unwrap();
    assert!(
        recall_at_k(&expanded, "src/diagnostic.rs", 3)
            > recall_at_k(&baseline, "src/diagnostic.rs", 3)
    );
    assert_eq!(recall_at_k(&expanded, "src/diagnostic.rs", 3), 1.0);

    let diag_hit = expanded
        .hits
        .iter()
        .find(|h| h.hit.path == "src/diagnostic.rs")
        .unwrap();
    assert!(diag_hit.graph_score > 0.0);
    assert!(diag_hit.graph_contributions > 0);
    let seed_hit = expanded
        .hits
        .iter()
        .find(|h| h.hit.path == "src/cursor.rs")
        .unwrap();
    assert!(seed_hit
        .provenance
        .iter()
        .any(|p| p.kind == ProvenanceKind::SeedLexical));
    let gp: Vec<_> = diag_hit.graph_provenance().collect();
    assert!(gp.iter().any(|p| {
        p.relation == Some(GraphRelation::Callers)
            && p.direction.as_deref() == Some("in")
            && p.witness_path == "src/diagnostic.rs"
            && p.hop == 1
            && p.chain.len() == 2
            && p.confidence >= 0.8
            && !matches!(p.resolved_by.as_str(), "heuristic" | "legacy")
    }));
    // Sum of uncapped graph provenance scores equals graph_score (within f64 rounding).
    let sum: f64 = gp.iter().map(|p| p.score).sum();
    assert!(
        (sum - diag_hit.graph_score).abs() < 1e-9,
        "{sum} vs {diag_hit:?}"
    );
    assert!(paths(&expanded).contains(&"src/cursor.rs"));

    // Depth 2 reaches one more hop through callers of emit_highlight_span.
    let d1 =
        search_graph_hybrid(&eng, "cursor position tracking", None, &base_with_depth(1)).unwrap();
    let d2 =
        search_graph_hybrid(&eng, "cursor position tracking", None, &base_with_depth(2)).unwrap();
    assert!(!has_path(&d1, "src/ui.rs"), "ui.rs needs 2 hops: {d1:#?}");
    assert!(
        has_path(&d2, "src/ui.rs"),
        "2-hop expansion finds ui.rs: {d2:#?}"
    );
    let ui_hit = d2.hits.iter().find(|h| h.hit.path == "src/ui.rs").unwrap();
    assert!(ui_hit.graph_provenance().any(|p| {
        p.hop == 2
            && p.chain.len() == 3
            && p.chain[0] != p.chain[1]
            && p.chain[1] != p.chain[2]
            && p.root_symbol_id.as_deref() == p.chain.first().map(String::as_str)
            && p.to_symbol_id.as_deref() == p.chain.last().map(String::as_str)
    }));
}

fn base_with_depth(depth: u32) -> GraphRetrievalOptions {
    GraphRetrievalOptions {
        limit: 10,
        expansion_depth: depth,
        ..Default::default()
    }
}

#[test]
fn exact_identifier_top_results_unchanged() {
    let files = vec![
        FixtureFile::graph(
            "alpha",
            "src/target.rs",
            Lang::Rust,
            "use crate::helper::helper_one;\npub fn exact_anchor_fn(input: u32) -> u32 {\n    helper_one(input) + 1\n}\n",
        ),
        FixtureFile::graph(
            "alpha",
            "src/helper.rs",
            Lang::Rust,
            "pub fn helper_one(v: u32) -> u32 {\n    v * 2\n}\n",
        ),
        FixtureFile::graph(
            "alpha",
            "src/user.rs",
            Lang::Rust,
            "use crate::target::exact_anchor_fn;\npub fn invoke_anchor() -> u32 {\n    exact_anchor_fn(3)\n}\n",
        ),
    ];
    let (_d, eng) = engine_for(&files);

    let base = GraphRetrievalOptions {
        limit: 10,
        expansion_depth: 0,
        ..Default::default()
    };
    let baseline = search_graph_hybrid(&eng, "exact_anchor_fn", None, &base).unwrap();
    assert!(!baseline.hits.is_empty());
    assert!(baseline.hits[0].pinned_exact);
    assert!(baseline.hits[0]
        .provenance
        .iter()
        .any(|p| p.kind == ProvenanceKind::SeedExactSymbol));
    assert_eq!(baseline.hits[0].hit.path, "src/target.rs");

    let expanded_opts = GraphRetrievalOptions {
        limit: 10,
        expansion_depth: 2,
        graph_weight: 50.0, // try hard to displace the exact top hit
        fanout: 20,
        ..Default::default()
    };
    let expanded = search_graph_hybrid(&eng, "exact_anchor_fn", None, &expanded_opts).unwrap();
    assert!(expanded.hits[0].pinned_exact);
    assert_eq!(
        (
            expanded.hits[0].hit.repo.as_str(),
            expanded.hits[0].hit.path.as_str()
        ),
        (
            baseline.hits[0].hit.repo.as_str(),
            baseline.hits[0].hit.path.as_str()
        )
    );
    assert_eq!(expanded.hits[0].hit.line, baseline.hits[0].hit.line);
    assert_eq!(expanded.hits[0].symbol_id, baseline.hits[0].symbol_id);

    // Pure lexical search agrees on the exact top definition.
    let q = indexio_query::parse("exact_anchor_fn").unwrap();
    let lex = eng.search(&q, 10);
    assert_eq!(lex.hits[0].path, expanded.hits[0].hit.path);

    // Graph expansion still surfaces callees that never mention the query identifier.
    assert!(
        has_path(&expanded, "src/helper.rs"),
        "callee helper.rs surfaces below exact prefix: {expanded:#?}"
    );
    assert!(!has_path(&baseline, "src/helper.rs"));
    let helper = expanded
        .hits
        .iter()
        .find(|h| h.hit.path == "src/helper.rs")
        .unwrap();
    assert!(helper.graph_provenance().any(|p| {
        p.relation == Some(GraphRelation::Callees) && p.direction.as_deref() == Some("out")
    }));
    // Extension trait delegates identically to the free function.
    let via_trait = eng
        .search_graph_hybrid("exact_anchor_fn", None, &expanded_opts)
        .unwrap();
    assert!(via_trait.deterministic_eq(&expanded));
}

#[test]
fn ambiguity_safety_never_guesses_symbols_or_edges() {
    // Part A: two same-name symbols make the identifier query ambiguous.
    let files_a = vec![
        FixtureFile::graph(
            "alpha",
            "src/mod_a.rs",
            Lang::Rust,
            "pub fn shared_ambig_api(x: u32) -> u32 { x + 1 }\n",
        ),
        FixtureFile::graph(
            "alpha",
            "src/mod_b.rs",
            Lang::Rust,
            "pub fn shared_ambig_api(x: u32) -> u32 { x + 2 }\n",
        ),
    ];
    let (_d, eng_a) = engine_for(&files_a);
    let opts = GraphRetrievalOptions {
        limit: 10,
        lexical_enabled: false,
        bm25_enabled: false,
        semantic_enabled: false,
        expansion_depth: 2,
        ..Default::default()
    };
    let res = search_graph_hybrid(&eng_a, "shared_ambig_api", None, &opts).unwrap();
    assert_eq!(res.coverage.ambiguous_query_symbols, 1, "{res:#?}");
    assert_eq!(res.coverage.ambiguous_query_total, 2);
    assert_eq!(res.ambiguous_candidates.len(), 2);
    assert!(!res.coverage.exact_symbol_seed);
    assert_eq!(res.coverage.expansion_origins, 0);
    assert!(res.coverage.origin_symbol_ids.is_empty());
    assert!(
        res.hits.is_empty(),
        "no guessed seed or hits from ambiguity: {res:#?}"
    );

    // Same ambiguous query via normal lexical seeds: never claims pinned_exact.
    let mut opts_lex = opts.clone();
    opts_lex.lexical_enabled = true;
    let res_lex = search_graph_hybrid(&eng_a, "shared_ambig_api", None, &opts_lex).unwrap();
    assert_eq!(res_lex.coverage.ambiguous_query_symbols, 1);
    assert!(res_lex.hits.iter().all(|h| !h.pinned_exact));
    let ambig_ids_a: HashSet<String> = eng_a
        .graph_resolve(
            &indexio_query::GraphSelector::by_symbol("shared_ambig_api"),
            None,
            10,
        )
        .candidates
        .iter()
        .map(|c| c.id.clone())
        .collect();
    assert!(res_lex
        .coverage
        .origin_symbol_ids
        .iter()
        .all(|id| !ambig_ids_a.contains(id)));
    for h in &res_lex.hits {
        for p in h.graph_provenance() {
            assert!(!ambig_ids_a.contains(p.root_symbol_id.as_deref().unwrap_or("")));
            assert!(!ambig_ids_a.contains(p.to_symbol_id.as_deref().unwrap_or("")));
            assert!(p.chain.iter().all(|id| !ambig_ids_a.contains(id)));
        }
    }

    // Part B: unresolved/ambiguous bare call produces no edge unless heuristics opted in.
    let files_b = vec![
        FixtureFile::graph(
            "alpha",
            "src/left.rs",
            Lang::Rust,
            "// alpha_tool_marker\npub fn ambiguous_tool_name(x: u32) -> u32 { x + 11 }\n",
        ),
        FixtureFile::graph(
            "alpha",
            "src/right.rs",
            Lang::Rust,
            "pub fn ambiguous_tool_name(x: u32) -> u32 { x + 22 }\n",
        ),
        FixtureFile::graph(
            "alpha",
            "src/ambig_caller.rs",
            Lang::Rust,
            "pub fn mystery_caller_fn() -> u32 { ambiguous_tool_name(5) }\n",
        ),
    ];
    let (_d2, eng_b) = engine_for(&files_b);
    let strict = GraphRetrievalOptions {
        limit: 10,
        expansion_depth: 1,
        fanout: 20,
        ..Default::default()
    };
    let r_strict = search_graph_hybrid(&eng_b, "alpha_tool_marker", None, &strict).unwrap();
    assert!(has_path(&r_strict, "src/left.rs"), "{r_strict:#?}");
    assert!(
        !has_path(&r_strict, "src/ambig_caller.rs"),
        "ambiguous bare call must not produce default graph edge: {r_strict:#?}"
    );
    for h in &r_strict.hits {
        for p in h.graph_provenance() {
            assert!(!matches!(p.resolved_by.as_str(), "heuristic" | "legacy"));
            assert!(p.confidence >= strict.min_confidence);
        }
    }

    // Even if heuristic labels are enabled, confidence threshold 0.8 blocks 0.2 edges.
    let mut only_label = strict.clone();
    only_label.include_heuristic = true;
    let r_label = search_graph_hybrid(&eng_b, "alpha_tool_marker", None, &only_label).unwrap();
    assert!(!has_path(&r_label, "src/ambig_caller.rs"));

    // Explicit opt-in on both switches admits them with explicit heuristic provenance.
    let mut opt_in = strict.clone();
    opt_in.include_heuristic = true;
    opt_in.min_confidence = 0.2;
    let r_opt = search_graph_hybrid(&eng_b, "alpha_tool_marker", None, &opt_in).unwrap();
    assert!(
        has_path(&r_opt, "src/ambig_caller.rs"),
        "opt-in heuristic test sanity check failed: {r_opt:#?}"
    );
    let ac = r_opt
        .hits
        .iter()
        .find(|h| h.hit.path == "src/ambig_caller.rs")
        .unwrap();
    assert!(ac.graph_provenance().any(|p| p.resolved_by == "heuristic"));
}

#[test]
fn cycles_and_hubs_bounded_and_deterministic() {
    let mut files = vec![
        FixtureFile::graph(
            "alpha",
            "src/c1.rs",
            Lang::Rust,
            "use crate::c2::cycle_fn_b;\npub fn cycle_fn_a(n: u32) -> u32 { if n == 0 { 0 } else { cycle_fn_b(n - 1) } }\n",
        ),
        FixtureFile::graph(
            "alpha",
            "src/c2.rs",
            Lang::Rust,
            "use crate::c3::cycle_fn_c;\npub fn cycle_fn_b(n: u32) -> u32 { cycle_fn_c(n - 1) }\n",
        ),
        FixtureFile::graph(
            "alpha",
            "src/c3.rs",
            Lang::Rust,
            "use crate::c1::cycle_fn_a;\npub fn cycle_fn_c(n: u32) -> u32 { cycle_fn_a(n - 1) }\n",
        ),
        FixtureFile::graph("alpha", "src/hub.rs", Lang::Rust, "pub fn hub_fn() -> u32 { 1 }\n"),
    ];
    for i in 0..40 {
        files.push(FixtureFile::graph(
            "alpha",
            &format!("src/callers/c{i:02}.rs"),
            Lang::Rust,
            &format!(
                "use crate::hub::hub_fn;\npub fn caller_{i:02}() -> u32 {{ hub_fn() + {i} }}\n"
            ),
        ));
    }
    let (_d, eng) = engine_for(&files);

    let cyc_opts = GraphRetrievalOptions {
        limit: 20,
        expansion_depth: 6,
        fanout: 10,
        caller_weight: 1.0,
        callee_weight: 1.0,
        ..Default::default()
    };
    let c1 = search_graph_hybrid(&eng, "cycle_fn_a", None, &cyc_opts).unwrap();
    let c2 = search_graph_hybrid(&eng, "cycle_fn_a", None, &cyc_opts).unwrap();
    assert!(c1.deterministic_eq(&c2));
    assert!(c1.coverage.max_depth_reached <= 6);
    assert!(c1
        .hits
        .iter()
        .all(|h| h.final_score.is_finite() && h.graph_score.is_finite()));
    let uniq_paths: HashSet<&str> = c1.hits.iter().map(|h| h.hit.path.as_str()).collect();
    assert_eq!(uniq_paths.len(), c1.hits.len(), "no duplicate file hits");
    for h in &c1.hits {
        for p in h.graph_provenance() {
            assert_eq!(
                p.chain.len() as u32,
                p.hop + 1,
                "chain length == hop + 1: {p:#?}"
            );
            let set: HashSet<&str> = p.chain.iter().map(String::as_str).collect();
            assert_eq!(set.len(), p.chain.len(), "cycle-free origin chain: {p:#?}");
        }
    }

    // Hub with 40 incoming callers, exact seed isolated from lexical legs.
    let hub_opts = GraphRetrievalOptions {
        limit: 50,
        lexical_enabled: false,
        bm25_enabled: false,
        semantic_enabled: false,
        expansion_depth: 2,
        fanout: 5,
        max_seeds_to_expand: 2,
        max_graph_nodes: 25,
        graph_weight: 1.0,
        ..Default::default()
    };
    let h1 = search_graph_hybrid(&eng, "hub_fn", None, &hub_opts).unwrap();
    let h2 = search_graph_hybrid(&eng, "hub_fn", None, &hub_opts).unwrap();
    assert!(h1.deterministic_eq(&h2));
    assert!(h1.truncation.fanout, "hub fanout must truncate: {h1:#?}");
    assert!(h1.truncation.truncated);
    assert!(h1.coverage.graph_nodes_discovered <= 25);
    assert_eq!(h1.hits[0].hit.path, "src/hub.rs");
    assert!(h1.hits[0].pinned_exact);

    // Outgoing fanout per (from_symbol, relation, hop) never exceeds `fanout`.
    let mut per_node: HashMap<(String, GraphRelation, u32), BTreeSet<String>> = HashMap::new();
    for h in &h1.hits {
        for p in h.graph_provenance() {
            let key = (
                p.from_symbol_id.clone().unwrap_or_default(),
                p.relation.unwrap(),
                p.hop,
            );
            per_node
                .entry(key)
                .or_default()
                .insert(p.to_symbol_id.clone().unwrap_or_default());
        }
    }
    for (k, targets) in &per_node {
        assert!(
            targets.len() <= hub_opts.fanout,
            "fanout exceeded for {k:?}: {targets:?}"
        );
    }
}

#[test]
fn empty_semantic_sidecars_degrade_gracefully() {
    let (_d, eng) = engine_for(&cursor_fixture());
    let hash = HashEmbedder::default();

    let with_embedder = search_graph_hybrid(
        &eng,
        "cursor position tracking",
        Some(&hash),
        &GraphRetrievalOptions {
            limit: 10,
            expansion_depth: 1,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(with_embedder.coverage.semantic_hits, 0);
    assert_eq!(with_embedder.coverage.bm25_hits, 0);
    assert!(!with_embedder.coverage.semantic_available);
    assert!(!with_embedder.coverage.bm25_available);
    assert!(with_embedder.coverage.lexical_hits > 0);
    assert!(with_embedder.coverage.graph_only_hit_count > 0);
    assert!(with_embedder
        .hits
        .iter()
        .all(|h| h.sem_rank.is_none() && h.bm25_rank.is_none()));

    let without_embedder = search_graph_hybrid(
        &eng,
        "cursor position tracking",
        None,
        &GraphRetrievalOptions {
            limit: 10,
            expansion_depth: 1,
            bm25_model_id: Some("hash-v1".to_string()),
            ..Default::default()
        },
    )
    .unwrap();
    assert!(without_embedder.deterministic_eq(&with_embedder));

    let lexical_only = search_graph_hybrid(
        &eng,
        "cursor position tracking",
        Some(&hash),
        &GraphRetrievalOptions {
            limit: 10,
            semantic_enabled: false,
            bm25_enabled: false,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(!lexical_only.coverage.semantic_available);
    assert_eq!(lexical_only.coverage.semantic_hits, 0);
    assert!(has_path(&lexical_only, "src/diagnostic.rs"));
}

#[test]
fn deterministic_output_across_runs_engines_and_fusion_modes() {
    let files = vec![
        FixtureFile::graph(
            "alpha",
            "src/api.rs",
            Lang::Rust,
            "pub trait Ping { fn ping_val(&self) -> u32; }\npub fn det_seed_fn(v: u32) -> u32 { v + 1 }\n",
        ),
        FixtureFile::graph(
            "alpha",
            "src/callers.rs",
            Lang::Rust,
            "use crate::api::det_seed_fn;\npub fn det_caller_a() -> u32 { det_seed_fn(1) }\npub fn det_caller_b() -> u32 { det_seed_fn(2) }\n",
        ),
        FixtureFile::graph(
            "alpha",
            "src/impls.rs",
            Lang::Rust,
            "use crate::api::Ping;\npub struct PingImpl;\nimpl Ping for PingImpl { fn ping_val(&self) -> u32 { det_seed_fn_local() } }\nfn det_seed_fn_local() -> u32 { 3 }\n",
        ),
        FixtureFile::graph(
            "alpha",
            "src/mid.rs",
            Lang::Rust,
            "use crate::api::det_seed_fn;\npub fn det_mid() -> u32 { det_seed_fn(9) }\n",
        ),
    ];
    let (dir, eng1) = engine_for(&files);
    let hash = HashEmbedder::default();

    for fusion in [FusionMethod::Rrf, FusionMethod::CombMnz] {
        let opts = GraphRetrievalOptions {
            limit: 10,
            expansion_depth: 2,
            fusion,
            scope: GraphScope::SeedRepos,
            ..Default::default()
        };
        let a = eng1
            .search_graph_hybrid("det_seed_fn", Some(&hash), &opts)
            .unwrap();
        let b = search_graph_hybrid(&eng1, "det_seed_fn", Some(&hash), &opts).unwrap();
        assert!(a.deterministic_eq(&b));
        let eng2 = Engine::open(dir.path()).unwrap();
        let c = search_graph_hybrid(&eng2, "det_seed_fn", Some(&hash), &opts).unwrap();
        assert!(a.deterministic_eq(&c));

        let ja = serde_json::to_string(&a.hits).unwrap();
        let jc = serde_json::to_string(&c.hits).unwrap();
        assert_eq!(ja, jc);
        let v = serde_json::to_value(&a.hits[0]).unwrap();
        assert!(v.get("hit").is_some() && v.get("rrf").is_some() && v.get("lex_rank").is_some());
        assert!(v["hit"].get("repo").is_some() && v["hit"].get("snippet").is_some());
        let hh = a.hits[0].to_hybrid_hit();
        assert_eq!(hh.hit.path, a.hits[0].hit.path);
        assert_eq!(hh.rrf, a.hits[0].rrf);
    }
}

#[test]
fn repo_scope_current_repo_and_acl_views_preserved() {
    let files = vec![
        FixtureFile::graph(
            "alpha",
            "src/core.rs",
            Lang::Rust,
            "// cross_repo_anchor_token\npub fn cross_repo_anchor(x: u32) -> u32 { x + 1 }\n",
        ),
        FixtureFile::graph(
            "alpha",
            "src/open_caller.rs",
            Lang::Rust,
            "use crate::core::cross_repo_anchor;\npub fn open_alpha_caller() -> u32 { cross_repo_anchor(3) }\n",
        ),
        FixtureFile::graph(
            "alpha",
            "src/hidden_caller.rs",
            Lang::Rust,
            "use crate::core::cross_repo_anchor;\npub fn hidden_alpha_caller() -> u32 { cross_repo_anchor(2) }\n",
        ),
        FixtureFile::graph(
            "beta",
            "src/beta_caller.rs",
            Lang::Rust,
            "use alpha::core::cross_repo_anchor;\npub fn beta_caller_fn() -> u32 { cross_repo_anchor(4) }\n",
        ),
        FixtureFile::graph(
            "gamma",
            "src/gamma_caller.rs",
            Lang::Rust,
            "use alpha::core::cross_repo_anchor;\npub fn gamma_caller_fn() -> u32 { cross_repo_anchor(5) }\n",
        ),
    ];
    let dir = tempfile::tempdir().unwrap();
    let shards = dir.path().join("shards");
    write_shard_files(&shards, &files);

    let mut hidden = HashSet::new();
    hidden.insert(("alpha".to_string(), "src/hidden_caller.rs".to_string()));
    let vis = Visibility {
        hidden,
        allow: Some(Arc::new(|repo: &str| repo != "gamma")),
    };
    let set = ShardSet::open_layers(&[shards], vis).unwrap();
    let eng = Engine::from_shard_set(set);

    // ACL: hidden file and disallowed repo never appear even in scope "all".
    let all_opts = GraphRetrievalOptions {
        limit: 20,
        scope: GraphScope::All,
        current_repo: Some("alpha".to_string()),
        ..Default::default()
    };
    let r_all = search_graph_hybrid(&eng, "cross_repo_anchor_token", None, &all_opts).unwrap();
    assert!(has_path(&r_all, "src/open_caller.rs"), "{r_all:#?}");
    assert!(
        !has_path(&r_all, "src/hidden_caller.rs"),
        "ACL hidden file leaked"
    );
    for h in &r_all.hits {
        assert_ne!(h.hit.repo, "gamma");
        assert_ne!(h.hit.path, "src/hidden_caller.rs");
        for p in &h.provenance {
            assert_ne!(p.witness_repo, "gamma");
            assert_ne!(p.witness_path, "src/hidden_caller.rs");
        }
    }

    // Cross-repo positive check: beta caller of alpha symbol is reachable under All.
    assert!(
        r_all
            .hits
            .iter()
            .any(|h| h.repo == "beta" && h.path == "src/beta_caller.rs"),
        "cross-repo beta caller reachable under scope All: {r_all:#?}"
    );

    // Explicit opts.repo and query repo: filter bind every seed and graph hit.
    for (q, explicit) in [
        ("cross_repo_anchor_token", Some("alpha".to_string())),
        ("cross_repo_anchor_token repo:alpha", None),
    ] {
        let o = GraphRetrievalOptions {
            limit: 20,
            scope: GraphScope::All,
            repo: explicit,
            current_repo: Some("beta".to_string()), // current hint must not override explicit repo
            ..Default::default()
        };
        let r = search_graph_hybrid(&eng, q, None, &o).unwrap();
        assert!(!r.hits.is_empty());
        assert!(r.hits.iter().all(|h| h.repo == "alpha"), "{q}: {r:#?}");
        for h in &r.hits {
            for p in &h.provenance {
                assert_eq!(
                    p.witness_repo, "alpha",
                    "provenance leaked other repo: {p:#?}"
                );
            }
        }
    }

    // Explicitly requesting an ACL-hidden repo yields nothing even when seeds/graph ask for it.
    let r_hidden_repo = search_graph_hybrid(
        &eng,
        "cross_repo_anchor",
        None,
        &GraphRetrievalOptions {
            limit: 20,
            scope: GraphScope::All,
            repo: Some("gamma".to_string()),
            ..Default::default()
        },
    )
    .unwrap();
    assert!(
        r_hidden_repo.hits.is_empty(),
        "ACL-hidden explicit repo leaked: {r_hidden_repo:#?}"
    );

    // GraphScope::Current restricts graph-only neighbors to current_repo (beta).
    let cur_opts = GraphRetrievalOptions {
        limit: 20,
        scope: GraphScope::Current,
        current_repo: Some("beta".to_string()),
        exclude_repos: Vec::new(),
        ..Default::default()
    };
    let r_cur = search_graph_hybrid(&eng, "cross_repo_anchor_token", None, &cur_opts).unwrap();
    let graph_only: Vec<_> = r_cur
        .hits
        .iter()
        .filter(|h| {
            h.graph_contributions > 0
                && h.lex_rank.is_none()
                && h.bm25_rank.is_none()
                && h.sem_rank.is_none()
                && !h.pinned_exact
        })
        .collect();
    assert!(
        !graph_only.is_empty(),
        "current-scope graph should find beta caller: {r_cur:#?}"
    );
    for h in graph_only {
        assert_eq!(
            h.repo, "beta",
            "current-scope graph hit outside current repo: {h:#?}"
        );
    }
}

#[test]
fn current_scope_and_exclude_repos_on_full_view() {
    let files = vec![
        FixtureFile::graph(
            "alpha",
            "src/core.rs",
            Lang::Rust,
            "// pure_scope_marker_token\npub fn scope_fn(x: u32) -> u32 { x }\n",
        ),
        FixtureFile::graph(
            "alpha",
            "src/a_caller.rs",
            Lang::Rust,
            "use crate::core::scope_fn;\npub fn a_caller() -> u32 { scope_fn(1) }\n",
        ),
        FixtureFile::graph(
            "sessions",
            "s1.rs",
            Lang::Rust,
            "use crate::a::x;\nfn session_note() {}\n// scope_fn transcript mention\n",
        ),
    ];
    let (_d, eng) = engine_for(&files);
    let opts = GraphRetrievalOptions {
        limit: 10,
        exclude_repos: vec!["sessions".to_string()],
        ..Default::default()
    };
    let r = search_graph_hybrid(&eng, "pure_scope_marker_token", None, &opts).unwrap();
    assert!(
        r.hits.iter().all(|h| h.repo != "sessions"),
        "exclude_repos leaked sessions: {r:#?}"
    );
    assert!(has_path(&r, "src/core.rs"));
}

#[test]
fn channels_implementations_tests_and_imports_and_options() {
    let files = vec![
        FixtureFile::graph(
            "alpha",
            "src/trait_def.rs",
            Lang::Rust,
            "pub trait WidgetFlow { fn run_widget(&self) -> u32; }\n",
        ),
        FixtureFile::graph(
            "alpha",
            "src/impl_a.rs",
            Lang::Rust,
            "use crate::trait_def::WidgetFlow;\npub struct ConcreteWidget;\nimpl WidgetFlow for ConcreteWidget {\n    fn run_widget(&self) -> u32 { 42 }\n}\n",
        ),
        FixtureFile::graph(
            "alpha",
            "src/widget_core.rs",
            Lang::Rust,
            "pub fn widget_core_step() -> u32 { 5 }\n",
        ),
        FixtureFile::graph(
            "alpha",
            "src/widget_tests.rs",
            Lang::Rust,
            "use crate::widget_core::widget_core_step;\n#[test]\nfn test_widget_core_flow() -> u32 {\n    widget_core_step()\n}\n",
        ),
        FixtureFile::graph(
            "alpha",
            "src/non_test_caller.rs",
            Lang::Rust,
            "use crate::widget_core::widget_core_step;\npub fn prod_widget_user() -> u32 { widget_core_step() + 1 }\n",
        ),
        FixtureFile::graph(
            "alpha",
            "src/import_dep.rs",
            Lang::Rust,
            "pub fn imported_helper_anchor() -> u32 { 99 }\n",
        ),
        FixtureFile::graph(
            "alpha",
            "src/importer_file.rs",
            Lang::Rust,
            "use crate::import_dep::imported_helper_anchor;\n\npub fn unrelated_import_user() -> u32 { imported_helper_anchor() + 0 }\n",
        ),
    ];
    let (_d, eng) = engine_for(&files);
    let off_all = GraphRetrievalOptions {
        limit: 10,
        lexical_enabled: false,
        bm25_enabled: false,
        semantic_enabled: false,
        caller_weight: 0.0,
        callee_weight: 0.0,
        import_weight: 0.0,
        implementation_weight: 0.0,
        test_weight: 0.0,
        ..Default::default()
    };

    // Implementations channel alone finds impl Trait for Type.
    let impl_opts = GraphRetrievalOptions {
        implementation_weight: 2.0,
        ..off_all.clone()
    };
    let r_impl = search_graph_hybrid(&eng, "WidgetFlow", None, &impl_opts).unwrap();
    assert!(
        has_path(&r_impl, "src/impl_a.rs"),
        "impl surfaced: {r_impl:#?}"
    );
    let ih = r_impl
        .hits
        .iter()
        .find(|h| h.hit.path == "src/impl_a.rs")
        .unwrap();
    assert!(ih.graph_provenance().any(|p| {
        p.relation == Some(GraphRelation::Implementations)
            && matches!(p.ref_kind.as_deref(), Some("implement") | Some("inherit"))
    }));

    // Tests channel alone picks test callers; Callers alone excludes test callers.
    let t_opts = GraphRetrievalOptions {
        test_weight: 2.0,
        ..off_all.clone()
    };
    let r_tests = search_graph_hybrid(&eng, "widget_core_step", None, &t_opts).unwrap();
    assert!(has_path(&r_tests, "src/widget_tests.rs"), "{r_tests:#?}");
    assert!(!has_path(&r_tests, "src/non_test_caller.rs"));
    let th = r_tests
        .hits
        .iter()
        .find(|h| h.hit.path == "src/widget_tests.rs")
        .unwrap();
    assert!(th.is_test);
    assert!(th
        .graph_provenance()
        .all(|p| p.relation == Some(GraphRelation::Tests)));

    let c_opts = GraphRetrievalOptions {
        caller_weight: 2.0,
        ..off_all.clone()
    };
    let r_callers = search_graph_hybrid(&eng, "widget_core_step", None, &c_opts).unwrap();
    assert!(
        has_path(&r_callers, "src/non_test_caller.rs"),
        "{r_callers:#?}"
    );
    assert!(!has_path(&r_callers, "src/widget_tests.rs"));

    // Imports channel finds importing files with import witness lines.
    let i_opts = GraphRetrievalOptions {
        import_weight: 2.0,
        ..off_all.clone()
    };
    let r_imp = search_graph_hybrid(&eng, "imported_helper_anchor", None, &i_opts).unwrap();
    assert!(has_path(&r_imp, "src/importer_file.rs"), "{r_imp:#?}");
    let imh = r_imp
        .hits
        .iter()
        .find(|h| h.hit.path == "src/importer_file.rs")
        .unwrap();
    assert!(imh.graph_provenance().any(|p| {
        p.relation == Some(GraphRelation::Imports)
            && p.edge_type.as_deref() == Some("imports")
            && p.witness_path == "src/importer_file.rs"
            && p.witness_line == 1
            && p.resolved_by == "import"
    }));
    assert_eq!(imh.hit.line, 1);

    // All channel weights zero -> no graph expansion contributions.
    let r_off = search_graph_hybrid(&eng, "widget_core_step", None, &off_all).unwrap();
    assert!(r_off
        .hits
        .iter()
        .all(|h| h.graph_contributions == 0 && h.graph_score == 0.0));
    assert_eq!(r_off.coverage.graph_only_hit_count, 0);

    // Path and lang filters from query apply to graph neighbors too.
    let p_opts = GraphRetrievalOptions {
        caller_weight: 2.0,
        test_weight: 2.0,
        lexical_enabled: true,
        ..off_all.clone()
    };
    let r_path = search_graph_hybrid(
        &eng,
        "widget_core_step path:src/widget_tests.rs",
        None,
        &p_opts,
    )
    .unwrap();
    assert!(!r_path.hits.is_empty(), "expected path-scoped lexical seed");
    assert!(
        r_path
            .hits
            .iter()
            .all(|h| h.path.contains("widget_tests.rs")),
        "{r_path:#?}"
    );
}

#[test]
fn serde_roundtrip_and_hybrid_compatibility() {
    let opts = GraphRetrievalOptions::default();
    let json = serde_json::to_string(&opts).unwrap();
    let back: GraphRetrievalOptions = serde_json::from_str(&json).unwrap();
    assert_eq!(opts, back);

    let partial: GraphRetrievalOptions =
        serde_json::from_str(r#"{"depth":3,"max_fanout":4,"weight":1}"#).unwrap();
    assert_eq!(partial.expansion_depth, 3);
    assert_eq!(partial.fanout, 4);
    assert_eq!(partial.graph_weight, 1.0);

    let (_d, eng) = engine_for(&cursor_fixture());
    let res = eng
        .search_graph_hybrid(
            "cursor position tracking",
            None,
            &GraphRetrievalOptions::default(),
        )
        .unwrap();
    let rt: indexio_graph_retrieval::GraphRetrievalResponse =
        serde_json::from_str(&serde_json::to_string(&res).unwrap()).unwrap();
    assert!(rt.deterministic_eq(&res));
    for h in &rt.hits {
        let sh = h.to_search_hit();
        assert_eq!(sh.path, h.hit.path);
        assert_eq!(sh.score, h.final_score as f32);
        let hh = h.to_hybrid_hit();
        assert_eq!(hh.lex_rank, h.lex_rank);
    }
}

#[test]
fn legacy_name_edges_excluded_by_default() {
    let files = vec![
        FixtureFile::graph(
            "alpha",
            "src/modern.rs",
            Lang::Rust,
            "// modern_unique_marker
pub fn modern_unique_target() -> u32 { 7 }
",
        ),
        FixtureFile::legacy(
            "alpha",
            "src/old_caller.rs",
            Lang::Rust,
            "pub fn legacy_only_caller() -> u32 { modern_unique_target() }
",
        ),
    ];
    let (_d, eng) = engine_for(&files);
    let strict = GraphRetrievalOptions {
        limit: 10,
        expansion_depth: 1,
        ..Default::default()
    };
    let r_strict = search_graph_hybrid(&eng, "modern_unique_marker", None, &strict).unwrap();
    assert!(has_path(&r_strict, "src/modern.rs"));
    assert!(
        !has_path(&r_strict, "src/old_caller.rs"),
        "legacy name-scan caller excluded by default: {r_strict:#?}"
    );
    assert!(r_strict
        .hits
        .iter()
        .all(|h| h.graph_provenance().all(|p| p.resolved_by != "legacy")));

    let opt_in = GraphRetrievalOptions {
        include_heuristic: true,
        min_confidence: 0.4,
        ..strict.clone()
    };
    let r_opt = search_graph_hybrid(&eng, "modern_unique_marker", None, &opt_in).unwrap();
    assert!(
        has_path(&r_opt, "src/old_caller.rs"),
        "legacy edge admitted on opt-in: {r_opt:#?}"
    );
    assert!(r_opt
        .hits
        .iter()
        .flat_map(|h| h.graph_provenance())
        .any(|p| p.resolved_by == "legacy"));
}

#[test]
fn degenerate_inputs_and_budget_caps_are_clean() {
    let (_d, eng) = engine_for(&cursor_fixture());
    for q in ["", "   ", "repo:alpha"] {
        let r = search_graph_hybrid(&eng, q, None, &GraphRetrievalOptions::default()).unwrap();
        assert!(r.hits.is_empty(), "query {q:?} -> {r:#?}");
        assert_eq!(r.returned, 0);
    }

    let r0 = search_graph_hybrid(
        &eng,
        "cursor position tracking",
        None,
        &GraphRetrievalOptions {
            limit: 0,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(r0.hits.is_empty());
    assert!(r0.total_candidates > 0);
    assert!(r0.truncation.result_limit && r0.truncation.truncated);

    // Provenance cap bounds stored graph provenance while preserving counts and flagging truncation.
    let mut files = vec![FixtureFile::graph(
        "alpha",
        "src/p.rs",
        Lang::Rust,
        "pub fn prov_hub() -> u32 { 1 }
",
    )];
    for i in 0..6 {
        files.push(FixtureFile::graph(
            "alpha",
            &format!("src/pc_{i}.rs"),
            Lang::Rust,
            &format!(
                "use crate::p::prov_hub;
pub fn pc_{i}() -> u32 {{ prov_hub() }}
"
            ),
        ));
    }
    let (_d2, eng2) = engine_for(&files);
    let r_cap = search_graph_hybrid(
        &eng2,
        "prov_hub",
        None,
        &GraphRetrievalOptions {
            limit: 10,
            lexical_enabled: false,
            max_provenance_per_hit: 1,
            max_graph_nodes: 2,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(r_cap.truncation.node_budget);
    assert!(r_cap.truncation.truncated);
    assert!(r_cap.hits.iter().all(|h| {
        h.graph_provenance().count() <= 1
            && (h
                .provenance
                .iter()
                .any(|p| p.kind != ProvenanceKind::GraphEdge)
                || h.graph_contributions <= 1)
    }));
}

#[test]
fn populated_bm25_and_semantic_legs_contribute() {
    use indexio_embed::bm25::ChunkBm25;
    use indexio_embed::embed::{Embedder, HashEmbedder};
    use indexio_embed::index::{VecIndex, VecRowMeta};

    let files = vec![
        FixtureFile::graph(
            "alpha",
            "src/billing_seed.rs",
            Lang::Rust,
            "pub fn reconcile_ledger_amount(a: u32, b: u32) -> u32 {
    if a > b { a - b } else { b - a }
}
",
        ),
        FixtureFile::graph(
            "alpha",
            "src/billing_doc.rs",
            Lang::Rust,
            "pub fn invoice_reconcile_record() -> u32 {
    let invoice = 4;
    invoice + 2
}
",
        ),
        FixtureFile::graph(
            "alpha",
            "src/other.rs",
            Lang::Rust,
            "pub fn unrelated_math(v: u32) -> u32 { v * 3 }
",
        ),
    ];
    let dir = tempfile::tempdir().unwrap();
    write_shard_files(&dir.path().join("shards"), &files);

    // One chunk row per file, row-aligned across VecIndex and ChunkBm25.
    let hash = HashEmbedder::default();
    let mut vec_rows = Vec::new();
    let mut bm25_rows = Vec::new();
    for f in &files {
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
    let vec_dir = dir.path().join("vec");
    let bm_dir = dir.path().join("bm25");
    VecIndex::create(&vec_dir, "hash-v1", hash.dim(), vec_rows).unwrap();
    ChunkBm25::create(&bm_dir, "hash-v1", &bm25_rows).unwrap();

    let eng = Engine::open(dir.path()).unwrap();
    let query = "invoice reconcile record billing";
    // Pure conjunctive lexical misses src/billing_doc.rs because query words vary;
    // verify at least the BM25 and semantic sidecar legs report hits and ranks.
    let res = search_graph_hybrid(
        &eng,
        query,
        Some(&hash),
        &GraphRetrievalOptions {
            limit: 10,
            expansion_depth: 0,
            seed_limit: 50,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(res.coverage.bm25_available, "{res:#?}");
    assert!(res.coverage.semantic_available, "{res:#?}");
    assert!(res.coverage.bm25_hits > 0, "{res:#?}");
    assert!(res.coverage.semantic_hits > 0, "{res:#?}");
    assert!(res.hits.iter().any(|h| h.bm25_rank.is_some()));
    assert!(res.hits.iter().any(|h| h.sem_rank.is_some()));
    assert!(res.hits.iter().any(|h| h
        .provenance
        .iter()
        .any(|p| p.kind == ProvenanceKind::SeedBm25)));

    // BM25 without an embedder via explicit bm25_model_id, semantic disabled automatically.
    let bm_only = search_graph_hybrid(
        &eng,
        query,
        None,
        &GraphRetrievalOptions {
            limit: 10,
            expansion_depth: 0,
            bm25_model_id: Some("hash-v1".to_string()),
            ..Default::default()
        },
    )
    .unwrap();
    assert!(bm_only.coverage.bm25_available && bm_only.coverage.bm25_hits > 0);
    assert!(!bm_only.coverage.semantic_available && bm_only.coverage.semantic_hits == 0);
    assert!(bm_only.hits.iter().all(|h| h.sem_rank.is_none()));
}

#[test]
fn concurrent_rayon_join_seed_legs_deterministic_across_pools_and_threads() {
    use indexio_embed::bm25::ChunkBm25;
    use indexio_embed::embed::{Embedder, HashEmbedder};
    use indexio_embed::index::{VecIndex, VecRowMeta};

    let files = vec![
        FixtureFile::graph(
            "alpha",
            "src/billing_seed.rs",
            Lang::Rust,
            "pub fn reconcile_ledger_amount(a: u32, b: u32) -> u32 {
    if a > b { a - b } else { b - a }
}
",
        ),
        FixtureFile::graph(
            "alpha",
            "src/billing_doc.rs",
            Lang::Rust,
            "use crate::billing_seed::reconcile_ledger_amount;
pub fn invoice_reconcile_record() -> u32 {
    reconcile_ledger_amount(4, 2)
}
",
        ),
        FixtureFile::graph(
            "alpha",
            "src/dup_one.rs",
            Lang::Rust,
            "pub fn dup_concurrent_name() -> u32 { 1 }
",
        ),
        FixtureFile::graph(
            "alpha",
            "src/dup_two.rs",
            Lang::Rust,
            "pub fn dup_concurrent_name() -> u32 { 2 }
",
        ),
        FixtureFile::graph(
            "alpha",
            "src/other.rs",
            Lang::Rust,
            "pub fn unrelated_math(v: u32) -> u32 { v * 3 }
",
        ),
    ];
    let dir = tempfile::tempdir().unwrap();
    write_shard_files(&dir.path().join("shards"), &files);

    let hash = HashEmbedder::default();
    let mut vec_rows = Vec::new();
    let mut bm25_rows = Vec::new();
    for f in &files {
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

    let mut jobs = Vec::new();
    for fusion in [FusionMethod::Rrf, FusionMethod::CombMnz] {
        let opts = GraphRetrievalOptions {
            limit: 10,
            expansion_depth: 2,
            fusion,
            ..Default::default()
        };
        for q in [
            "invoice reconcile record billing",
            "reconcile_ledger_amount",
            "dup_concurrent_name",
            "invoice position tracking",
        ] {
            jobs.push((q.to_string(), opts.clone()));
        }
    }

    // Single-thread rayon pool forces inline (sequential) join execution: reference result.
    let pool1 = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    let pool4 = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap();
    let refs: Vec<_> = jobs
        .iter()
        .map(|(q, o)| pool1.install(|| search_graph_hybrid(&eng, q, Some(&hash), o).unwrap()))
        .collect();
    let ref_json: Vec<String> = refs
        .iter()
        .map(|r| serde_json::to_string(&r.hits).unwrap())
        .collect();

    // Global pool and 4-thread pool produce identical results to sequential join.
    for (i, (q, o)) in jobs.iter().enumerate() {
        for _ in 0..10 {
            let r_def = search_graph_hybrid(&eng, q, Some(&hash), o).unwrap();
            assert!(
                r_def.deterministic_eq(&refs[i]),
                "global pool mismatch on {q}"
            );
            assert_eq!(serde_json::to_string(&r_def.hits).unwrap(), ref_json[i]);
            let r_4 = pool4.install(|| search_graph_hybrid(&eng, q, Some(&hash), o).unwrap());
            assert!(
                r_4.deterministic_eq(&refs[i]),
                "4-thread pool mismatch on {q}"
            );
            assert_eq!(serde_json::to_string(&r_4.hits).unwrap(), ref_json[i]);
        }
    }

    // 8 outer threads concurrently issuing nested-join queries on the shared Engine.
    std::thread::scope(|s| {
        for worker in 0..8 {
            let jobs_ref = &jobs;
            let refs_ref = &refs;
            let ref_json_ref = &ref_json;
            let eng_ref = &eng;
            let hash_ref = &hash;
            s.spawn(move || {
                for round in 0..6 {
                    let idx = (worker + round) % jobs_ref.len();
                    let (q, o) = &jobs_ref[idx];
                    let r = search_graph_hybrid(eng_ref, q, Some(hash_ref), o).unwrap();
                    assert!(
                        r.deterministic_eq(&refs_ref[idx]),
                        "concurrent mismatch on {q}"
                    );
                    assert_eq!(serde_json::to_string(&r.hits).unwrap(), ref_json_ref[idx]);
                }
            });
        }
    });
}

#[test]
fn ambiguous_candidate_symbols_excluded_from_origins_frontiers_and_provenance() {
    let files = vec![
        FixtureFile::graph(
            "alpha",
            "src/mod_a.rs",
            Lang::Rust,
            "pub fn shared_ambig_api(x: u32) -> u32 { x + 1 }
",
        ),
        FixtureFile::graph(
            "alpha",
            "src/mod_b.rs",
            Lang::Rust,
            "pub fn shared_ambig_api(x: u32) -> u32 { x + 2 }
",
        ),
        FixtureFile::graph(
            "alpha",
            "src/call_a.rs",
            Lang::Rust,
            "use crate::mod_a::shared_ambig_api;
pub fn caller_of_a(v: u32) -> u32 {
    shared_ambig_api(v)
}
",
        ),
        FixtureFile::graph(
            "alpha",
            "src/call_b.rs",
            Lang::Rust,
            "use crate::mod_b::shared_ambig_api;
pub fn caller_of_b(v: u32) -> u32 {
    shared_ambig_api(v)
}
",
        ),
        FixtureFile::graph(
            "alpha",
            "src/plain.rs",
            Lang::Rust,
            "pub fn plain_unique_api(x: u32) -> u32 { x + 10 }
",
        ),
        FixtureFile::graph(
            "alpha",
            "src/plain_caller.rs",
            Lang::Rust,
            "use crate::plain::plain_unique_api;
pub fn plain_caller_fn(x: u32) -> u32 { plain_unique_api(x) }
",
        ),
    ];
    let (_d, eng) = engine_for(&files);

    let gr = eng.graph_resolve(
        &indexio_query::GraphSelector::by_symbol("shared_ambig_api"),
        None,
        10,
    );
    assert!(gr.ambiguous && !gr.resolved, "{gr:#?}");
    assert_eq!(gr.total, 2);
    let ambig_ids: HashSet<String> = gr.candidates.iter().map(|c| c.id.clone()).collect();
    assert_eq!(ambig_ids.len(), 2);

    // 1. Pure resolve-only ambiguity: no lexical seeds -> zero origins and zero graph work.
    let pure = search_graph_hybrid(
        &eng,
        "shared_ambig_api",
        None,
        &GraphRetrievalOptions {
            limit: 20,
            lexical_enabled: false,
            bm25_enabled: false,
            semantic_enabled: false,
            expansion_depth: 3,
            fanout: 16,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(pure.coverage.ambiguous_query_symbols, 1);
    assert!(!pure.coverage.exact_symbol_seed);
    assert_eq!(pure.ambiguous_candidates.len(), 2);
    assert!(pure
        .ambiguous_candidates
        .iter()
        .all(|s| ambig_ids.contains(&s.id)));
    assert_eq!(pure.coverage.expansion_origins, 0);
    assert!(pure.coverage.origin_symbol_ids.is_empty());
    assert_eq!(pure.coverage.graph_contributions, 0);
    assert!(pure
        .hits
        .iter()
        .all(|h| h.graph_contributions == 0 && h.graph_provenance().count() == 0));

    // 2. Ambiguous query with ordinary lexical file seeds retained.
    let lex_opts = GraphRetrievalOptions {
        limit: 20,
        expansion_depth: 3,
        fanout: 16,
        graph_weight: 2.0,
        ..Default::default()
    };
    let seed_only = search_graph_hybrid(
        &eng,
        "shared_ambig_api",
        None,
        &GraphRetrievalOptions {
            expansion_depth: 0,
            ..lex_opts.clone()
        },
    )
    .unwrap();
    let r = search_graph_hybrid(&eng, "shared_ambig_api", None, &lex_opts).unwrap();
    let r_repeat = search_graph_hybrid(&eng, "shared_ambig_api", None, &lex_opts).unwrap();

    assert_eq!(r.coverage.ambiguous_query_symbols, 1);
    assert_eq!(r.coverage.ambiguous_query_total, 2);
    assert!(!r.coverage.exact_symbol_seed);
    assert_eq!(r.ambiguous_candidates.len(), 2);
    assert!(
        r.deterministic_eq(&r_repeat),
        "deterministic ambiguous handling"
    );
    assert!(
        !r.hits.is_empty(),
        "lexical file seeds retained for ranking: {r:#?}"
    );
    assert!(r.hits.iter().all(|h| !h.pinned_exact));
    assert!(r.hits.iter().any(|h| h.lex_rank.is_some() && h.rrf > 0.0));

    // Ordinary multi-leg seed scores/ranks unchanged for retained seed files.
    for sh in &seed_only.hits {
        if let Some(h) = r
            .hits
            .iter()
            .find(|h| h.path == sh.path && h.repo == sh.repo)
        {
            assert_eq!(h.lex_rank, sh.lex_rank);
            assert_eq!(h.bm25_rank, sh.bm25_rank);
            assert_eq!(h.sem_rank, sh.sem_rank);
            assert!((h.rrf - sh.rrf).abs() < 1e-12);
        }
    }

    // Zero ambiguous IDs in origins, and zero graph_edge provenance touching them.
    assert!(r
        .coverage
        .origin_symbol_ids
        .iter()
        .all(|id| !ambig_ids.contains(id)));
    for h in &r.hits {
        assert!(h
            .provenance
            .iter()
            .all(|p| p.kind != ProvenanceKind::SeedExactSymbol));
        for p in h.graph_provenance() {
            let root = p.root_symbol_id.as_deref().unwrap();
            let from = p.from_symbol_id.as_deref().unwrap();
            let to = p.to_symbol_id.as_deref().unwrap();
            assert!(
                !ambig_ids.contains(root),
                "ambiguous root in graph_edge: {p:#?}"
            );
            assert!(
                !ambig_ids.contains(from),
                "ambiguous from node in graph_edge: {p:#?}"
            );
            assert!(
                !ambig_ids.contains(to),
                "ambiguous neighbor in graph_edge: {p:#?}"
            );
            assert!(p.chain.iter().all(|id| !ambig_ids.contains(id)));
            assert_eq!(p.chain.first().map(String::as_str), Some(root));
            assert_eq!(p.chain.last().map(String::as_str), Some(to));
            assert!(r.coverage.origin_symbol_ids.iter().any(|id| id == root));
        }
    }

    // 3. Control: unambiguous exact identifier still pins, expands and ranks normally.
    let plain_gr = eng.graph_resolve(
        &indexio_query::GraphSelector::by_symbol("plain_unique_api"),
        None,
        5,
    );
    let plain_id = plain_gr.symbol.as_ref().unwrap().id.clone();
    let ctrl = search_graph_hybrid(
        &eng,
        "plain_unique_api",
        None,
        &GraphRetrievalOptions {
            limit: 10,
            expansion_depth: 1,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(ctrl.coverage.exact_symbol_seed);
    assert_eq!(ctrl.coverage.ambiguous_query_symbols, 0);
    assert_eq!(ctrl.hits[0].path, "src/plain.rs");
    assert!(ctrl.hits[0].pinned_exact);
    assert!(ctrl.coverage.origin_symbol_ids.contains(&plain_id));
    assert!(
        has_path(&ctrl, "src/plain_caller.rs"),
        "unambiguous expansion unaffected: {ctrl:#?}"
    );
    assert!(ctrl
        .coverage
        .origin_symbol_ids
        .iter()
        .all(|id| !ambig_ids.contains(id)));
}
