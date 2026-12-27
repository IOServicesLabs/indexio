use std::collections::HashSet;
use std::path::Path;
use std::sync::Arc;

use indexio_agent::{
    affected_tests, build_target_for_path, context_for_symbol, estimate_tokens, is_test_path,
    AffectedTestsOptions, AffectedTestsRequest, ContextOptions, ContextStatus, CoverageMode,
    GraphSelector,
};
use indexio_core::grams::{self, CommonGrams};
use indexio_index::{ShardWriter, Visibility};
use indexio_ingest::{index_dir, reindex_repo, Cas};
use indexio_query::Engine;
use indexio_types::{BlobId, ExtractedArtifact, FileGraph, Lang};

struct FFile {
    repo: &'static str,
    path: &'static str,
    lang: Lang,
    src: String,
    legacy: bool,
}

impl FFile {
    fn graph(repo: &'static str, path: &'static str, lang: Lang, src: &str) -> Self {
        Self { repo, path, lang, src: src.to_string(), legacy: false }
    }

    fn legacy(repo: &'static str, path: &'static str, lang: Lang, src: &str) -> Self {
        Self { repo, path, lang, src: src.to_string(), legacy: true }
    }
}

fn write_shard_dir(dir: &Path, files: &[FFile]) {
    std::fs::create_dir_all(dir).unwrap();
    let mut repos: Vec<String> = files.iter().map(|f| f.repo.to_string()).collect();
    repos.sort();
    repos.dedup();
    let mut w = ShardWriter::new(dir).unwrap();
    for f in files {
        let bytes = f.src.as_bytes();
        let (symbols, calls, extracted_graph) = indexio_symbols::extract_with_graph(f.lang, bytes);
        let graph = if f.legacy { FileGraph::default() } else { extracted_graph };
        let art = ExtractedArtifact {
            ngrams: grams::extract(bytes, &CommonGrams::empty()),
            symbols,
            calls,
            raw_len: bytes.len() as u32,
            lang: f.lang,
            graph,
        };
        let repo_id = repos.iter().position(|r| r == f.repo).unwrap() as u32;
        let meta = indexio_types::DocMeta {
            blob: BlobId::from_content(bytes),
            repo_id,
            path: f.path.to_string(),
            lang: f.lang,
            raw_len: bytes.len() as u32,
        };
        w.add_doc_with_graph(&meta, bytes, &art, !f.legacy).unwrap();
    }
    w.finish(&repos).unwrap();
}

fn engine_for(files: &[FFile]) -> (tempfile::TempDir, Engine) {
    let dir = tempfile::tempdir().unwrap();
    write_shard_dir(&dir.path().join("shards"), files);
    let eng = Engine::open(dir.path()).unwrap();
    (dir, eng)
}

fn context_default(selector: &GraphSelector) -> ContextOptions {
    let _ = selector;
    ContextOptions::default()
}

#[test]
fn compiler_and_external_symbol_selectors_report_compiler_provenance() {
    use indexio_index::DocWriteOptions;
    use indexio_types::CompilerDoc;

    let dir = tempfile::tempdir().unwrap();
    let sdir = dir.path().join("shards");
    std::fs::create_dir_all(&sdir).unwrap();
    let key = "scip indexio test package/0.1.0/defs/scope_fn().";
    let src = "pub fn scope_fn(x: u32) -> u32 { x + 1 }\npub fn plain_other() -> u32 { 2 }\n";
    let bytes = src.as_bytes();
    let (symbols, calls, graph) = indexio_symbols::extract_with_graph(Lang::Rust, bytes);
    let scope_idx = graph
        .nodes
        .iter()
        .position(|n| n.name == "scope_fn")
        .expect("scope_fn graph node") as u32;
    let mut node_keys = vec![String::new(); graph.nodes.len()];
    node_keys[scope_idx as usize] = key.to_string();
    let art = ExtractedArtifact {
        ngrams: grams::extract(bytes, &CommonGrams::empty()),
        symbols,
        calls,
        raw_len: bytes.len() as u32,
        lang: Lang::Rust,
        graph,
    };
    let mut w = ShardWriter::new(&sdir).unwrap();
    let meta = indexio_types::DocMeta {
        blob: BlobId::from_content(bytes),
        repo_id: 0,
        path: "src/lib.rs".to_string(),
        lang: Lang::Rust,
        raw_len: bytes.len() as u32,
    };
    w.add_doc_with_options(
        &meta,
        bytes,
        &art,
        &DocWriteOptions {
            has_graph: Some(true),
            compiler: Some(CompilerDoc { node_keys, ref_keys: Vec::new() }),
            service_json: None,
            compress_compiler: true,
            compress_service: true,
        },
    )
    .unwrap();
    w.finish(&["comprepo".to_string()]).unwrap();
    let eng = Engine::open(dir.path()).unwrap();

    let by_compiler = context_for_symbol(&eng, &GraphSelector::by_compiler(key), &ContextOptions::default());
    assert_eq!(by_compiler.status, ContextStatus::Resolved, "{by_compiler:#?}");
    assert_eq!(by_compiler.symbol.as_ref().unwrap().name, "scope_fn");
    assert_eq!(by_compiler.provenance.selector_kind, "compiler");

    let via_alias: GraphSelector = serde_json::from_str(&format!(
        "{{\"external_symbol\":{}}}",
        serde_json::to_string(key).unwrap()
    ))
    .unwrap();
    assert!(via_alias.compiler.is_some());
    let by_alias = context_for_symbol(&eng, &via_alias, &ContextOptions::default());
    assert_eq!(by_alias.status, ContextStatus::Resolved);
    assert_eq!(by_alias.symbol.as_ref().unwrap().id, by_compiler.symbol.as_ref().unwrap().id);
    assert_eq!(by_alias.provenance.selector_kind, "compiler");

    // Unresolved compiler keys still report their selector branch.
    let miss = context_for_symbol(
        &eng,
        &GraphSelector::by_compiler("scip missing key"),
        &ContextOptions::default(),
    );
    assert_eq!(miss.status, ContextStatus::Unresolved);
    assert_eq!(miss.provenance.selector_kind, "compiler");

    // Precedence mirrors graph_resolve: id > compiler > ref > symbol.
    let both_id_and_compiler = GraphSelector {
        id: by_compiler.symbol.as_ref().map(|s| s.id.clone()),
        compiler: Some(key.to_string()),
        symbol: Some("plain_other".to_string()),
        ..GraphSelector::default()
    };
    let bid = context_for_symbol(&eng, &both_id_and_compiler, &ContextOptions::default());
    assert!(bid.resolved);
    assert_eq!(bid.provenance.selector_kind, "id");
    assert_eq!(bid.symbol.as_ref().unwrap().name, "scope_fn");

    let ref_and_compiler = GraphSelector {
        reference: Some(by_compiler.symbol.as_ref().unwrap().reference.clone()),
        compiler: Some(key.to_string()),
        ..GraphSelector::default()
    };
    let brc = context_for_symbol(&eng, &ref_and_compiler, &ContextOptions::default());
    assert!(brc.resolved);
    assert_eq!(brc.provenance.selector_kind, "compiler");

    let symbol_sel = context_for_symbol(
        &eng,
        &GraphSelector::by_symbol("plain_other"),
        &ContextOptions::default(),
    );
    assert_eq!(symbol_sel.provenance.selector_kind, "symbol");
}

#[test]
fn context_multilang_docs_relations_tests_and_no_nested_duplicates() {
    let files = vec![
        FFile::graph(
            "poly",
            "Cargo.toml",
            Lang::Text,
            "[package]\nname = \"poly\"\nversion = \"0.1.0\"\n",
        ),
        FFile::graph(
            "poly",
            "src/util.rs",
            Lang::Rust,
            r#"pub trait Runner {
    fn run(&self) -> u32;
}
pub struct ImplA;
pub struct ImplB;
impl Runner for ImplA {
    fn run(&self) -> u32 { 1 }
}
impl Runner for ImplB {
    fn run(&self) -> u32 { 2 }
}
/// Adds one to the input and returns it.
pub fn add_one(x: u32) -> u32 {
    x + 1
}

pub fn outer() -> u32 {
    fn inner() -> u32 { 3 }
    inner()
}
"#,
        ),
        FFile::graph(
            "poly",
            "src/caller.rs",
            Lang::Rust,
            r#"use crate::util::add_one;

pub fn use_it() -> u32 {
    add_one(41)
}
"#,
        ),
        FFile::graph(
            "poly",
            "tests/util_it.rs",
            Lang::Rust,
            r#"use poly::util::add_one;
#[test]
fn test_add_one_external() {
    assert_eq!(add_one(1), 2);
}
"#,
        ),
        FFile::graph(
            "poly",
            "pkg/calc.py",
            Lang::Python,
            r#"def double(x):
    """Compute double of input."""
    return x + x
"#,
        ),
        FFile::graph(
            "poly",
            "tests/test_calc.py",
            Lang::Python,
            r#"from pkg.calc import double

def test_double():
    assert double(2) == 4
"#,
        ),
        FFile::graph(
            "poly",
            "src/math.ts",
            Lang::TsJs,
            r#"/** Triples the input. */
export function triple(n: number): number {
  return n * 3;
}
"#,
        ),
        FFile::graph(
            "poly",
            "src/math.test.ts",
            Lang::TsJs,
            r#"import { triple } from "./math";
export function testTriples() {
  return triple(3);
}
"#,
        ),
    ];
    let (_d, eng) = engine_for(&files);

    // Rust function: docs, signature, source, cross-file caller, imports.
    let add_ctx = context_for_symbol(&eng, &GraphSelector::by_symbol("add_one"), &context_default(&GraphSelector::default()));
    assert_eq!(add_ctx.status, ContextStatus::Resolved, "{add_ctx:#?}");
    assert!(add_ctx.signature.contains("fn add_one"), "{}", add_ctx.signature);
    let src = add_ctx.source.as_ref().expect("source");
    assert!(src.text.contains("x + 1"));
    assert!(!src.truncated);
    assert!(add_ctx.docs.iter().any(|d| d.contains("Adds one")), "docs: {:?}", add_ctx.docs);
    assert!(add_ctx.callers.iter().any(|c| c.qualified_name == "use_it" || c.name == "use_it"), "callers: {:?}", add_ctx.callers);
    assert!(!add_ctx.related_tests.is_empty() || add_ctx.callers.iter().any(|c| is_test_path(&c.path)));

    // Trait implementations via precise implement refs.
    let runner_ctx = context_for_symbol(&eng, &GraphSelector::by_symbol("Runner").of_kind("trait"), &ContextOptions::default());
    assert!(runner_ctx.resolved, "{runner_ctx:#?}");
    assert!(
        runner_ctx.implementations.iter().any(|i| i.kind == "impl" || i.path == "src/util.rs"),
        "implementations: {:#?}",
        runner_ctx.implementations
    );

    // Container with nested function: nested callee inside target span omitted.
    let outer_ctx = context_for_symbol(&eng, &GraphSelector::by_symbol("outer"), &ContextOptions::default());
    assert!(outer_ctx.resolved);
    let target_sn = outer_ctx.symbol.as_ref().unwrap();
    for c in &outer_ctx.callees {
        assert!(
            !(c.path == target_sn.path && c.start_line >= target_sn.start_line && c.end_line <= target_sn.end_line),
            "nested callee leaked redundantly: {c:#?}"
        );
    }

    // Imports from caller.rs resolve module dependency toward src/util.rs.
    let use_ctx = context_for_symbol(
        &eng,
        &GraphSelector::by_symbol("use_it").at_path("src/caller.rs"),
        &ContextOptions::default(),
    );
    assert!(use_ctx.resolved);
    assert!(!use_ctx.imports.is_empty(), "expected imports on src/caller.rs");
    assert!(
        use_ctx.imports.iter().any(|i| i.resolved.iter().any(|r| r.path == "src/util.rs")),
        "resolved imports: {:#?}",
        use_ctx.imports
    );

    // Python docstring and test caller.
    let py_ctx = context_for_symbol(&eng, &GraphSelector::by_symbol("double").in_repo("poly"), &ContextOptions::default());
    assert_eq!(py_ctx.status, ContextStatus::Resolved, "{py_ctx:#?}");
    assert!(py_ctx.docs.join("\n").contains("Compute double"), "py docs: {:?}", py_ctx.docs);
    assert!(py_ctx.related_tests.iter().any(|t| t.name == "test_double"), "py tests: {:#?}", py_ctx.related_tests);

    // TS JSDoc and testTriples (NODE_FLAG_TEST via test prefix).
    let ts_ctx = context_for_symbol(&eng, &GraphSelector::by_symbol("triple"), &ContextOptions::default());
    assert_eq!(ts_ctx.status, ContextStatus::Resolved);
    assert!(ts_ctx.docs.join("\n").contains("Triples the input"), "ts docs: {:?}", ts_ctx.docs);
    assert!(ts_ctx.related_tests.iter().any(|t| t.name == "testTriples"), "ts tests: {:#?}", ts_ctx.related_tests);
    assert!(is_test_path("src/math.test.ts") && !is_test_path("src/math.ts"));
}

#[test]
fn context_budget_bounds_tokens_bytes_lines_nodes_and_edges() {
    let mut body = String::from("pub fn big_target(v: u32) -> u32 {\n");
    for i in 0..50 {
        body.push_str(&format!("    let x{i} = v + {i};\n"));
    }
    body.push_str("    x49 + 1\n}\n");
    let mut callers = String::from("use crate::big::big_target;\n");
    for i in 0..12 {
        callers.push_str(&format!("pub fn caller_{i}() -> u32 {{ big_target({i}) }}\n"));
    }
    let files = vec![
        FFile::graph("b", "src/big.rs", Lang::Rust, &format!("/// Long doc line for budget testing.\n/// Second line of detailed doc comment.\n{body}")),
        FFile::graph("b", "src/callers.rs", Lang::Rust, &callers),
    ];
    let (_d, eng) = engine_for(&files);

    let opts = ContextOptions {
        max_tokens: 900,
        max_bytes: 6_500,
        max_source_lines: 12,
        max_nodes: 5,
        max_edges: 8,
        max_imports: 4,
        ..ContextOptions::default()
    };
    let out = context_for_symbol(&eng, &GraphSelector::by_symbol("big_target"), &opts);
    assert!(out.resolved);
    let json = serde_json::to_vec(&out).unwrap();
    let json_str = String::from_utf8(json.clone()).unwrap();
    assert_eq!(out.returned_bytes, json.len(), "reported bytes mismatch");
    assert_eq!(out.returned_bytes, json_str.len());
    assert!(out.returned_bytes <= 6_500, "bytes {} > 6500", out.returned_bytes);
    assert!(out.returned_tokens_estimate <= 900, "tokens {} > 900", out.returned_tokens_estimate);
    assert_eq!(out.returned_tokens_estimate, estimate_tokens(&json_str));
    let src = out.source.as_ref().expect("source present");
    assert!(src.returned_lines <= 12);
    assert!(src.truncated);
    assert!(out.truncation.source_lines || out.truncation.token_budget);
    assert!(out.truncation.truncated);
    assert!(out.truncation.node_limit || out.truncation.edge_limit || !out.truncation.omitted.is_empty());

    // Tight token budget drops relation lists while keeping identity/signature and exact size fields.
    let tight = ContextOptions { max_tokens: 480, max_bytes: 4_000, ..opts.clone() };
    let t_out = context_for_symbol(&eng, &GraphSelector::by_symbol("big_target"), &tight);
    let t_bytes = serde_json::to_vec(&t_out).unwrap();
    let t_est = estimate_tokens(&String::from_utf8_lossy(&t_bytes));
    assert_eq!(t_out.returned_bytes, t_bytes.len());
    assert!(t_out.returned_tokens_estimate <= 480, "tight tokens {}", t_out.returned_tokens_estimate);
    assert!(t_est <= 480, "independent estimate {t_est} > 480");
    assert!(t_out.truncation.token_budget || t_out.truncation.byte_budget);

    // A budget smaller than the minimal identity envelope keeps identity, drops bulk, and flags overflow.
    let tiny = ContextOptions { max_tokens: 120, max_bytes: 500, ..opts };
    let tiny_out = context_for_symbol(&eng, &GraphSelector::by_symbol("big_target"), &tiny);
    assert!(tiny_out.symbol.is_some());
    assert!(tiny_out.source.is_none() && tiny_out.callers.is_empty());
    assert!(tiny_out.truncation.token_budget || tiny_out.truncation.byte_budget);
}

#[test]
fn ambiguity_returns_candidates_and_disambiguates_without_guessing() {
    let files = vec![
        FFile::graph("r1", "src/a.rs", Lang::Rust, "pub fn duplicate() -> u32 {\n    1\n}\n#[test]\nfn test_dup_a() {\n    assert_eq!(crate::a::duplicate(), 1);\n}\n"),
        FFile::graph("r1", "src/b.rs", Lang::Rust, "pub fn duplicate() -> u32 {\n    2\n}\n#[test]\nfn test_dup_b() {\n    assert_eq!(crate::b::duplicate(), 2);\n}\n"),
    ];
    let (_d, eng) = engine_for(&files);

    let amb = context_for_symbol(&eng, &GraphSelector::by_symbol("duplicate"), &ContextOptions::default());
    assert_eq!(amb.status, ContextStatus::Ambiguous);
    assert!(amb.ambiguous && !amb.resolved);
    assert!(amb.symbol.is_none() && amb.source.is_none());
    assert!(amb.candidates.len() >= 2, "{amb:#?}");
    assert_eq!(amb.total_candidates, 2);

    // By path+line, by id, by ref all resolve uniquely.
    let by_path = context_for_symbol(
        &eng,
        &GraphSelector::by_symbol("duplicate").at_path("src/a.rs"),
        &ContextOptions::default(),
    );
    assert_eq!(by_path.status, ContextStatus::Resolved);
    assert_eq!(by_path.symbol.as_ref().unwrap().path, "src/a.rs");
    let first_id = by_path.symbol.as_ref().unwrap().id.clone();
    let by_id = context_for_symbol(&eng, &GraphSelector::by_id(&first_id), &ContextOptions::default());
    assert_eq!(by_id.symbol.as_ref().unwrap().id, first_id);
    let by_ref = context_for_symbol(
        &eng,
        &GraphSelector::by_ref(&by_path.symbol.as_ref().unwrap().reference),
        &ContextOptions::default(),
    );
    assert_eq!(by_ref.symbol.as_ref().unwrap().id, first_id);

    let areq = AffectedTestsRequest::for_targets(vec![GraphSelector::by_symbol("duplicate")]);
    let arep = affected_tests(&eng, &areq, &AffectedTestsOptions::default());
    assert_eq!(arep.ambiguous_targets.len(), 1, "{arep:#?}");
    assert_eq!(arep.ambiguous_targets[0].candidates.len(), 2);
    assert!(arep.roots.is_empty(), "ambiguous target must not seed traversal");
    assert!(arep.tests.is_empty(), "must not guess tests for ambiguous target: {:#?}", arep.tests);

    // Exact selector resolves only that overload's tests.
    let exact_rep = affected_tests(
        &eng,
        &AffectedTestsRequest::for_targets(vec![GraphSelector::by_id(&first_id)]),
        &AffectedTestsOptions { include_package_fallback: false, ..Default::default() },
    );
    assert_eq!(exact_rep.roots.len(), 1);
    assert!(exact_rep.tests.iter().any(|t| t.path == "src/a.rs"), "tests: {:#?}", exact_rep.tests);
    assert!(exact_rep.tests.iter().all(|t| !(t.path == "src/b.rs" && t.name.contains("test_dup_b"))));
}

#[test]
fn affected_tests_reverse_multilang_witnesses_and_test_flags() {
    let files = vec![
        FFile::graph("poly", "Cargo.toml", Lang::Text, "[package]\nname = \"poly\"\nversion = \"0.1.0\"\n"),
        FFile::graph(
            "poly",
            "src/core.rs",
            Lang::Rust,
            r#"pub fn compute(v: u32) -> u32 { v * 2 }
pub fn wrapper(v: u32) -> u32 { compute(v) }
pub fn unrelated() -> u32 { 99 }
"#,
        ),
        FFile::graph(
            "poly",
            "src/core_tests.rs",
            Lang::Rust,
            r#"use crate::core::{compute, wrapper};

#[test]
fn test_direct_compute() {
    let got = compute(2);
    assert_eq!(got, 4);
}

#[test]
fn test_wrapper_deep() {
    let got = wrapper(3);
    assert_eq!(got, 6);
}

#[test]
fn test_unrelated() {
    let got = crate::core::unrelated();
    assert_eq!(got, 99);
}
"#,
        ),
        FFile::graph(
            "poly",
            "pkg/ops.py",
            Lang::Python,
            "def scale(v):\n    return v * 2\n",
        ),
        FFile::graph(
            "poly",
            "tests/test_ops.py",
            Lang::Python,
            "from pkg.ops import scale\n\ndef test_scale():\n    assert scale(4) == 8\n",
        ),
        FFile::graph(
            "poly",
            "src/ops.ts",
            Lang::TsJs,
            "export function half(n: number): number {\n  return n / 2;\n}\n",
        ),
        FFile::graph(
            "poly",
            "src/ops.test.ts",
            Lang::TsJs,
            "import { half } from \"./ops\";\nexport function testHalf() {\n  return half(8);\n}\n",
        ),
    ];
    let (_d, eng) = engine_for(&files);

    let opts = AffectedTestsOptions { include_package_fallback: false, ..AffectedTestsOptions::default() };
    let rep = affected_tests(
        &eng,
        &AffectedTestsRequest::for_targets(vec![GraphSelector::by_symbol("compute").at_path("src/core.rs")]),
        &opts,
    );
    assert_eq!(rep.coverage.mode, CoverageMode::Graph, "{rep:#?}");
    assert!(rep.ambiguous_targets.is_empty() && rep.unresolved_targets.is_empty());
    let paths_names: Vec<(&str, &str)> = rep.tests.iter().map(|t| (t.path.as_str(), t.name.as_str())).collect();
    assert!(paths_names.iter().any(|(p, n)| *p == "src/core_tests.rs" && *n == "test_direct_compute"), "tests: {:#?}", rep.tests);
    assert!(paths_names.iter().any(|(_, n)| *n == "test_wrapper_deep"), "multi-hop test missing: {paths_names:?}");
    assert!(!paths_names.iter().any(|(_, n)| *n == "test_unrelated"), "unrelated test wrongly selected: {paths_names:?}");

    let deep = rep.tests.iter().find(|t| t.name == "test_wrapper_deep").unwrap();
    assert!(deep.min_depth >= 2, "expected depth >=2 via wrapper: {deep:#?}");
    assert!(deep.is_test_symbol && deep.reasons.iter().any(|r| r == "reverse_graph_test"));
    assert!(!deep.witnesses.is_empty() && !deep.witness_paths.is_empty());
    assert!(deep.command.contains("cargo test"), "command: {}", deep.command);
    assert_eq!(deep.package.as_deref(), Some("poly"));

    // Python reverse test with pytest command and witness.
    let py_rep = affected_tests(
        &eng,
        &AffectedTestsRequest::for_targets(vec![GraphSelector::by_symbol("scale")]),
        &opts,
    );
    let py_test = py_rep.tests.iter().find(|t| t.name == "test_scale");
    assert!(py_test.is_some(), "python affected tests: {:#?}", py_rep.tests);
    let py_t = py_test.unwrap();
    assert!(py_t.command.starts_with("pytest tests/test_ops.py"), "py command: {}", py_t.command);
    assert!(!py_t.witnesses.is_empty() && !py_t.witness_paths.is_empty());

    // TS test via NODE_FLAG_TEST / test prefix.
    let ts_rep = affected_tests(
        &eng,
        &AffectedTestsRequest::for_targets(vec![GraphSelector::by_symbol("half")]),
        &opts,
    );
    assert!(ts_rep.tests.iter().any(|t| t.name == "testHalf" || t.path == "src/ops.test.ts"), "ts tests: {:#?}", ts_rep.tests);
}

#[test]
fn cargo_workspace_package_ownership_and_commands() {
    let files = vec![
        FFile::graph("ws", "Cargo.toml", Lang::Text, "[workspace]\nmembers = [\"crates/alpha\", \"crates/beta\"]\n"),
        FFile::graph("ws", "crates/alpha/Cargo.toml", Lang::Text, "[package]\nname = \"alpha-pkg\"\nversion = \"0.1.0\"\n"),
        FFile::graph("ws", "crates/beta/Cargo.toml", Lang::Text, "[package]\nname = \"beta-pkg\"\nversion = \"0.1.0\"\n\n[dependencies]\nalpha-pkg = { path = \"../alpha\" }\n"),
        FFile::graph(
            "ws",
            "crates/alpha/src/lib.rs",
            Lang::Rust,
            "pub mod math;\n#[test]\nfn test_root_smoke() -> bool { true }\n",
        ),
        FFile::graph(
            "ws",
            "crates/alpha/src/math.rs",
            Lang::Rust,
            r#"pub fn value() -> u32 { 5 }
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn test_value_unit() {
        assert_eq!(value(), 5);
    }
}
"#,
        ),
        FFile::graph(
            "ws",
            "crates/alpha/tests/alpha_math_it.rs",
            Lang::Rust,
            "use alpha_pkg::math::value;\n#[test]\nfn test_alpha_it() {\n    assert_eq!(value(), 5);\n}\n",
        ),
        FFile::graph(
            "ws",
            "crates/alpha/tests/special_case.rs",
            Lang::Rust,
            "use alpha_pkg::math::value;\n#[test]\nfn test_special() {\n    assert_eq!(value(), 5);\n}\n",
        ),
        FFile::graph("ws", "crates/alpha/Cargo_custom.toml", Lang::Text, ""),
        FFile::graph(
            "ws",
            "crates/beta/tests/beta_it.rs",
            Lang::Rust,
            "use alpha_pkg::math::value;\n#[test]\nfn test_beta_dep() {\n    assert_eq!(value(), 5);\n}\n",
        ),
    ];
    // Custom [[test]] manifest for alpha needs to be its real Cargo.toml; build variant files with it.
    let mut files = files;
    for f in &mut files {
        if f.path == "crates/alpha/Cargo.toml" {
            f.src = "[package]\nname = \"alpha-pkg\"\nversion = \"0.1.0\"\n\n[[test]]\nname = \"custom_suite\"\npath = \"tests/special_case.rs\"\n".into();
        }
    }
    files.retain(|f| f.path != "crates/alpha/Cargo_custom.toml");
    let (_d, eng) = engine_for(&files);

    let rep = affected_tests(
        &eng,
        &AffectedTestsRequest::for_targets(vec![GraphSelector::by_symbol("value").in_repo("ws")]),
        &AffectedTestsOptions {
            scope: "all".into(),
            include_package_fallback: false,
            ..Default::default()
        },
    );
    assert!(!rep.tests.is_empty(), "expected affected tests: {rep:#?}");
    let unit = rep.tests.iter().find(|t| t.name == "test_value_unit");
    assert!(unit.is_some(), "unit test missing: {:#?}", rep.tests);
    let u = unit.unwrap();
    assert_eq!(u.package.as_deref(), Some("alpha-pkg"));
    let own = u.ownership.as_ref().unwrap();
    assert_eq!(own.target_kind, "lib");
    assert_eq!(own.target_name.as_deref(), Some("alpha_pkg"));
    assert!(u.command.starts_with("cargo test -p alpha-pkg --lib"), "unit cmd: {}", u.command);

    // Integration test target auto-discovery and custom [[test]] target name mapping.
    let (auto_own, auto_cmd) = build_target_for_path(&eng, "ws", "crates/alpha/tests/alpha_math_it.rs");
    let ao = auto_own.expect("auto integration target ownership");
    assert_eq!(ao.target_kind, "test");
    assert_eq!(ao.target_name.as_deref(), Some("alpha_math_it"));
    assert_eq!(auto_cmd, "cargo test -p alpha-pkg --test alpha_math_it");

    let (custom_own, custom_cmd) = build_target_for_path(&eng, "ws", "crates/alpha/tests/special_case.rs");
    let co = custom_own.expect("explicit [[test]] ownership");
    assert_eq!(co.target_name.as_deref(), Some("custom_suite"));
    assert_eq!(custom_cmd, "cargo test -p alpha-pkg --test custom_suite");

    // Unit module in src/bin ownership (bin target) vs lib ownership.
    let (bin_own, bin_cmd) = build_target_for_path(&eng, "ws", "crates/alpha/src/lib.rs");
    assert!(bin_own.is_some() && bin_cmd.contains("--lib"));

    // Explicit changed Cargo.toml manifest drives package mapping in coverage.
    let manifest_rep = affected_tests(
        &eng,
        &AffectedTestsRequest::for_changed_files("ws", vec!["crates/alpha/Cargo.toml".into()]),
        &AffectedTestsOptions::default(),
    );
    assert!(manifest_rep.change_coverage.iter().any(|c| c.path == "crates/alpha/Cargo.toml" && c.package.as_deref() == Some("alpha-pkg")));
    assert!(!manifest_rep.tests.is_empty(), "manifest change should yield package tests");
    for t in &manifest_rep.tests {
        assert!(t.command.contains("cargo test"), "cargo package fallback command: {}", t.command);
    }
}

#[test]
fn deletes_via_ingest_reindex_and_legacy_shards_fallback() {
    // Part 1: real indexio-ingest pipeline, delete file, reindex tombstones it.
    let tmp = tempfile::tempdir().unwrap();
    let work = tmp.path().join("work");
    let data = tmp.path().join("data");
    std::fs::create_dir_all(work.join("pkg")).unwrap();
    std::fs::create_dir_all(work.join("tests")).unwrap();
    std::fs::write(work.join("pyproject.toml"), "[project]\nname = \"demo-py\"\nversion = \"0.1.0\"\n").unwrap();
    std::fs::write(work.join("pkg/mod.py"), "def doomed(x):\n    return x + 1\n").unwrap();
    std::fs::write(
        work.join("tests/test_doomed.py"),
        "from pkg.mod import doomed\n\ndef test_doomed():\n    assert doomed(1) == 2\n",
    )
    .unwrap();

    let cas = Cas::open(&data.join("cas")).unwrap();
    index_dir(&work, "ingrepo", &data, &cas).unwrap();
    let pre_eng = Engine::open(&data).unwrap();
    let diff = "--- a/pkg/mod.py\n+++ /dev/null\n@@ -1,2 +0,0 @@\n-def doomed(x):\n-    return x + 1\n";

    // Before reindex, index still has pre-change outline; deleted flag recorded.
    let pre_rep = affected_tests(
        &pre_eng,
        &AffectedTestsRequest::for_diff("ingrepo", diff),
        &AffectedTestsOptions { include_package_fallback: false, ..Default::default() },
    );
    assert!(pre_rep.change_coverage.iter().any(|c| c.deleted));
    assert!(pre_rep.tests.iter().any(|t| t.path == "tests/test_doomed.py"), "pre-delete tests: {:#?}", pre_rep.tests);

    // Delete on disk and reindex delta -> tombstone, file gone from live view.
    std::fs::remove_file(work.join("pkg/mod.py")).unwrap();
    let report = reindex_repo("ingrepo", &data, &cas).unwrap();
    assert_eq!(report.docs_deleted, 1, "{report:?}");
    let post_eng = Engine::open(&data).unwrap();
    assert!(post_eng.file_version("ingrepo", "pkg/mod.py").is_none(), "deleted file must be tombstoned");

    let post_rep = affected_tests(
        &post_eng,
        &AffectedTestsRequest::for_diff("ingrepo", diff),
        &AffectedTestsOptions::default(),
    );
    assert!(post_eng.file_version("ingrepo", "tests/test_doomed.py").is_some());
    assert!(
        post_rep.tests.iter().any(|t| t.path == "tests/test_doomed.py"),
        "deleted-symbol legacy fallback must still find calling test: {post_rep:#?}"
    );
    assert!(post_rep.coverage.fallback_used, "{post_rep:#?}");
    assert!(
        post_rep.coverage.fallback_reasons.iter().any(|r| r.contains("legacy") || r.contains("package")),
        "fallback reasons: {:?}",
        post_rep.coverage.fallback_reasons
    );

    // Part 2: legacy shard docs without FileGraph sections.
    let legacy_files = vec![
        FFile::legacy("leg", "src/lib.rs", Lang::Rust, "pub fn legacy_fn() -> u32 {\n    3\n}\n"),
        FFile::legacy(
            "leg",
            "src/tests.rs",
            Lang::Rust,
            "use crate::legacy_fn;\n#[test]\nfn test_legacy_fn() -> bool {\n    legacy_fn() == 3\n}\n",
        ),
    ];
    let (_d, leg_eng) = engine_for(&legacy_files);
    let ctx = context_for_symbol(&leg_eng, &GraphSelector::by_symbol("legacy_fn"), &ContextOptions::default());
    assert!(ctx.resolved, "legacy outline symbol must resolve: {ctx:#?}");
    assert!(!ctx.provenance.graph_backed && ctx.provenance.fallback_used);
    assert!(!ctx.signature.is_empty());

    let lrep = affected_tests(
        &leg_eng,
        &AffectedTestsRequest::for_targets(vec![GraphSelector::by_symbol("legacy_fn")]),
        &AffectedTestsOptions::default(),
    );
    assert_eq!(lrep.coverage.legacy_roots, 1, "{lrep:#?}");
    assert!(lrep.coverage.fallback_used);
    assert!(!lrep.tests.is_empty(), "legacy fallback affected tests expected: {lrep:#?}");
}

#[test]
fn acl_and_overlay_views_are_preserved() {
    let base_files = vec![
        FFile::graph("pubrepo", "src/a.rs", Lang::Rust, "pub fn open_target() -> u32 {\n    1\n}\n"),
        FFile::graph(
            "pubrepo",
            "tests/pub_test.rs",
            Lang::Rust,
            "use pubrepo::open_target;\n#[test]\nfn test_old_pub() {\n    open_target();\n}\n",
        ),
        FFile::graph("privrepo", "src/secret.rs", Lang::Rust, "pub fn secret_fn() -> u32 { 42 }\npub fn also_private() { secret_fn(); }\n"),
        FFile::graph(
            "privrepo",
            "tests/secret_test.rs",
            Lang::Rust,
            "#[test]\nfn test_secret() {\n    secret_fn();\n}\n",
        ),
    ];
    let tmp = tempfile::tempdir().unwrap();
    let base_data = tmp.path().join("base");
    write_shard_dir(&base_data.join("shards"), &base_files);

    // ACL view allowing only pubrepo; additionally hide tests/pub_test.rs.
    let mut hidden = HashSet::new();
    hidden.insert(("pubrepo".to_string(), "tests/pub_test.rs".to_string()));
    let view = Visibility {
        hidden,
        allow: Some(Arc::new(|repo: &str| repo == "pubrepo")),
    };
    let acl_eng = Engine::open_layered(&base_data, &[], view).unwrap();

    let leak = context_for_symbol(&acl_eng, &GraphSelector::by_symbol("secret_fn"), &ContextOptions { scope: "all".into(), ..Default::default() });
    assert_eq!(leak.status, ContextStatus::Unresolved, "ACL-hidden repo symbol leaked: {leak:#?}");
    assert!(leak.candidates.is_empty());

    let pub_ctx = context_for_symbol(
        &acl_eng,
        &GraphSelector::by_symbol("open_target"),
        &ContextOptions { scope: "all".into(), ..Default::default() },
    );
    assert!(pub_ctx.resolved);
    assert!(pub_ctx.callers.iter().all(|c| c.repo == "pubrepo"));
    assert!(pub_ctx.related_tests.iter().all(|t| t.path != "tests/pub_test.rs"));

    let arep = affected_tests(
        &acl_eng,
        &AffectedTestsRequest::for_targets(vec![GraphSelector::by_symbol("secret_fn")]),
        &AffectedTestsOptions { scope: "all".into(), ..Default::default() },
    );
    assert!(arep.tests.iter().all(|t| t.repo == "pubrepo"), "ACL leak in affected tests: {:#?}", arep.tests);

    // Overlay shadows src/a.rs with new implementation and hides pub_test.rs.
    let upper_dir = tmp.path().join("upper");
    write_shard_dir(
        &upper_dir,
        &[FFile::graph("pubrepo", "src/a.rs", Lang::Rust, "pub fn open_target() -> u32 {\n    777\n}\n")],
    );
    let base_eng = Engine::open(&base_data).unwrap();
    let overlay_eng = Engine::open_over(&base_eng, &[upper_dir], Visibility::default()).unwrap();
    let octx = context_for_symbol(
        &overlay_eng,
        &GraphSelector::by_symbol("open_target").in_repo("pubrepo"),
        &ContextOptions::default(),
    );
    assert!(octx.resolved);
    assert!(octx.source.as_ref().unwrap().text.contains("777"), "overlay shadow ignored: {octx:#?}");
}

#[test]
fn affected_tests_macro_wrapped_calls_report_content_fallback() {
    let files = vec![
        FFile::graph("m", "src/lib.rs", Lang::Rust, "pub fn val(x: u32) -> u32 {\n    x + 10\n}\n"),
        FFile::graph(
            "m",
            "src/macro_tests.rs",
            Lang::Rust,
            "#[test]\nfn test_only_in_macro() {\n    assert_eq!(crate::val(5), 15);\n}\n",
        ),
        FFile::graph(
            "m",
            "src/top.test.ts",
            Lang::TsJs,
            "import { val } from './lib';\ntest(\"val works\", () => {\n  expect(val(1)).toBe(11);\n});\n",
        ),
    ];
    // Put a TS symbol named val in a matching module path for cross-language check only on Rust.
    let mut files = files;
    files.pop();
    files.push(FFile::graph("m", "ts/math.ts", Lang::TsJs, "export function tripleVal(n: number) { return n * 3; }\n"));
    files.push(FFile::graph(
        "m",
        "ts/top.test.ts",
        Lang::TsJs,
        "import { tripleVal } from \"./math\";\ntest(\"tripleVal top\", () => {\n  return tripleVal(2);\n});\n",
    ));
    let (_d, eng) = engine_for(&files);

    let rep = affected_tests(
        &eng,
        &AffectedTestsRequest::for_targets(vec![GraphSelector::by_symbol("val")]),
        &AffectedTestsOptions { include_package_fallback: false, ..Default::default() },
    );
    let macro_test = rep.tests.iter().find(|t| t.name == "test_only_in_macro");
    assert!(macro_test.is_some(), "macro-only Rust test missing: {:#?}", rep.tests);
    let mt = macro_test.unwrap();
    assert_eq!(mt.match_kind, indexio_agent::TestMatchKind::PathConvention);
    assert!(mt.reasons.iter().any(|r| r == "test_content_reference"));
    assert!(mt.reasons.iter().all(|r| r != "reverse_graph_test"));
    assert!(rep.coverage.fallback_used && rep.coverage.fallback_reasons.iter().any(|r| r == "test_path_content_search"));
    assert!(!mt.witness_paths.is_empty());

    let strict = affected_tests(
        &eng,
        &AffectedTestsRequest::for_targets(vec![GraphSelector::by_symbol("val")]),
        &AffectedTestsOptions {
            include_package_fallback: false,
            include_test_content_fallback: false,
            ..Default::default()
        },
    );
    assert!(strict.tests.iter().all(|t| t.name != "test_only_in_macro"));
}

#[test]
fn affected_tests_respects_hard_walk_and_result_bounds() {
    let mut src = String::from("pub fn base_fn(v: u32) -> u32 { v }\n");
    for i in 0..20 {
        src.push_str(&format!("pub fn mid_{i}(v: u32) -> u32 {{ base_fn(v) }}\n"));
    }
    let mut test_src = String::new();
    for i in 0..20 {
        test_src.push_str(&format!("#[test]\nfn test_caller_{i}() {{\n    let v = crate::base_mod::mid_{i}(1);\n    assert_eq!(v, 1);\n}}\n"));
    }
    let files = vec![
        FFile::graph("b", "src/base_mod.rs", Lang::Rust, &src),
        FFile::graph("b", "src/lib.rs", Lang::Rust, "pub mod base_mod;\npub mod test_mod;\n"),
        FFile::graph("b", "tests/bounds_it.rs", Lang::Rust, &test_src.replace("crate::base_mod", "b::base_mod")),
    ];
    let (_d, eng) = engine_for(&files);
    let opts = AffectedTestsOptions {
        depth: 2,
        max_targets: 1,
        max_nodes: 8,
        max_edges: 12,
        max_fanout: 5,
        max_tests: 3,
        max_witnesses_per_test: 1,
        max_hops_per_witness: 1,
        max_legacy_sites: 10,
        include_package_fallback: false,
        ..Default::default()
    };
    let rep = affected_tests(&eng, &AffectedTestsRequest::for_targets(vec![GraphSelector::by_symbol("base_fn")]), &opts);
    assert!(rep.tests.len() <= 3, "max_tests violated: {}", rep.tests.len());
    assert!(rep.traversal.nodes_processed <= 8, "nodes {} > 8", rep.traversal.nodes_processed);
    assert!(rep.traversal.edges_processed <= 12, "edges {} > 12", rep.traversal.edges_processed);
    for t in &rep.tests {
        assert!(t.witnesses.len() <= 1);
        for w in &t.witnesses {
            assert!(w.hops.len() <= 1);
        }
    }
}

#[test]
fn deterministic_output_across_calls_and_engine_reopen() {
    let files = vec![
        FFile::graph("d", "Cargo.toml", Lang::Text, "[package]\nname = \"d\"\nversion = \"0.1.0\"\n"),
        FFile::graph("d", "src/lib.rs", Lang::Rust, "pub fn target_fn(v: u32) -> u32 { helper(v) }\nfn helper(v: u32) -> u32 { v + 1 }\n"),
        FFile::graph("d", "src/lib_tests.rs", Lang::Rust, "#[test]\nfn test_target_fn() {\n    crate::target_fn(1);\n}\n"),
        FFile::graph("d", "src/other.rs", Lang::Rust, "pub fn call_target() -> u32 { crate::target_fn(2) }\n"),
    ];
    let dir = tempfile::tempdir().unwrap();
    write_shard_dir(&dir.path().join("shards"), &files);
    let e1 = Engine::open(dir.path()).unwrap();
    let e2 = Engine::open(dir.path()).unwrap();

    let c1 = context_for_symbol(&e1, &GraphSelector::by_symbol("target_fn"), &ContextOptions::default());
    let c2 = context_for_symbol(&e1, &GraphSelector::by_symbol("target_fn"), &ContextOptions::default());
    let c3 = context_for_symbol(&e2, &GraphSelector::by_symbol("target_fn"), &ContextOptions::default());
    assert_eq!(serde_json::to_string(&c1).unwrap(), serde_json::to_string(&c2).unwrap());
    assert_eq!(serde_json::to_string(&c1).unwrap(), serde_json::to_string(&c3).unwrap());

    let req = AffectedTestsRequest::for_diff(
        "d",
        "--- a/src/lib.rs\n+++ b/src/lib.rs\n@@ -1 +1 @@\n-pub fn target_fn(v: u32) -> u32 { helper(v) }\n+pub fn target_fn(v: u32) -> u32 { helper(v) + 0 }\n",
    );
    let a1 = affected_tests(&e1, &req, &AffectedTestsOptions::default());
    let a2 = affected_tests(&e1, &req, &AffectedTestsOptions::default());
    let a3 = affected_tests(&e2, &req, &AffectedTestsOptions::default());
    assert_eq!(serde_json::to_string(&a1).unwrap(), serde_json::to_string(&a2).unwrap());
    assert_eq!(serde_json::to_string(&a1).unwrap(), serde_json::to_string(&a3).unwrap());
    assert!(a1.roots.iter().any(|r| r.name == "target_fn"), "diff root mapping: {:#?}", a1.roots);
}
