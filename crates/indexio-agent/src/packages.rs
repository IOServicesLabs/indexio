use std::collections::{BTreeMap, BTreeSet};

use indexio_query::Engine;
use indexio_types::{Lang, NODE_FLAG_TEST};

use crate::util::{
    code_stem, file_name, glob_match_segments, is_test_path, is_test_symbol_name, normalize_path,
    parent_dir, path_under, repo_name, simple_ident_token,
};

const MAX_MANIFEST_BYTES: u32 = 1024 * 1024;
const MAX_TRACKED_PATHS: usize = 200_000;
const MAX_FALLBACK_FILES_SCAN: usize = 600;

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct BuildTargetOwnership {
    pub package_manager: String,
    pub package: String,
    pub manifest: String,
    pub package_root: String,
    pub target_kind: String,
    pub target_name: Option<String>,
    pub command: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TargetKind {
    Lib,
    Bin,
    Test,
}

#[derive(Clone, Debug)]
struct TargetSpec {
    name: String,
    kind: TargetKind,
    path: String,
    dir: Option<String>,
    test_enabled: bool,
}

#[derive(Clone, Debug)]
struct CargoPackage {
    repo: String,
    name: String,
    root: String,
    manifest_path: String,
    autotests: bool,
    lib: Option<TargetSpec>,
    bins: Vec<TargetSpec>,
    tests: Vec<TargetSpec>,
    deps: BTreeSet<String>,
}


#[derive(Clone, Debug)]
struct NonRustPackage {
    repo: String,
    manager: &'static str,
    name: String,
    root: String,
    manifest_path: String,
}

#[derive(Clone, Debug, Default)]
struct RawManifest {
    root: String,
    name: Option<String>,
    is_package: bool,
    has_workspace: bool,
    autotests: bool,
    members: Vec<String>,
    lib: Option<(Option<String>, Option<String>, bool)>,
    bins: Vec<(Option<String>, Option<String>, bool)>,
    tests: Vec<(Option<String>, Option<String>)>,
    deps: BTreeSet<String>,
}

pub(crate) struct FallbackCandidate {
    pub path: String,
    pub name: String,
    pub start_line: u32,
    pub kind: String,
    pub symbol_id: Option<String>,
    pub reference: Option<String>,
    pub is_symbol_test: bool,
    pub matched_stem: bool,
}

pub(crate) struct PackageIndex {
    cargo: Vec<CargoPackage>,
    non_rust: Vec<NonRustPackage>,
    paths_by_repo: BTreeMap<String, BTreeSet<String>>,
    workspaces: Vec<(String, Vec<String>)>,
}

impl PackageIndex {
    pub fn build(engine: &Engine, repos: &BTreeSet<String>) -> Self {
        let mut manifests: Vec<(String, String, u32)> = Vec::new();
        let mut paths_by_repo: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
        for (si, _docid, dm) in engine.shard_set().visible_iter() {
            let repo = repo_name(engine.shard_set(), si, dm);
            if !repos.contains(&repo) {
                continue;
            }
            let norm = normalize_path(&dm.path);
            if matches!(file_name(&norm), "Cargo.toml" | "package.json" | "pyproject.toml") {
                manifests.push((repo.clone(), norm.clone(), dm.raw_len));
            }
            let set_paths = paths_by_repo.entry(repo).or_default();
            if set_paths.len() < MAX_TRACKED_PATHS {
                set_paths.insert(norm);
            }
        }
        manifests.sort();
        manifests.dedup();

        let mut raw_by_repo: BTreeMap<String, Vec<RawManifest>> = BTreeMap::new();
        let mut workspace_members: Vec<(String, Vec<String>)> = Vec::new();
        let mut non_rust: Vec<NonRustPackage> = Vec::new();

        for (repo, path, raw_len) in &manifests {
            if *raw_len > MAX_MANIFEST_BYTES {
                continue;
            }
            let Some(bytes) = engine.file_content(repo, path) else { continue };
            let root = parent_dir(path).to_string();
            match file_name(path) {
                "Cargo.toml" => {
                    if let Ok(text) = std::str::from_utf8(&bytes) {
                        let m = parse_cargo_manifest(&root, text);
                        if m.has_workspace && !m.members.is_empty() {
                            workspace_members.push((root.clone(), m.members.clone()));
                        }
                        if m.is_package {
                            raw_by_repo.entry(repo.clone()).or_default().push(m);
                        }
                    }
                }
                "package.json" => {
                    if let Ok(v) = serde_json::from_slice::<serde_json::Value>(&bytes) {
                        if let Some(name) = v.get("name").and_then(|n| n.as_str()) {
                            non_rust.push(NonRustPackage {
                                repo: repo.clone(),
                                manager: "npm",
                                name: name.to_string(),
                                root: root.clone(),
                                manifest_path: path.clone(),
                            });
                        }
                    }
                }
                "pyproject.toml" => {
                    if let Ok(text) = std::str::from_utf8(&bytes) {
                        if let Some(name) = parse_pyproject_name(text) {
                            non_rust.push(NonRustPackage {
                                repo: repo.clone(),
                                manager: "python",
                                name,
                                root: root.clone(),
                                manifest_path: path.clone(),
                            });
                        }
                    }
                }
                _ => {}
            }
        }
        non_rust.sort_by(|a, b| {
            (&a.repo, &a.root, &a.manifest_path).cmp(&(&b.repo, &b.root, &b.manifest_path))
        });

        let mut cargo = Vec::new();
        for (repo, mut raws) in raw_by_repo {
            raws.sort_by(|a, b| a.root.cmp(&b.root));
            raws.dedup_by(|a, b| a.root == b.root);
            let empty_paths = BTreeSet::new();
            let repo_paths = paths_by_repo.get(&repo).unwrap_or(&empty_paths);
            for raw in raws {
                let Some(pkg_name) = raw.name.clone() else { continue };
                let (lib, mut bins, mut tests) = expand_targets(repo_paths, &raw, &pkg_name);
                if raw.autotests {
                    add_auto_test_targets(repo_paths, &raw.root, &mut tests);
                }
                sort_dedup_targets(&mut bins);
                sort_dedup_targets(&mut tests);
                let manifest_path = if raw.root.is_empty() {
                    "Cargo.toml".to_string()
                } else {
                    format!("{}/Cargo.toml", raw.root)
                };
                cargo.push(CargoPackage {
                    repo: repo.clone(),
                    name: pkg_name,
                    root: raw.root,
                    manifest_path,
                    autotests: raw.autotests,
                    lib,
                    bins,
                    tests,
                    deps: raw.deps,
                });
            }
        }
        cargo.sort_by(|a, b| (&a.repo, &a.root, &a.name).cmp(&(&b.repo, &b.root, &b.name)));
        non_rust.dedup_by(|a, b| a.repo == b.repo && a.root == b.root && a.manager == b.manager);

        Self {
            cargo,
            non_rust,
            paths_by_repo,
            workspaces: workspace_members,
        }
    }

    pub fn same_workspace(&self, _repo: &str, root_a: &str, root_b: &str) -> bool {
        if root_a == root_b {
            return true;
        }
        self.workspaces.iter().any(|(ws, members)| {
            let inside = |root: &str| -> bool {
                let rel = if ws.is_empty() {
                    root.to_string()
                } else if let Some(r) = root.strip_prefix(&format!("{ws}/")) {
                    r.to_string()
                } else {
                    return false;
                };
                !rel.is_empty() && {
                    let segs: Vec<&str> = rel.split('/').collect();
                    members.iter().any(|m| {
                        let pat: Vec<&str> = m.trim_matches('/').split('/').collect();
                        glob_match_segments(&pat, &segs)
                    })
                }
            };
            inside(root_a) && inside(root_b) || (ws == root_a && inside(root_b)) || (ws == root_b && inside(root_a))
        })
    }

    fn cargo_pkg_for_path(&self, repo: &str, path: &str) -> Option<&CargoPackage> {
        self.cargo
            .iter()
            .filter(|p| p.repo == repo && path_under(&p.root, path))
            .max_by(|a, b| a.root.len().cmp(&b.root.len()).then_with(|| b.root.cmp(&a.root)))
    }

    fn non_rust_for_path(&self, repo: &str, path: &str, manager: &str) -> Option<&NonRustPackage> {
        self.non_rust
            .iter()
            .filter(|p| p.repo == repo && p.manager == manager && path_under(&p.root, path))
            .max_by(|a, b| a.root.len().cmp(&b.root.len()).then_with(|| b.root.cmp(&a.root)))
    }

    pub fn package_of_path(&self, repo: &str, path: &str) -> Option<String> {
        if Lang::from_path(path) == Lang::Rust || path.ends_with("Cargo.toml") {
            if let Some(p) = self.cargo_pkg_for_path(repo, path) {
                return Some(p.name.clone());
            }
        }
        let lang = Lang::from_path(path);
        if matches!(lang, Lang::TsJs) {
            if let Some(p) = self.non_rust_for_path(repo, path, "npm") {
                return Some(p.name.clone());
            }
        }
        if lang == Lang::Python || path.ends_with("pyproject.toml") {
            if let Some(p) = self.non_rust_for_path(repo, path, "python") {
                return Some(p.name.clone());
            }
        }
        None
    }

    pub fn package_depends_on(&self, repo: &str, dependent_root: &str, dependency_pkg: &str) -> bool {
        self.cargo
            .iter()
            .find(|p| p.repo == repo && p.root == dependent_root)
            .is_some_and(|p| p.deps.contains(dependency_pkg))
    }

    pub fn package_root_of(&self, repo: &str, path: &str) -> Option<String> {
        self.cargo_pkg_for_path(repo, path).map(|p| p.root.clone())
    }

    pub fn packages_in_dir(&self, repo: &str, dir: &str) -> Vec<(String, String)> {
        let mut v: Vec<(String, String)> = self
            .cargo
            .iter()
            .filter(|p| p.repo == repo && path_under(dir, &p.root))
            .map(|p| (p.root.clone(), p.name.clone()))
            .collect();
        v.sort();
        v.dedup();
        v
    }

    /// Ownership of the build target that owns `path` (source file or test file),
    /// plus the command that runs tests for that target.
    pub fn ownership_for(&self, repo: &str, path: &str, test_name: Option<&str>) -> (Option<BuildTargetOwnership>, String) {
        let norm;
        let path = if path.contains('\\') {
            norm = path.replace('\\', "/");
            norm.as_str()
        } else {
            path
        };
        let lang = Lang::from_path(path);
        if lang == Lang::Rust || path.ends_with("Cargo.toml") {
            if let Some(pkg) = self.cargo_pkg_for_path(repo, path) {
                if let Some((own, cmd)) = self.cargo_target_for_path(pkg, path, test_name) {
                    return (Some(own), cmd);
                }
                let mut cmd = format!("cargo test -p {}", pkg.name);
                append_filter(&mut cmd, test_name);
                let own = BuildTargetOwnership {
                    package_manager: "cargo".into(),
                    package: pkg.name.clone(),
                    manifest: pkg.manifest_path.clone(),
                    package_root: pkg.root.clone(),
                    target_kind: "package".into(),
                    target_name: None,
                    command: cmd.clone(),
                };
                return (Some(own), cmd);
            }
        }

        if lang == Lang::Python {
            let mut cmd = format!("pytest {}", shell_safe_path(path));
            if let Some(tn) = test_name.filter(|s| simple_ident_token(s) && !s.contains("::")) {
                cmd.push_str(&format!("::{tn}"));
            }
            let own = self.non_rust_for_path(repo, path, "python").map(|p| BuildTargetOwnership {
                package_manager: "python".into(),
                package: p.name.clone(),
                manifest: p.manifest_path.clone(),
                package_root: p.root.clone(),
                target_kind: "file".into(),
                target_name: None,
                command: cmd.clone(),
            });
            return (own, cmd);
        }

        if matches!(lang, Lang::TsJs) {
            let cmd = format!("npm test -- {}", shell_safe_path(path));
            let own = self.non_rust_for_path(repo, path, "npm").map(|p| BuildTargetOwnership {
                package_manager: "npm".into(),
                package: p.name.clone(),
                manifest: p.manifest_path.clone(),
                package_root: p.root.clone(),
                target_kind: "file".into(),
                target_name: None,
                command: cmd.clone(),
            });
            return (own, cmd);
        }

        if lang == Lang::Rust {
            let base = code_stem(path);
            let cmd = format!("cargo test --test {}", base);
            return (None, cmd);
        }

        (None, String::new())
    }

    fn cargo_target_for_path(
        &self,
        pkg: &CargoPackage,
        path: &str,
        test_name: Option<&str>,
    ) -> Option<(BuildTargetOwnership, String)> {
        let rel_under_pkg = if pkg.root.is_empty() {
            path.to_string()
        } else {
            path.strip_prefix(&format!("{}/", pkg.root))?.to_string()
        };

        let mut chosen: Option<&TargetSpec> = None;
        for t in &pkg.tests {
            if t.path == path || t.dir.as_ref().is_some_and(|d| path_under(d, path)) {
                chosen = Some(t);
                break;
            }
        }
        if chosen.is_none() && rel_under_pkg.starts_with("tests/") {
            let after = &rel_under_pkg[6..];
            let first_seg = after.split('/').next().unwrap_or(after);
            let stem = code_stem(first_seg);
            chosen = pkg.tests.iter().find(|t| t.name == stem || t.name == first_seg);
        }

        if chosen.is_none() {
            for t in &pkg.bins {
                if t.path == path
                    || t.dir.as_ref().is_some_and(|d| path_under(d, path))
                    || t.name != pkg.name
                        && (rel_under_pkg == format!("src/bin/{}.rs", t.name)
                            || rel_under_pkg.starts_with(&format!("src/bin/{}/", t.name)))
                {
                    chosen = Some(t);
                    break;
                }
            }
        }
        if chosen.is_none() {
            if let Some(lib) = &pkg.lib {
                if path == lib.path || path_under(&lib_dir(&lib.path), path) || rel_under_pkg.starts_with("src/") {
                    chosen = Some(lib);
                }
            }
        }

        if let Some(t) = chosen {
            let mut cmd = match t.kind {
                TargetKind::Test if pkg.autotests || t.test_enabled => {
                    format!("cargo test -p {} --test {}", pkg.name, t.name)
                }
                TargetKind::Test => format!("cargo test -p {}", pkg.name),
                TargetKind::Lib => format!("cargo test -p {} --lib", pkg.name),
                TargetKind::Bin => format!("cargo test -p {} --bin {}", pkg.name, t.name),
            };
            if matches!(t.kind, TargetKind::Test) && !t.test_enabled {
                cmd = format!("cargo test -p {}", pkg.name);
            }
            append_filter(&mut cmd, test_name);
            let kind_str = match t.kind {
                TargetKind::Test => "test",
                TargetKind::Lib => "lib",
                TargetKind::Bin => "bin",
            };
            let own = BuildTargetOwnership {
                package_manager: "cargo".into(),
                package: pkg.name.clone(),
                manifest: pkg.manifest_path.clone(),
                package_root: pkg.root.clone(),
                target_kind: kind_str.into(),
                target_name: Some(t.name.clone()),
                command: cmd.clone(),
            };
            return Some((own, cmd));
        }
        None
    }

    pub fn fallback_tests_in_package(
        &self,
        engine: &Engine,
        repo: &str,
        pkg_root: &str,
        changed_stems: &BTreeSet<String>,
        limit: usize,
    ) -> (Vec<FallbackCandidate>, bool) {
        if limit == 0 {
            return (Vec::new(), false);
        }
        let Some(pkg) = self.cargo.iter().find(|p| p.repo == repo && p.root == pkg_root) else {
            return self.fallback_non_rust_tests(engine, repo, pkg_root, changed_stems, limit);
        };
        let empty = BTreeSet::new();
        let all_paths = self.paths_by_repo.get(repo).unwrap_or(&empty);

        let mut test_files: Vec<&String> = all_paths
            .iter()
            .filter(|p| path_under(&pkg.root, p) && Lang::from_path(p) == Lang::Rust && is_test_path(p))
            .collect();
        let stem_match = |p: &str| -> bool {
            changed_stems.is_empty()
                || changed_stems.contains(code_stem(p))
                || changed_stems.iter().any(|s| !s.is_empty() && file_name(p).contains(s))
        };
        test_files.sort_by_key(|p| (!stem_match(p), (*p).clone()));

        let mut out: Vec<FallbackCandidate> = Vec::new();
        let mut truncated = false;
        let mut integration_files: Vec<FallbackCandidate> = Vec::new();
        for p in test_files.into_iter().take(MAX_FALLBACK_FILES_SCAN) {
            if is_test_path(p) && p.ends_with(".rs") && !parent_dir(p).ends_with("src") {
                if let Some((own, _)) = self.cargo_target_for_path(pkg, p, None) {
                    let stem = own.target_name.clone().unwrap_or_else(|| code_stem(p).to_string());
                    integration_files.push(FallbackCandidate {
                        path: p.clone(),
                        name: stem,
                        start_line: 1,
                        kind: "module".into(),
                        symbol_id: None,
                        reference: Some(format!("{repo}:{p}")),
                        is_symbol_test: false,
                        matched_stem: stem_match(p),
                    });
                }
            }
        }
        integration_files.sort_by_key(|c| (!c.matched_stem, c.path.clone()));
        for c in integration_files {
            if out.len() >= limit {
                truncated = true;
                break;
            }
            out.push(c);
        }

        if out.len() < limit {
            // Unit tests in src files (including #[cfg(test)] modules inside source files).
            let mut src_files: Vec<&String> = all_paths
                .iter()
                .filter(|p| {
                    path_under(&pkg.root, p)
                        && Lang::from_path(p) == Lang::Rust
                        && (p.strip_prefix(&format!("{}/", pkg.root)).unwrap_or(p)).starts_with("src/")
                })
                .collect();
            src_files.sort_by_key(|p| (!stem_match(p), (*p).clone()));
            let mut scanned = 0usize;
            for p in src_files {
                if out.len() >= limit || scanned >= MAX_FALLBACK_FILES_SCAN {
                    if out.len() >= limit {
                        truncated = true;
                    }
                    break;
                }
                scanned += 1;
                let mut nodes: Vec<(u32, String, String)> = Vec::new();
                if let Some((si, docid)) = engine.shard_set().locate(repo, p) {
                    if let Some(g) = engine.shard_set().file_graph(si, docid) {
                        for n in &g.nodes {
                            if n.flags & NODE_FLAG_TEST != 0 {
                                nodes.push((n.start_line, n.name.clone(), n.kind.name().to_string()));
                            }
                        }
                    } else if let Some(outline) = engine.outline(repo, p) {
                        for it in &outline {
                            if is_test_symbol_name(&it.name, Lang::Rust) {
                                nodes.push((it.start_line, it.name.clone(), it.kind.name().to_string()));
                            }
                        }
                    }
                }
                nodes.sort();
                for (line, name, kind) in nodes {
                    if out.len() >= limit {
                        truncated = true;
                        break;
                    }
                    let qname = format!("{repo}:{p}:{line}");
                    let resolved = engine.graph_resolve(
                        &indexio_query::GraphSelector::by_symbol(&name)
                            .in_repo(repo)
                            .at_path(p)
                            .at_line(line),
                        None,
                        2,
                    );
                    let (symbol_id, reference) = resolved
                        .symbol
                        .map(|s| (Some(s.id), Some(s.reference)))
                        .unwrap_or_else(|| (None, Some(qname)));
                    out.push(FallbackCandidate {
                        path: p.clone(),
                        name,
                        start_line: line,
                        kind,
                        symbol_id,
                        reference,
                        is_symbol_test: true,
                        matched_stem: stem_match(p),
                    });
                }
            }
        }
        (out, truncated)
    }

    fn fallback_non_rust_tests(
        &self,
        engine: &Engine,
        repo: &str,
        pkg_root: &str,
        changed_stems: &BTreeSet<String>,
        limit: usize,
    ) -> (Vec<FallbackCandidate>, bool) {
        let _ = engine;
        let empty = BTreeSet::new();
        let all_paths = self.paths_by_repo.get(repo).unwrap_or(&empty);
        let mut files: Vec<&String> = all_paths
            .iter()
            .filter(|p| path_under(pkg_root, p) && Lang::from_path(p).is_code() && is_test_path(p))
            .collect();
        let stem_match = |p: &str| {
            changed_stems.is_empty() || changed_stems.iter().any(|s| !s.is_empty() && p.contains(s))
        };
        files.sort_by_key(|p| (!stem_match(p), (*p).clone()));
        let mut out = Vec::new();
        for p in files {
            if out.len() >= limit {
                break;
            }
            out.push(FallbackCandidate {
                path: p.clone(),
                name: code_stem(p).to_string(),
                start_line: 1,
                kind: "module".into(),
                symbol_id: None,
                reference: Some(format!("{repo}:{p}")),
                is_symbol_test: false,
                matched_stem: stem_match(p),
            });
        }
        let truncated = all_paths.iter().filter(|p| path_under(pkg_root, p) && is_test_path(p)).count() > out.len();
        (out, truncated)
    }

}

fn append_filter(cmd: &mut String, test_name: Option<&str>) {
    if let Some(tn) = test_name.filter(|s| simple_ident_token(s)) {
        cmd.push(' ');
        cmd.push_str(tn);
    }
}

fn shell_safe_path(p: &str) -> String {
    if p.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '/' | '_' | '.' | '-' | ':')) {
        p.to_string()
    } else {
        format!("'{}'", p.replace('\'', "'\\''"))
    }
}

fn lib_dir(path: &str) -> String {
    parent_dir(path).to_string()
}

fn expand_targets(
    paths: &BTreeSet<String>,
    raw: &RawManifest,
    pkg_name: &str,
) -> (Option<TargetSpec>, Vec<TargetSpec>, Vec<TargetSpec>) {
    let join = |rel: &str| -> String {
        if raw.root.is_empty() {
            normalize_path(rel)
        } else {
            normalize_path(&format!("{}/{}", raw.root, rel))
        }
    };
    let lib = raw.lib.as_ref().map(|(n, p, test_on)| TargetSpec {
        name: n.clone().unwrap_or_else(|| pkg_name.replace('-', "_")),
        kind: TargetKind::Lib,
        path: join(p.as_deref().unwrap_or("src/lib.rs")),
        dir: None,
        test_enabled: *test_on,
    }).or_else(|| {
        let default_lib = join("src/lib.rs");
        paths.contains(&default_lib).then(|| TargetSpec {
            name: pkg_name.replace('-', "_"),
            kind: TargetKind::Lib,
            path: default_lib,
            dir: None,
            test_enabled: true,
        })
    });

    let mut bins: Vec<TargetSpec> = raw.bins.iter().map(|(n, p, t)| {
        let name = n.clone().unwrap_or_else(|| pkg_name.to_string());
        let default_rel = if name == pkg_name { "src/main.rs".to_string() } else { format!("src/bin/{name}.rs") };
        let path = join(p.as_deref().unwrap_or(&default_rel));
        let dir = if path.ends_with("/main.rs") && !path.ends_with("src/main.rs") {
            Some(parent_dir(&path).to_string())
        } else {
            None
        };
        TargetSpec { name, kind: TargetKind::Bin, path, dir, test_enabled: *t }
    }).collect();

    let main_rs = join("src/main.rs");
    if paths.contains(&main_rs) && !bins.iter().any(|b| b.path == main_rs) {
        bins.push(TargetSpec {
            name: pkg_name.to_string(),
            kind: TargetKind::Bin,
            path: main_rs,
            dir: None,
            test_enabled: true,
        });
    }
    let bin_dir = join("src/bin");
    for p in paths {
        if let Some(rel) = p.strip_prefix(&format!("{bin_dir}/")) {
            let (name, is_bin_root) = if let Some(stem) = rel.strip_suffix(".rs").filter(|s| !s.contains('/')) {
                (stem.to_string(), true)
            } else if let Some(stem) = rel.strip_suffix("/main.rs").filter(|s| !s.contains('/')) {
                (stem.to_string(), true)
            } else {
                (String::new(), false)
            };
            if is_bin_root && !bins.iter().any(|b| b.name == name) {
                let dir = if p.ends_with("/main.rs") { Some(parent_dir(p).to_string()) } else { None };
                bins.push(TargetSpec {
                    name,
                    kind: TargetKind::Bin,
                    path: p.clone(),
                    dir,
                    test_enabled: true,
                });
            }
        }
    }

    let tests: Vec<TargetSpec> = raw.tests.iter().map(|(n, p)| {
        let name = n.clone().unwrap_or_else(|| "test".to_string());
        let default_rel = format!("tests/{name}.rs");
        let path = join(p.as_deref().unwrap_or(&default_rel));
        TargetSpec { name, kind: TargetKind::Test, path, dir: None, test_enabled: true }
    }).collect();

    (lib, bins, tests)
}

fn add_auto_test_targets(paths: &BTreeSet<String>, pkg_root: &str, tests: &mut Vec<TargetSpec>) {
    let tests_prefix = if pkg_root.is_empty() {
        "tests/".to_string()
    } else {
        format!("{pkg_root}/tests/")
    };
    for p in paths {
        let Some(rel) = p.strip_prefix(&tests_prefix) else { continue };
        if !p.ends_with(".rs") {
            continue;
        }
        if !rel.contains('/') {
            let name = code_stem(rel).to_string();
            if !tests.iter().any(|t| t.path.as_str() == p.as_str()) {
                tests.push(TargetSpec {
                    name,
                    kind: TargetKind::Test,
                    path: p.clone(),
                    dir: None,
                    test_enabled: true,
                });
            }
        } else if let Some(name) = rel.strip_suffix("/main.rs").filter(|s| !s.contains('/')) {
            if !tests.iter().any(|t| t.name == name) {
                tests.push(TargetSpec {
                    name: name.to_string(),
                    kind: TargetKind::Test,
                    path: p.clone(),
                    dir: Some(parent_dir(p).to_string()),
                    test_enabled: true,
                });
            }
        }
    }
}

fn sort_dedup_targets(v: &mut Vec<TargetSpec>) {
    v.sort_by(|a, b| a.path.cmp(&b.path).then(a.name.cmp(&b.name)));
    v.dedup_by(|a, b| a.path == b.path || a.name == b.name);
}

fn parse_pyproject_name(text: &str) -> Option<String> {
    let mut section = String::new();
    for line in logical_toml_lines(text) {
        let t = line.trim();
        if t.starts_with('[') && t.ends_with(']') {
            section = t.trim_matches(['[', ']']).trim().to_string();
            continue;
        }
        let Some((k, v)) = split_kv(&line) else { continue };
        if k == "name" && (section == "project" || section == "tool.poetry") {
            return parse_string_value(&v);
        }
    }
    None
}

fn parse_cargo_manifest(root: &str, text: &str) -> RawManifest {
    let mut m = RawManifest {
        root: root.to_string(),
        autotests: true,
        lib: None,
        ..RawManifest::default()
    };
    let mut section = String::new();
    let mut cur_bin: Option<(Option<String>, Option<String>, bool)> = None;
    let mut cur_test: Option<(Option<String>, Option<String>)> = None;

    for line in logical_toml_lines(text) {
        let t = line.trim();
        if t.starts_with('[') && t.ends_with(']') {
            if let Some(b) = cur_bin.take() {
                m.bins.push(b);
            }
            if let Some(tt) = cur_test.take() {
                m.tests.push(tt);
            }
            if t.starts_with("[[") {
                section = t.trim_matches(['[', ']']).trim().to_string();
                if section == "bin" {
                    cur_bin = Some((None, None, true));
                } else if section == "test" {
                    cur_test = Some((None, None));
                }
            } else {
                section = t.trim_matches(['[', ']']).trim().to_string();
                if section == "package" {
                    m.is_package = true;
                } else if section == "workspace" {
                    m.has_workspace = true;
                }
            }
            continue;
        }
        let Some((key, val)) = split_kv(&line) else { continue };
        match section.as_str() {
            "package" => match key.as_str() {
                "name" => m.name = parse_string_value(&val),
                "autotests" => m.autotests = val.trim() != "false",
                _ => {}
            },
            "workspace" => {
                if key == "members" {
                    m.has_workspace = true;
                    m.members = parse_string_array(&val);
                }
            }
            "lib" => {
                if m.lib.is_none() {
                    m.lib = Some((None, None, true));
                }
                if let Some((n, p, test_on)) = m.lib.as_mut() {
                    match key.as_str() {
                        "name" => *n = parse_string_value(&val),
                        "path" => *p = parse_string_value(&val),
                        "test" => *test_on = val.trim() != "false",
                        _ => {}
                    }
                }
            }
            "bin" => {
                if let Some((n, p, test_on)) = cur_bin.as_mut() {
                    match key.as_str() {
                        "name" => *n = parse_string_value(&val),
                        "path" => *p = parse_string_value(&val),
                        "test" => *test_on = val.trim() != "false",
                        _ => {}
                    }
                }
            }
            "test" => {
                if let Some((n, p)) = cur_test.as_mut() {
                    match key.as_str() {
                        "name" => *n = parse_string_value(&val),
                        "path" => *p = parse_string_value(&val),
                        _ => {}
                    }
                }
            }
            s if s == "dependencies"
                || s == "dev-dependencies"
                || s == "build-dependencies"
                || (s.starts_with("target.") && s.ends_with(".dependencies")) =>
            {
                let dep_key = key.split('.').next().unwrap_or(&key).to_string();
                m.deps.insert(dep_key);
            }
            _ => {}
        }
    }
    if let Some(b) = cur_bin.take() {
        m.bins.push(b);
    }
    if let Some(tt) = cur_test.take() {
        m.tests.push(tt);
    }
    m
}

fn logical_toml_lines(text: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let mut pending = String::new();
    let mut open_brackets = 0i32;
    for raw in text.lines() {
        let line = strip_toml_comment(raw);
        if line.trim().is_empty() && pending.is_empty() {
            continue;
        }
        if !pending.is_empty() {
            pending.push(' ');
        }
        pending.push_str(line.trim());
        open_brackets += bracket_delta(&line);
        if open_brackets <= 0 || pending.trim_start().starts_with('[') && !pending.contains('=') {
            if open_brackets < 0 {
                open_brackets = 0;
            }
            if open_brackets == 0 {
                out.push(std::mem::take(&mut pending));
            }
        }
    }
    if !pending.trim().is_empty() {
        out.push(pending);
    }
    out
}

fn strip_toml_comment(line: &str) -> String {
    let mut quote: Option<char> = None;
    let mut escaped = false;
    for (i, c) in line.char_indices() {
        if escaped {
            escaped = false;
            continue;
        }
        if c == '\\' && quote == Some('"') {
            escaped = true;
            continue;
        }
        match quote {
            Some(q) if c == q => quote = None,
            None => match c {
                '"' | '\'' => quote = Some(c),
                '#' => return line[..i].to_string(),
                _ => {}
            },
            _ => {}
        }
    }
    line.to_string()
}

fn bracket_delta(s: &str) -> i32 {
    let mut delta = 0i32;
    let mut quote: Option<char> = None;
    for c in s.chars() {
        match quote {
            Some(q) if c == q => quote = None,
            None => match c {
                '"' | '\'' => quote = Some(c),
                '[' => delta += 1,
                ']' => delta -= 1,
                _ => {}
            },
            _ => {}
        }
    }
    delta
}

fn split_kv(line: &str) -> Option<(String, String)> {
    let t = line.trim();
    let mut quote: Option<char> = None;
    for (i, c) in t.char_indices() {
        match quote {
            Some(q) if c == q => quote = None,
            None => match c {
                '"' | '\'' => quote = Some(c),
                '=' => {
                    let k = t[..i].trim().trim_matches('"').trim_matches('\'').to_string();
                    let v = t[i + 1..].trim().to_string();
                    return (!k.is_empty()).then_some((k, v));
                }
                _ => {}
            },
            _ => {}
        }
    }
    None
}

fn parse_string_value(v: &str) -> Option<String> {
    let v = v.trim();
    if v.len() >= 2 && (v.starts_with('"') && v.ends_with('"') || v.starts_with('\'') && v.ends_with('\'')) {
        let inner = &v[1..v.len() - 1];
        return Some(if v.starts_with('"') {
            inner.replace("\\\"", "\"").replace("\\\\", "\\")
        } else {
            inner.to_string()
        });
    }
    None
}

fn parse_string_array(v: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut quote: Option<char> = None;
    for c in v.chars() {
        match quote {
            Some(q) if c == q => {
                out.push(std::mem::take(&mut cur));
                quote = None;
            }
            None if c == '"' || c == '\'' => quote = Some(c),
            Some(_) => cur.push(c),
            None => {}
        }
    }
    out
}

#[cfg(test)]
mod unit_tests {
    use super::*;

    #[test]
    fn cargo_manifest_sections_and_arrays() {
        let src = r#"
[workspace]
members = [
  "crates/a",
  "crates/b-*", # comment
]

[package]
name = "demo-core" # inline
autotests = true

[lib]
path = "src/custom.rs"
test = false

[[bin]]
name = "cli"
path = "src/main.rs"

[[test]]
name = "itest"
path = "tests/custom_it.rs"

[dependencies]
serde = "1"
other = { path = "../other" }
"#;
        let m = parse_cargo_manifest("", src);
        assert!(m.is_package);
        assert_eq!(m.name.as_deref(), Some("demo-core"));
        assert!(m.has_workspace && m.members == vec!["crates/a", "crates/b-*"]);
        assert_eq!(m.lib.as_ref().and_then(|l| l.1.clone()).as_deref(), Some("src/custom.rs"));
        assert_eq!(m.bins.len(), 1);
        assert_eq!(m.tests[0].0.as_deref(), Some("itest"));
        assert!(m.deps.contains("serde") && m.deps.contains("other"));
    }
}
