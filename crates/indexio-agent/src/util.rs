use std::collections::{BTreeMap, HashMap};

use indexio_index::ShardSet;
use indexio_query::Engine;
use indexio_types::{DocMeta, Lang, NODE_FLAG_TEST};

pub(crate) fn normalize_path(p: &str) -> String {
    let replaced = p.replace('\\', "/");
    let mut out: Vec<&str> = Vec::new();
    for seg in replaced.split('/') {
        match seg {
            "" | "." => {}
            ".." => {
                out.pop();
            }
            s => out.push(s),
        }
    }
    out.join("/")
}

pub(crate) fn file_name(path: &str) -> &str {
    path.rsplit('/').next().unwrap_or(path)
}

pub(crate) fn parent_dir(path: &str) -> &str {
    path.rsplit_once('/').map(|(d, _)| d).unwrap_or("")
}

pub(crate) fn strip_code_ext(path: &str) -> &str {
    for ext in [
        ".pyi", ".tsx", ".jsx", ".mts", ".cts", ".mjs", ".cjs", ".hpp", ".cpp", ".py", ".rs",
        ".ts", ".js", ".go", ".java", ".cc", ".cxx", ".hh", ".h", ".c",
    ] {
        if let Some(stem) = path.strip_suffix(ext) {
            return stem;
        }
    }
    path.rsplit_once('.').map(|(s, _)| s).unwrap_or(path)
}

pub(crate) fn code_stem(path: &str) -> &str {
    strip_code_ext(file_name(path))
}

pub(crate) fn repo_name(set: &ShardSet, si: usize, dm: &DocMeta) -> String {
    set.shard(si)
        .and_then(|s| s.meta().repos.get(dm.repo_id as usize))
        .cloned()
        .unwrap_or_default()
}

pub fn hex_bytes(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        s.push_str(&format!("{b:02x}"));
    }
    s
}

/// Deterministic token estimate (~4 characters per token, rounded up).
pub fn estimate_tokens(text: &str) -> usize {
    text.chars().count().div_ceil(4)
}

pub(crate) fn json_cost<T: serde::Serialize>(value: &T) -> (usize, usize) {
    let bytes = serde_json::to_vec(value).unwrap_or_default();
    let text = String::from_utf8_lossy(&bytes);
    let tokens = estimate_tokens(&text);
    (bytes.len(), tokens)
}

pub(crate) fn truncate_chars(s: &str, max_chars: usize) -> (String, bool) {
    if s.chars().count() <= max_chars {
        return (s.to_string(), false);
    }
    let out: String = s.chars().take(max_chars).collect();
    (out, true)
}

/// Conventional test-file paths for Rust, Python, JS/TS, Go, and Java.
pub fn is_test_path(path: &str) -> bool {
    let norm = normalize_path(path);
    let lower = norm.to_ascii_lowercase();
    let segs: Vec<&str> = lower.split('/').collect();
    let base = segs.last().copied().unwrap_or("");
    let dir_has = |name: &str| segs[..segs.len().saturating_sub(1)].contains(&name);

    if base.ends_with("_test.go") {
        return true;
    }
    if base.ends_with("test.java") || (dir_has("src") && segs.windows(2).any(|w| w[0] == "src" && w[1] == "test")) {
        return true;
    }
    if base.ends_with(".py") {
        return base.starts_with("test_") || base.ends_with("_test.py") || dir_has("tests") || dir_has("test");
    }
    if [
        ".ts", ".tsx", ".js", ".jsx", ".mts", ".cts", ".mjs", ".cjs",
    ]
    .iter()
    .any(|ext| base.ends_with(ext))
    {
        if base.contains(".test.") || base.contains(".spec.") || dir_has("__tests__") {
            return true;
        }
        return dir_has("tests") || dir_has("test");
    }
    if base.ends_with(".rs") {
        if base.starts_with("test_") || base.ends_with("_test.rs") || base.ends_with("_tests.rs") {
            return true;
        }
        // Only `tests/` directories that are not Rust `mod tests` inside src.
        // Integration tests live under a crate's `tests/` root; a file named
        // `src/tests/foo.rs` is a unit-test module and is also test-dedicated.
        return dir_has("tests");
    }
    false
}

pub(crate) fn is_test_symbol_name(name: &str, lang: Lang) -> bool {
    match lang {
        Lang::Rust => {
            name == "test"
                || name.starts_with("test_")
                || name.ends_with("_test")
                || name.starts_with("test")
                    && name[4..].chars().next().is_some_and(|c| c.is_ascii_uppercase())
        }
        Lang::Python => name.starts_with("test_") || name == "test",
        Lang::TsJs => name.starts_with("test") || name.starts_with("spec_"),
        Lang::Java | Lang::Cpp | Lang::Go => name.starts_with("Test") || name.starts_with("test_"),
        _ => name.starts_with("test_"),
    }
}

#[derive(Default)]
pub(crate) struct NodeFlagsCache {
    by_file: HashMap<(String, String), Option<BTreeMap<(u32, String), u32>>>,
}

impl NodeFlagsCache {
    pub fn flags(&mut self, engine: &Engine, repo: &str, path: &str, start_line: u32, name: &str) -> Option<u32> {
        let key = (repo.to_string(), path.to_string());
        let map = self.by_file.entry(key).or_insert_with(|| {
            let (si, docid) = engine.shard_set().locate(repo, path)?;
            let graph = engine.shard_set().file_graph(si, docid)?;
            let mut m = BTreeMap::new();
            for n in &graph.nodes {
                m.entry((n.start_line, n.name.clone())).or_insert(n.flags);
            }
            Some(m)
        });
        map.as_ref()?.get(&(start_line, name.to_string())).copied()
    }

    pub fn is_test(
        &mut self,
        engine: &Engine,
        repo: &str,
        path: &str,
        start_line: u32,
        name: &str,
        kind: &str,
    ) -> bool {
        let lang = Lang::from_path(path);
        if self.flags(engine, repo, path, start_line, name).is_some_and(|f| f & NODE_FLAG_TEST != 0) {
            return true;
        }
        matches!(kind, "fn" | "method") && is_test_symbol_name(name, lang)
    }
}

pub(crate) fn glob_match_segments(pattern: &[&str], text: &[&str]) -> bool {
    match pattern.split_first() {
        None => text.is_empty(),
        Some((head, rest)) if *head == "**" => {
            (0..=text.len()).any(|skip| glob_match_segments(rest, &text[skip..]))
        }
        Some((head, rest)) => {
            let Some((th, tt)) = text.split_first() else { return false };
            segment_glob(head, th) && glob_match_segments(rest, tt)
        }
    }
}

fn segment_glob(pat: &str, text: &str) -> bool {
    if pat == "*" {
        return true;
    }
    if !pat.contains('*') {
        return pat == text;
    }
    let parts: Vec<&str> = pat.split('*').collect();
    let mut pos = 0usize;
    for (i, part) in parts.iter().enumerate() {
        if part.is_empty() {
            continue;
        }
        let Some(found) = text[pos..].find(part) else { return false };
        if i == 0 && !pat.starts_with('*') && found != 0 {
            return false;
        }
        pos += found + part.len();
    }
    if !pat.ends_with('*') {
        return parts.last().is_some_and(|last| text.ends_with(last) && text.len() >= last.len());
    }
    true
}

pub(crate) fn path_under(root: &str, path: &str) -> bool {
    root.is_empty() || path == root || path.starts_with(&format!("{root}/"))
}

pub(crate) fn content_hit_compatible(
    snippet: &str,
    name: &str,
    root_module_stem: &str,
    is_importer: bool,
    same_file: bool,
) -> bool {
    if name.is_empty() {
        return false;
    }
    if let Some(pos) = snippet.rfind(name) {
        let before = snippet[..pos].trim_end();
        if let Some(before_colons) = before.strip_suffix("::") {
            let seg: String = before_colons
                .chars()
                .rev()
                .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                .collect::<Vec<_>>()
                .into_iter()
                .rev()
                .collect();
            if !seg.is_empty() {
                return matches!(seg.as_str(), "crate" | "self" | "super") || seg == root_module_stem;
            }
        }
    }
    same_file || is_importer
}

pub(crate) fn simple_ident_token(s: &str) -> bool {
    !s.is_empty()
        && s.chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | ':' | '-' | '.'))
}
