//! Compact plain-text renderers for MCP tool results.
//!
//! The consumer of an MCP tool result is a language model that pays per
//! token, so the default MCP output is not JSON but a dense, grep-like text
//! layout: one `repo:path` header per file, one `line: snippet` row per
//! hit, directory-folded file lists, and no scores / ranks / nulls the
//! model never acts on. Measured on a real repo (bench/mcp_tokens.py) this
//! is 40–75% fewer tokens than the compact-JSON envelope for the same
//! information. `INDEXIO_MCP_FORMAT=json` (or a per-call `format: "json"`
//! argument) restores the JSON envelope for A/B tests and scripts.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use indexio_query::{ChangedSymbol, HybridHit, ImpactReport, ImpactSite};
use indexio_symbols::OutlineItem;
use indexio_types::{EngineStats, SearchHit};
use serde_json::Value;

/// Longest snippet we keep per hit (bytes, on a char boundary).
const MAX_SNIPPET: usize = 200;

/// Call sites listed per file in an impact report; the rest is summarised
/// as a count so hub names (`new`, `get`) stay bounded while every affected
/// file is still named.
const MAX_SITES_PER_FILE: usize = 6;

/// `read_span` rows carry their line number only every this many lines
/// (plus the first and the last row): −12 % tokens on a span, and a row
/// is at most four lines from a numbered one.
const SPAN_NUMBER_EVERY: u32 = 5;

/// Transitive (depth >= 2) sites are listed individually up to this many;
/// beyond it they are collapsed per intermediate symbol.
const COLLAPSE_TRANSITIVE_ABOVE: usize = 40;

/// Files named per collapsed intermediate symbol / repo.
const COLLAPSED_TOP_FILES: usize = 4;

/// With a current repo, direct call sites in OTHER repos are collapsed to
/// per-repo counts once there are more than this many direct sites overall.
const COLLAPSE_DIRECT_ABOVE: usize = 30;

/// Definitions listed in full; past this the session's repo keeps its rows
/// (up to [`MAX_DEFS_SHOWN`]) and other repos collapse to per-repo counts
/// (`main` had 305 definitions across 41 repos).
const COLLAPSE_DEFS_ABOVE: usize = 12;
/// Changed definitions an `impact_of_diff` lists with their lines; the
/// rest are counted per file (a 158-file diff listed 935, 84 KB, a recap of
/// the caller's own edit).
const MAX_CHANGED_SHOWN: usize = 150;
/// Importers listed; the rest are counted per repo.
const MAX_IMPORTERS_SHOWN: usize = 40;
/// Files named in a collapsed tail before `+N more files`.
const MAX_TAIL_FILES: usize = 30;
const MAX_DEFS_SHOWN: usize = 20;

/// Direct-caller rows shown in full for one repo; the remaining files are
/// listed as `path (n)` tallies. Bounds a hub name's payload.
const MAX_DIRECT_ROWS: usize = 60;

/// Snippet cap for call-site rows (the caller name already carries context).
const MAX_SITE_SNIPPET: usize = 120;

/// One-line, whitespace-trimmed, length-capped snippet.
pub fn snippet(s: &str) -> String {
    snippet_capped(s, MAX_SNIPPET)
}

fn snippet_capped(s: &str, cap: usize) -> String {
    let s = s.trim();
    let first = s.lines().next().unwrap_or("");
    let mut out: String = first.split_whitespace().collect::<Vec<_>>().join(" ");
    if out.len() > cap {
        let mut cut = cap;
        while !out.is_char_boundary(cut) {
            cut -= 1;
        }
        out.truncate(cut);
        out.push('…');
    }
    out
}

/// Hit list as `repo:path` headers with `  line: snippet` rows.
///
/// `grouped = true` (lexical/grep/symbol lookups): hits are gathered per
/// file, files ordered by their best hit, lines ascending — the rg
/// layout. `grouped = false` (ranked semantic/hybrid lists): rank order is
/// kept and only consecutive hits in the same file share a header.
pub fn hits(hits: &[SearchHit], grouped: bool, truncated: bool, what: &str) -> String {
    hits_with_ends(hits, grouped, truncated, what, &|_| None)
}

/// Header of a `find_symbol` answer that is the substring fallback, so a
/// longer name (`StatusChart` for `Status`) is not read as the definition.
pub fn substring_fallback_note(name: &str) -> String {
    format!("no definition named exactly `{name}`; definitions whose name contains it:")
}

/// [`hits`] where `end_of(hit)` may supply the last line of the definition
/// a hit starts (rendered `start-end: snippet`), so the agent can read
/// exactly that range next.
pub fn hits_with_ends(
    hits: &[SearchHit],
    grouped: bool,
    truncated: bool,
    what: &str,
    end_of: &dyn Fn(&SearchHit) -> Option<u32>,
) -> String {
    if hits.is_empty() {
        return format!("no {what}");
    }
    let row = |h: &SearchHit| match end_of(h) {
        Some(end) if end > h.line => format!("  {}-{}: {}", h.line, end, snippet(&h.snippet)),
        _ => format!("  {}: {}", h.line, snippet(&h.snippet)),
    };
    let mut out = String::new();
    let mut files = 0usize;
    if grouped {
        // first-appearance order of files, then lines ascending inside
        let mut order: Vec<(&str, &str)> = Vec::new();
        let mut by_file: BTreeMap<(&str, &str), Vec<&SearchHit>> = BTreeMap::new();
        for h in hits {
            let key = (h.repo.as_str(), h.path.as_str());
            if !by_file.contains_key(&key) {
                order.push(key);
            }
            by_file.entry(key).or_default().push(h);
        }
        for key in order {
            let mut rows = by_file.remove(&key).unwrap_or_default();
            rows.sort_by_key(|h| h.line);
            rows.dedup_by_key(|h| h.line);
            files += 1;
            let _ = writeln!(out, "{}:{}", key.0, key.1);
            for h in rows {
                let _ = writeln!(out, "{}", row(h));
            }
        }
    } else {
        let mut last: Option<(&str, &str)> = None;
        for h in hits {
            let key = (h.repo.as_str(), h.path.as_str());
            if last != Some(key) {
                files += 1;
                let _ = writeln!(out, "{}:{}", key.0, key.1);
                last = Some(key);
            }
            let _ = writeln!(out, "{}", row(h));
        }
    }
    let _ = write!(out, "-- {} {what} in {} file{}", hits.len(), files, plural(files));
    if truncated {
        out.push_str(" (truncated; raise limit or narrow the query)");
    }
    out
}

/// Call-site rows per file are capped at this many; the rest of a file's
/// sites are listed as bare line numbers (`register` had 16
/// near-identical `Registry.register(...)` rows in one file — the
/// locations matter, the repeated text does not).
const MAX_CALL_ROWS_PER_FILE: usize = 6;

/// [`hits`] for call sites: grouped per file, at most
/// [`MAX_CALL_ROWS_PER_FILE`] snippet rows per file, the remaining sites of
/// that file as `  … +N more at l1 l2 l3`.
pub fn call_sites(hits: &[SearchHit], truncated: bool, what: &str) -> String {
    if hits.is_empty() {
        return format!("no {what}");
    }
    let mut out = String::new();
    let mut order: Vec<(&str, &str)> = Vec::new();
    let mut by_file: BTreeMap<(&str, &str), Vec<&SearchHit>> = BTreeMap::new();
    for h in hits {
        let key = (h.repo.as_str(), h.path.as_str());
        if !by_file.contains_key(&key) {
            order.push(key);
        }
        by_file.entry(key).or_default().push(h);
    }
    let files = order.len();
    for key in order {
        let mut rows = by_file.remove(&key).unwrap_or_default();
        rows.sort_by_key(|h| h.line);
        rows.dedup_by_key(|h| h.line);
        let _ = writeln!(out, "{}:{}", key.0, key.1);
        for h in rows.iter().take(MAX_CALL_ROWS_PER_FILE) {
            let _ = writeln!(out, "  {}: {}", h.line, snippet_capped(&h.snippet, MAX_SITE_SNIPPET));
        }
        if rows.len() > MAX_CALL_ROWS_PER_FILE {
            let rest: Vec<String> = rows[MAX_CALL_ROWS_PER_FILE..].iter().map(|h| h.line.to_string()).collect();
            let _ = writeln!(out, "  … +{} more at {}", rest.len(), rest.join(" "));
        }
    }
    let _ = write!(out, "-- {} {what} in {} file{}", hits.len(), files, plural(files));
    if truncated {
        out.push_str(" (truncated; raise limit or narrow the query)");
    }
    out
}

/// Fused hybrid hits: rank order, same layout as [`hits`].
pub fn hybrid_hits(fused: &[HybridHit], what: &str) -> String {
    let plain: Vec<SearchHit> = fused.iter().map(|h| h.hit.clone()).collect();
    hits(&plain, false, false, what)
}

/// File list folded by directory: `repo:dir/  a.rs b.rs c.rs`.
pub fn files(list: &[(String, String)], truncated: bool) -> String {
    if list.is_empty() {
        return "no files match".to_string();
    }
    let mut out = String::new();
    let mut last_dir: Option<(&str, &str)> = None;
    let mut on_line = 0usize;
    for (repo, path) in list {
        let (dir, name) = match path.rfind('/') {
            Some(i) => (&path[..=i], &path[i + 1..]),
            None => ("", path.as_str()),
        };
        let key = (repo.as_str(), dir);
        if last_dir != Some(key) {
            if last_dir.is_some() {
                out.push('\n');
            }
            let _ = write!(out, "{repo}:{dir} ");
            last_dir = Some(key);
            on_line = 0;
        }
        if on_line > 0 {
            out.push(' ');
        }
        if name.contains(' ') {
            let _ = write!(out, "\"{name}\"");
        } else {
            out.push_str(name);
        }
        on_line += 1;
    }
    let _ = write!(out, "\n-- {} file{}", list.len(), plural(list.len()));
    if truncated {
        out.push_str(" (truncated; raise limit or narrow the pattern)");
    }
    out
}

/// Outline: `start-end kind name`, indented by scope depth.
/// Items a test container must hold before they are folded onto its line.
const COLLAPSE_TESTS_FROM: usize = 3;
/// Most folded test names shown on the line; the rest become `+N more`.
const MAX_FOLDED_TESTS: usize = 30;

/// `mod tests` / `mod test` (Rust) or a `Test…` class (Python unittest).
fn is_test_container(it: &OutlineItem) -> bool {
    match it.kind.name() {
        "mod" => it.name == "tests" || it.name == "test",
        "class" => it.name.starts_with("Test") && it.name.len() > 4,
        _ => false,
    }
}

pub fn outline(repo: &str, path: &str, items: &[OutlineItem]) -> String {
    let mut out = format!(
        "{repo}:{path}  {} definition{}\n",
        items.len(),
        plural(items.len())
    );
    let depth_of = |it: &OutlineItem| if it.scope.is_empty() { 0 } else { it.scope.split("::").count() };
    let mut i = 0;
    while i < items.len() {
        let it = &items[i];
        let depth = depth_of(it);
        // 6.5% of real outline bytes: a one-line item's `N-N` and the kind
        // of a method under its type (a nested row without a kind is a method)
        let _ = write!(out, "{}{}", "  ".repeat(depth), it.start_line);
        if it.end_line != it.start_line {
            let _ = write!(out, "-{}", it.end_line);
        }
        if depth > 0 && it.kind.name() == "method" {
            let _ = write!(out, " {}", it.name);
        } else {
            let _ = write!(out, " {} {}", it.kind.name(), it.name);
        }
        i += 1;
        // a test module's items on its own line, `name start` each: ~29% of
        // real outline tokens were test rows, rarely what the outline is
        // for; read_span from a start line still returns that test whole
        if is_test_container(it) {
            let n = items[i..]
                .iter()
                .take_while(|c| c.start_line >= it.start_line && c.start_line <= it.end_line && depth_of(c) > depth)
                .count();
            if n >= COLLAPSE_TESTS_FROM {
                // cap the folded list: a 150-test module is a 6k-token line
                // otherwise, and the names past the first few carry little
                let shown = n.min(MAX_FOLDED_TESTS);
                let names: Vec<String> = items[i..i + shown].iter().map(|c| format!("{} {}", c.name, c.start_line)).collect();
                let _ = write!(out, ": {}", names.join(", "));
                if n > shown {
                    let _ = write!(out, ", +{} more", n - shown);
                }
                i += n;
            }
        }
        out.push('\n');
    }
    out.truncate(out.trim_end().len());
    out
}

/// A line range: header + `line<TAB>text` rows (a tab costs no more than
/// the JSON `"\n"` escapes it replaces and keeps numbers unambiguous).
pub fn span(repo: &str, path: &str, start: u32, last: u32, text: &str) -> String {
    let mut out = format!("{repo}:{path} L{start}-{last}\n");
    let body = text.strip_suffix('\n').unwrap_or(text);
    if last >= start {
        // Every line is `N<TAB>text`? No: the number is a fifth of the
        // tokens of a short line, so only the first, the
        // last and every multiple of [`SPAN_NUMBER_EVERY`] carry it; the
        // other rows start with the tab alone (columns stay aligned, a row
        // never starts with digits by accident).
        let n = body.split('\n').count();
        for (i, line) in body.split('\n').enumerate() {
            let ln = start + i as u32;
            if i == 0 || i + 1 == n || ln % SPAN_NUMBER_EVERY == 0 {
                let _ = writeln!(out, "{ln}\t{line}");
            } else {
                let _ = writeln!(out, "\t{line}");
            }
        }
    }
    out.truncate(out.trim_end_matches('\n').len());
    out
}

/// Index stats: one summary line, then one line per repo.
pub fn stats(stats: &EngineStats, detail: &[(String, String, String, String, bool)]) -> String {
    let mut out = format!(
        "{} repo{}, {} files, {} source, {} shard{}, index {}",
        stats.repos.len(),
        plural(stats.repos.len()),
        stats.doc_count,
        human_bytes(stats.total_raw_bytes),
        stats.shard_count,
        plural(stats.shard_count as usize),
        human_bytes(stats.index_bytes)
    );
    if detail.is_empty() {
        for r in &stats.repos {
            let _ = write!(out, "\n{r}");
        }
        return out;
    }
    // one line per sync day listing the repo names (`*` =
    // plain folder), and one line for the repos whose folder is not
    // `<root>/<name>` — the root being the folder most repos share. The
    // commit hashes are in the JSON payload; a session start does not
    // need them. (One row per repo with folder and commit was 2.9 KB for
    // 45 repos, ~700 tokens at every session start.)
    let root = majority_dir(detail.iter().map(|d| (d.0.as_str(), d.1.as_str())));
    if !root.is_empty() {
        let _ = write!(out, "\nroot: {root}");
    }
    let mut by_day: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut elsewhere: Vec<String> = Vec::new();
    for (name, path, _commit, at, plain) in detail {
        let day: String = at.chars().take(10).collect();
        let label = if *plain { format!("{name}*") } else { name.clone() };
        by_day.entry(if day.is_empty() { "-".to_string() } else { day }).or_default().push(label);
        let standard = !root.is_empty() && strip_sep(path.strip_prefix(&root).unwrap_or("")) == name;
        if !standard {
            elsewhere.push(format!("{name}={path}"));
        }
    }
    for (day, names) in by_day.iter().rev() {
        let _ = write!(out, "\nsynced {day}: {}", names.join(" "));
    }
    if !elsewhere.is_empty() {
        let _ = write!(out, "\nnot under root: {}", elsewhere.join(" "));
    }
    if detail.iter().any(|d| d.4) {
        out.push_str("\n* plain folder (no git)");
    }
    out
}

fn strip_sep(s: &str) -> &str {
    s.trim_start_matches(['/', '\\']).trim_end_matches(['/', '\\'])
}

/// The parent folder `<dir>/<name>` that the most repos sit in directly,
/// with its trailing separator; "" when no two repos share one.
fn majority_dir<'a>(repos: impl Iterator<Item = (&'a str, &'a str)>) -> String {
    let mut count: BTreeMap<String, usize> = BTreeMap::new();
    for (name, path) in repos {
        let Some(parent) = path.strip_suffix(name) else { continue };
        if parent.ends_with(['/', '\\']) {
            *count.entry(parent.to_string()).or_insert(0) += 1;
        }
    }
    count
        .into_iter()
        .filter(|(_, n)| *n >= 2)
        .max_by_key(|(p, n)| (*n, std::cmp::Reverse(p.clone())))
        .map(|(p, _)| p)
        .unwrap_or_default()
}

/// refresh_index summary.
pub fn refresh(
    repos: &[(String, u64, u64, u64, u64)],
    failed: &[(String, String)],
    embedded: u64,
) -> String {
    let mut out = String::new();
    let mut changed = 0usize;
    for (repo, added, deleted, unchanged, ms) in repos {
        if *added > 0 || *deleted > 0 {
            changed += 1;
            let _ = writeln!(out, "{repo}: +{added} -{deleted} ={unchanged} ({ms} ms)");
        }
    }
    for (repo, err) in failed {
        let _ = writeln!(out, "{repo}: FAILED {err}");
    }
    let _ = write!(
        out,
        "-- {} repo{} checked, {changed} changed, {embedded} chunks embedded, index reloaded",
        repos.len(),
        plural(repos.len())
    );
    out
}

/// Changed line numbers as runs: `293-312,325` instead of every number
/// (a 20-line hunk cost 80 characters per definition).
fn line_ranges(lines: &[u32]) -> String {
    let mut v: Vec<u32> = lines.to_vec();
    v.sort_unstable();
    v.dedup();
    let mut out: Vec<String> = Vec::new();
    let mut i = 0;
    while i < v.len() {
        let mut j = i;
        while j + 1 < v.len() && v[j + 1] == v[j] + 1 {
            j += 1;
        }
        out.push(if j == i { v[i].to_string() } else { format!("{}-{}", v[i], v[j]) });
        i = j + 1;
    }
    out.join(",")
}

/// Impact report: the changed definitions, the roots'
/// definitions, then the DIRECT call sites grouped per file (at most
/// [`MAX_SITES_PER_FILE`] each, with the enclosing caller), then the
/// transitive hops. Transitive sites are listed like direct ones while they
/// are few; past [`COLLAPSE_TRANSITIVE_ABOVE`] they are summarised per
/// intermediate symbol (`via start(): 280 sites in 190 files`, top files),
/// because on a name-based call graph a hub name at hop 2 fans out to most
/// of the corpus and the agent needs the shape, not 300 lines of it.
pub fn impact(changed: Option<&[ChangedSymbol]>, r: &ImpactReport, current: Option<&str>) -> String {
    let mut out = String::new();
    if let Some(changed) = changed {
        // one row per file (the path once, not once per definition), the
        // first MAX_CHANGED_SHOWN definitions with their lines
        let mut files: Vec<(&str, Vec<&ChangedSymbol>)> = Vec::new();
        for c in changed {
            match files.iter_mut().find(|(p, _)| *p == c.path) {
                Some((_, v)) => v.push(c),
                None => files.push((c.path.as_str(), vec![c])),
            }
        }
        if files.len() > 1 {
            let _ = writeln!(out, "changed definitions ({} in {} files):", changed.len(), files.len());
        } else {
            let _ = writeln!(out, "changed definitions ({}):", changed.len());
        }
        let mut shown = 0usize;
        let mut tail: Vec<(&str, usize)> = Vec::new();
        for (path, defs) in &files {
            if shown >= MAX_CHANGED_SHOWN {
                tail.push((path, defs.len()));
                continue;
            }
            let take = defs.len().min(MAX_CHANGED_SHOWN - shown);
            let items: Vec<String> = defs[..take]
                .iter()
                .map(|c| {
                    let scope = if c.scope.is_empty() { String::new() } else { format!(" [{}]", c.scope) };
                    format!("{} {}{} {}", c.kind.name(), c.name, scope, line_ranges(&c.lines))
                })
                .collect();
            let more = if take < defs.len() { format!("; +{} more", defs.len() - take) } else { String::new() };
            let _ = writeln!(out, "  {path}: {}{more}", items.join("; "));
            shown += take;
        }
        if !tail.is_empty() {
            let n: usize = tail.iter().map(|(_, k)| k).sum();
            let named: Vec<String> = tail.iter().take(MAX_TAIL_FILES).map(|(p, k)| format!("{p} ({k})")).collect();
            let rest = tail.len().saturating_sub(MAX_TAIL_FILES);
            let _ = writeln!(
                out,
                "  … {n} more in {} files: {}{}",
                tail.len(),
                named.join(", "),
                if rest > 0 { format!(", +{rest} more files") } else { String::new() }
            );
        }
        // the roots are the changed names: only the ones added to them
        // (the types of changed constructors) are news
        let names: BTreeSet<&str> = changed.iter().map(|c| c.name.as_str()).collect();
        let extra: Vec<&str> = r.roots.iter().map(String::as_str).filter(|n| !names.contains(n)).collect();
        if !extra.is_empty() {
            let _ = writeln!(out, "roots also: {} (types of changed constructors)", extra.join(", "));
        }
    } else {
        let _ = writeln!(out, "roots: {}", r.roots.join(", "));
    }
    if !r.definitions.is_empty() {
        let _ = writeln!(out, "definitions ({}):", r.definitions.len());
        let (shown, rest): (Vec<&SearchHit>, Vec<&SearchHit>) = if r.definitions.len() <= COLLAPSE_DEFS_ABOVE {
            (r.definitions.iter().collect(), Vec::new())
        } else {
            // the session's repo first (all of it, capped), then the rest
            // only as counts
            let (here, elsewhere): (Vec<&SearchHit>, Vec<&SearchHit>) =
                r.definitions.iter().partition(|d| current == Some(d.repo.as_str()));
            if here.is_empty() {
                let (a, b) = r.definitions.split_at(MAX_DEFS_SHOWN.min(r.definitions.len()));
                (a.iter().collect(), b.iter().collect())
            } else {
                let mut shown = here;
                let rest: Vec<&SearchHit> = shown.split_off(MAX_DEFS_SHOWN.min(shown.len()));
                (shown, rest.into_iter().chain(elsewhere).collect())
            }
        };
        for d in &shown {
            let _ = writeln!(out, "  {}:{}:{} {}", d.repo, d.path, d.line, snippet(&d.snippet));
        }
        if !rest.is_empty() {
            let mut by_repo: BTreeMap<&str, usize> = BTreeMap::new();
            for d in &rest {
                *by_repo.entry(d.repo.as_str()).or_insert(0) += 1;
            }
            let mut repos: Vec<(&str, usize)> = by_repo.into_iter().collect();
            repos.sort_by_key(|(name, n)| (std::cmp::Reverse(*n), *name));
            let list: Vec<String> = repos.iter().map(|(name, n)| format!("{name} {n}")).collect();
            let _ = writeln!(out, "  … {} more (pass repo: to list them): {}", rest.len(), list.join(", "));
        }
    }

    let direct: Vec<&ImpactSite> = r.sites.iter().filter(|s| s.depth <= 1).collect();
    let transitive: Vec<&ImpactSite> = r.sites.iter().filter(|s| s.depth > 1).collect();
    let n_files = |sites: &[&ImpactSite]| {
        sites
            .iter()
            .map(|s| (s.repo.as_str(), s.path.as_str()))
            .collect::<BTreeSet<_>>()
            .len()
    };
    let (nd, nt) = (n_files(&direct), n_files(&transitive));
    let _ = writeln!(
        out,
        "call sites: {} direct in {} file{}, {} transitive in {} file{}",
        direct.len(),
        nd,
        plural(nd),
        transitive.len(),
        nt,
        plural(nt)
    );
    let single_root = r.roots.len() == 1;
    let implied = |s: &ImpactSite| single_root && s.symbol == r.roots[0];
    if !direct.is_empty() {
        match current {
            // The session's repo in full; other repos collapsed to counts
            // once the direct callers are many (a hub name).
            Some(cur) if direct.len() > COLLAPSE_DIRECT_ABOVE => {
                let (here, elsewhere): (Vec<&ImpactSite>, Vec<&ImpactSite>) =
                    direct.iter().partition(|s| s.repo == cur);
                if here.is_empty() {
                    let _ = writeln!(out, "direct callers: none in {cur}");
                } else {
                    let _ = writeln!(out, "direct callers in {cur}:");
                    sites_by_file_budget(&mut out, &here, implied, MAX_DIRECT_ROWS);
                }
                if !elsewhere.is_empty() {
                    let _ = writeln!(out, "direct callers elsewhere (collapsed; pass repo: to expand):");
                    per_repo_summary(&mut out, &elsewhere);
                }
            }
            _ => {
                let _ = writeln!(out, "direct callers:");
                sites_by_file_budget(&mut out, &direct, implied, MAX_DIRECT_ROWS);
            }
        }
    }
    if !transitive.is_empty() {
        if transitive.len() <= COLLAPSE_TRANSITIVE_ABOVE {
            let _ = writeln!(out, "transitive callers (dN = hops from a root):");
            sites_by_file(&mut out, &transitive, |_| false);
        } else {
            // group by the intermediate symbol the hop went through
            let mut order: Vec<&str> = Vec::new();
            let mut by_sym: BTreeMap<&str, Vec<&ImpactSite>> = BTreeMap::new();
            for s in &transitive {
                if !by_sym.contains_key(s.symbol.as_str()) {
                    order.push(s.symbol.as_str());
                }
                by_sym.entry(s.symbol.as_str()).or_default().push(s);
            }
            order.sort_by_key(|sym| std::cmp::Reverse(by_sym[sym].len()));
            let _ = writeln!(
                out,
                "transitive callers, collapsed by the symbol they reach a root through \
                 (run impact_of_symbol on one to expand it):"
            );
            // symbols reached through a single site are grouped per file
            // at the end (`main.rs: run_all, route_command`), not one
            // `via` line each
            let mut singles: BTreeMap<(&str, &str), Vec<&str>> = BTreeMap::new();
            for sym in order {
                let sites = &by_sym[sym];
                if sites.len() == 1 {
                    let s = sites[0];
                    singles.entry((s.repo.as_str(), s.path.as_str())).or_default().push(sym);
                    continue;
                }
                let mut per_file: BTreeMap<(&str, &str), (u32, u32)> = BTreeMap::new();
                for s in sites {
                    let e = per_file
                        .entry((s.repo.as_str(), s.path.as_str()))
                        .or_insert((0, u32::MAX));
                    e.0 += 1;
                    e.1 = e.1.min(s.depth);
                }
                let mut files: Vec<((&str, &str), (u32, u32))> = per_file.into_iter().collect();
                files.sort_by_key(|(k, (n, d))| (*d, std::cmp::Reverse(*n), *k));
                let shown: Vec<String> = files
                    .iter()
                    .take(COLLAPSED_TOP_FILES)
                    .map(|((repo, path), (n, d))| format!("{repo}:{path} (d{d}, {n})"))
                    .collect();
                let more = files.len().saturating_sub(COLLAPSED_TOP_FILES);
                let _ = writeln!(
                    out,
                    "  via {}(): {} site{} in {} file{}: {}{}",
                    sym,
                    sites.len(),
                    plural(sites.len()),
                    files.len(),
                    plural(files.len()),
                    shown.join(", "),
                    if more > 0 { format!(", +{more} more") } else { String::new() }
                );
            }
            if !singles.is_empty() {
                let n: usize = singles.values().map(Vec::len).sum();
                let _ = writeln!(out, "  via one site each ({n}):");
                for ((repo, path), syms) in &singles {
                    let _ = writeln!(out, "    {repo}:{path}: {}", syms.join(", "));
                }
            }
        }
    }
    if !r.importers.is_empty() {
        let _ = writeln!(out, "importers ({}):", r.importers.len());
        for h in r.importers.iter().take(MAX_IMPORTERS_SHOWN) {
            let _ = writeln!(out, "  {}:{}:{} {}", h.repo, h.path, h.line, snippet(&h.snippet));
        }
        if r.importers.len() > MAX_IMPORTERS_SHOWN {
            let mut by_repo: BTreeMap<&str, usize> = BTreeMap::new();
            for h in &r.importers[MAX_IMPORTERS_SHOWN..] {
                *by_repo.entry(h.repo.as_str()).or_insert(0) += 1;
            }
            let mut repos: Vec<(&str, usize)> = by_repo.into_iter().collect();
            repos.sort_by_key(|(name, n)| (std::cmp::Reverse(*n), *name));
            let list: Vec<String> = repos.iter().map(|(name, n)| format!("{name} {n}")).collect();
            let _ = writeln!(
                out,
                "  … {} more (a smaller diff lists them): {}",
                r.importers.len() - MAX_IMPORTERS_SHOWN,
                list.join(", ")
            );
        }
    }
    if r.truncated {
        out.push_str("-- truncated: a fan-out cap was hit (raise max_sites, lower depth, or pick a less common name)");
    } else {
        out.push_str("-- complete");
    }
    out
}

/// One line per repo: `repo: N sites in M files: a.rs (5), b.rs (3), +K more`.
fn per_repo_summary(out: &mut String, sites: &[&ImpactSite]) {
    let mut by_repo: BTreeMap<&str, BTreeMap<&str, u32>> = BTreeMap::new();
    for s in sites {
        *by_repo
            .entry(s.repo.as_str())
            .or_default()
            .entry(s.path.as_str())
            .or_insert(0) += 1;
    }
    let mut repos: Vec<(&str, BTreeMap<&str, u32>)> = by_repo.into_iter().collect();
    repos.sort_by_key(|(name, files)| (std::cmp::Reverse(files.values().sum::<u32>()), *name));
    for (repo, files) in repos {
        let total: u32 = files.values().sum();
        let mut list: Vec<(&str, u32)> = files.into_iter().collect();
        list.sort_by_key(|(p, n)| (std::cmp::Reverse(*n), *p));
        let shown: Vec<String> = list
            .iter()
            .take(COLLAPSED_TOP_FILES)
            .map(|(p, n)| if *n > 1 { format!("{p} ({n})") } else { p.to_string() })
            .collect();
        let more = list.len().saturating_sub(COLLAPSED_TOP_FILES);
        let _ = writeln!(
            out,
            "  {repo}: {total} site{} in {} file{}: {}{}",
            plural(total as usize),
            list.len(),
            plural(list.len()),
            shown.join(", "),
            if more > 0 { format!(", +{more} more") } else { String::new() }
        );
    }
}

/// `repo:path` headers with `  dN line: [symbol ]in caller(): snippet` rows,
/// files in first-appearance (depth-first) order, at most
/// [`MAX_SITES_PER_FILE`] rows per file. `implied(site)` says when the
/// matched symbol is obvious from context and can be left out.
fn sites_by_file(out: &mut String, sites: &[&ImpactSite], implied: impl Fn(&ImpactSite) -> bool) {
    sites_by_file_budget(out, sites, implied, usize::MAX)
}

/// `sites_by_file` that stops listing rows after `budget` and tallies the
/// remaining files as `repo:path (n)`.
fn sites_by_file_budget(
    out: &mut String,
    sites: &[&ImpactSite],
    implied: impl Fn(&ImpactSite) -> bool,
    budget: usize,
) {
    let mut order: Vec<(&str, &str)> = Vec::new();
    let mut by_file: BTreeMap<(&str, &str), Vec<&ImpactSite>> = BTreeMap::new();
    for s in sites {
        let key = (s.repo.as_str(), s.path.as_str());
        if !by_file.contains_key(&key) {
            order.push(key);
        }
        by_file.entry(key).or_default().push(s);
    }
    let mut written = 0usize;
    let mut tally: Vec<String> = Vec::new();
    for key in &order {
        let mut rows = by_file.remove(key).unwrap_or_default();
        if written >= budget {
            tally.push(if rows.len() > 1 { format!("{}:{} ({})", key.0, key.1, rows.len()) } else { format!("{}:{}", key.0, key.1) });
            continue;
        }
        rows.sort_by_key(|s| (s.depth, s.line));
        let _ = writeln!(out, "{}:{}", key.0, key.1);
        let total = rows.len();
        written += total.min(MAX_SITES_PER_FILE);
        for s in rows.into_iter().take(MAX_SITES_PER_FILE) {
            let sym = if implied(s) { String::new() } else { format!("{} ", s.symbol) };
            let caller = if s.caller.is_empty() {
                String::new()
            } else {
                format!("in {}(): ", s.caller)
            };
            let _ = writeln!(
                out,
                "  d{} {}: {}{}{}",
                s.depth,
                s.line,
                sym,
                caller,
                snippet_capped(&s.snippet, MAX_SITE_SNIPPET)
            );
        }
        if total > MAX_SITES_PER_FILE {
            let _ = writeln!(out, "  … +{} more in this file", total - MAX_SITES_PER_FILE);
        }
    }
    if !tally.is_empty() {
        let _ = writeln!(out, "  … {} more file{}: {}", tally.len(), plural(tally.len()), tally.join(", "));
    }
}

fn plural(n: usize) -> &'static str {
    if n == 1 {
        ""
    } else {
        "s"
    }
}

fn jstr<'a>(v: &'a Value, keys: &[&str]) -> Option<&'a str> {
    keys.iter()
        .find_map(|k| v.get(*k).and_then(Value::as_str).filter(|s| !s.is_empty()))
}

fn symbol_kind_text(sym: &Value) -> String {
    match sym.get("kind") {
        Some(Value::String(s)) if !s.is_empty() => s.clone(),
        Some(v) if !v.is_null() => v.to_string().trim_matches('"').to_string(),
        _ => String::new(),
    }
}

fn symbol_span_text(sym: &Value) -> String {
    let start = sym
        .get("start_line")
        .and_then(Value::as_u64)
        .or_else(|| sym.get("line").and_then(Value::as_u64))
        .unwrap_or(0);
    let end = sym.get("end_line").and_then(Value::as_u64).unwrap_or(start);
    if start == 0 {
        return String::new();
    }
    if end > start {
        format!("{start}-{end}")
    } else {
        format!("{start}")
    }
}

fn symbol_location(sym: &Value) -> String {
    let repo = jstr(sym, &["repo"]).unwrap_or("");
    let path = jstr(sym, &["path"]).unwrap_or("");
    let span = symbol_span_text(sym);
    match (repo.is_empty(), path.is_empty(), span.is_empty()) {
        (false, false, false) => format!("{repo}:{path}:{span}"),
        (false, false, true) => format!("{repo}:{path}"),
        _ => String::new(),
    }
}

fn symbol_id_of(sym: &Value) -> Option<&str> {
    jstr(sym, &["id", "symbol_id"])
}

fn symbol_ref_of(sym: &Value) -> Option<&str> {
    jstr(sym, &["ref", "reference"])
}

fn symbol_label(sym: &Value) -> String {
    let name = jstr(sym, &["qualified_name", "name", "label"]).unwrap_or("?");
    let kind = symbol_kind_text(sym);
    if kind.is_empty() {
        name.to_string()
    } else {
        format!("{name} ({kind})")
    }
}

fn symbol_brief(sym: &Value) -> String {
    let mut parts = vec![symbol_label(sym)];
    let loc = symbol_location(sym);
    if !loc.is_empty() {
        parts.push(loc);
    }
    if let Some(id) = symbol_id_of(sym) {
        parts.push(format!("id={id}"));
    }
    if let Some(r) = symbol_ref_of(sym) {
        parts.push(format!("ref={r}"));
    }
    parts.join("  ")
}

fn write_candidates(out: &mut String, v: &Value, max_rows: usize) {
    let cands = v.get("candidates").and_then(Value::as_array);
    if let Some(cands) = cands {
        for c in cands.iter().take(max_rows) {
            let _ = writeln!(out, "  - {}", symbol_brief(c));
        }
        if cands.len() > max_rows {
            let _ = writeln!(out, "  - … +{} more candidates", cands.len() - max_rows);
        }
    }
}

fn fallback_note(v: &Value) -> String {
    if !v
        .get("fallback_used")
        .and_then(Value::as_bool)
        .unwrap_or(false)
    {
        return String::new();
    }
    match v.get("legacy_candidate_files").and_then(Value::as_u64) {
        Some(n) if n > 0 => format!(
            "\n-- fallback used: graph coverage incomplete ({n} legacy candidate files checked)"
        ),
        _ => "\n-- fallback used: graph coverage incomplete; legacy name-based data may be broad"
            .to_string(),
    }
}

/// `resolve_symbol`: canonical handle or ranked candidates, never a guess on ambiguity.
pub fn resolve_symbol(v: &Value) -> String {
    let mut out = String::new();
    let resolved = v.get("resolved").and_then(Value::as_bool).unwrap_or(false);
    let ambiguous = v.get("ambiguous").and_then(Value::as_bool).unwrap_or(false);
    if resolved && !ambiguous {
        if let Some(sym) = v.get("symbol").filter(|s| s.is_object()) {
            let _ = write!(out, "{}", symbol_label(sym));
            let loc = symbol_location(sym);
            if !loc.is_empty() {
                let _ = write!(out, "  {loc}");
            }
            out.push('\n');
            if let Some(id) = symbol_id_of(sym) {
                let _ = writeln!(out, "id: {id}");
            }
            if let Some(r) = symbol_ref_of(sym) {
                let _ = writeln!(out, "ref: {r}");
            }
            if let Some(sig) = jstr(sym, &["signature"]) {
                let _ = writeln!(out, "sig: {}", snippet(sig));
            }
            if let Some(module) = jstr(sym, &["module"]) {
                let _ = writeln!(out, "module: {module}");
            }
            out.truncate(out.trim_end_matches('\n').len());
            out.push_str(&fallback_note(v));
            return out;
        }
    }
    let cands = v
        .get("candidates")
        .and_then(Value::as_array)
        .map(Vec::len)
        .unwrap_or(0);
    if ambiguous || cands > 0 {
        let total = v
            .get("total")
            .and_then(Value::as_u64)
            .map(|t| t as usize)
            .unwrap_or(cands);
        if ambiguous {
            let _ = writeln!(out, "ambiguous symbol selector: {} candidate{} (showing {cands}; total {total}). Pass an exact id or ref to select one:", cands, plural(cands));
        } else {
            let _ = writeln!(
                out,
                "no unique symbol match; {} candidate{}:",
                cands,
                plural(cands)
            );
        }
        write_candidates(&mut out, v, 20);
        out.truncate(out.trim_end_matches('\n').len());
    } else {
        out.push_str("no symbol matches selector");
    }
    out.push_str(&fallback_note(v));
    out
}

fn enclosing_label(r: &Value) -> Option<String> {
    for k in [
        "enclosing",
        "enclosing_symbol",
        "from_symbol",
        "caller_symbol",
        "caller",
        "enclosing_name",
    ] {
        if let Some(v) = r.get(k) {
            if let Some(s) = v.as_str().filter(|s| !s.is_empty()) {
                return Some(s.to_string());
            }
            if v.is_object() {
                return Some(symbol_label(v));
            }
        }
    }
    None
}

/// `find_references`: typed reference rows grouped by file with columns, confidence, caller and snippets.
pub fn find_references(v: &Value) -> String {
    let mut out = String::new();
    let resolved = v.get("resolved").and_then(Value::as_bool).unwrap_or(false);
    let ambiguous = v.get("ambiguous").and_then(Value::as_bool).unwrap_or(false);
    if ambiguous {
        let cands = v
            .get("candidates")
            .and_then(Value::as_array)
            .map(Vec::len)
            .unwrap_or(0);
        let _ = writeln!(out, "ambiguous target: {cands} candidate{}, references withheld. Narrow the selector or pass an id/ref:", cands);
        write_candidates(&mut out, v, 20);
        out.truncate(out.trim_end_matches('\n').len());
        out.push_str(&fallback_note(v));
        return out;
    }
    if !resolved {
        out.push_str("target symbol not found");
        out.push_str(&fallback_note(v));
        return out;
    }
    let target = v
        .get("symbol")
        .filter(|s| s.is_object())
        .map(symbol_label)
        .unwrap_or_else(|| "target".to_string());
    let refs = v.get("references").and_then(Value::as_array);
    let empty = Vec::new();
    let refs = refs.unwrap_or(&empty);
    let total = v
        .get("total")
        .and_then(Value::as_u64)
        .map(|n| n as usize)
        .unwrap_or(refs.len());
    let scope = jstr(v, &["scope"]).unwrap_or("repo");
    let _ = writeln!(
        out,
        "references of {target}: {} shown of {total} (scope {scope})",
        refs.len()
    );

    let mut order: Vec<(&str, &str)> = Vec::new();
    let mut by_file: BTreeMap<(&str, &str), Vec<&Value>> = BTreeMap::new();
    for r in refs {
        let key = (
            jstr(r, &["repo"]).unwrap_or(""),
            jstr(r, &["path"]).unwrap_or(""),
        );
        if !by_file.contains_key(&key) {
            order.push(key);
        }
        by_file.entry(key).or_default().push(r);
    }
    for key in order {
        let _ = writeln!(out, "{}:{}", key.0, key.1);
        if let Some(rows) = by_file.remove(&key) {
            for r in rows {
                let line = r.get("line").and_then(Value::as_u64).unwrap_or(0);
                let col = r.get("col").and_then(Value::as_u64).unwrap_or(0);
                let rk = jstr(r, &["ref_kind", "kind"]).unwrap_or("ref");
                let via = jstr(r, &["resolved_by"]);
                let conf_num = r.get("confidence").and_then(Value::as_f64).map(|c| {
                    let s = format!("{c:.2}");
                    s.trim_end_matches('0').trim_end_matches('.').to_string()
                });
                let conf_s = conf_num.as_deref();
                let tag = match (via, conf_s) {
                    (Some(a), Some(b)) => format!("{rk} {a} {b}"),
                    (Some(a), None) => format!("{rk} {a}"),
                    (None, Some(b)) => format!("{rk} {b}"),
                    (None, None) => rk.to_string(),
                };
                let caller = enclosing_label(r)
                    .map(|c| format!(" in {c}"))
                    .unwrap_or_default();
                let snip = jstr(r, &["snippet"])
                    .map(|s| snippet_capped(s, MAX_SITE_SNIPPET))
                    .unwrap_or_default();
                if snip.is_empty() {
                    let _ = writeln!(out, "  {line}:{col}  [{tag}]{caller}");
                } else {
                    let _ = writeln!(out, "  {line}:{col}  [{tag}]{caller}: {snip}");
                }
            }
        }
    }
    out.truncate(out.trim_end_matches('\n').len());
    if v.get("has_more").and_then(Value::as_bool).unwrap_or(false) {
        if let Some(next) = v.get("next_offset").and_then(Value::as_u64) {
            let _ = write!(out, "\n-- more: pass offset={next}");
        }
    } else if v.get("truncated").and_then(Value::as_bool).unwrap_or(false) {
        out.push_str("\n-- truncated: candidate scan budget reached; narrow the target (id/ref/repo/path), scope, or ref_kinds");
    }
    if refs.iter().any(|r| jstr(r, &["resolved_by"]) == Some("compiler")) {
        out.push_str("\n-- compiler precision: exact compiler symbol key matches (resolved_by=compiler, confidence=1.0); unknown/external compiler targets never fall back to name search");
    }
    out.push_str(&fallback_note(v));
    out
}

fn node_key(v: &Value) -> Option<&str> {
    jstr(v, &["id", "node_id", "key", "symbol_id"])
}

fn node_label(n: &Value) -> String {
    jstr(n, &["qualified_name", "name", "label"])
        .unwrap_or("?")
        .to_string()
}

fn endpoint_label(raw: Option<&Value>, node_by_key: &BTreeMap<String, &Value>) -> String {
    match raw {
        Some(Value::String(s)) => node_by_key
            .get(s.as_str())
            .map(|n| node_label(n))
            .unwrap_or_else(|| s.clone()),
        Some(v) if v.is_object() => node_label(v),
        _ => "?".to_string(),
    }
}

fn selector_brief(sel: &Value) -> String {
    if let Some(s) = sel.as_str() {
        return s.to_string();
    }
    let mut parts: Vec<String> = Vec::new();
    if let Some(sym) = jstr(sel, &["symbol", "qualified_name", "name"]) {
        parts.push(sym.to_string());
    }
    if let Some(id) = symbol_id_of(sel) {
        parts.push(format!("id={id}"));
    }
    if let Some(r) = symbol_ref_of(sel) {
        parts.push(format!("ref={r}"));
    }
    if parts.is_empty() {
        return sel.to_string();
    }
    if let Some(repo) = jstr(sel, &["repo"]) {
        parts.push(format!("repo={repo}"));
    }
    if let Some(path) = jstr(sel, &["path"]) {
        parts.push(format!("path={path}"));
    }
    parts.join(" ")
}

/// `graph_traverse`: typed nodes, witness edges and budget/pagination/fallback state.
pub fn graph_traverse(v: &Value) -> String {
    let empty = Vec::new();
    let nodes = v.get("nodes").and_then(Value::as_array).unwrap_or(&empty);
    let edges = v.get("edges").and_then(Value::as_array).unwrap_or(&empty);
    let mut out = String::new();
    let _ = write!(
        out,
        "graph: {} node{}, {} edge{}",
        nodes.len(),
        plural(nodes.len()),
        edges.len(),
        plural(edges.len())
    );
    if let Some(unresolved) = v
        .get("unresolved_starts")
        .and_then(Value::as_array)
        .filter(|u| !u.is_empty())
    {
        let items: Vec<String> = unresolved
            .iter()
            .take(10)
            .map(|u| match u {
                Value::String(s) => s.clone(),
                Value::Object(_) => selector_brief(u),
                other => other.to_string(),
            })
            .collect();
        let _ = write!(
            out,
            "\nunresolved starts ({}): {}",
            unresolved.len(),
            items.join(", ")
        );
    }
    if !nodes.is_empty() {
        out.push_str("\nnodes:");
        let mut by_key: BTreeMap<String, &Value> = BTreeMap::new();
        for n in nodes {
            if let Some(k) = node_key(n) {
                by_key.insert(k.to_string(), n);
            }
        }
        for n in nodes {
            let d = n.get("depth").and_then(Value::as_u64).unwrap_or(0);
            let loc = symbol_location(n);
            let id = node_key(n)
                .map(|id| format!(" id={id}"))
                .unwrap_or_default();
            let _ = write!(
                out,
                "\n  d{d} {}{}",
                symbol_label(n),
                if loc.is_empty() {
                    String::new()
                } else {
                    format!(" {loc}")
                }
            );
            let _ = write!(out, "{id}");
        }
    }
    if !edges.is_empty() {
        let mut node_by_key: BTreeMap<String, &Value> = BTreeMap::new();
        for n in nodes {
            for k in ["id", "node_id", "key", "symbol_id"] {
                if let Some(s) = n.get(k).and_then(Value::as_str) {
                    node_by_key.entry(s.to_string()).or_insert(n);
                }
            }
        }
        out.push_str("\nedges:");
        for e in edges {
            let d = e.get("depth").and_then(Value::as_u64).unwrap_or(1);
            let src = endpoint_label(
                e.get("src")
                    .or_else(|| e.get("from"))
                    .or_else(|| e.get("source"))
                    .or_else(|| e.get("source_id"))
                    .or_else(|| e.get("from_id")),
                &node_by_key,
            );
            let dst = endpoint_label(
                e.get("dst")
                    .or_else(|| e.get("to"))
                    .or_else(|| e.get("target"))
                    .or_else(|| e.get("target_id"))
                    .or_else(|| e.get("to_id")),
                &node_by_key,
            );
            let et = jstr(e, &["edge_type", "kind", "type"]).unwrap_or("edge");
            let via = jstr(e, &["resolved_by"]).unwrap_or("");
            let conf_num = e.get("confidence").and_then(Value::as_f64).map(|c| {
                let s = format!("{c:.2}");
                s.trim_end_matches('0').trim_end_matches('.').to_string()
            });
            let conf = match (via.is_empty(), conf_num.as_deref()) {
                (false, Some(n)) => format!(" [{via} {n}]"),
                (false, None) => format!(" [{via}]"),
                (true, Some(n)) => format!(" [{n}]"),
                (true, None) => String::new(),
            };
            let wit = e.get("witness").filter(|w| w.is_object()).unwrap_or(e);
            let wloc = match (
                jstr(wit, &["repo"]),
                jstr(wit, &["path"]),
                wit.get("line").and_then(Value::as_u64),
            ) {
                (Some(r), Some(p), Some(l)) => {
                    let col = wit.get("col").and_then(Value::as_u64);
                    match col {
                        Some(c) => format!(" at {r}:{p}:{l}:{c}"),
                        None => format!(" at {r}:{p}:{l}"),
                    }
                }
                _ => String::new(),
            };
            let _ = writeln!(out, "\n  d{d} {src} --{et}--> {dst}{conf}{wloc}");
        }
        out.truncate(out.trim_end_matches('\n').len());
    }
    if v.get("has_more").and_then(Value::as_bool).unwrap_or(false) {
        if let Some(next) = v.get("next_offset").and_then(Value::as_u64) {
            let _ = write!(out, "\n-- page incomplete: pass offset={next}");
        }
    }
    if v.get("truncated").and_then(Value::as_bool).unwrap_or(false) {
        out.push_str("\n-- truncated: a depth/node/edge/fanout budget was hit (raise budget or narrow edge_types)");
    }
    if edges.iter().any(|e| jstr(e, &["resolved_by"]) == Some("compiler")) {
        out.push_str("\n-- compiler precision: exact compiler symbol key edges (resolved_by=compiler, confidence=1.0); external compiler refs without an indexed target are not followed by name");
    }
    out.push_str(&fallback_note(v));
    out
}

fn human_bytes(b: u64) -> String {
    const K: f64 = 1024.0;
    let b = b as f64;
    if b >= K * K * K {
        format!("{:.1} GB", b / (K * K * K))
    } else if b >= K * K {
        format!("{:.1} MB", b / (K * K))
    } else if b >= K {
        format!("{:.0} KB", b / K)
    } else {
        format!("{b} B")
    }
}

/// `code_search` mode=graph: existing dense hybrid hit rows (hits converted via
/// `GraphHit::to_hybrid_hit`, pinned exact order untouched) plus concise graph
/// coverage, provenance, ambiguity and truncation footer lines.
pub fn graph_hits(report: &indexio_graph_retrieval::GraphRetrievalResponse) -> String {
    let fused: Vec<HybridHit> = report.hits.iter().map(|h| h.to_hybrid_hit()).collect();
    let mut out = hybrid_hits(&fused, "hits");
    let c = &report.coverage;
    let t = &report.truncation;
    let pinned = report.hits.iter().filter(|h| h.pinned_exact).count();

    let _ = write!(
        out,
        "\n-- graph: {}/{} shown, {} pinned, {} graph-only ({} with graph score), scope={}, depth={}, {} ms",
        report.returned,
        report.total_candidates,
        pinned,
        c.graph_only_hit_count,
        c.graph_hit_count,
        c.scope,
        c.max_depth_reached,
        report.took_ms
    );
    let _ = write!(
        out,
        "\n-- graph legs: lex={} bm25={} sem={} (bm25_available={}, sem_available={}); origins={}, discovered={}, lex_trunc={}, seed_pool_trunc={}",
        c.lexical_hits,
        c.bm25_hits,
        c.semantic_hits,
        c.bm25_available,
        c.semantic_available,
        c.expansion_origins,
        c.graph_nodes_discovered,
        c.lexical_truncated,
        t.seed_pool
    );

    let mut resolved_by: BTreeMap<&str, usize> = BTreeMap::new();
    let mut prov_kinds: BTreeMap<&str, usize> = BTreeMap::new();
    for h in &report.hits {
        for p in &h.provenance {
            let kind = match p.kind {
                indexio_graph_retrieval::ProvenanceKind::SeedLexical => "seed_lexical",
                indexio_graph_retrieval::ProvenanceKind::SeedBm25 => "seed_bm25",
                indexio_graph_retrieval::ProvenanceKind::SeedSemantic => "seed_semantic",
                indexio_graph_retrieval::ProvenanceKind::SeedExactSymbol => "seed_exact",
                indexio_graph_retrieval::ProvenanceKind::GraphEdge => "graph_edge",
            };
            *prov_kinds.entry(kind).or_default() += 1;
            if !p.resolved_by.is_empty() && p.kind == indexio_graph_retrieval::ProvenanceKind::GraphEdge {
                *resolved_by.entry(p.resolved_by.as_str()).or_default() += 1;
            }
        }
    }
    let fmt_counts = |m: &BTreeMap<&str, usize>| -> String {
        m.iter().map(|(k, n)| format!("{k}:{n}")).collect::<Vec<_>>().join(" ")
    };
    let rels: Vec<String> = c.by_relation.iter().map(|(k, n)| format!("{k}:{n}")).collect();
    let _ = write!(
        out,
        "\n-- graph provenance: [{}]; relations [{}]; resolved_by [{}]; filtered_edges={}",
        fmt_counts(&prov_kinds),
        rels.join(" "),
        fmt_counts(&resolved_by),
        c.edges_filtered
    );

    if c.ambiguous_query_total > 0 || !report.ambiguous_candidates.is_empty() {
        let shown = report.ambiguous_candidates.len();
        let _ = write!(
            out,
            "\n-- graph ambiguity: {} ambiguous query symbol(s), {} of {} candidates shown (ambiguous symbol not expanded as graph origin; narrow with repo/path or pass exact handle):",
            c.ambiguous_query_symbols,
            shown,
            c.ambiguous_query_total.max(shown)
        );
        for s in report.ambiguous_candidates.iter().take(10) {
            let _ = write!(
                out,
                "\n  - {} ({})  {}:{}  id={} ref={}",
                s.qualified_name, s.kind, s.repo, s.start_line, s.id, s.reference
            );
        }
        if shown > 10 {
            let _ = write!(out, "\n  - +{} more candidates", shown - 10);
        }
    }

    if t.truncated {
        let mut flags: Vec<&str> = Vec::new();
        for (on, label) in [
            (t.lexical_candidates, "lexical_candidates"),
            (t.seed_pool, "seed_pool"),
            (t.seed_origins, "seed_origins"),
            (t.fanout, "fanout"),
            (t.node_budget, "node_budget"),
            (t.contribution_budget, "contribution_budget"),
            (t.traversal_scan, "traversal_scan"),
            (t.provenance, "provenance"),
            (t.result_limit, "result_limit"),
        ] {
            if on {
                flags.push(label);
            }
        }
        let _ = write!(out, "\n-- graph truncation: {}", flags.join(", "));
    }
    out
}

/// `context_for_symbol`: budgeted bundle (identity, source, docs, relations with
/// witness sites) or explicit candidates on ambiguity, with truncation metadata.
pub fn context_for_symbol(v: &Value) -> String {
    let empty = Vec::new();
    let status = jstr(v, &["status"]).unwrap_or("unresolved");
    let mut out = String::new();
    let cands_n = v.get("candidates").and_then(Value::as_array).map_or(0, Vec::len);
    if status == "ambiguous" || v.get("ambiguous").and_then(Value::as_bool).unwrap_or(false) {
        let total = v.get("total_candidates").and_then(Value::as_u64).unwrap_or(cands_n as u64);
        let _ = write!(
            out,
            "context: ambiguous selector — {cands_n} candidate{s} shown ({total} total); pass an exact id or ref to select one (context withheld):",
            s = plural(cands_n)
        );
        write_candidates(&mut out, v, 20);
        out.push_str(&context_footer(v));
        out.truncate(out.trim_end_matches('\n').len());
        return out;
    }
    if !v.get("resolved").and_then(Value::as_bool).unwrap_or(false) {
        out.push_str("context: no symbol matches selector");
        if cands_n > 0 {
            let _ = write!(out, " ({cands_n} candidate{s}):", s = plural(cands_n));
            write_candidates(&mut out, v, 10);
        }
        out.push_str(&context_footer(v));
        out.truncate(out.trim_end_matches('\n').len());
        return out;
    }
    if let Some(s) = v.get("symbol").filter(|s| s.is_object()) {
        let _ = write!(out, "context: {}", symbol_label(s));
        let loc = symbol_location(s);
        if !loc.is_empty() {
            let _ = write!(out, "  {loc}");
        }
        if s.get("is_test").and_then(Value::as_bool).unwrap_or(false) {
            out.push_str("  [test]");
        }
        out.push('\n');
        if let Some(id) = symbol_id_of(s) {
            let _ = writeln!(out, "id: {id}");
        }
        if let Some(r) = symbol_ref_of(s) {
            let _ = writeln!(out, "ref: {r}");
        }
        if let Some(sig) = jstr(s, &["signature"]).or_else(|| jstr(v, &["signature"])) {
            let sig = snippet(sig);
            if !sig.is_empty() {
                let _ = writeln!(out, "sig: {sig}");
            }
        }
    }
    if let Some(src) = v.get("source").filter(|s| s.is_object()) {
        let text = src.get("text").and_then(Value::as_str).unwrap_or("");
        if !text.is_empty() {
            let ret = src.get("returned_lines").and_then(Value::as_u64).unwrap_or(0);
            let tot = src.get("total_lines").and_then(Value::as_u64).unwrap_or(ret);
            let st = src.get("start_line").and_then(Value::as_u64).unwrap_or(1);
            let en = src.get("end_line").and_then(Value::as_u64).unwrap_or(st);
            let tr = if src.get("truncated").and_then(Value::as_bool).unwrap_or(false) {
                ", truncated"
            } else {
                ""
            };
            let _ = write!(out, "source (lines {st}-{en}, {ret}/{tot} lines{tr}):\n{text}\n");
        }
    }
    if let Some(docs) = v.get("docs").and_then(Value::as_array).filter(|d| !d.is_empty()) {
        out.push_str("docs:\n");
        for d in docs {
            if let Some(s) = d.as_str() {
                for line in s.trim().lines().take(40) {
                    let _ = writeln!(out, "  {}", line.trim());
                }
            }
        }
    }
    for (key, label) in [
        ("callers", "callers"),
        ("callees", "callees"),
        ("implementations", "implementations"),
        ("related_tests", "related tests"),
    ] {
        let items = v.get(key).and_then(Value::as_array).map(Vec::as_slice).unwrap_or(&empty);
        if items.is_empty() {
            continue;
        }
        let _ = writeln!(out, "{label} ({}):", items.len());
        for it in items {
            let loc = symbol_location(it);
            let _ = write!(out, "  - {}{}", symbol_label(it), if loc.is_empty() { String::new() } else { format!("  {loc}") });
            if let Some(rel) = jstr(it, &["relation"]).or_else(|| jstr(it, &["ref_kind"])) {
                let via = jstr(it, &["resolved_by"]).unwrap_or("");
                let _ = write!(out, " [{rel}{}]", if via.is_empty() { String::new() } else { format!(" via {via}") });
            }
            if it.get("is_test").and_then(Value::as_bool).unwrap_or(false) {
                out.push_str(" [test]");
            }
            if let Some(sig) = jstr(it, &["signature"]) {
                let sig = snippet_capped(sig, 120);
                if !sig.is_empty() {
                    let _ = write!(out, " sig={sig}");
                }
            }
            out.push('\n');
            if let Some(sites) = it.get("sites").and_then(Value::as_array).filter(|s| !s.is_empty()) {
                for st in sites.iter().take(2) {
                    let sloc = symbol_location(st);
                    let sn = snippet_capped(jstr(st, &["snippet"]).unwrap_or(""), 120);
                    if !sloc.is_empty() {
                        let _ = writeln!(out, "      at {sloc}: {sn}");
                    }
                }
            }
            let total_sites = it.get("total_sites").and_then(Value::as_u64).unwrap_or(0) as usize;
            if total_sites > 2 {
                let _ = writeln!(out, "      (+{} more witness sites)", total_sites - 2);
            }
        }
    }
    if let Some(imports) = v.get("imports").and_then(Value::as_array).filter(|a| !a.is_empty()) {
        let _ = writeln!(out, "imports ({}):", imports.len());
        for im in imports {
            let module = jstr(im, &["module"]).unwrap_or("");
            let name = jstr(im, &["imported_name"]).unwrap_or("");
            let alias = jstr(im, &["local_alias"]).unwrap_or("");
            let line = im.get("line").and_then(Value::as_u64).unwrap_or(0);
            let target = im
                .get("resolved")
                .and_then(Value::as_array)
                .and_then(|r| r.first())
                .and_then(|t| jstr(t, &["ref"]));
            let _ = write!(out, "  - L{line} {module}::{name}");
            if !alias.is_empty() && alias != name {
                let _ = write!(out, " as {alias}");
            }
            if let Some(t) = target {
                let _ = write!(out, " -> {t}");
            }
            out.push('\n');
        }
    }
    out.push_str(&context_footer(v));
    out.truncate(out.trim_end_matches('\n').len());
    out
}

fn context_footer(v: &Value) -> String {
    let mut parts: Vec<String> = Vec::new();
    if let Some(toks) = v.get("returned_tokens_estimate").and_then(Value::as_u64) {
        let b = v.get("returned_bytes").and_then(Value::as_u64).unwrap_or(0);
        parts.push(format!("~{toks} tok, {b}B"));
    }
    if let Some(tr) = v.get("truncation").filter(|t| t.is_object()) {
        if tr.get("truncated").and_then(Value::as_bool).unwrap_or(false) {
            let mut reasons: Vec<String> = Vec::new();
            for (k, label) in [
                ("token_budget", "token_budget"),
                ("byte_budget", "byte_budget"),
                ("source_lines", "source_lines"),
                ("node_limit", "nodes"),
                ("edge_limit", "edges"),
                ("candidate_limit", "candidates"),
                ("docs_limit", "docs"),
                ("upstream_graph_truncated", "graph"),
            ] {
                if tr.get(k).and_then(Value::as_bool).unwrap_or(false) {
                    reasons.push(label.to_string());
                }
            }
            if let Some(om) = tr.get("omitted").and_then(Value::as_object).filter(|o| !o.is_empty()) {
                let list: Vec<String> = om
                    .iter()
                    .map(|(k, n)| format!("{k}:{}", n.as_u64().unwrap_or(0)))
                    .collect();
                reasons.push(format!("omitted({})", list.join(",")));
            }
            parts.push(format!("truncated({})", if reasons.is_empty() { "limit".into() } else { reasons.join(",") }));
        }
    }
    if v.get("provenance").and_then(|p| p.get("fallback_used")).and_then(Value::as_bool).unwrap_or(false) {
        parts.push("fallback_used".into());
    }
    if parts.is_empty() {
        String::new()
    } else {
        format!("\nmeta: {}", parts.join(" | "))
    }
}

/// `affected_tests`: ranked tests with commands and witness paths, plus explicit
/// ambiguity, unresolved, coverage/fallback and truncation metadata.
pub fn affected_tests(v: &Value) -> String {
    let empty = Vec::new();
    let tests = v.get("tests").and_then(Value::as_array).map(Vec::as_slice).unwrap_or(&empty);
    let roots = v.get("roots").and_then(Value::as_array).map(Vec::as_slice).unwrap_or(&empty);
    let cov = v.get("coverage").filter(|c| c.is_object());
    let mode = cov.and_then(|c| jstr(c, &["mode"])).unwrap_or("graph");
    let mut out = String::new();
    let limits: Vec<&str> = v
        .get("limits_hit")
        .and_then(Value::as_array)
        .map(|a| a.iter().filter_map(Value::as_str).collect())
        .unwrap_or_default();
    let _ = write!(
        out,
        "affected tests: {} test{s}, {r} root{r_s}; coverage={mode}",
        tests.len(),
        s = plural(tests.len()),
        r = roots.len(),
        r_s = plural(roots.len())
    );
    if v.get("truncated").and_then(Value::as_bool).unwrap_or(false) || !limits.is_empty() {
        let _ = write!(out, " [truncated{}]", if limits.is_empty() { String::new() } else { format!(": {}", limits.join(", ")) });
    }
    out.push('\n');

    if let Some(amb) = v.get("ambiguous_targets").and_then(Value::as_array).filter(|a| !a.is_empty()) {
        let _ = writeln!(
            out,
            "ambiguous targets ({}; candidates shown, NOT traversed — pass exact id/ref):",
            amb.len()
        );
        for a in amb {
            let sel = a.get("selector").unwrap_or(&Value::Null);
            let total = a.get("total").and_then(Value::as_u64).unwrap_or(0);
            let origin = jstr(a, &["origin"]).unwrap_or("target");
            let _ = writeln!(out, "  - {} ({origin}, {total} candidates):", selector_brief(sel));
            if let Some(cands) = a.get("candidates").and_then(Value::as_array) {
                for c in cands {
                    let _ = writeln!(out, "      {}", symbol_brief(c));
                }
            }
        }
    }
    if let Some(unres) = v.get("unresolved_targets").and_then(Value::as_array).filter(|u| !u.is_empty()) {
        let items: Vec<String> = unres.iter().take(12).map(selector_brief).collect();
        let _ = writeln!(out, "unresolved targets ({}): {}", unres.len(), items.join("; "));
    }
    if let Some(issues) = v.get("input_issues").and_then(Value::as_array).filter(|i| !i.is_empty()) {
        let items: Vec<&str> = issues.iter().filter_map(Value::as_str).collect();
        let _ = writeln!(out, "input issues: {}", items.join("; "));
    }

    if !roots.is_empty() {
        out.push_str("roots:\n");
        for r in roots {
            let gb = if r.get("graph_backed").and_then(Value::as_bool).unwrap_or(false) { "graph" } else { "legacy" };
            let origin = jstr(r, &["origin"]).unwrap_or("");
            let _ = write!(out, "  - {} {}", symbol_label(r), symbol_location(r));
            if !origin.is_empty() {
                let _ = write!(out, " ({origin})");
            }
            let _ = write!(out, " [{gb}]");
            if let Some(id) = symbol_id_of(r) {
                let _ = write!(out, " id={id}");
            }
            out.push('\n');
        }
    }

    if tests.is_empty() {
        out.push_str("tests: none selected\n");
    } else {
        let total_cands = v.get("total_candidates").and_then(Value::as_u64).unwrap_or(tests.len() as u64);
        let _ = writeln!(out, "tests ({} shown, {total_cands} candidates):", tests.len());
        for t in tests {
            let mk = jstr(t, &["match_kind"]).unwrap_or("match");
            let name = jstr(t, &["qualified_name"]).or_else(|| jstr(t, &["name"])).unwrap_or("?");
            let loc = symbol_location(t);
            let cmd = jstr(t, &["command"]).unwrap_or("");
            let score = t.get("score").and_then(Value::as_i64).unwrap_or(0);
            let depth = t.get("min_depth").and_then(Value::as_u64).unwrap_or(0);
            let pkg = jstr(t, &["package"]).unwrap_or("");
            let _ = write!(out, "  - {name} {loc} [{mk} score={score} depth={depth}");
            if !pkg.is_empty() {
                let _ = write!(out, " pkg={pkg}");
            }
            out.push(']');
            if !cmd.is_empty() {
                let _ = write!(out, " cmd={cmd}");
            }
            out.push('\n');
            if let Some(wps) = t.get("witness_paths").and_then(Value::as_array).filter(|w| !w.is_empty()) {
                let paths: Vec<&str> = wps.iter().filter_map(Value::as_str).take(3).collect();
                if !paths.is_empty() {
                    let _ = writeln!(out, "      via {}", paths.join(" | "));
                }
            }
        }
    }

    if let Some(ch) = v.get("change_coverage").and_then(Value::as_array).filter(|c| !c.is_empty()) {
        out.push_str("changes:\n");
        for c in ch {
            let repo = jstr(c, &["repo"]).unwrap_or("");
            let path = jstr(c, &["path"]).unwrap_or("");
            let st = jstr(c, &["status"]).unwrap_or("");
            let n = c.get("mapped_symbol_count").and_then(Value::as_u64).unwrap_or(0);
            let _ = writeln!(out, "  - {repo}:{path} {st} (roots={n})");
        }
    }
    if let Some(c) = cov {
        let mut s = format!(
            "coverage: mode={mode} graph_roots={} legacy_roots={}",
            c.get("graph_backed_roots").and_then(Value::as_u64).unwrap_or(0),
            c.get("legacy_roots").and_then(Value::as_u64).unwrap_or(0)
        );
        if c.get("fallback_used").and_then(Value::as_bool).unwrap_or(false) {
            let reasons: Vec<&str> = c
                .get("fallback_reasons")
                .and_then(Value::as_array)
                .map(|a| a.iter().filter_map(Value::as_str).collect())
                .unwrap_or_default();
            let _ = write!(s, " fallback={}", if reasons.is_empty() { "used".to_string() } else { reasons.join("; ") });
        }
        if c.get("coverage_scan_truncated").and_then(Value::as_bool).unwrap_or(false) {
            s.push_str(" coverage_scan_truncated");
        }
        if let Some(trav) = v.get("traversal").filter(|t| t.is_object()) {
            let _ = write!(
                s,
                " | walked {} nodes / {} edges",
                trav.get("nodes_processed").and_then(Value::as_u64).unwrap_or(0),
                trav.get("edges_processed").and_then(Value::as_u64).unwrap_or(0)
            );
        }
        out.push_str(&s);
        out.push('\n');
    }
    out.truncate(out.trim_end_matches('\n').len());
    out
}

fn service_graph_opt_str<'a>(v: &'a Value, key: &str) -> Option<&'a str> {
    v.get(key).and_then(Value::as_str)
}

fn service_graph_fact_brief(row: &Value) -> String {
    let fact = &row["fact"];
    let meta = &fact["meta"];
    let loc = &meta["location"];
    let repo = service_graph_opt_str(loc, "repo").unwrap_or("?");
    let path = service_graph_opt_str(loc, "path").unwrap_or("?");
    let line = loc["range"]["start"]["line"].as_u64().unwrap_or(0);
    let kind = service_graph_opt_str(fact, "kind").unwrap_or("?");
    let detail = match kind {
        "http_route" => {
            let host = service_graph_opt_str(fact, "host")
                .map(|h| format!(" host={h}"))
                .unwrap_or_default();
            format!(
                "http {} {} {}{}{host} fw={}",
                service_graph_opt_str(fact, "direction").unwrap_or("?"),
                service_graph_opt_str(fact, "method").unwrap_or("*"),
                service_graph_opt_str(fact, "path").unwrap_or("?"),
                "",
                service_graph_opt_str(meta, "framework").unwrap_or("?")
            )
        }
        "rpc" => format!(
            "rpc {} {}{} proto={}",
            service_graph_opt_str(fact, "direction").unwrap_or("?"),
            service_graph_opt_str(fact, "service").unwrap_or("?"),
            service_graph_opt_str(fact, "method")
                .map(|m| format!(".{m}"))
                .unwrap_or_default(),
            service_graph_opt_str(fact, "protocol").unwrap_or("?")
        ),
        "dependency_injection" => format!(
            "di {} key={} impl={}",
            service_graph_opt_str(fact, "direction").unwrap_or("?"),
            service_graph_opt_str(fact, "key").unwrap_or("?"),
            service_graph_opt_str(fact, "implementation").unwrap_or("-")
        ),
        "config" => format!(
            "config {} key={} env={}",
            service_graph_opt_str(fact, "direction").unwrap_or("?"),
            service_graph_opt_str(fact, "key").unwrap_or("?"),
            service_graph_opt_str(fact, "env_key").unwrap_or("-")
        ),
        "sql" => format!(
            "sql {} {} table={}",
            service_graph_opt_str(fact, "direction").unwrap_or("?"),
            service_graph_opt_str(fact, "operation").unwrap_or("?"),
            service_graph_opt_str(fact, "table").unwrap_or("?")
        ),
        other => other.to_string(),
    };
    format!(
        "{} {repo}:{path}:{line} {detail} prec={}",
        service_graph_opt_str(row, "fact_id").unwrap_or("?"),
        service_graph_opt_str(meta, "precision").unwrap_or("heuristic")
    )
}

/// `service_graph`: heuristic/ambiguity/load metadata plus compact lookup, match, trace, or issue rows.
pub fn service_graph(v: &Value) -> String {
    let meta = &v["meta"];
    let result = &v["result"];
    let load = &meta["load"];
    let b = |key: &str| meta[key].as_bool().unwrap_or(false);
    let n = |obj: &Value, key: &str| obj[key].as_u64().unwrap_or(0);
    let s = |key: &str| service_graph_opt_str(meta, key).unwrap_or("-");
    let mut out = format!(
        "service_graph op={} prec={} ambiguous={} truncated={} status={} view={}/{} docs={}/{} missing={} rejected={} issues={}/{} facts={} graph_reused={}",
        service_graph_opt_str(v, "op").unwrap_or("?"),
        s("precision"),
        b("ambiguous"),
        b("truncated"),
        s("match_status"),
        n(&meta["view"], "generation"),
        n(&meta["view"], "acl_generation"),
        n(load, "loaded_service_docs"),
        n(load, "visible_files"),
        n(load, "missing_service_docs"),
        n(load, "rejected_service_docs"),
        meta["issues"].as_array().map_or(0, Vec::len),
        n(load, "rejected_service_docs"),
        n(load, "fact_count"),
        b("graph_reused")
    );

    if let Some(items) = result.get("items").and_then(Value::as_array) {
        for item in items {
            let _ = writeln!(out, "\nF {}", service_graph_fact_brief(item));
        }
        let next_cursor = result["next_cursor"].as_str().unwrap_or("-");
        let _ = write!(
            out,
            "\npage offset={} limit={} total={} lower_bound={} has_more={} results_truncated={} next_cursor={next_cursor}",
            n(result, "offset"),
            n(result, "limit"),
            n(result, "total"),
            result["total_is_lower_bound"].as_bool().unwrap_or(false),
            result["has_more"].as_bool().unwrap_or(false),
            result["results_truncated"].as_bool().unwrap_or(false),
        );
    } else if result.get("status").is_some() {
        if let Some(source) = result.get("source").filter(|v| v.is_object()) {
            let _ = write!(out, "\nS {}", service_graph_fact_brief(source));
        }
        for c in result["candidates"].as_array().into_iter().flatten() {
            let reasons: Vec<&str> = c["reasons"]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(Value::as_str)
                .take(3)
                .collect();
            let _ = write!(
                out,
                "\nC score={} {} why={}",
                c["score"].as_u64().unwrap_or(0),
                service_graph_fact_brief(c),
                reasons.join(";")
            );
        }
        let _ = write!(
            out,
            "\nmatch supported_source={} compatible={} shown={} candidates_truncated={}",
            result["supported_source"].as_bool().unwrap_or(false),
            n(result, "compatible_count"),
            result["candidates"].as_array().map_or(0, Vec::len),
            result["candidates_truncated"].as_bool().unwrap_or(false)
        );
    } else if let Some(nodes) = result.get("nodes").and_then(Value::as_array) {
        for node in nodes {
            let _ = write!(
                out,
                "\nN d{} {}",
                node["depth"].as_u64().unwrap_or(0),
                service_graph_fact_brief(node)
            );
        }
        for edge in result["edges"].as_array().into_iter().flatten() {
            let why = edge["reasons"]
                .as_array()
                .and_then(|r| r.first())
                .and_then(Value::as_str)
                .unwrap_or("");
            let _ = write!(
                out,
                "\nE {} {} -> {} prec={} ({why})",
                service_graph_opt_str(edge, "kind").unwrap_or("?"),
                service_graph_opt_str(edge, "source_fact_id").unwrap_or("?"),
                service_graph_opt_str(edge, "target_fact_id").unwrap_or("?"),
                service_graph_opt_str(edge, "precision").unwrap_or("heuristic")
            );
        }
        let missing: Vec<&str> = result["missing_start_ids"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
            .take(8)
            .collect();
        let reasons: Vec<&str> = result["truncation_reasons"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
            .collect();
        let _ = write!(
            out,
            "\ntrace depth={} nodes={} edges={} reasons={} missing_starts={}",
            n(result, "depth_reached"),
            nodes.len(),
            result["edges"].as_array().map_or(0, Vec::len),
            reasons.join(","),
            missing.join(",")
        );
    }

    let rejected = n(load, "rejected_service_docs");
    if rejected > 0 {
        let _ = write!(
            out,
            "\nservice_doc issues (rejected={rejected}, issues_truncated={}):",
            meta["issues_truncated"].as_bool().unwrap_or(false)
        );
        for issue in meta["issues"].as_array().into_iter().flatten() {
            let _ = write!(
                out,
                "\n! {} {}:{} {}",
                service_graph_opt_str(issue, "kind").unwrap_or("?"),
                service_graph_opt_str(issue, "repo").unwrap_or("?"),
                service_graph_opt_str(issue, "path").unwrap_or("?"),
                service_graph_opt_str(issue, "detail").unwrap_or("")
            );
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use indexio_types::Lang;

    #[test]
    fn outline_folds_test_modules_onto_one_line() {
        use indexio_types::SymbolKind;
        let it = |name: &str, kind, scope: &str, s, e| OutlineItem { name: name.into(), kind, scope: scope.into(), start_line: s, end_line: e };
        let items = vec![
            it("run", SymbolKind::Fn, "", 1, 5),
            it("tests", SymbolKind::Mod, "", 10, 40),
            it("helper", SymbolKind::Fn, "tests", 12, 14),
            it("a_works", SymbolKind::Fn, "tests", 16, 20),
            it("b_works", SymbolKind::Fn, "tests", 22, 39),
            it("after", SymbolKind::Fn, "", 42, 44),
            it("TestTwo", SymbolKind::Class, "", 50, 60),
            it("test_x", SymbolKind::Method, "TestTwo", 51, 55),
            it("LIMIT", SymbolKind::Const, "", 62, 62),
        ];
        // a nested method's kind and a one-line item's end are implied
        assert_eq!(
            outline("r", "a.rs", &items),
            "r:a.rs  9 definitions\n1-5 fn run\n10-40 mod tests: helper 12, a_works 16, b_works 22\n42-44 fn after\n50-60 class TestTwo\n  51-55 test_x\n62 const LIMIT"
        );
    }

    #[test]
    fn changed_lines_print_as_runs() {
        assert_eq!(line_ranges(&[5, 3, 4, 9, 11, 12, 12]), "3-5,9,11-12");
        assert_eq!(line_ranges(&[]), "");
    }

    fn hit(repo: &str, path: &str, line: u32, snip: &str) -> SearchHit {
        SearchHit {
            repo: repo.into(),
            path: path.into(),
            line,
            col: 0,
            snippet: snip.into(),
            score: 1.0,
            lang: Lang::Rust,
        }
    }

    #[test]
    fn hits_group_by_file_and_sort_lines() {
        let h = vec![
            hit("r", "b.rs", 9, "  x  "),
            hit("r", "a.rs", 20, "second"),
            hit("r", "a.rs", 3, "first"),
        ];
        let s = hits(&h, true, false, "hits");
        assert_eq!(
            s,
            "r:b.rs\n  9: x\nr:a.rs\n  3: first\n  20: second\n-- 3 hits in 2 files"
        );
        assert!(hits(&h, true, true, "hits").ends_with("(truncated; raise limit or narrow the query)"));
        assert_eq!(hits(&[], true, false, "hits"), "no hits");
    }

    #[test]
    fn call_sites_cap_rows_per_file_and_keep_line_numbers() {
        let many: Vec<SearchHit> = (1..=10).map(|i| hit("r", "a.rs", i * 10, "reg.register(x)")).collect();
        let s = call_sites(&many, false, "call sites");
        assert_eq!(s.matches("reg.register").count(), MAX_CALL_ROWS_PER_FILE);
        assert!(s.contains("… +4 more at 70 80 90 100"), "{s}");
        assert!(s.ends_with("-- 10 call sites in 1 file"));
        let few = vec![hit("r", "b.rs", 3, "f()"), hit("r", "b.rs", 1, "g()")];
        assert!(call_sites(&few, false, "call sites").starts_with("r:b.rs
  1: g()
  3: f()
"));
    }

    #[test]
    fn ranked_hits_keep_order() {
        let h = vec![hit("r", "a.rs", 20, "s"), hit("r", "b.rs", 1, "t"), hit("r", "a.rs", 3, "f")];
        let s = hits(&h, false, false, "hits");
        assert_eq!(s, "r:a.rs\n  20: s\nr:b.rs\n  1: t\nr:a.rs\n  3: f\n-- 3 hits in 3 files");
    }

    #[test]
    fn snippet_is_one_trimmed_capped_line() {
        assert_eq!(snippet("   a   b\n c"), "a b");
        let long = "x".repeat(300);
        let s = snippet(&long);
        assert!(s.len() < 210 && s.ends_with('…'));
    }

    #[test]
    fn files_fold_directories() {
        let l = vec![
            ("r".to_string(), "src/a.rs".to_string()),
            ("r".to_string(), "src/b c.rs".to_string()),
            ("r".to_string(), "src/x/c.rs".to_string()),
            ("r".to_string(), "README".to_string()),
        ];
        assert_eq!(
            files(&l, false),
            "r:src/ a.rs \"b c.rs\"\nr:src/x/ c.rs\nr: README\n-- 4 files"
        );
        assert_eq!(files(&[], false), "no files match");
    }

    #[test]
    fn span_numbers_lines_with_tabs() {
        assert_eq!(span("r", "a.rs", 3, 4, "x\ny\n"), "r:a.rs L3-4\n3\tx\n4\ty");
        assert_eq!(span("r", "a.rs", 9, 8, ""), "r:a.rs L9-8");
        // first, last and every 5th line are numbered; the rest keep the tab
        let body = (7..=16).map(|i| format!("l{i}")).collect::<Vec<_>>().join("\n");
        assert_eq!(
            span("r", "a.rs", 7, 16, &body),
            "r:a.rs L7-16\n7\tl7\n\tl8\n\tl9\n10\tl10\n\tl11\n\tl12\n\tl13\n\tl14\n15\tl15\n16\tl16"
        );
    }

    #[test]
    fn stats_groups_repos_by_sync_day_under_the_majority_root() {
        let s = EngineStats {
            repos: vec!["a".into(), "b".into(), "notes".into(), "sessions".into()],
            doc_count: 10,
            total_raw_bytes: 1000,
            shard_count: 1,
            index_bytes: 500,
            ..Default::default()
        };
        let detail = vec![
            ("a".to_string(), r"C:\gh\a".to_string(), "abc".to_string(), "2026-09-17T01:00:00Z".to_string(), false),
            ("b".to_string(), r"C:\gh\b".to_string(), "def".to_string(), "2026-09-16T01:00:00Z".to_string(), false),
            ("notes".to_string(), r"C:\docs\notes".to_string(), String::new(), "2026-09-17T02:00:00Z".to_string(), true),
            ("sessions".to_string(), r"C:\u\.indexio\sessions".to_string(), String::new(), "2026-09-17T03:00:00Z".to_string(), true),
        ];
        let t = stats(&s, &detail);
        assert!(t.contains(r"root: C:\gh\"), "{t}");
        assert!(t.contains("synced 2026-09-17: a notes* sessions*"), "{t}");
        assert!(t.contains("synced 2026-09-16: b"), "{t}");
        assert!(t.contains(r"not under root: notes=C:\docs\notes sessions=C:\u\.indexio\sessions"), "{t}");
        assert!(!t.contains("abc"), "commit hashes are for the JSON payload: {t}");
        assert!(t.contains("* plain folder"), "{t}");
    }

    #[test]
    fn human_bytes_scales() {
        assert_eq!(human_bytes(10), "10 B");
        assert_eq!(human_bytes(2048), "2 KB");
        assert_eq!(human_bytes(11_323_949), "10.8 MB");
    }

    fn sym_json(name: &str, q: &str, repo: &str, path: &str, s: u64, e: u64) -> serde_json::Value {
        serde_json::json!({
            "id": format!("sym_{name}_{s}"), "ref": format!("{repo}:{path}:{s}-{e}"),
            "name": name, "qualified_name": q, "kind": "fn", "repo": repo, "path": path,
            "start_line": s, "end_line": e, "col": 0, "signature": format!("fn {name}()"),
        })
    }

    #[test]
    fn resolve_symbol_text_renders_handle_and_candidates() {
        let sym = sym_json("foo", "Foo::foo", "alpha", "src/a.rs", 3, 8);
        let one = resolve_symbol(&serde_json::json!({
            "resolved": true, "ambiguous": false, "symbol": sym, "fallback_used": false,
        }));
        assert!(one.contains("Foo::foo (fn)  alpha:src/a.rs:3-8"), "{one}");
        assert!(one.contains("id: sym_foo_3"), "{one}");
        assert!(one.contains("ref: alpha:src/a.rs:3-8"), "{one}");
        assert!(one.contains("sig: fn foo()"), "{one}");

        let amb = resolve_symbol(&serde_json::json!({
            "resolved": false, "ambiguous": true,
            "candidates": [sym_json("run", "Foo::run", "alpha", "src/a.rs", 2, 4), sym_json("run", "Bar::run", "beta", "src/b.rs", 5, 7)],
            "total": 2, "fallback_used": true,
        }));
        assert!(amb.starts_with("ambiguous symbol selector:"), "{amb}");
        assert!(
            amb.contains("Foo::run") && amb.contains("Bar::run") && amb.contains("id=sym_run_5"),
            "{amb}"
        );
        assert!(amb.contains("fallback used"), "{amb}");
    }

    #[test]
    fn find_references_text_withholds_ambiguous_and_formats_columns() {
        let sym = sym_json("run", "Foo::run", "alpha", "src/a.rs", 2, 4);
        let amb = find_references(&serde_json::json!({
            "resolved": false, "ambiguous": true, "symbol": null, "candidates": [sym], "references": [],
        }));
        assert!(amb.contains("references withheld"), "{amb}");
        assert!(!amb.contains("src/caller.rs"), "{amb}");

        let body = find_references(&serde_json::json!({
            "resolved": true, "ambiguous": false, "symbol": sym,
            "references": [{
                "repo": "alpha", "path": "src/caller.rs", "line": 9, "col": 12, "ref_kind": "call",
                "enclosing": "caller_a",
                "resolved_by": "receiver", "confidence": 0.95, "snippet": "   foo.run()  ",
            }],
            "total": 1, "returned": 1, "scope": "repo", "has_more": true, "next_offset": 1,
            "fallback_used": true, "legacy_candidate_files": 3,
        }));
        assert!(
            body.contains("references of Foo::run (fn): 1 shown of 1 (scope repo)"),
            "{body}"
        );
        assert!(
            body.contains(
                "alpha:src/caller.rs\n  9:12  [call receiver 0.95] in caller_a: foo.run()"
            ),
            "{body}"
        );
        assert!(
            body.contains("offset=1") && body.contains("3 legacy candidate files"),
            "{body}"
        );
    }

    #[test]
    fn graph_traverse_text_labels_endpoints_and_budget_flags() {
        let body = graph_traverse(&serde_json::json!({
            "starts": ["sym_a"],
            "nodes": [
                {"id": "n1", "name": "run", "qualified_name": "Foo::run", "kind": "method", "repo": "alpha", "path": "src/a.rs", "start_line": 2, "end_line": 4, "depth": 0},
                {"id": "n2", "name": "caller_a", "qualified_name": "caller_a", "kind": "fn", "repo": "alpha", "path": "src/caller.rs", "start_line": 8, "end_line": 11, "depth": 1},
            ],
            "edges": [
                {"src": "n2", "dst": "n1", "edge_type": "calls", "depth": 1, "confidence": 1.0, "repo": "alpha", "path": "src/caller.rs", "line": 9, "col": 3},
            ],
            "truncated": true, "fallback_used": false, "has_more": true, "next_offset": 1,
            "unresolved_starts": [],
        }));
        assert!(body.contains("graph: 2 nodes, 1 edge"), "{body}");
        assert!(
            body.contains("d0 Foo::run (method) alpha:src/a.rs:2-4 id=n1"),
            "{body}"
        );
        assert!(
            body.contains("d1 caller_a --calls--> Foo::run [1] at alpha:src/caller.rs:9:3"),
            "{body}"
        );
        assert!(
            body.contains("offset=1") && body.contains("-- truncated:"),
            "{body}"
        );
    }

    #[test]
    fn graph_text_unresolved_selectors_and_reference_scan_footer() {
        let body = graph_traverse(&serde_json::json!({
            "nodes": [], "edges": [], "unresolved_starts": [
                {"symbol": "missing_qualified_fn", "repo": "alpha"},
                {"id": "s0123456789abcdef0123456789abcdef"},
            ],
        }));
        let line = body
            .lines()
            .find(|l| l.starts_with("unresolved starts"))
            .unwrap_or_else(|| panic!("{body}"));
        assert!(line.contains("missing_qualified_fn") && line.contains("repo=alpha"), "{line}");
        assert!(line.contains("id=s0123456789abcdef0123456789abcdef"), "{line}");
        assert!(!line.contains('?'), "{line}");

        let refs = find_references(&serde_json::json!({
            "resolved": true, "ambiguous": false, "symbol": null,
            "references": [], "total": 0, "truncated": true, "has_more": false,
        }));
        assert!(refs.contains("candidate scan budget"), "{refs}");
        assert!(!refs.contains("raise limit"), "{refs}");
    }

    #[test]
    fn service_graph_text_shows_metadata_rows_and_issues() {
        let v = serde_json::json!({
            "op": "match_fact",
            "result": {
                "status": "ambiguous",
                "supported_source": true,
                "compatible_count": 2,
                "candidates_truncated": false,
                "candidates": [{
                    "fact_id": "sg_1", "score": 140, "reasons": ["exact route"],
                    "fact": {
                        "kind": "http_route", "direction": "server", "method": "GET", "path": "/u/{}",
                        "meta": {"location": {"repo": "r", "path": "a.py", "range": {"start": {"line": 2}}}, "framework": "fastapi", "precision": "heuristic"}
                    }
                }]
            },
            "meta": {
                "precision": "heuristic", "ambiguous": true, "truncated": false, "match_status": "ambiguous",
                "view": {"generation": 2, "acl_generation": 3},
                "load": {"visible_files": 2, "loaded_service_docs": 1, "missing_service_docs": 0, "rejected_service_docs": 1, "fact_count": 3, "graph_reused": true},
                "issues": [{"kind": "invalid_json_or_checksum", "repo": "r", "path": "bad.py", "detail": "checksum mismatch"}],
                "issues_truncated": false
            }
        });
        let text = service_graph(&v);
        assert!(text.contains("ambiguous=true") && text.contains("prec=heuristic"), "{text}");
        assert!(text.contains("status=ambiguous") && text.contains("C score=140"), "{text}");
        assert!(text.contains("invalid_json_or_checksum r:bad.py"), "{text}");
        assert!(!text.contains("\"value\""), "{text}");
    }
}
